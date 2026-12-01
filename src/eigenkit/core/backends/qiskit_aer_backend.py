r"""The Qiskit Aer backend, with the statevector, density-matrix and matrix product state
(MPS) methods.

Aer comes with the `qiskit` extra (`pip install eigenkit[qiskit]`), so this backend
needs no new dependency. It reuses, unchanged, the translation of the plain Qiskit
backend: the gate translation, the binding of the symbolic `Parameter` values and
the `SparsePauliOp` observables. Only the execution is different. Instead of
`Statevector.from_instruction`, it runs the bound circuit on an `AerSimulator` and
reads the expectation values with the Aer `save_expectation_value` instruction.
As a result, the **same** code measures with both the exact statevector simulator
and the MPS simulator, which `method` selects. When `shots` is set, it measures
instead: one circuit for each measurement group, in the basis of that group, and the
expectation values come from the counts.

`method="statevector"` is the dense Aer simulator, which is exact.
`method="matrix_product_state"` is the Aer MPS simulator. It is exact when the bond
dimension is not bounded, which is the Aer default. Otherwise, it is a fast
approximation for circuits with little entanglement. `method="density_matrix"` keeps
the density matrix, which takes \(16 \cdot 4^n\) bytes for \(n\) qubits. Its handle has
`density_matrix()` and no `statevector()`. The registered provider names are
`qiskit-aer` for the statevector method and `qiskit-aer-mps` for the MPS method. The
density-matrix method has no provider name: a `QiskitAerConfig` selects it, and
`qiskit-aer-dm` is only the name that the backend reports in messages and run records.

`QiskitAerConfig.noise` adds a [`Noise`][eigenkit.core.noise.Noise] to the
density-matrix method, which gives exact noisy values, or to the statevector method
with shots, where each shot is one noisy trajectory. With noise, both methods
translate the circuit to the basis gates of the density-matrix method, so they place
the same channels: after every gate on one or two qubits, and after each part of a
gate that is split (such as `cry`). A matrix gate (`QubitUnitary`,
`AmplitudeEncoding`) stays exact. `MCX`, `MCZ` and `ControlledQubitUnitary` raise
`ValueError` under noise, because each SDK translates them into different noisy gates.

All methods get the circuit translated first to gates that they can run (see
`_to_native_basis`). The MPS method rejects `cry` with "contains invalid
instructions" instead of decomposing it, and the statevector method cannot run the
controlled unitary that `ControlledQubitUnitary` becomes.

The backend has `gradient_method = "parameter_shift"`. Aer has no cheap analytic
reverse-mode Jacobian for these expectation values, so the dispatch layer computes
the gradients with the parameter-shift rule, as for plain Qiskit. Expectation
values do not depend on the qubit ordering convention, as long as the circuit and
the operator use the same one, and here both use the Qiskit convention. So `run`
needs no reordering. Only the statevectors that are read out are reordered to the
convention of the library, where qubit 0 is the most significant bit.

Example:
    ```python
    from eigenkit import Circuit, Encoding, Variational, all_z

    blocks = [Encoding(in_features=4), Variational(depth=2)]

    # by its registered name
    circuit = Circuit(blocks=blocks, observables=all_z(4), provider="qiskit-aer")

    # or with the configuration, when a device setting matters
    from eigenkit.configs import QiskitAerConfig

    circuit = Circuit(
        blocks=blocks,
        observables=all_z(4),
        provider=QiskitAerConfig(method="matrix_product_state"),
    )
    ```

    The name `"qiskit-aer-mps"` selects the same backend with the MPS method already
    set. The backend comes with the `qiskit` extra.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..ir import ALL_GATES, CircuitSpec, Gate, Observable, PauliTerm
from ..noise import Noise, _check_noisy_gates, _coerce_noise
from ..provider import (
    Capabilities,
    CompiledCircuit,
    _validate_density,
    batch_call,
    validate_initial_state,
)
from . import _sampling
from .qiskit_backend import (
    _apply_gate_symbolic,
    _bit_reversal_perm,
    _n_clbits,
    _observable_to_qiskit,
    _records_from_memory,
    _require_qiskit,
)


_AER_METHODS = ("statevector", "matrix_product_state", "density_matrix")


def _require_qiskit_aer() -> None:
    """Probe for qiskit-aer. Raise a clear install hint if it is missing."""
    _require_qiskit()
    try:
        import qiskit_aer  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "qiskit-aer is not installed. Install it via `pip install eigenkit[qiskit]`."
        ) from e


def _noise_model(noise: Noise):
    """The Aer noise model of `noise`, with one error for each gate arity.

    Every basis gate of the density-matrix method on one qubit gets the channels of
    `noise.kraus(1)`, and every one on two qubits the channels of `noise.kraus(2)`.
    `reset` and `delay` are not gates and stay exact.
    """
    from qiskit.circuit.library import get_standard_gate_name_mapping
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, kraus_error

    basis = AerSimulator(method="density_matrix").configuration().basis_gates
    arity = {
        name: gate.num_qubits for name, gate in get_standard_gate_name_mapping().items()
    }
    model = NoiseModel()
    for n_qubits in (1, 2):
        error = None
        for kraus in noise.kraus(n_qubits):
            step = kraus_error(kraus)
            error = step if error is None else error.compose(step)
        names = [
            name
            for name in basis
            if arity.get(name) == n_qubits and name not in ("reset", "delay")
        ]
        model.add_all_qubit_quantum_error(error, names)
    # A noise model removes `unitary` and `ccx` from the basis gates of a simulator,
    # so the translation would decompose them into gates that carry the noise. Adding
    # the basis gates of the noise-free simulator back keeps them exact.
    model.add_basis_gates(basis)
    return model


@dataclass(frozen=True)
class QiskitAerConfig:
    r"""Device configuration for the Qiskit Aer backend.

    Args:
        method: The Aer simulation method. `"statevector"` selects the exact dense
            simulator. `"matrix_product_state"` selects the matrix product state
            (MPS) simulator, which is exact when the bond dimension is not bounded,
            and an approximation for circuits with little entanglement otherwise.
            The provider name `"qiskit-aer-mps"` is this configuration with the MPS
            method already set. `"density_matrix"` selects the density-matrix
            simulator, whose memory is \(16 \cdot 4^n\) bytes for \(n\) qubits and
            whose handle gives `density_matrix()` instead of `statevector()`. Any other value
            raises `ValueError`. Default: `"statevector"`.
        shots: `None` returns exact expectation values. A positive integer measures
            that many shots for each measurement group, and the expectation values
            are estimated from the counts. It also enables `sample()`, and
            `zero_state_probability()` is then estimated from the counts too;
            `statevector()` and `density_matrix()` need `None`. A value below 1
            raises `ValueError`. Default: `None`.
        seed_simulator: The seed of the shot sampling. The backend draws a seed for
            every run from one generator seeded with this value, so a program
            repeats its counts. Every backend built from this configuration starts
            the same stream again, while a registered provider name shares one
            backend and its stream. `None` is not seeded. It has no effect without
            `shots`. A negative value raises `ValueError`. Default: `None`.
        noise: The [`Noise`][eigenkit.core.noise.Noise] that acts after every one-
            and two-qubit basis gate, or a mapping of its arguments, which a saved
            model gives. Matrix gates (`QubitUnitary`, `AmplitudeEncoding`) stay
            exact, and `MCX`, `MCZ` and `ControlledQubitUnitary` raise `ValueError`
            when the circuit is compiled. It runs on `method="density_matrix"`, and on `"statevector"`
            with `shots`, where each shot samples one noisy trajectory; other
            settings raise `ValueError`, and any other type `TypeError`. With
            `shots`, the gates that rotate an `X` or `Y` measurement into the `Z`
            basis carry the noise too, as on a device, so features with `X` or `Y`
            differ from the exact density-matrix values of the same configuration.
            Default: `None`.
        backend_instance: A Qiskit backend whose noise the density matrix carries,
            such as `FakeFez()` or `IQMFakeGarnet()`. The circuit is transpiled to
            its native gates and connectivity, moved onto the physical qubits it
            uses, and simulated with the noise model that the device simulates
            with (its `noise_model` on IQM's fake devices, the one built from the
            properties of IBM's), or `NoiseModel.from_backend` for another
            backend. The expectation values include
            the readout errors of the measured qubits; the gates that would rotate
            an `X` or `Y` measurement into the `Z` basis stay noiseless. It needs
            `method="density_matrix"`, no `shots` and no `noise`, and the qubits the
            transpiled circuit uses must fit in 12. Default: `None`.
        optimization_level: The optimisation level of the transpilation to
            `backend_instance`. Default: `1`.
        seed_transpiler: The seed of the transpilation to `backend_instance`, which
            fixes the physical qubits. Default: `None`.
    """

    method: str = "statevector"
    shots: int | None = None
    seed_simulator: int | None = None
    noise: Noise | None = None
    backend_instance: object | None = None
    optimization_level: int = 1
    seed_transpiler: int | None = None

    def __post_init__(self) -> None:
        if self.method not in _AER_METHODS:
            raise ValueError(
                f"unknown Aer method {self.method!r}; choose from {_AER_METHODS}"
            )
        if self.shots is not None and self.shots < 1:
            raise ValueError(
                f"shots must be None or a positive integer; got {self.shots!r}"
            )
        if self.seed_simulator is not None and self.seed_simulator < 0:
            raise ValueError(
                f"seed_simulator must be None or a non-negative integer; "
                f"got {self.seed_simulator!r}"
            )
        object.__setattr__(self, "noise", _coerce_noise(self.noise))
        if self.noise is not None:
            if self.method == "matrix_product_state":
                raise ValueError(
                    "noise is not available with method='matrix_product_state'; use "
                    "'density_matrix', or 'statevector' with shots"
                )
            if self.method == "statevector" and self.shots is None:
                raise ValueError(
                    "a noisy circuit on the statevector method samples trajectories, "
                    "so set shots, or use method='density_matrix' for exact values"
                )
        if self.backend_instance is not None and (
            self.method != "density_matrix"
            or self.shots is not None
            or self.noise is not None
        ):
            raise ValueError(
                "backend_instance needs method='density_matrix', no shots and no "
                "noise; for the device with shots, use QiskitRuntimeConfig or "
                "IQMConfig with backend_instance"
            )

    def make_backend(self) -> "QiskitAerBackend":
        """Build the backend that this configuration describes.

        The provider layer calls it when a configuration is passed as `provider=`.
        There is no reason to call it directly.

        Returns:
            The `QiskitAerBackend` for this configuration.
        """
        return QiskitAerBackend(config=self)


class QiskitAerCompiled(CompiledCircuit):
    """A circuit prepared for Qiskit Aer.

    This class is internal. It is built by
    [`QiskitAerBackend.compile()`][eigenkit.core.backends.qiskit_aer_backend.QiskitAerBackend.compile]
    and obtained from it, and it is never constructed directly.
    """

    def __init__(
        self,
        circuit: CircuitSpec,
        observables: Sequence[Observable],
        config: QiskitAerConfig,
        seeds: np.random.Generator | None = None,
    ):
        """Prepare the circuit for repeated evaluation.

        `QiskitAerBackend.compile()` builds it, and there is no reason to construct
        one directly.

        Args:
            circuit (CircuitSpec): The circuit to prepare.
            observables (Sequence[Observable]): The observables that this handle
                measures.
            config (QiskitAerConfig): The device settings.
            seeds (np.random.Generator | None): The backend's generator, which
                draws the seed of every shot run. `None` leaves the runs unseeded.
                Default: `None`.
        """
        _require_qiskit_aer()
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter as QiskitParameter
        from qiskit_aer import AerSimulator

        if config.noise is not None:
            _check_noisy_gates(circuit.gates)
        self._config = config
        self._n_qubits = circuit.n_qubits
        # Both methods take the gates, and so the channels, of the density-matrix
        # method: a gate that it splits (CRY) is split on the statevector method
        # too, so the trajectories sample the channels of the exact run.
        self._sim = AerSimulator(
            method=config.method,
            noise_model=None if config.noise is None else _noise_model(config.noise),
        )
        self._weight_symbols = [
            QiskitParameter(f"w{i}") for i in range(circuit.n_weights)
        ]
        self._input_symbols = [QiskitParameter(f"x{i}") for i in range(circuit.n_inputs)]

        self._n_clbits = _n_clbits(circuit)
        base = QuantumCircuit(circuit.n_qubits, self._n_clbits)
        for gate in circuit.gates:
            _apply_gate_symbolic(base, gate, self._weight_symbols, self._input_symbols)
        base = self._to_native_basis(base)
        self._base = base
        # Every circuit built below is `base` plus a parameter-free save
        # instruction, so this is the parameter set of all of them. Recorded
        # once, here, rather than read off one of the copies at bind time:
        # reading `_sv_circuit.parameters` to bind `_expval_circuit` would be
        # correct only while the two happen to agree, and a parametric save
        # instruction on either would produce an unbound-parameter run or the
        # very `Cannot bind parameters` error `_binding` exists to avoid.
        self._present_parameters = set(base.parameters)
        self._operators = [
            _observable_to_qiskit(obs, circuit.n_qubits) for obs in observables
        ]

        # One parametric circuit carrying a save_expectation_value per observable (labels e0..e{K-1}),
        # bound per call. save_expectation_value works under both the statevector and MPS methods.
        qubits = list(range(circuit.n_qubits))
        expval = base.copy()
        for k, op in enumerate(self._operators):
            expval.save_expectation_value(op, qubits, label=f"e{k}")
        self._expval_circuit = expval

        # A second parametric circuit that saves the full state: the statevector
        # (small-n spot-checks / QFIM finite-difference / fidelity kernels, which for
        # the MPS method Aer reconstructs as a dense state), or the density matrix,
        # since the density-matrix method rejects `save_statevector`.
        state = base.copy()
        if config.method == "density_matrix":
            state.save_density_matrix(label="rho")
            self._dm_circuit = state
        else:
            state.save_statevector()
            self._sv_circuit = state

        self._seeds = seeds
        self._measured: dict[tuple[str, ...], object] = {}
        self._groups = (
            _sampling.plan_measurements(observables, circuit.n_qubits)
            if config.shots is not None
            else ()
        )

    def _measured_circuit(self, basis: tuple[str, ...]):
        """The base circuit, rotated into `basis` and measured, cached by basis."""
        if basis not in self._measured:
            circ = self._base.copy()
            for name, qubit in _sampling.rotation_gates(basis):
                _apply_gate_symbolic(circ, Gate(name, (qubit,)), [], [])
            circ.measure_all()
            self._measured[basis] = circ
        return self._measured[basis]

    def _counts(self, bases, weights: np.ndarray, inputs: np.ndarray) -> list[dict]:
        """Run one measured circuit per basis in a single Aer job, qubit 0 first."""
        if self._n_clbits:
            raise ValueError(
                "a circuit with Measure gates returns the bits of each shot with "
                "records(), not expectations or histograms"
            )
        binding = self._binding(weights, inputs)
        circuits = [self._measured_circuit(b).assign_parameters(binding) for b in bases]
        options = {"shots": self._config.shots}
        if self._seeds is not None:
            options["seed_simulator"] = int(self._seeds.integers(2**31 - 1))
        result = self._sim.run(circuits, **options).result()
        return [
            _sampling.normalize_counts(result.get_counts(i), self._n_qubits)
            for i in range(len(circuits))
        ]

    def _to_native_basis(self, base):
        """Translate gates the chosen Aer method cannot execute directly.

        Both methods need this. MPS rejects ``cry`` outright ("contains invalid
        instructions") rather than decomposing it. The statevector core cannot
        execute ``c-unitary`` — the lowering of `ControlledQubitUnitary`, which
        this backend declares support for — and would raise `AerError: unknown
        instruction` at run time, after `validate_circuit` has already accepted
        the circuit.

        There is no coupling map on a simulator target, so
        ``optimization_level=0`` performs a pure basis rewrite with no routing
        and no qubit permutation, leaving observable qubit indices and the
        endianness swap valid.
        """
        from qiskit import transpile

        return transpile(base, self._sim, optimization_level=0)

    def _binding(self, weights: np.ndarray, inputs: np.ndarray) -> dict:
        """Map this circuit's symbols to values.

        A symbol is created for every declared weight and input, but only the
        ones a gate actually references reach the `QuantumCircuit`, and
        `assign_parameters` is strict about extras. Binding the full list
        would raise `CircuitError: Cannot bind parameters (w1) not present in
        the circuit` for a spec declaring a weight it does not use — which
        every other backend runs without complaint.
        """
        present = self._present_parameters
        binding: dict = {}
        for i, symbol in enumerate(self._weight_symbols):
            if symbol in present:
                binding[symbol] = float(weights[i])
        for i, symbol in enumerate(self._input_symbols):
            if symbol in present:
                binding[symbol] = float(inputs[i])
        return binding

    def _swap_endianness(self, data: np.ndarray) -> np.ndarray:
        """Aer amplitudes are qubit-0-LSB; the library convention is qubit-0-MSB (numpy/PennyLane).
        Reversing the qubit axes is its own inverse, so this maps both ways."""
        n = self._n_qubits
        if n < 2:
            return data
        return data.reshape((2,) * n).transpose(tuple(range(n - 1, -1, -1))).reshape(-1)

    def run(self, weights: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        """Evaluate the circuit and return one expectation value per observable.

        It follows the `CompiledCircuit` contract: the result has shape `(n_obs,)`
        when `weights` and `inputs` are both 1-D, and `(B, n_obs)` otherwise.

        Args:
            weights (np.ndarray): The parameter vector: a 1-D array for one sample,
                or a 2-D array with a leading batch axis.
            inputs (np.ndarray): The input features, with the same 1-D or 2-D
                shapes as `weights`.

        Returns:
            One expectation value per observable. With `shots` set, they are
                estimated from the counts of one circuit for each measurement
                group, and they carry the shot noise.
        """
        return batch_call(self._run_one, weights, inputs)

    def records(self, weights: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        """Run the circuit once with `shots` shots and return the classical bits
        that its `Measure` gates wrote in each shot.

        Args:
            weights (np.ndarray): A 1-D parameter vector.
            inputs (np.ndarray): A 1-D vector of input features.

        Returns:
            The bits, of shape `(shots, n_bits)`: column `k` is classical bit `k`.

        Raises:
            ValueError: If the configuration has `shots=None`, or the circuit has
                no `Measure`.
        """
        if self._config.shots is None or not self._n_clbits:
            raise ValueError(
                "records() needs shots and a circuit with Measure gates; got "
                f"shots={self._config.shots} and {self._n_clbits} classical bits"
            )
        circuit = self._base.assign_parameters(
            self._binding(np.asarray(weights), np.asarray(inputs))
        )
        options = {"shots": self._config.shots, "memory": True}
        if self._seeds is not None:
            options["seed_simulator"] = int(self._seeds.integers(2**31 - 1))
        memory = self._sim.run(circuit, **options).result().get_memory(0)
        return _records_from_memory(memory, self._n_clbits)

    def sample(
        self,
        weights: np.ndarray,
        inputs: np.ndarray,
        basis: tuple[str, ...] | None = None,
    ) -> dict[str, int]:
        """Measure one sample and return the histogram.

        It runs one circuit of `shots` shots, measured in the `Z` basis on every
        qubit unless `basis` says otherwise.

        Args:
            weights (np.ndarray): A 1-D parameter vector.
            inputs (np.ndarray): A 1-D vector of input features.
            basis (tuple[str, ...] | None): One letter of `X`, `Y`, `Z` or `I` for
                each qubit. `None` measures every qubit in `Z`. Default: `None`.

        Returns:
            counts (dict[str, int]): The number of shots for each measured
                bitstring. The leftmost bit of each key is qubit `0`. The counts
                add up to `shots`.

        Raises:
            ValueError: If the configuration has `shots=None`, because a histogram
                is made of shots.
        """
        if self._config.shots is None:
            raise ValueError(
                "sample() needs shots, got shots=None: a histogram is made of "
                "shots. Use probabilities() for the exact distribution."
            )
        return self._counts([basis or ("Z",) * self._n_qubits], weights, inputs)[0]

    def _run_one(self, weights: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        if self._config.shots is not None:
            counts = self._counts([g.basis for g in self._groups], weights, inputs)
            return _sampling.expectations_from_counts(
                self._groups, counts, len(self._operators), self._n_qubits
            )
        bound = self._expval_circuit.assign_parameters(self._binding(weights, inputs))
        data = self._sim.run(bound).result().data(0)
        out = np.zeros(len(self._operators), dtype=np.float64)
        for k in range(len(self._operators)):
            out[k] = float(np.real(data[f"e{k}"]))
        return out

    def statevector(
        self, weights: np.ndarray, inputs: np.ndarray, initial_state=None
    ) -> np.ndarray:
        r"""Return the full complex statevector after the circuit.

        In the result, qubit 0 is the most significant bit. When `inputs` is 2-D,
        the method loops over its rows and returns an array of shape
        `(B, 2**n_qubits)`. `initial_state`, in the same order as the result, is
        loaded with the Aer `set_statevector` instruction.

        Args:
            weights (np.ndarray): The parameter vector, which must be 1-D.
            inputs (np.ndarray): The input features: a 1-D array for one sample, or
                a 2-D array with a leading batch axis.
            initial_state (np.ndarray | None): The state to evolve from instead of
                \(|0 \cdots 0\rangle\). Default: `None`.

        Returns:
            The statevector, of shape `(2**n_qubits,)`, or `(B, 2**n_qubits)` for
                a batch.

        Raises:
            NotImplementedError: If the configuration sets `shots`.
        """
        if self._config.shots is not None:
            raise NotImplementedError(
                "statevector() requires analytic mode (shots=None); with shots, "
                "use run() or sample()."
            )
        weights = np.asarray(weights, dtype=np.float64)
        inputs = np.asarray(inputs, dtype=np.float64)
        if weights.ndim == 1 and inputs.ndim == 2:
            batch = inputs.shape[0]
            init = (
                None
                if initial_state is None
                else validate_initial_state(initial_state, self._n_qubits, batch=batch)
            )
            return np.stack(
                [
                    self._statevector_one(weights, row, None if init is None else init[i])
                    for i, row in enumerate(inputs)
                ]
            )
        init = (
            None
            if initial_state is None
            else validate_initial_state(initial_state, self._n_qubits)
        )
        return self._statevector_one(weights, inputs, init)

    def _statevector_one(self, weights, inputs, init_flat) -> np.ndarray:
        if init_flat is None:
            circ = self._sv_circuit
        else:
            from qiskit import QuantumCircuit

            circ = QuantumCircuit(self._n_qubits)
            circ.set_statevector(
                self._swap_endianness(np.asarray(init_flat, dtype=np.complex128))
            )
            circ = circ.compose(self._sv_circuit)
        bound = circ.assign_parameters(self._binding(weights, inputs))
        sv = np.asarray(
            self._sim.run(bound).result().data(0)["statevector"], dtype=np.complex128
        )
        return self._swap_endianness(sv)

    def probabilities(self, weights: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        r"""Return the measurement distribution over all \(2^n\) basis states.

        Without `shots` it is the exact distribution of the simulated statevector.
        With `shots` it is estimated from the counts of one `sample()`, and the
        basis states that no shot measured get a probability of exactly `0`. It is
        limited to `_sampling.MAX_DENSE_QUBITS` qubits in that case. Qubit 0 is the
        most significant bit.

        Args:
            weights (np.ndarray): A 1-D parameter vector.
            inputs (np.ndarray): A 1-D vector of input features.

        Returns:
            probabilities (np.ndarray): An array of shape `(2**n_qubits,)` whose
                entries add up to `1`.
        """
        weights = np.asarray(weights, dtype=np.float64)
        inputs = np.asarray(inputs, dtype=np.float64)
        if self._config.shots is not None:
            return _sampling.probabilities_from_counts(
                self.sample(weights, inputs), self._n_qubits
            )
        return np.abs(self._statevector_one(weights, inputs, None)) ** 2

    def zero_state_probability(self, weights: np.ndarray, inputs: np.ndarray) -> float:
        r"""Return the probability of the all-zeros state for one sample.

        It is the all-zeros entry of `probabilities`, or with `shots` the fraction of
        shots that give all zeros. It is the basic operation of fidelity kernels.

        Args:
            weights (np.ndarray): The parameter vector, which must be 1-D.
            inputs (np.ndarray): The input features of one sample, which must be
                1-D.

        Returns:
            The probability, a float in \([0, 1]\).
        """
        weights = np.asarray(weights, dtype=np.float64)
        inputs = np.asarray(inputs, dtype=np.float64)
        if self._config.shots is not None:
            counts = self._counts([("Z",) * self._n_qubits], weights, inputs)[0]
            return counts.get("0" * self._n_qubits, 0) / self._config.shots
        return float(self.probabilities(weights, inputs)[0])


class QiskitAerDensityCompiled(QiskitAerCompiled):
    """A circuit prepared for the Aer density-matrix method.

    It reads the state as a density matrix, with `density_matrix()`, and has no
    `statevector()`, because a noisy state is not pure. This class is internal. It
    is built by `QiskitAerBackend.compile()` when the configuration has
    `method="density_matrix"`, and it is never constructed directly.
    """

    statevector = None

    def _reverse_qubits(self, rho: np.ndarray) -> np.ndarray:
        """Convert a density matrix between qubit-0-LSB (Aer) and qubit-0-MSB order.

        Reversing the qubit order of the rows and the columns is its own inverse.
        """
        p = _bit_reversal_perm(self._n_qubits)
        return rho[np.ix_(p, p)]

    def density_matrix(
        self, weights: np.ndarray, inputs: np.ndarray, initial_state=None
    ) -> np.ndarray:
        r"""Return the density matrix after the circuit, with the noise of the config.

        In the result, qubit 0 is the most significant bit of the row and column
        indices. When `inputs` is 2-D, its rows run as one Aer job and the method
        returns an array of shape `(B, 2**n_qubits, 2**n_qubits)`. `initial_state`, in the same
        order as the result, is loaded with the Aer `set_density_matrix`
        instruction.

        Args:
            weights (np.ndarray): The parameter vector, which must be 1-D.
            inputs (np.ndarray): The input features: a 1-D array for one sample, or
                a 2-D array with a leading batch axis.
            initial_state (np.ndarray | None): The density matrix to evolve from,
                \(|0 \cdots 0\rangle\langle 0 \cdots 0|\) by default, or one for each row
                of a batch.
                Default: `None`.

        Returns:
            The density matrix, of shape `(2**n_qubits, 2**n_qubits)`, or
                `(B, 2**n_qubits, 2**n_qubits)` for a batch.

        Raises:
            NotImplementedError: If the configuration sets `shots`.
            ValueError: If `initial_state` has the wrong shape, or Aer rejects it as
                a density matrix (not Hermitian, not positive, or trace not 1).
        """
        if self._config.shots is not None:
            raise NotImplementedError(
                "density_matrix() requires analytic mode (shots=None); with shots, "
                "use run() or sample()."
            )
        weights = np.asarray(weights, dtype=np.float64)
        inputs = np.asarray(inputs, dtype=np.float64)
        if weights.ndim == 1 and inputs.ndim == 2:
            batch = inputs.shape[0]
            init = (
                None
                if initial_state is None
                else _validate_density(initial_state, self._n_qubits, batch)
            )
            circuits = [
                self._density_circuit(weights, row, None if init is None else init[i])
                for i, row in enumerate(inputs)
            ]
            return np.stack(self._run_density(circuits))
        init = (
            None
            if initial_state is None
            else _validate_density(initial_state, self._n_qubits)
        )
        return self._density_one(weights, inputs, init)

    def _density_circuit(self, weights, inputs, init):
        """The bound circuit that saves the density matrix, from `init` if given."""
        circ = self._dm_circuit
        if init is not None:
            from qiskit import QuantumCircuit

            circ = QuantumCircuit(self._n_qubits)
            circ.set_density_matrix(self._reverse_qubits(init))
            circ = circ.compose(self._dm_circuit)
        return circ.assign_parameters(self._binding(weights, inputs))

    def _run_density(self, circuits) -> list[np.ndarray]:
        """Run `circuits` as one Aer job: one job per row costs about ten times more.

        Each result is made Hermitian and divided by its trace. A reservoir carries
        the state from step to step, so a small loss of trace at every step would add
        up and, after enough steps, fail the trace check of the next
        `initial_state`. The device path removes the cause, Aer's pruning of error
        terms (see `_restricted_noise`); the normalisation guards against round-off.
        """
        result = self._sim.run(circuits).result()
        states = []
        for i in range(len(circuits)):
            rho = np.asarray(result.data(i)["rho"], dtype=np.complex128)
            rho = (rho + rho.conj().T) / 2
            states.append(self._reverse_qubits(rho / np.trace(rho).real))
        return states

    def _density_one(self, weights, inputs, init) -> np.ndarray:
        return self._run_density([self._density_circuit(weights, inputs, init)])[0]

    def probabilities(self, weights: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        r"""Return the measurement distribution over all \(2^n\) basis states.

        Without `shots` it is the diagonal of the density matrix. With `shots` it is
        estimated from the counts, as for the other methods. Qubit 0 is the most
        significant bit.

        Args:
            weights (np.ndarray): A 1-D parameter vector.
            inputs (np.ndarray): A 1-D vector of input features.

        Returns:
            probabilities (np.ndarray): An array of shape `(2**n_qubits,)` whose
                entries add up to `1`.
        """
        if self._config.shots is not None:
            return super().probabilities(weights, inputs)
        rho = self._density_one(
            np.asarray(weights, dtype=np.float64),
            np.asarray(inputs, dtype=np.float64),
            None,
        )
        return np.clip(np.diag(rho).real, 0.0, None)


_DEVICE_QUBITS = 12  # the widest density matrix of the device path: 4**12 entries


def _device_noise_model(device):
    """The noise model that `device` simulates with, else the one of its target.

    The IQM fake devices hold theirs in `noise_model`. IBM's fake devices build
    theirs from the properties they ship, which differ slightly from those of
    their target; the same builder keeps the density matrix equal to their shots.
    """
    from qiskit_aer.noise import NoiseModel

    own = getattr(device, "noise_model", None)
    if own is not None:
        return own
    build = getattr(device, "_get_noise_model_from_backend_v2", None)
    return build() if build is not None else NoiseModel.from_backend(device)


def _restricted_noise(noise_model, positions: Sequence[int]):
    """`noise_model` on the physical qubits `positions`, renumbered `0..k-1`.

    Each quantum error goes in as one Kraus channel. Aer drops the terms of a
    `QuantumError` whose probability is below `1e-10`; the errors of FakeFez hold
    up to 60 such terms out of 144, which lose about `1e-9` of the trace per gate.
    A single Kraus channel has nothing to drop, and keeps the channel exact.

    The basis gates are those of `noise_model`, which are the device's, so Aer
    rejects a gate the device does not have. A `RelaxationNoisePass`, the noise of
    `delay`, is carried over with the times of the kept qubits.
    """
    from qiskit.quantum_info import Kraus
    from qiskit_aer.noise import NoiseModel, QuantumError
    from qiskit_aer.noise.passes import RelaxationNoisePass

    local = {q: i for i, q in enumerate(positions)}
    restricted = NoiseModel(basis_gates=noise_model.basis_gates)

    def exact(error):
        return QuantumError(Kraus(error))

    # NoiseModel has no public getter for its errors: `to_dict()` serialises them,
    # and `from_dict()`, the way back, is deprecated. The errors are read from its
    # tables instead.
    for name, error in noise_model._default_quantum_errors.items():
        restricted.add_all_qubit_quantum_error(exact(error), name, warnings=False)
    for name, table in noise_model._local_quantum_errors.items():
        for qubits, error in table.items():
            if all(q in local for q in qubits):
                mapped = [local[q] for q in qubits]
                restricted.add_quantum_error(exact(error), name, mapped, warnings=False)
    if noise_model._default_readout_error is not None:
        restricted.add_all_qubit_readout_error(
            noise_model._default_readout_error, warnings=False
        )
    for qubits, error in noise_model._local_readout_errors.items():
        if all(q in local for q in qubits):
            mapped = [local[q] for q in qubits]
            restricted.add_readout_error(error, mapped, warnings=False)
    for noise_pass in noise_model._custom_noise_passes:
        if type(noise_pass) is RelaxationNoisePass and noise_pass._target is None:
            kept = list(positions)
            restricted._custom_noise_passes.append(
                RelaxationNoisePass(
                    t1s=noise_pass._t1s[kept].tolist(),
                    t2s=noise_pass._t2s[kept].tolist(),
                    dt=noise_pass._dt,
                    op_types=noise_pass._ops,
                    excited_state_populations=noise_pass._p1s[kept].tolist(),
                )
            )
        else:
            warnings.warn(
                f"the noise pass {type(noise_pass).__name__} of the device's noise "
                "model is not carried over to its qubits, and its noise is left out",
                UserWarning,
                stacklevel=3,
            )
    return restricted


def _readout_factors(noise_model, physical: Sequence[int]) -> np.ndarray:
    """`(a, c)` for each qubit, with `E[(-1)**m | b] = a + c (-1)**b` its readout.

    `m` is the measured bit and `b` the bit before the readout, so
    `a = P(0|1) - P(1|0)` and `c = 1 - P(0|1) - P(1|0)`. A qubit without a readout
    error gives `(0, 1)`. A readout error on several qubits at once does not factor
    this way: it is left out, with a warning.
    """
    factors = np.tile([0.0, 1.0], (len(physical), 1))
    where = {q: i for i, q in enumerate(physical)}
    for error in noise_model.to_dict()["errors"]:
        if error["type"] != "roerror":
            continue
        # Rows: the prepared bit; columns: the measured one.
        probabilities = np.asarray(error["probabilities"], dtype=float)
        if probabilities.shape != (2, 2):
            on = error.get("gate_qubits")
            if on is None or any(q in where for g in on for q in g):
                warnings.warn(
                    "a readout error on several qubits at once is left out of the "
                    "expectation values and probabilities; only one-qubit readout "
                    "errors are applied",
                    UserWarning,
                    stacklevel=3,
                )
            continue
        for qubits in error.get("gate_qubits") or [[q] for q in physical]:
            if len(qubits) == 1 and qubits[0] in where:
                wrong_one, wrong_zero = probabilities[0, 1], probabilities[1, 0]
                factors[where[qubits[0]]] = (
                    wrong_zero - wrong_one,
                    1.0 - wrong_zero - wrong_one,
                )
    return factors


class QiskitAerDeviceCompiled(QiskitAerDensityCompiled):
    """A circuit prepared for the density matrix of a device, with its noise.

    The logical circuit is transpiled to `config.backend_instance`, which places the
    logical qubits on physical ones and may leave them on others at the end, after
    the routing. The transpiled circuit is moved onto the physical qubits it
    touches, and runs there with the device's noise model. `density_matrix()` takes
    and returns the state of the logical qubits, in the library's order: a start
    state goes on the initial qubits, with the others in `|0⟩`, and the result is
    the reduced state of the final ones. The expectation values add the readout
    errors of the final qubits. This class is internal, built by
    `QiskitAerBackend.compile()` for a configuration with `backend_instance`.

    Attributes:
        transpiled: The circuit transpiled to the device, on all its qubits.
        physical_qubits: The physical qubit that holds each logical qubit at the
            end, which the readout errors are those of.
    """

    def __init__(
        self,
        circuit: CircuitSpec,
        observables: Sequence[Observable],
        config: QiskitAerConfig,
        seeds: np.random.Generator | None = None,
    ):
        """Transpile the circuit to the device and move it onto the qubits it uses.

        Args:
            circuit (CircuitSpec): The circuit to prepare.
            observables (Sequence[Observable]): The observables that this handle
                measures.
            config (QiskitAerConfig): The device settings, with `backend_instance`.
            seeds (np.random.Generator | None): Unused: the path has no shots.
                Default: `None`.

        Raises:
            ValueError: If the transpiled circuit uses more than 12 qubits.
        """
        super().__init__(circuit, observables, config, seeds)
        from qiskit import QuantumCircuit, transpile
        from qiskit_aer import AerSimulator

        self._observables = list(observables)
        n = self._n_qubits
        device = config.backend_instance
        # IQM's default scheduling drops the last RZ gates, which a Z measurement
        # does not see but the carried state does; its exact variant keeps them.
        default = getattr(device, "get_scheduling_stage_plugin", lambda: None)()
        iqm = default == "iqm_default_scheduling"
        exact = "move_routing_exact_global_phase" if iqm else None
        placed = transpile(
            self._base,
            backend=device,
            optimization_level=config.optimization_level,
            seed_transpiler=config.seed_transpiler,
            scheduling_method=exact,
        )
        # `qubits.index`, not `find_bit`, which IQM's passes leave stale.
        touched = {placed.qubits.index(q) for i in placed.data for q in i.qubits}
        layout = placed.layout
        initial = list(layout.initial_index_layout()[:n]) if layout else list(range(n))
        final = list(layout.final_index_layout()) if layout else initial
        positions = sorted(touched | set(initial) | set(final))
        if len(positions) > _DEVICE_QUBITS:
            raise ValueError(
                f"the circuit runs on {len(positions)} qubits of "
                f"{getattr(device, 'name', 'the device')} after the transpilation, "
                f"and the density matrix holds at most {_DEVICE_QUBITS}; use fewer "
                f"qubits, or another seed_transpiler or optimization_level"
            )
        local = {q: i for i, q in enumerate(positions)}
        compact = QuantumCircuit(len(positions))
        for instruction in placed.data:
            if instruction.operation.name in ("barrier", "measure"):
                continue
            qubits = [local[placed.qubits.index(q)] for q in instruction.qubits]
            compact.append(instruction.operation, qubits)
        self._width = len(positions)
        self._initial = [local[q] for q in initial]
        self._final = [local[q] for q in final]
        self.physical_qubits = tuple(final)
        self.transpiled = placed
        noise = _device_noise_model(device)
        self._sim = AerSimulator(
            method="density_matrix", noise_model=_restricted_noise(noise, positions)
        )
        self._readout = _readout_factors(noise, final)
        self._present_parameters = set(compact.parameters)
        saved = compact.copy()
        saved.save_density_matrix(qubits=self._final, label="rho")
        self._dm_circuit = saved

    def _embedded(self, rho: np.ndarray) -> np.ndarray:
        """The logical state `rho` on the initial qubits, the others in `|0⟩`, in
        Aer's order (qubit `0` the least significant bit)."""
        n, k = self._n_qubits, self._width
        zero = np.zeros((1 << (k - n),) * 2, dtype=np.complex128)
        zero[0, 0] = 1.0
        full = np.kron(rho, zero).reshape((2,) * (2 * k))
        # Axis `j` of `full` is logical qubit `j` for `j < n`, then the others.
        others = iter(range(n, k))
        held = {q: j for j, q in enumerate(self._initial)}
        source = [held[q] if q in held else next(others) for q in range(k)]
        order = source[::-1]  # Aer's order: compact qubit k-1 first
        axes = order + [k + s for s in order]
        return full.transpose(axes).reshape(1 << k, 1 << k)

    def _density_circuit(self, weights, inputs, init):
        """The bound circuit on the device's qubits, from `init` on the initial ones."""
        circ = self._dm_circuit
        if init is not None:
            from qiskit import QuantumCircuit

            circ = QuantumCircuit(self._width)
            circ.set_density_matrix(self._embedded(init))
            circ = circ.compose(self._dm_circuit)
        return circ.assign_parameters(self._binding(weights, inputs))

    def density_features(self, rho: np.ndarray) -> np.ndarray:
        """Return the measured value of each observable in the states `rho`.

        Each qubit of a Pauli term reads `a + c P` instead of `P` (see
        `_readout_factors`), so a term on the qubits `S` gives the sum, over the
        subsets `T` of `S`, of the value of its letters on `T` times `c` on `T` and
        `a` on the rest of `S`.

        Args:
            rho (np.ndarray): Density matrices of the logical qubits, of shape
                `(B, 2**n_qubits, 2**n_qubits)`.

        Returns:
            An array of shape `(B, n_observables)`.
        """
        from itertools import combinations

        from .numpy_backend import _pauli_trace

        rho = np.asarray(rho, dtype=np.complex128)
        n, columns = self._n_qubits, []
        for observable in self._observables:
            total = np.zeros(len(rho))
            for term in observable.terms:
                letters = term.paulis
                for size in range(len(letters) + 1):
                    for kept in combinations(range(len(letters)), size):
                        weight = term.coeff
                        for i, (_, q) in enumerate(letters):
                            weight *= self._readout[q][1 if i in kept else 0]
                        if weight == 0:
                            continue
                        if not kept:
                            total = total + weight
                            continue
                        part = PauliTerm(1.0, tuple(letters[i] for i in kept))
                        total = total + weight * _pauli_trace(rho, part, n)
            columns.append(total)
        return np.stack(columns, axis=1)

    def _run_one(self, weights: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        rho = self._density_one(
            np.asarray(weights, dtype=np.float64),
            np.asarray(inputs, dtype=np.float64),
            None,
        )
        return self.density_features(rho[None])[0]

    def probabilities(self, weights: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        """Return the measured distribution over all `2**n_qubits` basis states.

        It is the diagonal of the density matrix, with the readout errors of the
        final qubits. Qubit 0 is the most significant bit.

        Args:
            weights (np.ndarray): A 1-D parameter vector.
            inputs (np.ndarray): A 1-D vector of input features.

        Returns:
            probabilities (np.ndarray): An array of shape `(2**n_qubits,)` whose
                entries add up to `1`.
        """
        n = self._n_qubits
        p = super().probabilities(weights, inputs).reshape((2,) * n)
        for q, (a, c) in enumerate(self._readout):
            wrong_zero, wrong_one = (1 - c + a) / 2, (1 - c - a) / 2
            confusion = np.array(
                [[1 - wrong_one, wrong_zero], [wrong_one, 1 - wrong_zero]]
            )
            p = np.moveaxis(np.tensordot(confusion, p, axes=(1, q)), 0, q)
        return p.reshape(-1)


class QiskitAerBackend:
    """The provider for Qiskit Aer.

    It is registered as `"qiskit-aer"` for the statevector method and as
    `"qiskit-aer-mps"` for the matrix product state method. The density-matrix
    method is named `"qiskit-aer-dm"`, and a configuration selects it.

    This class is internal. Select the backend with `provider="qiskit-aer"` or by
    passing a
    [`QiskitAerConfig`][eigenkit.core.backends.qiskit_aer_backend.QiskitAerConfig],
    instead of constructing this class.
    """

    gradient_method = "parameter_shift"

    def __init__(self, config: QiskitAerConfig | None = None, name: str | None = None):
        """Build the backend from a device configuration.

        Args:
            config (QiskitAerConfig | None): The device settings. `None` uses
                `QiskitAerConfig()`.
            name (str | None): The registry name, used in error messages. `None`
                gives `"qiskit-aer-mps"` for the matrix product state method,
                `"qiskit-aer-dm"` for the density-matrix method and `"qiskit-aer"`
                otherwise.
        """
        self.config = config or QiskitAerConfig()
        # One generator for every circuit this backend compiles, so each shot run
        # gets a fresh seed, also when a policy compiles new circuits per call.
        seed = self.config.seed_simulator
        self._seeds = None if seed is None else np.random.default_rng(seed)
        # default id tracks the method so qiskit-aer vs qiskit-aer-mps are self-describing
        self.name = name or {
            "matrix_product_state": "qiskit-aer-mps",
            "density_matrix": "qiskit-aer-dm",
        }.get(self.config.method, "qiskit-aer")

    @property
    def capabilities(self) -> Capabilities:
        r"""Return what this backend supports.

        It supports every gate and `Barrier`, and `Reset` with the density-matrix
        method or with
        `shots` (on the statevector method an exact value would follow one random
        outcome of the reset); with `backend_instance`, `Reset` only if the device
        runs one. It supports `Channel` with the density-matrix method, and with the
        statevector method and `shots`, where each shot follows one Kraus branch. It
        refuses `Channel` with `backend_instance`, because a Kraus instruction does
        not survive the transpilation to a device, and with the matrix product state
        method, whose shots are wrong for a Kraus channel on qubits that are not
        adjacent. It supports shots when the configuration sets
        `shots`. It does not batch, and it declares no limit on the number of qubits,
        although the density-matrix method needs \(16 \cdot 4^n\) bytes for \(n\) qubits
        and Aer refuses a circuit that does not fit. The adjoint of
        `AmplitudeEncoding` is excluded, because the Qiskit gate translation does not
        implement it. See
        [`Capabilities`][eigenkit.core.provider.Capabilities].
        """
        reset = self.config.method == "density_matrix" or self.config.shots is not None
        device = self.config.backend_instance
        if device is not None:
            reset = "reset" in device.target.operation_names
        channel = device is None and (
            self.config.method == "density_matrix"
            or (self.config.method == "statevector" and self.config.shots is not None)
        )
        # records() returns the bits of every shot; a device copy has no records.
        measure = device is None and self.config.shots is not None
        return Capabilities(
            supported_gates=ALL_GATES
            | ({"Reset"} if reset else set())
            | ({"Channel"} if channel else set())
            | ({"Measure"} if measure else set())
            | {"Barrier"},
            supports_batching=False,
            supports_shots=self.config.shots is not None,
            max_qubits=None,
            supported_adjoint_gates=ALL_GATES - frozenset({"AmplitudeEncoding"}),
        )

    def compile(
        self,
        circuit: CircuitSpec,
        observables: Sequence[Observable],
    ) -> QiskitAerCompiled:
        """Prepare `circuit` for repeated evaluation of `observables`.

        It is called once per `Circuit`, and the handle is reused for every call, so
        the expensive work is done here.

        Args:
            circuit (CircuitSpec): The circuit to prepare.
            observables (Sequence[Observable]): The observables that the handle
                measures.

        Returns:
            A `QiskitAerCompiled` handle, a `QiskitAerDensityCompiled` one for the
                density-matrix method, or a `QiskitAerDeviceCompiled` one with
                `backend_instance`.
        """
        if self.config.backend_instance is not None:
            compiled = QiskitAerDeviceCompiled
        elif self.config.method == "density_matrix":
            compiled = QiskitAerDensityCompiled
        else:
            compiled = QiskitAerCompiled
        return compiled(circuit, observables, self.config, self._seeds)
