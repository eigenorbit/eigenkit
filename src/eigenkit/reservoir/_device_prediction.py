"""The click rates that a device would give a weak readout, from its noise model."""

from __future__ import annotations

import hashlib
import io
import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from eigenkit.core.circuit import Circuit
from eigenkit.core.input_maps import apply_input_maps
from eigenkit.core.ir import CircuitSpec

from ._records import _check_readout, _series, _series_spec
from .weak import WeakReadout


@dataclass(frozen=True)
class DeviceClickRates:
    """The click rates of [`device_click_rates()`][eigenkit.reservoir.device_click_rates]
    and what they were computed with.

    Attributes:
        features: The click rates, of shape `(n_steps, n_features)`, in the order of
            the features of the readout.
        versions: The versions of the packages that compiled and simulated the
            circuits. The compilation of a circuit to a device changes from one
            version of Qiskit to the next, and with it the noisy click rates.
        circuits: For each measurement basis, the SHA-256 of the compiled circuit:
            every instruction, its physical qubits and its parameters to 10 digits.
            Two runs with the same digest ran the same circuit.
        physical_qubits: The physical qubit of each logical one at the end of the
            circuit of the last basis, the circuit's qubits first and then the
            ancillas. It is `layout` unless the compiler moved qubits to route
            the gates.
        compiled: For each measurement basis, the compiled circuit itself, a
            `qiskit.QuantumCircuit` with its measurements, before they become
            idle periods. `to_qpy()` saves them.
    """

    features: np.ndarray
    versions: dict = field(default_factory=dict)
    circuits: dict = field(default_factory=dict)
    physical_qubits: tuple = ()
    compiled: dict = field(default_factory=dict, repr=False)

    def to_qpy(self) -> bytes:
        """The compiled circuits in one QPY file, in the order of the bases.

        `qiskit.qpy.load(io.BytesIO(data))` reads them back, and
        `device_click_rates(..., compiled=dict(zip(bases, circuits)))` predicts
        their clicks again.

        Returns:
            The contents of the QPY file.
        """
        return _qpy_bytes(self.compiled.values())


def _qpy_bytes(circuits) -> bytes:
    """The circuits in one QPY file."""
    from qiskit import qpy

    buffer = io.BytesIO()
    qpy.dump(list(circuits), buffer)
    return buffer.getvalue()


def _bit_qubits(compiled) -> dict[int, int]:
    """The physical qubit that each classical bit of a compiled circuit measures."""
    out = {}
    for instruction in compiled.data:
        if instruction.operation.name == "measure":
            bit = compiled.find_bit(instruction.clbits[0]).index
            out[bit] = compiled.find_bit(instruction.qubits[0]).index
    return out


def _versions() -> dict:
    import importlib.metadata as metadata

    out = {}
    for name in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def _digest(compiled) -> str:
    """A SHA-256 of a compiled circuit: every instruction, its physical qubits and
    its parameters to 10 digits."""
    rows = []
    for instruction in compiled.data:
        qubits = [compiled.find_bit(q).index for q in instruction.qubits]
        params = []
        for p in instruction.operation.params:
            try:
                params.append(round(float(p), 10))
            except (TypeError, ValueError):
                params.append(str(p))
        rows.append((instruction.operation.name, qubits, params))
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _readout_matrix(noise_model, qubit: int, given: Mapping | None) -> np.ndarray:
    """`A[measured, prepared]` of `qubit`: from `given` as `(P(1|0), P(0|1))`, else
    the one-qubit readout error of `noise_model` on it, else the identity."""
    if given is not None and qubit in given:
        p10, p01 = given[qubit]
        return np.array([[1 - p10, p01], [p10, 1 - p01]])
    # NoiseModel has no public getter for its readout errors, and `to_dict()`
    # serialises every error of the device on each call. They are read from its
    # tables instead, as `_restricted_noise` of the Aer backend does.
    errors = [(None, noise_model._default_readout_error)]
    errors += list(noise_model._local_readout_errors.items())
    local = default = None
    for on, error in errors:
        if error is None:
            continue
        probabilities = np.asarray(error.probabilities, dtype=float)
        if probabilities.shape != (2, 2):
            if on is None or qubit in on:
                warnings.warn(
                    "a readout error on several qubits at once is left out of the "
                    "click rates; only one-qubit readout errors are applied",
                    UserWarning,
                    stacklevel=4,
                )
            continue
        if on is None:
            default = probabilities
        elif tuple(on) == (qubit,):
            local = probabilities
    # The qubit's own error before the one for every qubit. Rows: the prepared bit;
    # columns: the measured one.
    found = local if local is not None else default
    return np.eye(2) if found is None else found.T


def _noise_on(noise_model, qubits: set[int]):
    """`noise_model` with only the errors that act on `qubits`, on the same qubits.

    Aer copies the whole noise model on every run, which takes seconds for a device
    of more than a hundred qubits. A circuit that acts on `qubits` only meets their
    errors, and they are kept as the same objects, so the result does not change.
    """
    from qiskit_aer.noise import NoiseModel

    # NoiseModel has no public getter for its errors; they are read from its tables.
    kept = NoiseModel(basis_gates=noise_model.basis_gates)
    for name, error in noise_model._default_quantum_errors.items():
        kept.add_all_qubit_quantum_error(error, name, warnings=False)
    for name, table in noise_model._local_quantum_errors.items():
        for on, error in table.items():
            if set(on) <= qubits:
                kept.add_quantum_error(error, name, on, warnings=False)
    if noise_model._default_readout_error is not None:
        kept.add_all_qubit_readout_error(
            noise_model._default_readout_error, warnings=False
        )
    for on, error in noise_model._local_readout_errors.items():
        if set(on) <= qubits:
            kept.add_readout_error(error, on, warnings=False)
    kept._custom_noise_passes = list(noise_model._custom_noise_passes)
    return kept


def _apply_readout(prob: np.ndarray, matrices: Sequence[np.ndarray]) -> np.ndarray:
    """The joint distribution `prob` of `k` bits, Qiskit's order (bit 0 the least
    significant), after the readout error of each bit."""
    k = len(matrices)
    P = np.asarray(prob, dtype=float).reshape([2] * k)  # axis 0 is bit k - 1
    for i, A in enumerate(matrices):
        axis = k - 1 - i
        P = np.moveaxis(np.tensordot(A, P, axes=([1], [axis])), 0, axis)
    return P.reshape(-1)


def _click_rates(prob: np.ndarray, groups: Sequence[Sequence[int]], k: int) -> list:
    """For each group of bit positions, the probability that all of them are 1."""
    bits = (np.arange(2**k)[:, None] >> np.arange(k)) & 1
    return [float(prob @ np.prod(bits[:, list(g)], axis=1)) for g in groups]


def device_click_rates(
    circuit: Circuit,
    inputs: np.ndarray,
    readout: WeakReadout,
    device,
    weights: np.ndarray | None = None,
    *,
    layout: Sequence[int] | None = None,
    noise_model=None,
    readout_errors: Mapping[int, tuple[float, float]] | None = None,
    optimization_level: int = 2,
    seed_transpiler: int | None = 1,
    scheduling_method: str | None = "alap",
    compiled: Mapping[str, object] | None = None,
) -> DeviceClickRates:
    r"""The exact click rates that `device` would give a weak readout, with its noise.

    This is the prediction of a device run of
    [`record_clicks()`][eigenkit.reservoir.record_clicks] without shot noise. For
    each measurement basis, the circuit of the whole series, with its mid-circuit
    measurements and resets, is compiled to `device`, on `layout` and with a
    schedule whose idle periods are explicit, so that every qubit decays as it
    idles on the device. In the compiled circuit each step's measurements become
    idle periods of the same length, the joint probabilities of the read bits are
    saved where the barrier that ends the step stands, and the circuit runs on the
    density matrix with the noise model. The readout error of each read qubit is
    then applied to the joint probabilities, which give the click rates.

    The series starts from \(|0\cdots 0\rangle\); a long series runs in windows
    ([`window_starts()`][eigenkit.reservoir.window_starts],
    [`stitch_windows()`][eigenkit.reservoir.stitch_windows]).

    The compilation, and with it these click rates, change with the version of
    Qiskit. The result keeps the versions and a digest of each compiled circuit.

    Args:
        circuit (Circuit): The reservoir step circuit.
        inputs (np.ndarray): One input series, of shape `(n_steps,)` or
            `(n_steps, n_inputs)`.
        readout (WeakReadout): The weak readout.
        device (object): A Qiskit backend with a target, such as `FakeMarrakesh()`.
        weights (np.ndarray | None): The weights of the reservoir. Default: `None`,
            no weights.
        layout (Sequence[int] | None): The physical qubit of each logical one: the
            qubits of `circuit`, then one ancilla for each read qubit that is not
            read directly, in increasing order. Default: `None`, the
            compiler's choice.
        noise_model (object | None): The Qiskit Aer noise model. Default: `None`,
            the one the device simulates with (as for
            `QiskitAerConfig(backend_instance=...)`). A fake IBM device builds
            that one from the properties it ships with, not from its `target`:
            for a device whose target was edited, for example with a day's
            calibration, pass `NoiseModel.from_backend(device)`.
        readout_errors (Mapping[int, tuple[float, float]] | None): For some
            physical qubits, `(P(1|0), P(0|1))`, in place of the readout error of
            the noise model. Default: `None`.
        optimization_level (int): The optimisation level of the compilation.
            Default: `2`.
        seed_transpiler (int | None): The seed of the compilation. Default: `1`.
        scheduling_method (str | None): `"alap"` or `"asap"`, which make the idle
            periods explicit, or `None`, which leaves them out. Not used with
            `compiled`: a circuit with delays has explicit idle periods, and each of
            its measurements becomes one of the measurement's length. Default:
            `"alap"`.
        compiled (Mapping[str, object] | None): For each measurement basis, a
            circuit already compiled for `device`, with the values of its
            parameters: the circuits a run sent to the device
            ([`DeviceRun.compiled_circuits()`][eigenkit.reservoir.DeviceRun.compiled_circuits]),
            or those of an earlier prediction (`DeviceClickRates.compiled`). They
            are used as they are, so that the prediction is that of exactly those
            circuits: their gates already hold the inputs and weights, which then
            only give the number of steps, so pass those of the same window.
            `layout`, `optimization_level`, `seed_transpiler` and
            `scheduling_method` are not used. Default: `None`, compile the
            circuits here.

    Returns:
        The click rates and what they were computed with.

    Raises:
        TypeError: If `readout` is not a `WeakReadout`, or `readout_errors` is not
            a mapping.
        ValueError: If a subclass overrides `kraus()`, `inputs` has another shape,
            the circuit has no input qubit to reset or no hidden qubit, `layout`
            has another length, the circuit with its ancillas, or the compiled
            circuit, acts on more than 12 qubits, or `compiled` lacks a basis, has
            free parameters or another number of classical bits than the run of
            `inputs`.

    Warns:
        UserWarning: If `readout_errors` lacks a physical qubit that a step
            measures; its readout errors then come from the noise model.
    """
    from eigenkit.core.backends.qiskit_aer_backend import (
        _DEVICE_QUBITS,
        _device_noise_model,
    )

    _check_readout(readout)
    if readout_errors is not None and not isinstance(readout_errors, Mapping):
        raise TypeError(
            "readout_errors must map physical qubits to (P(1|0), P(0|1)), such as "
            f"DeviceClicks.readout_error_map(); got {type(readout_errors).__name__}"
        )
    readout._check_ancilla_route()
    x, w, input_qubits = _series(circuit, inputs, weights)
    # Checked before the noise model of the device is built, which takes seconds.
    width = _series_spec(
        circuit.spec, readout, readout.measurement_bases[0], len(x)
    ).n_qubits
    if compiled is None and layout is not None and len(layout) != width:
        raise ValueError(
            f"layout must give one physical qubit for each of the {width} qubits "
            f"(the circuit's, then the ancillas), got {len(layout)}"
        )
    if width > _DEVICE_QUBITS:
        raise ValueError(
            f"the circuit and its ancillas have {width} qubits, and the density "
            f"matrix of the prediction holds at most {_DEVICE_QUBITS}"
        )
    noise = _device_noise_model(device) if noise_model is None else noise_model
    given = None if compiled is None else dict(compiled)
    blocks, digests, kept, physical = [], {}, {}, ()
    for basis in readout.measurement_bases:
        spec = _series_spec(circuit.spec, readout, basis, len(x))
        if given is None:
            placed = _compile(
                spec,
                x,
                w,
                device,
                layout,
                optimization_level,
                seed_transpiler,
                scheduling_method,
            )
            scheduled = scheduling_method is not None
        else:
            placed = _given_circuit(given, basis, spec)
            # A given circuit has explicit idle periods if it was scheduled.
            scheduled = any(i.operation.name == "delay" for i in placed.data)
        kept[basis] = placed
        digests[basis] = _digest(placed)
        if placed.layout is not None:
            physical = tuple(placed.layout.final_index_layout()[: spec.n_qubits])
        blocks.append(
            _noisy_click_rates(
                placed,
                circuit.spec,
                readout,
                input_qubits,
                len(x),
                device,
                noise,
                scheduled,
                readout_errors,
            )
        )
    return DeviceClickRates(
        features=np.concatenate(blocks, axis=1),
        versions=_versions(),
        circuits=digests,
        physical_qubits=physical,
        compiled=kept,
    )


def _compile(
    spec: CircuitSpec,
    x: np.ndarray,
    w: np.ndarray,
    device,
    layout: Sequence[int] | None,
    optimization_level: int,
    seed_transpiler: int | None,
    scheduling_method: str | None,
):
    """The series circuit `spec` with the inputs `x` and weights `w`, compiled to
    `device`."""
    from qiskit import QuantumCircuit, transpile

    from eigenkit.core.backends.qiskit_backend import _apply_gate_symbolic, _n_clbits

    if layout is not None and len(layout) != spec.n_qubits:
        raise ValueError(
            f"layout must give one physical qubit for each of the "
            f"{spec.n_qubits} qubits (the circuit's, then the ancillas), got "
            f"{len(layout)}"
        )
    angles = apply_input_maps(spec, x.reshape(1, -1))[0]
    logical = QuantumCircuit(spec.n_qubits, _n_clbits(spec))
    for gate in spec.gates:
        _apply_gate_symbolic(logical, gate, list(w), list(angles))
    return transpile(
        logical,
        backend=device,
        initial_layout=None if layout is None else list(layout),
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
        scheduling_method=scheduling_method,
    )


def _given_circuit(given: Mapping, basis: str, spec: CircuitSpec):
    """The compiled circuit given for `basis`, checked against the series `spec`."""
    from eigenkit.core.backends.qiskit_backend import _n_clbits

    if basis not in given:
        raise ValueError(f"compiled has no circuit for the basis {basis!r}")
    placed = given[basis]
    if placed.parameters:
        raise ValueError(
            f"the compiled circuit of basis {basis!r} has free parameters; "
            "give it with the values it ran with"
        )
    if placed.num_clbits != _n_clbits(spec):
        raise ValueError(
            f"the compiled circuit of basis {basis!r} has {placed.num_clbits} "
            f"classical bits, and the run of these inputs {_n_clbits(spec)}"
        )
    return placed


def _noisy_click_rates(
    placed,
    step: CircuitSpec,
    readout: WeakReadout,
    input_qubits: Sequence[int],
    n_steps: int,
    device,
    noise,
    scheduled: bool,
    readout_errors: Mapping | None,
) -> np.ndarray:
    """The click rates of one compiled series circuit on the density matrix with
    `noise`, of shape `(n_steps, n_features of one basis)`."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay
    from qiskit.quantum_info import Kraus
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import QuantumError

    from eigenkit.core.backends.qiskit_aer_backend import _DEVICE_QUBITS

    n = step.n_qubits
    read = readout.read_qubits(n)
    k = len(read)
    column = {q: i for i, q in enumerate(read)}
    groups = [[column[q] for q in g] for g in readout._groups(n)]
    # A measured ancilla or input qubit is reset after, so its collapse changes
    # nothing and its measurement is only an idle period. A qubit read directly that
    # the next step does not reset is carried on, so its measurement collapses it.
    collapse = {
        i
        for i, q in enumerate(read)
        if q in readout.direct_qubits and q not in input_qubits
    }
    # The barrier that ends a step is the last of its barriers: the step circuit's
    # own come first.
    per_step = 1 + sum(gate.name == "Barrier" for gate in step.gates)
    # The outcome of a measurement, kept by the device and dropped here: |0><0|, |1><1|.
    dephase = QuantumError(Kraus([np.diag([1.0, 0.0]), np.diag([0.0, 1.0])]))
    dephase = dephase.to_instruction()
    dt = getattr(device.target, "dt", None) or getattr(device, "dt", None)
    bit_qubit = _bit_qubits(placed)
    # The qubits the circuit acts on. The schedule also pads the device's other
    # qubits with idle periods; they stay in |0>, which no decay changes, and their
    # noise is left out (a qubit whose T2 exceeds 2 T1 would be refused).
    active = {
        placed.find_bit(q).index
        for instruction in placed.data
        if instruction.operation.name not in ("delay", "barrier")
        for q in instruction.qubits
    }
    if len(active) > _DEVICE_QUBITS:
        raise ValueError(
            f"the compiled circuit acts on {len(active)} physical qubits "
            f"{sorted(active)}, and the density matrix of the prediction holds at "
            f"most {_DEVICE_QUBITS}; use fewer qubits, a layout, or another "
            "seed_transpiler or optimization_level"
        )
    probe = QuantumCircuit(*placed.qregs)
    t = barriers = 0
    for instruction in placed.data:
        name = instruction.operation.name
        qubits = [placed.find_bit(q).index for q in instruction.qubits]
        if name == "delay" and qubits[0] not in active:
            continue
        if name == "barrier":
            barriers += 1
            if barriers % per_step == 0:
                saved = [bit_qubit[t * k + i] for i in range(k)]
                probe.save_probabilities(saved, label=f"p{t}")
                t += 1
        elif name == "measure":
            bit = placed.find_bit(instruction.clbits[0]).index
            if bit % k in collapse:
                probe.append(dephase, [probe.qubits[qubits[0]]])
            duration = device.target["measure"][(qubits[0],)].duration
            if scheduled and duration and dt:
                probe.append(Delay(int(round(duration / dt)), unit="dt"), [qubits[0]])
        else:
            probe.append(instruction.operation, [probe.qubits[q] for q in qubits])
    simulator = AerSimulator(
        method="density_matrix", noise_model=_noise_on(noise, active)
    )
    data = simulator.run(probe, shots=1).result().data()
    # Routing can move a read qubit to another physical qubit from one step to the
    # next, so each step takes the readout errors of the qubits it measures.
    step_qubits = [[bit_qubit[s * k + i] for i in range(k)] for s in range(n_steps)]
    if readout_errors is not None:
        missing = sorted({q for qs in step_qubits for q in qs} - set(readout_errors))
        if missing:
            warnings.warn(
                f"readout_errors has no entry for the physical qubits {missing}, "
                "which some steps measure; their readout errors come from the noise "
                "model of the device",
                UserWarning,
                stacklevel=3,
            )
    matrix = {
        q: _readout_matrix(noise, q, readout_errors)
        for q in {q for qs in step_qubits for q in qs}
    }
    return np.array(
        [
            _click_rates(
                _apply_readout(data[f"p{s}"], [matrix[q] for q in step_qubits[s]]),
                groups,
                k,
            )
            for s in range(n_steps)
        ]
    )
