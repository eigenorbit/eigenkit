"""Reservoirs on a density matrix: Aer's density-matrix method and the NumPy simulator.

The references are the NumPy input-reset map of `qrc_reference.py`, the statevector
path of the drivers, fresh qubits for the `Reset` of a rolling window, and, for the
device noise, FakeFez with shots. The default `Rolling()` carries the density matrix
in one pass on both simulators. The cases on NumPy run without qiskit-aer.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from qrc_reference import input_reset_reference, pauli, random_unitary

from eigenkit.configs import Encoding, NumpyConfig
from eigenkit.core import Noise
from eigenkit.core.blocks import QubitUnitary, assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.observables import from_string
from eigenkit.reservoir import (
    RandomGates,
    Rolling,
    expectation_features,
    fading_memory,
    input_separability,
    measure_reservoir,
    run_reservoir,
)
from eigenkit.reservoir.driver import _rolling_jobs, _window_spec


TEXTS = ["Z0", "Z1", "X1 X2", "Y0 Z2", "0.7 X0 Y1 Z2 - 0.2 Y2"]


def _aer(noise=None):
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    return QiskitAerConfig(method="density_matrix", noise=noise)


# The density-matrix providers, by the noise they carry.
PROVIDERS = {"aer": _aer, "numpy": lambda noise=None: NumpyConfig(noise=noise)}
on_both = pytest.mark.parametrize("make", PROVIDERS.values(), ids=PROVIDERS)


@pytest.fixture
def unitary_reservoir():
    """One input qubit and two hidden ones, with the NumPy input-reset reference."""
    U = random_unitary(3, np.random.default_rng(1))
    spec = assemble([Encoding(in_features=1), QubitUnitary(U, wires=(0, 1, 2))])
    observables = [from_string(t) for t in TEXTS]
    matrices = [
        sum(
            term.coeff * pauli(3, {q: letter for letter, q in term.paulis})
            for term in obs.terms
        )
        for obs in observables
    ]

    def reference(sequences):
        return np.stack([input_reset_reference(U, s, 2, matrices) for s in sequences])

    return spec, observables, reference


@pytest.fixture
def gate_reservoir():
    block = RandomGates.preset("G3", n_qubits=3, n_gates=12).sample(random_state=1)
    return assemble([Encoding(in_features=1), block]), [from_string(t) for t in TEXTS]


class TestInputResetAgainstTheReference:
    @on_both
    def test_the_default_rolling_matches_the_numpy_map(self, unitary_reservoir, make):
        # The |0> start and an RY encoding; test_encodings_reference.py checks the
        # |+> start and Pauli encodings.
        spec, observables, reference = unitary_reservoir
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 6, 1))
        circuit = Circuit(spec, observables, make())
        features, _ = measure_reservoir(circuit, Rolling(), sequences, np.empty(0))
        np.testing.assert_allclose(features, reference(sequences), atol=1e-12, rtol=0)

    @on_both
    def test_rolling_resets_the_input_qubits_and_matches_the_numpy_map(
        self, unitary_reservoir, make
    ):
        spec, observables, reference = unitary_reservoir
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 6, 1))
        circuit = Circuit(spec, observables, make())
        policy = Rolling(window=6, input_reset=True)
        # A Reset keeps the three logical qubits, where fresh qubits would add five.
        jobs = _rolling_jobs(circuit, policy, sequences, 0)
        assert {job.spec.n_qubits for job, *_ in jobs} == {3}
        features, _ = measure_reservoir(circuit, policy, sequences, np.empty(0))
        np.testing.assert_allclose(features, reference(sequences), atol=1e-12, rtol=0)

    @on_both
    def test_the_memory_checks_agree_with_the_reference(self, make):
        # Two qubits: with the input reset, the reservoir forgets and still separates.
        U = random_unitary(2, np.random.default_rng(1))
        spec = assemble([Encoding(in_features=1), QubitUnitary(U, wires=(0, 1))])
        texts = ["Z0", "Z1", "X1"]
        circuit = Circuit(spec, [from_string(t) for t in texts], make())
        paulis = [pauli(2, {0: "Z"}), pauli(2, {1: "Z"}), pauli(2, {1: "X"})]
        series = np.random.default_rng(0).uniform(-2, 2, (14, 1))

        def carried(sequences):
            return measure_reservoir(circuit, Rolling(), sequences, np.empty(0))[0]

        def rolled(sequences):
            policy = Rolling(window=sequences.shape[1], input_reset=True)
            return measure_reservoir(circuit, policy, sequences, np.empty(0))[0]

        def reference(sequences):
            return np.stack([input_reset_reference(U, s, 1, paulis) for s in sequences])

        for check in (
            lambda f: fading_memory(f, series, steps=10),
            lambda f: input_separability(f, series),
        ):
            expected = check(reference)
            assert expected.passed
            for got in (check(carried), check(rolled)):
                assert got.passed
                assert abs(got.difference - expected.difference) < 1e-12

    @on_both
    def test_under_noise_the_reset_equals_fresh_qubits(self, gate_reservoir, make):
        # The noise follows the gates, and the reset is exact, as a fresh qubit is.
        spec, observables = gate_reservoir
        config = make(Noise(amplitude_damping=0.05, depolarizing=0.02))
        rows = np.random.default_rng(0).uniform(-2, 2, (3, 4))
        reset, fresh = (
            Circuit(_window_spec(spec, 4, True, reset=r), observables, config)(
                np.empty(0), rows
            )
            for r in (True, False)
        )
        np.testing.assert_allclose(reset, fresh, atol=1e-12, rtol=0)


class TestOnePass:
    def test_without_noise_aer_carries_the_statevector_run(self, gate_reservoir):
        # Aer's density-matrix method gives no statevector, so even without the
        # input reset the pass carries the density matrix.
        spec, observables = gate_reservoir
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 6, 1))
        policy = Rolling(input_reset=False)
        exact = run_reservoir(
            Circuit(spec, observables, "numpy"),
            policy,
            sequences,
            np.empty(0),
            start_state="plus",
        )
        features, _ = measure_reservoir(
            Circuit(spec, observables, _aer()),
            policy,
            sequences,
            np.empty(0),
            start_state="plus",
        )
        np.testing.assert_allclose(
            features, expectation_features(exact, TEXTS), atol=1e-12, rtol=0
        )

    @pytest.mark.parametrize(
        "provider, noise, why",
        [
            ("aer", None, "gives no statevector"),
            ("numpy", Noise(depolarizing=1e-3), "has noise, so its state is a density"),
        ],
    )
    def test_run_reservoir_points_to_measure_reservoir(
        self, gate_reservoir, provider, noise, why
    ):
        spec, observables = gate_reservoir
        circuit = Circuit(spec, observables, PROVIDERS[provider](noise))
        policy = Rolling(input_reset=False)
        with pytest.raises(NotImplementedError, match=f"{why}.*Use measure_reservoir"):
            run_reservoir(circuit, policy, np.zeros((1, 2, 1)), np.empty(0))


def _z_strings(probabilities):
    """The value of every non-empty Z string, over the bits of the basis index."""
    n_bits = int(np.log2(len(probabilities)))
    index = np.arange(len(probabilities))
    parity = np.array(
        [
            [bin(i & subset).count("1") % 2 for i in index]
            for subset in range(1, 2**n_bits)
        ]
    )
    return (1 - 2 * parity) @ probabilities


def _read_out(probabilities, assignment):
    """Apply the assignment matrix of each measured bit (bit 0 is the last axis)."""
    n_bits = len(assignment)
    tensor = probabilities.reshape((2,) * n_bits)
    for bit, matrix in enumerate(assignment):
        axis = n_bits - 1 - bit
        mixed = np.tensordot(matrix.T, tensor, axes=([1], [axis]))
        tensor = np.moveaxis(mixed, 0, axis)
    return tensor.reshape(-1)


@pytest.mark.slow
def test_fakefez_shots_agree_with_the_density_matrix_under_the_device_noise():
    pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_ibm_runtime")
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeFez

    from eigenkit.configs import QiskitRuntimeConfig

    shots = 10_000
    block = RandomGates.preset("G3", n_qubits=3, n_gates=12).sample(random_state=1)
    window = _window_spec(assemble([Encoding(in_features=1), block]), 4, True, reset=True)
    device = FakeFez()
    device.set_options(seed_simulator=11)
    simulator = AerSimulator.from_backend(device, method="density_matrix")
    properties = device.properties()

    def assignment(qubit):
        wrong_one = properties.qubit_property(qubit, "prob_meas1_prep0")[0]
        wrong_zero = properties.qubit_property(qubit, "prob_meas0_prep1")[0]
        return np.array([[1 - wrong_one, wrong_one], [wrong_zero, 1 - wrong_zero]])

    circuit = Circuit(
        window,
        [from_string("Z0")],
        QiskitRuntimeConfig(
            backend_instance=device,
            primitive="sampler",
            shots=shots,
            optimization_level=1,
            seed_transpiler=7,
        ),
    )
    compiled = circuit.compiled
    n_bits = window.n_qubits
    transpiled, order = compiled._measured_circuit(("Z",) * n_bits)
    assert transpiled.count_ops()["reset"] == 3
    measured = {
        transpiled.find_bit(i.clbits[0]).index: transpiled.find_bit(i.qubits[0]).index
        for i in transpiled.data
        if i.operation.name == "measure"
    }
    physical = [measured[j] for j in range(n_bits)]
    unmeasured = transpiled.remove_final_measurements(inplace=False)

    def window_values(row):
        """The exact Z-string values of the device, over the logical qubits."""
        bound = unmeasured.assign_parameters(
            dict(zip(order, compiled._param_values(np.empty(0), row, order)))
        )
        bound.save_probabilities(qubits=physical, label="p")
        exact = np.asarray(simulator.run(bound).result().data(0)["p"])
        return _z_strings(_read_out(exact, [assignment(q) for q in physical]))

    errors = []
    rng = np.random.default_rng(3)
    for _ in range(7):
        row = rng.uniform(-2, 2, 4)
        counts = circuit.sample(np.empty(0), row)
        empirical = np.zeros(2**n_bits)
        for key, count in counts.items():
            empirical[sum(int(ch) << j for j, ch in enumerate(key))] += count
        expected = window_values(row)
        sigma = np.sqrt(np.maximum(1 - expected**2, 1e-12) / shots)
        errors.append((_z_strings(empirical / shots) - expected) / sigma)
    errors = np.concatenate(errors)
    assert len(errors) == 7 * (2**n_bits - 1)
    assert np.mean(np.abs(errors) <= 3) >= 0.99

    # The memory checks on the same circuits under the device noise. Only the last
    # step is read, and the first seven values are the Z strings of qubits 0 to 2.
    def last_step(sequences):
        return np.stack([window_values(s[-4:, 0])[None, :7] for s in sequences])

    series = np.random.default_rng(0).uniform(-2, 2, (8, 1))
    assert fading_memory(last_step, series, steps=3).passed
    assert input_separability(last_step, series).passed


class TestPennyLaneMixedState:
    """PennyLane's `default.mixed` starts from a density matrix, so it runs in one pass."""

    @pytest.fixture
    def provider(self):
        pytest.importorskip("pennylane")
        from eigenkit.core.backends.pennylane_backend import PennyLaneConfig

        return PennyLaneConfig(device_name="default.mixed")

    def test_the_density_matrix_from_a_given_start_matches_numpy(
        self, gate_reservoir, provider
    ):
        spec, observables = gate_reservoir
        rng = np.random.default_rng(5)
        a = rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8))
        start = a @ a.conj().transpose(0, 2, 1)
        start /= np.trace(start, axis1=1, axis2=2)[:, None, None]
        rows = rng.uniform(-2, 2, (2, 1))
        got = Circuit(spec, observables, provider).density_matrix(
            np.empty(0), rows, initial_state=start
        )
        expected = Circuit(spec, observables, NumpyConfig()).density_matrix(
            np.empty(0), rows, initial_state=start
        )
        np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)

    def test_the_default_rolling_runs_in_one_pass(self, unitary_reservoir, provider):
        spec, observables, reference = unitary_reservoir
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 6, 1))
        circuit = Circuit(spec, observables, provider)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a replay would warn
            features, _ = measure_reservoir(circuit, Rolling(), sequences, np.empty(0))
        np.testing.assert_allclose(features, reference(sequences), atol=1e-12, rtol=0)
