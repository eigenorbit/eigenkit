"""Tests for `Rolling`: the window circuit, the input reset, the one pass that
carries the state, and continuing a series."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from qrc_reference import input_reset_reference, pauli, random_unitary

from eigenkit.configs import Encoding, NumpyConfig, Variational
from eigenkit.core import Noise
from eigenkit.core.blocks import QubitUnitary, assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.observables import from_string
from eigenkit.reservoir import (
    ReservoirState,
    Rolling,
    Stateless,
    expectation_features,
    measure_reservoir,
    run_reservoir,
)
from eigenkit.reservoir.driver import _exact_values, _window_spec


TEXTS = ["Z0", "Z1", "X1 X2", "Y0 Z2"]


@pytest.fixture
def reservoir():
    U = random_unitary(3, np.random.default_rng(1))
    spec = assemble([Encoding(in_features=1), QubitUnitary(U, wires=(0, 1, 2))])
    return Circuit(spec, [from_string(t) for t in TEXTS[:3]], "numpy")


class TestAgainstReferences:
    @pytest.mark.parametrize("n_in, n_hidden", [(1, 2), (2, 2)])
    def test_input_reset_equals_the_numpy_reference(self, n_in, n_hidden):
        n = n_in + n_hidden
        U = random_unitary(n, np.random.default_rng(1))
        spec = assemble(
            [Encoding(in_features=n_in), QubitUnitary(U, wires=tuple(range(n)))]
        )
        circuit = Circuit(spec, [from_string(t) for t in TEXTS], "numpy")
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 6, n_in))
        features, _ = measure_reservoir(
            circuit, Rolling(window=6, input_reset=True), sequences, np.empty(0)
        )
        paulis = [
            pauli(n, {q: letter for letter, q in term.paulis})
            for obs in circuit.observables
            for term in obs.terms
        ]
        for b in range(2):
            expected = input_reset_reference(U, sequences[b], n_hidden, paulis)
            np.testing.assert_allclose(features[b], expected, atol=1e-12, rtol=0)

    @pytest.mark.parametrize("input_reset", [False, True])
    def test_inputs_outside_the_window_are_forgotten(self, reservoir, input_reset):
        circuit = reservoir
        rng = np.random.default_rng(0)
        a = rng.uniform(-2, 2, (1, 7, 1))
        b = a.copy()
        b[:, :3] = rng.uniform(-2, 2, (1, 3, 1))
        policy = Rolling(window=4, input_reset=input_reset)
        fa, _ = measure_reservoir(circuit, policy, a, np.empty(0))
        fb, _ = measure_reservoir(circuit, policy, b, np.empty(0))
        np.testing.assert_allclose(fa[:, 6], fb[:, 6], atol=1e-14)
        assert np.abs(fa[:, 2] - fb[:, 2]).max() > 1e-3


class TestWindowCircuit:
    @pytest.fixture
    def spec(self):
        U = random_unitary(3, np.random.default_rng(1))
        return assemble(
            [
                Encoding(in_features=2),
                QubitUnitary(U, wires=(0, 1, 2)),
                Variational(depth=1),
            ]
        )

    def test_with_reset_writes_older_inputs_on_fresh_qubits(self, spec):
        window = _window_spec(spec, 4, input_reset=True)
        assert window.n_qubits == 3 + 3 * 2
        used = {q for gate in window.gates for q in gate.qubits}
        assert used == set(range(window.n_qubits))
        newest = window.gates[3 * len(spec.gates) :]
        assert {q for gate in newest for q in gate.qubits} == {0, 1, 2}
        oldest = window.gates[: len(spec.gates)]
        assert {q for gate in oldest for q in gate.qubits} == {2, 3, 4}

    def test_no_gate_reads_an_input(self):
        spec = assemble([Variational(depth=1), QubitUnitary(np.eye(2), wires=(1,))])
        with pytest.raises(ValueError, match="reads an input"):
            _window_spec(spec, 2, input_reset=True)

    def test_the_weights_are_shared(self, spec):
        circuit = Circuit(spec, [from_string("Z0"), from_string("Z2")], "numpy")
        weights = np.random.default_rng(3).standard_normal(spec.n_weights)
        sequences = np.random.default_rng(4).uniform(-2, 2, (2, 4, 2))
        policy = Rolling(window=4, input_reset=False)
        features, _ = measure_reservoir(circuit, policy, sequences, weights)
        states = run_reservoir(circuit, Rolling(input_reset=False), sequences, weights)
        np.testing.assert_allclose(
            features, expectation_features(states, ["Z0", "Z2"]), atol=1e-12
        )

    def test_validation(self, spec):
        with pytest.raises(ValueError, match="window"):
            Rolling(window=0)
        circuit = Circuit(spec, [from_string("Z0")], "numpy")
        with pytest.raises(ValueError, match="n_inputs"):
            measure_reservoir(
                circuit, Rolling(2), np.zeros((1, 3, 1)), np.zeros(spec.n_weights)
            )
        weights = np.zeros(spec.n_weights)
        for policy in (
            Rolling(2),
            Rolling(),
            Rolling(input_reset=False, virtual_nodes=2),
        ):
            with pytest.raises(ValueError, match="Use measure_reservoir"):
                run_reservoir(circuit, policy, np.zeros((1, 3, 2)), weights)
        history = ReservoirState(history=np.zeros((1, 1, 2)))
        with pytest.raises(ValueError, match="measure_reservoir to continue it from"):
            run_reservoir(
                circuit, Rolling(input_reset=False), np.zeros((1, 3, 2)), weights, history
            )


@pytest.mark.parametrize(
    "provider, sizes",
    [("numpy", [8, 8, 4]), (NumpyConfig(noise=Noise(depolarizing=0.1)), [2] * 10)],
    ids=["statevector", "density matrix"],
)
def test_exact_values_are_evaluated_in_chunks(monkeypatch, provider, sizes):
    # Batches of 2**5 entries on 2 qubits: 8 statevectors or 2 density matrices.
    monkeypatch.setattr("eigenkit.reservoir.driver._STATEVECTOR_BATCH", 2**5)
    spec = assemble([Encoding(in_features=1), QubitUnitary(np.eye(2), wires=(1,))])
    circuit = Circuit(spec, [from_string("Z0")], provider)
    rows = np.random.default_rng(0).uniform(-2, 2, (20, 1))
    calls = []

    class Counting:
        spec, provider, compiled = circuit.spec, circuit.provider, circuit.compiled

        def __call__(self, weights, batch):
            calls.append(len(batch))
            return circuit(weights, batch)

    values = _exact_values(Counting(), np.empty(0), rows)
    assert calls == sizes
    whole = circuit(np.empty(0), rows)
    np.testing.assert_allclose(values, whole, atol=1e-12, rtol=0)


class TestContinuation:
    """A series split in two gives the features of one run, each input entering once."""

    @pytest.fixture
    def parts(self):
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 8, 1))
        return sequences, 5

    @staticmethod
    def _circuit(window_inputs: int = 1):
        U = random_unitary(3, np.random.default_rng(1))
        spec = assemble(
            [Encoding(in_features=window_inputs), QubitUnitary(U, wires=(0, 1, 2))]
        )
        return Circuit(spec, [from_string(t) for t in TEXTS[:3]], "numpy")

    @pytest.mark.parametrize("split", [2, 5])
    @pytest.mark.parametrize("input_reset", [False, True])
    def test_rolling(self, parts, split, input_reset):
        sequences, _ = parts
        circuit, policy = self._circuit(), Rolling(window=4, input_reset=input_reset)
        whole, _ = measure_reservoir(circuit, policy, sequences, np.empty(0))
        first, _ = measure_reservoir(circuit, policy, sequences[:, :split], np.empty(0))
        history = sequences[:, max(0, split - 3) : split]
        second, _ = measure_reservoir(
            circuit,
            policy,
            sequences[:, split:],
            np.empty(0),
            ReservoirState(history=history),
        )
        np.testing.assert_allclose(first, whole[:, :split], atol=1e-12)
        np.testing.assert_allclose(second, whole[:, split:], atol=1e-12)

    def test_stateless_measured(self, parts):
        sequences, split = parts
        circuit, policy = self._circuit(3), Stateless(window=3)
        whole, _ = measure_reservoir(circuit, policy, sequences, np.empty(0))
        second, _ = measure_reservoir(
            circuit,
            policy,
            sequences[:, split:],
            np.empty(0),
            ReservoirState(history=sequences[:, split - 2 : split]),
        )
        np.testing.assert_allclose(second, whole[:, split:], atol=1e-12)

    def test_history_must_fit_the_sequences(self, parts):
        sequences, _ = parts
        with pytest.raises(ValueError, match="history"):
            measure_reservoir(
                self._circuit(),
                Rolling(2),
                sequences,
                np.empty(0),
                ReservoirState(history=np.zeros((3, 1, 1))),
            )


def _aer(**options):
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    return QiskitAerConfig(**options)


def _braket_dm(**options):
    pytest.importorskip("braket")
    from eigenkit.configs import BraketConfig

    return BraketConfig(local_backend="braket_dm", **options)


def _step_spec(*seeds):
    """One input qubit and two hidden ones, with a random unitary for each seed."""
    unitaries = [
        QubitUnitary(random_unitary(3, np.random.default_rng(s)), (0, 1, 2))
        for s in seeds
    ]
    return assemble([Encoding(in_features=1), *unitaries])


NOISE = Noise(amplitude_damping=0.05, phase_damping=0.02, depolarizing=(0.01, 0.03))

# A statevector without input reset or noise, and a density matrix otherwise.
ONE_PASS = {
    "statevector": (lambda: "numpy", False, 1),
    "statevector, two nodes": (lambda: "numpy", False, 2),
    "density matrix": (lambda: "numpy", True, 1),
    "density matrix, two nodes": (lambda: "numpy", True, 2),
    "noise": (lambda: NumpyConfig(noise=NOISE), False, 2),
    "noise and reset": (lambda: NumpyConfig(noise=NOISE), True, 2),
    "aer, noise and reset": (
        lambda: _aer(method="density_matrix", noise=NOISE),
        True,
        2,
    ),
    # Aer's density-matrix method has no statevector, so it carries the matrix.
    "aer, no reset": (lambda: _aer(method="density_matrix"), False, 1),
}


class TestEveryPastInput:
    """`window=None` carries the state in one pass where the simulator gives it, and
    otherwise replays every input so far; both equal the replayed full window."""

    @pytest.mark.parametrize("case", ONE_PASS)
    def test_the_one_pass_equals_the_replayed_full_window(self, case):
        make, input_reset, nodes = ONE_PASS[case]
        circuit = Circuit(_step_spec(1, 2), [from_string(t) for t in TEXTS], make())
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 6, 1))

        def features(window):
            policy = Rolling(window, input_reset, nodes)
            weights = np.empty(0)
            return measure_reservoir(
                circuit, policy, sequences, weights, start_state="plus"
            )[0]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            carried = features(None)
        # The replay of every input would warn: no warning means one pass.
        assert not [w for w in caught if "window=None" in str(w.message)]
        np.testing.assert_allclose(carried, features(6), atol=1e-12, rtol=0)

    @pytest.mark.parametrize(
        "nodes, circuits",
        [
            (1, "6 circuits, one per step, the largest on 8 qubits with depth 7"),
            (
                2,
                "12 circuits, one per step and virtual node, the largest on 8 qubits "
                "with depth 13",
            ),
        ],
        ids=["one node", "two nodes"],
    )
    def test_a_simulator_without_the_state_replays_every_input_and_warns(
        self, nodes, circuits
    ):
        spec = _step_spec(1)
        observables = [from_string(t) for t in TEXTS]
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 6, 1))
        policy = Rolling(virtual_nodes=nodes)
        # Aer's statevector has neither a density matrix nor a Reset: the five older
        # inputs go on fresh qubits, and each unitary follows the one before, once
        # for each node.
        message = (
            r"'qiskit-aer' \(the input reset or the noise needs a density matrix, "
            r"which it lacks\).*" + circuits
        )
        with pytest.warns(UserWarning, match=message) as caught:
            replayed, record = measure_reservoir(
                Circuit(spec, observables, _aer()), policy, sequences, np.empty(0)
            )
        replays = [w for w in caught if "window=None" in str(w.message)]
        assert [w.filename for w in replays] == [__file__]
        carried, _ = measure_reservoir(
            Circuit(spec, observables, "numpy"), policy, sequences, np.empty(0)
        )
        np.testing.assert_allclose(replayed, carried, atol=1e-12, rtol=0)
        assert record.circuits == 2 * 6 * nodes

    @pytest.mark.parametrize("input_reset", [False, True], ids=["no reset", "reset"])
    def test_pennylane_mixed_carries_the_density_matrix(self, input_reset):
        # default.mixed starts a circuit from a density matrix, so it runs in one pass.
        pytest.importorskip("pennylane")
        from eigenkit.configs import PennyLaneConfig

        spec, observables = _step_spec(1), [from_string(t) for t in TEXTS]
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 6, 1))
        policy = Rolling(input_reset=input_reset)
        mixed = Circuit(spec, observables, PennyLaneConfig(device_name="default.mixed"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a replay would warn
            got, _ = measure_reservoir(mixed, policy, sequences, np.empty(0))
        carried, _ = measure_reservoir(
            Circuit(spec, observables, "numpy"), policy, sequences, np.empty(0)
        )
        np.testing.assert_allclose(got, carried, atol=1e-12, rtol=0)

    @pytest.mark.parametrize(
        "make, steps, width, noise",
        [
            # 23 inputs on fresh qubits: 3 + 22 = 25 qubits, above Aer's 24.
            (_aer, 23, "25 qubits, and the limit is 24", ""),
            # Braket's density matrix holds 3 + 10 = 13 qubits, above its 12.
            (
                lambda: _braket_dm(noise=Noise(depolarizing=0.01)),
                11,
                "13 qubits on a density matrix, and the limit is 12",
                ", with the same Noise",
            ),
        ],
        ids=["statevector", "density matrix"],
    )
    def test_too_wide_a_replay_names_the_ways_out(self, make, steps, width, noise):
        circuit = Circuit(_step_spec(1), [from_string("Z0")], make())
        ways_out = (
            rf"every input so far.*{steps} inputs.*{width}\. Use a finite window, a "
            rf"provider that carries the state \('numpy' or "
            rf"QiskitAerConfig\(method='density_matrix'\){noise}\), or input_reset=False"
        )
        with pytest.raises(ValueError, match=ways_out):
            measure_reservoir(circuit, Rolling(), np.zeros((1, steps, 1)), np.empty(0))

    def test_a_step_circuit_too_wide_for_a_density_matrix_names_fewer_qubits(
        self, monkeypatch
    ):
        # The Reset keeps every window on the 3 qubits of the step, above a limit of 2.
        monkeypatch.setattr("eigenkit.reservoir.driver._DENSITY_QUBITS", 2)
        provider = _aer(method="density_matrix", shots=10)
        circuit = Circuit(_step_spec(1), [from_string("Z0")], provider)
        message = r"requires 3 qubits on a density matrix.*Use fewer qubits"
        with pytest.raises(ValueError, match=message):
            measure_reservoir(circuit, Rolling(), np.zeros((1, 2, 1)), np.empty(0))

    @pytest.mark.parametrize(
        "options, input_reset",
        [(dict(method="density_matrix"), True), ({}, False)],
        ids=["density matrix", "statevector"],
    )
    def test_with_shots_every_step_runs_its_own_circuit(self, options, input_reset):
        # Each simulator carries this state without shots; with them it measures.
        provider = _aer(shots=100, seed_simulator=1, **options)
        circuit = Circuit(_step_spec(1), [from_string("Z0")], provider)
        policy = Rolling(input_reset=input_reset)
        with pytest.warns(UserWarning, match="it measures with shots.*5 circuits"):
            _, record = measure_reservoir(
                circuit, policy, np.zeros((2, 5, 1)), np.empty(0)
            )
        assert record.circuits == 2 * 5

    def test_a_density_matrix_above_the_limit_raises(self, monkeypatch):
        # The limit is 12 qubits; at 2, the three qubits here are too many.
        monkeypatch.setattr("eigenkit.reservoir.driver._DENSITY_QUBITS", 2)
        circuit = Circuit(_step_spec(1), [from_string("Z0")], "numpy")
        ways_out = (
            r"density matrix of 3 qubits on 'numpy'.*the limit is 2 qubits\. Use "
            r"fewer qubits, or input_reset=False without noise"
        )
        with pytest.raises(ValueError, match=ways_out):
            measure_reservoir(circuit, Rolling(), np.zeros((1, 2, 1)), np.empty(0))

    @pytest.mark.filterwarnings("ignore:Rolling\\(window=None\\) cannot carry")
    @pytest.mark.parametrize("provider", ["numpy", "aer"])
    def test_a_series_continues_from_the_inputs_before_it(self, provider):
        # NumPy carries the density matrix, and Aer's statevector replays the steps.
        circuit = Circuit(
            _step_spec(1),
            [from_string(t) for t in TEXTS],
            "numpy" if provider == "numpy" else _aer(),
        )
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 8, 1))
        whole, _ = measure_reservoir(circuit, Rolling(), sequences, np.empty(0))
        second, _ = measure_reservoir(
            circuit,
            Rolling(),
            sequences[:, 5:],
            np.empty(0),
            ReservoirState(history=sequences[:, :5]),
        )
        np.testing.assert_allclose(second, whole[:, 5:], atol=1e-12, rtol=0)

    def test_the_one_pass_continues_from_the_last_statevector(self):
        circuit = Circuit(_step_spec(1), [from_string(t) for t in TEXTS], "numpy")
        sequences = np.random.default_rng(0).uniform(-2, 2, (2, 8, 1))
        policy = Rolling(input_reset=False)
        whole, _ = measure_reservoir(circuit, policy, sequences, np.empty(0))
        first = run_reservoir(circuit, policy, sequences[:, :5], np.empty(0))
        state = ReservoirState(vector=first[:, -1])
        second, _ = measure_reservoir(
            circuit, policy, sequences[:, 5:], np.empty(0), state
        )
        np.testing.assert_allclose(second, whole[:, 5:], atol=1e-12, rtol=0)

    @pytest.mark.parametrize(
        "window, history, rows, message",
        [
            (3, False, 2, "state.history"),
            (None, True, 2, "both vector and history"),
            (None, False, 3, "3 states, one for each of the 2 sequences"),
        ],
        ids=["a vector for a replay", "a vector and a history", "another batch"],
    )
    def test_a_state_the_run_cannot_continue_from_raises(
        self, window, history, rows, message
    ):
        circuit = Circuit(_step_spec(1), [from_string("Z0")], "numpy")
        state = ReservoirState(
            vector=np.eye(1, 8, dtype=complex).repeat(rows, axis=0),
            history=np.zeros((2, 1, 1)) if history else None,
        )
        with pytest.raises(ValueError, match=message):
            measure_reservoir(
                circuit, Rolling(window), np.zeros((2, 3, 1)), np.empty(0), state
            )
