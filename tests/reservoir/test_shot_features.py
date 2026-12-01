"""Tests for `measure_reservoir`: reservoir features from shots, and the run record."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from eigenkit import CircuitBuilder, Noise
from eigenkit.configs import Encoding, NumpyConfig, Variational
from eigenkit.core.blocks import assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.observables import from_string
from eigenkit.reservoir import (
    LeakyCarry,
    Rolling,
    Stateless,
    measure_reservoir,
    run_reservoir,
)


def _observables(texts):
    return [from_string(text) for text in texts]


@pytest.fixture
def reservoir():
    spec = assemble([Encoding(in_features=2, rotation="RY"), Variational(depth=2)])
    weights = np.random.default_rng(7).standard_normal(spec.n_weights)
    sequences = np.random.default_rng(0).uniform(-1, 1, (4, 5, 2))
    return spec, weights, sequences


class TestExact:
    def test_matches_the_statevector_features(self, reservoir):
        from eigenkit.reservoir import expectation_features

        spec, weights, sequences = reservoir
        texts = ["Z0", "X1", "Y0 Z1", "0.5 Z0 + X0 X1"]
        circuit = Circuit(spec, _observables(texts), "numpy")
        features, record = measure_reservoir(circuit, Stateless(), sequences, weights)
        states = run_reservoir(circuit, Stateless(), sequences, weights)
        assert features.shape == (4, 5, 4)
        np.testing.assert_allclose(features, expectation_features(states, texts))
        assert record.shots is None
        assert record.circuits == 20
        assert record.bases == ()
        assert record.provider == "numpy"

    def test_a_policy_that_carries_a_statevector_raises(self, reservoir):
        spec, weights, sequences = reservoir
        circuit = Circuit(spec, _observables(["Z0"]), "numpy")
        with pytest.warns(FutureWarning):
            policy = LeakyCarry(alpha=0.5)
        with pytest.raises(ValueError, match="carries a statevector: use run_reservoir"):
            measure_reservoir(circuit, policy, sequences, weights)

    def test_a_parallel_policy_of_its_own_runs(self, reservoir):
        spec, weights, sequences = reservoir
        circuit = Circuit(spec, _observables(["Z0", "X1"]), "numpy")

        class Reversed:
            """Every step reads its own input, with the features in reverse order."""

            def expand_inputs(self, sequences):
                return sequences[..., ::-1]

        features, _ = measure_reservoir(circuit, Reversed(), sequences, weights)
        expected, _ = measure_reservoir(
            circuit, Stateless(), sequences[..., ::-1], weights
        )
        np.testing.assert_allclose(features, expected, atol=1e-12, rtol=0)

    def test_sequences_must_be_3d(self, reservoir):
        spec, weights, _ = reservoir
        circuit = Circuit(spec, _observables(["Z0"]), "numpy")
        with pytest.raises(ValueError, match="3-D"):
            measure_reservoir(circuit, Stateless(), np.zeros((5, 2)), weights)


class TestShots:
    def test_error_falls_like_one_over_root_shots(self, reservoir):
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        spec, weights, sequences = reservoir
        texts = ["Z0", "Z1", "X0", "X1", "Z0 Z1"]
        exact, _ = measure_reservoir(
            Circuit(spec, _observables(texts), "numpy"), Stateless(), sequences, weights
        )
        rms = {}
        for shots in (10**3, 10**4, 10**5):
            provider = QiskitAerConfig(shots=shots, seed_simulator=3)
            circuit = Circuit(spec, _observables(texts), provider)
            features, record = measure_reservoir(circuit, Stateless(), sequences, weights)
            rms[shots] = float(np.sqrt(np.mean((features - exact) ** 2)))
            assert record.shots == shots
            assert record.circuits == 20 * 2
            assert sorted(record.bases) == ["XX", "ZZ"]
            assert record.seeds == (("seed_simulator", 3),)
        for shots in (10**3, 10**4):
            assert 2 < rms[shots] / rms[10 * shots] < 5
        for shots, error in rms.items():
            assert 0.2 < error * np.sqrt(shots) < 1.5

    def test_rolling_draws_new_shots_on_every_call(self, reservoir):
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        spec, weights, sequences = reservoir
        provider = QiskitAerConfig(shots=200, seed_simulator=5)
        circuit = Circuit(spec, _observables(["Z0"]), provider)
        policy = Rolling(window=3, input_reset=False)
        a, _ = measure_reservoir(circuit, policy, sequences, weights)
        b, _ = measure_reservoir(circuit, policy, sequences, weights)
        assert not np.array_equal(a, b)


class TestCannotSample:
    def test_shots_without_sample_raise(self, reservoir, monkeypatch):
        spec, weights, sequences = reservoir
        circuit = Circuit(spec, _observables(["Z0"]), "numpy")
        monkeypatch.setattr("eigenkit.reservoir.driver.provider_shots", lambda _: 10)
        with pytest.raises(ValueError, match="numpy.*cannot sample"):
            measure_reservoir(circuit, Stateless(), sequences, weights)


def _ket_01_circuit(provider, basis="Z"):
    flip = CircuitBuilder(n_qubits=2)
    flip.x(1)
    if basis != "Z":
        flip.h(0)
        flip.h(1)
    if basis == "Y":
        flip.s(0)
        flip.s(1)
    spec = assemble([Encoding(in_features=1, rotation="RY"), flip.to_block()])
    return Circuit(spec, _observables([f"{basis}0", f"{basis}1"]), provider)


def _aer():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    return QiskitAerConfig(shots=1000, seed_simulator=1)


def _aer_exact():
    return dataclasses.replace(_aer(), shots=None)


def _pennylane():
    pytest.importorskip("pennylane")
    from eigenkit.configs import PennyLaneConfig

    return PennyLaneConfig(shots=1000, seed=1)


def _braket():
    pytest.importorskip("braket")
    from eigenkit.configs import BraketConfig

    return BraketConfig(shots=1000)


def _iqm_garnet():
    pytest.importorskip("iqm.qiskit_iqm")
    from iqm.qiskit_iqm.fake_backends.fake_garnet import IQMFakeGarnet

    from eigenkit.configs import IQMConfig

    return IQMConfig(backend_instance=IQMFakeGarnet(), shots=1000)


def _fez():
    pytest.importorskip("qiskit_ibm_runtime")
    from qiskit_ibm_runtime.fake_provider import FakeFez

    from eigenkit.configs import QiskitRuntimeConfig

    return QiskitRuntimeConfig(backend_instance=FakeFez(), shots=1000)


FRESH = "requires {} qubits; the limit"
DENSITY = (
    "requires {} qubits on a density matrix.*limit for a density matrix is 12 "
    "qubits. Use fewer qubits, or a statevector: input_reset=False without noise"
)


class TestWindowWidth:
    def test_a_window_too_wide_for_the_device_fails_before_any_job(self, monkeypatch):
        pytest.importorskip("iqm.qiskit_iqm")
        from iqm.qiskit_iqm import IQMFakeAdonis

        from eigenkit.configs import IQMConfig

        # 2 qubits, one of them reset: the 5-input window needs 6, Adonis has 5.
        circuit = _ket_01_circuit(IQMConfig(backend_instance=IQMFakeAdonis(), shots=10))
        calls = []
        monkeypatch.setattr(Circuit, "sample", lambda *args, **kwargs: calls.append(1))
        with pytest.raises(ValueError, match="requires 6 qubits.*limit.*5"):
            measure_reservoir(
                circuit,
                Rolling(window=5, input_reset=True),
                np.zeros((1, 5, 1)),
                np.zeros(0),
            )
        assert calls == []

    def test_matrix_product_states_go_past_the_statevector_cap(self):
        config = dataclasses.replace(_aer_exact(), method="matrix_product_state")
        # A fresh qubit per input: the window of 26 inputs runs on 27 qubits.
        features, _ = measure_reservoir(
            _ket_01_circuit(config),
            Rolling(window=26, input_reset=True),
            np.zeros((1, 26, 1)),
            np.zeros(0),
        )
        flips = (-1.0) ** np.arange(1, 27)  # qubit 1 takes one X per step
        assert np.allclose(features[0], np.stack([np.ones(26), flips], axis=1))

    # The providers that run a `Reset` (NumPy, Aer's density matrix, IBM devices) keep
    # the window at the logical qubits, and the others write on fresh qubits. A
    # statevector stops at 24 qubits, a density matrix at 12, and Aer's matrix
    # product state method at 63.
    @pytest.mark.parametrize(
        "make_provider, inputs, window, input_reset, message",
        [
            pytest.param(_aer_exact, 1, 24, True, FRESH.format(25), id="aer-25-qubits"),
            pytest.param(_aer_exact, 3, 12, True, FRESH.format(37), id="aer-37-qubits"),
            pytest.param(
                lambda: dataclasses.replace(_aer_exact(), method="matrix_product_state"),
                1,
                63,
                True,
                FRESH.format(64),
                id="aer-mps-64-qubits",
            ),
            pytest.param(
                lambda: dataclasses.replace(_pennylane(), device_name="default.mixed"),
                1,
                12,
                True,
                DENSITY.format(13),
                id="pennylane-density-13-qubits",
            ),
            pytest.param(
                lambda: dataclasses.replace(_braket(), local_backend="braket_dm"),
                1,
                12,
                True,
                DENSITY.format(13),
                id="braket-density-13-qubits",
            ),
            # The Reset puts NumPy's window on the density matrix, and so does noise.
            pytest.param(
                lambda: "numpy", 12, 2, True, DENSITY.format(13), id="numpy-reset-13"
            ),
            pytest.param(
                lambda: NumpyConfig(noise=Noise(depolarizing=1e-3)),
                12,
                2,
                False,
                DENSITY.format(13),
                id="numpy-noise-13",
            ),
        ],
    )
    def test_simulator_width_is_checked_before_compilation(
        self, make_provider, inputs, window, input_reset, message, monkeypatch
    ):
        hidden = CircuitBuilder(n_qubits=inputs + 1)
        hidden.x(inputs)
        circuit = Circuit(
            assemble([Encoding(in_features=inputs), hidden.to_block()]),
            _observables(["Z0"]),
            make_provider(),
        )

        def unexpected_compile(*args, **kwargs):
            pytest.fail("an oversized window was compiled")

        monkeypatch.setattr(type(circuit.provider), "compile", unexpected_compile)
        with pytest.raises(ValueError, match=message):
            measure_reservoir(
                circuit,
                Rolling(window=window, input_reset=input_reset),
                np.zeros((1, window, inputs)),
                np.zeros(circuit.spec.n_weights),
            )


class TestGrouping:
    def test_a_provider_without_grouping_measures_each_term_on_its_own(self):
        config = dataclasses.replace(_iqm_garnet(), group_commuting=False, shots=100)
        circuit = _ket_01_circuit(config)
        features, record = measure_reservoir(
            circuit, Stateless(), np.zeros((1, 1, 1)), np.zeros(0)
        )
        assert record.bases == ("ZI", "IZ")
        assert record.circuits == 2
        assert features.shape == (1, 1, 2)


class TestKet01:
    """Positive and negative Z, X and Y eigenstates on every provider."""

    @pytest.mark.parametrize("basis", ["Z", "X", "Y"])
    @pytest.mark.parametrize(
        "make_provider, atol, shots",
        [
            pytest.param(lambda: "numpy", 0.0, None, id="numpy"),
            pytest.param(_aer, 0.0, 1000, id="aer"),
            pytest.param(_pennylane, 0.0, 1000, id="pennylane"),
            pytest.param(_braket, 0.0, 1000, id="braket"),
            # The noisy fake devices, within 0.1 for their readout error.
            pytest.param(_iqm_garnet, 0.1, 1000, id="iqm-fake-garnet"),
            pytest.param(_fez, 0.1, 1000, id="fake-fez", marks=pytest.mark.slow),
        ],
    )
    def test_features(self, make_provider, atol, shots, basis):
        circuit = _ket_01_circuit(make_provider(), basis)
        features, record = measure_reservoir(
            circuit, Stateless(), np.zeros((1, 1, 1)), np.zeros(0)
        )
        np.testing.assert_allclose(features[0, 0], [1, -1], atol=atol + 1e-12)
        assert record.shots == shots
        assert record.bases == ((basis * 2,) if shots is not None else ())


def test_pennylane_seed_repeats_a_run_without_reusing_shots(reservoir):
    spec, weights, sequences = reservoir
    policy = Rolling(window=3, input_reset=False)

    def build():
        return Circuit(spec, _observables(["X0", "Y1"]), _pennylane())

    circuit = build()
    first, record = measure_reservoir(circuit, policy, sequences, weights)
    repeat, _ = measure_reservoir(build(), policy, sequences, weights)
    following, _ = measure_reservoir(circuit, policy, sequences, weights)
    np.testing.assert_array_equal(first, repeat)
    assert not np.array_equal(first, following)
    assert record.seeds == (("seed", 1),)


@pytest.mark.parametrize("seed", [-1, 1.5])
def test_pennylane_rejects_invalid_seeds(seed):
    pytest.importorskip("pennylane")
    from eigenkit.configs import PennyLaneConfig

    with pytest.raises(ValueError, match="seed"):
        PennyLaneConfig(seed=seed)
