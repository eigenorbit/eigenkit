"""Tests for the qml-tier quantum reservoir estimators."""

from __future__ import annotations

import copy
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import ClassifierMixin, RegressorMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from sklearn.utils.validation import check_is_fitted

import eigenkit.qml.qrc as qrc
from eigenkit.benchmark import EchoStateRegressor
from eigenkit.configs import Encoding, NumpyConfig, Variational
from eigenkit.core.blocks import (
    ExponentialEncoding,
    PauliEncoding,
    QubitUnitary,
    assemble,
)
from eigenkit.core.builder import CircuitBuilder
from eigenkit.core.circuit import Circuit
from eigenkit.core.noise import Noise
from eigenkit.core.observables import all_z
from eigenkit.qml import QuantumReservoirClassifier, QuantumReservoirRegressor
from eigenkit.reservoir import (
    RandomGates,
    ReservoirState,
    Rolling,
    Stateless,
    amplitude_features,
    measure_reservoir,
    pauli_z_features,
    probability_features,
    reservoir_report,
    run_reservoir,
)


def _reg_blocks():
    # Two input qubits (F=2) and a hidden one, which the default input reset needs.
    hidden = CircuitBuilder(3).cnot(0, 2).cnot(1, 2).to_block()
    return [
        Encoding(in_features=2, rotation="RY"),
        hidden,
        Variational(depth=2, rotation="RY"),
    ]


def _full_blocks():
    # Two qubits, both of which read an input.
    return [Encoding(in_features=2, rotation="RY"), Variational(depth=2, rotation="RY")]


@pytest.fixture
def seq_reg():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 5, 2))
    y = 0.5 * X[:, :, 0] + X[:, :, 1]  # (6, 5)
    return X, y


@pytest.fixture
def seq_clf():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((6, 5, 2))
    y = (X[:, :, 0] > 0).astype(int)  # (6, 5)
    return X, y


class TestRegressor:
    def test_predict_shape(self, seq_reg):
        X, y = seq_reg
        model = QuantumReservoirRegressor(_reg_blocks()).fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (6, 5)

    def test_is_regressor(self):
        assert isinstance(QuantumReservoirRegressor(_reg_blocks()), RegressorMixin)

    def test_score_is_float(self, seq_reg):
        X, y = seq_reg
        model = QuantumReservoirRegressor(_reg_blocks()).fit(X, y)
        assert isinstance(model.score(X, y), float)

    def test_clone_preserves_params(self):
        cloned = clone(
            QuantumReservoirRegressor(_reg_blocks(), window=3, ridge=0.1, washout=2)
        )
        assert cloned.window == 3
        assert cloned.ridge == 0.1
        assert cloned.washout == 2

    def test_frozen_weights_are_deterministic(self, seq_reg):
        X, y = seq_reg
        a = QuantumReservoirRegressor(_reg_blocks(), random_state=3).fit(X, y)
        b = QuantumReservoirRegressor(_reg_blocks(), random_state=3).fit(X, y)
        np.testing.assert_allclose(a._weights, b._weights)
        np.testing.assert_allclose(a.predict(X), b.predict(X))


class TestClassifier:
    def test_predict_and_proba_shapes(self, seq_clf):
        X, y = seq_clf
        model = QuantumReservoirClassifier(_reg_blocks()).fit(X, y)
        assert model.predict(X).shape == (6, 5)
        assert set(np.unique(model.predict(X))).issubset({0, 1})
        assert model.predict_proba(X).shape == (6, 5, 2)
        np.testing.assert_array_equal(model.classes_, np.array([0, 1]))

    def test_is_classifier(self):
        assert isinstance(QuantumReservoirClassifier(_reg_blocks()), ClassifierMixin)

    def test_score_is_float(self, seq_clf):
        X, y = seq_clf
        model = QuantumReservoirClassifier(_reg_blocks()).fit(X, y)
        assert isinstance(model.score(X, y), float)


class TestPoliciesAndFeatures:
    def test_stateless_windowed(self):
        # Circuit consumes window*F = 2 inputs; sequences are F=1.
        blocks = [
            Encoding(in_features=2, rotation="RY"),
            Variational(depth=1, rotation="RY"),
        ]
        rng = np.random.default_rng(4)
        X = rng.standard_normal((5, 6, 1))
        y = X[:, :, 0]
        model = QuantumReservoirRegressor(blocks, state_policy="stateless", window=2).fit(
            X, y
        )
        assert model.predict(X).shape == (5, 6)

    def test_memory_and_stateless_differ(self, seq_reg):
        X, y = seq_reg
        memory = QuantumReservoirRegressor(_reg_blocks()).fit(X, y)
        stateless = QuantumReservoirRegressor(
            _reg_blocks(), state_policy="stateless", window=1
        ).fit(X, y)
        assert not np.allclose(memory.predict(X), stateless.predict(X))

    def test_hamiltonian_features(self, seq_reg):
        X, y = seq_reg
        model = QuantumReservoirRegressor(
            _reg_blocks(), features="0.5 Z0 X1 - 0.3 Y0 + Z1"
        ).fit(X, y)
        assert model.predict(X).shape == (6, 5)

    def test_amplitude_features(self, seq_reg):
        X, y = seq_reg
        model = QuantumReservoirRegressor(
            _reg_blocks(), features="amplitudes", input_reset=False
        ).fit(X, y)
        assert model.predict(X).shape == (6, 5)

    @pytest.mark.filterwarnings("ignore:LeakyCarry:FutureWarning")
    def test_leaky_policy_runs(self, seq_reg):
        X, y = seq_reg
        model = QuantumReservoirRegressor(_reg_blocks(), state_policy="leaky", leak=0.7)
        model.fit(X, y)
        assert model.predict(X).shape == (6, 5)


class TestShots:
    @pytest.fixture
    def aer(self):
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        return QiskitAerConfig(shots=2000, seed_simulator=5)

    def test_shot_features_follow_the_exact_ones(self, seq_reg, aer):
        X, y = seq_reg
        kwargs = dict(state_policy="stateless", features=["Z0", "X1"])
        exact = QuantumReservoirRegressor(_reg_blocks(), **kwargs).fit(X, y)
        shots = QuantumReservoirRegressor(_reg_blocks(), provider=aer, **kwargs).fit(X, y)
        np.testing.assert_allclose(shots._features(X), exact._features(X), atol=0.15)

    def test_every_past_input_runs_one_circuit_per_step_with_shots(self, seq_reg, aer):
        X, y = seq_reg
        exact = QuantumReservoirRegressor(_reg_blocks()).fit(X, y)
        model = QuantumReservoirRegressor(_reg_blocks(), provider=aer)
        # Aer with shots runs the Reset, so the five circuits keep three qubits.
        message = "it measures with shots.*5 circuits, one per step, the largest on 3"
        with pytest.warns(UserWarning, match=message) as caught:
            model.fit(X, y)
            features = model._features(X)
        replays = [w for w in caught if "window=None" in str(w.message)]
        assert [w.filename for w in replays] == [__file__] * 2  # fit, then _features
        assert model.run_record_.circuits == 6 * 5
        np.testing.assert_allclose(features, exact._features(X), atol=0.15)

    def test_exact_runs_set_the_record_too(self, seq_reg):
        X, y = seq_reg
        model = QuantumReservoirRegressor(_reg_blocks()).fit(X, y)
        record = model.run_record_
        assert (record.provider, record.shots, record.bases) == ("numpy", None, ())
        assert record.circuits == 6 * 5
        model.predict(X[:2])
        assert model.run_record_.circuits == 2 * 5


class TestTranspilerSeed:
    def test_an_unset_transpiler_seed_comes_from_random_state(self, seq_reg):
        pytest.importorskip("iqm.qiskit_iqm")
        from iqm.qiskit_iqm import IQMFakeAdonis

        from eigenkit.configs import IQMConfig

        X, y = seq_reg
        adonis = IQMFakeAdonis()
        for config, seed in (
            (IQMConfig(backend_instance=adonis, shots=10), 3),
            (IQMConfig(backend_instance=adonis, shots=10, seed_transpiler=9), 9),
        ):
            model = QuantumReservoirRegressor(
                _reg_blocks(), state_policy="stateless", provider=config, random_state=3
            ).fit(X[:1, :2], y[:1, :2])
            assert model.run_record_.seeds == (("seed_transpiler", seed),)


def _hidden_blocks(window: int = 1):
    # One input qubit and two hidden ones, with `window` inputs per step.
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8)))
    return [Encoding(in_features=window), QubitUnitary(q, wires=(0, 1, 2))]


@pytest.fixture
def seq_one():
    rng = np.random.default_rng(2)
    X = rng.uniform(-2, 2, (4, 10, 1))
    y = np.roll(X[:, :, 0], 1, axis=1)
    return X, y


class TestRolling:
    @pytest.mark.parametrize("features", ["probabilities", "amplitudes"])
    def test_statevector_features_raise(self, seq_one, features):
        X, y = seq_one
        model = QuantumReservoirRegressor(
            _hidden_blocks(), state_policy="rolling", window=2, features=features
        )
        rule = (
            r"this run carries none on provider 'numpy'\. Only a run without shots "
            r"carries one.*'rolling' with window=None a statevector without input "
            r"reset or noise, or with them a density matrix"
        )
        with pytest.raises(ValueError, match=rule):
            model.fit(X, y)

    @pytest.mark.parametrize(
        "features, extract",
        [("probabilities", probability_features), ("amplitudes", amplitude_features)],
    )
    def test_stateless_reads_the_statevector_of_each_step(
        self, seq_one, features, extract
    ):
        X, y = seq_one
        model = QuantumReservoirRegressor(
            _hidden_blocks(), state_policy="stateless", features=features
        ).fit(X, y)
        traj = run_reservoir(_hidden_circuit(), Stateless(), X, np.empty(0))
        np.testing.assert_allclose(model._features(X), extract(traj), atol=1e-12, rtol=0)

    def test_stateless_ignores_input_reset(self, seq_reg):
        # Even on a circuit that writes inputs on every qubit.
        X, y = seq_reg
        features = [
            QuantumReservoirRegressor(
                _full_blocks(), state_policy="stateless", input_reset=reset
            )
            .fit(X, y)
            ._features(X)
            for reset in (True, False)
        ]
        np.testing.assert_array_equal(features[0], features[1])

    def test_the_default_needs_a_hidden_qubit_and_names_the_ways_out(self, seq_reg):
        X, y = seq_reg
        ways_out = (
            "input_reset=True, the default.*wider than the encoding.*input_reset=False"
        )
        with pytest.raises(ValueError, match=ways_out):
            QuantumReservoirRegressor(_full_blocks()).fit(X, y)

    def test_with_aer_shots(self, seq_one):
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        X, y = seq_one
        exact = QuantumReservoirRegressor(
            _hidden_blocks(), state_policy="rolling", window=3, input_reset=True
        ).fit(X, y)
        shots = QuantumReservoirRegressor(
            _hidden_blocks(),
            state_policy="rolling",
            window=3,
            input_reset=True,
            provider=QiskitAerConfig(shots=4000, seed_simulator=5),
        ).fit(X, y)
        assert shots.run_record_.shots == 4000
        np.testing.assert_allclose(shots._features(X), exact._features(X), atol=0.12)


POLICY_CASES = {
    "default": {},
    # Aer's statevector replays every input, and continues from the history.
    "replay": dict(provider="qiskit-aer"),
    "statevector": dict(input_reset=False),
    "leaky": dict(state_policy="leaky", leak=0.7),
    "stateless": dict(state_policy="stateless", window=3),
    "rolling": dict(state_policy="rolling", window=3, input_reset=False),
    "rolling reset": dict(state_policy="rolling", window=3, input_reset=True),
}


def _policy_model(case, cls=QuantumReservoirRegressor, **extra):
    if case == "replay":
        pytest.importorskip("qiskit_aer")
    kwargs = dict(POLICY_CASES[case])
    # "hybrid" reads two values per step: the drive and the previous value.
    inputs = 2 if extra.get("input_mode") == "hybrid" else 1
    window = kwargs.get("window", 1) if case == "stateless" else 1
    return cls(_hidden_blocks(inputs * window), **kwargs, **extra)


def _drive(input_mode, X):
    """The drive `X` that `input_mode` reads, or `None`."""
    return None if input_mode == "autoregressive" else X


def _true(input_mode, y):
    """The true previous values that a teacher prediction of `input_mode` reads."""
    return None if input_mode == "exogenous" else y


READING_MODES = ["autoregressive", "hybrid"]

# The regressors that read the arrays of their input_mode alike, sized for seq_one.
REGRESSORS = {
    "qrc": lambda **params: _policy_model("default", **params),
    "esn": lambda **params: EchoStateRegressor(**{"n_nodes": 5, "washout": 0, **params}),
}


@pytest.mark.filterwarnings("ignore:LeakyCarry:FutureWarning")
@pytest.mark.filterwarnings("ignore:Rolling\\(window=None\\) cannot carry")
class TestContinuation:
    CASES = POLICY_CASES
    _model = staticmethod(_policy_model)

    @pytest.mark.parametrize(
        "case, mode",
        [(case, "exogenous") for case in CASES]
        + [
            (case, mode)
            for mode in READING_MODES
            for case in ("default", "replay", "rolling reset", "stateless")
        ],
    )
    def test_regressor_matches_one_long_run(self, seq_one, case, mode):
        X, y = seq_one
        model = self._model(case, input_mode=mode).fit(_drive(mode, X[:, :6]), y[:, :6])
        long = model.predict(_drive(mode, X), _true(mode, y))
        later = (_drive(mode, X[:, 6:]), _true(mode, y[:, 6:]))
        np.testing.assert_allclose(
            model.predict(*later, continue_series=True), long[:, 6:], atol=1e-9
        )
        assert model.predict(*later).shape == (4, 4)
        assert not np.allclose(model.predict(*later), long[:, 6:], atol=1e-6)
        score = model.score(_drive(mode, X[:, 6:]), y[:, 6:], continue_series=True)
        assert score == pytest.approx(
            r2_score(y[:, 6:].reshape(-1), long[:, 6:].reshape(-1))
        )

    def test_classifier_matches_one_long_run(self, seq_one):
        X, y = seq_one
        labels = (y > 0).astype(int)
        model = self._model("rolling reset", QuantumReservoirClassifier).fit(
            X[:, :6], labels[:, :6]
        )
        long = model.predict_proba(X)
        np.testing.assert_allclose(
            model.predict_proba(X[:, 6:], continue_series=True), long[:, 6:], atol=1e-9
        )
        long_labels = model.predict(X)[:, 6:]
        assert not np.array_equal(model.predict(X[:, 6:]), long_labels)
        np.testing.assert_array_equal(
            model.predict(X[:, 6:], continue_series=True), long_labels
        )
        assert model.score(X[:, 6:], long_labels, continue_series=True) == 1.0

    def test_the_one_pass_runs_the_sequences_in_chunks(self, monkeypatch, seq_one):
        X, y = seq_one
        # Every chunk prepares the start state on the hidden qubits.
        model = self._model("default", start_state="plus")
        long = clone(model).fit(X[:, :6], y[:, :6]).predict(X)
        # Room for two density matrices of three qubits: two chunks of two sequences.
        monkeypatch.setattr("eigenkit.reservoir.driver._STATEVECTOR_BATCH", 2 * 4**3)
        rows, real = [], Circuit.density_matrix
        monkeypatch.setattr(
            Circuit,
            "density_matrix",
            lambda self, w, x, **k: rows.append(len(x)) or real(self, w, x, **k),
        )
        model.fit(X[:, :6], y[:, :6])
        np.testing.assert_allclose(
            model.predict(X[:, 6:], continue_series=True), long[:, 6:], atol=1e-12, rtol=0
        )
        assert set(rows) == {2}

    @pytest.mark.parametrize("case", ["stateless", "default"])
    def test_the_continuation_does_not_alias_the_training_data(self, seq_one, case):
        X, y = seq_one
        X = X[:, :6].copy()
        model = self._model(case).fit(X, y[:, :6])
        saved = model._continuation
        held = saved.history if saved.history is not None else saved.vector
        assert not np.shares_memory(held, X)
        later = seq_one[0][:, 6:]
        expected = model.predict(later, continue_series=True)
        X[:] = 0.0
        np.testing.assert_array_equal(
            model.predict(later, continue_series=True), expected
        )

    def test_needs_the_same_number_of_sequences(self, seq_one):
        X, y = seq_one
        model = self._model("rolling").fit(X, y)
        with pytest.raises(ValueError, match="sequences"):
            model.predict(X[:2], continue_series=True)

    def test_a_model_saved_without_the_continuation_says_so(self, tmp_path, seq_one):
        X, y = seq_one
        model = self._model("rolling").fit(X, y)
        model._continuation = ReservoirState()  # as loaded from a bundle without it
        model.save(tmp_path / "qrc")
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc")
        with pytest.raises(ValueError, match="refit"):
            loaded.predict(X, continue_series=True)

    def test_a_provider_that_does_not_carry_the_saved_state_says_so(
        self, tmp_path, seq_one
    ):
        pytest.importorskip("qiskit_aer")
        X, y = seq_one
        self._model("default").fit(X[:, :6], y[:, :6]).save(tmp_path / "qrc")
        # Aer's statevector replays each step, which needs the inputs of fit.
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc", provider="qiskit-aer")
        message = (
            "starts from the density matrix that fit carried, and provider "
            "'qiskit-aer' does not carry one"
        )
        with pytest.raises(ValueError, match=message):
            loaded.predict(X[:, 6:], continue_series=True)

    @pytest.mark.parametrize("case", ["default", "statevector", "rolling reset"])
    def test_save_and_load_keep_the_continuation(self, tmp_path, seq_one, case):
        X, y = seq_one
        model = self._model(case).fit(X[:, :6], y[:, :6])
        model.save(tmp_path / "qrc")
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc")
        np.testing.assert_allclose(
            loaded.predict(X[:, 6:], continue_series=True),
            model.predict(X[:, 6:], continue_series=True),
            atol=1e-9,
        )


# The rolling window is checked through compare, in test_timeseries_mode.py.
@pytest.mark.parametrize("case", ["statevector", "stateless"])
def test_a_change_in_a_future_input_leaves_earlier_features_unchanged(seq_one, case):
    X, y = seq_one
    model = _policy_model(case, start_state="zero", provider="numpy").fit(X, y)
    changed = X.copy()
    changed[:, 6:] += 0.5
    before, after = model.predict(X), model.predict(changed)
    np.testing.assert_array_equal(before[:, :6], after[:, :6])
    assert np.abs(before[:, 6:] - after[:, 6:]).max() > 1e-3


class TestValidation:
    def test_bad_state_policy_raises(self, seq_reg):
        X, y = seq_reg
        with pytest.raises(ValueError, match="state_policy"):
            QuantumReservoirRegressor(_reg_blocks(), state_policy="nope").fit(X, y)

    def test_X_must_be_3d(self):
        with pytest.raises(ValueError, match="3-D"):
            QuantumReservoirRegressor(_reg_blocks()).fit(np.zeros((4, 2)), np.zeros(4))

    def test_washout_too_large_raises(self, seq_reg):
        X, y = seq_reg  # T == 5
        with pytest.raises(ValueError, match="washout"):
            QuantumReservoirRegressor(_reg_blocks(), washout=5).fit(X, y)

    def test_washout_trains_on_remaining(self, seq_reg):
        X, y = seq_reg
        model = QuantumReservoirRegressor(_reg_blocks(), washout=2).fit(X, y)
        assert model.predict(X).shape == (6, 5)  # predictions still cover all T

    def test_an_encoding_narrower_than_the_mode_says_how_many_values(self, seq_one):
        X, y = seq_one
        # "hybrid" reads the feature of X and the previous value of y at each step.
        model = QuantumReservoirRegressor(_hidden_blocks(), input_mode="hybrid")
        with pytest.raises(ValueError, match=r"n_inputs=1: it must encode the 2 value"):
            model.fit(X, y)


class TestSerialization:
    def test_regressor_roundtrip(self, tmp_path, seq_reg):
        X, y = seq_reg
        model = QuantumReservoirRegressor(_reg_blocks()).fit(X, y)
        before = model.predict(X)
        model.save(tmp_path / "qrc")
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc")
        np.testing.assert_allclose(before, loaded.predict(X), rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("block_class", [PauliEncoding, ExponentialEncoding])
    def test_a_copy_encoding_survives_a_bundle(self, tmp_path, seq_reg, block_class):
        X, y = seq_reg
        blocks = [
            block_class(in_features=2, copies=3, scale=0.5),
            Variational(depth=1),
        ]
        model = QuantumReservoirRegressor(blocks, input_reset=False).fit(X, y)
        model.save(tmp_path / "qrc")
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc")
        assert loaded.blocks[0] == blocks[0]
        np.testing.assert_allclose(
            model.predict(X), loaded.predict(X), rtol=1e-6, atol=1e-6
        )

    def test_classifier_roundtrip(self, tmp_path, seq_clf):
        X, y = seq_clf
        model = QuantumReservoirClassifier(_reg_blocks()).fit(X, y)
        before = model.predict(X)
        model.save(tmp_path / "qrc_clf")
        loaded = QuantumReservoirClassifier.load(tmp_path / "qrc_clf")
        np.testing.assert_array_equal(before, loaded.predict(X))

    def test_a_bundle_without_start_state_loads_as_zero(self, tmp_path, seq_one):
        X, y = seq_one
        model = QuantumReservoirRegressor(_hidden_blocks(), start_state="zero")
        model.fit(X, y).save(tmp_path / "new")
        with zipfile.ZipFile(tmp_path / "new.eigenkit") as new:
            with zipfile.ZipFile(tmp_path / "old.eigenkit", "w") as old:
                for item in new.infolist():
                    data = new.read(item.filename)
                    if item.filename == "state/start_state.json":
                        continue
                    if item.filename == "params.json":
                        params = json.loads(data)
                        del params["start_state"]
                        data = json.dumps(params)
                    old.writestr(item.filename, data)
        loaded = QuantumReservoirRegressor.load(tmp_path / "old")
        assert loaded.start_state == "zero"
        np.testing.assert_allclose(loaded.predict(X), model.predict(X), atol=1e-12)

    def test_a_start_state_given_as_amplitudes_survives_save_and_load(
        self, tmp_path, seq_one
    ):
        X, y = seq_one
        amplitudes = np.array([1, 1j, -1, 0.5 - 0.5j]) / np.sqrt(3.5)
        model = QuantumReservoirRegressor(_hidden_blocks(), start_state=amplitudes)
        model.fit(X, y).save(tmp_path / "qrc")
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc")
        np.testing.assert_array_equal(loaded.start_state, amplitudes)
        np.testing.assert_allclose(loaded.predict(X), model.predict(X), atol=1e-12)

    @pytest.mark.parametrize(
        "name", ["carry-1.1.0", "leaky-1.1.0", "carry-continuation", "leaky-continuation"]
    )
    def test_a_bundle_of_a_deprecated_policy_loads_with_the_warning(self, name):
        # Saved by eigenkit 1.1.0, and by the format after it, which keeps the end
        # state of fit, with the predictions that they gave then.
        saved = np.load(BUNDLES / "predictions.npz")
        message = {
            "carry": "state_policy='carry' is deprecated",
            "leaky": r"LeakyCarry \(state_policy='leaky' and leak",
        }[name.split("-")[0]]
        with pytest.warns(FutureWarning, match=message):
            model = QuantumReservoirRegressor.load(BUNDLES / f"{name}.eigenkit")
        np.testing.assert_allclose(
            model.predict(saved["X"]), saved[name], atol=1e-12, rtol=0
        )
        if f"{name}-later" in saved:
            np.testing.assert_allclose(
                model.predict(saved["later"], continue_series=True),
                saved[f"{name}-later"],
                atol=1e-12,
                rtol=0,
            )

    def test_load_via_load_model(self, tmp_path, seq_reg):
        from eigenkit.qml import load_model

        X, y = seq_reg
        model = QuantumReservoirRegressor(_reg_blocks()).fit(X, y)
        model.save(tmp_path / "qrc")
        loaded = load_model(tmp_path / "qrc")
        assert isinstance(loaded, QuantumReservoirRegressor)
        np.testing.assert_allclose(
            model.predict(X), loaded.predict(X), rtol=1e-6, atol=1e-6
        )


BUNDLES = Path(__file__).parent / "data"


def _washout_case(kind, seq_one):
    X, y = seq_one
    if kind == "regressor":
        return QuantumReservoirRegressor, X, y, r2_score
    return QuantumReservoirClassifier, X, (y > 0).astype(int), accuracy_score


class TestScoreWashout:
    @pytest.mark.parametrize("kind", ["regressor", "classifier"])
    def test_score_leaves_out_the_washout_steps_of_a_new_series_only(self, seq_one, kind):
        cls, X, y, metric = _washout_case(kind, seq_one)
        model = cls(_hidden_blocks(), washout=2).fit(X[:, :6], y[:, :6])
        preds = model.predict(X[:, :6])
        expected = metric(y[:, 2:6].reshape(-1), preds[:, 2:].reshape(-1))
        assert metric(y[:, :6].reshape(-1), preds.reshape(-1)) != expected
        assert model.score(X[:, :6], y[:, :6]) == pytest.approx(expected, rel=1e-12)
        # A series that continues the one of `fit` has no start-up steps.
        later = model.predict(X[:, 6:], continue_series=True)
        expected = metric(y[:, 6:].reshape(-1), later.reshape(-1))
        assert metric(y[:, 8:].reshape(-1), later[:, 2:].reshape(-1)) != expected
        score = model.score(X[:, 6:], y[:, 6:], continue_series=True)
        assert score == pytest.approx(expected, rel=1e-12)

    def test_a_series_not_longer_than_the_washout_raises(self, seq_one):
        X, y = seq_one
        model = QuantumReservoirRegressor(_hidden_blocks(), washout=3).fit(X, y)
        with pytest.raises(ValueError, match="washout=3 >= n_timesteps=3"):
            model.score(X[:, :3], y[:, :3])

    @pytest.mark.parametrize("regressor", REGRESSORS)
    @pytest.mark.parametrize("mode", READING_MODES)
    def test_score_follows_predict_in_each_mode(self, seq_one, mode, regressor):
        X, y = seq_one
        model = REGRESSORS[regressor](input_mode=mode, washout=2)
        model.fit(_drive(mode, X[:, :5]), y[:, :5])
        preds = model.predict(_drive(mode, X), y)
        expected = r2_score(y[:, 2:].reshape(-1), preds[:, 2:].reshape(-1))
        assert model.score(_drive(mode, X), y) == pytest.approx(expected, rel=1e-12)
        # The closed loop continues fit, so every step counts, and y is the target only.
        model.set_params(feedback="closed_loop")
        drive = _drive(mode, X[:, 5:])  # 4 sequences of 5 steps
        closed = model.predict(drive, n_steps=5 if drive is None else None)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            score = model.score(drive, y[:, 5:])
        expected = r2_score(y[:, 5:].reshape(-1), closed.reshape(-1))
        assert score == pytest.approx(expected, rel=1e-12)


@pytest.fixture
def seq_ranges():
    """Training data with a wide and a constant feature, and a wider test set."""
    rng = np.random.default_rng(3)
    X = np.stack([rng.uniform(10, 15, (6, 8)), np.full((6, 8), 0.7)], axis=-1)
    y = np.sin(X[:, :, 0])
    X_test = np.stack([rng.uniform(8, 18, (3, 8)), np.full((3, 8), 0.9)], axis=-1)
    return X, y, X_test


class TestScaleInputs:
    @staticmethod
    def _unit(scaler, X):
        return scaler.transform(X.reshape(-1, 2)).reshape(X.shape)

    def test_inputs_are_mapped_like_minmaxscaler_without_clipping(self, seq_ranges):
        X, y, X_test = seq_ranges
        scaler = MinMaxScaler().fit(X.reshape(-1, 2))
        scaled = QuantumReservoirRegressor(_reg_blocks(), scale_inputs=True).fit(X, y)
        manual = QuantumReservoirRegressor(_reg_blocks()).fit(self._unit(scaler, X), y)
        unit_test = self._unit(scaler, X_test)
        assert unit_test.max() > 1 and unit_test.min() < 0
        np.testing.assert_allclose(
            scaled.predict(X_test), manual.predict(unit_test), atol=1e-12
        )
        clipped = manual.predict(np.clip(unit_test, 0, 1))
        assert not np.allclose(scaled.predict(X_test), clipped, atol=1e-6)

    def test_scale_inputs_takes_the_range_of_the_series(self):
        s = np.random.default_rng(4).uniform(1, 3, (3, 12))
        scaled = QuantumReservoirRegressor(
            _hidden_blocks(), input_mode="autoregressive", scale_inputs=True
        ).fit(y=s)
        # The 0 before the first step is mapped like every other value.
        previous = np.concatenate([np.zeros((3, 1)), s[:, :-1]], axis=1)[..., None]
        unit = (previous - s.min()) / (s.max() - s.min())
        manual = QuantumReservoirRegressor(_hidden_blocks()).fit(unit, s)
        np.testing.assert_allclose(
            scaled.predict(y=s), manual.predict(unit), atol=1e-12, rtol=0
        )

    @pytest.mark.parametrize(
        "cls", [QuantumReservoirRegressor, QuantumReservoirClassifier]
    )
    def test_save_and_load_keep_the_range(self, tmp_path, seq_ranges, cls):
        X, y, X_test = seq_ranges
        target = y if cls is QuantumReservoirRegressor else (y > 0).astype(int)
        model = cls(_reg_blocks(), scale_inputs=True).fit(X, target)
        model.save(tmp_path / "qrc")
        loaded = cls.load(tmp_path / "qrc")
        predict = getattr(model, "predict_proba", model.predict)
        np.testing.assert_allclose(
            getattr(loaded, "predict_proba", loaded.predict)(X_test),
            predict(X_test),
            atol=1e-12,
        )


@pytest.fixture
def series():
    """Two sine series of 40 steps, and for each step the value of the next one."""
    t = np.arange(41)
    phases = np.array([0.0, 1.0])[:, None]
    s = np.sin(0.4 * t + phases) + 0.3 * np.sin(0.9 * t)
    return s[:, :-1, None], s[:, 1:]


RIDGES = [1e-10, 1e-6, 1e-3, 1e-1, 10.0, 1e3]


class TestTuneRidge:
    @pytest.mark.parametrize(
        "cv, splitter",
        [
            (None, TimeSeriesSplit()),
            (TimeSeriesSplit(3, gap=5), TimeSeriesSplit(3, gap=5)),
            (7, TimeSeriesSplit(7)),
        ],
        ids=["default", "with a gap", "number of folds"],
    )
    def test_one_series_picks_the_ridge_of_grid_search_on_the_same_rows(
        self, cv, splitter
    ):
        t = np.arange(41)
        s = np.sin(0.4 * t + 2.0) + 0.3 * np.sin(0.9 * t)
        X, y = s[None, :-1, None], s[None, 1:]
        model = QuantumReservoirRegressor(_hidden_blocks(), washout=8)
        best = model.tune_ridge(X, y, RIDGES, cv=cv)
        rows = model.fit(X, y)._features(X)[0, 8:]
        grid = GridSearchCV(Ridge(), {"alpha": RIDGES}, cv=splitter).fit(rows, y[0, 8:])
        assert best == grid.best_params_["alpha"]

    def test_several_series_share_the_folds_of_the_time_axis(self, series):
        X, y = series
        model = QuantumReservoirRegressor(_hidden_blocks(), washout=8)
        best = model.tune_ridge(X, y, RIDGES)
        rows = model.fit(X, y)._features(X)[:, 8:]
        n_series, n_steps, n_features = rows.shape
        index = np.arange(n_series * n_steps).reshape(n_series, n_steps)
        folds = [
            (index[:, train].ravel(), index[:, test].ravel())
            for train, test in TimeSeriesSplit().split(np.arange(n_steps))
        ]
        grid = GridSearchCV(Ridge(), {"alpha": RIDGES}, cv=folds).fit(
            rows.reshape(-1, n_features), y[:, 8:].reshape(-1)
        )
        assert best == grid.best_params_["alpha"]

    def test_scale_inputs_takes_each_range_from_the_training_steps_of_its_fold(
        self, monkeypatch
    ):
        # A falling trend: the largest input is in the washout steps and the
        # smallest after each fold's training steps.
        t = np.arange(61)
        s = np.sin(0.4 * t) - 0.05 * t
        X, y = s[None, :-1, None], s[None, 1:]
        scaled = []
        real = qrc._measure
        monkeypatch.setattr(
            qrc, "_measure", lambda *a, **k: scaled.append(a[2]) or real(*a, **k)
        )
        model = QuantumReservoirRegressor(_hidden_blocks(), washout=8, scale_inputs=True)
        model.tune_ridge(X, y, RIDGES)
        folds = list(TimeSeriesSplit().split(np.arange(X.shape[1] - 8)))
        assert len(scaled) == len(folds)
        for inputs, (train, _) in zip(scaled, folds):
            # The washout steps and the fold's training steps span [0, 1].
            fitted = inputs[:, : 9 + train[-1]]
            assert (fitted.min(), fitted.max()) == (0.0, 1.0)

    @pytest.mark.parametrize("scale_inputs", [False, True])
    def test_an_autoregressive_model_reads_the_previous_values(
        self, monkeypatch, scale_inputs
    ):
        # A falling series: each fold's training steps end on its smallest value.
        t = np.arange(61)
        s = (5 + np.sin(0.4 * t) - 0.05 * t)[None]
        read = []
        real = qrc._measure
        monkeypatch.setattr(
            qrc, "_measure", lambda *a, **k: read.append(a[2]) or real(*a, **k)
        )
        QuantumReservoirRegressor(
            _hidden_blocks(),
            input_mode="autoregressive",
            washout=8,
            scale_inputs=scale_inputs,
        ).tune_ridge(None, s, RIDGES)
        previous = np.concatenate([[[0.0]], s[:, :-1]], axis=1)[..., None]
        expected = [previous]  # the reservoir runs once over the inputs as they are
        if scale_inputs:  # once for each fold, with the range of its first steps
            folds = TimeSeriesSplit().split(np.arange(s.shape[1] - 8))
            fitted = [s[:, : 9 + train[-1]] for train, _ in folds]
            expected = [(previous - v.min()) / np.ptp(v) for v in fitted]
        assert len(read) == len(expected)
        for inputs, want in zip(read, expected):
            np.testing.assert_allclose(inputs, want, atol=1e-15, rtol=0)

    def test_the_reservoir_runs_once(self, monkeypatch, series):
        X, y = series
        calls = []
        real = qrc._measure
        monkeypatch.setattr(
            qrc, "_measure", lambda *a, **k: calls.append(a) or real(*a, **k)
        )
        QuantumReservoirRegressor(_hidden_blocks(), washout=8).tune_ridge(X, y, RIDGES)
        assert len(calls) == 1

    def test_the_model_is_not_fitted_or_changed(self, series):
        X, y = series
        unfitted = QuantumReservoirRegressor(_hidden_blocks(), washout=8, ridge=0.5)
        unfitted.tune_ridge(X, y, RIDGES)
        assert unfitted.ridge == 0.5
        with pytest.raises(NotFittedError):
            unfitted.predict(X)
        fitted = QuantumReservoirRegressor(
            _hidden_blocks(), washout=8, scale_inputs=True
        ).fit(X, y)
        before = fitted.predict(X)
        fitted.tune_ridge(3 * X, y, RIDGES)
        np.testing.assert_array_equal(fitted.predict(X), before)

    @pytest.mark.parametrize(
        "options, ridges, message",
        [
            ({}, [], "ridges"),
            ({}, [1e-3, -1.0], "ridges"),
            ({"washout": 40}, [1e-3], "washout"),
            ({"readout": Ridge()}, [1e-3], "readout"),
        ],
        ids=["empty", "negative", "washout", "readout"],
    )
    def test_invalid_calls_raise(self, series, options, ridges, message):
        X, y = series
        model = QuantumReservoirRegressor(_hidden_blocks(), **{"washout": 8, **options})
        with pytest.raises(ValueError, match=message):
            model.tune_ridge(X, y, ridges)

    def test_y_with_another_number_of_timesteps_raises(self, series):
        X, y = series
        model = QuantumReservoirRegressor(_hidden_blocks(), washout=8)
        with pytest.raises(ValueError, match="y has shape"):
            model.tune_ridge(X[:, :-1], y, RIDGES)


FAMILY = RandomGates.preset("G3", n_qubits=3, n_gates=20)


def _family_model(block, **kwargs):
    return QuantumReservoirRegressor(
        [Encoding(in_features=1, rotation="RY"), block], input_reset=False, **kwargs
    )


class TestFamily:
    def test_a_family_is_drawn_with_random_state(self, series):
        X, y = series
        drawn = _family_model(FAMILY, random_state=7).fit(X, y)
        fixed = _family_model(FAMILY.sample(random_state=7), random_state=7).fit(X, y)
        other = _family_model(FAMILY, random_state=8).fit(X, y)
        np.testing.assert_allclose(drawn.predict(X), fixed.predict(X), atol=1e-12)
        assert not np.allclose(drawn.predict(X), other.predict(X), atol=1e-3)
        assert drawn.blocks[1] is FAMILY

    def test_a_second_family_draws_another_circuit(self, series):
        X, y = series
        encoding = Encoding(in_features=1, rotation="RY")
        both = QuantumReservoirRegressor(
            [encoding, FAMILY, FAMILY], input_reset=False, random_state=7
        ).fit(X, y)
        twice = QuantumReservoirRegressor(
            [encoding, *[FAMILY.sample(random_state=7)] * 2],
            input_reset=False,
            random_state=7,
        ).fit(X, y)
        assert not np.allclose(both.predict(X), twice.predict(X), atol=1e-3)

    def test_save_and_load_keep_the_drawn_reservoir(self, tmp_path, series):
        X, y = series
        model = _family_model(FAMILY, random_state=None).fit(X, y)
        model.save(tmp_path / "qrc")
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc")
        np.testing.assert_allclose(loaded.predict(X), model.predict(X), atol=1e-12)

    def test_reservoir_report_reads_the_drawn_reservoir(self, series):
        pytest.importorskip("pandas")
        X, y = series
        spacing = []
        for block in (FAMILY, FAMILY.sample(random_state=7)):
            model = _family_model(block, random_state=7).fit(X, y)
            metrics, _ = reservoir_report(model, X, n_instances=2, n_steps=22)
            spacing.append(
                dict(zip(metrics["metric"], metrics["value"]))["level spacing ratio"]
            )
        assert spacing[0] == spacing[1]


CLOSED = {"feedback": "closed_loop"}
# The mode that the model is fitted in (None: not fitted), the parameters set after
# it, the call, and the message.
ARGUMENT_ERRORS = {
    "input_mode in fit": (
        None,
        {"input_mode": "lagged"},
        lambda m, X, y: m.fit(X, y),
        "input_mode must be",
    ),
    "input_mode in predict": (
        "exogenous",
        {"input_mode": "lagged"},
        lambda m, X, y: m.predict(X),
        "input_mode must be",
    ),
    "input_mode in score": (
        "exogenous",
        {"input_mode": "lagged"},
        lambda m, X, y: m.score(y=y),
        "input_mode must be",
    ),
    "input_mode in tune_ridge": (
        None,
        {"input_mode": "lagged"},
        lambda m, X, y: m.tune_ridge(X, y, [1.0]),
        "input_mode must be",
    ),
    "feedback": (
        None,
        {"feedback": "free"},
        lambda m, X, y: m.fit(X, y),
        "feedback must be",
    ),
    "a closed loop before fit": (
        None,
        {"input_mode": "autoregressive", **CLOSED},
        lambda m, X, y: m.predict(n_steps=3),
        "not fitted",
    ),
    "a drive for autoregressive": (
        "autoregressive",
        {},
        lambda m, X, y: m.predict(X, y),
        "takes no X",
    ),
    "no drive": (
        "hybrid",
        {},
        lambda m, X, y: m.predict(y=y),
        "reads the drive X at every step; pass X$",
    ),
    "a series alone for exogenous": (
        None,
        {},
        lambda m, X, y: m.fit(y=y),
        "pass X, or set input_mode='autoregressive'",
    ),
    "no targets": (None, {}, lambda m, X, y: m.fit(X), "one target for each timestep"),
    "targets of other timesteps": (
        None,
        {},
        lambda m, X, y: m.fit(X, y[:, 1:]),
        "y has shape",
    ),
    "targets of one sequence": (
        None,
        {"input_mode": "autoregressive"},
        lambda m, X, y: m.fit(y=y[0]),
        "y must have shape",
    ),
    "previous values for exogenous": (
        "exogenous",
        {},
        lambda m, X, y: m.predict(X, y),
        "reads no previous value",
    ),
    "n_steps with the teacher": (
        "autoregressive",
        {},
        lambda m, X, y: m.predict(y=y, n_steps=3),
        "n_steps is the length.*; set feedback='closed_loop' to run one",
    ),
    "n_steps for hybrid": (
        "hybrid",
        CLOSED,
        lambda m, X, y: m.predict(X, n_steps=3),
        "here the steps come from X or y$",
    ),
    "n_steps of 0": (
        "autoregressive",
        CLOSED,
        lambda m, X, y: m.predict(n_steps=0),
        "an integer of at least 1",
    ),
    "n_steps of True": (
        "autoregressive",
        CLOSED,
        lambda m, X, y: m.predict(n_steps=True),
        "an integer of at least 1",
    ),
    "n_steps of 2.0": (
        "autoregressive",
        CLOSED,
        lambda m, X, y: m.predict(n_steps=2.0),
        "an integer of at least 1",
    ),
    "no n_steps": (
        "autoregressive",
        CLOSED,
        lambda m, X, y: m.predict(),
        "needs n_steps",
    ),
    "n_steps and y of other steps": (
        "autoregressive",
        CLOSED,
        lambda m, X, y: m.predict(y=y, n_steps=3),
        "differs from the 10 steps of y",
    ),
    "no true previous values": (
        "autoregressive",
        {},
        lambda m, X, y: m.predict(),
        "reads the true previous values",
    ),
    "a closed loop of other sequences": (
        "hybrid",
        CLOSED,
        lambda m, X, y: m.predict(X[:2]),
        "continues the 4 sequences of fit",
    ),
    "a closed loop of other sequences in y": (
        "autoregressive",
        CLOSED,
        lambda m, X, y: m.predict(y=y[:2]),
        "continues the 4 sequences of fit, got 2 in y",
    ),
    "a closed-loop score of other sequences": (
        "autoregressive",
        CLOSED,
        lambda m, X, y: m.score(y=y[:2]),
        "continues the 4 sequences of fit, got 2 in y",
    ),
    "a continuation of other sequences": (
        "autoregressive",
        {},
        lambda m, X, y: m.predict(y=y[:2], continue_series=True),
        "needs the 4 sequences of fit",
    ),
}


class TestInputModes:
    @pytest.mark.parametrize("case", ["default", "rolling reset"])
    @pytest.mark.parametrize("mode", READING_MODES)
    def test_an_autoregressive_or_hybrid_model_is_the_exogenous_one_on_the_previous_values(
        self, seq_one, case, mode
    ):
        X, y = seq_one
        model = _policy_model(case, input_mode=mode).fit(_drive(mode, X), y)
        previous = np.concatenate([np.zeros((4, 1)), y[:, :-1]], axis=1)[..., None]
        read = previous if mode == "autoregressive" else np.concatenate([X, previous], -1)
        exogenous = clone(model).set_params(input_mode="exogenous").fit(read, y)
        np.testing.assert_allclose(
            model.predict(_drive(mode, X), y), exogenous.predict(read), atol=1e-12, rtol=0
        )
        assert model.score(_drive(mode, X), y) == pytest.approx(
            exogenous.score(read, y), rel=1e-12
        )

    @pytest.mark.filterwarnings("ignore:Rolling\\(window=None\\) cannot carry")
    @pytest.mark.parametrize(
        "case", ["default", "statevector", "rolling reset", "replay"]
    )
    @pytest.mark.parametrize("mode", READING_MODES)
    def test_the_closed_loop_is_the_teacher_steps_with_its_predictions_fed_back(
        self, seq_one, case, mode
    ):
        X, y = seq_one
        model = _policy_model(case, input_mode=mode, **CLOSED)
        model.fit(_drive(mode, X[:, :6]), y[:, :6])
        drive = _drive(mode, X[:, 6:])
        closed = model.predict(drive, n_steps=4 if drive is None else None)
        teacher = copy.copy(model).set_params(feedback="teacher")
        fed = np.zeros((4, 0))
        for j in range(4):
            true = np.concatenate([fed, np.zeros((4, 1))], axis=1)  # the 0 is not read
            step = teacher.predict(
                None if drive is None else drive[:, : j + 1], true, continue_series=True
            )
            fed = np.concatenate([fed, step[:, -1:]], axis=1)
        np.testing.assert_allclose(closed, fed, atol=1e-12, rtol=0)
        assert model.run_record_.circuits == 4 * len(y)  # one per step and sequence

    def test_the_closed_loop_feeds_back_every_output(self, seq_one):
        _, y = seq_one
        y = np.stack([y, 0.5 * y], axis=-1)  # two outputs, both read at the next step
        model = QuantumReservoirRegressor(
            _hidden_blocks(2), input_mode="autoregressive", **CLOSED
        ).fit(y=y[:, :6])
        closed = model.predict(n_steps=2)
        assert closed.shape == (4, 2, 2)
        teacher = copy.copy(model).set_params(feedback="teacher")
        first = teacher.predict(y=np.zeros((4, 1, 2)), continue_series=True)[:, -1]
        true = np.stack([first, np.zeros((4, 2))], axis=1)
        second = teacher.predict(y=true, continue_series=True)[:, -1]
        np.testing.assert_allclose(
            closed, np.stack([first, second], axis=1), atol=1e-12, rtol=0
        )

    @pytest.mark.parametrize(
        "window, n_steps",
        [(None, 4), (None, 18), (30, 18), (3, 21)],
        ids=["every input", "every input too wide", "a long window too wide", "a window"],
    )
    def test_a_replay_warns_and_checks_the_width_as_the_teacher_does(
        self, window, n_steps
    ):
        # Aer's statevector writes each input on fresh qubits: 6 + 18 inputs and the
        # 2 hidden qubits need 26 qubits, above its 24, and a window of 3 needs 5.
        s = np.sin(0.3 * np.arange(30))[None]
        model = _policy_model("replay", input_mode="autoregressive", window=window)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(y=s[:, :6])

        def notes(**arrays):
            """The replay warnings of a continuation, and the error that it raises."""
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    model.predict(**arrays)
                    error = None
                except ValueError as e:
                    error = str(e)
            texts = [str(w.message) for w in caught]
            return [text for text in texts if "cannot carry" in text], error

        teacher = notes(y=s[:, 6 : 6 + n_steps], continue_series=True)
        model.set_params(**CLOSED)
        assert notes(n_steps=n_steps) == teacher
        assert len(teacher[0]) == int(window is None and n_steps == 4)

    def test_save_and_load_keep_the_closed_loop(self, tmp_path, seq_one):
        _, y = seq_one
        model = _policy_model("default", input_mode="autoregressive", **CLOSED).fit(y=y)
        model.save(tmp_path / "qrc")
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc")
        np.testing.assert_allclose(
            loaded.predict(n_steps=4), model.predict(n_steps=4), atol=1e-12, rtol=0
        )

    def test_a_model_saved_without_the_last_target_says_so(self, tmp_path, seq_one):
        _, y = seq_one
        model = _policy_model("default", input_mode="autoregressive", **CLOSED).fit(y=y)
        model._last_target = None  # as loaded from a bundle without it
        model.save(tmp_path / "qrc")
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc")
        with pytest.raises(ValueError, match="refit"):
            loaded.predict(n_steps=3)

    @pytest.mark.parametrize(
        "regressor, fitted, params, call, message",
        [
            pytest.param(regressor, *case, id=f"{regressor}-{name}")
            for regressor in REGRESSORS
            for name, case in ARGUMENT_ERRORS.items()
            if regressor == "qrc" or "tune_ridge" not in name  # the ESN has none
        ],
    )
    def test_predict_takes_the_arrays_of_its_input_mode(
        self, seq_one, regressor, fitted, params, call, message
    ):
        X, y = seq_one
        model = REGRESSORS[regressor](input_mode=fitted or "exogenous")
        if fitted:
            model.fit(_drive(fitted, X), y)
        with pytest.raises(ValueError, match=message):
            call(model.set_params(**params), X, y)

    @pytest.mark.parametrize("regressor", REGRESSORS)
    def test_a_closed_loop_given_y_warns_and_predicts_its_steps(self, seq_one, regressor):
        _, y = seq_one
        model = REGRESSORS[regressor](input_mode="autoregressive", **CLOSED)
        model.fit(y=y[:, :5])
        with pytest.warns(UserWarning, match="not used: it predicts 5 steps") as caught:
            given = model.predict(y=y[:, 5:])  # 4 sequences of 5 steps
        assert [w.filename for w in caught] == [__file__]
        np.testing.assert_array_equal(given, model.predict(n_steps=5))

    @pytest.mark.parametrize("regressor", REGRESSORS)
    def test_an_exogenous_model_ignores_feedback(self, seq_one, regressor):
        X, y = seq_one
        model = REGRESSORS[regressor]().fit(X, y)
        predictions, score = model.predict(X), model.score(X, y)
        model.set_params(feedback="closed_loop")
        np.testing.assert_array_equal(model.predict(X), predictions)
        assert model.score(X, y) == score

    @pytest.mark.parametrize("regressor", REGRESSORS)
    def test_predict_refuses_another_width_than_fit(self, seq_one, regressor):
        # Scaled with the range of two columns, one column would be read as both.
        X, y = seq_one
        X2, y2 = np.concatenate([X, 0.5 * X], -1), np.stack([y, 0.5 * y], -1)

        def build(**params):
            if regressor == "qrc":
                return QuantumReservoirRegressor(_hidden_blocks(2), **params)
            return EchoStateRegressor(n_nodes=5, washout=0, **params)

        model = build(input_mode="autoregressive", scale_inputs=True).fit(y=y2)
        with pytest.raises(ValueError, match=r"the 2 output\(s\) of fit, got 1"):
            model.predict(y=y)
        model = build(scale_inputs=True).fit(X2, y)
        with pytest.raises(ValueError, match=r"the 2 feature\(s\) of fit, got 1"):
            model.predict(X)


class TestReadout:
    def test_ridge_as_the_readout_equals_the_closed_form(self, seq_one):
        X, y = seq_one
        closed = QuantumReservoirRegressor(_hidden_blocks(), ridge=1e-3).fit(X, y)
        sklearn_ridge = QuantumReservoirRegressor(
            _hidden_blocks(), readout=Ridge(alpha=1e-3)
        ).fit(X, y)
        np.testing.assert_allclose(
            sklearn_ridge.predict(X), closed.predict(X), atol=1e-12
        )

    def test_an_svr_readout_is_cloned_and_survives_a_bundle(self, tmp_path, seq_one):
        X, y = seq_one
        svr = SVR(kernel="rbf", C=10.0)
        model = QuantumReservoirRegressor(_hidden_blocks(), readout=svr).fit(X, y)
        with pytest.raises(NotFittedError):
            check_is_fitted(svr)
        model.save(tmp_path / "qrc")
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc")
        np.testing.assert_allclose(loaded.predict(X), model.predict(X), atol=1e-12)
        assert isinstance(loaded.readout, SVR)
        assert loaded.readout.get_params() == svr.get_params()

    def test_predictions_have_the_shape_of_the_targets_of_fit(self, seq_one):
        _, y = seq_one
        y = y[..., None]  # one output, as (n_sequences, n_timesteps, 1)
        model = QuantumReservoirRegressor(
            _hidden_blocks(), readout=SVR(), input_mode="autoregressive"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # SVR asks for 1-D targets
            model.fit(y=y)
        assert model.predict(y=y).shape == (4, 10, 1)
        assert model.set_params(**CLOSED).predict(n_steps=3).shape == (4, 3, 1)

    def test_several_outputs_with_a_multi_output_readout(self, seq_reg):
        X, y1 = seq_reg
        y = np.stack([y1, -y1], axis=-1)
        model = QuantumReservoirRegressor(
            _reg_blocks(), readout=MultiOutputRegressor(SVR())
        ).fit(X, y)
        one = QuantumReservoirRegressor(_reg_blocks(), readout=SVR()).fit(X, y1)
        np.testing.assert_allclose(
            model.predict(X)[..., 0], one.predict(X), atol=1e-12, rtol=0
        )


def _hidden_circuit():
    return Circuit(assemble(_hidden_blocks()), all_z(3), "numpy")


STARTS = {
    "default": (
        {},
        lambda start, X: measure_reservoir(
            _hidden_circuit(), Rolling(), X, np.empty(0), start_state=start
        )[0],
    ),
    "statevector": (
        dict(input_reset=False),
        lambda start, X: pauli_z_features(
            run_reservoir(
                _hidden_circuit(),
                Rolling(input_reset=False),
                X,
                np.empty(0),
                start_state=start,
            )
        ),
    ),
    "rolling": (
        dict(state_policy="rolling", window=2, input_reset=True),
        lambda start, X: measure_reservoir(
            _hidden_circuit(),
            Rolling(2, input_reset=True),
            X,
            np.empty(0),
            start_state=start,
        )[0],
    ),
}


class TestStartStateAndVirtualNodes:
    @pytest.mark.parametrize(
        "path, start_state",
        [("default", "plus"), ("statevector", "plus"), ("rolling", "plus")],
        ids=["plus", "plus-statevector", "plus-rolling"],
    )
    def test_the_hidden_qubits_start_in_start_state(self, seq_one, path, start_state):
        X, y = seq_one
        kwargs, reference = STARTS[path]
        options = {} if start_state is None else {"start_state": start_state}
        model = QuantumReservoirRegressor(_hidden_blocks(), **kwargs, **options)
        model.fit(X, y)
        start = start_state or "zero"
        np.testing.assert_allclose(model._features(X), reference(start, X), atol=1e-12)
        other = "zero" if start == "plus" else "plus"
        assert not np.allclose(reference(other, X), reference(start, X), atol=1e-6)

    def test_virtual_nodes_multiply_the_features(self, seq_one):
        X, y = seq_one
        model = QuantumReservoirRegressor(
            _hidden_blocks(),
            state_policy="rolling",
            window=2,
            input_reset=True,
            virtual_nodes=2,
        ).fit(X, y)
        expected, _ = measure_reservoir(
            _hidden_circuit(),
            Rolling(2, input_reset=True, virtual_nodes=2),
            X,
            np.empty(0),
        )
        assert expected.shape[-1] == 6
        np.testing.assert_allclose(model._features(X), expected, atol=1e-12)

    def test_virtual_nodes_need_the_rolling_policy(self, seq_one):
        X, y = seq_one
        model = QuantumReservoirRegressor(
            _hidden_blocks(), state_policy="stateless", virtual_nodes=2
        )
        with pytest.raises(ValueError, match="virtual_nodes"):
            model.fit(X, y)


class TestDensityMatrixProvider:
    """A provider that gives a density matrix: Aer's density-matrix method, or NumPy."""

    @pytest.fixture
    def config(self):
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        return QiskitAerConfig

    @pytest.fixture(params=["qiskit-aer-dm", "numpy"])
    def density(self, request):
        """The density-matrix provider with a noise, and its name."""
        if request.param == "numpy":
            return lambda noise: NumpyConfig(noise=noise), "numpy"
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        return lambda noise: QiskitAerConfig(method="density_matrix", noise=noise), (
            request.param
        )

    # Without noise, NumPy also gives a statevector, and the reset needs the matrix.
    @pytest.mark.parametrize("noisy", [True, False], ids=["noise", "no noise"])
    def test_the_default_equals_a_rolling_window_over_the_series(
        self, density, seq_one, noisy
    ):
        X, y = seq_one
        make, name = density
        noise = Noise(
            amplitude_damping=(1e-3, 2e-3), phase_damping=1e-3, depolarizing=(1e-3, 3e-3)
        )
        model = QuantumReservoirRegressor(
            _hidden_blocks(),
            start_state="plus",
            provider=make(noise if noisy else None),
        ).fit(X[:, :4], y[:, :4])
        expected, _ = measure_reservoir(
            model._circuit,
            Rolling(window=4, input_reset=True),
            X[:, :4],
            model._weights,
            start_state="plus",
        )
        np.testing.assert_allclose(
            model._features(X[:, :4]), expected, atol=1e-12, rtol=0
        )
        assert model.run_record_.provider == name

    def test_a_saved_model_keeps_the_noise_and_continues_the_series(
        self, density, tmp_path, seq_one
    ):
        X, y = seq_one
        noise = Noise(amplitude_damping=(1e-3, 2e-3))
        model = QuantumReservoirRegressor(
            _hidden_blocks(), provider=density[0](noise)
        ).fit(X[:, :6], y[:, :6])
        model.save(tmp_path / "qrc")
        loaded = QuantumReservoirRegressor.load(tmp_path / "qrc")
        assert loaded.provider.noise == noise
        np.testing.assert_allclose(
            loaded._features(X[:, 6:], continue_series=True),
            model._features(X)[:, 6:],
            atol=1e-12,
            rtol=0,
        )

    def test_without_noise_stateless_features_equal_those_of_the_statevector(
        self, config, seq_one
    ):
        X, y = seq_one
        kwargs = dict(state_policy="stateless", window=3)
        density = QuantumReservoirRegressor(
            _hidden_blocks(3), provider=config(method="density_matrix"), **kwargs
        ).fit(X, y)
        exact = QuantumReservoirRegressor(_hidden_blocks(3), **kwargs).fit(X, y)
        np.testing.assert_allclose(
            density._features(X), exact._features(X), atol=1e-12, rtol=0
        )

    def test_stateless_on_noisy_numpy_equals_aer(self, config, seq_one):
        X, y = seq_one
        noise = Noise(amplitude_damping=0.02, depolarizing=(0.01, 0.03))
        kwargs = dict(state_policy="stateless", window=3)
        numpy, aer = (
            QuantumReservoirRegressor(_hidden_blocks(3), provider=p, **kwargs).fit(X, y)
            for p in (NumpyConfig(noise), config(method="density_matrix", noise=noise))
        )
        np.testing.assert_allclose(
            numpy._features(X), aer._features(X), atol=1e-12, rtol=0
        )

    @pytest.mark.filterwarnings("ignore:LeakyCarry:FutureWarning")
    def test_leaky_needs_a_statevector(self, density, seq_one):
        X, y = seq_one
        model = QuantumReservoirRegressor(
            _hidden_blocks(),
            state_policy="leaky",
            leak=0.7,
            provider=density[0](Noise(depolarizing=1e-3)),
        )
        with pytest.raises(ValueError, match="'leaky' needs a statevector"):
            model.fit(X, y)

    def test_the_density_matrix_gives_probabilities_and_no_amplitudes(
        self, density, seq_one
    ):
        X, y = seq_one
        provider = density[0](Noise(depolarizing=1e-3))
        with pytest.raises(ValueError, match="a mixed state has no amplitudes"):
            QuantumReservoirRegressor(
                _hidden_blocks(), features="amplitudes", provider=provider
            ).fit(X, y)
        probabilities = QuantumReservoirRegressor(
            _hidden_blocks(), features="probabilities", provider=provider
        ).fit(X, y)
        z = QuantumReservoirRegressor(_hidden_blocks(), provider=provider).fit(X, y)
        p = probabilities._features(X)  # over |000>, |001>, ..., qubit 0 first
        signs = 1 - 2 * ((np.arange(8)[:, None] >> np.array([2, 1, 0])) & 1)
        np.testing.assert_allclose(p @ signs, z._features(X), atol=1e-12, rtol=0)

    def test_amplitudes_where_the_provider_gives_no_statevector_name_one(
        self, config, seq_one
    ):
        X, y = seq_one
        model = QuantumReservoirRegressor(
            _hidden_blocks(),
            features="amplitudes",
            input_reset=False,
            provider=config(method="density_matrix"),
        )
        message = (
            "gives a density matrix and no statevector. Use a provider that gives "
            "one, such as 'numpy'"
        )
        with pytest.raises(ValueError, match=message):
            model.fit(X, y)

    def test_without_reset_or_noise_numpy_carries_the_statevector(self, seq_one):
        X, y = seq_one
        model = QuantumReservoirRegressor(
            _hidden_blocks(), features="amplitudes", input_reset=False
        )
        model.fit(X, y)
        traj = run_reservoir(
            model._circuit, Rolling(input_reset=False), X, model._weights
        )
        np.testing.assert_allclose(
            model._features(X), amplitude_features(traj), atol=1e-12, rtol=0
        )


# Any other warning fails: building an estimator warns about nothing.
@pytest.mark.filterwarnings("error")
class TestDefaultsAndDeprecations:
    @pytest.mark.parametrize(
        "cls", [QuantumReservoirRegressor, QuantumReservoirClassifier]
    )
    def test_the_default_is_the_input_reset_reservoir_over_every_past_input(
        self, seq_one, cls
    ):
        X, y = seq_one
        model = cls(_hidden_blocks()).fit(X, (y > 0).astype(int))
        expected, _ = measure_reservoir(_hidden_circuit(), Rolling(), X, np.empty(0))
        np.testing.assert_allclose(model._features(X), expected, atol=1e-12, rtol=0)

    def test_a_smaller_C_regularises_the_logistic_readout_more(self, seq_one):
        X, y = seq_one
        labels = (y > 0).astype(int)

        def weight_norm(C):
            model = QuantumReservoirClassifier(_hidden_blocks(), C=C).fit(X, labels)
            return np.linalg.norm(model._clf.coef_)

        assert weight_norm(0.01) < weight_norm(1.0) < weight_norm(100.0)
        with pytest.raises(ValueError, match="C"):
            QuantumReservoirClassifier(_hidden_blocks(), C=0.0).fit(X, labels)

    def test_stateless_without_a_window_encodes_one_input(self, seq_one):
        X, y = seq_one
        model = QuantumReservoirRegressor(_hidden_blocks(), state_policy="stateless")
        expected, _ = measure_reservoir(_hidden_circuit(), Stateless(), X, np.empty(0))
        np.testing.assert_allclose(
            model.fit(X, y)._features(X), expected, atol=1e-12, rtol=0
        )

    @pytest.mark.parametrize("input_reset", [True, False])
    def test_carry_warns_in_fit_and_runs_as_rolling_without_reset(
        self, seq_one, input_reset
    ):
        X, y = seq_one
        model = QuantumReservoirRegressor(
            _hidden_blocks(),
            state_policy="carry",
            input_reset=input_reset,
            virtual_nodes=2,
        )
        clone(model)  # scikit-learn builds estimators often: no warning there
        mapping = (
            "state_policy='carry' is deprecated.*Use state_policy='rolling' with "
            "window=None and input_reset=False"
        )
        with pytest.warns(FutureWarning, match=mapping):
            model.fit(X, y)
        rolling = QuantumReservoirRegressor(
            _hidden_blocks(), input_reset=False, virtual_nodes=2
        ).fit(X, y)
        np.testing.assert_array_equal(model.predict(X), rolling.predict(X))

    def test_leaky_warns_once_in_fit(self, seq_one):
        X, y = seq_one
        model = QuantumReservoirRegressor(
            _hidden_blocks(), state_policy="leaky", leak=0.7
        )
        clone(model)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(X, y)
        assert [str(w.message).split(" is ")[0] for w in caught] == [
            "LeakyCarry (state_policy='leaky' and leak in the estimators)"
        ]
        assert caught[0].filename == __file__

    def test_leak_warns_with_another_policy_and_is_ignored(self, seq_one):
        X, y = seq_one
        model = QuantumReservoirRegressor(_hidden_blocks(), leak=0.5)
        clone(model)
        message = (
            "leak is deprecated.*state_policy='rolling' ignores it. It is not a "
            "physical operation.*input_reset=True.*Noise\\(amplitude_damping"
        )
        with pytest.warns(FutureWarning, match=message):
            model.fit(X, y)
        default = QuantumReservoirRegressor(_hidden_blocks()).fit(X, y)
        np.testing.assert_array_equal(model.predict(X), default.predict(X))
