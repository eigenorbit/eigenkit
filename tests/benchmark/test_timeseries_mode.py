"""Tests for `compare(task="timeseries")`."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge

from eigenkit import AngleEncoding, QuantumReservoirRegressor
from eigenkit.benchmark import (
    ContainmentKernelRegressor,
    EchoStateRegressor,
    PersistenceRegressor,
    compare,
    direction_accuracy,
)
from eigenkit.datasets import generate_mackey_glass, generate_narma, load_dataset
from eigenkit.datasets._synthetic import GENERATORS
from eigenkit.reservoir import RandomGates


def _split(X, y, n_val, n_test):
    n_train = len(y) - n_val - n_test
    n_fit = n_train + n_val
    return {
        "X_train": X[:n_train],
        "y_train": y[:n_train],
        "X_val": X[n_train:n_fit],
        "y_val": y[n_train:n_fit],
        "X_test": X[n_fit:],
        "y_test": y[n_fit:],
    }


def _narma_split(n_samples=300, n_val=75, n_test=75):
    X, y = generate_narma(n_samples, random_state=1)
    return _split(X, y, n_val, n_test)


def _qrc():
    return QuantumReservoirRegressor(
        [AngleEncoding(1), RandomGates.preset("G3", n_qubits=3, n_gates=20)],
        state_policy="rolling",
        window=3,
        scale_inputs=True,
    )


def _values(result, model, metric):
    return [
        row["value"]
        for row in result.raw
        if row["model"] == model and row["metric"] == metric
    ]


class FitsConstant(RegressorMixin, BaseEstimator):
    """A model that predicts zero, and fails for a negative `ridge`."""

    __module__ = "sklearn.recording"

    def __init__(self, ridge=1.0):
        self.ridge = ridge

    def fit(self, X, y):
        if self.ridge < 0:
            raise ValueError("ridge must not be negative")
        self.fitted_ = True
        return self

    def predict(self, X):
        return np.zeros(len(X))


def test_a_test_part_outside_the_training_range_changes_no_earlier_result():
    data = _narma_split()
    shifted = {
        **data,
        "X_test": 6 * data["X_test"] + 3,
        "y_test": 6 * data["y_test"] + 3,
    }
    models = {
        "esn": EchoStateRegressor(n_nodes=20, washout=10, scale_inputs=True),
        "kernel": ContainmentKernelRegressor(
            window=3, encoding=AngleEncoding(1), scale_inputs=True
        ),
        "qrc": _qrc(),
    }
    runs = [
        compare(models, dataset=d, task="timeseries", tuning_budget=5, n_seeds=1)
        for d in (data, shifted)
    ]
    rows = {
        "esn": lambda m, X: m.predict(X[None])[0],
        "kernel": lambda m, X: m.predict(X),
        "qrc": lambda m, X: m.predict(X[None])[0],
    }
    for name, model in models.items():
        fitted = [run.fitted_models[name][0] for run in runs]
        assert fitted[0].get_params() == fitted[1].get_params()
        tuned = [
            {k: v for k, v in m.get_params().items() if k != "random_state"}
            for m in (fitted[0], model)
        ]
        assert tuned[0] != tuned[1]
        predictions = [
            rows[name](m, np.vstack([d["X_train"], d["X_val"], d["X_test"]]))
            for m, d in zip(fitted, (data, shifted))
        ]
        n_before = len(predictions[0]) - len(data["y_test"])
        np.testing.assert_array_equal(
            predictions[0][:n_before], predictions[1][:n_before]
        )


def test_an_echo_state_network_drops_50_steps_in_compare_unless_set_otherwise():
    result = compare(
        {
            "default": EchoStateRegressor(n_nodes=20),
            "explicit 50": EchoStateRegressor(n_nodes=20, washout=50),
            "own 10": EchoStateRegressor(n_nodes=20, washout=10),
        },
        dataset=_narma_split(),
        task="timeseries",
        n_seeds=1,
    )
    assert result.fitted_models["default"][0].washout == 50
    assert result.fitted_models["own 10"][0].washout == 10
    default, explicit, own = (
        _values(result, name, "nrmse") for name in ("default", "explicit 50", "own 10")
    )
    assert default == explicit and default != own


@pytest.mark.parametrize(
    "error, chosen_ridge",
    [(np.linalg.LinAlgError("singular"), 2.0), (RuntimeError("broken"), None)],
    ids=["expected fitting error", "another exception"],
)
def test_tuning_skips_expected_fitting_errors_and_another_exception_ends_the_model_run(
    monkeypatch, error, chosen_ridge
):
    original = FitsConstant.fit

    def fit(self, X, y):
        if self.ridge < 0:
            raise error
        return original(self, X, y)

    monkeypatch.setattr(FitsConstant, "fit", fit)
    kwargs = dict(
        dataset=_narma_split(),
        task="timeseries",
        tuning_budget=2,
        search_space={"constant": {"ridge": [-1.0, 2.0]}},
        n_seeds=1,
    )
    if chosen_ridge is None:
        with pytest.warns(UserWarning, match="constant failed on seed 0 .*broken"):
            result = compare({"constant": FitsConstant()}, **kwargs)
        assert not result.raw
    else:
        result = compare({"constant": FitsConstant()}, **kwargs)
        assert result.fitted_models["constant"][0].ridge == chosen_ridge


def test_every_model_with_a_search_space_tries_tuning_budget_settings(monkeypatch):
    fits = Counter()
    for cls in (
        EchoStateRegressor,
        ContainmentKernelRegressor,
        PersistenceRegressor,
        FitsConstant,
    ):
        original = cls.fit

        def counting(self, X, y, _original=original, _name=cls.__name__):
            fits[_name] += 1
            return _original(self, X, y)

        monkeypatch.setattr(cls, "fit", counting)
    with_readout = QuantumReservoirRegressor(
        [AngleEncoding(1), RandomGates.preset("G3", n_qubits=3, n_gates=20)],
        window=3,
        readout=Ridge(),
    )
    untuned = r"\['QuantumReservoirRegressor', 'RecordsCircuits'\] are fitted as"
    with pytest.warns(UserWarning, match=untuned):
        compare(
            [
                EchoStateRegressor(n_nodes=10),
                ContainmentKernelRegressor(window=2, encoding=AngleEncoding(1)),
                PersistenceRegressor(),
                FitsConstant(),
                with_readout,
                RecordsCircuits(),
            ],
            dataset=_narma_split(),
            task="timeseries",
            tuning_budget=5,
            n_seeds=1,
        )
    # One fit for each setting, and the final fit; persistence has no space to try.
    assert fits == {
        "EchoStateRegressor": 6,
        "ContainmentKernelRegressor": 6,
        "FitsConstant": 6,
        "PersistenceRegressor": 1,
    }


def test_no_fitted_or_scored_target_lies_after_the_first_test_input(monkeypatch):
    # The target of row t is s[t + horizon] = t + horizon, observed horizon steps on.
    horizon, s = 5, np.arange(205.0)
    data = {**_split(s[:200, None], s[horizon:], 50, 50), "horizon": horizon}
    fitted, predicted = [], []
    fit, predict = FitsConstant.fit, FitsConstant.predict

    def recording_fit(self, X, y):
        fitted.append(y.max())
        return fit(self, X, y)

    def recording_predict(self, X):
        predicted.append(len(X))
        return predict(self, X)

    monkeypatch.setattr(FitsConstant, "fit", recording_fit)
    monkeypatch.setattr(FitsConstant, "predict", recording_predict)
    compare(
        {"constant": FitsConstant()},
        dataset=data,
        task="timeseries",
        tuning_budget=3,
        n_seeds=1,
    )
    # Each setting is scored on the targets of the last rows it predicts.
    scored = [n - 1 + horizon for n in predicted[:-1]]
    assert max(fitted) == max(scored) == data["X_test"][0, 0]


def test_a_short_list_is_tried_in_full_and_a_setting_that_fails_is_not_chosen(
    monkeypatch,
):
    tried = []
    original = FitsConstant.fit

    def recording(self, X, y):
        tried.append(self.ridge)
        return original(self, X, y)

    monkeypatch.setattr(FitsConstant, "fit", recording)
    result = compare(
        {"constant": FitsConstant()},
        dataset=_narma_split(),
        task="timeseries",
        tuning_budget=10,
        search_space={"constant": {"ridge": [-1.0, 2.0]}},
        n_seeds=1,
    )
    assert sorted(tried[:-1]) == [-1.0, 2.0]
    assert result.fitted_models["constant"][0].ridge == 2.0
    with pytest.warns(UserWarning, match="no setting of the search space"):
        result = compare(
            {"constant": FitsConstant()},
            dataset=_narma_split(),
            task="timeseries",
            tuning_budget=10,
            search_space={"constant": {"ridge": [-1.0, -2.0]}},
            n_seeds=1,
        )
    assert result.fitted_models["constant"][0].ridge == 1.0


def test_three_seeds_of_narma10_give_a_row_for_each_seed_and_metric():
    result = compare(
        {
            "persistence": PersistenceRegressor(),
            "esn": EchoStateRegressor(n_nodes=20, washout=10),
            "qrc": _qrc(),
        },
        dataset="narma10",
        task="timeseries",
        n_seeds=3,
    )
    assert {row["seed"] for row in result.raw} == {0, 1, 2}
    counts = Counter((row["model"], row["metric"]) for row in result.raw)
    common = ["nrmse", "mae", "fit_time", "predict_time", "tuning_time"]
    assert counts == {
        **{(m, metric): 3 for m in ("persistence", "esn", "qrc") for metric in common},
        ("qrc", "circuits_per_prediction"): 3,
    }
    assert _values(result, "qrc", "circuits_per_prediction") == [1.0] * 3
    seeds = [model.random_state for model in result.fitted_models["esn"]]
    assert len(set(seeds)) == 3 and not set(seeds) & {0, 1, 2}


class RecordsCircuits(RegressorMixin, BaseEstimator):
    """A model whose last run took two circuits for each row, with 100 shots."""

    __module__ = "sklearn.recording"

    def fit(self, X, y):
        return self

    def predict(self, X):
        self.run_record_ = SimpleNamespace(circuits=2 * len(X), shots=100)
        return np.zeros(len(X))


def test_circuits_and_shots_are_divided_by_the_number_of_rows():
    result = compare(
        {"stub": RecordsCircuits()},
        dataset=_narma_split(),
        task="timeseries",
        metrics=["circuits_per_prediction", "shots_per_prediction"],
        n_seeds=1,
    )
    assert _values(result, "stub", "circuits_per_prediction") == [2.0]
    assert _values(result, "stub", "shots_per_prediction") == [200.0]


def test_persistence_is_fed_the_previous_target_whatever_the_input_is():
    data = _narma_split()
    y = np.concatenate([data["y_train"], data["y_val"], data["y_test"]])
    previous = y[-len(data["y_test"]) - 1 : -1]
    threshold = 0.01
    result = compare(
        {"persistence": PersistenceRegressor()},
        dataset=data,
        task="timeseries",
        metrics=["nrmse", direction_accuracy(threshold)],
        store_predictions=True,
        n_seeds=1,
    )
    y_test = data["y_test"]
    np.testing.assert_array_equal(result.predictions["persistence"]["y_pred"], previous)
    flat_share = np.mean(np.abs(np.diff(y_test)) <= threshold)
    assert _values(result, "persistence", "direction_accuracy") == [flat_share]


def test_persistence_on_mackey_glass_needs_the_horizon_of_the_dataset(monkeypatch):
    monkeypatch.setitem(
        GENERATORS,
        "mackey_glass",
        lambda random_state=42: generate_mackey_glass(500, random_state=random_state),
    )
    with pytest.raises(ValueError, match=r"persistence.*horizon=84"):
        compare(
            {"persistence": PersistenceRegressor()},
            dataset="mackey_glass",
            task="timeseries",
            n_seeds=1,
        )
    result = compare(
        {"persistence": PersistenceRegressor(horizon=84)},
        dataset="mackey_glass",
        task="timeseries",
        n_seeds=1,
    )
    test = load_dataset(
        "mackey_glass", test_size=0.15, validation_size=0.15, random_state=0
    )
    last_observed = test["X_test"][:, 0]
    expected = np.sqrt(np.mean((test["y_test"] - last_observed) ** 2))
    expected /= np.std(test["y_test"])
    assert _values(result, "persistence", "nrmse") == [pytest.approx(expected)]


def test_a_model_with_fewer_predictions_than_rows_is_aligned_with_the_end(tmp_path):
    data = _narma_split()
    result = compare(
        {"kernel": ContainmentKernelRegressor(window=4, encoding=AngleEncoding(1))},
        dataset=data,
        task="timeseries",
        metrics=["mae"],
        save_dir=tmp_path,
        n_seeds=1,
    )
    fitted = result.fitted_models["kernel"][0]
    X = np.vstack([data["X_train"], data["X_val"], data["X_test"]])
    predictions = fitted.predict(X)
    assert len(predictions) == len(X) - 3
    expected = np.mean(np.abs(data["y_test"] - predictions[-len(data["y_test"]) :]))
    assert _values(result, "kernel", "mae") == [pytest.approx(expected)]
    assert (tmp_path / "kernel_seed0.joblib").is_file()


def test_closed_loop_steps_scores_the_first_test_rows_in_closed_loop():
    data = _narma_split()
    models = {
        # compare predicts one step ahead with the teacher, whatever feedback is set.
        "autoregressive": EchoStateRegressor(
            n_nodes=20, washout=10, input_mode="autoregressive", feedback="closed_loop"
        ),
        "hybrid": EchoStateRegressor(n_nodes=20, washout=10, input_mode="hybrid"),
        "exogenous": EchoStateRegressor(n_nodes=20, washout=10),
        "persistence": PersistenceRegressor(),
    }
    result = compare(
        models,
        dataset=data,
        task="timeseries",
        tuning_budget=3,
        closed_loop_steps=15,
        n_seeds=1,
    )
    scored = {
        metric: {row["model"] for row in result.raw if row["metric"] == metric}
        for metric in ("nrmse", "nrmse_closed_loop")
    }
    assert scored == {
        "nrmse": set(models),
        "nrmse_closed_loop": {"autoregressive", "hybrid"},
    }
    X = np.vstack([data["X_train"], data["X_val"], data["X_test"]])
    y = np.concatenate([data["y_train"], data["y_val"], data["y_test"]])
    y_test = data["y_test"]

    def nrmse(target, predicted):
        return np.sqrt(np.mean((target - predicted) ** 2) / np.var(target))

    for name, drive in (("autoregressive", None), ("hybrid", X[None])):
        fitted = result.fitted_models[name][0]
        assert fitted.feedback == "teacher"
        assert fitted.last_target_[0, 0] == data["y_val"][-1]  # the last fitted row
        teacher = fitted.predict(drive, y=y[None])[0][-len(y_test) :]
        assert _values(result, name, "nrmse") == [
            pytest.approx(nrmse(y_test, teacher), rel=1e-12)
        ]
        fitted.set_params(feedback="closed_loop")
        if drive is None:
            loop = fitted.predict(n_steps=15)
        else:
            loop = fitted.predict(data["X_test"][None, :15])
        assert _values(result, name, "nrmse_closed_loop") == [
            pytest.approx(nrmse(y_test[:15], loop[0]), rel=1e-12)
        ]
    # Tuning fitted the autoregressive network on the targets alone.
    tuned = result.fitted_models["autoregressive"][0]
    assert tuned.ridge != models["autoregressive"].ridge


HYBRID = {"esn": EchoStateRegressor(n_nodes=5, washout=0, input_mode="hybrid")}


@pytest.mark.parametrize(
    "dataset, kwargs, message",
    [
        ("fourier_series", {}, "not a time series"),
        ("no validation", {"tuning_budget": 3}, "validation rows"),
        ("validation", {"tuning_budget": 0}, "tuning_budget"),
        ("validation", {"search_space": {"other": {"ridge": [1.0]}}}, "search_space"),
        ("validation", {"task": "forecast"}, "task"),
        ("validation", {"task": "tabular", "metrics": ["tuning_time"]}, "timeseries"),
        ("validation", {"task": "tabular", "tuning_budget": 2}, "apply only"),
        (
            "validation",
            {"task": "tabular", "closed_loop_steps": 5},
            "closed_loop_steps apply only",
        ),
        ("validation", {"metrics": ["nrmse_closed_loop"]}, "needs closed_loop_steps"),
        ("validation", {"closed_loop_steps": 5}, "none does"),
        ("validation", {"closed_loop_steps": 0, "models": HYBRID}, "from 2 to the 75"),
        ("validation", {"closed_loop_steps": 1, "models": HYBRID}, "from 2 to the 75"),
        ("validation", {"closed_loop_steps": True, "models": HYBRID}, "from 2 to the 75"),
        ("validation", {"closed_loop_steps": 76, "models": HYBRID}, "from 2 to the 75"),
        ("horizon 2", {"models": HYBRID}, "reads the previous target"),
    ],
)
def test_time_series_arguments_are_checked(dataset, kwargs, message):
    data = _narma_split()
    if dataset == "no validation":
        data = {k: v for k, v in data.items() if "val" not in k}
    elif dataset == "fourier_series":
        data = dataset
    elif dataset == "horizon 2":
        data = {**data, "horizon": 2}
    defaults = {"task": "timeseries", "models": {"persistence": PersistenceRegressor()}}
    with pytest.raises(ValueError, match=message):
        compare(dataset=data, n_seeds=1, **{**defaults, **kwargs})
