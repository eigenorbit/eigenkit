"""Time-series mode of compare(): one model on one series, in time order."""

from __future__ import annotations

import copy
import numbers
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import loguniform, uniform
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler

from ._baselines import EchoStateRegressor
from ._metrics import Metric, compute_metrics, metric_name, nrmse, timer
from ._runner import _clone_model, _loss_curve_for, _try_save_model


def default_search_space(model: Any) -> dict[str, Any]:
    """The settings that `compare` tunes for `model` when it is given no space."""
    if isinstance(model, EchoStateRegressor):
        return {
            "spectral_radius": uniform(0.1, 0.9),
            "leak": uniform(0.1, 0.9),
            "input_scale": loguniform(1e-2, 1),
            "ridge": loguniform(1e-10, 1),
        }
    params = model.get_params(deep=False)
    if "ridge" in params and params.get("readout") is None:
        return {"ridge": loguniform(1e-10, 1)}
    return {}


def stack_series(
    split: tuple, tuning_budget: int | None, closed_loop_steps: int | None, gap: int
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Join the parts of a split into one series, and check what the run needs.

    Raises `ValueError` for a `tuning_budget` without more validation rows than `gap`,
    and for `closed_loop_steps` that is not an integer from 2 to the test rows.
    """
    X_train, y_train, X_val, y_val, X_test, y_test = split
    has_val = X_val is not None and y_val is not None and len(X_val) > 0
    if tuning_budget and (len(X_val) if has_val else 0) <= gap:
        raise ValueError(
            f"tuning_budget needs more than {gap} validation rows (the horizon minus "
            "1): pass X_val and y_val in the dataset dict, or a validation_size above "
            "0 with a registry name."
        )
    if closed_loop_steps is not None and not (
        isinstance(closed_loop_steps, numbers.Integral)
        and not isinstance(closed_loop_steps, bool)
        and 2 <= closed_loop_steps <= len(X_test)
    ):
        raise ValueError(
            "closed_loop_steps must be an integer from 2 to the "
            f"{len(X_test)} test rows, got {closed_loop_steps!r}: the NRMSE of one "
            "row divides by its variance, 0."
        )
    parts = [(X_train, y_train)] + [(X_val, y_val)] * has_val + [(X_test, y_test)]
    X = np.concatenate([np.asarray(part[0], dtype=np.float64) for part in parts])
    y = np.concatenate([np.asarray(part[1], dtype=np.float64) for part in parts])
    return X, y, len(X_val) if has_val else 0, len(X_test)


def _layout(model: Any) -> str:
    return getattr(model, "input_layout", "rows")


def _mode(model: Any) -> str:
    return getattr(model, "input_mode", "exogenous")


def series_horizon(dataset: str | dict, models: list[Any], names: list[str]) -> int:
    """Check the dataset and the models for a time series, and return the horizon."""
    from ..datasets import get_dataset_info

    horizon = dataset.get("horizon") if isinstance(dataset, dict) else None
    if isinstance(dataset, str):
        info = get_dataset_info(dataset)
        if info.task != "timeseries":
            raise ValueError(
                f"{dataset!r} is not a time series (its rows are shuffled when it is "
                "split), so it cannot be used with task='timeseries'."
            )
        horizon = info.horizon
    if horizon is None:
        return 1
    if not isinstance(horizon, numbers.Integral) or horizon < 1:
        raise ValueError(
            f"the horizon of the dataset must be an integer >= 1, got {horizon}"
        )
    for model, name in zip(models, names):
        if _layout(model) == "target_history" and model.horizon != horizon:
            raise ValueError(
                f"Model {name!r} has horizon={model.horizon}, but the targets of the "
                f"dataset are observed {horizon} steps after their row, so the model "
                "would read targets that are not yet known. Pass "
                f"PersistenceRegressor(horizon={horizon})."
            )
        if _mode(model) != "exogenous" and horizon != 1:
            raise ValueError(
                f"Model {name!r} reads the previous target (input_mode="
                f"{_mode(model)!r}), which this dataset observes {horizon} steps "
                "after its row, so it would read targets that are not yet known. Use "
                "input_mode='exogenous' or a dataset with horizon 1."
            )
    return horizon


def _inputs(model: Any, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """What the model is fed: the rows of `X`, or the target `horizon` steps back."""
    if _layout(model) != "target_history":
        return X
    lagged = np.concatenate([np.zeros((model.horizon,) + y.shape[1:]), y])[: len(y)]
    return lagged[:, None] if y.ndim == 1 else lagged


def _fit(model: Any, X: np.ndarray, y: np.ndarray, n: int) -> None:
    if _layout(model) != "series":
        model.fit(X[:n], y[:n])
    elif _mode(model) == "autoregressive":
        model.fit(y=y[None, :n])
    else:
        model.fit(X[None, :n], y[None, :n])


def _predict(model: Any, X: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    """Predict the first `n` rows from a new series; the teacher reads the true `y`."""
    if _layout(model) != "series":
        return np.asarray(model.predict(X[:n]))
    if _mode(model) == "exogenous":
        return np.asarray(model.predict(X[None, :n]))[0]
    drive = None if _mode(model) == "autoregressive" else X[None, :n]
    return np.asarray(model.predict(drive, y=y[None, :n]))[0]


def _tune(
    model: Any,
    space: dict[str, Any],
    budget: int,
    X: np.ndarray,
    y: np.ndarray,
    n_train: int,
    n_fit: int,
    seed: int,
    gap: int,
) -> dict[str, Any]:
    """Return the setting with the lowest NRMSE on the validation rows, `n_train` to
    `n_fit - gap`, of a model fitted on the first `n_train - gap` rows.
    """
    with warnings.catch_warnings():
        # A space of short lists holds fewer settings than the budget: all are tried.
        warnings.filterwarnings("ignore", message="The total space of parameters")
        settings = list(ParameterSampler(space, budget, random_state=seed))
    scores = []
    for params in settings:
        candidate = clone(model).set_params(**params)
        try:
            _fit(candidate, X, y, n_train - gap)
            predicted = _predict(candidate, X, y, n_fit - gap)[-(n_fit - gap - n_train) :]
            score = nrmse(y[n_train : n_fit - gap], predicted)
        except (np.linalg.LinAlgError, ValueError):  # a setting that cannot be fitted
            score = np.inf
        scores.append(score if np.isfinite(score) else np.inf)
    if not np.isfinite(scores).any():
        warnings.warn(
            "no setting of the search space could be fitted and scored on the "
            "validation rows, so the model is fitted as given.",
            UserWarning,
            stacklevel=2,
        )
        return {}
    return settings[int(np.argmin(scores))]


def evaluate_series(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    n_val: int,
    n_test: int,
    metrics: list[Metric],
    seed: int,
    *,
    gap: int = 0,
    tuning_budget: int | None = None,
    space: dict[str, Any] | None = None,
    closed_loop_steps: int | None = None,
    save_dir: Path | None = None,
    save_name: str,
    store_predictions: bool = False,
) -> dict[str, Any]:
    """Tune, fit and score one model on the series, as `_evaluate_model` does."""
    base = _clone_model(
        model, int(np.random.SeedSequence((seed, 1)).generate_state(1)[0])
    )
    if "feedback" in base.get_params(deep=False):
        base.set_params(feedback="teacher")  # tuning and one-step rows read true values
    inputs = _inputs(base, X, y)
    n_fit = len(y) - n_test

    chosen: dict[str, Any] = {}
    with timer() as t_tune:
        if tuning_budget:
            space = default_search_space(base) if space is None else space
            if space:
                chosen = _tune(
                    base, space, tuning_budget, inputs, y, n_fit - n_val, n_fit, seed, gap
                )
    final = clone(base).set_params(**chosen)
    with timer() as t_fit:
        _fit(final, inputs, y, n_fit - gap)
    artifact_path = None
    if save_dir is not None:
        artifact_path = _try_save_model(final, save_dir, seed, save_name=save_name)
    with timer() as t_predict:
        predicted = _predict(final, inputs, y, len(y))

    y_true, y_pred = y[-n_test:], predicted[-n_test:]
    values = compute_metrics(y_true, y_pred, None, metrics, task="regression")
    values.update(
        fit_time=t_fit["elapsed"],
        predict_time=t_predict["elapsed"],
        tuning_time=t_tune["elapsed"],
    )
    record = getattr(final, "run_record_", None)
    if record is not None:
        values["circuits_per_prediction"] = record.circuits / len(predicted)
        if record.shots:
            values["shots_per_prediction"] = (
                values["circuits_per_prediction"] * record.shots
            )
    if closed_loop_steps and _mode(final) != "exogenous":
        # It continues the fit, so its first step predicts the first test row.
        loop = copy.copy(final).set_params(feedback="closed_loop")
        c = closed_loop_steps
        if _mode(final) == "autoregressive":
            path = loop.predict(n_steps=c)
        else:
            path = loop.predict(inputs[None, n_fit : n_fit + c])
        values["nrmse_closed_loop"] = nrmse(y_true[:c], np.asarray(path)[0])

    wanted = [metric_name(m) for m in metrics]
    return {
        "rows": [
            {"model": save_name, "seed": seed, "metric": m, "value": values[m]}
            for m in wanted
            if m in values
        ],
        "fitted_model": final,
        "predictions": (
            {"y_true": y_true, "y_pred": y_pred, "y_prob": None}
            if store_predictions
            else None
        ),
        "loss_curve": _loss_curve_for(final),
        "artifact_path": str(artifact_path) if artifact_path is not None else None,
    }
