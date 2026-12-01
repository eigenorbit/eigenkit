"""Metric computation and timing utilities for the benchmark module."""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Literal, cast

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


try:
    from sklearn.metrics import root_mean_squared_error as _rmse
except ImportError:  # sklearn < 1.4

    def _rmse(y_true, y_pred):
        return mean_squared_error(y_true, y_pred, squared=False)


def _roc_auc(y_true, y_pred, y_prob):
    if y_prob is None:
        warnings.warn(
            "roc_auc requested but model has no predict_proba; skipping for this model.",
            UserWarning,
            stacklevel=2,
        )
        return None
    classes = np.unique(y_true)
    if len(classes) == 2 and y_prob.ndim == 2 and y_prob.shape[1] == 2:
        return roc_auc_score(y_true, y_prob[:, 1])
    return roc_auc_score(y_true, y_prob, multi_class="ovr")


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error over the standard deviation of the target.

    This is the normalised error (Wringe et al., arXiv:2405.06561, Eq. 26). With
    several outputs, it is the root of the summed squared errors over the summed
    variances of the targets.

    Args:
        y_true: The targets, of shape `(n_samples,)` or `(n_samples, n_outputs)`.
        y_pred: The predictions, of the same size, read in the shape of `y_true`.

    Returns:
        The error, which is `1.0` for a model that predicts the mean of each target.

    Raises:
        ValueError: If `y_pred` and `y_true` differ in size.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(y_true.shape)
    return float(
        np.sqrt(np.mean((y_true - y_pred) ** 2) / np.mean(np.var(y_true, axis=0)))
    )


CLASSIFICATION_METRICS = {
    "accuracy": lambda y_true, y_pred, y_prob: accuracy_score(y_true, y_pred),
    "f1": lambda y_true, y_pred, y_prob: f1_score(y_true, y_pred, average="weighted"),
    "precision": lambda y_true, y_pred, y_prob: precision_score(
        y_true, y_pred, average="weighted", zero_division=0
    ),
    "recall": lambda y_true, y_pred, y_prob: recall_score(
        y_true, y_pred, average="weighted", zero_division=0
    ),
    "roc_auc": _roc_auc,
}

REGRESSION_METRICS = {
    "r2": lambda y_true, y_pred, y_prob: r2_score(y_true, y_pred),
    "mae": lambda y_true, y_pred, y_prob: mean_absolute_error(y_true, y_pred),
    "rmse": lambda y_true, y_pred, y_prob: _rmse(y_true, y_pred),
    "mse": lambda y_true, y_pred, y_prob: mean_squared_error(y_true, y_pred),
    "nrmse": lambda y_true, y_pred, y_prob: nrmse(y_true, y_pred),
}

DEFAULT_CLASSIFICATION_METRICS = ["accuracy", "f1", "fit_time", "predict_time"]
DEFAULT_REGRESSION_METRICS = ["r2", "mae", "mse", "fit_time", "predict_time"]
DEFAULT_TIMESERIES_METRICS = [
    "nrmse",
    "mae",
    "fit_time",
    "predict_time",
    "tuning_time",
    "circuits_per_prediction",
    "shots_per_prediction",
]

# Values that only the time-series runner records.
TIMESERIES_METRICS: frozenset[str] = frozenset(
    {
        "tuning_time",
        "circuits_per_prediction",
        "shots_per_prediction",
        "nrmse_closed_loop",
    }
)
# Values that the runners measure themselves: `compute_metrics` has no formula for them.
RUNNER_METRICS: frozenset[str] = (
    frozenset({"fit_time", "predict_time"}) | TIMESERIES_METRICS
)


MetricDirection = Literal["higher", "lower"]
_VALID_DIRECTIONS: frozenset[str] = frozenset({"higher", "lower"})

BUILTIN_METRIC_DIRECTIONS: dict[str, MetricDirection] = {
    "accuracy": "higher",
    "f1": "higher",
    "precision": "higher",
    "recall": "higher",
    "roc_auc": "higher",
    "r2": "higher",
    "mae": "lower",
    "rmse": "lower",
    "mse": "lower",
    "nrmse": "lower",
    "nrmse_closed_loop": "lower",
    "fit_time": "lower",
    "predict_time": "lower",
    "tuning_time": "lower",
    "circuits_per_prediction": "lower",
    "shots_per_prediction": "lower",
    "loss": "lower",
    "mape": "lower",
}
KNOWN_METRICS: frozenset[str] = frozenset(
    set(CLASSIFICATION_METRICS) | set(REGRESSION_METRICS) | RUNNER_METRICS
)


@dataclass(frozen=True)
class CustomMetric:
    """Callable metric plus explicit optimization direction."""

    fn: Callable[[np.ndarray, np.ndarray], float]
    direction: MetricDirection
    name: str

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError("custom metric must be callable.")
        _validate_metric_name(self.name)
        _validate_metric_direction(self.direction)


Metric = str | CustomMetric


def custom_metric(
    fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    direction: MetricDirection,
    name: str | None = None,
) -> CustomMetric:
    """Define a custom metric and the direction in which it improves.

    Args:
        fn: The metric function. It receives `(y_true, y_pred)` and returns a
            number.
        direction: `"higher"` if higher values are better, or `"lower"` if lower
            values are better.
        name: The column label of the metric. The default is the name of `fn`.

    Returns:
        A metric specification to pass to `compare(metrics=[...])`.
    """
    metric_name_value = (
        name if name is not None else getattr(fn, "__name__", type(fn).__name__)
    )
    return CustomMetric(fn=fn, direction=direction, name=metric_name_value)


def direction_accuracy(threshold: float = 0.0) -> CustomMetric:
    """Return the metric of the share of rows whose predicted move (up, down or flat)
    has the direction of the true move, both measured from the previous target, which
    is the last observed value for one-step targets (Domingo, arXiv:2310.07455,
    Sect. 3.1.5).

    Args:
        threshold: The smallest change that counts as a move, in the units of the
            target, at least 0. Default: `0.0`.

    Returns:
        A metric for `compare(metrics=[...])`, named `"direction_accuracy"`; higher
            is better.

    Raises:
        ValueError: If `threshold` is negative.

    Example:
        ```python
        import numpy as np
        from eigenkit.benchmark import direction_accuracy

        metric = direction_accuracy(threshold=0.05)
        print(metric.fn(np.array([1.0, 1.2, 1.2]), np.array([1.0, 1.3, 1.1])))  # 0.5
        ```
    """
    if threshold < 0:
        raise ValueError(f"threshold must not be negative, got {threshold}")

    def label(move: np.ndarray) -> np.ndarray:
        return np.where(move > threshold, 1, np.where(move < -threshold, -1, 0))

    def fn(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64).reshape(y_true.shape)
        previous = y_true[:-1]
        return float(
            np.mean(label(y_true[1:] - previous) == label(y_pred[1:] - previous))
        )

    return custom_metric(fn, direction="higher", name="direction_accuracy")


def metric_name(metric: Metric) -> str:
    """Return the display/storage name for a metric spec."""
    if isinstance(metric, CustomMetric):
        return metric.name
    return metric


def _validate_metric_name(name: object) -> None:
    if not isinstance(name, str):
        raise TypeError("custom metric name must be a string.")
    if not name.strip():
        raise ValueError("custom metric name must be non-empty.")
    if name != name.strip():
        raise ValueError("custom metric name must not have surrounding whitespace.")


def _validate_metric_direction(direction: object) -> MetricDirection:
    if direction not in _VALID_DIRECTIONS:
        raise ValueError("direction must be 'higher' or 'lower'.")
    return cast(MetricDirection, direction)


def validate_metric_directions(
    metric_directions: dict[str, str],
) -> dict[str, MetricDirection]:
    """Validate a persisted metric direction map."""
    validated: dict[str, MetricDirection] = {}
    for name, direction in metric_directions.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("metric direction names must be non-empty strings.")
        validated[name] = _validate_metric_direction(direction)
    return validated


def validate_metric_specs(metric_names: list[Metric]) -> None:
    """Validate benchmark metric specs before a compare() run."""
    seen: set[str] = set()
    for metric in metric_names:
        if callable(metric) and not isinstance(metric, CustomMetric):
            raise ValueError(
                "Custom metric callables must be wrapped with "
                "custom_metric(fn, direction='higher'|'lower')."
            )
        if not isinstance(metric, (str, CustomMetric)):
            raise TypeError("metrics must be strings or custom_metric(...) results.")

        name = metric_name(metric)
        if name in seen:
            raise ValueError(f"Duplicate metric name {name!r}.")
        seen.add(name)

        if isinstance(metric, str) and metric not in KNOWN_METRICS:
            if metric == "runtime":
                raise ValueError(
                    '"runtime" is not a valid metric; it was replaced by '
                    '"fit_time" and "predict_time".'
                )
            raise ValueError(
                f"{metric!r} is not a recognised metric. "
                f"Valid options: {sorted(KNOWN_METRICS)}."
            )


def collect_metric_directions(
    metric_names: list[Metric],
) -> dict[str, MetricDirection]:
    """Return per-metric best-value directions keyed by display name."""
    validate_metric_specs(metric_names)
    directions: dict[str, MetricDirection] = {}
    for metric in metric_names:
        name = metric_name(metric)
        if isinstance(metric, CustomMetric):
            directions[name] = metric.direction
        else:
            directions[name] = BUILTIN_METRIC_DIRECTIONS[name]
    return directions


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    metric_names: list[Metric],
    *,
    task: str = "classification",
) -> dict[str, float]:
    """Compute the requested metrics.

    Args:
        y_true: Ground truth labels / targets.
        y_pred: Predicted labels / values.
        y_prob: Predicted probabilities (classification only). May be ``None``.
        metric_names: Metrics to compute. Strings are resolved from the built-in
            registries; custom metrics are called as ``fn(y_true, y_pred)``.
            The time metrics and the other values that the runner measures
            (``"tuning_time"``, ``"circuits_per_prediction"``, ...) are ignored
            here.
        task: ``"classification"`` or ``"regression"``.

    Returns:
        Mapping of metric name to computed value. Metrics that cannot be
        computed (e.g. ``roc_auc`` without probabilities) are omitted.
    """
    if task == "classification":
        registry = CLASSIFICATION_METRICS
    elif task == "regression":
        registry = REGRESSION_METRICS
    else:
        raise ValueError(f"Unknown task: {task!r}")

    validate_metric_specs(metric_names)

    values: dict[str, float] = {}
    for metric in metric_names:
        name = metric_name(metric)

        if isinstance(metric, CustomMetric):
            values[name] = float(metric.fn(y_true, y_pred))
            continue

        name = metric
        if name in RUNNER_METRICS:
            continue
        fn = registry.get(name)
        if fn is None:
            continue
        result = fn(y_true, y_pred, y_prob)
        if result is not None:
            values[name] = float(result)
    return values


@contextmanager
def timer() -> Iterator[dict]:
    """Measure the wall-clock time of a block of code.

    Yields:
        A dict. When the `with` block ends, its `"elapsed"` key holds the elapsed
            time in seconds.

    Example:
        ```python
        with timer() as t:
            do_work()
        print(t["elapsed"])
        ```
    """
    holder: dict = {}
    start = time.perf_counter()
    try:
        yield holder
    finally:
        holder["elapsed"] = time.perf_counter() - start
