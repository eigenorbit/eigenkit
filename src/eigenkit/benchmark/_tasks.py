r"""Time-series tasks for reservoirs: an input series and a matrix of targets.

Each function returns the input series, min-max scaled to \([0, 1]\), and a target
matrix with one column per delay or horizon. A target that does not exist, before the
first delay or past the end of the series, is NaN, so the rows of
[`BlockedValidation`][eigenkit.benchmark.BlockedValidation] must leave it out: its
`washout` covers the delays and its `drop_last` the horizons.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from eigenkit.datasets import generate_narma


def _minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    span = x.max() - x.min()
    if not span > 0:
        raise ValueError("the series is constant, so it cannot be min-max scaled")
    return (x - x.min()) / span


def _steps(value: int | Sequence[int], name: str, n_steps: int) -> list[int]:
    steps = list(range(1, value + 1)) if isinstance(value, (int, np.integer)) else value
    steps = [int(k) for k in steps]
    if not steps or min(steps) < 1 or max(steps) >= n_steps:
        raise ValueError(
            f"{name} must be a positive integer, or positive integers, below the "
            f"length of the series ({n_steps}), got {value}"
        )
    return steps


def short_term_memory_task(
    n_steps: int = 1000,
    delays: int | Sequence[int] = 12,
    random_state: int | None = 0,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the input and targets of a short-term memory task: recall the input
    \(u_{t-k}\) for several delays \(k\), from an input uniform on \([0, 1]\).

    Args:
        n_steps: The length of the series, at least 1. Default: `1000`.
        delays: The delays \(k\): an integer \(K\) for \(1, \dots, K\), or a list.
            Default: `12`.
        random_state: The seed of `numpy.random.default_rng`, which draws the input.
            Default: `0`.

    Returns:
        The pair `(inputs, targets)`: `inputs` of shape `(n_steps,)`, and `targets`
            of shape `(n_steps, n_delays)`, whose column for delay \(k\) holds
            \(u_{t-k}\), NaN for \(t < k\).

    Raises:
        ValueError: If `n_steps` is below 1, or a delay is below 1 or not below
            `n_steps`.

    Example:
        ```python
        from eigenkit.benchmark import short_term_memory_task

        u, Y = short_term_memory_task(n_steps=100, delays=[1, 5])
        print(Y.shape)  # (100, 2)
        ```
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    delays = _steps(delays, "delays", n_steps)
    u = np.random.default_rng(random_state).uniform(0.0, 1.0, n_steps)
    Y = np.full((n_steps, len(delays)), np.nan)
    for j, k in enumerate(delays):
        Y[k:, j] = u[: n_steps - k]
    return u, Y


def narma_task(
    n_steps: int = 1000,
    random_state: int | None = 0,
    burn_in: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the input and target of the NARMA-10 task: predict the next output
    \(y_{t+1}\) of NARMA-10 driven by an input uniform on
    \([0, 0.5]\), the series of Atiya and Parlos (IEEE Trans. Neural Networks 11(3),
    2000).

    The series comes from
    [`generate_narma`][eigenkit.datasets.generate_narma] with
    `input_range=(0, 0.5)`, and the input and the output are min-max scaled each to
    \([0, 1]\) over the `n_steps` steps. A draw whose recursion diverges is
    discarded with a warning, and the next draw of the same generator is used.

    Args:
        n_steps: The length of the series, at least 2. Default: `1000`.
        random_state: The seed of the input. Default: `0`.
        burn_in: The number of first steps of the recursion that are discarded, at
            least 10. Default: `200`.

    Returns:
        The pair `(inputs, targets)`: `inputs` of shape `(n_steps,)`, and `targets`
            of shape `(n_steps, 1)`, whose row \(t\) is the scaled \(y_{t+1}\), NaN
            in the last row.

    Raises:
        ValueError: If `n_steps` is below 2, `burn_in` below 10, or the series
            diverges in 100 draws in a row.
    """
    if n_steps < 2:
        raise ValueError(f"n_steps must be >= 2, got {n_steps}")
    u, y = generate_narma(
        n_samples=n_steps,
        input_range=(0.0, 0.5),
        random_state=random_state,
        burn_in=burn_in,
    )
    u, y = _minmax(u[:, 0]), _minmax(y)
    Y = np.full((n_steps, 1), np.nan)
    Y[:-1, 0] = y[1:]
    return u, Y


def forecast_task(
    series: np.ndarray,
    horizons: int | Sequence[int] = 6,
    n_steps: int | None = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the input and targets of a forecast task: predict a series \(h\) steps
    ahead, \(x_{t+h}\), for several horizons \(h\).

    Args:
        series: The values of the series, of shape `(n,)`, for example from
            `load_dataset("santafe_laser")`.
        horizons: The horizons \(h\): an integer \(H\) for \(1, \dots, H\), or a list.
            Default: `6`.
        n_steps: The number of first values used, min-max scaled to \([0, 1]\) over
            them. `None` uses every value. Default: `1000`.

    Returns:
        The pair `(inputs, targets)`: `inputs`, the scaled values, of shape
            `(n_steps,)`, and `targets` of shape `(n_steps, n_horizons)`, whose
            column for horizon \(h\) holds \(x_{t+h}\), NaN in the last \(h\) rows.

    Raises:
        ValueError: If `series` is not one-dimensional, has fewer than `n_steps`
            values, or is constant, or a horizon is below 1 or not below the number
            of values used.
    """
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"series must be one-dimensional, got shape {x.shape}")
    if n_steps is not None:
        if not 1 <= n_steps <= len(x):
            raise ValueError(
                f"n_steps must be in [1, {len(x)}] for this series, got {n_steps}"
            )
        x = x[:n_steps]
    x = _minmax(x)
    horizons = _steps(horizons, "horizons", len(x))
    Y = np.full((len(x), len(horizons)), np.nan)
    for j, h in enumerate(horizons):
        Y[: len(x) - h, j] = x[h:]
    return x, Y
