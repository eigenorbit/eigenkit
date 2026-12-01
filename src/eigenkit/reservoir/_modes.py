r"""What the reservoir regressors read at each step, and their closed loop.

`input_mode` sets what the reservoir reads at step \(t\): the drive \(X_t\)
(`"exogenous"`), the previous value of the series \(y_{t-1}\) (`"autoregressive"`),
or both side by side, \([X_t, y_{t-1}]\) (`"hybrid"`). Before the first step of a new
series, the previous value is 0. `feedback` sets where `predict` takes the previous
value from: the true one (`"teacher"`), or the model's own prediction
(`"closed_loop"`), which continues the sequences of `fit`.
"""

from __future__ import annotations

import numbers
import warnings

import numpy as np

from .._deprecation import _PACKAGE


def check_modes(input_mode: str, feedback: str) -> None:
    """Raise if `input_mode` or `feedback` is not one of its values."""
    if input_mode not in ("exogenous", "autoregressive", "hybrid"):
        raise ValueError(
            "input_mode must be 'exogenous', 'autoregressive' or 'hybrid', "
            f"got {input_mode!r}"
        )
    if feedback not in ("teacher", "closed_loop"):
        raise ValueError(f"feedback must be 'teacher' or 'closed_loop', got {feedback!r}")


def check_arrays(input_mode: str, X, y, needs_y: bool = True) -> tuple:
    """`X` and `y` as float arrays, with the drive that `input_mode` reads."""
    if input_mode == "autoregressive":
        if X is not None:
            raise ValueError(
                "input_mode='autoregressive' reads only the previous values of the "
                "series, so it takes no X: pass the series as y, as in fit(y=series)"
            )
    elif X is None:
        hint = ""
        if input_mode == "exogenous" and y is not None:
            hint = ", or set input_mode='autoregressive' to read the previous values of y"
        raise ValueError(
            f"input_mode={input_mode!r} reads the drive X at every step; pass X{hint}"
        )
    else:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3:
            raise ValueError(
                f"X must be 3-D (n_sequences, n_timesteps, n_features), got ndim={X.ndim}"
            )
    if y is None:
        if needs_y:
            raise ValueError("y, one target for each timestep, is needed here")
        return X, y
    y = np.asarray(y, dtype=np.float64)
    if y.ndim not in (2, 3):
        raise ValueError(
            "y must have shape (n_sequences, n_timesteps) or (n_sequences, "
            f"n_timesteps, n_outputs), got {y.shape}"
        )
    if X is not None and y.shape[:2] != X.shape[:2]:
        raise ValueError(f"y has shape {y.shape}, but X needs {X.shape[:2]}")
    return X, y


def as_3d(y: np.ndarray) -> np.ndarray:
    """`y` of shape `(B, T)` as `(B, T, 1)`."""
    return y[..., None] if y.ndim == 2 else y


def read_values(input_mode: str, X, y) -> np.ndarray:
    """The values that the reservoir reads, `(B, T, m)`: `X`, `y`, or both."""
    if input_mode == "exogenous":
        return X
    y = as_3d(y)
    return y if input_mode == "autoregressive" else np.concatenate([X, y], axis=-1)


def reservoir_inputs(input_mode: str, X, y, previous=None) -> np.ndarray:
    r"""The inputs of each step, \(X_t\), \(y_{t-1}\) or both, with `previous` (one row
    per sequence), or 0, as the value before the first step."""
    if input_mode == "exogenous":
        return X
    y = as_3d(y)
    if previous is not None and len(previous) != len(y):
        raise ValueError(
            f"continue_series needs the {len(previous)} sequences of fit, got {len(y)}"
        )
    first = (
        np.zeros_like(y[:, :1])
        if previous is None
        else np.reshape(previous, (len(y), 1, -1))
    )
    return read_values(input_mode, X, np.concatenate([first, y[:, :-1]], axis=1))


def predict_arguments(
    input_mode: str, feedback: str, X, y, n_steps, n_features: int, n_outputs
) -> tuple:
    """`(X, y, n_steps, closed)` of `predict`, checked against the widths of `fit`
    (`n_outputs` may be `None`, unknown); `closed` runs the closed loop."""
    X, y = check_arrays(input_mode, X, y, needs_y=False)
    closed = feedback == "closed_loop" and input_mode != "exogenous"
    if input_mode == "exogenous" and y is not None:
        raise ValueError(
            "input_mode='exogenous' reads no previous value; predict takes X only"
        )
    if X is not None and X.shape[2] != n_features:
        raise ValueError(
            f"X must have the {n_features} feature(s) of fit, got {X.shape[2]}"
        )
    if y is not None and n_outputs is not None and as_3d(y).shape[2] != n_outputs:
        raise ValueError(
            f"y must have the {n_outputs} output(s) of fit, got {as_3d(y).shape[2]}"
        )
    if n_steps is not None and not (closed and input_mode == "autoregressive"):
        hint = ""
        if input_mode == "autoregressive":  # with the teacher
            hint = "; set feedback='closed_loop' to run one"
        raise ValueError(
            "n_steps is the length of the closed loop of input_mode='autoregressive'; "
            f"here the steps come from X or y{hint}"
        )
    if not closed:
        if y is None and input_mode != "exogenous":
            raise ValueError(
                "feedback='teacher' reads the true previous values; pass them as y "
                "(or set feedback='closed_loop')"
            )
        return X, y, None, False
    if input_mode == "hybrid":
        n_steps = X.shape[1]
    elif n_steps is None:
        if y is None:
            raise ValueError(
                "feedback='closed_loop' needs n_steps, the number of steps to predict"
            )
        n_steps = y.shape[1]
    elif (
        not isinstance(n_steps, numbers.Integral)
        or isinstance(n_steps, bool)
        or n_steps < 1
    ):
        raise ValueError(f"n_steps must be an integer of at least 1, got {n_steps!r}")
    elif y is not None and n_steps != y.shape[1]:
        raise ValueError(f"n_steps={n_steps} differs from the {y.shape[1]} steps of y")
    if y is not None:
        warnings.warn(
            "feedback='closed_loop' feeds back the model's own predictions, so the "
            f"values of y are not used: it predicts {n_steps} steps",
            skip_file_prefixes=(_PACKAGE,),  # the caller's code, not eigenkit's
        )
    return X, y, n_steps, True


def closed_loop(step, previous, X, n_steps: int, y=None) -> np.ndarray:
    """Run `n_steps` steps that each read the prediction of the step before, from
    `previous`; `step(u)` maps the inputs `(B, m)` of one step to its predictions."""
    previous = np.reshape(previous, (len(previous), -1))
    for name, given in (("X", X), ("y", y)):
        if given is not None and len(given) != len(previous):
            raise ValueError(
                f"the closed loop continues the {len(previous)} sequences of fit, "
                f"got {len(given)} in {name}"
            )
    out = []
    for j in range(n_steps):
        u = previous if X is None else np.concatenate([X[:, j], previous], axis=1)
        previous = np.reshape(step(u), (len(u), -1))
        out.append(previous)
    return np.stack(out, axis=1)
