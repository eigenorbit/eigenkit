"""Classical baselines: scikit-learn factories and time-series regressors.

[`quick_baselines`][eigenkit.benchmark.quick_baselines] returns common
scikit-learn classifiers.
[`PersistenceRegressor`][eigenkit.benchmark.PersistenceRegressor],
[`EchoStateRegressor`][eigenkit.benchmark.EchoStateRegressor] and
[`ContainmentKernelRegressor`][eigenkit.benchmark.ContainmentKernelRegressor] are
regressors for time series that [`compare`][eigenkit.benchmark.compare] accepts like
scikit-learn estimators.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score
from sklearn.utils.validation import check_is_fitted

from eigenkit.core.blocks import AngleEncoding, ExponentialEncoding, PauliEncoding
from eigenkit.reservoir import LinearReadout, _modes


def _span(X: np.ndarray, axes: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The minimum and the span of each feature, with `1` for a constant feature."""
    low = X.min(axis=axes)
    span = X.max(axis=axes) - low
    return low, np.where(span > 0, span, 1.0)


class PersistenceRegressor(RegressorMixin, BaseEstimator):
    """Predict that the next value equals the last observed one, the reference that
    every forecasting model has to beat. Each row of `X` holds the last observed
    value, so `predict` returns the rows themselves.

    Args:
        horizon: The number of steps until the target of a row is observed, at least
            1. In a time-series comparison it must be that number for the data, for
            example `84` for `mackey_glass`. Default: `1`.

    Attributes:
        last_target_: The last target of `fit`.

    Example:
        ```python
        import numpy as np
        from eigenkit.benchmark import PersistenceRegressor

        series = np.sin(np.arange(20) / 3)
        model = PersistenceRegressor().fit(series[:-1, None], series[1:])
        print(model.predict(series[-3:-1, None]))  # the rows: series[-3:-1]
        ```
    """

    input_layout = "target_history"

    def __init__(self, horizon: int = 1):
        self.horizon = horizon

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PersistenceRegressor":
        """Keep the last target.

        Args:
            X: The last observed value for each target, of shape `(n_samples, 1)`.
                It is not used.
            y: The targets, of shape `(n_samples,)` or `(n_samples, n_outputs)`.

        Returns:
            This estimator, so that calls can be chained.

        Raises:
            ValueError: If `horizon` is below 1 or `y` is empty.
        """
        if self.horizon < 1:
            raise ValueError(f"horizon must be at least 1, got {self.horizon}")
        y = np.asarray(y, dtype=np.float64)
        if len(y) == 0:
            raise ValueError("y must not be empty")
        self.last_target_ = y[-1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the last observed values.

        Args:
            X: The last observed value for each target, of shape `(n_samples, 1)`,
                or `(n_samples, n_outputs)`.

        Returns:
            The rows of `X`, of shape `(n_samples,)` for one column and
                `(n_samples, n_outputs)` otherwise.
        """
        check_is_fitted(self)
        X = np.asarray(X, dtype=np.float64)
        return X[:, 0] if X.ndim == 2 and X.shape[1] == 1 else X


class EchoStateRegressor(RegressorMixin, BaseEstimator):
    r"""Echo state network with a ridge readout:

    \[
    x_t = (1 - \mathrm{leak})\, x_{t-1}
    + \mathrm{leak}\, f(W x_{t-1} + W_\mathrm{in} v_t),
    \]

    with \(f = \tanh\) or the identity, and \(v_t\) what the network reads at step
    \(t\), as `input_mode` says: the drive \(u(t)\), which is \(X_t\); the previous
    value of the series \(y_{t-1}\); or both, \([X_t, y_{t-1}]\). Like the quantum
    reservoir estimators, it takes whole series, and starts each new one from the zero
    state.

    Args:
        n_nodes: The number of reservoir nodes, positive. Default: `100`.
        spectral_radius: The largest absolute eigenvalue of the recurrent matrix \(W\),
            positive. Default: `0.9`.
        density: The fraction of nonzero entries of \(W\), in \((0, 1]\). They are
            uniform on \([-1, 1]\) before \(W\) is scaled to `spectral_radius`, and
            `round(density * n_nodes**2)` of them are drawn, at least 1; a draw whose
            spectral radius is 0 is redrawn. It is a setting for `search_space`, not
            part of the default one. Default: `0.1`.
        input_scale: The factor of \(W_\mathrm{in}\), uniform on \([-1, 1]\), for the
            drive and the previous values alike. Default: `1.0`.
        leak: The weight of the new state, in \((0, 1]\). Default: `1.0`.
        activation: `"tanh"` or `"linear"`. Default: `"tanh"`.
        ridge: The L2 penalty of the readout, at least 0. Default: `1e-06`.
        washout: The number of first steps of each series that the readout does not
            learn from, so that the start from the zero state stays out of it.
            Default: `50`.
        scale_inputs: Whether to map each value that the network reads to
            \((x - \min) / \mathrm{span}\), with the range of the values of `X` and `y`
            that `fit` gets. The 0 before the first step is mapped too. Default: `False`.
        random_state: The seed of the weights. Default: `42`.
        input_mode: What the network reads at step \(t\): `"exogenous"`, the drive
            \(X_t\); `"autoregressive"`, the previous value of the series \(y_{t-1}\);
            `"hybrid"`, both, \([X_t, y_{t-1}]\). The previous value before the first
            step of a new series is 0. Default: `"exogenous"`.
        feedback: Where `predict` and `score` take the previous value from:
            `"teacher"`, the true one in `y`, or `"closed_loop"`, the model's own
            prediction. The closed loop continues the series of `fit` from their
            end state, and reads their last target first. `"exogenous"` ignores it,
            and `set_params(feedback=...)` needs no new fit. Default: `"teacher"`.
        init: How \(W\) and \(W_\mathrm{in}\) are drawn. `"count"`: exactly the
            number of nonzero entries that `density` gives, as above. `"mask"`: a
            dense \(W\) uniform on \([-1, 1]\), then a mask that keeps each entry
            with probability `max(density, 2 / n_nodes)`, then \(W_\mathrm{in}\)
            uniform on `[-input_scale, input_scale]`, all from one
            `numpy.random.default_rng(random_state)`; a draw whose spectral radius
            is 0 stays 0. Default: `"count"`.

    Attributes:
        W_: The sparse recurrent weights, of shape `(n_nodes, n_nodes)`.
        W_in_: The input weights, of shape `(n_nodes, m)`: a column for each feature
            of `X`, then one for each output of `y`, as `input_mode` reads them.
        readout_: The fitted [`LinearReadout`][eigenkit.reservoir.LinearReadout].
        end_state_: The state at the end of each series of `fit`, of shape
            `(n_series, n_nodes)`, where continuations and closed loops start.
        last_target_: The last target of each series of `fit`, of shape
            `(n_series, n_outputs)`, the first value that a continuation reads.

    Example:
        ```python
        import numpy as np
        from eigenkit.benchmark import EchoStateRegressor

        series = np.sin(np.arange(300) / 5)[None]  # one series of 300 steps
        model = EchoStateRegressor(n_nodes=50, washout=20, input_mode="autoregressive")
        model.fit(y=series)  # each value from the one before
        future = model.set_params(feedback="closed_loop").predict(n_steps=10)
        ```
    """

    input_layout = "series"

    def __init__(
        self,
        n_nodes: int = 100,
        spectral_radius: float = 0.9,
        density: float = 0.1,
        input_scale: float = 1.0,
        leak: float = 1.0,
        activation: str = "tanh",
        ridge: float = 1e-6,
        washout: int = 50,
        scale_inputs: bool = False,
        random_state: int | None = 42,
        input_mode: str = "exogenous",
        feedback: str = "teacher",
        init: str = "count",
    ):
        self.n_nodes = n_nodes
        self.spectral_radius = spectral_radius
        self.density = density
        self.input_scale = input_scale
        self.leak = leak
        self.activation = activation
        self.ridge = ridge
        self.washout = washout
        self.scale_inputs = scale_inputs
        self.random_state = random_state
        self.input_mode = input_mode
        self.feedback = feedback
        self.init = init

    def _check_params(self) -> None:
        if self.n_nodes <= 0:
            raise ValueError(f"n_nodes must be positive, got {self.n_nodes}")
        if self.spectral_radius <= 0:
            raise ValueError(
                f"spectral_radius must be positive, got {self.spectral_radius}"
            )
        if not 0 < self.density <= 1:
            raise ValueError(f"density must be in (0, 1], got {self.density}")
        if not 0 < self.leak <= 1:
            raise ValueError(f"leak must be in (0, 1], got {self.leak}")
        if self.activation not in ("tanh", "linear"):
            raise ValueError(
                f"activation must be 'tanh' or 'linear', got {self.activation!r}"
            )
        if self.washout < 0:
            raise ValueError(f"washout must not be negative, got {self.washout}")
        if self.init not in ("count", "mask"):
            raise ValueError(f"init must be 'count' or 'mask', got {self.init!r}")

    def _check_washout(self, n_steps: int) -> None:
        """Raise if `washout` leaves no step of a series of `n_steps` steps."""
        if self.washout >= n_steps:
            raise ValueError(
                f"washout must be below the number of steps ({n_steps}), "
                f"got {self.washout}"
            )

    def _draw_weights(self, n_inputs: int) -> None:
        rng = np.random.default_rng(self.random_state)
        n = self.n_nodes
        if self.init == "mask":
            keep = max(self.density, 2.0 / n)
            W = rng.uniform(-1, 1, (n, n)) * (rng.random((n, n)) < keep)
            radius = np.max(np.abs(np.linalg.eigvals(W)))
            self.W_ = W * (self.spectral_radius / radius) if radius > 0 else W
            self.W_in_ = rng.uniform(-self.input_scale, self.input_scale, (n, n_inputs))
            return
        n_nonzero = max(1, round(self.density * n * n))
        for _ in range(100):
            W = np.zeros(n * n)
            W[rng.choice(n * n, n_nonzero, replace=False)] = rng.uniform(-1, 1, n_nonzero)
            W = W.reshape(n, n)
            radius = np.max(np.abs(np.linalg.eigvals(W)))
            if radius > 0:
                break
        else:
            raise ValueError(
                f"100 draws of W with density={self.density} and n_nodes={n} all "
                "had spectral radius 0; raise density"
            )
        self.W_ = W * (self.spectral_radius / radius)
        self.W_in_ = self.input_scale * rng.uniform(-1, 1, (self.n_nodes, n_inputs))

    def _scaled(self, X: np.ndarray) -> np.ndarray:
        if not self.scale_inputs:
            return X
        return (X - self.input_min_) / self.input_span_

    def _update(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """One step of the states `x` of a batch, which reads the scaled inputs `u`."""
        z = x @ self.W_.T + u @ self.W_in_.T
        if self.activation == "tanh":
            z = np.tanh(z)
        return (1 - self.leak) * x + self.leak * z

    def _run(self, U: np.ndarray, x0: np.ndarray | None = None) -> np.ndarray:
        """The states after each step of the series `U`, of shape
        `(n_series, n_steps, n_nodes)`, from the states `x0` or from 0."""
        U = self._scaled(U)
        states = np.empty(U.shape[:2] + (self.n_nodes,))
        x = np.zeros((len(U), self.n_nodes)) if x0 is None else x0
        for t in range(U.shape[1]):
            x = states[:, t] = self._update(x, U[:, t])
        return states

    def fit(
        self, X: np.ndarray | None = None, y: np.ndarray | None = None
    ) -> "EchoStateRegressor":
        r"""Draw the weights and fit the readout on the true previous values.

        Before the first step the previous value is 0, so `fit(y=s)` with
        `input_mode="autoregressive"` learns each value of `s` from the one before.

        Args:
            X: The drive \(u(t)\), of shape `(n_series, n_steps, n_features)`, or `None`
                for `input_mode="autoregressive"`.
            y: The targets, of shape `(n_series, n_steps)` or
                `(n_series, n_steps, n_outputs)`.

        Returns:
            This estimator, so that calls can be chained.

        Raises:
            ValueError: If a parameter is out of range, the arrays do not fit
                `input_mode`, `washout` is not below the number of steps, or 100
                draws of `W` in a row have spectral radius 0.
        """
        self._check_params()
        mode = self.input_mode
        _modes.check_modes(mode, self.feedback)
        X, y = _modes.check_arrays(mode, X, y)
        self._check_washout(y.shape[1])
        self.single_output_ = y.ndim == 2
        y = _modes.as_3d(y)
        self.n_features_in_ = 0 if X is None else X.shape[2]
        self.n_outputs_ = y.shape[2]
        if self.scale_inputs:
            self.input_min_, self.input_span_ = _span(
                _modes.read_values(mode, X, y), (0, 1)
            )
        U = _modes.reservoir_inputs(mode, X, y)
        self._draw_weights(U.shape[2])
        states = self._run(U)
        self.readout_ = LinearReadout(self.ridge).fit(
            states[:, self.washout :].reshape(-1, self.n_nodes),
            y[:, self.washout :].reshape(-1, self.n_outputs_),
        )
        self.end_state_ = states[:, -1].copy()
        self.last_target_ = y[:, -1].copy()
        return self

    def predict(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        n_steps: int | None = None,
        continue_series: bool = False,
    ) -> np.ndarray:
        r"""Predict the target of every step, with the arrays of `input_mode`.

        `"exogenous"` takes `predict(X)`; `"autoregressive"` takes `predict(y=y)`
        with the teacher and `predict(n_steps=k)` in a closed loop; `"hybrid"` takes
        `predict(X, y=y)` and `predict(X)`. A closed loop continues the series of
        `fit` from their end state: it reads their last target first, and then each
        of its own predictions.

        Args:
            X: The drive \(u(t)\), of shape `(n_series, n_steps, n_features)`, or `None`
                for `input_mode="autoregressive"`.
            y: The true values of the series, for `"autoregressive"` and
                `"hybrid"`: the teacher reads `y[:, t - 1]` at step `t`. A closed
                loop does not read them: it warns, and predicts as many steps.
                Default: `None`.
            n_steps: The number of steps of the closed loop of `"autoregressive"`.
                Default: `None`.
            continue_series: Whether the series continue those of `fit`, in the same
                order and number, from their end state; with `"autoregressive"` and
                `"hybrid"`, their first step then reads the last target of `fit`. A
                closed loop always continues them. Default: `False`.

        Returns:
            The predictions, of shape `(n_series, n_steps)`, or
                `(n_series, n_steps, n_outputs)` when the targets of `fit` had
                that shape.

        Raises:
            ValueError: If the arrays do not fit `input_mode` and `feedback`, `X` or
                `y` has another number of features or outputs than in `fit`,
                `n_steps` is not an integer of at least 1, or a continuation has
                other series than `fit`.
        """
        check_is_fitted(self)
        mode = self.input_mode
        _modes.check_modes(mode, self.feedback)
        X, y, n_steps, closed = _modes.predict_arguments(
            mode, self.feedback, X, y, n_steps, self.n_features_in_, self.n_outputs_
        )
        if closed:
            x = self.end_state_

            def step(u):
                nonlocal x
                x = self._update(x, self._scaled(u))
                return self.readout_.predict(x)

            out = _modes.closed_loop(step, self.last_target_, X, n_steps, y)
        else:
            U = _modes.reservoir_inputs(
                mode, X, y, self.last_target_ if continue_series else None
            )
            if continue_series and len(U) != len(self.end_state_):
                raise ValueError(
                    f"continue_series needs the {len(self.end_state_)} sequences of "
                    f"fit, got {len(U)}"
                )
            states = self._run(U, self.end_state_ if continue_series else None)
            out = self.readout_.predict(states.reshape(-1, self.n_nodes)).reshape(
                *U.shape[:2], -1
            )
        return out[..., 0] if self.single_output_ else out

    def score(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        continue_series: bool = False,
    ) -> float:
        r"""Score the predictions of `predict` against the targets `y`.

        The first `washout` steps of a new series are left out, and every step of a
        continuation and of a closed loop counts. A closed loop predicts
        `y.shape[1]` steps, and does not read the values of `y`.

        Args:
            X: The drive, as for `predict`.
            y: The targets, as for `fit`, which `feedback="teacher"` also reads as
                the previous values.
            continue_series: Whether the series continue those of `fit`, as for
                `predict`. Default: `False`.

        Returns:
            The coefficient of determination \(R^2\) over the scored steps, the mean
                over the outputs.

        Raises:
            ValueError: If the arrays do not fit `input_mode`, a closed loop gets
                other series than `fit`, or `washout` is not below the number of
                steps of a new series.
        """
        mode = self.input_mode
        _modes.check_modes(mode, self.feedback)
        X, y = _modes.check_arrays(mode, X, y)
        skip = 0
        if self.feedback == "closed_loop" and mode != "exogenous":
            with warnings.catch_warnings():  # y holds the targets of score here
                warnings.filterwarnings("ignore", "feedback='closed_loop' feeds back")
                preds = self.predict(X, y)
        else:
            if not continue_series:
                self._check_washout(y.shape[1])
                skip = self.washout
            read = None if mode == "exogenous" else y  # the true previous values
            preds = self.predict(X, read, continue_series=continue_series)
        k = self.n_outputs_
        return float(r2_score(y[:, skip:].reshape(-1, k), preds[:, skip:].reshape(-1, k)))


def _frequencies(encoding: Any) -> int:
    """The highest whole frequency that the encoding writes for each input."""
    if isinstance(encoding, AngleEncoding):
        return 1
    if isinstance(encoding, PauliEncoding):
        return encoding.copies
    if isinstance(encoding, ExponentialEncoding):
        return (3**encoding.copies - 1) // 2
    raise ValueError(
        "encoding must be an AngleEncoding, PauliEncoding or ExponentialEncoding, "
        f"got {type(encoding).__name__}"
    )


class ContainmentKernelRegressor(RegressorMixin, BaseEstimator):
    r"""Kernel ridge regression over a window of inputs with
    \(K(x, x') = \prod_k \frac{1 + \sum_{f=1}^{F} \cos f(\theta_k - \theta'_k)}{F + 1}\),
    \(\theta = \mathrm{scale} \cdot x\), so \(K(x, x) = 1\); its span holds every feature
    of a window reservoir that writes each input once with whole frequencies up to \(F\)
    (Xia et al., arXiv:2607.12035,
    Theorem 2). As in the ridge readout of the reservoir estimators, the penalty leaves
    out the intercept.

    Args:
        window: The number of rows in a window, at least 1.
        encoding: The encoding of the reservoir: an `AngleEncoding` (\(F = 1\)), a
            `PauliEncoding` with \(k\) copies (\(F = k\)) or an `ExponentialEncoding`
            with \(k\) copies (\(F = (3^k - 1) / 2\)). Its `scale` is the one of the
            kernel, and its `in_features` the number of columns of `X`.
        ridge: The L2 penalty of the kernel ridge regression, at least 0.
            Default: `1e-06`.
        scale_inputs: Whether to map each input feature to \((x - \min) / \mathrm{span}\),
            with the range of `fit`. Default: `False`.

    Attributes:
        frequencies_: The number \(F\) of frequencies.
        dual_coef_: The weight of each training window in a prediction.
        intercept_: The intercept.

    Example:
        ```python
        import numpy as np
        from eigenkit import AngleEncoding
        from eigenkit.benchmark import ContainmentKernelRegressor

        x = np.random.default_rng(0).uniform(size=(80, 1))
        model = ContainmentKernelRegressor(window=3, encoding=AngleEncoding(1))
        model.fit(x[:60], np.sin(np.pi * x[:60, 0]))
        predictions = model.predict(x[60:])  # one for each complete window
        ```
    """

    def __init__(
        self,
        window: int,
        encoding: Any,
        ridge: float = 1e-6,
        scale_inputs: bool = False,
    ):
        self.window = window
        self.encoding = encoding
        self.ridge = ridge
        self.scale_inputs = scale_inputs

    def _angles(self, X: np.ndarray) -> np.ndarray:
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have shape (n_samples, {self.n_features_in_}), got {X.shape}"
            )
        if len(X) < self.window:
            raise ValueError(f"X needs at least window={self.window} rows, got {len(X)}")
        if self.scale_inputs:
            X = (X - self.input_min_) / self.input_span_
        windows = np.lib.stride_tricks.sliding_window_view(X, self.window, axis=0)
        return self.encoding.scale * windows.reshape(len(windows), -1)

    def _gram(self, theta_a: np.ndarray, theta_b: np.ndarray) -> np.ndarray:
        gram = np.ones((len(theta_a), len(theta_b)))
        for k in range(theta_a.shape[1]):
            delta = theta_a[:, k, None] - theta_b[None, :, k]
            factor = np.ones_like(delta)
            for f in range(1, self.frequencies_ + 1):
                factor += np.cos(f * delta)
            gram *= factor / (self.frequencies_ + 1)
        return gram

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ContainmentKernelRegressor":
        """Fit the kernel ridge regression on the windows of `X`.

        Args:
            X: The inputs in time order, of shape `(n_samples, n_features)`.
            y: The targets, of shape `(n_samples,)`. The first `window - 1`
                targets have no complete window and are not used.

        Returns:
            This estimator, so that calls can be chained.

        Raises:
            ValueError: If `window` is below 1, `ridge` is negative, `encoding` is
                not one of the three supported blocks, `X` does not have
                `encoding.in_features` columns, `y` does not match `X`, or `X` has
                fewer than `window` rows.
        """
        if self.window < 1:
            raise ValueError(f"window must be at least 1, got {self.window}")
        if self.ridge < 0:
            raise ValueError(f"ridge must not be negative, got {self.ridge}")
        self.frequencies_ = _frequencies(self.encoding)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if len(y) != len(X):
            raise ValueError("X and y must have the same number of rows")
        self.n_features_in_ = self.encoding.in_features
        if self.scale_inputs:
            self.input_min_, self.input_span_ = _span(X, (0,))
        self.theta_ = self._angles(X)
        targets = y[self.window - 1 :]
        # The weights G^-1 (y - b), with G = K + ridge I, must sum to 0 for the
        # intercept b that the penalty leaves out.
        solved = (
            KernelRidge(alpha=self.ridge, kernel="precomputed")
            .fit(
                self._gram(self.theta_, self.theta_),
                np.column_stack([np.ones(len(targets)), targets]),
            )
            .dual_coef_
        )
        intercept = solved[:, 1:].sum(axis=0) / solved[:, 0].sum()
        self.dual_coef_ = (solved[:, 1:] - np.outer(solved[:, 0], intercept)).reshape(
            targets.shape
        )
        self.intercept_ = intercept.reshape(targets.shape[1:])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the target at the end of each complete window of `X`.

        Args:
            X: The inputs in time order, of shape `(n_samples, n_features)`.

        Returns:
            The predictions, of shape `(n_samples - window + 1,)`, for the rows
                `window - 1` onward.

        Raises:
            ValueError: If `X` does not have `n_features` columns or has fewer than
                `window` rows.
        """
        check_is_fitted(self)
        theta = self._angles(np.asarray(X, dtype=np.float64))
        return self._gram(theta, self.theta_) @ self.dual_coef_ + self.intercept_

    def score(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        r"""\(R^2\) of `predict(X)` against the targets from row `window - 1` on."""
        k = self.window - 1
        weight = None if sample_weight is None else np.asarray(sample_weight)[k:]
        return super().score(X, np.asarray(y)[k:], weight)


def _probabilistic_svc(SVC):
    """An RBF SVC with `predict_proba`, without scikit-learn 1.9's deprecation."""
    import sklearn
    from sklearn.utils.fixes import parse_version

    if parse_version(sklearn.__version__).release < (1, 9):
        return SVC(probability=True)
    from sklearn.calibration import CalibratedClassifierCV

    return CalibratedClassifierCV(SVC(), ensemble=False)


def quick_baselines() -> list[Any]:
    """Return a list of common scikit-learn classifiers with sensible defaults.

    The list contains a `SVC` with a radial basis function (RBF) kernel and
    probabilities, so that `roc_auc` can be computed, a `RandomForestClassifier`, a
    `LogisticRegression` and a `KNeighborsClassifier`. `XGBClassifier` and
    `LGBMClassifier` are added when their packages can be imported.

    scikit-learn 1.9 deprecates `SVC(probability=True)`. From that version, the
    support vector classifier is wrapped as
    `CalibratedClassifierCV(SVC(), ensemble=False)`, the replacement that
    scikit-learn documents, so the results table calls it `CalibratedClassifierCV`.

    Returns:
        A list of classifiers that follow the scikit-learn interface, created but
            not fitted.

    Example:
        ```python
        from eigenkit.benchmark import compare, quick_baselines
        results = compare(models=quick_baselines(), dataset="iris", n_seeds=2)
        ```
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    baselines: list[Any] = [
        _probabilistic_svc(SVC),
        RandomForestClassifier(n_estimators=100),
        LogisticRegression(max_iter=1000),
        KNeighborsClassifier(),
    ]

    try:
        from xgboost import XGBClassifier

        baselines.append(XGBClassifier(eval_metric="logloss"))
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier

        baselines.append(LGBMClassifier(verbose=-1))
    except ImportError:
        pass

    return baselines
