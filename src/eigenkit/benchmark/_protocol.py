"""A readout protocol for reservoir features on one time series.

[`BlockedValidation`][eigenkit.benchmark.BlockedValidation] splits the time axis into
training, validation and test rows: the test rows are the last stretch, and the
validation rows are blocks spread over the rest, so that they sample the whole
training period.
[`standardize_fit`][eigenkit.benchmark.standardize_fit] fits a ridge readout on those
rows, with the penalty chosen on the validation rows for each target, and scores it on
the test rows. [`memory_capacity_r2`][eigenkit.benchmark.memory_capacity_r2] and
[`mean_horizon_r2`][eigenkit.benchmark.mean_horizon_r2] sum or average the scores of
several targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np


# The default penalty grid of standardize_fit: 1e-8, 1e-7, ..., 1e2. It is built
# from decimal strings, not numpy.logspace, so that every platform gets the same
# doubles.
_DEFAULT_ALPHAS = np.array([float(f"1e{k}") for k in range(-8, 3)])


@dataclass(frozen=True)
class BlockedValidation:
    r"""Training, validation and test rows on the time axis of one series.

    The rows are the steps `washout` to `n_samples - drop_last - 1`, \(n\) in all.
    The blocks whose index `i` has `i % every == offset`, \(k\) of the `n_blocks`,
    hold the validation rows, a share \(f_v = (1 - f_t)\,k / n_\mathrm{blocks}\) of
    the rows, with \(f_t\) = `test_fraction`; the other blocks hold the training
    rows, a share \(1 - f_t - f_v\). Each share is rounded down on its own: the first
    \(\lfloor (1 - f_t - f_v)\, n \rfloor + \lfloor f_v n \rfloor\) rows are cut into
    `n_blocks` contiguous blocks of nearly equal length (as `numpy.array_split` cuts
    them), and the rows after them, about the last `test_fraction`, are the test
    rows. With the defaults, 4 of 20 blocks are validation, 15% of all rows, and they
    sample the whole training period, not one stretch of it.

    `gap` purges the rows whose targets reach into the next held-out block: the
    training rows less than or equal to `gap` steps before a validation block or the
    test block, and the validation rows as close to the test block. Use it when a
    target lies up to `gap` steps ahead of its row.

    It follows the splitter interface of scikit-learn: `split` yields the one pair
    `(train, validation)`, and `get_n_splits` returns 1. `rows` returns the test
    rows too.

    Args:
        n_blocks: The number of blocks the training and validation rows are cut
            into, at least 1. Default: `20`.
        every: The period of the validation blocks, at least 1. Default: `5`.
        offset: The index of the first validation block, from 0 to `every - 1`.
            Default: `2`.
        test_fraction: The fraction of the rows held out for the test, in
            \((0, 1)\). Default: `0.25`.
        washout: The number of first steps that are no row, so that the start of
            the reservoir stays out of the fit, at least 0. Default: `100`.
        drop_last: The number of last steps that are no row, for example the steps
            whose targets lie past the end of the series, at least 0. Default: `0`.
        gap: The purge before each held-out block, in steps, at least 0. Default:
            `0`.

    Example:
        ```python
        from eigenkit.benchmark import BlockedValidation

        splitter = BlockedValidation(drop_last=6)
        train, val, test = splitter.rows(1000)
        print(len(train), len(val), len(test))  # 536 134 224
        ```
    """

    n_blocks: int = 20
    every: int = 5
    offset: int = 2
    test_fraction: float = 0.25
    washout: int = 100
    drop_last: int = 0
    gap: int = 0

    def __post_init__(self) -> None:
        if self.n_blocks < 1:
            raise ValueError(f"n_blocks must be >= 1, got {self.n_blocks}")
        if self.every < 1:
            raise ValueError(f"every must be >= 1, got {self.every}")
        if not 0 <= self.offset < self.every:
            raise ValueError(
                f"offset must be in [0, every - 1] = [0, {self.every - 1}], "
                f"got {self.offset}"
            )
        if not 0 < self.test_fraction < 1:
            raise ValueError(f"test_fraction must be in (0, 1), got {self.test_fraction}")
        for name in ("washout", "drop_last", "gap"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")

    def rows(self, n_samples: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the training, validation and test rows of a series of
        `n_samples` steps.

        Args:
            n_samples: The number of steps of the series.

        Returns:
            The triple `(train, validation, test)` of increasing step indices.

        Raises:
            ValueError: If one of the three sets is empty, or a block has no row.
        """
        held = [i % self.every == self.offset for i in range(self.n_blocks)]
        if not any(held):
            raise ValueError(
                f"no block index i < n_blocks = {self.n_blocks} has "
                f"i % {self.every} == {self.offset}, so there is no validation row"
            )
        if all(held):
            raise ValueError(
                f"every block index i < n_blocks = {self.n_blocks} has "
                f"i % {self.every} == {self.offset}, so there is no training row"
            )
        idx = np.arange(self.washout, n_samples - self.drop_last)
        val_share = (1 - self.test_fraction) * sum(held) / self.n_blocks
        train_share = (1 - self.test_fraction) - val_share
        n_fit = int(train_share * len(idx)) + int(val_share * len(idx))
        if n_fit < self.n_blocks or n_fit == len(idx):
            raise ValueError(
                f"{n_samples} steps leave {len(idx)} rows, too few for "
                f"{self.n_blocks} blocks and a test fraction of {self.test_fraction}"
            )
        blocks = np.array_split(idx[:n_fit], self.n_blocks)
        val = np.concatenate([b for b, h in zip(blocks, held) if h])
        train = np.concatenate([b for b, h in zip(blocks, held) if not h])
        test = idx[n_fit:]
        if self.gap:
            starts = np.array([b[0] for b, h in zip(blocks, held) if h] + [test[0]])
            ahead = (train[:, None] < starts) & (train[:, None] + self.gap >= starts)
            train = train[~ahead.any(axis=1)]
            val = val[val + self.gap < test[0]]
        if not len(train) or not len(val):
            raise ValueError(
                f"gap = {self.gap} purges every training or validation row of a "
                f"series of {n_samples} steps"
            )
        return train, val, test

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield the one pair of training and validation rows.

        Args:
            X: The samples, one row per step; only their number is used.
            y: Not used. Default: `None`.
            groups: Not used. Default: `None`.

        Yields:
            The pair `(train, validation)` of step indices.
        """
        train, val, _ = self.rows(len(X))
        yield train, val

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of splits, 1.

        Args:
            X: Not used. Default: `None`.
            y: Not used. Default: `None`.
            groups: Not used. Default: `None`.

        Returns:
            1.
        """
        return 1


@dataclass(frozen=True)
class StandardizedFit:
    """The result of [`standardize_fit`][eigenkit.benchmark.standardize_fit].

    Args:
        alphas: The penalty grid, of shape `(n_alphas,)`.
        alpha: The penalty chosen for each target on the validation rows, of shape
            `(n_targets,)`.
        val_mse: The mean squared error on the validation rows of the readout fitted
            on the training rows, for each penalty and target, of shape
            `(n_alphas, n_targets)`.
        val_r2: The coefficient of determination on the validation rows at the
            chosen penalty, of shape `(n_targets,)`.
        test_r2: The coefficient of determination on the test rows of the readout
            refitted on the training and validation rows, of shape `(n_targets,)`.
        test_prediction: Its predictions on the test rows, of shape
            `(n_test, n_targets)`.
        kept: Which features the refitted readout uses, of shape `(n_features,)`.
        train: The training rows.
        val: The validation rows.
        test: The test rows.
    """

    alphas: np.ndarray
    alpha: np.ndarray
    val_mse: np.ndarray
    val_r2: np.ndarray
    test_r2: np.ndarray
    test_prediction: np.ndarray
    kept: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def _ridge_predictions(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    X_eval: np.ndarray,
    alphas: np.ndarray,
    min_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Ridge predictions on `X_eval` for every penalty, of shape
    `(n_alphas, n_eval, n_targets)`, and the mask of the kept features.

    The features are standardised on the fitted rows, and the ones whose standard
    deviation there is below `min_std` are left out; the targets are centred.
    """
    mean, std = X_fit.mean(axis=0), X_fit.std(axis=0)
    kept = std >= min_std
    A = (X_fit[:, kept] - mean[kept]) / std[kept]
    B = (X_eval[:, kept] - mean[kept]) / std[kept]
    y_mean = Y_fit.mean(axis=0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    UtY = U.T @ (Y_fit - y_mean)
    out = np.empty((len(alphas), len(X_eval), Y_fit.shape[1]))
    for k, alpha in enumerate(alphas):
        W = Vt.T @ ((s / (s**2 + alpha))[:, None] * UtY)
        out[k] = B @ W + y_mean
    return out, kept


def standardize_fit(
    features: np.ndarray,
    targets: np.ndarray,
    splitter: BlockedValidation | None = None,
    alphas: np.ndarray | None = None,
    min_std: float = 1e-7,
) -> StandardizedFit:
    r"""Fit a ridge readout with the penalty chosen on validation rows, and test it.

    1. The features are standardised with the mean and standard deviation of the
       training rows. A feature whose standard deviation there is below `min_std`
       is left out: its spread is round-off, and scaling it to unit variance would
       turn the round-off into a feature.
    2. For each penalty \(\alpha\) of `alphas`, ridge regression with an intercept
       is fitted on the training rows, with the weights
       \(W = (A^\top A + \alpha I)^{-1} A^\top (Y - \bar Y)\) of the standardised
       features \(A\), and scored on the validation rows.
    3. For each target, the penalty with the lowest validation error is chosen.
    4. The readout is refitted on the training and validation rows, standardised
       on them, and scored on the test rows by
       \(R^2 = 1 - \mathrm{MSE} / \mathrm{Var}(y)\).

    Args:
        features: The features, of shape `(n_samples, n_features)`, one row per
            step of the series.
        targets: The targets, of shape `(n_samples,)` or `(n_samples, n_targets)`.
            Values that are no row of the splitter may be NaN, for example the
            targets before the first delay or past the end of the series.
        splitter: The rows. Default: `None`, which is `BlockedValidation()`. With
            targets up to \(h\) steps ahead, pass `BlockedValidation(drop_last=h)`
            so that every task of one series has the same rows.
        alphas: The penalty grid, positive. Default: `None`, which is
            \(10^{-8}, 10^{-7}, \dots, 10^{2}\).
        min_std: The smallest standard deviation on the fitted rows of a feature
            that the readout uses, at least 0. Default: `1e-07`.

    Returns:
        The [`StandardizedFit`][eigenkit.benchmark.StandardizedFit] with the chosen
            penalties, the validation errors and the test scores.

    Raises:
        ValueError: If `features` and `targets` have another number of rows, a
            target used by the fit is not finite, a penalty is not positive, or
            `min_std` is negative.

    Example:
        ```python
        import numpy as np
        from eigenkit.benchmark import BlockedValidation, standardize_fit

        rng = np.random.default_rng(0)
        u = rng.uniform(size=1000)
        features = np.stack([np.roll(u, k) for k in range(4)], axis=1)
        fit = standardize_fit(features, np.roll(u, 2), BlockedValidation())
        print(fit.test_r2)  # close to 1: the third feature is the target
        ```
    """
    X = np.asarray(features, dtype=np.float64)
    Y = np.asarray(targets, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y):
        raise ValueError(
            "features must have shape (n_samples, n_features) and targets "
            f"(n_samples,) or (n_samples, n_targets), got {X.shape} and {Y.shape}"
        )
    if min_std < 0:
        raise ValueError(f"min_std must be >= 0, got {min_std}")
    alphas = _DEFAULT_ALPHAS if alphas is None else np.asarray(alphas, dtype=np.float64)
    if alphas.ndim != 1 or not len(alphas) or not np.all(alphas > 0):
        raise ValueError("alphas must be a non-empty 1-D array of positive penalties")
    splitter = BlockedValidation() if splitter is None else splitter
    train, val, test = splitter.rows(len(X))
    used = np.concatenate([train, val, test])
    if not np.all(np.isfinite(Y[used])) or not np.all(np.isfinite(X[used])):
        raise ValueError("the features and targets of every row must be finite")

    pred_val, _ = _ridge_predictions(X[train], Y[train], X[val], alphas, min_std)
    val_mse = ((pred_val - Y[val][None]) ** 2).mean(axis=1)
    best = np.argmin(val_mse, axis=0)
    val_r2 = 1.0 - val_mse.min(axis=0) / Y[val].var(axis=0)

    fit_rows = np.concatenate([train, val])
    pred_test, kept = _ridge_predictions(
        X[fit_rows], Y[fit_rows], X[test], alphas, min_std
    )
    test_prediction = pred_test[best, :, np.arange(Y.shape[1])].T
    test_r2 = 1.0 - ((test_prediction - Y[test]) ** 2).mean(axis=0) / Y[test].var(axis=0)
    return StandardizedFit(
        alphas=alphas,
        alpha=alphas[best],
        val_mse=val_mse,
        val_r2=val_r2,
        test_r2=test_r2,
        test_prediction=test_prediction,
        kept=kept,
        train=train,
        val=val,
        test=test,
    )


def memory_capacity_r2(r2: np.ndarray) -> float:
    r"""Return the memory capacity \(\sum_k \max(0, R^2_k)\) of the scores of
    several delays.

    Args:
        r2: The coefficients of determination, one per delay.

    Returns:
        The sum of their positive parts.
    """
    return float(np.clip(np.asarray(r2, dtype=np.float64), 0.0, None).sum())


def mean_horizon_r2(r2: np.ndarray) -> float:
    r"""Return the mean \(\frac{1}{H}\sum_h \max(0, R^2_h)\) of the scores of
    several horizons.

    Args:
        r2: The coefficients of determination, one per forecast horizon.

    Returns:
        The mean of their positive parts.
    """
    return float(np.clip(np.asarray(r2, dtype=np.float64), 0.0, None).mean())
