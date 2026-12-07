"""The time-series tasks, the blocked validation split, the standardised ridge
readout and the mask draw of the echo state network.

They are checked against the reference arrays made by a separate implementation
(see `weak_readout_reference.py`; the tests that read them skip without them), and
against references written here: a ridge readout by the normal equations, the NARMA recursion and the echo
state update.
"""

from __future__ import annotations

import numpy as np
import pytest
from weak_readout_reference import CASES, needs_reference, reference_array

from eigenkit.benchmark import (
    BlockedValidation,
    EchoStateRegressor,
    forecast_task,
    mean_horizon_r2,
    memory_capacity_r2,
    narma_task,
    short_term_memory_task,
    standardize_fit,
)
from eigenkit.datasets import generate_narma, load_dataset


TASKS = {c["task"]: c["key"] for c in CASES["task"]}
#: The rows of every task of 1,000 steps: 100 washout steps, and the last 6 steps,
#: whose 6-step-ahead targets lie past the end.
SPLIT = BlockedValidation(drop_last=6)


def array(key: str) -> np.ndarray:
    return reference_array(key)


def task(name: str) -> tuple[np.ndarray, np.ndarray]:
    return array(f"{TASKS[name]}/inputs"), array(f"{TASKS[name]}/targets")


def ridge_normal_equations(Xf, Yf, Xe, alpha, min_std):
    """Ridge with an intercept on standardised features, by the normal equations."""
    mean, std = Xf.mean(0), Xf.std(0)
    keep = std >= min_std
    A = (Xf[:, keep] - mean[keep]) / std[keep]
    B = (Xe[:, keep] - mean[keep]) / std[keep]
    W = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (Yf - Yf.mean(0)))
    return B @ W + Yf.mean(0)


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #
@needs_reference
def test_short_term_memory_task_equals_the_reference():
    u, Y = short_term_memory_task()
    ref_u, ref_Y = task("stm")
    np.testing.assert_array_equal(u, ref_u)
    np.testing.assert_array_equal(Y, ref_Y)  # NaN where the delay reaches before 0


def test_short_term_memory_targets_are_the_delayed_inputs():
    u, Y = short_term_memory_task(n_steps=50, delays=[3, 1], random_state=7)
    np.testing.assert_array_equal(u, np.random.default_rng(7).uniform(0, 1, 50))
    assert np.isnan(Y[:3, 0]).all() and np.isnan(Y[:1, 1]).all()
    np.testing.assert_array_equal(Y[3:, 0], u[:-3])
    np.testing.assert_array_equal(Y[1:, 1], u[:-1])


@needs_reference
def test_narma_task_equals_the_reference():
    u, Y = narma_task()
    ref_u, ref_Y = task("narma")
    np.testing.assert_allclose(u, ref_u, rtol=0, atol=1e-15)
    np.testing.assert_allclose(Y, ref_Y, rtol=0, atol=1e-15, equal_nan=True)
    assert np.isnan(Y[-1, 0])


def test_narma_burn_in_runs_the_recursion_from_the_first_draw():
    rng = np.random.default_rng(3)
    u = rng.uniform(0.0, 0.5, 120 + 50)
    y = np.zeros(len(u))
    for t in range(9, len(u) - 1):
        y[t + 1] = 0.3 * y[t] + 0.05 * y[t] * y[t - 9 : t + 1].sum()
        y[t + 1] += 1.5 * u[t - 9] * u[t] + 0.1
    got_u, got_y = generate_narma(120, input_range=(0, 0.5), random_state=3, burn_in=50)
    np.testing.assert_array_equal(got_u[:, 0], u[50:])
    np.testing.assert_allclose(got_y, y[50:], rtol=0, atol=1e-15)


def test_narma_default_burn_in_is_the_order():
    a = generate_narma(80, random_state=1)
    b = generate_narma(80, random_state=1, burn_in=10)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    with pytest.raises(ValueError, match="burn_in"):
        generate_narma(80, burn_in=9)


@needs_reference
@pytest.mark.parametrize("name", ["santafe", "respiration"])
def test_forecast_task_targets_are_the_series_ahead(name):
    x, ref_Y = task(name)
    # The reference inputs are already scaled to [0, 1]; scaling them again changes
    # nothing but round-off, and the targets are the same values shifted.
    inputs, Y = forecast_task(5.0 + 3.0 * x)
    np.testing.assert_allclose(inputs, x, rtol=0, atol=1e-15)
    np.testing.assert_allclose(Y, ref_Y, rtol=0, atol=1e-15, equal_nan=True)


def test_forecast_task_uses_the_first_steps_and_scales_on_them():
    series = np.r_[np.arange(10.0), 100.0]
    x, Y = forecast_task(series, horizons=[2], n_steps=10)
    np.testing.assert_allclose(x, np.arange(10) / 9)
    np.testing.assert_allclose(Y[:8, 0], np.arange(2, 10) / 9)
    assert np.isnan(Y[8:, 0]).all()


@pytest.mark.parametrize(
    "call",
    [
        lambda: short_term_memory_task(n_steps=10, delays=10),
        lambda: short_term_memory_task(delays=[0]),
        lambda: forecast_task(np.ones(20), n_steps=10),
        lambda: forecast_task(np.arange(5.0), n_steps=6),
        lambda: forecast_task(np.arange(20.0)[:, None]),
        lambda: forecast_task(np.arange(20.0), horizons=10, n_steps=10),
    ],
)
def test_tasks_refuse_bad_arguments(call):
    with pytest.raises(ValueError):
        call()


def test_narma_task_needs_two_steps():
    with pytest.raises(ValueError, match="n_steps must be >= 2"):
        narma_task(n_steps=1)


def _hosted_series(name, tmp_path):
    try:
        data = load_dataset(name, split=False, cache_dir=str(tmp_path))
    except OSError as error:
        pytest.skip(f"{name} could not be downloaded: {error}")
    return np.r_[data["X"][:, 0], data["y"][-1]]


@needs_reference
@pytest.mark.slow
@pytest.mark.parametrize(
    "dataset, name, length",
    [("santafe_laser", "santafe", 10093), ("santafe_respiration", "respiration", 34000)],
)
def test_hosted_series_give_the_reference_forecast_tasks(tmp_path, dataset, name, length):
    series = _hosted_series(dataset, tmp_path)
    assert len(series) == length
    x, Y = forecast_task(series)
    ref_x, ref_Y = task(name)
    np.testing.assert_array_equal(x, ref_x)
    np.testing.assert_array_equal(Y, ref_Y)


# --------------------------------------------------------------------------- #
# The split
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", CASES["rows"], ids=lambda c: c["key"])
def test_blocked_validation_equals_the_reference_rows(case):
    train, val, test = BlockedValidation(drop_last=6, gap=case["gap"]).rows(case["T"])
    np.testing.assert_array_equal(train, array(f"{case['key']}/train"))
    np.testing.assert_array_equal(val, array(f"{case['key']}/val"))
    np.testing.assert_array_equal(test, array(f"{case['key']}/test"))


def reference_rows(T, washout=100, drop_last=6):
    """The rows as the protocol states them: of n rows, int(0.60 n) training and
    int(0.15 n) validation shares, in 20 blocks with every fifth (index 2 mod 5)
    validation, the rest test."""
    idx = np.arange(washout, T - drop_last)
    b = int(0.60 * len(idx)) + int(0.15 * len(idx))
    blocks = np.array_split(idx[:b], 20)
    va = np.concatenate([blk for i, blk in enumerate(blocks) if i % 5 == 2])
    tr = np.concatenate([blk for i, blk in enumerate(blocks) if i % 5 != 2])
    return tr, va, idx[b:]


def test_blocked_validation_follows_the_shares_at_every_length():
    # Lengths where int(0.75 n) and int(0.60 n) + int(0.15 n) differ included,
    # for example 999 and 1002.
    splitter = BlockedValidation(drop_last=6)
    for T in list(range(140, 3000)) + [10**4 + 3, 10**5 + 1]:
        for got, ref in zip(splitter.rows(T), reference_rows(T)):
            np.testing.assert_array_equal(got, ref, err_msg=f"T={T}")


def test_blocked_validation_by_hand():
    # 50 steps, washout 5, drop_last 3: rows 5..46, 42 rows. Blocks 1 and 3 of 4
    # are validation, a share 0.75 * 2 / 4 = 0.375, and training 0.375 too, so the
    # first int(15.75) + int(15.75) = 30 rows (not int(0.75 * 42) = 31) are cut
    # into 4 blocks of 8, 8, 7, 7.
    train, val, test = BlockedValidation(
        n_blocks=4, every=2, offset=1, washout=5, drop_last=3
    ).rows(50)
    np.testing.assert_array_equal(val, np.r_[13:21, 28:35])
    np.testing.assert_array_equal(train, np.r_[5:13, 21:28])
    np.testing.assert_array_equal(test, np.r_[35:47])
    # gap 2 drops the training rows 11, 12 and 26, 27 and the validation rows 33, 34.
    train, val, _ = BlockedValidation(
        n_blocks=4, every=2, offset=1, washout=5, drop_last=3, gap=2
    ).rows(50)
    np.testing.assert_array_equal(train, np.r_[5:11, 21:26])
    np.testing.assert_array_equal(val, np.r_[13:21, 28:33])


def test_blocked_validation_is_a_scikit_learn_splitter():
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_val_score

    X = np.random.default_rng(0).normal(size=(300, 2))
    y = X @ [1.0, -2.0]
    splitter = BlockedValidation(washout=10)
    (pair,) = list(splitter.split(X))
    np.testing.assert_array_equal(pair[0], splitter.rows(300)[0])
    np.testing.assert_array_equal(pair[1], splitter.rows(300)[1])
    assert splitter.get_n_splits() == 1
    assert cross_val_score(Ridge(1e-6), X, y, cv=splitter).shape == (1,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_blocks": 0},
        {"every": 0},
        {"offset": 5},
        {"offset": -1},
        {"test_fraction": 0.0},
        {"test_fraction": 1.0},
        {"washout": -1},
        {"drop_last": -1},
        {"gap": -1},
    ],
)
def test_blocked_validation_refuses_bad_settings(kwargs):
    with pytest.raises(ValueError):
        BlockedValidation(**kwargs)


def test_blocked_validation_refuses_too_short_series():
    with pytest.raises(ValueError, match="too few"):
        BlockedValidation().rows(120)
    with pytest.raises(ValueError, match="no validation row"):
        BlockedValidation(n_blocks=2, every=5, offset=3).rows(1000)
    with pytest.raises(ValueError, match="no training row"):
        BlockedValidation(every=1, offset=0).rows(1000)


# --------------------------------------------------------------------------- #
# The readout
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", CASES["readout"], ids=lambda c: c["key"])
def test_standardize_fit_equals_the_reference_scores(case):
    X = array(case["features"])
    _, Y = task(case["task"])
    k = case["key"]
    fit = standardize_fit(X, Y, SPLIT)
    np.testing.assert_array_equal(fit.alphas, array(f"{k}/alphas"))
    np.testing.assert_allclose(fit.test_r2, array(f"{k}/test_r2"), rtol=0, atol=1e-10)
    np.testing.assert_allclose(fit.val_r2, array(f"{k}/val_r2"), rtol=0, atol=1e-10)
    np.testing.assert_allclose(fit.val_mse, array(f"{k}/val_mse"), rtol=0, atol=1e-12)
    assert memory_capacity_r2(fit.val_r2) == pytest.approx(
        float(array(f"{k}/val_score")), abs=1e-10
    )
    purged = standardize_fit(X, Y, BlockedValidation(drop_last=6, gap=6))
    np.testing.assert_allclose(
        purged.test_r2, array(f"{k}/test_r2_gap6"), rtol=0, atol=1e-10
    )


@needs_reference
def test_the_round_off_case_needs_the_threshold():
    """The features of `readout/002` have columns whose spread on the training rows
    is round-off; kept and scaled to unit variance, they change the scores."""
    (case,) = [c for c in CASES["readout"] if "readout_features" in c["features"]]
    X = array(case["features"])
    _, Y = task("stm")
    std = X[SPLIT.rows(len(X))[0]].std(axis=0)
    assert np.any((std >= 1e-12) & (std < 1e-7))
    loose = standardize_fit(X, Y, SPLIT, min_std=1e-12)
    assert np.max(np.abs(loose.test_r2 - array(f"{case['key']}/test_r2"))) > 1e-6


def test_standardize_fit_equals_the_normal_equations():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 6)) * [1, 2, 3, 1e-3, 5, 1]
    X[:, 4] = 2.0 + 1e-9 * rng.normal(size=400)  # round-off spread: dropped
    Y = np.stack([X[:, 0] - X[:, 1], np.sin(X[:, 2])], 1) + 0.3 * rng.normal(
        size=(400, 2)
    )
    alphas = np.array([1e-3, 1.0, 30.0, 300.0])
    split = BlockedValidation(n_blocks=8, every=4, offset=1, washout=20, drop_last=2)
    tr, va, te = split.rows(400)
    fit = standardize_fit(X, Y, split, alphas)

    mse = np.array(
        [
            ((ridge_normal_equations(X[tr], Y[tr], X[va], a, 1e-7) - Y[va]) ** 2).mean(0)
            for a in alphas
        ]
    )
    np.testing.assert_allclose(fit.val_mse, mse, rtol=1e-10)
    best = mse.argmin(0)
    np.testing.assert_array_equal(fit.alpha, alphas[best])
    np.testing.assert_allclose(fit.val_r2, 1 - mse.min(0) / Y[va].var(0), rtol=1e-10)
    fit_rows = np.r_[tr, va]
    for j in range(2):
        pred = ridge_normal_equations(
            X[fit_rows], Y[fit_rows], X[te], alphas[best[j]], 1e-7
        )
        np.testing.assert_allclose(fit.test_prediction[:, j], pred[:, j], rtol=1e-10)
        r2 = 1 - np.mean((pred[:, j] - Y[te, j]) ** 2) / Y[te, j].var()
        assert fit.test_r2[j] == pytest.approx(r2, abs=1e-12)
    np.testing.assert_array_equal(fit.kept, [True] * 4 + [False, True])
    np.testing.assert_array_equal(fit.test, te)


def test_standardize_fit_takes_one_target_and_defaults():
    u, Y = short_term_memory_task(delays=[2])
    features = np.stack([np.roll(u, k) for k in range(4)], axis=1)
    fit = standardize_fit(features, Y[:, 0])
    assert fit.test_r2.shape == (1,)
    assert fit.test_r2[0] == pytest.approx(1.0, abs=1e-9)  # a feature is the target
    # The powers of ten from their decimal forms, the nearest doubles on any
    # processor (numpy.power may differ in the last bit where it is vectorised).
    np.testing.assert_array_equal(
        fit.alphas, [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2]
    )
    # Default rows: steps 100..999, 900 rows; 540 + 135 = 675 in 20 blocks, the
    # first 15 of 34 rows and the last 5 of 33; blocks 2, 7, 12, 17 validation.
    sizes = [34] * 15 + [33] * 5
    starts = 100 + np.cumsum([0] + sizes[:-1])
    blocks = [np.arange(a, a + k) for a, k in zip(starts, sizes)]
    np.testing.assert_array_equal(fit.val, np.concatenate(blocks[2::5]))
    np.testing.assert_array_equal(
        fit.train, np.concatenate([b for i, b in enumerate(blocks) if i % 5 != 2])
    )
    np.testing.assert_array_equal(fit.test, np.arange(775, 1000))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"alphas": [0.0, 1.0]}, "alphas"),
        ({"alphas": []}, "alphas"),
        ({"min_std": -1.0}, "min_std"),
    ],
)
def test_standardize_fit_refuses_bad_settings(kwargs, match):
    X, Y = np.ones((1000, 2)), np.ones(1000)
    with pytest.raises(ValueError, match=match):
        standardize_fit(X, Y, **kwargs)


def test_standardize_fit_refuses_missing_targets_and_shapes():
    _, Y = short_term_memory_task()
    X = np.random.default_rng(0).normal(size=(1000, 3))
    with pytest.raises(ValueError, match="finite"):
        standardize_fit(X, Y, BlockedValidation(washout=5))  # delays 6..12 are NaN
    with pytest.raises(ValueError, match="shape"):
        standardize_fit(X[:-1], Y)


def test_scores_of_several_targets():
    r2 = np.array([0.9, -0.4, 0.5, 0.0])
    assert memory_capacity_r2(r2) == pytest.approx(1.4)
    assert mean_horizon_r2(r2) == pytest.approx(1.4 / 4)


# --------------------------------------------------------------------------- #
# The echo state network
# --------------------------------------------------------------------------- #
def esn_states(W, W_in, s, leak):
    x = np.zeros(len(W))
    out = np.empty((len(s), len(W)))
    for t, st in enumerate(s):
        x = (1 - leak) * x + leak * np.tanh(W @ x + W_in[:, 0] * st)
        out[t] = x
    return out


@pytest.mark.parametrize("case", CASES["esn"], ids=lambda c: c["key"])
def test_mask_draw_rebuilds_the_reference_network(case):
    """The weights of the mask draw give the reference states, through the network's
    own update (its state after 100 steps) and through the update written here."""
    s, Y = task(case["task"])
    model = EchoStateRegressor(
        n_nodes=case["N"],
        spectral_radius=case["rho"],
        density=case["density"],
        input_scale=case["sigma"],
        leak=case["a"],
        random_state=case["seed"],
        washout=100,
        init="mask",
    ).fit(s[None, :, None], s[None])
    ref = array(f"{case['key']}/features")
    short = model.set_params(washout=10).fit(s[None, :100, None], s[None, :100])
    np.testing.assert_allclose(short.end_state_[0], ref[99], rtol=0, atol=1e-12)
    states = esn_states(model.W_, model.W_in_, s, case["a"])
    np.testing.assert_allclose(
        states[:100], array(f"{case['key']}/features"), rtol=0, atol=1e-12
    )
    fit = standardize_fit(states, Y, SPLIT)
    np.testing.assert_allclose(
        fit.test_r2, array(f"{case['key']}/test_r2"), rtol=0, atol=1e-10
    )


def test_mask_draw_by_hand():
    rng = np.random.default_rng(4)
    W = rng.uniform(-1, 1, (5, 5)) * (rng.random((5, 5)) < 0.4)  # max(0.1, 2/5)
    W *= 0.7 / np.max(np.abs(np.linalg.eigvals(W)))
    W_in = rng.uniform(-0.3, 0.3, (5, 2))
    model = EchoStateRegressor(
        n_nodes=5,
        spectral_radius=0.7,
        density=0.1,
        input_scale=0.3,
        random_state=4,
        washout=0,
        init="mask",
    ).fit(np.zeros((1, 10, 2)), np.zeros((1, 10)))
    np.testing.assert_allclose(model.W_, W, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(model.W_in_, W_in)
    assert EchoStateRegressor().init == "count"
    with pytest.raises(ValueError, match="init"):
        EchoStateRegressor(init="dense").fit(np.zeros((1, 10, 1)), np.zeros((1, 10)))
