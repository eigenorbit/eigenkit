"""Tests for the time-series and Fourier generators of eigenkit.datasets.

The Fourier generators are compared with copies of reference code:
`generate_target`, the target of Domingo et al. (arXiv:2607.09445, Eq. 19), and
`generate_narma_fourier_task`, NARMA driven by such a series.
"""

import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from eigenkit.datasets import (
    generate_fourier_series,
    generate_lorenz63,
    generate_mackey_glass,
    generate_memory_task,
    generate_narma,
    load_dataset,
)


def _narma_loop(u, order, alpha=0.3, beta=0.05, gamma=1.5, delta=0.1):
    """Eq. 5 of Wringe et al. (arXiv:2405.06561), one term at a time."""
    y = np.zeros(len(u))
    with np.errstate(all="ignore"):
        for t in range(order - 1, len(u) - 1):
            y[t + 1] = (
                alpha * y[t]
                + beta * y[t] * sum(y[t - i] for i in range(order))
                + gamma * u[t - order + 1] * u[t]
                + delta
            )
    return y


def generate_target(x, n_a=6, seed=0):
    """Random Fourier series target with (3^n_a - 1)/2 frequency components."""
    rng = np.random.default_rng(seed)
    K = (3**n_a - 1) // 2
    a = rng.uniform(-1, 1, size=K + 1)
    b = rng.uniform(-1, 1, size=K + 1)
    y = np.zeros_like(x)
    for k in range(K + 1):
        y += a[k] * np.cos(k * x) + b[k] * np.sin(k * x)
    return y


def generate_narma_fourier_task(T=2000, n_train=1400, narma_order=5, n_a=6, seed=0):
    """NARMA-n task with Fourier-rich external input."""
    rng = np.random.default_rng(seed)
    K = (3**n_a - 1) // 2  # 364 for n_a=6

    # Random Fourier coefficients for g
    a = rng.uniform(-1, 1, size=K + 1)
    b = rng.uniform(-1, 1, size=K + 1)

    def g(u):
        """Fourier-rich driver function: g: [0, 2π] → R, with frequencies up to K."""
        u = np.atleast_1d(u)
        out = np.zeros_like(u, dtype=float)
        for k in range(K + 1):
            out += a[k] * np.cos(k * u) + b[k] * np.sin(k * u)
        return out

    # Normalize g to [0, 0.5] (NARMA expects s_t ∈ [0, 0.5])
    g_vals = g(np.linspace(0, 2 * np.pi, 5000))
    g_min, g_max = g_vals.min(), g_vals.max()

    # Generate input sequence u_t and driver s_t
    u = rng.uniform(0, 2 * np.pi, size=T)
    s = 0.5 * (g(u) - g_min) / (g_max - g_min)

    # Run NARMA dynamics: need narma_order burn-in steps
    y = np.zeros(T)
    n = narma_order
    for t in range(n - 1, T - 1):
        y[t + 1] = (
            0.3 * y[t]
            + 0.05 * y[t] * np.sum(y[t - n + 1 : t + 1])
            + 1.5 * s[t - n + 1] * s[t]
            + 0.1
        )

    # Drop burn-in
    u = u[n:].reshape(-1, 1)
    y = y[n:].reshape(-1, 1)
    assert n_train < len(y)
    return {
        "u_train": u[:n_train],
        "u_test": u[n_train:],
        "y_train": y[:n_train],
        "y_test": y[n_train:],
    }


def _persistence_nrmse(y):
    return np.sqrt(np.mean((y[1:] - y[:-1]) ** 2)) / y[1:].std()


class TestNarma:
    def test_equals_the_recursion_on_the_same_draws_without_the_start_up_rows(self):
        u, y = generate_narma(n_samples=300, random_state=0)
        draws = np.random.default_rng(0).uniform(0.0, 0.2, 310)
        reference = _narma_loop(draws, 10)
        np.testing.assert_array_equal(u[:, 0], draws[10:])
        np.testing.assert_allclose(y, reference[10:], rtol=1e-12, atol=1e-15)

    def test_a_diverging_draw_is_replaced_by_the_next_draw_and_reported(self):
        # The first draw on (0, 0.5) for this seed passes 5 within 1000 steps.
        rng = np.random.default_rng(83)
        first = _narma_loop(rng.uniform(0.0, 0.5, 1010), 10)
        second_draws = rng.uniform(0.0, 0.5, 1010)
        assert not np.abs(first).max() <= 5

        with pytest.warns(RuntimeWarning, match=r"1 NARMA draw\(s\) diverged"):
            u, y = generate_narma(n_samples=1000, input_range=(0.0, 0.5), random_state=83)

        np.testing.assert_array_equal(u[:, 0], second_draws[10:])
        np.testing.assert_allclose(y, _narma_loop(second_draws, 10)[10:], rtol=1e-12)

    def test_a_series_that_does_not_diverge_gives_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            generate_narma(n_samples=1000, random_state=83)

    @pytest.mark.parametrize(
        "input_range, expected_mean",
        [((0.0, 0.2), 1.07), ((0.0, 0.5), 0.88)],
        ids=["default (0, 0.2)", "(0, 0.5)"],
    )
    def test_persistence_error_of_the_returned_series(self, input_range, expected_mean):
        # Measured over seeds 0 to 199 at 1,000 steps: 1.066 ± 0.036 for (0, 0.2) and
        # 0.880 ± 0.064 for (0, 0.5). The mean of 100 seeds has a spread of about 0.006.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            errors = [
                _persistence_nrmse(
                    generate_narma(1000, input_range=input_range, random_state=s)[1]
                )
                for s in range(100)
            ]
        assert np.mean(errors) == pytest.approx(expected_mean, abs=0.02)

    def test_the_default_input_range_is_zero_to_one_fifth(self):
        u, _ = generate_narma(n_samples=2000, random_state=0)
        assert 0 <= u.min() < 0.001 and 0.199 < u.max() <= 0.2

    def test_orders_5_to_20_do_not_diverge_on_the_default_range(self):
        for order in (5, 10, 15, 20):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                generate_narma(n_samples=1000, order=order, random_state=0)

    def test_the_coefficients_of_order_10_diverge_for_order_20_on_zero_to_one_half(self):
        with pytest.raises(ValueError, match="diverged"):
            generate_narma(order=20, input_range=(0.0, 0.5))

    @pytest.mark.parametrize(
        "drive, remedy",
        [({}, "a smaller input_range"), ({"fourier_copies": 3}, r"a lower order \(")],
        ids=["uniform drive", "Fourier drive"],
    )
    def test_100_diverged_draws_in_a_row_raise_with_a_remedy_for_the_drive(
        self, monkeypatch, drive, remedy
    ):
        draws = []

        def diverges(*args):
            draws.append(args)  # and returns None, the mark of a diverged draw

        monkeypatch.setattr("eigenkit.datasets._synthetic._narma_recursion", diverges)
        with pytest.raises(ValueError, match=f"in 100 draws in a row; use {remedy}"):
            generate_narma(n_samples=10, **drive)
        assert len(draws) == 100

    @pytest.mark.parametrize("copies, seed", [(6, 0), (3, 1)])
    def test_a_fourier_driven_series_equals_the_reference_task(self, copies, seed):
        u, y = generate_narma(
            n_samples=595, order=5, fourier_copies=copies, random_state=seed
        )
        task = generate_narma_fourier_task(
            T=600, n_train=400, narma_order=5, n_a=copies, seed=seed
        )
        expected_u = np.r_[task["u_train"], task["u_test"]]
        expected_y = np.r_[task["y_train"], task["y_test"]][:, 0]
        np.testing.assert_allclose(u, expected_u, rtol=0, atol=1e-12)
        np.testing.assert_allclose(y, expected_y, rtol=0, atol=1e-12)

    def test_invalid_arguments_raise(self):
        with pytest.raises(ValueError, match="order must be >= 1"):
            generate_narma(order=0)


class TestMackeyGlass:
    def test_one_step_equals_the_closed_form(self):
        # One Euler step per time unit, so the delay of 17 is 17 steps back.
        X, y = generate_mackey_glass(
            n_samples=1, horizon=1, steps_per_unit=1, transient=0, random_state=1
        )
        history = np.random.default_rng(1).uniform(1.1, 1.3, 18)
        delayed, now = history[0], history[-1]
        expected = now + 0.2 * delayed / (1 + delayed**10) - 0.1 * now
        assert X[0, 0] == pytest.approx(np.tanh(now - 1), rel=1e-14)
        assert y[0] == pytest.approx(np.tanh(expected - 1), rel=1e-14)

    def test_the_target_is_the_series_horizon_steps_later(self):
        X, y = generate_mackey_glass(n_samples=200, horizon=7, random_state=3)
        np.testing.assert_array_equal(y[:-7], X[7:, 0])

    def test_the_statistics_match_an_independent_series(self):
        # A MATLAB simulation of the same equation: mean 0.930, std 0.226 (x).
        _, y = generate_mackey_glass(
            n_samples=20000, horizon=1, transient=1000, random_state=0
        )
        x = np.arctanh(y) + 1
        assert x.mean() == pytest.approx(0.930, abs=0.01)
        assert x.std() == pytest.approx(0.226, abs=0.01)

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"n_samples": 0}, "n_samples, horizon and steps_per_unit"),
            ({"transient": -1}, "transient"),
            ({"tau": 17.05}, "tau"),
        ],
    )
    def test_invalid_arguments_raise(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            generate_mackey_glass(**kwargs)


def _lorenz_reference(x0, n_points):
    def rhs(_, s):
        x, y, z = s
        return [10 * (y - x), x * (28 - z) - y, x * y - 8 * z / 3]

    times = 0.025 * np.arange(n_points)
    return solve_ivp(
        rhs, (0, times[-1]), x0, t_eval=times, method="DOP853", rtol=1e-12, atol=1e-12
    ).y.T


class TestLorenz63:
    def test_follows_an_accurate_integration_from_its_first_state(self):
        X, y = generate_lorenz63(n_samples=40, horizon=3, random_state=0)
        accurate = _lorenz_reference(X[0], 43)
        np.testing.assert_allclose(X, accurate[:40], rtol=0, atol=1e-9)
        np.testing.assert_allclose(y, accurate[3:], rtol=0, atol=1e-9)

    @pytest.mark.parametrize(
        "kwargs, message",
        [({"n_samples": 0}, "n_samples and horizon"), ({"step": 0.0}, "step")],
    )
    def test_invalid_arguments_raise(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            generate_lorenz63(**kwargs)


class TestMemoryTask:
    def test_the_target_is_the_delayed_input_with_zeros_before(self):
        u, y = generate_memory_task(n_samples=50, delay=5, random_state=2)
        np.testing.assert_array_equal(y[5:], u[:45, 0])
        assert not y[:5].any()

    def test_a_delay_outside_the_series_raises(self):
        with pytest.raises(ValueError, match="delay must be in"):
            generate_memory_task(n_samples=10, delay=-1)


class TestFourierSeries:
    @pytest.mark.parametrize("copies, seed", [(6, 0), (3, 5)])
    def test_equals_the_reference_target_on_its_grid(self, copies, seed):
        x, y = generate_fourier_series(copies=copies, random_state=seed)
        grid = np.linspace(0, 2 * np.pi, 5000, endpoint=False)
        np.testing.assert_array_equal(x[:, 0], grid)
        np.testing.assert_allclose(
            y, generate_target(grid, n_a=copies, seed=seed), rtol=0, atol=1e-12
        )

    def test_invalid_arguments_raise(self):
        with pytest.raises(ValueError, match="n_samples and copies"):
            generate_fourier_series(n_samples=0)

    def test_coefficient_seed_0_and_split_seed_42_give_the_reference_split(self):
        from sklearn.model_selection import train_test_split

        data = load_dataset(
            "fourier_series", random_state=0, split_random_state=42, test_size=0.3
        )
        X, y = generate_fourier_series(random_state=0)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        np.testing.assert_array_equal(data["X_train"], X_train)
        np.testing.assert_array_equal(data["y_test"], y_test)
        # a fixed split: the first test inputs are grid points 2 * pi * k / 5000
        k = np.round(data["X_test"][:3, 0] * 5000 / (2 * np.pi)).astype(int)
        assert k.tolist() == [1501, 2586, 2653]
        assert len(data["X_test"]) == 1500

    def test_the_two_seeds_act_independently(self):
        base = load_dataset("fourier_series", random_state=0, split_random_state=42)
        other_split = load_dataset("fourier_series", random_state=0, split_random_state=7)
        other_series = load_dataset(
            "fourier_series", random_state=1, split_random_state=42
        )
        # a new split keeps the series: the same rows, in another order
        assert not np.array_equal(base["X_test"], other_split["X_test"])
        for key in ("X", "y"):
            np.testing.assert_array_equal(
                np.sort(np.r_[base[f"{key}_train"], base[f"{key}_test"]], axis=0),
                np.sort(
                    np.r_[other_split[f"{key}_train"], other_split[f"{key}_test"]], axis=0
                ),
            )
        # a new series keeps the split: the same inputs in the same places
        np.testing.assert_array_equal(base["X_test"], other_series["X_test"])
        assert not np.array_equal(base["y_test"], other_series["y_test"])

    def test_without_a_split_seed_random_state_seeds_both(self):
        both = load_dataset("fourier_series", random_state=3)
        explicit = load_dataset("fourier_series", random_state=3, split_random_state=3)
        np.testing.assert_array_equal(both["y_test"], explicit["y_test"])


@pytest.mark.parametrize(
    "name", ["narma10", "mackey_glass", "lorenz63", "memory_task", "fourier_series"]
)
def test_a_registered_series_has_its_declared_features_and_a_draw_for_each_seed(name):
    first, again, other = (
        load_dataset(name, split=False, random_state=seed) for seed in (1, 1, 2)
    )
    assert first["X"].shape[1] == first["metadata"].n_features
    assert len(first["X"]) == len(first["y"])
    np.testing.assert_array_equal(first["y"], again["y"])
    assert not np.array_equal(first["y"], other["y"])
