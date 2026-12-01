"""Tests for effective rank, memory capacity, IPC and Fourier energy."""

from __future__ import annotations

import numpy as np
import pytest

from eigenkit.reservoir import (
    effective_rank,
    fourier_energy,
    information_processing_capacity,
    memory_capacity,
)
from eigenkit.reservoir.diagnostics import (
    _capacity_threshold,
    _resolvable,
    _shot_covariance,
)


def two_design_rows(K):
    """Rows with mean 1/K and second moment G of Hu et al. (arXiv:2307.16083,
    App. F, Eqs. F3 and F4)."""
    sum_zero = np.linalg.qr(np.vstack([np.ones(K), np.eye(K)[: K - 1]]).T)[0][:, 1:]
    a = np.sqrt((K - 1) / (K * (K + 1)))
    return 1 / K + a * np.vstack([sum_zero.T, -sum_zero.T])


def exact_rank(p, shots):
    """Eq. 7 of Hu et al. on exact outcome probabilities."""
    return _resolvable(p, _shot_covariance(p), shots)


def delay_line(n):
    """Features u(t), ..., u(t - n + 1)."""

    def features(u):
        return np.concatenate([np.roll(u, k, axis=1) for k in range(n)], axis=-1)

    return features


# effective rank


def test_input_blind_features_have_rank_zero():
    p = np.tile(np.random.default_rng(0).dirichlet(np.ones(6)), (100, 1))
    assert effective_rank(p) == 0.0


def test_effective_rank_known_singular_values():
    """The centred columns have singular values sqrt(2) and sqrt(1/2), so the
    participation ratio is 4.5 / 2.5 = 1.8."""
    F = np.diag([1.0, 0.5])
    F = np.vstack([F, -F])
    assert effective_rank(F) == pytest.approx(1.8)


@pytest.mark.parametrize("K, S", [(16, 100), (64, 1000)])
def test_resolvable_rank_two_design(K, S):
    """The value is `K (S + 1) / (S + K) - 1`, which is Eq. 20 of Hu et al.
    (arXiv:2307.16083), the capacity of the uncentred rows, less one for the
    centring."""
    value = exact_rank(two_design_rows(K), S)
    assert value == pytest.approx(K * (S + 1) / (S + K) - 1)


@pytest.mark.parametrize(
    "S, exact, N, tolerance", [(100, 12.93, 2000, 0.08), (10, 5.77, 10000, 0.15)]
)
def test_resolvable_rank_from_counts(S, exact, N, tolerance):
    """Counts of a two-design on 16 outcomes give the exact value, where their
    frequencies, read as probabilities, give 13.2 and 9.7."""
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(16), size=N)
    estimate = effective_rank(rng.multinomial(S, p), shots=S)
    assert estimate == pytest.approx(exact, abs=tolerance)
    blind = rng.multinomial(S, p[0], size=N)
    assert abs(effective_rank(blind, shots=S)) < 0.3


def test_counts_on_a_few_hundred_rows_give_the_exact_value_on_average():
    """A signal of rank 3 on 16 outcomes; without the correction for the inverse of
    the sample covariance, the estimate is about 0.45 too low here."""
    errors = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        p = rng.dirichlet(np.ones(3), size=500) @ rng.dirichlet(np.ones(16), size=3)
        exact = exact_rank(p, 100)
        errors.append(effective_rank(rng.multinomial(100, p), shots=100) - exact)
    assert abs(np.mean(errors)) < 0.2


def test_resolvable_rank_is_the_best_linear_readout_of_measured_frequencies():
    """Eq. 7 is the R^2 of the best linear readout of the input from frequencies of
    S shots. The signal has one direction; the readout also uses the noise of the
    others, which the capacity counts."""
    S, n = 30, 200_000
    base, step = np.array([0.45, 0.05, 0.5]), np.array([0.04, -0.04, 0.0])
    p = np.array([base + step, base - step])  # the inputs u = +1 and u = -1
    rng = np.random.default_rng(0)
    u = rng.choice([1.0, -1.0], size=n)
    counts = rng.multinomial(S, np.where(u[:, None] > 0, p[0], p[1]))
    design = np.column_stack([np.ones(n), counts[:, :2] / S])
    fit = design @ np.linalg.lstsq(design, u, rcond=None)[0]
    r2 = 1 - np.sum((u - fit) ** 2) / np.sum((u - u.mean()) ** 2)
    assert exact_rank(p, S) == pytest.approx(r2, abs=0.01)
    assert effective_rank(counts[:20_000], shots=S) == pytest.approx(r2, abs=0.05)


def test_counts_estimate_is_unbiased_where_the_capacity_is_near_zero():
    """Rows that hardly depend on the input: the estimate scatters around the value
    over the distribution, also below zero, instead of being clipped upwards."""
    K, S, N, eps = 16, 100, 160, 0.05
    rng = np.random.default_rng(1)

    def rows(n):
        return (1 - eps) / K + eps * rng.dirichlet(np.ones(K), size=n)

    population = exact_rank(rows(40_000), S)
    estimates = [effective_rank(rng.multinomial(S, rows(N)), shots=S) for _ in range(200)]
    assert population == pytest.approx(0.22, abs=0.01)
    assert np.mean(estimates) == pytest.approx(population, abs=0.07)
    assert min(estimates) < 0


def test_effective_rank_validation():
    frequencies = np.full((40, 4), 0.25)
    with pytest.raises(ValueError, match="summing to shots"):
        effective_rank(frequencies, shots=10)
    with pytest.raises(ValueError, match="summing to shots"):
        effective_rank(np.tile([[12, -2], [5, 5]], (20, 1)), shots=10)
    with pytest.raises(ValueError, match="summing to shots"):
        effective_rank(np.tile([[2.5, 7.5]], (20, 1)), shots=10)
    with pytest.raises(ValueError, match="shots"):
        effective_rank(frequencies, shots=1)
    with pytest.raises(ValueError, match="10 K rows"):
        effective_rank(np.full((39, 4), 25), shots=100)
    with pytest.raises(ValueError, match="shape"):
        effective_rank(np.ones(4))


# memory capacity and IPC


def test_delay_line_capacities():
    """A delay line of N steps has memory capacity N and no nonlinear capacity."""
    assert memory_capacity(delay_line(3), n_steps=20000) == pytest.approx(3, abs=1e-6)
    ipc = information_processing_capacity(
        delay_line(3), max_degree=3, max_delay=5, n_steps=20000
    )
    assert ipc[0] == pytest.approx(3, abs=1e-6)
    np.testing.assert_allclose(ipc[1:], 0.0, atol=1e-3)


def test_features_that_are_zero_up_to_round_off_have_no_capacity():
    """Features of the size of round-off follow the input exactly, as the round-off of
    a reservoir whose features are zero can, and still count as constant."""
    ipc = information_processing_capacity(lambda u: 1e-17 * np.roll(u, 1, axis=1))
    assert ipc == pytest.approx([0, 0, 0])


def test_inputs_are_uniform_on_any_range():
    """The function draws its own inputs, so a delay line of 5 steps gives 5 on any
    range, and nothing above degree 1."""
    ipc = information_processing_capacity(
        delay_line(5), input_range=(0.0, 3.0), n_steps=5000
    )
    assert ipc == pytest.approx([5, 0, 0], abs=1e-2)


def test_recorded_features_of_iid_uniform_inputs_give_the_same_capacities():
    u = np.random.default_rng(3).uniform(0.0, 3.0, 5100)
    features = delay_line(5)(u[None, :, None])[0, 100:]
    recorded = information_processing_capacity(features, u[100:], input_range=(0, 3))
    assert recorded == pytest.approx([5, 0, 0], abs=1e-2)
    assert memory_capacity(features, u[100:], input_range=(0, 3)) == pytest.approx(
        5, abs=1e-2
    )


@pytest.mark.parametrize(
    "inputs, problem",
    [
        (np.random.default_rng(0).normal(0, 0.3, 5000).clip(-1, 1), "not uniform"),
        (np.repeat(np.random.default_rng(0).uniform(-1, 1, 2500), 2), "in time"),
        (np.random.default_rng(0).uniform(0, 2, 5000), "leave it"),
        (np.where(np.arange(5000) == 7, np.nan, np.linspace(-1, 1, 5000)), "leave it"),
        (np.random.default_rng(0).uniform(-0.9, 0.9, 1000), "not uniform"),
    ],
    ids=[
        "gaussian",
        "each value twice",
        "outside the range",
        "a missing value",
        "a narrower range",
    ],
)
def test_recorded_inputs_that_are_not_iid_uniform_raise(inputs, problem):
    """A Gaussian series into a 5-step delay line would give a degree-3 capacity
    far above 5."""
    features = delay_line(5)(inputs[None, :, None])[0]
    with pytest.raises(ValueError, match=problem):
        information_processing_capacity(features, inputs)


def test_a_series_too_short_for_the_threshold_raises():
    """At rank 6, 2 chi2_isf(1e-4, 6) = 55.7, so 40 rows would zero every capacity.
    The advice counts every feature column, so a rank that grows with the series
    still gets enough steps."""
    with pytest.raises(ValueError, match="at least 76 steps"):
        memory_capacity(delay_line(6), max_delay=20, n_steps=60)
    assert memory_capacity(delay_line(6), max_delay=20, n_steps=76) > 5
    with pytest.raises(ValueError, match="at least 156 steps"):
        memory_capacity(delay_line(30), max_delay=20, n_steps=40)
    assert memory_capacity(delay_line(30), max_delay=20, n_steps=156) > 15


def test_orthonormal_legendre_features_sum_to_at_most_n():
    def features(u):
        p1 = np.sqrt(3) * u
        p2 = np.sqrt(5) * (3 * u**2 - 1) / 2
        prev = np.roll(p1, 1, axis=1)
        return np.concatenate([p1, p2, prev, p1 * prev], axis=-1)

    ipc = information_processing_capacity(
        features, max_degree=3, max_delay=1, n_steps=20000
    )
    assert ipc == pytest.approx([2, 2, 0], abs=1e-2)


def test_capacity_threshold_value():
    """The rule of Dambre et al. (Sci. Rep. 2, 514, 2012, Supplement Sec. 3.2) at 100
    features and T = 10^4 gives 0.032264, the value of Saito (arXiv:2502.15769,
    Sec. 4.2)."""
    assert _capacity_threshold(100, 10**4) == pytest.approx(0.032264, abs=5e-7)


def test_capacity_input_validation():
    with pytest.raises(ValueError, match="input_range"):
        memory_capacity(delay_line(2), input_range=(1.0, 1.0))
    with pytest.raises(ValueError, match="leave inputs out"):
        memory_capacity(delay_line(2), np.zeros(100))
    with pytest.raises(ValueError, match="shape"):
        memory_capacity(np.zeros((100, 2)))
    with pytest.raises(ValueError, match="max_delay"):
        memory_capacity(delay_line(2), max_delay=60, n_steps=50)
    with pytest.raises(ValueError, match="shape"):
        memory_capacity(lambda u: u[:, 1:])
    with pytest.raises(ValueError, match="shape"):
        fourier_energy(np.ones((7, 2, 2)))


# Fourier energy


def test_fourier_energy_parseval():
    rng = np.random.default_rng(0)
    M, D = 13, 5
    x = 2 * np.pi * np.arange(M) / M
    coef = rng.normal(size=(D + 1, 2))
    F = sum(coef[m] * np.cos(m * x)[:, None] for m in range(D + 1))
    F = F + sum(0.4 * coef[m] * np.sin(m * x)[:, None] for m in range(1, D + 1))
    energy = fourier_energy(F)
    assert energy[0] ** 2 + 2 * np.sum(energy[1:] ** 2) == pytest.approx(
        np.mean(F**2, axis=0).sum()
    )


def test_fourier_energy_needs_two_d_plus_one_points():
    # <ZZZ> of three RY(x) rotations on |000> is cos(x)^3 = (3 cos x + cos 3x) / 4
    def energy(M):
        x = 2 * np.pi * np.arange(M) / M
        return fourier_energy(np.cos(x)[:, None] ** 3)

    exact = energy(7)
    assert exact[1] == pytest.approx(3 / 8)
    assert exact[3] == pytest.approx(1 / 8)
    assert energy(6)[3] == pytest.approx(1 / 4)
