"""Tests for the reservoir diagnostics: majorization, order-statistics score, KL
expressibility, level-spacing ratio and Krylov complexity.

The literals in `TestOrderStatisticsValues` and `TestSpectraAndKLValues` were
computed with an independent implementation of the same equations, on the same
inputs.
"""

from __future__ import annotations

import functools
import itertools

import numpy as np
import pytest
from scipy.linalg import expm, logm
from scipy.stats import unitary_group

from eigenkit.core.blocks import assemble
from eigenkit.core.circuit import Circuit
from eigenkit.reservoir import (
    RandomGates,
    RandomPhases,
    kl_expressibility,
    krylov_complexity,
    level_spacing_ratio,
    majorization,
    order_statistics_score,
)
from eigenkit.reservoir.diagnostics import _lambda_haar


D = 64


def haar_states(rng, m, d=D):
    v = rng.normal(size=(m, d)) + 1j * rng.normal(size=(m, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def raw_score(p, K, f=1.0):
    """Mean score Lambda, before the Haar value is subtracted."""
    return order_statistics_score(p, K, f) + _lambda_haar(p.shape[-1], K, f)


def top_eight():
    p = np.r_[[0.12, 0.09, 0.07, 0.06, 0.05, 0.04, 0.035, 0.03], np.full(56, 0.48 / 56)]
    return np.random.default_rng(1).permutation(p)[None]


@pytest.fixture(scope="module")
def haar_unitaries():
    return [unitary_group.rvs(D, random_state=i) for i in range(40)]


class TestOrderStatisticsValues:
    def test_noisy_gap_equals_noiseless_gap(self):
        p = top_eight()
        for K in (4, 8):
            gap = order_statistics_score(p, K)
            assert order_statistics_score(0.8 * p + 0.2 / D, K, 0.8) == pytest.approx(
                gap, abs=1e-12
            )
        assert order_statistics_score(p, 4) == pytest.approx(
            -3.3372184545893964, abs=1e-12
        )
        assert order_statistics_score(p, 8) == pytest.approx(
            -3.1839642035520876, abs=1e-12
        )

    def test_noise_floor_filter(self):
        y = np.r_[[0.1578125, 0.1078125, 0.0578125, 0.0103125], np.full(60, 0.0078125)]
        assert raw_score(y[None], 4, 0.5) == pytest.approx(-31.43295190234892, abs=1e-12)
        assert raw_score(y[None], 8, 0.5) == pytest.approx(-31.43295190234892, abs=1e-12)

    @pytest.mark.parametrize(
        "d, k4, k8",
        [
            (16, -6.587338849442055, -6.373032504946967),
            (64, -47.07685728188751, -55.10203328669692),
            (256, -225.04583044482598, -283.38221897041524),
            (1024, -953.3920351997117, -1229.6974316186256),
        ],
    )
    def test_flat_distribution_gap(self, d, k4, k8):
        flat = np.full((1, d), 1 / d)
        assert order_statistics_score(flat, 4) == pytest.approx(k4, rel=1e-12)
        assert order_statistics_score(flat, 8) == pytest.approx(k8, rel=1e-12)

    def test_basis_state(self):
        e = np.zeros((1, D))
        e[0, 0] = 1.0
        assert raw_score(e, 4) == pytest.approx(-53.713982531595235, abs=1e-12)
        assert order_statistics_score(0.5 * e + 0.5 / D, 4, 0.5) == -np.inf

    def test_zeros_shrink_the_sum(self):
        p = np.zeros((1, D))
        p[0, :8] = 1 / 8
        assert raw_score(p, 4) == pytest.approx(-6.548564427631751, abs=1e-12)
        assert raw_score(p, 8) == pytest.approx(-21.926849699384945, abs=1e-12)
        assert raw_score(p, 16) == pytest.approx(raw_score(p, 8), abs=1e-12)

    def test_tiny_probability_ends_the_sum(self):
        p = np.zeros((1, D))
        p[0, :5] = [0.4, 0.3, 0.2, 0.1, 4e-30]
        for K in (4, 5, 8):
            assert raw_score(p, K) == pytest.approx(-37.52339945321028, abs=1e-12)


class TestSpectraAndKLValues:
    """One fixed input each, with literals from an independent implementation; its
    Krylov evolution integrates an ODE, so that value is compared at 1e-3."""

    @staticmethod
    def unitary():
        rng = np.random.default_rng(7)
        z = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
        q, r = np.linalg.qr(z)
        return q * (np.diag(r) / np.abs(np.diag(r)))

    def test_level_spacing_ratio(self):
        assert level_spacing_ratio(self.unitary()) == pytest.approx(
            0.48341376072262754, abs=1e-12
        )

    def test_krylov_complexity(self):
        assert krylov_complexity(self.unitary()) == pytest.approx(
            6.83470391168829, abs=1e-3
        )

    def test_kl_expressibility(self):
        assert kl_expressibility(haar_states(np.random.default_rng(8), 40, 16)) == (
            pytest.approx(0.019548176263268203, abs=1e-12)
        )


class TestOrderStatistics:
    def test_bases_are_averaged(self):
        p = np.stack([0.8 * top_eight() + 0.2 / D, np.full((1, D), 1 / D)])
        assert order_statistics_score(p, 4, 0.8) == pytest.approx(
            (-3.3372184545893964 - 47.07685728188751) / 2, rel=1e-12
        )

    def test_haar_states_at_six_qubits(self):
        p = np.abs(haar_states(np.random.default_rng(0), 1000)) ** 2
        assert order_statistics_score(p, 4) == pytest.approx(0.40, abs=0.1)

    def test_invalid_arguments(self):
        p = np.full((2, D), 1 / D)
        with pytest.raises(ValueError, match="fidelity"):
            order_statistics_score(p, 4, 0.0)
        with pytest.raises(ValueError, match="K"):
            order_statistics_score(p, D + 1)
        with pytest.raises(ValueError, match="shape"):
            order_statistics_score(p[0])


class TestKLExpressibility:
    def test_haar_states_at_six_qubits(self):
        kl = kl_expressibility(haar_states(np.random.default_rng(0), 1500))
        assert kl == pytest.approx(7.7e-6, abs=6e-6)

    def test_the_haar_density_stays_finite_at_seventeen_qubits(self):
        # The Haar density at the bin centres underflows here; all of it is in the
        # first bin, with the fidelities.
        kl = kl_expressibility(haar_states(np.random.default_rng(0), 20, 2**17))
        assert kl == pytest.approx(0.0, abs=1e-12)

    def test_identical_states_are_far_from_haar(self):
        # Their fidelity rounds to just above 1 and must still be counted.
        psi = unitary_group.rvs(D, random_state=1)[:, 0]
        assert kl_expressibility(np.tile(psi, (20, 1))) > 20
        assert kl_expressibility(np.tile(psi * (1 + 1e-14), (20, 1))) > 20

    def test_needs_two_states(self):
        with pytest.raises(ValueError, match="M >= 2"):
            kl_expressibility(np.ones((1, 4)) / 2)


class TestLevelSpacingRatio:
    @pytest.mark.parametrize(
        "phases, expected",
        [
            ([0.0, 0.1, 0.3, 0.6], (0.5 + 2 / 3) / 2),
            ([0.0, 0.0, 0.1, 0.3], 0.5),
            ([0.0, 0.1], np.nan),
        ],
    )
    def test_small_spectra(self, phases, expected):
        r = level_spacing_ratio(np.diag(np.exp(1j * np.array(phases))))
        assert r == pytest.approx(expected, nan_ok=True)

    def test_independent_phases_are_poisson(self):
        rng = np.random.default_rng(0)
        r = np.mean(
            [
                level_spacing_ratio(np.diag(np.exp(2j * np.pi * rng.random(200))))
                for _ in range(20)
            ]
        )
        assert r == pytest.approx(2 * np.log(2) - 1, abs=0.015)

    def test_haar_unitaries_are_gue_like(self, haar_unitaries):
        r = np.mean([level_spacing_ratio(u) for u in haar_unitaries])
        assert r == pytest.approx(0.60, abs=0.015)


class TestKrylovComplexity:
    def test_eigenvector_start_gives_zero(self):
        u = np.diag(np.exp(1j * np.random.default_rng(0).uniform(-3, 3, size=16)))
        assert krylov_complexity(u) == 0.0

    def test_matches_the_matrix_exponential(self):
        d, t_max = 8, 20.0
        u = unitary_group.rvs(d, random_state=3)
        h = -1j * logm(u)
        h = (h + h.conj().T) / 2
        e0 = np.eye(d)[0]
        krylov = np.column_stack([np.linalg.matrix_power(h, k) @ e0 for k in range(d)])
        q = np.linalg.qr(krylov)[0]
        times = np.linspace(0, t_max, 500)[-300:]
        ck = [
            np.arange(d) @ np.abs(q.conj().T @ expm(-1j * h * t) @ e0) ** 2 for t in times
        ]
        assert krylov_complexity(u, t_max) == pytest.approx(np.mean(ck), rel=1e-7)

    @pytest.mark.parametrize(("d", "t_max"), [(16, 200.0), (128, 400.0)])
    def test_default_window_grows_with_the_dimension(self, d, t_max):
        u = unitary_group.rvs(d, random_state=1)
        assert krylov_complexity(u) == krylov_complexity(u, t_max)

    def test_haar_unitaries_at_six_qubits(self, haar_unitaries):
        c = np.mean([krylov_complexity(u) for u in haar_unitaries])
        assert c == pytest.approx(24.68, abs=0.8)

    def test_a_repeated_eigenvalue_minus_one_is_stable(self):
        # Clifford circuits often have a repeated eigenvalue -1; rounding must not
        # move its phase between -pi and +pi.
        block = RandomGates.preset("G2", n_qubits=4, n_gates=40).sample(random_state=4)
        u = np.asarray(
            Circuit(assemble([block]), None, "numpy").statevector(
                np.zeros(0), np.zeros((16, 0)), initial_state=np.eye(16)
            )
        ).T
        assert np.sum(np.isclose(np.linalg.eigvals(u), -1)) >= 2
        rng = np.random.default_rng(0)
        for _ in range(3):
            h = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
            v = u @ expm(1e-13j * (h + h.conj().T))
            assert krylov_complexity(v) == pytest.approx(krylov_complexity(u), abs=1e-6)
            assert level_spacing_ratio(v) == pytest.approx(
                level_spacing_ratio(u), abs=1e-9
            )


class TestMajorization:
    def test_matches_numpy(self):
        p = np.random.default_rng(0).dirichlet(np.ones(4), size=3)
        std = np.cumsum(np.sort(p, axis=1)[:, ::-1], axis=1).std(axis=0)
        # Haar: F(k) = sum_j w_kj q_j, w_kj = min(j, k) / j, q ~ Dirichlet(1, ..., 1).
        j = np.arange(1, 5)
        w = np.minimum(j[None, :], j[:, None]) / j[None, :]
        haar = np.sqrt((4 * (w**2).sum(axis=1) - w.sum(axis=1) ** 2) / (16 * 5))
        result = majorization(p)
        assert np.allclose(result.std, std, atol=1e-15)
        assert np.allclose(result.haar_std, haar, atol=1e-15)
        assert result.gap == pytest.approx(np.max(np.abs(std - haar)), abs=1e-15)

    @pytest.mark.parametrize("d, m", [(8, 200_000), (64, 50_000)])
    def test_exact_haar_curve_matches_many_haar_states(self, d, m):
        p = np.random.default_rng(0).dirichlet(np.ones(d), size=m)
        result = majorization(p, n_bootstrap=2)
        assert result.gap < 5e-4

    def test_bootstrap_error_is_the_spread_over_ensembles(self):
        rng = np.random.default_rng(1)
        ensembles = [rng.dirichlet(np.ones(16), size=200) for _ in range(200)]
        results = [majorization(p, n_bootstrap=100) for p in ensembles]
        spread = np.std([r.std for r in results], axis=0)
        error = np.mean([r.std_error for r in results], axis=0)
        np.testing.assert_allclose(error[:-1], spread[:-1], rtol=0.15)

    def test_a_structured_ensemble_has_a_large_gap(self):
        p = np.full((50, D), 1 / D)
        p[:25, 0] = 1.0
        p[:25, 1:] = 0.0
        assert majorization(p).gap > 0.3
        assert majorization(np.full((500, D), 1 / D)).gap > 0.02

    @pytest.mark.parametrize(
        "name, r, low, high",
        [("D2", 2, 0.008, 0.025), ("D3", 3, 0.0, 0.006), ("Dn", 6, 0.0, 0.006)],
    )
    def test_diagonal_families_at_six_qubits(self, name, r, low, high):
        n, m = 6, 500
        rng = np.random.default_rng(5)
        bits = (np.arange(D)[:, None] >> (n - 1 - np.arange(n))) & 1
        h1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        hn = h1
        for _ in range(n - 1):
            hn = np.kron(hn, h1)
        phase = np.zeros((m, D))
        for sub in itertools.combinations(range(n), r):
            idx = bits[:, sub] @ (1 << np.arange(r)[::-1])
            phase += rng.uniform(0, 2 * np.pi, size=(m, 2**r))[:, idx]
        p = np.abs((np.exp(1j * phase) * hn[:, 0]) @ hn.T) ** 2
        assert low <= majorization(p).gap <= high

    @pytest.mark.slow
    def test_vallejos_grouping_of_the_families_at_six_qubits(self):
        # Vallejos et al., arXiv:2102.09999, Fig. 3 and Table I: G1 and G2 apart, D2
        # close to Haar but distinct, G3, MG, D3 and Dn on the Haar curve. G1, G2, G3
        # and MG start from random product states, the D families from |0...0>.
        n, m = 6, 500
        rng = np.random.default_rng(11)

        def probabilities(family, product_start):
            rows = []
            for i in range(m):
                circuit = Circuit(
                    assemble([family.sample(random_state=i)]), None, "numpy"
                )
                start = None
                if product_start:
                    factors = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
                    factors /= np.linalg.norm(factors, axis=1, keepdims=True)
                    start = functools.reduce(np.kron, factors)
                psi = circuit.statevector(np.zeros(0), np.zeros(0), initial_state=start)
                rows.append(np.abs(psi) ** 2)
            return np.array(rows)

        gaps = {
            name: majorization(
                probabilities(RandomGates.preset(name, n_qubits=n, n_gates=300), True)
            ).gap
            for name in ("G1", "G2", "G3", "MG")
        }
        for name, k in (("D2", 2), ("D3", 3), ("Dn", n)):
            gaps[name] = majorization(probabilities(RandomPhases(k, n), False)).gap
        assert max(gaps[f] for f in ("G3", "MG", "D3", "Dn")) <= 0.006
        assert 0.008 <= gaps["D2"] <= 0.025
        assert min(gaps["G1"], gaps["G2"]) >= 0.04

    def test_needs_a_matrix(self):
        with pytest.raises(ValueError, match="shape"):
            majorization(np.ones(4) / 4)
        with pytest.raises(ValueError, match="shape"):
            majorization(np.ones((1, 4)) / 4)
        with pytest.raises(ValueError, match="n_bootstrap"):
            majorization(np.ones((3, 4)) / 4, n_bootstrap=1)
