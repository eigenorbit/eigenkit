"""The weak-readout reference arrays against the protocol as written down.

The reference arrays are made by a separate reference implementation and are not in
the repository: `weak_readout_reference.py` reads them from the folder that
`EIGENKIT_WEAK_READOUT_REFERENCE_DATA` names, and this module skips without it.
Before eigenkit is tested against them, these tests check
the fixtures themselves against an independent reading of the protocol: the Ising
law and its random draws, the gate lists, the Kraus operators, the weak readout
stepped in the laboratory frame, the row split, a ridge readout by the normal
equations, and the closed forms of the Pauli spreading. The noisy copies of the
shot-noise features are drawn from their seeds by the loader, and
`test_gaussian_shot_noise_is_the_formula_with_the_generator` checks eigenkit's
`shot_noise` against them.
A failure here means the fixtures, or our reading of the protocol, are wrong.
"""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pytest
from scipy.linalg import expm
from weak_readout_reference import (
    CASES,
    DATA_VARIABLE,
    HAVE_REFERENCE_DATA,
    I2,
    INPUTS,
    MANIFEST,
    TO_Z,
    H,
    X,
    Y,
    Z,
    arrays,
    find,
    kron,
    on,
    reference_array,
    rx,
    ry,
    stored,
)


if not HAVE_REFERENCE_DATA:
    pytest.skip(
        f"the weak-readout reference arrays are not in the repository; set "
        f"{DATA_VARIABLE} to their folder",
        allow_module_level=True,
    )

BASIS = TO_Z


def rz(phi):
    return np.diag([np.exp(-0.5j * phi), np.exp(0.5j * phi)])


def back_action_kraus(back_action: str, theta: float, phi: float | None) -> list:
    """The meter A0 = |0><0| + cos(theta/2)|1><1|, A1 = sin(theta/2)|1><1|, and the
    gate V after a click, per the table of back-actions."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    A0, A1 = np.diag([1, c]).astype(complex), np.diag([0, s]).astype(complex)
    if back_action == "dephasing":
        return [A0, A1]
    if back_action == "amplitude_damping":
        return [A0, X @ A1]
    if back_action == "reset_y":
        return [A0, ry(phi) @ A1]
    if back_action == "reset_x":
        return [A0, rx(phi) @ A1]
    if back_action == "reset_mix":  # after a click, X with probability sin^2(phi/2)
        r = np.sin(phi / 2) ** 2
        return [A0, np.sqrt(1 - r) * A1, np.sqrt(r) * X @ A1]
    if back_action == "random_y":  # R_y(phi) with probability s^2/2, ignoring the click
        q = s**2 / 2
        V = ry(phi)
        return [
            np.sqrt(1 - q) * A0,
            np.sqrt(1 - q) * A1,
            np.sqrt(q) * V @ A0,
            np.sqrt(q) * V @ A1,
        ]
    if back_action == "always_y":  # R_y(phi) after every read
        return [ry(phi) @ A0, ry(phi) @ A1]
    raise ValueError(back_action)


def lift(kraus: list, q: int, n: int) -> list[np.ndarray]:
    """The Kraus operators of a single-qubit channel on qubit q of n."""
    return [on(K, q, n) for K in kraus]


def channel(rho: np.ndarray, ops: list[np.ndarray]) -> np.ndarray:
    return sum(K @ rho @ K.conj().T for K in ops)


def amplitude_state(s: float) -> np.ndarray:
    psi = np.array([np.sqrt(1 - s), np.sqrt(s)], dtype=complex)
    return np.outer(psi, psi.conj())


def trace_out_first(rho: np.ndarray, n: int) -> np.ndarray:
    d = 2 ** (n - 1)
    return np.einsum("aiaj->ij", rho.reshape(2, d, 2, d))


def click_features(p: np.ndarray, qubits: list[int], n: int, s2: float) -> np.ndarray:
    """s2 P(x_i = 1) for the read qubits, then s2^2 P(x_i = x_j = 1) for their pairs."""
    bits = (np.arange(2**n)[:, None] >> (n - 1 - np.arange(n))) & 1
    singles = [s2 * p @ bits[:, i] for i in qubits]
    pairs = [
        s2**2 * p @ (bits[:, i] * bits[:, j])
        for i, j in itertools.combinations(qubits, 2)
    ]
    return np.array(singles + pairs)


def weak_readout_lab_frame(U, u, theta, kraus, settings, monitored):
    """The protocol of the integration plan, step by step in the laboratory frame:
    inject, evolve, rotate the qubits into the basis, read, back-act on every read
    qubit, rotate back. One run per basis, the bases concatenated."""
    n = int(np.log2(len(U)))
    read = list(range(n)) if monitored is None else sorted(monitored)
    s2 = np.sin(theta / 2) ** 2
    zero = np.diag([1.0, 0.0]).astype(complex)
    ops = [lift(kraus, q, n) for q in read]
    out = []
    for b in settings:
        R = kron(*[BASIS[b]] * n)
        rho = kron(amplitude_state(u[0]), *[zero] * (n - 1))
        F = []
        for t, s in enumerate(u):
            if t > 0:
                rho = np.kron(amplitude_state(s), trace_out_first(rho, n))
            rho = U @ rho @ U.conj().T
            rho = R @ rho @ R.conj().T
            F.append(click_features(np.real(np.diag(rho)), read, n, s2))
            for op in ops:
                rho = channel(rho, op)
            rho = R.conj().T @ rho @ R
        out.append(np.array(F))
    return np.concatenate(out, axis=1)


def ising_hamiltonian(n: int, J: np.ndarray, edges: np.ndarray, h: float) -> np.ndarray:
    Hm = sum(Jij * on(Z, i, n) @ on(Z, j, n) for (i, j), Jij in zip(edges, J))
    return Hm + h * sum(on(X, q, n) for q in range(n))


def gate_matrix(gate: list, n: int) -> np.ndarray:
    name, qubits, *angle = gate
    if name == "cx":
        c, t = qubits
        P0, P1 = np.diag([1, 0]), np.diag([0, 1])
        return on(P0, c, n) + on(P1, c, n) @ on(X, t, n)
    single = {
        "h": lambda: H,
        "t": lambda: np.diag([1, np.exp(1j * np.pi / 4)]),
        "rz": lambda: rz(angle[0]),
        "rx": lambda: rx(angle[0]),
    }[name]()
    return on(single, qubits[0], n)


def circuit_unitary(gates: list, n: int) -> np.ndarray:
    U = np.eye(2**n, dtype=complex)
    for g in gates:
        U = gate_matrix(g, n) @ U
    return U


def reservoir_unitary(case: dict) -> np.ndarray:
    fam = case["family"]
    if fam == "g3":
        src = find("g3", n=case["n"], depth=case["depth"], seed=case["seed"])
    elif fam == "trotter":
        src = find(
            "trotter",
            n=case["n"],
            tau=case["tau"],
            steps=case["steps"],
            seed=case["seed"],
        )
    else:
        src = find(
            "ising_unitary",
            n=case["n"],
            tau=case["tau"],
            seed=case["seed"],
            couplings="chain" if fam == "ising_chain" else "all",
        )
    return arrays(src)["U"]


# --------------------------------------------------------------------------- #
# The manifest
# --------------------------------------------------------------------------- #
def test_manifest_lists_the_case_groups():
    assert set(MANIFEST["cases"]) >= {"ising_params", "weak", "shot_noise", "rows"}


def test_the_stored_inputs_are_the_first_stm_inputs():
    """`INPUTS`, which the tests use without the reference arrays, are the inputs the
    reference was driven with: the first 50 of `np.random.default_rng(0).random`."""
    np.testing.assert_array_equal(arrays(CASES["inputs"][0])["u"], INPUTS)


# --------------------------------------------------------------------------- #
# Reservoir instances
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", CASES["ising_params"], ids=lambda c: c["key"])
def test_ising_draws_follow_the_hierarchical_law(case):
    """Js ~ N(0.75, 0.1), then J_ij ~ U[-Js/2, Js/2] edge by edge, h = 0.1 Js,
    all from one np.random.default_rng(seed), to 1e-13: numpy's uniform draws can
    differ in the last digits from one platform to another."""
    n = case["n"]
    rng = np.random.default_rng(case["seed"])
    Js = rng.normal(0.75, 0.1)
    edges = (
        list(itertools.combinations(range(n), 2))
        if case["couplings"] == "all"
        else [(i, i + 1) for i in range(n - 1)]
    )
    J = [rng.uniform(-Js / 2, Js / 2) for _ in edges]
    a = arrays(case)
    np.testing.assert_allclose(a["Js"], Js, rtol=0, atol=1e-13)
    np.testing.assert_allclose(a["h"], 0.1 * Js, rtol=0, atol=1e-13)
    assert a["edges"].tolist() == [list(e) for e in edges]
    np.testing.assert_allclose(a["J"], J, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    "case", [c for c in CASES["ising_unitary"] if stored(c)], ids=lambda c: c["key"]
)
def test_ising_unitary_is_the_exact_evolution(case):
    """The unitaries the file stores; the loader computes the others the same way."""
    p = arrays(
        find("ising_params", n=case["n"], seed=case["seed"], couplings=case["couplings"])
    )
    Hm = ising_hamiltonian(case["n"], p["J"], p["edges"], float(p["h"]))
    U = arrays(case)["U"]
    np.testing.assert_allclose(U, expm(-1j * case["tau"] * Hm), atol=1e-11)


@pytest.mark.parametrize("case", CASES["g3"] + CASES["trotter"], ids=lambda c: c["key"])
def test_gate_reservoirs_match_their_gate_lists(case):
    U = arrays(case)["U"]
    np.testing.assert_allclose(U, circuit_unitary(case["gates"], case["n"]), atol=1e-12)


def test_g3_gates_come_from_cnot_h_t():
    for case in CASES["g3"]:
        assert len(case["gates"]) == case["depth"]
        assert {g[0] for g in case["gates"]} <= {"cx", "h", "t"}


@pytest.mark.parametrize("case", CASES["trotter"], ids=lambda c: c["key"])
def test_trotter_is_first_order_in_the_ising_instance(case):
    """[prod CNOT RZ(2 J dt) CNOT . prod RX(2 h dt)]^steps for the same seed, on
    every pair or on the chain."""
    n, steps = case["n"], case["steps"]
    p = arrays(find("ising_params", n=n, seed=case["seed"], couplings=case["couplings"]))
    dt = case["tau"] / steps
    step = []
    for (i, j), Jij in zip(p["edges"].tolist(), p["J"]):
        step += [["cx", [i, j]], ["rz", [j], 2 * Jij * dt], ["cx", [i, j]]]
    step += [["rx", [q], 2 * float(p["h"]) * dt] for q in range(n)]
    assert case["gates"] == step * steps


# --------------------------------------------------------------------------- #
# Kraus operators
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", CASES["kraus"], ids=lambda c: c["key"])
def test_back_action_kraus(case):
    K = arrays(case)["kraus"]
    expected = back_action_kraus(case["back_action"], case["theta"], case["phi"])
    np.testing.assert_allclose(K, np.array(expected), atol=1e-15)
    np.testing.assert_allclose(sum(k.conj().T @ k for k in K), I2, atol=1e-14)


@pytest.mark.parametrize("case", CASES["noise_kraus"], ids=lambda c: c["key"])
def test_noise_kraus(case):
    a, p = arrays(case), case["rate"]
    channels = {
        "amplitude_damping": [
            np.diag([1, np.sqrt(1 - p)]),
            np.sqrt(p) * np.array([[0, 1], [0, 0]]),
        ],
        "dephasing": [np.sqrt(1 - p) * I2, np.sqrt(p) * Z],
        "depolarizing": [np.sqrt(1 - p) * I2] + [np.sqrt(p / 3) * P for P in (X, Y, Z)],
    }
    np.testing.assert_allclose(a["kraus"], np.array(channels[case["noise"]]), atol=1e-15)
    # The decay-fraction convention: dephasing p = lam/2, depolarizing p = 3 lam/4.
    rate = {"amplitude_damping": p, "dephasing": p / 2, "depolarizing": 3 * p / 4}
    lam = rate[case["noise"]]
    fraction = {
        "amplitude_damping": [
            np.diag([1, np.sqrt(1 - lam)]),
            np.sqrt(lam) * np.array([[0, 1], [0, 0]]),
        ],
        "dephasing": [np.sqrt(1 - lam) * I2, np.sqrt(lam) * Z],
        "depolarizing": [np.sqrt(1 - lam) * I2]
        + [np.sqrt(lam / 3) * P for P in (X, Y, Z)],
    }
    np.testing.assert_allclose(
        a["kraus_fraction"], np.array(fraction[case["noise"]]), atol=1e-15
    )


# --------------------------------------------------------------------------- #
# Weak-readout features
# --------------------------------------------------------------------------- #
# Every case at theta = pi/2 runs by default; the other meter strengths are slow.
WEAK = [
    c if np.isclose(c["theta"], np.pi / 2) else pytest.param(c, marks=pytest.mark.slow)
    for c in CASES["weak"]
]


@pytest.mark.parametrize("case", WEAK, ids=lambda c: c["key"])
def test_weak_features_follow_the_lab_frame_protocol(case):
    """The reference steps each setting in its rotated frame; this test steps it in
    the laboratory frame, as a circuit on hardware does. Both must agree."""
    kraus = back_action_kraus(case["back_action"], case["theta"], case["phi"])
    expected = weak_readout_lab_frame(
        reservoir_unitary(case),
        INPUTS,
        case["theta"],
        kraus,
        case["settings"],
        case["monitored"],
    )
    F = arrays(case)["features"]
    k = case["n"] if case["monitored"] is None else len(case["monitored"])
    assert F.shape == (len(INPUTS), len(case["settings"]) * (k + k * (k - 1) // 2))
    np.testing.assert_allclose(F, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("case", CASES["plain"], ids=lambda c: c["key"])
def test_plain_features_read_the_exact_state(case):
    """No back-action: inject, evolve, noise on every qubit, read every basis."""
    n, p = case["n"], case["rate"]
    U = reservoir_unitary(case)
    noise = {
        "amplitude_damping": [
            np.diag([1, np.sqrt(1 - p)]),
            np.sqrt(p) * np.array([[0, 1], [0, 0]]),
        ],
        "dephasing": [np.sqrt(1 - p) * I2, np.sqrt(p) * Z],
        "depolarizing": [np.sqrt(1 - p) * I2] + [np.sqrt(p / 3) * P for P in (X, Y, Z)],
    }[case["noise"]]
    zero = np.diag([1.0, 0.0]).astype(complex)
    ops = [lift(noise, q, n) for q in range(n)]
    rho = kron(amplitude_state(INPUTS[0]), *[zero] * (n - 1))
    expected = []
    for t, s in enumerate(INPUTS):
        if t > 0:
            rho = np.kron(amplitude_state(s), trace_out_first(rho, n))
        rho = U @ rho @ U.conj().T
        if p > 0:
            for op in ops:
                rho = channel(rho, op)
        row = []
        for b in "ZXY":
            R = kron(*[BASIS[b]] * n)
            pb = np.real(np.diag(R @ rho @ R.conj().T))
            row.append(click_features(pb, list(range(n)), n, 1.0))
        expected.append(np.concatenate(row))
    np.testing.assert_allclose(arrays(case)["features"], expected, rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- #
# Rows, ridge readout
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("case", CASES["rows"], ids=lambda c: c["key"])
def test_rows_split(case):
    """Rows 100..T-7; test the last 25%; the first 75% in 20 blocks, every fifth
    block (index 2 mod 5) validation; gap purges rows whose targets reach ahead."""
    T, gap = case["T"], case["gap"]
    idx = np.arange(100, T - 6)
    a = int(0.60 * len(idx))
    b = a + int(0.15 * len(idx))
    blocks = np.array_split(idx[:b], 20)
    va = np.concatenate([blk for i, blk in enumerate(blocks) if i % 5 == 2])
    tr = np.concatenate([blk for i, blk in enumerate(blocks) if i % 5 != 2])
    te = idx[b:]
    if gap:
        starts = [blk[0] for i, blk in enumerate(blocks) if i % 5 == 2] + [te[0]]
        tr = np.array([r for r in tr if not any(r < s0 <= r + gap for s0 in starts)])
        va = va[va + gap < te[0]]
    got = arrays(case)
    np.testing.assert_array_equal(got["train"], tr)
    np.testing.assert_array_equal(got["val"], va)
    np.testing.assert_array_equal(got["test"], te)


def _ridge(Xtr, Ytr, Xev, alpha, cut=1e-7):
    """Ridge by the normal equations, on the features whose standard deviation on the
    training rows is at least `cut`, standardised on those rows; the others are
    dropped, since their spread is round-off. `cut=1e-12` keeps them, as the readout
    did before the rule."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    keep = sd >= cut
    A, B = (Xtr[:, keep] - mu[keep]) / sd[keep], (Xev[:, keep] - mu[keep]) / sd[keep]
    ym = Ytr.mean(0)
    W = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (Ytr - ym))
    return B @ W + ym


def test_one_readout_case_has_features_the_readout_drops():
    """The shallow random circuit has features whose train-row spread lies between
    1e-12 and 1e-7, so its R^2 under the readout rule differs from the R^2 with them
    kept; the other cases have none, and the two readouts agree on them."""
    case = find("readout", features="readout_features/000/features")
    F = reference_array(case["features"])
    rows = arrays(find("rows", gap=0))
    tr, va = rows["train"], rows["val"]
    sd = F[tr].std(0)
    assert ((sd >= 1e-12) & (sd < 1e-7)).sum() >= 5
    Yt = arrays(find("task", task="stm"))["targets"]
    dropped = _ridge(F[tr], Yt[tr], F[va], 1e-8)
    kept = _ridge(F[tr], Yt[tr], F[va], 1e-8, cut=1e-12)
    assert np.abs(dropped - kept).max() > 1e-3


@pytest.mark.parametrize("case", CASES["readout"], ids=lambda c: c["key"])
def test_readout_is_per_target_ridge_tuned_on_validation(case):
    a = arrays(case)
    group, key, name = case["features"].split("/")
    F = reference_array(f"{group}/{key}/{name}")
    Yt = arrays(find("task", task="stm"))["targets"]
    rows = arrays(find("rows", gap=0))
    tr, va, te = rows["train"], rows["val"], rows["test"]
    # 1e-8 ... 1e2 from their decimal forms: the nearest doubles on any processor,
    # which numpy.logspace does not promise where numpy.power is vectorised.
    alphas = np.array([float(f"1e{k}") for k in range(-8, 3)])
    np.testing.assert_array_equal(a["alphas"], alphas)
    mse = np.array(
        [((_ridge(F[tr], Yt[tr], F[va], al) - Yt[va]) ** 2).mean(0) for al in alphas]
    )
    np.testing.assert_allclose(a["val_mse"], mse, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(a["val_r2"], 1 - mse.min(0) / Yt[va].var(0), atol=1e-8)
    best = np.argmin(a["val_mse"], axis=0)
    trva = np.concatenate([tr, va])
    r2 = [
        1
        - np.mean((_ridge(F[trva], Yt[trva], F[te], alphas[k])[:, j] - Yt[te, j]) ** 2)
        / np.var(Yt[te, j])
        for j, k in enumerate(best)
    ]
    np.testing.assert_allclose(a["test_r2"], r2, atol=1e-8)


def test_stm_targets_are_delayed_inputs():
    a = arrays(find("task", task="stm"))
    u, Yt = a["inputs"], a["targets"]
    assert Yt.shape == (1000, 12)
    for k in range(1, 13):
        assert np.isnan(Yt[:k, k - 1]).all()
        np.testing.assert_array_equal(Yt[k:, k - 1], u[:-k])
    np.testing.assert_array_equal(u, np.random.default_rng(0).uniform(0, 1, 1000))


@pytest.mark.parametrize("task", ["narma", "santafe", "respiration"])
def test_series_are_min_max_scaled(task):
    a = arrays(find("task", task=task))
    assert a["inputs"].min() == 0.0
    assert a["inputs"].max() == 1.0


# --------------------------------------------------------------------------- #
# Channel descriptors
# --------------------------------------------------------------------------- #
PAULIS = [I2, X, Y, Z]


def ptm(kraus: list, n: int) -> np.ndarray:
    """R_ij = 2^-n Tr[P_i E(P_j)], E the single-qubit channel on every qubit;
    Pauli strings in base-4 order (I, X, Y, Z), qubit 0 first."""
    one = np.array(
        [
            [
                np.trace(Pi @ sum(K @ Pj @ K.conj().T for K in kraus)).real / 2
                for Pj in PAULIS
            ]
            for Pi in PAULIS
        ]
    )
    return reduce(np.kron, [one] * n)


@pytest.mark.parametrize(
    "case",
    [c for c in CASES["descriptor"] if "ptm" in c["arrays"]],
    ids=lambda c: c["key"],
)
def test_descriptor_ptm(case):
    kraus = back_action_kraus(case["back_action"], case["theta"], case["phi"])
    np.testing.assert_allclose(arrays(case)["ptm"], ptm(kraus, case["n"]), atol=1e-12)


@pytest.mark.parametrize("case", CASES["descriptor"], ids=lambda c: c["key"])
def test_descriptor_limits(case):
    a = arrays(case)
    assert a["transport"] == pytest.approx(0, abs=1e-14)  # products of 1-qubit maps
    if case["back_action"] == "dephasing":
        assert a["G_P"] == pytest.approx(0, abs=1e-14)
    if case["back_action"] in ("dephasing", "always_y"):  # unital
        assert a["non_unitality"] == pytest.approx(0, abs=1e-14)
    else:
        assert a["non_unitality"] > 0


def _neff(w):
    w2 = np.asarray(w, float) ** 2
    return w2.sum() ** 2 / (w2**2).sum()


@pytest.mark.parametrize("case", CASES["spreading_closed_form"], ids=lambda c: c["key"])
def test_spreading_closed_forms(case):
    p, phi = case["p"], case["phi"]
    a = arrays(case)
    assert a["gp_amplitude_damping"] == pytest.approx(p**2 / (2 * (1 + p**4)), abs=1e-15)
    cols = [
        [1, p / 2 * (1 - np.cos(phi)), p / 2 * np.sin(phi)],
        [1 - p * np.sin(phi / 2) ** 2, p / 2 * np.sin(phi)],
    ]
    assert a["gp_tilted"] == pytest.approx(sum(_neff(c) - 1 for c in cols) / 4, abs=1e-15)


# --------------------------------------------------------------------------- #
# Trajectories and purity: ranges only
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", CASES["trajectories"], ids=lambda c: c["key"])
def test_trajectory_rates_are_shot_fractions(case):
    F = arrays(case)["features"]
    counts = F * case["shots"]
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-9)
    assert F.min() >= 0
    assert F.max() <= 1


@pytest.mark.parametrize("case", CASES["purity"], ids=lambda c: c["key"])
def test_purity_of_memory_qubits_is_in_range(case):
    P = arrays(case)["purity"]
    assert P.shape == (3, len(INPUTS))
    assert P.min() >= 0.5 - 1e-12
    assert P.max() <= 1 + 1e-12
