"""`WeakReadout` and `shot_noise`: the weak readout of a reservoir and its back-action.

The references are the reference arrays (see `weak_readout_reference.py`; checked on
their own in `test_weak_readout_fixtures.py`, and skipped without them), the
one-qubit closed forms of the meter, and dense calculations written in this file.
"""

from __future__ import annotations

import functools
import itertools
import json
from dataclasses import dataclass
from functools import reduce

import numpy as np
import pytest
from weak_readout_reference import (
    CASES,
    INPUTS,
    SDG,
    TO_Z,
    H,
    arrays,
    find,
    meter,
    needs_reference,
    on,
    rx,
    ry,
)

import eigenkit
from eigenkit import AngleEncoding, QuantumReservoirClassifier, QuantumReservoirRegressor
from eigenkit.core import assemble
from eigenkit.core.blocks import QubitUnitary
from eigenkit.core.circuit import Circuit
from eigenkit.reservoir import (
    RandomHamiltonian,
    ReservoirState,
    Rolling,
    WeakReadout,
    measure_reservoir,
    shot_noise,
)
from eigenkit.reservoir.driver import _measure


EMPTY = np.zeros(0)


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


def ising_unitary(n: int, seed: int, tau: float) -> np.ndarray:
    return arrays(find("ising_unitary", n=n, seed=seed, tau=tau, couplings="all"))["U"]


def channel(rho: np.ndarray, kraus: list[np.ndarray]) -> np.ndarray:
    return sum(K @ rho @ K.conj().T for K in kraus)


def random_density(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = 2**n
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def dense_weak_run(U, inputs, theta, phi, axis, read, bases, order, direct=()):
    """The weak readout stepped by hand in the laboratory frame: reset qubit 0 to
    sqrt(1-s)|0> + sqrt(s)|1>, evolve, rotate every qubit into the basis, read the
    joint click rates of the groups of read qubits (sorted) up to `order`, apply
    the meter and the tilt after a click on each read qubit, rotate back. One run
    per basis, the bases side by side. A qubit of `direct` is read projectively:
    Kraus |0><0| and |1><1|, and weight 1 instead of sin^2(theta/2)."""
    n = int(np.log2(len(U)))
    read = sorted(read)
    s2 = np.sin(theta / 2) ** 2
    a0, a1 = meter(theta)
    kraus = [a0, (ry(phi) if axis == "y" else rx(phi)) @ a1]
    projective = [np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex)]
    weight = {q: 1.0 if q in direct else s2 for q in read}
    bits = (np.arange(2**n)[:, None] >> (n - 1 - np.arange(n))) & 1
    groups = [g for j in range(1, order + 1) for g in itertools.combinations(read, j)]
    out = []
    for basis in bases:
        R = reduce(np.kron, [TO_Z[basis]] * n)
        rho = None
        rows = []
        for s in inputs:
            psi = np.array([np.sqrt(1 - s), np.sqrt(s)], dtype=complex)
            first = np.outer(psi, psi.conj())
            if rho is None:
                rest = np.zeros((2 ** (n - 1),) * 2, dtype=complex)
                rest[0, 0] = 1
            else:
                d = 2 ** (n - 1)
                rest = np.einsum("aiaj->ij", rho.reshape(2, d, 2, d))
            rho = U @ np.kron(first, rest) @ U.conj().T
            rho = R @ rho @ R.conj().T
            p = np.real(np.diag(rho))
            rows.append(
                [
                    np.prod([weight[q] for q in g]) * p @ bits[:, list(g)].prod(axis=1)
                    for g in groups
                ]
            )
            for q in read:
                ops = projective if q in direct else kraus
                rho = channel(rho, [on(K, q, n) for K in ops])
            rho = R.conj().T @ rho @ R
        out.append(np.array(rows))
    return np.concatenate(out, axis=1)


def reservoir(U: np.ndarray) -> Circuit:
    n = int(np.log2(len(U)))
    spec = assemble(
        [
            AngleEncoding(1, "RY", angle="population"),
            QubitUnitary(U, wires=tuple(range(n))),
        ]
    )
    return Circuit(spec, None, "numpy")


def run(circuit, readout, inputs=INPUTS, state=None, policy=None):
    sequences = np.asarray(inputs, dtype=float).reshape(1, -1, 1)
    features, _ = measure_reservoir(
        circuit,
        policy or Rolling(input_reset=True),
        sequences,
        EMPTY,
        state=state,
        features=readout,
    )
    return features[0]


# --------------------------------------------------------------------------- #
# Against the reference arrays
# --------------------------------------------------------------------------- #
# A back-action given by theta, phi and the axis: dephasing (phi = 0), amplitude
# damping (phi = pi) and the tilted resets about y and x.
PHI = {
    "dephasing": lambda c: (0.0, "y"),
    "amplitude_damping": lambda c: (np.pi, "y"),
    "reset_y": lambda c: (c["phi"], "y"),
    "reset_x": lambda c: (c["phi"], "x"),
}


def _ends(case):
    """The tilt at phi = 0 or pi, where the ancilla circuit uses no gate or a CNOT."""
    phi = case.get("phi")
    return (
        case["back_action"] in ("reset_y", "reset_x")
        and phi is not None
        and (np.isclose(phi, 0.0) or np.isclose(phi, np.pi))
    )


WEAK = [
    c
    if np.isclose(c["theta"], np.pi / 2) or _ends(c)
    else pytest.param(c, marks=pytest.mark.slow)
    for c in CASES["weak"]
    if c["back_action"] in PHI
]
#: The tilt written with theta and phi, on the ancilla route too, which runs the
#: gates after a click. Six qubits and six ancillas make a density matrix of 12
#: qubits at every step, 30-60 minutes a case, so one generic tilt per axis is
#: kept: the two routes are compared on every kind of tilt by
#: test_the_ancilla_route_equals_the_kraus_route, and the Kraus route against
#: every reference case by test_features_equal_the_reference.
TILT_KEYS = ("weak/062", "weak/072")
TILT = [
    pytest.param(c, marks=pytest.mark.slow)
    for c in CASES["weak"]
    if c["key"] in TILT_KEYS
]


@pytest.mark.parametrize("case", WEAK, ids=lambda c: c["key"])
def test_features_equal_the_reference(case):
    phi, axis = PHI[case["back_action"]](case)
    readout = WeakReadout(
        case["theta"],
        phi,
        axis,
        qubits=case["monitored"],
        measurement_bases=tuple(case["settings"]),
    )
    got = run(reservoir(reservoir_unitary(case)), readout)
    np.testing.assert_allclose(got, arrays(case)["features"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("case", TILT, ids=lambda c: c["key"])
def test_the_ancilla_route_equals_the_reference_tilt(case):
    phi, axis = PHI[case["back_action"]](case)
    readout = WeakReadout(
        case["theta"],
        phi,
        axis,
        measurement_bases=tuple(case["settings"]),
        route="ancilla",
    )
    got = run(reservoir(reservoir_unitary(case)), readout)
    np.testing.assert_allclose(got, arrays(case)["features"], rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- #
# The channel of one read
# --------------------------------------------------------------------------- #
THETAS = [np.pi / 8, np.pi / 3, np.pi / 2, np.pi]


@pytest.mark.parametrize("theta", THETAS)
def test_phi_zero_shrinks_the_coherence_by_cos_theta_over_two(theta):
    rho = random_density(1, 1)
    out = WeakReadout(theta, 0.0, measurement_bases="Z").back_act(rho[None], "Z")[0]
    expected = rho.copy()
    expected[0, 1] *= np.cos(theta / 2)
    expected[1, 0] *= np.cos(theta / 2)
    np.testing.assert_allclose(out, expected, atol=1e-14)


@pytest.mark.parametrize("theta", THETAS)
def test_phi_pi_is_amplitude_damping_with_gamma_sin_squared(theta):
    rho = random_density(1, 2)
    g = np.sin(theta / 2) ** 2
    out = WeakReadout(theta, np.pi, measurement_bases="Z").back_act(rho[None], "Z")[0]
    expected = np.array(
        [
            [rho[0, 0] + g * rho[1, 1], np.sqrt(1 - g) * rho[0, 1]],
            [np.sqrt(1 - g) * rho[1, 0], (1 - g) * rho[1, 1]],
        ]
    )
    np.testing.assert_allclose(out, expected, atol=1e-14)


@pytest.mark.parametrize("axis", ["y", "x"])
@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("phi", [np.pi / 8, np.pi / 2, 3 * np.pi / 4])
def test_the_tilt_forgets_the_population_at_rate_sin2_theta_sin2_phi(theta, phi, axis):
    rho = random_density(1, 3)
    readout = WeakReadout(theta, phi, axis, measurement_bases="Z")
    out = readout.back_act(rho[None], "Z")[0]
    rate = np.sin(theta / 2) ** 2 * np.sin(phi / 2) ** 2
    assert out[1, 1].real == pytest.approx((1 - rate) * rho[1, 1].real, abs=1e-14)
    np.testing.assert_allclose(np.trace(out), 1, atol=1e-14)


@pytest.mark.parametrize("phi", [np.pi / 4, np.pi / 2])
def test_the_x_tilt_is_rx_after_a_click(phi):
    theta = np.pi / 3
    rho = random_density(1, 8)
    c, s = np.cos(phi / 2), np.sin(phi / 2)
    rx = np.array([[c, -1j * s], [-1j * s, c]])
    A0, A1 = meter(theta)
    out = WeakReadout(theta, phi, "x", measurement_bases="Z").back_act(rho[None], "Z")[0]
    np.testing.assert_allclose(out, channel(rho, [A0, rx @ A1]), atol=1e-14)
    y = WeakReadout(theta, phi, "y", measurement_bases="Z").back_act(rho[None], "Z")[0]
    assert np.abs(out - y).max() > 1e-3  # another channel, tilted towards Y


def test_the_read_rotates_into_the_basis_and_back():
    """In basis X, the back-action is the Z-basis channel conjugated by H."""
    theta, phi = np.pi / 3, np.pi / 2
    rho = random_density(1, 4)
    A0, A1 = meter(theta)
    kraus = [A0, ry(phi) @ A1]
    for basis, R in TO_Z.items():
        expected = R.conj().T @ channel(R @ rho @ R.conj().T, kraus) @ R
        out = WeakReadout(theta, phi, measurement_bases=basis).back_act(rho[None], basis)[
            0
        ]
        np.testing.assert_allclose(out, expected, atol=1e-14, err_msg=basis)


def test_the_back_action_acts_on_the_read_qubits_only():
    theta, phi, n = np.pi / 2, np.pi / 3, 3
    rho = random_density(n, 5)
    A0, A1 = meter(theta)
    kraus = [A0, ry(phi) @ A1]
    expected = rho
    for q in (0, 2):
        expected = channel(expected, [on(K, q, n) for K in kraus])
    out = WeakReadout(theta, phi, qubits=[2, 0]).back_act(rho[None], "Z")[0]
    np.testing.assert_allclose(out, expected, atol=1e-14)


# --------------------------------------------------------------------------- #
# The features of one read
# --------------------------------------------------------------------------- #
def joint_rate(rho: np.ndarray, qubits, theta: float, basis: str, n: int) -> float:
    """sin^(2j)(theta/2) P(all of `qubits` read 1 in `basis`), by projectors."""
    R = reduce(np.kron, [TO_Z[basis]] * n)
    P1 = np.diag([0.0, 1.0])
    proj = reduce(lambda a, b: a @ b, [on(P1, q, n) for q in qubits])
    p = np.trace(proj @ R @ rho @ R.conj().T).real
    return np.sin(theta / 2) ** (2 * len(qubits)) * p


@pytest.mark.parametrize("basis", ["Z", "X", "Y"])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_features_are_joint_click_rates_up_to_the_order(basis, order):
    n, theta, read = 4, 0.9, (0, 1, 3)
    rho = random_density(n, 6)
    readout = WeakReadout(
        theta, qubits=read, measurement_bases=basis, correlation_order=order
    )
    got = readout.read(rho[None], basis)[0]
    expected = [
        joint_rate(rho, group, theta, basis, n)
        for j in range(1, order + 1)
        for group in itertools.combinations(read, j)
    ]
    np.testing.assert_allclose(got, expected, atol=1e-14)
    assert readout.n_features(n) == len(expected)


def test_a_product_state_gives_the_expected_rates():
    """|1> (x) |+>: in Z, rates s2 and s2/2 and their product s2^2/2; in X, |+> never clicks."""
    theta = np.pi / 2
    s2 = np.sin(theta / 2) ** 2
    plus = np.full((2, 2), 0.5, dtype=complex)
    rho = np.kron(np.diag([0.0, 1.0]).astype(complex), plus)
    readout = WeakReadout(theta)
    np.testing.assert_allclose(readout.read(rho[None], "Z")[0], [s2, s2 / 2, s2**2 / 2])
    np.testing.assert_allclose(
        readout.read(rho[None], "X")[0], [s2 / 2, 0, 0], atol=1e-15
    )


@needs_reference
def test_bases_follow_one_another_in_their_order():
    U = reservoir_unitary(CASES["weak"][0])
    circuit = reservoir(U)
    both = run(circuit, WeakReadout(np.pi / 2, measurement_bases=("Y", "Z")), INPUTS[:20])
    y = run(circuit, WeakReadout(np.pi / 2, measurement_bases="Y"), INPUTS[:20])
    z = run(circuit, WeakReadout(np.pi / 2, measurement_bases="Z"), INPUTS[:20])
    np.testing.assert_array_equal(both, np.concatenate([y, z], axis=1))


# --------------------------------------------------------------------------- #
# The carried state
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "axis, qubits, bases, order",
    [
        ("x", (3, 0, 1), ("Y", "X"), 3),
        ("y", (2, 1), ("X", "Z", "Y"), 1),
        ("y", None, ("Y", "Z"), 2),
    ],
)
def test_runs_equal_a_dense_lab_frame_run(axis, qubits, bases, order):
    """Unsorted read qubits, the order 3, the x tilt and bases in other orders,
    against the readout stepped by hand."""
    U = ising_unitary(4, 2, 1.0)
    theta, phi = 1.1, 0.7
    readout = WeakReadout(
        theta, phi, axis, qubits=qubits, measurement_bases=bases, correlation_order=order
    )
    got = run(reservoir(U), readout, INPUTS[:25])
    read = range(4) if qubits is None else qubits
    expected = dense_weak_run(U, INPUTS[:25], theta, phi, axis, read, bases, order)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    "axis, qubits, direct, bases, order",
    [
        ("y", None, (0,), ("Z", "X", "Y"), 2),
        ("x", (3, 0, 1), (3, 0), ("Y", "X"), 3),
    ],
)
def test_direct_qubits_equal_a_dense_lab_frame_run(axis, qubits, direct, bases, order):
    U = ising_unitary(4, 2, 1.0)
    theta, phi = 1.1, 0.7
    readout = WeakReadout(
        theta,
        phi,
        axis,
        qubits=qubits,
        measurement_bases=bases,
        correlation_order=order,
        direct_qubits=direct,
    )
    got = run(reservoir(U), readout, INPUTS[:25])
    read = range(4) if qubits is None else qubits
    expected = dense_weak_run(
        U, INPUTS[:25], theta, phi, axis, read, bases, order, direct
    )
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-13)


def test_a_direct_input_read_is_the_weak_read_without_the_meter():
    """The input qubit is written again at the next step, so how it is read never
    reaches the other qubits: every feature of a group with the input qubit is the
    weak one divided by sin^2(theta/2), and every other feature is the same."""
    U = ising_unitary(4, 1, 3.0)
    theta, phi = 0.9, 1.3
    weak = run(reservoir(U), WeakReadout(theta, phi), INPUTS[:20])
    direct = run(reservoir(U), WeakReadout(theta, phi, direct_qubits=(0,)), INPUTS[:20])
    groups = [(q,) for q in range(4)] + list(itertools.combinations(range(4), 2))
    scale = np.array([np.sin(theta / 2) ** 2 if 0 in g else 1.0 for g in groups] * 3)
    np.testing.assert_allclose(direct * scale, weak, rtol=0, atol=1e-14)


def test_direct_qubits_are_checked_and_saved():
    with pytest.raises(ValueError, match="must be read qubits"):
        WeakReadout(1.0, qubits=(1, 2), direct_qubits=(0,))
    with pytest.raises(ValueError, match="distinct non-negative"):
        WeakReadout(1.0, direct_qubits=(0, 0))
    with pytest.raises(ValueError, match="distinct non-negative"):
        WeakReadout(1.0, direct_qubits=(-1,))
    with pytest.raises(TypeError, match="integers"):
        WeakReadout(1.0, direct_qubits=(0.5,))
    with pytest.raises(ValueError, match="direct_qubits holds qubit 5"):
        WeakReadout(1.0, direct_qubits=(5,)).read_qubits(4)
    readout = WeakReadout(1.0, 0.3, direct_qubits=(2, 0))
    assert readout.direct_qubits == (0, 2)
    assert (
        WeakReadout.from_json_dict(json.loads(json.dumps(readout.to_json_dict())))
        == readout
    )


def test_the_state_stays_a_density_matrix_over_many_steps():
    U = ising_unitary(4, 1, 3.0)
    readout = WeakReadout(np.pi / 2, np.pi / 3)
    inputs = np.random.default_rng(0).uniform(size=(1, 400, 1))
    _, record_state = _run_with_state(reservoir(U), readout, inputs)
    for rho in record_state.vector[0]:
        np.testing.assert_allclose(np.trace(rho), 1, atol=1e-12)
        np.testing.assert_allclose(rho, rho.conj().T, atol=1e-12)
        assert np.linalg.eigvalsh(rho).min() > -1e-12


def _run_with_state(circuit, readout, sequences, state=None):
    from eigenkit.reservoir.driver import _measure

    values, _, end = _measure(
        circuit, Rolling(input_reset=True), sequences, EMPTY, state, features=readout
    )
    return values, end


def test_a_series_continues_from_the_carried_states():
    U = ising_unitary(4, 2, 1.0)
    circuit, readout = reservoir(U), WeakReadout(np.pi / 3, np.pi / 2)
    sequences = INPUTS[None, :, None]
    full, _ = _run_with_state(circuit, readout, sequences)
    first, state = _run_with_state(circuit, readout, sequences[:, :20])
    assert state.vector.shape == (1, 3, 16, 16)
    rest, _ = _run_with_state(circuit, readout, sequences[:, 20:], state)
    np.testing.assert_allclose(np.concatenate([first, rest], axis=1), full, atol=1e-13)


@pytest.mark.parametrize("kind", ["aer", "pennylane"])
def test_other_density_matrix_providers_give_the_same_features(kind):
    U = ising_unitary(4, 1, 3.0)
    spec = reservoir(U).spec
    if kind == "aer":
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        provider = QiskitAerConfig(method="density_matrix")
    else:
        pytest.importorskip("pennylane")
        from eigenkit.configs import PennyLaneConfig

        provider = PennyLaneConfig(device_name="default.mixed")
    readout = WeakReadout(np.pi / 2, np.pi / 2)
    got = run(Circuit(spec, None, provider), readout, INPUTS[:15])
    np.testing.assert_allclose(got, run(reservoir(U), readout, INPUTS[:15]), atol=1e-12)


def test_a_subclass_can_read_with_another_channel():
    class Dephasing(WeakReadout):
        def kraus(self):
            return list(meter(self.theta))

    U = ising_unitary(4, 1, 1.0)
    circuit = reservoir(U)
    np.testing.assert_allclose(
        run(circuit, Dephasing(np.pi / 2, phi=1.0), INPUTS[:15]),
        run(circuit, WeakReadout(np.pi / 2, phi=0.0), INPUTS[:15]),
        atol=1e-14,
    )
    with pytest.raises(ValueError, match="overrides kraus"):
        run(circuit, Dephasing(np.pi / 2, route="ancilla"), INPUTS[:3])


# --------------------------------------------------------------------------- #
# The ancilla route
# --------------------------------------------------------------------------- #
P0 = np.diag([1.0, 0.0]).astype(complex)
P1 = np.diag([0.0, 1.0]).astype(complex)
SINGLE = {"H": H, "S": np.diag([1, 1j]), "Sdg": SDG}


def gate_unitary(gate, width):
    """The matrix of one gate of an ancilla circuit, built from its definition."""
    if gate.name in SINGLE:
        return on(SINGLE[gate.name], gate.qubits[0], width)
    assert gate.name == "CRY", gate.name
    control, target = gate.qubits
    angle = gate.params[0].value
    return on(P0, control, width) + on(P1, control, width) @ on(ry(angle), target, width)


@pytest.mark.parametrize("axis", ["y", "x"])
@pytest.mark.parametrize("basis", ["Z", "X", "Y"])
def test_the_ancilla_read_averages_to_the_kraus_channel(axis, basis):
    """The gates that ancilla_circuit adds, multiplied out here: traced over the
    ancillas started in |0>, they apply the meter and the tilt in the basis; the
    ancilla populations are the click rates sin^2(theta/2) P(q = 1)."""
    n, read, theta, phi = 3, (2, 0), 1.1, 0.7
    readout = WeakReadout(theta, phi, axis, qubits=read, measurement_bases=basis)
    wide = readout.ancilla_circuit(reservoir(np.eye(2**n)), basis)
    m = len(read)
    width = n + m
    assert wide.spec.n_qubits == width
    added = wide.spec.gates[len(reservoir(np.eye(2**n)).spec.gates) :]
    U = reduce(lambda acc, g: gate_unitary(g, width) @ acc, added, np.eye(2**width))
    rho = random_density(n, 3)
    zero = np.zeros((2**m, 2**m))
    zero[0, 0] = 1
    out = U @ np.kron(rho, zero) @ U.conj().T
    reduced = np.einsum("iaja->ij", out.reshape(2**n, 2**m, 2**n, 2**m))
    a0, a1 = meter(theta)
    V = ry(phi) if axis == "y" else rx(phi)
    R = reduce(np.kron, [TO_Z[basis]] * n)
    expected = R @ rho @ R.conj().T
    for q in sorted(read):
        expected = channel(expected, [on(a0, q, n), on(V @ a1, q, n)])
    expected = R.conj().T @ expected @ R
    np.testing.assert_allclose(reduced, expected, atol=1e-14)
    p = np.real(np.diag(out))
    rates = readout.read_ancillas(p[None], n)[0]
    singles = [joint_rate(rho, (q,), theta, basis, n) for q in sorted(read)]
    pair = joint_rate(rho, tuple(sorted(read)), theta, basis, n)
    np.testing.assert_allclose(rates, singles + [pair], atol=1e-14)


ANCILLA_CASES = [
    dict(phi=1.1),
    dict(phi=0.7, axis="x", qubits=(3, 0, 1), correlation_order=3),
    dict(phi=np.pi, measurement_bases=("Y", "Z")),
    dict(phi=1.1, axis="x", direct_qubits=(0, 2)),
    dict(phi=0.0, measurement_bases=("X",)),  # no rotation after a click
    dict(phi=np.pi, axis="x", measurement_bases=("Y", "Z")),  # a CNOT for R_x(pi)
]


@pytest.mark.parametrize("kwargs", ANCILLA_CASES)
def test_the_ancilla_route_equals_the_kraus_route(kwargs):
    circuit = reservoir(ising_unitary(4, 1, 3.0))
    kraus = run(circuit, WeakReadout(0.9, route="kraus", **kwargs), INPUTS[:20])
    ancilla = run(circuit, WeakReadout(0.9, route="ancilla", **kwargs), INPUTS[:20])
    np.testing.assert_allclose(ancilla, kraus, rtol=0, atol=1e-13)


@pytest.mark.parametrize("kind", ["aer", "pennylane"])
def test_the_ancilla_route_runs_on_other_density_matrix_providers(kind):
    if kind == "aer":
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        provider = QiskitAerConfig(method="density_matrix")
    else:
        pytest.importorskip("pennylane")
        from eigenkit.configs import PennyLaneConfig

        provider = PennyLaneConfig(device_name="default.mixed")
    U = ising_unitary(4, 1, 3.0)
    circuit = Circuit(reservoir(U).spec, None, provider)
    kwargs = ANCILLA_CASES[1]
    got = run(circuit, WeakReadout(0.9, route="ancilla", **kwargs), INPUTS[:5])
    expected = run(reservoir(U), WeakReadout(0.9, route="kraus", **kwargs), INPUTS[:5])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


def test_the_ancilla_route_continues_a_series():
    circuit = reservoir(ising_unitary(4, 2, 1.0))
    readout = WeakReadout(np.pi / 3, np.pi / 2, route="ancilla")
    sequences = INPUTS[None, :12, None]
    full, _ = _run_with_state(circuit, readout, sequences)
    first, state = _run_with_state(circuit, readout, sequences[:, :5])
    assert state.vector.shape == (1, 3, 16, 16)
    # The state continues on either route.
    rest, _ = _run_with_state(circuit, readout, sequences[:, 5:], state)
    kraus_rest, _ = _run_with_state(
        circuit, WeakReadout(np.pi / 3, np.pi / 2, route="kraus"), sequences[:, 5:], state
    )
    np.testing.assert_allclose(np.concatenate([first, rest], axis=1), full, atol=1e-13)
    np.testing.assert_allclose(kraus_rest, rest, atol=1e-13)


def test_the_route_is_saved():
    readout = WeakReadout(1.0, 0.5, "x", qubits=(1, 0), route="ancilla")
    d = readout.to_json_dict()
    assert d["route"] == "ancilla"
    assert WeakReadout.from_json_dict(d) == readout


def test_the_ancilla_route_starts_from_zero():
    circuit = reservoir(ising_unitary(4, 1, 1.0))
    with pytest.raises(ValueError, match="start_state='zero'"):
        measure_reservoir(
            circuit,
            Rolling(input_reset=True),
            INPUTS[None, :3, None],
            EMPTY,
            start_state="H",
            features=WeakReadout(1.0, route="ancilla"),
        )


# --------------------------------------------------------------------------- #
# The ancilla route, replayed over windows
# --------------------------------------------------------------------------- #
REPLAY = dict(theta=0.9, phi=1.1, qubits=(0, 2), measurement_bases=("Z", "X"))


def window_reference(U, inputs, window, **kwargs):
    """Step t of a window of w inputs: a new series over inputs t-w+1..t, read on the
    Kraus route (checked against the reference arrays), its last step."""
    rows = []
    for t in range(len(inputs)):
        part = inputs[max(0, t - window + 1) : t + 1]
        rows.append(run(reservoir(U), WeakReadout(route="kraus", **kwargs), part)[-1])
    return np.array(rows)


def on_provider(U, provider):
    return Circuit(reservoir(U).spec, None, provider)


def test_a_window_replays_with_reset_ancillas():
    """NumPy runs Reset: each window is one circuit, ancillas reset between steps."""
    U = ising_unitary(4, 1, 3.0)
    got = run(
        reservoir(U),
        WeakReadout(**REPLAY),
        INPUTS[:8],
        policy=Rolling(window=3, input_reset=True),
    )
    np.testing.assert_allclose(
        got, window_reference(U, INPUTS[:8], 3, **REPLAY), atol=1e-12
    )


@pytest.mark.parametrize("kind", ["aer", "pennylane", "braket"])
def test_a_window_replays_with_fresh_ancillas_on_a_statevector(kind):
    """Without Reset or a density matrix, each older step reads on fresh ancillas."""
    U = ising_unitary(4, 1, 3.0)
    if kind == "aer":
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        provider = QiskitAerConfig()
    elif kind == "pennylane":
        pytest.importorskip("pennylane")
        provider = "pennylane"
    else:
        pytest.importorskip("braket")
        from eigenkit.configs import BraketConfig

        provider = BraketConfig(local_backend="braket_sv")
    got = run(
        on_provider(U, provider),
        WeakReadout(**REPLAY),
        INPUTS[:4],
        policy=Rolling(window=2, input_reset=True),
    )
    np.testing.assert_allclose(
        got, window_reference(U, INPUTS[:4], 2, **REPLAY), atol=1e-12
    )


@pytest.mark.parametrize("kind", ["pennylane", "braket"])
def test_a_window_resets_the_ancillas_by_a_channel_on_a_density_matrix(kind):
    """default.mixed and braket_dm run a Channel but no Reset: the ancillas are reset
    by the channel |0><0|, |0><1| between the steps of a window, so the circuit stays
    n + m qubits wide (plus the fresh input qubits) at any window, and the provider
    still lists no Reset."""
    from eigenkit.reservoir.driver import _window_spec

    U = ising_unitary(4, 1, 3.0)
    if kind == "pennylane":
        pytest.importorskip("pennylane")
        from eigenkit.configs import PennyLaneConfig

        provider = PennyLaneConfig(device_name="default.mixed")
    else:
        pytest.importorskip("braket")
        from eigenkit.configs import BraketConfig

        provider = BraketConfig(local_backend="braket_dm")
    circuit = on_provider(U, provider)
    assert "Reset" not in circuit.provider.capabilities.supported_gates
    readout = WeakReadout(**REPLAY)
    got = run(circuit, readout, INPUTS[:5], policy=Rolling(window=3, input_reset=True))
    np.testing.assert_allclose(
        got, window_reference(U, INPUTS[:5], 3, **REPLAY), atol=1e-12
    )
    # Every qubit read in a window of 4: 4 + 4 + 3 = 11 qubits with the channel,
    # within the limit of 12; fresh ancillas would need 4 + 4 + 3 * 5 = 23.
    every = dict(theta=0.9, phi=1.1, measurement_bases="Z", correlation_order=1)
    got = run(
        circuit,
        WeakReadout(**every),
        INPUTS[:4],
        policy=Rolling(window=4, input_reset=True),
    )
    np.testing.assert_allclose(
        got, window_reference(U, INPUTS[:4], 4, **every), atol=1e-12
    )
    # Width: 4 qubits, 2 ancillas, and a fresh input qubit for each older step.
    wide = readout.ancilla_circuit(circuit, "Z").spec
    for window in (3, 6):
        spec = _window_spec(wide, window, True, ancillas=(4, 5), ancilla_channel=True)
        assert spec.n_qubits == 4 + 2 + (window - 1)
        resets = [g for g in spec.gates if g.name == "Channel"]
        assert len(resets) == 2 * (window - 1)
        assert {g.qubits for g in resets} == {(4,), (5,)}


def test_every_step_replays_the_whole_series_without_a_window():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    U = ising_unitary(4, 2, 1.0)
    readout = dict(
        theta=1.2, phi=0.4, qubits=(1,), measurement_bases=("Y",), correlation_order=1
    )
    with pytest.warns(UserWarning, match="each step runs one circuit"):
        got = run(on_provider(U, QiskitAerConfig()), WeakReadout(**readout), INPUTS[:3])
    expected = run(reservoir(U), WeakReadout(route="kraus", **readout), INPUTS[:3])
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_click_rates_from_shots_are_within_five_sigma():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    U = ising_unitary(4, 1, 3.0)
    shots = 20_000
    provider = QiskitAerConfig(shots=shots, seed_simulator=11)
    got = run(
        on_provider(U, provider),
        WeakReadout(**REPLAY),
        INPUTS[:6],
        policy=Rolling(window=3, input_reset=True),
    )
    exact = window_reference(U, INPUTS[:6], 3, **REPLAY)
    sigma = np.sqrt(exact * (1 - exact) / shots)
    assert np.all(np.abs(got - exact) <= 5 * sigma + 1e-12)
    assert np.abs(got - exact).max() > 0  # they are estimates


def test_a_replayed_series_continues_from_its_history():
    U = ising_unitary(4, 1, 3.0)
    circuit, readout = reservoir(U), WeakReadout(**REPLAY)
    policy = Rolling(window=3, input_reset=True)
    sequences = INPUTS[None, :8, None]
    full, _, _ = _measure(circuit, policy, sequences, EMPTY, features=readout)
    first, _, state = _measure(circuit, policy, sequences[:, :5], EMPTY, features=readout)
    assert state.history is not None and state.vector is None
    rest, _, _ = _measure(
        circuit, policy, sequences[:, 5:], EMPTY, state, features=readout
    )
    np.testing.assert_allclose(np.concatenate([first, rest], axis=1), full, atol=1e-13)
    with pytest.raises(ValueError, match="state.history"):
        _measure(
            circuit,
            policy,
            sequences[:, :2],
            EMPTY,
            ReservoirState(vector=np.zeros((1, 2, 16, 16))),
            features=readout,
        )


def test_the_estimator_replays_a_window():
    U = ising_unitary(4, 1, 3.0)
    blocks = [
        AngleEncoding(1, "RY", angle="population"),
        QubitUnitary(U, wires=(0, 1, 2, 3)),
    ]
    model = QuantumReservoirRegressor(
        blocks, features=WeakReadout(**REPLAY), window=3, washout=2
    ).fit(INPUTS[None, :8, None], np.roll(INPUTS[:8], 1)[None])
    expected = window_reference(U, INPUTS[:8], 3, **REPLAY)
    np.testing.assert_allclose(
        model._features(INPUTS[None, :8, None])[0], expected, atol=1e-12
    )


# --------------------------------------------------------------------------- #
# What the readout needs, and its arguments
# --------------------------------------------------------------------------- #
def _circuit4():
    return reservoir(ising_unitary(4, 1, 1.0))


@pytest.mark.parametrize(
    ("policy", "match"),
    [
        (Rolling(input_reset=True, virtual_nodes=2), "once per step"),
        (Rolling(input_reset=False), "resets the input qubit"),
        (Rolling(window=3, input_reset=False), "resets the input qubit"),
    ],
)
@pytest.mark.parametrize("route", ["auto", "kraus", "ancilla"])
def test_the_readout_checks_the_policy_on_every_route(policy, match, route):
    with pytest.raises(ValueError, match=match):
        run(_circuit4(), WeakReadout(1.0, route=route), INPUTS[:5], policy=policy)


def test_the_kraus_route_needs_the_carried_density_matrix():
    with pytest.raises(ValueError, match=r"Rolling\(window=None\)"):
        run(
            _circuit4(),
            WeakReadout(1.0, route="kraus"),
            INPUTS[:5],
            policy=Rolling(window=3, input_reset=True),
        )


def test_a_read_refuses_an_unknown_basis():
    rho = np.eye(4)[None] / 4
    with pytest.raises(ValueError, match="basis"):
        WeakReadout(1.0).read(rho, "W")
    with pytest.raises(ValueError, match="basis"):
        WeakReadout(1.0).back_act(rho, "W")


def test_the_kraus_route_refuses_shots():
    pytest.importorskip("qiskit_aer")
    from eigenkit.configs import QiskitAerConfig

    spec = _circuit4().spec
    circuit = Circuit(spec, None, QiskitAerConfig(method="density_matrix", shots=100))
    with pytest.raises(ValueError, match="shots"):
        run(circuit, WeakReadout(1.0, route="kraus"), INPUTS[:5])


def test_the_kraus_route_refuses_a_provider_without_a_density_matrix():
    pytest.importorskip("pennylane")
    circuit = Circuit(_circuit4().spec, None, "pennylane")
    with pytest.raises(ValueError, match="density matrix"):
        run(circuit, WeakReadout(1.0, route="kraus"), INPUTS[:5])


def test_the_readout_continues_from_vectors_only():
    with pytest.raises(ValueError, match="state.vector"):
        run(
            _circuit4(),
            WeakReadout(1.0),
            INPUTS[:5],
            state=ReservoirState(history=np.zeros((1, 2, 1))),
        )


def test_features_must_be_a_weak_readout():
    with pytest.raises(TypeError, match="WeakReadout"):
        run(_circuit4(), "probabilities", INPUTS[:5])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        (dict(theta="1"), TypeError),
        (dict(theta=float("nan")), ValueError),
        (dict(theta=1.0, phi=np.inf), ValueError),
        (dict(theta=1.0, axis="z"), ValueError),
        (dict(theta=1.0, qubits=[0, 0]), ValueError),
        (dict(theta=1.0, qubits=[-1]), ValueError),
        (dict(theta=1.0, qubits=[0.5]), TypeError),
        (dict(theta=1.0, measurement_bases=()), ValueError),
        (dict(theta=1.0, measurement_bases=("Z", "Z")), ValueError),
        (dict(theta=1.0, measurement_bases=("W",)), ValueError),
        (dict(theta=1.0, correlation_order=0), ValueError),
        (dict(theta=1.0, correlation_order=1.5), TypeError),
        (dict(theta=1.0, route="gates"), ValueError),
    ],
)
def test_arguments_are_checked(kwargs, error):
    with pytest.raises(error):
        WeakReadout(**kwargs)


def test_the_read_qubits_must_fit_the_circuit():
    with pytest.raises(ValueError, match="has 4 qubits"):
        run(_circuit4(), WeakReadout(1.0, qubits=[5]), INPUTS[:5])
    with pytest.raises(ValueError, match="exceeds"):
        run(_circuit4(), WeakReadout(1.0, qubits=[0, 1], correlation_order=3), INPUTS[:5])


def test_the_weak_readout_docstring_example():
    blocks = [
        AngleEncoding(1, "RY", angle="population"),
        RandomHamiltonian.preset("ising", 4, time=3.0).sample(random_state=1),
    ]
    circuit = eigenkit.Circuit(blocks, provider="numpy")
    readout = WeakReadout(theta=np.pi / 2, phi=np.pi / 2)
    inputs = np.random.default_rng(0).uniform(size=(1, 50, 1))
    features, _ = measure_reservoir(
        circuit, Rolling(input_reset=True), inputs, np.zeros(0), features=readout
    )
    assert features.shape == (1, 50, 30)


# --------------------------------------------------------------------------- #
# Shot noise
# --------------------------------------------------------------------------- #
@needs_reference
def test_gaussian_shot_noise_is_the_formula_with_the_generator():
    f = arrays(CASES["shot_noise"][0])["features"]
    for k in range(3):
        rng = np.random.default_rng(1000 + k)
        expected = f + rng.normal(size=f.shape) * np.sqrt(
            np.clip(f * (1 - f), 0, None) / 10**4
        )
        np.testing.assert_array_equal(
            shot_noise(f, 10**4, np.random.default_rng(1000 + k)), expected
        )
    stored = arrays(CASES["shot_noise"][0])["noisy_10000_0"]
    np.testing.assert_array_equal(shot_noise(f, 10**4, 1000), stored)


def test_binomial_shot_noise_is_a_count_of_clicks():
    """With kind="binomial", f N / N is a count: values k / N in [0, 1], with the
    binomial probabilities C(N, k) f^k (1 - f)^(N - k)."""
    from math import comb

    f, N = 0.3, 4
    noisy = shot_noise(np.full(100_000, f), N, np.random.default_rng(2), kind="binomial")
    counts = noisy * N
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-12)
    freq = np.bincount(np.round(counts).astype(int), minlength=N + 1) / len(noisy)
    pmf = np.array([comb(N, k) * f**k * (1 - f) ** (N - k) for k in range(N + 1)])
    sigma = np.sqrt(pmf * (1 - pmf) / len(noisy))
    assert np.all(np.abs(freq - pmf) < 5 * sigma)


def test_shot_noise_has_the_variance_of_counts():
    f = np.full(200_000, 0.3)
    for kind in ("gaussian", "binomial"):
        noisy = shot_noise(f, 500, np.random.default_rng(7), kind=kind)
        assert noisy.mean() == pytest.approx(0.3, abs=5e-4)
        assert noisy.var() == pytest.approx(0.3 * 0.7 / 500, rel=0.02)


def test_shot_noise_arguments_are_checked():
    with pytest.raises(ValueError, match="shots"):
        shot_noise(np.zeros(3), 0)
    with pytest.raises(ValueError, match="kind"):
        shot_noise(np.zeros(3), 10, kind="poisson")


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #
BLOCKS = [
    AngleEncoding(1, "RY", angle="population"),
    RandomHamiltonian.preset("ising", 4, time=3.0),
]
SERIES = np.random.default_rng(0).uniform(size=(2, 60, 1))
TARGET = np.roll(SERIES[..., 0], 1, axis=1)


REF_SERIES = INPUTS[None, :, None]


@functools.cache
def reference_model() -> tuple[np.ndarray, list]:
    """The reference features of a 6-qubit Ising reservoir read with the tilted reset,
    and the blocks of that reservoir. Without the reference data, the test skips."""
    case = find(
        "weak",
        family="ising",
        n=6,
        seed=1,
        tau=3.0,
        back_action="reset_y",
        phi=np.pi / 2,
        theta=np.pi / 2,
        settings=["Z", "X", "Y"],
        monitored=None,
    )
    blocks = [
        AngleEncoding(1, "RY", angle="population"),
        QubitUnitary(reservoir_unitary(case), wires=tuple(range(6))),
    ]
    return arrays(case)["features"], blocks


def ridge_with_bias(F, y, ridge):
    """Ridge with an unpenalised bias, by the normal equations."""
    A = np.hstack([F, np.ones((len(F), 1))])
    reg = ridge * np.eye(A.shape[1])
    reg[-1, -1] = 0
    return np.linalg.solve(A.T @ A + reg, A.T @ y)


def with_noise(F, shots, seed):
    rng = np.random.default_rng(seed)
    return F + rng.normal(size=F.shape) * np.sqrt(np.clip(F * (1 - F), 0, None) / shots)


@pytest.mark.parametrize("shots", [None, 10**4])
def test_the_regressor_reads_the_weak_readout(shots):
    """Its predictions are a ridge readout of the reference features (with the noise
    of stream 0 for fit and stream 1 for predict), fitted after the washout."""
    REF_FEATURES, REF_BLOCKS = reference_model()
    target = np.roll(INPUTS, 2)[None]
    model = QuantumReservoirRegressor(
        REF_BLOCKS,
        features=WeakReadout(np.pi / 2, np.pi / 2),
        washout=10,
        ridge=1e-4,
        random_state=3,
        feature_shots=shots,
    ).fit(REF_SERIES, target)
    F_fit, F_predict = REF_FEATURES, REF_FEATURES
    if shots:
        F_fit = with_noise(REF_FEATURES, shots, np.random.SeedSequence((3, 0)))
        F_predict = with_noise(REF_FEATURES, shots, np.random.SeedSequence((3, 1)))
    W = ridge_with_bias(F_fit[10:], target[0, 10:], 1e-4)
    expected = np.hstack([F_predict, np.ones((len(F_predict), 1))]) @ W
    np.testing.assert_allclose(model.predict(REF_SERIES)[0], expected, atol=1e-9)


def test_a_saved_model_keeps_the_readout_and_its_state(tmp_path):
    readout = WeakReadout(np.pi / 2, np.pi / 2, "x", measurement_bases=("Z", "X"))
    model = QuantumReservoirRegressor(
        BLOCKS, features=readout, washout=10, random_state=3
    )
    model.fit(SERIES, TARGET)
    model.save(tmp_path / "model")
    loaded = QuantumReservoirRegressor.load(tmp_path / "model")
    assert loaded.features == readout
    np.testing.assert_array_equal(loaded.predict(SERIES), model.predict(SERIES))
    nxt = SERIES[:, :10]
    np.testing.assert_array_equal(
        loaded.predict(nxt, continue_series=True),
        model.predict(nxt, continue_series=True),
    )


def test_a_model_with_a_readout_subclass_refuses_to_be_saved(tmp_path):
    """A subclass reads with its own kraus(), which a saved file cannot hold: loaded
    back, it would read as a plain WeakReadout and predict something else."""

    @dataclass(frozen=True)
    class AlwaysTilted(WeakReadout):
        def kraus(self):
            return [ry(self.phi) @ k for k in WeakReadout(self.theta).kraus()]

    model = QuantumReservoirRegressor(
        BLOCKS, features=AlwaysTilted(np.pi / 2, np.pi / 2), washout=10, random_state=3
    ).fit(SERIES, TARGET)
    with pytest.raises(TypeError, match="AlwaysTilted is a subclass of WeakReadout"):
        model.save(tmp_path / "model")
    with pytest.raises(TypeError, match="cannot be saved"):
        AlwaysTilted(1.0).to_json_dict()


def test_feature_shots_draws_one_stream_for_fit_and_one_for_the_rest():
    REF_FEATURES, REF_BLOCKS = reference_model()
    readout = WeakReadout(np.pi / 2, np.pi / 2)
    noisy = QuantumReservoirRegressor(
        REF_BLOCKS, features=readout, random_state=3, feature_shots=10**4
    ).fit(REF_SERIES, INPUTS[None])
    for stream in (0, 1):
        expected = with_noise(REF_FEATURES, 10**4, np.random.SeedSequence((3, stream)))
        got = noisy._features(REF_SERIES, stream=stream)[0]
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("features", ["z", "X0"])
def test_feature_shots_needs_probabilities(features):
    model = QuantumReservoirRegressor(BLOCKS, features=features, feature_shots=100)
    with pytest.raises(ValueError, match="feature_shots"):
        model.fit(SERIES, TARGET)


def test_the_classifier_reads_the_weak_readout():
    """Its probabilities are those of a logistic regression on the reference features
    with the noise of stream 0 for fit and stream 1 for predict."""
    from sklearn.linear_model import LogisticRegression

    REF_FEATURES, REF_BLOCKS = reference_model()
    labels = (np.roll(INPUTS, 1) > 0.5).astype(int)
    model = QuantumReservoirClassifier(
        REF_BLOCKS,
        features=WeakReadout(np.pi / 2, np.pi / 2),
        washout=5,
        feature_shots=10**3,
        random_state=4,
    ).fit(REF_SERIES, labels[None])
    F_fit = with_noise(REF_FEATURES, 10**3, np.random.SeedSequence((4, 0)))
    F_predict = with_noise(REF_FEATURES, 10**3, np.random.SeedSequence((4, 1)))
    ref = LogisticRegression(C=model.C, max_iter=1000).fit(F_fit[5:], labels[5:])
    np.testing.assert_allclose(
        model.predict_proba(REF_SERIES).reshape(-1, 2),
        ref.predict_proba(F_predict),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"window": 4}, "Rolling\\(window=None\\)"),
        ({"input_reset": False}, "resets the input qubit"),
    ],
)
def test_the_estimator_checks_the_policy(kwargs, match):
    readout = WeakReadout(1.0, route="kraus")
    model = QuantumReservoirRegressor(BLOCKS, features=readout, **kwargs)
    with pytest.raises(ValueError, match=match):
        model.fit(SERIES, TARGET)


def test_the_read_qubits_are_taken_in_increasing_order():
    U = ising_unitary(4, 1, 1.0)
    circuit = reservoir(U)
    np.testing.assert_array_equal(
        run(circuit, WeakReadout(np.pi / 2, qubits=(3, 0, 1)), INPUTS[:10]),
        run(circuit, WeakReadout(np.pi / 2, qubits=(0, 1, 3)), INPUTS[:10]),
    )


def test_gaussian_shot_noise_is_not_clipped():
    """A rate near 0 read with few shots can come out negative; it is not clipped."""
    noisy = shot_noise(np.full(10_000, 0.01), 1, np.random.default_rng(0))
    assert noisy.min() < 0 and noisy.max() > 0.1


def test_fit_draws_stream_0_and_the_other_calls_stream_1(monkeypatch):
    seen = []
    original = QuantumReservoirRegressor._with_feature_shots

    def spy(self, feats, stream):
        seen.append(stream)
        return original(self, feats, stream)

    monkeypatch.setattr(QuantumReservoirRegressor, "_with_feature_shots", spy)
    model = QuantumReservoirRegressor(
        BLOCKS, features=WeakReadout(np.pi / 2, np.pi / 2), feature_shots=10**4
    )
    model.fit(SERIES, TARGET)
    assert seen == [0]
    model.predict(SERIES)
    assert seen == [0, 1]


@pytest.mark.parametrize(
    "phi, axis", [(0.0, "y"), (np.pi, "y"), (np.pi, "x"), (2.2, "x")]
)
@pytest.mark.parametrize("kind", ["aer", "pennylane-mixed"])
def test_the_gates_after_a_click_in_a_replayed_window(phi, axis, kind):
    """No gate at phi = 0 and a CNOT at phi = pi are the same channel as the
    controlled rotation, also where the ancillas of the older steps are never reset
    (fresh qubits on Aer's statevector) and where a channel resets them
    (default.mixed): against the steps read on the Kraus route."""
    U = ising_unitary(4, 1, 3.0)
    if kind == "aer":
        pytest.importorskip("qiskit_aer")
        from eigenkit.configs import QiskitAerConfig

        provider = QiskitAerConfig()
    else:
        pytest.importorskip("pennylane")
        from eigenkit.configs import PennyLaneConfig

        provider = PennyLaneConfig(device_name="default.mixed")
    kwargs = dict(theta=1.3, phi=phi, axis=axis, qubits=(0, 2), measurement_bases=("Y",))
    got = run(
        on_provider(U, provider),
        WeakReadout(**kwargs),
        INPUTS[:3],
        policy=Rolling(window=2, input_reset=True),
    )
    np.testing.assert_allclose(
        got, window_reference(U, INPUTS[:3], 2, **kwargs), atol=1e-12
    )
