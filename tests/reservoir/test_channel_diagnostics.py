"""The Pauli transfer matrix, the descriptors read from it, and the purity and echo
distance of a weak readout.

The references are the definitions written out in this file (Pauli strings built by
Kronecker products, traces taken one by one), closed forms, and the reference arrays
made by a separate implementation (see `weak_readout_reference.py`; the tests that
read them skip without them).
"""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pytest
from weak_readout_reference import (
    CASES,
    I2,
    INPUTS,
    TO_Z,
    X,
    Y,
    Z,
    arrays,
    find,
    kron,
    needs_reference,
    on,
)

from eigenkit import AngleEncoding
from eigenkit.core import assemble
from eigenkit.core.blocks import QubitUnitary
from eigenkit.core.circuit import Circuit
from eigenkit.reservoir import (
    WeakReadout,
    echo_state_distance,
    non_unitality,
    operator_transport,
    pauli_spreading,
    pauli_transfer_matrix,
    purity_trace,
)


SIGMA = [I2, X, Y, Z]


def ptm_by_definition(channel, n):
    """R_ij = 2^-n Tr[P_i E(P_j)], string j = the base-4 digits of j, qubit 0 first."""
    strings = [
        kron(*[SIGMA[a] for a in digits])
        for digits in itertools.product(range(4), repeat=n)
    ]
    return np.array(
        [[np.trace(Pi @ channel(Pj)).real / 2**n for Pj in strings] for Pi in strings]
    )


def kraus_map(kraus):
    return lambda m: sum(K @ m @ K.conj().T for K in kraus)


def product_map(kraus, n):
    """The one-qubit channel `kraus` on every qubit of n."""
    lifted = [[on(K, q, n) for K in kraus] for q in range(n)]
    return lambda m: reduce(
        lambda r, ops: sum(K @ r @ K.conj().T for K in ops), lifted, m
    )


def random_kraus(n, k, seed):
    """k Kraus operators of a random channel on n qubits, from an isometry."""
    rng = np.random.default_rng(seed)
    d = 2**n
    A = rng.normal(size=(k * d, d)) + 1j * rng.normal(size=(k * d, d))
    Q, _ = np.linalg.qr(A)
    return list(Q.reshape(k, d, d))


# --------------------------------------------------------------------------- #
# The Pauli transfer matrix
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [1, 2, 3])
def test_ptm_of_kraus_operators_is_the_definition(n):
    kraus = random_kraus(n, 3, seed=n)
    np.testing.assert_allclose(
        pauli_transfer_matrix(kraus), ptm_by_definition(kraus_map(kraus), n), atol=1e-13
    )


def test_ptm_of_a_function_is_the_definition():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U, _ = np.linalg.qr(A)
    unitary = kraus_map([U])
    np.testing.assert_allclose(
        pauli_transfer_matrix(unitary, n_qubits=2),
        ptm_by_definition(unitary, 2),
        atol=1e-13,
    )


def test_ptm_numbers_the_strings_with_qubit_0_first():
    # X on qubit 0 of 2 flips the sign of the strings whose first letter is Y or Z.
    R = pauli_transfer_matrix([np.kron(X, I2)])
    signs = [1 if a in (0, 1) else -1 for a in range(4) for _ in range(4)]
    np.testing.assert_allclose(R, np.diag(signs), atol=1e-15)


def test_ptm_of_a_phase_flip_shrinks_x_and_y_by_1_minus_2p():
    p = 0.3
    R = pauli_transfer_matrix([np.sqrt(1 - p) * I2, np.sqrt(p) * Z])
    np.testing.assert_allclose(R, np.diag([1, 1 - 2 * p, 1 - 2 * p, 1]), atol=1e-15)


def test_ptm_refuses_bad_channels():
    with pytest.raises(ValueError, match="n_qubits is needed"):
        pauli_transfer_matrix(lambda m: m)
    with pytest.raises(ValueError, match="qubits"):
        pauli_transfer_matrix([np.eye(3)])
    with pytest.raises(ValueError, match="qubits"):
        pauli_transfer_matrix([np.eye(4)], n_qubits=1)
    with pytest.raises(ValueError, match="n_qubits must be in"):
        pauli_transfer_matrix(lambda m: m, n_qubits=8)
    with pytest.raises(ValueError, match="Hermiticity"):
        pauli_transfer_matrix(lambda m: 1j * m, n_qubits=1)


@pytest.mark.parametrize(
    "ptm", [np.eye(3), np.eye(4)[:, :3], np.eye(8), np.zeros((4, 4, 1))]
)
def test_descriptors_refuse_a_matrix_of_the_wrong_shape(ptm):
    for descriptor in (pauli_spreading, operator_transport, non_unitality):
        with pytest.raises(ValueError, match="4\\*\\*n"):
            descriptor(ptm)


# --------------------------------------------------------------------------- #
# Against the reference arrays
# --------------------------------------------------------------------------- #
def readout_of(case):
    """The WeakReadout of a back-action given by theta, phi and the axis, or None."""
    phi, axis = {
        "dephasing": (0.0, "y"),
        "amplitude_damping": (np.pi, "y"),
        "reset_y": (case["phi"], "y"),
        "reset_x": (case["phi"], "x"),
    }.get(case["back_action"], (None, None))
    if phi is None:
        return None
    return WeakReadout(case["theta"], phi, axis, measurement_bases="Z")


@pytest.mark.parametrize("case", CASES["descriptor"], ids=lambda c: c["key"])
def test_descriptors_equal_the_reference(case):
    """The read of every qubit of 3, as the one-qubit Kraus operators of the
    reference applied qubit by qubit, and as the back-action of a WeakReadout."""
    n = case["n"]
    kraus = arrays(
        find(
            "kraus", back_action=case["back_action"], phi=case["phi"], theta=case["theta"]
        )
    )["kraus"]
    ref = arrays(case)
    maps = [product_map(list(kraus), n)]
    readout = readout_of(case)
    if readout is not None:
        maps.append(lambda m: readout.back_act(m[None], "Z")[0])
    for channel in maps:
        R = pauli_transfer_matrix(channel, n_qubits=n)
        if "ptm" in ref:
            np.testing.assert_allclose(R, ref["ptm"], rtol=0, atol=1e-14)
        assert pauli_spreading(R) == pytest.approx(float(ref["G_P"]), abs=1e-12)
        assert operator_transport(R) == pytest.approx(float(ref["transport"]), abs=1e-12)
        assert non_unitality(R) == pytest.approx(float(ref["non_unitality"]), abs=1e-12)


# --------------------------------------------------------------------------- #
# Closed forms
# --------------------------------------------------------------------------- #
def n_eff(w):
    w2 = np.asarray(w, dtype=float) ** 2
    return w2.sum() ** 2 / (w2**2).sum()


def gp_amplitude_damping(p):
    """One qubit: I -> I + p Z, Z -> (1 - p) Z, so G_P = (n_eff(1, p) - 1) / 4."""
    return p**2 / (2 * (1 + p**4))


def gp_tilted(p, phi):
    """One qubit, R_y(phi) after a click: I -> I + (p/2)[(1 - cos phi) Z - sin phi X],
    Z -> (1 - p sin^2(phi/2)) Z + (p/2) sin phi X; X and Y each go to one string."""
    columns = [
        [1.0, p / 2 * (1 - np.cos(phi)), p / 2 * np.sin(phi)],
        [1 - p * np.sin(phi / 2) ** 2, p / 2 * np.sin(phi)],
    ]
    return sum(n_eff(c) - 1 for c in columns) / 4


def meter_kraus(theta, phi, axis="y"):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    cp, sp = np.cos(phi / 2), np.sin(phi / 2)
    V = (
        np.array([[cp, -sp], [sp, cp]], dtype=complex)
        if axis == "y"
        else np.array([[cp, -1j * sp], [-1j * sp, cp]])
    )
    return [np.diag([1, c]).astype(complex), V @ np.diag([0, s])]


@pytest.mark.parametrize("theta", [np.pi / 5, np.pi / 2, 2.5, np.pi])
def test_gp_of_one_read_follows_the_closed_forms(theta):
    p = np.sin(theta / 2) ** 2
    R = pauli_transfer_matrix(meter_kraus(theta, np.pi))
    assert pauli_spreading(R) == pytest.approx(gp_amplitude_damping(p), abs=1e-12)
    for phi in (np.pi / 3, 1.0, 2.2):
        expected = gp_tilted(p, phi)
        for axis in ("y", "x"):
            R = pauli_transfer_matrix(meter_kraus(theta, phi, axis))
            assert pauli_spreading(R) == pytest.approx(expected, abs=1e-12)
    R = pauli_transfer_matrix(meter_kraus(theta, 0.0))
    assert pauli_spreading(R) == 0.0


@pytest.mark.parametrize("case", CASES["spreading_closed_form"], ids=lambda c: c["key"])
def test_reference_closed_forms_agree(case):
    ref = arrays(case)
    p, phi = case["p"], case["phi"]
    assert float(ref["gp_amplitude_damping"]) == pytest.approx(
        gp_amplitude_damping(p), abs=1e-14
    )
    assert float(ref["gp_tilted"]) == pytest.approx(gp_tilted(p, phi), abs=1e-14)
    theta = 2 * np.arcsin(np.sqrt(p))
    R = pauli_transfer_matrix(meter_kraus(theta, phi))
    assert pauli_spreading(R) == pytest.approx(float(ref["gp_tilted"]), abs=1e-12)


def test_dephasing_neither_spreads_nor_moves_nor_shifts():
    kraus = meter_kraus(np.pi / 2, 0.0)
    R = pauli_transfer_matrix(product_map(kraus, 3), n_qubits=3)
    assert pauli_spreading(R) == pytest.approx(0.0, abs=1e-15)
    assert operator_transport(R) == pytest.approx(0.0, abs=1e-15)
    assert non_unitality(R) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("phi", [np.pi, np.pi / 2])
def test_products_of_one_qubit_channels_move_no_operator(phi):
    R = pauli_transfer_matrix(product_map(meter_kraus(1.3, phi), 3), n_qubits=3)
    assert operator_transport(R) == pytest.approx(0.0, abs=1e-15)
    assert pauli_spreading(R) > 0


def test_swap_moves_the_strings_on_one_qubit():
    # 6 of the 15 strings act on one qubit and move to the other; 9 stay on both.
    swap = np.eye(4)[[0, 2, 1, 3]]
    R = pauli_transfer_matrix([swap])
    assert operator_transport(R) == pytest.approx(6 / 15, abs=1e-15)
    assert pauli_spreading(R) == pytest.approx(0.0, abs=1e-15)


def test_cnot_moves_four_strings_partly_off_their_qubits():
    """CNOT from qubit 0 to 1 maps XX -> XI, YX -> YI, ZZ -> IZ and ZY -> IY: the
    image leaves one of the two qubits. Every other string keeps its support (for
    example XI -> XX, IZ -> ZZ), so the transport is 4 / 15 although no image loses
    all of its support."""
    cnot = np.eye(4)[[0, 1, 3, 2]]
    R = pauli_transfer_matrix([cnot])
    assert operator_transport(R) == pytest.approx(4 / 15, abs=1e-15)


def test_unital_channels_have_no_non_unitality():
    p = 0.2
    depolarizing = [np.sqrt(1 - p) * I2] + [np.sqrt(p / 3) * P for P in (X, Y, Z)]
    for channel in (depolarizing, random_kraus(2, 1, seed=3)):
        assert non_unitality(pauli_transfer_matrix(channel)) == pytest.approx(
            0.0, abs=1e-14
        )


@pytest.mark.parametrize("n", [1, 2, 3])
def test_non_unitality_of_amplitude_damping(n):
    """E(I) = (I + p Z) on each qubit, so the norm over the other strings is
    sqrt((1 + p^2)^n - 1)."""
    theta = 1.1
    p = np.sin(theta / 2) ** 2
    R = pauli_transfer_matrix(product_map(meter_kraus(theta, np.pi), n), n_qubits=n)
    assert non_unitality(R) == pytest.approx(np.sqrt((1 + p**2) ** n - 1), abs=1e-14)


# --------------------------------------------------------------------------- #
# Purity and echo distance
# --------------------------------------------------------------------------- #
PURITY = CASES["purity"]


def reservoir(case):
    src = find(
        "ising_unitary",
        n=case["n"],
        seed=case["seed"],
        tau=case["tau"],
        couplings="all",
    )
    U = arrays(src)["U"]
    n = case["n"]
    spec = assemble(
        [
            AngleEncoding(1, "RY", angle="population"),
            QubitUnitary(U, wires=tuple(range(n))),
        ]
    )
    return Circuit(spec, None, "numpy")


def full_readout(case):
    phi = {"dephasing": 0.0, "amplitude_damping": np.pi}.get(
        case["back_action"], case["phi"]
    )
    return WeakReadout(case["theta"], phi)


@pytest.mark.parametrize("case", PURITY, ids=lambda c: c["key"])
def test_purity_trace_equals_the_reference(case):
    got = purity_trace(reservoir(case), INPUTS, full_readout(case))
    np.testing.assert_allclose(got, arrays(case)["purity"], rtol=0, atol=1e-12)


def test_purity_of_a_reservoir_that_never_mixes():
    """With the identity as the reservoir, qubit 1 stays in |0>. Read in Z, it stays
    |0> under amplitude damping and dephasing: purity 1. Read in X, it is |+> in the
    frame of the read, and each dephasing read shrinks its coherence by cos(theta/2),
    so after the read of step t its purity is (1 + cos^(2(t+1))(theta/2)) / 2."""
    spec = assemble(
        [
            AngleEncoding(1, "RY", angle="population"),
            QubitUnitary(np.eye(4), wires=(0, 1)),
        ]
    )
    circuit = Circuit(spec, None, "numpy")
    theta = 1.0
    for phi in (0.0, np.pi):
        got = purity_trace(
            circuit, INPUTS[:6], WeakReadout(theta, phi, measurement_bases="Z")
        )
        np.testing.assert_allclose(got, np.ones((1, 6)), atol=1e-14)
    got = purity_trace(
        circuit, INPUTS[:6], WeakReadout(theta, 0.0, measurement_bases="X")
    )
    c2 = np.cos(theta / 2) ** 2
    np.testing.assert_allclose(got[0], (1 + c2 ** np.arange(1, 7)) / 2, atol=1e-14)
    # Qubit 0 is reset after each read, so its purity is 1 too.
    got = purity_trace(circuit, INPUTS[:3], WeakReadout(1.0), qubits=[0])
    np.testing.assert_allclose(got, np.ones((3, 3)), atol=1e-14)


@pytest.mark.parametrize("case", PURITY, ids=lambda c: c["key"])
def test_echo_distance_equals_the_reference(case):
    """The reference draws its start states with numpy.random.default_rng(0), two
    per basis, in the frame rotated into the basis; here they are rotated back."""
    n, d = case["n"], 2 ** case["n"]
    rng = np.random.default_rng(0)
    states = np.empty((2, 3, d, d), dtype=complex)
    for b, basis in enumerate("ZXY"):
        R = kron(*[TO_Z[basis]] * n)
        for k in range(2):
            A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            rho = A @ A.conj().T / np.trace(A @ A.conj().T)
            states[k, b] = R.conj().T @ rho @ R
    got = echo_state_distance(reservoir(case), INPUTS, full_readout(case), states=states)
    np.testing.assert_allclose(got, arrays(case)["echo"], rtol=0, atol=1e-12)


@needs_reference
def test_echo_distance_draws_its_start_states_as_documented():
    case = PURITY[1]
    d = 2 ** case["n"]
    rng = np.random.default_rng(7)
    states = np.empty((2, 3, d, d), dtype=complex)
    for b in range(3):
        for k in range(2):
            A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            states[k, b] = A @ A.conj().T / np.trace(A @ A.conj().T)
    circuit, readout = reservoir(case), full_readout(case)
    np.testing.assert_array_equal(
        echo_state_distance(circuit, INPUTS[:10], readout, random_state=7),
        echo_state_distance(circuit, INPUTS[:10], readout, states=states),
    )


@needs_reference
def test_start_states_that_differ_on_the_input_qubit_give_no_distance():
    case = PURITY[0]
    d = 2 ** case["n"]
    a = np.zeros((d, d), dtype=complex)
    b = a.copy()
    a[0, 0] = 1  # |0000>
    b[d // 2, d // 2] = 1  # |1000>: only the input qubit differs
    states = np.stack([np.stack([a] * 3), np.stack([b] * 3)])
    got = echo_state_distance(
        reservoir(case), INPUTS[:5], full_readout(case), states=states
    )
    np.testing.assert_allclose(got, 0.0, atol=1e-15)


@needs_reference
def test_purity_and_echo_check_their_arguments():
    circuit = reservoir(PURITY[0])
    readout = WeakReadout(1.0)
    with pytest.raises(TypeError, match="WeakReadout"):
        purity_trace(circuit, INPUTS[:3], "probabilities")
    with pytest.raises(TypeError, match="WeakReadout"):
        echo_state_distance(circuit, INPUTS[:3], None)
    with pytest.raises(ValueError, match="qubits"):
        purity_trace(circuit, INPUTS[:3], readout, qubits=[4])
    with pytest.raises(ValueError, match="qubits"):
        purity_trace(circuit, INPUTS[:3], readout, qubits=[])
    with pytest.raises(ValueError, match="distinct"):
        purity_trace(circuit, INPUTS[:3], readout, qubits=[1, 1])
    with pytest.raises(TypeError, match="integers"):
        purity_trace(circuit, INPUTS[:3], readout, qubits=[1.5])
    with pytest.raises(ValueError, match="inputs"):
        purity_trace(circuit, np.zeros((1, 3, 1)), readout)
    with pytest.raises(ValueError, match="states"):
        echo_state_distance(circuit, INPUTS[:3], readout, states=np.zeros((2, 1, 16, 16)))
