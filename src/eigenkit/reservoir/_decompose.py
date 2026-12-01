r"""Native-gate circuits for a one- or two-qubit unitary and for a diagonal unitary.

Each function returns a gate list `[(name, qubits, angle)]` with names `RX`, `RY`,
`RZ` and `CNOT` (the angle is `None` for `CNOT`), on local qubits `0..k-1` where
qubit 0 is the most significant bit of the matrix index, and the circuit equals
the input up to a global phase.

- `two_qubit_gates` follows the Cartan (KAK) decomposition in the magic basis
  (Kraus and Cirac, arXiv:quant-ph/0011050; Vatan and Williams,
  arXiv:quant-ph/0308006). With a vanishing canonical coordinate, as for a
  matchgate, the core is \(\mathrm{CNOT} (R_X \otimes R_Z) \mathrm{CNOT}\), two CNOT
  gates; otherwise it is the three-CNOT circuit of Vatan and Williams (Fig. 6).
- `one_qubit_gates` is the ZYZ Euler decomposition.
- `diagonal_gates` is the Walsh-function circuit of Welch et al. (arXiv:1306.3991):
  `2**k - 2` CNOT gates and `2**k - 1` RZ gates in Gray-code order.
"""

from __future__ import annotations

import numpy as np


_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1.0, -1.0]).astype(complex)
_PAULIS = (_X, _Y, _Z)
_MAGIC = np.array(
    [[1, 1j, 0, 0], [0, 0, 1j, 1], [0, 0, 1j, -1], [1, -1j, 0, 0]]
) / np.sqrt(2)
# <XX>, <YY>, <ZZ> of each magic vector: the eigenvalue phases are SIGN @ coordinates.
_SIGN = np.array(
    [[np.real(v.conj() @ np.kron(P, P) @ v) for P in _PAULIS] for v in _MAGIC.T]
)
_Gate = tuple[str, tuple[int, ...], "float | None"]
_ZERO = 1e-9  # a canonical coordinate below this is taken as zero (two CNOT gates)
# The mixes `Re S + c Im S` that give the eigenbasis of the symmetric unitary S, in the
# order tried. Two eigenphases p, q of S merge in the mix c when p + q = 2 arctan(c)
# (mod 2 pi). Four phases give six such sums, so at least one of seven mixes with
# arctan(c) spaced by pi / 7 separates all of them.
_MIXES = (0.6180339887, *np.tan(np.arctan(0.6180339887) + np.arange(1, 7) * np.pi / 7))
# The largest entry of P^T S P off the diagonal that is taken as zero; the circuit error
# is about a third of it.
_OFF_DIAGONAL = 1e-13


def _rx(t: float) -> np.ndarray:
    return np.cos(t / 2) * _I2 - 1j * np.sin(t / 2) * _X


def _rz(t: float) -> np.ndarray:
    return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])


def _euler(V: np.ndarray, q: int) -> list[_Gate]:
    r"""\(V = e^{ip} R_Z(a) R_Y(b) R_Z(c)\) as `RZ(c), RY(b), RZ(a)` in time order."""
    W = V * np.exp(-0.5j * np.angle(np.linalg.det(V)))
    b = 2 * np.arctan2(abs(W[1, 0]), abs(W[0, 0]))
    s_minus, s_plus = np.angle(W[1, 0]), np.angle(W[1, 1])
    a, c = s_minus + s_plus, s_plus - s_minus
    return [("RZ", (q,), c), ("RY", (q,), b), ("RZ", (q,), a)]


def _split(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""\(T = A \otimes B\) to `(A, B)`, the scalar going into `A`."""
    u, s, vh = np.linalg.svd(T.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4))
    return (u[:, 0] * np.sqrt(s[0])).reshape(2, 2), (vh[0] * np.sqrt(s[0])).reshape(2, 2)


def _kak(U: np.ndarray):
    r"""\(U = e^{ip} (A_1 \otimes A_2)
    \exp(i (c_0 X \otimes X + c_1 Y \otimes Y + c_2 Z \otimes Z)) (A_3 \otimes A_4)\)."""
    U4 = U * np.exp(-0.25j * np.angle(np.linalg.det(U)))
    UB = _MAGIC.conj().T @ U4 @ _MAGIC
    S = UB.T @ UB
    # Re S and Im S are symmetric and commute, so a generic combination shares their
    # eigenbasis.
    for c in _MIXES:
        _, P = np.linalg.eigh(S.real + c * S.imag)
        D = P.T @ S @ P
        if np.abs(D - np.diag(np.diag(D))).max() < _OFF_DIAGONAL:
            break
    else:
        raise ValueError("U must be unitary: U^T U has no real orthogonal eigenbasis")
    if np.linalg.det(P) < 0:
        P[:, 0] *= -1
    theta = np.angle(np.diag(D)) / 2
    # det U_B = 1 makes sum(theta) a multiple of pi; an odd multiple flips the sign of
    # K1's column 0.
    theta[0] -= np.pi * np.round(theta.sum() / np.pi)
    K1 = (UB @ P @ np.diag(np.exp(-1j * theta))).real
    A1, A2 = _split(_MAGIC @ K1 @ _MAGIC.conj().T)
    A3, A4 = _split(_MAGIC @ P.T @ _MAGIC.conj().T)
    return A1, A2, A3, A4, _SIGN.T @ theta / 4


def one_qubit_gates(U: np.ndarray) -> list[_Gate]:
    """Native gates `RZ, RY, RZ` for a 2 x 2 unitary, equal to it up to a global phase.

    Args:
        U (np.ndarray): The unitary.

    Returns:
        The gate list described in the module docstring.
    """
    return _euler(np.asarray(U, dtype=complex), 0)


def two_qubit_gates(U: np.ndarray) -> list[_Gate]:
    """Native gates for a 4 x 4 unitary, equal to it up to a global phase.

    Args:
        U (np.ndarray): The unitary; qubit 0 is the first tensor factor. A
            canonical coordinate below 1e-9 is taken as zero, so the circuit is
            exact to about that.

    Returns:
        The gate list described in the module docstring, with two CNOT gates
            when a canonical coordinate vanishes and three otherwise.

    Raises:
        ValueError: If the decomposition stops because `U` is not unitary to about
            1e-13.
    """
    A1, A2, A3, A4, c = _kak(np.asarray(U, dtype=complex))
    for j in range(3):  # exp(i m pi/2 PP) = (i PP)^m
        m = int(np.round(c[j] / (np.pi / 2)))
        c[j] -= m * np.pi / 2
        if m % 2:
            A1, A2 = A1 @ _PAULIS[j], A2 @ _PAULIS[j]
    zero = [j for j in range(3) if abs(c[j]) < _ZERO]
    if not zero:
        # exp(i(c0 XX + c1 YY + c2 ZZ)) up to a global phase.
        core = [
            ("RZ", (1,), -np.pi / 2),
            ("CNOT", (1, 0), None),
            ("RZ", (0,), np.pi / 2 - 2 * c[2]),
            ("RY", (1,), 2 * c[0] - np.pi / 2),
            ("CNOT", (0, 1), None),
            ("RY", (1,), np.pi / 2 - 2 * c[1]),
            ("CNOT", (1, 0), None),
            ("RZ", (0,), np.pi / 2),
        ]
        return _euler(A3, 0) + _euler(A4, 1) + core + _euler(A1, 0) + _euler(A2, 1)
    # A Clifford frame V on both qubits moves the vanishing coordinate to YY.
    V, (a, g) = {
        1: (_I2, (0, 2)),
        2: (_rx(np.pi / 2), (0, 1)),
        0: (_rz(np.pi / 2), (1, 2)),
    }[zero[0]]
    gates = (
        _euler(V @ A3, 0)
        + _euler(V @ A4, 1)
        + [
            ("CNOT", (0, 1), None),
            ("RX", (0,), -2 * c[a]),
            ("RZ", (1,), -2 * c[g]),
            ("CNOT", (0, 1), None),
        ]
    )
    return gates + _euler(A1 @ V.conj().T, 0) + _euler(A2 @ V.conj().T, 1)


def diagonal_gates(phases: np.ndarray) -> list[_Gate]:
    """Native gates for `diag(exp(i * phases))`, equal to it up to a global phase.

    Args:
        phases (np.ndarray): `2**k` phases; wire 0 is the most significant bit of
            the index.

    Returns:
        The gate list described in the module docstring.
    """
    from eigenkit.algorithms._hamiltonian_sim import _walsh_hadamard

    phases = np.asarray(phases, dtype=float)
    n = len(phases)
    k = n.bit_length() - 1
    # phi(x) = c_0 + sum_S c_S (-1)^parity_S(x) is the Walsh transform; (-1)^p = 1 - 2p
    # gives the RZ angles.
    theta = -2 / n * _walsh_hadamard(phases).real
    gates: list[_Gate] = []
    for i in range(1, n):
        subset = i ^ (i >> 1)
        top = subset.bit_length() - 1
        if i > 1:
            flipped = (i & -i).bit_length() - 1
            control = top - 1 if flipped == top else flipped
            gates.append(("CNOT", (k - 1 - control, k - 1 - top), None))
        gates.append(("RZ", (k - 1 - top,), theta[subset]))
    return gates
