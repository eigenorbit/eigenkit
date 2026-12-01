"""References and helpers shared by the reservoir tests."""

from __future__ import annotations

import numpy as np

from eigenkit.core.blocks import assemble
from eigenkit.core.circuit import Circuit


def unitary(*blocks) -> np.ndarray:
    """The dense unitary of blocks in sequence, qubit 0 the most significant bit."""
    spec = assemble(list(blocks))
    d = 2**spec.n_qubits
    states = Circuit(spec, None, "numpy").statevector(
        np.zeros(0), np.zeros((d, 0)), initial_state=np.eye(d)
    )
    return np.asarray(states).T


def reverse_qubits(matrix: np.ndarray) -> np.ndarray:
    """The matrix with the order of its qubits reversed, between Qiskit's bit order
    (qubit 0 the least significant bit) and eigenkit's (the most significant one)."""
    n = int(np.log2(len(matrix)))
    tensor = matrix.reshape((2,) * (2 * n))
    order = [*range(n - 1, -1, -1), *range(2 * n - 1, n - 1, -1)]
    return tensor.transpose(order).reshape(2**n, 2**n)


def phase_distance(A: np.ndarray, B: np.ndarray) -> float:
    k = np.argmax(np.abs(B))
    phase = A.flat[k] / B.flat[k]
    return np.abs(A - phase / abs(phase) * B).max()


def pauli(n_qubits: int, paulis: dict[int, str]) -> np.ndarray:
    matrices = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1.0, -1.0]),
    }
    out = np.eye(1)
    for q in range(n_qubits):
        out = np.kron(out, matrices[paulis.get(q, "I")])
    return out


def random_unitary(n_qubits: int, rng) -> np.ndarray:
    d = 2**n_qubits
    q, _ = np.linalg.qr(rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))
    return q


def input_reset_reference(U, inputs, n_hidden, observables) -> np.ndarray:
    """The input-reset map, step by step.

    `rho -> U (|e(x)><e(x)| (x) Tr_in rho) U^dagger`, with the input qubits first, as
    in eigenkit's qubit order, starting from `|0...0>`. The features of step `t` are
    `Tr(O rho)` after `U` has acted. `inputs` has shape `(T, n_in)`, or `(T,)` for
    one input qubit, and `e(x)` is the product of `RY(x_k)` rotations of `|0>`.
    """
    inputs = np.asarray(inputs, dtype=np.float64).reshape(len(inputs), -1)
    d_in = 2 ** inputs.shape[1]
    d_h = 2**n_hidden
    hidden = np.zeros((d_h, d_h))
    hidden[0, 0] = 1.0
    features = []
    for x in inputs:
        psi = np.ones(1)
        for angle in x:
            psi = np.kron(psi, [np.cos(angle / 2), np.sin(angle / 2)])
        rho = U @ np.kron(np.outer(psi, psi), hidden) @ U.conj().T
        features.append([np.trace(op @ rho).real for op in observables])
        hidden = np.einsum("ibic->bc", rho.reshape(d_in, d_h, d_in, d_h))
    return np.array(features)
