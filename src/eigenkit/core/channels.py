r"""Quantum channels that a circuit applies at chosen places.

A channel is given by its Kraus operators \(K_i\), and it maps a density matrix as
\(\rho \to \sum_i K_i \rho K_i^\dagger\). The gate `"Channel"` of the IR holds them, and
[`KrausChannel`][eigenkit.core.blocks.KrausChannel] or
[`CircuitBuilder.channel`][eigenkit.core.builder.CircuitBuilder.channel] put it in a
circuit. Unlike a [`Noise`][eigenkit.core.noise.Noise], which acts after every gate,
the channel acts once, where it is placed.

`amplitude_damping`, `phase_damping` and `depolarizing` return the Kraus operators
of the channels of `Noise`, in the same conventions.

Example:
    ```python
    import numpy as np
    from eigenkit import Circuit, CircuitBuilder, Z
    from eigenkit.core.channels import amplitude_damping

    qc = CircuitBuilder(1)
    qc.x(0)
    qc.channel(amplitude_damping(0.25), 0)
    circuit = Circuit(qc.build(), [Z(0)], provider="numpy")
    print(circuit(np.empty(0), np.empty(0)))  # [-0.5]
    ```
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

from .ir import _array_to_data
from .noise import _amplitude_damping, _checked, _depolarizing, _phase_damping


__all__ = ["amplitude_damping", "depolarizing", "phase_damping"]

# The largest deviation of sum K^dag K from the identity that a channel may have,
# for 64-bit and for 32-bit operators.
_KRAUS_TOLERANCE = 1e-10
_KRAUS_TOLERANCE_32 = 1e-5


def _strength(p: float) -> float:
    """`p` as a float in [0, 1]."""
    if np.ndim(p) != 0:
        raise ValueError(f"p must be a number in [0, 1], got {p!r}")
    return _checked("p", p)


def _convention(convention: str) -> str:
    if convention not in ("aer", "kraus"):
        raise ValueError(
            f"unknown convention {convention!r}; choose from ('aer', 'kraus')"
        )
    return convention


def amplitude_damping(p: float) -> list[np.ndarray]:
    r"""Return the Kraus operators of amplitude damping on one qubit.

    The channel takes \(|1\rangle\) to \(|0\rangle\) with probability \(p\):
    \(K_0 = |0\rangle\langle 0| + \sqrt{1-p}\,|1\rangle\langle 1|\) and
    \(K_1 = \sqrt{p}\,|0\rangle\langle 1|\), as in
    [`Noise`][eigenkit.core.noise.Noise], where both conventions agree.

    Args:
        p (float): The probability of the decay, in \([0, 1]\).

    Returns:
        The two Kraus operators, complex \(2 \times 2\) matrices.

    Raises:
        ValueError: If `p` is not a number in \([0, 1]\).
    """
    return _amplitude_damping(_strength(p))


def phase_damping(
    p: float, convention: Literal["aer", "kraus"] = "aer"
) -> list[np.ndarray]:
    r"""Return the Kraus operators of phase damping on one qubit.

    With `"aer"`, the coherence \(\rho_{01}\) is multiplied by \(\sqrt{1-p}\), as in
    Qiskit Aer's `phase_damping_error`. With `"kraus"`, it is multiplied by \(1-p\),
    as in `Noise(convention="kraus")`. The populations do not change.

    Args:
        p (float): The strength, in \([0, 1]\).
        convention (str): `"aer"` or `"kraus"`, as for `Noise`. Default: `"aer"`.

    Returns:
        The Kraus operators, complex \(2 \times 2\) matrices.

    Raises:
        ValueError: If `p` is not a number in \([0, 1]\) or the convention is unknown.
    """
    return _phase_damping(_strength(p), _convention(convention))


def depolarizing(
    p: float, n_qubits: int = 1, convention: Literal["aer", "kraus"] = "aer"
) -> list[np.ndarray]:
    r"""Return the Kraus operators of depolarizing noise on `n_qubits` qubits.

    With `"aer"`, the channel is \(\rho \to (1-p)\rho + p\,I/d\) for \(d = 2^n\), as in
    Qiskit Aer's `depolarizing_error`. With `"kraus"`, \(p\) is the probability that one
    of the \(4^n - 1\) Pauli errors happens, each with the same probability, as in
    Braket's `Depolarizing` and `TwoQubitDepolarizing`.

    Args:
        p (float): The strength, in \([0, 1]\).
        n_qubits (int): The number of qubits, `1` or `2`. Default: `1`.
        convention (str): `"aer"` or `"kraus"`, as for `Noise`. Default: `"aer"`.

    Returns:
        The \(4^n\) Kraus operators, complex \(2^n \times 2^n\) matrices.

    Raises:
        ValueError: If `p` is not a number in \([0, 1]\), `n_qubits` is not `1` or
            `2`, or the convention is unknown.
    """
    if n_qubits not in (1, 2):
        raise ValueError(f"n_qubits must be 1 or 2, got {n_qubits!r}")
    return _depolarizing(_strength(p), n_qubits, _convention(convention))


def _validate_kraus(kraus: object, n_wires: int, context: str) -> tuple:
    r"""Check `kraus` and return it as `Gate.data` for a channel on `n_wires` qubits.

    Args:
        kraus: A sequence of \(2^n \times 2^n\) matrices for \(n\) = `n_wires`, or one
            3-D array of them.
        n_wires (int): The number of qubits the channel acts on.
        context (str): The name used in the error messages.

    Returns:
        One nested tuple of complex numbers for each operator.

    Raises:
        ValueError: If `kraus` is empty, not numeric, not finite, of the wrong shape,
            or not trace preserving: \(\max |\sum_i K_i^\dagger K_i - I|\) above
            \(10^{-10}\), or \(10^{-5}\) for 32-bit operators.
    """
    try:
        given = np.asarray(kraus)
        operators = given.astype(np.complex128)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{context}: kraus must be a sequence of numeric matrices"
        ) from exc
    dim = 2**n_wires
    if operators.ndim != 3 or operators.shape[1:] != (dim, dim):
        raise ValueError(
            f"{context}: expected a sequence of {dim}x{dim} matrices for {n_wires} "
            f"qubit(s), got an array of shape {operators.shape}"
        )
    if len(operators) == 0:
        raise ValueError(f"{context}: kraus must hold at least one operator")
    if not np.isfinite(operators).all():
        raise ValueError(f"{context}: the Kraus operators must be finite")
    total = np.einsum("kji,kjl->il", operators.conj(), operators)
    deviation = float(np.abs(total - np.eye(dim)).max())
    single = given.dtype in (np.float32, np.complex64)
    tolerance = _KRAUS_TOLERANCE_32 if single else _KRAUS_TOLERANCE
    if deviation > tolerance:
        raise ValueError(
            f"{context}: the Kraus operators are not trace preserving; "
            f"max |sum K^dag K - I| = {deviation:.3e} exceeds {tolerance:.0e}"
        )
    return tuple(_array_to_data(matrix) for matrix in operators)


def _kraus_arrays(data: Sequence) -> list[np.ndarray]:
    """The Kraus operators stored in the `data` of a `"Channel"` gate, as arrays."""
    return [np.asarray(matrix, dtype=np.complex128) for matrix in data]
