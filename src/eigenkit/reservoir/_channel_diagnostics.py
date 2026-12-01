r"""Diagnostics of a channel and of the state a weak readout carries.

A channel \(\mathcal{E}\) on \(n\) qubits is described by its Pauli transfer matrix
\(R_{ij} = 2^{-n} \operatorname{Tr}[P_i\, \mathcal{E}(P_j)]\), over the \(4^n\) Pauli
strings \(P_j\). [`pauli_spreading`][eigenkit.reservoir.pauli_spreading],
[`operator_transport`][eigenkit.reservoir.operator_transport] and
[`non_unitality`][eigenkit.reservoir.non_unitality] read it.
[`purity_trace`][eigenkit.reservoir.purity_trace] and
[`echo_state_distance`][eigenkit.reservoir.echo_state_distance] follow the density
matrix that a [`WeakReadout`][eigenkit.reservoir.WeakReadout] carries.
"""

from __future__ import annotations

import numbers
from typing import Callable, Sequence

import numpy as np

from eigenkit.core.circuit import Circuit

from ._records import _check_readout, _series
from .driver import _input_qubits, _measure, _reset_qubits
from .policies import ReservoirState, Rolling
from .weak import WeakReadout


#: The one-qubit Pauli matrices, in the order I, X, Y, Z.
_PAULIS = np.array(
    [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
    dtype=np.complex128,
)
#: The largest number of qubits of a Pauli transfer matrix: 4^7 = 16,384 strings.
_MAX_QUBITS = 7
#: The number of Pauli strings whose images are computed at once.
_CHUNK = 256
#: The largest imaginary part of a Pauli transfer matrix taken as round-off.
_IMAGINARY_TOLERANCE = 1e-10


def _pauli_strings(n: int, first: int, stop: int) -> np.ndarray:
    """The Pauli strings `first` to `stop - 1`, of shape `(stop - first, 2**n, 2**n)`."""
    index = np.arange(first, stop)
    digits = (index[:, None] // 4 ** np.arange(n - 1, -1, -1)) % 4
    out = np.ones((len(index), 1, 1), dtype=np.complex128)
    for k in range(n):
        factor = _PAULIS[digits[:, k]]
        out = np.einsum("bij,bkl->bikjl", out, factor).reshape(
            len(index), 2 * out.shape[1], 2 * out.shape[2]
        )
    return out


def _pauli_coefficients(M: np.ndarray, n: int) -> np.ndarray:
    r"""The coefficients \(2^{-n} \operatorname{Tr}[P_i M]\) of a batch of matrices
    `M`, of shape `(B, 2**n, 2**n)`, on every Pauli string: shape `(B, 4**n)`."""
    B = len(M)
    # Axes (b, r0, ..., r_{n-1}, c0, ..., c_{n-1}) to (b, r0, c0, r1, c1, ...).
    A = M.reshape((B,) + (2,) * (2 * n))
    A = A.transpose([0] + [a for k in range(n) for a in (1 + k, 1 + n + k)])
    A = A.reshape((B,) + (4,) * n)
    # Tr[sigma m] / 2 = sum_{r, c} sigma[c, r] m[r, c] / 2.
    T = 0.5 * _PAULIS.transpose(0, 2, 1).reshape(4, 4)
    for k in range(n):
        A = np.moveaxis(np.tensordot(A, T, axes=([1 + k], [1])), -1, 1 + k)
    return A.reshape(B, 4**n)


def pauli_transfer_matrix(
    channel: Callable[[np.ndarray], np.ndarray] | Sequence[np.ndarray],
    n_qubits: int | None = None,
) -> np.ndarray:
    r"""The Pauli transfer matrix \(R_{ij} = 2^{-n} \operatorname{Tr}[P_i\,
    \mathcal{E}(P_j)]\) of a channel on \(n\) qubits.

    The Pauli strings are numbered in base 4, with \(I, X, Y, Z\) the digits 0 to 3
    and qubit 0 the most significant digit, so that string \(j\) of 2 qubits is
    \(\sigma_{\lfloor j/4 \rfloor} \otimes \sigma_{j \bmod 4}\). Column \(j\) holds the
    image of \(P_j\), so \(R_{00} = 1\) for a trace-preserving channel.

    Args:
        channel (Callable | Sequence[np.ndarray]): The channel: its Kraus operators, each a \(2^n \times 2^n\) matrix
            with the first qubit the most significant bit, or a function that maps a
            \(2^n \times 2^n\) matrix to its image, linear and Hermiticity
            preserving, such as
            `lambda m: readout.back_act(m[None], "Z")[0]` for a
            [`WeakReadout`][eigenkit.reservoir.WeakReadout].
        n_qubits (int | None): The number of qubits, from 1 to 7; needed for a function and read
            from the Kraus operators otherwise. Default: `None`.

    Returns:
        The real matrix \(R\), of shape `(4**n, 4**n)`.

    Raises:
        ValueError: If the number of qubits is missing, out of range or does not fit
            the Kraus operators, or the matrix has an imaginary part above
            `1e-10`, which a Hermiticity-preserving map does not give.

    Example:
        ```python
        import numpy as np
        from eigenkit.reservoir import pauli_transfer_matrix

        p = 0.3  # phase flip with probability p
        R = pauli_transfer_matrix([np.sqrt(1 - p) * np.eye(2), np.sqrt(p) * np.diag([1, -1])])
        print(np.round(np.diag(R), 2))  # [1.  0.4 0.4 1. ]
        ```
    """
    if callable(channel):
        if n_qubits is None:
            raise ValueError("n_qubits is needed when the channel is a function")
        apply = channel
    else:
        kraus = np.asarray([np.asarray(K, dtype=np.complex128) for K in channel])
        if kraus.ndim != 3 or kraus.shape[1] != kraus.shape[2] or not len(kraus):
            raise ValueError("channel must be a function or square Kraus operators")
        n_kraus = int(np.log2(kraus.shape[1]))
        if 2**n_kraus != kraus.shape[1] or n_qubits not in (None, n_kraus):
            raise ValueError(
                f"Kraus operators of shape {kraus.shape[1:]} do not act on "
                f"{n_qubits if n_qubits is not None else 'a whole number of'} qubits"
            )
        n_qubits = n_kraus

        def apply(m):
            return np.einsum("kij,jl,kml->im", kraus, m, kraus.conj())

    if not 1 <= n_qubits <= _MAX_QUBITS:
        raise ValueError(f"n_qubits must be in [1, {_MAX_QUBITS}], got {n_qubits}")
    D = 4**n_qubits
    R = np.empty((D, D), dtype=np.complex128)
    for first in range(0, D, _CHUNK):
        stop = min(first + _CHUNK, D)
        images = np.stack(
            [np.asarray(apply(P)) for P in _pauli_strings(n_qubits, first, stop)]
        )
        R[:, first:stop] = _pauli_coefficients(images, n_qubits).T
    if np.abs(R.imag).max() > _IMAGINARY_TOLERANCE:
        raise ValueError(
            "the Pauli transfer matrix has an imaginary part; the channel does not "
            "preserve Hermiticity"
        )
    return R.real


def _check_ptm(ptm: np.ndarray) -> tuple[np.ndarray, int]:
    R = np.asarray(ptm, dtype=np.float64)
    n = int(round(np.log(R.shape[0]) / np.log(4))) if R.ndim == 2 and len(R) else 0
    if R.ndim != 2 or R.shape[0] != R.shape[1] or n < 1 or 4**n != R.shape[0]:
        raise ValueError(f"ptm must have shape (4**n, 4**n), got {R.shape}")
    return R, n


def pauli_spreading(ptm: np.ndarray, tol: float = 1e-14) -> float:
    r"""The average Pauli spreading \(G_P\) of a channel: how far it branches each
    Pauli string into several (Domingo et al., Phys. Rev. E 2023).

    With \(q_{i|j} = R_{ij}^2 / \sum_k R_{kj}^2\), the weight of string \(i\) in the
    image of string \(j\),

    \[
    G_P = 4^{-n} \sum_j \Big( \frac{1}{\sum_i q_{i|j}^2} - 1 \Big),
    \]

    the effective number of strings in each image, less one, averaged over all
    \(4^n\) strings. A string whose image has a total weight below `tol` counts as 0.
    \(G_P = 0\) when every string goes to one string, as under dephasing and every
    unitary that permutes Pauli strings.

    Args:
        ptm (np.ndarray): The Pauli transfer matrix, of shape `(4**n, 4**n)`, from
            [`pauli_transfer_matrix`][eigenkit.reservoir.pauli_transfer_matrix].
        tol (float): The total weight below which an image counts as empty.
            Default: `1e-14`.

    Returns:
        \(G_P\), at least 0.

    Raises:
        ValueError: If `ptm` does not have shape `(4**n, 4**n)`.
    """
    R, _ = _check_ptm(ptm)
    W = R**2
    total = W.sum(axis=0)
    full = total > tol
    q = W[:, full] / total[full]
    return float((1.0 / (q**2).sum(axis=0) - 1.0).sum() / R.shape[1])


def operator_transport(ptm: np.ndarray, tol: float = 1e-14) -> float:
    r"""How much a channel moves operators off the qubits they act on.

    For each Pauli string \(j\) other than the identity, the fraction of the weight
    \(R_{ij}^2\) of its image on strings \(i\) whose support does not cover that of
    \(j\): the operator has left at least one of its qubits. The fractions are
    averaged over the strings whose image has a total weight of at least `tol`.
    It is 0 for every product of one-qubit channels.

    Args:
        ptm (np.ndarray): The Pauli transfer matrix, of shape `(4**n, 4**n)`.
        tol (float): The total weight below which an image is left out. Default:
            `1e-14`.

    Returns:
        The mean fraction, in \([0, 1]\); 0 when no image is left.

    Raises:
        ValueError: If `ptm` does not have shape `(4**n, 4**n)`.
    """
    R, n = _check_ptm(ptm)
    index = np.arange(4**n)
    digits = (index[:, None] // 4 ** np.arange(n - 1, -1, -1)) % 4
    support = (digits > 0) @ (1 << np.arange(n - 1, -1, -1))
    W = R**2
    fractions = []
    for j in range(1, 4**n):
        total = W[:, j].sum()
        if total < tol:
            continue
        off = (support & support[j]) != support[j]
        fractions.append(W[off, j].sum() / total)
    return float(np.mean(fractions)) if fractions else 0.0


def non_unitality(ptm: np.ndarray) -> float:
    r"""How far a channel moves the maximally mixed state:
    \(\lVert (R_{i0})_{i \ne 0} \rVert_2\), the norm of the Pauli coefficients of
    \(\mathcal{E}(I)\) other than the identity. It is 0 for a unital channel.

    Args:
        ptm (np.ndarray): The Pauli transfer matrix, of shape `(4**n, 4**n)`.

    Returns:
        The norm, at least 0.

    Raises:
        ValueError: If `ptm` does not have shape `(4**n, 4**n)`.
    """
    R, _ = _check_ptm(ptm)
    return float(np.linalg.norm(R[1:, 0]))


def _weak_run(
    circuit: Circuit,
    readout: WeakReadout,
    inputs: np.ndarray,
    initial: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Features and end states of `readout` over `inputs`, of shape
    `(B, T, n_inputs)`, from the density matrices `initial`, or from
    \(|0\cdots 0\rangle\) if it is `None`."""
    values, _, end = _measure(
        circuit,
        Rolling(input_reset=True),
        inputs,
        np.zeros(0),
        None if initial is None else ReservoirState(vector=initial),
        features=readout,
    )
    return values, end.vector


def purity_trace(
    circuit: Circuit,
    inputs: np.ndarray,
    readout: WeakReadout,
    qubits: Sequence[int] | None = None,
) -> np.ndarray:
    r"""The purity \(\operatorname{Tr}[\rho_q^2]\) of the qubits of a reservoir read by
    a weak readout, after the read of each step, averaged over the qubits.

    \(\rho_q\) is the reduced state of qubit \(q\) after the back-action of step
    \(t\) and the reset of the input qubit that follows it. The run starts with every
    qubit in \(\lvert 0 \rangle\) and resets the input qubit before each input, as
    [`measure_reservoir`][eigenkit.reservoir.measure_reservoir] does with
    `Rolling(input_reset=True)`; each measurement basis is its own run. A purity of
    1/2 is the maximally mixed qubit, 1 a pure one.

    Args:
        circuit (Circuit): The reservoir, on a provider that gives the density
            matrix.
        inputs (np.ndarray): One input series, of shape `(n_steps,)` or
            `(n_steps, n_inputs)`.
        readout (WeakReadout): The weak readout.
        qubits (Sequence[int] | None): The qubits whose purity is averaged.
            Default: `None`, the qubits that no input acts on (the memory of the
            reservoir).

    Returns:
        The mean purity for each measurement basis and step, of shape
            `(n_bases, n_steps)`.

    Raises:
        TypeError: If `readout` is not a `WeakReadout`, or `qubits` holds a
            non-integer.
        ValueError: If `inputs` has another shape, `qubits` is empty, repeats a
            qubit or is out of range, or the readout cannot run on `circuit`.
    """
    _check_readout(readout)
    x = _series(circuit, inputs, None)[0][None]
    n = circuit.spec.n_qubits
    if qubits is None:
        inputs_on = set(_input_qubits(circuit.spec))
        qubits = [q for q in range(n) if q not in inputs_on]
    if not all(
        isinstance(q, numbers.Integral) and not isinstance(q, bool) for q in qubits
    ):
        raise TypeError(f"qubits must be integers, got {qubits!r}")
    qubits = [int(q) for q in qubits]
    if (
        not qubits
        or min(qubits) < 0
        or max(qubits) >= n
        or len(set(qubits)) != len(qubits)
    ):
        raise ValueError(
            f"qubits must be a non-empty set of distinct qubits of range({n}), "
            f"got {qubits}"
        )
    out = np.empty((len(readout.measurement_bases), x.shape[1]))
    state = None
    for t in range(x.shape[1]):
        # The first step starts a new series from |0...0>; each later step
        # continues from the state that the step before left.
        _, state = _weak_run(circuit, readout, x[:, t : t + 1], state)
        for b, rho in enumerate(state[0]):
            out[b, t] = np.mean([_purity(rho, q, n) for q in qubits])
    return out


def _purity(rho: np.ndarray, q: int, n: int) -> float:
    r"""\(\operatorname{Tr}[\rho_q^2]\) of the reduced state of qubit `q` of `rho`."""
    r = rho.reshape(2**q, 2, 2 ** (n - q - 1), 2**q, 2, 2 ** (n - q - 1))
    red = np.einsum("aibajb->ij", r)
    return float(np.real(np.trace(red @ red)))


def echo_state_distance(
    circuit: Circuit,
    inputs: np.ndarray,
    readout: WeakReadout,
    states: np.ndarray | None = None,
    random_state: int | np.random.Generator | None = 0,
) -> np.ndarray:
    r"""The distance between the features of two runs of a weak readout that see the
    same inputs from two different start states.

    It falls to 0 when the reservoir forgets its start: the echo state property. At
    each step it is the largest absolute difference between the features of the two
    runs, over the features and the measurement bases. Each run resets the input
    qubit before it writes each input, the first one included, so the start states
    differ only on the other qubits.

    Args:
        circuit (Circuit): The reservoir, on a provider that gives the density
            matrix.
        inputs (np.ndarray): One input series, of shape `(n_steps,)` or
            `(n_steps, n_inputs)`.
        readout (WeakReadout): The weak readout.
        states (np.ndarray | None): The start density matrices of the two runs in each measurement
            basis, of shape `(2, n_bases, 2**n, 2**n)`. Default: `None`, random
            ones: for each basis in turn, two matrices \(A A^\dagger /
            \operatorname{Tr}[A A^\dagger]\) with \(A\) complex Gaussian (real and
            imaginary parts standard normal), drawn from
            `numpy.random.default_rng(random_state)`.
        random_state (int | np.random.Generator | None): The seed or generator of
            the random start states. Default: `0`.

    Returns:
        The distance at each step, of shape `(n_steps,)`.

    Raises:
        TypeError: If `readout` is not a `WeakReadout`.
        ValueError: If `inputs` or `states` has another shape, or the readout cannot
            run on `circuit`.
    """
    _check_readout(readout)
    series, _, reset = _series(circuit, inputs, None)
    x = series[None]
    d = 2**circuit.spec.n_qubits
    n_bases = len(readout.measurement_bases)
    if states is None:
        rng = np.random.default_rng(random_state)
        states = np.empty((2, n_bases, d, d), dtype=np.complex128)
        for b in range(n_bases):
            for k in range(2):
                A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
                rho = A @ A.conj().T
                states[k, b] = rho / np.trace(rho)
    states = np.asarray(states, dtype=np.complex128)
    if states.shape != (2, n_bases, d, d):
        raise ValueError(
            f"states must have shape (2, {n_bases}, {d}, {d}), got {states.shape}"
        )
    # The carried state of a step is the one after the reset of the input qubit, so
    # the start states are reset first, as the first step of a series resets them.
    states = _reset_qubits(states.reshape(-1, d, d), reset).reshape(states.shape)
    values, _ = _weak_run(circuit, readout, np.repeat(x, 2, axis=0), states)
    return np.abs(values[0] - values[1]).max(axis=1)
