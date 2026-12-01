"""Diagnostics of a reservoir: its memory, the providers that can run its circuit,
and the complexity of a random circuit family and of the features.

The memory checks take a function that maps input sequences to features, such as a
fitted estimator's feature map; the capacities take one too, or recorded features
with their inputs. The family metrics take the
outputs of many instances of a random circuit family, and the spectral metrics one
unitary. [`reservoir_report`][eigenkit.reservoir.reservoir_report] gathers them for
a fitted model in two pandas tables.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

from eigenkit.core.backends._sampling import plan_measurements
from eigenkit.core.backends.numpy_backend import NumpyConfig
from eigenkit.core.blocks import assemble
from eigenkit.core.builder import CircuitBuilder
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import (
    MULTI_FREQUENCY_GATES,
    CircuitSpec,
    InputRef,
    Scale,
    collect_input_dependencies,
)
from eigenkit.core.provider import Capabilities, resolve_provider, without_barriers

from ._channel_diagnostics import (  # noqa: F401  (part of this module's interface)
    echo_state_distance,
    non_unitality,
    operator_transport,
    pauli_spreading,
    pauli_transfer_matrix,
    purity_trace,
)
from .driver import (
    _carried_state,
    _check_carry_width,
    _lacks_statevector,
    _prepend,
    _replay_width,
    _spec_cost,
    _start_gates,
    provider_shots,
    with_transpiler_seed,
)
from .features import normalize_observables
from .policies import ReservoirState, Rolling
from .weak import WeakReadout


if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class MemoryCheck:
    """The outcome of a memory check.

    Attributes:
        passed: Whether the reservoir passed the check.
        difference: The largest absolute difference between the features of the
            two series at their last step.
    """

    passed: bool
    difference: float


def _series(inputs: np.ndarray) -> np.ndarray:
    inputs = np.asarray(inputs, dtype=np.float64)
    if inputs.ndim != 2:
        raise ValueError(f"inputs must have shape (T, F), got {inputs.shape}")
    return inputs


def _last_step_difference(features: Callable, a: np.ndarray, b: np.ndarray) -> float:
    out = np.asarray(features(np.stack([a, b])), dtype=np.float64)
    return float(np.max(np.abs(out[0, -1] - out[1, -1])))


def fading_memory(
    features: Callable[[np.ndarray], np.ndarray],
    inputs: np.ndarray,
    *,
    steps: int = 50,
    tolerance: float = 1e-3,
) -> MemoryCheck:
    """Check that the features forget the inputs that are more than `steps` back: two
    series that share only their last `steps` inputs give exact last-step features
    within `tolerance`.

    Args:
        features (Callable): A function from sequences `(B, T, F)` to features
            `(B, T, d)`.
        inputs (np.ndarray): An example series `(T, F)`, with `T` above `steps`.
        steps (int): The number of last inputs the two series share. Default: `50`.
        tolerance (float): The largest difference that counts as forgetting.
            Default: `1e-3`.

    Returns:
        The [`MemoryCheck`][eigenkit.reservoir.MemoryCheck].

    Raises:
        ValueError: If `inputs` is not `(T, F)`, `T` is not above `steps`, or the first
            `T - steps + 1` inputs are all equal.

    Example:
        ```python
        check = fading_memory(my_features, series, steps=30)
        ```
    """
    first = _series(inputs)
    if not 0 < steps < len(first):
        raise ValueError(
            f"steps must be between 1 and T - 1 = {len(first) - 1}, got {steps}"
        )
    second = first.copy()
    older = len(first) - steps
    second[:older] = first[1 : older + 1]
    if np.array_equal(second[:older], first[:older]):
        raise ValueError(
            "the first T - steps + 1 inputs must hold at least two different "
            "values, so that the two series differ"
        )
    difference = _last_step_difference(features, first, second)
    return MemoryCheck(passed=difference < tolerance, difference=difference)


def input_separability(
    features: Callable[[np.ndarray], np.ndarray],
    inputs: np.ndarray,
    *,
    tolerance: float = 1e-3,
) -> MemoryCheck:
    """Check that the features of the last step depend on the last input: two series
    that differ only there give exact last-step features more than `tolerance` apart.

    Args:
        features (Callable): A function from sequences `(B, T, F)` to features
            `(B, T, d)`.
        inputs (np.ndarray): An example series `(T, F)` with two different inputs.
        tolerance (float): The smallest difference that counts as separation.
            Default: `1e-3`.

    Returns:
        The [`MemoryCheck`][eigenkit.reservoir.MemoryCheck].

    Raises:
        ValueError: If `inputs` is not `(T, F)` or holds a single input value.

    Example:
        ```python
        check = input_separability(my_features, series)
        ```
    """
    first = _series(inputs)
    distance = np.abs(first - first[-1]).max(axis=1)
    if not distance.any():
        raise ValueError("inputs must hold at least two different input values")
    second = first.copy()
    second[-1] = first[np.argmax(distance)]
    difference = _last_step_difference(features, first, second)
    return MemoryCheck(passed=difference > tolerance, difference=difference)


_TRANSPILER_SEED = 42
_MAX_EXACT_QUBITS = 24
# A report runs a few thousand steps of a sequence, and one step of a density matrix
# takes 1 to 2 s at 10 qubits and about 30 s at 12 on NumPy (10 n gates): about an
# hour and about 18 hours.
_REPORT_DENSITY_QUBITS = 10


def _missing(spec: CircuitSpec, capabilities: Capabilities) -> list[str]:
    spec = without_barriers(spec, capabilities)  # a provider drops what it lacks
    gates = {gate.name for gate in spec.gates}
    adjoint_ok = capabilities.supported_adjoint_gates
    if adjoint_ok is None:
        adjoint_ok = capabilities.supported_gates
    missing = gates - capabilities.supported_gates
    missing |= {
        f"{gate.name} (adjoint)"
        for gate in spec.gates
        if gate.adjoint
        and gate.name in capabilities.supported_gates
        and gate.name not in adjoint_ok
    }
    if capabilities.max_qubits is not None and spec.n_qubits > capabilities.max_qubits:
        missing.add(f"{spec.n_qubits} qubits (max {capabilities.max_qubits})")
    return sorted(missing)


def _label(provider: Any) -> str:
    config = getattr(provider, "config", None)
    device = getattr(config, "backend_instance", None)
    return (
        getattr(device, "name", None)
        or getattr(config, "backend_name", None)
        or getattr(config, "quantum_computer", None)
        or getattr(config, "device_arn", None)
        or provider.name
    )


def _compile_error(exc: Exception) -> bool:
    # Qiskit's TranspilerError is matched by name: this package does not import Qiskit.
    return isinstance(exc, NotImplementedError) or any(
        cls.__name__ == "TranspilerError" for cls in type(exc).__mro__
    )


def _cost(spec: CircuitSpec, provider: Any) -> tuple:
    compiled = Circuit(spec, None, provider)
    try:
        found = compiled.resources()
    except NotImplementedError:
        return (*_spec_cost(spec), None)
    return (
        found["n_logical_qubits"],
        found["n_2q_gates"],
        found["depth"],
        found["estimated_success_probability"],
    )


def device_check(
    circuit: CircuitSpec | Sequence[Any],
    providers: Sequence[Any],
) -> "pd.DataFrame":
    """Check which providers can run a reservoir circuit, and what it costs on each:
    `gates` reads `"pass"`, `"missing: ..."` or `"cannot compile: ..."`, and a device
    gives the cost of one transpile.

    Args:
        circuit (CircuitSpec | Sequence): A `CircuitSpec` or a list of blocks.
        providers (Sequence): The providers to check, each as `Circuit` accepts it.

    Returns:
        A pandas `DataFrame` of `provider`, `gates`, `qubits`, `two_qubit_gates`,
            `depth` and `estimated_success`.

    Raises:
        KeyError: If a provider is not registered.
        ImportError: If pandas is not installed.
        Exception: Any error of a provider other than `NotImplementedError` or
            Qiskit's `TranspilerError`, which read as `"cannot compile: ..."`.

    Example:
        ```python
        from eigenkit.reservoir import RandomGates, device_check
        block = RandomGates.preset("G3", n_qubits=4, n_gates=20).sample()
        table = device_check([block], ["numpy"])
        ```
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required for device_check(). "
            "Install with: pip install eigenkit[benchmark]"
        ) from exc

    spec = circuit if isinstance(circuit, CircuitSpec) else assemble(circuit)
    rows = []
    for entry in providers:
        provider = with_transpiler_seed(resolve_provider(entry), _TRANSPILER_SEED)
        missing = _missing(spec, provider.capabilities)
        gates, cost = "pass", (None,) * 4
        if missing:
            gates = "missing: " + ", ".join(missing)
        else:
            try:
                cost = _cost(spec, provider)
            except Exception as exc:
                if not _compile_error(exc):
                    raise
                gates = f"cannot compile: {exc}"
        rows.append((_label(provider), gates, *cost))
    columns = ["provider", "gates", "qubits", "two_qubit_gates", "depth"]
    return pd.DataFrame(rows, columns=[*columns, "estimated_success"])


@dataclass(frozen=True, eq=False)
class Majorization:
    r"""The Lorenz-curve fluctuations of an ensemble and their gap to Haar.

    Attributes:
        std: The standard deviation over the instances of the sum of the \(k\)
            largest probabilities, for \(k = 1, \dots, D\).
        std_error: The bootstrap standard error of `std`.
        haar_std: The exact value of `std` for Haar-random states.
        gap: The largest absolute difference between `std` and `haar_std`. A finite
            Haar ensemble has a gap above zero too.
    """

    std: np.ndarray
    std_error: np.ndarray
    haar_std: np.ndarray
    gap: float


def _lorenz_curves(p: np.ndarray) -> np.ndarray:
    r"""The sums of the \(k\) largest probabilities of each row, for
    \(k = 1, \dots, D\)."""
    return np.cumsum(-np.sort(-p, axis=1), axis=1)


def _haar_lorenz_std(D: int) -> np.ndarray:
    # F(k) = sum_j min(j, k) / j q_j with q ~ Dirichlet(1, ..., 1); the sums over j
    # of the weights and their squares, in closed form.
    k = np.arange(1, D + 1)
    harmonic, squares = np.cumsum(1.0 / k), np.cumsum(1.0 / k**2)
    s1 = k * (1 + harmonic[-1] - harmonic)
    s2 = k + k**2 * (squares[-1] - squares)
    return np.sqrt(np.maximum(D * s2 - s1**2, 0.0) / (D**2 * (D + 1)))


def _lorenz_gap(std: np.ndarray) -> float:
    """The largest absolute difference between a fluctuation curve and Haar's."""
    return float(np.max(np.abs(std - _haar_lorenz_std(len(std)))))


def majorization(
    probabilities: np.ndarray, n_bootstrap: int = 200, random_state: int | None = 42
) -> Majorization:
    r"""Fluctuations of the Lorenz curves of an ensemble against the exact Haar
    value: the standard deviation over the instances of the sum of the \(k\) largest
    probabilities (Vallejos et al., arXiv:2102.09999, Fig. 3).

    Args:
        probabilities (np.ndarray): One output distribution per instance, `(M, D)`.
        n_bootstrap (int): The resamples of the instances for the error. Default: `200`.
        random_state (int | None): The seed of the resamples. Default: `42`.

    Returns:
        The [`Majorization`][eigenkit.reservoir.Majorization] of the ensemble.

    Raises:
        ValueError: If `probabilities` is not `(M, D)` with `M >= 2`, or `n_bootstrap`
            is below 2.

    Example:
        ```python
        import numpy as np
        from eigenkit.reservoir import majorization
        result = majorization(np.random.default_rng(0).dirichlet(np.ones(64), 500))
        ```
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or len(p) < 2:
        raise ValueError("probabilities must have shape (M, D) with M >= 2")
    if n_bootstrap < 2:
        raise ValueError(f"n_bootstrap must be at least 2, got {n_bootstrap}")
    curves = _lorenz_curves(p)
    rng = np.random.default_rng(random_state)
    resampled = [
        curves[rng.integers(len(p), size=len(p))].std(axis=0) for _ in range(n_bootstrap)
    ]
    std = curves.std(axis=0)
    return Majorization(
        std=std,
        std_error=np.std(resampled, axis=0),
        haar_std=_haar_lorenz_std(p.shape[1]),
        gap=_lorenz_gap(std),
    )


def _log_pk(x: np.ndarray, k: np.ndarray, D: int) -> np.ndarray:
    from scipy.special import betaln

    a = D - 2
    y = a * np.clip(x, 1e-300, 1 - 1e-300)
    return np.log(a) - betaln(k, D - k + 1) - k * y + (D - k) * np.log1p(-np.exp(-y))


def _lambda_haar(D: int, K: int, fidelity: float) -> float:
    from scipy.special import betaln, digamma

    k = np.arange(1, K + 1)
    lam = (
        np.log(D - 2)
        - betaln(k, D - k + 1)
        + k * (digamma(k) - digamma(D + 1))
        + (D - k) * (digamma(D - k + 1) - digamma(D + 1))
    )
    return float(np.sum(lam / k) - np.sum(1 / k) * np.log(fidelity))


def order_statistics_score(
    probabilities: np.ndarray, K: int = 4, fidelity: float = 1.0
) -> float:
    r"""Order-statistics gap of an ensemble: the score of its `K` largest probabilities
    against Haar order statistics, less the large-`D` Haar score (Domingo et al.,
    arXiv:2607.09445, Eqs. 3-5; `fidelity < 1`, Eqs. 8 and 10).

    Args:
        probabilities (np.ndarray): One output distribution per instance, `(M, D)`, or
            `(B, M, D)` for `B` measurement bases (Eq. 15).
        K (int): The number of largest probabilities scored. Default: `4`.
        fidelity (float): The fidelity of the channel, in \((0, 1]\). Default: `1.0`.

    Returns:
        The gap, averaged over the bases; `-inf` if, with `fidelity < 1`, a largest
            probability is outside \(((1 - f) / D, f + (1 - f) / D)\).

    Raises:
        ValueError: If the shape is not `(M, D)` or `(B, M, D)`, `fidelity` is outside
            \((0, 1]\), `D <= 2`, or `K` is not in `1..D`.

    Example:
        ```python
        import numpy as np
        from eigenkit.reservoir import order_statistics_score
        gap = order_statistics_score(np.random.default_rng(0).dirichlet(np.ones(64), 99))
        ```
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim not in (2, 3):
        raise ValueError("probabilities must have shape (M, D) or (B, M, D)")
    if p.ndim == 3:
        return float(np.mean([order_statistics_score(b, K, fidelity) for b in p]))
    D = p.shape[-1]
    if not 0 < fidelity <= 1:
        raise ValueError("fidelity must be in (0, 1]")
    if D <= 2 or not 1 <= K <= D:
        raise ValueError("need D > 2 and 1 <= K <= D")
    k = np.arange(1, K + 1)
    y = -np.sort(-p, axis=1)[:, :K]
    floor = (1 - fidelity) / D
    x = (y - floor) / fidelity
    with np.errstate(all="ignore"):
        terms = _log_pk(x, k, D) - np.log(fidelity)
        terms = np.where((y > floor) & ((fidelity == 1) | (x < 1)), terms, -np.inf) / k
    # A rank whose term is not finite drops out of the sum with every lower rank.
    used = np.cumprod(np.isfinite(terms), axis=1).astype(bool)
    scores = np.where(used, terms, 0.0).sum(axis=1)
    if fidelity < 1:
        scores[~used[:, 0]] = -np.inf
    return float(scores.mean() - _lambda_haar(D, K, fidelity))


def kl_expressibility(states: np.ndarray, n_bins: int = 75) -> float:
    r"""KL divergence of the pairwise state fidelities, binned on \([0, 1]\), from the
    Haar distribution (Sim et al., arXiv:1905.10876, Eq. 17). The finite number of pairs
    sets a floor on the value.

    Args:
        states (np.ndarray): One statevector per instance, `(M, D)` with `M >= 2`.
        n_bins (int): The number of bins. Default: `75`.

    Returns:
        The divergence in nats.

    Raises:
        ValueError: If `states` is not `(M, D)` with `M >= 2`.

    Example:
        ```python
        from scipy.stats import unitary_group
        from eigenkit.reservoir import kl_expressibility
        states = unitary_group.rvs(64, size=300, random_state=0)[:, :, 0]
        kl = kl_expressibility(states)
        ```
    """
    psi = np.asarray(states, dtype=np.complex128)
    if psi.ndim != 2 or len(psi) < 2:
        raise ValueError("states must have shape (M, D) with M >= 2")
    fidelities = (np.abs(psi.conj() @ psi.T) ** 2)[np.triu_indices(len(psi), k=1)]
    return _kl(fidelities, psi.shape[1], n_bins)


def _haar_fidelities(rng: np.random.Generator, m: int, D: int) -> np.ndarray:
    """The pairwise fidelities of `m` Haar states, from the Gram matrix of complex
    Gaussian vectors, summed over blocks of amplitudes to bound the memory."""
    gram = np.zeros((m, m), dtype=np.complex128)
    for start in range(0, D, 2**14):
        size = (m, min(2**14, D - start))
        z = rng.normal(size=size) + 1j * rng.normal(size=size)
        gram += z @ z.conj().T
    norms = gram.diagonal().real
    return (np.abs(gram) ** 2 / np.outer(norms, norms))[np.triu_indices(m, k=1)]


def _kl(fidelities: np.ndarray, D: int, n_bins: int = 75) -> float:
    fidelities = np.minimum(fidelities, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    p = np.histogram(fidelities, bins=edges)[0] / fidelities.size
    centres = (edges[:-1] + edges[1:]) / 2
    # The density (D - 1) (1 - F)^(D - 2) at the centres, in logs: it underflows
    # in every bin from about 17 qubits.
    log_q = (D - 2) * np.log1p(-centres)
    q = np.exp(log_q - log_q.max())
    q /= q.sum()
    seen = p > 0
    p, q = p + 1e-12, q + 1e-12
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p[seen] * np.log(p[seen] / q[seen])))


def _eigenphases(eigenvalues: np.ndarray) -> np.ndarray:
    # Eigenvalue -1 always at +pi: rounding would otherwise split a repeated -1
    # (common in Clifford circuits) between -pi and +pi.
    phases = np.angle(eigenvalues)
    phases[phases < -np.pi + 1e-9] += 2 * np.pi
    return phases


def level_spacing_ratio(unitary: np.ndarray) -> float:
    r"""Mean ratio of consecutive spacings of the eigenphases of a unitary (Atas et al.,
    arXiv:1212.5611): `0.386` for independent levels, about `0.53` for GOE-like
    unitaries and `0.60` for GUE-like ones, such as Haar-random unitaries.

    Args:
        unitary (np.ndarray): A unitary matrix of shape `(D, D)`.

    Returns:
        The mean of \(\min(r, 1 / r)\) over the raw spacings, or `nan` when at most
            one spacing above `1e-12` remains.

    Example:
        ```python
        from scipy.stats import unitary_group
        from eigenkit.reservoir import level_spacing_ratio
        r = level_spacing_ratio(unitary_group.rvs(64, random_state=0))
        ```
    """
    phases = np.sort(
        _eigenphases(np.linalg.eigvals(np.asarray(unitary, dtype=np.complex128)))
    )
    s = np.diff(phases)
    s = s[np.abs(s) > 1e-12]
    if len(s) < 2:
        return float("nan")
    r = s[1:] / s[:-1]
    return float(np.mean(np.minimum(r, 1 / r)))


def _lanczos(matrix: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lanczos with full re-orthogonalisation (two passes).

    Returns the diagonal `a` and the off-diagonal `b` (one entry shorter) of the
    tridiagonal form. It stops when the next norm is at most `1e-7`.
    """
    D = len(start)
    Q = np.zeros((D, D), dtype=np.complex128)
    Q[:, 0] = start / np.linalg.norm(start)
    a = [np.real(Q[:, 0].conj() @ matrix @ Q[:, 0])]
    b: list[float] = []
    for n in range(1, D):
        w = matrix @ Q[:, n - 1]
        for _ in range(2):
            w = w - Q[:, :n] @ (Q[:, :n].conj().T @ w)
        norm = np.linalg.norm(w)
        if norm <= 1e-7:
            break
        Q[:, n] = w / norm
        a.append(np.real(Q[:, n].conj() @ matrix @ Q[:, n]))
        b.append(norm)
    return np.array(a), np.array(b)


def krylov_complexity(unitary: np.ndarray, t_max: float | None = None) -> float:
    r"""Plateau of the Krylov complexity of a unitary from \(|0 \cdots 0\rangle\), with
    \(H = -i \log U\) evolved exactly in its Krylov basis (Domingo et al.,
    arXiv:2310.00790, Eqs. 1 and 11). Values compare at the same `t_max` and \(D\); Haar
    gives about 24.7 at \(D = 64\).

    Args:
        unitary (np.ndarray): A unitary matrix of shape `(D, D)`.
        t_max (float | None): The last time, or `None` for \(\max(200, 200 D / 64)\).
            Default: `None`.

    Returns:
        The mean complexity over the last 300 of 500 times in \([0, t_{\max}]\).

    Example:
        ```python
        from scipy.stats import unitary_group
        from eigenkit.reservoir import krylov_complexity
        c = krylov_complexity(unitary_group.rvs(64, random_state=0))
        ```
    """
    from scipy.linalg import eigh_tridiagonal, schur

    T, Z = schur(np.asarray(unitary, dtype=np.complex128), output="complex")
    generator = (Z * _eigenphases(np.diag(T))) @ Z.conj().T
    start = np.zeros(len(generator), dtype=np.complex128)
    start[0] = 1.0
    a, b = _lanczos(generator, start)
    energies, V = eigh_tridiagonal(a, b)
    if t_max is None:
        t_max = max(200.0, 200.0 * len(generator) / 64)
    t = np.linspace(0.0, t_max, 500)
    psi = (V * V[0]) @ np.exp(-1j * np.outer(energies, t))
    complexity = np.arange(len(a)) @ np.abs(psi) ** 2
    return float(complexity[-300:].mean())


def _pinv(M: np.ndarray) -> tuple[np.ndarray, int]:
    """Pseudo-inverse and rank of a covariance, without its round-off directions."""
    w, U = np.linalg.eigh(M)
    keep = w > 1e-12 * w.max()
    return (U[:, keep] / w[keep]) @ U[:, keep].T, int(keep.sum())


def _covariance(F: np.ndarray) -> np.ndarray:
    centred = F - F.mean(axis=0)
    return centred.T @ centred / len(F)


def _shot_covariance(p: np.ndarray) -> np.ndarray:
    """The covariance of the outcome of one shot, averaged over the rows of `p`."""
    return np.diag(p.mean(axis=0)) - p.T @ p / len(p)


def _resolvable(features: np.ndarray, noise: np.ndarray, shots: int) -> float:
    r"""Hu et al. (arXiv:2307.16083) Eq. 7, \(\mathrm{Tr}[(C + V / S)^+ C]\), with \(C\)
    the covariance of the rows of `features` and \(V\) the shot covariance of one row."""
    C = _covariance(features)
    return float(np.trace(_pinv(C + noise / shots)[0] @ C))


def effective_rank(features: np.ndarray, shots: int | None = None) -> float:
    """Number of feature directions that carry information about the input: the
    participation ratio of the centred features (Domingo et al., arXiv:2607.09445,
    Eq. 16), or with `shots` the resolvable capacity of Hu et al. (arXiv:2307.16083).

    Args:
        features (np.ndarray): The features `(N, K)`, one row per input after the
            washout; with `shots`, the counts of `K` outcomes, at least `10 K` rows.
        shots (int | None): The number of shots of each row, or `None`. Default: `None`.

    Returns:
        The rank, between `0` and `K`. With `shots`, an estimate from counts (Eq. 7,
            App. D), nearly unbiased from `10 K` rows, where it varies by about 0.5
            (0.85 at 2 shots) and can reach about -1 for a capacity near 0.

    Raises:
        ValueError: If `features` is not a matrix, `shots` is below 2, or with `shots`
            there are fewer than `10 K` rows or a row is not counts summing to `shots`.

    Example:
        ```python
        import numpy as np
        from eigenkit.reservoir import effective_rank
        rng = np.random.default_rng(0)
        counts = rng.multinomial(100, rng.dirichlet(np.ones(16), size=2000))
        rank = effective_rank(counts, shots=100)
        ```
    """
    F = np.asarray(features, dtype=np.float64)
    if F.ndim != 2:
        raise ValueError("features must have shape (N, K)")
    if shots is not None:
        if shots < 2:
            raise ValueError("shots must be at least 2")
        if len(F) < 10 * F.shape[1]:
            raise ValueError("with shots, features needs at least 10 K rows")
        if (F < 0).any() or (F != np.round(F)).any() or (F.sum(axis=1) != shots).any():
            raise ValueError(
                "with shots, every row of features must be counts summing to shots"
            )
        # The covariance of the frequencies is C + V/S already. V is unbiased with
        # S / (S - 1) (App. D), and (N - rank - 2) / N removes the bias of the
        # inverse of a sample covariance.
        p = F / shots
        inverse, rank = _pinv(_covariance(p))
        noise = np.trace(inverse @ _shot_covariance(p)) / (shots - 1)
        return float(rank - noise * (len(p) - rank - 2) / len(p))
    s = np.linalg.svd(F - F.mean(axis=0), compute_uv=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0
    return float(s.sum() ** 2 / (s**2).sum())


def _capacity_threshold(rank: int, length: int) -> float:
    from scipy.stats import chi2

    return 2.0 * chi2.isf(1e-4, rank) / length


def _check_inputs(
    u: np.ndarray, low: float, high: float, max_degree: int, max_delay: int
) -> None:
    r"""Raise unless `u` passes as i.i.d. uniform on `[low, high]`, each test at
    \(p = 10^{-6}\): Kolmogorov-Smirnov, the Legendre moments up to degree `2 max_degree`
    that the orthogonality of the targets rests on, and Ljung-Box over lags up to
    `max_delay` (at most `T / 20`, where its chi-squared law holds)."""
    from scipy.special import eval_legendre
    from scipy.stats import chi2, kstest

    problem = ""
    if not ((u >= low) & (u <= high)).all():
        problem = "some leave it or are not numbers"
    else:
        x = 2.0 * (u - low) / (high - low) - 1.0
        d = np.arange(1, 2 * max_degree + 1)
        z = np.sqrt(len(x) * (2 * d + 1)) * [eval_legendre(k, x).mean() for k in d]
        if (
            kstest(u, "uniform", args=(low, high - low)).pvalue < 1e-6
            or chi2.sf(z @ z, len(d)) < 1e-6
        ):
            problem = "they are not uniform"
        else:
            lags = np.arange(1, max(1, min(max_delay, len(u) // 20)) + 1)
            c = u - u.mean()
            r = np.array([c[k:] @ c[:-k] for k in lags]) / (c @ c)
            q = len(u) * (len(u) + 2) * np.sum(r**2 / (len(u) - lags))
            if chi2.sf(q, len(lags)) < 1e-6:
                problem = "they are correlated in time"
    if problem:
        raise ValueError(
            f"the capacities need inputs i.i.d. uniform on input_range = "
            f"{(low, high)}, and {problem}; pass a function of the inputs instead"
        )


def memory_capacity(
    features: Callable[[np.ndarray], np.ndarray] | np.ndarray,
    inputs: np.ndarray | None = None,
    *,
    input_range: tuple[float, float] = (-1.0, 1.0),
    max_delay: int = 20,
    n_steps: int = 1000,
    washout: int = 100,
    random_state: int | None = 42,
) -> float:
    """Linear memory capacity, with delays `0..max_delay`: the degree-1 entry of
    [`information_processing_capacity`][eigenkit.reservoir.information_processing_capacity].

    Args:
        features (Callable | np.ndarray): A function from inputs `(B, T, 1)` to features
            `(B, T, d)`, or features `(T, d)` recorded on `inputs`.
        inputs (np.ndarray | None): The inputs of recorded features. Default: `None`.
        input_range (tuple[float, float]): The interval of the inputs.
            Default: `(-1.0, 1.0)`.
        max_delay (int): The largest delay. Default: `20`.
        n_steps (int): For a function, the steps after the washout. Default: `1000`.
        washout (int): For a function, the first steps left out. Default: `100`.
        random_state (int | None): The seed of a function's inputs. Default: `42`.

    Returns:
        The memory capacity, between `0` and about the rank of the features.

    Raises:
        ValueError: As `information_processing_capacity`.

    Example:
        ```python
        import numpy as np
        from eigenkit.reservoir import memory_capacity
        mc = memory_capacity(lambda u: np.roll(u, 2, axis=1))  # u(t - 2): capacity 1
        ```
    """
    return float(
        information_processing_capacity(
            features,
            inputs,
            input_range=input_range,
            max_degree=1,
            max_delay=max_delay,
            n_steps=n_steps,
            washout=washout,
            random_state=random_state,
        )[0]
    )


def information_processing_capacity(
    features: Callable[[np.ndarray], np.ndarray] | np.ndarray,
    inputs: np.ndarray | None = None,
    *,
    input_range: tuple[float, float] = (-1.0, 1.0),
    max_degree: int = 3,
    max_delay: int = 10,
    n_steps: int = 1000,
    washout: int = 100,
    random_state: int | None = 42,
) -> np.ndarray:
    r"""Total capacity of the features to compute polynomials of the past inputs, by
    degree (Dambre et al., Sci. Rep. 2, 514, 2012; threshold of Supplement Sec. 3.2),
    for inputs that are independent and uniform on `input_range`. A function as `features`
    gets such inputs drawn from `random_state`.

    Args:
        features (Callable | np.ndarray): A function from inputs `(B, T, 1)` to features
            `(B, T, d)`, or features `(T, d)` recorded on `inputs`.
        inputs (np.ndarray | None): The inputs of recorded features. Default: `None`.
        input_range (tuple[float, float]): The interval of the inputs.
            Default: `(-1.0, 1.0)`.
        max_degree (int): The largest total degree of a target. Default: `3`.
        max_delay (int): The largest delay. Default: `10`.
        n_steps (int): For a function, the steps after the washout. Default: `1000`.
        washout (int): For a function, the first steps left out. Default: `100`.
        random_state (int | None): The seed of a function's inputs. Default: `42`.

    Returns:
        The total capacity of each degree `1..max_degree`, as an array. Directions of
            the features with a spread below `1e-12` count as constant.

    Raises:
        ValueError: If an argument is out of range, the shapes do not match, recorded
            inputs fail tests of uniformity and independence at \(p = 10^{-6}\), or the
            series is too short for a threshold below 1.

    Example:
        ```python
        import numpy as np
        from eigenkit.reservoir import information_processing_capacity
        ipc = information_processing_capacity(lambda u: np.roll(u, 1, axis=1) ** 2)
        ```
    """
    low, high = input_range
    if not low < high:
        raise ValueError(
            f"input_range must be (low, high) with low < high, got {input_range}"
        )
    if max_degree < 1 or max_delay < 0:
        raise ValueError("need max_degree >= 1 and max_delay >= 0")
    if callable(features):
        if inputs is not None:
            raise ValueError("a function of the inputs draws them; leave inputs out")
        if n_steps <= max_delay + 1:
            raise ValueError("need n_steps > max_delay + 1")
        u = np.random.default_rng(random_state).uniform(low, high, washout + n_steps)
        X = np.asarray(features(u[None, :, None]), dtype=np.float64)
        if X.ndim != 3 or X.shape[:2] != (1, len(u)):
            raise ValueError(
                f"features must return shape (1, {len(u)}, d), got {X.shape}"
            )
        X, u = X[0, washout:], u[washout:]
    else:
        X = np.asarray(features, dtype=np.float64)
        u = None if inputs is None else np.asarray(inputs, dtype=np.float64)
        if u is None or X.ndim != 2 or u.shape != (len(X),):
            raise ValueError("features must have shape (T, d) and inputs shape (T,)")
        if len(u) <= max_delay + 1:
            raise ValueError("need T > max_delay + 1")
        _check_inputs(u, low, high, max_degree, max_delay)
    if not np.isfinite(X).all():
        raise ValueError("the features must be finite numbers")
    u = 2.0 * (u - low) / (high - low) - 1.0

    rows = len(u) - max_delay
    Xc = X[max_delay:] - X[max_delay:].mean(axis=0)
    left, s, _ = np.linalg.svd(Xc, full_matrices=False)
    # A spread below 1e-12 is round-off, as in effective_rank; a tolerance relative to
    # the largest spread alone keeps it when every feature is zero up to round-off.
    rank = int(np.sum(s > max(s.max() * max(Xc.shape) * np.finfo(float).eps, 1e-12)))
    totals = np.zeros(max_degree)
    if rank == 0:
        return totals
    left = left[:, :rank]
    threshold = _capacity_threshold(rank, rows)
    if threshold >= 1:
        raise ValueError(
            f"{rows} steps give features of rank {rank} a threshold of "
            f"{threshold:.2f}, so every capacity would be zero; use at least "
            f"{max_delay + int(_capacity_threshold(X.shape[1], 1)) + 1} steps"
        )

    from scipy.special import eval_legendre

    legendre = {
        (d, i): np.sqrt(2 * d + 1) * eval_legendre(d, u[max_delay - i : len(u) - i])
        for d in range(1, max_degree + 1)
        for i in range(max_delay + 1)
    }
    for degree in range(1, max_degree + 1):
        for delays in combinations_with_replacement(range(max_delay + 1), degree):
            z = np.ones(rows)
            for i, d in Counter(delays).items():
                z = z * legendre[d, i]
            z = z - z.mean()
            capacity = np.sum((left.T @ z) ** 2) / np.sum(z**2)
            if capacity >= threshold:
                totals[degree - 1] += capacity
    return totals


def fourier_energy(features: np.ndarray) -> np.ndarray:
    r"""Energy \(\sqrt{\sum_k \lvert a_{m,k} \rvert^2}\) of the features at each integer
    frequency \(m\) of one scalar input, \(a\) the DFT of the rows over \(M\) (Xiong et
    al., arXiv:2312.15124, Eqs. 12-14); \(-m\) mirrors \(m\), so Parseval counts each
    \(0 < m < M / 2\) twice.

    Args:
        features (np.ndarray): The features `(M, K)` on `M` equal steps of one period.

    Returns:
        The energies of \(m = 0, \dots, \lfloor M / 2 \rfloor\), exact when the
            features hold frequencies up to \((M - 1) / 2\).

    Raises:
        ValueError: If `features` is not a matrix.

    Example:
        ```python
        import numpy as np
        from eigenkit.reservoir import fourier_energy
        x = 2 * np.pi * np.arange(7) / 7
        energy = fourier_energy(np.cos(x)[:, None] ** 3)  # frequencies 1 and 3
        ```
    """
    F = np.asarray(features, dtype=np.float64)
    if F.ndim != 2:
        raise ValueError("features must have shape (M, K)")
    a = np.fft.fft(F, axis=0) / len(F)
    return np.sqrt((np.abs(a[: len(F) // 2 + 1]) ** 2).sum(axis=1))


def _fixed_spec(block: Any) -> CircuitSpec:
    spec = assemble([block])
    if spec.n_weights or spec.n_inputs:
        raise ValueError(
            "a family instance must be a fixed circuit, without weights or inputs"
        )
    return spec


def _instance_state(block: Any) -> np.ndarray:
    spec = _fixed_spec(block)
    return np.asarray(Circuit(spec, None, "numpy").statevector(np.zeros(0), np.zeros(0)))


def _family_rows(family: Any, n_instances: int, random_state: int | None) -> list:
    draw = getattr(family, "sample", family)
    block = draw(0)
    dim = 2 ** _fixed_spec(block).n_qubits
    if n_instances * max(dim, n_instances) > 2**26:
        size = f"{n_instances} states of {dim} amplitudes are too many to compare"
        return [("family metrics", "n/a", size)]
    states = np.empty((n_instances, dim), dtype=np.complex128)
    states[0] = _instance_state(block)
    for i in range(1, n_instances):
        states[i] = _instance_state(draw(i))
    # Outcomes that no instance reaches (the odd parities of matchgates, say) are
    # left out, and the Haar references take the dimension that remains.
    reached = (np.abs(states) ** 2).max(axis=0) > 1e-20
    if not reached.all():
        states = states[:, reached]
    D = states.shape[1]
    if D < 2:
        return [("family metrics", "n/a", "every instance gives the same outcome")]
    kept = "" if D == dim else f" on {D} of {dim} outcomes"
    kl = kl_expressibility(states)
    probs = np.abs(states) ** 2
    del states
    found = majorization(probs, random_state=random_state)
    error = found.std_error[np.argmax(np.abs(found.std - found.haar_std))]
    sizes = [K for K in (4, 8) if K <= D]
    # Haar ensembles of the same size show what each metric reaches by chance.
    rng = np.random.default_rng(random_state)
    haar: dict[Any, list[float]] = {"gap": [], "kl": [], **{K: [] for K in sizes}}
    for _ in range(10):
        q = rng.dirichlet(np.ones(D), size=n_instances)
        haar["gap"].append(_lorenz_gap(_lorenz_curves(q).std(axis=0)))
        for K in sizes:
            haar[K].append(order_statistics_score(q, K))
        haar["kl"].append(_kl(_haar_fidelities(rng, n_instances, D), D))

    def spread(key: Any, form: str) -> str:
        return f"{np.mean(haar[key]):{form}} ± {np.std(haar[key]):.2g}"

    rows = [
        (
            "majorization gap",
            found.gap,
            f"± {error:.2g} (bootstrap); Haar {spread('gap', '.2g')} at this size{kept}",
        )
    ]
    rows += [
        (
            f"ORS gap, K = {K}",
            order_statistics_score(probs, K),
            f"Haar {spread(K, '+.2f')}{kept}",
        )
        for K in sizes
    ]
    rows.append(
        (
            "KL expressibility",
            kl,
            f"sampling floor {spread('kl', '.2g')}, from as many Haar states{kept}",
        )
    )
    return rows


def _reservoir_unitary(model: Any) -> np.ndarray | None:
    """The unitary of the model's blocks that read no input, with its weights."""
    n = model._circuit.spec.n_qubits
    blocks, weights, start = [], [], 0
    for block in model._blocks:
        block = block.to_block() if isinstance(block, CircuitBuilder) else block
        fragment = block.build(n)
        if fragment.n_inputs == 0:
            blocks.append(block)
            weights.append(model._weights[start : start + fragment.n_weights])
        start += fragment.n_weights
    if not blocks or n > 10:
        return None
    # The empty block keeps the width of the model, so blocks that fill the circuit
    # (such as Variational) are built as in the model and take the same weights.
    spec = assemble([*blocks, CircuitBuilder(n).to_block()])
    weights = np.concatenate(weights)
    states = Circuit(spec, None, "numpy").statevector(
        weights, np.zeros((2**n, 0)), initial_state=np.eye(2**n)
    )
    return np.asarray(states).T


def _spectral_rows(model: Any, random_state: int | None) -> list:
    from scipy.stats import unitary_group

    U = _reservoir_unitary(model)
    if U is None:
        return []
    rng = np.random.default_rng(random_state)
    haar = [unitary_group.rvs(len(U), random_state=rng) for _ in range(10)]
    haar_krylov = [krylov_complexity(h) for h in haar]
    return [
        (
            "level spacing ratio",
            level_spacing_ratio(U),
            "Poisson 0.386, GOE 0.53, GUE 0.60",
        ),
        (
            "Krylov complexity",
            krylov_complexity(U),
            f"Haar {np.mean(haar_krylov):.1f} ± {np.std(haar_krylov):.2g}",
        ),
    ]


def _resolvable_row(model: Any, twin: Any, X: np.ndarray, shots: int) -> tuple:
    r"""The resolvable rank of the model's features at its shots.

    The shots of one measurement group give two of its terms the covariance
    \(\langle P_a P_b \rangle - \langle P_a \rangle \langle P_b \rangle\), where
    \(P_a P_b\) is the Pauli of the group's basis on the qubits that only one of the two
    terms reads; groups and nodes are independent.
    """
    observables = twin._circuit.observables
    config = getattr(model._circuit.provider, "config", None)
    groups = plan_measurements(
        observables,
        twin._circuit.spec.n_qubits,
        group_commuting=getattr(config, "group_commuting", True),
    )
    labels: dict[str, int] = {}

    def column(basis: str, qubits: set) -> int:
        label = " ".join(f"{basis[q]}{q}" for q in sorted(qubits))
        return labels.setdefault(label, len(labels)) if label else -1

    plans = []
    for g in groups:
        single = [column(g.basis, set(t.qubits)) for t in g.terms]
        pairs = [
            [column(g.basis, set(a.qubits) ^ set(b.qubits)) for b in g.terms]
            for a in g.terms
        ]
        weights = np.zeros((len(observables), len(g.terms)))
        for i, t in enumerate(g.terms):
            weights[t.observable_index, i] += np.real(t.coeff)
        plans.append((np.array(single), np.array(pairs), weights))
    d = len(observables)
    n = getattr(model._policy, "virtual_nodes", 1)
    probe = copy.copy(twin)
    paulis = normalize_observables(list(labels))
    spec, numpy = twin._circuit.spec, twin._circuit.provider  # with the model's noise
    probe._circuit = Circuit(spec, [*observables, *paulis], numpy)
    values = probe._features(X)[:, model.washout :].reshape(-1, n, d + len(labels))
    # The column -1 is the identity, with the value 1.
    values = np.concatenate([values, np.ones((*values.shape[:2], 1))], axis=2)
    noise = np.zeros((n * d, n * d))
    for node in range(n):
        paulis = values[:, node, d:]
        block = noise[node * d : (node + 1) * d, node * d : (node + 1) * d]
        for single, pairs, weights in plans:
            mean = paulis[:, pairs].mean(axis=0)
            covariance = mean - paulis[:, single].T @ paulis[:, single] / len(paulis)
            block += weights @ covariance @ weights.T
    rank = _resolvable(values[:, :, :d].reshape(-1, n * d), noise, shots)
    reference = f"resolvable at the model's {shots} shots; at most {n * d}"
    return ("effective rank", rank, reference)


def _feature_rows(
    model: Any, twin: Any, X: np.ndarray, n_steps: int, random_state: int | None
) -> list:
    features = twin._features
    shots = provider_shots(model._circuit.provider)
    tolerance = 1e-3
    source = "exact"
    weak = isinstance(getattr(model, "features", None), WeakReadout)
    if shots is None or weak:
        F = features(X)
        d = F.shape[-1]
        rank = effective_rank(F[:, model.washout :].reshape(-1, d))
        if shots is None:
            rows = [("effective rank", rank, f"at most {d} ({source})")]
        else:
            # The click rates of a weak readout are read from its ancillas, not
            # from groups of Pauli terms, so the resolvable rank at the shots is
            # left out and the rank is that of the exact rates.
            source += (
                f"; the model's {shots} shots add about {1 / np.sqrt(shots):.2g} per "
                "feature"
            )
            reference = (
                f"at most {d} (exact click rates; the rank resolvable at the model's "
                f"{shots} shots is not computed for a weak readout)"
            )
            rows = [("effective rank", rank, reference)]
    else:
        d = len(twin._circuit.observables) * getattr(model._policy, "virtual_nodes", 1)
        source += (
            f"; the model's {shots} shots add about {1 / np.sqrt(shots):.2g} per feature"
        )
        rows = [_resolvable_row(model, twin, X, shots)]
    series = X[0]
    window = getattr(model._policy, "window", None)
    if window is not None:
        steps = max(1, window // 2)
    else:
        steps = min(50, max(1, (len(series) - 1) // 2))
    for name, check, effect in (
        (
            "fading memory",
            lambda: fading_memory(features, series, steps=steps, tolerance=tolerance),
            f"older inputs move the features by {{:.2g}} after {steps} "
            f"step{'s' * (steps != 1)}",
        ),
        (
            "input separability",
            lambda: input_separability(features, series, tolerance=tolerance),
            "the last input moves the features by {:.2g}",
        ),
    ):
        try:
            result = check()
        except ValueError as exc:
            rows.append((name, "n/a", f"the first series of X: {exc}"))
            continue
        rows.append(
            (
                name,
                "pass" if result.passed else "fail",
                f"{effect.format(result.difference)}; "
                f"tolerance {tolerance:.2g} ({source})",
            )
        )
    if X.shape[-1] == 1 and X.min() == X.max():
        rows.append(("memory capacity", "n/a", "X holds one value, so no input range"))
    elif X.shape[-1] == 1:
        try:
            ipc = information_processing_capacity(
                features,
                input_range=(float(X.min()), float(X.max())),
                max_degree=3,
                max_delay=20,
                n_steps=n_steps,
                washout=max(model.washout, 100),
                random_state=random_state,
            )
        except ValueError as exc:
            rows.append(("memory capacity", "n/a", str(exc)))
        else:
            rows.append(("memory capacity", ipc[0], f"delays 0 to 20; at most {d}"))
            rows += [
                (
                    f"IPC, degree {k}",
                    ipc[k - 1],
                    f"delays 0 to 20; all degrees at most {d}",
                )
                for k in (2, 3)
            ]
    return rows


def _input_scales(spec: CircuitSpec) -> list[float]:
    r"""The factors \(s\) of the input angles \(s x\), or none if an angle is another
    form.

    A gate in `MULTI_FREQUENCY_GATES` (a controlled rotation) gives the frequencies
    \(s / 2\) and \(s\), as two rotations of angle \(s x / 2\) do, so it adds \(s / 2\)
    twice.
    """
    scales = []
    for gate in spec.gates:
        for p in gate.params:
            if not collect_input_dependencies(p):
                continue
            if isinstance(p, InputRef):
                s = 1.0
            elif isinstance(p, Scale) and isinstance(p.expression, InputRef):
                s = abs(p.factor)
            else:
                return []
            scales += [s / 2] * 2 if gate.name in MULTI_FREQUENCY_GATES else [s]
    return scales


def _fourier_rows(twin: Any, X: np.ndarray, density: bool) -> list:
    """The Fourier row of `twin`, on density matrices with `density`."""
    spec = twin._circuit.spec
    scales = [s for s in _input_scales(spec) if s > 0]
    if spec.n_inputs != 1 or not scales or twin.features == "amplitudes":
        return []
    base = min(scales)
    if any(abs(s / base - round(s / base)) > 1e-9 for s in scales):
        return []
    top = round(sum(scales) / base)
    m = 2 * top + 1
    if m * (4 if density else 2) ** spec.n_qubits > 2**24:
        size = f"a grid of {m} points on {spec.n_qubits} qubits is too large"
        return [("Fourier energy", "n/a", size)]
    grid = 2 * np.pi / base * np.arange(m) / m
    if twin.scale_inputs:
        grid = twin._input_min + twin._input_span * grid
    twin._features(X[:1])
    end = twin._end_state
    twin._continuation = ReservoirState(
        vector=None if end.vector is None else np.repeat(end.vector, m, axis=0),
        history=None if end.history is None else np.repeat(end.history, m, axis=0),
    )
    features = twin._features(grid.reshape(m, 1, 1), continue_series=True)[:, 0]
    energy = fourier_energy(features)
    return [
        (
            "Fourier energy",
            tuple(float(e) for e in energy[1 : top + 1]),
            f"frequencies 1 to {top} of the newest input, after the first series of X",
        )
    ]


def reservoir_report(
    model: Any,
    X: np.ndarray,
    family: Any = None,
    providers: Sequence[Any] = (),
    n_instances: int = 200,
    n_steps: int = 1000,
    random_state: int | None = 42,
) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    r"""Report the diagnostics of a fitted reservoir model in two tables. The metrics,
    from a NumPy copy of the model, leave out rows that do not apply and read `"n/a"`
    where one cannot be computed.

    The copy has the model's `Noise` when its provider sets one, so the feature rows
    describe the model that runs; with shots, the model reads `X` and `Y` terms
    through rotation gates that carry the noise too, and the copy reads them exactly
    (see [`Noise`][eigenkit.core.noise.Noise]). With an input reset or noise the
    feature rows run on the NumPy density matrix, whose memory and time grow as
    \(4^n\) for \(n\) qubits: with the defaults, `X` of one series of 200 steps takes
    about 3 min at 8 qubits on one thread. Above 10 qubits on a density
    matrix, or 24 on a statevector, the feature rows read `"n/a"`.

    Args:
        model (QuantumReservoirRegressor | QuantumReservoirClassifier): The fitted
            model.
        X (np.ndarray): Input sequences `(B, T, F)`, `T` above the washout. For a
            model that reads the previous value, the values that its reservoir
            reads: the series `(B, T, k)`, or the drive and the series side by side,
            `(B, T, F + k)`.
        family (Any): A family, a function from a seed to a fixed block, or `None`.
            Default: `None`.
        providers (Sequence[Any]): The providers of the second table. Default: none.
        n_instances (int): The number of family instances, at least 2. Default: `200`.
        n_steps (int): The steps of the capacities, at least 22. Default: `1000`.
        random_state (int | None): The seed of the references and capacity inputs.
            Default: `42`.

    Returns:
        The metrics table, with `metric`, `value` and `reference`, and the
            [`device_check`][eigenkit.reservoir.device_check] table of the widest
            circuit that each provider runs over `X`, as `DataFrame`s. Where that
            circuit needs more qubits than the provider allows, `gates` reads
            `"too wide: ..."` with the reason that `fit` gives. With a finite
            `window`, fading memory looks `max(1, window // 2)` steps back: a window
            of 1 passes, a stateless window of 2 or more fails. Otherwise it looks
            half the first series back, at most 50 steps.

    Raises:
        ValueError: If the model is not fitted, `X` or a family instance is invalid,
            or `n_instances` or `n_steps` is too small.
        KeyError: If a provider is not registered.
        ImportError: If pandas is not installed.
        Exception: Any other error of a provider, before any metric is computed.

    Example:
        ```python
        metrics, providers = reservoir_report(model, X_train, family=family)
        ```
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required for reservoir_report(). "
            "Install with: pip install eigenkit[benchmark]"
        ) from exc

    if getattr(model, "_circuit", None) is None:
        raise ValueError("reservoir_report needs a fitted model; call fit first")
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"X must be 3-D (B, T, F), got ndim={X.ndim}")
    if X.shape[1] <= model.washout:
        raise ValueError(
            f"X needs more than washout = {model.washout} steps, got {X.shape[1]}"
        )
    if family is not None and n_instances < 2:
        raise ValueError(f"n_instances must be at least 2, got {n_instances}")
    if n_steps < 22:
        raise ValueError(f"n_steps must be at least 22, got {n_steps}")
    providers = [
        with_transpiler_seed(resolve_provider(p), model.random_state) for p in providers
    ]
    start = _start_gates(model._circuit.spec, model.start_state)
    policy, step = model._policy, model._circuit.spec
    spec = _prepend(step, start)

    def checked(provider):
        """The widest circuit that `provider` runs over `X`, or why `fit` refuses it:
        for `"rolling"`, the window, with a `Reset` where `provider` runs one, unless
        it carries the state."""
        if not isinstance(policy, Rolling) or _missing(step, provider.capabilities):
            return spec
        try:
            circuit = Circuit(step, None, provider)
        except Exception as exc:  # the table reads "cannot compile"
            if not _compile_error(exc):
                raise
            return spec
        carried = _carried_state(circuit, policy)
        weak = getattr(model, "features", None)
        weak = weak if isinstance(weak, WeakReadout) else None
        try:
            if weak is not None and carried != "density_matrix":
                # A weak readout without the carried density matrix replays its
                # ancilla circuit: the step and one ancilla per read qubit.
                n = step.n_qubits
                wide = weak.ancilla_circuit(circuit, weak.measurement_bases[0])
                ancillas = tuple(range(n, n + len(weak.read_qubits(n))))
                T = X.shape[1]
                return _replay_width(
                    wide, policy, min(policy.window or T, T), start, ancillas
                )
            if carried is None:
                T = X.shape[1]
                return _replay_width(circuit, policy, min(policy.window or T, T), start)
            _check_carry_width(circuit, carried == "density_matrix")
        except ValueError as exc:
            return f"too wide: {exc}"
        return spec

    empty = device_check(spec, [])
    tables = []
    for entry in providers:
        found = checked(entry)
        if isinstance(found, str):  # not compiled: the provider cannot hold it
            found = pd.DataFrame(
                [[_label(entry), found, *(None,) * 4]], columns=empty.columns
            )
        else:
            found = device_check(found, [entry])
        tables.append(found)
    table = pd.concat(tables, ignore_index=True) if tables else empty
    if not isinstance(policy, Rolling):
        table = table.astype(object)
        for row, entry in enumerate(providers):
            if table.loc[row, "gates"] != "pass":
                continue
            shots = provider_shots(entry) is not None
            if _lacks_statevector(None if shots else Circuit(spec, None, entry), policy):
                table.loc[row] = [
                    table.loc[row, "provider"],
                    f"needs a statevector (state_policy={model.state_policy!r})",
                    *(None,) * 4,
                ]
    rows = [] if family is None else _family_rows(family, n_instances, random_state)
    rows += _spectral_rows(model, random_state)
    noise = getattr(getattr(model._circuit.provider, "config", None), "noise", None)
    # NumPy runs the input reset as a Reset on the qubits of the step circuit. A Reset
    # (in a window of more than one input) or noise puts the run on the density matrix.
    width = step.n_qubits
    density = noise is not None or (
        isinstance(policy, Rolling) and policy.input_reset and policy.window != 1
    )
    if density and width > _REPORT_DENSITY_QUBITS:
        size = (
            f"a density matrix of {width} qubits (input reset or noise) is too slow "
            f"to simulate; the limit is {_REPORT_DENSITY_QUBITS}"
        )
        rows.append(("feature metrics", "n/a", size))
    elif width > _MAX_EXACT_QUBITS:
        size = f"{width} qubits are too many to simulate exactly"
        rows.append(("feature metrics", "n/a", size))
    else:
        twin = copy.copy(model)
        twin._circuit = Circuit(step, model._circuit.observables, NumpyConfig(noise))
        rows += _feature_rows(model, twin, X, n_steps, random_state)
        rows += _fourier_rows(twin, X, density)
    return pd.DataFrame(rows, columns=["metric", "value", "reference"]), table
