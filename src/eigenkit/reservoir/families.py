"""Random reservoir families.

A family is a dataclass that holds the recipe of a random circuit. Its
`sample(random_state)` draws one instance with `np.random.default_rng(random_state)`
and returns a block on qubits `0..n_qubits-1`, which a model saves and loads like
any other block. Its gates are fixed, except for the input field of `FieldEncoding`.

| Family | Circuits |
|---|---|
| [`RandomGates`][eigenkit.reservoir.RandomGates] | G1, G2, G3, matchgates and pools of the user's choice |
| [`RandomHamiltonian`][eigenkit.reservoir.RandomHamiltonian] | the transverse-field Ising model and Hamiltonians of the user's choice |
| [`FieldEncoding`][eigenkit.reservoir.FieldEncoding] | a random Hamiltonian with a field that the input sets |
| [`RandomPhases`][eigenkit.reservoir.RandomPhases] | the diagonal families D2, D3 and Dn |
| [`RandomGraphPhases`][eigenkit.reservoir.RandomGraphPhases] | D2 on random graphs, with layers in `X`, `Y` or `Z` |
| [`RYRing`][eigenkit.reservoir.RYRing] | an `RY` layer and a ring of CNOT gates |
| [`RandomRotations`][eigenkit.reservoir.RandomRotations] | layers of random single-qubit rotations and CNOT gates |
| [`Haar`][eigenkit.reservoir.Haar] | a Haar-random unitary |

All families use the gates `H`, `X`, `RX`, `RY`, `RZ` and `CNOT`, which every
provider runs, except [`Haar`][eigenkit.reservoir.Haar] and the exact evolution of
[`RandomHamiltonian`][eigenkit.reservoir.RandomHamiltonian], which are dense
matrices for simulators.

Example:
    ```python
    from eigenkit.reservoir import RandomGates
    block = RandomGates.preset("G3", n_qubits=6, n_gates=150).sample(random_state=1)
    ```
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, fields
from typing import Any, Mapping, Sequence

import numpy as np

from eigenkit.core.blocks import (
    CustomBlock,
    QubitUnitary,
    TrotterBlock,
    _validate_unitary,
)
from eigenkit.core.builder import CircuitBuilder
from eigenkit.core.ir import Scale

from ._decompose import diagonal_gates, one_qubit_gates, two_qubit_gates


__all__ = [
    "RandomGates",
    "RandomHamiltonian",
    "FieldEncoding",
    "RandomPhases",
    "RandomGraphPhases",
    "RYRing",
    "RandomRotations",
    "Haar",
]

_NAMED = ("H", "X", "S", "T", "CNOT", "MG")
_PRESETS = {
    "G1": ("CNOT", "H", "X"),
    "G2": ("CNOT", "H", "S"),
    "G3": ("CNOT", "H", "T"),
    "MG": ("MG",),
}
_TWO_PI = 2 * math.pi


def _check_n_qubits(n_qubits: int, minimum: int = 1) -> None:
    if n_qubits < minimum:
        raise ValueError(f"n_qubits must be at least {minimum}, got {n_qubits}")


def _check_coupling(
    coupling: Sequence[tuple[int, int]] | None, n_qubits: int
) -> tuple[tuple[int, int], ...] | None:
    if coupling is None:
        return None
    edges = tuple((int(u), int(v)) for u, v in coupling)
    if not edges:
        raise ValueError("coupling must hold at least one pair, or be None")
    for u, v in edges:
        if u == v or not (0 <= u < n_qubits and 0 <= v < n_qubits):
            raise ValueError(
                f"coupling pair {(u, v)} must be two different qubits "
                f"between 0 and {n_qubits - 1}"
            )
    return edges


def _emit(qc: CircuitBuilder, gates: list, wires: Sequence[int]) -> None:
    """Add a gate list of `_decompose` to `qc`, local qubit `i` on `wires[i]`."""
    for name, qubits, angle in gates:
        if name == "CNOT":
            qc.cnot(wires[qubits[0]], wires[qubits[1]])
        else:
            getattr(qc, name.lower())(angle, wires[qubits[0]])


def _pool_gate(gate: Any) -> str | tuple:
    """A pool name, or a matrix checked as `QubitUnitary` checks it, as nested tuples."""
    if isinstance(gate, str):
        if gate in _NAMED:
            return gate
    else:
        n_wires = {(2, 2): 1, (4, 4): 2}.get(np.shape(gate))
        if n_wires:
            data = _validate_unitary(gate, n_wires, "RandomGates")
            if np.isfinite(np.asarray(data, dtype=complex)).all():
                return data
    raise ValueError(
        f"a pool gate must be one of {_NAMED} or a unitary of shape (2, 2) or "
        f"(4, 4), got {gate!r}"
    )


def _native_gates(matrix: tuple) -> list:
    """Native gates of a pool matrix, taken as its nearest unitary: the `QubitUnitary`
    check lets a matrix in single precision or a list deviate from one by about 1e-5."""
    u, _, vh = np.linalg.svd(np.asarray(matrix, dtype=complex))
    return (one_qubit_gates if len(matrix) == 2 else two_qubit_gates)(u @ vh)


def _arity(gate: str | tuple) -> int:
    if isinstance(gate, str):
        return 2 if gate in ("CNOT", "MG") else 1
    return 2 if len(gate) == 4 else 1


def _matchgate(rng: np.random.Generator) -> np.ndarray:
    r"""A matchgate \(G(A, B)\) with \(A\), \(B\) Haar on \(\mathrm{U}(2)\) and
    \(\det B = \det A\), for wires `(q1, q2)` as Qiskit applies it to `[q1, q2]`: \(B\)
    acts on \(|10\rangle\), \(|01\rangle\)."""
    from scipy.stats import unitary_group

    A = unitary_group.rvs(2, random_state=rng)
    B = unitary_group.rvs(2, random_state=rng)
    B = B / np.sqrt(np.linalg.det(B)) * np.sqrt(np.linalg.det(A))
    G = np.zeros((4, 4), dtype=complex)
    G[np.ix_([0, 3], [0, 3])] = A
    G[np.ix_([2, 1], [2, 1])] = B
    return G


def _build_gates(n_qubits: int, gates: Sequence[tuple]) -> CustomBlock:
    """Build a block from `(gate, wires)`, `gate` a pool name or a native gate list."""
    qc = CircuitBuilder(n_qubits)
    for gate, wires in gates:
        if not isinstance(gate, str):
            _emit(qc, gate, wires)
        elif gate == "H":
            qc.h(*wires)
        elif gate == "X":
            qc.x(*wires)
        elif gate == "S":
            qc.rz(math.pi / 2, *wires)
        elif gate == "T":
            qc.rz(math.pi / 4, *wires)
        else:
            qc.cnot(*wires)
    return qc.to_block()


def _build_hamiltonian(
    n_qubits: int,
    terms: Sequence[tuple[float, str]],
    time: float,
    steps: int | None,
    order: int,
):
    r"""Build \(\exp(-i H t)\) for \(H = \sum c P\), from `(c, pauli_string)` terms."""
    if steps is None:
        from scipy.linalg import expm

        from eigenkit.algorithms._hamiltonian_sim import pauli_string_matrix

        H = sum(c * pauli_string_matrix(label) for c, label in terms)
        return QubitUnitary(expm(-1j * time * H), wires=tuple(range(n_qubits)))
    # TrotterBlock builds exp(+iAt), so the coefficients are negated.
    return TrotterBlock(
        pauli_terms=tuple((-c, label) for c, label in terms),
        time=time,
        steps=steps,
        order=order,
    )


def _build_phases(
    n_qubits: int, groups: Sequence[Sequence[int]], phases: np.ndarray
) -> CustomBlock:
    r"""Build H layer, one diagonal `exp(i phases[g])` on each group, H layer.

    `group[0]` is the least significant bit of the index into `phases[g]`, as in
    Qiskit's `UnitaryGate(diag)` on the group.
    """
    qc = CircuitBuilder(n_qubits)
    for q in range(n_qubits):
        qc.h(q)
    for group, phi in zip(groups, phases):
        _emit(qc, diagonal_gates(phi), group[::-1])
    for q in range(n_qubits):
        qc.h(q)
    return qc.to_block()


def _build_graph_phases(n_qubits: int, layers: Sequence[tuple]) -> CustomBlock:
    """Build layers `(basis, phases_1q, edges, phases_2q)`, each between two H layers."""
    qc = CircuitBuilder(n_qubits)
    for basis, phi_1q, edges, phi_2q in layers:
        for q in range(n_qubits):
            qc.h(q)
        rotate = {"X": qc.rx, "Y": qc.ry, "Z": qc.rz}[basis]
        for q in range(n_qubits):
            rotate(2 * phi_1q[q], q)
        for (u, v), phi in zip(edges, phi_2q):
            qc.pauli_exponential([(basis, u), (basis, v)], phi)
        for q in range(n_qubits):
            qc.h(q)
    return qc.to_block()


def _build_ry_ring(n_qubits: int, angles: np.ndarray) -> CustomBlock:
    qc = CircuitBuilder(n_qubits)
    for q in range(n_qubits):
        qc.ry(angles[q], q)
    for q in range(n_qubits):
        qc.cnot(q, (q + 1) % n_qubits)
    return qc.to_block()


def _build_rotations(n_qubits: int, angles: np.ndarray) -> CustomBlock:
    """Build layers from `angles[layer, qubit] = (theta, phi, lambda)`."""
    qc = CircuitBuilder(n_qubits)
    for layer in angles:
        for q, (theta, phi, lam) in enumerate(layer):
            qc.rz(lam, q)
            qc.ry(theta, q)
            qc.rz(phi, q)
        for q in range(n_qubits - 1):
            qc.cnot(q, q + 1)
    return qc.to_block()


@dataclass
class RandomGates:
    r"""Random circuits of `n_gates` gates, each drawn uniformly from a pool and placed
    on a uniform qubit or ordered pair `(q1, q2)` of distinct qubits.

    Args:
        gates: The pool: `"H"`, `"X"`, `"S"`, `"T"`, `"CNOT"` (control `q1`), `"MG"`, a
            random matchgate (Vallejos et al., arXiv:2102.09999), or a unitary of shape
            `(2, 2)` or `(4, 4)`, a \(4 \times 4\) one acting as
            `QubitUnitary(G, (q1, q2))`.
        n_gates: The number of gates drawn.
        n_qubits: The number of qubits.
        coupling: The pairs for the two-qubit gates, or `None` for every ordered pair.
            Default: `None`.

    Raises:
        ValueError: If the pool is empty, has an unknown gate or a matrix that is
            not finite or that [`QubitUnitary`][eigenkit.core.blocks.QubitUnitary]
            rejects, or another argument is invalid.

    Example:
        ```python
        from eigenkit.reservoir import RandomGates
        block = RandomGates(("CNOT", "H", "T"), n_gates=40, n_qubits=4).sample()
        ```
    """

    gates: Sequence[Any]
    n_gates: int
    n_qubits: int
    coupling: Sequence[tuple[int, int]] | None = None

    def __post_init__(self) -> None:
        self.gates = tuple(_pool_gate(g) for g in self.gates)
        if not self.gates:
            raise ValueError("gates must not be empty")
        if self.n_gates < 1:
            raise ValueError(f"n_gates must be at least 1, got {self.n_gates}")
        _check_n_qubits(self.n_qubits, max(_arity(g) for g in self.gates))
        self.coupling = _check_coupling(self.coupling, self.n_qubits)
        self._native = {g: _native_gates(g) for g in self.gates if not isinstance(g, str)}

    @classmethod
    def preset(
        cls,
        name: str,
        *,
        n_qubits: int,
        n_gates: int,
        coupling: Sequence[tuple[int, int]] | None = None,
    ) -> RandomGates:
        """Return G1 (`CNOT`, `H`, `X`), G2 (`CNOT`, `H`, `S`), G3 (`CNOT`, `H`, `T`)
        or MG (matchgates) of Vallejos et al. (arXiv:2102.09999).

        Args:
            name (str): `"G1"`, `"G2"`, `"G3"` or `"MG"`.
            n_qubits (int): The number of qubits.
            n_gates (int): The number of gates drawn.
            coupling (Sequence[tuple[int, int]] | None): The pairs for the
                two-qubit gates, or `None` for every ordered pair. Default: `None`.

        Returns:
            The family.

        Raises:
            ValueError: If `name` is not a preset.
        """
        if name not in _PRESETS:
            raise ValueError(f"name must be one of {tuple(_PRESETS)}, got {name!r}")
        return cls(_PRESETS[name], n_gates, n_qubits, coupling)

    def sample(self, random_state: int | None = 42) -> CustomBlock:
        """Draw one circuit.

        Args:
            random_state (int | None): The seed of the draw. Default: `42`.

        Returns:
            The circuit, as a [`CustomBlock`][eigenkit.core.blocks.CustomBlock].
        """
        rng = np.random.default_rng(random_state)
        drawn = []
        for _ in range(self.n_gates):
            gate = self.gates[rng.integers(len(self.gates))]
            if _arity(gate) == 1:
                wires = (int(rng.integers(self.n_qubits)),)
            elif self.coupling is None:
                wires = tuple(int(q) for q in rng.choice(self.n_qubits, 2, replace=False))
            else:
                wires = tuple(self.coupling[rng.integers(len(self.coupling))])
            if gate == "MG":
                gate = two_qubit_gates(_matchgate(rng))
            elif not isinstance(gate, str):
                gate = self._native[gate]
            drawn.append((gate, wires))
        return _build_gates(self.n_qubits, drawn)


def _is_pattern(key: Any) -> bool:
    return isinstance(key, str) and 1 <= len(key) <= 2 and set(key) <= set("XYZ")


def _is_pauli_string(key: Any, n_qubits: int) -> bool:
    return (
        isinstance(key, str)
        and len(key) == n_qubits
        and set(key) <= set("IXYZ")
        and key.strip("I") != ""
    )


def _valid_coefficient(spec: Any) -> bool:
    if hasattr(spec, "rvs"):
        return True
    values = np.asarray(spec)
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        return False
    return values.ndim == 0 or (values.shape == (2,) and values[0] <= values[1])


def _plain(spec: Any) -> Any:
    """A coefficient as a float, a `(low, high)` tuple of floats or a distribution, so
    that families built from equal arguments compare equal."""
    if hasattr(spec, "rvs"):
        return spec
    values = np.asarray(spec, dtype=float)
    return float(values) if values.ndim == 0 else (float(values[0]), float(values[1]))


def _spec_key(spec: Any) -> Any:
    """A coefficient as a value that compares as it draws: a frozen `scipy.stats`
    distribution by its name and parameters."""
    if hasattr(spec, "rvs"):
        return (spec.dist.name, spec.args, sorted(spec.kwds.items()))
    return spec


def _value_key(family: Any) -> list:
    """The fields of a family as values that compare as they draw: the terms in
    their order, which sets the order of the draws, and distributions by name and
    parameters."""
    key = []
    for f in fields(family):
        value = getattr(family, f.name)
        if isinstance(value, Mapping):
            key.append([(name, _spec_key(spec)) for name, spec in value.items()])
        else:
            key.append(_spec_key(value))
    return key


def _draw(
    spec: Any, size: int, rng: np.random.Generator, scale: float | None = None
) -> np.ndarray:
    """Draw `size` coefficients; with `scale`, a range `(low, high)` is drawn on
    `(low * scale, high * scale)` and a number or a distribution's draw is multiplied
    by `scale`."""
    if hasattr(spec, "rvs"):
        values = np.reshape(spec.rvs(size=size, random_state=rng), -1)
        return values if scale is None else values * scale
    if np.ndim(spec) == 0:
        return np.full(size, float(spec) if scale is None else float(spec) * scale)
    if scale is None:
        return rng.uniform(spec[0], spec[1], size=size)
    low, high = spec[0] * scale, spec[1] * scale
    if low > high:  # a negative scale reverses the interval
        low, high = high, low
    return rng.uniform(low, high, size=size)


def _check_terms(
    terms: Mapping[str, Any], n_qubits: int, coupling: Sequence[tuple[int, int]] | None
) -> tuple[dict, tuple[tuple[int, int], ...] | None]:
    """Check the terms and coupling of a Hamiltonian; return them in plain form."""
    _check_n_qubits(n_qubits)
    if not terms:
        raise ValueError("terms must not be empty")
    for key, spec in terms.items():
        if not (_is_pattern(key) or _is_pauli_string(key, n_qubits)):
            raise ValueError(
                f"a key must be one or two of X, Y, Z, or a Pauli string of "
                f"{n_qubits} letters from I, X, Y, Z, got {key!r}"
            )
        if not _valid_coefficient(spec):
            raise ValueError(
                f"coefficient of {key!r} must be a number, a (low, high) range "
                f"or a scipy.stats distribution, got {spec!r}"
            )
    edges = _check_coupling(coupling, n_qubits)
    if edges is None and n_qubits < 2:
        if any(_is_pattern(key) and len(key) == 2 for key in terms):
            raise ValueError("a two-letter pattern needs n_qubits of at least 2")
    return {key: _plain(spec) for key, spec in terms.items()}, edges


def _draw_terms(
    terms: Mapping[str, Any],
    n_qubits: int,
    coupling: Sequence[tuple[int, int]] | None,
    rng: np.random.Generator,
    scale: float | None = None,
) -> list[tuple[float, str]]:
    """Draw the `(coefficient, Pauli string)` terms, in the order of `terms`, each
    coefficient multiplied by `scale` as `_draw` does."""
    pairs = coupling or tuple(itertools.combinations(range(n_qubits), 2))
    drawn: list[tuple[float, str]] = []
    for key, spec in terms.items():
        labels = [key]
        if _is_pattern(key):
            sites = [(q,) for q in range(n_qubits)] if len(key) == 1 else pairs
            labels = []
            for site in sites:
                label = ["I"] * n_qubits
                for letter, q in zip(key, site):
                    label[q] = letter
                labels.append("".join(label))
            labels = list(dict.fromkeys(labels))
        values = _draw(spec, len(labels), rng, scale)
        drawn += [(float(c), label) for c, label in zip(values, labels)]
    return drawn


@dataclass
class RandomHamiltonian:
    r"""The evolution \(\exp(-i H t)\) under \(H = \sum_k c_k P_k\) with random
    coefficients, exact or in Trotter steps.

    Args:
        terms: Pauli terms and their coefficients. A key of one or two of `X`, `Y`, `Z`
            goes on every qubit or pair (\(i < j\), or `coupling`), once per distinct
            Pauli string; another key is a Pauli string of `n_qubits` letters. A
            coefficient is a finite number, a `(low, high)` range or a `scipy.stats`
            distribution, drawn per term in the order of `terms`.
        time: The evolution time \(t\).
        n_qubits: The number of qubits.
        steps: The Trotter steps, or `None` for the exact evolution. Default: `None`.
        order: The Trotter order, `1` or `2`. Default: `1`.
        coupling: The pairs of the two-letter keys, or `None` for all. Default: `None`.
        scale: A scale \(s\) drawn once per instance, before the terms, and given like
            a coefficient; or `None` for none. Every coefficient is then relative to
            it: a range `(low, high)` is drawn on \((s \cdot low, s \cdot high)\), the
            two ends swapped when \(s < 0\), and a number or a distribution's draw is
            multiplied by \(s\). Default: `None`.

    Raises:
        ValueError: If `terms` is empty or has an invalid key or coefficient, or
            another argument is invalid.

    Example:
        ```python
        from eigenkit.reservoir import RandomHamiltonian
        family = RandomHamiltonian({"ZZ": (-0.5, 0.5), "X": 0.1, "XYZI": 0.3}, 10.0, 4)
        block = family.sample(random_state=3)
        ```
    """

    terms: Mapping[str, Any]
    time: float
    n_qubits: int
    steps: int | None = None
    order: int = 1
    coupling: Sequence[tuple[int, int]] | None = None
    scale: Any = None

    def __post_init__(self) -> None:
        self.terms, self.coupling = _check_terms(self.terms, self.n_qubits, self.coupling)
        if self.steps is not None and self.steps < 1:
            raise ValueError(f"steps must be at least 1 or None, got {self.steps}")
        if self.order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, got {self.order}")
        if self.scale is not None:
            if not _valid_coefficient(self.scale):
                raise ValueError(
                    f"scale must be a number, a (low, high) range or a scipy.stats "
                    f"distribution, got {self.scale!r}"
                )
            self.scale = _plain(self.scale)

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return _value_key(self) == _value_key(other)

    @classmethod
    def preset(
        cls,
        name: str,
        n_qubits: int,
        steps: int | None = None,
        *,
        time: float | None = None,
        coupling: str | Sequence[tuple[int, int]] | None = None,
        order: int | None = None,
    ) -> RandomHamiltonian:
        r"""Return the transverse-field Ising model `"ising"` or `"ising_one_step"`.

        `"ising"`: `ZZ` uniform in \([-0.5, 0.5]\) on all pairs, `X` 0.1, time 10,
        exact (Domingo, arXiv:2310.07455, Eq. 5.4). `"ising_one_step"`: `ZZ` normal
        (0.75, 0.1), `X` normal (1.0, 0.1), time 10, one second-order Trotter step
        (Domingo et al., arXiv:2205.10107, Eq. 2).

        The exact `"ising"` is one dense matrix, a `QubitUnitary`, which some
        providers do not run (fake devices and other hardware among them). With
        `steps`, it is built from gates instead, as Trotter steps of the same
        Hamiltonian with the same draws, second order unless `order` says otherwise.
        This is an approximation: on a reservoir of 4 to 8 qubits, about 20
        second-order steps keep its features within `1e-2` of the exact evolution,
        with about 1,200 gates on 4 qubits and 4,300 on 8.

        Other laws are built with the class itself. For example, a hierarchical
        Ising law draws one scale \(J_s\) normal (0.75, 0.1) per instance, then
        `ZZ` uniform in \([-J_s/2, J_s/2]\) and `X` \(0.1 J_s\), which `scale`
        expresses:

        ```python
        from scipy.stats import norm
        from eigenkit.reservoir import RandomHamiltonian
        family = RandomHamiltonian({"ZZ": (-0.5, 0.5), "X": 0.1}, 3.0, 6, scale=norm(0.75, 0.1))
        ```

        Args:
            name (str): `"ising"` or `"ising_one_step"`.
            n_qubits (int): The number of qubits.
            steps (int | None): The number of Trotter steps of `"ising"`, or `None`
                for the exact evolution. `"ising_one_step"` takes `None` only.
                Default: `None`.
            time (float | None): The evolution time, or `None` for 10. Default:
                `None`.
            coupling (str | Sequence[tuple[int, int]] | None): The pairs of the `ZZ`
                terms, in the order they are drawn: `"all"` or `None` for every pair
                \(i < j\), `"chain"` for the nearest-neighbour chain
                \((0, 1), (1, 2), \ldots\), or a list of pairs. Default: `None`.
            order (int | None): The Trotter order, `1` or `2`, or `None` for the second.
                The exact evolution does not use it. Default: `None`.

        Returns:
            The family.

        Raises:
            ValueError: If `name` is not a preset, `steps` is given with
                `"ising_one_step"` or is below 1, or `coupling` or `order` is
                invalid.
        """
        if name not in ("ising", "ising_one_step"):
            raise ValueError(f"name must be 'ising' or 'ising_one_step', got {name!r}")
        if steps is not None and name == "ising_one_step":
            raise ValueError("'ising_one_step' is one Trotter step; it takes no steps")
        time = 10.0 if time is None else time
        if order is None:  # order 1, the dataclass default, for the exact evolution
            order = 1 if name == "ising" and steps is None else 2
        if isinstance(coupling, str):
            if coupling not in ("all", "chain"):
                raise ValueError(
                    f"coupling must be 'all', 'chain', a list of pairs or None, "
                    f"got {coupling!r}"
                )
            coupling = (
                None if coupling == "all" else [(i, i + 1) for i in range(n_qubits - 1)]
            )
        if name == "ising":
            terms = {"ZZ": (-0.5, 0.5), "X": 0.1}
            return cls(terms, time, n_qubits, steps, order, coupling)
        from scipy.stats import norm

        terms = {"ZZ": norm(0.75, 0.1), "X": norm(1.0, 0.1)}
        return cls(terms, time, n_qubits, 1, order, coupling)

    def sample(self, random_state: int | None = 42) -> QubitUnitary | TrotterBlock:
        """Draw one Hamiltonian and return its evolution.

        Args:
            random_state (int | None): The seed of the draw. Default: `42`.

        Returns:
            A [`QubitUnitary`][eigenkit.core.blocks.QubitUnitary] when `steps` is
                `None`, else a [`TrotterBlock`][eigenkit.core.blocks.TrotterBlock].
        """
        terms = self.hamiltonian_terms(random_state)
        return _build_hamiltonian(self.n_qubits, terms, self.time, self.steps, self.order)

    def hamiltonian_terms(self, random_state: int | None = 42) -> list[tuple[float, str]]:
        """Return the terms of the Hamiltonian that `sample(random_state)` evolves under.

        Args:
            random_state (int | None): The seed of the draw. Default: `42`.

        Returns:
            The `(coefficient, Pauli string)` pairs, in the order they are drawn,
                qubit 0 the first letter.
        """
        rng = np.random.default_rng(random_state)
        scale = None if self.scale is None else float(_draw(self.scale, 1, rng)[0])
        return _draw_terms(self.terms, self.n_qubits, self.coupling, rng, scale)


@dataclass
class FieldEncoding:
    r"""The evolution \(\exp(-i H(x) t)\) of \(H(x) = H_0 + \sum_q w_q x_{j(q)} P_q\) in
    Trotter steps: \(H_0\) drawn from `terms` as in `RandomHamiltonian`, \(P\) the Pauli
    of `axis`, and copy \(l\) of input \(j\) on qubit \(j \cdot \mathrm{copies} + l\).

    With `axis="Z"`, one qubit per input (`copies=1`, `n_qubits=in_features`) and an
    `"X"` term, it is the feature map of Simen et al. (arXiv:2508.20975, Eq. 1) at a
    constant schedule. The paper sets the couplings to the correlations of the
    features (Pauli-string keys of `terms` give them) and starts from
    \(|+ \cdots +\rangle\) (`H` gates before the block give it).

    Args:
        terms: The terms of \(H_0\), as for `RandomHamiltonian`.
        time: The evolution time \(t\).
        n_qubits: The number of qubits.
        steps: The number of Trotter steps.
        order: The Trotter order, `1` or `2`. Default: `1`.
        coupling: The pairs of the two-letter keys, or `None` for all. Default: `None`.
        in_features: The number of input features `F`. Default: `1`.
        copies: The number of qubits that read each input feature. Default: `1`.
        axis: The Pauli of the field, `"X"`, `"Y"` or `"Z"`. Default: `"Z"`.
        weights: The weight \(w_q\) of each qubit that reads an input, given like a
            coefficient in `terms` and drawn after them. Default: `1.0`.

    Raises:
        ValueError: If `terms` is empty or has an invalid key or coefficient,
            `coupling`, `n_qubits` or `weights` is invalid, `steps`, `in_features` or
            `copies` is below 1, `in_features * copies` is above `n_qubits`, `order`
            is not 1 or 2, or `axis` is not `"X"`, `"Y"` or `"Z"`.

    Example:
        ```python
        from eigenkit.reservoir import FieldEncoding

        family = FieldEncoding({"ZZ": (-0.5, 0.5), "X": -1.0}, 2.0, 4, 8, in_features=2)
        block = family.sample(random_state=3)
        ```
    """

    terms: Mapping[str, Any]
    time: float
    n_qubits: int
    steps: int
    order: int = 1
    coupling: Sequence[tuple[int, int]] | None = None
    in_features: int = 1
    copies: int = 1
    axis: str = "Z"
    weights: Any = 1.0

    def __post_init__(self) -> None:
        self.terms, self.coupling = _check_terms(self.terms, self.n_qubits, self.coupling)
        if not _valid_coefficient(self.weights):
            raise ValueError(
                f"weights must be a number, a (low, high) range or a scipy.stats "
                f"distribution, got {self.weights!r}"
            )
        self.weights = _plain(self.weights)
        if self.steps < 1:
            raise ValueError(f"steps must be at least 1, got {self.steps}")
        if self.order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, got {self.order}")
        if self.axis not in ("X", "Y", "Z"):
            raise ValueError(f"axis must be 'X', 'Y' or 'Z', got {self.axis!r}")
        if self.in_features < 1 or self.copies < 1:
            raise ValueError(
                f"in_features and copies must be at least 1, got "
                f"{self.in_features} and {self.copies}"
            )
        if self.in_features * self.copies > self.n_qubits:
            raise ValueError(
                f"in_features * copies = {self.in_features * self.copies} qubits "
                f"read an input, but n_qubits is {self.n_qubits}"
            )

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return _value_key(self) == _value_key(other)

    def sample(self, random_state: int | None = 42) -> CustomBlock:
        """Draw one Hamiltonian and return its input-dependent evolution.

        Args:
            random_state (int | None): The seed of the draw. Default: `42`.

        Returns:
            The circuit, as a [`CustomBlock`][eigenkit.core.blocks.CustomBlock].
        """
        rng = np.random.default_rng(random_state)
        constant = _draw_terms(self.terms, self.n_qubits, self.coupling, rng)
        n_field = self.in_features * self.copies
        field = _draw(self.weights, n_field, rng)
        qc = CircuitBuilder(self.n_qubits)
        inputs = qc.add_inputs(self.in_features)
        rotate = {"X": qc.rx, "Y": qc.ry, "Z": qc.rz}
        dt = self.time / self.steps / self.order

        # Each term is a function that adds exp(-i dt * term).
        def constant_term(coefficient: float, label: str):
            paulis = [(ch, q) for q, ch in enumerate(label) if ch != "I"]
            if len(paulis) == 1:
                (letter, q), angle = paulis[0], 2.0 * coefficient * dt
                return lambda: rotate[letter](angle, q)
            return lambda: qc.pauli_exponential(paulis, dt, coefficient)

        def field_term(q: int, weight: float):
            angle = Scale(inputs[q // self.copies], 2.0 * weight * dt)
            return lambda: rotate[self.axis](angle, q)

        step = [constant_term(c, label) for c, label in constant]
        step += [field_term(q, float(w)) for q, w in enumerate(field)]
        for _ in range(self.steps):
            for term in step:
                term()
            if self.order == 2:
                for term in reversed(step):
                    term()
        return qc.to_block()


@dataclass
class RandomPhases:
    r"""\(H^{\otimes n} D H^{\otimes n}\), with \(D\) a random diagonal gate on every `k`
    qubits (D2, D3, Dn).

    Every subset of `k` qubits gets a diagonal gate with \(2^k\) phases uniform in
    \([0, 2\pi)\) (Vallejos et al., arXiv:2102.09999): `k=2` is D2, `k=3` is D3 and
    `k=n_qubits` is Dn.

    Args:
        k: The number of qubits of each diagonal gate.
        n_qubits: The number of qubits.

    Raises:
        ValueError: If `k` is not between 1 and `n_qubits`.

    Example:
        ```python
        from eigenkit.reservoir import RandomPhases
        d3 = RandomPhases(k=3, n_qubits=5).sample(random_state=7)
        ```
    """

    k: int
    n_qubits: int

    def __post_init__(self) -> None:
        _check_n_qubits(self.n_qubits)
        if not 1 <= self.k <= self.n_qubits:
            raise ValueError(f"k must be between 1 and n_qubits, got {self.k}")

    def sample(self, random_state: int | None = 42) -> CustomBlock:
        """Draw one circuit.

        Args:
            random_state (int | None): The seed of the draw. Default: `42`.

        Returns:
            The circuit, as a [`CustomBlock`][eigenkit.core.blocks.CustomBlock].
        """
        rng = np.random.default_rng(random_state)
        groups = tuple(itertools.combinations(range(self.n_qubits), self.k))
        phases = rng.uniform(0, _TWO_PI, size=(len(groups), 2**self.k))
        return _build_phases(self.n_qubits, groups, phases)


@dataclass
class RandomGraphPhases:
    r"""Layers of `H`, \(\exp(-i \varphi P)\) on every qubit,
    \(\exp(-i \varphi P \otimes P)\) on every edge of an Erdős-Rényi graph and `H`, with
    \(\varphi\) uniform in \([0, 2\pi)\): D2, D2,XZ and D2,XZY of
    Domingo et al. (arXiv:2607.09445, Eq. 18).

    Args:
        n_qubits: The number of qubits.
        degree: The mean degree without `coupling`: each candidate edge is kept with
            probability `degree / (n_qubits - 1)`.
        bases: The letter \(P\) of each layer: `"Z"` is D2, `"ZX"` D2,XZ and `"YZX"`
            D2,XZY. Default: `"Z"`.
        coupling: The pairs that can be edges, or `None` for every pair.
            Default: `None`.

    Raises:
        ValueError: If `n_qubits` is below 2, `degree` is negative, `bases` is empty
            or has a letter other than `X`, `Y`, `Z`, or `coupling` has an invalid pair.

    Example:
        ```python
        from eigenkit.reservoir import RandomGraphPhases
        d2_xz = RandomGraphPhases(n_qubits=6, degree=2, bases="ZX").sample()
        ```
    """

    n_qubits: int
    degree: float
    bases: str = "Z"
    coupling: Sequence[tuple[int, int]] | None = None

    def __post_init__(self) -> None:
        _check_n_qubits(self.n_qubits, 2)
        if self.degree < 0:
            raise ValueError(f"degree must not be negative, got {self.degree}")
        if not self.bases or any(ch not in "XYZ" for ch in self.bases):
            raise ValueError(f"bases must be letters from X, Y, Z, got {self.bases!r}")
        coupling = _check_coupling(self.coupling, self.n_qubits)
        if coupling is not None:  # each pair once, in the given order
            coupling = tuple(dict.fromkeys((min(e), max(e)) for e in coupling))
        self.coupling = coupling

    def sample(self, random_state: int | None = 42) -> CustomBlock:
        """Draw one circuit.

        Args:
            random_state (int | None): The seed of the draw. Default: `42`.

        Returns:
            The circuit, as a [`CustomBlock`][eigenkit.core.blocks.CustomBlock].
        """
        rng = np.random.default_rng(random_state)
        pairs = self.coupling or tuple(itertools.combinations(range(self.n_qubits), 2))
        p = self.degree / (self.n_qubits - 1)
        layers = []
        for basis in self.bases:
            keep = rng.random(len(pairs)) < p
            edges = tuple(pair for pair, k in zip(pairs, keep) if k)
            phi_1q = rng.uniform(0, _TWO_PI, size=self.n_qubits)
            phi_2q = rng.uniform(0, _TWO_PI, size=max(len(edges), 1))
            layers.append((basis, phi_1q, edges, phi_2q))
        return _build_graph_phases(self.n_qubits, layers)


@dataclass
class RYRing:
    r"""An `RY` rotation on every qubit, then the CNOT ring `CNOT(i, (i + 1) mod n)`.

    The angles are uniform in \([0, 1)\).

    Args:
        n_qubits: The number of qubits.

    Raises:
        ValueError: If `n_qubits` is below 2.

    Example:
        ```python
        from eigenkit.reservoir import RYRing
        block = RYRing(n_qubits=5).sample()
        ```
    """

    n_qubits: int

    def __post_init__(self) -> None:
        _check_n_qubits(self.n_qubits, 2)

    def sample(self, random_state: int | None = 42) -> CustomBlock:
        """Draw one circuit.

        Args:
            random_state (int | None): The seed of the draw. Default: `42`.

        Returns:
            The circuit, as a [`CustomBlock`][eigenkit.core.blocks.CustomBlock].
        """
        rng = np.random.default_rng(random_state)
        return _build_ry_ring(self.n_qubits, rng.random(self.n_qubits))


@dataclass
class RandomRotations:
    r"""Layers of random rotations `U3(θ, φ, λ)` on every qubit and the CNOT ladder
    `CNOT(q, q + 1)`, the random rotation reservoir of Xiong et al.
    (arXiv:2312.15124, Sec. III B).

    The angles are uniform in \([0, 2\pi)\).

    Args:
        n_qubits: The number of qubits.
        n_layers: The number of layers. Default: `10`.

    Raises:
        ValueError: If `n_qubits` or `n_layers` is below 1.

    Example:
        ```python
        from eigenkit.reservoir import RandomRotations
        block = RandomRotations(n_qubits=4, n_layers=10).sample()
        ```
    """

    n_qubits: int
    n_layers: int = 10

    def __post_init__(self) -> None:
        _check_n_qubits(self.n_qubits)
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be at least 1, got {self.n_layers}")

    def sample(self, random_state: int | None = 42) -> CustomBlock:
        """Draw one circuit.

        Args:
            random_state (int | None): The seed of the draw. Default: `42`.

        Returns:
            The circuit, as a [`CustomBlock`][eigenkit.core.blocks.CustomBlock].
        """
        rng = np.random.default_rng(random_state)
        angles = rng.uniform(0, _TWO_PI, size=(self.n_layers, self.n_qubits, 3))
        return _build_rotations(self.n_qubits, angles)


@dataclass
class Haar:
    r"""A unitary on `n_qubits` qubits, a \(2^n \times 2^n\) matrix drawn from the Haar
    measure, as a dense [`QubitUnitary`][eigenkit.core.blocks.QubitUnitary] for
    simulators.

    Args:
        n_qubits: The number of qubits.

    Raises:
        ValueError: If `n_qubits` is below 1.

    Example:
        ```python
        from eigenkit.reservoir import Haar
        block = Haar(n_qubits=4).sample()
        ```
    """

    n_qubits: int

    def __post_init__(self) -> None:
        _check_n_qubits(self.n_qubits)

    def sample(self, random_state: int | None = 42) -> QubitUnitary:
        """Draw one unitary.

        Args:
            random_state (int | None): The seed of the draw. Default: `42`.

        Returns:
            The unitary, as a [`QubitUnitary`][eigenkit.core.blocks.QubitUnitary].
        """
        from scipy.stats import unitary_group

        rng = np.random.default_rng(random_state)
        U = unitary_group.rvs(2**self.n_qubits, random_state=rng)
        return QubitUnitary(U, wires=tuple(range(self.n_qubits)))
