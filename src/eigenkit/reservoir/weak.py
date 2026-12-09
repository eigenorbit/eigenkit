r"""Weak readout of a quantum reservoir, with its measurement back-action.

An online reservoir is read at every input step, and the readout disturbs the state
that the next step starts from. A weak readout couples each read qubit to an
ancilla through \(CR_y(\theta)\) and records whether the ancilla clicks (reads 1).
On the read qubit this is the pair of Kraus operators

\[
A_0 = |0\rangle\langle 0| + \cos(\theta/2)\,|1\rangle\langle 1|, \qquad
A_1 = \sin(\theta/2)\,|1\rangle\langle 1| ,
\]

so a click happens with probability \(\sin^2(\theta/2)\,P(1)\). After a click, a
rotation \(V = R_y(\varphi)\) or \(R_x(\varphi)\) acts on the qubit, and the state passed
on is

\[
\rho \to A_0 \rho A_0^\dagger + V A_1 \rho A_1^\dagger V^\dagger .
\]

The rotation leaves the click probabilities unchanged and changes only the
back-action: \(\varphi = 0\) leaves phase damping (dephasing), \(\varphi = \pi\) resets
a clicked qubit to \(|0\rangle\) (amplitude damping with \(\gamma = \sin^2(\theta/2)\)),
and the angles in between are tilted resets, towards the X axis of the Bloch sphere
for \(R_y\) and towards the Y axis for \(R_x\).

[`WeakReadout`][eigenkit.reservoir.WeakReadout] describes the readout, and
`features=WeakReadout(...)` in
[`measure_reservoir()`][eigenkit.reservoir.measure_reservoir] or a reservoir estimator
selects it. [`shot_noise()`][eigenkit.reservoir.shot_noise] adds the noise of a finite
number of shots to the exact click rates.
"""

from __future__ import annotations

import itertools
import math
import numbers
from dataclasses import dataclass, replace
from typing import Literal, Sequence

import numpy as np

from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import Constant, Gate, Observable, PauliTerm


__all__ = ["WeakReadout", "shot_noise"]

_H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
_SDG = np.diag([1, -1j]).astype(np.complex128)
#: The rotation that takes each measurement basis to Z: R P R^dag = Z.
_TO_Z = {"Z": np.eye(2, dtype=np.complex128), "X": _H, "Y": _H @ _SDG}
#: The gates of that rotation, and of its inverse, on one qubit.
_INTO_BASIS = {"Z": (), "X": ("H",), "Y": ("Sdg", "H")}
_FROM_BASIS = {"Z": (), "X": ("H",), "Y": ("H", "S")}
#: How close `phi` must be to pi for the rotation after a click to be a CNOT.
_PI_TOLERANCE = 1e-12


def _real(name: str, value) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _check_basis(basis: str) -> None:
    if basis not in _TO_Z:
        raise ValueError(f"basis must be 'Z', 'X' or 'Y', got {basis!r}")


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return int(value)


def _rotation_after_click(phi: float, axis: str) -> np.ndarray:
    r"""The rotation \(V\) after a click: \(R_y(\varphi)\) or \(R_x(\varphi)\)."""
    c, s = math.cos(phi / 2), math.sin(phi / 2)
    if axis == "y":
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


@dataclass(frozen=True)
class WeakReadout:
    r"""A weak readout of every read qubit at every step, with its back-action.

    At each step, after the reservoir evolves, each read qubit is turned into the
    measurement basis, read by the weak meter of strength \(\theta\), acted on by
    \(R_y(\varphi)\) (or \(R_x(\varphi)\)) when it clicks, and turned back. The features are the click
    rates: \(\sin^2(\theta/2)\,P(q = 1)\) for each read qubit \(q\), and, up to
    `correlation_order`, the rates at which several read qubits click together,
    \(\sin^{2j}(\theta/2)\,P(q_1 = \dots = q_j = 1)\). Each measurement basis is a
    separate run of the reservoir, with its own state, as on hardware, where one
    run reads one basis.

    Mujal et al. read online reservoirs with weak measurements (npj Quantum Inf. 9,
    16, 2023), and Franceschetto et al. show how the measurement strength trades the
    information read against the back-action (Phys. Rev. X 16, 021002, 2026).

    For each basis the features are the single rates of the read qubits in
    increasing order, then the rates of each pair, then of each triple and so on, in
    the order of `itertools.combinations`; the bases follow one another in the
    order of `measurement_bases`. There are
    \(b \cdot \sum_{j=1}^{k} \binom{m}{j}\) features for \(b\) bases, \(m\) read qubits and
    correlation order \(k\).

    The readout runs with `Rolling(input_reset=True)` and `virtual_nodes=1`. The
    read has two implementations, which `route` picks, and averaged over the
    ancillas they are the same channel:

    - The **Kraus route** applies the channel of `kraus()` to the density matrix
      carried from step to step. It needs `window=None`, no shots, and a provider
      that gives `density_matrix()`: `"numpy"`,
      `QiskitAerConfig(method="density_matrix")` or
      `PennyLaneConfig(device_name="default.mixed")`.
    - The **ancilla route** runs the read as a circuit, as on hardware
      ([`ancilla_circuit()`][eigenkit.reservoir.WeakReadout.ancilla_circuit]): a
      fresh ancilla per read qubit, \(CR_y(\theta)\) from the qubit to its ancilla,
      the rotation after a click controlled by the ancilla, and the click rates
      read from the ancillas. It runs on the carried density matrix too, and
      elsewhere (a finite window, shots, a statevector provider) replays each step
      as one circuit over the inputs of its window, with the ancillas of the older
      steps reset by `Reset`, by a channel on a density-matrix simulator without
      `Reset`, or fresh otherwise.

    Without shots the click rates are exact;
    [`shot_noise()`][eigenkit.reservoir.shot_noise] adds the noise of a finite
    number of shots.

    A subclass can override `kraus()` to read with another one-qubit channel, for
    example a control that applies the rotation whether the qubit clicks or not.
    For [`record_clicks()`][eigenkit.reservoir.record_clicks] it overrides
    `clicking_operators()` too, which says which of its operators record a click.

    Args:
        theta (float): The strength \(\theta\) of the meter. `pi` reads the qubit
            projectively, and a small value reads it weakly.
        phi (float): The angle \(\varphi\) of the rotation after a click: `0`
            dephases, `pi` resets the qubit to \(|0\rangle\), and an angle in between
            tilts the reset. Default: `0.0`.
        axis (str): The axis of the rotation after a click: `"y"` for
            \(R_y(\varphi)\), which tilts the reset towards X, or `"x"` for
            \(R_x(\varphi)\), which tilts it towards Y. Both give the same population
            forgetting, \(\sin^2(\theta/2)\sin^2(\varphi/2)\) per read. Default: `"y"`.
        qubits (Sequence[int] | None): The read qubits, or `None` for every qubit
            of the circuit. Default: `None`.
        measurement_bases (Sequence[str]): The measurement bases, from `"Z"`,
            `"X"` and `"Y"`, each read in its own run. Default: `("Z", "X", "Y")`.
        correlation_order (int): The largest number of read qubits whose joint
            click rate is a feature: `1` for the single rates, `2` adds the pairs,
            `3` the triples. Default: `2`.
        route (str): The implementation: `"kraus"`, the channel on the carried
            density matrix; `"ancilla"`, the read as a circuit with ancillas; or
            `"auto"`, the Kraus route where the density matrix is carried and the
            ancilla route otherwise. A subclass that overrides `kraus()` runs on the
            Kraus route only. Default: `"auto"`.
        direct_qubits (Sequence[int]): Read qubits read projectively, the channel of
            a measurement of the qubit itself: \(\theta = \pi\) and no rotation after
            a click, whatever `theta`, `phi` and `kraus()` say. Their click rate is
            \(P(1)\). For an input qubit, which is written again at the next step,
            this reads the input without a weak meter. On a device
            (`record_clicks()`, `device_click_rates()`) each is measured itself;
            `ancilla_circuit()` reads it through an ancilla with \(CR_y(\pi)\),
            the same channel.
            Default: `()`.

    Raises:
        TypeError: If `theta`, `phi` or `correlation_order` is not a number of the
            right kind.
        ValueError: If an angle is not finite, `axis` is not `"y"` or `"x"`,
            `qubits` repeats a qubit or holds a
            negative one, `measurement_bases` is empty, repeats a basis or holds one
            other than `"Z"`, `"X"` and `"Y"`, `correlation_order` is below 1, or
            `route` is not `"auto"`, `"kraus"` or `"ancilla"`, or `direct_qubits`
            repeats a qubit, holds a negative one, or holds one that is not read.

    Example:
        ```python
        import numpy as np
        from eigenkit import AngleEncoding, Circuit
        from eigenkit.reservoir import RandomHamiltonian, Rolling, WeakReadout, measure_reservoir

        blocks = [
            AngleEncoding(1, "RY", angle="population"),
            RandomHamiltonian.preset("ising", 4, time=3.0).sample(random_state=1),
        ]
        circuit = Circuit(blocks, provider="numpy")
        readout = WeakReadout(theta=np.pi / 2, phi=np.pi / 2)
        inputs = np.random.default_rng(0).uniform(size=(1, 50, 1))
        features, _ = measure_reservoir(
            circuit, Rolling(input_reset=True), inputs, np.zeros(0), features=readout
        )
        print(features.shape)  # (1, 50, 30): 3 bases x (4 singles + 6 pairs)
        ```
    """

    theta: float
    phi: float = 0.0
    axis: Literal["y", "x"] = "y"
    qubits: Sequence[int] | None = None
    measurement_bases: Sequence[str] = ("Z", "X", "Y")
    correlation_order: int = 2
    route: Literal["auto", "kraus", "ancilla"] = "auto"
    direct_qubits: Sequence[int] = ()

    def __post_init__(self) -> None:
        if self.route not in ("auto", "kraus", "ancilla"):
            raise ValueError(
                f"route must be 'auto', 'kraus' or 'ancilla', got {self.route!r}"
            )
        object.__setattr__(self, "theta", _real("theta", self.theta))
        object.__setattr__(self, "phi", _real("phi", self.phi))
        if self.axis not in ("y", "x"):
            raise ValueError(f"axis must be 'y' or 'x', got {self.axis!r}")
        if self.qubits is not None:
            qubits = tuple(self.qubits)
            if not all(
                isinstance(q, numbers.Integral) and not isinstance(q, bool)
                for q in qubits
            ):
                raise TypeError(f"qubits must be integers, got {qubits!r}")
            qubits = tuple(int(q) for q in qubits)
            if not qubits or min(qubits) < 0 or len(set(qubits)) != len(qubits):
                raise ValueError(
                    f"qubits must be distinct non-negative indices, got {qubits!r}"
                )
            object.__setattr__(self, "qubits", qubits)
        bases = (
            (self.measurement_bases,)
            if isinstance(self.measurement_bases, str)
            else tuple(self.measurement_bases)
        )
        if (
            not bases
            or any(b not in _TO_Z for b in bases)
            or len(set(bases)) != len(bases)
        ):
            raise ValueError(
                "measurement_bases must be distinct bases from 'Z', 'X' and 'Y', got "
                f"{self.measurement_bases!r}"
            )
        object.__setattr__(self, "measurement_bases", bases)
        order = self.correlation_order
        if not isinstance(order, numbers.Integral) or isinstance(order, bool):
            raise TypeError(f"correlation_order must be an integer, got {order!r}")
        if order < 1:
            raise ValueError(f"correlation_order must be at least 1, got {order}")
        object.__setattr__(self, "correlation_order", int(order))
        direct = tuple(self.direct_qubits)
        if not all(
            isinstance(q, numbers.Integral) and not isinstance(q, bool) for q in direct
        ):
            raise TypeError(f"direct_qubits must be integers, got {direct!r}")
        direct = tuple(sorted(int(q) for q in direct))
        if (direct and direct[0] < 0) or len(set(direct)) != len(direct):
            raise ValueError(
                f"direct_qubits must be distinct non-negative indices, got {direct!r}"
            )
        if self.qubits is not None and not set(direct) <= set(self.qubits):
            raise ValueError(
                f"direct_qubits {direct} must be read qubits, and qubits is {self.qubits}"
            )
        object.__setattr__(self, "direct_qubits", direct)

    # ---- the channel ----

    def kraus(self) -> list[np.ndarray]:
        r"""The one-qubit Kraus operators of a read: \(A_0\) and \(V A_1\), with
        \(V = R_y(\varphi)\) or \(R_x(\varphi)\) as `axis` sets.

        A subclass that overrides this method must keep the meter: \(K^\dagger K\)
        summed over the clicking operators equals
        \(\sin^2(\theta/2)\,|1\rangle\langle 1|\), so that the features stay the
        click rates.

        Returns:
            The Kraus operators, complex \(2 \times 2\) matrices.
        """
        c, s = math.cos(self.theta / 2), math.sin(self.theta / 2)
        a0 = np.diag([1.0, c]).astype(np.complex128)
        a1 = np.diag([0.0, s]).astype(np.complex128)
        return [a0, _rotation_after_click(self.phi, self.axis) @ a1]

    def clicking_operators(self) -> tuple[bool, ...]:
        r"""Which operators of `kraus()` record a click, one flag per operator: here
        `(False, True)`, \(A_0\) no click and \(V A_1\) a click.

        A subclass that overrides `kraus()` overrides this method too, for
        [`record_clicks()`][eigenkit.reservoir.record_clicks]: a trajectory takes
        one operator \(K\) of `kraus()` with its probability
        \(\lVert K \psi \rVert^2\), and clicks when its flag is `True`. The
        clicking operators keep the meter, as `kraus()` says.

        Returns:
            One flag per operator of `kraus()`, in its order.
        """
        return (False, True)

    def _overrides_kraus(self) -> bool:
        """Whether a subclass reads with its own `kraus()`."""
        return type(self).kraus is not WeakReadout.kraus

    def _kraus_of(self, q: int) -> list[np.ndarray]:
        """The Kraus operators of the read of qubit `q`: projective if it is direct."""
        if q in self.direct_qubits:
            return [
                np.diag([1.0, 0.0]).astype(np.complex128),
                np.diag([0.0, 1.0]).astype(np.complex128),
            ]
        return self.kraus()

    def _click_weight(self, q: int) -> float:
        """sin^2(theta/2) of the read of qubit `q`: 1 if it is direct."""
        return 1.0 if q in self.direct_qubits else math.sin(self.theta / 2) ** 2

    # ---- features ----

    def read_qubits(self, n_qubits: int) -> tuple[int, ...]:
        """The read qubits of a circuit of `n_qubits` qubits, in increasing order.

        Args:
            n_qubits (int): The number of qubits of the circuit.

        Returns:
            The read qubits.

        Raises:
            ValueError: If a qubit of `qubits` is not in the circuit.
        """
        read = (
            tuple(range(n_qubits)) if self.qubits is None else tuple(sorted(self.qubits))
        )
        if read and read[-1] >= n_qubits:
            raise ValueError(
                f"WeakReadout reads qubit {read[-1]}, and the circuit has {n_qubits} qubits"
            )
        if self.direct_qubits and self.direct_qubits[-1] >= n_qubits:
            raise ValueError(
                f"direct_qubits holds qubit {self.direct_qubits[-1]}, and the circuit "
                f"has {n_qubits} qubits"
            )
        return read

    def _groups(self, n_qubits: int) -> list[tuple[int, ...]]:
        """The groups of read qubits whose joint click rate is a feature."""
        read = self.read_qubits(n_qubits)
        if self.correlation_order > len(read):
            raise ValueError(
                f"correlation_order={self.correlation_order} exceeds the "
                f"{len(read)} read qubits"
            )
        return [
            group
            for order in range(1, self.correlation_order + 1)
            for group in itertools.combinations(read, order)
        ]

    def n_features(self, n_qubits: int) -> int:
        """The number of features on a circuit of `n_qubits` qubits.

        Args:
            n_qubits (int): The number of qubits of the circuit.

        Returns:
            The number of features, for every basis together.

        Raises:
            ValueError: If a read qubit is not in the circuit, or
                `correlation_order` exceeds the number of read qubits.
        """
        return len(self.measurement_bases) * len(self._groups(n_qubits))

    def _rotate(self, rho: np.ndarray, basis: str, inverse: bool = False) -> np.ndarray:
        """`rho` with every read qubit turned into `basis` (or back)."""
        if basis == "Z":
            return rho
        n = rho.shape[-1].bit_length() - 1
        R = _TO_Z[basis].conj().T if inverse else _TO_Z[basis]
        for q in self.read_qubits(n):
            rho = _one_qubit(rho, [R], q, n)
        return rho

    def read(self, rho: np.ndarray, basis: str) -> np.ndarray:
        """The click rates of density matrices read in `basis`.

        Args:
            rho (np.ndarray): Density matrices of shape `(B, 2**n, 2**n)`, qubit 0
                the most significant bit.
            basis (str): The measurement basis, `"Z"`, `"X"` or `"Y"`.

        Returns:
            The features of that basis, of shape `(B, F)` with `F` the features of
                one basis, in the order of the class description.

        Raises:
            ValueError: If `basis` is not `"Z"`, `"X"` or `"Y"`.
        """
        _check_basis(basis)
        n = rho.shape[-1].bit_length() - 1
        p = np.real(np.diagonal(self._rotate(rho, basis), axis1=1, axis2=2))
        bits = (np.arange(2**n)[:, None] >> (n - 1 - np.arange(n))) & 1
        weights = np.stack(
            [
                math.prod(self._click_weight(q) for q in g)
                * np.prod(bits[:, list(g)], axis=1)
                for g in self._groups(n)
            ],
            axis=1,
        )
        return p @ weights

    def back_act(self, rho: np.ndarray, basis: str) -> np.ndarray:
        """The density matrices after a read in `basis`, averaged over the clicks.

        Args:
            rho (np.ndarray): Density matrices of shape `(B, 2**n, 2**n)`.
            basis (str): The measurement basis, `"Z"`, `"X"` or `"Y"`.

        Returns:
            The density matrices after the back-action on every read qubit.

        Raises:
            ValueError: If `basis` is not `"Z"`, `"X"` or `"Y"`.
        """
        _check_basis(basis)
        n = rho.shape[-1].bit_length() - 1
        rho = self._rotate(rho, basis)
        for q in self.read_qubits(n):
            rho = _one_qubit(rho, self._kraus_of(q), q, n)
        return self._rotate(rho, basis, inverse=True)

    # ---- the ancilla route ----

    def _check_ancilla_route(self) -> None:
        """Raise if the ancilla route cannot give this readout's channel."""
        if self._overrides_kraus():
            raise ValueError(
                f"{type(self).__name__} overrides kraus(), which the ancilla circuit "
                "cannot follow; it runs on the Kraus route only (route='kraus', on "
                "the carried density matrix)"
            )

    def ancilla_circuit(self, circuit: "Circuit", basis: str) -> "Circuit":
        r"""The step circuit of `circuit` followed by the read in `basis`, with ancillas.

        The circuit has \(n + m\) qubits: the \(n\) of `circuit`, then one ancilla per
        read qubit, \(n + k\) for the \(k\)-th read qubit in increasing order. After
        the gates of `circuit`, each read qubit is turned into `basis` (`H` for X,
        `Sdg` then `H` for Y), \(CR_y(\theta)\) acts from each read qubit to its
        ancilla, the rotation after a click acts on the qubit controlled by its
        ancilla (\(CR_y(\varphi)\), or `S`, \(CR_y(\varphi)\), `Sdg` for
        \(R_x(\varphi)\), a `CNOT` for \(\varphi = \pi\)), and the read qubits are
        turned back. A qubit of `direct_qubits` is read with \(CR_y(\pi)\) and no
        rotation after a click. An ancilla is 1 with
        the click probability of its qubit, so the features are the probabilities
        that the ancillas of each group are all 1. The ancillas must start in
        \(\lvert 0 \rangle\) at every step.

        Args:
            circuit (Circuit): The reservoir step circuit.
            basis (str): The measurement basis, `"Z"`, `"X"` or `"Y"`.

        Returns:
            The circuit with the ancillas, on the provider of `circuit` and without
                observables.

        Raises:
            ValueError: If `basis` is not a basis, a read qubit is not in the
                circuit, or a subclass overrides `kraus()`.
        """
        self._check_ancilla_route()
        _check_basis(basis)
        spec = circuit.spec
        read = self.read_qubits(spec.n_qubits)
        gates = spec.gates + self._ancilla_gates(spec.n_qubits, read, basis)
        wide = replace(spec, n_qubits=spec.n_qubits + len(read), gates=gates)
        return Circuit(wide, None, circuit.provider)

    def _ancilla_gates(self, n: int, read: tuple[int, ...], basis: str) -> tuple:
        """The gates of the read in `basis` on the qubits `read`, ancillas from `n`."""

        def one(name, q):
            return Gate(name=name, qubits=(q,))

        def cry(angle, control, target):
            return Gate(name="CRY", qubits=(control, target), params=(Constant(angle),))

        gates = [one(name, q) for q in read for name in _INTO_BASIS[basis]]
        gates += [
            cry(math.pi if q in self.direct_qubits else self.theta, q, n + k)
            for k, q in enumerate(read)
        ]
        for k, q in enumerate(read):
            if q not in self.direct_qubits:  # projective: no rotation after a click
                gates += self._after_click(n + k, q)
        gates += [one(name, q) for q in read for name in _FROM_BASIS[basis]]
        return tuple(gates)

    def _after_click(self, ancilla: int, q: int) -> list:
        r"""The rotation of qubit `q` controlled by its `ancilla`: none for
        `phi = 0`; `CNOT` for `phi = pi`, which differs from the controlled
        \(R(\pi)\) only by a phase where the ancilla is 1, a branch that the
        ancilla's measurement or reset ends, so the channel is the same with one
        two-qubit gate instead of two; otherwise \(CR_y(\varphi)\), or `S`,
        \(CR_y(\varphi)\), `Sdg` for \(R_x(\varphi)\)."""
        if self.phi == 0.0:
            return []
        if abs(self.phi - math.pi) <= _PI_TOLERANCE:
            return [Gate(name="CNOT", qubits=(ancilla, q))]
        cry = Gate(name="CRY", qubits=(ancilla, q), params=(Constant(self.phi),))
        if self.axis == "y":
            return [cry]
        # R_x(phi) = Sdg R_y(phi) S
        return [Gate(name="S", qubits=(q,)), cry, Gate(name="Sdg", qubits=(q,))]

    def read_ancillas(self, rho: np.ndarray, n_qubits: int) -> np.ndarray:
        r"""The click rates read from the ancillas of an
        [`ancilla_circuit()`][eigenkit.reservoir.WeakReadout.ancilla_circuit].

        Args:
            rho (np.ndarray): Density matrices of the circuit with the ancillas, of
                shape `(B, 2**(n + m), 2**(n + m))`, or its probabilities, of shape
                `(B, 2**(n + m))`.
            n_qubits (int): The number \(n\) of qubits without the ancillas.

        Returns:
            The features of one basis, of shape `(B, F)`, in the order of `read()`.
        """
        p = np.asarray(rho)
        if p.ndim == 3:
            p = np.real(np.diagonal(p, axis1=1, axis2=2))
        read = self.read_qubits(n_qubits)
        width = n_qubits + len(read)
        bits = (np.arange(2**width)[:, None] >> (width - 1 - np.arange(width))) & 1
        ancilla = {q: n_qubits + k for k, q in enumerate(read)}
        weights = np.stack(
            [
                np.prod(bits[:, [ancilla[q] for q in g]], axis=1)
                for g in self._groups(n_qubits)
            ],
            axis=1,
        )
        return p @ weights

    def _ancilla_subsets(self, n_qubits: int) -> list[tuple[int, ...]]:
        """The non-empty subsets of the groups, as read qubits, shortest first."""
        subsets = {
            s
            for g in self._groups(n_qubits)
            for r in range(1, len(g) + 1)
            for s in itertools.combinations(g, r)
        }
        return sorted(subsets, key=lambda s: (len(s), s))

    def ancilla_observables(self, n_qubits: int) -> list:
        r"""The products of \(Z\) on the ancillas whose expectations give the click
        rates: one for each non-empty subset of a group of read qubits.

        `P(all ancillas of g are 1)` is
        \(2^{-|g|} \sum_{S \subseteq g} (-1)^{|S|} \langle Z_S \rangle\), with
        \(Z_\emptyset = 1\); [`click_rates()`][eigenkit.reservoir.WeakReadout.click_rates]
        computes it from these expectations.

        Args:
            n_qubits (int): The number \(n\) of qubits without the ancillas.

        Returns:
            The observables, as `Observable`s on the circuit with the ancillas.
        """
        ancilla = {q: n_qubits + k for k, q in enumerate(self.read_qubits(n_qubits))}
        return [
            Observable(terms=(PauliTerm(1.0, tuple(("Z", ancilla[q]) for q in s)),))
            for s in self._ancilla_subsets(n_qubits)
        ]

    def click_rates(self, z: np.ndarray, n_qubits: int) -> np.ndarray:
        r"""The click rates from the expectations of
        [`ancilla_observables()`][eigenkit.reservoir.WeakReadout.ancilla_observables].

        Args:
            z (np.ndarray): The expectations, of shape `(..., n_observables)`.
            n_qubits (int): The number \(n\) of qubits without the ancillas.

        Returns:
            The features of one basis, of shape `(..., F)`, in the order of `read()`.
        """
        z = np.asarray(z, dtype=np.float64)
        index = {s: i for i, s in enumerate(self._ancilla_subsets(n_qubits))}
        columns = []
        for g in self._groups(n_qubits):
            total = np.ones(z.shape[:-1])
            for r in range(1, len(g) + 1):
                for s in itertools.combinations(g, r):
                    total = total + (-1) ** r * z[..., index[s]]
            columns.append(total / 2 ** len(g))
        return np.stack(columns, axis=-1)

    def click_frequencies(self, clicks: np.ndarray, n_qubits: int) -> np.ndarray:
        r"""The click rates estimated from clicks recorded shot by shot, such as those
        of [`record_clicks()`][eigenkit.reservoir.record_clicks].

        For each group of read qubits, the fraction of shots in which all of them
        clicked at a step; the singles and the correlations come from the same
        records.

        Args:
            clicks (np.ndarray): The clicks, of shape `(n_bases, shots, n_steps, m)`,
                with the read qubits in increasing order.
            n_qubits (int): The number \(n\) of qubits without the ancillas.

        Returns:
            The features, of shape `(n_steps, n_features)`, in the order of the
                features of the class.

        Raises:
            ValueError: If `clicks` does not have one basis per measurement basis
                and one column per read qubit.
        """
        clicks = np.asarray(clicks)
        read = self.read_qubits(n_qubits)
        if (
            clicks.ndim != 4
            or clicks.shape[0] != len(self.measurement_bases)
            or (clicks.shape[3] != len(read))
        ):
            raise ValueError(
                f"clicks must have shape ({len(self.measurement_bases)}, shots, "
                f"n_steps, {len(read)}), got {clicks.shape}"
            )
        column = {q: k for k, q in enumerate(read)}
        groups = self._groups(n_qubits)
        return np.concatenate(
            [
                np.stack(
                    [
                        np.prod(per_basis[..., [column[q] for q in g]], axis=-1).mean(0)
                        for g in groups
                    ],
                    axis=-1,
                )
                for per_basis in clicks
            ],
            axis=-1,
        )

    def bootstrap_frequencies(
        self,
        clicks: np.ndarray,
        n_qubits: int,
        n_resamples: int,
        random_state: int | np.random.Generator | None = None,
    ) -> np.ndarray:
        r"""Click rates of shots drawn again with replacement, for the uncertainty
        that the finite number of shots gives the features and what is computed
        from them.

        A shot is one run of the whole series, so it is drawn as a whole: all its
        steps and read qubits together. Each measurement basis is a separate run,
        so its shots are drawn on their own. For each resample and basis, in that
        order, the generator draws `shots` indices in `[0, shots)`.

        Args:
            clicks (np.ndarray): The clicks, of shape `(n_bases, shots, n_steps, m)`,
                as for [`click_frequencies()`][eigenkit.reservoir.WeakReadout.click_frequencies].
            n_qubits (int): The number \(n\) of qubits without the ancillas.
            n_resamples (int): The number of resamples.
            random_state (int | np.random.Generator | None): The seed or generator
                of the draws. Default: `None`, a fresh generator.

        Returns:
            The features of every resample, of shape
                `(n_resamples, n_steps, n_features)`.

        Raises:
            TypeError: If `n_resamples` is not an integer.
            ValueError: If `clicks` has another shape or no shot, or `n_resamples`
                is below 1.
        """
        n_resamples = _positive_int("n_resamples", n_resamples)
        clicks = np.asarray(clicks)
        self.click_frequencies(clicks[:, :1], n_qubits)  # checks the shape
        if clicks.shape[1] < 1:
            raise ValueError("bootstrap_frequencies needs at least one shot")
        read = self.read_qubits(n_qubits)
        column = {q: k for k, q in enumerate(read)}
        groups = [[column[q] for q in g] for g in self._groups(n_qubits)]
        shots = clicks.shape[1]
        # Per basis, the clicks of every group in every shot: (shots, n_steps, groups).
        joint = [
            np.stack([np.prod(c[..., g], axis=-1) for g in groups], axis=-1).astype(
                np.float64
            )
            for c in clicks
        ]
        rng = np.random.default_rng(random_state)
        out = np.empty((n_resamples, clicks.shape[2], len(clicks) * len(groups)))
        for r in range(n_resamples):
            for b, per_shot in enumerate(joint):
                weights = np.bincount(rng.integers(0, shots, shots), minlength=shots)
                out[r, :, b * len(groups) : (b + 1) * len(groups)] = (
                    np.tensordot(weights, per_shot, axes=(0, 0)) / shots
                )
        return out

    # ---- saving ----

    def to_json_dict(self) -> dict:
        """A description that JSON can store, which `from_json_dict()` reads back.

        Returns:
            The fields of the readout.

        Raises:
            TypeError: If the readout is a subclass of `WeakReadout`: its own
                `kraus()` is code, which the description cannot hold, so it would
                load back as a plain `WeakReadout`.
        """
        if type(self) is not WeakReadout:
            raise TypeError(
                f"{type(self).__name__} is a subclass of WeakReadout and cannot be "
                "saved: its kraus() is code, and it would load back as a plain "
                "WeakReadout. Rebuild a model that reads with it instead of saving it."
            )
        return {
            "__weak_readout__": 1,
            "theta": self.theta,
            "phi": self.phi,
            "axis": self.axis,
            "qubits": None if self.qubits is None else list(self.qubits),
            "measurement_bases": list(self.measurement_bases),
            "correlation_order": self.correlation_order,
            "route": self.route,
            "direct_qubits": list(self.direct_qubits),
        }

    @classmethod
    def from_json_dict(cls, d: dict) -> "WeakReadout":
        """Rebuild a readout from the output of `to_json_dict()`.

        Args:
            d (dict): A dictionary returned by `to_json_dict()`.

        Returns:
            The rebuilt `WeakReadout`.
        """
        return cls(
            theta=d["theta"],
            phi=d["phi"],
            axis=d["axis"],
            qubits=d["qubits"],
            measurement_bases=tuple(d["measurement_bases"]),
            correlation_order=d["correlation_order"],
            route=d["route"],
            direct_qubits=tuple(d["direct_qubits"]),
        )


def _one_qubit(rho: np.ndarray, kraus: list[np.ndarray], q: int, n: int) -> np.ndarray:
    r"""\(\sum_K K \rho K^\dagger\) with each `K` on qubit `q` of density matrices `rho`.

    `rho` has shape `(B, 2**n, 2**n)`, qubit 0 the most significant bit.
    """
    B, dim, _ = rho.shape
    t = rho.reshape(B, *([2] * (2 * n)))
    row, col = 1 + q, 1 + n + q
    out = None
    for K in kraus:
        left = np.moveaxis(np.tensordot(K, t, axes=([1], [row])), 0, row)
        term = np.moveaxis(np.tensordot(K.conj(), left, axes=([1], [col])), 0, col)
        out = term if out is None else out + term
    return out.reshape(B, dim, dim)


def shot_noise(
    features: np.ndarray,
    shots: int,
    random_state: int | np.random.Generator | None = None,
    kind: Literal["gaussian", "binomial"] = "gaussian",
) -> np.ndarray:
    r"""Add the noise of a finite number of shots to exact click rates.

    Each feature \(f\) is a probability, estimated from \(N\) shots. `"gaussian"` adds
    independent normal noise of variance \(f(1 - f)/N\), the large-\(N\) limit:
    \(f + \sqrt{f(1-f)/N}\,z\) with \(z\) standard normal, drawn as one array of the
    shape of `features`. The result is not clipped to \([0, 1]\). `"binomial"` draws
    the number of clicks in \(N\) shots and divides by \(N\).

    Args:
        features (np.ndarray): Exact probabilities, of any shape.
        shots (int): The number of shots \(N\) per feature, at least 1.
        random_state (int | np.random.Generator | None): The seed or generator of
            the noise. Default: `None`, a fresh generator.
        kind (str): `"gaussian"` or `"binomial"`. Default: `"gaussian"`.

    Returns:
        The noisy features, of the shape of `features`.

    Raises:
        TypeError: If `shots` is not an integer.
        ValueError: If `shots` is below 1 or `kind` is unknown.
    """
    shots = _positive_int("shots", shots)
    rng = np.random.default_rng(random_state)
    f = np.asarray(features, dtype=np.float64)
    if kind == "gaussian":
        return f + rng.normal(size=f.shape) * np.sqrt(
            np.clip(f * (1 - f), 0, None) / shots
        )
    if kind == "binomial":
        return rng.binomial(int(shots), np.clip(f, 0.0, 1.0)) / shots
    raise ValueError(f"kind must be 'gaussian' or 'binomial', got {kind!r}")
