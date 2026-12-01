"""Gate noise for the NumPy, Qiskit Aer and Braket simulators.

A [`Noise`][eigenkit.core.noise.Noise] describes quantum channels that act after
every one- and two-qubit gate. The simulator backends that support it
([`NumpyConfig`][eigenkit.core.backends.numpy_backend.NumpyConfig],
[`QiskitAerConfig`][eigenkit.core.backends.qiskit_aer_backend.QiskitAerConfig] and
[`BraketConfig`][eigenkit.core.backends.braket_backend.BraketConfig]) build the
channels from the Kraus operators that `Noise.kraus()` returns, so the convention
of each strength is defined in this module only. The module needs NumPy and
nothing else.

Noise is defined for gates on one and two qubits and for matrix gates, which stay
exact. `MCX`, `MCZ` and `ControlledQubitUnitary` raise `ValueError` under noise,
because the SDKs translate them into different noisy gates.

Example:
    ```python
    from eigenkit import Noise
    from eigenkit.configs import QiskitAerConfig

    noise = Noise(amplitude_damping=1e-3, depolarizing=(1e-3, 1e-2))
    provider = QiskitAerConfig(method="density_matrix", noise=noise)
    ```
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import reduce
from typing import TYPE_CHECKING, Iterable, Literal, Mapping

import numpy as np


if TYPE_CHECKING:
    from .ir import Gate


_CHANNELS = ("amplitude_damping", "phase_damping", "depolarizing")
_CONVENTIONS = ("aer", "kraus")

_PAULIS = (
    np.eye(2, dtype=np.complex128),
    np.array([[0, 1], [1, 0]], dtype=np.complex128),
    np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    np.array([[1, 0], [0, -1]], dtype=np.complex128),
)


def _checked(name: str, value):
    """`value` as a float or a pair of floats, each in [0, 1]; `None` stays `None`."""
    if value is None:
        return None
    single = np.ndim(value) == 0
    values = (value,) if single else tuple(value)
    if len(values) != (1 if single else 2):
        raise ValueError(
            f"{name} must be a number or a pair (one-qubit, two-qubit), got {value!r}"
        )
    try:
        if any(isinstance(v, (str, bytes)) for v in values):
            raise TypeError(value)
        floats = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a number or a pair (one-qubit, two-qubit), got {value!r}"
        ) from None
    if not all(0 <= v <= 1 for v in floats):
        raise ValueError(f"{name} must lie in [0, 1], got {value!r}")
    return floats[0] if single else floats


_NO_NOISE_GATES = frozenset({"MCX", "MCZ", "ControlledQubitUnitary"})


def _check_noisy_gates(gates: Iterable[Gate]) -> None:
    """Raise `ValueError` if a gate has no noise definition shared by the simulators.

    Args:
        gates: The `Gate` objects of the circuit.

    Raises:
        ValueError: If a gate is `MCX`, `MCZ` or `ControlledQubitUnitary`.
    """
    for gate in gates:
        if gate.name in _NO_NOISE_GATES:
            raise ValueError(
                f"noise is not defined for {gate.name}; it applies to one- and "
                "two-qubit gates and matrix gates. Build the gate from CNOT and "
                "one-qubit gates, or pass its matrix as a QubitUnitary."
            )


def _coerce_noise(value: Noise | Mapping | None) -> Noise | None:
    """`value` as a `Noise`: a mapping of its arguments is built, `None` stays `None`.

    Args:
        value: A `Noise`, a mapping of its arguments, or `None`.

    Returns:
        The `Noise`, or `None`.

    Raises:
        TypeError: If `value` is none of those.
    """
    if isinstance(value, Mapping):
        return Noise(**value)
    if value is not None and not isinstance(value, Noise):
        raise TypeError(
            f"noise must be a Noise, a mapping of its arguments, or None; got {value!r}"
        )
    return value


def _amplitude_damping(p: float) -> list[np.ndarray]:
    return [
        np.diag([1.0, np.sqrt(1 - p)]).astype(np.complex128),
        np.array([[0, np.sqrt(p)], [0, 0]], dtype=np.complex128),
    ]


def _phase_damping(p: float, convention: str) -> list[np.ndarray]:
    if convention == "aer":
        return [
            np.diag([1.0, np.sqrt(1 - p)]).astype(np.complex128),
            np.diag([0.0, np.sqrt(p)]).astype(np.complex128),
        ]
    return [
        np.sqrt(1 - p) * _PAULIS[0],
        np.sqrt(p) * np.diag([1.0, 0.0]).astype(np.complex128),
        np.sqrt(p) * np.diag([0.0, 1.0]).astype(np.complex128),
    ]


def _depolarizing(p: float, n_qubits: int, convention: str) -> list[np.ndarray]:
    paulis = [
        reduce(np.kron, factors)
        for factors in itertools.product(_PAULIS, repeat=n_qubits)
    ]
    errors = len(paulis) - 1
    # Probability of a non-identity Pauli: p for "kraus", and for "aer" the share
    # of the mixture (1 - p) rho + p I/d that is not the identity.
    weight = p if convention == "kraus" else p * errors / (errors + 1)
    return [np.sqrt(1 - weight) * paulis[0]] + [
        np.sqrt(weight / errors) * pauli for pauli in paulis[1:]
    ]


@dataclass(frozen=True)
class Noise:
    r"""Quantum channels that act after every one- and two-qubit gate.

    Each strength is a number \(p\) in \([0, 1]\), or a pair `(p_one, p_two)` for gates
    on one and on two qubits. At least one channel must be set. Matrix gates
    (`QubitUnitary`, `AmplitudeEncoding`) stay exact, and a gate that an SDK splits
    into several (such as `CRY`) gets the channels after each part. A circuit with
    `MCX`, `MCZ` or `ControlledQubitUnitary` raises `ValueError` under noise; use
    `CNOT`, other one- and two-qubit gates or a matrix gate instead. With shots, Aer and
    Braket measure an `X` or `Y` term through the gates that rotate it into the `Z`
    basis, and these gates carry the noise too, as on a device, so features with `X`
    or `Y` differ from the exact density-matrix values. Without shots, both return
    the exact values of the noisy circuit. On Braket the noise needs the local
    `braket_dm` simulator or the DM1 device.

    Args:
        amplitude_damping: The strength of amplitude damping, which takes \(|1\rangle\) to
            \(|0\rangle\). Default: `None`, which turns the channel off.
        phase_damping: The strength of phase damping. Default: `None`.
        depolarizing: The strength of depolarizing noise, which acts on the pair of
            a two-qubit gate as one channel. Default: `None`.
        convention: How a strength maps to a channel. `"aer"` follows the errors of
            Qiskit Aer. `"kraus"` takes \(p\) as the probability of the error in the
            Kraus forms of Domingo (arXiv:2310.07455, Eqs. 2.60, 2.63 and 2.65), and
            on a pair as the probability of one of the 15 Paulis, as Braket's
            `TwoQubitDepolarizing(p)` does. Default: `"aer"`.

    Raises:
        ValueError: If no strength is set, a strength is not a number in \([0, 1]\) or
            a pair of them, or `convention` is not `"aer"` or `"kraus"`.

    Example:
        ```python
        noise = Noise(amplitude_damping=1e-3, depolarizing=(1e-3, 1e-2))
        QiskitAerConfig(method="density_matrix", noise=noise)
        ```
    """

    amplitude_damping: float | tuple[float, float] | None = None
    phase_damping: float | tuple[float, float] | None = None
    depolarizing: float | tuple[float, float] | None = None
    convention: Literal["aer", "kraus"] = "aer"

    def __post_init__(self) -> None:
        for name in _CHANNELS:
            object.__setattr__(self, name, _checked(name, getattr(self, name)))
        if all(getattr(self, name) is None for name in _CHANNELS):
            raise ValueError(
                "Noise needs the strength of at least one channel: "
                f"{', '.join(_CHANNELS)}"
            )
        if self.convention not in _CONVENTIONS:
            raise ValueError(
                f"unknown convention {self.convention!r}; choose from {_CONVENTIONS}"
            )

    def kraus(self, n_qubits: int) -> list[list[np.ndarray]]:
        r"""The Kraus operators of the channels for a gate on `n_qubits` qubits.

        Both damping channels are the tensor products of the one-qubit operators,
        and the channels do not depend on the order of the two qubits, so every
        simulator reads them in its own qubit order.

        Args:
            n_qubits (int): The number of qubits of the gate, `1` or `2`.

        Returns:
            One list of Kraus operators for each channel that is set, in the order
                amplitude damping, phase damping, depolarizing. Each operator is a
                complex \(2^n \times 2^n\) matrix for \(n\) = `n_qubits`, and each list
                is trace preserving.

        Raises:
            ValueError: If `n_qubits` is not `1` or `2`.
        """
        if n_qubits not in (1, 2):
            raise ValueError(f"n_qubits must be 1 or 2, got {n_qubits}")
        out = []
        for name in _CHANNELS:
            strength = getattr(self, name)
            if strength is None:
                continue
            p = strength if isinstance(strength, float) else strength[n_qubits - 1]
            if name == "depolarizing":
                out.append(_depolarizing(p, n_qubits, self.convention))
                continue
            one = (
                _amplitude_damping(p)
                if name == "amplitude_damping"
                else _phase_damping(p, self.convention)
            )
            if n_qubits == 2:
                one = [np.kron(a, b) for a in one for b in one]
            out.append(one)
        return out
