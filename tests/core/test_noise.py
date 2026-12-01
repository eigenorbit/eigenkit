"""Noise: the two-qubit depolarizing Kraus operators in both conventions, and the
validation. The other channels are checked on the simulators in
`test_noise_simulators.py`."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from eigenkit import Noise


PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1.0, -1.0]).astype(complex),
}


def _action(kraus, matrix):
    """The channel applied to `matrix`: the sum of `K matrix K^dagger`."""
    return sum(k @ matrix @ k.conj().T for k in kraus)


def _kron(letters):
    out = np.eye(1)
    for letter in letters:
        out = np.kron(out, PAULI[letter])
    return out


@pytest.mark.parametrize("convention", ["aer", "kraus"])
def test_pair_depolarizing_follows_the_closed_form(convention):
    # "aer": (1 - p) rho + p I/4; "kraus": one of the 15 Paulis with probability p.
    p = 0.3
    (kraus,) = Noise(depolarizing=(0.5, p), convention=convention).kraus(2)
    f = 1 - p if convention == "aer" else 1 - 16 * p / 15
    for letters in map("".join, itertools.product("IXYZ", repeat=2)):
        expected = _kron(letters) * (1 if letters == "II" else f)
        np.testing.assert_allclose(
            _action(kraus, _kron(letters)), expected, atol=1e-14, rtol=0, err_msg=letters
        )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "at least one channel"),
        ({"depolarizing": (0.1, 1.5)}, r"\[0, 1\]"),
        ({"depolarizing": (0.1, 0.2, 0.3)}, "number or a pair"),
        # float() reads "0.1", so the string must be refused explicitly.
        ({"depolarizing": "0.1"}, "number or a pair"),
        ({"depolarizing": 0.1, "convention": "qiskit"}, "convention"),
    ],
)
def test_invalid_settings_raise(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Noise(**kwargs)


def test_kraus_covers_gates_on_one_and_two_qubits():
    with pytest.raises(ValueError, match="1 or 2"):
        Noise(amplitude_damping=0.1).kraus(3)
