"""Tests for `pauli_strings`."""

from __future__ import annotations

import pytest

from eigenkit.reservoir import pauli_strings


def test_strings_follow_locality_sites_and_letters_with_the_qubits_as_labels():
    assert pauli_strings([1, 3], 2, "ZX") == [
        "Z1",
        "X1",
        "Z3",
        "X3",
        "Z1 Z3",
        "Z1 X3",
        "X1 Z3",
        "X1 X3",
    ]


@pytest.mark.parametrize(
    "k, paulis, message",
    [
        (0, "XYZ", "k must"),
        (1, "XQ", "paulis must"),
        (1, "XX", "paulis must"),
        (1, "", "paulis must"),
    ],
    ids=["k", "letter", "repeat", "empty"],
)
def test_invalid_arguments_raise(k, paulis, message):
    with pytest.raises(ValueError, match=message):
        pauli_strings(range(2), k, paulis)
