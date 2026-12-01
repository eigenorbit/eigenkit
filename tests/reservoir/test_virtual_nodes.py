"""Tests for `Rolling(virtual_nodes=...)`: the run record and the errors."""

from __future__ import annotations

import numpy as np
import pytest
from qrc_reference import random_unitary

from eigenkit.core.blocks import AngleEncoding, QubitUnitary, assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.observables import from_string
from eigenkit.reservoir import Rolling, measure_reservoir


TEXTS = ["Z0", "Z1", "X1 X2", "Y0 Z2"]
OBSERVABLES = [from_string(t) for t in TEXTS]


@pytest.fixture
def unitary():
    return random_unitary(3, np.random.default_rng(1))


def _circuit(*blocks):
    return Circuit(assemble(list(blocks)), OBSERVABLES, "numpy")


def _features(circuit, policy, sequences):
    return measure_reservoir(circuit, policy, sequences, np.empty(0))


@pytest.mark.parametrize("window", [3, None], ids=["window", "one pass"])
def test_the_run_record_counts_the_circuits_of_every_node(unitary, window):
    circuit = _circuit(
        AngleEncoding(in_features=1), QubitUnitary(unitary, wires=(0, 1, 2))
    )
    sequences = np.random.default_rng(0).uniform(-2, 2, (2, 5, 1))
    _, single = _features(circuit, Rolling(window, input_reset=True), sequences)
    _, triple = _features(
        circuit, Rolling(window, input_reset=True, virtual_nodes=3), sequences
    )
    assert triple.circuits == 3 * single.circuits


def test_virtual_nodes_need_a_gate_after_the_last_input_gate(unitary):
    circuit = _circuit(
        QubitUnitary(unitary, wires=(0, 1, 2)), AngleEncoding(in_features=1)
    )
    with pytest.raises(ValueError, match="after the last"):
        _features(
            circuit,
            Rolling(2, input_reset=True, virtual_nodes=2),
            np.zeros((1, 3, 1)),
        )


def test_fewer_than_one_virtual_node_raises():
    with pytest.raises(ValueError, match="virtual_nodes"):
        Rolling(2, virtual_nodes=0)
