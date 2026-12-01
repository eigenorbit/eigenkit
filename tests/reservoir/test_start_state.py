"""Tests for `start_state` of `run_reservoir` and `measure_reservoir`."""

from __future__ import annotations

import numpy as np
import pytest
from qrc_reference import random_unitary

from eigenkit.core.blocks import AngleEncoding, QubitUnitary, assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.observables import from_string
from eigenkit.reservoir import (
    ReservoirState,
    Rolling,
    Stateless,
    expectation_features,
    measure_reservoir,
    run_reservoir,
)


TEXTS = ["X1", "X2", "Y1", "Z1"]
PLUS_I_THEN_ONE = np.kron([1, 1j], [0, 1]) / np.sqrt(2)


def _identity_reservoir():
    spec = assemble(
        [AngleEncoding(in_features=1), QubitUnitary(np.eye(8), wires=(0, 1, 2))]
    )
    return Circuit(spec, [from_string(t) for t in TEXTS], "numpy")


def _run(policy):
    def features(circuit, start_state):
        states = run_reservoir(
            circuit, policy, np.ones((1, 1, 1)), np.empty(0), start_state=start_state
        )
        return expectation_features(states, TEXTS)[0, 0]

    return features


def _measure(policy):
    def features(circuit, start_state):
        values, _ = measure_reservoir(
            circuit, policy, np.ones((1, 1, 1)), np.empty(0), start_state=start_state
        )
        return values[0, 0]

    return features


PATHS = {
    "run Stateless": _run(Stateless()),
    "run Rolling": _run(Rolling(input_reset=False)),
    "measure Stateless": _measure(Stateless()),
    "measure Rolling, one pass on the density matrix": _measure(Rolling()),
}


@pytest.mark.parametrize("path", PATHS)
def test_hidden_qubits_start_in_the_start_state_on_every_path(path):
    # Qubit 1 in |+i> and qubit 2 in |1>: <X1> = <X2> = 0, <Y1> = 1, <Z1> = 0.
    features = PATHS[path](_identity_reservoir(), PLUS_I_THEN_ONE)
    np.testing.assert_allclose(features, [0, 0, 1, 0], atol=1e-12)


def test_a_carried_series_applies_the_start_state_at_its_first_step_only():
    U = random_unitary(3, np.random.default_rng(1))
    spec = assemble([AngleEncoding(in_features=1), QubitUnitary(U, wires=(0, 1, 2))])
    circuit = Circuit(spec, None, "numpy")
    sequences = np.random.default_rng(0).uniform(-2, 2, (2, 3, 1))
    hidden = np.random.default_rng(2).standard_normal(4) + 0.5j
    hidden /= np.linalg.norm(hidden)
    vector = np.tile(np.kron([1, 0], hidden), (2, 1))

    policy = Rolling(input_reset=False)
    started = run_reservoir(
        circuit,
        policy,
        sequences,
        np.empty(0),
        start_state=hidden,
    )
    continued = run_reservoir(
        circuit, policy, sequences, np.empty(0), ReservoirState(vector=vector)
    )
    np.testing.assert_allclose(started, continued, atol=1e-12)
    ignored = run_reservoir(
        circuit,
        policy,
        sequences,
        np.empty(0),
        ReservoirState(vector=vector),
        start_state="plus",
    )
    np.testing.assert_allclose(ignored, continued, atol=1e-12)


@pytest.mark.parametrize(
    "start_state",
    [np.array([1.0, 0.0]), np.array([1.0, 1.0, 0.0, 0.0]), "ones"],
    ids=["length", "norm", "name"],
)
def test_an_invalid_start_state_raises(start_state):
    with pytest.raises(ValueError, match="start_state"):
        run_reservoir(
            _identity_reservoir(),
            Stateless(),
            np.ones((1, 1, 1)),
            np.empty(0),
            start_state=start_state,
        )
