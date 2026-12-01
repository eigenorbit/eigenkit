"""Tests for `fading_memory` and `input_separability`."""

from __future__ import annotations

import numpy as np
import pytest
from qrc_reference import input_reset_reference, pauli, random_unitary

from eigenkit.configs import Encoding
from eigenkit.core.blocks import QubitUnitary, assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.observables import from_string
from eigenkit.reservoir import (
    MemoryCheck,
    Rolling,
    Stateless,
    fading_memory,
    input_separability,
    measure_reservoir,
    pauli_z_features,
    run_reservoir,
)


TEXTS = ["Z0", "Z1", "X2"]


def _reference(U, inputs, n_hidden):
    """The input-reset map in NumPy, with the features `Z0 Z1 X2`."""
    n = 1 + n_hidden
    observables = [pauli(n, {0: "Z"}), pauli(n, {1: "Z"}), pauli(n, {2: "X"})]
    return input_reset_reference(U, inputs, n_hidden, observables)


@pytest.fixture
def reservoir():
    q = random_unitary(3, np.random.default_rng(1))
    spec = assemble([Encoding(in_features=1), QubitUnitary(q, wires=(0, 1, 2))])
    circuit = Circuit(spec, [from_string(t) for t in TEXTS], "numpy")
    series = np.random.default_rng(0).uniform(-2, 2, (24, 1))
    return q, circuit, series


class TestFadingMemory:
    def test_flags_a_reservoir_without_input_reset(self, reservoir):
        _, circuit, series = reservoir

        def features(sequences):
            policy = Rolling(input_reset=False)
            return measure_reservoir(circuit, policy, sequences, np.empty(0))[0]

        check = fading_memory(features, series, steps=16)
        assert isinstance(check, MemoryCheck)
        assert not check.passed
        assert check.difference > 1e-3

    def test_input_reset_makes_every_past_input_fade(self):
        # Every input stays in the window, so only the reset can make it forget.
        # Two qubits: the reset leaves a difference of 7e-5, no reset one of 0.96.
        q = random_unitary(2, np.random.default_rng(1))
        spec = assemble([Encoding(in_features=1), QubitUnitary(q, wires=(0, 1))])
        observables = [from_string(t) for t in ["Z0", "Z1", "X1"]]
        circuit = Circuit(spec, observables, "numpy")
        series = np.random.default_rng(0).uniform(-2, 2, (14, 1))

        def check(policy):
            def features(sequences):
                return measure_reservoir(circuit, policy, sequences, np.empty(0))[0]

            return fading_memory(features, series, steps=10)

        assert 0 <= check(Rolling()).difference < 1e-4
        assert check(Rolling(input_reset=False)).difference > 0.9

    def test_flags_a_carried_rotation_whose_steps_commute(self):
        circuit = Circuit(
            assemble([Encoding(in_features=1)]), [from_string("Z0")], "numpy"
        )

        def features(sequences):
            policy = Rolling(input_reset=False)
            return measure_reservoir(circuit, policy, sequences, np.empty(0))[0]

        series = np.random.default_rng(0).uniform(-2, 2, (24, 1))
        assert not fading_memory(features, series, steps=16).passed

    def test_passes_the_numpy_reference(self, reservoir):
        U, _, series = reservoir

        def features(sequences):
            return np.stack([_reference(U, s[:, 0], 2) for s in sequences])

        check = fading_memory(features, series, steps=16)
        assert check.passed
        assert 0 <= check.difference < 1e-3

    def test_the_two_series_share_their_last_steps(self):
        seen = []

        def features(sequences):
            seen.append(sequences)
            return sequences

        series = np.arange(12.0).reshape(12, 1)
        fading_memory(features, series, steps=4)
        first, second = seen[0]
        np.testing.assert_array_equal(first[-4:], second[-4:])
        np.testing.assert_array_equal(second[:8], first[1:9])

    def test_validation(self):
        with pytest.raises(ValueError, match="steps"):
            fading_memory(lambda s: s, np.zeros((5, 1)), steps=5)
        with pytest.raises(ValueError, match="shape"):
            fading_memory(lambda s: s, np.zeros(5), steps=2)
        with pytest.raises(ValueError, match="two different"):
            fading_memory(
                lambda s: s, np.r_[np.zeros((9, 1)), np.ones((15, 1))], steps=16
            )


class TestInputSeparability:
    def test_passes_a_working_reservoir(self, reservoir):
        _, circuit, series = reservoir

        def features(sequences):
            policy = Rolling(window=3, input_reset=False)
            return measure_reservoir(circuit, policy, sequences, np.empty(0))[0]

        check = input_separability(features, series)
        assert check.passed
        assert check.difference > 1e-3

    def test_flags_an_input_blind_reservoir(self):
        spec = assemble([Encoding(in_features=1, rotation="RZ")])
        circuit = Circuit(spec, [from_string("Z0")], "numpy")

        def features(sequences):
            states = run_reservoir(circuit, Stateless(), sequences, np.empty(0))
            return pauli_z_features(states)

        series = np.random.default_rng(0).uniform(-2, 2, (10, 1))
        check = input_separability(features, series)
        assert not check.passed
        assert check.difference < 1e-12

    def test_the_two_series_differ_in_the_last_input_only(self):
        seen = []

        def features(sequences):
            seen.append(sequences)
            return sequences

        input_separability(features, np.arange(6.0).reshape(6, 1))
        first, second = seen[0]
        np.testing.assert_array_equal(first[:-1], second[:-1])
        assert second[-1, 0] == 0.0

    def test_needs_two_different_inputs(self):
        with pytest.raises(ValueError, match="different"):
            input_separability(lambda s: s, np.ones((5, 1)))
