"""A one-qubit gate on a large state takes another path through the numpy simulator.

The gate is one matrix product. On a NumPy built with Accelerate that product
becomes very slow from `_LARGE_STATE` amplitudes on (see the comment there), so from
that size the product is computed from the two halves of the state. The two paths
must give the same numbers, so every test here runs the large-state path on small
states, where the other path is the reference, and on every build of NumPy.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from eigenkit.core.backends import numpy_backend
from eigenkit.core.backends.numpy_backend import (
    _matrix_on_axis,
    _matrix_on_axis_sliced,
)
from eigenkit.core.builder import CircuitBuilder
from eigenkit.core.channels import amplitude_damping
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import Gate
from eigenkit.core.noise import Noise
from eigenkit.core.observables import X, Z


MATRICES = {
    "hadamard": np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2),
    "rx": np.array([[0.8, -0.6j], [-0.6j, 0.8]]),
    "u": np.array(
        [[0.6, -0.8 * np.exp(0.3j)], [0.8 * np.exp(-1.1j), 0.6 * np.exp(-0.8j)]]
    ),
    "rz, diagonal": np.diag([np.exp(-0.2j), np.exp(0.2j)]),
    "phase shift, diagonal": np.diag([1, np.exp(0.7j)]),
    "x, no diagonal": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "y, no diagonal": np.array([[0, -1j], [1j, 0]]),
    "projector, not unitary": np.diag([0, 1]).astype(np.complex128),
    "real": np.array([[0.6, -0.8], [0.8, 0.6]]),
}


def random_state(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def reference(state: np.ndarray, matrix: np.ndarray, axis: int) -> np.ndarray:
    """The one matrix product, written out here so that it stays the reference
    whatever `_matrix_on_axis` does."""
    return np.moveaxis(np.tensordot(matrix, state, axes=([1], [axis])), 0, axis)


def use_large_state_path(monkeypatch, from_size: int = 1) -> None:
    """Send every state of `from_size` amplitudes or more through the large-state
    path, on any build of NumPy."""
    monkeypatch.setattr(numpy_backend, "_LARGE_STATE", from_size)
    monkeypatch.setattr(numpy_backend, "_large_product_is_slow", lambda: True)


class TestTheTwoPathsAgree:
    @pytest.mark.parametrize("name", sorted(MATRICES))
    @pytest.mark.parametrize("axis", range(5))
    def test_on_every_axis_of_a_state(self, name, axis):
        state = random_state((2,) * 5)
        np.testing.assert_allclose(
            _matrix_on_axis_sliced(state, MATRICES[name], axis),
            reference(state, MATRICES[name], axis),
            atol=1e-14,
        )

    @pytest.mark.parametrize("axis", [1, 2, 4])
    def test_on_a_batch_of_states(self, axis):
        # The batch axis comes first and has any length; qubit q is axis q + 1.
        state = random_state((3, 2, 2, 2, 2))
        np.testing.assert_allclose(
            _matrix_on_axis_sliced(state, MATRICES["u"], axis),
            reference(state, MATRICES["u"], axis),
            atol=1e-14,
        )

    def test_on_a_single_qubit(self):
        state = random_state((2,))
        np.testing.assert_allclose(
            _matrix_on_axis_sliced(state, MATRICES["hadamard"], 0),
            MATRICES["hadamard"] @ state,
            atol=1e-14,
        )

    @pytest.mark.parametrize("axis", range(4))
    def test_on_a_state_whose_memory_is_not_in_axis_order(self, axis):
        # What a gate receives after a SWAP or a matrix gate: a view with its
        # axes moved, not a contiguous array.
        state = np.moveaxis(random_state((2,) * 4), 0, 2).swapaxes(1, 3)
        assert not state.flags.c_contiguous
        np.testing.assert_allclose(
            _matrix_on_axis_sliced(state, MATRICES["u"], axis),
            reference(state, MATRICES["u"], axis),
            atol=1e-14,
        )


class TestTheLargeStatePath:
    def test_it_leaves_its_input_alone(self):
        state = random_state((2,) * 4)
        before = state.copy()
        for matrix in MATRICES.values():
            _matrix_on_axis_sliced(state, matrix, 2)
        np.testing.assert_array_equal(state, before)

    def test_its_result_shares_no_memory_with_the_input(self):
        state = random_state((2,) * 4)
        for matrix in (MATRICES["rz, diagonal"], np.eye(2, dtype=np.complex128)):
            assert not np.shares_memory(_matrix_on_axis_sliced(state, matrix, 1), state)

    def test_its_result_is_complex_and_contiguous(self):
        result = _matrix_on_axis_sliced(random_state((2,) * 4), MATRICES["real"], 3)
        assert result.dtype == np.complex128
        assert result.flags.c_contiguous
        assert result.shape == (2,) * 4

    def test_a_real_state_with_a_complex_matrix_becomes_complex(self):
        state = np.random.default_rng(1).normal(size=(2, 2, 2))
        result = _matrix_on_axis_sliced(state, MATRICES["rx"], 1)
        assert result.dtype == np.complex128
        np.testing.assert_allclose(
            result, reference(state, MATRICES["rx"], 1), atol=1e-14
        )


class TestWhichPathRuns:
    @pytest.fixture
    def calls(self, monkeypatch):
        seen = []

        def spy(state, matrix, axis):
            seen.append(state.size)
            return reference(state, matrix, axis)

        monkeypatch.setattr(numpy_backend, "_matrix_on_axis_sliced", spy)
        return seen

    def test_a_state_below_the_size_takes_the_matrix_product(self, calls, monkeypatch):
        use_large_state_path(monkeypatch, from_size=64)
        _matrix_on_axis(random_state((2,) * 5), MATRICES["hadamard"], 0)
        assert calls == []

    def test_a_state_of_the_size_takes_the_large_state_path(self, calls, monkeypatch):
        use_large_state_path(monkeypatch, from_size=64)
        _matrix_on_axis(random_state((2,) * 6), MATRICES["hadamard"], 0)
        assert calls == [64]

    def test_a_batch_counts_all_of_its_amplitudes(self, calls, monkeypatch):
        use_large_state_path(monkeypatch, from_size=64)
        _matrix_on_axis(random_state((4, 2, 2, 2, 2)), MATRICES["hadamard"], 1)
        assert calls == [64]

    def test_the_size_is_a_state_of_twenty_qubits(self):
        assert numpy_backend._LARGE_STATE == 2**20

    def test_a_large_state_keeps_the_matrix_product_without_accelerate(
        self, calls, monkeypatch
    ):
        monkeypatch.setattr(numpy_backend, "_LARGE_STATE", 64)
        monkeypatch.setattr(numpy_backend, "_large_product_is_slow", lambda: False)
        _matrix_on_axis(random_state((2,) * 6), MATRICES["hadamard"], 0)
        assert calls == []

    @pytest.mark.parametrize(
        "config, expected",
        [
            ({"Build Dependencies": {"blas": {"name": "accelerate"}}}, True),
            ({"Build Dependencies": {"blas": {"name": "Accelerate"}}}, True),
            ({"Build Dependencies": {"blas": {"name": "scipy-openblas"}}}, False),
            ({"Build Dependencies": {"blas": {"name": "mkl-sdl"}}}, False),
            ({"Build Dependencies": {"blas": {}}}, False),
            ({"Build Dependencies": {}}, False),
            ({}, False),
            ({"Build Dependencies": None}, False),
        ],
    )
    def test_only_a_numpy_built_with_accelerate_takes_it(self, config, expected):
        assert numpy_backend._is_accelerate(config) is expected

    def test_this_numpy_answers_without_an_error(self):
        numpy_backend._large_product_is_slow.cache_clear()
        assert numpy_backend._large_product_is_slow() in (True, False)


def _circuit(n_qubits: int = 4):
    """Every kind of gate that reaches the one-qubit product: fixed gates, rotations
    of a weight and of an input, a phase shift, and the two controlled rotations."""
    builder = CircuitBuilder(n_qubits)
    weights = builder.add_weights(2 * n_qubits)
    inputs = builder.add_inputs(n_qubits)
    for qubit in range(n_qubits):
        builder.h(qubit).ry(inputs[qubit], qubit).rz(weights[qubit], qubit)
    for qubit in range(n_qubits - 1):
        builder.cnot(qubit, qubit + 1)
        builder.cry(weights[n_qubits + qubit], qubit, qubit + 1)
        builder.cphase(0.4, qubit + 1, qubit)
    builder.swap(0, n_qubits - 1).s(1).x(2).phase_shift(weights[-1], 0).sdg(3).z(1)
    builder.rx(2.0 * inputs[0] + 0.1, 2)
    return builder


OBSERVABLES = [Z(0), X(1) * Z(3), 0.5 * Z(2) + X(0)]
WEIGHTS = np.linspace(-1.0, 1.3, 8)
INPUTS = np.array([0.3, -0.7, 1.1, 0.2])
BATCH = np.random.default_rng(5).uniform(-1, 1, (6, 4))


class TestAWholeCircuitGivesTheSameNumbers:
    """The same call with the default paths and with every state on the large-state
    path. `expected` is computed first, before the paths are changed."""

    def _compare(self, compute, monkeypatch, atol=1e-12):
        expected = compute()
        use_large_state_path(monkeypatch)
        np.testing.assert_allclose(compute(), expected, atol=atol)

    def test_the_statevector(self, monkeypatch):
        circuit = Circuit(_circuit().build(), OBSERVABLES)
        self._compare(lambda: circuit.statevector(WEIGHTS, INPUTS), monkeypatch)

    def test_the_expectation_values(self, monkeypatch):
        circuit = Circuit(_circuit().build(), OBSERVABLES)
        self._compare(lambda: circuit(WEIGHTS, INPUTS), monkeypatch)

    def test_a_batch_of_inputs(self, monkeypatch):
        circuit = Circuit(_circuit().build(), OBSERVABLES)
        self._compare(lambda: circuit(WEIGHTS, BATCH), monkeypatch)

    def test_the_gradients(self, monkeypatch):
        circuit = Circuit(_circuit().build(), OBSERVABLES)

        def jacobians():
            by_weight, by_input = circuit.jacobian(WEIGHTS, INPUTS, input_grad=True)
            return np.concatenate([np.ravel(by_weight), np.ravel(by_input)])

        self._compare(jacobians, monkeypatch)

    def test_the_gradients_of_a_batch(self, monkeypatch):
        compiled = Circuit(_circuit().build(), OBSERVABLES).compiled

        def jacobians():
            by_weight, by_input = compiled.jacobian(WEIGHTS, BATCH, need_input_grad=True)
            return np.concatenate([np.ravel(by_weight), np.ravel(by_input)])

        self._compare(jacobians, monkeypatch)

    def test_the_density_matrix_with_a_reset_and_a_channel(self, monkeypatch):
        builder = _circuit()
        builder.channel(amplitude_damping(0.2), 2).h(1).ry(0.3, 2)
        spec = builder.build()
        spec = replace(spec, gates=spec.gates + (Gate("Reset", (1,)), Gate("H", (1,))))
        circuit = Circuit(spec, OBSERVABLES)
        self._compare(lambda: circuit.density_matrix(WEIGHTS, INPUTS), monkeypatch)
        self._compare(lambda: circuit(WEIGHTS, BATCH), monkeypatch)

    def test_the_density_matrix_with_gate_noise(self, monkeypatch):
        from eigenkit.core.backends.numpy_backend import NumpyConfig

        noise = Noise(depolarizing=0.01, amplitude_damping=0.02)
        circuit = Circuit(_circuit().build(), OBSERVABLES, NumpyConfig(noise=noise))
        self._compare(lambda: circuit(WEIGHTS, INPUTS), monkeypatch)

    def test_the_probabilities(self, monkeypatch):
        circuit = Circuit(_circuit().build(), OBSERVABLES)
        self._compare(lambda: circuit.probabilities(WEIGHTS, INPUTS), monkeypatch)


@pytest.mark.slow
def test_a_state_of_twenty_qubits_matches_another_simulator(monkeypatch):
    """The real size. The path is taken on every build of NumPy here, so that the
    numbers are checked wherever the tests run."""
    pytest.importorskip("qulacs")
    monkeypatch.setattr(numpy_backend, "_large_product_is_slow", lambda: True)
    n_qubits = 20
    builder = CircuitBuilder(n_qubits)
    for qubit in range(n_qubits):
        builder.h(qubit).rz(0.1 * (qubit + 1), qubit).ry(0.2 * (qubit + 1), qubit)
    for qubit in range(n_qubits - 1):
        builder.cnot(qubit, qubit + 1)
    for qubit in range(n_qubits):
        builder.rx(0.3 - 0.05 * qubit, qubit).phase_shift(0.07 * qubit, qubit)
    spec = builder.build()
    assert 2**n_qubits >= numpy_backend._LARGE_STATE
    weights = np.zeros(0)
    np.testing.assert_allclose(
        Circuit(spec).statevector(weights),
        Circuit(spec, provider="qulacs").statevector(weights),
        atol=1e-10,
    )
