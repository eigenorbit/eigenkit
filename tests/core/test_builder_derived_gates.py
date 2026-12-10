"""The builder gates that are made of other gates, and the operations that are not
unitary.

The intermediate representation has no gate of its own for `Y`, `T`, `CZ` and the
others below: `CircuitBuilder` adds each as a short sequence of the gates it has.
Each sequence must be the gate exactly, global phase included, because a phase
that is global for one gate becomes a relative phase as soon as the gate is
controlled or two branches interfere.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from eigenkit.core.builder import CircuitBuilder
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import ALL_GATES, Scale, WeightRef


THETA, PHI, LAM = 0.37, -1.21, 2.05

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
P0 = np.diag([1, 0]).astype(complex)
P1 = np.diag([0, 1]).astype(complex)


def _rotation(pauli: np.ndarray, angle: float) -> np.ndarray:
    return math.cos(angle / 2) * np.eye(len(pauli)) - 1j * math.sin(angle / 2) * pauli


def _controlled(gate: np.ndarray) -> np.ndarray:
    """The gate on the second qubit, controlled by the first (qubit 0 first)."""
    return np.kron(P0, I2) + np.kron(P1, gate)


def _u(theta: float, phi: float, lam: float) -> np.ndarray:
    cos, sin = math.cos(theta / 2), math.sin(theta / 2)
    return np.array(
        [
            [cos, -np.exp(1j * lam) * sin],
            [np.exp(1j * phi) * sin, np.exp(1j * (phi + lam)) * cos],
        ]
    )


_SWAP = np.eye(4)[[0, 2, 1, 3]]
_CSWAP = np.kron(P0, np.eye(4)) + np.kron(P1, _SWAP)

# name -> (number of qubits, the call on the builder, the matrix with qubit 0 as
# the most significant bit)
CASES = {
    "y": (1, lambda qc: qc.y(0), Y),
    "t": (1, lambda qc: qc.t(0), np.diag([1, np.exp(1j * math.pi / 4)])),
    "tdg": (1, lambda qc: qc.tdg(0), np.diag([1, np.exp(-1j * math.pi / 4)])),
    "sx": (1, lambda qc: qc.sx(0), SX),
    "sxdg": (1, lambda qc: qc.sxdg(0), SX.conj().T),
    "u": (1, lambda qc: qc.u(THETA, PHI, LAM, 0), _u(THETA, PHI, LAM)),
    "cz": (2, lambda qc: qc.cz(0, 1), _controlled(Z)),
    "cy": (2, lambda qc: qc.cy(0, 1), _controlled(Y)),
    "ch": (2, lambda qc: qc.ch(0, 1), _controlled(H)),
    "crz": (2, lambda qc: qc.crz(THETA, 0, 1), _controlled(_rotation(Z, THETA))),
    "crx": (2, lambda qc: qc.crx(THETA, 0, 1), _controlled(_rotation(X, THETA))),
    "rzz": (2, lambda qc: qc.rzz(THETA, 0, 1), _rotation(np.kron(Z, Z), THETA)),
    "rxx": (2, lambda qc: qc.rxx(THETA, 0, 1), _rotation(np.kron(X, X), THETA)),
    "ryy": (2, lambda qc: qc.ryy(THETA, 0, 1), _rotation(np.kron(Y, Y), THETA)),
    "cswap": (3, lambda qc: qc.cswap(0, 1, 2), _CSWAP),
}


def unitary_of(spec) -> np.ndarray:
    """The matrix of a circuit without weights, from its action on each basis state."""
    dimension = 2**spec.n_qubits
    circuit = Circuit(spec)
    columns = [
        circuit.statevector(np.zeros(0), initial_state=np.eye(dimension)[k])
        for k in range(dimension)
    ]
    return np.array(columns).T


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_derived_gate_is_its_matrix_with_the_global_phase(name):
    n_qubits, call, expected = CASES[name]
    builder = CircuitBuilder(n_qubits)
    call(builder)
    np.testing.assert_allclose(unitary_of(builder.build()), expected, atol=1e-12)


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_derived_gate_uses_only_gates_that_every_provider_declares(name):
    n_qubits, call, _ = CASES[name]
    builder = CircuitBuilder(n_qubits)
    call(builder)
    names = {gate.name for gate in builder.build().gates}
    assert names <= ALL_GATES - {
        "CPHASE",
        "MCX",
        "MCZ",
        "QubitUnitary",
        "ControlledQubitUnitary",
    }


def test_a_derived_gate_acts_on_the_qubits_it_is_given():
    builder = CircuitBuilder(3)
    builder.cy(2, 0)
    reference = CircuitBuilder(3)
    reference.sdg(0).cnot(2, 0).s(0)
    assert builder.build() == reference.build()


def test_a_derived_rotation_takes_a_weight():
    builder = CircuitBuilder(2)
    (weight,) = builder.add_weights(1)
    builder.crz(weight, 0, 1)
    angles = [gate.params[0] for gate in builder.build().gates if gate.params]
    assert angles == [Scale(WeightRef(0), 0.5), Scale(WeightRef(0), -0.5)]
    circuit = Circuit(builder.build())
    reference = CircuitBuilder(2)
    reference.crz(0.8, 0, 1)
    np.testing.assert_allclose(
        circuit.statevector(np.array([0.8]), initial_state=np.ones(4) / 2),
        Circuit(reference.build()).statevector(np.zeros(0), initial_state=np.ones(4) / 2),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda qc: qc.cz(0, 0),
        lambda qc: qc.cy(1, 1),
        lambda qc: qc.rzz(0.1, 1, 1),
        lambda qc: qc.cswap(0, 1, 1),
    ],
)
def test_a_derived_gate_rejects_a_repeated_qubit(call):
    with pytest.raises(ValueError, match="distinct"):
        call(CircuitBuilder(2))


@pytest.mark.parametrize(
    "call",
    [
        lambda qc: qc.y(2),
        lambda qc: qc.cz(0, 2),
        lambda qc: qc.ch(2, 0),
        lambda qc: qc.rxx(0.1, 0, 5),
        lambda qc: qc.u(0.1, 0.2, 0.3, 2),
    ],
)
def test_a_wrong_qubit_leaves_the_builder_as_it_was(call):
    builder = CircuitBuilder(2)
    with pytest.raises(ValueError, match="out of range"):
        call(builder)
    assert len(builder) == 0


class TestMeasureResetBarrier:
    def test_measure_writes_the_classical_bit(self):
        builder = CircuitBuilder(2)
        builder.measure(1, 0)
        (gate,) = builder.build().gates
        assert (gate.name, gate.qubits, gate.data) == ("Measure", (1,), (0,))

    def test_measure_can_reset_the_qubit(self):
        builder = CircuitBuilder(1)
        builder.measure(0, 3, reset=True)
        assert builder.build().gates[0].data == (3, True)

    @pytest.mark.parametrize("bit", [-1, 0.5, True, "0"])
    def test_measure_rejects_a_bit_that_is_not_an_index(self, bit):
        with pytest.raises(ValueError, match="classical bit"):
            CircuitBuilder(1).measure(0, bit)

    def test_reset_runs_on_the_numpy_simulator(self):
        builder = CircuitBuilder(1)
        builder.x(0).reset(0)
        (gate,) = builder.build().gates[1:]
        assert (gate.name, gate.qubits) == ("Reset", (0,))
        assert Circuit(builder.build())(np.zeros(0)) == pytest.approx([1.0])

    def test_barrier_spans_the_circuit_by_default(self):
        builder = CircuitBuilder(3)
        builder.barrier()
        builder.barrier(2, 0)
        first, second = builder.build().gates
        assert (first.name, first.qubits) == ("Barrier", (0, 1, 2))
        assert second.qubits == (2, 0)

    def test_barrier_leaves_the_state_alone(self):
        builder = CircuitBuilder(2)
        builder.h(0).barrier().cnot(0, 1)
        state = Circuit(builder.build()).statevector(np.zeros(0))
        np.testing.assert_allclose(state, [1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)])

    def test_barrier_rejects_a_repeated_qubit(self):
        with pytest.raises(ValueError, match="distinct"):
            CircuitBuilder(2).barrier(0, 0)


class TestUnitary:
    def test_the_first_qubit_is_the_most_significant_bit(self):
        # |q0 q1> -> |q0, q0 xor q1> when qubit 0 is the control.
        cnot = np.eye(4)[[0, 1, 3, 2]]
        builder = CircuitBuilder(2)
        builder.x(0).unitary(cnot, 0, 1)
        state = Circuit(builder.build()).statevector(np.zeros(0))
        np.testing.assert_allclose(state, [0, 0, 0, 1])

    def test_it_is_the_gate_of_the_qubit_unitary_block(self):
        from eigenkit.core.blocks import QubitUnitary, assemble

        builder = CircuitBuilder(2)
        builder.unitary(SX, 1)
        assert builder.build().gates == assemble([QubitUnitary(SX, wires=(1,))]).gates

    def test_it_rejects_a_matrix_that_is_not_unitary(self):
        with pytest.raises(ValueError, match="not unitary"):
            CircuitBuilder(1).unitary([[1, 1], [0, 1]], 0)

    def test_it_rejects_a_matrix_of_the_wrong_size(self):
        with pytest.raises(ValueError, match="expected a 4"):
            CircuitBuilder(2).unitary(np.eye(2), 0, 1)

    def test_it_needs_a_qubit(self):
        with pytest.raises(ValueError, match="at least one qubit"):
            CircuitBuilder(1).unitary(np.eye(2))
