"""What the tests of the readers share: the gates to check, random circuits of
them, and the matrix and the state that Qiskit gives a circuit, in the qubit order
of eigenkit."""

from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import library as gates
from qiskit.quantum_info import Operator, Statevector

from eigenkit.core.circuit import Circuit


# The gates that the reader knows by name: the class in Qiskit and its number of
# angles.
KNOWN = {
    "IGate": 0, "XGate": 0, "YGate": 0, "ZGate": 0, "HGate": 0, "SGate": 0,
    "SdgGate": 0, "TGate": 0, "TdgGate": 0, "SXGate": 0, "SXdgGate": 0,
    "RXGate": 1, "RYGate": 1, "RZGate": 1, "PhaseGate": 1, "U1Gate": 1,
    "U2Gate": 2, "U3Gate": 3, "UGate": 3, "RGate": 2,
    "CXGate": 0, "CYGate": 0, "CZGate": 0, "CHGate": 0, "SwapGate": 0,
    "iSwapGate": 0, "DCXGate": 0, "CSXGate": 0,
    "CRXGate": 1, "CRYGate": 1, "CRZGate": 1, "CPhaseGate": 1, "CU1Gate": 1,
    "CU3Gate": 3, "CUGate": 4,
    "RXXGate": 1, "RYYGate": 1, "RZZGate": 1, "RZXGate": 1,
    "CCXGate": 0, "CCZGate": 0, "CSwapGate": 0, "C3XGate": 0, "C4XGate": 0,
    "RCCXGate": 0, "RC3XGate": 0, "C3SXGate": 0,
}  # fmt: skip
# Gates that the reader has no name for: it follows the definition of Qiskit.
DEFINED = {
    "ECRGate": 0, "CSGate": 0, "CSdgGate": 0, "XXPlusYYGate": 2,
    "XXMinusYYGate": 2,
}  # fmt: skip


def unitary_of(spec) -> np.ndarray:
    dimension = 2**spec.n_qubits
    circuit = Circuit(spec)
    columns = [
        circuit.statevector(np.zeros(0), initial_state=np.eye(dimension)[k])
        for k in range(dimension)
    ]
    return np.array(columns).T


def qiskit_unitary(circuit) -> np.ndarray:
    """The matrix of a Qiskit circuit with qubit 0 as the most significant bit."""
    return Operator(circuit).reverse_qargs().data


def qiskit_state(circuit) -> np.ndarray:
    return Statevector(circuit).reverse_qargs().data


def state(spec, weights=()) -> np.ndarray:
    return Circuit(spec).statevector(np.array(weights, dtype=float))


def one_gate(class_name: str, n_angles: int, rng) -> QuantumCircuit:
    gate = getattr(gates, class_name)(*rng.uniform(-math.pi, math.pi, n_angles))
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, list(rng.permutation(gate.num_qubits)))
    return circuit


def random_circuit(rng, n_qubits: int, n_gates: int) -> QuantumCircuit:
    """A circuit of `n_gates` gates drawn from `KNOWN`, on random qubits."""
    names = [
        name
        for name in KNOWN
        if getattr(gates, name)(*[0.1] * KNOWN[name]).num_qubits <= n_qubits
    ]
    circuit = QuantumCircuit(n_qubits)
    for name in rng.choice(names, n_gates):
        gate = getattr(gates, name)(*rng.uniform(-math.pi, math.pi, KNOWN[name]))
        qubits = rng.choice(n_qubits, gate.num_qubits, replace=False)
        circuit.append(gate, [int(q) for q in qubits])
    return circuit


def assert_same_up_to_a_phase(actual: np.ndarray, expected: np.ndarray) -> None:
    pivot = np.unravel_index(np.argmax(np.abs(expected)), expected.shape)
    phase = actual[pivot] / expected[pivot]
    assert abs(phase) == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(actual, phase * expected, atol=1e-9)
