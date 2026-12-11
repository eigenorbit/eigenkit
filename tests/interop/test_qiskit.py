"""Reading Qiskit circuits, checked against Qiskit itself.

Every gate that the reader knows by name must give the matrix that Qiskit gives
it, global phase included, and a random circuit over all of them must give the
state that Qiskit computes. The same random circuits, written as OpenQASM 2.0 by
Qiskit, check the OpenQASM reader against the same states.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from eigenkit.core.ir import Constant, InputRef, Negate, Scale, Sum, WeightRef
from eigenkit.interop import ConversionError, from_qiskit


qiskit = pytest.importorskip("qiskit")

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister  # noqa: E402
from qiskit.circuit import Parameter, ParameterVector  # noqa: E402
from qiskit.circuit import library as gates  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

from .qiskit_reference import (  # noqa: E402
    DEFINED,
    KNOWN,
    assert_same_up_to_a_phase,
    one_gate,
    qiskit_state,
    qiskit_unitary,
    random_circuit,
    state,
    unitary_of,
)


class TestGates:
    @pytest.mark.parametrize("name", sorted(KNOWN))
    def test_a_known_gate_is_the_matrix_of_qiskit_with_its_phase(self, name):
        circuit = one_gate(name, KNOWN[name], np.random.default_rng(7))
        np.testing.assert_allclose(
            unitary_of(from_qiskit(circuit)), qiskit_unitary(circuit), atol=1e-12
        )

    @pytest.mark.parametrize("name", sorted(DEFINED))
    def test_a_gate_without_a_name_follows_its_definition(self, name):
        circuit = one_gate(name, DEFINED[name], np.random.default_rng(11))
        assert_same_up_to_a_phase(
            unitary_of(from_qiskit(circuit)), qiskit_unitary(circuit)
        )

    @pytest.mark.parametrize("name", sorted(KNOWN))
    def test_a_known_gate_needs_no_matrix_gate_and_no_cphase(self, name):
        spec = from_qiskit(one_gate(name, KNOWN[name], np.random.default_rng(3)))
        used = {gate.name for gate in spec.gates}
        assert not used & {"CPHASE", "QubitUnitary", "ControlledQubitUnitary"}

    def test_two_gates_without_a_name_and_other_angles_are_two_definitions(self):
        circuit = QuantumCircuit(3)
        circuit.append(gates.XXPlusYYGate(0.3, 0.1), [0, 1])
        circuit.append(gates.XXPlusYYGate(-1.2, 0.7), [2, 0])
        circuit.append(gates.XXPlusYYGate(0.3, 0.1), [1, 2])
        circuit.append(gates.ECRGate(), [0, 2])
        circuit.append(gates.ECRGate(), [1, 0])
        assert_same_up_to_a_phase(
            unitary_of(from_qiskit(circuit)), qiskit_unitary(circuit)
        )

    def test_a_gate_with_a_matrix_inside_can_be_used_twice(self):
        inner = QuantumCircuit(2, name="block")
        inner.unitary(np.eye(4)[[0, 3, 2, 1]], [0, 1])
        circuit = QuantumCircuit(4)
        circuit.h(range(4))
        circuit.append(inner.to_gate(), [0, 1])
        circuit.append(inner.to_gate(), [2, 3])
        assert_same_up_to_a_phase(
            unitary_of(from_qiskit(circuit)), qiskit_unitary(circuit)
        )

    @pytest.mark.parametrize("name", ["reset", "barrier", "measure", "delay", "unitary"])
    def test_a_gate_of_the_user_named_like_an_instruction_is_its_definition(self, name):
        from qiskit.circuit import Gate

        definition = QuantumCircuit(1)
        definition.x(0)
        gate = Gate(name, 1, [])
        gate.definition = definition
        circuit = QuantumCircuit(1)
        circuit.append(gate, [0])
        assert [g.name for g in from_qiskit(circuit).gates] == ["X"]

    def test_an_open_control_follows_its_definition(self):
        circuit = QuantumCircuit(3)
        circuit.append(gates.XGate().control(2, ctrl_state="01"), [0, 1, 2])
        circuit.append(gates.RYGate(0.4).control(1, ctrl_state=0), [2, 0])
        assert_same_up_to_a_phase(
            unitary_of(from_qiskit(circuit)), qiskit_unitary(circuit)
        )

    @pytest.mark.parametrize("n_qubits", [1, 2])
    def test_a_matrix_gate_keeps_its_matrix(self, n_qubits):
        from qiskit.quantum_info import random_unitary

        matrix = random_unitary(2**n_qubits, seed=5).data
        circuit = QuantumCircuit(3)
        circuit.h(range(3))
        circuit.unitary(matrix, [2, 0][:n_qubits])
        spec = from_qiskit(circuit)
        assert spec.gates[-1].name == "QubitUnitary"
        np.testing.assert_allclose(unitary_of(spec), qiskit_unitary(circuit), atol=1e-12)


class TestRandomCircuits:
    @pytest.mark.parametrize("seed", range(40))
    def test_the_state_is_the_state_of_qiskit(self, seed):
        rng = np.random.default_rng(seed)
        circuit = random_circuit(rng, n_qubits=1 + seed % 5, n_gates=30)
        np.testing.assert_allclose(
            state(from_qiskit(circuit)), qiskit_state(circuit), atol=1e-9
        )

    @pytest.mark.parametrize("portable", [True, False])
    def test_the_native_controlled_phase_gives_the_same_state(self, portable):
        circuit = random_circuit(np.random.default_rng(99), n_qubits=4, n_gates=60)
        np.testing.assert_allclose(
            state(from_qiskit(circuit, portable=portable)),
            qiskit_state(circuit),
            atol=1e-9,
        )


class TestStructure:
    def test_a_qubit_keeps_its_index(self):
        circuit = QuantumCircuit(3)
        circuit.x(2)
        # Qiskit writes qubit 0 last, eigenkit writes it first.
        np.testing.assert_allclose(np.abs(state(from_qiskit(circuit))), np.eye(8)[0b001])
        assert Statevector(circuit).probabilities_dict() == {"100": 1.0}

    def test_the_measurements_at_the_end_are_left_out(self):
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.measure_all()
        assert [g.name for g in from_qiskit(circuit).gates] == ["H", "CNOT"]

    def test_a_measurement_in_the_middle_is_kept(self):
        circuit = QuantumCircuit(
            QuantumRegister(2), ClassicalRegister(1, "a"), ClassicalRegister(2, "b")
        )
        circuit.h(0)
        circuit.measure(0, 2)
        circuit.reset(0)
        circuit.cx(0, 1)
        circuit.measure(1, 0)
        spec = from_qiskit(circuit)
        assert [g.name for g in spec.gates] == [
            "H", "Measure", "Reset", "CNOT", "Measure",
        ]  # fmt: skip
        assert [g.data for g in spec.gates if g.name == "Measure"] == [(2,), (0,)]

    def test_a_circuit_inside_a_circuit_is_expanded(self):
        inner = QuantumCircuit(2, name="pair")
        inner.h(0)
        inner.cx(0, 1)
        circuit = QuantumCircuit(3)
        circuit.append(inner.to_gate(), [2, 0])
        circuit.append(inner.to_instruction(), [0, 1])
        spec = from_qiskit(circuit)
        assert [(g.name, g.qubits) for g in spec.gates] == [
            ("H", (2,)), ("CNOT", (2, 0)), ("H", (0,)), ("CNOT", (0, 1)),
        ]  # fmt: skip

    def test_the_global_phase_is_left_out(self):
        circuit = QuantumCircuit(1, global_phase=0.3)
        circuit.h(0)
        assert_same_up_to_a_phase(state(from_qiskit(circuit)), qiskit_state(circuit))
        assert [g.name for g in from_qiskit(circuit).gates] == ["H"]


class TestParameters:
    def test_the_parameters_are_the_weights_in_the_order_of_qiskit(self):
        theta, alpha = Parameter("theta"), Parameter("alpha")
        vector = ParameterVector("w", 2)
        circuit = QuantumCircuit(2)
        circuit.rx(theta, 0)
        circuit.ry(vector[1], 1)
        circuit.rz(alpha, 0)
        circuit.crz(vector[0], 0, 1)
        assert [p.name for p in circuit.parameters] == ["alpha", "theta", "w[0]", "w[1]"]
        spec = from_qiskit(circuit)
        assert (spec.n_weights, spec.n_inputs) == (4, 0)
        assert spec.gates[0].params == (WeightRef(1),)
        assert spec.gates[1].params == (WeightRef(3),)
        assert spec.gates[2].params == (WeightRef(0),)
        values = [0.3, -0.8, 1.9, 0.5]
        bound = circuit.assign_parameters(dict(zip(circuit.parameters, values)))
        np.testing.assert_allclose(state(spec, values), qiskit_state(bound), atol=1e-12)

    def test_a_linear_expression_keeps_its_weights(self):
        theta, gamma = Parameter("theta"), Parameter("gamma")
        circuit = QuantumCircuit(2)
        circuit.h([0, 1])
        circuit.rzz(2 * gamma, 0, 1)
        circuit.rx(theta / 2 - gamma + math.pi / 2, 0)
        circuit.ry(-theta, 1)
        spec = from_qiskit(circuit)
        assert spec.gates[3].params == (Scale(WeightRef(0), 2.0),)
        assert spec.gates[5].params == (
            Sum((Negate(WeightRef(0)), Scale(WeightRef(1), 0.5), Constant(math.pi / 2))),
        )
        assert spec.gates[6].params == (Negate(WeightRef(1)),)
        values = [0.7, -0.4]
        bound = circuit.assign_parameters({gamma: 0.7, theta: -0.4})
        np.testing.assert_allclose(state(spec, values), qiskit_state(bound), atol=1e-12)

    def test_a_parameter_with_a_value_is_a_number(self):
        theta = Parameter("theta")
        circuit = QuantumCircuit(1)
        circuit.rx(2 * theta, 0)
        bound = circuit.assign_parameters({theta: 0.25})
        spec = from_qiskit(bound)
        assert spec.n_weights == 0
        assert spec.gates[0].params[0].value == 0.5

    def test_an_expression_that_is_not_linear_is_an_error(self):
        theta = Parameter("theta")
        circuit = QuantumCircuit(1)
        circuit.rx(theta * theta, 0)
        with pytest.raises(ConversionError, match="not a linear expression"):
            from_qiskit(circuit)

    def test_no_weight_becomes_an_input(self):
        circuit = QuantumCircuit(1)
        circuit.rx(Parameter("x"), 0)
        assert not isinstance(from_qiskit(circuit).gates[0].params[0], InputRef)


class TestErrors:
    def test_control_flow_is_an_error(self):
        circuit = QuantumCircuit(1, 1)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.x(0)
        with pytest.raises(ConversionError, match="control flow"):
            from_qiskit(circuit)

    def test_a_delay_is_an_error(self):
        circuit = QuantumCircuit(1)
        circuit.delay(100, 0)
        with pytest.raises(ConversionError, match="delay"):
            from_qiskit(circuit)

    def test_a_gate_without_a_definition_says_how_to_go_on(self):
        circuit = QuantumCircuit(3)
        circuit.append(gates.PermutationGate([2, 0, 1]), [0, 1, 2])
        with pytest.raises(ConversionError, match="'permutation'.*qiskit.transpile"):
            from_qiskit(circuit)
        from qiskit import transpile

        rewritten = transpile(circuit, basis_gates=["u", "cx"], optimization_level=0)
        assert_same_up_to_a_phase(
            unitary_of(from_qiskit(rewritten)), qiskit_unitary(circuit)
        )

    def test_a_matrix_gate_on_many_qubits_is_refused(self):
        circuit = QuantumCircuit(7)
        circuit.unitary(np.eye(2**7), range(7))
        with pytest.raises(ConversionError, match="16,384 numbers.*qiskit.transpile"):
            from_qiskit(circuit)

    def test_thousands_of_gates_of_one_name_are_read_quickly(self):
        import time

        circuit = QuantumCircuit(2)
        for k in range(3000):
            circuit.append(gates.XXPlusYYGate(0.001 * (k + 1), 0.1), [0, 1])
        start = time.perf_counter()
        spec = from_qiskit(circuit)
        assert time.perf_counter() - start < 20
        assert len(spec.gates) == 3000 * 18

    @staticmethod
    def _doubling(levels, measure=False):
        """A gate that holds the gate of the level below twice, `levels` deep."""
        inner = QuantumCircuit(1, 1 if measure else 0)
        inner.x(0)
        if measure:
            inner.measure(0, 0)
        gate = inner.to_instruction() if measure else inner.to_gate()
        for _ in range(levels):
            level = QuantumCircuit(1, 1 if measure else 0)
            bits = [0] if measure else []
            level.append(gate, [0], bits)
            level.append(gate, [0], bits)
            gate = level.to_instruction() if measure else level.to_gate()
        top = QuantumCircuit(1, 1 if measure else 0)
        top.append(gate, [0], [0] if measure else [])
        return top

    @pytest.mark.parametrize("measure", [False, True])
    def test_nested_gates_past_the_gate_limit_are_refused(self, measure, monkeypatch):
        # Qiskit copies a gate with its definition at each append, so 12 levels
        # are 4,096 instructions; a lower limit keeps the test fast.
        import eigenkit.interop._qiskit as reader

        monkeypatch.setattr(reader, "MAX_GATES", 1000)
        with pytest.raises(ConversionError, match="more than"):
            from_qiskit(self._doubling(12, measure))
        assert len(from_qiskit(self._doubling(6, measure)).gates) >= 64

    def test_gates_nested_too_deeply_are_an_error(self):
        import sys

        # Qiskit copies the whole chain at each level with `deepcopy`, which needs
        # more stack than reading it, so the circuit is built with a higher limit.
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(20_000)
        try:
            gate = QuantumCircuit(1)
            gate.x(0)
            gate = gate.to_gate()
            for _ in range(400):
                level = QuantumCircuit(1)
                level.append(gate, [0])
                gate = level.to_gate()
            circuit = QuantumCircuit(1)
            circuit.append(gate, [0])
        finally:
            sys.setrecursionlimit(limit)
        with pytest.raises(ConversionError, match="nested too deeply"):
            from_qiskit(circuit)

    def test_reading_gives_no_deprecation_warning(self):
        import warnings

        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.rz(0.3, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            from_qiskit(circuit)

    def test_something_that_is_no_circuit_is_a_type_error(self):
        with pytest.raises(TypeError, match="expected a qiskit.QuantumCircuit"):
            from_qiskit(gates.XGate())

    def test_a_circuit_without_qubits_is_an_error(self):
        with pytest.raises(ConversionError, match="no qubits"):
            from_qiskit(QuantumCircuit())
