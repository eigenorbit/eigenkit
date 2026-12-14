"""The Python source that `to_code` writes for a Qiskit circuit."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eigenkit.interop import ConversionError, from_qiskit, to_code

from .test_to_code import run


pytest.importorskip("qiskit")


class TestQiskitCircuits:
    @pytest.mark.parametrize("seed", range(20))
    def test_from_a_random_qiskit_circuit(self, seed):

        from .test_qiskit import random_circuit

        circuit = random_circuit(np.random.default_rng(seed), 1 + seed % 5, 25)
        assert run(to_code(circuit)) == from_qiskit(circuit)

    def test_from_a_qiskit_circuit_with_parameters_and_its_own_gates(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter, ParameterVector

        theta, gamma = Parameter("theta"), Parameter("gamma")
        vector = ParameterVector("w", 3)
        inner = QuantumCircuit(2, name="pair")
        inner.h(0)
        inner.cx(0, 1)
        inner.rz(vector[2], 1)
        circuit = QuantumCircuit(3, name="ansatz")
        circuit.rzz(2 * gamma, 0, 1)
        circuit.rx(theta / 2 - gamma + math.pi / 2, 0)
        circuit.cp(vector[0], 0, 2)
        circuit.u(vector[1], 0.1, -math.pi / 2, 2)
        circuit.append(inner.to_gate(), [2, 0])
        circuit.append(inner.to_gate(), [0, 1])
        circuit.ecr(0, 1)
        circuit.unitary([[0, 1j], [1j, 0]], 1)
        circuit.unitary(np.eye(4)[[0, 3, 2, 1]], [2, 0])
        circuit.measure_all()
        code = to_code(circuit)
        assert run(code, "ansatz") == from_qiskit(circuit)
        assert "gamma, theta = ansatz.add_weights(2)" in code
        assert "w = ansatz.add_weights(3)" in code
        assert "ansatz.rzz(2 * gamma, 0, 1)" in code
        assert "def pair(qc, q0, q1):" in code
        assert code.count("pair(ansatz, ") == 2

    def test_a_gate_without_a_name_is_one_function_for_each_set_of_angles(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit import library

        circuit = QuantumCircuit(3)
        circuit.append(library.XXPlusYYGate(0.3, 0.1), [0, 1])
        circuit.append(library.XXPlusYYGate(-1.2, 0.7), [2, 0])
        circuit.append(library.XXPlusYYGate(0.3, 0.1), [1, 2])
        code = to_code(circuit)
        assert run(code) == from_qiskit(circuit)
        assert code.count("def xx_plus_yy") == 2
        assert "def xx_plus_yy_2(qc, q0, q1):" in code
        assert code.count("\nxx_plus_yy(qc, ") == 2
        assert code.count("\nxx_plus_yy_2(qc, ") == 1

    def test_a_circuit_named_like_the_builder_keeps_the_name(self):
        from qiskit import QuantumCircuit

        inner = QuantumCircuit(1, name="flip")
        inner.x(0)
        circuit = QuantumCircuit(1, name="qc")
        circuit.append(inner.to_gate(), [0])
        code = to_code(circuit)
        assert "qc = CircuitBuilder(n_qubits=1)\nflip(qc, 0)\n" in code

    def test_a_qiskit_circuit_gives_its_name_and_registers(self):
        from qiskit import QuantumCircuit, QuantumRegister

        circuit = QuantumCircuit(
            QuantumRegister(2, "data"), QuantumRegister(1, "anc"), name="my circuit"
        )
        circuit.h(0)
        circuit.cx(1, 2)
        code = to_code(circuit)
        assert "data = [0, 1]\nanc = [2]\n" in code
        assert "my_circuit = CircuitBuilder(n_qubits=3)" in code
        assert "my_circuit.cnot(data[1], anc[0])" in code

    def test_a_script_with_weights_runs(self, capsys):
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter

        circuit = QuantumCircuit(1)
        circuit.rx(Parameter("theta"), 0)
        code = to_code(circuit)
        assert "theta = qc.add_weights(1)[0]" in code
        run(code, main=True)
        assert capsys.readouterr().out.splitlines()[0] == "0  1.0000"

    def test_an_angle_of_qiskit_that_is_no_number_gives_no_source(self):
        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(1)
        circuit.rx(float("nan"), 0)
        with pytest.raises(ConversionError, match="not a finite number"):
            to_code(circuit)

    def test_a_circuit_named_like_a_name_of_the_script_runs(self, capsys):
        from qiskit import QuantumCircuit

        for name in ("outcome", "weights", "circuit", "probabilities", "np"):
            circuit = QuantumCircuit(1, name=name)
            circuit.x(0)
            code = to_code(circuit)
            assert f"{name}_ = CircuitBuilder(n_qubits=1)" in code
            run(code, f"{name}_", main=True)
            assert capsys.readouterr().out.splitlines()[0] == "1  1.0000"
