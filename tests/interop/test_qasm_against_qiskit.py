"""The OpenQASM reader against Qiskit: the text that Qiskit writes for a circuit must
give the matrix and the state that Qiskit computes for it. This is what checks the
table of standard gates, name by name."""

from __future__ import annotations

import numpy as np
import pytest

from eigenkit.interop import from_qasm


pytest.importorskip("qiskit")

from qiskit import qasm2  # noqa: E402

from .qiskit_reference import (  # noqa: E402
    KNOWN,
    assert_same_up_to_a_phase,
    one_gate,
    qiskit_state,
    qiskit_unitary,
    random_circuit,
    state,
    unitary_of,
)


@pytest.mark.parametrize("name", sorted(KNOWN))
def test_a_gate_written_by_qiskit_reads_as_its_matrix(name):
    circuit = one_gate(name, KNOWN[name], np.random.default_rng(13))
    assert_same_up_to_a_phase(
        unitary_of(from_qasm(qasm2.dumps(circuit))), qiskit_unitary(circuit)
    )


class TestRandomCircuits:
    @pytest.mark.parametrize("seed", range(40))
    def test_openqasm_written_by_qiskit_gives_the_same_state(self, seed):
        rng = np.random.default_rng(1000 + seed)
        circuit = random_circuit(rng, n_qubits=1 + seed % 5, n_gates=30)
        assert_same_up_to_a_phase(
            state(from_qasm(qasm2.dumps(circuit))), qiskit_state(circuit)
        )
