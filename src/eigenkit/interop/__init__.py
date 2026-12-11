"""Read a circuit from OpenQASM 2.0 or from Qiskit.

`from_qasm` and `from_qiskit` return the circuit as a
[`CircuitSpec`][eigenkit.core.ir.CircuitSpec], which `Circuit` runs on any
provider.

A gate that eigenkit has no gate for is built from the gates it has, exactly:
no gate is approximated. Classical control and delays have no counterpart in
eigenkit and raise a [`ConversionError`][eigenkit.interop.ConversionError].

Example:
    ```python
    from eigenkit import Circuit
    from eigenkit.interop import from_qasm

    spec = from_qasm('''
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    h q[0];
    cx q[0], q[1];
    ''')
    circuit = Circuit(spec)
    ```

OpenQASM 2.0 needs no other package. A Qiskit circuit needs Qiskit, which whoever
has such a circuit has installed. PennyLane exports OpenQASM 2.0, so a PennyLane
circuit comes in that way.
"""

from __future__ import annotations

from ..core.ir import CircuitSpec
from ._expr import ConversionError
from ._program import replay
from ._qasm import read_qasm


__all__ = ["ConversionError", "from_qasm", "from_qiskit"]


def from_qasm(source: str, *, portable: bool = True) -> CircuitSpec:
    """Read an OpenQASM 2.0 program as a `CircuitSpec`.

    The qubits keep their order: the registers follow one another as the program
    declares them. A measurement that no gate follows is left out, because
    eigenkit measures every qubit at the end of a circuit.

    Args:
        source: The text of the program.
        portable: If True, a controlled phase gate (`cp`, `cu1`) is built from
            phase shifts and CNOT gates, which every provider runs. If False, it is
            the `cphase` gate of eigenkit, which Braket, IBM and IQM devices do
            not take. Default: `True`.

    Returns:
        The circuit, which has no weights and no inputs.

    Raises:
        ConversionError: If the text is not OpenQASM 2.0, or uses something that
            eigenkit has no gate for. The message gives the line.
    """
    return replay(read_qasm(source, portable)).build()


def from_qiskit(circuit, *, portable: bool = True) -> CircuitSpec:
    """Read a Qiskit circuit as a `CircuitSpec`.

    Qubit `k` of the Qiskit circuit is qubit `k` of the result. eigenkit writes
    qubit 0 first in a bitstring and Qiskit writes it last, so a bitstring of one
    is the reverse of the bitstring of the other.

    The parameters of the Qiskit circuit become the weights, in the order of
    `circuit.parameters`. A measurement that no gate follows is left out, because
    eigenkit measures every qubit at the end of a circuit.

    Args:
        circuit (qiskit.QuantumCircuit): The Qiskit circuit.
        portable: If True, a controlled phase gate (`cp`, `cu1`) is built from
            phase shifts and CNOT gates, which every provider runs. If False, it is
            the `cphase` gate of eigenkit, which Braket, IBM and IQM devices do
            not take. Default: `True`.

    Returns:
        The circuit.

    Raises:
        ConversionError: If the circuit uses something that eigenkit has no gate
            for.
        ImportError: If Qiskit is not installed.
        TypeError: If `circuit` is not a Qiskit circuit.
    """
    from ._qiskit import read_qiskit

    return replay(read_qiskit(circuit, portable)).build()
