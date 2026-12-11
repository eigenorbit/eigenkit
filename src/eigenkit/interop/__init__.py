"""Read a circuit from OpenQASM 2.0.

`from_qasm` returns the circuit as a
[`CircuitSpec`][eigenkit.core.ir.CircuitSpec], which `Circuit` runs on any
provider.

A gate that eigenkit has no gate for is built from the gates it has, exactly:
no gate is approximated. Classical control has no counterpart in eigenkit and
raises a [`ConversionError`][eigenkit.interop.ConversionError].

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

The reader is plain Python and needs no other package. Qiskit and PennyLane
export OpenQASM 2.0, so their circuits come in that way.
"""

from __future__ import annotations

from ..core.ir import CircuitSpec
from ._expr import ConversionError
from ._program import replay
from ._qasm import read_qasm


__all__ = ["ConversionError", "from_qasm"]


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
