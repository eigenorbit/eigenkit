"""Bring a circuit from Qiskit or OpenQASM 2.0 to eigenkit.

`to_code` is the main entry point. It writes the circuit as Python source that
builds it with [`CircuitBuilder`][eigenkit.core.builder.CircuitBuilder], one line
for each gate of the original, with the names of the original: its registers, its
gate definitions and its parameters. The result is a file to keep and to go on
working in. The same conversion is a command:

```bash
eigenkit-convert circuit.qasm -o circuit.py
```

`from_qasm` and `from_qiskit` return the circuit as a
[`CircuitSpec`][eigenkit.core.ir.CircuitSpec] instead, for code that needs the
circuit itself and not its source.

A gate that eigenkit has no gate for is built from the gates it has, exactly:
no gate is approximated. Classical control and delays have no counterpart in
eigenkit and raise a [`ConversionError`][eigenkit.interop.ConversionError].

Example:
    ```python
    from eigenkit.interop import to_code

    source = '''
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    h q[0];
    cx q[0], q[1];
    '''
    print(to_code(source))
    ```

OpenQASM 2.0 needs no other package. A Qiskit circuit needs Qiskit, which whoever
has such a circuit has installed. PennyLane exports OpenQASM 2.0, so a PennyLane
circuit comes in that way.
"""

from __future__ import annotations

from ..core.ir import CircuitSpec
from ._codegen import render_program
from ._expr import ConversionError
from ._program import Program, replay
from ._qasm import read_qasm


__all__ = ["ConversionError", "from_qasm", "from_qiskit", "to_code"]


def _read(circuit, portable: bool) -> tuple[Program, str]:
    if isinstance(circuit, str):
        return read_qasm(circuit, portable), "OpenQASM 2.0"
    if isinstance(circuit, CircuitSpec):
        raise TypeError(
            "this circuit is a CircuitSpec already; to_code converts OpenQASM 2.0 "
            "text or a Qiskit circuit"
        )
    from ._qiskit import read_qiskit

    return read_qiskit(circuit, portable), "a Qiskit circuit"


def to_code(circuit, *, portable: bool = True) -> str:
    """Write a circuit from another format as Python source for eigenkit.

    The source builds the circuit with `CircuitBuilder`, gate for gate, and prints
    its most likely outcomes on the built-in simulator when it is run as a script.

    Args:
        circuit (str | qiskit.QuantumCircuit): The text of an OpenQASM 2.0
            program, or a Qiskit circuit.
        portable: If True, a controlled phase gate (`cp`, `cu1`) is built from
            phase shifts and CNOT gates, which every provider runs. If False, it is
            the `cphase` gate of eigenkit, which Braket, IBM and IQM devices do
            not take. Default: `True`.

    Returns:
        The source of a Python module.

    Raises:
        ConversionError: If the circuit uses something that eigenkit has no gate
            for, such as classical control. For OpenQASM, the message gives the
            line.
        ImportError: If `circuit` is not a string and Qiskit is not installed.
        TypeError: If `circuit` is neither a string nor a Qiskit circuit.
    """
    program, source = _read(circuit, portable)
    # Build the circuit once, so that what cannot be built is refused here and not
    # when the source is run.
    replay(program)
    try:
        return render_program(program, source)
    except RecursionError:
        raise ConversionError(
            "an angle is nested too deeply to write as source"
        ) from None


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
