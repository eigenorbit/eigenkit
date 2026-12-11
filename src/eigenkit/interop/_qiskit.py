"""A reader of Qiskit circuits.

Qiskit is imported only when a circuit is read, so the rest of the package works
without it.
"""

from __future__ import annotations

import re

from ._expr import ConversionError, Expr, from_float, linear
from ._library import Library
from ._program import (
    MAX_GATES,
    TOO_MANY_GATES,
    Call,
    GateDef,
    Program,
    Register,
    WeightGroup,
    without_final_measurements,
)


# The name that Qiskit gives a circuit made without one.
_AUTOMATIC_NAME = re.compile(r"circuit-\d+")
_STANDARD_MODULE = "qiskit.circuit.library.standard_gates"
# A matrix gate may act on this many qubits: 4,096 numbers, each of which is
# written into the converted source.
MAX_MATRIX_QUBITS = 6


def _require_qiskit():
    try:
        import qiskit
    except ImportError as error:
        raise ImportError(
            "qiskit is not installed. Install it via `pip install eigenkit[qiskit]`."
        ) from error
    return qiskit


class _Reader:
    def __init__(self, circuit, library: Library):
        self.library = library
        self.notes: list[str] = []
        # Instructions read so far, those inside definitions included. Qiskit
        # copies a gate and its definition each time it is appended, so a circuit
        # of nested gates holds every level of them, and reading it takes as long
        # as `replay` of the expansion would. This keeps the same limit.
        self.calls = 0
        self.weight_index = {
            parameter: index for index, parameter in enumerate(circuit.parameters)
        }

    # ---- angles ----

    def angle(self, value, gate: str) -> Expr:
        from qiskit.circuit import ParameterExpression

        if not isinstance(value, ParameterExpression):
            return from_float(self._real(value, gate))
        parameters = sorted(value.parameters, key=self.weight_index.__getitem__)
        if not parameters:
            return from_float(self._real(value, gate))
        terms = []
        for parameter in parameters:
            slope = value.gradient(parameter)
            if isinstance(slope, ParameterExpression) and slope.parameters:
                raise ConversionError(
                    f"the angle {value} of the gate '{gate}' is not a linear "
                    "expression of the circuit parameters. Give the parameters "
                    "their values first, with `circuit.assign_parameters(...)`."
                )
            terms.append((self._real(slope, gate), self.weight_index[parameter]))
        constant = value.bind(dict.fromkeys(parameters, 0.0))
        return linear(terms, self._real(constant, gate))

    @staticmethod
    def _real(value, gate: str) -> float:
        number = complex(value)
        if number.imag != 0:
            raise ConversionError(
                f"the gate '{gate}' has the complex angle {number}; an angle must be real"
            )
        return number.real

    # ---- instructions ----

    def read(self, circuit, qubits: list, clbits: list, out: list[Call]) -> None:
        """Add the calls for `circuit` to `out`.

        `qubits` and `clbits` give, for each bit of `circuit` by index, what a call
        names it: a qubit index at the top level, a name in a definition.
        """
        for instruction in circuit.data:
            operation = instruction.operation
            targets = tuple(
                qubits[circuit.find_bit(bit).index] for bit in instruction.qubits
            )
            bits = tuple(
                clbits[circuit.find_bit(bit).index] for bit in instruction.clbits
            )
            self._instruction(operation, targets, bits, out)
            self.calls += 1
            if self.calls > MAX_GATES:
                raise ConversionError(TOO_MANY_GATES)

    def _instruction(self, operation, qubits: tuple, clbits: tuple, out: list) -> None:
        from qiskit.circuit import Barrier, ControlFlowOp, Delay, Measure, Reset
        from qiskit.circuit.library import GlobalPhaseGate, UnitaryGate

        name = operation.name
        if isinstance(operation, ControlFlowOp):
            raise ConversionError(
                f"control flow (`{name}`) is not supported: eigenkit has no gate "
                "that depends on a measured bit"
            )
        # `_condition`, not `condition`: the property is deprecated in Qiskit 1.3
        # and warns at every read. Qiskit 2 has neither.
        if getattr(operation, "_condition", None) is not None:
            raise ConversionError(
                f"the gate '{name}' has a classical condition, which is not "
                "supported: eigenkit has no gate that depends on a measured bit"
            )
        # By class, not by name: a gate of the user may carry the name of one of
        # these and is then converted through its definition, like any other.
        if isinstance(operation, Measure):
            out.append(Call("builder", "measure", (), qubits, clbits))
        elif isinstance(operation, Reset):
            out.append(Call("builder", "reset", (), qubits))
        elif isinstance(operation, Barrier):
            out.append(Call("builder", "barrier", (), qubits))
        elif isinstance(operation, Delay):
            raise ConversionError(
                "a `delay` is not supported: eigenkit has no gate that waits"
            )
        elif isinstance(operation, GlobalPhaseGate):
            self._note_global_phase()
        elif isinstance(operation, UnitaryGate):
            if operation.num_qubits > MAX_MATRIX_QUBITS:
                raise ConversionError(
                    f"a matrix gate on {operation.num_qubits} qubits is not "
                    f"converted: its matrix has {4**operation.num_qubits:,} numbers. "
                    "Rewrite the circuit in other gates first, for example with "
                    '`qiskit.transpile(circuit, basis_gates=["u", "cx"])`.'
                )
            # Qiskit numbers the qubits of a matrix from the least significant
            # bit, eigenkit from the most significant: the same matrix acts on
            # the qubits in reverse order. Nested tuples, so that two calls with
            # the same matrix compare equal.
            matrix = tuple(
                tuple(complex(value) for value in row) for row in operation.to_matrix()
            )
            out.append(Call("builder", "unitary", (), tuple(reversed(qubits)), (matrix,)))
        elif _is_standard(operation) and self.library.is_standard(name):
            # Not `knows`: a gate of Qiskit's library that this reader has no
            # name for is defined from its circuit under its own name, and the
            # next one of its kind must be defined the same way, not called
            # with angles that the definition does not take.
            angles = tuple(self.angle(value, name) for value in operation.params)
            call = self.library.call(name, angles, qubits)
            if call is not None:
                out.append(call)
        else:
            self._defined(operation, qubits, clbits, out)

    def _defined(self, operation, qubits: tuple, clbits: tuple, out: list) -> None:
        """Convert a gate through the circuit that Qiskit defines it with."""
        definition = getattr(operation, "definition", None)
        if definition is None:
            raise ConversionError(
                f"the instruction '{operation.name}' is not supported: Qiskit "
                "gives it no definition in terms of other gates. Rewrite the "
                "circuit in other gates first, for example with "
                '`qiskit.transpile(circuit, basis_gates=["u", "cx"])`.'
            )
        if getattr(definition, "global_phase", 0) != 0:
            self._note_global_phase()
        if clbits or definition.num_clbits:
            # A definition that measures cannot be a function of qubits alone.
            self.read(definition, list(qubits), list(clbits), out)
            return
        names = tuple(f"q{index}" for index in range(definition.num_qubits))
        body: list[Call] = []
        self.read(definition, list(names), [], body)
        key = self.library.define_unique(
            GateDef(_identifier(operation.name), (), names, tuple(body))
        )
        out.append(Call("gate", key, (), qubits))

    def _note_global_phase(self) -> None:
        note = (
            "The global phase of the Qiskit circuit is left out: no measurement "
            "depends on it."
        )
        if note not in self.notes:
            self.notes.append(note)


def _is_standard(operation) -> bool:
    """Whether `operation` is a gate of Qiskit's own library, not a gate of the
    user that carries the name of one."""
    # A gate without angles is an instance of a subclass made at run time, which
    # has no module; `base_class` is the class of the library.
    base = getattr(operation, "base_class", type(operation))
    return (base.__module__ or "").startswith(_STANDARD_MODULE)


def _identifier(name: str) -> str:
    """A gate name of Qiskit as a name that a definition can carry."""
    cleaned = re.sub(r"\W", "_", name).strip("_") or "gate"
    return f"gate_{cleaned}" if cleaned[0].isdigit() else cleaned


def _registers(circuit) -> tuple[Register, ...]:
    """The quantum registers, if they cover the qubits of the circuit in order."""
    registers = []
    position = 0
    for register in circuit.qregs:
        indices = [circuit.find_bit(bit).index for bit in register]
        if indices != list(range(position, position + len(indices))):
            return ()
        registers.append(Register(register.name, position, len(indices)))
        position += len(indices)
    return tuple(registers) if position == circuit.num_qubits else ()


def _weights(circuit) -> tuple[WeightGroup, ...]:
    """The parameters of the circuit, in order, with each whole vector as a group."""
    groups: list[WeightGroup] = []
    parameters = list(circuit.parameters)
    position = 0
    while position < len(parameters):
        parameter = parameters[position]
        vector = getattr(parameter, "vector", None)
        if vector is not None:
            # By the elements, not `is`: Qiskit 2.5 makes a new vector object at
            # each access, and two vectors with one name have different elements.
            if parameters[position : position + len(vector)] == list(vector):
                groups.append(WeightGroup(vector.name, len(vector)))
                position += len(vector)
                continue
        groups.append(WeightGroup(parameter.name, None))
        position += 1
    return tuple(groups)


def read_qiskit(circuit, portable: bool = True) -> Program:
    """Read a Qiskit circuit.

    Args:
        circuit: A `qiskit.QuantumCircuit`.
        portable: If True, `cp` is built from gates that every provider runs.

    Returns:
        The circuit, as a `Program`. Its weights are the parameters of the Qiskit
            circuit, in the order of `circuit.parameters`.

    Raises:
        ImportError: If Qiskit is not installed.
        TypeError: If `circuit` is not a `QuantumCircuit`.
        ConversionError: If the circuit uses an instruction that cannot be
            converted.
    """
    qiskit = _require_qiskit()
    if not isinstance(circuit, qiskit.QuantumCircuit):
        raise TypeError(f"expected a qiskit.QuantumCircuit, got {type(circuit).__name__}")
    if circuit.num_qubits == 0:
        raise ConversionError("the circuit has no qubits")
    reader = _Reader(circuit, Library(portable))
    if circuit.global_phase != 0:
        reader._note_global_phase()
    body: list[Call] = []
    try:
        reader.read(
            circuit,
            list(range(circuit.num_qubits)),
            list(range(circuit.num_clbits)),
            body,
        )
    except RecursionError:
        raise ConversionError(
            "the gate definitions are nested too deeply to convert"
        ) from None
    name = circuit.name
    program = Program(
        n_qubits=circuit.num_qubits,
        body=tuple(body),
        gates=tuple(reader.library.gates.values()),
        registers=_registers(circuit),
        weights=_weights(circuit),
        name=None if not name or _AUTOMATIC_NAME.fullmatch(name) else name,
        notes=tuple(reader.notes),
    )
    return without_final_measurements(program)
