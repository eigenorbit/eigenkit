"""A reader of OpenQASM 2.0, in plain Python.

It reads the whole language except classical control (`if`), which eigenkit has no
gate for, and `opaque` gates, which have no definition to convert. It needs no
other package, so a circuit exported by Qiskit, PennyLane or another tool can be
read without that tool installed.
"""

from __future__ import annotations

import re

from ._expr import FUNCTIONS, BinOp, ConversionError, Expr, Func, Name, Neg, Num, Pi
from ._library import Library
from ._program import (
    MAX_GATES,
    Call,
    GateDef,
    Program,
    Register,
    without_final_measurements,
)


# The qubits, and the classical bits, that a program may declare. The largest
# devices have a few thousand.
MAX_BITS = 100_000

_TOKEN = re.compile(
    r"""
      (?P<skip>\s+|//[^\n]*)
    | (?P<real>(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)
    | (?P<int>\d+)
    | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
    | (?P<string>"[^"\n]*")
    | (?P<symbol>->|==|[()\[\]{};,+\-*/^])
    """,
    re.VERBOSE | re.DOTALL,
)


def _tokens(source: str) -> list[tuple[str, str, int]]:
    """Split `source` into `(kind, text, line)` tokens, with an `end` token last."""
    found = []
    position, line = 0, 1
    while position < len(source):
        if source.startswith("/*", position):
            # Found with `find`, not in the pattern: a pattern would search to the
            # end of the text again from every `/*` of a comment that never closes.
            end = source.find("*/", position + 2)
            if end < 0:
                raise ConversionError(f"line {line}: the comment is not closed")
            line += source.count("\n", position, end)
            position = end + 2
            continue
        match = _TOKEN.match(source, position)
        if match is None:
            raise ConversionError(
                f"line {line}: unexpected character {source[position]!r}"
            )
        kind = match.lastgroup
        if kind != "skip":
            found.append((kind, match.group(), line))
        line += match.group().count("\n")
        position = match.end()
    found.append(("end", "", line))
    return found


class _Parser:
    def __init__(self, source: str, library: Library, standard_only: bool = False):
        self.tokens = _tokens(source)
        self.position = 0
        self.library = library
        # True while a definition of the standard set is read: the gates in its
        # body are then standard gates, whatever the source defines.
        self.standard_only = standard_only
        self.qregs: dict[str, Register] = {}
        self.cregs: dict[str, Register] = {}
        self.body: list[Call] = []

    # ---- tokens ----

    @property
    def line(self) -> int:
        return self.tokens[self.position][2]

    def fail(self, message: str, line: int | None = None) -> ConversionError:
        return ConversionError(f"line {self.line if line is None else line}: {message}")

    def peek(self, text: str) -> bool:
        kind, value, _ = self.tokens[self.position]
        return value == text and kind in ("symbol", "id")

    def accept(self, text: str) -> bool:
        if self.peek(text):
            self.position += 1
            return True
        return False

    def expect(self, text: str) -> None:
        if not self.accept(text):
            raise self.fail(f"expected '{text}', got {self._shown()}")

    def take(self, kind: str, what: str) -> str:
        found, value, _ = self.tokens[self.position]
        if found != kind:
            raise self.fail(f"expected {what}, got {self._shown()}")
        self.position += 1
        return value

    def _add(self, call: Call, line: int) -> None:
        """Add a statement of the program. A gate on a whole register is one call
        for each qubit, so the limit is kept here, before `replay` sees anything."""
        self.body.append(call)
        if len(self.body) > MAX_GATES:
            raise self.fail(
                f"the program has more than {MAX_GATES:,} gates, which is more than "
                "is converted",
                line,
            )

    def _integer(self, text: str) -> int:
        try:
            return int(text)
        except ValueError:  # Python refuses to convert very long digit strings
            raise self.fail("the number has too many digits") from None

    def _shown(self) -> str:
        kind, value, _ = self.tokens[self.position]
        return "the end of the file" if kind == "end" else f"'{value}'"

    # ---- expressions ----

    def expression(self, params: tuple[str, ...]) -> Expr:
        return self._chain("+-", self._product, params)

    def _product(self, params: tuple[str, ...]) -> Expr:
        return self._chain("*/", self._signed, params)

    def _chain(self, operators: str, operand, params: tuple[str, ...]) -> Expr:
        """Operands joined by `operators`, grouped from the left: a - b - c."""
        left = operand(params)
        while any(self.peek(operator) for operator in operators):
            operator = self.tokens[self.position][1]
            self.position += 1
            left = BinOp(operator, left, operand(params))
        return left

    def _signed(self, params: tuple[str, ...]) -> Expr:
        if self.accept("-"):
            return Neg(self._signed(params))
        if self.accept("+"):
            return self._signed(params)
        base = self._atom(params)
        if self.accept("^"):
            return BinOp("^", base, self._signed(params))
        return base

    def _atom(self, params: tuple[str, ...]) -> Expr:
        kind, value, _ = self.tokens[self.position]
        if kind == "real":
            self.position += 1
            return Num(float(value))
        if kind == "int":
            self.position += 1
            return Num(self._integer(value))
        if self.accept("("):
            inner = self.expression(params)
            self.expect(")")
            return inner
        if kind == "id":
            self.position += 1
            if value == "pi":
                return Pi()
            if value in FUNCTIONS and self.accept("("):
                inner = self.expression(params)
                self.expect(")")
                return Func(value, inner)
            if value in params:
                return Name(value)
            raise self.fail(f"'{value}' is not a parameter or a constant")
        raise self.fail(f"expected an angle, got {self._shown()}")

    def _angles(self, params: tuple[str, ...]) -> tuple[Expr, ...]:
        if not self.accept("("):
            return ()
        angles = []
        if not self.peek(")"):
            angles.append(self.expression(params))
            while self.accept(","):
                angles.append(self.expression(params))
        self.expect(")")
        return tuple(angles)

    def _names(self) -> tuple[str, ...]:
        names = [self.take("id", "a name")]
        while self.accept(","):
            names.append(self.take("id", "a name"))
        return tuple(names)

    # ---- gate definitions ----

    def gate_definition(self) -> GateDef:
        self.expect("gate")
        line = self.line
        name = self.take("id", "the name of the gate")
        params: tuple[str, ...] = ()
        if self.accept("("):
            if not self.peek(")"):
                params = self._names()
            self.expect(")")
        qubits = self._names()
        if len(set(params + qubits)) != len(params + qubits):
            raise self.fail(f"the gate '{name}' repeats an argument name", line)
        self.expect("{")
        body: list[Call] = []
        while not self.accept("}"):
            line = self.line
            if self.accept("barrier"):
                targets = self._names()
                call = Call("builder", "barrier", (), targets)
            else:
                gate = self.take("id", "a gate")
                angles = self._angles(params)
                targets = self._names()
                call = self.library.call(
                    gate, angles, targets, f"line {line}: ", self.standard_only
                )
            self.expect(";")
            unknown = [q for q in targets if q not in qubits]
            if unknown:
                raise self.fail(
                    f"'{unknown[0]}' is not a qubit of the gate '{name}'", line
                )
            if len(set(targets)) != len(targets):
                raise self.fail("a gate uses a qubit twice", line)
            if call is not None:
                body.append(call)
        return GateDef(name, params, qubits, tuple(body))

    # ---- statements ----

    def program(self) -> Program:
        self._header()
        while self.tokens[self.position][0] != "end":
            self._statement()
        if not self.qregs:
            raise ConversionError("the program declares no qubits (no `qreg`)")
        n_qubits = sum(register.size for register in self.qregs.values())
        program = Program(
            n_qubits=n_qubits,
            body=tuple(self.body),
            gates=tuple(self.library.gates.values()),
            registers=tuple(self.qregs.values()),
        )
        return without_final_measurements(program)

    def _header(self) -> None:
        if not self.accept("OPENQASM"):
            raise self.fail("an OpenQASM 2.0 program starts with `OPENQASM 2.0;`")
        kind, version, _ = self.tokens[self.position]
        if kind == "end":
            raise self.fail("expected the version after `OPENQASM`")
        self.position += 1
        if kind not in ("real", "int") or not version.startswith("2"):
            raise self.fail(
                f"OpenQASM {version} is not supported, only OpenQASM 2.0. From "
                "Qiskit, export with `qiskit.qasm2.dumps(circuit)`.",
            )
        self.expect(";")

    def _statement(self) -> None:
        line = self.line
        if self.accept("include"):
            name = self.take("string", "a file name").strip('"')
            self.expect(";")
            if name != "qelib1.inc":
                raise self.fail(
                    f'cannot include "{name}": only "qelib1.inc" is known. Put the '
                    "gate definitions of that file in the program itself.",
                    line,
                )
            self.library.standard_included = True
        elif self.peek("qreg") or self.peek("creg"):
            self._register()
        elif self.peek("gate"):
            gate = self.gate_definition()
            if gate.name in self.library.gates:
                raise self.fail(f"the gate '{gate.name}' is defined twice", line)
            self.library.define(gate)
        elif self.accept("opaque"):
            self.library.opaque.add(self.take("id", "the name of the gate"))
            while not self.accept(";"):
                if self.tokens[self.position][0] == "end":
                    raise self.fail("expected ';'")
                self.position += 1
        elif self.peek("if"):
            raise self.fail(
                "classical control (`if`) is not supported: eigenkit has no gate "
                "that depends on a measured bit"
            )
        elif self.accept("measure"):
            qubits = self._argument(self.qregs, "quantum")
            self.expect("->")
            bits = self._argument(self.cregs, "classical")
            self.expect(";")
            if len(qubits) != len(bits):
                raise self.fail(
                    "a measurement needs as many classical bits as qubits", line
                )
            for qubit, bit in zip(qubits, bits):
                self._add(Call("builder", "measure", (), (qubit,), (bit,)), line)
        elif self.accept("reset"):
            qubits = self._argument(self.qregs, "quantum")
            self.expect(";")
            for qubit in qubits:
                self._add(Call("builder", "reset", (), (qubit,)), line)
        elif self.accept("barrier"):
            qubits = list(self._argument(self.qregs, "quantum"))
            while self.accept(","):
                qubits.extend(self._argument(self.qregs, "quantum"))
            self.expect(";")
            if len(set(qubits)) != len(qubits):
                raise self.fail("a barrier names a qubit twice", line)
            self._add(Call("builder", "barrier", (), tuple(qubits)), line)
        else:
            self._application()

    def _register(self) -> None:
        line = self.line
        quantum = self.accept("qreg")
        if not quantum:
            self.expect("creg")
        name = self.take("id", "the name of the register")
        self.expect("[")
        size = self._integer(self.take("int", "the size of the register"))
        self.expect("]")
        self.expect(";")
        if name in self.qregs or name in self.cregs:
            raise self.fail(f"the register '{name}' is declared twice", line)
        if size == 0:
            raise self.fail(f"the register '{name}' has no bits", line)
        registers = self.qregs if quantum else self.cregs
        start = sum(register.size for register in registers.values())
        if start + size > MAX_BITS:
            # A gate on a whole register is one call for each of its qubits, so a
            # register of a hundred million qubits is that many calls.
            raise self.fail(
                f"the registers hold more than {MAX_BITS:,} "
                f"{'qubits' if quantum else 'classical bits'}, which is more than is "
                "converted",
                line,
            )
        registers[name] = Register(name, start, size)

    def _argument(self, registers: dict[str, Register], kind: str) -> tuple[int, ...]:
        """Read `name` or `name[index]` and return the bit indices it stands for."""
        line = self.line
        name = self.take("id", f"a {kind} register")
        if name not in registers:
            raise self.fail(f"the {kind} register '{name}' is not declared", line)
        register = registers[name]
        if not self.accept("["):
            return tuple(range(register.start, register.start + register.size))
        index = self._integer(self.take("int", "an index"))
        self.expect("]")
        if index >= register.size:
            raise self.fail(
                f"{name}[{index}] is out of range: the register has {register.size} bits",
                line,
            )
        return (register.start + index,)

    def _application(self) -> None:
        line = self.line
        name = self.take("id", "a statement")
        if not self.library.knows(name) and name not in self.library.opaque:
            # Report the unknown name here, before its arguments are read.
            self.library.call(name, (), (), f"line {line}: ")
        angles = self._angles(())
        arguments = [self._argument(self.qregs, "quantum")]
        while self.accept(","):
            arguments.append(self._argument(self.qregs, "quantum"))
        self.expect(";")
        # A whole register stands for each of its qubits in turn. Every whole
        # register of one statement must have the same size.
        sizes = {len(argument) for argument in arguments if len(argument) > 1}
        if len(sizes) > 1:
            raise self.fail("the registers of one gate differ in size", line)
        repeats = sizes.pop() if sizes else 1
        for step in range(repeats):
            qubits = tuple(
                argument[step] if len(argument) > 1 else argument[0]
                for argument in arguments
            )
            if len(set(qubits)) != len(qubits):
                raise self.fail(f"the gate '{name}' uses a qubit twice", line)
            call = self.library.call(name, angles, qubits, f"line {line}: ")
            if call is not None:
                self._add(call, line)


def read_qasm(source: str, portable: bool = True) -> Program:
    """Read an OpenQASM 2.0 program.

    Args:
        source: The text of the program.
        portable: If True, `cp` is built from gates that every provider runs.

    Returns:
        The circuit, as a `Program`.

    Raises:
        ConversionError: If the text is not OpenQASM 2.0, or uses a construct that
            cannot be converted. The message gives the line.
    """
    library = Library(portable)
    library.standard_included = False
    try:
        return _Parser(source, library).program()
    except RecursionError:
        raise ConversionError(
            "the program is nested too deeply to convert: an expression or its "
            "parentheses go thousands of levels down"
        ) from None


def parse_gate(text: str, library: Library) -> GateDef:
    """Read one `gate` definition of the standard set. The gates that it uses are
    standard gates, and `library` receives those that are definitions too."""
    return _Parser(text, library, standard_only=True).gate_definition()
