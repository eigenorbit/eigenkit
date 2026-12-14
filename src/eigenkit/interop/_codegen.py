"""Write a `Program` as Python source that builds the circuit with `CircuitBuilder`.

The source keeps the names of the circuit it came from: a quantum register is a
list of qubit indices under its name, a gate definition is a function under its
name, and a parameter is a weight under its name.
"""

from __future__ import annotations

import builtins
import keyword
import textwrap
import unicodedata

from ._expr import Expr, render, uses_math
from ._program import Call, GateDef, Program


# Names that the source uses itself. A name of the circuit that is one of them, a
# Python keyword or a builtin gets an underscore after it.
_RESERVED = frozenset(
    {
        "math",
        "np",
        "Circuit",
        "CircuitBuilder",
        "circuit",
        "weights",
        "probabilities",
        "outcome",
    }
)
_BUILDER = "qc"
# The registers named like this are the default of Qiskit and PennyLane, not a
# choice of the user. Plain indices read better than `q[0]` everywhere.
_DEFAULT_REGISTER = "q"
# The file prints the probability of every outcome, `2**n_qubits` numbers. Above
# this many qubits it leaves the run to the reader.
_MAX_PRINTED_QUBITS = 25


class _Names:
    """Give each name of the circuit a Python name that nothing else has."""

    def __init__(self, taken: set[str] | None = None):
        self.taken: set[str] = set(_RESERVED) if taken is None else set(taken)

    def take(self, wanted: str, fallback: str) -> str:
        name = unicodedata.normalize("NFKC", wanted)
        name = "".join(c if ("a" + c).isidentifier() else "_" for c in name)
        name = name.strip("_") or fallback
        if not name.isidentifier():
            name = f"{fallback}_{name}"
        while name in self.taken or keyword.iskeyword(name) or hasattr(builtins, name):
            name += "_"
        self.taken.add(name)
        return name


def _matrix(matrix) -> str:
    def number(value) -> str:
        value = complex(value)
        return repr(value.real) if value.imag == 0 else repr(value)

    rows = (", ".join(number(value) for value in row) for row in matrix)
    return "[" + ", ".join(f"[{row}]" for row in rows) + "]"


def _qubit_list(start: int, size: int) -> str:
    if size <= 8:
        return "[" + ", ".join(str(q) for q in range(start, start + size)) + "]"
    return f"list(range({start}, {start + size}))"


class _Writer:
    def __init__(self, program: Program, source: str):
        self.program = program
        self.source = source
        names = _Names()
        self.builder = names.take(program.name or _BUILDER, _BUILDER)
        # The functions name their builder argument `qc` whatever the circuit is
        # called, so nothing else at module level may take that name.
        names.taken.add(_BUILDER)
        # The gates of the source take their names first, so that a standard gate
        # that is built from others gets an underscore when both want one name.
        own_first = sorted(program.gates, key=lambda gate: gate.title is not None)
        self.functions = {
            gate.name: names.take(gate.title or gate.name, "gate") for gate in own_first
        }
        self.registers: list[tuple[str, int, int]] = []
        registers = program.registers
        if registers and not (
            len(registers) == 1 and registers[0].name == _DEFAULT_REGISTER
        ):
            self.registers = [
                (names.take(register.name, "qubits"), register.start, register.size)
                for register in registers
            ]
        self.weights: list[str] = []
        self.weight_lines: list[str] = []
        self.weight_names: set[str] = set()
        self._name_weights(names)
        self.math = False

    # ---- names ----

    def _name_weights(self, names: _Names) -> None:
        singles: list[str] = []

        def flush() -> None:
            if len(singles) == 1:
                self.weight_lines.append(
                    f"{singles[0]} = {self.builder}.add_weights(1)[0]"
                )
            elif singles:
                targets = ", ".join(singles)
                self.weight_lines.append(
                    f"{targets} = {self.builder}.add_weights({len(singles)})"
                )
            singles.clear()

        for group in self.program.weights:
            name = names.take(group.name, "weight")
            self.weight_names.add(name)
            if group.size is None:
                singles.append(name)
                self.weights.append(name)
                continue
            flush()
            self.weight_lines.append(f"{name} = {self.builder}.add_weights({group.size})")
            self.weights.extend(f"{name}[{index}]" for index in range(group.size))
        flush()

    def _qubit(self, qubit: int) -> str:
        for name, start, size in self.registers:
            if start <= qubit < start + size:
                return f"{name}[{qubit - start}]"
        return str(qubit)

    # ---- calls ----

    def _angle(self, angle: Expr, local: dict[str, str]) -> str:
        self.math = self.math or uses_math(angle)
        return render(angle, local, self.weights.__getitem__)

    def _call(self, call: Call, builder: str, local: dict[str, str] | None) -> str:
        if local is None:
            qubits = [self._qubit(qubit) for qubit in call.qubits]
            angles = [self._angle(angle, {}) for angle in call.angles]
        else:
            qubits = [local[qubit] for qubit in call.qubits]
            angles = [self._angle(angle, local) for angle in call.angles]
        if call.kind == "gate":
            arguments = [builder, *angles, *qubits]
            return f"{self.functions[call.name]}({', '.join(arguments)})"
        if call.name == "measure":
            arguments = [qubits[0], str(call.data[0])]
        elif call.name == "unitary":
            arguments = [_matrix(call.data[0]), *qubits]
        elif (
            call.name == "barrier"
            and local is None
            and call.qubits == tuple(range(self.program.n_qubits))
        ):
            arguments = []
        else:
            arguments = [*angles, *qubits]
        return f"{builder}.{call.name}({', '.join(arguments)})"

    def _function(self, gate: GateDef) -> list[str]:
        # The arguments must not hide a name that the body reads from the module:
        # another function, or a weight. Hiding a register is harmless.
        names = _Names(
            _RESERVED | {_BUILDER} | set(self.functions.values()) | self.weight_names
        )
        local = {name: names.take(name, "angle") for name in gate.params}
        local.update({name: names.take(name, "qubit") for name in gate.qubits})
        arguments = [_BUILDER, *(local[name] for name in (*gate.params, *gate.qubits))]
        lines = [f"def {self.functions[gate.name]}({', '.join(arguments)}):"]
        body = [f"    {self._call(call, _BUILDER, local)}" for call in gate.body]
        return lines + (body or ["    pass"])

    # ---- the file ----

    def write(self) -> str:
        program = self.program
        functions = [self._function(gate) for gate in program.gates]
        body = [self._call(call, self.builder, None) for call in program.body]
        measures = any(
            call.kind == "builder" and call.name == "measure" for call in program.body
        )

        runs = not measures and program.n_qubits <= _MAX_PRINTED_QUBITS

        lines = [f"# Converted to eigenkit from {self.source}.", ""]
        if self.math:
            lines += ["import math", ""]
        if runs:
            lines += ["import numpy as np", ""]
        imports = "Circuit, CircuitBuilder" if runs else "CircuitBuilder"
        lines += [f"from eigenkit import {imports}", ""]
        for function in functions:
            lines += ["", *function, ""]
        if functions:
            lines.append("")
        for name, start, size in self.registers:
            lines.append(f"{name} = {_qubit_list(start, size)}")
        if self.registers:
            lines.append("")
        lines.append(f"{self.builder} = CircuitBuilder(n_qubits={program.n_qubits})")
        lines += self.weight_lines
        lines += body
        for note in program.notes:
            lines += textwrap.wrap(
                note, width=88, initial_indent="# ", subsequent_indent="# "
            )
        lines += ["", *self._tail(measures, runs)]
        return "\n".join(lines) + "\n"

    def _tail(self, measures: bool, runs: bool) -> list[str]:
        if measures:
            return [
                "# This circuit measures in the middle, so it needs a provider that",
                "# returns the bits of every shot. See",
                "# https://docs.kit.eigenorbit.com/user-guide/circuit-builder/",
            ]
        if not runs:
            return [
                "# This circuit has too many qubits for the probability of every",
                "# outcome. Run it on a provider that samples, and read the counts with",
                "# `Circuit.sample()`. See",
                "# https://docs.kit.eigenorbit.com/user-guide/providers/",
            ]
        builder = self.builder
        lines = ['if __name__ == "__main__":']
        if self.weights:
            lines += [
                f"    # The weights, in order: {', '.join(self.weights)}.",
                f"    weights = np.zeros({builder}.n_weights)",
            ]
        else:
            lines.append("    weights = np.zeros(0)")
        lines += [
            "    # The built-in simulator. `provider=` selects another simulator or a",
            "    # quantum computer: https://docs.kit.eigenorbit.com/user-guide/providers/",
            f"    circuit = Circuit({builder})",
            "    probabilities = circuit.probabilities(weights)",
            "    # The ten most likely outcomes. Qubit 0 is the first character.",
            "    for outcome in np.argsort(probabilities)[::-1][:10]:",
            f'        print(f"{{outcome:0{{{builder}.n_qubits}}b}}  '
            '{probabilities[outcome]:.4f}")',
        ]
        return lines


def render_program(program: Program, source: str) -> str:
    """Write `program` as a Python file.

    Args:
        program: The circuit.
        source: What it was converted from, for the first line of the file, such
            as `"OpenQASM 2.0"`.

    Returns:
        The source of a module that builds the circuit, and that prints its most
            likely outcomes when it is run.
    """
    return _Writer(program, source).write()
