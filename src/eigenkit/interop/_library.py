"""The gates that the readers know by name.

A gate of the source becomes one of three things:

- a method of `CircuitBuilder` (`STANDARD`), when the builder has the gate;
- a definition written in OpenQASM 2.0 (`PRELUDE`), for a standard gate that the
  builder has no method for. The converted code then has a function of that name;
- a definition of the source itself, kept as a function too.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ._expr import BinOp, ConversionError, Expr, Num, Pi
from ._program import Call, GateDef


@dataclass(frozen=True)
class Standard:
    """A gate that a method of `CircuitBuilder` adds.

    Attributes:
        method: The name of the method. `None` for a gate that does nothing.
        n_angles: The number of angles that the gate takes in the source.
        n_qubits: The number of qubits. `None` for two or more.
        leading: Angles that the method takes before those of the source.
    """

    method: str | None
    n_angles: int
    n_qubits: int | None
    leading: tuple[Expr, ...] = ()


_HALF_PI = BinOp("/", Pi(), Num(2))

# The names are those of `qelib1.inc` and of Qiskit, which agree.
STANDARD: dict[str, Standard] = {
    "id": Standard(None, 0, 1),
    "u0": Standard(None, 1, 1),
    "x": Standard("x", 0, 1),
    "y": Standard("y", 0, 1),
    "z": Standard("z", 0, 1),
    "h": Standard("h", 0, 1),
    "s": Standard("s", 0, 1),
    "sdg": Standard("sdg", 0, 1),
    "t": Standard("t", 0, 1),
    "tdg": Standard("tdg", 0, 1),
    "sx": Standard("sx", 0, 1),
    "sxdg": Standard("sxdg", 0, 1),
    "rx": Standard("rx", 1, 1),
    "ry": Standard("ry", 1, 1),
    "rz": Standard("rz", 1, 1),
    "p": Standard("phase_shift", 1, 1),
    "u1": Standard("phase_shift", 1, 1),
    "u": Standard("u", 3, 1),
    "u3": Standard("u", 3, 1),
    "U": Standard("u", 3, 1),
    "u2": Standard("u", 2, 1, leading=(_HALF_PI,)),
    "cx": Standard("cnot", 0, 2),
    "CX": Standard("cnot", 0, 2),
    "cy": Standard("cy", 0, 2),
    "cz": Standard("cz", 0, 2),
    "ch": Standard("ch", 0, 2),
    "swap": Standard("swap", 0, 2),
    "crx": Standard("crx", 1, 2),
    "cry": Standard("cry", 1, 2),
    "crz": Standard("crz", 1, 2),
    "rxx": Standard("rxx", 1, 2),
    "ryy": Standard("ryy", 1, 2),
    "rzz": Standard("rzz", 1, 2),
    "ccx": Standard("mcx", 0, 3),
    "c3x": Standard("mcx", 0, 4),
    "c4x": Standard("mcx", 0, 5),
    "mcx": Standard("mcx", 0, None),
    "ccz": Standard("mcz", 0, 3),
    "cswap": Standard("cswap", 0, 3),
}

# The gate of the intermediate representation for `cp`. Braket, IBM and IQM
# devices do not take it, so it is used only when the caller asks for it.
_NATIVE_CPHASE = Standard("cphase", 1, 2)

# Without `qelib1.inc`, OpenQASM 2.0 has two gates.
BUILTIN = ("U", "CX")

# Each definition is exact, global phase included. tests/interop checks every one
# against the matrix that Qiskit gives the gate.
PRELUDE: dict[str, str] = {
    "cp": (
        "gate cp(lambda) a,b { p(lambda/2) a; cx a,b; p(-lambda/2) b; cx a,b; "
        "p(lambda/2) b; }"
    ),
    "cu3": (
        "gate cu3(theta,phi,lambda) c,t { p((lambda+phi)/2) c; p((lambda-phi)/2) t; "
        "cx c,t; u(-theta/2,0,-(phi+lambda)/2) t; cx c,t; u(theta/2,phi,0) t; }"
    ),
    "cu": (
        "gate cu(theta,phi,lambda,gamma) c,t { p(gamma) c; cu3(theta,phi,lambda) c,t; }"
    ),
    "csx": "gate csx c,t { h t; cp(pi/2) c,t; h t; }",
    "rzx": "gate rzx(theta) a,b { h b; cx a,b; rz(theta) b; cx a,b; h b; }",
    "iswap": "gate iswap a,b { s a; s b; h a; cx a,b; cx b,a; h b; }",
    "dcx": "gate dcx a,b { cx a,b; cx b,a; }",
    "r": "gate r(theta,phi) a { u(theta,phi-pi/2,-phi+pi/2) a; }",
    "rccx": (
        "gate rccx a,b,c { h c; t c; cx b,c; tdg c; cx a,c; t c; cx b,c; tdg c; h c; }"
    ),
    "rc3x": (
        "gate rc3x a,b,c,d { h d; t d; cx c,d; tdg d; h d; cx a,d; t d; cx b,d; "
        "tdg d; cx a,d; t d; cx b,d; tdg d; h d; t d; cx c,d; tdg d; h d; }"
    ),
    "c3sqrtx": (
        "gate c3sqrtx a,b,c,d { h d; cp(pi/8) a,d; h d; cx a,b; "
        "h d; cp(-pi/8) b,d; h d; cx a,b; h d; cp(pi/8) b,d; h d; cx b,c; "
        "h d; cp(-pi/8) c,d; h d; cx a,c; h d; cp(pi/8) c,d; h d; cx b,c; "
        "h d; cp(-pi/8) c,d; h d; cx a,c; h d; cp(pi/8) c,d; h d; }"
    ),
}

# A definition from `PRELUDE` is kept under this prefix and the name of the gate.
# No gate of a source can have such a key, so a source that defines a gate named
# `cp` or `h` of its own neither replaces a standard gate nor is replaced by one.
_PRELUDE_KEY = "qelib1."

# Other names of the same gates: `cu1` in `qelib1.inc`, the last two in Qiskit.
ALIASES: dict[str, str] = {"cu1": "cp", "rcccx": "rc3x", "c3sx": "c3sqrtx"}


class Library:
    """The gate definitions of one program, and the lookup of a gate by name.

    Args:
        portable: If True, `cp` is built from gates that every provider runs. If
            False, it is the `CPHASE` gate of the intermediate representation.
    """

    def __init__(self, portable: bool = True):
        self.portable = portable
        self.gates: dict[str, GateDef] = {}
        # For `define_unique`: the key of each definition by its content, and the
        # last number used for each name.
        self._same: dict[tuple, str] = {}
        self._count: dict[str, int] = {}
        # Gates that the source declares without a body (`opaque`).
        self.opaque: set[str] = set()
        # False until an OpenQASM source includes `qelib1.inc`.
        self.standard_included = True

    def define(self, gate: GateDef) -> None:
        """Add a definition of the source under its own name."""
        self.gates[gate.name] = gate

    def define_unique(self, gate: GateDef) -> str:
        """Add a definition, or find the one that is the same, and return its key.

        A second gate with the name of an earlier one and another body gets the
        name with a number after it.
        """
        content = (gate.name, gate.params, gate.qubits, gate.body)
        if content in self._same:
            return self._same[content]
        # A circuit can hold thousands of gates of one name with other angles, so
        # the next free number is remembered, not searched for.
        count = self._count.get(gate.name, 0)
        while True:
            count += 1
            name = gate.name if count == 1 else f"{gate.name}_{count}"
            if name not in self.gates and not self._is_known(name):
                break
        self._count[gate.name] = count
        self.gates[name] = replace(gate, name=name)
        self._same[content] = name
        return name

    def _is_known(self, name: str) -> bool:
        return name in STANDARD or name in PRELUDE or name in ALIASES

    def is_standard(self, name: str) -> bool:
        """Whether `name` is a gate of the standard set, whatever the program
        itself defines under that name."""
        return self._is_known(name)

    def knows(self, name: str) -> bool:
        """Whether `call` can resolve `name`."""
        if name in self.gates:
            return True
        return (self.standard_included or name in BUILTIN) and self._is_known(name)

    def call(
        self,
        name: str,
        angles: tuple[Expr, ...],
        qubits: tuple,
        where: str = "",
        standard_only: bool = False,
    ) -> Call | None:
        """Return the call for the gate `name` of the source.

        Args:
            name: The name of the gate in the source.
            angles: Its angle arguments.
            qubits: Its qubit arguments.
            where: A prefix for the error messages, such as `"line 4: "`.
            standard_only: If True, `name` is a standard gate whatever the source
                defines under that name. The definitions of `PRELUDE` are read
                this way.

        Returns:
            The call, or `None` for a gate that does nothing (`id`).

        Raises:
            ConversionError: If the gate is not known, or takes another number of
                angles or qubits.
        """
        if not standard_only:
            if name in self.gates:
                return self._defined_call(name, name, angles, qubits, where)
            if name in self.opaque:
                raise ConversionError(
                    f"{where}the gate '{name}' is opaque: it has no definition to convert"
                )
            if not self.knows(name):
                hint = ""
                if not self.standard_included and self._is_known(name):
                    hint = '; add `include "qelib1.inc";` to use the standard gates'
                raise ConversionError(f"{where}the gate '{name}' is not defined{hint}")
        name = ALIASES.get(name, name)
        if name == "cp" and not self.portable:
            standard = _NATIVE_CPHASE
        elif name in STANDARD:
            standard = STANDARD[name]
        else:
            key = _PRELUDE_KEY + name
            if key not in self.gates:
                from ._qasm import parse_gate  # the parser uses this module too

                definition = parse_gate(PRELUDE[name], self)
                self.gates[key] = replace(definition, name=key, title=name)
            return self._defined_call(key, name, angles, qubits, where)
        _check_counts(name, standard.n_angles, standard.n_qubits, angles, qubits, where)
        if standard.method is None:
            return None
        return Call("builder", standard.method, standard.leading + angles, qubits)

    def _defined_call(
        self, key: str, name: str, angles: tuple, qubits: tuple, where: str
    ) -> Call:
        gate = self.gates[key]
        _check_counts(name, len(gate.params), len(gate.qubits), angles, qubits, where)
        return Call("gate", key, angles, qubits)


def _check_counts(
    name: str,
    n_angles: int,
    n_qubits: int | None,
    angles: tuple,
    qubits: tuple,
    where: str,
) -> None:
    wrong_qubits = len(qubits) < 2 if n_qubits is None else len(qubits) != n_qubits
    if len(angles) != n_angles or wrong_qubits:
        expected = "two or more" if n_qubits is None else str(n_qubits)
        raise ConversionError(
            f"{where}the gate '{name}' takes {n_angles} angle(s) and {expected} "
            f"qubit(s), got {len(angles)} and {len(qubits)}"
        )
