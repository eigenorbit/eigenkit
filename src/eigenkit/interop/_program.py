"""A circuit read from another format, as a list of `CircuitBuilder` calls.

Both readers (OpenQASM 2.0 and Qiskit) produce a `Program`. It keeps what the
source says, not the gates of the intermediate representation: one `Call` for
each gate of the source, the gate definitions of the source, and its names. Two
functions consume it. `replay` makes the calls on a `CircuitBuilder`, and
`eigenkit.interop._codegen.render` writes them as Python source. Both go through
the same calls, so the source builds the circuit that `replay` builds.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace

from ..core.builder import CircuitBuilder
from ._expr import ConversionError, Expr, evaluate


@dataclass(frozen=True)
class Call:
    """One call: a method of `CircuitBuilder`, or a gate that the program defines.

    Attributes:
        kind: `"builder"` for a method of `CircuitBuilder`, `"gate"` for a
            `GateDef` of the program.
        name: The name of the method, or the key of the definition.
        angles: The angle arguments, in order.
        qubits: The qubit arguments. At the top level they are qubit indices. In
            the body of a definition they are the names of its qubits.
        data: The other arguments: `(bit,)` for `measure`, `(matrix,)` for
            `unitary`.
    """

    kind: str
    name: str
    angles: tuple[Expr, ...] = ()
    qubits: tuple = ()
    data: tuple = ()


@dataclass(frozen=True)
class GateDef:
    """A gate that the source defines from other gates.

    Attributes:
        name: The key of the definition, which a `Call` names. For a gate of the
            source it is the name in the source.
        params: The names of its angle parameters.
        qubits: The names of its qubits.
        body: The calls that it makes.
        title: The name to show for it, when that is not the key. A standard gate
            that is built from other gates has a key that no gate of the source
            can have, and its usual name as title.
    """

    name: str
    params: tuple[str, ...]
    qubits: tuple[str, ...]
    body: tuple[Call, ...]
    title: str | None = None


@dataclass(frozen=True)
class Register:
    """A named run of qubits: `size` qubits from index `start`."""

    name: str
    start: int
    size: int


@dataclass(frozen=True)
class WeightGroup:
    """A named run of weights. `size` is `None` for a single weight, and the length
    of the vector for a parameter vector."""

    name: str
    size: int | None


@dataclass(frozen=True)
class Program:
    """A circuit as calls on a builder.

    Attributes:
        n_qubits: The number of qubits.
        body: The calls of the circuit, in order.
        gates: The definitions that the calls use, each after those it uses.
        registers: The quantum registers, which cover the qubits in order. Empty
            when the source has none.
        weights: The weights, in the order of their indices.
        name: The name that the source gives the circuit, if any.
        notes: What the conversion left out, one sentence each.
    """

    n_qubits: int
    body: tuple[Call, ...]
    gates: tuple[GateDef, ...] = ()
    registers: tuple[Register, ...] = ()
    weights: tuple[WeightGroup, ...] = ()
    name: str | None = None
    notes: tuple[str, ...] = ()

    @property
    def n_weights(self) -> int:
        """The number of weights of the circuit."""
        return sum(1 if group.size is None else group.size for group in self.weights)


# A circuit may have this many gates. Gate definitions that call one another
# multiply: fifteen definitions that each call the one before twice are 32,768
# gates from 600 bytes of text, and forty are more than any memory holds.
MAX_GATES = 1_000_000

TOO_MANY_GATES = (
    f"the circuit has more than {MAX_GATES:,} gates, which is more than is converted"
)

FINAL_MEASUREMENTS_NOTE = (
    "The measurements at the end are left out: eigenkit measures every qubit at "
    "the end of a circuit."
)


def without_final_measurements(program: Program) -> Program:
    """Return `program` without the measurements that nothing follows.

    eigenkit measures every qubit at the end of a circuit, so a measurement after
    the last gate of its qubit says nothing new. A measurement that a gate follows
    is a measurement in the middle of the circuit. A circuit with one is read
    through its classical bits, so it keeps every measurement, the last ones too.
    """
    used_later: set[int] = set()
    kept: list[Call] = []
    dropped: list[tuple[int, int]] = []  # (qubit, classical bit)
    for call in reversed(program.body):
        if call.kind == "builder" and call.name == "measure":
            if call.qubits[0] not in used_later:
                dropped.append((call.qubits[0], call.data[0]))
                continue
        if not (call.kind == "builder" and call.name == "barrier"):
            used_later.update(call.qubits)
        kept.append(call)
    if not dropped:
        return program
    if any(call.kind == "builder" and call.name == "measure" for call in kept):
        return program
    if set(dropped) != {(qubit, qubit) for qubit in range(program.n_qubits)}:
        # `Circuit.sample()` gives one bit for every qubit, in the order of the
        # qubits. The source asked for something else, and the reader of its
        # results has to know.
        pairs = ", ".join(f"{qubit} -> {bit}" for qubit, bit in sorted(dropped)[:8])
        warnings.warn(
            "the measurements at the end of the circuit are left out, and they do "
            "not write qubit i to classical bit i for every qubit (qubit -> bit: "
            f"{pairs}{', ...' if len(dropped) > 8 else ''}). eigenkit measures every "
            "qubit at the end and orders the bits of a result by qubit, so the "
            "results are ordered differently from those of the source.",
            stacklevel=5,
        )
    # A barrier that only the dropped measurements followed separates nothing.
    while kept and kept[0].kind == "builder" and kept[0].name == "barrier":
        kept.pop(0)
    return replace(
        program,
        body=tuple(reversed(kept)),
        notes=program.notes + (FINAL_MEASUREMENTS_NOTE,),
    )


def _is_finite(number: int | float) -> bool:
    try:
        return math.isfinite(number)
    except OverflowError:  # an integer too large for a float
        return False


def replay(program: Program) -> CircuitBuilder:
    """Make the calls of `program` on a new `CircuitBuilder`.

    Args:
        program: The circuit to build.

    Returns:
        The builder, with every gate of the circuit added.
    """
    builder = CircuitBuilder(program.n_qubits)
    weights = builder.add_weights(program.n_weights)
    gates = {gate.name: gate for gate in program.gates}

    made = 0  # calls so far, those of definitions that add no gate included

    def run(call: Call, names: dict, qubit_of: dict | None) -> None:
        nonlocal made
        made += 1
        if made > MAX_GATES:
            raise ConversionError(TOO_MANY_GATES)
        angles = [evaluate(angle, names, weights) for angle in call.angles]
        for angle in angles:
            if isinstance(angle, (int, float)) and not _is_finite(angle):
                raise ConversionError(
                    f"the gate {call.name} has an angle that is not a finite number"
                )
        qubits = [q if qubit_of is None else qubit_of[q] for q in call.qubits]
        if call.kind == "gate":
            gate = gates[call.name]
            inner_names = dict(zip(gate.params, angles))
            inner_qubits = dict(zip(gate.qubits, qubits))
            for inner in gate.body:
                run(inner, inner_names, inner_qubits)
        elif call.name == "measure":
            builder.measure(qubits[0], call.data[0])
        elif call.name == "unitary":
            builder.unitary(call.data[0], *qubits)
        else:
            getattr(builder, call.name)(*angles, *qubits)
        if len(builder) > MAX_GATES:  # one call can add several gates
            raise ConversionError(TOO_MANY_GATES)

    for call in program.body:
        try:
            run(call, {}, None)
        except ConversionError:
            raise
        except RecursionError:
            raise ConversionError(
                "an angle or the gate definitions are nested too deeply to convert"
            ) from None
        except (TypeError, ValueError) as error:
            raise ConversionError(f"cannot add the gate {call.name}: {error}") from error
    return builder
