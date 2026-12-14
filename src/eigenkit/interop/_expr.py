"""Angle expressions of a circuit that is being converted.

An angle is kept as a small tree, not as a number, for two reasons. The converted
code can then show `math.pi / 2` where the source had `pi/2`, and a gate
definition can use its own parameters (`theta / 2`). `evaluate` computes the tree
with the same Python operators, in the same order, that `render` writes, so the
converted code builds exactly the circuit that `evaluate` builds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence, Union


class ConversionError(ValueError):
    """A circuit, or a part of it, cannot be converted to eigenkit."""


@dataclass(frozen=True)
class Num:
    """A number, an `int` or a `float` as the source wrote it."""

    value: int | float


@dataclass(frozen=True)
class Pi:
    """The constant pi."""


@dataclass(frozen=True)
class Name:
    """A parameter of the gate definition that the expression is in."""

    id: str


@dataclass(frozen=True)
class Weight:
    """The trainable weight of the circuit at `index`."""

    index: int


@dataclass(frozen=True)
class Neg:
    """The negation of `operand`."""

    operand: "Expr"


@dataclass(frozen=True)
class BinOp:
    """`left op right`, where `op` is one of `+`, `-`, `*`, `/` and `^`."""

    op: str
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class Func:
    """A function of OpenQASM 2.0 applied to `operand`."""

    name: str
    operand: "Expr"


Expr = Union[Num, Pi, Name, Weight, Neg, BinOp, Func]

# OpenQASM 2.0 name -> the function of `math` with the same meaning.
FUNCTIONS: dict[str, str] = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "exp": "exp",
    "ln": "log",
    "sqrt": "sqrt",
}


def evaluate(expr: Expr, names: Mapping[str, object], weights: Sequence):
    """Compute `expr` as a number, or as a parameter expression of eigenkit when it
    reads a weight.

    Args:
        expr: The expression.
        names: The value of every `Name` in it.
        weights: The weight references of the circuit, indexed by `Weight.index`.

    Returns:
        A number, or an eigenkit `Parameter`.
    """
    if isinstance(expr, Num):
        return expr.value
    if isinstance(expr, Pi):
        return math.pi
    if isinstance(expr, Name):
        return names[expr.id]
    if isinstance(expr, Weight):
        return weights[expr.index]
    if isinstance(expr, Neg):
        return -evaluate(expr.operand, names, weights)
    if isinstance(expr, Func):
        value = evaluate(expr.operand, names, weights)
        try:
            return getattr(math, FUNCTIONS[expr.name])(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ConversionError(
                f"cannot compute {expr.name}({value!r}): {error}"
            ) from error
    left = evaluate(expr.left, names, weights)
    right = evaluate(expr.right, names, weights)
    if (
        expr.op == "^"
        and isinstance(left, int)
        and isinstance(right, int)
        and right > 0
        and left.bit_length() * right > _LARGEST_POWER_BITS
    ):
        # Python would compute the whole integer, however long that takes.
        raise ConversionError(f"cannot compute {left} ^ {right}: the result is too large")
    try:
        if expr.op == "+":
            return left + right
        if expr.op == "-":
            return left - right
        if expr.op == "*":
            return left * right
        if expr.op == "/":
            return left / right
        return left**right
    except (TypeError, ZeroDivisionError, OverflowError) as error:
        raise ConversionError(
            f"cannot compute {left!r} {expr.op} {right!r}: {error}"
        ) from error


# An integer power may have this many bits, which is already past any float.
_LARGEST_POWER_BITS = 1024

# Binding strength of each node in Python, weakest first.
_SUM, _PRODUCT, _SIGN, _POWER, _ATOM = 1, 2, 3, 4, 5
_STRENGTH = {"+": _SUM, "-": _SUM, "*": _PRODUCT, "/": _PRODUCT, "^": _POWER}


def _strength(expr: Expr) -> int:
    if isinstance(expr, BinOp):
        return _STRENGTH[expr.op]
    if isinstance(expr, Neg) or (isinstance(expr, Num) and expr.value < 0):
        return _SIGN
    return _ATOM


def render(
    expr: Expr,
    names: Mapping[str, str],
    weight_name: Callable[[int], str],
) -> str:
    """Write `expr` as Python source.

    Args:
        expr: The expression.
        names: The Python name of every `Name` in it.
        weight_name: The Python expression for the weight at an index.

    Returns:
        The source, with parentheses only where Python needs them to compute the
            same tree.
    """

    def wrapped(operand: Expr, minimum: int) -> str:
        text = render(operand, names, weight_name)
        return f"({text})" if _strength(operand) < minimum else text

    if isinstance(expr, Num):
        return repr(expr.value)
    if isinstance(expr, Pi):
        return "math.pi"
    if isinstance(expr, Name):
        return names[expr.id]
    if isinstance(expr, Weight):
        return weight_name(expr.index)
    if isinstance(expr, Neg):
        return "-" + wrapped(expr.operand, _SIGN)
    if isinstance(expr, Func):
        inner = render(expr.operand, names, weight_name)
        return f"math.{FUNCTIONS[expr.name]}({inner})"
    if expr.op == "^":
        # `**` binds tighter than a sign on its left and looser on its right.
        return f"{wrapped(expr.left, _ATOM)} ** {wrapped(expr.right, _SIGN)}"
    level = _STRENGTH[expr.op]
    # The operators are left-associative, so a right operand of the same
    # strength keeps its parentheses: a - (b - c), and a + (b + c) too, whose
    # floating-point sum differs from (a + b) + c.
    return f"{wrapped(expr.left, level)} {expr.op} {wrapped(expr.right, level + 1)}"


def uses_math(expr: Expr) -> bool:
    """Whether the Python source of `expr` needs `import math`."""
    if isinstance(expr, (Pi, Func)):
        return True
    if isinstance(expr, Neg):
        return uses_math(expr.operand)
    if isinstance(expr, BinOp):
        return uses_math(expr.left) or uses_math(expr.right)
    return False


def _pi_fraction(numerator: int, denominator: int) -> Expr:
    top: Expr = Pi() if abs(numerator) == 1 else BinOp("*", Num(abs(numerator)), Pi())
    if numerator < 0:
        top = Neg(top) if abs(numerator) == 1 else BinOp("*", Num(numerator), Pi())
    return top if denominator == 1 else BinOp("/", top, Num(denominator))


_PI_FRACTIONS: list[tuple[float, Expr]] = []
for _denominator in (1, 2, 3, 4, 6, 8, 16, 32):
    for _numerator in range(1, 2 * _denominator + 1):
        if math.gcd(_numerator, _denominator) != 1:
            continue
        for _sign in (1, -1):
            _tree = _pi_fraction(_sign * _numerator, _denominator)
            _PI_FRACTIONS.append((evaluate(_tree, {}, ()), _tree))


def from_float(value: float) -> Expr:
    """Return an expression whose value is exactly `value`.

    A multiple of pi that Python computes to the same `float` is written with
    `math.pi`, so that the converted code reads `math.pi / 2`. Any other value is
    the number itself.
    """
    for known, tree in _PI_FRACTIONS:
        if known == value:
            return tree
    if float(value).is_integer() and abs(value) < 2**53:
        return Num(int(value))
    return Num(float(value))


def linear(terms: Sequence[tuple[float, int]], constant: float) -> Expr:
    """Return `sum(coefficient * weight) + constant` as an expression.

    Args:
        terms: Pairs of a coefficient and the index of a weight.
        constant: The constant term.
    """
    total: Expr | None = None
    for coefficient, index in terms:
        if coefficient == 0:
            continue
        size = abs(coefficient)
        term: Expr = Weight(index)
        if size != 1:
            term = BinOp("*", from_float(size), term)
        if total is None:
            total = term if coefficient > 0 else Neg(term)
        else:
            total = BinOp("+" if coefficient > 0 else "-", total, term)
    if total is None:
        return from_float(constant)
    if constant == 0:
        return total
    return BinOp("+" if constant > 0 else "-", total, from_float(abs(constant)))
