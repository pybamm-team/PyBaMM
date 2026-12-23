"""Typeset folded expression trees as LaTeX."""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from functools import cache
from typing import TYPE_CHECKING

import pybamm
from pybamm.equations.fold import Folded, leaf_label
from pybamm.equations.names import escape_latex, maths_text

if TYPE_CHECKING:
    from pybamm.type_definitions import SympyExpression

# A longer number is written as a fraction, if one is exactly equal to it
MAX_DIGITS = 6
MAX_DENOMINATOR = 10_000
COMPARISONS = (
    pybamm.EqualHeaviside,
    pybamm.NotEqualHeaviside,
    pybamm.Equality,
)


def _number(value: float) -> SympyExpression:
    """Write whole numbers and simple fractions without a decimal point."""
    import sympy

    value = float(value)
    if not math.isfinite(value):
        return sympy.sympify(value)
    if value.is_integer():
        return sympy.Integer(int(value))
    fraction = Fraction(value).limit_denominator(MAX_DENOMINATOR)
    is_exact = float(fraction) == value
    is_long = len(repr(abs(value))) > MAX_DIGITS
    if is_exact and (fraction.denominator <= 12 or is_long):
        return sympy.Rational(fraction.numerator, fraction.denominator)
    return sympy.Float(repr(value))


def _operand(folded: Folded) -> SympyExpression:
    """Convert a child, writing a comparison as the number 0 or 1."""
    import sympy

    expression = to_sympy(folded)
    if folded.label is None and isinstance(folded.symbol, COMPARISONS):
        return sympy.Piecewise((1, expression), (0, True))
    return expression


def _coordinates(symbol: pybamm.Integral) -> list[str]:
    """The names of an integral's variables, each listed once."""
    names = [leaf_label(variable) or "" for variable in symbol.integration_variable]
    return list(dict.fromkeys(names))


def _bracketed(folded: Folded) -> str:
    """The LaTeX of an operator's argument, in brackets unless it is one symbol."""
    latex = to_latex(folded)
    if folded.label is not None and not folded.children:
        return latex
    return rf"\left({latex}\right)"


def _term(folded: Folded) -> str:
    """The LaTeX of an operator's argument, in brackets if it is a sum."""
    latex = to_latex(folded)
    is_sum = getattr(to_sympy(folded), "is_Add", False)
    return rf"\left({latex}\right)" if is_sum else latex


@cache
def _operator_type() -> Callable[..., SympyExpression]:
    """
    A SymPy symbol for an operator, which is in brackets when raised to a power.

    Two of them are equal only if they stand for the same PyBaMM symbol, so SymPy
    does not cancel different operators that look alike.
    """
    import sympy
    from sympy.printing.precedence import PRECEDENCE

    class Operator(sympy.Dummy):
        __slots__ = ()
        precedence = PRECEDENCE["Mul"]

        @classmethod
        def class_key(cls) -> tuple[int, int, str]:
            # Sort it with the other symbols
            return sympy.Symbol.class_key()

    return Operator


def _operator(
    latex: str, symbol: pybamm.Symbol, commutative: bool = True
) -> SympyExpression:
    import sympy

    # Averages have a line or brackets around them already
    if latex.startswith((r"\overline", r"\left\langle")):
        return sympy.Symbol(latex)
    return _operator_type()(latex, dummy_index=hash(symbol), commutative=commutative)


def _applied(name: str, children: tuple[Folded, ...]) -> str:
    arguments = ", ".join(map(to_latex, children))
    return rf"{name}\left({arguments}\right)"


def _special_latex(folded: Folded) -> str | None:
    """The LaTeX of an operator that SymPy cannot write, or None."""
    symbol, children = folded.symbol, folded.children
    if isinstance(symbol, pybamm.Laplacian):
        return rf"\nabla^{{2}} {_bracketed(children[0])}"
    if isinstance(symbol, pybamm.GradientSquared):
        return rf"\left|\nabla {_bracketed(children[0])}\right|^{{2}}"
    if isinstance(symbol, pybamm.BoundaryMass):
        return rf"M_{{\partial}}\left[{to_latex(children[0])}\right]"
    if isinstance(symbol, pybamm.Mass):
        return rf"M\left[{to_latex(children[0])}\right]"
    if isinstance(symbol, pybamm.MatrixMultiplication):
        return " ".join(map(_bracketed, children))
    if isinstance(symbol, pybamm.Gradient):
        return rf"\nabla {_bracketed(children[0])}"
    if isinstance(symbol, pybamm.Divergence):
        return rf"\nabla \cdot {_bracketed(children[0])}"
    if isinstance(symbol, pybamm.BoundaryGradient):
        side = maths_text(symbol.side)
        return rf"\left. \nabla {_bracketed(children[0])} \right|_{{{side}}}"
    if isinstance(
        symbol, pybamm.IndefiniteIntegral | pybamm.BackwardIndefiniteIntegral
    ):
        (variable,) = _coordinates(symbol)
        limits = rf"_{{\text{{left}}}}^{{{variable}}}"
        if isinstance(symbol, pybamm.BackwardIndefiniteIntegral):
            limits = rf"_{{{variable}}}^{{\text{{right}}}}"
        return rf"\int{limits} {_term(children[0])} \, \mathrm{{d}}{variable}"
    if isinstance(symbol, pybamm.BoundaryValue):
        side = maths_text(symbol.side)
        return rf"\left. {_term(children[0])} \right|_{{{side}}}"
    if isinstance(symbol, pybamm.EvaluateAt):
        position = to_latex(children[1])
        return rf"\left. {_term(children[0])} \right|_{{{position}}}"
    if isinstance(symbol, pybamm.ExplicitTimeIntegral):
        return rf"\int_{{0}}^{{t}} {_term(children[0])} \, \mathrm{{d}}t"
    if isinstance(symbol, pybamm.DiscreteTimeSum):
        return rf"\sum_{{t_{{i}}}} {_term(children[0])}"
    if isinstance(symbol, pybamm.XAverage):
        return rf"\overline{{{to_latex(children[0])}}}"
    if symbol.name.endswith("-average") and isinstance(symbol, pybamm.Integral):
        subscript = symbol.name.removesuffix("-average")
        inner = to_latex(children[0])
        return rf"\left\langle {inner} \right\rangle_{{{subscript}}}"
    if type(symbol) is pybamm.Integral:
        variables = _coordinates(symbol)
        signs = r"\i" + "i" * (len(variables) - 1) + "nt"
        differentials = r" \, ".join(
            rf"\mathrm{{d}}{variable}" for variable in variables
        )
        domain = symbol.integration_variable[0].domain
        place = maths_text(" to ".join(dict.fromkeys([domain[0], domain[-1]])))
        return rf"{signs}_{{{place}}} {_term(children[0])} \, {differentials}"
    if isinstance(symbol, pybamm.Concatenation):
        rows = [
            f"{to_latex(child)} & {maths_text(', '.join(original.domain))}"
            for child, original in zip(children, symbol.children, strict=True)
        ]
        return r"\begin{cases} " + r" \\ ".join(rows) + r" \end{cases}"
    return None


def _has_sympy_operator(symbol: pybamm.Symbol) -> bool:
    """Whether a symbol has a conversion that keeps its meaning."""
    operator = getattr(type(symbol), "_sympy_operator", None)
    # The base function returns its argument, which would lose the function
    return operator is not None and operator is not pybamm.Function._sympy_operator


def to_sympy(folded: Folded) -> SympyExpression:
    """
    Convert a folded expression to SymPy.

    Parameters
    ----------
    folded : Folded
        The expression to convert.

    Returns
    -------
    sympy.Basic
        The converted expression. Operators that SymPy lacks are single symbols.
    """
    import sympy

    symbol, children = folded.symbol, folded.children
    if folded.label is not None:
        if children:
            return sympy.Symbol(_applied(folded.label, children))
        return sympy.Symbol(folded.label)
    if isinstance(symbol, pybamm.Scalar):
        return _number(symbol.value)
    if not children:
        return sympy.sympify(symbol.to_equation())

    special = _special_latex(folded)
    if special is not None:
        # SymPy writes factors that do not commute last, and "grad(u) k" is ambiguous
        is_derivative = special.startswith(r"\nabla")
        operator = _operator(special, symbol, commutative=not is_derivative)
        if isinstance(symbol, pybamm.ExplicitTimeIntegral):
            return operator + to_sympy(children[1])
        return operator
    if _has_sympy_operator(symbol):
        try:
            convert = getattr(symbol, "_sympy_operator")  # noqa: B009
            return sympy.sympify(convert(*map(_operand, children)))
        except (NotImplementedError, TypeError):
            pybamm.logger.debug(f"No SymPy conversion for {type(symbol).__name__}")
    name = symbol.name.removeprefix("function (").removesuffix(")")
    name = escape_latex(name)
    return _operator(_applied(rf"\operatorname{{{name}}}", children), symbol)


def _print(expression: SympyExpression) -> str:
    """Print an expression, with a space between names that are written as text."""
    import sympy

    latex = str(sympy.latex(expression))
    if r"\text{" in latex:
        return str(sympy.latex(expression, mul_symbol=r" \, "))
    return latex


def to_latex(folded: Folded) -> str:
    """Convert a folded expression to LaTeX."""
    return _print(_operand(folded))


def equation_latex(lhs: str, rhs: Folded, terms_per_line: int = 3) -> str:
    """
    Write an equation, splitting a long sum over several lines.

    Parameters
    ----------
    lhs : str
        The LaTeX of the left-hand side.
    rhs : Folded
        The right-hand side.
    terms_per_line : int, optional
        The most terms of a sum to put on one line.

    Returns
    -------
    str
        The LaTeX of the equation, without maths delimiters.
    """
    import sympy
    from sympy.printing.latex import multiline_latex

    expression = to_sympy(rhs)
    if len(sympy.Add.make_args(expression)) <= terms_per_line:
        return f"{lhs} = {_print(expression)}"
    settings = {"mul_symbol": r" \, "} if r"\text{" in _print(expression) else {}
    latex = multiline_latex(
        sympy.Symbol(lhs), expression, terms_per_line, settings=settings
    )
    return str(latex).replace("align*", "aligned")
