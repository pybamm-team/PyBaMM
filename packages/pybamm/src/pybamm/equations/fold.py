"""Fold expression trees into smaller trees that are ready to typeset."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, TypeAlias

import pybamm

if TYPE_CHECKING:
    from pybamm.equations.names import SymbolNames

NoteKind: TypeAlias = Literal[
    "scaling", "limit", "smoothing", "asymptote", "mass matrix"
]
# The print name of terms added to a potential to keep it finite starts with this
ASYMPTOTE = r"U^{\mathrm{asym}}"
# Expressions with more nodes than this are split into definitions
MAX_SIZE = 40
# Expressions with fewer nodes than this are not worth defining
MIN_SIZE = 8
# A larger tolerance is only a numerical limit if it keeps an expression from zero
TINY = 1e-8
SUMS = (pybamm.Addition, pybamm.Subtraction, pybamm.Negate)
PRODUCTS = (pybamm.Multiplication, pybamm.Division, pybamm.Negate)


@dataclass(frozen=True)
class Folded:
    """
    A node of an expression tree, as it is displayed.

    Parameters
    ----------
    symbol : pybamm.Symbol
        The original node, without any broadcasts around it.
    children : tuple of Folded, optional
        The displayed children. A label with children is an applied function.
    label : str, optional
        The LaTeX that stands for the node.
    """

    symbol: pybamm.Symbol
    children: tuple[Folded, ...] = ()
    label: str | None = None

    def pre_order(self) -> Iterator[Folded]:
        """Iterate over this node and everything displayed below it."""
        yield self
        for child in self.children:
            yield from child.pre_order()


def strip_broadcasts(symbol: pybamm.Symbol) -> pybamm.Symbol:
    """Remove the broadcasts around a symbol."""
    while isinstance(symbol, pybamm.Broadcast):
        symbol = symbol.child
    return symbol


def displayed_children(symbol: pybamm.Symbol) -> tuple[pybamm.Symbol, ...]:
    """The children of a symbol, and any expression that it holds besides them."""
    children = tuple(symbol.children)
    if isinstance(symbol, pybamm.ExplicitTimeIntegral):
        return (*children, symbol.initial_condition)
    if isinstance(symbol, pybamm.EvaluateAt):
        return (*children, symbol.position)
    if isinstance(symbol, pybamm.SizeAverage) and symbol.f_a_dist is not None:
        return (*children, symbol.f_a_dist)
    return children


def is_leaf(symbol: pybamm.Symbol) -> bool:
    """Whether a symbol is displayed without looking at its children."""
    return not symbol.children or isinstance(symbol, pybamm.ConcatenationVariable)


def leaf_label(symbol: pybamm.Symbol) -> str | None:
    """The LaTeX of a leaf, or None for a number."""
    if isinstance(symbol, pybamm.Constant):
        return symbol.name
    if isinstance(symbol, pybamm.Scalar | pybamm.Array):
        return None
    if isinstance(symbol, pybamm.Time):
        return "t"
    if isinstance(symbol, pybamm.SpatialVariable):
        # x_n, x_s and x_p are all the same coordinate
        name = symbol.name.split("_")[0]
        # The particle size would otherwise look like the gas constant
        return r"\mathcal{R}" if name == "R" else name
    return symbol.print_name or symbol.name


def plain_fold(symbol: pybamm.Symbol) -> Folded:
    """Fold a symbol, labelling only its leaves and parameter functions."""
    symbol = strip_broadcasts(symbol)
    if is_leaf(symbol):
        return Folded(symbol, label=leaf_label(symbol))
    children = tuple(plain_fold(child) for child in displayed_children(symbol))
    if isinstance(symbol, pybamm.FunctionParameter):
        return Folded(symbol, children, label=leaf_label(symbol))
    return Folded(symbol, children)


@dataclass(frozen=True)
class Note:
    """
    A difference between the equation on display and the one that is solved.

    Parameters
    ----------
    kind : str
        The reason for the difference.
    shown : Folded
        What the equation displays.
    exact : Folded
        What the solver uses.
    solved : pybamm.Symbol
        The original node that `exact` displays.
    within : str, optional
        The LaTeX of the function or quantity in which the difference applies.
    """

    kind: NoteKind
    shown: Folded
    exact: Folded
    solved: pybamm.Symbol
    within: str | None = None


def size(folded: Folded) -> int:
    """The number of nodes in a folded expression."""
    return 1 + sum(map(size, folded.children))


def is_free(symbol: pybamm.Symbol) -> bool:
    """Whether a symbol is free of states, space and time."""
    varying = (
        pybamm.VariableBase,
        pybamm.ConcatenationVariable,
        pybamm.CoupledVariable,
        pybamm.IndependentVariable,
    )
    return not any(isinstance(node, varying) for node in symbol.pre_order())


def _is_number(symbol: pybamm.Symbol) -> bool:
    return isinstance(strip_broadcasts(symbol), pybamm.Scalar)


def _is_label(folded: Folded) -> bool:
    return folded.label is not None or not folded.children


def _parts(folded: Folded) -> Iterator[Folded]:
    """The terms of a sum, the factors of a product, or else the children."""
    for operators in (SUMS, PRODUCTS):
        if isinstance(folded.symbol, operators):
            for child in folded.children:
                if isinstance(child.symbol, operators) and not _is_label(child):
                    yield from _parts(child)
                else:
                    yield child
            return
    yield from folded.children


def _replace(folded: Folded, old: Folded, new: Folded) -> Folded:
    if folded == old:
        return new
    children = tuple(_replace(child, old, new) for child in folded.children)
    return Folded(folded.symbol, children, folded.label)


class Folder:
    """
    Fold expressions, collecting the definitions and notes that explain them.

    Parameters
    ----------
    variables : Mapping[str, pybamm.Symbol]
        The named quantities, which are displayed as symbols.
    names : SymbolNames
        The LaTeX symbols of the quantities.
    roots : Iterable of pybamm.Symbol
        Every expression that will be folded.

    Attributes
    ----------
    notes : list of Note
        The differences from what is solved, in order of first use.
    definitions : dict
        The contents of each quantity displayed as a symbol, in order of first use.
    named : dict
        The name of each named quantity.
    calls : dict
        Each use of a parameter function, displayed with its arguments.
    """

    def __init__(
        self,
        variables: Mapping[str, pybamm.Symbol],
        names: SymbolNames,
        roots: Iterable[pybamm.Symbol],
    ) -> None:
        self.names = names
        self.notes: list[Note] = []
        self.definitions: dict[pybamm.Symbol, Folded] = {}
        self.named: dict[pybamm.Symbol, str] = {}
        self.calls: dict[pybamm.FunctionParameter, Folded] = {}
        self._name_variables(variables)
        # The functions and definitions that are being folded, outermost first
        self._within: list[str | None] = []
        self._uses: dict[pybamm.Symbol, int] = {}
        self._argument_sets: dict[
            tuple[str, object], set[tuple[pybamm.Symbol, ...]]
        ] = {}
        # Expressions that must not be zero, as denominators or arguments of logarithms
        self._guarded: set[pybamm.Symbol] = set()
        self._scan(roots)

    def fold(self, symbol: pybamm.Symbol, within: str | None = None) -> Folded:
        """
        Fold an expression, which is displayed by its contents, not its name.

        Parameters
        ----------
        symbol : pybamm.Symbol
            The expression.
        within : str, optional
            The LaTeX of the quantity it belongs to, which is given in its notes.

        Returns
        -------
        Folded
            The folded expression.
        """
        symbol = strip_broadcasts(symbol)
        if is_leaf(symbol):
            return self._leaf(symbol)
        self._within.append(within)
        folded = self._contents(symbol, in_function=False)
        self._within.pop()
        return folded

    def fold_part(self, symbol: pybamm.Symbol) -> Folded:
        """Fold an expression, which is displayed by its name if it has one."""
        return self._fold(symbol, in_function=False)

    def fold_algebraic(
        self, symbol: pybamm.Symbol, within: str | None = None
    ) -> Folded:
        """Fold an expression that equals zero, moving a constant factor to a note."""
        symbol = strip_broadcasts(symbol)
        if isinstance(symbol, pybamm.Multiplication):
            for factor, other in (
                (symbol.left, symbol.right),
                (symbol.right, symbol.left),
            ):
                if is_free(factor) and not is_free(other):
                    shown = self.fold(other, within)
                    folded = self._fold(factor, in_function=False)
                    in_order = (folded, shown)
                    if factor is symbol.right:
                        in_order = (shown, folded)
                    exact = Folded(symbol, in_order)
                    return self._note("scaling", shown, exact, within)
        return self.fold(symbol, within)

    def is_used(self, symbol: pybamm.Symbol) -> bool:
        """Whether an expression is a part of another."""
        return symbol in self._uses

    def _name_variables(self, variables: Mapping[str, pybamm.Symbol]) -> None:
        def preference(name: str) -> tuple[bool, bool]:
            return (not self.names.has_symbol(name), "[" not in name)

        for name in sorted(variables, key=preference):
            symbol = strip_broadcasts(variables[name])
            # A gradient is as short as any name that it could be given
            own_symbol = (pybamm.FunctionParameter, pybamm.Gradient)
            if not is_leaf(symbol) and not isinstance(symbol, own_symbol):
                self.named.setdefault(symbol, name)

    def _scan(self, roots: Iterable[pybamm.Symbol]) -> None:
        """Count how often each expression and function is used."""
        self.names.reserve("t")
        seen: set[pybamm.Symbol] = set()
        stack = [strip_broadcasts(root) for root in roots]
        while stack:
            symbol = stack.pop()
            if symbol in seen:
                continue
            seen.add(symbol)
            if isinstance(symbol, pybamm.SpatialVariable):
                self.names.reserve(leaf_label(symbol) or "")
            if is_leaf(symbol):
                continue
            children = [strip_broadcasts(child) for child in displayed_children(symbol)]
            if isinstance(symbol, pybamm.Division | pybamm.Log):
                self._guarded.add(children[-1])
            if isinstance(symbol, pybamm.FunctionParameter):
                calls = self._argument_sets.setdefault(
                    self._function_key(symbol), set()
                )
                calls.add(tuple(children))
            for child in children:
                self._uses[child] = self._uses.get(child, 0) + 1
            stack.extend(children)

    @staticmethod
    def _function_key(symbol: pybamm.FunctionParameter) -> tuple[str, object]:
        return (symbol.name, symbol.diff_variable)

    def _leaf(self, symbol: pybamm.Symbol) -> Folded:
        label = leaf_label(symbol)
        if label is not None and not isinstance(
            symbol, pybamm.Time | pybamm.SpatialVariable
        ):
            label = self.names.latex(symbol)
        return Folded(symbol, label=label)

    def _fold(self, symbol: pybamm.Symbol, in_function: bool) -> Folded:
        symbol = strip_broadcasts(symbol)
        if is_leaf(symbol):
            return self._leaf(symbol)
        if isinstance(symbol, pybamm.FunctionParameter):
            return self._function(symbol)
        if (symbol._raw_print_name or "").startswith(ASYMPTOTE):
            shown = Folded(symbol, label=self.names.latex(symbol))
            children = self._fold_children(symbol, in_function)
            return self._note("asymptote", shown, Folded(symbol, children))
        if symbol in self.named or self.names.is_named(symbol):
            label = self.names.latex(symbol, self.named.get(symbol))
            if symbol not in self.definitions:
                # Keep the place, so that a quantity is listed before what it uses
                shown = Folded(symbol, label=label)
                self.definitions[symbol] = shown
                self._within.append(label)
                self.definitions[symbol] = self._contents(symbol, in_function=False)
                self._within.pop()
            return Folded(symbol, label=label)
        if symbol in self.definitions:
            return Folded(symbol, label=self.names.latex(symbol))
        contents = self._contents(symbol, in_function)
        if (
            self._uses.get(symbol, 0) > 1
            and contents.symbol == symbol
            and size(contents) >= MIN_SIZE
        ):
            return self._define(contents)
        return contents

    def _define(self, contents: Folded) -> Folded:
        self.definitions[contents.symbol] = contents
        return Folded(contents.symbol, label=self.names.latex(contents.symbol))

    def _fold_children(
        self, symbol: pybamm.Symbol, in_function: bool
    ) -> tuple[Folded, ...]:
        return tuple(
            self._fold(child, in_function) for child in displayed_children(symbol)
        )

    def _function_label(self, symbol: pybamm.FunctionParameter) -> str:
        label = self.names.latex(symbol)
        if symbol.diff_variable is None:
            return label
        variable = self.fold_part(symbol.diff_variable).label
        if variable is None:
            # Differentiation is with respect to an unnamed argument, so give its place
            arguments = [strip_broadcasts(child) for child in symbol.children]
            place = strip_broadcasts(symbol.diff_variable)
            variable = str(arguments.index(place) + 1) if place in arguments else ""
        return rf"\partial_{{{variable}}} {label}"

    def _apply(self, symbol: pybamm.FunctionParameter) -> Folded:
        """A function with its arguments."""
        label = self._function_label(symbol)
        self._within.append(label)
        children = self._fold_children(symbol, in_function=True)
        self._within.pop()
        folded = Folded(symbol, children, label)
        self.calls.setdefault(symbol, folded)
        return folded

    def _function(self, symbol: pybamm.FunctionParameter) -> Folded:
        applied = self._apply(symbol)
        label = applied.label
        if len(self._argument_sets.get(self._function_key(symbol), ())) > 1:
            return applied
        coordinates = (pybamm.IndependentVariable, pybamm.Scalar)
        if not all(
            isinstance(strip_broadcasts(child), coordinates)
            for child in symbol.children
        ):
            self.definitions.setdefault(symbol, applied)
        return Folded(symbol, label=label)

    def _contents(self, symbol: pybamm.Symbol, in_function: bool) -> Folded:
        """Fold the operator at the top of an expression and its children."""
        if isinstance(symbol, pybamm.FunctionParameter):
            return self._apply(symbol)
        if self._limited(symbol, in_function) is not None:
            shown, exact = self._fold_limits(symbol, in_function)
            return self._note("limit", shown, exact)
        if isinstance(symbol, pybamm.Arcsinh2 | pybamm.RegPower):
            exact = Folded(symbol, self._fold_children(symbol, in_function))
            return self._note("smoothing", _without_smoothing(exact), exact)
        if isinstance(symbol, pybamm.MatrixMultiplication) and isinstance(
            symbol.left, pybamm.Mass | pybamm.BoundaryMass
        ):
            exact = Folded(symbol, self._fold_children(symbol, in_function))
            return self._note("mass matrix", exact.children[1], exact)
        children = self._fold_children(symbol, in_function)
        if isinstance(symbol, pybamm.Interpolant):
            return Folded(symbol, children, self.names.interpolant(symbol))
        return self._split(Folded(symbol, children))

    def _limited(
        self, symbol: pybamm.Symbol, in_function: bool
    ) -> pybamm.Symbol | None:
        """The quantity that a maximum or minimum guards, or None for a real one."""
        if not isinstance(symbol, pybamm.Maximum | pybamm.Minimum):
            return None
        tolerances = [v for v in pybamm.settings.tolerances.values() if v != 0]
        for bound, other in (
            (symbol.right, symbol.left),
            (symbol.left, symbol.right),
        ):
            if not is_free(bound) or _is_number(other):
                continue
            number = strip_broadcasts(bound)
            is_tolerance = (
                isinstance(number, pybamm.Scalar)
                and number.value in tolerances
                and (number.value <= TINY or symbol in self._guarded)
            )
            if is_tolerance or (
                in_function and (not is_free(other) or _is_number(bound))
            ):
                return other
        return None

    def _fold_limits(
        self, symbol: pybamm.Symbol, in_function: bool
    ) -> tuple[Folded, Folded]:
        """The guarded quantity, and the same quantity with all its limits."""
        symbol = strip_broadcasts(symbol)
        limited = self._limited(symbol, in_function)
        if limited is None:
            shown = self._fold(symbol, in_function)
            return shown, shown
        shown, exact_limited = self._fold_limits(limited, in_function)
        children = tuple(
            exact_limited if child is limited else self._fold(child, in_function)
            for child in symbol.children
        )
        return shown, Folded(symbol, children)

    def _note(
        self, kind: NoteKind, shown: Folded, exact: Folded, within: str | None = None
    ) -> Folded:
        if within is None and self._within:
            within = self._within[-1]
        note = Note(kind, shown, exact, exact.symbol, within)
        if note not in self.notes:
            self.notes.append(note)
        return shown

    def _split(self, folded: Folded) -> Folded:
        """Define the largest parts of an expression until it is small enough."""
        while size(folded) > MAX_SIZE:
            parts: Sequence[Folded] = [
                part
                for part in _parts(folded)
                if not _is_label(part) and size(part) >= MIN_SIZE
            ]
            if not parts:
                break
            largest = max(parts, key=size)
            label = self._define(largest)
            folded = _replace(folded, largest, label)
            self.notes = [
                replace(
                    note,
                    shown=_replace(note.shown, largest, label),
                    exact=_replace(note.exact, largest, label),
                )
                for note in self.notes
            ]
        return folded


def _without_smoothing(exact: Folded) -> Folded:
    """The function that a smoothed function approximates."""
    if isinstance(exact.symbol, pybamm.Arcsinh2):
        numerator, denominator = exact.symbol.children
        ratio = pybamm.Division(numerator, denominator)
        return Folded(pybamm.Arcsinh(ratio), (Folded(ratio, exact.children),))
    base, exponent, _ = exact.symbol.children
    folded_base, folded_exponent, _ = exact.children
    sign, magnitude = pybamm.Sign(base), pybamm.AbsoluteValue(base)
    power = pybamm.Power(magnitude, exponent)
    folded_magnitude = Folded(magnitude, (folded_base,))
    return Folded(
        pybamm.Multiplication(sign, power),
        (
            Folded(sign, (folded_base,)),
            Folded(power, (folded_magnitude, folded_exponent)),
        ),
    )
