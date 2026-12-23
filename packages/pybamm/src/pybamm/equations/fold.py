"""Fold expression trees into smaller trees that are ready to typeset."""

from __future__ import annotations

from dataclasses import dataclass

import pybamm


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


def strip_broadcasts(symbol: pybamm.Symbol) -> pybamm.Symbol:
    """Remove the broadcasts around a symbol."""
    while isinstance(symbol, pybamm.Broadcast):
        symbol = symbol.child
    return symbol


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
        return symbol.name.split("_")[0]
    return symbol.print_name or symbol.name


def plain_fold(symbol: pybamm.Symbol) -> Folded:
    """Fold a symbol, labelling only its leaves and parameter functions."""
    symbol = strip_broadcasts(symbol)
    if is_leaf(symbol):
        return Folded(symbol, label=leaf_label(symbol))
    children = tuple(plain_fold(child) for child in symbol.children)
    if isinstance(symbol, pybamm.FunctionParameter):
        return Folded(symbol, children, label=leaf_label(symbol))
    return Folded(symbol, children)
