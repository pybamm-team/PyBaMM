"""
Class to regularise sqrt and power operations in a PyBaMM expression tree.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np

import pybamm
from pybamm.type_definitions import Numeric


class RegulariseSqrtAndPower:
    """
    Callable that replaces Sqrt and Power nodes with RegPower nodes.

    A Sqrt or Power node is replaced with RegPower when the base of the
    operation matches a symbol in the scales map (using that scale) or when
    the base is state-dependent, i.e. contains a variable, state vector or
    time (using the default scale of 1). Bases that are independent of the
    state (e.g. ``pybamm.Parameter`` or ``pybamm.InputParameter`` rate
    constants) are left unchanged: they have no derivative to regularise, and
    RegPower with the default scale of 1 corrupts values smaller than the
    regularisation tolerance delta (e.g. a rate constant of ~1e-9 raised to
    the power 0.5 evaluates ~470x too small).

    Parameters
    ----------
    scales : dict[pybamm.Symbol, pybamm.Symbol]
        Mapping from original symbols to their scale values.
    inputs : dict[str, pybamm.Symbol]
        The inputs dict from FunctionParameter.
    """

    __slots__ = ["scales", "symbol_to_name"]

    scales: dict[pybamm.Symbol, pybamm.Symbol]
    symbol_to_name: dict[pybamm.Symbol, str]

    def __init__(
        self,
        scales: Mapping[pybamm.Symbol, pybamm.Symbol | Numeric],
        inputs: dict[str, pybamm.Symbol],
    ) -> None:
        # Numbers become Scalars, so that equal scales also hash equally
        self.scales = {
            symbol: pybamm.Scalar(scale)
            if isinstance(scale, float | int | np.number)
            else scale
            for symbol, scale in scales.items()
        }
        self.symbol_to_name = {symbol: name for name, symbol in inputs.items()}

    # Equal by value, so that a FunctionParameter's id (which includes its
    # post_processor) is the same for equally regularised parameters
    def __eq__(self, other: object) -> bool:
        return (
            type(other) is type(self)
            and self.scales == other.scales
            and self.symbol_to_name == other.symbol_to_name
        )

    def __hash__(self) -> int:
        return hash(
            (
                type(self),
                frozenset(self.scales.items()),
                frozenset(self.symbol_to_name.items()),
            )
        )

    # Both travel in children: the input symbols, then each (symbol, scale) pair.
    _serialise_derived_params = frozenset({"scales", "inputs"})

    def to_json(self) -> dict[str, Any]:
        pairs = [item for pair in self.scales.items() for item in pair]
        return {
            "input_names": list(self.symbol_to_name.values()),
            "children": [*self.symbol_to_name, *pairs],
        }

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        names = snippet["input_names"]
        children = snippet["children"]
        inputs = dict(zip(names, children[: len(names)], strict=True))
        pairs = children[len(names) :]
        scales = dict(zip(pairs[::2], pairs[1::2], strict=True))
        return cls(scales, inputs)

    def __call__(
        self,
        symbol: pybamm.Symbol,
        inputs: dict[str, pybamm.Symbol] | None = None,
        **kwargs: object,
    ) -> pybamm.Symbol:
        """Apply regularisation to an expression tree."""
        if inputs is None:
            inputs = {}

        # Build resolved scales: processed_symbol -> processed_scale
        resolved_scales: dict[pybamm.Symbol, pybamm.Symbol] = {}

        for original_symbol, scale_ref in self.scales.items():
            # Resolve the scale value through inputs if it's a known symbol
            processed_scale = self._rebuild_expr(scale_ref, inputs)
            if processed_scale is None:
                # Keep original if can't resolve
                processed_scale = scale_ref

            # Get the processed symbol
            if original_symbol in self.symbol_to_name:
                name = self.symbol_to_name[original_symbol]
                if name in inputs:
                    processed_symbol = inputs[name]
                    resolved_scales[processed_symbol] = processed_scale
            else:
                # Complex expression - rebuild with processed symbols
                processed_expr = self._rebuild_expr(original_symbol, inputs)
                if processed_expr is not None:
                    resolved_scales[processed_expr] = processed_scale

        return self._process(symbol, resolved_scales)

    def _rebuild_expr(
        self, expr: pybamm.Symbol, inputs: dict[str, pybamm.Symbol]
    ) -> pybamm.Symbol | None:
        """Rebuild an expression using processed symbols."""
        # First check if this exact expression is in symbol_to_name
        # (e.g., maximum(minimum(c_s, c_max), 0.0) is stored as a whole)
        if expr in self.symbol_to_name:
            name = self.symbol_to_name[expr]
            return inputs.get(name)

        # Leaf nodes
        if not expr.children:
            # Keep Scalars, Parameters, and other constants as-is
            # (Parameters will be processed later by parameter substitutor)
            if isinstance(expr, pybamm.Scalar | pybamm.Parameter):
                return expr
            return None

        # Recursive rebuild for expressions with children
        new_children: list[pybamm.Symbol] = []
        for child in expr.children:
            rebuilt = self._rebuild_expr(child, inputs)
            if rebuilt is None:
                return None
            new_children.append(rebuilt)

        return expr.create_copy(new_children=new_children)

    def _process(
        self, sym: pybamm.Symbol, resolved_scales: dict[pybamm.Symbol, pybamm.Symbol]
    ) -> pybamm.Symbol:
        """Replace Sqrt/Power with RegPower."""

        def regularise(
            node: pybamm.Symbol, new_leaves: tuple[pybamm.Symbol, ...]
        ) -> pybamm.Symbol:
            if isinstance(node, pybamm.Sqrt | pybamm.Power):
                base = new_leaves[0]
                exponent = 0.5 if isinstance(node, pybamm.Sqrt) else new_leaves[1]
                scale = self._get_scale(base, resolved_scales)
                if scale is not None or self._depends_on_state(base):
                    return pybamm.RegPower(base, exponent, scale=scale)
            return pybamm.rebuild(node, new_leaves)

        return pybamm.tree_map(regularise, sym)

    @staticmethod
    def _depends_on_state(expr: pybamm.Symbol) -> bool:
        """Whether the expression depends on the state (or time)."""
        return any(
            isinstance(node, pybamm.VariableBase | pybamm.StateVectorBase | pybamm.Time)
            for node in expr.pre_order()
        )

    def _get_scale(
        self, expr: pybamm.Symbol, resolved_scales: dict[pybamm.Symbol, pybamm.Symbol]
    ) -> pybamm.Symbol | None:
        """Get scale for an expression, defaulting to None.

        Only exact matches are used. For patterns like (c_max - c_s),
        they must be explicitly registered in the scales dict.
        """
        for var, scale in resolved_scales.items():
            if expr == var:
                return scale
        return None
