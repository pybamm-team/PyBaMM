#
# Scalar class
#
from __future__ import annotations

import math
import numbers
from typing import Any, Literal, Self

import casadi
import numpy as np
import numpy.typing as npt

import pybamm
from pybamm.expression_tree.symbol import _EMPTY_DOMAINS
from pybamm.type_definitions import ChildValue, Numeric, RustSymbols, SympyExpression


class Scalar(pybamm.Symbol):
    """
    A node in the expression tree representing a scalar value.

    Parameters
    ----------
    value : numeric
        the value returned by the node when evaluated
    name : str, optional
        the name of the node. Defaulted to ``str(value)`` if not provided


    """

    __slots__ = ("_value",)
    # scalars with equal values are the same symbol whatever they are called
    _id_excluded_fields = ("_name",)

    def __init__(
        self,
        value: Numeric | numbers.Real,
        name: str | None = None,
    ) -> None:
        # set default name if not provided
        self._value: np.float64 = np.float64(
            value.item() if isinstance(value, np.ndarray) else value
        )
        if name is None:
            name = str(self.value)

        super().__init__(name)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        # Legacy compact JSON omitted "name"; fall back to the __init__ default.
        return cls(snippet["value"], name=snippet.get("name"))

    def __str__(self) -> str:
        return str(self.value)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, numbers.Number):
            if type(self) is not Scalar or self._domains is not _EMPTY_DOMAINS:
                return False
            # Numeric zeros share a key. Only positive zero can share it without
            # making distinct signed-zero symbols equal through a third key.
            if self.value == 0 and np.signbit(self.value):
                return False
            # Python compares floats to integers without rounding the integer.
            if isinstance(other, np.number):
                other = other.item()
            return float(self.value) == other
        return super().__eq__(other)

    def __hash__(self) -> int:
        # Equal NaN symbols share an id, while Python hashes each NaN separately.
        if type(self) is not Scalar or math.isnan(self.value):
            return self.id
        return hash(self.value)

    @property
    def value(self) -> np.float64:
        """The value returned by the node when evaluated."""
        return self._value

    def _base_evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict[str, Any] | str | None = None,
    ) -> ChildValue:
        """See :meth:`pybamm.Symbol._base_evaluate()`."""
        return self._value

    def _to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[pybamm.Symbol, casadi.MX],
    ) -> casadi.MX:
        """See :meth:`pybamm.Symbol._to_casadi()`."""
        return casadi.MX(self._value)

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        return graph.scalar(float(self.value))

    def _jac(self, variable: pybamm.Symbol) -> pybamm.Scalar:
        """See :meth:`pybamm.Symbol._jac()`."""
        return pybamm.Scalar(0)

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> Scalar:
        """See :meth:`pybamm.Symbol.create_copy()`."""
        if new_children is None or len(new_children) == 0:
            return Scalar(self.value, self.name)
        else:
            raise ValueError(
                f"Cannot create a copy of a scalar with new children: {new_children}"
            )

    def is_constant(self) -> bool:
        """See :meth:`pybamm.Symbol.is_constant()`."""
        return True

    def to_equation(self) -> SympyExpression:
        """Returns the value returned by the node when evaluated."""
        import sympy

        if self.print_name is not None:
            return sympy.Symbol(self.print_name)
        else:
            return self.value

    def to_json(self) -> dict[str, Any]:
        """
        Method to serialise a Symbol object into JSON.
        """

        # The kernel does not recurse into hook fields, so the float-sentinel leaf
        # codec never sees self.value; carry inf/nan as standard-JSON tokens here.
        value = self.value
        if isinstance(value, np.floating):
            if np.isposinf(value):
                value = "Infinity"
            elif np.isneginf(value):
                value = "-Infinity"
            elif np.isnan(value):
                value = "NaN"

        json_dict: dict[str, Any] = {"name": self.name, "value": value}

        return json_dict


class Constant(Scalar):
    """
    A node in the expression tree representing a named constant value. This is a subclass of
    :class:`pybamm.Scalar` and is used to represent named constants such as :math:`R`, :math:`F`,
    and :math:`k_b`. Counterintuitively, the "is_constant" method is set to False, so that
    named constants are not simplified when constructed.

    Parameters
    ----------
    value : numeric
        the value returned by the node when evaluated
    name : str
        the name of the node
    """

    __slots__ = ()

    def __init__(self, value: Numeric, name: str) -> None:
        super().__init__(value, name)

    def is_constant(self) -> Literal[False]:
        """
        The value is constant, but setting this to False makes sure we retain named constants
        in the expression tree. For example, `pybamm.constants.R + 2` should not be
        simplified to `10.314462618` until after the expression is evaluated. See :meth:`pybamm.Symbol.is_constant()`.
        """
        return False

    def __str__(self) -> str:
        return str(self.name)
