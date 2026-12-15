from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import casadi
import numpy as np
import numpy.typing as npt

import pybamm

if TYPE_CHECKING:  # pragma: no cover
    from pybamm.type_definitions import ChildValue, SympyExpression


class DiscreteTimeData(pybamm.Interpolant):
    """
    A class for representing data that is only defined at discrete points in time.
    This is implemented as a 1D interpolant with the time points as the nodes.

    Parameters
    ----------

    time_points : :class:`numpy.ndarray`
        The time points at which the data is defined
    data : :class:`numpy.ndarray`
        The data to be interpolated
    name : str
        The name of the data

    """

    __slots__ = ()

    def __init__(
        self, time_points: npt.NDArray[np.float64], data: npt.NDArray[Any], name: str
    ) -> None:
        super().__init__(time_points, data, pybamm.t, name)

    @property
    def _data(self) -> npt.NDArray[Any]:
        """The tabulated values; this class is always built from data, not a symbol."""
        data = self.y
        if data is None:
            raise pybamm.ModelError(f"DiscreteTimeData '{self.name}' has no data")
        return data

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domains": self.domains,
            "time_points": self.x[0].tolist(),
            "data": self._data.tolist(),
        }

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        return cls(
            np.array(snippet["time_points"]),
            np.array(snippet["data"]),
            snippet["name"],
        )

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.create_copy()`."""
        return pybamm.DiscreteTimeData(self.x[0], self._data, self.name)


class DiscreteTimeSum(pybamm.UnaryOperator):
    """
    A node in the expression tree representing a discrete time sum operator.

    .. math::
        \\sum_{i=0}^{N} f(y(t_i), t_i)

    where f is the expression given by the child, and the sum is over the discrete
    time points t_i. The set of time points is given by the :class:`pybamm.DiscreteTimeData` node,
    which must be somewhere in the expression tree given by the child. If the child
    does not contain a :class:`pybamm.DiscreteTimeData` node, then an error will be raised when
    the node is created. If the child contains multiple :class:`pybamm.DiscreteTimeData` nodes,
    an error will be raised when the node is created.


    Parameters
    ----------
    child: :class:`pybamm.Symbol`
        The symbol to be summed

    Attributes
    ----------
    data: :class:`pybamm.DiscreteTimeData`
        The discrete time data node in the child

    Raises
    ------
    :class:`pybamm.ModelError`
        If the child does not contain a :class:`pybamm.DiscreteTimeData` node, or if the child
        contains multiple :class:`pybamm.DiscreteTimeData` nodes.
    """

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol) -> None:
        data_nodes = [
            node for node in child.pre_order() if isinstance(node, DiscreteTimeData)
        ]
        if len(data_nodes) > 1:
            raise pybamm.ModelError(
                "DiscreteTimeSum can only have one DiscreteTimeData node in the child"
            )
        if not data_nodes:
            raise pybamm.ModelError(
                "DiscreteTimeSum must contain a DiscreteTimeData node"
            )
        super().__init__("discrete time sum", child)

    @property
    def data(self) -> DiscreteTimeData:
        """The (unique) :class:`DiscreteTimeData` node inside the child."""
        return next(
            node
            for node in self.child.pre_order()
            if isinstance(node, DiscreteTimeData)
        )

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        # Route through __init__ so self.data is re-derived from the child;
        # the inherited UnaryOperator._from_json uses __new__ and would skip it.
        return cls(snippet["children"][0])

    @property
    def sum_values(self) -> npt.NDArray[Any]:
        return self.data._data

    @property
    def sum_times(self) -> npt.NDArray[np.float64]:
        return self.data.x[0]

    def _unary_evaluate(self, child: ChildValue) -> ChildValue:
        # return result of evaluating the child, we'll only implement the sum once the model is solved (in pybamm.ProcessedVariable)
        return child

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.UnaryOperator._casadi_evaluate()`."""
        return child

    def _sympy_operator(self, child: SympyExpression) -> SympyExpression:
        """Override :meth:`pybamm.UnaryOperator._sympy_operator`"""
        return child

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, child: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.UnaryOperator._rust_node()`."""
        # Pass-through: actual summation happens in ProcessedVariable
        return child
