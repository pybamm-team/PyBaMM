from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Any, Self

import casadi
import numpy as np
import numpy.typing as npt
import scipy.sparse

import pybamm
from pybamm.util import is_sparse

if TYPE_CHECKING:  # pragma: no cover
    from pybamm.type_definitions import ChildValue, RustSymbols, SympyExpression


class Conditional(pybamm.Symbol):
    """
    A node in the expression tree representing a branch selection on a scalar selector.

    The first child is the selector ``s``. Branch ``i`` is active when
    ``i - 0.5 < s < i + 0.5`` using 1-based indexing. If no branch matches, the
    expression evaluates to zero with the same shape as the branch children.
    """

    __slots__ = ("_returns_scalar",)

    def __init__(self, selector: pybamm.Symbol, *branches: pybamm.Symbol) -> None:
        selector = pybamm.convert_to_symbol(selector)
        branch_symbols = [pybamm.convert_to_symbol(branch) for branch in branches]
        if not branch_symbols:
            raise ValueError("Conditional requires at least one branch child")
        if selector.shape_for_testing != ():
            raise ValueError("Conditional selector must evaluate to a scalar")

        domains = self._combine_children_domains(branch_symbols)
        first_shape = branch_symbols[0].shape_for_testing
        first_size = branch_symbols[0].size_for_testing
        returns_scalar = first_size == 1
        for branch in branch_symbols[1:]:
            compatible_shape = (
                branch.size_for_testing == 1
                if returns_scalar
                else branch.shape_for_testing == first_shape
            )
            if not compatible_shape:
                raise ValueError(
                    "Conditional branches must all have the same shape, not "
                    f"{first_shape} and {branch.shape_for_testing}"
                )

        self._returns_scalar = returns_scalar
        super().__init__(
            "conditional", children=[selector, *branch_symbols], domains=domains
        )

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        return cls(*snippet["children"])

    @property
    def selector(self) -> pybamm.Symbol:
        return self._children[0]

    @property
    def branches(self) -> tuple[pybamm.Symbol, ...]:
        return self._children[1:]

    def __str__(self) -> str:
        children = ", ".join(str(child) for child in self._children)
        return f"conditional({children})"

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> pybamm.Symbol:
        children = self._children_for_copying(new_children)
        if len(children) < 2:
            raise ValueError("Conditional must have a selector and at least one branch")
        return self.__class__(*children)

    @staticmethod
    def _coerce_selector_value(value: ChildValue) -> float:
        if isinstance(value, numbers.Real):
            return float(value)

        value = np.asarray(value)
        if value.dtype.kind == "c":
            raise TypeError("Conditional selector must evaluate to a real number")
        if value.size != 1:
            raise ValueError("Conditional selector must evaluate to a scalar")
        return float(value.reshape(-1)[0])

    def _active_branch_index(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict[str, Any] | str | None = None,
    ) -> int | None:
        selector_value = self._coerce_selector_value(
            self.selector.evaluate(t, y, y_dot, inputs)
        )
        for branch_index, _branch in enumerate(self.branches, start=1):
            if branch_index - 0.5 < selector_value < branch_index + 0.5:
                return branch_index - 1
        return None

    @staticmethod
    def _zero_like(template: ChildValue) -> ChildValue:
        if isinstance(template, numbers.Number):
            return 0
        if is_sparse(template):
            return scipy.sparse.csr_matrix(template.shape)
        return np.zeros_like(template)

    def evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict[str, Any] | str | None = None,
    ) -> ChildValue:
        branch_index = self._active_branch_index(t, y, y_dot, inputs)
        if branch_index is None:
            if self._returns_scalar:
                return 0
            return self._zero_like(self.branches[0].evaluate_for_shape())
        value = self.branches[branch_index].evaluate(t, y, y_dot, inputs)
        if self._returns_scalar and not isinstance(value, numbers.Number):
            return self._coerce_selector_value(value)
        return value

    def _evaluate_for_shape(self) -> ChildValue:
        if self._returns_scalar:
            return np.nan
        return self.branches[0].evaluate_for_shape()

    def _evaluates_on_edges(self, dimension: str) -> bool:
        return any(branch.evaluates_on_edges(dimension) for branch in self.branches)

    def is_constant(self) -> bool:
        return all(child.is_constant() for child in self._children)

    def _diff(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        return Conditional(
            self.selector,
            *[branch.diff(variable) for branch in self.branches],
        )

    def _jac(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        return Conditional(
            self.selector,
            *[branch.jac(variable) for branch in self.branches],
        )

    def _to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[pybamm.Symbol, casadi.MX],
    ) -> casadi.MX:
        """See :meth:`pybamm.Symbol._to_casadi()`.

        Dispatch to per-branch Functions via a Switch (``casadi.Function.conditional``)
        so only the active branch runs.

        A Switch requires every branch (and the default) to share one output
        sparsity. We use the *union* of the branch sparsities rather than a dense
        fill: for a scalar control residual this is identical, but when this node
        carries matrix-valued branch jacobians (the symbolic-jacobian path,
        ``Conditional._jac``) the union keeps the jacobian sparse instead of
        full-bandwidth.
        """
        selector = self.selector._to_casadi_inner(t, y, y_dot, inputs, casadi_symbols)
        converted_branches = [
            branch._to_casadi_inner(t, y, y_dot, inputs, casadi_symbols)
            for branch in self.branches
        ]
        shared = [*(s for s in (t, y, y_dot) if s is not None), *inputs.values()]
        if not all(isinstance(s, casadi.MX) and s.is_valid_input() for s in shared):
            # Function arguments must be purely symbolic, which inputs sliced from
            # one vector are not, so the branches take the symbols they depend on
            shared = casadi.symvar(
                casadi.vertcat(*(casadi.vec(branch) for branch in converted_branches))
            )
        union = converted_branches[0].sparsity()
        for converted in converted_branches[1:]:
            union = union.unite(converted.sparsity())
        branch_functions = [
            casadi.Function(
                f"cond_branch_{index}", shared, [casadi.project(converted, union)]
            )
            for index, converted in enumerate(converted_branches)
        ]
        # No branch matches -> zeros in the shared (union) sparsity.
        default_function = casadi.Function(
            "cond_default",
            shared,
            [casadi.project(casadi.MX.zeros(union.size1(), union.size2()), union)],
        )
        switch = casadi.Function.conditional(
            "cond_switch", branch_functions, default_function
        )
        # pybamm 1-based round-to-nearest windows -> casadi 0-based truncating Switch:
        # floor(s+0.5)-1, eq() guard sends half-integer boundaries to -1 (the default).
        shifted = selector + 0.5
        floored = casadi.floor(shifted)
        on_boundary = casadi.eq(floored, shifted)
        index = casadi.if_else(on_boundary, -1, floored - 1)
        return switch(index, *shared)

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        converted_selector = self.selector._to_rust_inner(graph, rust_symbols)
        converted_branches = [
            branch._to_rust_inner(graph, rust_symbols) for branch in self.branches
        ]
        return graph.conditional(converted_selector, converted_branches)

    def to_equation(self) -> SympyExpression:
        import sympy

        if self.print_name is not None:
            return sympy.Symbol(self.print_name)
        return sympy.Function("Conditional")(
            *[child.to_equation() for child in self._children]
        )
