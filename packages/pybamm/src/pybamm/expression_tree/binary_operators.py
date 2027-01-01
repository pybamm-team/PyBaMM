#
# Binary operator classes
#
from __future__ import annotations

import functools
import numbers
from collections.abc import Callable, Sequence
from typing import Any, Self, cast

import casadi
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, kron

import pybamm
from pybamm.expression_tree.operations._casadi_matmul import (
    try_repeated_row_matmul,
)
from pybamm.expression_tree.symbol import simplify_if_constant
from pybamm.expression_tree.tracing import is_tracing

# create type alias(s)
from pybamm.type_definitions import (
    ChildSymbol,
    ChildValue,
    Numeric,
    RustSymbols,
    SympyExpression,
)
from pybamm.util import is_sparse


def _preprocess_binary(
    left: ChildSymbol, right: ChildSymbol
) -> tuple[pybamm.Symbol, pybamm.Symbol]:
    # fast exit: two symbols on the same (interned) domains need no broadcasting
    if (
        isinstance(left, pybamm.Symbol)
        and isinstance(right, pybamm.Symbol)
        and left._domains is right._domains
    ):
        return left, right
    if isinstance(left, float | int | np.number):
        left = pybamm.Scalar(left)
    elif isinstance(left, np.ndarray):
        if left.ndim > 1:
            raise ValueError("left must be a 1D array")
        left = pybamm.Vector(left)
    if isinstance(right, float | int | np.number):
        right = pybamm.Scalar(right)
    elif isinstance(right, np.ndarray):
        if right.ndim > 1:
            raise ValueError("right must be a 1D array")
        right = pybamm.Vector(right)

    # Check both left and right are pybamm Symbols
    if not (isinstance(left, pybamm.Symbol) and isinstance(right, pybamm.Symbol)):
        raise NotImplementedError(
            f"BinaryOperator not implemented for symbols of type {type(left)} and {type(right)}"
        )

    # Do some broadcasting in special cases, to avoid having to do this manually
    if (
        left._domains["primary"]
        and right._domains["primary"]
        and left._domains["primary"] != right._domains["primary"]
    ):
        if left._domains["primary"] == right._domains["secondary"]:
            left = pybamm.PrimaryBroadcast(left, right._domains["primary"])
        elif right._domains["primary"] == left._domains["secondary"]:
            right = pybamm.PrimaryBroadcast(right, left._domains["primary"])

    return left, right


def _sparse_column_entries(symbol: pybamm.Symbol) -> csr_matrix | None:
    """
    The entries of ``symbol`` if it is a sparse constant column with both stored
    and unstored rows, else ``None``.

    Parameters
    ----------
    symbol : :class:`pybamm.Symbol`
        The operand to inspect.

    Returns
    -------
    :class:`scipy.sparse.csr_matrix` or None
        The column, with duplicate entries summed.
    """
    if not (
        isinstance(symbol, pybamm.Array)
        and is_sparse(symbol.entries)
        and symbol.entries.shape[1:] == (1,)
    ):
        return None
    entries = csr_matrix(symbol.entries, copy=True)
    entries.sum_duplicates()
    # Dense costs less with no row to skip, and the core folds an all-zero operand
    if not 0 < entries.nnz < entries.shape[0]:
        return None
    return entries


def _sparse_column_product_to_rust(
    product: BinaryOperator, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
) -> pybamm.rust.Expr | None:
    """
    Lower an element-wise product with a sparse constant column as a sparse matrix
    product, or return ``None`` when neither operand is one.

    Against a vector the column becomes a diagonal matrix, and against a scalar it
    stays a column, so its unstored rows are never computed.

    Parameters
    ----------
    product : :class:`pybamm.BinaryOperator`
        The element-wise product to lower.
    graph : :class:`pybamm.rust.ExprGraph`
        The graph to allocate the nodes in.
    rust_symbols : dict
        The lowered symbols, by id.

    Returns
    -------
    :class:`pybamm.rust.Expr` or None
        The product's node.
    """
    for column, other in ((product.left, product.right), (product.right, product.left)):
        entries = _sparse_column_entries(column)
        if entries is None or other.size not in (1, entries.shape[0]):
            continue
        if other.size == 1:
            matrix = column._to_rust_matmul_left(graph, rust_symbols)
        else:
            rows = entries.shape[0]
            stored = np.flatnonzero(np.diff(entries.indptr))
            diagonal = csr_matrix((entries.data, (stored, stored)), shape=(rows, rows))
            matrix = pybamm.Array._rust_sparse_matrix(graph, diagonal)
        return graph.matmul(matrix, other._to_rust_inner(graph, rust_symbols))
    return None


def _sparse_column_numerator_to_rust(
    operator: BinaryOperator,
    graph: pybamm.rust.ExprGraph,
    rust_symbols: RustSymbols,
) -> pybamm.rust.Expr | None:
    """
    Lower an operator that is zero wherever its left operand is, such as a quotient,
    on the stored rows of a sparse constant column only, or return ``None`` when the
    left operand is not one.

    Parameters
    ----------
    operator : :class:`pybamm.BinaryOperator`
        The operator to lower.
    graph : :class:`pybamm.rust.ExprGraph`
        The graph to allocate the nodes in.
    rust_symbols : dict
        The lowered symbols, by id.

    Returns
    -------
    :class:`pybamm.rust.Expr` or None
        The operator's node.
    """
    entries = _sparse_column_entries(operator.left)
    if entries is None or operator.right.size not in (1, entries.shape[0]):
        return None
    # An unstored zero never meets the right operand, and the scatter leaves its
    # row exactly zero
    rows = entries.shape[0]
    stored = np.flatnonzero(np.diff(entries.indptr))
    ones, positions = np.ones(stored.size), np.arange(stored.size)
    right = operator.right._to_rust_inner(graph, rust_symbols)
    if operator.right.size > 1:
        gather = csr_matrix((ones, (positions, stored)), shape=(stored.size, rows))
        right = graph.matmul(pybamm.Array._rust_sparse_matrix(graph, gather), right)
    left = graph.array(entries.data)
    scatter = csr_matrix((ones, (stored, positions)), shape=(rows, stored.size))
    return graph.matmul(
        pybamm.Array._rust_sparse_matrix(graph, scatter),
        operator._rust_node(graph, left, right),
    )


class BinaryOperator(pybamm.Symbol):
    """
    A node in the expression tree representing a binary operator (e.g. `+`, `*`)

    Derived classes will specify the particular operator

    Parameters
    ----------

    name : str
        name of the node
    left : :class:`Symbol` or :class:`Number`
        lhs child node (converted to :class:`Scalar` if Number)
    right : :class:`Symbol` or :class:`Number`
        rhs child node (converted to :class:`Scalar` if Number)
    """

    __slots__ = ()

    def __init__(
        self, name: str, left_child: ChildSymbol, right_child: ChildSymbol
    ) -> None:
        left, right = _preprocess_binary(left_child, right_child)

        domains = self._combine_children_domains([left, right])
        super().__init__(name, children=[left, right], domains=domains)

    @property
    def left(self) -> pybamm.Symbol:
        return self._children[0]

    @property
    def right(self) -> pybamm.Symbol:
        return self._children[1]

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """Use to instantiate when deserialising; discretisation has
        already occurred so pre-processing of binaries is not necessary."""

        name, domains = snippet["name"], snippet["domains"]
        instance = cls.__new__(cls)
        super(BinaryOperator, instance).__init__(
            name,
            children=[snippet["children"][0], snippet["children"][1]],
            domains=domains,
        )

        return instance

    def __str__(self) -> str:
        """See :meth:`pybamm.Symbol.__str__()`."""
        # Possibly add brackets for clarity
        left_str = f"{self.left!s}"
        if (
            isinstance(self.left, pybamm.BinaryOperator)
            and not (
                (self.left.name == self.name and self.name != "**")
                or (self.left.name == "*" and self.name == "/")
                or (self.left.name == "+" and self.name == "-")
                or self.name == "+"
            )
        ) or (self.name == "**" and left_str.startswith("-")):
            # ** is right-associative and binds tighter than unary minus
            left_str = f"({left_str})"
        if isinstance(self.right, pybamm.BinaryOperator) and not (
            (self.name == "*" and self.right.name in ["*", "/"]) or self.name == "+"
        ):
            right_str = f"({self.right!s})"
        else:
            right_str = f"{self.right!s}"
        return f"{left_str} {self.name} {right_str}"

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.create_copy()`."""

        if new_children and len(new_children) != 2:
            raise ValueError(
                f"Symbol of type {type(self)} must have exactly two children."
            )
        children = self._children_for_copying(new_children)

        if not perform_simplifications:
            # Concrete subclasses take (left, right), not the base's (name, left, right)
            # pyrefly: ignore[missing-argument, bad-argument-type]
            out = self.__class__(children[0], children[1])
        else:
            # creates a new instance using the overloaded binary operator to perform
            # additional simplifications, rather than just calling the constructor
            out = self._binary_new_copy(children[0], children[1])

        # new children determine the domains; a plain copy keeps this node's
        return out if new_children else out.with_domains(self)

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """
        Performs the overloaded binary operation on the two symbols `left` and `right`,
        to create a binary class instance after performing appropriate simplifying
        checks.
        """
        raise NotImplementedError(
            f"{self.__class__} does not implement _binary_new_copy for the symbol "
            "backend."
        )

    def evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict[str, Any] | str | None = None,
    ) -> ChildValue:
        """See :meth:`pybamm.Symbol.evaluate()`."""
        left = self.left.evaluate(t, y, y_dot, inputs)
        right = self.right.evaluate(t, y, y_dot, inputs)
        return self._binary_evaluate(left, right)

    def _evaluate_for_shape(self) -> ChildValue:
        """See :meth:`pybamm.Symbol.evaluate_for_shape()`."""
        left = self._children[0].evaluate_for_shape()
        right = self._children[1].evaluate_for_shape()
        return self._binary_evaluate(left, right)

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """Calculate the Jacobian of a binary operator."""
        raise NotImplementedError

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """Perform binary operation on nodes 'left' and 'right'."""
        raise NotImplementedError(
            f"{self.__class__} does not implement _binary_evaluate."
        )

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """CasADi analog of :meth:`_binary_evaluate`. Override in subclasses that can
        be converted to CasADi."""
        raise NotImplementedError(
            f"{self.__class__} does not implement _casadi_evaluate for the CasADi "
            "backend."
        )

    def _to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[pybamm.Symbol, casadi.MX],
    ) -> casadi.MX:
        """See :meth:`pybamm.Symbol._to_casadi()`."""
        converted_left, converted_right = self._children_to_casadi(
            t, y, y_dot, inputs, casadi_symbols
        )
        return self._casadi_evaluate(converted_left, converted_right)

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        left, right = self._children_to_rust(graph, rust_symbols)
        return self._rust_node(graph, left, right)

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """Allocate this operator's node in ``graph`` over its converted operands."""
        raise NotImplementedError(
            f"Cannot convert binary operator of type '{type(self).__name__}' "
            f"to the Rust backend. {self._RUST_FALLBACK_HINT}"
        )

    def _evaluates_on_edges(self, dimension: str) -> bool | str:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return self.left.evaluates_on_edges(dimension) or self.right.evaluates_on_edges(
            dimension
        )

    def is_constant(self) -> bool:
        """See :meth:`pybamm.Symbol.is_constant()`."""
        # memoised: simplification asks this of every subtree as it is built
        if self._cached_is_constant is None:
            left, right = self._children
            self._cached_is_constant = left.is_constant() and right.is_constant()
        return self._cached_is_constant

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Apply the SymPy operator. Override in subclasses that have one."""
        raise NotImplementedError(
            f"{self.__class__} does not implement _sympy_operator for the SymPy "
            "backend."
        )

    def to_equation(self) -> SympyExpression:
        """Convert the node and its subtree into a SymPy equation."""
        import sympy

        if self.print_name is not None:
            return sympy.Symbol(self.print_name)
        else:
            child1, child2 = self._children
            eq1 = child1._sympy_operand()
            eq2 = child2._sympy_operand()
            return self._sympy_operator(eq1, eq2)

    def to_json(self) -> dict[str, Any]:
        """
        Method to serialise a BinaryOperator object into JSON.
        """

        json_dict = {"name": self.name, "domains": self.domains}

        return json_dict

    def _t_discon(
        self,
        expr: pybamm.Symbol,
        y0: npt.NDArray[np.float64] | None,
        inputs: dict[str, Any] | str | None,
        t_eval: npt.NDArray[np.float64],
    ) -> list[ChildValue] | npt.NDArray[np.float64]:
        """Returns the discontinuity time-points for a function."""
        raise NotImplementedError(f"`_t_discon` not implemented for {self.name}")


class Power(BinaryOperator):
    """
    A node in the expression tree representing a `**` power operator.
    """

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""
        super().__init__("**", left, right)

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return casadi.power(left, right)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        # apply chain rule and power rule
        base, exponent = self.orphans
        # derivative if variable is in the base
        diff = exponent * (base ** (exponent - 1)) * base.diff(variable)
        # derivative if variable is in the exponent (rare, check separately to avoid
        # unecessarily big tree)
        if any(variable == x for x in exponent.pre_order()):
            diff += (base**exponent) * pybamm.log(base) * exponent.diff(variable)
        return diff

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        # apply chain rule and power rule
        left, right = self.orphans
        if right.evaluates_to_constant_number():
            return (right * left ** (right - 1)) * left_jac
        elif left.evaluates_to_constant_number():
            return (left**right * pybamm.log(left)) * right_jac
        else:
            return (left ** (right - 1)) * (
                right * left_jac + left * pybamm.log(left) * right_jac
            )

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        # don't raise RuntimeWarning for NaNs
        with np.errstate(invalid="ignore"):
            return left**right

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return left**right

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        return left**right

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.pow(left, right)


class Addition(BinaryOperator):
    """
    A node in the expression tree representing an addition operator.
    """

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""
        super().__init__("+", left, right)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        return self.left.diff(variable) + self.right.diff(variable)

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        return left_jac + right_jac

    def _binary_evaluate(self, left: ChildValue, right: ChildValue):
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        return left + right

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return left + right

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return left + right

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        return left + right

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.add(left, right)


class Subtraction(BinaryOperator):
    """
    A node in the expression tree representing a subtraction operator.
    """

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""

        super().__init__("-", left, right)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        return self.left.diff(variable) - self.right.diff(variable)

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        return left_jac - right_jac

    def _binary_evaluate(self, left: ChildValue, right: ChildValue):
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        return left - right

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return left - right

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return left - right

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        return left - right

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.sub(left, right)


class Multiplication(BinaryOperator):
    """
    A node in the expression tree representing a multiplication operator
    (Hadamard product). Overloads cases where the "*" operator would usually return a
    matrix multiplication (e.g. scipy.sparse.coo.coo_matrix)
    """

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""

        super().__init__("*", left, right)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        # apply product rule
        left, right = self.orphans
        return left.diff(variable) * right + left * right.diff(variable)

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        # apply product rule
        left, right = self.orphans
        if left.evaluates_to_constant_number():
            return left * right_jac
        else:
            return right * left_jac + left * right_jac

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""

        if is_sparse(left):
            return csr_matrix(left.multiply(right))
        elif is_sparse(right):
            # Hadamard product is commutative, so we can switch right and left
            return csr_matrix(right.multiply(left))
        else:
            return left * right

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return left * right

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return left * right

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        return left * right

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Symbol._to_rust()`."""
        product = _sparse_column_product_to_rust(self, graph, rust_symbols)
        if product is None:
            return super()._to_rust(graph, rust_symbols)
        return product

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.mul(left, right)


class KroneckerProduct(BinaryOperator):
    """
    A node in the expression tree representing a matrix multiplication operator.
    """

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""
        super().__init__("kronecker product", left, right)

    def diff(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.diff()`."""
        # We shouldn't need this
        raise NotImplementedError(
            "diff not implemented for symbol of type 'MatrixMultiplication'"
        )

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        raise NotImplementedError

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        if is_sparse(left) or is_sparse(right):
            return kron(left, right)
        else:
            return np.kron(left, right)

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return casadi.kron(left, right)

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        raise NotImplementedError

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return pybamm.kronecker_product(left, right)


class TensorProduct(BinaryOperator):
    """
    A node in the expression tree representing an outer (tensor) product.

    The outer product of two tensors creates a new tensor with rank equal to
    the sum of the input ranks. For example:
    - scalar x scalar = scalar (rank 0)
    - scalar x vector = vector (rank 1)
    - vector x vector = matrix (rank 2)

    The result rank is capped at 2.
    """

    __slots__ = ("_result_rank",)
    # derived from the children's ranks
    _id_excluded_fields = ("_result_rank",)

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""
        left_rank = getattr(left, "rank", 0)
        right_rank = getattr(right, "rank", 0)
        result_rank = left_rank + right_rank
        if result_rank > 2:
            raise ValueError(
                f"Tensor product result rank {result_rank} exceeds maximum of 2. "
                f"Left rank: {left_rank}, right rank: {right_rank}"
            )
        self._result_rank = result_rank
        super().__init__("tensor_product", left, right)

    @property
    def result_rank(self) -> int:
        """Return the rank of the resulting tensor."""
        return self._result_rank

    def diff(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.diff()`."""
        raise NotImplementedError("diff not implemented for TensorProduct")

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        raise NotImplementedError("Jacobian not implemented for TensorProduct")

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        # Outer product: result[i,j] = left[i] * right[j]
        return np.outer(np.asarray(left).flatten(), np.asarray(right).flatten())

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        raise NotImplementedError("sympy not implemented for TensorProduct")

    def _binary_new_copy(
        self,
        left: pybamm.Symbol,
        right: pybamm.Symbol,
    ):
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return tensor_product(left, right)


class MatrixMultiplication(BinaryOperator):
    """
    A node in the expression tree representing a matrix multiplication operator.
    """

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""
        super().__init__("@", left, right)

    def diff(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.diff()`."""
        # We shouldn't need this
        raise NotImplementedError(
            "diff not implemented for symbol of type 'MatrixMultiplication'"
        )

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        # We only need the case where left is an array and right
        # is a (slice of a) state vector, e.g. for discretised spatial
        # operators of the form D @ u (also catch cases of (-D) @ u)
        left, _right = self.orphans
        if isinstance(left, pybamm.Array) or (
            isinstance(left, pybamm.Negate) and isinstance(left.child, pybamm.Array)
        ):
            left = pybamm.Matrix(csr_matrix(left.evaluate()))
            return left @ right_jac
        else:
            raise NotImplementedError(
                f"jac of 'MatrixMultiplication' is only "
                "implemented for left of type 'pybamm.Array', "
                f"not {left.__class__}"
            )

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        return left @ right

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return left @ right

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Symbol._to_rust()`."""
        left = self.left._to_rust_matmul_left(graph, rust_symbols)
        right = self.right._to_rust_inner(graph, rust_symbols)
        return graph.matmul(left, right)

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        result = try_repeated_row_matmul(self._children[0], right)
        return result if result is not None else left @ right

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        import sympy

        left = sympy.Matrix(left)
        right = sympy.Matrix(right)
        return left * right


class Division(BinaryOperator):
    """
    A node in the expression tree representing a division operator.
    """

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""
        super().__init__("/", left, right)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        # apply quotient rule
        top, bottom = self.orphans
        return (top.diff(variable) * bottom - top * bottom.diff(variable)) / bottom**2

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        # apply quotient rule
        left, right = self.orphans
        if left.evaluates_to_constant_number():
            return -left / right**2 * right_jac
        else:
            return (right * left_jac - left * right_jac) / right**2

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        if is_sparse(left):
            return csr_matrix(left.multiply(1 / right))
        else:
            return left / right

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return left / right

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        # casadi oversimplifies division of sparse matrices
        return left * (1 / right)

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        return left / right

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Symbol._to_rust()`."""
        quotient = _sparse_column_numerator_to_rust(self, graph, rust_symbols)
        if quotient is None:
            return super()._to_rust(graph, rust_symbols)
        return quotient

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.div(left, right)


class Inner(BinaryOperator):
    """
    A node in the expression tree which represents the inner (or dot) product. This
    operator should be used to take the inner product of two mathematical vectors
    (as opposed to the computational vectors arrived at post-discretisation) of the
    form v = v_x e_x + v_y e_y + v_z e_z where v_x, v_y, v_z are scalars
    and e_x, e_y, e_z are x-y-z-directional unit vectors. For v and w mathematical
    vectors, inner product returns v_x * w_x + v_y * w_y + v_z * w_z. In addition,
    for some spatial discretisations mathematical vector quantities (such as
    i = grad(phi) ) are evaluated on a different part of the grid to mathematical
    scalars (e.g. for finite volume mathematical scalars are evaluated on the nodes but
    mathematical vectors are evaluated on cell edges). Therefore, inner also transfers
    the inner product of the vector onto the scalar part of the grid if required
    by a particular discretisation.
    """

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""
        super().__init__("inner product", left, right)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        # apply product rule
        left, right = self.orphans
        return left.diff(variable) * right + left * right.diff(variable)

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        # apply product rule
        left, right = self.orphans
        if left.evaluates_to_constant_number():
            return left * right_jac
        elif right.evaluates_to_constant_number():
            return right * left_jac
        else:
            return right * left_jac + left * right_jac

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return left * right

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        return left * right

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""

        if is_sparse(left):
            return left.multiply(right)
        elif is_sparse(right):
            # Hadamard product is commutative, so we can switch right and left
            return right.multiply(left)
        else:
            return left * right

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Symbol._to_rust()`."""
        product = _sparse_column_product_to_rust(self, graph, rust_symbols)
        if product is None:
            return super()._to_rust(graph, rust_symbols)
        return product

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.mul(left, right)

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return pybamm.inner(left, right)

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return False


def inner(left_child: ChildSymbol, right_child: ChildSymbol) -> pybamm.Symbol:
    """Return inner product of two symbols."""
    left, right = _preprocess_binary(left_child, right_child)
    # simplify multiply by scalar zero, being careful about shape
    if pybamm.is_scalar_zero(left):
        return pybamm.zeros_like(right)
    if pybamm.is_scalar_zero(right):
        return pybamm.zeros_like(left)

    # if one of the children is a zero matrix, we have to be careful about shapes
    if pybamm.is_matrix_zero(left) or pybamm.is_matrix_zero(right):
        return pybamm.zeros_like(pybamm.Inner(left, right))

    # anything multiplied by a scalar one returns itself
    if pybamm.is_scalar_one(left):
        return right
    if pybamm.is_scalar_one(right):
        return left

    return pybamm.simplify_if_constant(pybamm.Inner(left, right))


class Equality(BinaryOperator):
    """
    A node in the expression tree representing an equality comparison between two
    nodes. Returns 1 if the two nodes evaluate to the same thing and 0 otherwise.
    """

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""
        super().__init__("==", left, right)

    def diff(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.diff()`."""
        # Equality should always be multiplied by something else so hopefully don't
        # need to worry about shape
        return pybamm.Scalar(0)

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        # Equality should always be multiplied by something else so hopefully don't
        # need to worry about shape
        return pybamm.Scalar(0)

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        # Implicit zeros also contribute to the indicator.
        if is_sparse(left):
            left = left.toarray()
        if is_sparse(right):
            right = right.toarray()
        result = np.asarray(left == right, dtype=float)
        return result.item() if result.ndim == 0 else result

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.equality(left, right)

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return casadi.eq(left, right)

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """
        Overwrites `pybamm.BinaryOperator._binary_new_copy()` to return a new instance of
        `pybamm.Equality` rather than using `binary_evaluate` to return a value.
        """
        return pybamm.Equality(left, right)

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        import sympy

        return sympy.Eq(left, right)

    def _sympy_operand(self) -> SympyExpression:
        """Use the numeric indicator when equality is part of another expression."""
        import sympy

        equation = self.to_equation()
        if self.print_name is not None:
            return equation
        return sympy.Piecewise((1, equation), (0, True))


class _Heaviside(BinaryOperator):
    """
    A node in the expression tree representing a heaviside step function.
    This class is semi-private and should not be called directly, use `EqualHeaviside`
    or `NotEqualHeaviside` instead, or `<` or `<=`.

    The solver stops and restarts at a switch of the form `pybamm.t < x`,
    `pybamm.t <= x`, `x < pybamm.t` or `x <= pybamm.t`, where `x` is constant in time.
    For any other discontinuity, add an :class:`Event` with :class:`EventType`
    DISCONTINUITY to the model's events.
    """

    __slots__ = ()

    def __init__(
        self,
        name: str,
        left: ChildSymbol,
        right: ChildSymbol,
    ):
        """See :meth:`pybamm.BinaryOperator.__init__()`."""
        super().__init__(name, left, right)

    def diff(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.diff()`."""
        # Heaviside should always be multiplied by something else so hopefully don't
        # need to worry about shape
        return pybamm.Scalar(0)

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        # Heaviside should always be multiplied by something else so hopefully don't
        # need to worry about shape
        return pybamm.Scalar(0)

    def _evaluate_for_shape(self) -> ChildValue:
        """
        Returns an array of NaNs of the correct shape.
        See :meth:`pybamm.Symbol.evaluate_for_shape()`.
        """
        left = self._children[0].evaluate_for_shape()
        right = self._children[1].evaluate_for_shape()
        # _binary_evaluate will return an array of bools, so we multiply by NaN to get
        # an array of NaNs
        return self._binary_evaluate(left, right) * np.nan

    def _t_discon(
        self,
        expr: pybamm.Symbol,
        y0: npt.NDArray[np.float64] | None,
        inputs: dict[str, Any] | str | None,
        t_eval: npt.NDArray[np.float64],
    ) -> list[ChildValue]:
        """Returns the discontinuity time-points for the heaviside function."""
        value = expr.evaluate(0, y0, inputs=inputs)
        t_discon = [value]
        t_discon.append(self._t_discon_next(value))
        return t_discon

    def _t_discon_next(self, value: ChildValue) -> ChildValue:
        raise NotImplementedError(
            "_t_discon_next method should be implemented in subclasses of _Heaviside"
        )  # pragma: no cover


class EqualHeaviside(_Heaviside):
    """A heaviside function with equality (return 1 when left = right)"""

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        """See :meth:`pybamm.BinaryOperator.__init__()`."""
        super().__init__("<=", left, right)

    def __str__(self):
        """See :meth:`pybamm.Symbol.__str__()`."""
        return f"{self.left!s} <= {self.right!s}"

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        # don't raise RuntimeWarning for NaNs
        with np.errstate(invalid="ignore"):
            return left <= right

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return left <= right

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return casadi.le(left, right)

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        return left <= right

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.equal_heaviside(left, right)

    def _t_discon_next(self, value: ChildValue) -> ChildValue:
        if self.left == pybamm.t:
            # t <= x
            # Stop at t = x and right after t = x
            return np.nextafter(value, np.inf)
        else:
            # t >= x
            # Stop at t = x and right before t = x
            return np.nextafter(value, -np.inf)


class NotEqualHeaviside(_Heaviside):
    """A heaviside function without equality (return 0 when left = right)"""

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        super().__init__("<", left, right)

    def __str__(self):
        """See :meth:`pybamm.Symbol.__str__()`."""
        return f"{self.left!s} < {self.right!s}"

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        # don't raise RuntimeWarning for NaNs
        with np.errstate(invalid="ignore"):
            return left < right

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return left < right

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return casadi.lt(left, right)

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        return left < right

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.not_equal_heaviside(left, right)

    def _t_discon_next(self, value: ChildValue) -> ChildValue:
        if self.left == pybamm.t:
            # t < x
            # Stop at t = x and right before t = x
            return np.nextafter(value, -np.inf)
        else:
            # t > x
            # Stop at t = x and right after t = x
            return np.nextafter(value, np.inf)


def _truncated_quotient(left: pybamm.Symbol, right: pybamm.Symbol) -> pybamm.Symbol:
    """Return the quotient with its fractional part removed, truncating toward zero."""
    quotient = left / right
    return pybamm.sign(quotient) * pybamm.Floor(pybamm.AbsoluteValue(quotient))


class Modulo(BinaryOperator):
    """Calculates the remainder of a division whose quotient is truncated toward zero,
    as C's ``fmod`` does, so the remainder takes the sign of the dividend.
    """

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        super().__init__("%", left, right)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        # apply chain rule and power rule
        left, right = self.orphans
        # derivative if variable is in the base
        diff = left.diff(variable)
        # derivative if variable is in the right term (rare, check separately to avoid
        # unecessarily big tree)
        if any(variable == x for x in right.pre_order()):
            diff += -_truncated_quotient(left, right) * right.diff(variable)
        return diff

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        # apply chain rule and power rule
        left, right = self.orphans
        if right.evaluates_to_constant_number():
            return left_jac
        elif left.evaluates_to_constant_number():
            return -right_jac * _truncated_quotient(left, right)
        else:
            return left_jac - right_jac * _truncated_quotient(left, right)

    def __str__(self):
        """See :meth:`pybamm.Symbol.__str__()`."""
        return f"{self.left!s} mod {self.right!s}"

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        return np.fmod(left, right)

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return left % right

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Symbol._to_rust()`."""
        remainder = _sparse_column_numerator_to_rust(self, graph, rust_symbols)
        if remainder is None:
            return super()._to_rust(graph, rust_symbols)
        return remainder

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.modulo(left, right)

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return casadi.fmod(left, right)

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        import sympy

        quotient = left / right
        return left - right * sympy.sign(quotient) * sympy.floor(sympy.Abs(quotient))

    def _t_discon(
        self,
        expr: pybamm.Symbol,
        y0: npt.NDArray[np.float64] | None,
        inputs: dict[str, Any] | str | None,
        t_eval: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Returns the discontinuity time-points of ``t mod expr`` over ``t_eval``."""
        period = float(np.ravel(expr.evaluate(0, y0, inputs=inputs))[0])
        return np.concatenate(self._t_stops_restarts(period, t_eval))

    @staticmethod
    def _t_stops_restarts(
        period: float, t_eval: Sequence[float] | npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Times either side of each reset of ``t mod period`` over ``t_eval``.

        Parameters
        ----------
        period : float
            The positive period of the modulo.
        t_eval : array-like
            The times of the integration window.

        Returns
        -------
        stops, restarts : :class:`numpy.ndarray`
            The last float before and the first float after each reset in
            :meth:`Modulo._t_resets`, at which ``t mod period`` takes its old and its
            new value.
        """
        t_resets = Modulo._t_resets(period, t_eval)
        # CasADi's fmod takes the new value at a reset for t > 0 but the old one
        # for t < 0, and is continuous at t = 0
        positive = t_resets[t_resets > 0]
        negative = t_resets[t_resets < 0]
        stops = np.concatenate([np.nextafter(positive, -np.inf), negative])
        restarts = np.concatenate([positive, np.nextafter(negative, np.inf)])
        return stops, restarts

    @staticmethod
    def _t_resets(
        period: float, t_eval: Sequence[float] | npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Times at which ``t mod period`` resets over the range of ``t_eval``.

        Parameters
        ----------
        period : float
            The positive period of the modulo.
        t_eval : array-like
            The times of the integration window.

        Returns
        -------
        :class:`numpy.ndarray`
            The multiples of ``period`` in the range of ``t_eval``, and the nearest
            multiple beyond each end, so that none inside is lost to rounding. Each is
            rounded away from zero, to the float at which ``fmod`` has reset for
            ``t > 0`` and has not yet for ``t < 0``. Empty if ``period`` is infinite.
        """
        if not np.isfinite(period):
            # t mod inf is t, which never resets
            return np.array([])
        first = np.floor(t_eval[0] / period)
        last = np.ceil(t_eval[-1] / period)
        t_resets = period * np.arange(first, last + 1)
        # k * period can round to the float short of the multiple, where the exact
        # fmod has not reset, so move those one float on
        short = np.abs(np.fmod(t_resets, period)) > period / 2
        t_resets[short] = np.nextafter(
            t_resets[short], np.copysign(np.inf, t_resets[short])
        )
        return t_resets


class Minimum(BinaryOperator):
    """Returns the smaller of two objects."""

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        super().__init__("minimum", left, right)

    def __str__(self):
        """See :meth:`pybamm.Symbol.__str__()`."""
        return f"minimum({self.left!s}, {self.right!s})"

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        left, right = self.orphans
        return (left <= right) * left.diff(variable) + (left > right) * right.diff(
            variable
        )

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        left, right = self.orphans
        return (left <= right) * left_jac + (left > right) * right_jac

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        # don't raise RuntimeWarning for NaNs
        return np.minimum(left, right)

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.minimum(left, right)

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return casadi.fmin(left, right)

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return pybamm.minimum(left, right)

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        import sympy

        return sympy.Min(left, right)


class Maximum(BinaryOperator):
    """Returns the greater of two objects."""

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        super().__init__("maximum", left, right)

    def __str__(self):
        """See :meth:`pybamm.Symbol.__str__()`."""
        return f"maximum({self.left!s}, {self.right!s})"

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        left, right = self.orphans
        return (left >= right) * left.diff(variable) + (left < right) * right.diff(
            variable
        )

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        left, right = self.orphans
        return (left >= right) * left_jac + (left < right) * right_jac

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        # don't raise RuntimeWarning for NaNs
        return np.maximum(left, right)

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.maximum(left, right)

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return casadi.fmax(left, right)

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return pybamm.maximum(left, right)

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        import sympy

        return sympy.Max(left, right)


class Hypot(BinaryOperator):
    """Returns the hypotenuse: sqrt(left**2 + right**2)."""

    __slots__ = ()

    def __init__(
        self,
        left: ChildSymbol,
        right: ChildSymbol,
    ) -> None:
        super().__init__("hypot", left, right)

    def __str__(self):
        """See :meth:`pybamm.Symbol.__str__()`."""
        return f"hypot({self.left!s}, {self.right!s})"

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        left, right = self.orphans
        h = pybamm.hypot(left, right)
        return (left / h) * left.diff(variable) + (right / h) * right.diff(variable)

    def _binary_jac(
        self, left_jac: pybamm.Symbol, right_jac: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_jac()`."""
        left, right = self.orphans
        h = pybamm.hypot(left, right)
        return (left / h) * left_jac + (right / h) * right_jac

    def _binary_evaluate(self, left: ChildValue, right: ChildValue) -> ChildValue:
        """See :meth:`pybamm.BinaryOperator._binary_evaluate()`."""
        return np.hypot(left, right)

    def _rust_node(
        self,
        graph: pybamm.rust.ExprGraph,
        left: pybamm.rust.Expr,
        right: pybamm.rust.Expr,
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.BinaryOperator._rust_node()`."""
        return graph.hypot(left, right)

    def _casadi_evaluate(self, left: casadi.MX, right: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.BinaryOperator._casadi_evaluate()`."""
        return casadi.hypot(left, right)

    def _binary_new_copy(
        self, left: pybamm.Symbol, right: pybamm.Symbol
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.BinaryOperator._binary_new_copy()`."""
        return pybamm.hypot(left, right)

    def _sympy_operator(
        self, left: SympyExpression, right: SympyExpression
    ) -> SympyExpression:
        """Override :meth:`pybamm.BinaryOperator._sympy_operator`"""
        import sympy

        return sympy.sqrt(left**2 + right**2)


def hypot(left: ChildSymbol, right: ChildSymbol) -> pybamm.Symbol:
    """
    Returns the hypotenuse: sqrt(left**2 + right**2).

    This is equivalent to np.hypot but works with PyBaMM symbols.
    """
    left, right = _preprocess_binary(left, right)
    return pybamm.simplify_if_constant(Hypot(left, right))


def _simplify_elementwise_binary_broadcasts(
    left_child: ChildSymbol,
    right_child: ChildSymbol,
) -> tuple[pybamm.Symbol, pybamm.Symbol]:
    left, right = _preprocess_binary(left_child, right_child)

    def unpack_broadcast_recursive(symbol: pybamm.Symbol) -> pybamm.Symbol:
        if isinstance(symbol, pybamm.Broadcast):
            if symbol.child._domains["primary"] == []:
                return symbol.orphans[0]
            elif (
                isinstance(symbol.child, pybamm.Broadcast)
                and symbol.child.broadcasts_to_nodes
            ):
                out = unpack_broadcast_recursive(symbol.orphans[0])
                if out._domains["primary"] == []:
                    return out
        return symbol

    # a broadcast to the other side's shape is redundant; interned domains are equal
    # only if identical
    if left._domains is right._domains:
        if isinstance(left, pybamm.Broadcast) and left.broadcasts_to_nodes:
            left = unpack_broadcast_recursive(left)
        elif isinstance(right, pybamm.Broadcast) and right.broadcasts_to_nodes:
            right = unpack_broadcast_recursive(right)

    return left, right


def _simplified_binary_broadcast_concatenation(
    left: pybamm.Symbol,
    right: pybamm.Symbol,
    operator: Callable[[pybamm.Symbol, pybamm.Symbol], pybamm.Symbol],
) -> pybamm.Symbol | None:
    """
    Check if there are concatenations or broadcasts that we can commute the operator
    with
    """
    # Broadcast commutes with elementwise operators
    if isinstance(left, pybamm.Broadcast) and right._domains["primary"] == []:
        return left.create_copy([operator(left.orphans[0], right)])
    elif isinstance(right, pybamm.Broadcast) and left._domains["primary"] == []:
        return right.create_copy([operator(left, right.orphans[0])])

    # Concatenation commutes with elementwise operators
    # If one of the sides is constant then commute concatenation with the operator
    # Don't do this for ConcatenationVariable objects as these will
    # be simplified differently later on
    if isinstance(left, pybamm.Concatenation) and not isinstance(
        left, pybamm.ConcatenationVariable
    ):
        if right.evaluates_to_constant_number():
            return left.create_copy([operator(child, right) for child in left.orphans])
        elif isinstance(right, pybamm.Concatenation) and not isinstance(
            right, pybamm.ConcatenationVariable
        ):
            if len(left.orphans) == len(right.orphans):
                return left.create_copy(
                    [
                        operator(left_child, right_child)
                        for left_child, right_child in zip(
                            left.orphans, right.orphans, strict=True
                        )
                    ]
                )
            else:
                raise AssertionError(
                    "Concatenations must have the same number of children"
                )
    if (
        isinstance(right, pybamm.Concatenation)
        and not isinstance(right, pybamm.ConcatenationVariable)
        and left.evaluates_to_constant_number()
    ):
        return right.create_copy([operator(left, child) for child in right.orphans])
    return None


def _power_distributes(
    product: Multiplication | Division, exponent: pybamm.Symbol
) -> bool:
    """
    Whether ``(a * b) ** c`` (or ``(a / b) ** c``) equals ``a ** c * b ** c`` (or
    ``a ** c / b ** c``) for every value of the non-constant factor.

    Parameters
    ----------
    product : :class:`pybamm.Multiplication` or :class:`pybamm.Division`
        The base of the power, with at least one constant factor.
    exponent : :class:`pybamm.Symbol`
        The exponent of the power.

    Returns
    -------
    bool
        True if the exponent is constant and is an integer or every constant
        factor is strictly positive.
    """
    # A negative factor to a fractional power is NaN, although the product may not be
    if not exponent.is_constant():
        return False
    value = exponent.evaluate_ignoring_errors(t=None)
    if value is not None:
        value = value.toarray() if is_sparse(value) else np.asarray(value)
        if np.all(np.isfinite(value)) and np.all(value == np.round(value)):
            return True
    for factor in product.children:
        if not factor.is_constant():
            continue
        value = factor.evaluate_ignoring_errors(t=None)
        # a sparse factor has implicit zeros, which are not strictly positive
        if value is None or is_sparse(value):
            return False
        if not np.all(np.asarray(value) > 0):
            return False
    return True


def simplified_power(
    left: ChildSymbol,
    right: ChildSymbol,
) -> pybamm.Symbol:
    left, right = _simplify_elementwise_binary_broadcasts(left, right)

    # Check for Concatenations and Broadcasts
    out = _simplified_binary_broadcast_concatenation(left, right, simplified_power)
    if out is not None:
        return out

    # anything to the power of zero is one
    if pybamm.is_scalar_zero(right):
        return pybamm.ones_like(left)

    # zero to the power of anything is zero
    if pybamm.is_scalar_zero(left):
        return pybamm.Scalar(0)

    # anything to the power of one is itself
    if pybamm.is_scalar_one(right):
        return left

    if not is_tracing():
        if isinstance(left, Multiplication):
            # Simplify (a * b) ** c to (a ** c) * (b ** c)
            # if (a ** c) is constant or (b ** c) is constant
            if (
                left.left.is_constant() or left.right.is_constant()
            ) and _power_distributes(left, right):
                l_left, l_right = left.orphans
                new_left = l_left**right
                new_right = l_right**right
                if new_left.is_constant() or new_right.is_constant():
                    return new_left * new_right
        elif (
            isinstance(left, Division)
            and (left.left.is_constant() or left.right.is_constant())
            and _power_distributes(left, right)
        ):
            # Simplify (a / b) ** c to (a ** c) / (b ** c)
            # if (a ** c) is constant or (b ** c) is constant
            l_left, l_right = left.orphans
            new_left = l_left**right
            new_right = l_right**right
            if new_left.is_constant() or new_right.is_constant():
                return new_left / new_right

    return pybamm.simplify_if_constant(pybamm.Power(left, right))


def add(left: ChildSymbol, right: ChildSymbol) -> pybamm.Symbol:
    """
    Note
    ----
    We check for scalars first, then matrices. This is because
    (Zero Matrix) + (Zero Scalar)
    should return (Zero Matrix), not (Zero Scalar).
    """
    left, right = _simplify_elementwise_binary_broadcasts(left, right)

    # Move constant to always be on the left
    if right.is_constant() and not left.is_constant():
        left, right = right, left

    # Check for Concatenations and Broadcasts
    out = _simplified_binary_broadcast_concatenation(left, right, add)
    if out is not None:
        return out

    # anything added by a scalar zero returns the other child
    if pybamm.is_scalar_zero(left):
        return right
    # Check matrices after checking scalars
    if pybamm.is_matrix_zero(left):
        if right.evaluates_to_number():
            return right * pybamm.ones_like(left)
        # If left object is zero and has size smaller than or equal to right object in
        # all dimensions, we can safely return the right object. For example, adding a
        # zero vector a matrix, we can just return the matrix.
        # When checking evaluation on edges, check dimensions of left object only
        elif all(
            left_dim_size <= right_dim_size
            for left_dim_size, right_dim_size in zip(
                left.shape_for_testing, right.shape_for_testing, strict=True
            )
        ) and all(
            left.evaluates_on_edges(dim) == right.evaluates_on_edges(dim)
            for dim in left._domains
        ):
            return right

    # Return constant if both sides are constant
    if left.is_constant() and right.is_constant():
        return pybamm.simplify_if_constant(Addition(left, right))

    # Simplify A @ c + B @ c to (A + B) @ c if (A + B) is constant
    # This is a common construction that appears from discretisation of spatial
    # operators
    elif (
        isinstance(left, MatrixMultiplication)
        and isinstance(right, MatrixMultiplication)
        and left.right == right.right
    ):
        l_left, l_right = left.orphans
        r_left = right.orphans[0]
        new_left = l_left + r_left
        if new_left.is_constant():
            new_sum = new_left @ l_right
            new_sum = new_sum.with_domains(Addition(left, right))
            return new_sum

    # Turn a + (-b) into a - b
    if isinstance(right, pybamm.Negate):
        return left - right.orphans[0]
    # Turn (-a) + b into b - a
    # check for is_constant() to avoid infinite recursion
    if isinstance(left, pybamm.Negate) and not left.is_constant():
        return right - left.orphans[0]

    if (
        left.is_constant()
        and not is_tracing()
        and isinstance(right, Addition | Subtraction)
        and right.left.is_constant()
    ):
        # Simplify a + (b +- c) to (a + b) +- c if (a + b) is constant
        r_left, r_right = right.orphans
        return right.create_copy([left + r_left, r_right])
    if isinstance(left, Subtraction) and right == left.right:
        # Simplify (a - b) + b to a
        # Make sure shape is preserved
        return left.left * pybamm.ones_like(left.right)
    if isinstance(right, Subtraction) and left == right.right:
        # Simplify a + (b - a) to b
        # Make sure shape is preserved
        return right.left * pybamm.ones_like(right.right)

    return pybamm.simplify_if_constant(Addition(left, right))


def subtract(
    left: ChildSymbol,
    right: ChildSymbol,
) -> pybamm.Symbol:
    """
    Note
    ----
    We check for scalars first, then matrices. This is because
    (Zero Matrix) - (Zero Scalar)
    should return (Zero Matrix), not -(Zero Scalar).
    """
    left, right = _simplify_elementwise_binary_broadcasts(left, right)

    # Move constant to always be on the left
    # For a subtraction, this means (var - constant) becomes (-constant + var)
    if right.is_constant() and not left.is_constant() and not is_tracing():
        return -right + left

    # Check for Concatenations and Broadcasts
    out = _simplified_binary_broadcast_concatenation(left, right, subtract)
    if out is not None:
        return out

    # anything added by a scalar zero returns the other child
    if pybamm.is_scalar_zero(left):
        return -right
    if pybamm.is_scalar_zero(right):
        return left
    # Check matrices after checking scalars
    if pybamm.is_matrix_zero(left):
        if right.evaluates_to_number():
            return -right * pybamm.ones_like(left)
        # See comments in add
        elif all(
            left_dim_size <= right_dim_size
            for left_dim_size, right_dim_size in zip(
                left.shape_for_testing, right.shape_for_testing, strict=True
            )
        ) and all(
            left.evaluates_on_edges(dim) == right.evaluates_on_edges(dim)
            for dim in left._domains
        ):
            return -right

    # Return constant if both sides are constant
    if left.is_constant() and right.is_constant():
        return pybamm.simplify_if_constant(Subtraction(left, right))

    # a symbol minus itself is 0s of the same shape
    if left == right:
        return pybamm.zeros_like(left)

    # Turn a - (-b) into a + b
    if isinstance(right, pybamm.Negate):
        return left + right.orphans[0]

    if left.is_constant() and not is_tracing():
        if isinstance(right, Addition | Subtraction) and right.left.is_constant():
            # Simplify a - (b +- c) to (a - b) -+ c if (a - b) is constant
            r_left, r_right = right.orphans
            return right.create_copy([left - r_left, -r_right])
    elif isinstance(left, Addition):
        if right == left.right:
            # Simplify (b + a) - a to b
            return left.left
        if right == left.left:
            # Simplify (a + b) - a to b
            return left.right
    elif isinstance(left, Subtraction):
        if right == left.left:
            # Simplify (b - a) - b to -a
            return -left.right
    elif isinstance(right, Addition):
        if left == right.left:
            # Simplify a - (a + b) to -b
            return -right.right
        if left == right.right:
            # Simplify a - (b + a) to -b
            return -right.left
    elif isinstance(right, Subtraction) and left == right.left:
        # Simplify a - (a - b) to b
        return right.right

    return pybamm.simplify_if_constant(Subtraction(left, right))


def multiply(
    left: ChildSymbol,
    right: ChildSymbol,
) -> pybamm.Symbol:
    left, right = _simplify_elementwise_binary_broadcasts(left, right)

    # Move constant to always be on the left
    if right.is_constant() and not left.is_constant():
        left, right = right, left

    # Check for Concatenations and Broadcasts
    out = _simplified_binary_broadcast_concatenation(left, right, multiply)
    if out is not None:
        return out

    # simplify multiply by scalar zero, being careful about shape
    if pybamm.is_scalar_zero(left):
        return pybamm.zeros_like(right)

    # if one of the children is a zero matrix, we have to be careful about shapes
    if pybamm.is_matrix_zero(left):
        return pybamm.zeros_like(Multiplication(left, right))

    # anything multiplied by a scalar one returns itself
    if pybamm.is_scalar_one(left) and not isinstance(right, _Heaviside):
        return right

    # anything multiplied by a scalar negative one returns negative itself
    if pybamm.is_scalar_minus_one(left) and not isinstance(right, _Heaviside):
        return -right

    # Return constant if both sides are constant
    if left.is_constant() and right.is_constant():
        return pybamm.simplify_if_constant(Multiplication(left, right))

    # anything multiplied by a matrix one returns itself if
    # - the shapes are the same
    # - both left and right evaluate on edges, or both evaluate on nodes, in all
    # dimensions
    # (and possibly more generally, but not implemented here)
    try:
        if (
            left.is_constant()  # only a constant can be a matrix of ones
            and left.shape_for_testing == right.shape_for_testing
            and all(
                left.evaluates_on_edges(dim) == right.evaluates_on_edges(dim)
                for dim in left._domains
            )
        ):
            if pybamm.is_matrix_one(left):
                return right
            # also check for negative one
            if pybamm.is_matrix_minus_one(left):
                return -right

    except NotImplementedError:
        pass

    if left.is_constant():
        # Simplify a * (B @ c) to (a * B) @ c if (a * B) is constant
        if (
            isinstance(right, MatrixMultiplication)
            and right.left.is_constant()
            and not (left.ndim_for_testing == 2 and left.shape_for_testing[1] > 1)
        ):
            r_left, r_right = right.orphans
            new_left = left * r_left
            # be careful about domains to avoid weird errors
            new_left = new_left.without_domains()
            new_mul = new_left @ r_right
            # Keep the domain of the old right
            new_mul = new_mul.with_domains(right)
            return new_mul

        elif not is_tracing():
            if isinstance(right, Multiplication):
                # Simplify a * (b * c) to (a * b) * c if (a * b) is constant
                if right.left.is_constant():
                    r_left, r_right = right.orphans
                    return (left * r_left) * r_right
            elif isinstance(right, Division):
                # Simplify a * (b / c) to (a * b) / c if (a * c) is constant
                if right.left.is_constant():
                    r_left, r_right = right.orphans
                    return (left * r_left) / r_right

            # Simplify a * (b + c) to (a * b) + (a * c) if (a * b) is constant
            # This is a common construction that appears from discretisation of
            # spatial operators
            # Also do this for cases like a * (b @ c + d) where (a * b) is
            # constant
            elif isinstance(right, Addition | Subtraction):
                mul_classes = (Multiplication, MatrixMultiplication)
                if (
                    right.left.is_constant()
                    or (
                        isinstance(right.left, mul_classes)
                        and right.left.left.is_constant()
                    )
                    or (
                        isinstance(right.right, mul_classes)
                        and right.right.left.is_constant()
                    )
                ):
                    r_left, r_right = right.orphans
                    if (
                        r_left._domains["primary"] == right._domains["primary"]
                        or r_left._domains["primary"] == []
                    ) and (
                        r_right._domains["primary"] == right._domains["primary"]
                        or r_right._domains["primary"] == []
                    ):
                        if isinstance(right, Addition):
                            return (left * r_left) + (left * r_right)
                        elif isinstance(right, Subtraction):
                            return (left * r_left) - (left * r_right)

    # Cancelling out common terms
    # Simplify (a / b) * b to a
    if isinstance(left, Division) and left.right == right:
        return left.left
    # Simplify a * (b / a) to b
    if isinstance(right, Division) and left == right.right:
        return right.left

    # Negation simplifications
    if isinstance(left, pybamm.Negate) and isinstance(right, pybamm.Negate):
        # Double negation cancels out
        return left.orphans[0] * right.orphans[0]
    elif isinstance(right, pybamm.Negate) and left.is_constant():
        # Simplify a * (-b) to (-a) * b if (-a) is constant
        return (-left) * right.orphans[0]

    return Multiplication(left, right)


def divide(
    left: ChildSymbol,
    right: ChildSymbol,
) -> pybamm.Symbol:
    left, right = _simplify_elementwise_binary_broadcasts(left, right)

    # anything divided by zero raises error
    if pybamm.is_scalar_zero(right):
        raise ZeroDivisionError

    # Move constant to always be on the left
    # For a division, this means (var / constant) becomes (1/constant * var)
    if right.is_constant() and not left.is_constant() and not is_tracing():
        return (1 / right) * left

    # Check for Concatenations and Broadcasts
    out = _simplified_binary_broadcast_concatenation(left, right, divide)
    if out is not None:
        return out

    # zero divided by anything returns zero (being careful about shape)
    if pybamm.is_scalar_zero(left):
        return pybamm.zeros_like(right)

    # matrix zero divided by anything returns matrix zero (i.e. itself)
    if pybamm.is_matrix_zero(left):
        return pybamm.zeros_like(Division(left, right))

    # a symbol divided by itself is 1s of the same shape
    if left == right:
        return pybamm.ones_like(left)

    # Return constant if both sides are constant
    if left.is_constant() and right.is_constant():
        return pybamm.simplify_if_constant(Division(left, right))

    if (
        left.is_constant()
        and isinstance(right, Multiplication | Division)
        and right.left.is_constant()
    ):
        r_left, r_right = right.orphans
        # Simplify a / (b */ c) to (a / b) /* c if (a / b) is constant
        if isinstance(right, Multiplication):
            return (left / r_left) / r_right
        elif isinstance(right, Division):
            return (left / r_left) * r_right

    # Cancelling out common terms
    if isinstance(left, Multiplication):
        if left.left == right:
            # Make sure shape is preserved
            return left.right * pybamm.ones_like(left.left)
        elif left.right == right:
            return left.left
        elif isinstance(right, Multiplication):
            if left.left == right.left:
                _, l_right = left.orphans
                _, r_right = right.orphans
                return l_right / r_right
            if left.right == right.right:
                l_left, _ = left.orphans
                r_left, _ = right.orphans
                return l_left / r_left

    # Negation simplifications
    if isinstance(right, pybamm.Negate):
        if isinstance(left, pybamm.Negate):
            # Double negation cancels out
            return left.orphans[0] / right.orphans[0]
        elif left.is_constant():
            # Simplify a / (-b) to (-a) / b if (-a) is constant
            return (-left) / right.orphans[0]

    return pybamm.simplify_if_constant(Division(left, right))


def matmul(
    left_child: ChildSymbol,
    right_child: ChildSymbol,
) -> pybamm.Symbol:
    left, right = _preprocess_binary(left_child, right_child)
    if pybamm.is_matrix_zero(left) or pybamm.is_matrix_zero(right):
        return pybamm.zeros_like(MatrixMultiplication(left, right))

    # Simplify A @ (b * c) to (A * b) @ c if (A * b) is constant
    if (
        isinstance(right, Multiplication)
        and left.is_constant()
        and right.left.evaluates_to_constant_number()
    ):
        r_left, r_right = right.orphans
        return (left * r_left) @ r_right

    # Simplify A @ (B @ c) to (A @ B) @ c if (A @ B) is constant
    # This is a common construction that appears from discretisation of spatial
    # operators
    if (
        isinstance(right, MatrixMultiplication)
        and right.left.is_constant()
        and left.is_constant()
    ):
        r_left, r_right = right.orphans
        new_left = left @ r_left
        # be careful about domains to avoid weird errors
        new_left = new_left.without_domains()
        new_mul = new_left @ r_right
        # Keep the domain of the old right
        new_mul = new_mul.with_domains(right)
        return new_mul

    # Simplify A @ (b +- c) to (A @ b) +- (A @ c), or A @ (B @ b +- C @ c) to
    # (A @ B @ b) +- (A @ C @ c), when the distributed products are constant
    if (
        left.is_constant()
        and isinstance(right, Addition | Subtraction)
        and (
            right.left.is_constant()
            or right.right.is_constant()
            or (
                isinstance(right.left, MatrixMultiplication)
                and right.left.left.is_constant()
                and isinstance(right.right, MatrixMultiplication)
                and right.right.left.is_constant()
            )
        )
        # A scalar b or c would lead to matmul shape errors
        and not (right.left.size_for_testing == 1 or right.right.size_for_testing == 1)
    ):
        r_left, r_right = right.orphans
        r_left = r_left.with_domains(right)
        r_right = r_right.with_domains(right)
        if isinstance(right, Addition):
            return (left @ r_left) + (left @ r_right)
        elif isinstance(right, Subtraction):
            return (left @ r_left) - (left @ r_right)

    return pybamm.simplify_if_constant(MatrixMultiplication(left, right))


def kronecker_product(left: ChildSymbol, right: ChildSymbol) -> pybamm.Symbol:
    return pybamm.simplify_if_constant(KroneckerProduct(left, right))


def minimum(
    left: ChildSymbol,
    right: ChildSymbol,
) -> pybamm.Symbol:
    """
    Returns the smaller of two objects, possibly with a smoothing approximation.
    Not to be confused with :meth:`pybamm.min`, which returns min function of child.
    """
    # Check for Concatenations and Broadcasts
    left, right = _simplify_elementwise_binary_broadcasts(left, right)
    concat_out = _simplified_binary_broadcast_concatenation(left, right, minimum)
    if concat_out is not None:
        return concat_out

    mode = pybamm.settings.min_max_mode
    k = pybamm.settings.min_max_smoothing
    # Return exact approximation if that is the setting or the outcome is a constant
    # (i.e. no need for smoothing)
    if mode == "exact" or (left.is_constant() and right.is_constant()):
        out = Minimum(left, right)
    elif mode == "smooth":
        out = pybamm.smooth_min(left, right, k)
    else:
        out = pybamm.softminus(left, right, k)
    return pybamm.simplify_if_constant(out)


def maximum(
    left: ChildSymbol,
    right: ChildSymbol,
) -> pybamm.Symbol:
    """
    Returns the larger of two objects, possibly with a smoothing approximation.
    Not to be confused with :meth:`pybamm.max`, which returns max function of child.
    """
    # Check for Concatenations and Broadcasts
    left, right = _simplify_elementwise_binary_broadcasts(left, right)
    concat_out = _simplified_binary_broadcast_concatenation(left, right, maximum)
    if concat_out is not None:
        return concat_out

    mode = pybamm.settings.min_max_mode
    k = pybamm.settings.min_max_smoothing
    # Return exact approximation if that is the setting or the outcome is a constant
    # (i.e. no need for smoothing)
    if mode == "exact" or (left.is_constant() and right.is_constant()):
        out = Maximum(left, right)
    elif mode == "smooth":
        out = pybamm.smooth_max(left, right, k)
    else:
        out = pybamm.softplus(left, right, k)
    return pybamm.simplify_if_constant(out)


def _heaviside(left: ChildSymbol, right: ChildSymbol, equal: bool) -> pybamm.Symbol:
    """return a :class:`EqualHeaviside` object, or a smooth approximation."""
    # Check for Concatenations and Broadcasts
    left, right = _simplify_elementwise_binary_broadcasts(left, right)
    concat_out = _simplified_binary_broadcast_concatenation(
        left, right, functools.partial(_heaviside, equal=equal)
    )
    if concat_out is not None:
        return concat_out

    if (
        left.is_constant()
        and isinstance(right, BinaryOperator)
        and right.left.is_constant()
    ) and isinstance(right, Addition):
        # simplify heaviside(a, b + var) to heaviside(a - b, var)
        return _heaviside(left - right.left, right.right, equal=equal)
        # elif isinstance(right, Multiplication):
        #     # simplify heaviside(a, b * var) to heaviside(a/b, var)
        #     if right.left.evaluate() > 0:
        #         return _heaviside(left / right.left, right.right, equal=equal)
        #     else:
        #         # maintain the sign of each side
        #         return _heaviside(left / -right.left, -right.right, equal=equal)

    k = pybamm.settings.heaviside_smoothing
    # Return exact approximation if that is the setting or the outcome is a constant
    # (i.e. no need for smoothing)
    out: pybamm.Symbol
    if k == "exact" or (left.is_constant() and right.is_constant()):
        if equal is True:
            out = pybamm.EqualHeaviside(left, right)
        else:
            out = pybamm.NotEqualHeaviside(left, right)
    else:
        out = pybamm.sigmoid(left, right, k)
    return pybamm.simplify_if_constant(out)


def softminus(
    left: pybamm.Symbol,
    right: pybamm.Symbol,
    k: float,
) -> pybamm.Symbol:
    """
    Softminus approximation to the minimum function. k is the smoothing parameter,
    set by `pybamm.settings.min_max_smoothing`. The recommended value is k=10.
    """
    return pybamm.log(pybamm.exp(-k * left) + pybamm.exp(-k * right)) / -k


def softplus(
    left: pybamm.Symbol,
    right: pybamm.Symbol,
    k: float,
) -> pybamm.Symbol:
    """
    Softplus approximation to the maximum function. k is the smoothing parameter,
    set by `pybamm.settings.min_max_smoothing`. The recommended value is k=10.
    """
    return pybamm.log(pybamm.exp(k * left) + pybamm.exp(k * right)) / k


def smooth_min(left: pybamm.Symbol, right: pybamm.Symbol, k: float) -> pybamm.Symbol:
    """
    Smooth_min approximation to the minimum function. k is the smoothing parameter,
    set by `pybamm.settings.min_max_smoothing`. The recommended value is k=100.
    """
    sigma = (1.0 / k) ** 2
    return ((left + right) - (pybamm.sqrt((left - right) ** 2 + sigma))) / 2


def smooth_max(left: pybamm.Symbol, right: pybamm.Symbol, k: float) -> pybamm.Symbol:
    """
    Smooth_max approximation to the maximum function. k is the smoothing parameter,
    set by `pybamm.settings.min_max_smoothing`. The recommended value is k=100.
    """
    sigma = (1.0 / k) ** 2
    return (pybamm.sqrt((left - right) ** 2 + sigma) + (left + right)) / 2


def sigmoid(
    left: Numeric | pybamm.Symbol,
    right: Numeric | pybamm.Symbol,
    k: float,
) -> pybamm.Symbol:
    """
    Sigmoidal approximation to the heaviside function. k is the smoothing parameter,
    set by `pybamm.settings.heaviside_smoothing`. The recommended value is k=10.
    Note that the concept of deciding which side to pick when left=right does not apply
    for this smooth approximation. When left=right, the value is (left+right)/2.
    """
    # Callers pass a symbol on at least one side, so the difference is a symbol
    difference = cast("pybamm.Symbol", right - left)
    return (1 + pybamm.tanh(k * difference)) / 2


def source(
    left: Numeric | pybamm.Symbol,
    right: pybamm.Symbol,
    boundary: bool = False,
) -> pybamm.Symbol:
    """
    A convenience function for creating (part of) an expression tree representing
    a source term. This is necessary for spatial methods where the mass matrix
    is not the identity (e.g. finite element formulation with piecwise linear
    basis functions). The left child is the symbol representing the source term
    and the right child is the symbol of the equation variable (currently, the
    finite element formulation in PyBaMM assumes all functions are constructed
    using the same basis, and the matrix here is constructed accoutning for the
    boundary conditions of the right child). The method returns the matrix-vector
    product of the mass matrix (adjusted to account for any Dirichlet boundary
    conditions imposed the the right symbol) and the discretised left symbol.

    Parameters
    ----------

    left : :class:`Symbol`, numeric
        The left child node, which represents the expression for the source term.
    right : :class:`Symbol`
        The right child node. This is the symbol whose boundary conditions are
        accounted for in the construction of the mass matrix.
    boundary : bool, optional
        If True, then the mass matrix should is assembled over the boundary,
        corresponding to a source term which only acts on the boundary of the
        domain. If False (default), the matrix is assembled over the entire domain,
        corresponding to a source term in the bulk.
    """
    # Broadcast if left is number
    right_domain = right._domains["primary"]
    if isinstance(left, numbers.Number):
        left = pybamm.PrimaryBroadcast(left, right_domain)

    # force type cast for mypy
    left = cast(pybamm.Symbol, left)

    allowed_domains = [["cell"], ["current collector"]]
    if (
        left._domains["primary"] not in allowed_domains
        or right_domain not in allowed_domains
    ):
        raise pybamm.DomainError(
            "'source' only implemented in the 'cell' or 'current collector' domains, "
            f"but symbols have domains {left._domains['primary']} and {right_domain}"
        )
    if boundary:
        return pybamm.BoundaryMass(right) @ left
    else:
        return pybamm.Mass(right) @ left


def tensor_product(
    left: pybamm.Symbol,
    right: pybamm.Symbol,
) -> TensorProduct:
    """
    Create an outer (tensor) product of two symbols.

    The outer product of two tensors creates a new tensor with rank equal to
    the sum of the input ranks.

    Parameters
    ----------
    left : pybamm.Symbol
        The left operand (scalar, vector, or tensor).
    right : pybamm.Symbol
        The right operand (scalar, vector, or tensor).

    Returns
    -------
    TensorProduct
        A TensorProduct node representing the outer product.
    """
    return TensorProduct(simplify_if_constant(left), simplify_if_constant(right))
