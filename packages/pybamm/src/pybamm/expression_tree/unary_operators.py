#
# Unary operator classes and methods
#
from __future__ import annotations

import warnings

import casadi
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, issparse

import pybamm
from pybamm.expression_tree.symbol import _EMPTY_DOMAINS
from pybamm.type_definitions import DomainsType
from pybamm.util import import_optional_dependency


class UnaryOperator(pybamm.Symbol):
    """
    A node in the expression tree representing a unary operator
    (e.g. '-', grad, div)

    Derived classes will specify the particular operator

    Parameters
    ----------
    name : str
        name of the node
    child : :class:`Symbol`
        child node
    domains : dict
        A dictionary equivalent to {'primary': domain, auxiliary_domains}.
    """

    __slots__ = ()

    def __init__(
        self,
        name: str,
        child: pybamm.Symbol,
        domains: DomainsType = None,
    ):
        if isinstance(child, float | int | np.number):
            child = pybamm.Scalar(child)
        domains = domains or child._domains

        super().__init__(name, children=[child], domains=domains)

    @property
    def child(self) -> pybamm.Symbol:
        return self._children[0]

    def to_json(self):
        """See :meth:`pybamm.Symbol.to_json()`; extra symbol fields go in children."""
        json_dict = super().to_json()
        leaves = self.leaves
        if len(leaves) > 1:
            json_dict["children"] = leaves
        return json_dict

    @classmethod
    def _from_json(cls, snippet: dict):
        """Use to instantiate when deserialising"""

        instance = cls.__new__(cls)
        super(UnaryOperator, instance).__init__(
            snippet["name"],
            snippet["children"],
            domains=snippet["domains"],
        )

        return instance

    def __str__(self):
        """See :meth:`pybamm.Symbol.__str__()`."""
        return f"{self.name}({self.child!s})"

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ):
        """See :meth:`pybamm.Symbol.create_copy()`."""
        if new_children and len(new_children) > 1:
            raise ValueError(
                f"Unary operator of type {type(self)} must have exactly one child."
            )
        child = self._children_for_copying(new_children)[0]

        new_symbol = self._unary_new_copy(child, perform_simplifications)
        # new children determine the domains; a plain copy keeps this node's
        return new_symbol if new_children else new_symbol.with_domains(self)

    def _unary_new_copy(self, child, perform_simplifications=True):
        """Make a new copy of the unary operator, with child `child`"""
        return self.__class__(child)

    def _unary_jac(self, child_jac):
        """Calculate the jacobian of a unary operator."""
        raise NotImplementedError

    def _unary_evaluate(self, child):
        """Perform unary operation on a child."""
        raise NotImplementedError(
            f"{self.__class__} does not implement _unary_evaluate."
        )

    def _casadi_evaluate(self, child):
        """CasADi analog of :meth:`_unary_evaluate`. Override in subclasses where the
        CasADi function differs from the numpy one."""
        return self._unary_evaluate(child)

    def _to_casadi(self, t, y, y_dot, inputs, casadi_symbols):
        """See :meth:`pybamm.Symbol._to_casadi()`."""
        converted_child = self._children_to_casadi(t, y, y_dot, inputs, casadi_symbols)[
            0
        ]
        return self._casadi_evaluate(converted_child)

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: dict
    ) -> pybamm.rust.Expr:
        (child,) = self._children_to_rust(graph, rust_symbols)
        return self._rust_node(graph, child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, child: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """Allocate this operator's node in ``graph`` over its converted child."""
        raise NotImplementedError(
            f"Cannot convert unary operator of type '{type(self).__name__}' "
            f"to the Rust backend. {self._RUST_FALLBACK_HINT}"
        )

    def evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict | str | None = None,
    ):
        """See :meth:`pybamm.Symbol.evaluate()`."""
        child = self.child.evaluate(t, y, y_dot, inputs)
        return self._unary_evaluate(child)

    def _evaluate_for_shape(self):
        """
        Default behaviour: unary operator has same shape as child
        See :meth:`pybamm.Symbol.evaluate_for_shape()`
        """
        return self._children[0].evaluate_for_shape()

    def _evaluates_on_edges(self, dimension: str) -> bool | str:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return self.child.evaluates_on_edges(dimension)

    def is_constant(self):
        """See :meth:`pybamm.Symbol.is_constant()`."""
        return self.child.is_constant()

    def _sympy_operator(self, child):
        """Apply appropriate SymPy operators."""
        return self._unary_evaluate(child)

    def to_equation(self):
        """Convert the node and its subtree into a SymPy equation."""
        import sympy

        if self.print_name is not None:
            return sympy.Symbol(self.print_name)
        else:
            eq1 = self.child.to_equation()
            return self._sympy_operator(eq1)


class Negate(UnaryOperator):
    """
    A node in the expression tree representing a `-` negation operator.
    """

    __slots__ = ()

    def __init__(self, child):
        """See :meth:`pybamm.UnaryOperator.__init__()`."""
        super().__init__("-", child)

    def __str__(self):
        """See :meth:`pybamm.Symbol.__str__()`."""
        return f"{self.name}{self.child!s}"

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        return -self.child.diff(variable)

    def _unary_jac(self, child_jac):
        """See :meth:`pybamm.UnaryOperator._unary_jac()`."""
        return -child_jac

    def _unary_evaluate(self, child):
        """See :meth:`UnaryOperator._unary_evaluate()`."""
        return -child

    def _rust_node(self, graph, child):
        """See :meth:`pybamm.UnaryOperator._rust_node()`."""
        return graph.neg(child)

    def _unary_new_copy(self, child, perform_simplifications: bool = True):
        """
        Creates a new copy of the operator with the child `child`.

        Uses the overridden :meth:`__neg__` to cover scenarios where the child
        is some specific symbol types.
        """
        if perform_simplifications:
            return -child
        else:
            return Negate(child)


class AbsoluteValue(UnaryOperator):
    """
    A node in the expression tree representing an `abs` operator.
    """

    __slots__ = ()

    def __init__(self, child):
        """See :meth:`pybamm.UnaryOperator.__init__()`."""
        super().__init__("abs", child)

    def diff(self, variable):
        """See :meth:`pybamm.Symbol.diff()`."""
        return sign(self.child) * self.child.diff(variable)

    def _unary_jac(self, child_jac):
        """See :meth:`pybamm.UnaryOperator._unary_jac()`."""
        return sign(self.child) * child_jac

    def _unary_evaluate(self, child):
        """See :meth:`UnaryOperator._unary_evaluate()`."""
        return np.abs(child)

    def _rust_node(self, graph, child):
        """See :meth:`pybamm.UnaryOperator._rust_node()`."""
        return graph.abs(child)

    def _casadi_evaluate(self, child):
        """See :meth:`pybamm.UnaryOperator._casadi_evaluate()`."""
        return casadi.fabs(child)

    def _unary_new_copy(self, child, perform_simplifications: bool = True):
        """
        Creates a new copy of the operator with the child `child`.

        Uses the overridden :meth:`__abs__` to cover scenarios where the child
        is some specific symbol types.
        """
        if perform_simplifications:
            return abs(child)
        else:
            return AbsoluteValue(child)


def absolute(child: pybamm.Symbol):
    """Returns the absolute value of a symbol."""
    # enables performing np.abs(symbol)
    return AbsoluteValue(child)


class Transpose(UnaryOperator):
    """
    A node in the expression tree representing an `abs` operator.
    """

    __slots__ = ()

    def __init__(self, child):
        """See :meth:`pybamm.UnaryOperator.__init__()`."""
        super().__init__("transpose", child)

    def _unary_evaluate(self, child):
        """See :meth:`UnaryOperator._unary_evaluate()`."""
        return child.T

    def _evaluate_for_shape(self):
        """See :meth:`pybamm.Symbol._evaluate_for_shape()`."""
        return self._children[0].evaluate_for_shape().T


class Sign(UnaryOperator):
    """
    A node in the expression tree representing a `sign` operator.
    """

    __slots__ = ()

    def __init__(self, child):
        """See :meth:`pybamm.UnaryOperator.__init__()`."""
        super().__init__("sign", child)

    @classmethod
    def _from_json(cls, snippet: dict):
        """See :meth:`pybamm.UnaryOperator._from_json()`."""
        return cls(snippet["children"][0])

    def diff(self, variable):
        """See :meth:`pybamm.Symbol.diff()`."""
        return pybamm.Scalar(0)

    def _unary_jac(self, child_jac):
        """See :meth:`pybamm.UnaryOperator._unary_jac()`."""
        return pybamm.Scalar(0)

    def _unary_evaluate(self, child):
        """See :meth:`UnaryOperator._unary_evaluate()`."""
        if issparse(child):
            return csr_matrix.sign(child)
        else:
            with np.errstate(invalid="ignore"):
                return np.sign(child)

    def _rust_node(self, graph, child):
        """See :meth:`pybamm.UnaryOperator._rust_node()`."""
        return graph.sign(child)

    def _unary_new_copy(self, child, perform_simplifications: bool = True):
        """
        Creates a new copy of the operator with the child `child`.

        Uses the convenience function :meth:`sign` to cover scenarios where the child is
        a concatenation or broadcast, and simplifies the symbol.
        """
        if perform_simplifications:
            return sign(child)
        else:
            return Sign(child)


class Floor(UnaryOperator):
    """
    A node in the expression tree representing an `floor` operator.
    """

    __slots__ = ()

    def __init__(self, child):
        """See :meth:`pybamm.UnaryOperator.__init__()`."""
        super().__init__("floor", child)

    def diff(self, variable):
        """See :meth:`pybamm.Symbol.diff()`."""
        return pybamm.Scalar(0)

    def _unary_jac(self, child_jac):
        """See :meth:`pybamm.UnaryOperator._unary_jac()`."""
        return pybamm.Scalar(0)

    def _unary_evaluate(self, child):
        """See :meth:`UnaryOperator._unary_evaluate()`."""
        return np.floor(child)

    def _rust_node(self, graph, child):
        """See :meth:`pybamm.UnaryOperator._rust_node()`."""
        return graph.floor(child)

    def _casadi_evaluate(self, child):
        """See :meth:`pybamm.UnaryOperator._casadi_evaluate()`."""
        return casadi.floor(child)


class Ceiling(UnaryOperator):
    """
    A node in the expression tree representing a `ceil` operator.
    """

    __slots__ = ()

    def __init__(self, child):
        """See :meth:`pybamm.UnaryOperator.__init__()`."""
        super().__init__("ceil", child)

    def diff(self, variable):
        """See :meth:`pybamm.Symbol.diff()`."""
        return pybamm.Scalar(0)

    def _unary_jac(self, child_jac):
        """See :meth:`pybamm.UnaryOperator._unary_jac()`."""
        return pybamm.Scalar(0)

    def _unary_evaluate(self, child):
        """See :meth:`UnaryOperator._unary_evaluate()`."""
        return np.ceil(child)

    def _rust_node(self, graph, child):
        """See :meth:`pybamm.UnaryOperator._rust_node()`."""
        return graph.ceiling(child)

    def _casadi_evaluate(self, child):
        """See :meth:`pybamm.UnaryOperator._casadi_evaluate()`."""
        return casadi.ceil(child)


class Index(UnaryOperator):
    """
    A node in the expression tree, which stores the index that should be
    extracted from its child after the child has been evaluated.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        The symbol of which to take the index
    index : int or slice
        The index (if int) or indices (if slice) to extract from the symbol
    name : str, optional
        The name of the symbol
    check_size : bool, optional
        Whether to check if the slice size exceeds the child size. Default is True.
        This should always be True when creating a new symbol so that the appropriate
        check is performed, but should be False for creating a new copy to avoid
        unnecessarily repeating the check.
    """

    __slots__ = ("index", "slice")
    # ``slice`` determines the index; ``index`` may be an int or the same slice
    _id_excluded_fields = ("index",)

    def __init__(self, child, index, name=None, check_size=True):
        self.index = index
        if index == -1:
            self.slice = slice(-1, None)
            if name is None:
                name = "Index[-1]"
        elif isinstance(index, int):
            self.slice = slice(index, index + 1)
            if name is None:
                name = "Index[" + str(index) + "]"
        elif isinstance(index, slice):
            self.slice = index
            if name is None:
                if index.start is None:
                    name = f"Index[:{index.stop:d}]"
                else:
                    name = f"Index[{index.start:d}:{index.stop:d}]"
        else:
            raise TypeError("index must be integer or slice")

        if check_size:
            if self.slice in (slice(0, 1), slice(-1, None)):
                pass
            elif self.slice.stop > child.size:
                raise ValueError("slice size exceeds child size")

        # no domain for integer value key
        super().__init__(
            name, child, domains=_EMPTY_DOMAINS if isinstance(index, int) else None
        )

    @classmethod
    def _from_json(cls, snippet: dict):
        """See :meth:`pybamm.UnaryOperator._from_json()`."""
        index = slice(
            snippet["index"]["start"],
            snippet["index"]["stop"],
            snippet["index"]["step"],
        )

        return cls(
            snippet["children"][0],
            index,
            name=snippet["name"],
            check_size=snippet["check_size"],
        )

    def _unary_jac(self, child_jac):
        """See :meth:`pybamm.UnaryOperator._unary_jac()`."""

        # if child.jac returns a matrix of zeros, this subsequently gives a bug
        # when trying to simplify the node Index(child_jac). Instead, search the
        # tree for StateVectors and return a matrix of zeros of the correct size
        # if none are found.
        if not self.has_symbol_of_classes(pybamm.StateVector):
            jac = csr_matrix((1, child_jac.shape[1]))
            return pybamm.Matrix(jac)
        else:
            return Index(child_jac, self.index)

    def _unary_evaluate(self, child):
        """See :meth:`UnaryOperator._unary_evaluate()`."""
        return child[self.slice]

    def _rust_node(self, graph, child):
        """See :meth:`pybamm.UnaryOperator._rust_node()`."""
        s = self.slice
        if s.step is not None and s.step != 1:
            raise NotImplementedError(
                "Cannot convert a strided Index (step != 1) to the Rust backend. "
                f"{self._RUST_FALLBACK_HINT}"
            )
        size = self.children[0].size
        start = 0 if s.start is None else s.start
        stop = size if s.stop is None else s.stop
        if start < 0:
            start += size
        if stop < 0:
            stop += size
        # Clamp like numpy slicing; the Rust builder takes usize bounds
        start = max(0, min(start, size))
        stop = max(0, min(stop, size))
        return graph.index(child, start, stop)

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, self.index, check_size=False)

    def _evaluate_for_shape(self):
        return self._unary_evaluate(self._children[0].evaluate_for_shape())

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return False

    def to_json(self):
        """
        Method to serialise an Index object into JSON.
        """

        json_dict = {
            "name": self.name,
            "index": {
                "start": self.slice.start,
                "stop": self.slice.stop,
                "step": self.slice.step,
            },
            "check_size": False,
        }

        return json_dict


class SpatialOperator(UnaryOperator):
    """
    A node in the expression tree representing a unary spatial operator
    (e.g. grad, div)

    Derived classes will specify the particular operator

    This type of node will be replaced by the :class:`Discretisation`
    class with a :class:`Matrix`

    Parameters
    ----------

    name : str
        name of the node
    child : :class:`Symbol`
        child node
    domains : dict
        A dictionary equivalent to {'primary': domain, auxiliary_domains}.
    """

    __slots__ = ()

    def __init__(
        self,
        name: str,
        child: pybamm.Symbol,
        domains: dict[str, list[str] | str] | None = None,
    ):
        super().__init__(name, child, domains)

    # Names of __init__ args (besides the child) to serialise; subclasses set this.
    _json_extra_fields: tuple[str, ...] = ()

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        # Commutes with d/dt; overridden if not linear in the child's values alone
        if variable == pybamm.t:
            return self._unary_new_copy(self.child.diff(variable))
        return super()._diff(variable)

    def to_json(self):
        json_dict = super().to_json()
        for field in self._json_extra_fields:
            json_dict[field] = getattr(self, field)
        return json_dict

    @classmethod
    def _from_json(cls, snippet):
        kwargs = {f: snippet[f] for f in cls._json_extra_fields}
        return cls(snippet["children"][0], **kwargs)


class Gradient(SpatialOperator):
    """
    A node in the expression tree representing a grad operator.
    """

    __slots__ = ()

    def __init__(self, child):
        if child._domains["primary"] == []:
            raise pybamm.DomainError(
                f"Cannot take gradient of '{child}' since its domain is empty. "
                + "Try broadcasting the object first, e.g.\n\n"
                "\tpybamm.grad(pybamm.PrimaryBroadcast(symbol, 'domain'))"
            )
        if child.evaluates_on_edges("primary") is True:
            raise TypeError(
                f"Cannot take gradient of '{child}' since it evaluates on edges"
            )
        super().__init__("grad", child)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        # Uses the child's boundary conditions, which its time derivative lacks
        raise NotImplementedError

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return True

    def _unary_new_copy(self, child, perform_simplifications: bool = True):
        """
        Creates a new copy of the operator with the child `child`.

        Uses the convenience function :meth:`grad` to cover scenarios where the gradient
        is zero, or the child is a broadcast object.
        """
        if perform_simplifications:
            return grad(child)
        else:
            return Gradient(child)

    def _sympy_operator(self, child):
        """Override :meth:`pybamm.UnaryOperator._sympy_operator`"""
        sympy_Gradient = import_optional_dependency(
            "sympy.vector.operators", "Gradient"
        )
        return sympy_Gradient(child)

    def _evaluate_for_shape(self):
        return self._children[0].evaluate_for_shape()


class Divergence(SpatialOperator):
    """
    A node in the expression tree representing a div operator.

    For vector fields (rank-1 tensors), returns a scalar.
    For tensor fields (rank-2 tensors), returns a vector field.
    """

    __slots__ = ("no_simplification",)
    _json_extra_fields = ("no_simplification",)

    def __init__(self, child, no_simplification=False):
        if child._domains["primary"] == []:
            raise pybamm.DomainError(
                f"Cannot take divergence of '{child}' since its domain is empty. "
                + "Try broadcasting the object first, e.g.\n\n"
                "\tpybamm.div(pybamm.PrimaryBroadcast(symbol, 'domain'))"
            )
        # Allow TensorField of rank >= 1, or symbols that evaluate on edges
        is_tensor = isinstance(child, pybamm.TensorField) and child.rank >= 1
        if not is_tensor and child.evaluates_on_edges("primary") is False:
            raise TypeError(
                f"Cannot take divergence of '{child}' since it does not "
                + "evaluate on edges. Usually, a gradient should be taken before the "
                "divergence."
            )
        super().__init__("div", child)
        self.no_simplification = no_simplification

    @classmethod
    def _from_json(cls, snippet):
        """Instantiate from JSON, defaulting the simplification flag for old data."""
        return cls(
            snippet["children"][0],
            no_simplification=snippet.get("no_simplification", False),
        )

    def __setstate__(self, state):
        """
        Set default value for no_simplification if not present in state.
        This is for backwards compatibility with old pickled objects.
        """
        state.setdefault("no_simplification", False)
        super().__setstate__(state)

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return False

    def _unary_new_copy(self, child, perform_simplifications: bool = True):
        """
        Creates a new copy of the operator with the child `child`.

        Uses the convenience function :meth:`div` to cover scenarios where divergence is
        0 or interacts with other functions.
        """
        if perform_simplifications and not self.no_simplification:
            return div(child)
        else:
            return Divergence(child, no_simplification=self.no_simplification)

    def _sympy_operator(self, child):
        """Override :meth:`pybamm.UnaryOperator._sympy_operator`"""
        sympy_Divergence = import_optional_dependency(
            "sympy.vector.operators", "Divergence"
        )
        return sympy_Divergence(child)


class Laplacian(SpatialOperator):
    """
    A node in the expression tree representing a Laplacian operator. This is
    currently only implemeted in the weak form for finite element formulations.
    """

    __slots__ = ()

    def __init__(self, child):
        super().__init__("laplacian", child)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        # Uses the child's boundary conditions, which its time derivative lacks
        raise NotImplementedError

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return False


class GradientSquared(SpatialOperator):
    """
    A node in the expression tree representing a the inner product of the grad
    operator with itself. In particular, this is useful in the finite element
    formualtion where we only require the (sclar valued) square of the gradient,
    and not the gradient itself.
    """

    __slots__ = ()

    def __init__(self, child):
        super().__init__("grad squared", child)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        # Not linear in the child, unlike the other spatial operators
        raise NotImplementedError

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return False


class Mass(SpatialOperator):
    """
    Returns the mass matrix for a given symbol, accounting for Dirchlet boundary
    conditions where necessary (e.g. in the finite element formualtion)
    """

    __slots__ = ()

    def __init__(self, child):
        super().__init__("mass", child)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        return pybamm.Scalar(0)

    def _evaluate_for_shape(self):
        return pybamm.evaluate_for_shape_using_domain(self._domains, typ="matrix")


class BoundaryMass(SpatialOperator):
    """
    Returns the mass matrix for a given symbol assembled over the boundary of
    the domain, accounting for Dirchlet boundary conditions where necessary
    (e.g. in the finite element formualtion)
    """

    __slots__ = ()

    def __init__(self, child):
        super().__init__("boundary mass", child)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        return pybamm.Scalar(0)

    def _evaluate_for_shape(self):
        return pybamm.evaluate_for_shape_using_domain(self._domains, typ="matrix")


class Integral(SpatialOperator):
    """
    A node in the expression tree representing an integral operator.

    .. math::
        I = \\int_{u_{min}}^{u_{max}}\\!f(u)\\,dq,

    where :math:`u\\in\\text{domain}` is a spatial variable, :math:`u_{min}` and :math:`u_{max}` are the values of
    :math:`u` at the left-hand and right-hand boundaries of the domain respectively, and :math:`dq` is given by, \n
    :math:`dq=du` for cartesian coordinates, \n
    :math:`dq=2\\pi udu` for cylindrical coordinates, \n
    :math:`dq=4\\pi u^2 du` for spherical coordinates.

    Parameters
    ----------
    function : :class:`pybamm.Symbol`
        The function to be integrated (will become self.children[0])
    integration_variable : :class:`pybamm.IndependentVariable`
        The variable over which to integrate
    """

    __slots__ = ("_integration_dimension", "_integration_variable")
    _leaf_fields = ("_integration_variable",)

    def __init__(
        self,
        child,
        integration_variable: (
            list[pybamm.IndependentVariable] | pybamm.IndependentVariable
        ),
        domains: DomainsType = None,
        name: str | None = None,
    ):
        given_domains, given_name = domains, name
        if not isinstance(integration_variable, list):
            integration_variable = [integration_variable]

        name = "integral"
        for var in integration_variable:
            if isinstance(var, pybamm.SpatialVariable):
                # Check that child and integration_variable domains agree
                if var._domains["primary"] == child._domains["primary"]:
                    self._integration_dimension = "primary"
                elif var._domains["primary"] == child._domains["secondary"]:
                    self._integration_dimension = "secondary"
                elif var._domains["primary"] == child._domains["tertiary"]:
                    self._integration_dimension = "tertiary"
                elif var._domains["primary"] == child._domains["quaternary"]:
                    self._integration_dimension = "quaternary"
                else:
                    raise pybamm.DomainError(
                        "integration_variable must be the same as child domain or "
                        "an auxiliary domain"
                    )
            else:
                raise TypeError(
                    "integration_variable must be of type pybamm.SpatialVariable, "
                    f"not {type(var)}"
                )
            name += f" d{var.name}"

        if self._integration_dimension == "primary":
            # integral of a child takes the domain from auxiliary domain of the child
            domains = {
                "primary": child._domains["secondary"],
                "secondary": child._domains["tertiary"],
                "tertiary": child._domains["quaternary"],
            }
        elif self._integration_dimension == "secondary":
            # integral in the secondary dimension keeps the same domain, moves
            # quaternary to tertiary and tertiary to secondary domain
            domains = {
                "primary": child._domains["primary"],
                "secondary": child._domains["tertiary"],
                "tertiary": child._domains["quaternary"],
            }
        elif self._integration_dimension == "tertiary":
            # integral in the tertiary dimension keeps the domain and secondary domain,
            # moves quaternary to tertiary
            domains = {
                "primary": child._domains["primary"],
                "secondary": child._domains["secondary"],
                "tertiary": child._domains["quaternary"],
            }
        elif self._integration_dimension == "quaternary":
            # integral in the quaternary dimension keeps the domain, secondary and
            # tertiary domains
            domains = {
                "primary": child._domains["primary"],
                "secondary": child._domains["secondary"],
                "tertiary": child._domains["tertiary"],
            }
        if any(isinstance(var, pybamm.SpatialVariable) for var in integration_variable):
            name += f" {child._domains['primary']}"

        self._integration_variable = integration_variable
        # subclasses may override the name and domains the integral would derive
        super().__init__(
            name if given_name is None else given_name,
            child,
            domains if given_domains is None else given_domains,
        )

    @property
    def integration_variable(self):
        return self._integration_variable

    @classmethod
    def _from_json(cls, snippet):
        return cls(snippet["children"][0], snippet["children"][1:])

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, self.integration_variable)

    def _evaluate_for_shape(self):
        """See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`"""
        return pybamm.evaluate_for_shape_using_domain(self._domains)

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return False

    def _sympy_operator(self, child):
        """Override :meth:`pybamm.UnaryOperator._sympy_operator`"""
        import sympy

        return sympy.Integral(child, sympy.Symbol("xn"))


class BaseIndefiniteIntegral(Integral):
    """
    Base class for indefinite integrals (forward or backward).

    Parameters
    ----------
    function : :class:`pybamm.Symbol`
        The function to be integrated (will become self.children[0])
    integration_variable : :class:`pybamm.IndependentVariable`
        The variable over which to integrate
    """

    __slots__ = ()
    # word describing the integration direction in the symbol name
    _direction = ""

    def __init__(self, child, integration_variable):
        if isinstance(integration_variable, list):
            if len(integration_variable) > 1:
                raise NotImplementedError(
                    "Indefinite integral only implemented w.r.t. one variable"
                )
            else:
                integration_variable = integration_variable[0]
        name = f"{child.name} integrated {self._direction}w.r.t {integration_variable.name}"
        if isinstance(integration_variable, pybamm.SpatialVariable):
            name += f" on {integration_variable._domains['primary']}"
        # an indefinite integral keeps the child's domains
        super().__init__(child, integration_variable, domains=child._domains, name=name)

    def _evaluate_for_shape(self):
        return self._children[0].evaluate_for_shape()

    def _evaluates_on_edges(self, dimension):
        # If child evaluates on edges, indefinite integral doesn't
        # If child doesn't evaluate on edges, indefinite integral does
        return not self.child.evaluates_on_edges(dimension)


class IndefiniteIntegral(BaseIndefiniteIntegral):
    """
    A node in the expression tree representing an indefinite integral operator.

    .. math::
        I = \\int_{x_\text{min}}^{x}\\!f(u)\\,du

    where :math:`u\\in\\text{domain}` which can represent either a
    spatial or temporal variable.

    Parameters
    ----------
    function : :class:`pybamm.Symbol`
        The function to be integrated (will become self.children[0])
    integration_variable : :class:`pybamm.IndependentVariable`
        The variable over which to integrate
    """

    __slots__ = ()


class BackwardIndefiniteIntegral(BaseIndefiniteIntegral):
    """
    A node in the expression tree representing a backward indefinite integral operator.

    .. math::
        I = \\int_{x}^{x_\text{max}}\\!f(u)\\,du

    where :math:`u\\in\\text{domain}` which can represent either a
    spatial or temporal variable.

    Parameters
    ----------
    function : :class:`pybamm.Symbol`
        The function to be integrated (will become self.children[0])
    integration_variable : :class:`pybamm.IndependentVariable`
        The variable over which to integrate
    """

    __slots__ = ()
    _direction = "backward "


class DefiniteIntegralVector(SpatialOperator):
    """
    A node in the expression tree representing an integral of the basis used
    for discretisation

    .. math::
        I = \\int_{a}^{b}\\!\\psi(x)\\,dx,

    where :math:`a` and :math:`b` are the left-hand and right-hand boundaries of
    the domain respectively and :math:`\\psi` is the basis function.

    Parameters
    ----------
    variable : :class:`pybamm.Symbol`
        The variable whose basis will be integrated over the entire domain (will
        become self.children[0])
    vector_type : str, optional
        Whether to return a row or column vector (default is row)
    """

    __slots__ = ("vector_type",)

    _json_extra_fields = ("vector_type",)

    def __init__(self, child, vector_type="row"):
        name = "basis integral"
        self.vector_type = vector_type
        # integrating removes the domain
        super().__init__(name, child, domains=_EMPTY_DOMAINS)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        return pybamm.Scalar(0)

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, vector_type=self.vector_type)

    def _evaluate_for_shape(self):
        """See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`"""
        return pybamm.evaluate_for_shape_using_domain(self._domains)


class BoundaryIntegral(SpatialOperator):
    """
    A node in the expression tree representing an integral operator over the
    boundary of a domain

    .. math::
        I = \\int_{\\partial a}\\!f(u)\\,du,

    where :math:`\\partial a` is the boundary of the domain, and
    :math:`u\\in\\text{domain boundary}`.

    Parameters
    ----------
    function : :class:`pybamm.Symbol`
        The function to be integrated (will become self.children[0])
    region : str, optional
        The region of the boundary over which to integrate. If region is `entire`
        (default) the integration is carried out over the entire boundary. If
        region is `negative tab` or `positive tab` then the integration is only
        carried out over the appropriate part of the boundary corresponding to
        the tab.
    """

    __slots__ = ("region",)

    _json_extra_fields = ("region",)

    def __init__(self, child, region="entire", name=None):
        given_name = name
        name = "boundary integral over "
        if region == "entire":
            name += "entire boundary"
        elif region == "negative tab":
            name += "negative tab"
        elif region == "positive tab":
            name += "positive tab"
        elif region == "top":
            name += "top"
        elif region == "bottom":
            name += "bottom"
        elif region == "left":
            name += "left"
        elif region == "right":
            name += "right"
        elif region == "x_min":
            name += "x_min"
        elif region == "x_max":
            name += "x_max"
        elif region == "y_min":
            name += "y_min"
        elif region == "y_max":
            name += "y_max"
        elif region == "z_min":
            name += "z_min"
        elif region == "z_max":
            name += "z_max"
        elif region == "r_min":  # pragma: no cover
            name += "r_min"
        elif region == "r_max":  # pragma: no cover
            name += "r_max"
        self.region = region
        # boundary integral removes domains
        super().__init__(
            name if given_name is None else given_name, child, _EMPTY_DOMAINS
        )

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, region=self.region)

    def _evaluate_for_shape(self):
        """See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`"""
        return pybamm.evaluate_for_shape_using_domain(self._domains)

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return False


class OneDimensionalIntegral(BoundaryIntegral):
    """
    A node in the expression tree which integrates a variable over the edges of a domain.
    Similar to BoundaryIntegral, but rather than taking the boundary value of the child,
    it assumes that the boundary value has already been taken.
    """

    __slots__ = ("direction", "integration_domain")

    def __init__(self, child, integration_domain, direction, region=None):
        # boundary integral removes domains
        self.direction = direction
        self.integration_domain = integration_domain
        super().__init__(
            child, name=f"edge integral over {direction}{integration_domain}"
        )

    def to_json(self):
        return {
            "name": self.name,
            "domains": self.domains,
            "integration_domain": self.integration_domain,
            "direction": self.direction,
            "region": self.region,
        }

    @classmethod
    def _from_json(cls, snippet):
        return cls(
            snippet["children"][0],
            snippet["integration_domain"],
            snippet["direction"],
            region=snippet["region"],
        )

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(
            child,
            integration_domain=self.integration_domain,
            direction=self.direction,
            region=self.region,
        )


class ColumnIntegral(SpatialOperator):
    """
    Column integral along ``axis``, mapped onto another domain's cells.

    .. math::
        (K u)_j = \\sum_i \\frac{A_{ij} h_i}{A_j} u_i,

    with :math:`A_{ij}` the footprint overlap of source cell :math:`i` and
    target cell :math:`j`, :math:`A_j` the target footprint and :math:`h_i`
    the source cell's extent along ``axis``.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        The field to integrate, with no auxiliary domains.
    domain : str or list of str
        The target domain.
    axis : str, optional
        The axis to integrate along, default ``"x"``.
    coverage : str, optional
        ``"source"`` (default): every source cell lies within the target
        footprint, so nothing is dropped. ``"target"``: every target cell
        lies within the source footprint.
    """

    __slots__ = ("axis", "coverage")

    _COVERAGES = ("source", "target")

    def __init__(self, child, domain, axis="x", coverage="source"):
        if isinstance(domain, str):
            domain = [domain]
        if not child.domain:
            raise pybamm.DomainError("ColumnIntegral needs a child with a domain")
        if any(child.domains[level] for level in ("secondary", "tertiary")):
            raise pybamm.DomainError(
                "ColumnIntegral does not support children with auxiliary domains, "
                f"but {child.name!r} has {child.domains}"
            )
        if coverage not in self._COVERAGES:
            raise pybamm.OptionError(
                f"coverage must be one of {self._COVERAGES}, not {coverage!r}"
            )
        self.axis = axis
        self.coverage = coverage
        super().__init__(
            f"column integral d{axis} ({coverage} covered)",
            child,
            {"primary": list(domain)},
        )

    def to_json(self):
        json_dict = super().to_json()
        json_dict.update({"axis": self.axis, "coverage": self.coverage})
        return json_dict

    @classmethod
    def _from_json(cls, snippet):
        return cls(
            snippet["children"][0],
            snippet["domains"]["primary"],
            axis=snippet["axis"],
            coverage=snippet["coverage"],
        )

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, self.domain, self.axis, self.coverage)

    def _evaluate_for_shape(self):
        """See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`"""
        return pybamm.evaluate_for_shape_using_domain(self._domains)

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return False


class DeltaFunction(SpatialOperator):
    """
    Delta function. Currently can only be implemented at the edge of a domain.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        The variable that sets the strength of the delta function
    side : str
        Which side of the domain to implement the delta function on
    """

    __slots__ = ("side",)

    def __init__(self, child, side, domain):
        self.side = side
        if domain is None:
            raise pybamm.DomainError("Delta function domain cannot be None")
        domains = {"primary": domain}
        if child._domains["primary"] != []:
            domains["secondary"] = child._domains["primary"]
        super().__init__("delta_function", child, domains)

    def to_json(self):
        return {
            "name": self.name,
            "domains": self.domains,
            "side": self.side,
            "domain": self._domains["primary"],
        }

    @classmethod
    def _from_json(cls, snippet):
        return cls(snippet["children"][0], snippet["side"], snippet["domain"])

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return False

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, self.side, self._domains["primary"])

    def evaluate_for_shape(self):
        """See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`"""
        child_eval = self._children[0].evaluate_for_shape()
        vec = pybamm.evaluate_for_shape_using_domain(self._domains)

        return np.outer(child_eval, vec).reshape(-1, 1)


def _add_superscript(latex, superscript):
    """
    Add a superscript to a LaTeX expression, grouping the expression first if it
    already has a superscript, since e.g. ``a^{b}^{c}`` is invalid LaTeX.
    """
    if "^" in latex:
        latex = "{" + latex + "}"
    return latex + "^{" + superscript + "}"


class BoundaryOperator(SpatialOperator):
    """
    A node in the expression tree which gets the boundary value of a variable on its
    primary domain.

    Parameters
    ----------
    name : str
        The name of the symbol
    child : :class:`pybamm.Symbol`
        The variable whose boundary value to take
    side : str
        Which side to take the boundary value on ("left" or "right")
    """

    __slots__ = ("side",)

    def __init__(self, name, child, side):
        # side can only be "negative tab" or "positive tab" if domain is
        # "current collector"
        if (
            side in ["negative tab", "positive tab"]
            and child._domains["primary"][0] != "current collector"
        ):
            raise pybamm.ModelError(
                "Can only take boundary value on the tabs in the domain "
                f"'current collector', but {child} has domain {child._domains['primary'][0]}"
            )
        self.side = side
        # boundary value of a child takes the primary domain from secondary domain
        # of the child
        # tertiary auxiliary domain shift down to secondary, quarternary to tertiary
        domains = {
            "primary": child._domains["secondary"],
            "secondary": child._domains["tertiary"],
            "tertiary": child._domains["quaternary"],
        }
        super().__init__(name, child, domains)

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, self.side)

    def _evaluate_for_shape(self):
        """See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`"""
        return pybamm.evaluate_for_shape_using_domain(self._domains)


class BoundaryValue(BoundaryOperator):
    """
    A node in the expression tree which gets the boundary value of a variable on its
    primary domain.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        The variable whose boundary value to take
    side : str
        Which side to take the boundary value on ("left" or "right")
    order : str, None
        The order of the boundary gradient. If None, the order is determined by the
        spatial method. Can be "constant", "linear" or "quadratic".
    """

    __slots__ = ("order",)

    _json_extra_fields = ("side", "order")

    def __init__(self, child, side, order=None):
        super().__init__("boundary value", child, side)
        self.order = order

    def _unary_new_copy(self, child, perform_simplifications: bool = True):
        """
        Creates a new copy of the operator with the child `child`.

        Uses the convenience function :meth:`boundary_value` to perform checks before
        creating a BoundaryValue object.
        """
        if perform_simplifications:
            return boundary_value(child, self.side, self.order)
        else:
            return BoundaryValue(child, self.side, self.order)

    def _sympy_operator(self, child):
        """Override :meth:`pybamm.UnaryOperator._sympy_operator`"""
        import sympy

        if (
            self.child._domains["primary"][0]
            in ["negative particle", "positive particle"]
            and self.side == "right"
        ):
            # value on the surface of the particle
            if str(child) == "1":
                return child
            else:
                return sympy.Symbol(_add_superscript(sympy.latex(child), "surf"))

        elif self.side == "positive tab":
            return child

        else:
            return sympy.Symbol(
                _add_superscript(sympy.latex(child), sympy.latex(self.side))
            )


class BoundaryMeshSize(BoundaryOperator):
    """
    A node in the expression tree which gets the width of the control volume at the boundary of a variable's domain.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        The variable whose boundary value to take
    side : str
        Which side to take the boundary value on ("left" or "right")
    """

    __slots__ = ()

    _json_extra_fields = ("side",)

    def __init__(self, child, side):
        super().__init__("boundary mesh size", child, side)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        return pybamm.Scalar(0)


class ExplicitTimeIntegral(UnaryOperator):
    __slots__ = ("initial_condition",)
    _leaf_fields = ("initial_condition",)

    def __init__(self, children, initial_condition):
        super().__init__("explicit time integral", children)
        self.initial_condition = initial_condition

    @classmethod
    def _from_json(cls, snippet: dict):
        return cls(snippet["children"][0], snippet["children"][1])

    def _unary_new_copy(self, child, perform_simplifications=True):
        return self.__class__(child, self.initial_condition)

    def _unary_evaluate(self, child):
        # return result of evaluating the child, we'll only implement the sum once the model is solved (in pybamm.ProcessedVariable)
        return child

    def _rust_node(self, graph, child):
        """See :meth:`pybamm.UnaryOperator._rust_node()`."""
        # Pass-through: the actual computation happens in ProcessedVariable
        return child

    def is_constant(self):
        return False


class BoundaryGradient(BoundaryOperator):
    """
    A node in the expression tree which gets the boundary flux of a variable on its
    primary domain.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        The variable whose boundary flux to take
    side : str
        Which side to take the boundary flux on ("left" or "right")
    order : str, None
        The order of the boundary gradient. If None, the order is determined by the
        spatial method. Can be "constant", "linear" or "quadratic".
    """

    __slots__ = ("order",)

    _json_extra_fields = ("side", "order")

    def __init__(self, child, side, order=None):
        super().__init__("boundary flux", child, side)
        self.order = order

    def _sympy_operator(self, child):
        """Override :meth:`pybamm.UnaryOperator._sympy_operator`"""
        import sympy

        return sympy.Symbol(
            r"\nabla " + _add_superscript(sympy.latex(child), sympy.latex(self.side))
        )


class EvaluateAt(SpatialOperator):
    """
    A node in the expression tree which evaluates a symbol at a given position in space
    in its primary domain. Currently this is only implemented for 1D primary domains.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        The variable to evaluate
    position : :class:`pybamm.Symbol`
        The position in space on the symbol's primary domain at which to evaluate
        the symbol.
    """

    __slots__ = ("position",)
    _leaf_fields = ("position",)

    def __init__(self, child, position):
        self.position = pybamm.convert_to_symbol(position)

        # "evaluate at" of a child takes the primary domain from secondary domain
        # of the child
        # tertiary auxiliary domain shift down to secondary, quarternary to tertiary
        domains = {
            "primary": child._domains["secondary"],
            "secondary": child._domains["tertiary"],
            "tertiary": child._domains["quaternary"],
        }

        super().__init__("evaluate", child, domains)

    @classmethod
    def _from_json(cls, snippet):
        return cls(snippet["children"][0], snippet["children"][1])

    def _unary_jac(self, child_jac):
        """See :meth:`pybamm.UnaryOperator._unary_jac()`."""
        return pybamm.Scalar(0)

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, self.position)

    def _evaluate_for_shape(self):
        """See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`"""
        return pybamm.evaluate_for_shape_using_domain(self._domains)

    def _evaluates_on_edges(self, dimension: str) -> bool:
        return False


class UpwindDownwind(SpatialOperator):
    """
    A node in the expression tree representing an upwinding or downwinding operator.
    Usually to be used for better stability in convection-dominated equations.
    """

    __slots__ = ()

    def __init__(self, name, child):
        self._perform_checks(child)
        super().__init__(name, child)

    def _perform_checks(self, child):
        if child._domains["primary"] == []:
            raise pybamm.DomainError(
                f"Cannot upwind '{child}' since its domain is empty. "
                + "Try broadcasting the object first, e.g.\n\n"
                "\tpybamm.div(pybamm.PrimaryBroadcast(symbol, 'domain'))"
            )
        if child.evaluates_on_edges("primary") is True:
            raise TypeError(
                f"Cannot upwind '{child}' since it does not " + "evaluate on nodes."
            )

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        # Uses the child's boundary conditions, which its time derivative lacks
        raise NotImplementedError

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return True


class UpwindDownwind2D(UpwindDownwind):
    """
    A node in the expression tree representing an upwinding or downwinding operator.
    Usually to be used for better stability in convection-dominated equations.
    """

    __slots__ = ("lr_direction", "tb_direction")

    _json_extra_fields = ("lr_direction", "tb_direction")

    def __init__(self, child, lr_direction, tb_direction):
        super().__init__("upwind_downwind_2d", child)
        self.lr_direction = lr_direction
        self.tb_direction = tb_direction

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, self.lr_direction, self.tb_direction)


class NodeToEdge2D(SpatialOperator):
    """
    A node in the expression tree representing a node-to-edge conversion in 2D.
    Marks a symbol as evaluating on edges in a specific direction.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        The symbol to convert from nodes to edges
    direction : str
        The direction for the edges: "lr" (left-right) or "tb" (top-bottom)
    """

    __slots__ = ("direction",)

    _json_extra_fields = ("direction",)

    def __init__(self, child, direction):
        if direction not in ("lr", "tb"):
            raise ValueError(f"direction must be 'lr' or 'tb', got '{direction}'")
        if child._domains["primary"] == []:
            raise pybamm.DomainError(
                f"Cannot convert '{child}' to edges since its domain is empty."
            )
        if child.evaluates_on_edges("primary") is True:
            raise TypeError(
                f"Cannot convert '{child}' to edges since it already evaluates on edges"
            )
        super().__init__(f"node_to_edge_{direction}", child)
        self.direction = direction

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """
        Return True to indicate that this symbol evaluates on edges in the
        specified direction, regardless of the given dimension.
        """
        return True

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, self.direction)


class Magnitude(UnaryOperator):
    """
    Extract a directional component from a 2D :class:`VectorField`.

    .. deprecated:: 26.11
        Use :class:`Component` with index ``0`` (``"lr"``) or ``1`` (``"tb"``)
        instead. ``Magnitude`` will be removed in 27.1.
    """

    __slots__ = ("direction",)

    def __init__(self, child, direction):
        warnings.warn(
            "pybamm.Magnitude is deprecated and will be removed in 27.1. "
            "Use pybamm.Component(symbol, 0) for the lr/x component "
            "or pybamm.Component(symbol, 1) for the tb/z component.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__("magnitude" + f"({direction})", child)
        self.direction = direction

    def to_json(self):
        return {
            "name": self.name,
            "domains": self.domains,
            "direction": self.direction,
        }

    @classmethod
    def _without_warning(cls, child, direction):
        # Internal copies and loads must not re-warn users who never built one
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return cls(child, direction)

    @classmethod
    def _from_json(cls, snippet):
        return cls._without_warning(snippet["children"][0], snippet["direction"])

    def _unary_new_copy(self, child, perform_simplifications=True):
        """See :meth:`UnaryOperator._unary_new_copy()`."""
        return self._without_warning(child, self.direction)


class Component(UnaryOperator):
    """
    Extract component *index* from a VectorField.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        A VectorField symbol.
    index : int
        Zero-based component index.
    """

    __slots__ = ("index",)

    def __init__(self, child, index):
        super().__init__(f"component({index})", child)
        self.index = index

    def to_json(self):
        return {
            "name": self.name,
            "domains": self.domains,
            "index": self.index,
        }

    @classmethod
    def _from_json(cls, snippet):
        return cls(snippet["children"][0], snippet["index"])

    def _unary_new_copy(self, child, perform_simplifications=True):
        return self.__class__(child, self.index)


class Norm(UnaryOperator):
    """
    Euclidean norm of a VectorField: ``sqrt(sum(comp_i ** 2))``.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        A VectorField symbol.
    """

    __slots__ = ()

    def __init__(self, child):
        super().__init__("norm", child)

    def _unary_new_copy(self, child, perform_simplifications=True):
        return self.__class__(child)


class Upwind(UpwindDownwind):
    """
    Upwinding operator. To be used if flow velocity is positive (left to right).
    """

    __slots__ = ()

    def __init__(self, child):
        super().__init__("upwind", child)


class Downwind(UpwindDownwind):
    """
    Downwinding operator. To be used if flow velocity is negative (right to left).
    """

    __slots__ = ()

    def __init__(self, child):
        super().__init__("downwind", child)


class NotConstant(UnaryOperator):
    """Special class to wrap a symbol that should not be treated as a constant."""

    __slots__ = ()

    def __init__(self, child):
        super().__init__("not_constant", child)

    def _diff(self, variable: pybamm.Symbol):
        """See :meth:`pybamm.Symbol._diff()`."""
        return self.child.diff(variable)

    def _unary_jac(self, child_jac):
        """See :meth:`pybamm.UnaryOperator._unary_jac()`."""
        return child_jac

    def _unary_evaluate(self, child):
        """See :meth:`UnaryOperator._unary_evaluate()`."""
        return child

    def _rust_node(self, graph, child):
        """See :meth:`pybamm.UnaryOperator._rust_node()`."""
        return child

    def is_constant(self):
        """See :meth:`pybamm.Symbol.is_constant()`."""
        # This symbol is not constant
        return False


#
# Methods to call Gradient, Divergence, Laplacian and GradientSquared
#


def grad(symbol):
    """
    convenience function for creating a :class:`Gradient`

    Parameters
    ----------

    symbol : :class:`Symbol`
        the gradient will be performed on this sub-symbol

    Returns
    -------

    :class:`Gradient`
        the gradient of ``symbol``
    """
    # Gradient of a broadcast is zero
    if isinstance(symbol, pybamm.PrimaryBroadcast):
        if symbol.child._domains["primary"] == []:
            new_child = pybamm.Scalar(0)
        else:
            new_child = pybamm.PrimaryBroadcast(0, symbol.child._domains["primary"])
        return pybamm.PrimaryBroadcastToEdges(new_child, symbol._domains["primary"])
    elif isinstance(symbol, pybamm.SecondaryBroadcast):
        # Take gradient of the child
        # then broadcast back to the originalsymbol's secondary domain
        # We can do this because gradient only acts on the primary domain
        return pybamm.SecondaryBroadcast(
            grad(symbol.child), symbol._domains["secondary"]
        )
    elif isinstance(symbol, pybamm.FullBroadcast):
        return pybamm.FullBroadcastToEdges(0, broadcast_domains=symbol._domains)
    else:
        return Gradient(symbol)


def div(symbol, no_simplification=False):
    """
    convenience function for creating a :class:`Divergence`

    Parameters
    ----------

    symbol : :class:`Symbol`
        the divergence will be performed on this sub-symbol

    Returns
    -------

    :class:`Divergence`
        the divergence of ``symbol``
    """
    # Divergence of a broadcast is zero
    if isinstance(symbol, pybamm.PrimaryBroadcastToEdges):
        if symbol.child._domains["primary"] == []:
            new_child = pybamm.Scalar(0)
        else:
            new_child = pybamm.PrimaryBroadcast(0, symbol.child._domains["primary"])
        return pybamm.PrimaryBroadcast(new_child, symbol._domains["primary"])
    if not no_simplification:
        # Divergence commutes with Negate operator
        if isinstance(symbol, pybamm.Negate):
            return -div(symbol.orphans[0])
        elif isinstance(symbol, pybamm.Multiplication | pybamm.Division):
            left, right = symbol.orphans
            if isinstance(left, pybamm.Negate):
                return -div(symbol._binary_new_copy(left.orphans[0], right))

    # Last resort
    return Divergence(symbol, no_simplification=no_simplification)


def laplacian(symbol):
    """
    convenience function for creating a :class:`Laplacian`

    Parameters
    ----------

    symbol : :class:`Symbol`
        the Laplacian will be performed on this sub-symbol

    Returns
    -------

    :class:`Laplacian`
        the Laplacian of ``symbol``
    """

    return Laplacian(symbol)


def grad_squared(symbol):
    """
    convenience function for creating a :class:`GradientSquared`

    Parameters
    ----------

    symbol : :class:`Symbol`
        the inner product of the gradient with itself will be performed on this
        sub-symbol

    Returns
    -------

    :class:`GradientSquared`
        inner product of the gradient of ``symbol`` with itself
    """

    return GradientSquared(symbol)


def upwind(symbol):
    """convenience function for creating a :class:`Upwind`"""
    return Upwind(symbol)


def downwind(symbol):
    """convenience function for creating a :class:`Downwind`"""
    return Downwind(symbol)


#
# Method to call SurfaceValue
#


def surf(symbol):
    """
    convenience function for creating a right :class:`BoundaryValue`, usually in the
    spherical geometry.

    Parameters
    ----------

    symbol : :class:`pybamm.Symbol`
        the surface value of this symbol will be returned

    Returns
    -------
    :class:`pybamm.BoundaryValue`
        the surface value of ``symbol``
    """
    return boundary_value(symbol, "right")


def boundary_value(symbol, side, order=None):
    """
    convenience function for creating a :class:`pybamm.BoundaryValue`

    Parameters
    ----------
    symbol : `pybamm.Symbol`
        The symbol whose boundary value to take
    side : str
        Which side to take the boundary value on ("left" or "right")

    Returns
    -------
    :class:`BoundaryValue`
        the new integrated expression tree
    """
    # Can't take boundary value if the symbol evaluates on edges
    if symbol.evaluates_on_edges("primary"):
        raise ValueError(
            "Can't take the boundary value of a symbol that evaluates on edges"
        )

    # If symbol doesn't have a domain, its boundary value is itself
    if symbol._domains["primary"] == []:
        return symbol
    # If symbol is a primary or full broadcast, reduce by one dimension
    if isinstance(symbol, pybamm.PrimaryBroadcast | pybamm.FullBroadcast):
        return symbol.reduce_one_dimension()
    # If symbol is a secondary broadcast, its boundary value is a primary broadcast of
    # the boundary value of its child
    if isinstance(symbol, pybamm.SecondaryBroadcast):
        # Read child (making copy)
        child = symbol.orphans[0]
        # Take boundary value
        boundary_child = boundary_value(child, side)
        # Broadcast back to the original symbol's secondary domain
        return pybamm.PrimaryBroadcast(boundary_child, symbol._domains["secondary"])
    # Otherwise, calculate boundary value
    else:
        return BoundaryValue(symbol, side, order)


def boundary_gradient(symbol, side, order=None):
    # Gradient of a broadcast is zero
    if isinstance(symbol, pybamm.Broadcast):
        return 0 * symbol.reduce_one_dimension()
    else:
        return BoundaryGradient(symbol, side, order)


def sign(symbol):
    """Returns a :class:`Sign` object."""
    if isinstance(symbol, pybamm.Broadcast):
        # Move sign inside the broadcast
        # Apply recursively
        return symbol._unary_new_copy(sign(symbol.orphans[0]))
    elif isinstance(symbol, pybamm.Concatenation) and not isinstance(
        symbol, pybamm.ConcatenationVariable
    ):
        return pybamm.concatenation(*[sign(child) for child in symbol.orphans])
    return pybamm.simplify_if_constant(Sign(symbol))


def smooth_absolute_value(symbol, k):
    """
    Smooth approximation to the absolute value function. k is the smoothing parameter,
    set by `pybamm.settings.abs_smoothing`. The recommended value is k=10.
    """
    x = symbol
    exp = pybamm.exp
    kx = k * symbol
    return x * (exp(kx) - exp(-kx)) / (exp(kx) + exp(-kx))


def column_average(child, domain, axis="x"):
    """
    Column mean along ``axis``, mapped onto another domain's cells.

    The :class:`ColumnIntegral` of ``child`` over that of ones. Every target
    cell must lie within the source footprint.

    Parameters
    ----------
    child : :class:`pybamm.Symbol`
        The field to average, with a primary domain and no auxiliary domains.
    domain : str or list of str
        The target domain.
    axis : str, optional
        The axis to average along, default ``"x"``.

    Returns
    -------
    :class:`pybamm.Symbol`
        The column mean of ``child`` on ``domain``.
    """
    ones = pybamm.PrimaryBroadcast(1, child.domain)
    return ColumnIntegral(child, domain, axis, coverage="target") / ColumnIntegral(
        ones, domain, axis, coverage="target"
    )
