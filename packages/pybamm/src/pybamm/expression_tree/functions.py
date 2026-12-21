#
# Function classes and methods
#
from __future__ import annotations

import sys
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Self

import casadi
import numpy as np
import numpy.typing as npt

import pybamm
from pybamm.expression_tree.symbol import _EMPTY_DOMAINS
from pybamm.type_definitions import ChildValue, Numeric, RustSymbols, SympyExpression


def _array_sqrt(value: ChildValue) -> ChildValue:
    # np.sqrt cannot trace a JAX array, which the generated Python evaluator passes
    if isinstance(value, (np.ndarray, np.generic, float, int)):
        return np.sqrt(value)
    return value**0.5


class Function(pybamm.Symbol):
    """
    A node in the expression tree representing an arbitrary function.

    Parameters
    ----------
    function : method
        A function can have 0 or many inputs. If no inputs are given, self.evaluate()
        simply returns func(). Otherwise, self.evaluate(t, y, u) returns
        func(child0.evaluate(t, y, u), child1.evaluate(t, y, u), etc).
    children : :class:`pybamm.Symbol`
        The children nodes to apply the function to
    differentiated_function : method, optional
        The function which was differentiated to obtain this one. Default is None.
    """

    __slots__ = ("differentiated_function", "function")
    # callables are identified by the symbol's name, not by object identity
    _id_excluded_fields = ("differentiated_function", "function")

    def __init__(
        self,
        function: Callable[..., Any],
        *children: pybamm.Symbol | Numeric,
        name: str | None = None,
        differentiated_function: Callable[..., Any] | None = None,
    ) -> None:
        # Turn numbers into scalars
        symbols = [
            pybamm.Scalar(child)
            if isinstance(child, float | int | np.number)
            else child
            for child in children
        ]

        if name is None:
            try:
                name = f"function ({function.__name__})"
            except AttributeError:
                name = f"function ({function.__class__})"
        domains = self._combine_children_domains(symbols)

        self.function: Callable[..., Any] = function
        self.differentiated_function: Callable[..., Any] | None = (
            differentiated_function
        )

        super().__init__(name, children=symbols, domains=domains)

    def __str__(self) -> str:
        """See :meth:`pybamm.Symbol.__str__()`."""
        out = f"{self.name[10:-1]}("
        for child in self._children:
            out += f"{child!s}, "
        out = out[:-2] + ")"
        return out

    def diff(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.diff()`."""
        if variable == self:
            return pybamm.Scalar(1)
        else:
            children = self.orphans
            partial_derivatives: list[pybamm.Symbol | None] = [None] * len(children)
            for i, child in enumerate(self._children):
                # if variable appears in the function, differentiate
                # function, and apply chain rule; states depend on time
                if variable in child.pre_order() or (
                    variable == pybamm.t
                    and child.has_symbol_of_classes(
                        (
                            pybamm.VariableBase,
                            pybamm.StateVectorBase,
                            pybamm.CoupledVariable,
                        )
                    )
                ):
                    partial_derivatives[i] = self._function_diff(
                        children, i
                    ) * child.diff(variable)

            # remove None entries
            partial_derivatives = [x for x in partial_derivatives if x is not None]

            derivative = sum(partial_derivatives)
            if derivative == 0:
                return pybamm.Scalar(0)

            return derivative

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """
        Derivative with respect to child number 'idx'.
        See :meth:`pybamm.Symbol._diff()`.
        """
        raise NotImplementedError(
            "Derivative of base Function class is not implemented. "
            "Please implement in child class."
        )

    def _function_jac(self, children_jacs: Sequence[pybamm.Symbol]) -> pybamm.Symbol:
        """Calculate the Jacobian of a function."""

        if all(child.evaluates_to_constant_number() for child in self._children):
            return pybamm.Scalar(0)
        # if at least one child contains variable dependence, then
        # calculate the required partial Jacobians and add them
        jacobian: pybamm.Symbol | None = None
        children = self.orphans
        for i, child in enumerate(children):
            if not child.evaluates_to_constant_number():
                jac_fun = self._function_diff(children, i) * children_jacs[i]
                jac_fun = jac_fun.without_domains()
                if jacobian is None:
                    jacobian = jac_fun
                else:
                    jacobian += jac_fun

        if jacobian is None:
            return pybamm.Scalar(0)
        return jacobian

    def evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict[str, Any] | str | None = None,
    ) -> ChildValue:
        """See :meth:`pybamm.Symbol.evaluate()`."""
        evaluated_children = [
            child.evaluate(t, y, y_dot, inputs) for child in self._children
        ]
        return self._function_evaluate(evaluated_children)

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`."""
        return any(child.evaluates_on_edges(dimension) for child in self._children)

    def is_constant(self) -> bool:
        """See :meth:`pybamm.Symbol.is_constant()`."""
        return all(child.is_constant() for child in self._children)

    def _evaluate_for_shape(self) -> ChildValue:
        """
        Default behaviour: has same shape as all child
        See :meth:`pybamm.Symbol.evaluate_for_shape()`
        """
        evaluated_children = [child.evaluate_for_shape() for child in self._children]
        return self._function_evaluate(evaluated_children)

    def _function_evaluate(self, evaluated_children: list[ChildValue]) -> Any:
        # the callable is the user's, so its result is Any (C12)
        return self.function(*evaluated_children)

    def _casadi_evaluate(self, *converted_children: casadi.MX) -> Any:
        """CasADi analog of :meth:`_function_evaluate`: apply the callable to CasADi
        values, which is only defined for callables CasADi can evaluate."""
        # CasADi 3.8 stopped dispatching scipy's erf ufunc onto symbolic values.
        # A node holding that ufunc implies scipy.special is already imported.
        special = sys.modules.get("scipy.special")
        if special is not None and self.function is special.erf:
            return casadi.erf(*converted_children)
        if type(self)._function_evaluate is not Function._function_evaluate:
            warnings.warn(
                f"{type(self).__name__} overrides _function_evaluate but not "
                "_casadi_evaluate; converting it to CasADi through "
                "_function_evaluate is deprecated and will be removed in 27.2. "
                "Implement _casadi_evaluate instead.",
                DeprecationWarning,
                stacklevel=pybamm.util.user_stacklevel(),
            )
            # The deprecated numeric hook receives CasADi values on this path
            legacy_children: Any = list(converted_children)
            return self._function_evaluate(legacy_children)
        return self.function(*converted_children)

    def _to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[pybamm.Symbol, casadi.MX],
    ) -> casadi.MX:
        """See :meth:`pybamm.Symbol._to_casadi()`."""
        converted_children = super()._children_to_casadi(
            t, y, y_dot, inputs, casadi_symbols
        )
        return self._casadi_evaluate(*converted_children)

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        converted_children = self._children_to_rust(graph, rust_symbols)
        return self._rust_node(graph, *converted_children)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """Allocate this function's node in ``graph`` over its converted children."""
        raise NotImplementedError(
            f"Cannot convert function '{self.name}' of type "
            f"'{type(self).__name__}' to the Rust backend: generic Python "
            f"callables cannot be lowered. {self._RUST_FALLBACK_HINT} To add "
            "native support, override _rust_node in the subclass."
        )

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.create_copy()`."""
        children = self._children_for_copying(new_children)
        return self._function_new_copy(children, perform_simplifications)

    def _function_new_copy(
        self, children: list[pybamm.Symbol], perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        """
        Returns a new copy of the function, of the same class.

        Inputs
        ------
        children : : list
            A list of the children of the function
        perform_simplifications : bool, optional
            Whether to simplify the copy if it is constant (default True).

        Returns
        -------
            : :pybamm.Function
            A new copy of the function
        """
        new_function = pybamm.Function(
            self.function,
            *children,
            name=self.name,
            differentiated_function=self.differentiated_function,
        )
        if perform_simplifications:
            return pybamm.simplify_if_constant(new_function)
        return new_function

    def _sympy_operator(self, child: SympyExpression, /) -> SympyExpression:
        """Apply appropriate SymPy operators."""
        return child

    def to_equation(self) -> SympyExpression:
        """Convert the node and its subtree into a SymPy equation."""
        import sympy

        if self.print_name is not None:
            return sympy.Symbol(self.print_name)
        else:
            eq_list = []
            for child in self._children:
                eq = child._sympy_operand()
                eq_list.append(eq)
            return self._sympy_operator(*eq_list)

    def to_json(self) -> dict[str, Any]:
        raise NotImplementedError(
            "pybamm.Function: Serialisation is only implemented for discretised models."
        )

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        raise NotImplementedError(
            "pybamm.Function: Please use a discretised model when reading in from JSON."
        )


class SpecificFunction(Function):
    """
    Parent class for the specific functions, which implement their own `diff`
    operators directly.

    Parameters
    ----------
    function : method
        Function to be applied to child
    child : :class:`pybamm.Symbol`
        The child to apply the function to
    """

    __slots__ = ()

    def __init__(
        self, function: Callable[..., Any], child: pybamm.Symbol | Numeric
    ) -> None:
        super().__init__(function, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """
        Reconstructs a SpecificFunction instance during deserialisation of a JSON file.

        Parameters
        ----------
        function : method
            Function to be applied to child
        snippet: dict
            Contains the child to apply the function to
        """

        instance = cls.__new__(cls)

        super(SpecificFunction, instance).__init__(
            snippet["function"], snippet["children"][0]
        )

        return instance

    def _function_new_copy(
        self, children: list[pybamm.Symbol], perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_new_copy()`"""
        # Concrete subclasses take (child), not the base's (function, child)
        # pyrefly: ignore[bad-argument-type]
        new_function = self.__class__(*children)
        if perform_simplifications:
            return pybamm.simplify_if_constant(new_function)
        return new_function

    def _sympy_operator(self, child: SympyExpression) -> SympyExpression:
        """Apply appropriate SymPy operators."""
        import sympy

        class_name = self.__class__.__name__.lower()
        sympy_function = getattr(sympy, class_name)
        return sympy_function(child)

    # Specific functions have exactly one child, unlike the variadic base
    # pyrefly: ignore[bad-override]
    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.Function._casadi_evaluate()`. Subclasses must override."""
        raise NotImplementedError(
            f"{self.__class__} does not implement _casadi_evaluate."
        )

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`. Subclasses override."""
        raise NotImplementedError(
            f"Cannot convert function '{self.name}' of type "
            f"'{type(self).__name__}' to the Rust backend: no native Rust "
            f"implementation exists for this function. {self._RUST_FALLBACK_HINT} "
            "To add native support, override _rust_node in the subclass."
        )

    def to_json(self) -> dict[str, Any]:
        """
        Method to serialise a SpecificFunction object into JSON.
        """
        # Concrete subclasses (Sin, Exp, ...) restore their callable in _from_json
        # via the class itself. The bare base class only stores the function name,
        # which cannot be turned back into a callable, so refuse to serialise it.
        if self.__class__ is SpecificFunction:
            raise NotImplementedError("SpecificFunction is not supported directly")

        json_dict = {
            "name": self.name,
            "function": self.function.__name__,
        }

        return json_dict


def simplified_function(
    func_class: Callable[[pybamm.Symbol | Numeric], pybamm.Symbol],
    child: pybamm.Symbol | Numeric,
) -> pybamm.Symbol:
    """
    Simplifications implemented before applying the function.
    Currently only implemented for one-child functions.
    """
    if isinstance(child, pybamm.Broadcast):
        # Move the function inside the broadcast
        # Apply recursively
        func_child_not_broad = pybamm.simplify_if_constant(
            simplified_function(func_class, child.orphans[0])
        )
        return child._unary_new_copy(func_child_not_broad)
    else:
        return pybamm.simplify_if_constant(func_class(child))


class Arcsinh(SpecificFunction):
    """Arcsinh function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.arcsinh, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.arcsinh
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.arcsinh(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.arcsinh(*children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol._function_diff()`."""
        return 1 / sqrt(children[0] ** 2 + 1)

    def _sympy_operator(self, child: SympyExpression) -> SympyExpression:
        """Override :meth:`pybamm.Function._sympy_operator`"""
        import sympy

        return sympy.asinh(child)


def arcsinh(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns arcsinh function of child."""
    return simplified_function(Arcsinh, child)


class Arcsinh2(Function):
    """
    Two-argument arcsinh function for arcsinh(a/b) that avoids division by zero
    by adding a small regularisation term to the denominator.

    Computes arcsinh(a / b_eff) where b_eff = sign(b) * hypot(b, eps).
    Note: the sign(b) function treats sign(0) as 1 for numerical stability.

    Parameters
    ----------
    a : pybamm.Symbol or float
        The numerator argument
    b : pybamm.Symbol or float
        The denominator argument
    eps : float, optional
        Small regularisation parameter. Defaults to
        pybamm.settings.tolerances["reg_arcsinh2"]

    Returns
    -------
    pybamm.Symbol
        The regularised arcsinh(a/b) value
    """

    __slots__ = ("eps",)

    # a and b are Symbol operands carried via children (Function base); eps is emitted.
    _serialise_derived_params = frozenset({"a", "b"})

    def __init__(
        self,
        a: pybamm.Symbol,
        b: pybamm.Symbol,
        eps: float | None = None,
    ):
        if eps is None:
            eps = pybamm.settings.tolerances["reg_arcsinh2"]
        self.eps: float = eps
        super().__init__(self._arcsinh2_evaluate, a, b, name="arcsinh2")

    @staticmethod
    def _arcsinh2_evaluate(a: Any, b: Any, eps: float) -> Any:
        """Evaluate arcsinh2.

        Computes arcsinh(a/b) with regularization to avoid division by zero.
        Uses arcsinh(a / b_eff) where b_eff = sign(b) * hypot(b, eps).
        This formula has the correct derivative 1/b_eff at a=0.

        Works with both numpy arrays and JAX traced arrays.
        """
        # Use jax.numpy when tracing JAX arrays, otherwise numpy
        if pybamm.has_jax():
            import jax.numpy as jnp

            if isinstance(a, jnp.ndarray) or isinstance(b, jnp.ndarray):
                sign_b = jnp.where(b >= 0, 1.0, -1.0)
                b_eff = sign_b * jnp.sqrt(b**2 + eps**2)
                return jnp.arcsinh(a / b_eff)
        # sign(b) but treat sign(0) as non-zero
        sign_b = np.where(b >= 0, 1.0, -1.0)
        b_eff = sign_b * np.hypot(b, eps)
        return np.arcsinh(a / b_eff)

    def _function_evaluate(self, evaluated_children: list[ChildValue]) -> Any:
        """See :meth:`pybamm.Function._function_evaluate()`."""
        return self._arcsinh2_evaluate(
            evaluated_children[0], evaluated_children[1], self.eps
        )

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """
        Derivative with respect to child number 'idx'.

        For f(a, b) = arcsinh(a / b_eff) where b_eff = sign(b) * hypot(b, eps):

        df/da = sign(b) / hypot(a, hypot(b, eps))
        df/db = -a * |b| / (hypot(a, hypot(b, eps)) * hypot(b, eps)^2)

        Note: sign(b) = 1 when b >= 0.
        """
        a, b = children
        b_eff = pybamm.hypot(b, self.eps)  # |b_eff| = hypot(b, eps), always positive
        h = pybamm.hypot(a, b_eff)

        # sign(b) but treat sign(0) as non-zero
        sign_b = 2 * (b >= 0) - 1

        if idx == 0:
            # df/da = sign(b) / hypot(a, |b_eff|)
            return sign_b / h
        elif idx == 1:
            # df/db = -a * |b| / (h * |b_eff|^2)
            return -a * abs(b) / (h * b_eff**2)
        else:
            raise IndexError("Arcsinh2 only has two children (a, b)")

    def _function_new_copy(
        self, children: list[pybamm.Symbol], perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_new_copy()`"""
        return Arcsinh2(*children, eps=self.eps)

    def _casadi_evaluate(self, *converted_children: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.Function._casadi_evaluate()`."""
        a, b = converted_children
        sign_b = 2 * (b >= 0) - 1
        b_eff = sign_b * casadi.hypot(b, self.eps)
        return casadi.arcsinh(a / b_eff)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        a, b = children
        zero = graph.scalar(0.0)
        one = graph.scalar(1.0)
        two = graph.scalar(2.0)
        eps = graph.scalar(self.eps)
        # sign(b) with sign(0) = 1; equal_heaviside(0, b) is 1 when b >= 0
        b_ge_zero = graph.equal_heaviside(zero, b)
        sign_b = graph.sub(graph.mul(two, b_ge_zero), one)
        b_eff = graph.mul(sign_b, graph.hypot(b, eps))
        return graph.arcsinh(graph.div(a, b_eff))

    def _sympy_operator(self, *children: SympyExpression) -> SympyExpression:
        """Convert to SymPy expression."""
        import sympy

        a, b = children
        # sign(b) but treat sign(0) as non-zero
        sign_b = sympy.Piecewise((1, b >= 0), (-1, True))
        b_eff = sign_b * sympy.sqrt(b**2 + self.eps**2)
        return sympy.asinh(a / b_eff)

    def to_json(self) -> dict[str, Any]:
        """Method to serialise a Arcsinh2 object into JSON."""
        return {
            "name": self.name,
            "function": "arcsinh2",
            "eps": self.eps,
        }

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """Reconstruct a Arcsinh2 instance from JSON."""
        instance = cls.__new__(cls)
        instance.eps = snippet.get("eps", pybamm.settings.tolerances["reg_arcsinh2"])
        # The parent Function.__init__ will be called with children from snippet
        super(Arcsinh2, instance).__init__(
            instance._arcsinh2_evaluate,
            *snippet["children"],
            name="arcsinh2",
        )
        return instance


def arcsinh2(
    a: pybamm.Symbol | float,
    b: pybamm.Symbol | float,
    eps: float | None = None,
) -> pybamm.Symbol:
    """
    Two-argument arcsinh function for arcsinh(a/b) that avoids division by zero
    by adding a small regularisation term to the denominator.

    Computes arcsinh(a / b_eff), where b_eff = sign(b) * hypot(b, eps).

    Parameters
    ----------
    a : pybamm.Symbol or float
        The numerator argument
    b : pybamm.Symbol or float
        The denominator argument
    eps : float, optional
        Small regularisation parameter. Defaults to
        pybamm.settings.tolerances["reg_arcsinh2"]

    Returns
    -------
    pybamm.Symbol
        The regularised arcsinh(a/b) value
    """
    # Convert scalars to pybamm types
    a = pybamm.convert_to_symbol(a)
    b = pybamm.convert_to_symbol(b)
    return Arcsinh2(a, b, eps=eps)


class Arctan(SpecificFunction):
    """Arctan function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.arctan, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.arctan
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.arctan(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.arctan(*children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_diff()`."""
        return 1 / (children[0] ** 2 + 1)

    def _sympy_operator(self, child: SympyExpression) -> SympyExpression:
        """Override :meth:`pybamm.Function._sympy_operator`"""
        import sympy

        return sympy.atan(child)


def arctan(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns hyperbolic tan function of child."""
    return simplified_function(Arctan, child)


class Cos(SpecificFunction):
    """Cosine function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.cos, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.cos
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.cos(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.cos(*children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol._function_diff()`."""
        return -sin(children[0])


def cos(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns cosine function of child."""
    return simplified_function(Cos, child)


class Cosh(SpecificFunction):
    """Hyberbolic cosine function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.cosh, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.cosh
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.cosh(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.cosh(*children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_diff()`."""
        return sinh(children[0])


def cosh(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns hyperbolic cosine function of child."""
    return simplified_function(Cosh, child)


class Erf(SpecificFunction):
    """Error function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        from scipy import special

        super().__init__(special.erf, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        from scipy import special

        snippet["function"] = special.erf
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.erf(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.erf(*children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_diff()`."""
        return 2 / np.sqrt(np.pi) * exp(-(children[0] ** 2))


def erf(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns error function of child."""
    return simplified_function(Erf, child)


def erfc(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns complementary error function of child."""
    return 1 - simplified_function(Erf, child)


class Exp(SpecificFunction):
    """Exponential function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.exp, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.exp
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.exp(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.exp(*children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_diff()`."""
        return exp(children[0])


def exp(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns exponential function of child."""
    return simplified_function(Exp, child)


class Log(SpecificFunction):
    """Logarithmic function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.log, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.log
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.log(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.log(*children)

    def _function_evaluate(self, evaluated_children: list[ChildValue]) -> Any:
        # don't raise RuntimeWarning for NaNs
        with np.errstate(invalid="ignore"):
            return np.log(*evaluated_children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_diff()`."""
        return 1 / children[0]


def log(child: pybamm.Symbol | Numeric, base: str | int = "e") -> pybamm.Symbol:
    """Returns logarithmic function of child (any base, default 'e')."""
    log_child = simplified_function(Log, child)
    if base == "e":
        return log_child
    else:
        return log_child / np.log(base)


def log10(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns logarithmic function of child, with base 10."""
    return log(child, base=10)


class _ScalarReduction(SpecificFunction):
    """
    Parent class for functions that reduce their child to a single value, so the
    result has no domains.
    """

    __slots__ = ()

    def _combine_children_domains(
        self, children: Sequence[pybamm.Symbol]
    ) -> dict[str, Any]:
        """See :meth:`pybamm.Symbol._combine_children_domains()`"""
        return _EMPTY_DOMAINS

    def _evaluates_on_edges(self, dimension: str) -> bool:
        """See :meth:`pybamm.Symbol._evaluates_on_edges()`"""
        return False

    def _evaluate_for_shape(self) -> ChildValue:
        """See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`"""
        return np.full((1, 1), np.nan)


class Max(_ScalarReduction):
    """Max function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.max, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.max
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.mmax(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.max_reduce(*children)


def max(child: pybamm.Symbol) -> pybamm.Symbol:
    """
    Returns max function of child. Not to be confused with :meth:`pybamm.maximum`, which
    returns the larger of two objects.
    """
    return pybamm.simplify_if_constant(Max(child))


class Min(_ScalarReduction):
    """Min function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.min, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.min
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.mmin(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.min_reduce(*children)


def min(child: pybamm.Symbol) -> pybamm.Symbol:
    """
    Returns min function of child. Not to be confused with :meth:`pybamm.minimum`, which
    returns the smaller of two objects.
    """
    return pybamm.simplify_if_constant(Min(child))


def sech(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns hyperbolic sec function of child."""
    return 1 / simplified_function(Cosh, child)


class Sin(SpecificFunction):
    """Sine function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.sin, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.sin
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.sin(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.sin(*children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_diff()`."""
        return cos(children[0])


def sin(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns sine function of child."""
    return simplified_function(Sin, child)


class Sinh(SpecificFunction):
    """Hyperbolic sine function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.sinh, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.sinh
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.sinh(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.sinh(*children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_diff()`."""
        return cosh(children[0])


def sinh(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns hyperbolic sine function of child."""
    return simplified_function(Sinh, child)


class Sqrt(SpecificFunction):
    """Square root function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.sqrt, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.sqrt
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.sqrt(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.sqrt(*children)

    def _function_evaluate(self, evaluated_children: list[ChildValue]) -> Any:
        # don't raise RuntimeWarning for NaNs
        with np.errstate(invalid="ignore"):
            return np.sqrt(*evaluated_children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_diff()`."""
        return 1 / (2 * sqrt(children[0]))


def sqrt(child: pybamm.Symbol | Numeric) -> pybamm.Symbol:
    """Returns square root function of child."""
    return simplified_function(Sqrt, child)


class RegPower(Function):
    """
    Regularised power: |x|^a * sign(x) with finite derivative at x=0.

    Approximates |x|^a * sign(x) using:
        y = x * (x^2 + delta^2)^((a-1)/2)

    When scale is set:
        y = (x/scale) * ((x/scale)^2 + delta^2)^((a-1)/2) * scale^a

    Behavior:
    - For |x| >> delta: returns |x|^a * sign(x)
    - For |x| << delta: returns x * delta^(a-1) (linear)
    - Smooth transition in between

    This is an anti-symmetric function: RegPower(-x, a) = -RegPower(x, a)

    Parameters
    ----------
    base : :class:`pybamm.Symbol`
        Base expression (x)
    exponent : :class:`pybamm.Symbol` or float
        Exponent expression (a)
    scale : :class:`pybamm.Symbol` or float, optional
        Scale factor for the input. Defaults to 1 (no scaling).

    References
    ----------
    .. [1] Modelica.Fluid.Utilities.regPow
    """

    __slots__ = ("delta",)

    # base, exponent, scale are Symbol operands carried via children; delta is emitted.
    _serialise_derived_params = frozenset({"base", "exponent", "scale"})

    def __init__(
        self,
        base: pybamm.Symbol | float,
        exponent: pybamm.Symbol | float,
        scale: pybamm.Symbol | float | None = None,
        delta: float | None = None,
    ):
        # Convert to symbols
        base = pybamm.convert_to_symbol(base)
        exponent = pybamm.convert_to_symbol(exponent)
        if scale is None:
            scale = pybamm.Scalar(1)
        else:
            scale = pybamm.convert_to_symbol(scale)

        if delta is None:
            delta = pybamm.settings.tolerances["reg_power"]
        self.delta: float = delta

        super().__init__(
            self._reg_power_evaluate, base, exponent, scale, name="reg_power"
        )

    def _reg_power_evaluate(self, base: Any, exponent: Any, scale: Any) -> Any:
        """Evaluate reg_power using numpy."""
        return self._decomposition(
            base, exponent, scale, _array_sqrt, lambda a, b: a**b, lambda v: v
        )

    def _decomposition(
        self,
        base: Any,
        exponent: Any,
        scale: Any,
        sqrt: Callable[[Any], Any],
        power: Callable[[Any, Any], Any],
        constant: Callable[[float], Any],
    ) -> Any:
        """``x * (x*x + delta^2)^((a-1)/2) * scale^a`` with ``x = base / scale``.

        Every backend evaluates this sequence of operations, given its own ``sqrt``,
        ``power(base, exponent)`` and ``constant(float)``. A literal ``a`` of 0.5 or 2
        takes its powers as square roots, so the backends agree bitwise. With
        ``delta == 0`` it is ``power(base, exponent)``. Each backend passes its own
        callables, so the values and the result are ``Any`` (C12).
        """
        if self.delta == 0:
            return power(base, exponent)
        x = base / scale
        inner = x * x + constant(self.delta * self.delta)
        literal = self.children[1]
        if isinstance(literal, pybamm.Scalar) and float(literal.value) == 0.5:
            return x / sqrt(sqrt(inner)) * sqrt(scale)
        if isinstance(literal, pybamm.Scalar) and float(literal.value) == 2.0:
            return x * sqrt(inner) * (scale * scale)
        inner_exponent = (exponent - constant(1.0)) * constant(0.5)
        return x * power(inner, inner_exponent) * power(scale, exponent)

    def _function_evaluate(self, evaluated_children: list[ChildValue]) -> Any:
        """See :meth:`pybamm.Function._function_evaluate()`."""
        return self._reg_power_evaluate(*evaluated_children)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        base, exponent, scale = children
        return self._decomposition(
            base, exponent, scale, graph.sqrt, graph.pow, graph.scalar
        )

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """
        Derivative with respect to child number 'idx'.

        Children are: [base, exponent, scale]
        """
        base, exponent, scale = children
        delta = self.delta

        if delta == 0:
            # Partials of the ``base ** exponent`` fallback
            if idx == 0:
                return exponent * base ** (exponent - 1)
            if idx == 1:
                return base**exponent * pybamm.log(base)
            if idx == 2:
                return pybamm.Scalar(0)

        x = base / scale
        x2_d2 = x**2 + delta**2
        scale_factor = scale**exponent

        if idx == 0:
            # Derivative w.r.t. base
            # d/dx [x * (x^2 + d^2)^((a-1)/2)] = (x^2 + d^2)^((a-3)/2) * (a*x^2 + d^2)
            dreg_dx = (x2_d2 ** ((exponent - 3) / 2)) * (exponent * x**2 + delta**2)
            # Chain rule: d/d(base) = dreg_dx * (1/scale) * scale^a = dreg_dx * scale^(a-1)
            return dreg_dx * (scale ** (exponent - 1))
        elif idx == 1:
            # Derivative w.r.t. exponent
            reg_val = x * (x2_d2 ** ((exponent - 1) / 2)) * scale_factor
            # d/da = reg_val * (log(x^2 + d^2) / 2 + log(scale))
            return reg_val * (pybamm.log(x2_d2) / 2 + pybamm.log(scale))
        elif idx == 2:
            # Derivative w.r.t. scale
            # y = x * (x^2 + d^2)^((a-1)/2) * scale^a, where x = base/scale
            # Using quotient rule and chain rule:
            # dy/dscale = -base/scale^2 * (x^2+d^2)^((a-3)/2) * (a*x^2 + d^2) * scale^a
            #           + x * (x^2+d^2)^((a-1)/2) * a * scale^(a-1)
            # Simplified:
            reg_val = x * (x2_d2 ** ((exponent - 1) / 2)) * scale_factor
            dreg_dx = (x2_d2 ** ((exponent - 3) / 2)) * (exponent * x**2 + delta**2)
            # dy/dscale = reg_val * a / scale - dreg_dx * x * scale^(a-1)
            #           = reg_val * a / scale - dreg_dx * base / scale * scale^(a-1) / scale
            #           = (reg_val * a - base * dreg_dx * scale^(a-1)) / scale
            return (
                reg_val * exponent - base * dreg_dx * (scale ** (exponent - 1))
            ) / scale
        else:
            raise IndexError("RegPower has three children (base, exponent, scale)")

    def _function_jac(self, children_jacs: Sequence[pybamm.Symbol]) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_jac()`."""
        if self.delta == 0:
            return super()._function_jac(children_jacs)
        children = self.orphans
        base, exponent, scale = children
        delta = self.delta

        x = base / scale
        x2_d2 = x**2 + delta**2
        scale_factor = scale**exponent

        jacobian = None

        # Base Jacobian
        if not base.evaluates_to_constant_number():
            dreg_dx = (x2_d2 ** ((exponent - 3) / 2)) * (exponent * x**2 + delta**2)
            dreg_dbase = dreg_dx * (scale ** (exponent - 1))
            jac_term = dreg_dbase * children_jacs[0]
            jac_term = jac_term.without_domains()
            jacobian = jac_term

        # Exponent Jacobian
        if not exponent.evaluates_to_constant_number():
            reg_val = x * (x2_d2 ** ((exponent - 1) / 2)) * scale_factor
            dreg_da = reg_val * (pybamm.log(x2_d2) / 2 + pybamm.log(scale))
            jac_term = dreg_da * children_jacs[1]
            jac_term = jac_term.without_domains()
            if jacobian is None:
                jacobian = jac_term
            else:
                jacobian += jac_term

        # Scale Jacobian
        if not scale.evaluates_to_constant_number():
            reg_val = x * (x2_d2 ** ((exponent - 1) / 2)) * scale_factor
            dreg_dx = (x2_d2 ** ((exponent - 3) / 2)) * (exponent * x**2 + delta**2)
            dreg_dscale = (
                reg_val * exponent - base * dreg_dx * (scale ** (exponent - 1))
            ) / scale
            jac_term = dreg_dscale * children_jacs[2]
            jac_term = jac_term.without_domains()
            if jacobian is None:
                jacobian = jac_term
            else:
                jacobian += jac_term

        if jacobian is None:
            jacobian = pybamm.Scalar(0)

        return jacobian

    def _function_new_copy(
        self, children: list[pybamm.Symbol], perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_new_copy()`"""
        base, exponent, scale = children
        new_function = RegPower(base, exponent, scale=scale, delta=self.delta)
        if perform_simplifications:
            return pybamm.simplify_if_constant(new_function)
        return new_function

    def _casadi_evaluate(self, *converted_children: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.Function._casadi_evaluate()`."""
        base, exponent, scale = converted_children
        return self._decomposition(
            base, exponent, scale, casadi.sqrt, casadi.power, lambda v: v
        )

    def _sympy_operator(self, *children: SympyExpression) -> SympyExpression:
        """Convert to SymPy expression."""
        import sympy

        base, exponent, scale = children
        x = base / scale
        x2_d2 = x**2 + self.delta**2
        return x * sympy.Pow(x2_d2, (exponent - 1) / 2) * sympy.Pow(scale, exponent)

    def __str__(self) -> str:
        """See :meth:`pybamm.Symbol.__str__()`."""
        base, exponent, scale = self._children
        return f"reg_power({base!s}, {exponent!s}, scale={scale!s})"

    def to_json(self) -> dict[str, Any]:
        """Method to serialise a RegPower object into JSON."""
        return {
            "name": self.name,
            "function": "reg_power",
            "delta": self.delta,
        }

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """Reconstruct a RegPower instance from JSON."""
        instance = cls.__new__(cls)
        instance.delta = snippet.get("delta", pybamm.settings.tolerances["reg_power"])
        super(RegPower, instance).__init__(
            instance._reg_power_evaluate,
            *snippet["children"],
            name="reg_power",
        )
        return instance


def reg_power(
    base: pybamm.Symbol | float,
    exponent: pybamm.Symbol | float,
    scale: pybamm.Symbol | float | None = None,
) -> pybamm.Symbol:
    """
    Regularised power: |x|^a * sign(x) with finite derivative at x=0.

    Convenience function that creates a :class:`RegPower` node.

    Parameters
    ----------
    base : :class:`pybamm.Symbol` or float
        Input expression (x)
    exponent : float
        Power exponent (must be > 0)
    scale : float, optional
        Scale factor for the input. Defaults to 1 (no scaling).

    Returns
    -------
    :class:`RegPower`
        Regularised power node

    References
    ----------
    .. [1] Modelica.Fluid.Utilities.regPow
    """
    return pybamm.simplify_if_constant(RegPower(base, exponent, scale=scale))


class Tanh(SpecificFunction):
    """Hyperbolic tan function."""

    __slots__ = ()

    def __init__(self, child: pybamm.Symbol | Numeric) -> None:
        super().__init__(np.tanh, child)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.SpecificFunction._from_json()`."""
        snippet["function"] = np.tanh
        instance = super()._from_json(snippet)
        return instance

    def _casadi_evaluate(self, child: casadi.MX) -> casadi.MX:
        """See :meth:`pybamm.SpecificFunction._casadi_evaluate()`."""
        return casadi.tanh(child)

    def _rust_node(
        self, graph: pybamm.rust.ExprGraph, *children: pybamm.rust.Expr
    ) -> pybamm.rust.Expr:
        """See :meth:`pybamm.Function._rust_node()`."""
        return graph.tanh(*children)

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: int
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Function._function_diff()`."""
        return sech(children[0]) ** 2


def tanh(child: pybamm.Symbol) -> pybamm.Symbol:
    """Returns hyperbolic tan function of child."""
    return simplified_function(Tanh, child)


def normal_pdf(
    x: pybamm.Symbol, mu: pybamm.Symbol | float, sigma: pybamm.Symbol | float
) -> pybamm.Symbol:
    """
    Returns the normal probability density function at x.

    Parameters
    ----------
    x : pybamm.Symbol
        The value at which to evaluate the normal distribution
    mu : pybamm.Symbol or float
        The mean of the normal distribution
    sigma : pybamm.Symbol or float
        The standard deviation of the normal distribution

    Returns
    -------
    pybamm.Symbol
        The value of the normal distribution at x
    """
    return 1 / (np.sqrt(2 * np.pi) * sigma) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def normal_cdf(
    x: pybamm.Symbol, mu: pybamm.Symbol | float, sigma: pybamm.Symbol | float
) -> pybamm.Symbol:
    """
    Returns the normal cumulative distribution function at x.

    Parameters
    ----------
    x : pybamm.Symbol
        The value at which to evaluate the normal distribution
    mu : pybamm.Symbol or float
        The mean of the normal distribution
    sigma : pybamm.Symbol or float
        The standard deviation of the normal distribution

    Returns
    -------
    pybamm.Symbol
        The value of the normal distribution at x
    """
    from scipy import special

    return 0.5 * (1 + special.erf((x - mu) / (sigma * np.sqrt(2))))
