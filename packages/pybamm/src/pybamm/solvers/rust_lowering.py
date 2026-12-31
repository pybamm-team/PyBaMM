"""The one Rust graph of a discretised model, and the functions compiled on it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, cast

import numpy as np
import numpy.typing as npt

import pybamm

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Protocol

    from typing_extensions import TypeVar

    from pybamm.rust import CompiledFunction, CompiledModel, Expr, ExprGraph

    _Graph_co = TypeVar("_Graph_co", covariant=True, bound=Any, default=ExprGraph)
    _Expr_co = TypeVar("_Expr_co", covariant=True, default=Expr)
    _Function_co = TypeVar("_Function_co", covariant=True, default=CompiledFunction)
    _Model_co = TypeVar("_Model_co", covariant=True, default=CompiledModel)

    class _GraphType(Protocol[_Graph_co, _Expr_co, _Function_co, _Model_co]):
        """Infer the extension's native types from its constructor and unbound methods."""

        LOWERING_API_VERSION: int

        def __call__(self) -> _Graph_co: ...
        def input_parameter(self, *args: Any, **kwargs: Any) -> _Expr_co: ...
        def compile(self, *args: Any, **kwargs: Any) -> _Function_co: ...
        def compile_outputs(self, *args: Any, **kwargs: Any) -> _Function_co: ...
        def compile_model(self, *args: Any, **kwargs: Any) -> _Model_co: ...

else:
    # Avoid importing native bindings for the type defaults at module load.
    from typing import TypeVar

    _Graph_co = TypeVar("_Graph_co", covariant=True)
    _Expr_co = TypeVar("_Expr_co", covariant=True)
    _Function_co = TypeVar("_Function_co", covariant=True)
    _Model_co = TypeVar("_Model_co", covariant=True)


def rust_input_parameter_widths(model: pybamm.BaseModel) -> dict[str, int]:
    """Map each input parameter name to its packed width for the Rust backend."""
    return {ip.name: ip._expected_size or 1 for ip in model.input_parameters}


# CasADi's error for a conversion without y_dot, raised alike on the Rust backend
_Y_DOT_REQUIRED = (
    "Must provide a 'y_dot' for converting state vectors differentiated "
    "in time, e.g. by `symbol.diff(pybamm.t)`"
)


def _reject_y_dot(symbol: pybamm.Symbol) -> None:
    """Refuse ``symbol`` if it reads the state derivatives, ``y_dot``.

    Raises
    ------
    :class:`pybamm.ModelError`
        If ``symbol`` contains a time derivative of a state, as the CasADi
        conversion does without ``y_dot``.
    """
    if symbol.has_symbol_of_classes(pybamm.StateVectorDot):
        raise pybamm.ModelError(_Y_DOT_REQUIRED)


def _shape(symbol: pybamm.Symbol) -> tuple[int, ...]:
    """The shape of ``symbol``, from a shape-only walk.

    ``Symbol.shape`` would evaluate the whole expression numerically.
    """
    return np.shape(symbol.evaluate_for_shape())


def residual_symbol(model: pybamm.BaseModel) -> pybamm.Symbol:
    """The solver's residual: the right-hand side, then any algebraic block."""
    if model.len_rhs == 0:
        return model.concatenated_algebraic
    if model.len_alg > 0:
        return pybamm.numpy_concatenation(
            model.concatenated_rhs, model.concatenated_algebraic
        )
    return model.concatenated_rhs


class _LoweredSymbols(dict):
    """A memo of lowered symbols, by symbol id, for a graph with fixed inputs.

    An input parameter lowered with it refuses to register a name outside
    :attr:`input_names` on its graph.

    Parameters
    ----------
    input_names : iterable of str
        The names of the graph's input parameters.
    """

    def __init__(self, input_names: Iterable[str]):
        super().__init__()
        self.input_names = frozenset(input_names)


class RustModelLowering(Generic[_Graph_co, _Expr_co, _Function_co, _Model_co]):
    """The Rust graph of one discretised model, and the functions compiled on it.

    Its ``CompiledModel`` and its standalone functions share one memo of lowered
    symbols, so each symbol is lowered once. The graph registers the model's inputs
    when it is made, and refuses any other.

    Parameters
    ----------
    model : :class:`pybamm.BaseModel`
        The discretised model.
    input_names : iterable of str
        Input names in packed order, normally the keys of the inputs dictionary.
    graph_type : type, optional
        Experimental. The extension's ``ExprGraph`` class, defaulting to
        :class:`pybamm.rust.ExprGraph`. Each lowering owns a fresh graph.

    Attributes
    ----------
    input_widths : dict of str to int
        Number of packed values per input, in graph registration order.
    """

    def __init__(
        self,
        model: pybamm.BaseModel,
        input_names: Iterable[str],
        *,
        graph_type: _GraphType[_Graph_co, _Expr_co, _Function_co, _Model_co]
        | None = None,
    ) -> None:
        from pybamm.rust import ExprGraph

        if graph_type is not None:
            version = getattr(graph_type, "LOWERING_API_VERSION", None)
            expected = ExprGraph.LOWERING_API_VERSION
            if version != expected:
                raise pybamm.ModelError(
                    f"Incompatible Rust lowering API (expected {expected}, got "
                    f"{version!r}). Rebuild the extension against this PyBaMM version."
                )

        self.model = model
        widths = rust_input_parameter_widths(model)
        self.input_name_order = list(input_names)
        self.input_widths = {
            name: widths.get(name, 1) for name in self.input_name_order
        }
        self.graph: _Graph_co = (
            cast(_Graph_co, ExprGraph()) if graph_type is None else graph_type()
        )
        for name, width in self.input_widths.items():
            self.graph.input_parameter(name, width)
        self._symbols = _LoweredSymbols(self.input_name_order)
        self._cache: dict = {}
        #: The model's ``CompiledModel``, from the last :meth:`compile_model`, or None.
        self.compiled: _Model_co | None = None

    @classmethod
    def of(
        cls, model: pybamm.BaseModel, input_names: Iterable[str]
    ) -> RustModelLowering:
        """The lowering of ``model``, made on first use.

        The model's lowering is replaced when the input names differ from its own,
        in which case its stacked inputs would mean something else.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            The discretised model.
        input_names : iterable of str
            Input parameter names, in the order the inputs are stacked.

        Returns
        -------
        :class:`RustModelLowering`
        """
        names = list(input_names)
        lowering = cls.current(model)
        if lowering is None or lowering.input_name_order != names:
            # Only the built-in graph is ever cached on the model.
            lowering = cast(RustModelLowering, cls(model, names))
            model._rust_lowering = lowering
        return lowering

    @staticmethod
    def current(model: pybamm.BaseModel) -> RustModelLowering | None:
        """The lowering :meth:`of` last made for ``model``, or None."""
        return getattr(model, "_rust_lowering", None)

    @property
    def n_states(self) -> int:
        """The model's number of states."""
        return self.model.len_rhs_and_alg

    def lower(self, symbol: pybamm.Symbol) -> _Expr_co:
        """Lower one symbol into this graph, reusing already-lowered subtrees.

        Raises
        ------
        :class:`pybamm.SolverError`
            If ``symbol`` reads an input parameter the graph does not register.
        """
        return cast(_Expr_co, symbol.to_rust(self.graph, self._symbols))

    def lowered(self, symbol: pybamm.Symbol) -> _Expr_co | None:
        """The node ``symbol`` was lowered to, or ``None`` if it has not been."""
        return self._symbols.get(symbol.id)

    def cached(self, key: Any, build: Callable[[], Any]) -> Any:
        """The value cached under ``key`` for this graph, built on first use."""
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def function(
        self,
        symbol: pybamm.Symbol,
        name: str,
        *,
        n_states: int | None = None,
    ) -> _Function_co:
        """Compile ``symbol`` on this graph, outside the ``CompiledModel``.

        Parameters
        ----------
        symbol : :class:`pybamm.Symbol`
            The expression to compile.
        name : str
            The compiled function's name.
        n_states : int, optional
            Length of the state vector it reads; the model's by default.

        Returns
        -------
        CompiledFunction
            The function type provided by the graph's extension.

        Raises
        ------
        :class:`pybamm.ModelError`
            If it reads the state derivatives, ``y_dot``.
        """
        _reject_y_dot(symbol)
        return self.graph.compile(
            self.lower(symbol),
            name=name,
            n_states=self.n_states if n_states is None else n_states,
        )

    def outputs_function(
        self, symbols: dict[str, pybamm.Symbol], *, n_states: int | None = None
    ) -> _Function_co:
        """Compile named ``symbols`` on this graph into one function of their rows.

        Raises
        ------
        :class:`pybamm.ModelError`
            If any of them reads the state derivatives, ``y_dot``.
        """
        for symbol in symbols.values():
            _reject_y_dot(symbol)
        return self.graph.compile_outputs(
            {name: self.lower(symbol) for name, symbol in symbols.items()},
            n_states=self.n_states if n_states is None else n_states,
        )

    def compile_model(
        self,
        *,
        sensitivities: Iterable[str] | None = None,
        output_variables: Iterable[str] = (),
        time_integral_vars: dict[str, pybamm.ProcessedVariableTimeIntegral]
        | None = None,
        upsampling: tuple[str, pybamm.Symbol] | None = None,
        allow_y_dot_events: bool = True,
    ) -> _Model_co:
        """Compile the model's ``CompiledModel``, kept as :attr:`compiled` once it has.

        It holds the residual, the algebraic block of a DAE, the termination events
        and the ``df/dp`` of ``sensitivities``, plus any output variables and
        upsampling output.

        Parameters
        ----------
        sensitivities : iterable of str, optional
            Inputs to differentiate with respect to.
        output_variables : iterable of str, optional
            Variables the solver evaluates itself.
        time_integral_vars : dict, optional
            The time integrals among ``output_variables``, which lower their
            ``sum_node``.
        upsampling : tuple, optional
            The upsampling variable's name and the expression it reads.
        allow_y_dot_events : bool, optional
            Whether termination events may read ``y_dot``. Default is True.

        Returns
        -------
        CompiledModel
            The model type provided by the graph's extension.

        Raises
        ------
        :class:`pybamm.SolverError`
            If a sensitivity is not an input, an output variable is a tensor field,
            or the upsampling output or a termination event is not scalar.
        :class:`pybamm.ModelError`
            If an output, the upsampling output or, unless ``allow_y_dot_events``,
            a termination event reads the state derivatives, ``y_dot``.
        """
        residual = self.lower(residual_symbol(self.model))
        algebraic_expr, algebraic_indices = self._lower_algebraic_block()
        sens_param_indices = self.sensitivity_indices(sensitivities or [])
        output_exprs = self._lower_outputs(output_variables, time_integral_vars or {})
        upsampling_expr = (
            None if upsampling is None else self._lower_upsampling(*upsampling)
        )
        event_exprs = self._lower_termination_events(allow_y_dot_events)
        data, indptr, indices = self._mass_matrix_csr()
        compiled = self.graph.compile_model(
            residual,
            data,
            indptr,
            indices,
            sens_param_indices=sens_param_indices,
            output_exprs=output_exprs,
            algebraic_expr=algebraic_expr,
            algebraic_variable_indices=algebraic_indices,
            event_exprs=event_exprs,
            upsampling_expr=upsampling_expr,
        )
        self.compiled = compiled
        return compiled

    def _lower_algebraic_block(self) -> tuple[_Expr_co | None, list[int]]:
        """Lower the algebraic sub-block a Newton initialisation solves."""
        model = self.model
        if model.len_alg == 0:
            return None, []
        expr = self.lower(model.concatenated_algebraic)
        return expr, list(range(model.len_rhs, model.len_rhs_and_alg))

    def sensitivity_indices(self, sensitivity_names: Iterable[str]) -> list[int]:
        """Map sensitivity names to graph input indices.

        Parameters
        ----------
        sensitivity_names : iterable of str
            Inputs to differentiate with respect to.

        Returns
        -------
        list of int
            The graph input index of each name, in order.

        Raises
        ------
        :class:`pybamm.SolverError`
            If a name is not one of the inputs this lowering was built with.
        """
        sensitivity_names = list(sensitivity_names)
        unknown = [
            name for name in sensitivity_names if name not in self.input_name_order
        ]
        if unknown:
            raise pybamm.SolverError(
                f"Sensitivities were requested for {unknown}, but the model's "
                f"inputs are {self.input_name_order}"
            )
        # Registration ordered the graph's inputs as the solver stacks them
        return [cast(int, self.graph.input_index(name)) for name in sensitivity_names]

    def _lower_outputs(
        self,
        output_variables: Iterable[str],
        time_integral_vars: dict[str, pybamm.ProcessedVariableTimeIntegral],
    ) -> list[_Expr_co]:
        """Lower the output variables.

        Raises
        ------
        pybamm.SolverError
            If an output variable is a tensor field.
        pybamm.ModelError
            If an output variable reads the state derivatives, ``y_dot``.
        """
        exprs = []
        for name in output_variables:
            symbol: pybamm.Symbol
            time_integral = time_integral_vars.get(name)
            if time_integral is not None:
                symbol = time_integral.sum_node
            else:
                symbol = self.model.get_processed_variable_or_event(name)
            if isinstance(symbol, pybamm.TensorField):
                raise pybamm.SolverError(
                    f"Output variable '{name}' is a tensor field, which cannot be "
                    "read back from a Solution. Request a scalar component with "
                    "pybamm.Component instead."
                )
            _reject_y_dot(symbol)
            exprs.append(self.lower(symbol))
        return exprs

    def _lower_upsampling(self, name: str, symbol: pybamm.Symbol) -> _Expr_co:
        """Lower ``symbol``, the upsampling output read from the variable ``name``.

        Raises
        ------
        pybamm.SolverError
            If ``symbol`` is not scalar.
        pybamm.ModelError
            If ``symbol`` reads the state derivatives, ``y_dot``.
        """
        if np.prod(_shape(symbol)) != 1:
            raise pybamm.SolverError(
                f"upsampling_tolerance needs a scalar variable, got '{name}'"
            )
        _reject_y_dot(symbol)
        return self.lower(symbol)

    def _lower_termination_events(self, allow_y_dot: bool) -> list[_Expr_co]:
        """Lower every termination event expression, for root-finding.

        Raises
        ------
        pybamm.SolverError
            If an event expression is not scalar.
        pybamm.ModelError
            If an event reads the state derivatives, ``y_dot``, and ``allow_y_dot``
            is False.
        """
        events = [
            event
            for event in self.model.events
            if event.event_type == pybamm.EventType.TERMINATION
        ]
        for event in events:
            shape = _shape(event.expression)
            if np.prod(shape) != 1:
                raise pybamm.SolverError(
                    f"Termination event '{event.name}' has shape "
                    f"{shape}, but a root function must be scalar. "
                    "Reduce it with pybamm.min or pybamm.max."
                )
            if not allow_y_dot:
                _reject_y_dot(event.expression)
        return [self.lower(event.expression) for event in events]

    def _mass_matrix_csr(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """The mass matrix as the ``(data, indptr, indices)`` CSR triple.

        A model without one, as discretisation leaves a model with no states, has
        the empty matrix.
        """
        from scipy.sparse import csr_matrix

        mass_matrix = self.model.mass_matrix
        mass = (
            csr_matrix((0, 0))
            if mass_matrix is None
            else csr_matrix(mass_matrix.entries)
        )
        return (
            mass.data.astype(np.float64),
            mass.indptr.astype(np.int64),
            mass.indices.astype(np.int64),
        )
