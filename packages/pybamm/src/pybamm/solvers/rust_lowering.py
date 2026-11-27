"""The one Rust graph of a discretised model, and everything compiled on it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

import pybamm

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from pybamm.rust import CompiledFunction, CompiledModel, Expr


def rust_input_parameter_widths(model: pybamm.BaseModel) -> dict[str, int]:
    """Map each input parameter name to its packed width for the Rust backend."""
    return {ip.name: ip._expected_size or 1 for ip in model.input_parameters}


# CasADi's error for a conversion without y_dot, raised alike on the Rust backend
_Y_DOT_REQUIRED = (
    "Must provide a 'y_dot' for converting state vectors differentiated "
    "in time, e.g. by `symbol.diff(pybamm.t)`"
)


def _reject_y_dot(function: CompiledFunction) -> None:
    """Refuse a compiled function that reads the state derivatives, ``y_dot``.

    Raises
    ------
    :class:`pybamm.ModelError`
        If ``function`` reads ``y_dot``, as the CasADi conversion does without it.
    """
    if function.uses_y_dot:
        raise pybamm.ModelError(_Y_DOT_REQUIRED)


def _reject_y_dot_symbol(symbol: pybamm.Symbol) -> None:
    """Refuse a solver output reading ``y_dot`` with CasADi's error.

    The compiled model would refuse it too, but with a message of its own.

    Raises
    ------
    :class:`pybamm.ModelError`
        If ``symbol`` contains a time derivative of a state.
    """
    if symbol.has_symbol_of_classes(pybamm.StateVectorDot):
        raise pybamm.ModelError(_Y_DOT_REQUIRED)


def _flat_size(symbol: pybamm.Symbol) -> int:
    """The number of values ``symbol`` evaluates to, from a shape-only walk.

    ``Symbol.shape`` would evaluate the whole expression numerically.
    """
    return int(np.prod(np.shape(symbol.evaluate_for_shape())))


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


class RustModelLowering:
    """The Rust graph of one discretised model, and the functions compiled on it.

    Its ``CompiledModel`` and its standalone functions share one memo of lowered
    symbols, so each symbol is lowered once. The graph registers the model's inputs
    when it is made, and no others.

    Parameters
    ----------
    model : :class:`pybamm.BaseModel`
        The discretised model.
    input_names : iterable of str
        Input parameter names, in the order the inputs are stacked.
    """

    def __init__(self, model: pybamm.BaseModel, input_names: Iterable[str]):
        from pybamm.rust import ExprGraph

        self.model = model
        self.input_name_order = list(input_names)
        self.graph = ExprGraph()
        widths = rust_input_parameter_widths(model)
        # Registered before any lowering, so graph input indices follow this order
        for name in self.input_name_order:
            self.graph.input_parameter(name, widths.get(name, 1))
        self._symbols = _LoweredSymbols(self.input_name_order)
        self._cache: dict = {}
        #: The ``CompiledModel`` of the last :meth:`compile_model`, or None.
        self.compiled: CompiledModel | None = None
        #: Flattened length of each output variable of :attr:`compiled`.
        self.output_lens: list[int] = []
        #: Names of the sensitivity inputs of :attr:`compiled`.
        self.sensitivity_names: list[str] = []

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
            lowering = cls(model, names)
            model._rust_lowering = lowering
        return lowering

    @staticmethod
    def current(model: pybamm.BaseModel) -> RustModelLowering | None:
        """The lowering :meth:`of` last made for ``model``, or None."""
        return getattr(model, "_rust_lowering", None)

    @property
    def n_inputs(self) -> int:
        """Packed width of the inputs, as stacked in :attr:`input_name_order`."""
        return self.graph.n_inputs()

    @property
    def n_states(self) -> int:
        """The model's number of states."""
        return self.model.len_rhs_and_alg

    def lower(self, symbol: pybamm.Symbol) -> Expr:
        """Lower one symbol into this graph, reusing already-lowered subtrees.

        Raises
        ------
        :class:`pybamm.SolverError`
            If ``symbol`` reads an input parameter the graph does not register.
        """
        return symbol.to_rust(self.graph, self._symbols)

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
    ) -> CompiledFunction:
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
        :class:`pybamm.rust.CompiledFunction`

        Raises
        ------
        :class:`pybamm.ModelError`
            If it reads the state derivatives, ``y_dot``.
        """
        function = self.graph.compile(
            self.lower(symbol),
            name=name,
            n_states=self.n_states if n_states is None else n_states,
        )
        _reject_y_dot(function)
        return function

    def outputs_function(
        self, symbols: dict[str, pybamm.Symbol], *, n_states: int | None = None
    ) -> CompiledFunction:
        """Compile named ``symbols`` on this graph into one function of their rows.

        Raises
        ------
        :class:`pybamm.ModelError`
            If any of them reads the state derivatives, ``y_dot``.
        """
        function = self.graph.compile_outputs(
            {name: self.lower(symbol) for name, symbol in symbols.items()},
            n_states=self.n_states if n_states is None else n_states,
        )
        _reject_y_dot(function)
        return function

    def compile_model(
        self,
        *,
        sensitivities: Iterable[str] | None = None,
        output_variables: Iterable[str] = (),
        time_integral_vars: dict[str, pybamm.ProcessedVariableTimeIntegral]
        | None = None,
        upsampling: tuple[str, pybamm.Symbol] | None = None,
        allow_y_dot_events: bool = True,
    ) -> CompiledModel:
        """Compile the model's ``CompiledModel``, kept as :attr:`compiled`.

        It holds the residual, the algebraic block of a DAE, the termination events
        and the ``df/dp`` of ``sensitivities``, plus any output variables and
        upsampling output. :attr:`compiled`, :attr:`output_lens` and
        :attr:`sensitivity_names` change only once it has compiled.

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
        :class:`pybamm.rust.CompiledModel`

        Raises
        ------
        :class:`pybamm.SolverError`
            If a sensitivity is not an input, an output variable is a tensor field,
            or the upsampling output or a termination event is not scalar.
        :class:`pybamm.ModelError`
            If an output, the upsampling output or, unless ``allow_y_dot_events``,
            a termination event reads the state derivatives, ``y_dot``.
        """
        from pybamm.rust import CompiledModel

        residual = self.lower(residual_symbol(self.model))
        algebraic_expr, algebraic_indices = self._lower_algebraic_block()
        sensitivity_names = list(sensitivities or [])
        sens_param_indices = self._sensitivity_indices(sensitivity_names)
        output_exprs, output_lens = self._lower_outputs(
            output_variables, time_integral_vars or {}
        )
        upsampling_expr = (
            None if upsampling is None else self._lower_upsampling(*upsampling)
        )
        event_exprs = self._lower_termination_events(allow_y_dot_events)
        data, indptr, indices = self._mass_matrix_csr()
        compiled = CompiledModel.from_expr(
            self.graph,
            residual,
            data,
            indptr,
            indices,
            n_inputs=self.n_inputs,
            sens_param_indices=sens_param_indices,
            output_exprs=output_exprs,
            algebraic_expr=algebraic_expr,
            algebraic_variable_indices=algebraic_indices,
            event_exprs=event_exprs,
            upsampling_expr=upsampling_expr,
        )
        self.compiled = compiled
        self.output_lens = output_lens
        self.sensitivity_names = sensitivity_names
        return compiled

    def bind_evaluators(self, *, rhs_jacobian: bool = True) -> None:
        """Set the model's generic ``*_eval`` functions to views of :attr:`compiled`.

        The right-hand side is the residual's first ``len_rhs`` rows.

        Parameters
        ----------
        rhs_jacobian : bool, optional
            Whether to serve ``jac_rhs_eval``. Default is True.
        """
        from pybamm.solvers.rust_evaluator import RustEvaluator

        if self.compiled is None:
            raise pybamm.SolverError(
                "Cannot bind evaluators before compile_model() has run"
            )
        model, compiled = self.model, self.compiled
        residual, jacobian = compiled.rhs, compiled.jacobian
        use_jacobian = model.use_jacobian
        # An ODE's residual is its right-hand side, so needs no row selection
        rows = None if model.len_alg == 0 else slice(0, model.len_rhs)

        model.rhs_eval = RustEvaluator(residual, "func", rows=rows)
        model.jac_rhs_eval = (
            RustEvaluator(residual, "jac", rows=rows, jacobian=jacobian)
            if rhs_jacobian and use_jacobian
            else None
        )
        model.rhs_algebraic_eval = RustEvaluator(residual, "func")
        model.jac_rhs_algebraic_eval = (
            RustEvaluator(residual, "jac", jacobian=jacobian) if use_jacobian else None
        )
        algebraic = compiled.algebraic_residual
        model.algebraic_eval = (
            None if algebraic is None else RustEvaluator(algebraic, "func")
        )
        model.jac_algebraic_eval = (
            RustEvaluator(algebraic, "jac")
            if algebraic is not None and use_jacobian
            else None
        )
        model.terminate_events_eval = [
            RustEvaluator(event, "func") for event in compiled.events
        ]
        # Nothing reads these for a Rust model: its solvers take the CompiledModel
        model.jac_rhs_action_eval = model.jacp_rhs_eval = None
        model.jac_algebraic_action_eval = model.jacp_algebraic_eval = None
        model.jac_rhs_algebraic_action_eval = model.jacp_rhs_algebraic_eval = None

    def _lower_algebraic_block(self) -> tuple[Expr | None, list[int]]:
        """Lower the algebraic sub-block a Newton initialisation solves."""
        model = self.model
        if model.len_alg == 0:
            return None, []
        expr = self.lower(model.concatenated_algebraic)
        return expr, list(range(model.len_rhs, model.len_rhs_and_alg))

    def _sensitivity_indices(self, sensitivity_names: list[str]) -> list[int]:
        """Map sensitivity names to graph input indices.

        Raises
        ------
        pybamm.SolverError
            If a name is not one of the inputs this lowering was built with.
        """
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
    ) -> tuple[list[Expr], list[int]]:
        """Lower the output variables, with their flattened component counts.

        Raises
        ------
        pybamm.SolverError
            If an output variable is a tensor field.
        pybamm.ModelError
            If an output variable reads the state derivatives, ``y_dot``.
        """
        exprs, lens = [], []
        for name in output_variables:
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
            _reject_y_dot_symbol(symbol)
            exprs.append(self.lower(symbol))
            lens.append(_flat_size(symbol))
        return exprs, lens

    def _lower_upsampling(self, name: str, symbol: pybamm.Symbol) -> Expr:
        """Lower ``symbol``, the upsampling output read from the variable ``name``.

        Raises
        ------
        pybamm.SolverError
            If ``symbol`` is not scalar.
        pybamm.ModelError
            If ``symbol`` reads the state derivatives, ``y_dot``.
        """
        if _flat_size(symbol) != 1:
            raise pybamm.SolverError(
                f"upsampling_tolerance needs a scalar variable, got '{name}'"
            )
        _reject_y_dot_symbol(symbol)
        return self.lower(symbol)

    def _lower_termination_events(self, allow_y_dot: bool) -> list[Expr]:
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
            # A shape-only walk: Symbol.shape would evaluate every event numerically
            shape = np.shape(event.expression.evaluate_for_shape())
            if np.prod(shape) != 1:
                raise pybamm.SolverError(
                    f"Termination event '{event.name}' has shape "
                    f"{shape}, but a root function must be scalar. "
                    "Reduce it with pybamm.min or pybamm.max."
                )
            if not allow_y_dot:
                _reject_y_dot_symbol(event.expression)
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
        mass = csr_matrix((0, 0)) if mass_matrix is None else mass_matrix.entries
        return (
            mass.data.astype(np.float64),
            mass.indptr.astype(np.int64),
            mass.indices.astype(np.int64),
        )
