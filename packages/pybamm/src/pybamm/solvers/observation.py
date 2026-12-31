"""How a :class:`pybamm.Solution` reads its variables.

:func:`build_variable` reads each of a Solution's segments through its own model. A
*leaf*, one segment's compiled form of one variable, is cached for every solution of
the model: on a Rust model's lowering, or else in an :class:`ObserverCache`.

:class:`OutputAssembly` lays out the ``output_variables`` the solver computed itself.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING, Self

import casadi
import numpy as np
import numpy.typing as npt

import pybamm
from pybamm.solvers.base_processed_variable import BaseProcessedVariable
from pybamm.solvers.rust_lowering import RustModelLowering
from pybamm.solvers.variable_observer import (
    CasadiObserver,
    NativeObserver,
    SharedOutputLeaf,
    SharedOutputs,
    check_variable_in_solve,
    pack_sensitivity_dict,
)

if TYPE_CHECKING:
    from pybamm.rust import CompiledFunction
    from pybamm.solvers.variable_observer import NativeLeaf


class ObserverCache:
    """The CasADi leaves of one model's variables, keyed by variable name.

    A name is assumed to keep one expression for the model's lifetime. Each leaf is
    built for the input layout and solution options (such as ``compile`` and
    ``cse``) of the first solve that reads it, and later solves reuse it as is.
    """

    #: Built on demand and never pickled (see __getstate__)
    _chain_rules = None
    _serialised = None

    def __init__(self):
        # Key -> (leaf, time integral or None)
        self._casadi_leaves: dict[str, tuple] = {}

    def __getstate__(self):
        """The cache's state without its chain-rule functions, rebuilt on demand."""
        state = self.__dict__.copy()
        state.pop("_chain_rules", None)
        state.pop("_serialised", None)
        return state

    @property
    def chain_rules(self) -> dict:
        """Sensitivity chain rules keyed by expression and input layout."""
        if self._chain_rules is None:
            self._chain_rules = {}
        return self._chain_rules

    @property
    def serialised(self) -> dict[int, tuple]:
        """Serialised CasADi functions keyed by leaf identity."""
        if self._serialised is None:
            self._serialised = {}
        return self._serialised

    @classmethod
    def of(cls, model: pybamm.BaseModel) -> ObserverCache:
        """The cache of ``model``, created on first use."""
        if model._observer_cache is None:
            model._observer_cache = cls()
        return model._observer_cache

    def copy(self) -> Self:
        """A cache that starts with these leaves and grows independently."""
        new = type(self)()
        new._casadi_leaves = self._casadi_leaves.copy()
        new._chain_rules = self.chain_rules.copy()
        if self._serialised is not None:
            new._serialised = self._serialised.copy()
        return new

    def casadi_leaf(
        self,
        solution: pybamm.Solution,
        key: str,
        var_pybamm: pybamm.Symbol,
        inputs: dict,
        ys_shape: tuple[int, ...],
    ) -> tuple[casadi.Function, pybamm.ProcessedVariableTimeIntegral | None]:
        """One segment's CasADi leaf for ``var_pybamm``, converted on first use.

        Parameters
        ----------
        solution : :class:`pybamm.Solution`
            The solution being read, whose options the conversion uses.
        key : str
            The cache key: the variable name, or a vector field component's.
        var_pybamm : :class:`pybamm.Symbol`
            The variable's discretised expression.
        inputs : dict
            The segment's inputs, which fix the leaf's parameter layout.
        ys_shape : tuple of int
            The shape of the segment's states.

        Returns
        -------
        tuple
            The CasADi function, which evaluates a time integral's integrand,
            and the time integral, or None.
        """
        entry = self._casadi_leaves.get(key)
        if entry is None:
            casadi_fn, _, time_integral = solution._convert_to_casadi(
                var_pybamm, inputs, ys_shape
            )
            entry = (casadi_fn, time_integral)
            self._casadi_leaves[key] = entry
        return entry


def build_variable(solution: pybamm.Solution, name: str) -> BaseProcessedVariable:
    """The processed variable ``name`` of ``solution``, ready to evaluate.

    Parameters
    ----------
    solution : :class:`pybamm.Solution`
        The solution to read; each segment is read through its own model.
    name : str
        Variable name, as registered on the models.

    Returns
    -------
    :class:`pybamm.solvers.base_processed_variable.BaseProcessedVariable`
        Evaluable over every segment of ``solution``.
    """
    pybamm.logger.debug(f"Post-processing {name}")
    vars_pybamm = [
        model.get_processed_variable_or_event(name) for model in solution.all_models
    ]
    segments = _native_segments(solution)
    if segments is not None:
        return _build_native_variable(solution, name, vars_pybamm, segments)
    vars_casadi = [None] * len(solution.all_models)
    integrals = [None] * len(solution.all_models)
    chain_rules: list[dict] = []
    serialised_stores: list[dict] = []
    for i, (model, ys, inputs) in enumerate(
        zip(solution.all_models, solution.all_ys, solution.all_inputs, strict=True)
    ):
        var_pybamm = vars_pybamm[i]
        check_variable_in_solve(solution, name, var_pybamm)
        cache = ObserverCache.of(model)
        chain_rules.append(cache.chain_rules)
        serialised_stores.append(cache.serialised)
        if isinstance(var_pybamm, pybamm.VectorField):
            _check_vector_field(name, var_pybamm)
            vars_casadi[i] = [
                cache.casadi_leaf(
                    solution, f"{name}[{k}]", component, inputs, ys.shape
                )[0]
                for k, component in enumerate(var_pybamm.components)
            ]
        else:
            # The variable keeps its own expression; a time integral's leaf
            # evaluates its integrand
            vars_casadi[i], integrals[i] = cache.casadi_leaf(
                solution, name, var_pybamm, inputs, ys.shape
            )
    return pybamm.process_variable(
        name,
        vars_pybamm,
        CasadiObserver(vars_casadi, chain_rules, serialised_stores),
        solution,
        time_integral=_join_integrals(integrals, solution),
    )


def _join_integrals(integrals, solution):
    """Keep the first segment's initial condition and every segment's sample times."""
    if len(integrals) == 1 or not any(integrals):
        return integrals[0]
    combined = None
    end = None
    gaps = getattr(solution, "_gaps", None)
    for integral, times in zip(integrals, solution.all_ts, strict=True):
        if not len(times):
            continue
        if integral is None or (
            combined is not None and combined.method != integral.method
        ):
            raise pybamm.SolverError(
                "A joined variable must use the same kind of time integral in every segment."
            )
        if combined is None:
            combined = integral
        elif combined is not integral and combined.method == "discrete":
            start = times[0]
            # A join drops the later segment's repeated first point.
            if (
                gaps is not None
                and start > np.nextafter(end, np.inf)
                and (end, start) not in gaps
            ):
                start = end
            combined = combined._join_grid(integral, end, start)
        end = times[-1]
    return combined


def _check_vector_field(name: str, var_pybamm: pybamm.VectorField) -> None:
    """Reject a vector field that reads a time integral.

    Parameters
    ----------
    name : str
        The variable's name.
    var_pybamm : :class:`pybamm.VectorField`
        The variable's discretised expression.

    Raises
    ------
    NotImplementedError
        If a component of ``var_pybamm`` holds an ``ExplicitTimeIntegral`` or a
        ``DiscreteTimeSum``.
    """
    if var_pybamm.has_symbol_of_classes(
        (pybamm.ExplicitTimeIntegral, pybamm.DiscreteTimeSum)
    ):
        raise NotImplementedError(
            f"Cannot process variable '{name}': a vector field's components "
            "cannot hold a time integral."
        )


def build_variables(
    solution: pybamm.Solution, names: Sequence[str]
) -> dict[str, BaseProcessedVariable]:
    """The processed variables ``names`` of ``solution``, built as one set.

    On a natively read solution, non-time-integral variables share one tape per
    segment, so their common subexpressions are evaluated once.
    """
    segments = _native_segments(solution)
    if segments is None:
        return {name: build_variable(solution, name) for name in names}
    vars_pybamm = {
        name: [
            model.get_processed_variable_or_event(name) for model in solution.all_models
        ]
        for name in names
    }
    shared = [
        name
        for name in names
        if not any(
            isinstance(var, pybamm.VectorField)
            or segment.time_integral(name, var) is not None
            for var, segment in zip(vars_pybamm[name], segments, strict=True)
        )
    ]
    if len(shared) < 2:
        return {name: build_variable(solution, name) for name in names}
    variables = {
        name: build_variable(solution, name) for name in names if name not in shared
    }
    variables.update(_build_native_set(solution, shared, vars_pybamm, segments))
    return {name: variables[name] for name in names}


class _NativeSegment:
    """One segment's native leaves, compiled on its model's Rust graph.

    Each is cached by the expression it compiles as well as its name, as a name
    may come to mean another expression.

    Parameters
    ----------
    lowering : :class:`pybamm.solvers.rust_lowering.RustModelLowering`
        The lowering of the segment's model.
    n_states : int
        The number of states the segment's leaves read.
    """

    def __init__(self, lowering: RustModelLowering, n_states: int):
        self.lowering = lowering
        self.n_states = n_states

    def time_integral(
        self, name: str, var_pybamm: pybamm.Symbol
    ) -> pybamm.ProcessedVariableTimeIntegral | None:
        """The time integral ``var_pybamm`` reads, or None, found on first use."""
        return self.lowering.cached(
            ("time integral", name, var_pybamm.id, self.n_states),
            lambda: pybamm.ProcessedVariableTimeIntegral.from_pybamm_var(
                var_pybamm, self.n_states
            ),
        )

    def leaf(
        self, name: str, var_pybamm: pybamm.Symbol
    ) -> tuple[CompiledFunction, pybamm.ProcessedVariableTimeIntegral | None]:
        """The leaf of ``var_pybamm``, which evaluates a time integral's integrand,
        and the time integral, or None."""

        def build():
            time_integral = self.time_integral(name, var_pybamm)
            integrand = (
                var_pybamm if time_integral is None else time_integral.sum_node.child
            )
            leaf = self.lowering.function(integrand, name, n_states=self.n_states)
            return leaf, time_integral

        return self.lowering.cached(("leaf", name, var_pybamm.id, self.n_states), build)

    def shared_leaf(self, vars_pybamm: dict[str, pybamm.Symbol]) -> CompiledFunction:
        """One tape over a set of variables, compiled on first use."""
        return self.lowering.cached(
            (
                "set",
                tuple((name, var.id) for name, var in vars_pybamm.items()),
                self.n_states,
            ),
            lambda: self.lowering.outputs_function(vars_pybamm, n_states=self.n_states),
        )


def _native_segments(solution: pybamm.Solution) -> list[_NativeSegment] | None:
    """Each segment's native reader, when every segment's model is a Rust model."""
    models = solution.all_models
    if any(model.convert_to_format != "rust" for model in models):
        return None
    placeholder_states = _placeholder_states(solution)
    return [
        _NativeSegment(
            _lowering_for(model, inputs),
            ys.shape[0] if placeholder_states is None else placeholder_states[i],
        )
        for i, (model, ys, inputs) in enumerate(
            zip(models, solution.all_ys, solution.all_inputs, strict=True)
        )
    ]


def _lowering_for(model: pybamm.BaseModel, inputs: dict) -> RustModelLowering:
    """The lowering to read ``model`` through with ``inputs``.

    It is the model's own when it takes these inputs in any order, as leaves take
    their inputs by name, and one made for the model if it has none. Other inputs
    read through a lowering of their own, cached on the model's, which stays in
    place.
    """
    lowering = RustModelLowering.current(model)
    if lowering is None:
        return RustModelLowering.of(model, inputs)
    names = frozenset(inputs)
    if set(lowering.input_name_order) == names:
        return lowering
    return lowering.cached(
        ("lowering", names), lambda: RustModelLowering(model, inputs)
    )


def _placeholder_states(solution: pybamm.Solution) -> list[int] | None:
    """Each segment's state count when the solve stored no states, else None."""
    if not solution.variables_returned:
        return None
    return [model.len_rhs_and_alg for model in solution.all_models]


def _build_native_variable(
    solution: pybamm.Solution,
    name: str,
    vars_pybamm: list[pybamm.Symbol],
    segments: Sequence[_NativeSegment],
) -> BaseProcessedVariable:
    """A lazily evaluated variable whose leaves are native tapes."""
    integrals = [None] * len(segments)
    leaves: list[NativeLeaf | list[CompiledFunction]] = []
    for i, segment in enumerate(segments):
        var_pybamm = vars_pybamm[i]
        check_variable_in_solve(solution, name, var_pybamm)
        if isinstance(var_pybamm, pybamm.VectorField):
            _check_vector_field(name, var_pybamm)
            leaves.append(
                [
                    segment.leaf(f"{name}[{k}]", component)[0]
                    for k, component in enumerate(var_pybamm.components)
                ]
            )
        else:
            # The variable keeps its own expression; a time integral's leaf
            # evaluates its integrand
            leaf, integrals[i] = segment.leaf(name, var_pybamm)
            leaves.append(leaf)
    observer = NativeObserver(leaves, _placeholder_states(solution))
    return pybamm.process_variable(
        name,
        vars_pybamm,
        observer,
        solution,
        time_integral=_join_integrals(integrals, solution),
    )


def _build_native_set(
    solution: pybamm.Solution,
    names: Sequence[str],
    vars_pybamm: Mapping[str, list[pybamm.Symbol]],
    segments: Sequence[_NativeSegment],
) -> dict[str, BaseProcessedVariable]:
    """Lazily evaluated variables reading one shared native tape per segment."""
    shared_outputs = []
    for i, segment in enumerate(segments):
        for name in names:
            check_variable_in_solve(solution, name, vars_pybamm[name][i])
        function = segment.shared_leaf({name: vars_pybamm[name][i] for name in names})
        shared_outputs.append(SharedOutputs(function))
    placeholder_states = _placeholder_states(solution)
    return {
        name: pybamm.process_variable(
            name,
            vars_pybamm[name],
            NativeObserver(
                [SharedOutputLeaf(shared, name) for shared in shared_outputs],
                placeholder_states,
            ),
            solution,
        )
        for name in names
    }


class OutputAssembly:
    """The row layout of an ``output_variables`` payload, and its attachment.

    A solve run with ``output_variables`` propagates no state trajectory: the
    solver evaluates the requested variables itself and returns one row per
    non-zero of each variable's CasADi function (per value, for :meth:`dense`),
    in variable order, so a vector variable spans several consecutive rows.

    Parameters
    ----------
    names : list of str
        The output variables, in row order.
    casadi_fns : dict
        Map of name to the CasADi function ``f(t, y, p)`` the rows were
        evaluated by. Its non-zeros set the rows each variable owns.
    time_integrals : dict, optional
        Map of name to :class:`pybamm.ProcessedVariableTimeIntegral` for the
        outputs whose rows carry an integrand rather than the variable itself.
    """

    def __init__(
        self,
        names: Sequence[str],
        casadi_fns: Mapping[str, casadi.Function],
        *,
        time_integrals: Mapping[str, pybamm.ProcessedVariableTimeIntegral]
        | None = None,
    ):
        names = tuple(names)
        self._casadi_fns = {name: casadi_fns[name] for name in names}
        lens = []
        # name -> sparsity of the variables whose rows are sparse
        self._sparse = {}
        for name in names:
            sparsity = self._casadi_fns[name].sparsity_out(0)
            lens.append(sparsity.nnz())
            if sparsity.nnz() != sparsity.numel():
                self._sparse[name] = sparsity
        self._set_layout(names, lens, time_integrals)

    @classmethod
    def dense(
        cls,
        names: Sequence[str],
        lens: Sequence[int],
        *,
        time_integrals: Mapping[str, pybamm.ProcessedVariableTimeIntegral]
        | None = None,
    ) -> OutputAssembly:
        """The layout of a payload that carries every value of each variable."""
        assembly = cls.__new__(cls)
        assembly._casadi_fns = {}
        assembly._sparse = {}
        assembly._set_layout(tuple(names), lens, time_integrals)
        return assembly

    def _set_layout(self, names, lens, time_integrals) -> None:
        if len(names) != len(lens):
            raise pybamm.SolverError(
                f"Output layout mismatch: {len(names)} output variables but "
                f"{len(lens)} row lengths."
            )
        self._names = names
        self._time_integrals = dict(time_integrals or {})
        offsets = list(accumulate((int(length) for length in lens), initial=0))
        self._n_rows = offsets[-1]
        # One slice of payload rows per output variable
        self._rows = tuple(slice(start, end) for start, end in pairwise(offsets))

    @property
    def n_rows(self) -> int:
        """Rows in one time point of the payload."""
        return self._n_rows

    def attach(
        self,
        solution: pybamm.Solution,
        data: npt.ArrayLike,
        *,
        sensitivities: npt.ArrayLike | None = None,
        sensitivity_names: Sequence[str] = (),
        time_sensitivities: npt.NDArray[np.float64] | None = None,
    ) -> None:
        """Populate ``solution``'s variables from one outputs-only payload.

        Parameters
        ----------
        solution : :class:`pybamm.Solution`
            The solution to populate, built with ``variables_returned=True``.
        data : array-like
            Output trajectory of shape ``(n_t, n_rows)``, time-outer.
        sensitivities : array-like, optional
            Output sensitivities of shape ``(n_t, n_rows, n_p)``. Omit when the
            solve carried none, which leaves every variable's sensitivities empty
            rather than lazily recomputed: an outputs-only solve keeps no state
            to recompute them from.
        sensitivity_names : list of str, optional
            Sensitivity-parameter names, in ``sensitivities``' column order.
        time_sensitivities : numpy.ndarray, optional
            How the payload's first and last times move with the parameters,
            ``[dt_first/dp, dt_last/dp]`` of shape ``(2, n_p)``; a time integral's
            sensitivity includes the integrand's values there times these.

        Raises
        ------
        :class:`pybamm.SolverError`
            If the payload does not match this layout.

        Notes
        -----
        A discrete-sum variable whose discrete times are not all output times is
        attached, and raises a :class:`pybamm.SolverError` when read.
        """
        data = self._checked_rows(data)
        if sensitivities is not None:
            sensitivities = self._checked_sensitivities(
                sensitivities, data.shape[0], sensitivity_names
            )
        model = solution.all_models[0]
        for name, rows in zip(self._names, self._rows, strict=True):
            time_integral = self._time_integrals.get(name)
            entries = np.ascontiguousarray(data[:, rows])
            block = None if sensitivities is None else sensitivities[:, rows, :]
            sparsity = self._sparse.get(name)
            if sparsity is not None:
                # Scatter the returned structural nonzeros, and their sensitivities'
                # rows, to their flat indices; the rest are always zero
                dense = np.zeros((entries.shape[0], sparsity.numel()))
                dense[:, sparsity.find()] = entries
                entries = dense
                if block is not None:
                    dense = np.zeros((block.shape[0], sparsity.numel(), block.shape[2]))
                    dense[:, sparsity.find(), :] = block
                    block = dense
            values, read_error, terms = [entries], None, None
            if time_integral is not None:
                # These rows are the integrand's trajectory, not the variable's;
                # its terms are kept, and summed when it is read
                values = []
                indices = time_integral.sample_indices(solution.t)
                if indices is None:
                    message = time_integral.missing_times_message(name, solution.t)
                    read_error = (pybamm.SolverError, message)
                else:
                    boundary = None
                    if (
                        time_integral.method == "continuous"
                        and block is not None
                        and time_sensitivities is not None
                    ):
                        boundary = np.outer(entries[-1], time_sensitivities[1]) - (
                            np.outer(entries[0], time_sensitivities[0])
                        )
                    terms = time_integral._sampled_terms(
                        entries,
                        solution.t,
                        indices,
                        block,
                        sensitivity_names,
                        boundary_sensitivities=boundary,
                    )
            variable = pybamm.ProcessedVariableComputed(
                [model.get_processed_variable_or_event(name)],
                [self._casadi_fns.get(name)],
                values,
                solution,
                time_integral=time_integral,
                name=name,
                read_error=read_error,
                time_integral_terms=terms,
            )
            # A time integral's are read from its terms
            if time_integral is None:
                variable._sensitivities = (
                    {}
                    if block is None
                    else self._variable_sensitivities(block, sensitivity_names)
                )
            solution._variables[name] = variable

    def stack_parameter_blocks(
        self,
        blocks: Sequence[npt.ArrayLike],
        n_timesteps: int,
        sensitivity_names: Sequence[str],
    ) -> npt.NDArray[np.float64]:
        """``(n_t, n_rows, n_p)`` sensitivities from one flat block per parameter.

        Each block holds ``n_t * n_rows`` values, time-outer/output-inner.
        """
        if len(blocks) != len(sensitivity_names):
            raise pybamm.SolverError(
                f"Sensitivity block count mismatch: expected "
                f"{len(sensitivity_names)} parameter blocks (from "
                f"model.calculate_sensitivities) but the solver returned "
                f"{len(blocks)}."
            )
        return np.stack(
            [np.asarray(block).reshape(n_timesteps, self.n_rows) for block in blocks],
            axis=-1,
        )

    def _checked_rows(self, data: npt.ArrayLike) -> np.ndarray:
        """``data`` as a ``(n_t, n_rows)`` array, or a complaint about its width."""
        array = np.asarray(data)
        if array.ndim != 2 or array.shape[1] != self.n_rows:
            raise pybamm.SolverError(
                f"Output row count mismatch: expected {self.n_rows} rows (the total "
                f"flattened length of {len(self._names)} output variables) but the "
                f"solver returned an array of shape {array.shape}."
            )
        return array

    def _checked_sensitivities(
        self,
        sensitivities: npt.ArrayLike,
        n_timesteps: int,
        sensitivity_names: Sequence[str],
    ) -> np.ndarray:
        """``sensitivities`` as a ``(n_t, n_rows, n_p)`` array, or a complaint."""
        array = np.asarray(sensitivities)
        expected = (n_timesteps, self.n_rows, len(sensitivity_names))
        if array.shape != expected:
            raise pybamm.SolverError(
                f"Output sensitivity shape mismatch: expected {expected} (times, "
                f"flattened outputs, parameters) but the solver returned "
                f"{array.shape}."
            )
        return array

    @staticmethod
    def _variable_sensitivities(block, sensitivity_names):
        """One variable's ``"all"`` block plus a flat vector per parameter."""
        n_timesteps, var_len, n_params = block.shape
        all_sens = block.reshape(n_timesteps * var_len, n_params)
        return pack_sensitivity_dict(all_sens, sensitivity_names)
