"""Per-variable observation strategies for :class:`pybamm.ProcessedVariable`.

A :class:`VariableObserver` holds one variable's per-sub-solution leaves and
evaluates them on the solution grid, off-grid via cubic Hermite, and through
the forward chain rule for sensitivities.
"""

from __future__ import annotations

import bisect
import numbers
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import casadi
import numpy as np
import numpy.typing as npt
from pybammsolvers import idaklu

import pybamm

if TYPE_CHECKING:
    from pybamm.rust import CompiledFunction

#: A tape's inputs: a ``{name: value}`` mapping, or the packed parameter vector.
_Inputs: TypeAlias = Mapping[str, Any] | npt.NDArray[np.float64]


class SegmentSelector:
    """Which sub-solutions cover a set of query times.

    The non-empty segments and their end times are found once, on
    construction, rather than on every query.

    Parameters
    ----------
    all_ts : list of numpy.ndarray
        Per-sub-solution time arrays, successively increasing.
    gaps : sequence of (float, float), optional
        The ``(end, start)`` of each gap between sub-solutions, where the solution
        has no value. If None, the default, any time between two sub-solutions is
        in a gap.
    """

    def __init__(
        self,
        all_ts: Sequence[npt.NDArray[np.float64]],
        gaps: Sequence[tuple[float, float]] | None = None,
    ):
        self.indices = np.where([np.size(ti) > 0 for ti in all_ts])[0]
        self._starts = [all_ts[int(idx)][0] for idx in self.indices]
        self._ends = [all_ts[int(idx)][-1] for idx in self.indices]
        self._gaps = None if gaps is None else np.reshape(gaps, (-1, 2)).astype(float)

    def in_gaps(self, t: npt.ArrayLike) -> npt.NDArray[np.bool_] | None:
        """Which of ``t`` lie in a gap between sub-solutions.

        Parameters
        ----------
        t : array-like
            Query times, of any shape.

        Returns
        -------
        numpy.ndarray of bool or None
            Which times lie in a gap, where the solution has no value, or None if
            none do.
        """
        if len(self._starts) < 2:
            return None
        t = np.asarray(t, dtype=float)
        in_gap = self._between(t) if self._gaps is None else self._in_given_gaps(t)
        return in_gap if in_gap.any() else None

    def between_touching(self, t: npt.ArrayLike) -> npt.NDArray[np.bool_] | None:
        """Which of ``t`` lie between two sub-solutions that touch.

        Such a time is after the earlier's last time and before the later's first,
        as when a join drops the later's first time for repeating the earlier's
        last.

        Parameters
        ----------
        t : array-like
            Query times, of any shape.

        Returns
        -------
        numpy.ndarray of bool or None
            Which times lie between touching sub-solutions, or None if none do.
        """
        if len(self._starts) < 2 or self._gaps is None:
            return None
        t = np.asarray(t, dtype=float)
        between = self._between(t) & ~self._in_given_gaps(t)
        return between if between.any() else None

    def _between(self, t):
        """Which of ``t`` lie after one sub-solution's last time and before the
        next's first."""
        starts = np.asarray(self._starts, dtype=float)
        ends = np.asarray(self._ends, dtype=float)
        # The segment that starts last at or before each time
        segment = np.searchsorted(starts, t, side="right") - 1
        between = (segment >= 0) & (segment < len(starts) - 1)
        return between & (t > ends[np.where(between, segment, 0)])

    def _in_given_gaps(self, t):
        """Which of ``t`` lie in one of the given gaps."""
        if not len(self._gaps):
            return np.zeros(np.shape(t), dtype=bool)
        gap_ends, gap_starts = self._gaps.T
        # The gap that opens last before each time
        gap = np.searchsorted(gap_ends, t) - 1
        return (gap >= 0) & (t < gap_starts[np.maximum(gap, 0)])

    def select(
        self, t: npt.NDArray[np.float64], full_range: bool
    ) -> npt.NDArray[np.intp]:
        """Indices into ``all_ts`` of the segments covering ``t``.

        Parameters
        ----------
        t : numpy.ndarray
            Sorted query times.
        full_range : bool
            Whether to keep every non-empty segment, rather than only those
            whose span contains at least one of ``t`` (plus the last segment
            when ``t`` extends past it).

        Returns
        -------
        numpy.ndarray
            Segment indices, ascending. Empty segments are always dropped.
        """
        if full_range:
            return self.indices
        return self.indices[_find_ts_indices(self._starts, self._ends, t)]


def fill_gaps(
    values: npt.NDArray[np.float64],
    in_gap: npt.NDArray[np.bool_] | None,
    fill_value: float | str,
) -> npt.NDArray[np.float64]:
    """Set the values at times in a gap between sub-solutions, which have none.

    Parameters
    ----------
    values : numpy.ndarray
        Interpolated values, time last (or at a single time).
    in_gap : numpy.ndarray of bool or None
        Which times lie in a gap (see :meth:`SegmentSelector.in_gaps`), or
        None if none do.
    fill_value : float or str
        The value to set; NaN if it is not a number (e.g. ``"extrapolate"``).

    Returns
    -------
    numpy.ndarray
        ``values``, modified in place.
    """
    if in_gap is None:
        return values
    if not isinstance(fill_value, numbers.Number):
        fill_value = np.nan
    if in_gap.ndim == 0:
        values[...] = fill_value
    else:
        values[..., in_gap] = fill_value
    return values


class VariableObserver(ABC):
    """How one variable's leaves are evaluated over a solution's segments.

    Implementations read only these attributes of the ``variable`` handed to
    them: ``all_ts``, ``_gaps``, ``all_ys``, ``all_yps``, ``all_inputs``,
    ``all_inputs_stacked``, ``t_pts``, ``hermite_interpolation``,
    ``sensitivity_names``, ``all_solution_sensitivities``,
    ``all_time_sensitivities``, ``point_time_sensitivities``, ``_name``,
    ``_leaf_expressions`` and ``_leaf_shape``.
    """

    #: Caches, built on demand or shared with a model, never pickled (see
    #: __getstate__).
    _selector: SegmentSelector | None = None
    _selector_ts = None
    _selector_gaps = None
    _serialised = None
    _chain_rules = None

    def __getstate__(self):
        """The observer's state without its derived caches, rebuilt on demand."""
        state = self.__dict__.copy()
        for key in (
            "_selector",
            "_selector_ts",
            "_selector_gaps",
            "_serialised",
            "_chain_rules",
        ):
            state.pop(key, None)
        return state

    @property
    @abstractmethod
    def leaves(self) -> list:
        """The variable's per-sub-solution evaluable leaves, in solve order."""

    @abstractmethod
    def with_leaves(self, leaves: list) -> VariableObserver:
        """An observer of this kind over ``leaves``, one per sub-solution."""

    def segments(
        self,
        variable: pybamm.ProcessedVariable,
        t: npt.NDArray[np.float64],
        full_range: bool,
    ) -> npt.NDArray[np.intp]:
        """Indices of ``variable``'s sub-solutions covering ``t``.

        See :meth:`SegmentSelector.select`.
        """
        return self._segment_selector(variable).select(t, full_range)

    def in_gaps(
        self, variable: pybamm.ProcessedVariable, t: npt.ArrayLike
    ) -> npt.NDArray[np.bool_] | None:
        """Which of ``t`` lie in a gap between ``variable``'s sub-solutions.

        See :meth:`SegmentSelector.in_gaps`.
        """
        return self._segment_selector(variable).in_gaps(t)

    def between_touching(
        self, variable: pybamm.ProcessedVariable, t: npt.ArrayLike
    ) -> npt.NDArray[np.bool_] | None:
        """Which of ``t`` lie between two of ``variable``'s sub-solutions that touch.

        See :meth:`SegmentSelector.between_touching`.
        """
        return self._segment_selector(variable).between_touching(t)

    def _segment_selector(self, variable) -> SegmentSelector:
        """Reuse the selector for the same time arrays and gap records."""
        # An observer can be shared across solutions, so key on their time arrays
        selector = self._selector
        if (
            selector is None
            or self._selector_ts is not variable.all_ts
            or self._selector_gaps is not variable._gaps
        ):
            selector = SegmentSelector(variable.all_ts, variable._gaps)
            self._selector = selector
            self._selector_ts = variable.all_ts
            self._selector_gaps = variable._gaps
        return selector

    @abstractmethod
    def observe_raw(
        self, variable: pybamm.ProcessedVariable
    ) -> npt.NDArray[np.float64]:
        """Evaluate on the solution's own time points, shaped by ``_leaf_shape``."""

    @abstractmethod
    def observe_hermite(
        self, variable: pybamm.ProcessedVariable, t: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Evaluate at arbitrary sorted times ``t``, cubic-Hermite in state."""

    @abstractmethod
    def sensitivities(
        self, variable: pybamm.ProcessedVariable
    ) -> dict[str, npt.NDArray[np.float64]]:
        """``{"all": (N, n_p), param: (N,)}`` forward sensitivities of the leaves."""


class CasadiObserver(VariableObserver):
    """Observation through serialised CasADi functions and the IDAKLU kernels.

    Parameters
    ----------
    leaves : list of :class:`casadi.Function`
        One function per sub-solution, evaluating ``(t, y, p_stacked)``.
    chain_rules : list of dict, optional
        One store per sub-solution, such as its model's
        :attr:`~pybamm.solvers.observation.ObserverCache.chain_rules`, that keeps
        the chain-rule functions built for its sensitivities for later reads. By
        default they are kept for one read.
    """

    def __init__(self, leaves: list, chain_rules: list[dict] | None = None):
        self._leaves = leaves
        self._chain_rules = chain_rules

    @property
    def leaves(self) -> list:
        return self._leaves

    def with_leaves(self, leaves: list) -> CasadiObserver:
        return CasadiObserver(leaves)

    def _serialise(self, idxs):
        """Serialised leaves for `idxs`, memoised by leaf identity.

        CasADi functions are immutable and serialising one is about half the
        cost of an observe call, so the bytes are built once per leaf.
        """
        if self._serialised is None:
            self._serialised = {}
        serialised = self._serialised
        funcs = [None] * len(idxs)
        for i, idx in enumerate(idxs):
            leaf = self._leaves[idx]
            key = id(leaf)
            if key not in serialised:
                serialised[key] = leaf.serialize()
            funcs[i] = serialised[key]
        return funcs

    def _setup(self, variable, t, full_range):
        """Per-segment IDAKLU inputs: ``(ts, ys, yps, funcs, inputs, is_f_contiguous)``."""
        pybamm.logger.debug("Setting up C++ interpolation inputs")
        idxs = self.segments(variable, t, full_range)
        hermite = variable.hermite_interpolation
        all_ts, all_ys = variable.all_ts, variable.all_ys

        ts = [all_ts[idx] for idx in idxs]
        ys = [all_ys[idx] for idx in idxs]
        yps = [variable.all_yps[idx] for idx in idxs] if hermite else None
        inputs = [variable.all_inputs_stacked[idx] for idx in idxs]

        is_f_contiguous = _is_f_contiguous(ys)

        ts = idaklu.VectorRealtypeNdArray(ts)
        ys = idaklu.VectorRealtypeNdArray(ys)
        yps = idaklu.VectorRealtypeNdArray(yps) if hermite else None
        inputs = idaklu.VectorRealtypeNdArray(inputs)

        return ts, ys, yps, self._serialise(idxs), inputs, is_f_contiguous

    def observe_raw(self, variable):
        pybamm.logger.debug("Observing the variable raw data")
        t = variable.t_pts
        ts, ys, _, funcs, inputs, is_f_contiguous = self._setup(
            variable, t, full_range=True
        )
        return idaklu.observe(
            ts, ys, inputs, funcs, is_f_contiguous, variable._leaf_shape(t)
        )

    def observe_hermite(self, variable, t):
        pybamm.logger.debug("Observing and Hermite interpolating the variable")
        ts, ys, yps, funcs, inputs, _ = self._setup(variable, t, full_range=False)
        return idaklu.observe_hermite_interp(
            t, ts, ys, yps, inputs, funcs, variable._leaf_shape(t)
        )

    def sensitivities(self, variable):
        sensitivity_names = variable.sensitivity_names
        all_dy_dp = variable.all_solution_sensitivities.get("all", [])
        if len(all_dy_dp) != len(variable.all_ts):
            raise pybamm.SolverError(
                f"Cannot compute the sensitivities of {variable._name!r}: the "
                f"solution has state sensitivities for {len(all_dy_dp)} of its "
                f"{len(variable.all_ts)} segments."
            )
        # One chain-rule function per distinct leaf and input layout, as
        # experiment steps and repeated solves that share a model repeat them
        stores = self._chain_rules
        if stores is None or len(stores) != len(variable.all_ts):
            stores = [{}] * len(variable.all_ts)
        # A first or last state moves in time, so its total sensitivity includes the
        # variable's explicit time derivative
        point_dt_dp = _by_name(
            getattr(variable, "point_time_sensitivities", None), sensitivity_names
        )
        segments = getattr(variable, "all_time_sensitivities", None) or [None] * len(
            variable.all_ts
        )
        all_S_var = []
        for ts, ys, inputs, expression, dy_dp, store, segment in zip(
            variable.all_ts,
            variable.all_ys,
            variable.all_inputs,
            variable._leaf_expressions,
            all_dy_dp,
            stores,
            segments,
            strict=True,
        ):
            missing = [name for name in sensitivity_names if name not in inputs]
            if missing:
                raise pybamm.SolverError(
                    f"Cannot compute the sensitivities of {variable._name!r}: a "
                    f"segment of the solution has no input values for {missing}."
                )
            sensitivity_values = [
                np.asarray(inputs[name], dtype=float).reshape(-1)
                for name in sensitivity_names
            ]
            other_names = [name for name in inputs if name not in sensitivity_names]
            other_values = [
                np.asarray(inputs[name], dtype=float).reshape(-1)
                for name in other_names
            ]
            n_times, n_states = len(ts), ys.shape[0]
            n_params = sum(value.size for value in sensitivity_values)
            dy_dp = np.asarray(dy_dp)
            if dy_dp.shape != (n_times * n_states, n_params):
                raise pybamm.SolverError(
                    f"Cannot compute the sensitivities of {variable._name!r}: a "
                    f"segment's state sensitivities have shape {dy_dp.shape}, but "
                    f"its {n_times} times, {n_states} states and {n_params} "
                    f"sensitivity parameters need {(n_times * n_states, n_params)}."
                )
            if n_times == 0:
                continue

            sensitivity_inputs = dict(
                zip(sensitivity_names, sensitivity_values, strict=True)
            )
            other_inputs = dict(zip(other_names, other_values, strict=True))
            key = (
                id(expression),
                n_states,
                tuple((name, value.size) for name, value in sensitivity_inputs.items()),
                tuple((name, value.size) for name, value in other_inputs.items()),
            )
            entry = store.get(key)
            if entry is None:
                # Holding the expression keeps its id from being reused while stored
                entry = (
                    expression,
                    _ChainRule(expression, n_states, sensitivity_inputs, other_inputs),
                )
                store[key] = entry
            function = entry[1]
            S_var = function.evaluate(
                ts,
                ys,
                np.concatenate([np.zeros(0), *sensitivity_values]),
                np.concatenate([np.zeros(0), *other_values]),
                dy_dp,
            )
            all_S_var.append(
                S_var
                + _explicit_time_shift(
                    expression,
                    ts,
                    ys,
                    inputs,
                    sensitivity_inputs,
                    point_dt_dp,
                    _by_name(segment, sensitivity_names, index=2),
                )
            )

        if all_S_var:
            S_var = np.vstack(all_S_var)
        else:
            S_var = np.zeros((0, len(sensitivity_names)))
        return pack_sensitivity_dict(S_var, sensitivity_names)


class _ChainRule:
    """A variable's forward sensitivities over many times, by the chain rule.

    At each time, the sensitivity to parameter ``k`` is ``dvar/dy @ dy/dp_k +
    dvar/dp @ e_k``, a pair of directional derivatives. They are evaluated over
    blocks of times at once, reading the state and its sensitivities in place.
    The mapped functions are kept, so later evaluations reuse them.

    Parameters
    ----------
    base_variable : :class:`pybamm.Symbol`
        The variable's discretised expression.
    n_states : int
        The length of the state vector.
    sensitivity_inputs : dict
        The inputs to differentiate with respect to, in column order; only their
        sizes are used.
    other_inputs : dict
        The remaining inputs; only their sizes are used.
    """

    #: Larger maps cost more to build. For DFN voltage, 64 points kept the first
    #: evaluation fast with similar cached timings to 256 and 1024 points.
    block_size = 64

    def __init__(
        self,
        base_variable: pybamm.Symbol,
        n_states: int,
        sensitivity_inputs: dict[str, npt.NDArray[np.float64]],
        other_inputs: dict[str, npt.NDArray[np.float64]],
    ):
        t = casadi.MX.sym("t")
        y = casadi.MX.sym("y", n_states)
        symbols = {
            name: casadi.MX.sym(name, value.size)
            for name, value in {**sensitivity_inputs, **other_inputs}.items()
        }
        p_sensitivity = casadi.vertcat(*[symbols[name] for name in sensitivity_inputs])
        p_other = casadi.vertcat(*[symbols[name] for name in other_inputs])
        dy_dp = casadi.MX.sym("dy_dp", n_states)
        direction = casadi.MX.sym("direction", p_sensitivity.shape[0])
        var = base_variable.to_casadi(t, y, inputs=symbols)
        total = casadi.densify(
            casadi.jtimes(var, y, dy_dp) + casadi.jtimes(var, p_sensitivity, direction)
        )
        function = casadi.Function(
            "chain_rule", [t, y, p_sensitivity, p_other, dy_dp, direction], [total]
        )
        try:
            function = function.expand()
        except RuntimeError as error:
            # Some leaves, like interpolants, have no SX form
            if "'eval_sx' not defined for" not in str(error):
                raise  # pragma: no cover
        self._function = function
        self._n_states = n_states
        self._n_params = p_sensitivity.shape[0]
        self.var_len = function.numel_out(0)
        self._maps = {}

    def _mapped(self, n_times: int) -> casadi.Function:
        """The function mapped over ``n_times`` times, built on first use."""
        mapped = self._maps.get(n_times)
        if mapped is None:
            # Inputs 2, 3 and 5 (the parameters and direction) are shared by all
            mapped = self._function.map("chain_rule", "serial", n_times, [2, 3, 5], [])
            if not mapped.sparsity_out(0).is_dense():
                # A map over one time drops an all-zero output's nonzeros, which
                # would leave that block of the result unwritten
                arguments = mapped.mx_in()
                mapped = casadi.Function(
                    "chain_rule", arguments, [casadi.densify(mapped(*arguments))]
                )
            self._maps[n_times] = mapped
        return mapped

    def _blocks(self, n_times: int):
        """Spans ``(start, stop)`` covering ``n_times`` times, in order.

        Full blocks come first, then halving powers of two, so evaluating any
        number of times builds at most ``log2(block_size) + 1`` maps.
        """
        start, size = 0, self.block_size
        while start < n_times:
            while start + size > n_times:
                size //= 2
            yield start, start + size
            start += size

    def evaluate(
        self,
        ts: npt.NDArray[np.float64],
        ys: npt.NDArray[np.float64],
        p_sensitivity: npt.NDArray[np.float64],
        p_other: npt.NDArray[np.float64],
        dy_dp: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """The sensitivities of the variable at each of ``ts``.

        Parameters
        ----------
        ts : numpy.ndarray
            The times, of shape ``(n_t,)``.
        ys : numpy.ndarray
            The states at each time, of shape ``(n_states, n_t)``.
        p_sensitivity, p_other : numpy.ndarray
            The stacked input values.
        dy_dp : numpy.ndarray
            The state sensitivities, of shape ``(n_t * n_states, n_params)`` with
            time outer.

        Returns
        -------
        numpy.ndarray
            Of shape ``(n_t * var_len, n_params)``, time outer.
        """
        n_times, n_states, var_len = len(ts), self._n_states, self.var_len
        # Column-major, as CasADi reads them: each time's states are contiguous
        ts = np.ascontiguousarray(ts, dtype=float)
        ys = np.asfortranarray(ys, dtype=float).reshape(-1, order="F")
        p_sensitivity = np.ascontiguousarray(p_sensitivity, dtype=float)
        p_other = np.ascontiguousarray(p_other, dtype=float)
        directions = np.eye(self._n_params)
        S_var = np.empty((n_times * var_len, self._n_params), order="F")
        # Buffers are per call, so concurrent calls never share their memory. Any,
        # as casadi's stubs miss that SWIG takes a buffer and its size as one argument
        buffers: dict[int, Any] = {}
        for k in range(self._n_params):
            dy_dp_k = np.ascontiguousarray(dy_dp[:, k], dtype=float)
            S_var_k = S_var[:, k]
            for start, stop in self._blocks(n_times):
                if stop - start not in buffers:
                    buffers[stop - start] = self._mapped(stop - start).buffer()
                buffer, run = buffers[stop - start]
                buffer.set_arg(0, memoryview(ts[start:stop]))
                buffer.set_arg(1, memoryview(ys[start * n_states : stop * n_states]))
                buffer.set_arg(2, memoryview(p_sensitivity))
                buffer.set_arg(3, memoryview(p_other))
                buffer.set_arg(
                    4, memoryview(dy_dp_k[start * n_states : stop * n_states])
                )
                buffer.set_arg(5, memoryview(directions[k]))
                buffer.set_res(0, memoryview(S_var_k[start * var_len : stop * var_len]))
                run()
        return S_var


class NativeObserver(VariableObserver):
    """Observation through compiled Rust tapes lowered into the retained graph.

    Parameters
    ----------
    leaves : list
        One tape per sub-solution. A vector field's observer holds a list of
        tapes per sub-solution, one per component, and is read per component.
    placeholder_states : sequence of int, optional
        Each segment's state count for an outputs-only solve, which stores no
        states; None when the states are real.
    """

    def __init__(
        self,
        leaves: list[NativeLeaf | list[CompiledFunction]],
        placeholder_states: Sequence[int] | None = None,
    ) -> None:
        self._leaves = leaves
        self._placeholder_states = placeholder_states

    @property
    def leaves(self) -> list[NativeLeaf | list[CompiledFunction]]:
        return self._leaves

    def with_leaves(self, leaves: list) -> NativeObserver:
        return NativeObserver(leaves, self._placeholder_states)

    def _states(
        self, variable: pybamm.ProcessedVariable, idxs: Iterable[int]
    ) -> list[npt.NDArray[np.float64]]:
        """The states of segments ``idxs``; zeros of that shape if none are stored."""
        if self._placeholder_states is None:
            return [variable.all_ys[idx] for idx in idxs]
        return [
            np.zeros((self._placeholder_states[idx], variable.all_ts[idx].size))
            for idx in idxs
        ]

    def _setup(
        self,
        variable: pybamm.ProcessedVariable,
        t: npt.NDArray[np.float64],
        full_range: bool,
    ) -> tuple[list, list, list | None, list, list]:
        """Per-segment ``(ts, ys, yps, inputs, leaves)``; inputs stay dicts."""
        idxs = self.segments(variable, t, full_range)
        ts = [variable.all_ts[idx] for idx in idxs]
        ys = self._states(variable, idxs)
        yps = (
            [variable.all_yps[idx] for idx in idxs]
            if variable.hermite_interpolation
            else None
        )
        inputs = [variable.all_inputs[idx] for idx in idxs]
        leaves = [self._leaves[idx] for idx in idxs]
        return ts, ys, yps, inputs, leaves

    def observe_raw(
        self, variable: pybamm.ProcessedVariable
    ) -> npt.NDArray[np.float64]:
        # eval_trajectory returns (output_len, n_t), so reshape in order="F"
        t = variable.t_pts
        ts, ys, _, inputs, leaves = self._setup(variable, t, full_range=True)
        cols = [
            np.asarray(leaf.eval_trajectory(t_i, y_i, inp_i))
            for leaf, t_i, y_i, inp_i in zip(leaves, ts, ys, inputs, strict=True)
        ]
        return np.concatenate(cols, axis=1).reshape(variable._leaf_shape(t), order="F")

    def observe_hermite(
        self, variable: pybamm.ProcessedVariable, t: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        # Route query times to segments as observe.cpp's knot-window scan does
        ts, ys, yps, inputs, leaves = self._setup(variable, t, full_range=False)
        # Only a solution that stored y' is Hermite-interpolated
        yps = cast(list, yps)
        n_segments = len(ts)
        cols = []
        i = 0
        n = len(t)
        for seg_idx, (leaf, t_i, y_i, yp_i, inp_i) in enumerate(
            zip(leaves, ts, ys, yps, inputs, strict=True)
        ):
            # Every selected segment holds a query time, so neither guard fires
            if i >= n:
                break  # pragma: no cover
            is_last_segment = seg_idx == n_segments - 1
            if is_last_segment:
                j = n
            else:
                j = i + np.searchsorted(t[i:], t_i[-1], side="right")
            if j <= i:
                continue  # pragma: no cover
            # Copy: the caller may mutate t, and a shared leaf holds its arguments
            query = np.array(t[i:j])
            if t_i.size < 2:
                # A single knot: hold its state constant and evaluate directly
                y_query = np.repeat(y_i, len(query), axis=1)
                cols.append(np.asarray(leaf.eval_trajectory(query, y_query, inp_i)))
            else:
                cols.append(
                    np.asarray(
                        leaf.eval_trajectory_hermite(query, t_i, y_i, yp_i, inp_i)
                    )
                )
            i = j
        return np.concatenate(cols, axis=1).reshape(variable._leaf_shape(t), order="F")

    def sensitivities(
        self, variable: pybamm.ProcessedVariable
    ) -> dict[str, npt.NDArray[np.float64]]:
        sensitivity_names = variable.sensitivity_names
        # A vector field's observer is read per component, so each leaf is one tape
        leaves = cast("list[NativeLeaf]", self._leaves)
        all_ys = self._states(variable, range(len(leaves)))
        all_dy_dp = variable.all_solution_sensitivities["all"]
        if self._placeholder_states is not None:
            # Placeholder states are constants, so they carry no sensitivity
            all_dy_dp = [np.zeros((ys.size, len(sensitivity_names))) for ys in all_ys]
        segments = list(
            zip(leaves, variable.all_ts, all_ys, variable.all_inputs, strict=True)
        )
        sensitivities = _native_sensitivities(segments, all_dy_dp, sensitivity_names)
        return pack_sensitivity_dict(sensitivities, sensitivity_names)


def _row_spans(function: CompiledFunction) -> dict[str, slice]:
    """``{name: slice}`` over the rows of a tape of named outputs; none if unnamed."""
    names = function.output_names or ()
    lengths = function.output_lens or ()
    spans = {}
    offset = 0
    for name, length in zip(names, lengths, strict=True):
        spans[name] = slice(offset, offset + length)
        offset += length
    return spans


def _same_argument(previous: object, current: object) -> bool:
    """Whether two call arguments select the same evaluation; unknowns differ."""
    if previous is current:
        return True
    if isinstance(previous, np.ndarray) and isinstance(current, np.ndarray):
        return previous.shape == current.shape and np.array_equal(previous, current)
    if isinstance(previous, dict) and isinstance(current, dict):
        return previous.keys() == current.keys() and all(
            _same_argument(previous[key], current[key]) for key in previous
        )
    if isinstance(previous, list | tuple) and isinstance(current, list | tuple):
        return len(previous) == len(current) and all(
            _same_argument(was, now) for was, now in zip(previous, current, strict=True)
        )
    if np.isscalar(previous) and np.isscalar(current):
        return previous == current
    return False


class SharedOutputs:
    """One segment's tape over several variables, evaluated once for all of them.

    A result is held until every leaf has read its rows. Held arguments must be
    arrays PyBaMM owns and never mutates; copy a caller's array first. Concurrent
    reads are safe: each caller gets the result of its own arguments.
    """

    def __init__(self, function: CompiledFunction) -> None:
        self.function = function
        self._spans = _row_spans(function)
        self._lock = threading.Lock()
        self._call: tuple[str, tuple[Any, ...]] | None = None
        self._result: npt.NDArray[np.float64] | None = None
        self._unread = 0

    def __getstate__(self) -> dict:
        """Pickle the tape, never a held result."""
        return {"function": self.function}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["function"])

    def span(self, name: str) -> slice:
        """The rows ``name`` owns in this tape's output."""
        return self._spans[name]

    def _hold(
        self,
        call: tuple[str, tuple[Any, ...]],
        compute: Callable[[], npt.NDArray[np.float64]],
    ) -> npt.NDArray[np.float64]:
        """``compute()``'s result, reused while an identical call is still held."""
        with self._lock:
            if self._call is not None and _same_argument(self._call, call):
                # _result is set and cleared together with _call
                result = cast(npt.NDArray[np.float64], self._result)
                self._keep_for(self._unread - 1)
                return result
        # Unlocked, so calls on other arguments run in parallel; each keeps its own
        result = compute()
        with self._lock:
            self._call = call
            self._result = result
            self._keep_for(len(self._spans) - 1)
        return result

    def _keep_for(self, unread: int) -> None:
        """Hold the current call for ``unread`` more reads, releasing it at zero."""
        self._unread = unread
        if unread <= 0:
            self._call = None
            self._result = None

    def evaluate(self, method: str, args: tuple[Any, ...]) -> npt.NDArray[np.float64]:
        """``method(*args)`` on the shared tape, reusing an identical held call."""
        return self._hold(
            (method, args),
            lambda: np.asarray(getattr(self.function, method)(*args)),
        )

    def chain_rule(
        self,
        ts: npt.NDArray[np.float64],
        ys: npt.NDArray[np.float64],
        inputs: _Inputs,
        dy_dp: npt.NDArray[np.float64],
        sens_names: Sequence[str],
    ) -> npt.NDArray[np.float64]:
        """The whole set's ``dvar/dp`` for one sub-solution, swept once.

        Shape ``(n_t * function.output_len, n_p)``, time-outer / output-inner.
        """
        args = (ts, ys, inputs, dy_dp, sens_names)
        return self._hold(
            ("chain_rule", args), lambda: _sweep_sensitivities(self.function, *args)
        )


class SharedOutputLeaf:
    """One variable's rows of a :class:`SharedOutputs` tape, used as its own tape."""

    def __init__(self, shared: SharedOutputs, name: str) -> None:
        self._shared = shared
        self._name = name
        self._rows = shared.span(name)

    @property
    def output_len(self) -> int:
        return self._rows.stop - self._rows.start

    def eval_trajectory(
        self,
        ts: npt.NDArray[np.float64],
        ys: npt.NDArray[np.float64],
        inputs: _Inputs,
    ) -> npt.NDArray[np.float64]:
        return self._shared.evaluate("eval_trajectory", (ts, ys, inputs))[self._rows]

    def eval_trajectory_hermite(
        self,
        t_query: npt.NDArray[np.float64],
        ts: npt.NDArray[np.float64],
        ys: npt.NDArray[np.float64],
        yps: npt.NDArray[np.float64],
        inputs: _Inputs,
    ) -> npt.NDArray[np.float64]:
        return self._shared.evaluate(
            "eval_trajectory_hermite", (t_query, ts, ys, yps, inputs)
        )[self._rows]

    def chain_rule(
        self,
        ts: npt.NDArray[np.float64],
        ys: npt.NDArray[np.float64],
        inputs: _Inputs,
        dy_dp: npt.NDArray[np.float64],
        sens_names: Sequence[str],
    ) -> npt.NDArray[np.float64]:
        """This variable's rows of the set's chain-rule sweep."""
        full = self._shared.chain_rule(ts, ys, inputs, dy_dp, sens_names)
        n_p = len(sens_names)
        # The tape's width, not -1, which an empty segment leaves undetermined
        n_rows = self._shared.function.output_len
        rows = full.reshape(len(ts), n_rows, n_p)[:, self._rows, :]
        return rows.reshape(len(ts) * self.output_len, n_p)


#: One sub-solution's native tape: a variable's own, or its rows of a shared one.
NativeLeaf: TypeAlias = "CompiledFunction | SharedOutputLeaf"


def as_observer(leaves: VariableObserver | list) -> VariableObserver:
    """Coerce leaves to an observer.

    Parameters
    ----------
    leaves : :class:`VariableObserver` or list of :class:`casadi.Function`
        An observer, returned unchanged, or one CasADi function per
        sub-solution, wrapped in a :class:`CasadiObserver`.

    Returns
    -------
    :class:`VariableObserver`
    """
    if isinstance(leaves, VariableObserver):
        return leaves
    return CasadiObserver(leaves)


def check_variable_in_solve(
    solution: pybamm.Solution, name: str, var_pybamm: pybamm.Symbol
) -> None:
    """Reject a state-dependent variable an outputs-only solve did not store.

    Parameters
    ----------
    solution : :class:`pybamm.Solution`
        The solution the variable is read from.
    name : str
        The variable's name.
    var_pybamm : :class:`pybamm.Symbol`
        The variable's discretised expression.

    Raises
    ------
    KeyError
        If the solve returned variables only and ``var_pybamm`` reads states.
    """
    if not solution.variables_returned:
        return
    if var_pybamm.has_symbol_of_classes(
        pybamm.expression_tree.state_vector.StateVector
    ):
        raise KeyError(
            f"Cannot process variable '{name}' as it was not part of the "
            "solve. Please re-run the solve with `output_variables` set to "
            "include this variable."
        )


def _native_sensitivities(
    segments: Sequence[
        tuple[
            NativeLeaf,
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            _Inputs,
        ]
    ],
    dy_dp_segments: Sequence[npt.NDArray[np.float64]],
    sensitivity_names: Sequence[str],
) -> npt.NDArray[np.float64]:
    """Forward sensitivities ``(N, n_p)`` of a natively observed variable.

    ``segments`` holds one ``(leaf, ts, ys, inputs)`` per sub-solution, stacked in
    solve order.
    """
    return np.vstack(
        [
            _chain_rule_sensitivities(leaf, ts, ys, inputs, dy_dp, sensitivity_names)
            for (leaf, ts, ys, inputs), dy_dp in zip(
                segments, dy_dp_segments, strict=True
            )
        ]
    )


def _chain_rule_sensitivities(
    cf: NativeLeaf,
    ts: npt.NDArray[np.float64],
    ys: npt.NDArray[np.float64],
    inputs: _Inputs,
    dy_dp: npt.NDArray[np.float64],
    sens_names: Sequence[str],
) -> npt.NDArray[np.float64]:
    """Variable sensitivities ``dvar/dp`` for one sub-solution via jvp_trajectory.

    ``dy_dp`` is ``(n_t * n_states, n_p)`` and the result ``(n_t * output_len, n_p)``,
    both time-outer, with columns ordered as ``sens_names``.
    """
    if isinstance(cf, SharedOutputLeaf):
        return cf.chain_rule(ts, ys, inputs, dy_dp, sens_names)
    return _sweep_sensitivities(cf, ts, ys, inputs, dy_dp, sens_names)


def _sweep_sensitivities(
    cf: CompiledFunction,
    ts: npt.NDArray[np.float64],
    ys: npt.NDArray[np.float64],
    inputs: _Inputs,
    dy_dp: npt.NDArray[np.float64],
    sens_names: Sequence[str],
) -> npt.NDArray[np.float64]:
    """One forward sweep per sensitivity parameter over ``cf``'s whole output."""
    n_states, n_t = ys.shape
    out_len = cf.output_len
    input_names = cf.input_names
    sensitivities = np.empty((n_t * out_len, len(sens_names)))
    for k, name in enumerate(sens_names):
        # Column-major (n_states, n_t), which Rust borrows; a C-order transpose costs a
        # strided copy here and another as Rust gathers its columns
        vy_k = np.ascontiguousarray(dy_dp[:, k]).reshape(n_t, n_states).T
        if name in input_names:
            vp = np.zeros(cf.vp_len)
            vp[input_names.index(name)] = 1.0
            col = cf.jvp_trajectory(ts, ys, inputs, vy_k, vp=vp)
        else:
            # variable has no direct dependence on this parameter; dvar_dp == 0
            col = cf.jvp_trajectory(ts, ys, inputs, vy_k)
        # (out_len, n_t) -> time-outer / output-inner flat column
        sensitivities[:, k] = np.asarray(col).T.reshape(-1)
    return sensitivities


# Points per CasADi call in ``evaluate_at_points``, which bounds its memory use
_POINTS_PER_CALL = 1024


def evaluate_at_points(
    function: casadi.Function,
    times: npt.NDArray[np.float64],
    states: npt.NDArray[np.float64],
    *constants,
) -> npt.NDArray[np.float64]:
    """Evaluate ``function(t, y, *constants)`` at each of several points.

    Parameters
    ----------
    function : casadi.Function
        A function of a time, a state vector and ``constants``, with one output.
    times : numpy.ndarray
        The times, ``(n_points,)``.
    states : numpy.ndarray
        The states at ``times``, ``(n_states, n_points)``.
    *constants
        The remaining arguments, the same at every point.

    Returns
    -------
    numpy.ndarray
        The output at each point, side by side: ``(n_rows, n_columns * n_points)``.
    """
    times = np.asarray(times, dtype=np.float64).reshape(1, -1)
    n_points = times.shape[1]
    if n_points == 0:
        return np.zeros((function.size1_out(0), 0))
    mapped = {}
    outputs = []
    for start in range(0, n_points, _POINTS_PER_CALL):
        stop = min(start + _POINTS_PER_CALL, n_points)
        if stop - start not in mapped:
            mapped[stop - start] = function.map(stop - start)
        output = mapped[stop - start](
            times[:, start:stop], states[:, start:stop], *constants
        )
        # Much faster than numpy's conversion of a CasADi matrix; column-major
        values = np.array(output.elements())
        outputs.append(values.reshape(output.size2(), output.size1()).T)
    return np.hstack(outputs)


def _by_name(
    values: dict | None, names: Sequence[str], index: int | None = None
) -> npt.NDArray[np.float64] | None:
    """One entry per name from ``{name: value}``, or None if all are zero.

    Parameters
    ----------
    values : dict or None
        A scalar, or an array to take ``index`` from, per name.
    names : list of str
        Parameter names, in column order; a missing name gives zero.
    index : int, optional
        The entry of each value to take.

    Returns
    -------
    numpy.ndarray or None
    """
    if values is None:
        return None
    column = np.array(
        [
            float(np.ravel(values[name])[index or 0]) if name in values else 0.0
            for name in names
        ]
    )
    return column if np.any(column) else None


def _explicit_time_shift(
    base_variable: pybamm.Symbol,
    ts: npt.NDArray[np.float64],
    ys: npt.NDArray[np.float64],
    inputs: dict,
    sensitivity_inputs: dict[str, npt.NDArray[np.float64]],
    point_dt_dp: npt.NDArray[np.float64] | None,
    start_dt_dp: npt.NDArray[np.float64] | None,
) -> npt.NDArray[np.float64] | float:
    """Sensitivity a variable gains from its explicit dependence on moving times.

    A first or last state sits at a time that moves by ``point_dt_dp``, adding
    ``v_t dt/dp``; a step whose start time moves by ``start_dt_dp`` reads it as its
    "start time" input, adding ``v_start dt_start/dp``.

    Parameters
    ----------
    base_variable : :class:`pybamm.Symbol`
        The variable's expression for one segment.
    ts, ys : numpy.ndarray
        The segment's times and states.
    inputs : dict
        The segment's inputs.
    sensitivity_inputs : dict
        Value of each sensitivity input, flattened, by name in column order.
    point_dt_dp, start_dt_dp : numpy.ndarray or None
        How the point's time and the step's start time move, one entry per
        sensitivity input.

    Returns
    -------
    numpy.ndarray or float
        ``(len(ts) * variable size, n_p)``, or 0.0 if nothing moves.
    """
    start_name = pybamm.Simulation._START_TIME_INPUT
    if point_dt_dp is not None or start_dt_dp is not None:
        symbols = list(base_variable.pre_order())
        if not any(isinstance(symbol, pybamm.Time) for symbol in symbols):
            point_dt_dp = None
        if start_name in sensitivity_inputs or not any(
            isinstance(symbol, pybamm.InputParameter) and symbol.name == start_name
            for symbol in symbols
        ):
            start_dt_dp = None
    shifts = [shift for shift in (point_dt_dp, start_dt_dp) if shift is not None]
    if not shifts:
        return 0.0
    t_casadi = casadi.MX.sym("t")
    y_casadi = casadi.MX.sym("y", ys.shape[0])
    start = casadi.MX.sym(start_name)
    p_casadi = {
        name: casadi.MX.sym(name, value.size)
        for name, value in sensitivity_inputs.items()
    }
    p_stacked = casadi.vertcat(*p_casadi.values())
    symbolic_inputs = {**inputs, **p_casadi}
    if start_dt_dp is not None:
        symbolic_inputs[start_name] = start
    var_casadi = base_variable.to_casadi(t_casadi, y_casadi, inputs=symbolic_inputs)
    derivatives = []
    if point_dt_dp is not None:
        derivatives.append(casadi.jacobian(var_casadi, t_casadi))
    if start_dt_dp is not None:
        derivatives.append(casadi.jacobian(var_casadi, start))
    function = casadi.Function(
        "time_shift",
        [t_casadi, y_casadi, p_stacked, start],
        [casadi.horzcat(*derivatives)],
    )
    start_value = float(np.ravel(inputs.get(start_name, 0.0))[0])
    p_values = np.concatenate([np.zeros(0), *sensitivity_inputs.values()])
    rates = evaluate_at_points(function, ts, ys, p_values, start_value)
    # One row per time and entry of the variable, one column per shift
    rates = rates.reshape(-1, len(ts), len(shifts)).transpose(1, 0, 2)
    return rates.reshape(-1, len(shifts)) @ np.vstack(shifts)


def time_integral_boundary_sensitivities(
    variable: pybamm.ProcessedVariable,
    integrand: npt.NDArray[np.float64],
    sensitivity_names: Sequence[str],
) -> npt.NDArray[np.float64] | None:
    """Sensitivity of a time integral to its segments' moving first and last times.

    A segment from ``t_a(p)`` to ``t_b(p)`` contributes
    ``f(t_b) dt_b/dp - f(t_a) dt_a/dp``, which adds up to the integrand's jumps at
    the moving transitions between segments and its values at the moving ends.

    Parameters
    ----------
    variable : :class:`pybamm.ProcessedVariable`
        The time integral, with ``all_ts`` and ``all_time_sensitivities``.
    integrand : numpy.ndarray
        The integrand at every solution time, time-major: ``(n_t, ...)``.
    sensitivity_names : list of str
        Parameter names, in column order.

    Returns
    -------
    numpy.ndarray or None
        ``(n_entries, n_p)``, with one row per entry of the integrand at one time,
        or None if no segment time moves.
    """
    segments = getattr(variable, "all_time_sensitivities", None)
    if segments is None or all(segment is None for segment in segments):
        return None
    integrand = np.asarray(integrand)
    integrand = integrand.reshape(integrand.shape[0], -1)
    total = np.zeros((integrand.shape[1], len(sensitivity_names)))
    first_index = 0
    for ts, segment in zip(variable.all_ts, segments, strict=True):
        last_index = first_index + len(ts) - 1
        if len(ts) > 0 and segment is not None:
            bounds = np.array(
                [segment.get(name, np.zeros(3)) for name in sensitivity_names]
            ).T
            total = total + (
                np.outer(integrand[last_index], bounds[1])
                - np.outer(integrand[first_index], bounds[0])
            )
        first_index = last_index + 1
    return total


def pack_sensitivity_dict(
    sensitivity_matrix: npt.NDArray[np.float64], sensitivity_names: Sequence[str]
) -> dict[str, npt.NDArray[np.float64]]:
    """Split a sensitivity matrix into its per-parameter vectors.

    Parameters
    ----------
    sensitivity_matrix : numpy.ndarray
        Sensitivities of shape ``(N, n_p)``, one column per parameter.
    sensitivity_names : list of str
        Parameter names, in column order.

    Returns
    -------
    dict
        The whole matrix under ``"all"``, plus one flat ``(N,)`` vector per
        parameter, keyed by its name.
    """
    sensitivities = {"all": sensitivity_matrix}
    for i, name in enumerate(sensitivity_names):
        sensitivities[name] = sensitivity_matrix[:, i : i + 1].reshape(-1)
    return sensitivities


def _is_f_contiguous(all_ys):
    """Whether every array in ``all_ys`` is Fortran-contiguous.

    Parameters
    ----------
    all_ys : list of numpy.ndarray
        Per-sub-solution state arrays.

    Returns
    -------
    bool
    """

    return all(isinstance(y, np.ndarray) and y.data.f_contiguous for y in all_ys)


def _find_ts_indices(starts, ends, t):
    """Segments containing at least one of ``t``.

    Parameters
    ----------
    starts, ends : list of float
        First and last time of each segment, successively increasing.
    t : array-like
        Sorted query times.

    Returns
    -------
    list of int
        Positions in ``starts``/``ends``, plus the last segment when ``t``
        extends past it.
    """

    indices = []

    t_min, t_max = t[0], t[-1]

    # Binary search for the range of segments where t_min and t_max could lie
    low_idx = bisect.bisect_left(ends, t_min)
    high_idx = bisect.bisect_right(starts, t_max)

    for idx in range(low_idx, high_idx):
        # Binary search within `t` to check if any value falls within the segment
        i = bisect.bisect_left(t, starts[idx])
        if i < len(t) and t[i] <= ends[idx]:
            indices.append(idx)

    # Past the last segment, extrapolate from it
    if (t_max > ends[-1]) and (len(indices) == 0 or indices[-1] != len(ends) - 1):
        indices.append(len(ends) - 1)

    return indices
