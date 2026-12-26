from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import casadi
import numpy as np
import numpy.typing as npt

import pybamm


@dataclass
class TimeIntegralTerms:
    """The terms a time integral or discrete sum adds up over a solution.

    Parameters
    ----------
    values : numpy.ndarray
        One row per term and one column per entry of the integrand: a discrete
        sum's summand at each of its discrete times, or a continuous integral's
        integral over each segment, without the initial condition.
    sensitivities : numpy.ndarray or None
        The terms' sensitivities, ``(n_terms, n_entries, n_p)``, or None.
    sensitivity_names : tuple of str
        The inputs the sensitivities are with respect to, in column order.
    times : numpy.ndarray
        The exact sample time of each discrete term, empty for a continuous integral.
    sensitivity_error : str or None
        Why the terms have no sensitivities, if some were computed for them, or
        None.
    """

    values: npt.NDArray[np.float64]
    sensitivities: npt.NDArray[np.float64] | None
    sensitivity_names: tuple[str, ...] = ()
    times: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=float)
    )
    sensitivity_error: str | None = None


@dataclass
class ProcessedVariableTimeIntegral:
    """
    How a variable holding a time integral or discrete time sum is evaluated.

    A continuous integral applies the trapezoidal rule over the solution times; a
    discrete sum adds its summand at its discrete times within the solution's span.
    The variable may be an expression of the integral, such as ``2 * integral``,
    and must be 0D or vary in one spatial dimension.

    Parameters
    ----------
    method : str
        ``"continuous"`` for a :class:`pybamm.ExplicitTimeIntegral`, or
        ``"discrete"`` for a :class:`pybamm.DiscreteTimeSum`.
    sum_node : :class:`pybamm.Symbol`
        The time integral or discrete sum node.
    initial_condition : :class:`pybamm.Symbol`, numpy.ndarray or float
        The value of the integral at the first solution time. A symbol is
        evaluated with each solution's inputs.
    discrete_times : numpy.ndarray or None
        The times a discrete sum adds up its summand at.
    post_sum_node : :class:`pybamm.Symbol`, optional
        The variable as an expression of the integral, which it reads as a state
        vector. None if the variable is the integral itself.
    post_sum : :class:`casadi.Function`, optional
        Deprecated and ignored, as ``post_sum_node`` is evaluated directly; it
        will be removed in 27.2.
    """

    method: Literal["discrete", "continuous"]
    sum_node: pybamm.ExplicitTimeIntegral | pybamm.DiscreteTimeSum
    initial_condition: pybamm.Symbol | npt.NDArray[np.float64] | float
    discrete_times: npt.NDArray[np.float64] | None
    post_sum_node: pybamm.Symbol | None = None
    post_sum: casadi.Function | None = None

    def __post_init__(self) -> None:
        """Warn when given the obsolete compiled post-sum function."""
        if self.post_sum is not None:
            warnings.warn(
                "The `post_sum` argument of `ProcessedVariableTimeIntegral` is "
                "deprecated and ignored, as `post_sum_node` is evaluated directly; "
                "it will be removed in 27.2.",
                DeprecationWarning,
                stacklevel=3,
            )

    def _sum_over_time(self, entries, t_pts) -> npt.NDArray[np.float64]:
        """Sum or integrate time-major ``entries`` over the time points."""
        from scipy.integrate import trapezoid

        if self.method == "discrete":
            return np.sum(entries, axis=0)
        return trapezoid(entries, t_pts, axis=0)

    def sum_over_time(
        self, entries: npt.ArrayLike, t_pts: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        The sum or integral of time-major ``entries`` over ``t_pts``, as one row.

        Deprecated, and will be removed in 27.2: a time integral's value comes
        from :meth:`terms` and :meth:`value_from_terms`.
        """
        _warn_deprecated("sum_over_time")
        return self._sum_over_time(entries, t_pts)[np.newaxis]

    def check_discrete_times(
        self, var_name: str, t_pts: npt.NDArray[np.float64]
    ) -> None:
        """
        Raise if a discrete sum's ``t_pts`` are not its discrete times.

        Deprecated, and will be removed in 27.2: a discrete sum samples its
        discrete times within the solution's span, as :meth:`sample_indices` gives.
        """
        _warn_deprecated("check_discrete_times")
        if self.method != "discrete":
            return
        discrete_times = self.discrete_times
        if discrete_times is not None and np.array_equal(t_pts, discrete_times):
            return
        raise pybamm.SolverError(
            f'Processing discrete-time-sum variable "{var_name}": solution times '
            "and discrete times of the time integral are not equal. Set "
            "'t_interp=discrete_sum_times' to ensure the correct times are used."
            f"\nSolution times: {t_pts}\nDiscrete Sum times: {discrete_times}"
        )

    def _time_major(self, array, n_times, trailing=()) -> npt.NDArray[np.float64]:
        """``array`` as ``(n_times, n_entries, *trailing)``."""
        array = np.asarray(array, dtype=float)
        if array.size == 0:
            # No samples, so the entry count comes from the integrand
            return np.zeros((n_times, int(self.sum_node.size), *trailing))
        return array.reshape(n_times, -1, *trailing)

    def sample_times(self, t_pts: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        The discrete times a discrete sum samples its summand at.

        Parameters
        ----------
        t_pts : numpy.ndarray
            The solution times, ascending.

        Returns
        -------
        numpy.ndarray
            The discrete times within ``[t_pts[0], t_pts[-1]]``.
        """
        times = np.asarray(self.discrete_times, dtype=float)
        return times[(times >= t_pts[0]) & (times <= t_pts[-1])]

    def _join_grid(
        self, later: ProcessedVariableTimeIntegral, end: float, start: float
    ) -> ProcessedVariableTimeIntegral:
        """Keep each segment's own grid, including either's samples in a gap."""
        left, right = self.discrete_times, later.discrete_times
        if left is None or right is None or np.array_equal(left, right):
            return self
        times = np.union1d(
            left[(left < start) | (left == end)],
            right[(right > end) | (right == start)],
        )
        return replace(self, discrete_times=times)

    def sample_indices(
        self, t_pts: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.intp] | slice | None:
        """
        The indices of the solution times the integrand is sampled at.

        Parameters
        ----------
        t_pts : numpy.ndarray
            The solution times, ascending.

        Returns
        -------
        numpy.ndarray, slice or None
            ``slice(None)``, every time, for a continuous integral. For a discrete
            sum, one index per :meth:`sample_times`, or None if one of them is not
            in ``t_pts``.
        """
        if self.method == "continuous":
            return slice(None)
        indices, matched = _matching_times(t_pts, self.sample_times(t_pts))
        return indices if np.all(matched) else None

    def missing_times_message(
        self, var_name: str, t_pts: npt.NDArray[np.float64]
    ) -> str:
        """
        Why a discrete sum cannot be read when ``t_pts`` misses its discrete times.

        Parameters
        ----------
        var_name : str
            The name of the variable.
        t_pts : numpy.ndarray
            The solution (or output) times, ascending.

        Returns
        -------
        str
        """
        times = self.sample_times(t_pts)
        missing = times[~_matching_times(t_pts, times)[1]]
        return (
            f'Discrete-time-sum variable "{var_name}": {len(missing)} of its '
            f"discrete times (first: {_first_times(missing)}) are not solution "
            "times. Its sensitivities, and its value without Hermite interpolation "
            "data (as with `t_interp` or `output_variables`), need them to be. "
            "Include the discrete times in `t_interp` (or `t_eval`)."
        )

    def checked_sample_indices(
        self, var_name: str, t_pts: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.intp] | slice:
        """
        As :meth:`sample_indices`, but raise if a discrete time is not in ``t_pts``.

        Parameters
        ----------
        var_name : str
            The name of the variable.
        t_pts : numpy.ndarray
            The solution (or output) times, ascending.

        Returns
        -------
        numpy.ndarray or slice

        Raises
        ------
        :class:`pybamm.SolverError`
            If a discrete time within the span of ``t_pts`` is not one of them.
        """
        indices = self.sample_indices(t_pts)
        if indices is None:
            raise pybamm.SolverError(self.missing_times_message(var_name, t_pts))
        return indices

    def gap_times_message(self, var_name: str, times: npt.NDArray[np.float64]) -> str:
        """
        Why a discrete sum cannot be read when some of its times fall in a gap.

        Parameters
        ----------
        var_name : str
            The name of the variable.
        times : numpy.ndarray
            The discrete times between the solution's segments.

        Returns
        -------
        str
        """
        return (
            f'Discrete-time-sum variable "{var_name}": {len(times)} of its discrete '
            f"times (first: {_first_times(times)}) fall in a gap between the solution's "
            "segments, where it has no value. Solve over the gap, or leave those "
            "times out of the data."
        )

    def check_no_gaps(
        self,
        var_name: str,
        terms: TimeIntegralTerms,
        t_pts: npt.NDArray[np.float64],
    ) -> None:
        """
        Raise if a discrete sum has no term at one of its discrete times in the span
        of ``t_pts``.

        Parameters
        ----------
        var_name : str
            The name of the variable.
        terms : :class:`TimeIntegralTerms`
            The terms to check.
        t_pts : numpy.ndarray
            The solution times, ascending.

        Raises
        ------
        :class:`pybamm.SolverError`
            If a discrete time within the span of ``t_pts`` has no term.
        """
        if self.method == "continuous":
            return
        skipped = np.setdiff1d(self.sample_times(t_pts), terms.times)
        if skipped.size:
            raise pybamm.SolverError(self.gap_times_message(var_name, skipped))

    def warn_times_after_end(self, var_name: str, t_end: float) -> None:
        """
        Log a warning if a discrete sum has discrete times after ``t_end``.

        The sum leaves these times out, so a solution that ends before them,
        such as at an event, sums fewer terms.

        Parameters
        ----------
        var_name : str
            The name of the variable.
        t_end : float
            The time the solution ends at.
        """
        if self.method == "continuous":
            return
        times = np.asarray(self.discrete_times, dtype=float)
        n_after_end = np.count_nonzero(times > t_end)
        if n_after_end:
            pybamm.logger.warning(
                f'Discrete-time-sum variable "{var_name}": {n_after_end} of its '
                f"{times.size} discrete times are after the solution ends at "
                f"t = {t_end:g}, so the sum leaves them out."
            )

    def check_output_times(
        self,
        var_name: str,
        t_eval: npt.NDArray[np.float64],
        t_interp: npt.NDArray[np.float64],
    ) -> None:
        """
        Check an ``output_variables`` solve outputs at every discrete time in its span.

        Parameters
        ----------
        var_name : str
            The name of the variable.
        t_eval : numpy.ndarray
            The times the solve stops at.
        t_interp : numpy.ndarray
            The times the solve interpolates at, possibly empty.

        Raises
        ------
        :class:`pybamm.SolverError`
            If a discrete time within ``t_eval``'s span is in neither array.
        """
        if self.method == "continuous":
            return
        t_eval = np.asarray(t_eval, dtype=float)
        t_interp = np.asarray(t_interp, dtype=float)
        t_interp = t_interp[(t_interp >= t_eval[0]) & (t_interp <= t_eval[-1])]
        self.checked_sample_indices(var_name, np.union1d(t_eval, t_interp))

    def initial_condition_value(self, inputs: dict) -> npt.NDArray[np.float64]:
        """
        The initial condition for one input set, flattened.

        Parameters
        ----------
        inputs : dict
            The input parameters.

        Returns
        -------
        numpy.ndarray
        """
        initial_condition = self.initial_condition
        if isinstance(initial_condition, pybamm.Symbol):
            initial_condition = initial_condition.evaluate(inputs=inputs)
            if isinstance(initial_condition, bool) or not isinstance(
                initial_condition, int | float | np.number | np.ndarray
            ):
                raise TypeError(
                    "Time-integral initial condition must be a number or array, "
                    f"not {type(initial_condition).__name__}"
                )
        return np.asarray(initial_condition, dtype=float).reshape(-1)

    def initial_condition_sensitivities(
        self, inputs: dict, sensitivity_names: list[str]
    ) -> npt.NDArray[np.float64]:
        """
        The derivatives of the initial condition with respect to the inputs.

        Parameters
        ----------
        inputs : dict
            The input parameters.
        sensitivity_names : list of str
            The inputs to differentiate with respect to, in column order.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_initial_condition, n_p)``; zero for a constant.
        """
        initial_condition = self.initial_condition
        if not (
            isinstance(initial_condition, pybamm.Symbol)
            and initial_condition.has_symbol_of_classes(pybamm.InputParameter)
        ):
            size = self.initial_condition_value(inputs).size
            n_params = sum(_input_size(inputs[name]) for name in sensitivity_names)
            return np.zeros((size, n_params))
        jacobian = self._initial_condition_jacobian(
            initial_condition, inputs, tuple(sensitivity_names)
        )
        inputs_stacked = pybamm.solvers.base_solver.flatten_inputs(inputs)
        return jacobian(inputs_stacked).full()

    def _initial_condition_jacobian(
        self,
        initial_condition: pybamm.Symbol,
        inputs: dict,
        sensitivity_names: tuple[str, ...],
    ) -> casadi.Function:
        """``initial_condition``'s Jacobian, of the stacked inputs, cached by layout."""
        layout = tuple((name, _input_size(value)) for name, value in inputs.items())
        # Not a dataclass field, so equality and older pickles are unaffected
        cache = self.__dict__.setdefault("_initial_condition_jacobians", {})
        key = (layout, sensitivity_names)
        if key not in cache:
            symbols = {name: casadi.MX.sym(name, size) for name, size in layout}
            expression = initial_condition.to_casadi(
                casadi.MX.sym("t"), casadi.MX.sym("y", 0), inputs=symbols
            )
            parameters = casadi.vertcat(*(symbols[name] for name in sensitivity_names))
            cache[key] = casadi.Function(
                "dinitial_condition_dp",
                [casadi.vertcat(*symbols.values())],
                [casadi.jacobian(expression, parameters)],
            )
        return cache[key]

    def _sampled_terms(
        self,
        entries,
        t_pts,
        indices,
        sensitivities,
        names,
        breaks=None,
        *,
        boundary_sensitivities=None,
    ):
        """Sample values and their time-major sensitivity rows at the same times."""
        return self.terms(
            entries[indices],
            t_pts[indices],
            None if sensitivities is None else sensitivities[indices],
            names if sensitivities is not None else (),
            breaks=breaks,
            boundary_sensitivities=boundary_sensitivities,
        )

    def terms(
        self,
        entries: npt.ArrayLike,
        t_pts: npt.NDArray[np.float64],
        sensitivities: npt.ArrayLike | None = None,
        sensitivity_names: Sequence[str] = (),
        *,
        breaks: npt.NDArray[np.intp] | None = None,
        boundary_sensitivities: npt.ArrayLike | None = None,
    ) -> TimeIntegralTerms:
        """
        The terms the integral or sum adds up, from its integrand at sample times.

        Parameters
        ----------
        entries : array-like
            The integrand at each of ``t_pts``, time-major.
        t_pts : numpy.ndarray
            The sample times.
        sensitivities : array-like, optional
            The integrand's sensitivities at each sample time, time-major, of shape
            ``(n_t * n_entries, n_p)`` or ``(n_t, n_entries, n_p)``.
        sensitivity_names : sequence of str, optional
            The inputs the sensitivities are with respect to, in column order.
        breaks : numpy.ndarray, optional
            Indices where a new continuous integration interval starts after a gap.
        boundary_sensitivities : numpy.ndarray, optional
            A continuous integral's sensitivity to its moving first and last
            times, ``(n_entries, n_p)``, added to its term's.

        Returns
        -------
        :class:`TimeIntegralTerms`
            One term per discrete sample or uninterrupted integration interval.

        Raises
        ------
        :class:`pybamm.ShapeError`
            If ``boundary_sensitivities`` has a different size to the term's
            sensitivities.
        """
        n_times = len(t_pts)
        values = self._time_major(entries, n_times)
        if sensitivities is not None:
            n_params = np.shape(sensitivities)[-1]
            sensitivities = self._time_major(sensitivities, n_times, (n_params,))
        if self.method == "discrete":
            return TimeIntegralTerms(
                values,
                sensitivities,
                tuple(sensitivity_names),
                np.asarray(t_pts, dtype=float),
            )

        def integrate(samples):
            if breaks is None or not len(breaks):
                return self._sum_over_time(samples, t_pts)[np.newaxis]
            return np.stack(
                [
                    self._sum_over_time(segment, times)
                    for segment, times in zip(
                        np.split(samples, breaks), np.split(t_pts, breaks), strict=True
                    )
                ]
            )

        if sensitivities is not None:
            sensitivities = integrate(sensitivities)
            if boundary_sensitivities is not None:
                if np.size(boundary_sensitivities) != sensitivities[-1].size:
                    raise pybamm.ShapeError(
                        "A time integral's boundary sensitivities have shape "
                        f"{np.shape(boundary_sensitivities)}, not "
                        f"{sensitivities[-1].shape}."
                    )
                # The boundary correction already includes every segment.
                sensitivities[-1] += np.reshape(
                    boundary_sensitivities, sensitivities[-1].shape
                )
        return TimeIntegralTerms(
            integrate(values),
            sensitivities,
            tuple(sensitivity_names),
        )

    def join_terms(
        self, var_name: str, first: TimeIntegralTerms, later: TimeIntegralTerms
    ) -> TimeIntegralTerms:
        """
        The terms of two joined segments, counting a discrete time both hold once.

        Parameters
        ----------
        var_name : str
            The name of the variable, for error messages.
        first, later : :class:`TimeIntegralTerms`
            The terms of the earlier and later segments.

        Returns
        -------
        :class:`TimeIntegralTerms`
            Their terms, the earlier's kept where a discrete sum's overlap, as on a
            shared boundary. Sensitivities are kept only if both have them for the
            same inputs; if only one does, ``sensitivity_error`` says why.
        """
        keep = slice(None)
        times = first.times
        if self.method == "discrete":
            if (
                first.times.size
                and later.times.size
                and first.times[-1] == later.times[0]
            ):
                keep = slice(1, None)
            times = np.concatenate((first.times, later.times[keep]))
        sensitivities = None
        sensitivity_error = first.sensitivity_error or later.sensitivity_error
        if (
            first.sensitivities is not None
            and later.sensitivities is not None
            and first.sensitivity_names == later.sensitivity_names
        ):
            sensitivities = np.concatenate(
                (first.sensitivities, later.sensitivities[keep])
            )
        elif sensitivity_error is None and (
            first.sensitivities is not None or later.sensitivities is not None
        ):
            sensitivity_error = (
                f'Time-integral variable "{var_name}" has no sensitivities, as a '
                "segment it joins was solved without them or for other inputs."
            )
        return TimeIntegralTerms(
            np.concatenate((first.values, later.values[keep])),
            sensitivities,
            first.sensitivity_names if sensitivities is not None else (),
            times,
            sensitivity_error,
        )

    def integral_from_terms(
        self, terms: TimeIntegralTerms, inputs: dict
    ) -> npt.NDArray[np.float64]:
        """
        The integral or sum over every term, plus the initial condition.

        Parameters
        ----------
        terms : :class:`TimeIntegralTerms`
            The terms.
        inputs : dict
            The input parameters of the first segment.

        Returns
        -------
        numpy.ndarray
            One value per integrand entry.
        """
        total = terms.values.sum(axis=0)
        if total.size == 0:
            total = np.zeros(int(self.sum_node.size))
        return total + self.initial_condition_value(inputs)

    def value_from_terms(
        self, terms: TimeIntegralTerms, inputs: dict
    ) -> npt.NDArray[np.float64]:
        """
        The variable's value: its expression of the integral over every term.

        Parameters
        ----------
        terms : :class:`TimeIntegralTerms`
            The terms.
        inputs : dict
            The input parameters of the first segment.

        Returns
        -------
        numpy.ndarray
            The value, flattened.
        """
        the_integral = self.integral_from_terms(terms, inputs)
        if self.post_sum_node is None:
            return the_integral
        return np.asarray(
            self.post_sum_node.evaluate(0.0, the_integral[:, np.newaxis], None, inputs)
        ).reshape(-1)

    def sensitivities_from_terms(
        self, var_name: str, terms: TimeIntegralTerms, inputs: dict
    ) -> npt.NDArray[np.float64]:
        """
        The variable's sensitivities, by the chain rule through its expression.

        Parameters
        ----------
        var_name : str
            The name of the variable, for error messages.
        terms : :class:`TimeIntegralTerms`
            The terms, with sensitivities.
        inputs : dict
            The input parameters of the first segment.

        Returns
        -------
        numpy.ndarray
            Of shape ``(n_values, n_p)``.

        Raises
        ------
        :class:`pybamm.SolverError`
            If the terms have no sensitivities.
        """
        if terms.sensitivities is None:
            raise pybamm.SolverError(
                terms.sensitivity_error
                or f'Time-integral variable "{var_name}" has no sensitivities, as '
                "its solve did not compute them."
            )
        names = list(terms.sensitivity_names)
        n_params = terms.sensitivities.shape[-1]
        total = terms.sensitivities.sum(axis=0)
        if total.size == 0:
            total = np.zeros((int(self.sum_node.size), n_params))
        integral_sensitivities = total + self.initial_condition_sensitivities(
            inputs, names
        )
        if self.post_sum_node is None:
            return integral_sensitivities

        # The chain rule needs the post-sum expression's derivative at the integral
        integral = self.integral_from_terms(terms, inputs)
        p_casadi, p_casadi_stacked, inputs_stacked = _symbolic_inputs(inputs, names)
        y_casadi = casadi.MX.sym("y", integral.shape[0])
        sens_casadi = casadi.MX.sym("s_var", integral_sensitivities.shape)
        t_casadi = casadi.MX.sym("t")
        post_sum_casadi = self.post_sum_node.to_casadi(
            t_casadi, y_casadi, inputs={**inputs, **p_casadi}
        )

        dpost_dy = casadi.jacobian(post_sum_casadi, y_casadi)
        dpost_dp = casadi.jacobian(post_sum_casadi, p_casadi_stacked)
        sens = dpost_dy @ sens_casadi + dpost_dp
        sens_fun = casadi.Function(
            "sens_fun",
            [t_casadi, y_casadi, p_casadi_stacked, sens_casadi],
            [sens],
        )
        sens_values = sens_fun(0.0, integral, inputs_stacked, integral_sensitivities)
        return sens_values.full()

    def postfix_sum(
        self,
        entries: npt.ArrayLike,
        t_pts: npt.NDArray[np.float64],
        inputs: dict | None = None,
    ) -> npt.NDArray[np.float64]:
        """
        The integral or sum of the integrand, plus the initial condition.

        Deprecated, and will be removed in 27.2: use :meth:`terms` and
        :meth:`integral_from_terms`.

        Parameters
        ----------
        entries : array-like
            The integrand at each of ``t_pts``, time-major.
        t_pts : numpy.ndarray
            The sample times.
        inputs : dict, optional
            The input parameters, needed if the initial condition depends on them.

        Returns
        -------
        numpy.ndarray
            One value per integrand entry.
        """
        _warn_deprecated("postfix_sum")
        return self.integral_from_terms(self.terms(entries, t_pts), inputs or {})

    def postfix(
        self, entries: npt.ArrayLike, t_pts: npt.NDArray[np.float64], inputs: dict
    ) -> npt.NDArray[np.float64]:
        """
        The variable's value from its integrand at the sample times.

        Parameters
        ----------
        entries : array-like
            The integrand at each of ``t_pts``, time-major.
        t_pts : numpy.ndarray
            The sample times.
        inputs : dict
            The input parameters.

        Returns
        -------
        numpy.ndarray
            The value, flattened.
        """
        return self.value_from_terms(self.terms(entries, t_pts), inputs)

    def postfix_sensitivities(
        self,
        var_name: str,
        entries: npt.ArrayLike,
        t_pts: npt.NDArray[np.float64],
        inputs: dict,
        sensitivity_names: Sequence[str],
        sensitivities: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]:
        """
        Compute the sensitivities of the postfix sum or integral.

        Deprecated, and will be removed in 27.2: use :meth:`terms` and
        :meth:`sensitivities_from_terms`.

        Parameters
        ----------
        var_name : str
            The name of the variable, for error messages.
        entries : np.ndarray
            The integrand at each sample time, time-major, as passed to
            ``postfix``.
        t_pts : np.ndarray
            The sample times.
        inputs : dict
            The input parameters.
        sensitivity_names : list of str
            The inputs the sensitivities are with respect to, in column order.
        sensitivities : np.ndarray
            The sensitivities of the integrand at each sample time, of shape
            ``(n_t * n_entries, n_p)``, time-major.

        Returns
        -------
        np.ndarray
            The sensitivities of the postfix value, of shape ``(n_values, n_p)``.
        """
        _warn_deprecated("postfix_sensitivities")
        terms = self.terms(entries, t_pts, sensitivities, sensitivity_names)
        return self.sensitivities_from_terms(var_name, terms, inputs)

    @staticmethod
    def to_post_sum_expr(
        var: pybamm.Symbol,
        integral_node: pybamm.ExplicitTimeIntegral | pybamm.DiscreteTimeSum,
        nstates: int,
    ) -> pybamm.Symbol:
        """Replace the integral by a state vector in the surrounding expression."""
        if var == integral_node:
            # If the variable is the integral node itself, return a state vector
            return pybamm.StateVector(slice(0, nstates))

        # Should not be any time or state vector nodes in the children
        if any(isinstance(c, pybamm.Time | pybamm.StateVector) for c in var.children):
            raise ValueError(
                "For expressions containing time integrals, "
                "time or state vector nodes should only appear within the "
                "time integral node. "
            )
        new_children = [
            ProcessedVariableTimeIntegral.to_post_sum_expr(c, integral_node, nstates)
            for c in var.children
        ]
        return var.create_copy(new_children)

    @staticmethod
    def find_sum_node(
        var: pybamm.Symbol,
    ) -> pybamm.ExplicitTimeIntegral | pybamm.DiscreteTimeSum | None:
        """
        The time integral or discrete sum node in ``var``.

        Parameters
        ----------
        var : :class:`pybamm.Symbol`
            The variable's expression.

        Returns
        -------
        :class:`pybamm.ExplicitTimeIntegral`, :class:`pybamm.DiscreteTimeSum` or None
            None if ``var`` has none.

        Raises
        ------
        ValueError
            If ``var`` has more than one.
        """
        integral_types = (pybamm.ExplicitTimeIntegral, pybamm.DiscreteTimeSum)
        if not var.has_symbol_of_classes(integral_types):
            return None

        sum_node = None
        for node in var.pre_order():
            if isinstance(node, integral_types):
                if sum_node is not None:
                    raise ValueError(
                        "More than one time integral node found in the variable"
                        f" {var.name}. Only one time integral node is allowed."
                    )
                sum_node = node
        return sum_node

    @staticmethod
    def _check_supported(var: pybamm.Symbol) -> None:
        """Raise unless ``var`` is 0D or varies in one spatial dimension."""
        shape = var.shape
        mesh = var.mesh
        is_0d = len(shape) == 0 or shape[0] == 1
        is_1d = isinstance(mesh, pybamm.SubMesh1D) and var.size in (
            mesh.npts,
            mesh.npts + 1,
        )
        if not (is_0d or is_1d):
            domains = {level: d for level, d in var.domains.items() if d}
            raise NotImplementedError(
                "A variable holding a time integral must be 0D or vary in one "
                f"spatial dimension, not have shape {shape} on domains {domains}. "
                "Reduce the integrand, or the integral, to fewer dimensions."
            )

    @staticmethod
    def from_pybamm_var(
        var: pybamm.Symbol,
        nstates: int,
    ) -> ProcessedVariableTimeIntegral | None:
        """Extract the time integral of a variable, if present."""
        sum_node = ProcessedVariableTimeIntegral.find_sum_node(var)
        if sum_node is None:
            return None
        ProcessedVariableTimeIntegral._check_supported(var)
        if sum_node == var:
            post_sum_node = None
        else:
            post_sum_node = ProcessedVariableTimeIntegral.to_post_sum_expr(
                var, sum_node, sum_node.size
            )
        if isinstance(sum_node, pybamm.DiscreteTimeSum):
            return ProcessedVariableTimeIntegral(
                method="discrete",
                post_sum_node=post_sum_node,
                sum_node=sum_node,
                initial_condition=0.0,
                discrete_times=sum_node.sum_times,
            )
        # Kept symbolic: it may depend on inputs, which change between solves
        return ProcessedVariableTimeIntegral(
            method="continuous",
            post_sum_node=post_sum_node,
            sum_node=sum_node,
            initial_condition=sum_node.initial_condition,
            discrete_times=None,
        )


def _warn_deprecated(method_name):
    """Warn that a ``ProcessedVariableTimeIntegral`` method is deprecated."""
    warnings.warn(
        f"`ProcessedVariableTimeIntegral.{method_name}` is deprecated and will be "
        "removed in 27.2.",
        DeprecationWarning,
        stacklevel=3,
    )


def _matching_times(t_pts, times):
    """The index of each of ``times`` in ``t_pts``, and whether it is one of them."""
    indices = np.clip(np.searchsorted(t_pts, times), 0, len(t_pts) - 1)
    return indices, t_pts[indices] == times


def _first_times(times):
    """The first three of ``times`` at full precision, so near-equal times differ."""
    return "[" + ", ".join(repr(float(time)) for time in times[:3]) + "]"


def _symbolic_inputs(inputs, sensitivity_names):
    """CasADi symbols for the sensitivity inputs, stacked, and their values."""
    p_casadi = {
        name: casadi.MX.sym(name, _input_size(inputs[name]))
        for name in sensitivity_names
    }
    p_stacked = casadi.vertcat(*p_casadi.values())
    values_stacked = casadi.vertcat(*[inputs[name] for name in sensitivity_names])
    return p_casadi, p_stacked, values_stacked


def _input_size(value):
    """The number of sensitivity parameters an input value holds."""
    return value.shape[0] if isinstance(value, np.ndarray) else 1
