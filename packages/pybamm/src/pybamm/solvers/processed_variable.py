import functools
import warnings

import numpy as np

import pybamm
from pybamm.solvers.grid_interpolation import RectilinearGrid
from pybamm.solvers.variable_observer import (
    as_observer,
    fill_gaps,
    pack_sensitivity_dict,
    time_integral_boundary_sensitivities,
)

from .base_processed_variable import BaseProcessedVariable


def _deprecated_leaves_keyword(init):
    """Accept the deprecated ``base_variables_casadi`` keyword as ``observer``."""

    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        if "base_variables_casadi" in kwargs:
            if "observer" in kwargs or len(args) > 2:
                raise TypeError(
                    "Pass the CasADi functions once, as `observer` (not also as "
                    "`base_variables_casadi`)."
                )
            warnings.warn(
                "The `base_variables_casadi` argument is deprecated and will be "
                "removed in a future release; pass the CasADi functions as "
                "`observer` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs["observer"] = kwargs.pop("base_variables_casadi")
        return init(self, *args, **kwargs)

    return wrapper


class ProcessedVariable(BaseProcessedVariable):
    """
    An object that can be evaluated at arbitrary (scalars or vectors) t and x, and
    returns the (interpolated) value of the base variable at that t and x.

    Parameters
    ----------
    name : str
        The name of the variable
    base_variables : list of :class:`pybamm.Symbol`
        A list of base variables with a method `evaluate(t,y)`, each entry of which
        returns the value of that variable for that particular sub-solution.
        A Solution can be comprised of sub-solutions which are the solutions of
        different models.
        Note that this can be any kind of node in the expression tree, not
        just a :class:`pybamm.Variable`.
        When evaluated, returns an array of size (m,n)
    observer : :class:`pybamm.solvers.variable_observer.VariableObserver`
        Evaluates the variable's per-sub-solution leaves, which for a time
        integral are its integrand's. A bare list of :class:`casadi.Function` is
        accepted and wrapped in a :class:`CasadiObserver`, one function per
        sub-solution. Passing it as ``base_variables_casadi`` is deprecated.
    solution : :class:`pybamm.Solution`
        The solution object to be used to create the processed variables
    time_integral : :class:`pybamm.ProcessedVariableTimeIntegral`, optional
        Not none if the variable holds a time integral (default is None)
    """

    # Default for a variable pickled before its time integral kept its terms
    _terms_with_sensitivities = None

    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral: pybamm.ProcessedVariableTimeIntegral | None = None,
    ):
        self._name = name
        self.base_variables = base_variables
        self._observer = as_observer(observer)

        self.all_ts = solution.all_ts
        self.all_ys = solution.all_ys
        self.all_yps = solution.all_yps
        self.all_inputs = solution.all_inputs
        self.all_inputs_stacked = solution.all_inputs_stacked
        self.sensitivity_names = solution.sensitivity_names

        self.mesh = base_variables[0].mesh
        self.domain = base_variables[0].domain
        self.domains = base_variables[0].domains
        self.time_integral = time_integral

        # Process spatial variables
        geometry = solution.all_models[0].geometry
        self.spatial_variables = {}
        for domain_level, domain_names in self.domains.items():
            variables = []
            for domain in domain_names:
                variables += list(geometry[domain].keys())
            self.spatial_variables[domain_level] = variables

        # Sensitivity starts off uninitialized, only set when called
        self._sensitivities = None
        self._terms_with_sensitivities = None
        self.all_solution_sensitivities = solution._all_sensitivities
        self._sensitivity_mismatch = getattr(solution, "_sensitivity_mismatch", None)
        # How each segment's first and last time move with the inputs, and, for a
        # first or last state, how its time moves
        self.all_time_sensitivities = solution._segment_time_sensitivities()
        self.point_time_sensitivities = solution._point_time_sensitivities

        # Store time
        self.t_pts = solution.t

        # Evaluate base variable at initial time
        self.base_eval_shape = self.base_variables[0].shape
        self.base_eval_size = self.base_variables[0].size

        self._entries_raw = None
        self._entries_for_interp_raw = None
        self._coords_raw = None

    def __getstate__(self):
        state = self.__dict__.copy()
        # Rebuilt on use, so saved files do not depend on the grid's class
        state.pop("_grid_raw", None)
        return state

    def __setstate__(self, state):
        state = dict(state)
        # Pickled before observers existed: the leaves are a bare attribute.
        leaves = state.pop("base_variables_casadi", None)
        if "_observer" not in state:
            state["_observer"] = as_observer(leaves)
        # A variable pickled by 26.10 or earlier may hold an unused xarray cache
        state.pop("_xr_array_raw", None)
        self.__dict__.update(state)

    @property
    def base_variables_casadi(self):
        """The per-sub-solution CasADi functions (deprecated)."""
        warnings.warn(
            "`ProcessedVariable.base_variables_casadi` is deprecated and will be "
            "removed in a future release; evaluate the variable by calling it.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._observer.leaves

    def initialise(self):
        if self.entries_raw_initialized:
            return

        if self.time_integral is not None:
            self.time_integral.warn_times_after_end(self._name, self.t_pts[-1])
        entries = self.observe_raw()

        # A time integral holds one value per entry, at the final time
        t = self.t_pts if self.time_integral is None else self.t_pts[-1:]
        entries_for_interp, coords = self._interp_setup(entries, t)

        self._entries_raw = entries
        self._entries_for_interp_raw = entries_for_interp
        self._coords_raw = coords

    def observe_and_interp(self, t, fill_value):
        """
        Interpolate the variable at the given time points and y values.
        t must be a sorted array of time points. Times between sub-solutions
        are placed as :meth:`_resolve_gaps` describes.
        """
        t, in_gap = self._resolve_gaps(t)
        if in_gap is None:
            processed_entries = self._observe_postfix(self._observe_hermite(t), t)
        else:
            processed_entries = np.empty(self._shape(t))
            covered = ~in_gap
            if covered.any():
                t_covered = t[covered]
                processed_entries[..., covered] = self._observe_postfix(
                    self._observe_hermite(t_covered), t_covered
                )

        tf = self.t_pts[-1]
        if t[-1] > tf and fill_value != "extrapolate":
            # fill the rest
            idx = np.searchsorted(t, tf, side="right")
            processed_entries[..., idx:] = fill_value

        return fill_gaps(processed_entries, in_gap, fill_value)

    def _resolve_gaps(self, t):
        """Place times that fall between the variable's sub-solutions.

        A time in a round-off gap, as left around a discontinuity, takes the
        value at the end of the earlier sub-solution (the left limit); one in a
        longer gap, as left by ``save_at_cycles``, has no value.

        Parameters
        ----------
        t : numpy.ndarray
            Query times.

        Returns
        -------
        t : numpy.ndarray
            The times, with those in round-off gaps moved.
        in_gap : numpy.ndarray of bool or None
            Which times lie in a longer gap, or None if none do.
        """
        return self._observer.resolve_gaps(self, t)

    def observe_raw(self):
        """
        Evaluate the base variable at the given time points and y values.
        """
        if self.time_integral is not None:
            return self._observe_time_integral()
        t = self.t_pts
        return self._observe_postfix(self._observe_raw(), t)

    @property
    def has_t_additive(self) -> bool:
        """Whether ``t_pts`` includes times without stored states."""
        return len(self.t_pts) != sum(len(t) for t in self.all_ts)

    def _observe_time_integral(self):
        """The time integral's value, shaped like the variable at one time."""
        t, integrand = self._time_integral_samples()
        value = self.time_integral.postfix(integrand.T, t, self.all_inputs[0])
        return value.reshape(self._shape(self.t_pts[-1:]))

    def _time_integral_samples(self):
        """The sample times, and the integrand at each of them as a column.

        Raises
        ------
        :class:`pybamm.SolverError`
            If a discrete time falls in a gap between sub-solutions, or is not a
            solution time and the solution has no Hermite interpolation data.
        """
        time_integral = self.time_integral
        self._check_time_integral_gaps()
        indices = time_integral.sample_indices(self.t_pts)
        if indices is not None:
            return self.t_pts[indices], self._observe_raw()[:, indices]
        if not self.hermite_interpolation:
            raise pybamm.SolverError(
                time_integral.missing_times_message(self._name, self.t_pts)
            )
        # Interpolate the summand to the discrete times the solver did not stop
        # at, taking the left limit at one in a round-off gap as other reads do
        t = time_integral.sample_times(self.t_pts)
        return t, self._observe_hermite(self._resolve_gaps(t)[0])

    def _check_time_integral_gaps(self):
        """Raise if a discrete time falls in a gap between sub-solutions."""
        time_integral = self.time_integral
        if time_integral.method == "continuous":
            return
        t = time_integral.sample_times(self.t_pts)
        in_gap = self._resolve_gaps(t)[1]
        if in_gap is not None:
            raise pybamm.SolverError(
                time_integral.gap_times_message(self._name, t[in_gap])
            )

    def _time_integral_terms(self, integrand_sensitivities=None):
        """The terms the time integral adds up, with sensitivities if given."""
        time_integral = self.time_integral
        positions = None
        if time_integral.method == "discrete":
            positions = time_integral.sample_positions(self.t_pts)
        if integrand_sensitivities is None:
            t, integrand = self._time_integral_samples()
            return time_integral.terms(integrand.T, t, positions=positions)
        self._check_time_integral_gaps()
        t_pts = self.t_pts
        indices = time_integral.checked_sample_indices(self._name, t_pts)
        n_params = integrand_sensitivities.shape[1]
        # Rows are time-major: one block of the integrand's entries per time
        rows = integrand_sensitivities.reshape(len(t_pts), -1, n_params)[indices]
        integrand = self._observe_raw().T
        boundary = None
        if time_integral.method == "continuous":
            boundary = time_integral_boundary_sensitivities(
                self, integrand, self.sensitivity_names
            )
        return time_integral.terms(
            integrand[indices],
            t_pts[indices],
            rows,
            self.sensitivity_names,
            positions,
            boundary,
        )

    def _time_integral_sensitivities(self, integrand_sensitivities):
        """The time integral's ``"all"`` sensitivities, from its integrand's."""
        # Kept for as_computed, which joins these terms rather than their sum
        self._terms_with_sensitivities = self._time_integral_terms(
            integrand_sensitivities
        )
        return self.time_integral.sensitivities_from_terms(
            self._name, self._terms_with_sensitivities, self.all_inputs[0]
        )

    def _terms_for_computed(self):
        """The time integral's terms, with sensitivities if the solve has them."""
        if not (self.all_solution_sensitivities and len(self.all_inputs[0])):
            return self._time_integral_terms()
        if self._terms_with_sensitivities is None:
            self.initialise_sensitivity_explicit_forward()
        return self._terms_with_sensitivities

    @property
    def _leaf_expressions(self):
        """Each segment's expression the leaves evaluate: a time integral's integrand."""
        if self.time_integral is None:
            return self.base_variables
        find_sum_node = pybamm.ProcessedVariableTimeIntegral.find_sum_node
        # A variable pickled by 26.11 or earlier holds the integrands themselves
        return [
            variable
            if (sum_node := find_sum_node(variable)) is None
            else sum_node.child
            for variable in self.base_variables
        ]

    def _leaf_shape(self, t):
        """The shape the leaves are observed in: a time integral's integrand, flat."""
        if self.time_integral is None:
            return self._shape(t)
        return [int(self.time_integral.sum_node.size), len(t)]

    def _observe_raw(self):
        # Hermite interpolation fills in the times without stored states
        if self.has_t_additive:
            return self._observe_hermite(self.t_pts)
        return self._observer.observe_raw(self)

    def _observe_hermite(self, t):
        return self._observer.observe_hermite(self, t)

    def _observe_postfix(self, entries, t):
        return entries

    def _interp_setup(self, entries, t):
        raise NotImplementedError  # pragma: no cover

    def _shape(self, t):
        raise NotImplementedError  # pragma: no cover

    def _process_spatial_variable_names(self, spatial_variable):
        if len(spatial_variable) == 0:
            return None

        # Extract names
        raw_names = []
        for var in spatial_variable:
            # Ignore tabs in domain names
            if var == "tabs":
                continue
            if isinstance(var, str):
                raw_names.append(var)
            else:
                raw_names.append(var.name)

        # Rename battery variables to match PyBaMM convention
        if all(var.startswith("r") for var in raw_names):
            return "r"
        elif all(var.startswith("x") for var in raw_names):
            return "x"
        elif all(var.startswith("R") for var in raw_names):
            return "R"
        elif len(raw_names) == 1:
            return raw_names[0]
        else:
            raise NotImplementedError(
                f"Spatial variable name not recognized for {spatial_variable}"
            )

    def __call__(
        self,
        t=None,
        x=None,
        r=None,
        y=None,
        z=None,
        R=None,
        fill_value=np.nan,
    ):
        if self.time_integral is not None:
            # A time integral has one value for the whole solution, whatever t is
            self.initialise()
            if all(arg is None for arg in (x, r, y, z, R)):
                return self._entries_raw
            return self._interpolate(
                self._entries_for_interp_raw,
                self._grid_raw,
                None,
                x,
                r,
                y,
                z,
                R,
                fill_value,
            )

        # Check to see if we are interpolating exactly onto the raw solution time points
        t_observe, observe_raw = self._check_observe_raw(t)

        # Check if the time points are sorted and unique
        is_sorted = observe_raw or _is_sorted(t_observe)

        # Sort them if not
        if not is_sorted:
            idxs_sort = np.argsort(t_observe)
            t_observe = t_observe[idxs_sort]

        hermite_time_interp = self.hermite_interpolation and not observe_raw

        if hermite_time_interp:
            entries = self.observe_and_interp(t_observe, fill_value)

        spatial_interp = any(a is not None for a in [x, r, y, z, R])

        grid_interp = spatial_interp or not hermite_time_interp

        if grid_interp:
            in_gap = None
            if hermite_time_interp:
                # Already interpolated in time
                t = None
                entries_for_interp, coords = self._interp_setup(entries, t_observe)
                grid = RectilinearGrid(coords)
            else:
                self.initialise()
                entries_for_interp, grid = self._entries_for_interp_raw, self._grid_raw
                if not observe_raw and t is not None and np.ndim(t) <= 1:
                    # Linear interpolation would bridge gaps between sub-solutions
                    t, in_gap = self._resolve_gaps(t)
                    if np.ndim(t) == 0:
                        t = float(t)

            processed_entries = self._interpolate(
                entries_for_interp,
                grid,
                t,
                x,
                r,
                y,
                z,
                R,
                fill_value,
            )
            processed_entries = fill_gaps(processed_entries, in_gap, fill_value)
        else:
            processed_entries = entries

        # Only the Hermite route sorts t; the grid route keeps the caller's order
        if not is_sorted and hermite_time_interp:
            idxs_unsort = np.empty_like(idxs_sort)
            idxs_unsort[idxs_sort] = np.arange(len(t_observe))

            processed_entries = processed_entries[..., idxs_unsort]

        # Remove a singleton time dimension if we interpolate in time with hermite
        if hermite_time_interp and t_observe.size == 1:
            processed_entries = np.squeeze(processed_entries, axis=-1)

        return processed_entries

    def _interpolate(
        self,
        entries_for_interp,
        grid,
        t=None,
        x=None,
        r=None,
        y=None,
        z=None,
        R=None,
        fill_value=None,
    ):
        """
        Evaluate the variable at arbitrary *dimensional* t (and x, r, y, z and/or R),
        using linear interpolation
        """
        queries = {"t": t, "x": x, "r": r, "y": y, "z": z, "R": R}
        queries = {key: value for key, value in queries.items() if value is not None}
        return grid.interpolate(entries_for_interp, queries, fill_value)

    @functools.cached_property
    def _grid_raw(self):
        """The grid of the raw entries, kept so each axis is checked only once."""
        self.initialise()
        return RectilinearGrid(self._coords_raw)

    def _check_observe_raw(self, t):
        """
        Checks if the raw data should be observed exactly at the solution time points

        Args:
            t (np.ndarray, list, None): time points to observe

        Returns:
            t_observe (np.ndarray): time points to observe
            observe_raw (bool): True if observing the raw data
        """
        observe_raw = (t is None) or (
            np.asarray(t).size == len(self.t_pts) and np.all(t == self.t_pts)
        )

        if observe_raw:
            t_observe = self.t_pts
        elif not isinstance(t, np.ndarray) or t.ndim == 0:
            if not isinstance(t, list):
                t = [t]
            t_observe = np.array(t)
        else:
            t_observe = t

        # The earliest time, which need not be the first
        if np.min(t_observe) < self.t_pts[0]:
            raise ValueError(
                "The interpolation points must be greater than or equal to the initial solution time"
            )

        return t_observe, observe_raw

    @property
    def entries(self):
        """
        Returns the raw data entries of the processed variable. If the processed
        variable has not been initialized (i.e. the entries have not been
        calculated), then the processed variable is initialized first.
        """
        self.initialise()
        return self._entries_raw

    @property
    def data(self):
        """Same as entries, but different name"""
        return self.entries

    @property
    def entries_raw_initialized(self):
        return self._entries_raw is not None

    @property
    def sensitivities(self):
        """
        Returns a dictionary of sensitivities for each input parameter.
        The keys are the input parameters, and the value is a matrix of size
        (n_x * n_t, n_p), where n_x is the number of states, n_t is the number of time
        points, and n_p is the size of the input parameter

        Raises
        ------
        :class:`pybamm.SolverError`
            If the solve calculated no sensitivities, or the solution joins
            segments solved for sensitivities to different parameters.
        """
        if self._sensitivity_mismatch is None and len(self.all_inputs[0]) == 0:
            # No inputs, so nothing to be sensitive to
            return {}
        if self._sensitivities is None:
            self._check_sensitivities_available(
                bool(self.all_solution_sensitivities), self._name
            )
            self.initialise_sensitivity_explicit_forward()
        return self._sensitivities

    def initialise_sensitivity_explicit_forward(self):
        "Set up the sensitivity dictionary"
        sensitivities = self._observer.sensitivities(self)
        if self.time_integral is not None:
            sensitivities = pack_sensitivity_dict(
                self._time_integral_sensitivities(np.asarray(sensitivities["all"])),
                self.sensitivity_names,
            )
        self._sensitivities = sensitivities

    def _is_discrete_time_method(self):
        """Check if using discrete time integral method"""
        return (
            self.time_integral is not None and self.time_integral.method == "discrete"
        )

    @property
    def hermite_interpolation(self):
        return self.all_yps is not None

    def as_computed(self):
        """
        Allows a ProcessedVariable to be converted to a ComputedProcessedVariable for
        use together, e.g. when using a last state solution with a new simulation running
        with output variables in the solver.
        """
        sensitivities = self._sensitivities
        if (
            sensitivities is None
            and self.all_solution_sensitivities
            and self.time_integral is None
        ):
            sensitivities = self.sensitivities

        def _stub_solution(self):
            """
            Return a lightweight object that looks like the parts of
            `pybamm.Solution` required by ProcessedVariableComputed, but without
            keeping the full state vector in memory.
            """

            class StubSolution:
                def __init__(self, ts, ys, inputs, inputs_stacked, t_pts):
                    self.all_ts = ts
                    self.all_ys = ys
                    self.all_inputs = inputs
                    self.all_inputs_stacked = inputs_stacked
                    self.t = t_pts

            return StubSolution(
                self.all_ts,
                self.all_ys,
                self.all_inputs,
                self.all_inputs_stacked,
                self.t_pts,
            )

        terms, read_error = None, None
        if self.time_integral is None:
            # Rows as an output_variables solve returns them: before per-class reordering
            observed = self._observe_raw()
            base_data = [observed.reshape(-1, len(self.t_pts), order="F").T]
        else:
            # output_variables keeps a time integral as the terms it adds up, and
            # reads its value and sensitivities from them
            base_data = []
            sensitivities = None
            try:
                terms = self._terms_for_computed()
            except pybamm.SolverError as error:
                # Raise on read, as an output_variables solve's variable would
                read_error = (pybamm.SolverError, str(error))

        cpv = pybamm.ProcessedVariableComputed(
            self.base_variables,
            self._observer.leaves,
            base_data,
            _stub_solution(self),
            time_integral=self.time_integral,
            name=self._name,
            read_error=read_error,
            time_integral_terms=terms,
        )

        # add sensitivities if they exist
        if sensitivities:
            cpv._sensitivities = sensitivities
        cpv._sensitivity_mismatch = self._sensitivity_mismatch

        return cpv


class ProcessedVariable0D(ProcessedVariable):
    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral: pybamm.ProcessedVariableTimeIntegral | None = None,
    ):
        self.dimensions = 0
        super().__init__(
            name,
            base_variables,
            observer,
            solution,
            time_integral=time_integral,
        )

    def _interp_setup(self, entries, t):
        # save attributes for interpolation
        entries_for_interp = entries
        coords_for_interp = {"t": t}

        return entries_for_interp, coords_for_interp

    def _shape(self, t):
        return [len(t)]


class ProcessedVariable1D(ProcessedVariable):
    """
    An object that can be evaluated at arbitrary (scalars or vectors) t and x, and
    returns the (interpolated) value of the base variable at that t and x.

    Parameters
    ----------
    variable : str
        The name of the variable
    base_variables : list of :class:`pybamm.Symbol`
        A list of base variables with a method `evaluate(t,y)`, each entry of which
        returns the value of that variable for that particular sub-solution.
        A Solution can be comprised of sub-solutions which are the solutions of
        different models.
        Note that this can be any kind of node in the expression tree, not
        just a :class:`pybamm.Variable`.
        When evaluated, returns an array of size (m,n)
    observer : :class:`pybamm.solvers.variable_observer.VariableObserver`
        Evaluates the variable's per-sub-solution leaves; a list of
        :class:`casadi.Function` is also accepted.
    solution : :class:`pybamm.Solution`
        The solution object to be used to create the processed variables
    """

    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral: pybamm.ProcessedVariableTimeIntegral | None = None,
    ):
        self.dimensions = 1
        super().__init__(
            name,
            base_variables,
            observer,
            solution,
            time_integral=time_integral,
        )

    def _interp_setup(self, entries, t):
        # Get node and edge values
        nodes = self.mesh.nodes
        edges = self.mesh.edges
        if entries.shape[0] == len(nodes):
            space = nodes
        elif entries.shape[0] == len(edges):
            space = edges

        # add points outside domain for extrapolation to boundaries
        extrap_space_left = np.array([2 * space[0] - space[1]])
        extrap_space_right = np.array([2 * space[-1] - space[-2]])
        space = np.concatenate([extrap_space_left, space, extrap_space_right])
        extrap_entries_left = 2 * entries[0] - entries[1]
        extrap_entries_right = 2 * entries[-1] - entries[-2]
        entries_for_interp = np.vstack(
            [extrap_entries_left, entries, extrap_entries_right]
        )

        # assign attributes for reference (either x_sol or r_sol)
        self.spatial_variable_names = {
            k: self._process_spatial_variable_names(v)
            for k, v in self.spatial_variables.items()
        }
        self.first_dimension = self.spatial_variable_names["primary"]

        # assign attributes for reference
        pts_for_interp = space
        self.internal_boundaries = self.mesh.internal_boundaries

        # Set first_dim_pts to edges for nicer plotting
        self.first_dim_pts = edges

        # save attributes for interpolation
        coords_for_interp = {self.first_dimension: pts_for_interp, "t": t}

        return entries_for_interp, coords_for_interp

    def _shape(self, t):
        t_size = len(t)
        space_size = self.base_eval_shape[0]
        return [space_size, t_size]


class ProcessedVariable2D(ProcessedVariable):
    """
    An object that can be evaluated at arbitrary (scalars or vectors) t and x, and
    returns the (interpolated) value of the base variable at that t and x.

    Parameters
    ----------
    variable : str
        The name of the variable
    base_variables : list of :class:`pybamm.Symbol`
        A list of base variables with a method `evaluate(t,y)`, each entry of which
        returns the value of that variable for that particular sub-solution.
        A Solution can be comprised of sub-solutions which are the solutions of
        different models.
        Note that this can be any kind of node in the expression tree, not
        just a :class:`pybamm.Variable`.
        When evaluated, returns an array of size (m,n)
    observer : :class:`pybamm.solvers.variable_observer.VariableObserver`
        Evaluates the variable's per-sub-solution leaves; a list of
        :class:`casadi.Function` is also accepted.
    solution : :class:`pybamm.Solution`
        The solution object to be used to create the processed variables
    """

    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral: pybamm.ProcessedVariableTimeIntegral | None = None,
    ):
        self.dimensions = 2
        super().__init__(
            name,
            base_variables,
            observer,
            solution,
            time_integral=time_integral,
        )
        first_dim_nodes = self.mesh.nodes
        first_dim_edges = self.mesh.edges
        second_dim_nodes = self.base_variables[0].secondary_mesh.nodes
        if self.base_eval_size // len(second_dim_nodes) == len(first_dim_nodes):
            first_dim_pts = first_dim_nodes
        elif self.base_eval_size // len(second_dim_nodes) == len(first_dim_edges):
            first_dim_pts = first_dim_edges

        second_dim_pts = second_dim_nodes
        self.first_dim_size = len(first_dim_pts)
        self.second_dim_size = len(second_dim_pts)

    def _interp_setup(self, entries, t):
        """
        Initialise a 2D object that depends on x and r, x and z, x and R, or R and r.
        """
        first_dim_nodes = self.mesh.nodes
        first_dim_edges = self.mesh.edges
        second_dim_nodes = self.base_variables[0].secondary_mesh.nodes
        second_dim_edges = self.base_variables[0].secondary_mesh.edges
        if self.base_eval_size // len(second_dim_nodes) == len(first_dim_nodes):
            first_dim_pts = first_dim_nodes
        elif self.base_eval_size // len(second_dim_nodes) == len(first_dim_edges):
            first_dim_pts = first_dim_edges

        second_dim_pts = second_dim_nodes

        # add points outside first dimension domain for extrapolation to
        # boundaries
        extrap_space_first_dim_left = np.array(
            [2 * first_dim_pts[0] - first_dim_pts[1]]
        )
        extrap_space_first_dim_right = np.array(
            [2 * first_dim_pts[-1] - first_dim_pts[-2]]
        )
        first_dim_pts = np.concatenate(
            [extrap_space_first_dim_left, first_dim_pts, extrap_space_first_dim_right]
        )
        extrap_entries_left = np.expand_dims(2 * entries[0] - entries[1], axis=0)
        extrap_entries_right = np.expand_dims(2 * entries[-1] - entries[-2], axis=0)
        entries_for_interp = np.concatenate(
            [extrap_entries_left, entries, extrap_entries_right], axis=0
        )

        # add points outside second dimension domain for extrapolation to
        # boundaries
        extrap_space_second_dim_left = np.array(
            [2 * second_dim_pts[0] - second_dim_pts[1]]
        )
        extrap_space_second_dim_right = np.array(
            [2 * second_dim_pts[-1] - second_dim_pts[-2]]
        )
        second_dim_pts = np.concatenate(
            [
                extrap_space_second_dim_left,
                second_dim_pts,
                extrap_space_second_dim_right,
            ]
        )
        extrap_entries_second_dim_left = np.expand_dims(
            2 * entries_for_interp[:, 0, :] - entries_for_interp[:, 1, :], axis=1
        )
        extrap_entries_second_dim_right = np.expand_dims(
            2 * entries_for_interp[:, -1, :] - entries_for_interp[:, -2, :], axis=1
        )
        entries_for_interp = np.concatenate(
            [
                extrap_entries_second_dim_left,
                entries_for_interp,
                extrap_entries_second_dim_right,
            ],
            axis=1,
        )

        self.spatial_variable_names = {
            k: self._process_spatial_variable_names(v)
            for k, v in self.spatial_variables.items()
        }

        self.first_dimension = self.spatial_variable_names["primary"]
        self.second_dimension = self.spatial_variable_names["secondary"]

        # assign attributes for reference
        first_dim_pts_for_interp = first_dim_pts
        second_dim_pts_for_interp = second_dim_pts

        # Set pts to edges for nicer plotting
        self.first_dim_pts = first_dim_edges
        self.second_dim_pts = second_dim_edges

        # save attributes for interpolation
        coords_for_interp = {
            self.first_dimension: first_dim_pts_for_interp,
            self.second_dimension: second_dim_pts_for_interp,
            "t": t,
        }

        return entries_for_interp, coords_for_interp

    def _shape(self, t):
        first_dim_size = self.first_dim_size
        second_dim_size = self.second_dim_size
        t_size = len(t)
        return [first_dim_size, second_dim_size, t_size]


class ProcessedVariable2DSciKitFEM(ProcessedVariable2D):
    """
    An object that can be evaluated at arbitrary (scalars or vectors) t and x, and
    returns the (interpolated) value of the base variable at that t and x.

    Parameters
    ----------
    variable : str
        The name of the variable
    base_variables : list of :class:`pybamm.Symbol`
        A list of base variables with a method `evaluate(t,y)`, each entry of which
        returns the value of that variable for that particular sub-solution.
        A Solution can be comprised of sub-solutions which are the solutions of
        different models.
        Note that this can be any kind of node in the expression tree, not
        just a :class:`pybamm.Variable`.
        When evaluated, returns an array of size (m,n)
    observer : :class:`pybamm.solvers.variable_observer.VariableObserver`
        Evaluates the variable's per-sub-solution leaves; a list of
        :class:`casadi.Function` is also accepted.
    solution : :class:`pybamm.Solution`
        The solution object to be used to create the processed variables
    """

    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral: pybamm.ProcessedVariableTimeIntegral | None = None,
    ):
        self.dimensions = 2
        super(ProcessedVariable2D, self).__init__(
            name,
            base_variables,
            observer,
            solution,
            time_integral=time_integral,
        )
        y_sol = self.mesh.edges["y"]
        z_sol = self.mesh.edges["z"]

        self.first_dim_size = len(y_sol)
        self.second_dim_size = len(z_sol)

    def _interp_setup(self, entries, t):
        y_sol = self.mesh.edges["y"]
        z_sol = self.mesh.edges["z"]

        # assign attributes for reference
        self.y_sol = y_sol
        self.z_sol = z_sol
        self.first_dimension = "y"
        self.second_dimension = "z"
        self.first_dim_pts = y_sol
        self.second_dim_pts = z_sol

        # save attributes for interpolation
        coords_for_interp = {"y": y_sol, "z": z_sol, "t": t}

        return entries, coords_for_interp

    def _observe_postfix(self, entries, t):
        shape = entries.shape
        entries = entries.transpose(1, 0, 2).reshape(shape)
        return entries


class ProcessedVariable2DFVM(ProcessedVariable):
    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral: pybamm.ProcessedVariableTimeIntegral | None = None,
    ):
        self.dimensions = 2
        super().__init__(
            name,
            base_variables,
            observer,
            solution,
            time_integral=time_integral,
        )
        num_nodes_lr = len(self.mesh.nodes_lr)
        num_nodes_tb = len(self.mesh.nodes_tb)
        num_edges_lr = len(self.mesh.edges_lr)
        num_edges_tb = len(self.mesh.edges_tb)

        if not self.base_variables[0].evaluates_on_edges("primary"):
            self.first_dim_size = num_nodes_lr
            self.second_dim_size = num_nodes_tb
            self.first_dim_pts = self.mesh.nodes_lr
            self.second_dim_pts = self.mesh.nodes_tb
        elif base_variables[0].evaluates_on_edges("primary") == "lr":
            # Evaluates on edges in the LR direction
            # Note that if the variable has the same number of nodes in the LR direction and the TB direction,
            # Then we assume it evaluates on edges in the LR direction for lack of a better option
            self.first_dim_size = num_edges_lr
            self.second_dim_size = num_nodes_tb
            self.first_dim_pts = self.mesh.edges_lr
            self.second_dim_pts = self.mesh.nodes_tb
        elif base_variables[0].evaluates_on_edges("primary") == "tb":
            # Evaluates on edges in the TB direction
            self.first_dim_size = num_nodes_lr
            self.second_dim_size = num_edges_tb
            self.first_dim_pts = self.mesh.nodes_lr
            self.second_dim_pts = self.mesh.edges_tb
        elif base_variables[0].evaluates_on_edges("primary"):
            self.first_dim_size = num_edges_lr
            self.second_dim_size = num_edges_tb
            self.first_dim_pts = self.mesh.edges_lr
            self.second_dim_pts = self.mesh.edges_tb
        else:
            raise ValueError(
                f"ProcessedVariable2DFVM: Invalid shape {base_variables[0].shape}"
            )

    def _interp_setup(self, entries, t):
        self.first_dimension = "x"
        self.second_dimension = "z"
        coords_for_interp = {
            self.first_dimension: self.first_dim_pts,
            self.second_dimension: self.second_dim_pts,
            "t": t,
        }
        return entries, coords_for_interp

    def _shape(self, t):
        return [self.first_dim_size, self.second_dim_size, len(t)]


class ProcessedVariableUnstructuredFVM(ProcessedVariable):
    """
    Processed variable for cell-centered data on an unstructured mesh
    (triangles, quads in 2D; tetrahedra in 3D).

    Spatial interpolation uses ``scipy.interpolate.LinearNDInterpolator``
    on cell centroids; query it at arbitrary points with ``pv(t, x=, y=, z=)``.
    """

    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral: pybamm.ProcessedVariableTimeIntegral | None = None,
    ):
        mesh = base_variables[0].mesh
        if base_variables[0].size != mesh.npts:
            raise NotImplementedError(
                "Post-processing of unstructured-mesh variables with "
                f"auxiliary domains is not yet supported: variable {name!r} "
                f"has {base_variables[0].size} entries but the mesh has "
                f"{mesh.npts} cells."
            )
        if time_integral is not None:
            # silently returning the integrand would be wrong; the postfix
            # sum assumes time on axis 0, which only holds for 0D variables
            raise NotImplementedError(
                "Time integrals of unstructured-mesh variables are not yet supported."
            )
        self.dimensions = 3 if mesh.dimension == 3 else 2
        super().__init__(
            name,
            base_variables,
            observer,
            solution,
            time_integral=time_integral,
        )
        self._time_interpolator = None
        self.internal_boundaries = []

    def _shape(self, t):
        return [self.mesh.npts, len(t)]

    def initialise(self):
        if self.entries_raw_initialized:
            return
        self._entries_raw = self.observe_raw()

        from scipy.interpolate import interp1d

        self._time_interpolator = interp1d(
            self.t_pts,
            self._entries_raw,
            kind="linear",
            axis=1,
            bounds_error=False,
            fill_value="extrapolate",
        )

    def _augmented_points(self):
        """Return the interpolation point cloud (cell centroids + boundary
        face centroids) and the index array for mapping cell values to
        boundary face values.  Cached after first call."""
        if not hasattr(self, "_aug_pts"):
            mesh = self.mesh
            bnd_start = mesh._boundary_face_start
            bnd_centroids = mesh.face_centroids[bnd_start:]
            self._aug_pts = np.concatenate([mesh.cell_centroids, bnd_centroids], axis=0)
            self._aug_bnd_owners = mesh.face_owner[bnd_start:]
        return self._aug_pts, self._aug_bnd_owners

    def _get_triangulation(self):
        """Return a cached Delaunay triangulation of the augmented point cloud."""
        if not hasattr(self, "_cached_tri"):
            from scipy.spatial import Delaunay

            pts, _ = self._augmented_points()
            self._cached_tri = Delaunay(pts)
        return self._cached_tri

    def _get_boundary_mask(self, query_pts):
        """Boolean mask of query points outside the domain, or ``None`` when
        the mesh cannot decide (2D mesh without boundary edges)."""
        inside = self.mesh.contains_points(query_pts)
        return None if inside is None else ~inside

    def _interpolate_spatial(self, values, query_pts, fill_value=np.nan):
        """Interpolate cell-centered data to query points.

        ``values`` has one entry per cell and, optionally, one column per
        time step; all columns are interpolated in a single pass, so the
        nearest-neighbour tree and boundary mask are built once rather
        than per time step.  Points outside the domain are set to
        ``fill_value``.  NaNs in ``values`` propagate to the output.
        """
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

        pts, bnd_owners = self._augmented_points()
        vals = np.concatenate([values, values[bnd_owners]])

        tri = self._get_triangulation()
        linear = LinearNDInterpolator(tri, vals)
        result = linear(query_pts)

        # A query point outside the convex hull is NaN in every column
        # (it is a location property), so whole rows are nearest-filled;
        # requiring all columns avoids clobbering valid columns when the
        # input itself contains NaNs. Points outside the domain get
        # fill_value instead, so they are excluded before the (costly)
        # nearest-neighbour fill rather than filled and then overwritten.
        outside = self._get_boundary_mask(query_pts)
        mask = np.isnan(result)
        if result.ndim == 2:
            mask = mask.all(axis=1)
        if outside is not None:
            mask &= ~outside
        if np.any(mask):
            nearest = NearestNDInterpolator(pts, vals)
            result[mask] = nearest(query_pts[mask])
        if outside is not None:
            result[outside] = fill_value

        return result

    def _data_at_time(self, t):
        """Return cell-centered data at time t."""
        self.initialise()
        t_observe, observe_raw = self._check_observe_raw(t)
        if observe_raw:
            return self._entries_raw
        return self._time_interpolator(t_observe)

    def __call__(
        self, t=None, x=None, r=None, y=None, z=None, R=None, fill_value=np.nan
    ):
        if r is not None or R is not None:
            raise ValueError(
                f"Variable {self._name!r} is on an unstructured mesh, which "
                "has no r or R coordinates."
            )
        if y is not None and self.mesh.dimension == 2:
            raise ValueError(
                f"Variable {self._name!r} is on a 2D unstructured mesh, which "
                "has no y coordinate; its in-plane coordinates are x and z."
            )
        data_at_t = self._data_at_time(t)
        scalar_t = t is not None and np.ndim(t) == 0

        spatial_provided = any(c is not None for c in [x, y, z])
        if not spatial_provided:
            return data_at_t

        nodes = self.mesh.vertices

        def coord(values, axis):
            if values is not None:
                return np.asarray(values).ravel()
            # a missing coordinate defaults to the domain midplane
            return np.array([0.5 * (nodes[:, axis].min() + nodes[:, axis].max())])

        if self.mesh.dimension == 2:
            axes = [coord(x, 0), coord(z, 1)]
        else:
            axes = [coord(x, 0), coord(y, 1), coord(z, 2)]
        grid = np.meshgrid(*axes, indexing="ij")
        query = np.column_stack([g.ravel() for g in grid])
        out_shape = grid[0].shape

        if data_at_t.ndim == 1:
            data_at_t = data_at_t[:, np.newaxis]
        n_t = data_at_t.shape[1]
        result = self._interpolate_spatial(
            data_at_t, query, fill_value=fill_value
        ).reshape(*out_shape, n_t)

        # scalar t drops the time axis; array-valued t (any length) keeps it
        if scalar_t:
            result = result[..., 0]

        return result


class ProcessedVariableVectorFieldUnstructuredFVM:
    """
    Processed variable for a VectorField on an unstructured mesh.

    Wraps N scalar ``ProcessedVariableUnstructuredFVM`` instances (one per
    component) and provides a unified interface for querying vector-valued
    data.
    """

    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral=None,
    ):
        vf = base_variables[0]

        self.name = name
        self.mesh = vf.mesh
        self.domain = vf.domain
        self.is_vector_field = True
        self.n_components = vf.n_components
        self.internal_boundaries = []

        self._component_vars = []
        leaves = as_observer(observer).leaves
        for k in range(vf.n_components):
            comp_base_k = [bv.components[k] for bv in base_variables]
            comp_casadi_k = []
            for bvc in leaves:
                if isinstance(bvc, list):
                    comp_casadi_k.append(bvc[k])
                elif isinstance(bvc, pybamm.VectorField):
                    comp_casadi_k.append(bvc.components[k])
                else:
                    comp_casadi_k.append(bvc)
            pv = ProcessedVariableUnstructuredFVM(
                f"{name}[{k}]",
                comp_base_k,
                comp_casadi_k,
                solution,
                time_integral=time_integral,
            )
            self._component_vars.append(pv)

        self.dimensions = self._component_vars[0].dimensions

    @property
    def entries(self):
        """Tuple of per-component entry arrays."""
        return tuple(pv.entries for pv in self._component_vars)

    @property
    def data(self):
        """Tuple of per-component data arrays."""
        return tuple(pv.data for pv in self._component_vars)

    def update(self, other, new_sol):
        raise NotImplementedError(
            f"Variable {self.name!r}: vector-valued output_variables cannot "
            "yet be merged across solution segments (multi-step experiments "
            "or solution addition). Post-process the components separately."
        )

    def __call__(
        self, t=None, x=None, r=None, y=None, z=None, R=None, fill_value=np.nan
    ):
        """Return a tuple of arrays, one per component."""
        return tuple(
            pv(t=t, x=x, r=r, y=y, z=z, R=R, fill_value=fill_value)
            for pv in self._component_vars
        )


class ProcessedVariableRawFVM(ProcessedVariable):
    def _shape(self, t):
        return [self.base_variables[0].size, len(t)]

    def initialise(self):
        if self.entries_raw_initialized:
            return
        entries = self.observe_raw()
        self._entries_raw = entries


class ProcessedVariable3D(ProcessedVariable):
    """
    An object that can be evaluated at arbitrary (scalars or vectors) t and x, and
    returns the (interpolated) value of the base variable at that t and x.

    Parameters
    ----------
    variable : str
        The name of the variable
    base_variables : list of :class:`pybamm.Symbol`
        A list of base variables with a method `evaluate(t,y)`, each entry of which
        returns the value of that variable for that particular sub-solution.
        A Solution can be comprised of sub-solutions which are the solutions of
        different models.
        Note that this can be any kind of node in the expression tree, not
        just a :class:`pybamm.Variable`.
        When evaluated, returns an array of size (m,n)
    observer : :class:`pybamm.solvers.variable_observer.VariableObserver`
        Evaluates the variable's per-sub-solution leaves; a list of
        :class:`casadi.Function` is also accepted.
    solution : :class:`pybamm.Solution`
        The solution object to be used to create the processed variables
    """

    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral: pybamm.ProcessedVariableTimeIntegral | None = None,
    ):
        self.dimensions = 3
        super().__init__(
            name,
            base_variables,
            observer,
            solution,
            time_integral=time_integral,
        )
        first_dim_nodes = self.mesh.nodes
        first_dim_edges = self.mesh.edges
        second_dim_nodes = self.base_variables[0].secondary_mesh.nodes
        third_dim_nodes = self.base_variables[0].tertiary_mesh.nodes
        if self.base_eval_size // (len(second_dim_nodes) * len(third_dim_nodes)) == len(
            first_dim_nodes
        ):
            first_dim_pts = first_dim_nodes
        elif self.base_eval_size // (
            len(second_dim_nodes) * len(third_dim_nodes)
        ) == len(first_dim_edges):
            first_dim_pts = first_dim_edges

        second_dim_pts = second_dim_nodes
        third_dim_pts = third_dim_nodes
        self.first_dim_size = len(first_dim_pts)
        self.second_dim_size = len(second_dim_pts)
        self.third_dim_size = len(third_dim_pts)

    def _interp_setup(self, entries, t):
        """
        Initialise a 3D object that depends on x, y, and z, or x, r, and R.
        """
        first_dim_nodes = self.mesh.nodes
        first_dim_edges = self.mesh.edges
        second_dim_nodes = self.base_variables[0].secondary_mesh.nodes
        second_dim_edges = self.base_variables[0].secondary_mesh.edges
        third_dim_nodes = self.base_variables[0].tertiary_mesh.nodes
        third_dim_edges = self.base_variables[0].tertiary_mesh.edges
        if self.base_eval_size // (len(second_dim_nodes) * len(third_dim_nodes)) == len(
            first_dim_nodes
        ):
            first_dim_pts = first_dim_nodes
        elif self.base_eval_size // (
            len(second_dim_nodes) * len(third_dim_nodes)
        ) == len(first_dim_edges):
            first_dim_pts = first_dim_edges

        second_dim_pts = second_dim_nodes
        third_dim_pts = third_dim_nodes

        # add points outside first dimension domain for extrapolation to
        # boundaries
        extrap_space_first_dim_left = np.array(
            [2 * first_dim_pts[0] - first_dim_pts[1]]
        )
        extrap_space_first_dim_right = np.array(
            [2 * first_dim_pts[-1] - first_dim_pts[-2]]
        )
        first_dim_pts = np.concatenate(
            [extrap_space_first_dim_left, first_dim_pts, extrap_space_first_dim_right]
        )
        extrap_entries_left = np.expand_dims(2 * entries[0] - entries[1], axis=0)
        extrap_entries_right = np.expand_dims(2 * entries[-1] - entries[-2], axis=0)
        entries_for_interp = np.concatenate(
            [extrap_entries_left, entries, extrap_entries_right], axis=0
        )

        # add points outside second dimension domain for extrapolation to
        # boundaries
        extrap_space_second_dim_left = np.array(
            [2 * second_dim_pts[0] - second_dim_pts[1]]
        )
        extrap_space_second_dim_right = np.array(
            [2 * second_dim_pts[-1] - second_dim_pts[-2]]
        )
        second_dim_pts = np.concatenate(
            [
                extrap_space_second_dim_left,
                second_dim_pts,
                extrap_space_second_dim_right,
            ]
        )
        extrap_entries_second_dim_left = np.expand_dims(
            2 * entries_for_interp[:, 0, :] - entries_for_interp[:, 1, :], axis=1
        )
        extrap_entries_second_dim_right = np.expand_dims(
            2 * entries_for_interp[:, -1, :] - entries_for_interp[:, -2, :], axis=1
        )
        entries_for_interp = np.concatenate(
            [
                extrap_entries_second_dim_left,
                entries_for_interp,
                extrap_entries_second_dim_right,
            ],
            axis=1,
        )

        # add points outside tertiary dimension domain for extrapolation to
        # boundaries
        extrap_space_third_dim_left = np.array(
            [2 * third_dim_pts[0] - third_dim_pts[1]]
        )
        extrap_space_third_dim_right = np.array(
            [2 * third_dim_pts[-1] - third_dim_pts[-2]]
        )
        third_dim_pts = np.concatenate(
            [
                extrap_space_third_dim_left,
                third_dim_pts,
                extrap_space_third_dim_right,
            ]
        )
        extrap_entries_third_dim_left = np.expand_dims(
            2 * entries_for_interp[:, :, 0] - entries_for_interp[:, :, 1], axis=2
        )
        extrap_entries_third_dim_right = np.expand_dims(
            2 * entries_for_interp[:, :, -1] - entries_for_interp[:, :, -2], axis=2
        )
        entries_for_interp = np.concatenate(
            [
                extrap_entries_third_dim_left,
                entries_for_interp,
                extrap_entries_third_dim_right,
            ],
            axis=2,
        )

        self.spatial_variable_names = {
            k: self._process_spatial_variable_names(v)
            for k, v in self.spatial_variables.items()
        }

        self.first_dimension = self.spatial_variable_names["primary"]
        self.second_dimension = self.spatial_variable_names["secondary"]
        self.third_dimension = self.spatial_variable_names["tertiary"]

        # assign attributes for reference
        first_dim_pts_for_interp = first_dim_pts
        second_dim_pts_for_interp = second_dim_pts
        third_dim_pts_for_interp = third_dim_pts

        # Set pts to edges for nicer plotting
        self.first_dim_pts = first_dim_edges
        self.second_dim_pts = second_dim_edges
        self.third_dim_pts = third_dim_edges

        # save attributes for interpolation
        coords_for_interp = {
            self.first_dimension: first_dim_pts_for_interp,
            self.second_dimension: second_dim_pts_for_interp,
            self.third_dimension: third_dim_pts_for_interp,
            "t": t,
        }

        return entries_for_interp, coords_for_interp

    def _shape(self, t):
        first_dim_size = self.first_dim_size
        second_dim_size = self.second_dim_size
        third_dim_size = self.third_dim_size
        t_size = len(t)
        return [first_dim_size, second_dim_size, third_dim_size, t_size]


class ProcessedVariable3DSciKitFEM(ProcessedVariable3D):
    """
    An object that can be evaluated at arbitrary (scalars or vectors) t and x, and
    returns the (interpolated) value of the base variable at that t and x.

    Parameters
    ----------
    variable : str
        The name of the variable
    base_variables : list of :class:`pybamm.Symbol`
        A list of base variables with a method `evaluate(t,y)`, each entry of which
        returns the value of that variable for that particular sub-solution.
        A Solution can be comprised of sub-solutions which are the solutions of
        different models.
        Note that this can be any kind of node in the expression tree, not
        just a :class:`pybamm.Variable`.
        When evaluated, returns an array of size (m,n)
    observer : :class:`pybamm.solvers.variable_observer.VariableObserver`
        Evaluates the variable's per-sub-solution leaves; a list of
        :class:`casadi.Function` is also accepted.
    solution : :class:`pybamm.Solution`
        The solution object to be used to create the processed variables
    """

    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral: pybamm.ProcessedVariableTimeIntegral | None = None,
    ):
        self.dimensions = 3
        super(ProcessedVariable3D, self).__init__(
            name,
            base_variables,
            observer,
            solution,
            time_integral=time_integral,
        )
        x_nodes = self.mesh.nodes
        x_edges = self.mesh.edges
        y_sol = self.base_variables[0].secondary_mesh.edges["y"]
        z_sol = self.base_variables[0].secondary_mesh.edges["z"]
        if self.base_eval_size // (len(y_sol) * len(z_sol)) == len(x_nodes):
            x_sol = x_nodes
        elif self.base_eval_size // (len(y_sol) * len(z_sol)) == len(x_edges):
            x_sol = x_edges

        self.first_dim_size = len(x_sol)
        self.second_dim_size = len(y_sol)
        self.third_dim_size = len(z_sol)

    def _interp_setup(self, entries, t):
        x_nodes = self.mesh.nodes
        x_edges = self.mesh.edges
        y_sol = self.base_variables[0].secondary_mesh.edges["y"]
        z_sol = self.base_variables[0].secondary_mesh.edges["z"]
        if self.base_eval_size // (len(y_sol) * len(z_sol)) == len(x_nodes):
            x_sol = x_nodes
        elif self.base_eval_size // (len(y_sol) * len(z_sol)) == len(x_edges):
            x_sol = x_edges

        # assign attributes for reference
        self.x_sol = x_sol
        self.y_sol = y_sol
        self.z_sol = z_sol
        self.first_dimension = "x"
        self.second_dimension = "y"
        self.third_dimension = "z"
        self.first_dim_pts = x_sol
        self.second_dim_pts = y_sol
        self.third_dim_pts = z_sol

        # save attributes for interpolation
        coords_for_interp = {"x": x_sol, "y": y_sol, "z": z_sol, "t": t}

        return entries, coords_for_interp

    def _observe_postfix(self, entries, t):
        shape = entries.shape
        entries = entries.transpose(0, 2, 1, 3).reshape(shape)
        return entries


class ProcessedVariableUnstructured(ProcessedVariable):
    """
    A processed variable for data on an unstructured mesh (e.g., from a FEM solution).
    This class correctly uses scipy's LinearNDInterpolator for spatial interpolation,
    which is the required method for scattered data points from a FEM mesh.

    Parameters
    ----------
    name : str
        The name of the variable
    base_variables : list of :class:`pybamm.Symbol`
        A list of base variables with a method `evaluate(t,y)`, each entry of which
        returns the value of that variable for that particular sub-solution.
        A Solution can be comprised of sub-solutions which are the solutions of
        different models.
        base_variables : list of :class:`pybamm.Symbol`
        A list of base variables with a method `evaluate(t,y)`, each entry of which
        returns the value of that variable for that particular sub-solution.
        A Solution can be comprised of sub-solutions which are the solutions of
        different models.
        Note that this can be any kind of node in the expression tree, not
        just a :class:`pybamm.Variable`.
        When evaluated, returns an array of size (m,n)
    observer : :class:`pybamm.solvers.variable_observer.VariableObserver`
        Evaluates the variable's per-sub-solution leaves; a list of
        :class:`casadi.Function` is also accepted.
    solution : :class:`pybamm.Solution`
        The solution object to be used to create the processed variables
    time_integral : pybamm.ProcessedVariableTimeIntegral, optional
        An optional time integral object to handle time integration of the variable.
        If provided, the processed variable will handle time integration using this object.
    """

    @_deprecated_leaves_keyword
    def __init__(
        self,
        name: str,
        base_variables,
        observer,
        solution,
        time_integral: pybamm.ProcessedVariableTimeIntegral | None = None,
    ):
        self.dimensions = base_variables[0].mesh.dimension
        super().__init__(
            name,
            base_variables,
            observer,
            solution,
            time_integral=time_integral,
        )
        self._time_interpolator = None

    def initialise(self):
        if self.entries_raw_initialized:
            return
        self._entries_raw = self.observe_raw()

        from scipy.interpolate import interp1d

        self._time_interpolator = interp1d(
            self.t_pts,
            self._entries_raw,
            kind="linear",
            axis=1,  # Interpolate along the time axis
            bounds_error=False,
            fill_value="extrapolate",
        )

    def _shape(self, t):
        return [self.mesh.npts, len(t)]

    def __call__(self, t, x=None, y=None, z=None, r=None, R=None, fill_value=np.nan):
        from scipy.interpolate import LinearNDInterpolator

        self.initialise()

        data_at_t = self._time_interpolator(t)

        spatial_coords_provided = any(c is not None for c in [x, y, z])
        if not spatial_coords_provided:
            return data_at_t  # Return all node data if no spatial coords are given

        node_coords = self.mesh.nodes

        eval_points = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
        output_shape = x.shape

        # If t was a single value (scalar), data_at_t is 1D array of (n_nodes)
        if isinstance(t, int | float):
            spatial_interpolator = LinearNDInterpolator(
                points=node_coords, values=data_at_t, fill_value=fill_value
            )
            result = spatial_interpolator(eval_points)
        else:  # If t was a vector, we must create an interpolator for each time step
            result = np.empty((len(eval_points), len(t)))
            for i in range(len(t)):
                spatial_interpolator = LinearNDInterpolator(
                    points=node_coords, values=data_at_t[:, i], fill_value=fill_value
                )
                result[:, i] = spatial_interpolator(eval_points)

        final_shape = (*output_shape, len(t) if not isinstance(t, int | float) else 1)
        return result.reshape(final_shape).squeeze()


def process_variable(name: str, base_variables, *args, **kwargs):
    mesh = base_variables[0].mesh
    domain = base_variables[0].domain

    # Evaluate base variable at initial time
    base_eval_shape = base_variables[0].shape
    base_eval_size = base_variables[0].size

    if isinstance(mesh, pybamm.ScikitFemSubMesh3D):
        return ProcessedVariableUnstructured(name, base_variables, *args, **kwargs)

    # handle 2D (in space) finite element variables differently
    if (
        mesh
        and "current collector" in domain
        and isinstance(mesh, pybamm.ScikitSubMesh2D)
    ):
        return ProcessedVariable2DSciKitFEM(name, base_variables, *args, **kwargs)
    if (
        hasattr(base_variables[0], "secondary_mesh")
        and "current collector" in base_variables[0].domains["secondary"]
        and isinstance(base_variables[0].secondary_mesh, pybamm.ScikitSubMesh2D)
    ):
        return ProcessedVariable3DSciKitFEM(name, base_variables, *args, **kwargs)

    if mesh and hasattr(mesh, "edges_lr") and hasattr(mesh, "edges_tb"):
        if isinstance(base_variables[0], pybamm.VectorField):
            raise NotImplementedError(
                "Reading VectorField variables from a Solution is not supported "
                "on structured 2D finite-volume meshes. Use pybamm.Component to "
                "extract a scalar component first."
            )
        return ProcessedVariable2DFVM(name, base_variables, *args, **kwargs)

    if isinstance(mesh, pybamm.UnstructuredSubMesh):
        if isinstance(base_variables[0], pybamm.VectorField):
            return ProcessedVariableVectorFieldUnstructuredFVM(
                name, base_variables, *args, **kwargs
            )
        return ProcessedVariableUnstructuredFVM(name, base_variables, *args, **kwargs)

    # check variable shape
    if len(base_eval_shape) == 0 or base_eval_shape[0] == 1:
        return ProcessedVariable0D(name, base_variables, *args, **kwargs)

    if mesh is None:
        return ProcessedVariable2DFVM(name, base_variables, *args, **kwargs)
    n = mesh.npts
    base_shape = base_eval_shape[0]
    # Try some shapes that could make the variable a 1D variable
    if base_shape in [n, n + 1]:
        return ProcessedVariable1D(name, base_variables, *args, **kwargs)

    # Try some shapes that could make the variable a 2D variable
    first_dim_nodes = mesh.nodes
    first_dim_edges = mesh.edges
    try:
        second_dim_pts = base_variables[0].secondary_mesh.nodes
    except AttributeError:
        try:
            return ProcessedVariable2DFVM(name, base_variables, *args, **kwargs)
        except AttributeError:
            return ProcessedVariableRawFVM(name, base_variables, *args, **kwargs)
    if base_eval_size // len(second_dim_pts) in [
        len(first_dim_nodes),
        len(first_dim_edges),
    ]:
        return ProcessedVariable2D(name, base_variables, *args, **kwargs)

    # Try some shapes that could make the variable a 3D variable
    tertiary_pts = base_variables[0].tertiary_mesh.nodes
    if base_eval_size // (len(second_dim_pts) * len(tertiary_pts)) in [
        len(first_dim_nodes),
        len(first_dim_edges),
    ]:
        return ProcessedVariable3D(name, base_variables, *args, **kwargs)

    raise NotImplementedError(f"Shape not recognized for {base_variables[0]}")


def _is_sorted(t):
    """
    Check if an array is sorted

    Args:
        t (np.ndarray): array to check

    Returns:
        bool: True if array is sorted
    """
    return np.all(t[:-1] <= t[1:])
