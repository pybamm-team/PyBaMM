#
# Processed Variable Computed class
#
from __future__ import annotations

from functools import cached_property

import numpy as np

import pybamm
from pybamm.solvers.base_processed_variable import (
    BaseProcessedVariable,
    sensitivity_mismatch_message,
)
from pybamm.solvers.grid_interpolation import RectilinearGrid, UnstructuredGrid
from pybamm.solvers.processed_variable_time_integral import TimeIntegralTerms
from pybamm.solvers.variable_observer import (
    SegmentSelector,
    fill_gaps,
    pack_sensitivity_dict,
)


class ProcessedVariableComputed(BaseProcessedVariable):
    """
    An object that can be evaluated at arbitrary (scalars or vectors) t and x, and
    returns the (interpolated) value of the base variable at that t and x.

    The 'Computed' variant of ProcessedVariable deals with variables that have
    been derived at solve time (see the 'output_variables' solver option),
    where the full state-vector is not itself propagated and returned.

    Parameters
    ----------
    base_variables : list of :class:`pybamm.Symbol`
        A list of base variables with a method `evaluate(t,y)`, each entry of which
        returns the value of that variable for that particular sub-solution.
        A Solution can be comprised of sub-solutions which are the solutions of
        different models.
        Note that this can be any kind of node in the expression tree, not
        just a :class:`pybamm.Variable`.
        When evaluated, returns an array of size (m,n)
    base_variables_casadi : list of :class:`casadi.Function`
        A list of casadi functions. When evaluated, returns the same thing as
        `base_Variable.evaluate` (but more efficiently).
    base_variable_data : list of :numpy:array
        A list of numpy arrays, the returned evaluations.
    solution : :class:`pybamm.Solution`
        The solution object to be used to create the processed variables
    warn : bool, optional
        Whether to raise warnings when trying to evaluate time and length scales.
        Default is True.
    time_indep : bool, optional
        Whether the variable is time-independent. Default is False. Used for
        time integral or sum variables
    time_integral : :class:`pybamm.ProcessedVariableTimeIntegral`, optional
        The time integral or sum whose value the variable holds. Setting it makes
        the variable time-independent.
    name : str, optional
        The variable's name, for messages.
    read_error : tuple, optional
        An exception class and message that reading the variable raises, for a
        variable that has no value.
    time_integral_terms : :class:`pybamm.solvers.processed_variable_time_integral.TimeIntegralTerms`, optional
        The terms a time integral or discrete sum adds up, from which its value
        and sensitivities are read. None for a variable saved by PyBaMM 26.11 or
        earlier, which holds only its value.
    """

    # Defaults for a variable pickled before __init__ set these
    time_integral = None
    _name = None
    _read_error = None
    _terms = None
    _interp_args = None
    _unstructured_grid = None
    _gaps = None

    def __init__(
        self,
        base_variables,
        base_variables_casadi,
        base_variables_data,
        solution,
        cumtrapz_ic=None,
        time_indep=False,
        time_integral=None,
        *,
        name: str | None = None,
        read_error: tuple[type[Exception], str] | None = None,
        time_integral_terms: TimeIntegralTerms | None = None,
    ):
        self.base_variables = base_variables
        self.base_variables_casadi = base_variables_casadi
        self.base_variables_data = base_variables_data

        self.all_ts = solution.all_ts
        # None for a stand-in solution that does not record its gaps
        self._gaps = getattr(solution, "_gaps", None)
        self.all_ys = solution.all_ys
        self.all_inputs = solution.all_inputs
        self.all_inputs_stacked = solution.all_inputs_stacked

        self.mesh = self._mesh_at_inputs(base_variables[0].mesh)
        self.domain = base_variables[0].domain
        self.domains = base_variables[0].domains
        self.cumtrapz_ic = cumtrapz_ic
        self.time_integral = time_integral
        self.time_indep = time_indep or time_integral is not None
        self._name = name
        self._read_error = read_error
        self._terms = time_integral_terms

        # Set by the solver or a join; there is no state to compute them from
        self._sensitivities = None

        # Store time
        self.t_pts = solution.t

        # Evaluate base variable at initial time
        self.base_eval_shape = self.base_variables[0].shape
        self.base_eval_size = self.base_variables[0].size
        self.unroll_params = {}

        # initialise_* runs lazily on the first read of the data
        self._initialised = False
        # The (values, coords) grid that initialise_* sets for interpolation
        self._interp_args = None
        self._unstructured_grid = self._resolve_unstructured_grid()
        self._initialise_method, self.dimensions = self._resolve_initialise_method()

    def _resolve_unstructured_grid(self):
        """The interpolation grid of a variable on an unstructured mesh, or None."""
        base_var = self.base_variables[0]
        secondary = getattr(base_var, "secondary_mesh", None)
        tertiary = getattr(base_var, "tertiary_mesh", None)
        if isinstance(base_var, pybamm.VectorField):
            raise NotImplementedError(
                "Vector fields are not yet supported as output variables."
            )
        if isinstance(tertiary, pybamm.UnstructuredSubMesh):
            raise NotImplementedError(
                "Post-processing variables whose tertiary domain is on an "
                "unstructured mesh is not yet supported."
            )
        if isinstance(self.mesh, pybamm.UnstructuredSubMesh):
            grid = UnstructuredGrid(self.mesh)
        elif isinstance(secondary, pybamm.UnstructuredSubMesh):
            if self.domain[0].endswith("particle size"):
                primary_name = "R"
            elif self.domain[0].endswith("particle"):
                primary_name = "r"
            else:
                primary_name = "x"
            grid = UnstructuredGrid.with_primary(
                secondary, primary_name, self.mesh, self.base_eval_size
            )
        else:
            return None
        if self.time_indep:
            raise NotImplementedError(
                "Time integrals of unstructured-mesh variables are not yet supported."
            )
        return grid

    def _resolve_initialise_method(self):
        """Return (initialise_* method, dimensions) for this variable's shape."""
        base_var = self.base_variables[0]
        if self._unstructured_grid is not None:
            return self.initialise_unstructured, len(self._unstructured_grid.axis_names)
        if (
            self.mesh
            and "current collector" in self.domain
            and isinstance(self.mesh, pybamm.ScikitSubMesh2D)
        ):
            return self.initialise_2D_scikit_fem, 2
        if hasattr(base_var, "secondary_mesh") and (
            "current collector" in base_var.domains["secondary"]
            and isinstance(base_var.secondary_mesh, pybamm.ScikitSubMesh2D)
        ):
            return self.initialise_3D_scikit_fem, 3

        if len(self.base_eval_shape) == 0 or self.base_eval_shape[0] == 1:
            method = (
                self.initialise_time_independent
                if self.time_indep
                else self.initialise_0D
            )
            return method, 0

        n = self.mesh.npts
        base_shape = self.base_eval_shape[0]
        if base_shape in [n, self.mesh.n_edges]:
            return self.initialise_1D, 1

        first_dim_nodes = self.mesh.nodes
        first_dim_edges = self.mesh.edges
        second_dim_pts = base_var.secondary_mesh.nodes
        if self.base_eval_size // len(second_dim_pts) in [
            len(first_dim_nodes),
            len(first_dim_edges),
        ]:
            return self.initialise_2D, 2

        tertiary_pts = base_var.tertiary_mesh.nodes
        if self.base_eval_size // (len(second_dim_pts) * len(tertiary_pts)) in [
            len(first_dim_nodes),
            len(first_dim_edges),
        ]:
            return self.initialise_3D, 3

        raise NotImplementedError(f"Shape not recognized for {base_var}")

    def _materialise(self):
        # Not thread-safe: concurrent first reads may run initialise twice.
        # Instances are constructed and read on the same thread in the standard
        # solve flow, so callers parallelising reads must serialise them.
        self._raise_if_unreadable()
        if not self._initialised:
            if self.time_integral is not None:
                self.time_integral.warn_times_after_end(self._name, self.t_pts[-1])
            if self._terms is not None:
                self.time_integral.check_no_gaps(self._name, self._terms, self.t_pts)
                self.base_variables_data = [
                    self.time_integral.value_from_terms(self._terms, self.all_inputs[0])
                ]
            self._initialise_method()
            self._initialised = True

    @property
    def entries(self):
        self._materialise()
        return self._entries

    def _interpolation_grid(self):
        """Return the values the variable interpolates and the grid they are on."""
        self._materialise()
        if self._interp_args is None:
            # A variable pickled by 26.10 or earlier has no grid stored here
            self._initialise_method()
        values, grid = self._interp_args
        if not isinstance(grid, RectilinearGrid):
            # Kept, so each axis is checked only once
            grid = RectilinearGrid(grid)
            self._interp_args = (values, grid)
        return values, grid

    def __getstate__(self):
        state = self.__dict__.copy()
        # Rebuilt on use from the time points
        state.pop("_segment_selector", None)
        if state.get("_interp_args") is not None:
            values, grid = state["_interp_args"]
            # Saved as coordinates, so saved files do not depend on the grid's class
            if isinstance(grid, RectilinearGrid):
                state["_interp_args"] = (values, {**grid.coords, **grid.bases})
        return state

    def __setstate__(self, state):
        # A variable pickled by 26.10 or earlier holds xarray caches this ignores
        for name in ("_xr_data_array_cache", "_xr_interp_args"):
            state.pop(name, None)
        # 26.10 and 26.11 flag a join with no value as _unjoinable
        if state.pop("_unjoinable", False):
            state["_read_error"] = (NotImplementedError, _NO_TERMS_MESSAGE)
        self.__dict__.update(state)
        if self._terms is None and self.time_integral is not None:
            self._terms = self._terms_from_value()

    def _terms_from_value(self):
        """
        The terms of a time integral saved by PyBaMM 26.11 or earlier, which holds
        only its value, or None if they cannot be recovered from it.

        A bare continuous integral's value is its initial condition plus one
        integral over its segments, so it joins as one term; a discrete sum's
        terms, or an expression's integral, are not kept.
        """
        time_integral = self.time_integral
        if (
            self._read_error is not None
            or time_integral.method != "continuous"
            or time_integral.post_sum_node is not None
        ):
            return None
        inputs = self.all_inputs[0]
        value = np.concatenate(self.base_variables_data, axis=None)
        integral = value - time_integral.initial_condition_value(inputs)
        sensitivities, names = None, ()
        if self._sensitivities:
            names = tuple(name for name in self._sensitivities if name != "all")
            sensitivities = (
                self._sensitivities["all"]
                - time_integral.initial_condition_sensitivities(inputs, list(names))
            )[np.newaxis]
        return pybamm.solvers.processed_variable_time_integral.TimeIntegralTerms(
            integral[np.newaxis], sensitivities, names
        )

    @property
    def _time_points(self):
        """The times the data holds: only the final one for a time integral."""
        return self.t_pts[-1:] if self.time_indep else self.t_pts

    def as_computed(self) -> ProcessedVariableComputed:
        return self

    def add_sensitivity(self, param, data):
        # Flat, like the sensitivities of a full state-vector ProcessedVariable
        self._sensitivities[param] = self.unroll(data).flatten()

    def _concatenate(self, realdata=None):
        # Each segment holds every entry of each of its time points, time-major
        if realdata is None:
            realdata = self.base_variables_data
        return np.concatenate(realdata, axis=0)

    def unroll_0D(self, realdata=None):
        return self._concatenate(realdata).flatten()

    def unroll_1D(self, realdata=None):
        len_space = self.base_eval_shape[0]
        return (
            self._concatenate(realdata)
            .reshape((len(self._time_points), len_space))
            .transpose()
        )

    def unroll_2D(self, realdata=None, n_dim1=None, n_dim2=None, axis_swaps=None):
        # initialise settings on first run
        if axis_swaps is None:
            axis_swaps = []
        if not self.unroll_params:
            self.unroll_params["n_dim1"] = n_dim1
            self.unroll_params["n_dim2"] = n_dim2
            self.unroll_params["axis_swaps"] = axis_swaps
        # use stored settings on subsequent runs
        if not n_dim1:
            n_dim1 = self.unroll_params["n_dim1"]
            n_dim2 = self.unroll_params["n_dim2"]
            axis_swaps = self.unroll_params["axis_swaps"]
        entries = self._concatenate(realdata).reshape((len(self.t_pts), n_dim1, n_dim2))
        for a, b in axis_swaps:
            entries = np.moveaxis(entries, a, b)
        return entries

    def unroll_3D(
        self, realdata=None, n_dim1=None, n_dim2=None, n_dim3=None, axis_swaps=None
    ):
        if axis_swaps is None:
            axis_swaps = []
        if not self.unroll_params:
            self.unroll_params["n_dim1"] = n_dim1
            self.unroll_params["n_dim2"] = n_dim2
            self.unroll_params["n_dim3"] = n_dim3
            self.unroll_params["axis_swaps"] = axis_swaps
        if n_dim1 is None:
            n_dim1 = self.unroll_params["n_dim1"]
            n_dim2 = self.unroll_params["n_dim2"]
            n_dim3 = self.unroll_params["n_dim3"]
            axis_swaps = self.unroll_params["axis_swaps"]
        # time-major (n_t, output), like unroll_1D/2D
        entries = self._concatenate(realdata).reshape(
            (len(self.t_pts), n_dim1, n_dim2, n_dim3)
        )
        for a, b in axis_swaps:
            entries = np.moveaxis(entries, a, b)
        return entries

    def unroll(self, realdata=None):
        if self._unstructured_grid is not None:
            # (n_entries, n_t), like unroll_1D
            return (
                self._concatenate(realdata).reshape((len(self.t_pts), -1)).transpose()
            )
        if self.dimensions == 0:
            return self.unroll_0D(realdata=realdata)
        elif self.dimensions == 1:
            return self.unroll_1D(realdata=realdata)
        elif self.dimensions == 2:
            return self.unroll_2D(realdata=realdata)
        elif self.dimensions == 3:
            return self.unroll_3D(realdata=realdata)
        else:
            raise NotImplementedError(f"Unsupported data dimension: {self.dimensions}")

    def initialise_unstructured(self):
        """Initialise a variable on an unstructured mesh (possibly secondary)."""
        entries = self.unroll()
        grid = self._unstructured_grid
        if grid.primary is not None:
            # entries vary fastest along the primary mesh
            n_primary = len(grid.primary[1])
            entries = np.swapaxes(entries.reshape(grid.mesh.npts, n_primary, -1), 0, 1)
        self._entries = entries

    def initialise_time_independent(self):
        self._entries = self.unroll_0D()
        self._interp_args = None

    def initialise_0D(self):
        from scipy.integrate import cumulative_trapezoid

        entries = self.unroll_0D()

        if self.cumtrapz_ic is not None:
            entries = cumulative_trapezoid(
                entries, self.t_pts, initial=float(self.cumtrapz_ic)
            )

        # set up interpolation
        self._interp_args = (entries, {"t": self.t_pts})

        self._entries = entries

    def initialise_1D(self):
        entries = self.unroll_1D()

        # The values are at the nodes or, as the shape check allowed, the edges
        nodes = self.mesh.nodes
        space = nodes if entries.shape[0] == len(nodes) else self.mesh.edges

        pts_for_interp, entries_for_interp = self._first_axis_for_interp(space, entries)
        self.first_dim_pts = self.mesh.plot_points

        # assign attributes for reference (either x_sol or r_sol)
        self._entries = entries
        if self.domain[0].endswith("particle"):
            self.first_dimension = "r"
            self.r_sol = space
        elif self.domain[0] in [
            "negative electrode",
            "separator",
            "positive electrode",
        ]:
            self.first_dimension = "x"
            self.x_sol = space
        elif self.domain == ["current collector"]:
            self.first_dimension = "z"
            self.z_sol = space
        elif self.domain[0].endswith("particle size"):
            self.first_dimension = "R"
            self.R_sol = space
        else:
            self.first_dimension = "x"
            self.x_sol = space

        # assign attributes for reference
        self.internal_boundaries = self.mesh.internal_boundaries

        # set up interpolation
        self._interp_args = (
            entries_for_interp,
            {self.first_dimension: pts_for_interp, "t": self._time_points},
        )

    def initialise_2D(self):
        """
        Initialise a 2D object that depends on x and r, x and z, x and R, or R and r.
        """
        first_dim_nodes = self.mesh.nodes
        first_dim_edges = self.mesh.edges
        second_dim_nodes = self.base_variables[0].secondary_mesh.nodes
        second_dim_edges = self.base_variables[0].secondary_mesh.edges
        first_dim_pts = (
            first_dim_nodes
            if self.base_eval_size // len(second_dim_nodes) == len(first_dim_nodes)
            else first_dim_edges
        )

        second_dim_pts = second_dim_nodes
        first_dim_size = len(first_dim_pts)
        second_dim_size = len(second_dim_pts)

        entries = self.unroll_2D(
            realdata=None,
            n_dim1=second_dim_size,
            n_dim2=first_dim_size,
            axis_swaps=[(0, 2), (0, 1)],
        )

        first_dim_for_interp, entries_for_interp = self._first_axis_for_interp(
            first_dim_pts, entries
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

        # Process r-x, x-z, r-R, R-x, or R-z
        if self.domain[0].endswith("particle") and self.domains["secondary"][
            0
        ].endswith("electrode"):
            self.first_dimension = "r"
            self.second_dimension = "x"
            self.r_sol = first_dim_pts
            self.x_sol = second_dim_pts
        elif self.domain[0] in [
            "negative electrode",
            "separator",
            "positive electrode",
        ] and self.domains["secondary"] == ["current collector"]:
            self.first_dimension = "x"
            self.second_dimension = "z"
            self.x_sol = first_dim_pts
            self.z_sol = second_dim_pts
        elif self.domain[0].endswith("particle") and self.domains["secondary"][
            0
        ].endswith("particle size"):
            self.first_dimension = "r"
            self.second_dimension = "R"
            self.r_sol = first_dim_pts
            self.R_sol = second_dim_pts
        elif self.domain[0].endswith("particle size") and self.domains["secondary"][
            0
        ].endswith("electrode"):
            self.first_dimension = "R"
            self.second_dimension = "x"
            self.R_sol = first_dim_pts
            self.x_sol = second_dim_pts
        elif self.domain[0].endswith("particle size") and self.domains["secondary"] == [
            "current collector"
        ]:
            self.first_dimension = "R"
            self.second_dimension = "z"
            self.R_sol = first_dim_pts
            self.z_sol = second_dim_pts
        else:  # pragma: no cover
            raise pybamm.DomainError(
                f"Cannot process 2D object with domains '{self.domains}'."
            )

        # assign attributes for reference
        self._entries = entries
        first_dim_pts_for_interp = first_dim_for_interp
        second_dim_pts_for_interp = second_dim_pts

        # Set pts to edges for nicer plotting
        self.first_dim_pts = self.mesh.plot_points
        self.second_dim_pts = second_dim_edges

        # set up interpolation
        self._interp_args = (
            entries_for_interp,
            {
                self.first_dimension: first_dim_pts_for_interp,
                self.second_dimension: second_dim_pts_for_interp,
                "t": self.t_pts,
            },
        )

    def initialise_2D_scikit_fem(self):
        y_sol = self.mesh.edges["y"]
        len_y = len(y_sol)
        z_sol = self.mesh.edges["z"]
        len_z = len(z_sol)
        entries = self.unroll_2D(
            realdata=None,
            n_dim1=len_y,
            n_dim2=len_z,
            axis_swaps=[(0, 2)],
        )

        # assign attributes for reference
        self._entries = entries
        self.y_sol = y_sol
        self.z_sol = z_sol
        self.first_dimension = "y"
        self.second_dimension = "z"
        self.first_dim_pts = y_sol
        self.second_dim_pts = z_sol

        # set up interpolation
        self._interp_args = (
            entries,
            {"y": y_sol, "z": z_sol, "t": self.t_pts},
        )

    def initialise_3D(self):
        """
        Initialise a 3D object that depends on x, r, and R.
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

        first_dim_size = len(first_dim_pts)
        second_dim_size = len(second_dim_pts)
        third_dim_size = len(third_dim_pts)

        entries = self.unroll_3D(
            realdata=None,
            n_dim1=third_dim_size,
            n_dim2=second_dim_size,
            n_dim3=first_dim_size,
            axis_swaps=[(0, 3), (0, 2), (0, 1)],
        )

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

        # Process r-R-x only
        if (
            self.domain[0].endswith("particle")
            and self.domains["secondary"][0].endswith("particle size")
            and self.domains["tertiary"][0].endswith("electrode")
        ):
            self.first_dimension = "r"
            self.second_dimension = "R"
            self.third_dimension = "x"
            self.r_sol = first_dim_pts
            self.R_sol = second_dim_pts
            self.x_sol = third_dim_pts
        else:  # pragma: no cover
            raise pybamm.DomainError(
                f"Cannot process 3D object with domains '{self.domains}'."
            )

        # assign attributes for reference
        self._entries = entries
        first_dim_pts_for_interp = first_dim_pts
        second_dim_pts_for_interp = second_dim_pts
        third_dim_pts_for_interp = third_dim_pts

        # Set pts to edges for nicer plotting
        self.first_dim_pts = first_dim_edges
        self.second_dim_pts = second_dim_edges
        self.third_dim_pts = third_dim_edges

        # set up interpolation
        self._interp_args = (
            entries_for_interp,
            {
                self.first_dimension: first_dim_pts_for_interp,
                self.second_dimension: second_dim_pts_for_interp,
                self.third_dimension: third_dim_pts_for_interp,
                "t": self.t_pts,
            },
        )

    def initialise_3D_scikit_fem(self):
        x_nodes = self.mesh.nodes
        x_edges = self.mesh.edges
        y_sol = self.base_variables[0].secondary_mesh.edges["y"]
        z_sol = self.base_variables[0].secondary_mesh.edges["z"]
        if self.base_eval_size // (len(y_sol) * len(z_sol)) == len(x_nodes):
            x_sol = x_nodes
        elif self.base_eval_size // (len(y_sol) * len(z_sol)) == len(x_edges):
            x_sol = x_edges

        len_x = len(x_sol)
        len_y = len(y_sol)
        len_z = len(z_sol)
        # x varies fastest, then the current-collector nodes, which run z-fastest
        entries = self.unroll_3D(
            realdata=None,
            n_dim1=len_y,
            n_dim2=len_z,
            n_dim3=len_x,
            axis_swaps=[(0, 3), (2, 0)],
        )

        # assign attributes for reference
        self._entries = entries
        self.x_sol = x_sol
        self.y_sol = y_sol
        self.z_sol = z_sol
        self.first_dimension = "x"
        self.second_dimension = "y"
        self.third_dimension = "z"
        self.first_dim_pts = x_sol
        self.second_dim_pts = y_sol
        self.third_dim_pts = z_sol

        # set up interpolation
        self._interp_args = (
            entries,
            {"x": x_sol, "y": y_sol, "z": z_sol, "t": self.t_pts},
        )

    def __call__(self, t=None, x=None, r=None, y=None, z=None, R=None):
        """
        Evaluate the variable at arbitrary *dimensional* t (and x, r, y, z and/or R),
        using interpolation. A time before the solution starts raises
        ``ValueError``. A time in a gap between sub-solutions or after the end
        gives NaN.
        """
        if self.time_indep:
            # A time integral has one value for the whole solution, whatever t is
            if all(arg is None for arg in (x, r, y, z, R)):
                return self.entries
            return self._interpolate(None, x, r, y, z, R)
        in_gap = None
        if t is not None and np.ndim(t) <= 1:
            self._check_start_time(t)
            in_gap = self._segment_selector.in_gaps(t)
        if self._unstructured_grid is not None:
            values = self._call_unstructured(t, x=x, r=r, y=y, z=z, R=R)
        else:
            values = self._interpolate(t, x, r, y, z, R)
        return fill_gaps(values, in_gap, np.nan)

    @cached_property
    def _segment_selector(self) -> SegmentSelector:
        """Locate interpolation times within the stored segments."""
        return SegmentSelector(self.all_ts, self._gaps)

    def _interpolate(self, t, x, r, y, z, R):
        """Interpolate the variable at the given coordinates."""
        queries = {"t": t, "x": x, "r": r, "y": y, "z": z, "R": R}
        queries = {key: value for key, value in queries.items() if value is not None}
        values, grid = self._interpolation_grid()
        return grid.interpolate(values, queries)

    def _call_unstructured(self, t, **spatial):
        """Interpolate linearly in time, then over the unstructured grid."""
        from scipy.interpolate import interp1d

        entries = self.entries
        if t is not None:
            entries = interp1d(
                self.t_pts,
                entries,
                axis=-1,
                bounds_error=False,
                fill_value="extrapolate",
            )(np.atleast_1d(t))
        result = self._unstructured_grid.interpolate(entries, spatial)
        # scalar t drops the time axis; array-valued t (any length) keeps it
        return result[..., 0] if t is not None and np.ndim(t) == 0 else result

    @property
    def data(self):
        """Same as entries, but different name"""
        return self.entries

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
            If the solve calculated no sensitivities or missed a discrete sum's
            times, or the variable joins segments solved for parameters none of
            which they share.
        """
        self._raise_if_unreadable()
        if self._sensitivity_mismatch is None and len(self.all_inputs[0]) == 0:
            # No inputs, so nothing to be sensitive to
            return {}
        if self._sensitivities is None and self._terms is not None:
            self._sensitivities = self._time_integral_sensitivities()
        self._check_sensitivities_available(bool(self._sensitivities), self._name)
        return self._sensitivities

    def _time_integral_sensitivities(self):
        """A time integral's sensitivities from its terms, or {} if none were asked for."""
        terms = self._terms
        if terms.sensitivities is None and terms.sensitivity_error is None:
            return {}
        self.time_integral.check_no_gaps(self._name, terms, self.t_pts)
        return pack_sensitivity_dict(
            self.time_integral.sensitivities_from_terms(
                self._name, terms, self.all_inputs[0]
            ),
            list(terms.sensitivity_names),
        )

    def _concat(
        self, other: pybamm.ProcessedVariableComputed, new_sol: pybamm.Solution
    ) -> pybamm.ProcessedVariableComputed:
        """
        Returns a new ProcessedVariableComputed object holding the data from this
        object followed by the data from other. A first time point of other that
        repeats the last time point of this object is dropped. A time integral or
        discrete sum, or an expression of one, joins the terms of each, so a gap
        between them adds nothing to an integral and a discrete time on a shared
        boundary counts once. A variable that either side cannot read gives one
        that raises when read.

        Parameters
        ----------
        other : :class:`pybamm.ProcessedVariableComputed`
            The other ProcessedVariableComputed object to append to this one
        new_sol : :class:`pybamm.Solution`
            The new solution object to be used to create the processed variables
        """
        # Solution.__add__ drops other's first time point when it repeats self's last
        n_repeated = int(other.t_pts[0] == self.t_pts[-1])
        joins_time_integrals = self.time_indep or other.time_indep
        read_error = self._read_error or other._read_error
        terms, sensitivities = None, None
        time_integral = self.time_integral
        if read_error is None and joins_time_integrals:
            time_integral, terms, read_error = self._join_time_integral_terms(other)

        mismatch = None
        if read_error is not None:
            # Raise on read rather than here, so the rest of the solution still joins
            base_variables_data = self.base_variables_data + other.base_variables_data
        elif joins_time_integrals:
            # Its value and sensitivities are read from the joined terms
            base_variables_data = []
            mismatch = self._sensitivity_join_mismatch(other)
        else:
            base_variables_data, (sensitivities, mismatch) = self._join_samples(
                other, n_repeated
            )

        new_var = self.__class__(
            self.base_variables + other.base_variables,
            self.base_variables_casadi + other.base_variables_casadi,
            base_variables_data,
            new_sol,
            time_indep=joins_time_integrals,
            time_integral=time_integral,
            name=self._name,
            read_error=read_error,
            time_integral_terms=terms,
        )
        # Not new_sol's: from_sub_solutions passes the final solution to every join
        new_var.t_pts = np.concatenate((self.t_pts, other.t_pts[n_repeated:]))
        new_var._sensitivities = sensitivities
        new_var._sensitivity_mismatch = mismatch
        return new_var

    def _join_samples(self, other, n_repeated):
        """
        Return the data of this variable's time points followed by other's,
        leaving out other's first ``n_repeated`` time points, and the joined
        sensitivities (see :meth:`_join_sensitivities`).
        """
        # Data and sensitivities are time-major, so the repeat is their first rows
        first_data, *later_data = other.base_variables_data
        base_variables_data = [
            *self.base_variables_data,
            first_data[n_repeated:],
            *later_data,
        ]

        def join(value, later):
            rows_repeated = n_repeated * len(later) // len(other.t_pts)
            return np.concatenate((value, later[rows_repeated:]))

        return base_variables_data, self._join_sensitivities(other, join)

    def _join_sensitivities(self, other, join):
        """Join this variable's sensitivities to other's, for the parameters both have.

        Parameters
        ----------
        other : :class:`pybamm.ProcessedVariableComputed`
            The variable joined after this one.
        join : callable
            Joins this variable's array for one parameter to other's.

        Returns
        -------
        sensitivities : dict
            The joined ``"all"`` matrix and per-parameter vectors.
        mismatch : str or None
            If either variable has sensitivities but they share no parameter,
            why the join has none; else None.
        """
        for variable in (self, other):
            if variable._sensitivity_mismatch is not None:
                return {}, variable._sensitivity_mismatch
        mine = self._sensitivities or {}
        theirs = other._sensitivities or {}
        my_names = [key for key in mine if key != "all"]
        their_names = [key for key in theirs if key != "all"]
        if my_names == their_names:
            return {key: join(value, theirs[key]) for key, value in mine.items()}, None
        shared = [name for name in my_names if name in their_names]
        if not shared:
            return {}, sensitivity_mismatch_message([my_names, their_names])
        sensitivities = {name: join(mine[name], theirs[name]) for name in shared}
        sensitivities["all"] = np.column_stack([sensitivities[name] for name in shared])
        return sensitivities, None

    def _sensitivity_join_mismatch(self, other):
        """
        Why the join of this variable to other has no sensitivities, as their
        segments were solved for different parameters, or None.
        """
        for variable in (self, other):
            if variable._sensitivity_mismatch is not None:
                return variable._sensitivity_mismatch
        names = [variable._sensitivity_parameters() for variable in (self, other)]
        if names[0] == names[1]:
            return None
        return sensitivity_mismatch_message(names)

    def _sensitivity_parameters(self):
        """The parameters this variable has sensitivities to, in column order."""
        if self._terms is not None:
            return list(self._terms.sensitivity_names)
        return [name for name in self._sensitivities or {} if name != "all"]

    def _join_time_integral_terms(self, other):
        """
        The joined integral, its terms and any error to raise on read.
        """
        self_integral, other_integral = self.time_integral, other.time_integral
        if (
            self_integral is None
            or other_integral is None
            or self_integral.method != other_integral.method
        ):
            return self_integral, None, (NotImplementedError, _UNJOINABLE_MESSAGE)
        if self._terms is None or other._terms is None:
            return self_integral, None, (NotImplementedError, _NO_TERMS_MESSAGE)
        integral = self_integral._join_grid(
            other_integral, self.t_pts[-1], other.t_pts[0]
        )
        return (
            integral,
            integral.join_terms(self._name, self._terms, other._terms),
            None,
        )

    def _raise_if_unreadable(self):
        """Raise the deferred error for an unavailable variable."""
        if self._read_error is not None:
            error_type, message = self._read_error
            raise error_type(message)


_UNJOINABLE_MESSAGE = (
    "This variable joins solution segments (multi-step experiments or solution "
    "addition) where it is a time integral in some and not in others, so it has "
    "no value over the joined segments."
)

_NO_TERMS_MESSAGE = (
    "This variable joins solution segments (multi-step experiments or solution "
    "addition), one of them saved by PyBaMM 26.11 or earlier, which keeps only "
    "the value of a discrete sum or of an expression of a time integral, not the "
    "terms a join adds up. Solve the segments again to join them."
)
