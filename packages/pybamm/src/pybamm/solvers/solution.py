from __future__ import annotations

#
# Solution class
#
import codecs
import csv
import io
import json
import math
import numbers
import os
import pickle
import warnings
from dataclasses import astuple, dataclass, fields
from itertools import chain, pairwise

import casadi
import numpy as np
import numpy.typing as npt

import pybamm
from pybamm.codegen.compilation import aot_compile
from pybamm.solvers.base_processed_variable import sensitivity_mismatch_message
from pybamm.solvers.base_solver import flatten_inputs
from pybamm.solvers.observation import build_variable, build_variables


class NumpyEncoder(json.JSONEncoder):
    """
    Numpy serialiser helper class that converts numpy arrays to a list.
    Numpy arrays cannot be directly converted to JSON, so the arrays are
    converted to python list objects before encoding.
    """

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        # won't be called since we only need to convert numpy arrays
        return json.JSONEncoder.default(self, obj)  # pragma: no cover


# Rows are formatted this many cells at a time, as pandas does, to bound memory
_CSV_CHUNK_CELLS = 100_000
# Compressions pandas inferred from these extensions, which this writer lacks
_UNSUPPORTED_CSV_COMPRESSION = (
    ".zip",
    ".zst",
    ".tar",
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
)


def _write_csv(data: dict, filename=None) -> str | None:
    """
    Write columns of data as CSV: a header row of their names, then one row per
    entry. Floats are written in their shortest round-trip form, a missing value
    as an empty field, and names are quoted only where needed.

    Parameters
    ----------
    data : dict
        1D arrays of equal length by column name. A scalar is repeated down its
        column.
    filename : str, path-like or file, optional
        The file to write, compressed if its name ends in ``.gz``, ``.bz2`` or
        ``.xz``. A binary file is written as UTF-8. If None, the CSV is returned
        as a string.

    Returns
    -------
    str or None
        The CSV, if ``filename`` is None.

    Raises
    ------
    ValueError
        If a column is not 1D, the columns differ in length, or all are scalars,
        or if the file's name ends in an extension of another compression, such
        as ``.zip``.
    """
    columns = {name: np.asarray(values) for name, values in data.items()}
    if any(values.ndim > 1 for values in columns.values()):
        raise ValueError("Per-column arrays must each be 1-dimensional")
    lengths = {len(values) for values in columns.values() if values.ndim == 1}
    if len(lengths) > 1:
        raise ValueError("All arrays must be of the same length")
    if columns and not lengths:
        raise ValueError("At least one column must be an array, not a scalar")
    n_rows = lengths.pop() if lengths else 0
    columns = {
        name: np.broadcast_to(values, (n_rows,)) for name, values in columns.items()
    }
    chunk_rows = max(1, _CSV_CHUNK_CELLS // max(1, len(columns)))

    def write(file):
        writer = csv.writer(file, lineterminator=os.linesep)
        writer.writerow(columns)
        for start in range(0, n_rows, chunk_rows):
            chunk = [
                _csv_fields(values[start : start + chunk_rows])
                for values in columns.values()
            ]
            writer.writerows(zip(*chunk, strict=True))

    if filename is None:
        buffer = io.StringIO()
        write(buffer)
        return buffer.getvalue()
    if hasattr(filename, "write"):
        if _is_binary_file(filename):
            # UTF-8, as pandas wrote. Unbuffered, so an error leaves nothing to
            # flush and nothing to close the caller's file
            write(codecs.getwriter("utf-8")(filename))
        else:
            write(filename)
        return None
    with _open_for_text(filename) as file:
        write(file)
    return None


def _csv_fields(values):
    """Return the CSV fields of a 1D array, with an empty field where missing."""
    # Python and numpy both write a float64 in its shortest round-trip form;
    # Python is faster, but float32 and complex need numpy's own form
    if values.dtype == np.float64 or values.dtype.kind in "biuO":
        fields = values.tolist()
    else:
        fields = values.astype(str).tolist()
    missing = _is_missing(values)
    if missing.any():
        fields = [
            "" if is_missing else field
            for field, is_missing in zip(fields, missing, strict=True)
        ]
    return fields


def _is_binary_file(file) -> bool:
    """Return whether a file object takes bytes: a binary io class, or a mode with b."""
    return isinstance(file, io.RawIOBase | io.BufferedIOBase) or "b" in str(
        getattr(file, "mode", "")
    )


def _is_missing(values):
    """Return where a 1D array holds NaN, or None in an object array."""
    if values.dtype.kind in "fc":
        return np.isnan(values)
    if values.dtype.kind == "O":
        return np.array(
            [
                entry is None or (isinstance(entry, float) and math.isnan(entry))
                for entry in values.tolist()
            ],
            dtype=bool,
        )
    return np.zeros(values.shape, dtype=bool)


def _open_for_text(filename):
    """Open a file to write text to, compressed as its extension asks."""
    name = os.fsdecode(filename)
    if name.lower().endswith(_UNSUPPORTED_CSV_COMPRESSION):
        raise ValueError(
            f"Cannot write CSV to {name!r}: it can be compressed only as .gz, .bz2 "
            "or .xz"
        )
    suffix = os.path.splitext(name)[1].lower()
    if suffix == ".gz":
        import gzip

        opener = gzip.open
    elif suffix == ".bz2":
        import bz2

        opener = bz2.open
    elif suffix == ".xz":
        import lzma

        opener = lzma.open
    else:
        opener = open
    mode = "w" if opener is open else "wt"
    return opener(filename, mode, newline="", encoding="utf-8")


@dataclass(frozen=True, slots=True)
class SolverStatistics:
    """Counts of the work an integrator did to produce a solution.

    Attributes
    ----------
    number_of_steps : int
        Internal time steps taken.
    number_of_linear_solver_setups : int
        Calls to the linear solver setup, such as Jacobian factorisations.
    number_of_nonlinear_solver_iterations : int
        Iterations of the nonlinear (Newton) solver.
    number_of_nonlinear_solver_fails : int
        Convergence failures of the nonlinear solver.
    number_of_error_test_failures : int
        Steps rejected by the local error test.
    number_of_linear_solver_setups_from_checkpoint : int
        Linear solver setups triggered by a checkpoint or reinitialisation.
    number_of_linear_solver_setups_from_first_convergence_fail : int
        Linear solver setups triggered by a first nonlinear convergence failure.
    number_of_linear_solver_setups_from_second_convergence_fail : int
        Linear solver setups triggered by a second nonlinear convergence failure.
    number_of_linear_solver_setups_from_error_test_fail : int
        Linear solver setups triggered by a local error test failure.
    number_of_linear_solver_setups_from_step_success : int
        Linear solver setups triggered after a successful step.
    problem_setup_time_secs : float
        Seconds spent building the problem, before any initialisation.
    ic_time_secs : float
        Seconds spent computing consistent initial conditions.
    solver_setup_time_secs : float
        Seconds spent creating the solver instance.

    Only :class:`pybamm.DiffsolSolver` reports the fields after
    ``number_of_error_test_failures``.
    """

    number_of_steps: int = 0
    number_of_linear_solver_setups: int = 0
    number_of_nonlinear_solver_iterations: int = 0
    number_of_nonlinear_solver_fails: int = 0
    number_of_error_test_failures: int = 0
    number_of_linear_solver_setups_from_checkpoint: int = 0
    number_of_linear_solver_setups_from_first_convergence_fail: int = 0
    number_of_linear_solver_setups_from_second_convergence_fail: int = 0
    number_of_linear_solver_setups_from_error_test_fail: int = 0
    number_of_linear_solver_setups_from_step_success: int = 0
    problem_setup_time_secs: float = 0.0
    ic_time_secs: float = 0.0
    solver_setup_time_secs: float = 0.0

    def __add__(self, other: SolverStatistics) -> SolverStatistics:
        if not isinstance(other, SolverStatistics):
            return NotImplemented
        return SolverStatistics(
            *(a + b for a, b in zip(astuple(self), astuple(other), strict=True))
        )

    def __setstate__(self, state: list) -> None:
        # Pickles from before the diffsol fields carry only the leading values
        for index, field in enumerate(fields(self)):
            value = state[index] if index < len(state) else field.default
            object.__setattr__(self, field.name, value)


# Shared by every first and last state, which do no solver work
_NO_SOLVER_STATISTICS = SolverStatistics()


def _sum_solver_statistics(solutions) -> SolverStatistics | None:
    """Total the solver statistics of ``solutions``.

    Parameters
    ----------
    solutions : list of :class:`pybamm.Solution`
        The solutions whose statistics are summed.

    Returns
    -------
    :class:`pybamm.SolverStatistics` or None
        The field-wise sum, or None if any solution has no statistics.
    """
    statistics = [solution.solver_statistics for solution in solutions]
    if any(stats is None for stats in statistics):
        return None
    return sum(statistics[1:], statistics[0])


class SolutionBase:
    """Base class for all PyBaMM solution types (time-series and EIS).

    Subclasses populate ``self._data`` (a :class:`~pybamm.FuzzyDict`) with
    named data arrays so that ``solution["Variable name"]`` works uniformly
    across solution types.
    """

    # An experiment keeps several solutions per step, so solutions have no
    # __dict__; set_up_time and solve_time are set by solvers and simulations
    __slots__ = ("__weakref__", "_data", "set_up_time", "solve_time")

    def __init__(self):
        self.set_up_time = None
        self.solve_time = None
        self._data = pybamm.FuzzyDict()

    def __setstate__(self, state: dict | tuple) -> None:
        """Restore a pickled solution.

        Parameters
        ----------
        state : dict or tuple
            The ``(instance dict, slots)`` pair a solution pickles, or the
            single dict of a solution pickled before solutions had slots.
        """
        if isinstance(state, tuple):
            instance_state, slot_state = state
            state = {**(instance_state or {}), **(slot_state or {})}
        dropped = []
        for name, value in state.items():
            try:
                setattr(self, name, value)
            except AttributeError:
                dropped.append(name)
        if dropped:
            pybamm.logger.warning(
                f"Dropped attributes {dropped} that {type(self).__name__} "
                "does not define when loading a pickled solution"
            )

    def __getitem__(self, key):
        """Access a variable by name."""
        return self._data[key]

    @property
    def data(self):
        """Dict-like view of all computed variable data."""
        return self._data

    @property
    def total_time(self):
        if self.set_up_time is None or self.solve_time is None:
            return None
        return self.set_up_time + self.solve_time

    def save(self, filename):
        """Save the entire solution using pickle."""
        with open(filename, "wb") as f:
            pickle.dump(self, f, pickle.HIGHEST_PROTOCOL)

    def get_data_dict(self):
        """Return solution data as a plain ``dict``.

        Returns
        -------
        dict
            Mapping of variable names to NumPy arrays.
        """
        return dict(self._data)

    def save_data(self, filename, to_format="csv", short_names=None):
        """Save solution data to a file.

        Parameters
        ----------
        filename : str
            The file path to save to.
        to_format : str, optional
            Output format: ``"csv"`` (default), ``"json"``, ``"pickle"``
            or ``"matlab"``.
        short_names : dict, optional
            Dictionary of shortened names to use when saving.
        """
        data = self.get_data_dict()
        if short_names:
            data = {short_names.get(k, k): v for k, v in data.items()}

        if to_format == "csv":
            _write_csv(data, filename)
        elif to_format == "json":
            with open(filename, "w") as f:
                json.dump(data, f, cls=NumpyEncoder)
        elif to_format == "pickle":
            with open(filename, "wb") as f:
                pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)
        elif to_format == "matlab":
            from scipy.io import savemat as _savemat

            _savemat(filename, data)
        else:
            raise ValueError(
                f"Unrecognised format '{to_format}'. "
                "Must be 'csv', 'json', 'pickle', or 'matlab'."
            )


class EISSolution(SolutionBase):
    """Solution for frequency-domain EIS simulations.

    Variables are accessible via dict-style access, e.g.
    ``solution["Impedance [Ohm]"]``, ``solution["Frequency [Hz]"]``.

    Parameters
    ----------
    frequencies : np.ndarray
        Frequencies in Hz at which impedance was computed.
    impedance : np.ndarray
        Complex impedance values at each frequency.
    components : dict, optional
        Named per-electrode impedances, e.g.
        ``{"Positive electrode impedance [Ohm]": ..., "Negative electrode impedance [Ohm]": ...}``,
        made available alongside ``solution.impedance``.
    """

    __slots__ = ()

    def __init__(self, frequencies, impedance, components=None):
        super().__init__()
        impedance = np.asarray(impedance, dtype=complex)
        self._data["Frequency [Hz]"] = np.asarray(frequencies)
        self._data["Impedance [Ohm]"] = impedance
        self._data["Z_re [Ohm]"] = impedance.real
        self._data["Z_im [Ohm]"] = impedance.imag
        for name, values in (components or {}).items():
            self._data[name] = np.asarray(values, dtype=complex)

    @property
    def frequencies(self):
        """Frequencies in Hz."""
        return self._data["Frequency [Hz]"]

    @property
    def impedance(self):
        """Complex impedance values."""
        return self._data["Impedance [Ohm]"]

    def get_data_dict(self):
        """Return EIS data as a plain ``dict`` suitable for export.

        Returns real-valued columns only (frequencies, real and imaginary
        parts of impedance).  Use ``solution["Impedance [Ohm]"]`` for the
        complex-valued array.
        """
        return {
            "Frequency [Hz]": self.frequencies,
            "Z_re [Ohm]": self._data["Z_re [Ohm]"],
            "Z_im [Ohm]": self._data["Z_im [Ohm]"],
        }

    def nyquist_plot(self, **kwargs):
        """Generate a Nyquist plot from the impedance data.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to :func:`pybamm.nyquist_plot`. When
            per-electrode impedances are present, ``label`` is ignored because
            each component is labeled automatically.

        Returns
        -------
        fig : matplotlib.figure.Figure or None
        ax : matplotlib.axes.Axes
        """
        from pybamm.plotting.nyquist_plot import nyquist_plot

        electrode_keys = [
            key for key in self._data if key.endswith(" electrode impedance [Ohm]")
        ]
        if not electrode_keys:
            return nyquist_plot(self.impedance, **kwargs)

        plot_kwargs = dict(kwargs)
        ax = plot_kwargs.pop("ax", None)
        show_plot = plot_kwargs.pop("show_plot", True)
        plot_kwargs.pop("label", None)
        fig, ax = nyquist_plot(
            self.impedance,
            ax=ax,
            show_plot=False,
            label="Cell",
            **plot_kwargs,
        )
        for key in electrode_keys:
            label = key.removesuffix(" impedance [Ohm]")
            _, ax = nyquist_plot(
                self._data[key],
                ax=ax,
                show_plot=False,
                label=label,
                **plot_kwargs,
            )
        ax.legend()

        if show_plot:  # pragma: no cover
            plt = pybamm.import_optional_dependency("matplotlib.pyplot")
            plt.show()

        return fig, ax

    def bode_plot(self, **kwargs):
        """Generate a Bode plot from the impedance data.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to :func:`pybamm.bode_plot`.

        Returns
        -------
        fig : matplotlib.figure.Figure or None
        ax : tuple of matplotlib.axes.Axes
        """
        from pybamm.plotting.bode_plot import bode_plot

        return bode_plot(self.frequencies, self.impedance, **kwargs)

    def plot(self, **kwargs):
        """Plot Nyquist and Bode plots side by side.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to :func:`pybamm.eis_plot`.

        Returns
        -------
        fig : matplotlib.figure.Figure
        axes : tuple of matplotlib.axes.Axes
        """
        from pybamm.plotting.eis_plot import eis_plot

        return eis_plot(self, **kwargs)


_DEFAULT_SOLUTION_OPTIONS = {
    "compile": False,
    "cse": True,
    "inputs_check": False,
    "is_diff_in": [False, True, False],
    "is_diff_out": [True],
    "regularity_check": False,
    "error_on_fail": False,
}


class Solution(SolutionBase):
    """
    Class containing the solution of, and various attributes associated with, a PyBaMM
    model.

    A solution behaves like a dictionary of :class:`pybamm.ProcessedVariable`
    objects, keyed by variable name. Index it with a name to get a variable, and
    call the variable to evaluate it, e.g. ``solution["Voltage [V]"](t=100)``.

    Parameters
    ----------
    all_ts : :class:`numpy.array`, size (n,) (or list of these)
        A one-dimensional array containing the times at which the solution is evaluated.
        A list of times can be provided instead to initialize a solution with
        sub-solutions.
    all_ys : :class:`numpy.array`, size (m, n) (or list of these)
        A two-dimensional array containing the values of the solution. y[i, :] is the
        vector of solutions at time t[i].
        A list of ys can be provided instead to initialize a solution with
        sub-solutions.
    all_models : :class:`pybamm.BaseModel`
        The model that was used to calculate the solution.
        A list of models can be provided instead to initialize a solution with
        sub-solutions that have been calculated using those models.
    all_inputs : dict (or list of these)
        The inputs that were used to calculate the solution
        A list of inputs can be provided instead to initialize a solution with
        sub-solutions.
    t_event : :class:`numpy.array`, size (1,)
        A zero-dimensional array containing the time at which the event happens.
    y_event : :class:`numpy.array`, size (m,)
        A one-dimensional array containing the value of the solution at the time when
        the event happens.
    termination : str
        String to indicate why the solution terminated
    all_sensitivities: dict of lists
        sensitivities are provided as a dict of {parameter: [sensitivities]} pairs.
    all_t_evals : :class:`numpy.array` (or list of these), optional
        Evaluation time breakpoints for each segment, one array per entry in
        ``all_ts``.  When provided by the solver these contain the ``t_eval``
        times (including merged discontinuity times).  If None (the default),
        the property returns ``all_ts`` for each segment, since each point
        is asssumed to be an evaluation time.
    variables_returned: bool
        Bool to indicate if `all_ys` contains the full state vector, or is empty because
        only requested variables have been returned. True if `output_variables` is used
        with a solver, otherwise False.
    check_solution: bool
        Bool to indicate if the solution should be checked for large y values.
    options: dict, optional
        Overrides for :meth:`process_casadi_var`. Unspecified keys fall back
        to ``_DEFAULT_SOLUTION_OPTIONS`` -- the casadi ``Function`` flags and
        the ``compile`` flag (``True`` = AOT, ``False`` = in-process VM).
        Solvers should forward the user's selection so observed variables use
        the same backend as the integration.

    t_additive : :class:`numpy.array`, optional
        Sorted times between the stored states, included in ``t`` and evaluated by
        Hermite interpolation of the states.
    """

    # Solvers, Simulation and make_cycle_solution set all_first_states, closest_event_idx,
    # cycle_summary_variables, extrap_events, integration_time, solver_statistics and steps
    __slots__ = (
        "_all_inputs_casadi",
        "_all_inputs_stacked",
        "_all_models",
        "_all_sensitivities",
        "_all_t_evals",
        "_all_time_sensitivities",
        "_all_ts",
        "_all_yps",
        "_all_ys",
        "_all_ys_and_sens",
        "_cycles",
        "_first_state",
        "_gaps",
        "_initial_start_time",
        "_last_state",
        "_observable",
        "_options",
        "_point_time_sensitivities",
        "_sensitivities",
        "_sensitivity_mismatch",
        "_sub_solutions",
        "_summary_variables",
        "_t",
        "_t_additive",
        "_t_end_sensitivities",
        "_t_eval",
        "_t_event",
        "_t_event_sensitivities",
        "_termination",
        "_user_options",
        "_variables",
        "_y",
        "_y0",
        "_y0_sensitivities",
        "_y_event",
        "_y_event_sensitivities",
        "_yp",
        "all_first_states",
        "all_inputs",
        "all_summary_variables",
        "closest_event_idx",
        "cycle_summary_variables",
        "extrap_events",
        "integration_time",
        "solver_statistics",
        "steps",
        "variables_returned",
    )

    def __init__(
        self,
        all_ts,
        all_ys,
        all_models,
        all_inputs,
        t_event=None,
        y_event=None,
        termination="final time",
        all_sensitivities=None,
        all_yps=None,
        all_t_evals=None,
        variables_returned=False,
        check_solution=True,
        options=None,
        t_additive=None,
        _validate_time_structure=True,
    ):
        if not isinstance(all_ts, list):
            all_ts = [all_ts]
        if _validate_time_structure:
            self._ensure_sorted_t(all_ts, "all_ts")
        if not isinstance(all_ys, list):
            all_ys = [all_ys]
        if not isinstance(all_models, list):
            all_models = [all_models]
        self._all_ts = all_ts
        self._all_ys = all_ys
        self._all_ys_and_sens = all_ys
        self._all_models = all_models

        if (all_yps is not None) and not isinstance(all_yps, list):
            all_yps = [all_yps]
        self._all_yps = all_yps

        if all_t_evals is None:
            all_t_evals = all_ts
        else:
            if not isinstance(all_t_evals, list):
                all_t_evals = [all_t_evals]
            if _validate_time_structure:
                self._ensure_t_evals(all_ts=all_ts, all_t_evals=all_t_evals)
        self._all_t_evals = all_t_evals
        self._user_options = options or {}
        self._options = _DEFAULT_SOLUTION_OPTIONS | self._user_options
        self.variables_returned = variables_returned
        # computed lazily on first access; see the `observable` property
        self._observable = None

        # Set up inputs
        if not isinstance(all_inputs, list):
            all_inputs_copy = dict(all_inputs)
            for key, value in all_inputs_copy.items():
                if isinstance(value, numbers.Number):
                    all_inputs_copy[key] = np.array([value])
            self.all_inputs = [all_inputs_copy]
        else:
            self.all_inputs = all_inputs

        if all_sensitivities is None:
            all_sensitivities = {}
        if not isinstance(all_sensitivities, dict):
            raise TypeError(
                "sensitivities arg needs to be a dict of {parameter: [sensitivities]} "
            )
        self._all_sensitivities = {}
        for key, value in all_sensitivities.items():
            if isinstance(value, list):
                self._all_sensitivities[key] = value
            else:
                self._all_sensitivities[key] = [value]

        # Events
        self._t_event = t_event
        self._y_event = y_event
        self._termination = termination
        self.closest_event_idx = None
        # Initial state of an output_variables solve, which stores no states
        self._y0 = None
        # Such a solve's state sensitivities at its first and last time points
        self._y0_sensitivities = None
        self._y_event_sensitivities = None
        # How the event, end and per-segment bounding times move with the inputs
        self._t_event_sensitivities = None
        self._t_end_sensitivities = None
        self._all_time_sensitivities = None
        # For a first or last state: how its time moves, so its rows are totals
        self._point_time_sensitivities = None

        super().__init__()
        self.integration_time = None
        self.solver_statistics = None

        self._all_inputs_stacked = None
        self._all_inputs_casadi = None

        self._variables = {}

        # Sub-solutions concatenated into this one. Empty list means "just
        # self"; storing self here would create a refcount cycle that the
        # cyclic GC would have to reap, delaying release of large solutions.
        self._sub_solutions = []
        self._sensitivity_mismatch = None
        # Joins supply their own gaps because they may have dropped a shared time.
        self._gaps = ()
        if _validate_time_structure and len(all_ts) > 1:
            self._gaps = tuple(
                (float(before[-1]), float(after[0]))
                for before, after in pairwise(t for t in all_ts if len(t))
                if after[0] > np.nextafter(before[-1], np.inf)
            )

        # initialize empty cycles
        self._cycles = []

        # Initialize empty inputs
        self._t = None
        self._t_additive = t_additive
        self._t_eval = None
        self._y = None
        self._yp = None
        self._sensitivities = None

        # Initialize empty summary variables
        self._summary_variables = None

        # Initialise initial start time
        self.initial_start_time = None

        self._first_state = None
        self._last_state = None

        # Check no ys are too large
        if check_solution:
            self.check_ys_are_not_too_large()

        # Solution now uses CasADi
        pybamm.citations.register("Andersson2019")

    def __setstate__(self, state: dict | tuple) -> None:
        # An older pickle may lack attributes added since, and caches the
        # first and last states under their property names
        self.solver_statistics = None
        self._first_state = None
        self._last_state = None
        self._t_additive = None
        self._y0 = None
        self._y0_sensitivities = None
        self._y_event_sensitivities = None
        self._sensitivity_mismatch = None
        # Unknown: its gaps are inferred from its times
        self._gaps = None
        self._t_event_sensitivities = None
        self._t_end_sensitivities = None
        self._all_time_sensitivities = None
        self._point_time_sensitivities = None
        if isinstance(state, dict):
            state = {
                f"_{name}" if name in ("first_state", "last_state") else name: value
                for name, value in state.items()
            }
        super().__setstate__(state)

    def has_sensitivities(self) -> bool:
        return len(self._all_sensitivities) > 0

    @property
    def sensitivity_names(self) -> list[str]:
        """
        Names of the inputs this solution has sensitivities for, in the column
        order of ``sensitivities["all"]``.
        """
        return [key for key in self._all_sensitivities if key != "all"]

    @staticmethod
    def _ensure_t_evals(all_ts, all_t_evals):
        # all_ts is already checked upstream
        if all_ts is all_t_evals:
            return

        if len(all_ts) != len(all_t_evals):
            raise ValueError(
                "The length of `all_t_evals` must match the length of `all_ts`"
            )
        Solution._ensure_sorted_t(all_t_evals, "all_t_evals")

        for t, t_eval in zip(all_ts, all_t_evals, strict=True):
            if len(t) == 0:
                continue

            if t_eval[0] < t[0] or t_eval[-1] > t[-1]:
                raise ValueError(
                    "The values of the `all_t_evals` segments must be within the same interval as `all_ts`"
                )

    @staticmethod
    def _ensure_sorted_t(ts: list[np.ndarray], name: str):
        t_f_previous = None
        for t in ts:
            if len(t) == 0:
                continue

            if not pybamm.solvers.processed_variable._is_sorted(t):
                raise ValueError(
                    f"Time segment `{name}` must be unique and sorted in increasing order."
                )

            t_0_current = t[0]
            if t_f_previous is not None and t_0_current <= t_f_previous:
                raise ValueError(
                    f"The `{name}` time vector must be strictly increasing across all segments "
                    "of the sub-solutions."
                )
            t_f_previous = t[-1]

    @property
    def t(self) -> np.ndarray:
        """Times at which the solution is evaluated, including ``t_additive``"""
        if self._t is None:
            self._t = np.concatenate(self.all_ts)
            t_additive = self.t_additive
            if t_additive is not None:
                self._t = np.union1d(self._t, t_additive)
        return self._t

    @property
    def t_additive(self) -> np.ndarray | None:
        """Times between the stored states that resolve the solver's upsampled
        output variable, or None if the solver did not upsample"""
        return self._t_additive

    @staticmethod
    def _join_t_additive(solutions):
        """The solutions' ``t_additive`` joined, or None if none has any."""
        parts = [s._t_additive for s in solutions if s._t_additive is not None]
        return np.concatenate(parts) if parts else None

    @property
    def t_eval(self) -> np.ndarray:
        """Evaluation time breakpoints for each segment"""
        if self._t_eval is None:
            self._t_eval = np.concatenate(self.all_t_evals)
        return self._t_eval

    @property
    def y(self):
        """The stored states, concatenated (deprecated)."""
        warnings.warn(
            "`Solution.y` is deprecated and will be removed in 27.2; "
            "it holds only the stored states, which need not match `Solution.t`. "
            "Use `solution[name]` for variables, or `all_ys` for the raw states.",
            DeprecationWarning,
            stacklevel=2,
        )
        if self._y is None:
            self._y = self._concatenate_states(self.all_ys)
        return self._y

    @property
    def yp(self):
        """The stored state time derivatives, concatenated (deprecated)."""
        warnings.warn(
            "`Solution.yp` is deprecated and will be removed in 27.2; "
            "it holds only the stored states, which need not match `Solution.t`. "
            "Use `all_yps` for the raw state derivatives.",
            DeprecationWarning,
            stacklevel=2,
        )
        if self.hermite_interpolation and self._yp is None:
            self._yp = self._concatenate_states(self.all_yps)
        return self._yp

    def _concatenate_states(
        self, states: list[np.ndarray | casadi.DM | casadi.MX]
    ) -> np.ndarray | casadi.DM | casadi.MX:
        if len(states) == 1:
            return states[0]

        try:
            if isinstance(states[0], casadi.DM | casadi.MX):
                return casadi.horzcat(*states)
            else:
                return np.hstack(states)
        except ValueError as error:
            raise pybamm.SolverError(
                "The solution is made up from different models, so the states cannot be "
                "computed explicitly."
            ) from error

    @property
    def data(self):
        for k, v in self._variables.items():
            if k not in self._data:
                self._data[k] = v.data
        return self._data

    @property
    def sensitivities(self):
        """Values of the sensitivities. Returns a dict of param_name: np_array

        The arrays are read-only; copy one to change it.

        Raises
        ------
        :class:`pybamm.SolverError`
            If the solution joins segments with sensitivities to different
            parameters.
        """
        mismatch = self._sensitivity_mismatch
        if mismatch is not None:
            raise pybamm.SolverError(mismatch)
        if self._sensitivities is None:
            self.set_sensitivities()
        return self._sensitivities

    @staticmethod
    def _join_sensitivity_mismatch(solutions) -> str | None:
        """Why these solutions cannot share sensitivity columns, if applicable."""
        for solution in solutions:
            if solution._sensitivity_mismatch is not None:
                return solution._sensitivity_mismatch
        names = [solution.sensitivity_names for solution in solutions]
        if any(columns != names[0] for columns in names[1:]):
            return sensitivity_mismatch_message(names)
        return None

    def _set_join_endpoints(self, first, last, mismatch):
        """Keep endpoint derivatives even when the joined trajectory has none."""
        self._sensitivity_mismatch = mismatch
        self._y0_sensitivities = first._y0_sensitivities
        self._y_event_sensitivities = last._y_event_sensitivities
        if mismatch is not None:
            if self._y0_sensitivities is None:
                self._y0_sensitivities = first._endpoint_sensitivities(0)
            if self._y_event_sensitivities is None:
                self._y_event_sensitivities = last._endpoint_sensitivities(-1)

    def set_sensitivities(self):
        """Stack the per-segment sensitivities into one array per parameter.

        Each array is read-only. A single segment's are views of the stored
        ones; with several, the stacked ``"all"`` array is the only copy and
        each parameter's entry is a view of its columns.
        """
        self._sensitivities = {}
        if not self.has_sensitivities():
            return

        def stack(segments):
            if len(segments) == 1:
                # Flag a view, not the stored array that copies of the solution share
                stacked = np.asarray(segments[0]).view()
            else:
                stacked = np.vstack(segments)
            stacked.flags.writeable = False
            return stacked

        names = self.sensitivity_names
        all_segments = self._all_sensitivities.get("all")
        if all_segments is None:
            columns = None
        else:
            stacked = stack(all_segments)
            self._sensitivities["all"] = stacked
            columns = self._name_columns(names, stacked)
        for name in names:
            if columns is None:
                self._sensitivities[name] = stack(self._all_sensitivities[name])
            else:
                self._sensitivities[name] = stacked[:, columns[name]]

    def _name_columns(self, names, stacked):
        """Each parameter's columns of ``stacked``, or None if they do not tile it.

        Parameters
        ----------
        names : list of str
            The parameters, in column order.
        stacked : numpy.ndarray
            The stacked ``"all"`` sensitivities.

        Returns
        -------
        dict or None
            Map of name to the slice of its columns.
        """
        widths = []
        for name in names:
            first = self._all_sensitivities[name][0]
            if np.ndim(first) != 2:
                return None
            widths.append(first.shape[1])
        if np.ndim(stacked) != 2 or sum(widths) != stacked.shape[1]:
            return None
        columns = {}
        start = 0
        for name, width in zip(names, widths, strict=True):
            columns[name] = slice(start, start + width)
            start += width
        return columns

    def check_ys_are_not_too_large(self):
        # Only check last one so that it doesn't take too long
        # We only care about the cases where y is growing too large without any
        # restraint, so if y gets large in the middle then comes back down that is ok
        t, y, model = self.all_ts[-1], self.all_ys[-1], self.all_models[-1]
        t = t[-1]
        y = y[:, -1]

        max_y_value = pybamm.settings.max_y_value
        if y.size == 0 or np.max(y) <= max_y_value:
            return

        for var in chain(model.rhs.keys(), model.algebraic.keys()):
            y_var = self[var.name](t)
            if np.any(y_var > max_y_value):
                pybamm.logger.error(
                    f"Solution for '{var}' exceeds the maximum allowed value "
                    f"of `{max_y_value}. This could be due to "
                    "incorrect scaling, model formulation, or "
                    "parameter values. The maximum allowed value is set by "
                    "'pybammm.settings.max_y_value'."
                )

    @property
    def all_ts(self) -> list[np.ndarray]:
        return self._all_ts

    @property
    def all_t_evals(self) -> list[np.ndarray]:
        return self._all_t_evals

    @property
    def all_ys(self) -> list[np.ndarray | casadi.DM | casadi.MX]:
        return self._all_ys

    @property
    def all_models(self):
        """Model(s) used for solution"""
        return self._all_models

    @property
    def all_inputs_stacked(self) -> list[np.ndarray]:
        if self._all_inputs_stacked is None:
            self._all_inputs_stacked = [flatten_inputs(inp) for inp in self.all_inputs]
        return self._all_inputs_stacked

    @property
    def all_inputs_casadi(self) -> list[casadi.DM]:
        if self._all_inputs_casadi is None:
            self._all_inputs_casadi = [
                casadi.vertcat(inp) for inp in self.all_inputs_stacked
            ]
        return self._all_inputs_casadi

    @property
    def all_yps(self) -> list[np.ndarray | casadi.DM | casadi.MX] | None:
        return self._all_yps

    @property
    def hermite_interpolation(self) -> bool:
        return self.all_yps is not None

    @property
    def t_event(self):
        """Time at which the event happens"""
        return self._t_event

    @property
    def y_event(self):
        """Value of the solution at the time of the event"""
        return self._y_event

    @property
    def t_event_sensitivities(self) -> dict | None:
        """Sensitivities of the event time to the inputs.

        ``dt_event/dp = -(g_y S + g_p + g_s ds/dp) / (g_y y' + g_t)`` at the event
        ``g(t, y, p, s) = 0`` that ended the solve, with state sensitivities ``S``,
        state time derivatives ``y'`` and step start time ``s``. A join keeps only
        the inputs every segment shares. An entry is NaN where undefined, as at a
        tangent event.

        Returns
        -------
        dict or None
            A read-only ``(1,)`` array per input and a ``(1, n_p)`` row under
            ``"all"``, or None without an event or sensitivities.

        Raises
        ------
        :class:`pybamm.SolverError`
            If the solution joins segments with sensitivities to different
            parameters, none of which all of them share.
        """
        if self._sensitivity_mismatch is not None:
            raise pybamm.SolverError(self._sensitivity_mismatch)
        sensitivities = self._t_event_sensitivities
        names = self.sensitivity_names
        if sensitivities is None or not names:
            return None
        if [name for name in sensitivities if name != "all"] == names:
            return sensitivities
        # The event's segment may have more inputs than the join keeps
        shared = {name: sensitivities[name] for name in names}
        shared["all"] = np.column_stack(list(shared.values()))
        shared["all"].flags.writeable = False
        return shared

    def _segment_time_sensitivities(self) -> list[dict | None]:
        """How the first and last time of each segment move with the inputs.

        Returns
        -------
        list
            One entry per segment of ``all_ts``: a dict of ``[dt_first/dp,
            dt_last/dp, dt_start/dp]`` per input, where ``t_start`` is the start
            time of the step the segment belongs to, or None if no time moves.
        """
        segments = self._all_time_sensitivities
        if segments is None or len(segments) != len(self.all_ts):
            return [None] * len(self.all_ts)
        return segments

    @staticmethod
    def _join_time_sensitivities(solutions) -> list[dict | None] | None:
        """Concatenate the per-segment time sensitivities of ``solutions``."""
        if all(s._all_time_sensitivities is None for s in solutions):
            return None
        return [
            segment for s in solutions for segment in s._segment_time_sensitivities()
        ]

    def _copy_time_sensitivities(self, other: Solution) -> None:
        """Take the event and end time sensitivities of ``other``."""
        self._t_event_sensitivities = other._t_event_sensitivities
        self._t_end_sensitivities = other._t_end_sensitivities

    @property
    def termination(self):
        """Reason for termination"""
        return self._termination

    @termination.setter
    def termination(self, value):
        """Updates the reason for termination"""
        self._termination = value

    @property
    def observable(self) -> bool:
        if self._observable is None:
            self._observable = bool(self._all_models) and all(
                model.solution_observable for model in self._all_models
            )
        return self._observable

    def _check_observable(self):
        if self.observable:
            return

        # Collect unique reasons from all models
        unique_reasons = set()
        for model in self.all_models:
            if model.solution_observable:
                continue
            status = model.solution_observable_status
            if status:
                unique_reasons.add(
                    "the model was not processed by both `ParameterValues.process_model()` and "
                    "`Discretisation.process_model()`, so it cannot process new symbols"
                )
            else:
                unique_reasons.add(status.value)
        if unique_reasons:
            reasons_str = ", ".join(sorted(unique_reasons))
            raise ValueError(f"Solution is not observable: {reasons_str}")

    @property
    def user_options(self) -> dict:
        return self._user_options

    @property
    def options(self) -> dict:
        return self._options

    @property
    def first_state(self):
        """
        A Solution object that only contains the first state. This is faster to evaluate
        than the full solution when only the first state is needed (e.g. to initialize
        a model with the solution). When the first time moves with the inputs (a
        step that starts at an event), its sensitivities are total derivatives
        along that moving time.
        """
        if self._first_state is None:
            self._first_state = self._build_first_state()
        return self._first_state

    def _endpoint_sensitivities(self, end: int) -> dict:
        """Sensitivities at the first (0) or last (-1) stored time."""
        if not self._all_sensitivities:
            return {}
        n_states = self.all_models[end].len_rhs_and_alg
        rows = slice(n_states) if end == 0 else slice(-n_states, None)
        # A reduced solution must not retain a whole trajectory through a view.
        return {
            name: values[end][rows, :].copy()
            for name, values in self._all_sensitivities.items()
        }

    def _build_first_state(self):
        sensitivities = self._y0_sensitivities
        if sensitivities is None:
            sensitivities = self._endpoint_sensitivities(0)

        if self.all_yps is None:
            all_yps = None
        else:
            all_yps = self.all_yps[0][:, :1]

        if self._y0 is None:
            all_ys = self.all_ys[0][:, :1]
        else:
            all_ys = self._y0.reshape(-1, 1)

        new_sol = Solution(
            self.all_ts[0][:1],
            all_ys,
            self.all_models[:1],
            self.all_inputs[:1],
            None,
            None,
            "final time",
            all_sensitivities=sensitivities,
            all_yps=all_yps,
            options=self.user_options,
        )
        # stacked/casadi stay lazy; built from all_inputs[:1] on first access
        new_sol._sub_solutions = self.sub_solutions[:1]
        first_segment = self._segment_time_sensitivities()[0]
        if first_segment is not None:
            # The first state is at the first time, so its time moves as that does
            new_sol._t_end_sensitivities = {
                name: bounds[0] for name, bounds in first_segment.items()
            }
            new_sol._point_time_sensitivities = new_sol._t_end_sensitivities
            new_sol._all_time_sensitivities = [
                {name: bounds[[0, 0, 2]] for name, bounds in first_segment.items()}
            ]

        new_sol.solve_time = 0
        new_sol.integration_time = 0
        new_sol.solver_statistics = _NO_SOLVER_STATISTICS
        new_sol.set_up_time = 0

        return new_sol

    @property
    def last_state(self):
        """
        A Solution object that only contains the final state. This is faster to evaluate
        than the full solution when only the final state is needed (e.g. to initialize
        a model with the solution). When the final time moves with the inputs (an
        event, see :attr:`t_event_sensitivities`), its sensitivities are total
        derivatives along that moving time, unlike the rows of the full solution,
        which are partial derivatives at fixed time. For an input whose event-time
        sensitivity is undefined, they are partial derivatives too.
        """
        if self._last_state is None:
            self._last_state = self._build_last_state()
        return self._last_state

    def _build_last_state(self):
        sensitivities = self._y_event_sensitivities
        if sensitivities is None:
            sensitivities = self._endpoint_sensitivities(-1)

        if self.all_yps is None:
            all_yps = None
        else:
            all_yps = self.all_yps[-1][:, -1:]

        if not self.variables_returned:
            all_ys = self.all_ys[-1][:, -1:]
        else:
            # Get last state from y_event as all_ys is empty
            all_ys = self.y_event.reshape(len(self.y_event), 1)

        new_sol = Solution(
            self.all_ts[-1][-1:],
            all_ys,
            self.all_models[-1:],
            self.all_inputs[-1:],
            self.t_event,
            self.y_event,
            self.termination,
            all_sensitivities=sensitivities,
            all_yps=all_yps,
            options=self.user_options,
        )
        # stacked/casadi stay lazy; built from all_inputs[-1:] on first access
        new_sol._sub_solutions = self.sub_solutions[-1:]
        new_sol._copy_time_sensitivities(self)
        new_sol._point_time_sensitivities = self._t_end_sensitivities
        last_segment = self._segment_time_sensitivities()[-1]
        if last_segment is not None:
            new_sol._all_time_sensitivities = [
                {name: bounds[[1, 1, 2]] for name, bounds in last_segment.items()}
            ]
        new_sol.solve_time = 0
        new_sol.integration_time = 0
        new_sol.solver_statistics = _NO_SOLVER_STATISTICS
        new_sol.set_up_time = 0

        return new_sol

    @property
    def cycles(self):
        return self._cycles

    @cycles.setter
    def cycles(self, cycles):
        self._cycles = cycles

    @property
    def summary_variables(self):
        return self._summary_variables

    @property
    def initial_start_time(self):
        return self._initial_start_time

    @initial_start_time.setter
    def initial_start_time(self, value):
        """Updates the initial start time of the experiment"""
        self._initial_start_time = value

    def update_summary_variables(self, all_summary_variables):
        self.all_summary_variables = all_summary_variables
        self._summary_variables = pybamm.SummaryVariables(
            self, cycle_summary_variables=all_summary_variables
        )

    def update(self, variables: str | list[str]):
        """Add ProcessedVariables to the dictionary of variables in the solution.

        Every listed variable is rebuilt; a list is built as one set, and stored
        only once every variable in it has built.
        """
        if isinstance(variables, str):
            self._update_variable(variables)
            return
        names = list(dict.fromkeys(variables))
        self._variables.update(build_variables(self, names))

    def _build_missing(self, names: list[str]) -> None:
        """Build, as one set, the variables in ``names`` not yet built.

        Built variables are kept: one computed during the solve has no states.
        """
        missing = [name for name in dict.fromkeys(names) if name not in self._variables]
        if missing:
            self._variables.update(build_variables(self, missing))

    def _update_variable(self, name: str):
        self._variables[name] = build_variable(self, name)

    def observe(self, symbol: pybamm.Symbol) -> pybamm.ProcessedVariable:
        """
        Observe a `pybamm.Symbol` object from the solution.

        Parameters
        ----------
        symbol : pybamm.Symbol
            The symbol to observe.

        Returns
        -------
        :class:`pybamm.ProcessedVariable`
            The observed variable.
        """
        self._check_observable()
        symbol = pybamm.convert_to_symbol(symbol)
        name = str(symbol.id)

        value = self._variables.get(name, None)
        if value is not None:
            return value

        for model in self.all_models:
            model.process_and_register_variable(name=name, symbol=symbol)
        return self[name]

    def _convert_to_casadi(self, var_pybamm, inputs, ys_shape):
        time_integral = pybamm.ProcessedVariableTimeIntegral.from_pybamm_var(
            var_pybamm, ys_shape[0]
        )
        if time_integral is not None:
            var_pybamm = time_integral.sum_node.child
        var_casadi = self.process_casadi_var(
            var_pybamm,
            inputs,
            ys_shape,
        )
        return var_casadi, var_pybamm, time_integral

    _CASADI_FUNCTION_OPTIONS = [
        "cse",
        "inputs_check",
        "is_diff_in",
        "is_diff_out",
        "regularity_check",
        "error_on_fail",
    ]

    def process_casadi_var(self, var_pybamm, inputs, ys_shape):
        t_MX = casadi.MX.sym("t")
        y_MX = casadi.MX.sym("y", ys_shape[0])
        total_input_size = sum(v.size for v in inputs.values())
        inputs_MX = casadi.MX.sym("p", total_input_size)
        inputs_MX_dict = {}
        offset = 0
        for key, value in inputs.items():
            n = value.size
            inputs_MX_dict[key] = inputs_MX[offset : offset + n]
            offset += n
        var_sym = var_pybamm.to_casadi(t_MX, y_MX, inputs=inputs_MX_dict)

        opts = {opt: self.options[opt] for opt in self._CASADI_FUNCTION_OPTIONS}

        # Casadi has a bug where it does not correctly handle arrays with
        # zeros padded at the beginning or end. To avoid this, we add and
        # subtract the same number to the variable to reinforce the
        # variable bounds. This does not affect the answer
        epsilon = 1.0
        var_sym = (var_sym - epsilon) + epsilon

        var_casadi = casadi.Function(
            "variable",
            [t_MX, y_MX, inputs_MX],
            [var_sym],
            opts,
        )

        # Skip the SX expansion on the aot path: it only exists to give the
        # vm interpreter a faster bytecode form, and compiled code doesn't
        # need it.
        if self._options["compile"]:
            return aot_compile(var_casadi)

        # Some variables, like interpolants, cannot be expanded
        try:
            var_casadi_out = var_casadi.expand()
        except RuntimeError as error:
            if "'eval_sx' not defined for" not in str(error):
                raise  # pragma: no cover
            var_casadi_out = var_casadi

        return var_casadi_out

    def __getitem__(self, key):
        """Read a variable from the solution. Variables are created 'just in time', i.e.
        only when they are called.

        Parameters
        ----------
        key : str
            The name of the variable

        Returns
        -------
        :class:`pybamm.ProcessedVariable` or :class:`pybamm.ProcessedVariableComputed`
            A variable that can be evaluated at any time or spatial point. The
            underlying data for this variable is available in its attribute ".data"
        """
        value = self._variables.get(key)
        if value is not None:
            return value

        # otherwise create it, save it and then return it
        self.update(key)
        return self._variables[key]

    def plot(self, output_variables=None, **kwargs):
        """
        A method to quickly plot the outputs of the solution. Creates a
        :class:`pybamm.QuickPlot` object (with keyword arguments 'kwargs') and
        then calls :meth:`pybamm.QuickPlot.dynamic_plot`.

        Parameters
        ----------
        output_variables: list, optional
            A list of the variables to plot.
        **kwargs
            Additional keyword arguments passed to
            :meth:`pybamm.QuickPlot.dynamic_plot`.
            For a list of all possible keyword arguments see :class:`pybamm.QuickPlot`.
        """
        return pybamm.dynamic_plot(self, output_variables=output_variables, **kwargs)

    def get_data_dict(self, variables=None, short_names=None, cycles_and_steps=True):
        """
        Construct a (standard python) dictionary of the solution data containing the
        variables in `variables`. If `variables` is None then all variables are
        returned. Any variable names in short_names are replaced with the corresponding
        short name.

        If the solution has cycles, then the cycle numbers and step numbers are also
        returned in the dictionary.

        Parameters
        ----------
        variables : list, optional
            List of variables to return. If None, returns all variables in solution.data
        short_names : dict, optional
            Dictionary of shortened names to use when saving.
        cycles_and_steps : bool, optional
            Whether to include the cycle numbers and step numbers in the dictionary

        Returns
        -------
        dict
            A dictionary of the solution data
        """
        if variables is None:
            # variables not explicitly provided -> save all variables that have been
            # computed
            data_long_names = self.data
        else:
            if isinstance(variables, str):
                variables = [variables]
            self._build_missing(variables)
            # otherwise, save only the variables specified
            data_long_names = {}
            for name in variables:
                data_long_names[name] = self[name].data
        if len(data_long_names) == 0:
            raise ValueError(
                """
                Solution does not have any data. Please provide a list of variables
                to save.
                """
            )

        # Use any short names if provided
        data_short_names = {}
        short_names = short_names or {}
        for name, var in data_long_names.items():
            name = short_names.get(name, name)  # return name if no short name
            data_short_names[name] = var

        # Save cycle number and step number if the solution has them
        if cycles_and_steps and len(self.cycles) > 0:
            cycle_numbers, step_numbers, previous_last_t = [], [], None
            for i, cycle in enumerate(self.cycles):
                for j, step in enumerate(cycle.steps):
                    # a step's first point is dropped when it repeats the previous
                    # step's last point, so don't number it twice
                    repeated = (
                        previous_last_t is not None and step.t[0] == previous_last_t
                    )
                    previous_last_t = step.t[-1]
                    length = len(step.t) - repeated
                    cycle_numbers.append(np.full(length, i, dtype=float))
                    step_numbers.append(np.full(length, j, dtype=float))
            data_short_names["Cycle"] = np.concatenate(cycle_numbers)
            data_short_names["Step"] = np.concatenate(step_numbers)

        return data_short_names

    # `variables` stays second for existing positional callers
    def save_data(  # pyrefly: ignore[bad-override]
        self, filename=None, variables=None, to_format="pickle", short_names=None
    ):
        """
        Save solution data only (raw arrays)

        Parameters
        ----------
        filename : str, optional
            The name of the file to save data to. If None, then a str is returned
        variables : list, optional
            List of variables to save. If None, saves all of the variables that have
            been created so far
        to_format : str, optional
            The format to save to. Options are:

            - 'pickle' (default): creates a pickle file with the data dictionary
            - 'matlab': creates a .mat file, for loading in matlab
            - 'csv': creates a csv file (0D variables only)
            - 'json': creates a json file
        short_names : dict, optional
            Dictionary of shortened names to use when saving. This may be necessary when
            saving to MATLAB, since no spaces or special characters are allowed in
            MATLAB variable names. Note that not all the variables need to be given
            a short name.

        Returns
        -------
        data : str, optional
            str if 'csv' or 'json' is chosen and filename is None, otherwise None
        """
        data = self.get_data_dict(variables=variables, short_names=short_names)

        if to_format == "pickle":
            if filename is None:
                raise ValueError("pickle format must be written to a file")
            with open(filename, "wb") as f:
                pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)
        elif to_format == "matlab":
            if filename is None:
                raise ValueError("matlab format must be written to a file")
            # Check all the variable names only contain a-z, A-Z or _ or numbers
            for name in data:
                # Check the string only contains the following ASCII:
                # a-z (97-122)
                # A-Z (65-90)
                # _ (95)
                # 0-9 (48-57) but not in the first position
                for i, s in enumerate(name):
                    if not (
                        97 <= ord(s) <= 122
                        or 65 <= ord(s) <= 90
                        or ord(s) == 95
                        or (i > 0 and 48 <= ord(s) <= 57)
                    ):
                        raise ValueError(
                            f"Invalid character '{s}' found in '{name}'. "
                            + "MATLAB variable names must only contain a-z, A-Z, _, "
                            "or 0-9 (except the first position). "
                            "Use the 'short_names' argument to pass an alternative "
                            "variable name, e.g. \n\n"
                            "\tsolution.save_data(filename, "
                            "['Electrolyte concentration'], to_format='matlab, "
                            "short_names={'Electrolyte concentration': 'c_e'})"
                        )
            from scipy.io import savemat

            savemat(filename, data)
        elif to_format == "csv":
            for name, var in data.items():
                if var.ndim >= 2:
                    raise ValueError(
                        f"only 0D variables can be saved to csv, but '{name}' is {var.ndim - 1}D"
                    )
            return _write_csv(data, filename)
        elif to_format == "json":
            if filename is None:
                return json.dumps(data, cls=NumpyEncoder)
            else:
                with open(filename, "w") as outfile:
                    json.dump(data, outfile, cls=NumpyEncoder)
        else:
            raise ValueError(f"format '{to_format}' not recognised")

    def save_vtu(
        self,
        filename: str | os.PathLike[str],
        variables: str | list[str],
        t: npt.ArrayLike | None = None,
    ) -> str:
        """
        Save variables on an unstructured mesh as a VTK time series for ParaView.

        Writes ``<stem>/<stem>_NNNN.vtu`` per output time and a ``<stem>.pvd``
        collection indexing them; requires ``vtk``. Variables are cell data on
        the union of their meshes (NaN where undefined), vector fields have 3
        components and 0D variables are field data beside ``"TimeValue"``.
        Re-exporting fewer times leaves older ``.vtu`` files in place.

        Parameters
        ----------
        filename : str or os.PathLike
            Path of the ``.pvd`` file; ``.pvd`` is appended if missing.
        variables : str or list of str
            Names of the variables to export. At least one must live on an
            unstructured mesh.
        t : array-like, optional
            Strictly increasing output times [s], within the solution's time
            range. Defaults to the solution's (unique) times.

        Returns
        -------
        str
            Path of the written ``.pvd`` file.
        """
        from pybamm.solvers.vtu_export import save_vtu

        return save_vtu(self, filename, variables, t=t)

    @property
    def sub_solutions(self):
        """List of sub solutions that have been
        concatenated to form the full solution"""

        return self._sub_solutions or [self]

    @staticmethod
    def _segment_series(s, repeated, hermite, t_evals):
        """Series lists for one segment, dropping the leading sample when
        ``repeated`` (its first time point duplicates the running boundary).
        Shared by ``__add__`` and ``from_sub_solutions``."""
        first = slice(1, None) if repeated else slice(None)
        ts = [s.all_ts[0][first], *s.all_ts[1:]]
        ys = [s.all_ys[0][:, first], *s.all_ys[1:]]
        yps = [s.all_yps[0][:, first], *s.all_yps[1:]] if hermite else None
        tev = [s._all_t_evals[0][first], *s._all_t_evals[1:]] if t_evals else None
        return ts, ys, yps, tev

    @staticmethod
    def _merge_sensitivities(acc, s, repeated):
        """Fold one segment's sensitivities into the running dict ``acc``,
        dropping the leading time point's rows when ``repeated``."""
        for key, (first, *rest) in s._all_sensitivities.items():
            # Rows are time-major, one block per time point, as in _segment_series
            rows_repeated = len(first) // len(s.all_ts[0]) if repeated else 0
            acc.setdefault(key, []).extend([first[rows_repeated:], *rest])

    @staticmethod
    def _join_gaps(gaps, end, later):
        """
        The gaps ``gaps`` of a solution ending at ``end``, then any between it and
        ``later``, then ``later``'s; None if either's are unknown.
        """
        if gaps is None or later._gaps is None:
            return None
        start = later.all_ts[0][0]
        # They touch if later repeats the end or starts at the float after it
        if start <= np.nextafter(end, np.inf):
            return gaps + later._gaps
        return (*gaps, (float(end), float(start)), *later._gaps)

    def __add__(self, other):
        """Join ``other`` onto the end of this solution, e.g. when stepping.

        If ``other`` starts after this solution ends, and not at the float after it,
        a variable read in the gap between them gives its fill value, NaN by
        default. An ``ExplicitTimeIntegral`` skips the gap, and a
        ``DiscreteTimeSum`` with a sample in the gap raises when read.

        Parameters
        ----------
        other : :class:`pybamm.Solution` or None
            The solution to append.

        Returns
        -------
        :class:`pybamm.Solution`
            The joined solution.
        """
        if other is None or isinstance(other, EmptySolution):
            return self.copy()
        if not isinstance(other, Solution):
            raise pybamm.SolverError(
                "Only a Solution or None can be added to a Solution"
            )
        # Special case: new solution only has one timestep and it is already in the
        # existing solution. In this case, return a copy of the existing solution
        if (
            len(other.all_ts) == 1
            and len(other.all_ts[0]) == 1
            and other.all_ts[0][0] == self.all_ts[-1][-1]
        ):
            new_sol = self.copy()
            # Update termination using the latter solution
            new_sol._termination = other.termination
            new_sol._t_event = other._t_event
            new_sol._y_event = other._y_event
            new_sol.solver_statistics = _sum_solver_statistics([self, other])
            return new_sol

        # Append other onto self (the already-merged left side); only other's
        # contribution is sliced, keeping accumulation O(N).
        hermite_interpolation = (
            other.hermite_interpolation and self.hermite_interpolation
        )
        t_evals_present = (
            self._all_t_evals is not None and other._all_t_evals is not None
        )
        repeated = other.all_ts[0][0] == self.all_ts[-1][-1]
        ts, ys, yps, tev = self._segment_series(
            other, repeated, hermite_interpolation, t_evals_present
        )
        all_ts = self.all_ts + ts
        all_ys = self.all_ys + ys
        all_yps = self.all_yps + yps if hermite_interpolation else None
        all_t_evals = self._all_t_evals + tev if t_evals_present else None

        # Validate only the newly-joined region (self's last segment + other's
        # contribution), not the whole accumulation. self's earlier segments
        # were already validated when self was built, so this stays O(size of
        # other) per add, i.e. O(N) total instead of O(N^2).
        n = len(self.all_ts)
        self._ensure_sorted_t([self.all_ts[-1], *all_ts[n:]], "all_ts")
        if all_t_evals is not None:
            self._ensure_t_evals(
                all_ts=[self.all_ts[-1], *all_ts[n:]],
                all_t_evals=[self._all_t_evals[-1], *all_t_evals[n:]],
            )

        # Fresh lists, so the merge never aliases either operand's; a join of
        # segments solved for different parameters has none
        all_sensitivities = {}
        mismatch = self._join_sensitivity_mismatch([self, other])
        if mismatch is None:
            self._merge_sensitivities(all_sensitivities, self, False)
            self._merge_sensitivities(all_sensitivities, other, repeated)

        options = self.user_options | other.user_options

        new_sol = Solution(
            all_ts,
            all_ys,
            self.all_models + other.all_models,
            self.all_inputs + other.all_inputs,
            other.t_event,
            other.y_event,
            other.termination,
            all_sensitivities=all_sensitivities,
            all_yps=all_yps,
            all_t_evals=all_t_evals,
            variables_returned=other.variables_returned,
            options=options,
            t_additive=self._join_t_additive([self, other]),
            _validate_time_structure=False,
        )

        new_sol.closest_event_idx = other.closest_event_idx
        new_sol._y0 = self._y0
        new_sol._set_join_endpoints(self, other, mismatch)
        new_sol._copy_time_sensitivities(other)
        new_sol._all_time_sensitivities = self._join_time_sensitivities([self, other])
        new_sol._all_inputs_stacked = self.all_inputs_stacked + other.all_inputs_stacked
        new_sol._all_inputs_casadi = self.all_inputs_casadi + other.all_inputs_casadi

        # Add timers (if available)
        for attr in ["solve_time", "integration_time", "set_up_time"]:
            if (
                getattr(self, attr, None) is not None
                and getattr(other, attr, None) is not None
            ):
                setattr(new_sol, attr, getattr(self, attr) + getattr(other, attr))
        new_sol.solver_statistics = _sum_solver_statistics([self, other])

        # Set sub_solutions
        new_sol._sub_solutions = self.sub_solutions + other.sub_solutions
        new_sol._gaps = self._join_gaps(self._gaps, self.all_ts[-1][-1], other)

        # update variables which were derived at the solver stage
        if any([self.variables_returned, other.variables_returned]):
            vars = {*self._variables.keys(), *other._variables.keys()}
            new_sol._variables = {v: self[v].update(other[v], new_sol) for v in vars}
            new_sol.variables_returned = True

        return new_sol

    def __radd__(self, other):
        return self.__add__(other)

    @classmethod
    def from_sub_solutions(cls, sub_solutions):
        """Fold a list of solutions into one in a single pass.

        Equivalent to ``functools.reduce(operator.add, sub_solutions)`` but O(N)
        instead of O(N^2): segment lists are concatenated once rather than
        rebuilding a Solution per step. Inputs must already be valid.
        """
        sols = [
            s
            for s in sub_solutions
            if s is not None and not isinstance(s, EmptySolution)
        ]
        if not sols:
            # all empty: match reduce(operator.add, ...) by copying the last empty
            last_empty = next(
                (s for s in reversed(sub_solutions) if isinstance(s, EmptySolution)),
                None,
            )
            return last_empty.copy() if last_empty else EmptySolution()
        if len(sols) == 1:
            return sols[0].copy()

        # Skip a single-sample duplicate of the running boundary, as __add__ does
        kept = []
        prev_last_t = None
        for s in sols:
            repeated = prev_last_t is not None and s.all_ts[0][0] == prev_last_t
            prev_last_t = s.all_ts[-1][-1]
            if repeated and len(s.all_ts) == 1 and len(s.all_ts[0]) == 1:
                continue
            kept.append((s, repeated))
        segments = [s for s, _ in kept]

        hermite = all(s.hermite_interpolation for s in segments)
        t_evals_present = all(s._all_t_evals is not None for s in segments)

        all_ts, all_ys, all_yps, all_t_evals = [], [], [], []
        all_models, all_inputs, sub_sols = [], [], []

        for s, repeated in kept:
            ts, ys, yps, tev = cls._segment_series(
                s, repeated, hermite, t_evals_present
            )
            all_ts += ts
            all_ys += ys
            if hermite:
                all_yps += yps
            if t_evals_present:
                all_t_evals += tev
            all_models.extend(s.all_models)
            all_inputs.extend(s.all_inputs)
            sub_sols.extend(s.sub_solutions)

        # sensitivities: fresh dict, no aliasing of any input solution's dict
        all_sensitivities = {}
        mismatch = cls._join_sensitivity_mismatch(segments)
        if mismatch is None:
            for s, repeated in kept:
                cls._merge_sensitivities(all_sensitivities, s, repeated)

        options = {}
        for s in segments:
            options |= s.user_options

        # termination/events come from the last operand even when it is a
        # skipped duplicate: __add__ copies them through the short-circuit.
        last = sols[-1]
        new_sol = cls(
            all_ts,
            all_ys,
            all_models,
            all_inputs,
            last.t_event,
            last.y_event,
            last.termination,
            all_sensitivities=all_sensitivities,
            all_yps=all_yps if hermite else None,
            all_t_evals=all_t_evals if t_evals_present else None,
            variables_returned=any(s.variables_returned for s in segments),
            options=options,
            t_additive=cls._join_t_additive(sols),
            # validates the joined series once (O(N), not O(N^2))
            _validate_time_structure=True,
        )

        # last kept segment, not sols[-1]: __add__'s short-circuit keeps these from
        # self, and a trailing last_state duplicate has no event sensitivities.
        new_sol.closest_event_idx = segments[-1].closest_event_idx
        new_sol._copy_time_sensitivities(segments[-1])
        new_sol._all_time_sensitivities = cls._join_time_sensitivities(segments)
        new_sol._y0 = segments[0]._y0
        new_sol._set_join_endpoints(segments[0], segments[-1], mismatch)
        # leave stacked/casadi unset; built lazily from all_inputs (casadi is costly)
        new_sol._sub_solutions = sub_sols
        gaps = segments[0]._gaps
        for before, later in pairwise(segments):
            gaps = cls._join_gaps(gaps, before.all_ts[-1][-1], later)
        new_sol._gaps = gaps

        for attr in ["solve_time", "integration_time", "set_up_time"]:
            vals = [getattr(s, attr, None) for s in segments]
            if all(v is not None for v in vals):
                setattr(new_sol, attr, sum(vals))
        # sols, not segments: __add__ counts a skipped duplicate's solver work
        new_sol.solver_statistics = _sum_solver_statistics(sols)

        # output_variables path: reproduce __add__'s pairwise left-fold.
        if any(s.variables_returned for s in segments):
            keys = set().union(*[s._variables.keys() for s in segments])
            merged = {}
            for v in keys:
                acc = segments[0][v]
                for s in segments[1:]:
                    acc = acc.update(s[v], new_sol)
                merged[v] = acc
            new_sol._variables = merged
            new_sol.variables_returned = True

        return new_sol

    def copy(self):
        new_sol = self.__class__(
            self.all_ts,
            self.all_ys,
            self.all_models,
            self.all_inputs,
            self.t_event,
            self.y_event,
            self.termination,
            all_sensitivities=self._all_sensitivities,
            all_yps=self.all_yps,
            all_t_evals=self._all_t_evals,
            variables_returned=self.variables_returned,
            options=self.user_options,
            t_additive=self._t_additive,
            _validate_time_structure=False,
        )
        new_sol._all_inputs_stacked = self.all_inputs_stacked
        new_sol._all_inputs_casadi = self.all_inputs_casadi
        new_sol._sub_solutions = self.sub_solutions
        new_sol._sensitivity_mismatch = self._sensitivity_mismatch
        new_sol._gaps = self._gaps
        new_sol.closest_event_idx = self.closest_event_idx
        new_sol._y0 = self._y0
        new_sol._y0_sensitivities = self._y0_sensitivities
        new_sol._y_event_sensitivities = self._y_event_sensitivities
        new_sol._copy_time_sensitivities(self)
        new_sol._all_time_sensitivities = self._all_time_sensitivities
        new_sol._point_time_sensitivities = self._point_time_sensitivities

        new_sol.solve_time = self.solve_time
        new_sol.integration_time = self.integration_time
        new_sol.solver_statistics = self.solver_statistics
        new_sol.set_up_time = self.set_up_time

        # copy over variables which were derived at the solver stage
        if self._variables and all(
            isinstance(v, pybamm.ProcessedVariableComputed)
            for v in self._variables.values()
        ):
            new_sol._variables = self._variables.copy()

        return new_sol

    def plot_voltage_components(
        self,
        ax=None,
        show_legend=True,
        split_by_electrode=False,
        show_plot=True,
        **kwargs_fill,
    ):
        """
        Generate a plot showing the component overpotentials that make up the voltage

        Parameters
        ----------
        ax : matplotlib Axis, optional
            The axis on which to put the plot. If None, a new figure and axis is created.
        show_legend : bool, optional
            Whether to display the legend. Default is True.
        split_by_electrode : bool, optional
            Whether to show the overpotentials for the negative and positive electrodes
            separately. Default is False.
        show_plot : bool, optional
            Whether to show the plots. Default is True. Set to False if you want to
            only display the plot after plt.show() has been called.
        kwargs_fill
            Keyword arguments, passed to ax.fill_between.

        """
        return pybamm.plot_voltage_components(
            self,
            ax=ax,
            show_legend=show_legend,
            split_by_electrode=split_by_electrode,
            show_plot=show_plot,
            **kwargs_fill,
        )


class EmptySolution:
    def __init__(self, termination=None, t=None):
        self.termination = termination
        if t is None:
            t = np.array([0])
        elif isinstance(t, numbers.Number):
            t = np.array([t])
        self.t = t

    def __add__(self, other):
        if isinstance(other, EmptySolution | Solution):
            return other.copy()

    def __radd__(self, other):
        if other is None:
            return self.copy()

    def copy(self):
        return EmptySolution(termination=self.termination, t=self.t)


def make_cycle_solution(
    step_solutions, esoh_solver=None, save_this_cycle=True, inputs=None
):
    """
    Function to create a Solution for an entire cycle, and associated summary variables

    Parameters
    ----------
    step_solutions : list of :class:`Solution`
        Step solutions that form the entire cycle
    esoh_solver : :class:`pybamm.lithium_ion.ElectrodeSOHSolver`
        Solver to calculate electrode SOH (eSOH) variables. If `None` (default)
        then only summary variables that do not require the eSOH calculation
        are calculated. See :footcite:t:`Mohtat2019` for more details on eSOH variables.
    save_this_cycle : bool, optional
        Whether to save the entire cycle variables or just the summary variables.
        Default True
    inputs : dict
        User inputs for the summary variables.

    Returns
    -------
    cycle_solution : :class:`pybamm.Solution` or None
        The Solution object for this cycle, or None (if save_this_cycle is False)
    cycle_summary_variables : dict
        Dictionary of summary variables for this cycle
    cycle_first_state : Solution
        First state of the cycle.

    """
    cycle_solution = Solution.from_sub_solutions(step_solutions)

    cycle_solution.steps = step_solutions

    cycle_summary_variables = pybamm.SummaryVariables(
        cycle_solution, esoh_solver=esoh_solver, user_inputs=inputs
    )

    cycle_first_state = cycle_solution.first_state

    if save_this_cycle:
        cycle_solution.cycle_summary_variables = cycle_summary_variables
    else:
        cycle_solution = None

    return cycle_solution, cycle_summary_variables, cycle_first_state
