# mypy: ignore-errors
import logging
import numbers
import warnings
from enum import IntEnum

import casadi
import numpy as np
from pybammsolvers import idaklu
from scipy.sparse import csc_matrix

import pybamm
from pybamm.codegen.compilation import aot_compile
from pybamm.expression_tree.array import to_casadi_dm
from pybamm.solvers.base_solver import flatten_inputs, process, stack_inputs
from pybamm.solvers.observation import OutputAssembly
from pybamm.solvers.rust_lowering import RustModelLowering

_UNSET = object()

# The SolverStatistics fields IDAS reports; the others keep their defaults
_IDAS_STATISTICS = (
    "number_of_steps",
    "number_of_linear_solver_setups",
    "number_of_nonlinear_solver_iterations",
    "number_of_nonlinear_solver_fails",
    "number_of_error_test_failures",
)


def _state_sensitivities(yS: np.ndarray, sensitivity_names: list[str]) -> dict:
    """Sensitivities of one state vector, keyed as in ``Solution``.

    Parameters
    ----------
    yS : numpy.ndarray
        Sensitivities of the states, one row per name in ``sensitivity_names``.
    sensitivity_names : list of str
        Differentiated parameter names, in the solver's column order.

    Returns
    -------
    dict
        An ``(n_states, 1)`` column per name, and all of them under ``"all"``.
    """
    all_sensitivities = yS.T
    sensitivities = {
        name: all_sensitivities[:, i : i + 1]
        for i, name in enumerate(sensitivity_names)
    }
    sensitivities["all"] = all_sensitivities
    return sensitivities


def _sensitivity_scales(inputs_dict: dict, sensitivity_names: list[str]) -> np.ndarray:
    """IDAS ``pbar``: the magnitude of each differentiated parameter.

    IDAS weights the scaled sensitivity ``pbar_i * dy/dp_i`` like a state, so
    ``pbar_i = |p_i|`` weights each column independently of the units of
    ``p_i``. The weights set the sensitivities' Newton convergence test, and
    enter the local error test only with the ``"sensitivity_error_control"``
    option.

    Parameters
    ----------
    inputs_dict : dict
        Input values for one input set.
    sensitivity_names : list of str
        Differentiated parameter names, in the solver's column order.

    Returns
    -------
    numpy.ndarray
        ``|p|`` for each name in ``sensitivity_names``, or 0 for a value with no
        entries.
    """
    return np.array(
        [np.max(np.abs(inputs_dict[name]), initial=0.0) for name in sensitivity_names],
        dtype=np.float64,
    )


# Mirrors SUNDIALS ``IDA_ROOT_RETURN`` in ``sundials/include/ida/ida.h``.
# Returned by ``IDASolve`` (and surfaced via ``Solution.flag``) when the
# integrator has located one or more root function zeros.
_IDA_ROOT_RETURN = 2


def casadi_to_idaklu_function(fn: casadi.Function):
    """
    Hand a casadi.Function to pybammsolvers.

    When pybammsolvers links the Python casadi package's library, the C++ side
    shares the function directly; otherwise it is serialised and rebuilt.
    """
    if idaklu.shares_python_casadi:
        # SWIG's address attribute is not in casadi's stubs
        # pyrefly: ignore[missing-attribute]
        return idaklu.shared_function(int(fn.this))
    return idaklu.generate_function(fn.serialize())


_ITERATIVE_LINEAR_SOLVERS = (
    "SUNLinSol_SPBCGS",
    "SUNLinSol_SPFGMR",
    "SUNLinSol_SPGMR",
    "SUNLinSol_SPTFQMR",
)

# Function entries staged in ``_setup`` while building the C++ solver
# group; popped after construction (C++ owns them via shared_ptr).
_SETUP_FCN_KEYS = (
    "rhs_algebraic",
    "jac_times_cjmass",
    "jac_rhs_algebraic_action",
    "mass_action",
    "sensfn",
    "rootfn",
    "alg_res",
    "alg_jac",
    "upsampling_fcn",
)
_SETUP_FCN_LIST_KEYS = (
    "var_idaklu_fcns",
    "dvar_dy_idaklu_fcns",
    "dvar_dp_idaklu_fcns",
)

# Attributes holding casadi.Function graphs (or the C++ solver) that are
# rebuilt from the model on the next solve(). Dropped in __getstate__ so a
# pickled solver doesn't carry these heavy, non-portable objects.
_REBUILDABLE_STATE_KEYS = (
    "_setup",
    "_model_set_up",
    "computed_var_fcns",
    "computed_dvar_dy_fcns",
    "computed_dvar_dp_fcns",
    "_time_integral_vars",
    "_jacobian_analysis",
)


def _check_klu_pivot_tolerance(value):
    """Raise a :class:`pybamm.SolverError` unless ``value`` is in (0, 1]."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise pybamm.SolverError("klu_pivot_tolerance must be a real number")
    if not 0 < value <= 1:
        raise pybamm.SolverError(f"klu_pivot_tolerance must be in (0, 1], got {value}")


def _compiled_preconditioner(model):
    if model.preconditioner is None:
        raise pybamm.SolverError(
            "The model has no compiled preconditioner. Discretise it with "
            "pybamm.Discretisation, or set preconditioner='none'."
        )
    return model.preconditioner


class IDAKLUSolver(pybamm.BaseSolver):
    """
    Solve a discretised model, using sundials with the KLU sparse linear solver.

    Parameters
    ----------
    rtol : float, optional
        The relative tolerance for the solver (default is 1e-4).
    atol : float or array-like, optional
        The absolute tolerance for the solver, either one value for every state
        or a list, tuple or array with one value per state (default is 1e-6).
    root_method : str or pybamm algebraic solver class, optional
        The method to use to find initial conditions (for DAE solvers).
        By default, the consistent initial conditions are found by the solver's
        internal Newton solver (recommended), or by "nonlinear_solver", the same
        Newton solver called from Python, if the ``calc_ic`` option is off. Any
        other string is passed as the ``method`` of :func:`scipy.optimize.root`
        (e.g. "lm", "hybr", ...) through :class:`pybamm.AlgebraicSolver`. An
        algebraic solver instance can also be passed directly. "casadi" is
        deprecated.
    root_tol : float, optional
        The tolerance for the initial-condition solver (default is 1e-6).
    extrap_tol : float, optional
        The tolerance for extrapolation, i.e. evaluating an interpolant outside the
        range of its data. Extrapolation is reported when an input is more than
        ``-extrap_tol`` beyond the range, so 0 reports any extrapolation and a
        positive value also reports inputs within ``extrap_tol`` of the edge of the
        range. Default is None, which uses -1e-10.
    on_extrapolation : str, optional
        What to do if the solver is extrapolating. Options are "warn", "error", or "ignore".
        Default is "warn".
    on_failure : str, optional
        What to do if a solver error flag occurs. Options are "warn", "error", or "ignore".
        Default is "error".
    output_variables : list[str], optional
        List of variables to calculate and return. If none are specified then
        the complete state vector is returned (can be very large) (default is [])
    store_first_last : bool, optional
        If True, only the first and last sample of each integration window are
        stored (one experiment step in :meth:`pybamm.Simulation.solve`, or the
        full ``[t_eval[0], t_eval[-1]]`` window in :meth:`solve`). Intended for
        memory-light long experiments whose post-processing only reads per-step
        first/last values. Note: with this flag on, IDAKLU's Hermite
        interpolation is disabled (see :attr:`options["hermite_interpolation"]`)
        and any query at a non-endpoint time within a step falls back to linear
        interpolation across the whole step, so this flag is **not**
        appropriate when post-processing queries an intra-step time.
        Default is False.
    options: dict, optional
        Addititional options to pass to the solver, by default:

        .. code-block:: python

            options = {
                # Print statistics of the solver after every solve
                "print_stats": False,
                # If ``True``, ahead-of-time compile each casadi ``Function``
                # to a shared library via the system C compiler (see
                # :mod:`pybamm.codegen.compilation`). If ``False`` (default)
                # the casadi in-process virtual machine is used.
                "compile": False,
                # Number of threads available for OpenMP (must be greater than or equal to `num_solvers`)
                "num_threads": 1,
                # Number of solvers to use in parallel (for solving multiple sets of input parameters in parallel)
                "num_solvers": num_threads,
                ## Linear solver interface
                # name of sundials linear solver to use options are: "SUNLinSol_KLU",
                # "SUNLinSol_Dense", "SUNLinSol_Band", "SUNLinSol_SPBCGS",
                # "SUNLinSol_SPFGMR", "SUNLinSol_SPGMR", "SUNLinSol_SPTFQMR", or
                # "block" (solves with the model's preconditioner alone, so it
                # must be exact: direct block solves and no dropped couplings)
                "linear_solver": "SUNLinSol_KLU",
                # Jacobian form, can be "none", "dense",
                # "banded", "sparse", "matrix-free"
                "jacobian": "sparse",
                # Preconditioner for iterative solvers, can be "none", "BBDP" or
                # "block" (the model's block preconditioner, see
                # pybamm.preconditioners)
                "preconditioner": "block",
                # For iterative linear solver preconditioner, bandwidth of
                # approximate jacobian
                "precon_half_bandwidth": 5,
                # For iterative linear solver preconditioner, bandwidth of
                # approximate jacobian that is kept
                "precon_half_bandwidth_keep": 5,
                # For iterative linear solvers, max number of iterations
                "linsol_max_iterations": 5,
                # For the KLU linear solver, threshold partial pivoting tolerance
                # in (0, 1]: a pivot is accepted if it is at least this fraction
                # of the largest entry in its column (1.0 is full partial pivoting)
                "klu_pivot_tolerance": 0.1,
                # Ratio between linear and nonlinear tolerances
                "epsilon_linear_tolerance": 0.05,
                # Increment factor used in DQ Jacobian-vector product approximation
                "increment_factor": 1.0,
                # Enable or disable linear solution scaling
                "linear_solution_scaling": True,
                # Silence Sundials errors during solve
                "silence_sundials_errors": False,
                ## Main solver
                # Maximum order of the linear multistep method
                "max_order_bdf": 5,
                # Maximum number of steps to be taken by the solver in its attempt to
                # reach the next output time.
                # This value differs from the IDA default of 500
                "max_num_steps": 100000,
                # Initial step size. The solver default is used if this is left at 0.0
                "dt_init": 0.0,
                # Minimum absolute step size. The solver default is used if this is
                # left at 0.0
                "dt_min": 0.0,
                # Maximum absolute step size. The solver default is used if this is
                # left at 0.0
                "dt_max": 0.0,
                # Maximum number of error test failures in attempting one step
                "max_error_test_failures": 10,
                # Maximum number of nonlinear solver iterations at one step
                # This value differs from the IDA default of 4
                "max_nonlinear_iterations": 40,
                # Maximum number of nonlinear solver convergence failures at one step
                # This value differs from the IDA default of 10
                "max_convergence_failures": 100,
                # Safety factor in the nonlinear convergence test
                "nonlinear_convergence_coefficient": 0.33,
                # Suppress algebraic variables from error test
                "suppress_algebraic_error": False,
                # Include the forward sensitivities in the local error test, so
                # they meet the tolerances too, at extra solve time
                "sensitivity_error_control": False,
                # Store Hermite interpolation data for the solution.
                # This option is always disabled if output_variables are given
                # or if t_interp values are specified
                "hermite_interpolation": True,
                # Setting hermite_reduction_factor > 1.0 compresses the solution size
                # by introducing a small amount of error to the Hermite spline
                # interpolant. A value of `2.0` roughly corresponds to a maximum 2x
                # increase in error (practically the error is much smaller), while
                # reducing the number of saved states by around 5-6x. This option is
                # only active if `hermite_interpolation` is True and sensitivities
                # are disabled.
                "hermite_reduction_factor": 1.0,
                # Output upsampling (None = off). Adds times inside each solver step
                # until linear interpolation of one scalar output variable between
                # them is accurate to upsampling_tolerance times the variable's
                # scale (1 if it has none). The variable is the voltage. An
                # algebraic variable, such as the current in a voltage-controlled
                # experiment step, adds no points: the integrator's error test
                # already resolves it. For example, 1e-3 gives a linear-
                # interpolation voltage error of about 1 mV. Set a model's
                # `upsampling_variable` to upsample another variable. The
                # times go to `Solution.t_additive` (and `Solution.t`) when Hermite
                # data is stored and sensitivities are off; otherwise they are
                # saved as full solution points. Ignored with t_interp.
                "upsampling_tolerance": None,
                ## Initial conditions calculation
                # Positive constant in the Newton iteration convergence test within the
                # initial condition calculation
                "nonlinear_convergence_coefficient_ic": 0.0033,
                # Maximum number of steps allowed when `init_all_y_ic = False`
                # This value differs from the IDA default of 5
                "max_num_steps_ic": 50,
                # Maximum number of the approximate Jacobian or preconditioner evaluations
                # allowed when the Newton iteration appears to be slowly converging
                # This value differs from the IDA default of 4
                "max_num_jacobians_ic": 40,
                # Maximum number of Newton iterations allowed in any one attempt to solve
                # the initial conditions calculation problem
                # This value differs from the IDA default of 10
                "max_num_iterations_ic": 100,
                # Maximum number of linesearch backtracks allowed in any Newton iteration,
                # when solving the initial conditions calculation problem
                "max_linesearch_backtracks_ic": 5,
                # Turn off linesearch
                "linesearch_off_ic": False,
                # How to calculate the initial conditions.
                # "True": calculate all y0 given ydot0
                # "False": calculate y_alg0 and ydot_diff0 given y_diff0
                "init_all_y_ic": False,
                # Internally calculate consistent initial conditions
                "calc_ic": True,
                ## Newton IC solver
                # "auto": use dedicated sub-block solver when possible.
                #         This can result in a potentially smaller system of only the
                #         algebraic variables. Requires a direct linear solver and
                #         a standard form DAE.
                # "full": always use IDA's full-system linear solve. This uses the full
                #         system of equations and can handle non-standard form DAEs.
                #         With an iterative linear solver, IDA's own initial
                #         condition solver is used instead, unless the
                #         preconditioner is "block".
                # "auto" uses "full" with the "block" linear solver or
                # preconditioner, and with an iterative linear solver (except with
                # "BBDP"), so the IC solve reuses it
                "newton_mode": "auto",
                ## Early termination
                # Maximum number of consecutive steps allowed without advancing
                # the solution time by at least `t_no_progress` seconds.
                # If set to 0, this feature is disabled.
                "num_steps_no_progress": 0,
                # Minimum required time advancement (in seconds) after
                # `num_steps_no_progress` consecutive steps.
                # If set to 0.0, this feature is disabled.
                "t_no_progress": 0.0,
            }

        Note: Options apply to both 'casadi' and 'rust' formats except where noted.


    """

    uses_rhs_jacobian = False
    supports_state_derivative_events = True

    class StateID(IntEnum):
        ALGEBRAIC = 0
        DIFFERENTIAL = 1

    def __init__(
        self,
        rtol=1e-4,
        atol=1e-6,
        root_method=_UNSET,
        root_tol=1e-6,
        extrap_tol=None,
        on_extrapolation=None,
        output_variables=None,
        on_failure=None,
        options=None,
        store_first_last=False,
    ):
        self.output_variables = [] if output_variables is None else output_variables

        self._options = self._combine_options(options)

        # By default, we use an internal nonlinear solver within pybammsolvers
        # to compute the initial conditions. As a fallback, we use python bindings
        # for the same solver
        if root_method is _UNSET:
            root_method = None if self._internal_initialisation else "nonlinear_solver"

        super().__init__(
            method="ida",
            rtol=rtol,
            atol=atol,
            root_method=root_method,
            root_tol=root_tol,
            extrap_tol=extrap_tol,
            output_variables=output_variables,
            on_extrapolation=on_extrapolation,
            on_failure=on_failure,
            store_first_last=store_first_last,
        )
        self.name = "IDA KLU solver"
        self._supports_interp = True
        self._supports_t_eval_discontinuities = True
        self._jacobian_analysis = None

        pybamm.citations.register("Hindmarsh2000")
        pybamm.citations.register("Hindmarsh2005")

    def _block_options(self, model, options: dict, pattern: csc_matrix) -> dict:
        """The solver options, with the model's block preconditioner analysed on
        the iteration matrix when the linear solver applies it.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            The discretised model.
        options : dict
            The solver options.
        pattern : :class:`scipy.sparse.csc_matrix`
            Pattern of the iteration matrix, in the solver's CSC order.

        Returns
        -------
        dict
        """
        analysed, self._jacobian_analysis = self._jacobian_analysis, None
        if not (self._block_linear_solver or self._block_preconditioned):
            return options
        if analysed is not None and (analysed.pattern != pattern).nnz == 0:
            analysis = analysed.analysis
        else:
            analysis = pybamm.preconditioners.analyse(
                _compiled_preconditioner(model), pattern
            )
        if self._block_linear_solver and not analysis.exact:
            raise pybamm.SolverError(
                "The 'block' linear solver applies the model's preconditioner "
                "directly, so it must be exact: every block solved directly and "
                "no couplings between blocks dropped. Use an iterative linear "
                "solver with preconditioner='block' for an approximate one."
            )
        options = {**options, "_preconditioner": analysis.capsule()}
        if self._block_preconditioned:
            # Krylov products come from the jacobian action, not a matrix
            options["jacobian"] = "matrix-free"
        return options

    def _rust_options(self) -> dict:
        """The solver options for the Rust backend.

        Returns
        -------
        dict
            A copy of the options, with ``num_solvers`` set to ``num_threads``.
        """
        if self._options["compile"]:
            pybamm.logger.warning(
                "options['compile'] has no effect with convert_to_format='rust', "
                "whose model is compiled by the Rust backend."
            )
        # One thread per solver avoids OpenMP N_Vectors (slower, not reproducible)
        num_threads = self._options["num_threads"]
        if self._options.get("num_solvers", num_threads) != num_threads:
            pybamm.logger.warning(
                "The Rust backend runs one solver per thread; num_solvers is "
                f"set to num_threads ({num_threads})."
            )
        return {**self._options, "num_solvers": num_threads}

    def _combine_options(self, user_options: dict | None) -> dict:
        user_options = user_options or {}
        num_solvers = user_options.get("num_threads", 1)

        default_options = {
            "print_stats": False,
            "compile": False,
            "jacobian": "sparse",
            "preconditioner": "block",
            "precon_half_bandwidth": 5,
            "precon_half_bandwidth_keep": 5,
            "num_threads": 1,
            "num_solvers": num_solvers,
            "linear_solver": "SUNLinSol_KLU",
            "linsol_max_iterations": 5,
            "klu_pivot_tolerance": 0.1,
            "epsilon_linear_tolerance": 0.05,
            "increment_factor": 1.0,
            "linear_solution_scaling": True,
            "silence_sundials_errors": False,
            "max_order_bdf": 5,
            "max_num_steps": 100000,
            "dt_init": 0.0,
            "dt_min": 0.0,
            "dt_max": 0.0,
            "max_error_test_failures": 10,
            "max_nonlinear_iterations": 40,
            "max_convergence_failures": 100,
            "nonlinear_convergence_coefficient": 0.33,
            "suppress_algebraic_error": False,
            "sensitivity_error_control": False,
            "hermite_interpolation": True,
            "hermite_reduction_factor": 1.0,
            "upsampling_tolerance": None,
            "nonlinear_convergence_coefficient_ic": 0.0033,
            "max_num_steps_ic": 50,
            "max_num_jacobians_ic": 40,
            "max_num_iterations_ic": 100,
            "max_linesearch_backtracks_ic": 5,
            "linesearch_off_ic": False,
            "init_all_y_ic": False,
            "calc_ic": True,
            "newton_step_tol": 1e-4,
            "newton_mode": "auto",
            "num_steps_no_progress": 0,
            "t_no_progress": 0.0,
        }
        options = self._overlay_options(
            default_options, user_options, solver_name="IDAKLU"
        )
        self._check_options(options)
        return options

    def _check_options(self, options: dict):
        hermite_reduction_factor = options["hermite_reduction_factor"]
        if hermite_reduction_factor > 1.0:
            if self.output_variables:
                raise pybamm.SolverError(
                    "hermite_reduction_factor cannot be used with "
                    "output_variables. Both are memory-saving options "
                    "that are mutually exclusive."
                )
            if not options["hermite_interpolation"]:
                raise pybamm.SolverError(
                    "hermite_reduction_factor requires "
                    "hermite_interpolation to be enabled."
                )
        else:
            if hermite_reduction_factor < 1.0:
                raise pybamm.SolverError("hermite_reduction_factor must be >= 1.0.")

        upsampling_tolerance = options["upsampling_tolerance"]
        if upsampling_tolerance is not None and not upsampling_tolerance > 0.0:
            raise pybamm.SolverError("upsampling_tolerance must be None or > 0.")

        if not isinstance(options["compile"], bool):
            raise pybamm.SolverError("compile must be a bool")

        if not isinstance(options["sensitivity_error_control"], bool | np.bool_):
            raise pybamm.SolverError("sensitivity_error_control must be a bool")

        _check_klu_pivot_tolerance(options["klu_pivot_tolerance"])
        if options["linear_solver"] == "block" and options["jacobian"] != "sparse":
            raise pybamm.SolverError(
                "The 'block' linear solver needs jacobian='sparse', not "
                f"'{options['jacobian']}'."
            )

        # The Newton initialisation, built before IDAS checks this, needs one trial step
        if options["max_linesearch_backtracks_ic"] < 1:
            raise pybamm.SolverError("max_linesearch_backtracks_ic must be >= 1.")

    def _check_and_prepare_model_inplace(self, model):
        super()._check_and_prepare_model_inplace(model)
        if not model.use_jacobian:
            raise pybamm.SolverError("KLU requires the Jacobian")
        # IDA needs a state to integrate; its C++ set-up would crash without one
        if model.len_rhs_and_alg == 0:
            raise pybamm.SolverError(
                f"IDAKLUSolver cannot integrate '{model.name}', which has no states; "
                "use pybamm.DummySolver"
            )
        # Checked here, before set-up converts or compiles the model's equations
        self._check_atol_type(getattr(model, "atol", self.atol), model)

    def _set_up_rust_integrator(self, model, compiled):
        """Set up the IDA solver group over a Rust model's ``CompiledModel``.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            The discretised model, with ``convert_to_format='rust'``.
        compiled : :class:`pybamm.rust.CompiledModel`
            The model's ``CompiledModel``.
        """
        indptr, indices = compiled.csc_sparsity_pattern()
        n_states = compiled.n_states
        pattern = csc_matrix(
            (np.ones(len(indices)), indices, indptr), shape=(n_states, n_states)
        )
        options = self._block_options(model, self._rust_options(), pattern)
        sensitivity_names = list(model.calculate_sensitivities)
        output_lens = [output.output_len for output in compiled.outputs]

        if self._options["hermite_reduction_factor"] > 1.0 and sensitivity_names:
            warnings.warn(
                "Setting hermite_reduction_factor > 1.0 is not currently supported "
                "with sensitivities. The hermite_reduction_factor option will be "
                "ignored.",
                pybamm.SolverWarning,
                stacklevel=2,
            )

        # One evaluator per parallel solver, all sharing the compiled model's tape
        rust_evaluators = [compiled.evaluator() for _ in range(options["num_solvers"])]
        # Each evaluator gives IDAKLU its own model's sizes, patterns and state ids
        solver = idaklu.create_rust_solver_group(
            rust_evaluators=rust_evaluators,
            atol=self._check_atol_type(getattr(model, "atol", self.atol), model),
            rtol=self.rtol,
            options=options,
            # The sub-block Newton IC needs a standard-form DAE
            algebraic_subblock=(
                self._options.get("newton_mode", "auto") == "auto"
                and model.is_standard_form_dae
            ),
        )
        self._setup = {
            "solver": solver,
            "rust_model": compiled,
            "rust_evaluators": rust_evaluators,
            "sensitivity_names": sensitivity_names,
            "number_of_sensitivity_parameters": compiled.n_sens_params,
            "output_assembly": OutputAssembly.dense(
                self.output_variables,
                output_lens,
                time_integrals=self._time_integral_vars,
            ),
            # Same keys as the CasADi setup, for `_post_process_solution` and `spy`
            "num_of_events": compiled.n_events,
            "events_read_yp": compiled.events_read_y_dot,
            "upsampling": compiled.upsampling_len > 0,
            "ids": np.asarray(compiled.algebraic_ids(), dtype=np.float64),
        }

    def set_up(self, model, inputs=None, t_eval=None, ics_only=False):
        if model.convert_to_format not in ("casadi", "rust"):
            pybamm.logger.warning(
                f"Converting {model.name} to CasADi for solving with IDAKLUSolver"
            )
            model.convert_to_format = "casadi"
        base_set_up_return = super().set_up(model, inputs, t_eval, ics_only)
        if ics_only:
            return base_set_up_return
        if model.convert_to_format == "rust":
            # The base set-up compiled the model and bound its evaluators
            compiled = RustModelLowering.current(model).compiled
            self._set_up_rust_integrator(model, compiled)
            return base_set_up_return

        if isinstance(inputs, list):
            # for setup, just use first input dict
            inputs_dict = inputs[0]
        else:
            inputs_dict = inputs or {}
        # stack inputs
        if inputs_dict:
            arrays_to_stack = [np.array(x).reshape(-1, 1) for x in inputs_dict.values()]
            stacked_inputs = np.vstack(arrays_to_stack)
        else:
            stacked_inputs = np.array([[]])

        y0 = model.y0_list[0]

        if isinstance(y0, casadi.DM):
            y0 = y0.full()
        y0 = y0.flatten()

        mass_matrix = model.mass_matrix.entries

        # construct residuals function by binding inputs
        # TODO: do we need densify here?
        rhs_algebraic = model.rhs_algebraic_eval

        # need to provide jacobian_rhs_alg - cj * mass_matrix
        t_casadi = casadi.MX.sym("t")
        y_casadi = casadi.MX.sym("y", model.len_rhs_and_alg)
        cj_casadi = casadi.MX.sym("cj")
        p_casadi = {}
        for name, value in inputs_dict.items():
            if isinstance(value, numbers.Number):
                p_casadi[name] = casadi.MX.sym(name)
            else:
                p_casadi[name] = casadi.MX.sym(name, value.shape[0])
        p_casadi_stacked = casadi.vertcat(*[p for p in p_casadi.values()])

        jac_times_cjmass_expression = model.jac_rhs_algebraic_eval(
            t_casadi, y_casadi, p_casadi_stacked
        ) - cj_casadi * to_casadi_dm(mass_matrix)
        if self._options["jacobian"] == "dense":
            jac_times_cjmass_expression = casadi.densify(jac_times_cjmass_expression)

        jac_times_cjmass = casadi.Function(
            "jac_times_cjmass",
            [t_casadi, y_casadi, p_casadi_stacked, cj_casadi],
            [jac_times_cjmass_expression],
        )

        jac_times_cjmass_sparsity = jac_times_cjmass.sparsity_out(0)
        jac_bw_lower = jac_times_cjmass_sparsity.bw_lower()
        jac_bw_upper = jac_times_cjmass_sparsity.bw_upper()
        jac_times_cjmass_nnz = jac_times_cjmass_sparsity.nnz()
        jac_times_cjmass_colptrs = np.array(
            jac_times_cjmass_sparsity.colind(), dtype=np.int64
        )
        jac_times_cjmass_rowvals = np.array(
            jac_times_cjmass_sparsity.row(), dtype=np.int64
        )

        v_casadi = casadi.MX.sym("v", model.len_rhs_and_alg)

        jac_rhs_algebraic_action = model.jac_rhs_algebraic_action_eval

        if model.is_standard_form_dae:
            # index v_casadi at the first model.len_rhs entries
            # concatenate it with zeros at the end
            mass_action_expression = casadi.vertcat(
                v_casadi[: model.len_rhs],
                np.zeros(model.len_alg),
            )
        else:
            mass_action_expression = casadi.densify(
                to_casadi_dm(mass_matrix) @ v_casadi
            )

        # also need the action of the mass matrix on a vector
        mass_action = casadi.Function(
            "mass_action", [v_casadi], [mass_action_expression]
        )

        num_of_events = len(model.terminate_events_eval)

        # rootfn needs to return an array of length num_of_events; like the events,
        # it takes the state derivatives, IDA's yp, as a fourth input
        y_dot_casadi = casadi.MX.sym("y_dot", model.len_rhs_and_alg)
        root_inputs = [t_casadi, y_casadi, p_casadi_stacked, y_dot_casadi]
        rootfn = casadi.Function(
            "rootfn",
            root_inputs,
            [
                casadi.densify(
                    casadi.vertcat(
                        *[event(*root_inputs) for event in model.terminate_events_eval]
                    )
                )
            ],
        )

        # Which events read yp. This needs the symbolic rootfn: CasADi cannot see
        # inside a compiled one, and reports every event as reading it
        events_read_yp = [
            bool(reads)
            for reads in rootfn.which_depends(
                rootfn.name_in(3), [rootfn.name_out(0)], 1, True
            )
        ]

        # get ids of rhs and algebraic variables
        ids = np.concatenate(
            (
                np.full(model.len_rhs, self.StateID.DIFFERENTIAL, dtype=np.int64),
                np.full(model.len_alg, self.StateID.ALGEBRAIC, dtype=np.int64),
            )
        )

        if model.jacp_rhs_algebraic_eval is not None:
            sensitivity_names = model.calculate_sensitivities
            if model.convert_to_format == "casadi":
                number_of_sensitivity_parameters = model.jacp_rhs_algebraic_eval.n_out()
            else:
                number_of_sensitivity_parameters = len(sensitivity_names)
        else:
            number_of_sensitivity_parameters = 0
            sensitivity_names = []

        # for the casadi solver we just give it dFdp_i
        if model.jacp_rhs_algebraic_eval is None:
            sensfn = casadi.Function("sensfn", [], [])
        else:
            sensfn = model.jacp_rhs_algebraic_eval

        atol = getattr(model, "atol", self.atol)
        atol = self._check_atol_type(atol, model)

        # The sub-block Newton IC needs a standard-form DAE; else full system
        if self._newton_sub_block and model.is_standard_form_dae:
            alg_res_fn = model.algebraic_eval
            jac_alg_fn = model.jac_algebraic_eval
        else:
            alg_res_fn = casadi.Function("empty_alg_res", [], [])
            jac_alg_fn = casadi.Function("empty_alg_jac", [], [])

        if (
            self._options["hermite_reduction_factor"] > 1.0
            and number_of_sensitivity_parameters > 0
        ):
            warnings.warn(
                "Setting hermite_reduction_factor > 1.0 is not currently supported "
                "with sensitivities. The hermite_reduction_factor option will be "
                "ignored.",
                pybamm.SolverWarning,
                stacklevel=2,
            )

        upsampling_fcn = self._upsampling_fcn(model, inputs_dict)

        # Collect all casadi functions for AOT compilation. With compile=True,
        # all functions are bundled into a single shared library via one gcc
        # invocation; each serialized Function then points at its entry point.
        has_sens = stacked_inputs.size > 0 and bool(model.calculate_sensitivities)
        fns = dict(
            zip(
                _SETUP_FCN_KEYS,
                (
                    rhs_algebraic,
                    jac_times_cjmass,
                    jac_rhs_algebraic_action,
                    mass_action,
                    sensfn,
                    rootfn,
                    alg_res_fn,
                    jac_alg_fn,
                    upsampling_fcn,
                ),
                strict=True,
            )
        )
        precomputed = model.precomputed_input_evals
        if precomputed:
            # Input-only values are computed once per solve, after the inputs
            jacobian = precomputed["rhs_algebraic_jac"]
            extended = casadi.MX.sym("inputs", jacobian.size1_in(2))
            fns["rhs_algebraic"] = precomputed["rhs_algebraic"]
            fns["jac_rhs_algebraic_action"] = precomputed["rhs_algebraic_jac_action"]
            fns["jac_times_cjmass"] = casadi.Function(
                "jac_times_cjmass",
                [t_casadi, y_casadi, extended, cj_casadi],
                [
                    jacobian(t_casadi, y_casadi, extended)
                    - cj_casadi * to_casadi_dm(mass_matrix)
                ],
            )
            fns["precompute"] = precomputed["precompute"]
        for key in self.output_variables:
            fns[f"var:{key}"] = self.computed_var_fcns[key]
            if has_sens:
                fns[f"dvar_dy:{key}"] = self.computed_dvar_dy_fcns[key]
                fns[f"dvar_dp:{key}"] = self.computed_dvar_dp_fcns[key]

        if self._options["compile"]:
            compiled = aot_compile(list(fns.values()))
            fns = dict(zip(fns.keys(), compiled, strict=True))

        self._setup = {
            "number_of_states": len(y0),
            # Not len: an empty stack is 1 x 0, and each solved row must be this wide
            "inputs": stacked_inputs.size,
            "jac_bandwidth_upper": jac_bw_upper,
            "jac_bandwidth_lower": jac_bw_lower,
            "jac_times_cjmass_colptrs": jac_times_cjmass_colptrs,
            "jac_times_cjmass_rowvals": jac_times_cjmass_rowvals,
            "jac_times_cjmass_nnz": jac_times_cjmass_nnz,
            "num_of_events": num_of_events,
            "events_read_yp": events_read_yp,
            "ids": ids,
            "atol": atol,
            "sensitivity_names": sensitivity_names,
            "number_of_sensitivity_parameters": number_of_sensitivity_parameters,
            "standard_form_dae": model.is_standard_form_dae,
            "output_variables": self.output_variables,
            "output_assembly": OutputAssembly(
                self.output_variables,
                self.computed_var_fcns,
                time_integrals=self._time_integral_vars,
            ),
            "var_fcns": self.computed_var_fcns,
            "var_idaklu_fcns": [],
            "dvar_dy_idaklu_fcns": [],
            "dvar_dp_idaklu_fcns": [],
        }

        for name in _SETUP_FCN_KEYS:
            self._setup[name] = casadi_to_idaklu_function(fns[name])

        # The idaklu-bound Function isn't callable from Python; keep the
        # original for the closest_event_idx lookup in _post_process_solution.
        self._setup["rootfn_casadi"] = fns["rootfn"]
        self._setup["upsampling"] = fns["upsampling_fcn"].n_out() > 0

        for key in self.output_variables:
            self._setup["var_idaklu_fcns"].append(
                casadi_to_idaklu_function(fns[f"var:{key}"])
            )
            if has_sens:
                self._setup["dvar_dy_idaklu_fcns"].append(
                    casadi_to_idaklu_function(fns[f"dvar_dy:{key}"])
                )
                self._setup["dvar_dp_idaklu_fcns"].append(
                    casadi_to_idaklu_function(fns[f"dvar_dp:{key}"])
                )

        precompute = {}
        if "precompute" in fns:
            precompute["precompute"] = casadi_to_idaklu_function(fns["precompute"])

        pattern = csc_matrix(
            (
                np.ones(jac_times_cjmass_nnz),
                jac_times_cjmass_rowvals,
                jac_times_cjmass_colptrs,
            ),
            shape=(len(y0), len(y0)),
        )
        cpp_options = self._block_options(model, self._options, pattern)

        self._setup["solver"] = idaklu.create_casadi_solver_group(
            number_of_states=self._setup["number_of_states"],
            number_of_parameters=self._setup["number_of_sensitivity_parameters"],
            rhs_alg=self._setup["rhs_algebraic"],
            jac_times_cjmass=self._setup["jac_times_cjmass"],
            jac_times_cjmass_colptrs=self._setup["jac_times_cjmass_colptrs"],
            jac_times_cjmass_rowvals=self._setup["jac_times_cjmass_rowvals"],
            jac_times_cjmass_nnz=self._setup["jac_times_cjmass_nnz"],
            jac_bandwidth_lower=self._setup["jac_bandwidth_lower"],
            jac_bandwidth_upper=self._setup["jac_bandwidth_upper"],
            jac_action=self._setup["jac_rhs_algebraic_action"],
            mass_action=self._setup["mass_action"],
            sens=self._setup["sensfn"],
            events=self._setup["rootfn"],
            number_of_events=self._setup["num_of_events"],
            rhs_alg_id=self._setup["ids"],
            atol=self._setup["atol"],
            rtol=self.rtol,
            inputs=self._setup["inputs"],
            var_fcns=self._setup["var_idaklu_fcns"],
            dvar_dy_fcns=self._setup["dvar_dy_idaklu_fcns"],
            dvar_dp_fcns=self._setup["dvar_dp_idaklu_fcns"],
            options=cpp_options,
            alg_res=self._setup["alg_res"],
            alg_jac=self._setup["alg_jac"],
            upsampling_fcn=self._setup["upsampling_fcn"],
            events_read_yp=self._setup["events_read_yp"],
            **precompute,
        )

        # C++ solver group now owns each casadi::Function via shared_ptr;
        # drop the Python references. rootfn_casadi stays for runtime use.
        for key in (*_SETUP_FCN_KEYS, *_SETUP_FCN_LIST_KEYS):
            self._setup.pop(key, None)

        # Release the public casadi.Function caches now that the C++ group
        # owns the functions. _setup["var_fcns"] keeps the references that
        # _post_process_solution still needs; the dvar caches are unused
        # after setup, so dropping them frees that memory immediately.
        self.computed_var_fcns = {}
        self.computed_dvar_dy_fcns = {}
        self.computed_dvar_dp_fcns = {}

        return base_set_up_return

    def _upsampling_variable(self, model) -> tuple[str, pybamm.Symbol] | None:
        """The name of the model's ``upsampling_variable`` and ``g(t, y, p)``,
        that variable divided by its scale, or by 1 if it has none.

        None if upsampling is off, or the variable is missing or an algebraic
        state, which the integrator's error test already resolves.
        """
        name = getattr(model, "upsampling_variable", "Voltage [V]")
        if self._options["upsampling_tolerance"] is None:
            return None
        if name not in model.variables:
            pybamm.logger.warning(
                f"upsampling_tolerance is set but model '{model.name}' has no "
                f"'{name}' variable, so no points are added. Set the model's "
                "`upsampling_variable` to the name of a scalar variable."
            )
            return None
        variable = model.variables[name]
        if model.is_algebraic_state(variable):
            return None
        scale = getattr(variable, "scale", None)
        if not (isinstance(scale, pybamm.Symbol) and scale.is_constant()):
            scale = 1
        return name, model.get_processed_variable_or_event(name) / scale

    def _upsampling_fcn(self, model, inputs_dict):
        """``g(t, y, p)`` from :meth:`_upsampling_variable` as a CasADi function,
        empty without one.
        """
        upsampling = self._upsampling_variable(model)
        if upsampling is None:
            return casadi.Function("empty_upsampling", [], [])
        name, symbol = upsampling
        upsampling_fcn = process(
            symbol,
            pybamm.BaseSolver._wrangle_name(name),
            self._get_vars_for_processing(model, inputs_dict),
            use_jacobian=False,
        )[0]
        if upsampling_fcn.numel_out() != 1:
            raise pybamm.SolverError(
                f"upsampling_tolerance needs a scalar variable, got '{name}'"
            )
        return upsampling_fcn

    def __getstate__(self):
        # Drop the rebuildable state (C++ solver + casadi.Function graphs)
        # so the next solve() rebuilds from the model rather than shipping
        # serialised functions in the pickle.
        state = self.__dict__.copy()
        for key in _REBUILDABLE_STATE_KEYS:
            state.pop(key, None)
        return state

    def __setstate__(self, d):
        self.__dict__.update(d)
        # Pickles from older versions lack newer options
        self._options = self._combine_options(self._options)
        # Restore the empty defaults BaseSolver.__init__ would set, so the
        # solver reads as "not yet set up" until the next solve().
        self._model_set_up = {}
        self.computed_var_fcns = {}
        self._jacobian_analysis = None

    @property
    def options(self):
        return self._options

    def _integrate(
        self,
        model,
        t_eval,
        inputs_list: list[dict] | None = None,
        t_interp=None,
        nproc=None,
    ):
        """
        Overloads the _integrate method from BaseSolver to use the IDAKLU solver
        """
        if model.convert_to_format not in ("casadi", "rust"):  # pragma: no cover
            raise pybamm.SolverError("Unsupported IDAKLU solver configuration.")

        inputs_list = inputs_list or [{}]

        # stack inputs so that they are a 2D array of shape (number_of_inputs, number_of_parameters)
        if inputs_list and inputs_list[0]:
            inputs = np.vstack([flatten_inputs(d) for d in inputs_list])
        else:
            inputs = np.array([[]] * len(inputs_list))

        sensitivity_names = self._setup["sensitivity_names"]
        if sensitivity_names:
            pbar = np.vstack(
                [_sensitivity_scales(d, sensitivity_names) for d in inputs_list]
            )
        else:
            pbar = np.empty((0, 0))

        # y0full is now a list with length = number of input sets
        y0full = np.vstack(model.y0full)
        ydot0full = np.vstack(model.ydot0full)

        atol = getattr(model, "atol", self.atol)
        atol = self._check_atol_type(atol, model)

        logger = (
            pybamm.logger.debug if pybamm.logger.isEnabledFor(logging.DEBUG) else None
        )

        timer = pybamm.Timer()
        try:
            solns = self._setup["solver"].solve(
                t_eval,
                t_interp,
                y0full,
                ydot0full,
                inputs,
                logger=logger,
                pbar=pbar,
            )
        except ValueError as e:
            # Return from None to replace the C++ runtime error
            raise pybamm.SolverError(str(e)) from None
        integration_time = timer.time()

        # A set that fails part-way returns a partial solution with a negative
        # flag instead of throwing, so its failure is reported here
        failures = [
            f"input set {index}: {idaklu.sundials_error_message(soln.flag)}"
            for index, soln in enumerate(solns)
            if soln.flag < 0
        ]
        if failures and self._on_failure == "error":
            raise pybamm.SolverError("; ".join(failures))
        if self._on_failure == "warn":
            for failure in failures:
                warnings.warn(
                    failure + ", returning a partial solution.",
                    pybamm.SolverWarning,
                    stacklevel=2,
                )

        return [
            self._post_process_solution(
                soln, model, integration_time, inputs_dict, t_eval
            )
            for soln, inputs_dict in zip(solns, inputs_list, strict=False)
        ]

    def _jacobian_entries(self, model, sparsity):
        """
        See :meth:`pybamm.BaseSolver._jacobian_entries`. An iterative linear solver
        with the block preconditioner reads only the entries the preconditioner
        uses; its products with vectors come from the jacobian action.
        """
        if not self._block_preconditioned:
            return None
        # Kept for set-up, which analyses the same iteration matrix
        self._jacobian_analysis = pybamm.preconditioners.analyse_jacobian(
            _compiled_preconditioner(model), sparsity, model.mass_matrix.entries
        )
        return self._jacobian_analysis.entries

    @property
    def _jacobian_free(self) -> bool:
        return self._block_preconditioned

    @property
    def _block_linear_solver(self) -> bool:
        """Whether the model's block preconditioner is the linear solver."""
        return self._options["linear_solver"] == "block"

    @property
    def _block_preconditioned(self) -> bool:
        """Whether an iterative linear solver uses the block preconditioner."""
        return (
            self._options["linear_solver"] in _ITERATIVE_LINEAR_SOLVERS
            and self._options["preconditioner"] == "block"
        )

    @property
    def _newton_sub_block(self) -> bool:
        """Whether the IC Newton solve uses its own algebraic sub-block solver."""
        if self._options["newton_mode"] != "auto":
            return False
        # The block solver or preconditioner is reused in full mode; BBDP's
        # setup reads IDA state that is unset there
        if self._block_linear_solver or self._block_preconditioned:
            return False
        return (
            self._options["linear_solver"] not in _ITERATIVE_LINEAR_SOLVERS
            or self._options["preconditioner"] == "BBDP"
        )

    @property
    def _internal_initialisation(self) -> bool:
        return bool(self._options["calc_ic"])

    def _check_event_violation_on_initialisation(self, *args, **kwargs):
        # The solver checks events at t0 itself, after its consistent initialisation
        return

    def _termination_event_values(self, model, sol, y_event, inputs_dict):
        """The termination events at the time, state and yp a solve stopped at."""
        t_event = float(sol.t[-1])
        y_event = np.asarray(y_event).reshape(-1)
        if model.convert_to_format == "rust":
            inputs = stack_inputs(inputs_dict, "rust")
            # The solve's own event tapes, as rootfn_casadi is for CasADi
            return np.array(
                [
                    event(t_event, y_event, inputs, sol.yp_term).item()
                    for event in self._setup["rust_model"].events
                ]
            )
        rootfn = self._setup["rootfn_casadi"]
        return np.asarray(
            rootfn(t_event, y_event, flatten_inputs(inputs_dict), sol.yp_term)
        ).reshape(-1)

    def _post_process_solution(self, sol, model, integration_time, inputs_dict, t_eval):
        number_of_sensitivity_parameters = self._setup[
            "number_of_sensitivity_parameters"
        ]
        sensitivity_names = self._setup["sensitivity_names"]
        number_of_timesteps = sol.t.size
        number_of_states = model.len_rhs_and_alg
        save_outputs_only = self.output_variables
        # The state the solve stopped in, after any reinitialisation there
        y_event = sol.y_term
        if save_outputs_only:
            # Substitute empty vectors for state vector 'y'
            y_out = np.zeros((number_of_timesteps * number_of_states, 0))
        else:
            y_out = sol.y.reshape((number_of_timesteps, number_of_states))

        event_values = None
        if sol.flag == _IDA_ROOT_RETURN and self._setup["num_of_events"] > 0:
            event_values = self._termination_event_values(
                model, sol, y_event, inputs_dict
            )
        # One step and an event: it was triggered at t0. The solver checks the
        # events not reading yp first, before its first step gives yp
        if number_of_timesteps == 1 and event_values is not None:
            reads_yp = np.array(self._setup["events_read_yp"], dtype=bool)
            fired = (event_values <= 0) & ~reads_yp
            if not fired.any():
                fired = event_values <= 0
            self._raise_events_at_initial_conditions(model, fired, inputs_dict)

        # return sensitivity solution, we need to flatten yS to
        # (#timesteps * #states (where t is changing the quickest),)
        # to match format used by Solution
        # note that yS is (n_p, n_t, n_y)
        if number_of_sensitivity_parameters == 0:
            yS_out = {}
        elif save_outputs_only:
            # yS holds the outputs' sensitivities; the states have none, like y_out
            yS_out = {name: np.zeros((0, 1)) for name in sensitivity_names}
            yS_out["all"] = np.zeros((0, number_of_sensitivity_parameters))
        else:
            yS_out = {
                name: sol.yS[i].reshape(-1, 1)
                for i, name in enumerate(sensitivity_names)
            }
            # add "all" stacked sensitivities ((#timesteps * #states,#sens_params))
            yS_out["all"] = np.hstack([yS_out[name] for name in sensitivity_names])

        # IDA_SUCCESS (0) = solved for all t_eval
        # IDA_ROOT_RETURN (2) = found root(s)
        # < 0 = solver failure
        if sol.flag == _IDA_ROOT_RETURN:
            termination = "event"
        elif sol.flag >= 0:
            termination = "final time"
        else:
            termination = "failure"

        if sol.yp.size > 0:
            yp = sol.yp.reshape((number_of_timesteps, number_of_states)).T
        else:
            yp = None

        t = sol.t
        t_eval = np.array(t_eval)
        if t[-1] != t_eval[-1]:
            idx_final = np.searchsorted(t_eval, t[-1]) + 1
            t_eval = t_eval[:idx_final]

            # the final index may differ due to an event;
            # manually set it to the true final time
            t_eval[-1] = t[-1]

        # Forward the compile flag so post-solve observation uses the same
        # backend as the integration.
        solution_options = {"compile": self._options["compile"]}

        # Without Hermite data or with sensitivities, the points went into the states
        t_additive = None
        if (
            yp is not None
            and self._setup["upsampling"]
            and number_of_sensitivity_parameters == 0
        ):
            t_additive = sol.t_additive

        newsol = pybamm.Solution(
            t,
            np.transpose(y_out),
            model,
            inputs_dict,
            np.array([sol.t[-1]]),
            np.transpose(y_event)[:, np.newaxis],
            termination,
            all_sensitivities=yS_out,
            all_yps=yp,
            all_t_evals=t_eval,
            variables_returned=bool(save_outputs_only),
            options=solution_options,
            t_additive=t_additive,
        )

        # Set closest_event_idx so BaseSolver.get_termination_reason doesn't
        # re-walk every event's symbolic expression on the Python side.
        if event_values is not None:
            # Prefer a triggered event: one violated at a restart can be far from zero
            fired = event_values <= 0
            distance = np.abs(event_values)
            if fired.any():
                distance = np.where(fired, distance, np.inf)
            newsol.closest_event_idx = int(np.nanargmin(distance))

        newsol.integration_time = integration_time
        newsol.solver_statistics = pybamm.SolverStatistics(
            **{name: getattr(sol.stats, name) for name in _IDAS_STATISTICS}
        )
        if not save_outputs_only:
            return newsol

        # Consistent initial states, and the state sensitivities at both ends
        newsol._y0 = sol.y_init
        if number_of_sensitivity_parameters != 0:
            newsol._y0_sensitivities = _state_sensitivities(
                sol.yS_init, sensitivity_names
            )
            newsol._y_event_sensitivities = _state_sensitivities(
                sol.yS_term, sensitivity_names
            )

        # sol.y holds the outputs, and sol.yS their sensitivities (n_t, n_rows, n_p)
        self._setup["output_assembly"].attach(
            newsol,
            np.asarray(sol.y).reshape(number_of_timesteps, -1),
            sensitivities=(
                np.asarray(sol.yS) if number_of_sensitivity_parameters else None
            ),
            sensitivity_names=sensitivity_names,
        )
        return newsol

    def _set_consistent_initialization(self, model, time, inputs_list):
        """
        Initialize y0 and ydot0 for the solver. In addition to calculating
        y0 from BaseSolver, we also calculate ydot0 for semi-explicit DAEs

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            The model for which to calculate initial conditions.
        time : numeric type
            The time at which to calculate the initial conditions.
        inputs_list : list of dict
            Any input parameters to pass to the model when solving.
        """

        # set model.y0_list
        super()._set_consistent_initialization(model, time, inputs_list)

        def handle_y0(y0):
            if isinstance(y0, casadi.DM):
                y0 = y0.full()
            return y0.flatten()

        y0_list = [handle_y0(y0) for y0 in model.y0_list]

        # calculate the time derivatives of the differential equations
        # for semi-explicit DAEs
        if model.len_rhs > 0:
            ydot0_list = [
                self._rhs_dot_consistent_initialization(y0, model, time, inputs_dict)
                for y0, inputs_dict in zip(y0_list, inputs_list, strict=True)
            ]
        else:
            ydot0_list = [np.zeros_like(y0) for y0 in y0_list]

        sensitivity = model.y0S_list and model.uses_stacked_inputs
        if sensitivity:
            y0S_list = model.y0S_list
            y0full = []
            ydot0full = []
            for y0, ydot0, y0S, inputs_dict in zip(
                y0_list, ydot0_list, y0S_list, inputs_list, strict=True
            ):
                y0f, ydot0f = self._sensitivity_consistent_initialization(
                    y0, ydot0, y0S, time, inputs_dict
                )
                y0full.append(y0f)
                ydot0full.append(ydot0f)
        else:
            y0full = y0_list
            ydot0full = ydot0_list

        model.y0full = y0full
        model.ydot0full = ydot0full

    def _rhs_dot_consistent_initialization(self, y0, model, time, inputs_dict):
        """
        Compute the consistent initialization of ydot0 for the differential terms
        for the solver. If we have a semi-explicit DAE, we can explicitly solve
        for this value using the consistently initialized y0 vector.

        Parameters
        ----------
        y0 : :class:`numpy.array`
            The initial values of the state vector.
        model : :class:`pybamm.BaseModel`
            The model for which to calculate initial conditions.
        time : numeric type
            The time at which to calculate the initial conditions.
        inputs_dict : dict
            Any input parameters to pass to the model when solving.

        """
        inputs_dict = inputs_dict or {}
        if model.uses_stacked_inputs:
            input_eval = stack_inputs(inputs_dict, model.convert_to_format)
        else:
            input_eval = inputs_dict

        ydot0 = np.zeros_like(y0)
        rhs0 = model.rhs_eval(time, y0, input_eval)
        if isinstance(rhs0, casadi.DM):
            rhs0 = rhs0.full()
        rhs0 = rhs0.flatten()

        # for the differential terms, ydot = M^-1 * (rhs)
        if model.is_standard_form_dae:
            # M^-1 is the identity matrix, so we can just use rhs
            ydot0[: model.len_rhs] = rhs0
        else:
            from scipy.sparse.linalg import spsolve

            # M^-1 is not the identity matrix, so we need to use the mass matrix
            M_ode = model.mass_matrix.entries[: model.len_rhs, : model.len_rhs]
            ydot0[: model.len_rhs] = spsolve(M_ode, rhs0)

        return ydot0

    def _sensitivity_consistent_initialization(self, y0, ydot0, y0S, time, inputs_dict):
        """
        Extend the consistent initialization to include the sensitivty equations

        Parameters
        ----------
        y0 : :class:`numpy.array`
            The initial values of the state vector.
        ydot0 : :class:`numpy.array`
            The initial values of the time derivatives of the state vector.
        y0S : :class:`numpy.array`
            The initial values of the sensitivity state vectors.
        time : numeric type
            The time at which to calculate the initial conditions.
        inputs_dict : dict
            Any input parameters to pass to the model when solving.

        """

        if isinstance(y0S, casadi.DM | np.ndarray):
            y0S = (y0S,)

        if y0S and isinstance(y0S[0], casadi.DM):
            y0S = (x.full() for x in y0S)
        y0S = [x.flatten() for x in y0S]

        y0full = np.concatenate([y0, *y0S])

        ydot0S = [np.zeros_like(y0S_i) for y0S_i in y0S]
        ydot0full = np.concatenate([ydot0, *ydot0S])

        return y0full, ydot0full

    def jaxify(
        self,
        model,
        t_eval,
        *,
        output_variables=None,
        calculate_sensitivities=True,
        t_interp=None,
    ):
        """JAXify the solver object

        Creates a JAX expression representing the IDAKLU-wrapped solver
        object.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            The model to be solved
        t_eval : numeric type, optional
            The times at which to stop the integration due to a discontinuity in time.
        output_variables : list of str, optional
            The variables to be returned. If None, all variables in the model are used.
        calculate_sensitivities : bool, optional
            Whether to calculate sensitivities. Default is True.
        t_interp : None, list or ndarray, optional
            Extra times (in seconds) to store in every solve, so that calls at those
            times share one cached solve. Defaults to `None`.
        """
        obj = pybamm.IDAKLUJax(
            self,  # IDAKLU solver instance
            model,
            t_eval,
            output_variables=output_variables,
            calculate_sensitivities=calculate_sensitivities,
            t_interp=t_interp,
        )
        return obj

    def reduce_solution(
        self,
        solution,
        hermite_reduction_factor=2.0,
    ) -> pybamm.Solution:
        """Reduce knots in a pybamm.Solution using Hermite spline compression.

        The multiplier M controls the total error budget relative to the
        solver's own WRMS tolerance.  The knot reducer is allowed an
        additional WRMS error of (M-1), so the total error satisfies
        ``||e_total||_WRMS <= M``.  M = 2 (default) means the reduced
        solution may have up to 2x the solver's local error.

        Parameters
        ----------
        solution : :class:`pybamm.Solution`
            The solution to reduce. Must have hermite interpolation data
            (all_yps is not None).
        hermite_reduction_factor : float, optional
            Total error multiplier (>= 1.0, default 2.0). The knot
            reducer's WRMS threshold is N * (M-1)^2. Larger values
            allow more aggressive reduction.

        Returns
        -------
        :class:`pybamm.Solution`
            The modified solution.
        """
        if not solution.hermite_interpolation:
            raise pybamm.SolverError(
                "reduce_solution requires Hermite interpolation data (all_yps)."
            )
        if self.options["hermite_reduction_factor"] != 1.0:
            raise pybamm.SolverError(
                "reduce_solution requires the original solver to have "
                "`hermite_reduction_factor = 1.0`"
            )

        all_ts = solution.all_ts
        all_ys = solution.all_ys
        all_yps = solution.all_yps
        all_models = solution.all_models
        n_seg = len(all_ts)

        rtol = self.rtol
        atol = self.atol

        # Build flat time-major arrays for the C++ reducer.
        # all_ys[i] is (n_states, M) transposed view whose underlying
        # buffer is already time-major (M * n_states,).  .T.ravel()
        # returns a 1D view of that buffer -- no copy.
        flat_ys = [all_ys[i].T.ravel() for i in range(n_seg)]
        flat_yps = [all_yps[i].T.ravel() for i in range(n_seg)]

        # Build per-segment atol vectors
        atol_vecs = [None] * n_seg
        for i, model in enumerate(all_models):
            atol_vecs[i] = self._check_atol_type(atol, model)

        ts_vec = idaklu.VectorRealtypeNdArray(all_ts)
        ys_vec = idaklu.VectorRealtypeNdArray(flat_ys)
        yps_vec = idaklu.VectorRealtypeNdArray(flat_yps)
        atols_vec = idaklu.VectorRealtypeNdArray(atol_vecs)
        t_evals_vec = idaklu.VectorRealtypeNdArray(solution.all_t_evals)

        red_ts, red_ys, red_yps = idaklu.reduce_knots(
            ts_vec,
            ys_vec,
            yps_vec,
            atols_vec,
            t_evals_vec,
            float(rtol),
            float(hermite_reduction_factor),
        )

        # Reshape reduced flat arrays back to (n_states, K) convention
        new_ts = [np.asarray(red_ts[i]) for i in range(n_seg)]
        new_ys = []
        new_yps = []
        for i in range(n_seg):
            K = len(new_ts[i])
            N = all_ys[i].shape[0]
            new_ys.append(np.asarray(red_ys[i]).reshape(K, N).T)
            new_yps.append(np.asarray(red_yps[i]).reshape(K, N).T)

        # The added times were chosen against the original knots, so keep the
        # removed ones; `Solution.t` is then unchanged by the reduction
        t_additive = solution.t_additive
        if t_additive is not None:
            removed = np.setdiff1d(np.concatenate(all_ts), np.concatenate(new_ts))
            t_additive = np.union1d(t_additive, removed)

        new_sol = pybamm.Solution(
            all_ts=new_ts,
            all_ys=new_ys,
            all_yps=new_yps,
            all_models=all_models,
            all_inputs=solution.all_inputs,
            t_event=solution.t_event,
            y_event=solution.y_event,
            termination=solution.termination,
            all_sensitivities=solution._all_sensitivities,
            all_t_evals=solution.all_t_evals,
            variables_returned=solution.variables_returned,
            options=solution.user_options,
            t_additive=t_additive,
        )

        # Propagate metadata from the original solution
        new_sol._all_inputs_stacked = solution.all_inputs_stacked
        new_sol._all_inputs_casadi = solution.all_inputs_casadi
        new_sol.closest_event_idx = solution.closest_event_idx
        new_sol._y0 = solution._y0
        new_sol._y0_sensitivities = solution._y0_sensitivities
        new_sol._y_event_sensitivities = solution._y_event_sensitivities

        new_sol.solve_time = solution.solve_time
        new_sol.integration_time = solution.integration_time
        new_sol.solver_statistics = solution.solver_statistics
        new_sol.set_up_time = solution.set_up_time

        return new_sol

    def get_jacobian_sparsity(self) -> csc_matrix:
        """
        Sparsity pattern of the iteration matrix that IDA factorises, ``J - cj * M``.

        .. deprecated::
            Use :meth:`pybamm.BaseModel.jacobian_sparsity` on the discretised model.

        Returns
        -------
        :class:`scipy.sparse.csc_matrix`
            The pattern, with every stored entry set to 1.
        """
        warnings.warn(
            "IDAKLUSolver.get_jacobian_sparsity is deprecated; use "
            "BaseModel.jacobian_sparsity on the discretised model.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._iteration_sparsity()

    def spy(self, ax=None, *, show_plot=None, **kwargs):
        """
        Plot the sparsity pattern of the iteration matrix.

        .. deprecated::
            Use :meth:`pybamm.BaseModel.spy` on the discretised model.

        Parameters
        ----------
        ax : :class:`matplotlib.axes.Axes`, optional
            Axes to plot on. If ``None``, a new figure is created.
        show_plot : bool, optional
            Whether to show the plot. Default is True.
        **kwargs
            Forwarded to :meth:`matplotlib.axes.Axes.spy`.

        Returns
        -------
        :class:`matplotlib.axes.Axes`
        """
        warnings.warn(
            "IDAKLUSolver.spy is deprecated; use BaseModel.spy on the discretised "
            "model.",
            DeprecationWarning,
            stacklevel=2,
        )
        plt = pybamm.import_optional_dependency("matplotlib.pyplot")
        pattern = self._iteration_sparsity()
        n = pattern.shape[0]
        n_rhs = int(self._setup["ids"].sum())
        created_figure = ax is None
        if created_figure:
            figure, ax = plt.subplots(1, 1)
        ax.spy(pattern, **kwargs)
        ax.set_xlabel("State index")
        ax.set_ylabel("Equation index")
        sparse_percent = 100.0 * (1 - pattern.nnz / (n * n)) if n > 0 else 0.0
        ax.set_title(
            f"{pattern.nnz} nnz, {sparse_percent:.2f}% sparse\n{n} states: {n_rhs} "
            f"differential and {n - n_rhs} algebraic",
            fontsize=10,
        )
        if created_figure:
            figure.tight_layout()
        if show_plot is None or show_plot:
            plt.show()
        return ax

    def _iteration_sparsity(self) -> csc_matrix:
        setup = getattr(self, "_setup", None)
        if setup is None:
            raise pybamm.SolverError("Solver not set up. Call set_up() first.")
        if "rust_model" in setup:
            rust_model = setup["rust_model"]
            indptr, indices = rust_model.csc_sparsity_pattern()
            nnz, n = rust_model.nnz, rust_model.n_states
        else:
            indptr = setup["jac_times_cjmass_colptrs"]
            indices = setup["jac_times_cjmass_rowvals"]
            nnz, n = setup["jac_times_cjmass_nnz"], setup["number_of_states"]
        return csc_matrix((np.ones(nnz), indices, indptr), shape=(n, n))
