// PyO3 bindings require specific argument types that clippy flags incorrectly
#![allow(clippy::needless_pass_by_value)]

use std::sync::Arc;

use numpy::{PyArray1, PyArray2};
use pyo3::Borrowed;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyTuple};

use pybamm_core::CoreError;
use pybamm_core::solver::SolverOptions;
use pybamm_core::solver::solve as core_solve;

use crate::arrays::{self, RealMatrix, RealVector};
use crate::errors::{BindingError, BindingResult, IntegrationError, InvalidInputError};
use crate::model::CompiledModel;
use crate::rayon_pool::pool_for;
use crate::signal_watch::{Polling, SignalWatch};

/// Declare `PySolverOptions` and both conversions from core's option list, so the
/// defaults dict carries exactly the keys an `options` dict must supply.
macro_rules! solver_options {
    ($($(#[$doc:meta])* $field:ident: $ty:ty,)*) => {
        /// Integrator tuning from `PyBaMM`'s `options` dict; every key is required.
        #[derive(Debug, FromPyObject, IntoPyObject)]
        #[pyo3(from_item_all)]
        pub struct PySolverOptions {
            $($field: $ty,)*
        }

        impl From<PySolverOptions> for SolverOptions {
            fn from(options: PySolverOptions) -> Self {
                Self { $($field: options.$field,)* }
            }
        }

        impl From<SolverOptions> for PySolverOptions {
            fn from(options: SolverOptions) -> Self {
                Self { $($field: options.$field,)* }
            }
        }
    };
}

pybamm_core::for_each_solver_option!(solver_options);

/// The integrator defaults, as the `options` dict `PyBaMM` overlays onto.
#[pyfunction]
pub fn default_solver_options(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    PySolverOptions::from(SolverOptions::default()).into_pyobject(py)
}

/// BDF solver statistics exposed to Python.
#[derive(Debug, Clone)]
#[pyclass(frozen, get_all, module = "pybamm.rust")]
pub struct SolverStatistics {
    number_of_steps: usize,
    number_of_linear_solver_setups: usize,
    number_of_nonlinear_solver_iterations: usize,
    number_of_nonlinear_solver_fails: usize,
    number_of_error_test_failures: usize,
    number_of_linear_solver_setups_from_checkpoint: usize,
    number_of_linear_solver_setups_from_first_convergence_fail: usize,
    number_of_linear_solver_setups_from_second_convergence_fail: usize,
    number_of_linear_solver_setups_from_error_test_fail: usize,
    number_of_linear_solver_setups_from_step_success: usize,
    problem_setup_time_secs: f64,
    ic_time_secs: f64,
    solver_setup_time_secs: f64,
    integration_time_secs: f64,
}

#[pymethods]
impl SolverStatistics {
    fn __repr__(&self) -> String {
        format!(
            "SolverStatistics(steps={}, linear_setups={} \
             [checkpoint={}, 1st_conv_fail={}, 2nd_conv_fail={}, err_fail={}, heuristic={}], \
             nl_iters={}, nl_fails={}, err_fails={}, \
             problem_setup={:.3}ms, ic_time={:.3}ms, solver_setup={:.3}ms, \
             integration={:.3}ms)",
            self.number_of_steps,
            self.number_of_linear_solver_setups,
            self.number_of_linear_solver_setups_from_checkpoint,
            self.number_of_linear_solver_setups_from_first_convergence_fail,
            self.number_of_linear_solver_setups_from_second_convergence_fail,
            self.number_of_linear_solver_setups_from_error_test_fail,
            self.number_of_linear_solver_setups_from_step_success,
            self.number_of_nonlinear_solver_iterations,
            self.number_of_nonlinear_solver_fails,
            self.number_of_error_test_failures,
            self.problem_setup_time_secs * 1000.0,
            self.ic_time_secs * 1000.0,
            self.solver_setup_time_secs * 1000.0,
            self.integration_time_secs * 1000.0,
        )
    }
}

impl From<core_solve::SolverStatistics> for SolverStatistics {
    fn from(s: core_solve::SolverStatistics) -> Self {
        let counters = s.solver;
        Self {
            number_of_steps: counters.number_of_steps,
            number_of_linear_solver_setups: counters.number_of_linear_solver_setups,
            number_of_nonlinear_solver_iterations: counters.number_of_nonlinear_solver_iterations,
            number_of_nonlinear_solver_fails: counters.number_of_nonlinear_solver_fails,
            number_of_error_test_failures: counters.number_of_error_test_failures,
            number_of_linear_solver_setups_from_checkpoint: counters
                .number_of_linear_solver_setups_from_checkpoint,
            number_of_linear_solver_setups_from_first_convergence_fail: counters
                .number_of_linear_solver_setups_from_first_convergence_fail,
            number_of_linear_solver_setups_from_second_convergence_fail: counters
                .number_of_linear_solver_setups_from_second_convergence_fail,
            number_of_linear_solver_setups_from_error_test_fail: counters
                .number_of_linear_solver_setups_from_error_test_fail,
            number_of_linear_solver_setups_from_step_success: counters
                .number_of_linear_solver_setups_from_step_success,
            problem_setup_time_secs: s.problem_setup_time_secs,
            ic_time_secs: s.ic_time_secs,
            solver_setup_time_secs: s.solver_setup_time_secs,
            integration_time_secs: s.integration_time_secs,
        }
    }
}

/// Result of a diffsol solve; payloads the solve was not asked for read as `None`.
///
/// Every array takes ownership of the solver's buffer, so none is copied, and each read
/// returns the same object.
#[derive(Debug)]
#[pyclass(frozen, get_all, module = "pybamm.rust")]
pub struct SolveOutcome {
    /// Solver flag: 0 = success, 1 = root found
    flag: i32,
    /// Time at which an event was triggered, if any
    t_event: Option<f64>,
    /// Index of the termination event that ended the solve, in registration order
    event_index: Option<usize>,
    statistics: Py<SolverStatistics>,
    /// Time points.
    t: Py<PyArray1<f64>>,
    /// Trajectory `(n_rows, n_times)` of states, or of outputs when requested.
    y: Py<PyArray2<f64>>,
    /// Row-derivative trajectory in `y`'s shape, or `None` without `store_yp` or for outputs.
    yp: Option<Py<PyArray2<f64>>>,
    /// Per-parameter sensitivities in the flat layout of `y`, or `None` if not requested.
    #[pyo3(name = "yS")]
    sensitivities: Option<Py<PyTuple>>,
    /// Full state at a root, or at the end of an outputs solve; else `None`.
    y_event: Option<Py<PyArray1<f64>>>,
    /// Full state after the initial-condition solve, never an outputs row.
    y_start: Py<PyArray1<f64>>,
    /// Per-parameter state sensitivities at `y_start`, or `None` if not requested.
    #[pyo3(name = "yS_start")]
    start_sensitivities: Option<Py<PyTuple>>,
    /// Per-parameter state sensitivities at `y_event`, or `None` if either is absent.
    #[pyo3(name = "yS_event")]
    event_sensitivities: Option<Py<PyTuple>>,
}

impl SolveOutcome {
    /// Hand each of `outcome`'s buffers to a `NumPy` array without copying it.
    fn new(py: Python<'_>, outcome: core_solve::SolveOutcome) -> PyResult<Self> {
        let shape = (outcome.n_rows, outcome.t.len());
        let matrix = |values| arrays::column_major(py, values, shape).map(Bound::unbind);
        Ok(Self {
            flag: outcome.termination.as_flag(),
            t_event: outcome.termination.event_time(),
            event_index: outcome.termination.event_index(),
            statistics: Py::new(py, SolverStatistics::from(outcome.statistics))?,
            t: arrays::vector(py, outcome.t),
            y: matrix(outcome.y)?,
            yp: outcome.yp.map(matrix).transpose()?,
            sensitivities: outcome.sensitivities.map(|b| blocks(py, b)).transpose()?,
            y_event: outcome.y_event.map(|v| arrays::vector(py, v)),
            y_start: arrays::vector(py, outcome.y_start),
            start_sensitivities: outcome.y_start_sens.map(|b| blocks(py, b)).transpose()?,
            event_sensitivities: outcome.y_event_sens.map(|b| blocks(py, b)).transpose()?,
        })
    }
}

/// One 1-D array per parameter block, in a tuple.
fn blocks(py: Python<'_>, blocks: Vec<Vec<f64>>) -> PyResult<Py<PyTuple>> {
    let arrays = blocks.into_iter().map(|block| arrays::vector(py, block));
    Ok(PyTuple::new(py, arrays)?.unbind())
}

/// Absolute tolerance: one value shared by every state, or one per state.
#[derive(Debug)]
pub enum PyAtol<'py> {
    PerState(RealVector<'py>),
    Uniform(f64),
}

impl<'py> FromPyObject<'_, 'py> for PyAtol<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let py = obj.py();
        if obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyInt>() {
            return obj.extract().map(Self::Uniform);
        }
        match obj.extract() {
            Ok(per_state) => Ok(Self::PerState(per_state)),
            // A NumPy scalar reads as a 0-D array, which a vector refuses.
            Err(refused) if refused.is_instance_of::<InvalidInputError>(py) => {
                obj.extract().map(Self::Uniform).map_err(|_| {
                    let neither = InvalidInputError::new_err(format!(
                        "expected a real number or a 1-D array of real numbers, got {}",
                        arrays::describe(&obj)
                    ));
                    neither.set_cause(py, Some(refused));
                    neither
                })
            },
            Err(other) => Err(other),
        }
    }
}

impl PyAtol<'_> {
    /// Widen to the per-state vector the core takes.
    fn into_vec(self, n_states: usize) -> Vec<f64> {
        match self {
            Self::PerState(atol) => atol.values().into_owned(),
            Self::Uniform(atol) => vec![atol; n_states],
        }
    }
}

/// Prepare-once/execute-many solver for repeated integrations of one model.
///
/// Frozen, and safe to solve with from several threads at once.
#[derive(Debug)]
#[pyclass(frozen, module = "pybamm.rust")]
pub struct PreparedSolver {
    inner: core_solve::PreparedSolver,
}

#[pymethods]
impl PreparedSolver {
    /// Prepare a solver for repeated use with the given model and tolerances.
    ///
    /// `store_yp` also stores the state time derivatives (`result.yp`) for Hermite interpolation,
    /// and `sensitivity_error_control` puts the sensitivities under error control.
    #[new]
    // Keep `sens_atol_factor` equal to `core_solve::DEFAULT_SENS_ATOL_FACTOR`; a
    // path default renders as `...` in `__text_signature__`, which stubtest rejects.
    #[pyo3(signature = (model, rtol=1e-4, atol=PyAtol::Uniform(1e-6), sens_atol_factor=1.0, options=None, store_yp=false, *, sensitivity_error_control=false))]
    fn new(
        model: &CompiledModel,
        rtol: f64,
        atol: PyAtol<'_>,
        sens_atol_factor: f64,
        options: Option<PySolverOptions>,
        store_yp: bool,
        sensitivity_error_control: bool,
    ) -> BindingResult<Self> {
        let compiled = Arc::clone(&model.compiled);
        let atol_vec = atol.into_vec(compiled.n_states());
        let options = options.map_or_else(SolverOptions::default, SolverOptions::from);

        let config = core_solve::SolverConfig {
            rtol,
            atol: atol_vec,
            sens_atol_factor,
            sens_error_control: sensitivity_error_control,
            store_yp,
            options,
        };
        let prepared = core_solve::PreparedSolver::new(compiled, config)?;

        Ok(Self { inner: prepared })
    }

    /// Solve the model over the given time span.
    ///
    /// A `t_stop` not also in `t_eval` is integrated through; `y0_sens` is the
    /// flattened, column-major `dy0/dp` seed.
    #[pyo3(signature = (t_eval, t_stop, y0, inputs, *, outputs=false, sensitivities=false, y0_sens=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &self,
        py: Python<'_>,
        t_eval: RealVector<'_>,
        t_stop: RealVector<'_>,
        y0: RealVector<'_>,
        inputs: RealVector<'_>,
        outputs: bool,
        sensitivities: bool,
        y0_sens: Option<RealVector<'_>>,
    ) -> BindingResult<SolveOutcome> {
        let (t_eval, t_stop) = (t_eval.values(), t_stop.values());
        let (y0, inputs) = (y0.values(), inputs.values());
        if y0_sens.is_some() && !sensitivities {
            return Err(seed_without_sensitivities());
        }
        let seed = y0_sens.as_ref().map(RealVector::values).unwrap_or_default();
        // The solve runs on this thread, polling between steps.
        let watch = SignalWatch::new(py, Polling::BetweenSteps)?;
        let request =
            solve_request(&t_eval, &t_stop, outputs, sensitivities).with_interrupt(&watch);
        let set = core_solve::InputSet::new(&y0, &inputs).with_sens_seed(&seed);

        let inner = &self.inner;
        let outcome = py.detach(|| inner.solve(request, set));
        watch.finish()?;
        Ok(SolveOutcome::new(py, outcome?)?)
    }

    /// Solve every input set in `y0`/`inputs`, `num_threads` at a time.
    ///
    /// Arrays hold one row per set, in any memory order; returns one result per row, or
    /// the unraised exception for a failed set.
    #[pyo3(signature = (t_eval, t_stop, y0, inputs, num_threads, *, outputs=false, sensitivities=false, y0_sens=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve_batch(
        &self,
        py: Python<'_>,
        t_eval: RealVector<'_>,
        t_stop: RealVector<'_>,
        y0: RealMatrix<'_>,
        inputs: RealMatrix<'_>,
        num_threads: usize,
        outputs: bool,
        sensitivities: bool,
        y0_sens: Option<RealMatrix<'_>>,
    ) -> BindingResult<Vec<Py<PyAny>>> {
        check_num_threads(num_threads)?;
        if y0_sens.is_some() && !sensitivities {
            return Err(seed_without_sensitivities());
        }
        let (t_eval, t_stop) = (t_eval.values(), t_stop.values());
        let watch = SignalWatch::new(py, Polling::BetweenWaits)?;
        let request =
            solve_request(&t_eval, &t_stop, outputs, sensitivities).with_interrupt(&watch);
        let (y0_values, inputs_values) = (y0.rows(), inputs.rows());
        let y0_rows = rows(&y0_values, y0.shape());
        let inputs_rows = rows(&inputs_values, inputs.shape());
        let seed_values = y0_sens.as_ref().map(RealMatrix::rows);
        let seed_rows = match (&y0_sens, &seed_values) {
            (Some(seeds), Some(values)) => rows(values, seeds.shape()),
            _ => vec![&[][..]; y0_rows.len()],
        };
        let seeds_given = y0_sens.is_some().then_some(seed_rows.len());
        check_batch_widths(y0_rows.len(), inputs_rows.len(), seeds_given)?;
        let sets: Vec<core_solve::InputSet<'_>> = y0_rows
            .iter()
            .zip(&inputs_rows)
            .zip(&seed_rows)
            .map(|((y0, inputs), seed)| core_solve::InputSet::new(y0, inputs).with_sens_seed(seed))
            .collect();

        let inner = &self.inner;
        let outcomes = py.detach(|| {
            let pool = pool_for(num_threads)?;
            watch
                .run_on(&pool, || inner.solve_batch(request, &sets))
                .ok_or_else(worker_lost)
        })?;
        watch.finish()?;
        Ok(batch_entries(py, outcomes)?)
    }
}

/// Refuse batch arguments that disagree on how many input sets there are.
fn check_batch_widths(y0: usize, inputs: usize, y0_sens: Option<usize>) -> PyResult<()> {
    if y0 != inputs {
        return Err(InvalidInputError::new_err(format!(
            "a batch needs one entry per input set, but got {y0} initial state(s) and {inputs} \
             input vector(s)"
        )));
    }
    if let Some(got) = y0_sens
        && got != y0
    {
        return Err(InvalidInputError::new_err(format!(
            "a batch of {y0} input set(s) needs {y0} dy0/dp seed(s), but got {got}"
        )));
    }
    Ok(())
}

/// Refuse `num_threads = 0`, which a rayon pool would read as one worker per CPU.
fn check_num_threads(num_threads: usize) -> PyResult<()> {
    if num_threads == 0 {
        return Err(InvalidInputError::new_err(
            "num_threads must be at least 1, got 0",
        ));
    }
    Ok(())
}

fn seed_without_sensitivities() -> BindingError {
    InvalidInputError::new_err("y0_sens was given but sensitivities=False").into()
}

/// Build the shared half of a solve from the arguments Python sent.
const fn solve_request<'a>(
    t_eval: &'a [f64],
    t_stop: &'a [f64],
    outputs: bool,
    sensitivities: bool,
) -> core_solve::SolveRequest<'a> {
    core_solve::SolveRequest {
        t_eval,
        t_stop,
        outputs,
        sensitivities,
        interrupt: None,
    }
}

/// The error for a pool job that ended without a result, which only a panic can cause.
fn worker_lost() -> PyErr {
    IntegrationError::new_err("the solve's worker stopped without a result")
}

/// One slice per input set of `values`, a `(n_sets, width)` matrix's rows end to end.
fn rows(values: &[f64], (n_sets, width): (usize, usize)) -> Vec<&[f64]> {
    (0..n_sets)
        .map(|i| &values[i * width..(i + 1) * width])
        .collect()
}

/// Convert per-set core outcomes into the Python list `solve_batch` returns.
fn batch_entries(
    py: Python<'_>,
    outcomes: Vec<Result<core_solve::SolveOutcome, CoreError>>,
) -> PyResult<Vec<Py<PyAny>>> {
    outcomes
        .into_iter()
        .map(|outcome| match outcome {
            Ok(value) => Ok(Py::new(py, SolveOutcome::new(py, value)?)?.into_any()),
            Err(error) => Ok(PyErr::from(BindingError::from(error))
                .into_value(py)
                .into_any()),
        })
        .collect()
}
