//! Problem setup and the solve loop.
//!
//! [`PreparedSolver`] holds everything reusable about a model; each solve builds its own
//! workspace, problem and diffsol instance, keeping the handle `Send + Sync`.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use diffsol::error::OdeSolverError;
use diffsol::matrix::sparse_faer::FaerSparseMat;
use diffsol::ode_solver::OdeSolverStatistics;
use diffsol::vector::faer_serial::FaerVec;
use diffsol::{
    AugmentedOdeSolverMethod, BacktrackingLineSearch, DiffsolError, FaerContext, FaerSparseLU,
    InitialConditionSolverOptions, NewtonNonlinearSolver, NoLineSearch, NonLinearOp, OdeBuilder,
    OdeEquations, OdeSolverConfig, OdeSolverMethod, OdeSolverProblem, OdeSolverState,
    OdeSolverStopReason, Op, SensEquations, StateRef, StateRefMut, Vector, scale,
};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::lu::{
    LuRef, LuSymbolicParams, NumericLu, SymbolicLu, factorize_symbolic_lu,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMat};
use faer::{Conj, Mat, MatMut, Par, Spec};

use super::equations::Equations;
use super::options::SolverOptions;
use super::{FaerSparsity, lane, lane_mut, lanes, lanes_mut};
use crate::error::CoreError;
use crate::jacobian::CscPattern;
use crate::model::CompiledModel;
use crate::node::CsrData;
use crate::params::ParamBinding;

/// Sparse LU used by every Newton iteration.
type SparseLu = FaerSparseLU<f64>;

/// The parallelism of every sparse LU a solve runs, and through diffsol's context of its sparse
/// and dense products: serial, and explicit rather than faer's global setting, which a host may
/// disable.
const LU_PAR: Par = Par::Seq;

/// Default multiplier on `atol` for the sensitivity `atol` floor.
///
/// 1.0 matches IDAS's `IDASensEEtolerances`: `atol / |p_j|`, with `sens_rtol = rtol`.
pub const DEFAULT_SENS_ATOL_FACTOR: f64 = 1.0;

/// Solver statistics from a BDF solve.
#[derive(Debug, Clone, Default)]
pub struct SolverStatistics {
    /// diffsol's step, Newton and linear-solver counters.
    pub solver: OdeSolverStatistics,
    /// Time spent building this solve's workspace, `Equations` and problem.
    pub problem_setup_time_secs: f64,
    /// Time spent computing consistent initial conditions.
    pub ic_time_secs: f64,
    /// Time spent building the BDF solver around the consistent initial state.
    pub solver_setup_time_secs: f64,
    /// Wall-clock time for the whole solve, setup and initial conditions included.
    pub integration_time_secs: f64,
}

/// Seconds since `mark`, moving `mark` to now.
fn lap(mark: &mut Instant) -> f64 {
    let now = Instant::now();
    let secs = now.duration_since(*mark).as_secs_f64();
    *mark = now;
    secs
}

/// How a solve ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Termination {
    Completed,
    /// A root stopped the solve at time `t`; `index` is the element of the concatenated
    /// event vector that crossed zero, in registration order.
    Event {
        t: f64,
        index: usize,
    },
}

impl Termination {
    /// The flag the solver boundary carries: `0` completed, `1` event root.
    pub const fn as_flag(self) -> i32 {
        match self {
            Self::Completed => 0,
            Self::Event { .. } => 1,
        }
    }

    pub const fn event_time(self) -> Option<f64> {
        match self {
            Self::Completed => None,
            Self::Event { t, .. } => Some(t),
        }
    }

    /// The registration index of the event whose root ended the solve.
    pub const fn event_index(self) -> Option<usize> {
        match self {
            Self::Completed => None,
            Self::Event { index, .. } => Some(index),
        }
    }
}

/// What one solve returns, whichever payloads were asked for.
///
/// On an event root, `t` ends at the root time rather than the last requested point.
#[derive(Debug)]
pub struct SolveOutcome {
    /// Output times, one per trajectory column.
    pub t: Vec<f64>,
    /// Flat column-major trajectory: `y[i + j * n_rows]` is row `i` at time `j`.
    /// Rows are states, or output variables when [`SolveRequest::outputs`] is set.
    pub y: Vec<f64>,
    /// Rows in `y`, and in each sensitivity block.
    pub n_rows: usize,
    /// Row time derivatives in `y`'s layout: only on a state trajectory with
    /// [`SolverConfig::store_yp`] set.
    pub yp: Option<Vec<f64>>,
    /// One block per sensitivity parameter in `y`'s layout and request order.
    /// On an outputs request each block is the full `dg/dp + dg/dy · y_s`.
    pub sensitivities: Option<Vec<Vec<f64>>>,
    /// The full state at a root, or at the end on an outputs request; never an outputs row.
    pub y_event: Option<Vec<f64>>,
    pub termination: Termination,
    /// The state after the initial-condition solve, consistent even if `y0` was a guess.
    pub y_start: Vec<f64>,
    /// State sensitivities at `y_start`, one `n_states` block per sensitivity parameter.
    pub y_start_sens: Option<Vec<Vec<f64>>>,
    /// State sensitivities at `y_event`, laid out as `y_start_sens`.
    pub y_event_sens: Option<Vec<Vec<f64>>>,
    pub statistics: SolverStatistics,
}

/// Copy every lane of a batched sensitivity vector, one block per parameter.
fn sens_blocks(s: &FaerVec<f64>) -> Vec<Vec<f64>> {
    lanes(s).map(<[f64]>::to_vec).collect()
}

/// Asks a running solve to stop; a solve polls it before every integration step.
///
/// A solve that sees it set returns [`CoreError::Interrupted`], so in a batch every set
/// still running stops too.
pub trait Interrupt: Sync + std::fmt::Debug {
    fn interrupted(&self) -> bool;
}

impl Interrupt for AtomicBool {
    fn interrupted(&self) -> bool {
        self.load(Ordering::Relaxed)
    }
}

/// What to integrate over and which payloads to report.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct SolveRequest<'a> {
    pub t_eval: &'a [f64],
    /// Discontinuity times the integrator lands on and restarts from.
    /// Entries not also in `t_eval` are integrated through.
    pub t_stop: &'a [f64],
    /// Report the model's output variables instead of the full state.
    pub outputs: bool,
    /// Solve the forward-sensitivity system, seeded per set by [`InputSet::y0_sens`].
    pub sensitivities: bool,
    /// Polled before every step; the solve stops once it reads as interrupted.
    pub interrupt: Option<&'a dyn Interrupt>,
}

impl<'a> SolveRequest<'a> {
    /// A state-trajectory request over `t_eval`: no stop times, no sensitivities.
    pub const fn new(t_eval: &'a [f64]) -> Self {
        Self {
            t_eval,
            t_stop: &[],
            outputs: false,
            sensitivities: false,
            interrupt: None,
        }
    }

    /// Land on, and restart from, each `t_stop` also in `t_eval`; the rest are integrated through.
    pub const fn with_stop_times(mut self, t_stop: &'a [f64]) -> Self {
        self.t_stop = t_stop;
        self
    }

    /// Report output-variable rows rather than states.
    pub const fn with_outputs(mut self) -> Self {
        self.outputs = true;
        self
    }

    /// Solve the forward-sensitivity system alongside the trajectory.
    pub const fn with_sensitivities(mut self) -> Self {
        self.sensitivities = true;
        self
    }

    /// Stop with [`CoreError::Interrupted`] once `interrupt` reads as interrupted.
    pub const fn with_interrupt(mut self, interrupt: &'a dyn Interrupt) -> Self {
        self.interrupt = Some(interrupt);
        self
    }
}

/// One input set of a solve: where the state starts and what the parameters are.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct InputSet<'a> {
    pub y0: &'a [f64],
    /// Flat input-parameter vector.
    pub inputs: &'a [f64],
    /// `dy0/dp`, column-major `n_states x k` over the sensitivity subset; empty is zero.
    pub y0_sens: &'a [f64],
}

impl<'a> InputSet<'a> {
    /// An input set carrying the all-zero `dy0/dp` seed.
    pub const fn new(y0: &'a [f64], inputs: &'a [f64]) -> Self {
        Self {
            y0,
            inputs,
            y0_sens: &[],
        }
    }

    /// Seed the sensitivity system with `y0_sens` rather than with zeros.
    pub const fn with_sens_seed(mut self, y0_sens: &'a [f64]) -> Self {
        self.y0_sens = y0_sens;
        self
    }
}

/// Tolerances and settings a [`PreparedSolver`] applies to every solve.
///
/// [`PreparedSolver::new`] validates them all at once.
#[derive(Clone, Debug)]
pub struct SolverConfig {
    pub rtol: f64,
    /// One absolute tolerance per state.
    pub atol: Vec<f64>,
    /// Multiplier on `atol` for the sensitivity tolerance floor, read only under
    /// `sens_error_control`.
    pub sens_atol_factor: f64,
    /// Puts the sensitivities under error control, as IDAS's `IDASetSensErrCon` does.
    ///
    /// Off by default, as in diffsol and IDAKLU: the steps then follow the states alone.
    pub sens_error_control: bool,
    /// Store state time derivatives (`yp`) alongside `y` on state-trajectory paths.
    ///
    /// Doubles trajectory memory, so it is opt-in.
    pub store_yp: bool,
    /// Integrator tuning applied to every problem.
    pub options: SolverOptions,
}

impl SolverConfig {
    /// `rtol` and one `atol` per state, with every other setting at its default.
    pub fn new(rtol: f64, atol: &[f64]) -> Self {
        Self {
            rtol,
            atol: atol.to_vec(),
            sens_atol_factor: DEFAULT_SENS_ATOL_FACTOR,
            sens_error_control: false,
            store_yp: false,
            options: SolverOptions::default(),
        }
    }

    /// Refuse what IDAS refuses, and an `atol` that is not `n_states` long.
    fn validate(&self, n_states: usize) -> Result<(), CoreError> {
        if self.atol.len() != n_states {
            return Err(CoreError::AtolLength {
                got: self.atol.len(),
                expected: n_states,
            });
        }
        validate_tolerances(self.rtol, &self.atol)?;
        let factor = self.sens_atol_factor;
        if !factor.is_finite() || factor <= 0.0 {
            return Err(CoreError::SensAtolFactor { got: factor });
        }
        self.options.validate()
    }
}

/// Prepare-once/execute-many handle for repeated solves of the same model.
///
/// Holds no per-solve mutable state, so it is `Send + Sync`.
pub struct PreparedSolver {
    compiled: Arc<CompiledModel>,
    config: SolverConfig,
    /// How a pure ODE reads `dy/dt` off `f`; `None` on a DAE, or for a non-diagonal `M` that
    /// cannot be factored.
    ode_mass: Option<OdeMass>,
    /// `g_v`'s layout, on a DAE that stores `yp`.
    algebraic_block: Option<AlgebraicJacobianBlock>,
    jac_sparsity: FaerSparsity,
    mass_sparsity: FaerSparsity,
    /// M's values in `mass_sparsity` order.
    mass_csc_values: Vec<f64>,
    /// The configured sensitivity subset.
    sens_binding: ParamBinding,
}

impl std::fmt::Debug for PreparedSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedSolver")
            .field("n_states", &self.compiled.n_states())
            .field("input_width", &self.compiled.input_width())
            .field("n_events", &self.compiled.n_events())
            .field("n_outputs", &self.compiled.total_output_len())
            .finish_non_exhaustive()
    }
}

impl PreparedSolver {
    /// Build a prepared problem from a compiled model and the settings every solve applies.
    pub fn new(
        model: impl Into<Arc<CompiledModel>>,
        config: SolverConfig,
    ) -> Result<Self, CoreError> {
        let compiled = model.into();
        config.validate(compiled.n_states())?;
        if compiled.events_read_y_dot().contains(&true) {
            return Err(CoreError::EventStateDotRead);
        }

        let mass = compiled.mass_matrix();
        validate_mass(mass)?;
        let (mass_sparsity, mass_csc_values) = mass.to_faer_csc();
        let state_kinds = compiled.state_kinds();
        let is_dae = state_kinds.n_algebraic() > 0;
        let ode_mass = (!is_dae)
            .then(|| OdeMass::new(mass, &mass_sparsity, &mass_csc_values))
            .flatten();
        let algebraic_block = (config.store_yp && is_dae)
            .then(|| {
                AlgebraicJacobianBlock::new(compiled.csc_sparsity(), state_kinds.algebraic_mask())
            })
            .flatten();
        let sens_binding =
            ParamBinding::sensitivities(compiled.params(), compiled.sens_param_indices());

        Ok(Self {
            jac_sparsity: compiled.csc_sparsity().into(),
            compiled,
            config,
            ode_mass,
            algebraic_block,
            mass_sparsity,
            mass_csc_values,
            sens_binding,
        })
    }

    pub(super) fn compiled(&self) -> &CompiledModel {
        &self.compiled
    }

    /// The merged Jacobian's pattern, as diffsol takes it.
    pub(super) const fn jac_sparsity(&self) -> &FaerSparsity {
        &self.jac_sparsity
    }

    /// M's pattern, as diffsol takes it.
    pub(super) const fn mass_sparsity(&self) -> &FaerSparsity {
        &self.mass_sparsity
    }

    /// M's values in [`Self::mass_sparsity`] order.
    pub(super) fn mass_csc_values(&self) -> &[f64] {
        &self.mass_csc_values
    }

    fn n_states(&self) -> usize {
        self.compiled.n_states()
    }

    fn n_outputs(&self) -> usize {
        self.compiled.total_output_len()
    }

    fn build_eqn(&self, set: InputSet<'_>, binding: ParamBinding) -> Equations<'_> {
        let mut context = FaerContext::default();
        context.par = LU_PAR;
        Equations {
            prepared: self,
            workspace: RefCell::new(self.compiled.create_workspace()),
            inputs: set.inputs.to_vec(),
            binding,
            y0: set.y0.to_vec(),
            y0_sens: set.y0_sens.to_vec(),
            context,
        }
    }

    /// One solve's equations, built as a solve with sensitivities builds them.
    #[cfg(test)]
    pub(crate) fn test_equations(&self, set: InputSet<'_>) -> Equations<'_> {
        self.build_eqn(set, self.sens_binding.clone())
    }

    /// One solve's diffsol problem, owning its workspace.
    ///
    /// With `sensitivities`, diffsol's parameter vector is the sensitivity subset, under error
    /// control and scaled by `|p_j|` with [`SolverConfig::sens_error_control`]. Without, it is
    /// empty and the `dy0/dp` seed is dropped.
    fn build_problem(
        &self,
        set: InputSet<'_>,
        t0: f64,
        sensitivities: bool,
    ) -> Result<OdeSolverProblem<Equations<'_>>, CoreError> {
        let (set, binding) = if sensitivities {
            (set, self.sens_binding.clone())
        } else {
            (InputSet::new(set.y0, set.inputs), ParamBinding::default())
        };
        let mut p = vec![0.0; binding.len()];
        binding.gather_from(set.inputs, &mut p);
        let eqn = self.build_eqn(set, binding);
        let mut builder = OdeBuilder::<FaerSparseMat<f64>>::new()
            .rtol(self.config.rtol)
            .atol(self.config.atol.clone());
        if sensitivities && self.config.sens_error_control {
            // param_scales plays the role of IDAS's pbar.
            builder = builder
                .sens_rtol(self.config.rtol)
                .sens_atol(self.sens_atol())
                .param_scales(Self::param_scales(&p));
        }
        Ok(self
            .config
            .options
            .apply(builder.t0(t0).p(p).build_from_eqn(eqn)?))
    }

    /// Per-state sensitivity absolute tolerance.
    fn sens_atol(&self) -> Vec<f64> {
        self.config
            .atol
            .iter()
            .map(|a| a * self.config.sens_atol_factor)
            .collect()
    }

    /// Per-parameter scales `|p_j|` for the sensitivity absolute tolerances.
    ///
    /// `sens_inputs` is the length-`k` sensitivity subset, not the packed inputs; zero
    /// or non-finite values fall back to 1.0, since diffsol rejects them.
    fn param_scales(sens_inputs: &[f64]) -> Vec<f64> {
        sens_inputs
            .iter()
            .map(|v| {
                if v.is_finite() && *v != 0.0 {
                    v.abs()
                } else {
                    1.0
                }
            })
            .collect()
    }

    /// Validate caller-supplied solve arguments against the model dimensions.
    fn validate_args(&self, y0: &[f64], inputs: &[f64]) -> Result<(), CoreError> {
        if y0.len() != self.n_states() {
            return Err(CoreError::Y0Length {
                got: y0.len(),
                expected: self.n_states(),
            });
        }
        let width = self.compiled.input_width().get();
        if inputs.len() != width {
            return Err(CoreError::InputsLength {
                got: inputs.len(),
                expected: width,
            });
        }
        Ok(())
    }

    fn validate_has_outputs(&self) -> Result<(), CoreError> {
        if self.n_outputs() == 0 {
            return Err(CoreError::NoOutputVariables);
        }
        Ok(())
    }

    /// Refuse sensitivities on a model compiled without any, or a `dy0/dp` seed that is neither
    /// empty nor column-major `n_states x k`.
    fn validate_sensitivities(&self, y0_sens: &[f64]) -> Result<(), CoreError> {
        if self.sens_binding.is_empty() {
            return Err(CoreError::NoSensitivityParams);
        }
        let expected = self.n_states() * self.sens_binding.len();
        if y0_sens.is_empty() || y0_sens.len() == expected {
            return Ok(());
        }
        Err(CoreError::Y0SensLength {
            got: y0_sens.len(),
            expected,
        })
    }

    /// Integrate the model, returning whichever payloads `request` asked for.
    ///
    /// A panic inside diffsol or faer, such as a structurally singular matrix failing to
    /// factorise (diffsol#479), returns [`CoreError::SolverPanic`] rather than unwinding into
    /// the caller.
    pub fn solve(
        &self,
        request: SolveRequest<'_>,
        set: InputSet<'_>,
    ) -> Result<SolveOutcome, CoreError> {
        // Unwind safe: `self` is immutable, and the solve drops every workspace it built.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.solve_unguarded(request, set)
        }))
        .unwrap_or_else(|payload| Err(CoreError::SolverPanic(panic_message(payload.as_ref()))))
    }

    fn solve_unguarded(
        &self,
        request: SolveRequest<'_>,
        set: InputSet<'_>,
    ) -> Result<SolveOutcome, CoreError> {
        if interrupted(request.interrupt) {
            return Err(CoreError::Interrupted);
        }
        let times = TimePlan::new(request.t_eval, request.t_stop)?;
        self.validate_args(set.y0, set.inputs)?;
        if request.sensitivities {
            self.validate_sensitivities(set.y0_sens)?;
        }
        if request.outputs {
            self.validate_has_outputs()?;
        }

        let started = Instant::now();
        let mut mark = started;
        let mut statistics = SolverStatistics::default();
        let sensitivities = request.sensitivities;
        let problem = self.build_problem(set, times.t0(), sensitivities)?;
        statistics.problem_setup_time_secs = lap(&mut mark);
        let mut state = if sensitivities {
            problem.bdf_state_sens::<SparseLu>()?
        } else {
            problem.bdf_state::<SparseLu>()?
        };
        self.seed_ode_slopes(&problem, &mut state.as_mut(), sensitivities);
        statistics.ic_time_secs = lap(&mut mark);
        let mut restarter = BreakpointRestarter::new(&problem.ic_options);
        let outcome = if sensitivities {
            let solver = problem.bdf_solver_sens::<SparseLu>(state)?;
            statistics.solver_setup_time_secs = lap(&mut mark);
            integrate(solver, request, times, statistics, |solver, t_next| {
                restarter.restart_sens(solver, t_next)
            })
        } else {
            let solver = problem.bdf_solver::<SparseLu>(state)?;
            statistics.solver_setup_time_secs = lap(&mut mark);
            integrate(solver, request, times, statistics, |solver, t_next| {
                restarter.restart(solver, t_next)
            })
        };
        let mut outcome = outcome?;
        outcome.statistics.integration_time_secs = started.elapsed().as_secs_f64();
        Ok(outcome)
    }

    /// Divide a pure ODE's first `dy`, and `ds` with `sensitivities`, by a non-identity `M`,
    /// then pick the first step from them.
    ///
    /// diffsol seeds an ODE's `dy` with `f` and its `ds` with `f_y s + f_p`, never solving
    /// against `M` (diffsol#480).
    fn seed_ode_slopes(
        &self,
        problem: &OdeSolverProblem<Equations<'_>>,
        state: &mut StateRefMut<'_, FaerVec<f64>>,
        sensitivities: bool,
    ) {
        let Some(mass) = self.ode_mass.as_ref() else {
            return;
        };
        if matches!(mass, OdeMass::Identity) {
            return;
        }
        mass.solve_lanes_in_place(state.dy);
        if sensitivities {
            mass.solve_lanes_in_place(state.ds);
        }
        reset_step_size(problem, state);
    }
}

/// Reads each output column off the solver and files its rows and sensitivities.
struct Recorder<'p> {
    /// The solve's model, workspace and inputs.
    eqn: &'p Equations<'p>,
    /// The state after the initial-condition solve.
    y_start: Vec<f64>,
    /// The time of the last column filed.
    last_time: Option<f64>,
    /// The column being read: the state, and `dy` when the trajectory stores `yp`.
    y: FaerVec<f64>,
    dy: Option<FaerVec<f64>>,
    /// `(t, dy)` made consistent for the column at `t` that starts a segment.
    held_dy: Option<(f64, Vec<f64>)>,
    rows: Rows,
    sens: Option<SensColumns>,
}

/// Where a solve files its rows.
enum Rows {
    /// Straight into a state trajectory.
    States(DenseTrajectory),
    /// Staged for batched evaluation into an outputs trajectory.
    Outputs(OutputBatchWindow),
}

/// The sensitivity half of a solve's columns.
struct SensColumns {
    /// `S` as read for the current column, one lane per parameter.
    lanes: FaerVec<f64>,
    /// One block per parameter in the trajectory's layout.
    blocks: Vec<Vec<f64>>,
    /// `S` at the start, one `n_states` block per parameter.
    start: Vec<Vec<f64>>,
    /// Projects `S` onto the output rows, on an outputs request.
    outputs: Option<OutputSensBuffers>,
}

impl SensColumns {
    /// File the sensitivities of the column at `(t, y)`, read into `self.lanes`.
    fn push(&mut self, eqn: &Equations<'_>, t: f64, y: &[f64]) {
        if let Some(outputs) = &mut self.outputs {
            outputs.project(eqn, t, y, &self.lanes);
            for (block, column) in self.blocks.iter_mut().zip(outputs.sens_columns()) {
                block.extend_from_slice(column);
            }
        } else {
            for (block, lane) in self.blocks.iter_mut().zip(lanes(&self.lanes)) {
                block.extend_from_slice(lane);
            }
        }
    }
}

impl<'p> Recorder<'p> {
    /// A recorder for `n_points` columns of states, or of outputs when `with_output`, whose
    /// solver starts at `start`.
    fn new(
        eqn: &'p Equations<'p>,
        n_points: usize,
        with_output: bool,
        sensitivities: bool,
        start: &StateRef<'_, FaerVec<f64>>,
    ) -> Self {
        let prepared = eqn.prepared;
        // Output mode never stores yp: its trajectory holds outputs, not states.
        let store_yp = prepared.config.store_yp && !with_output;
        let n_rows = if with_output {
            prepared.n_outputs()
        } else {
            prepared.n_states()
        };
        let trajectory = DenseTrajectory::with_capacity(n_rows, n_points, store_yp);
        let n_params = prepared.sens_binding.len();
        let sens = sensitivities.then(|| SensColumns {
            lanes: start.s.clone(),
            // One reservation per block: `vec![v; n]` would clone away all but one.
            blocks: (0..n_params)
                .map(|_| Vec::with_capacity(n_rows * n_points))
                .collect(),
            start: sens_blocks(start.s),
            outputs: with_output.then(|| OutputSensBuffers::new(prepared, n_params)),
        });
        let dy = store_yp.then(|| start.dy.clone());
        let rows = if with_output {
            Rows::Outputs(OutputBatchWindow::new(prepared.n_states(), trajectory))
        } else {
            Rows::States(trajectory)
        };
        Self {
            eqn,
            y_start: lane(start.y).to_vec(),
            last_time: None,
            y: start.y.clone(),
            dy,
            held_dy: None,
            rows,
            sens,
        }
    }

    /// Hold the consistent derivative for a segment starting at `t`, if the solver sits on it.
    fn begin(&mut self, state: &StateRef<'_, FaerVec<f64>>, t: f64) {
        // The solver then sits exactly at `t`: a restart crosses onto it by the same test.
        self.held_dy = if self.dy.is_some() && within_round_off(state.t, t) {
            consistent_dy(self.eqn, state).map(|dy| (t, dy))
        } else {
            None
        };
    }

    /// Read one column off `solver` and file it.
    fn record<'a, S: OdeSolverMethod<'a, Equations<'a>>>(
        &mut self,
        solver: &S,
        column: ColumnSource,
    ) -> Result<(), CoreError> {
        let sens = self.sens.as_mut().map(|sens| &mut sens.lanes);
        let t = match column {
            ColumnSource::Interpolated(t) => {
                solver.interpolate_inplace(t, &mut self.y)?;
                if let Some(s) = sens {
                    solver.interpolate_sens_inplace(t, s)?;
                }
                if let Some(dy) = self.dy.as_mut() {
                    solver.interpolate_dy_inplace(t, dy)?;
                }
                t
            },
            // The state sits at, or within round-off of, this column, past interpolation's reach.
            ColumnSource::CurrentState(t) => {
                let state = solver.state();
                self.y.copy_from(state.y);
                if let Some(s) = sens {
                    s.copy_from(state.s);
                }
                if let Some(dy) = self.dy.as_mut() {
                    dy.copy_from(state.dy);
                }
                t
            },
        };
        #[expect(
            clippy::float_cmp,
            reason = "the column is read at exactly the held time"
        )]
        if let (Some(dy), Some((_, held))) = (
            self.dy.as_mut(),
            self.held_dy.take_if(|(t_held, _)| *t_held == t),
        ) {
            lane_mut(dy).copy_from_slice(&held);
        }

        let y = lane(&self.y);
        match &mut self.rows {
            Rows::States(trajectory) => trajectory.push_column(t, y, self.dy.as_ref().map(lane)),
            Rows::Outputs(window) => window.push(self.eqn, t, y),
        }
        if let Some(sens) = &mut self.sens {
            sens.push(self.eqn, t, y);
        }
        self.last_time = Some(t);
        Ok(())
    }

    /// Package every filed column as the outcome of a solve that ended as `termination` says.
    ///
    /// `end` is the solver's final state, wound back to the root on an event.
    fn finish(
        self,
        termination: Termination,
        end: &StateRef<'_, FaerVec<f64>>,
        statistics: SolverStatistics,
    ) -> SolveOutcome {
        let (trajectory, rows_are_outputs) = match self.rows {
            Rows::States(trajectory) => (trajectory, false),
            Rows::Outputs(window) => (window.finish(self.eqn), true),
        };
        // The full state where the trajectory ends: at a root, and on outputs, where it is the
        // caller's only state.
        let at_root = matches!(termination, Termination::Event { .. });
        let y_event = (at_root || rows_are_outputs).then(|| lane(end.y).to_vec());
        let (sensitivities, y_start_sens, y_event_sens) = match self.sens {
            // Read where y_event was, so the two describe the same point.
            Some(sens) => (
                Some(sens.blocks),
                Some(sens.start),
                y_event.is_some().then(|| sens_blocks(end.s)),
            ),
            None => (None, None, None),
        };
        SolveOutcome {
            t: trajectory.t,
            y: trajectory.y,
            n_rows: trajectory.n_rows,
            yp: trajectory.yp,
            sensitivities,
            y_event,
            termination,
            y_start: self.y_start,
            y_start_sens,
            y_event_sens,
            statistics,
        }
    }
}

/// Interpolation points staged before one batched output evaluation.
const OUTPUT_BATCH_LANES: usize = 128;

/// Staging buffer for the batched output-variable path, filling an outputs trajectory.
struct OutputBatchWindow {
    staged_t: Vec<f64>,
    /// `(n_states, k)` F-contiguous staged states.
    staged_y: Vec<f64>,
    /// `(n_rows, k)` F-contiguous per-window results.
    window_out: Vec<f64>,
    trajectory: DenseTrajectory,
}

impl OutputBatchWindow {
    fn new(n_states: usize, trajectory: DenseTrajectory) -> Self {
        Self {
            staged_t: Vec::with_capacity(OUTPUT_BATCH_LANES),
            staged_y: Vec::with_capacity(n_states * OUTPUT_BATCH_LANES),
            window_out: vec![0.0; trajectory.n_rows * OUTPUT_BATCH_LANES],
            trajectory,
        }
    }

    /// Stage the state `y`, all `n_states` of it, at `t`; evaluates the window once it is full.
    fn push(&mut self, eqn: &Equations<'_>, t: f64, y: &[f64]) {
        self.staged_t.push(t);
        self.staged_y.extend_from_slice(y);
        if self.staged_t.len() == OUTPUT_BATCH_LANES {
            self.flush(eqn);
        }
    }

    fn flush(&mut self, eqn: &Equations<'_>) {
        let k = self.staged_t.len();
        if k == 0 {
            return;
        }
        let window_out = &mut self.window_out[..self.trajectory.n_rows * k];
        let ws = &mut eqn.workspace.borrow_mut();
        let (t, y) = (&self.staged_t, &self.staged_y);
        eqn.compiled()
            .eval_outputs_batch(ws, t, y, &eqn.inputs, window_out);
        self.trajectory.push_columns(&self.staged_t, window_out);
        self.staged_t.clear();
        self.staged_y.clear();
    }

    /// Flush the last, partial window and hand back the filled trajectory.
    fn finish(mut self, eqn: &Equations<'_>) -> DenseTrajectory {
        self.flush(eqn);
        self.trajectory
    }
}

/// Buffers projecting state sensitivities onto the outputs: `dg/dp + dg/dy · S`.
struct OutputSensBuffers {
    n_outputs: usize,
    /// `S` gathered from its lanes, `n_states x k` column-major.
    state_sens: Vec<f64>,
    /// `dg/dp + dg/dy · S`, `n_outputs x k` column-major.
    output_sens: Vec<f64>,
}

impl OutputSensBuffers {
    fn new(prepared: &PreparedSolver, n_params: usize) -> Self {
        let n_outputs = prepared.n_outputs();
        Self {
            n_outputs,
            state_sens: vec![0.0; prepared.n_states() * n_params],
            output_sens: vec![0.0; n_outputs * n_params],
        }
    }

    /// Project `S`, held in `sens_lanes`, onto the outputs at `(t, y)`.
    fn project(&mut self, eqn: &Equations<'_>, t: f64, y: &[f64], sens_lanes: &FaerVec<f64>) {
        for (block, lane) in self
            .state_sens
            .chunks_exact_mut(y.len())
            .zip(lanes(sens_lanes))
        {
            block.copy_from_slice(lane);
        }
        let ws = &mut eqn.workspace.borrow_mut();
        let (state_sens, output_sens) = (&self.state_sens, &mut self.output_sens);
        eqn.compiled()
            .output_sens_project(ws, t, y, &eqn.inputs, state_sens, output_sens);
    }

    /// The sensitivity columns from the last [`Self::project`], one per parameter.
    fn sens_columns(&self) -> std::slice::ChunksExact<'_, f64> {
        self.output_sens.chunks_exact(self.n_outputs)
    }
}

/// The message a panic was raised with, or a placeholder for a non-string payload.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic with a non-string payload".to_owned())
}

/// Reject what IDAS rejects: a non-finite or negative tolerance, or a zero `rtol` and `atol` pair.
///
/// diffsol checks none of these: it takes a negative `atol`, and fails a NaN tolerance or a zero
/// pair only at the first step, as repeated nonlinear-solver failures.
fn validate_tolerances(rtol: f64, atol: &[f64]) -> Result<(), CoreError> {
    let invalid = |value: f64| !value.is_finite() || value < 0.0;
    if invalid(rtol) {
        return Err(CoreError::Tolerance {
            name: "rtol",
            index: None,
            got: rtol,
        });
    }
    let bad_atol = atol
        .iter()
        .position(|&value| invalid(value) || (value == 0.0 && rtol == 0.0));
    bad_atol.map_or(Ok(()), |index| {
        Err(CoreError::Tolerance {
            name: "atol",
            index: Some(index),
            got: atol[index],
        })
    })
}

/// Reject an `M` with a non-zero in the row or column of a state whose diagonal is zero.
///
/// diffsol takes a zero-diagonal state as algebraic, and its consistent-state solve reads `M`
/// only between the other states, so it would drop such an entry. Drop this check once diffsol
/// refuses such an `M` itself: <https://github.com/martinjrobins/diffsol/issues/490>.
fn validate_mass(mass: &CsrData) -> Result<(), CoreError> {
    let non_zeros = || {
        (0..mass.shape().rows).flat_map(|row| {
            let entries = mass.indptr()[row]..mass.indptr()[row + 1];
            mass.indices()[entries.clone()]
                .iter()
                .zip(&mass.data()[entries])
                .filter(|&(_, &value)| value != 0.0)
                .map(move |(&col, _)| [row, col])
        })
    };
    let mut differential = vec![false; mass.shape().cols];
    for [row, col] in non_zeros() {
        differential[row] |= row == col;
    }
    let coupled = non_zeros().flatten().find(|&state| !differential[state]);
    coupled.map_or(Ok(()), |state| {
        Err(CoreError::MassNotSemiExplicit { state })
    })
}

/// A sparse LU's factors, applied at [`LU_PAR`].
struct LuFactors {
    symbolic: SymbolicLu<usize>,
    numeric: NumericLu<usize, f64>,
}

impl LuFactors {
    /// Factor `matrix`, or `None` if it is singular.
    fn new(matrix: SparseColMatRef<'_, usize, f64>) -> Option<Self> {
        let symbolic =
            factorize_symbolic_lu(matrix.symbolic(), LuSymbolicParams::default()).ok()?;
        let numeric = factor_numeric(&symbolic, matrix)?;
        Some(Self { symbolic, numeric })
    }

    /// Overwrite `rhs` with `A⁻¹ rhs`.
    fn solve_in_place(&self, rhs: MatMut<'_, f64>) {
        lu_solve_in_place(&self.symbolic, &self.numeric, rhs);
    }
}

/// Factor `matrix`, which has the pattern `symbolic` was built from, or `None` if it is singular.
fn factor_numeric(
    symbolic: &SymbolicLu<usize>,
    matrix: SparseColMatRef<'_, usize, f64>,
) -> Option<NumericLu<usize, f64>> {
    let mut numeric = NumericLu::new();
    let scratch = symbolic.factorize_numeric_lu_scratch::<f64>(LU_PAR, Spec::default());
    let mut scratch = MemBuffer::try_new(scratch).ok()?;
    symbolic
        .factorize_numeric_lu(
            &mut numeric,
            matrix,
            LU_PAR,
            MemStack::new(&mut scratch),
            Spec::default(),
        )
        .ok()?;
    Some(numeric)
}

/// Overwrite `rhs` with `A⁻¹ rhs`, for `A` factored into `symbolic` and `numeric`.
fn lu_solve_in_place(
    symbolic: &SymbolicLu<usize>,
    numeric: &NumericLu<usize, f64>,
    rhs: MatMut<'_, f64>,
) {
    let mut scratch = MemBuffer::new(symbolic.solve_in_place_scratch::<f64>(rhs.ncols(), LU_PAR));
    LuRef::new_unchecked(symbolic, numeric).solve_in_place_with_conj(
        Conj::No,
        rhs,
        LU_PAR,
        MemStack::new(&mut scratch),
    );
}

/// How a pure ODE's `dy/dt` follows from `M dy/dt = f`.
enum OdeMass {
    /// `M` is the identity, so `dy/dt` is `f` itself.
    Identity,
    /// `M` has nothing nonzero off its diagonal.
    Diagonal(Vec<f64>),
    /// `M`'s LU, for an `M` with off-diagonal entries.
    General(Box<LuFactors>),
}

impl OdeMass {
    /// `None` for a non-diagonal `M` that cannot be factored.
    fn new(mass: &CsrData, sparsity: &FaerSparsity, values: &[f64]) -> Option<Self> {
        let identity = |diagonal: &[f64]| diagonal.iter().all(|m| m.to_bits() == 1f64.to_bits());
        let diagonal = mass_diagonal(mass).map(|diagonal| {
            if identity(&diagonal) {
                Self::Identity
            } else {
                Self::Diagonal(diagonal)
            }
        });
        diagonal.or_else(|| {
            let mass = SparseColMatRef::new(sparsity.as_ref(), values);
            LuFactors::new(mass).map(|lu| Self::General(Box::new(lu)))
        })
    }

    /// Overwrite `f` with `M⁻¹ f`.
    fn solve_in_place(&self, f: &mut [f64]) {
        match self {
            Self::Identity => {},
            Self::Diagonal(diagonal) => {
                for (f, m) in f.iter_mut().zip(diagonal) {
                    *f /= m;
                }
            },
            Self::General(lu) => {
                let n = f.len();
                lu.solve_in_place(MatMut::from_column_major_slice_mut(f, n, 1));
            },
        }
    }

    /// Overwrite every lane of `v` with `M⁻¹` times it.
    fn solve_lanes_in_place(&self, v: &mut FaerVec<f64>) {
        for lane in lanes_mut(v) {
            self.solve_in_place(lane);
        }
    }
}

/// M's diagonal, or `None` if any stored nonzero sits off it.
fn mass_diagonal(mass: &CsrData) -> Option<Vec<f64>> {
    let indptr = mass.indptr();
    let mut diagonal = vec![0.0; indptr.len().saturating_sub(1)];
    for (row, entry) in diagonal.iter_mut().enumerate() {
        for k in indptr[row]..indptr[row + 1] {
            if mass.indices()[k] == row {
                *entry = mass.data()[k];
            } else if mass.data()[k] != 0.0 {
                return None;
            }
        }
    }
    Some(diagonal)
}

/// The Jacobian's algebraic block `g_v`, laid out once for every held derivative.
struct AlgebraicJacobianBlock {
    /// The algebraic states, ascending: `g_v`'s rows and columns in order.
    states: Vec<usize>,
    /// Where each `g_v` entry sits in the Jacobian's CSC values, in `g_v`'s CSC order.
    slots: Vec<usize>,
    pattern: SymbolicSparseColMat<usize>,
    symbolic_lu: SymbolicLu<usize>,
}

impl AlgebraicJacobianBlock {
    /// The algebraic rows and columns of the Jacobian `csc`, and where their entries sit in it.
    ///
    /// `None` only if faer can't analyse `g_v`, which fails on index overflow or memory alone.
    fn new(csc: &CscPattern, algebraic: &[bool]) -> Option<Self> {
        let states: Vec<usize> = (0..algebraic.len()).filter(|&i| algebraic[i]).collect();
        let mut local = vec![usize::MAX; algebraic.len()];
        for (k, &i) in states.iter().enumerate() {
            local[i] = k;
        }
        let (mut col_ptr, mut row_idx, mut slots) = (vec![0], Vec::new(), Vec::new());
        for &col in &states {
            for slot in csc.colptr()[col]..csc.colptr()[col + 1] {
                let row = csc.rowind()[slot];
                if algebraic[row] {
                    row_idx.push(local[row]);
                    slots.push(slot);
                }
            }
            col_ptr.push(row_idx.len());
        }
        let n = states.len();
        let pattern = SymbolicSparseColMat::new_checked(n, n, col_ptr, None, row_idx);
        let symbolic_lu =
            factorize_symbolic_lu(pattern.as_ref(), LuSymbolicParams::default()).ok()?;
        Some(Self {
            states,
            slots,
            pattern,
            symbolic_lu,
        })
    }

    /// Overwrite `rhs` with `g_v⁻¹ rhs`, `g_v` read out of the full Jacobian's CSC `values`.
    ///
    /// `None`, leaving `rhs` untouched, when `g_v` is singular.
    fn solve_in_place(&self, values: &[f64], rhs: MatMut<'_, f64>) -> Option<()> {
        let symbolic = &self.symbolic_lu;
        let g_v: Vec<f64> = self.slots.iter().map(|&slot| values[slot]).collect();
        let g_v = SparseColMatRef::new(self.pattern.as_ref(), &g_v);
        let numeric = factor_numeric(symbolic, g_v)?;
        lu_solve_in_place(symbolic, &numeric, rhs);
        Some(())
    }
}

/// The Newton solve behind a consistent state, line-searched like diffsol's default.
type IcNewton =
    NewtonNonlinearSolver<FaerSparseMat<f64>, SparseLu, BacktrackingLineSearch<FaerVec<f64>>>;

/// An [`IcNewton`] configured as diffsol's `new_and_consistent` configures its own.
///
/// Always line-searched: no solve here clears `use_linesearch`.
fn ic_newton(options: &InitialConditionSolverOptions<f64>) -> IcNewton {
    let mut line_search = BacktrackingLineSearch::default();
    line_search.c = options.armijo_constant;
    line_search.max_iter = options.max_linesearch_iterations;
    line_search.tau = options.step_reduction_factor;
    NewtonNonlinearSolver::new(SparseLu::default(), line_search)
}

/// The Newton solvers every breakpoint restart in one solve reuses.
///
/// Only the state solve is line-searched; the sensitivity system is linear, so its
/// undamped step is already exact.
struct BreakpointRestarter {
    root_solver: IcNewton,
    sens_solver: NewtonNonlinearSolver<FaerSparseMat<f64>, SparseLu, NoLineSearch>,
}

impl BreakpointRestarter {
    fn new(ic_options: &InitialConditionSolverOptions<f64>) -> Self {
        Self {
            root_solver: ic_newton(ic_options),
            sens_solver: NewtonNonlinearSolver::new(SparseLu::default(), NoLineSearch),
        }
    }

    /// Restart the integrator at a breakpoint, as IDAKLU's `HandleBreakpoint` does: move onto
    /// the far side of the corner at `t_next`, make `y` and `dy` consistent, and pick a step.
    fn restart<'a, S: OdeSolverMethod<'a, Equations<'a>>>(
        &mut self,
        solver: &mut S,
        t_next: f64,
    ) -> Result<(), CoreError> {
        let problem = solver.problem();
        let mut state = solver.state_mut();
        cross_corner(&mut state, t_next);
        state.set_consistent(problem, &mut self.root_solver)?;
        // set_consistent skips a pure ODE (diffsol#481), leaving `dy` at the old branch's slope.
        if let Some(mass) = &problem.eqn.prepared.ode_mass {
            problem.eqn.rhs().call_inplace(state.y, *state.t, state.dy);
            mass.solve_in_place(lane_mut(state.dy));
        }
        reset_step_size(problem, &mut state);
        Ok(())
    }

    /// [`Self::restart`] for a solve carrying forward sensitivities.
    fn restart_sens<'a, S>(&mut self, solver: &mut S, t_next: f64) -> Result<(), CoreError>
    where
        S: AugmentedOdeSolverMethod<'a, Equations<'a>, SensEquations<'a, Equations<'a>>>,
    {
        self.restart(solver, t_next)?;
        // Reads the y and dy just made consistent, so it has to follow them.
        let problem = solver.problem();
        if let Some((mut state, augmented_eqn)) = solver.state_and_augmented_eqn_mut() {
            state.set_consistent_augmented(problem, augmented_eqn, &mut self.sens_solver)?;
            // A pure ODE's `ds` comes back as `f_y s + f_p`, without `M⁻¹` (diffsol#480).
            if let Some(mass) = &problem.eqn.prepared.ode_mass {
                mass.solve_lanes_in_place(state.ds);
            }
        }
        Ok(())
    }
}

/// Pick a fresh first-order step size from `state`'s `y` and `dy`, as diffsol does after its
/// own IC solve, but solving the trial slope against a pure ODE's `M` too (diffsol#480).
fn reset_step_size(
    problem: &OdeSolverProblem<Equations<'_>>,
    state: &mut StateRefMut<'_, FaerVec<f64>>,
) {
    match &problem.eqn.prepared.ode_mass {
        Some(mass) if !matches!(mass, OdeMass::Identity) => {
            *state.h = mass_scaled_step_size(problem, state, mass);
        },
        _ => state.set_step_size(problem.h0, &problem.atol, problem.rtol, &problem.eqn, 1),
    }
}

/// diffsol's forward first-order step size (Hairer, Nørsett and Wanner, II.4.2), with `M⁻¹`
/// on its trial slope as on `dy`.
fn mass_scaled_step_size(
    problem: &OdeSolverProblem<Equations<'_>>,
    state: &StateRefMut<'_, FaerVec<f64>>,
    mass: &OdeMass,
) -> f64 {
    let (y0, dy0) = (&*state.y, &*state.dy);
    let norm = |v: &FaerVec<f64>| v.squared_norm(y0, &problem.atol, problem.rtol).sqrt();
    let (d0, d1) = (norm(y0), norm(dy0));
    let h0 = if d0 < 1e-5 || d1 < 1e-5 {
        1e-6
    } else {
        0.01 * d0 / d1
    };
    let y1 = dy0.clone() * scale(h0) + y0;
    let mut dy1 = problem.eqn.rhs().call(&y1, *state.t + h0);
    mass.solve_lanes_in_place(&mut dy1);
    let max_d = d1.max(norm(&(dy1 - dy0)) / h0);
    let h1 = if max_d < 1e-15 {
        (h0 * 1e-3).max(1e-6)
    } else {
        (0.01 / max_d).sqrt()
    };
    (100.0 * h0).min(h1)
}

/// `dy` at `state` made consistent, or `None` to keep the interpolated slope.
///
/// A pure ODE's `dy` is already `M⁻¹f`: the first is seeded so, and every restart refreshes
/// it. A DAE's algebraic slope solves `g_v dv = -(g_u du + ∂g/∂t)`. `None` when `g_v`, or a
/// pure ODE's non-diagonal `M`, cannot be factored.
fn consistent_dy(eqn: &Equations<'_>, state: &StateRef<'_, FaerVec<f64>>) -> Option<Vec<f64>> {
    let prepared = eqn.prepared;
    let mut dy = lane(state.dy).to_vec();
    if prepared.ode_mass.is_some() {
        return Some(dy);
    }
    let block = prepared.algebraic_block.as_ref()?;
    let compiled = eqn.compiled();
    let (t, y, inputs) = (state.t, lane(state.y), eqn.inputs.as_slice());
    let ws = &mut eqn.workspace.borrow_mut();
    let mut du = dy.clone();
    for &i in &block.states {
        du[i] = 0.0;
    }
    let mut g_u_du = vec![0.0; dy.len()];
    compiled.jac_action(ws, t, y, inputs, &du, &mut g_u_du);
    let mut time_derivative = vec![0.0; dy.len()];
    compiled.eval_time_derivative(ws, t, y, inputs, &mut time_derivative);
    let mut jacobian = vec![0.0; compiled.nnz()];
    compiled.assemble_jacobian_csc_no_mass(ws, t, y, inputs, &mut jacobian);
    let mut dv = Mat::from_fn(block.states.len(), 1, |k, _| {
        let i = block.states[k];
        -(g_u_du[i] + time_derivative[i])
    });
    block.solve_in_place(&jacobian, dv.as_mut())?;
    for (k, &i) in block.states.iter().enumerate() {
        dy[i] = dv[(k, 0)];
    }
    dy.iter().all(|d| d.is_finite()).then_some(dy)
}

/// The times a solve reports at, together with the stop times inside them.
///
/// `eval` is non-empty and never decreases: [`drive_segments`] would otherwise report a
/// truncated solve.
#[derive(Clone, Copy, Debug)]
struct TimePlan<'a> {
    eval: &'a [f64],
    stop: &'a [f64],
}

impl<'a> TimePlan<'a> {
    /// Check `eval`; equal times are discontinuity brackets, so only a decrease or a
    /// non-finite time fails.
    const fn new(eval: &'a [f64], stop: &'a [f64]) -> Result<Self, CoreError> {
        if eval.is_empty() {
            return Err(CoreError::EmptyTimePoints);
        }
        let mut i = 0;
        while i < eval.len() {
            let got = eval[i];
            if !got.is_finite() {
                return Err(CoreError::NonFiniteTimePoint { index: i, got });
            }
            if i > 0 && got < eval[i - 1] {
                return Err(CoreError::UnsortedTimePoints {
                    index: i,
                    got,
                    previous: eval[i - 1],
                });
            }
            i += 1;
        }
        Ok(Self { eval, stop })
    }

    /// The first output time, where integration starts.
    const fn t0(&self) -> f64 {
        self.eval[0]
    }
}

/// Where one output column's values come from.
///
/// Interpolated once the solver has stepped on or past it; read off the state only for an
/// event's root and for columns left within round-off past where the state stopped.
#[derive(Clone, Copy, Debug)]
enum ColumnSource {
    Interpolated(f64),
    CurrentState(f64),
}

/// Integrate `solver` over `times`, filing the columns `request` asks for, and package them.
///
/// `restart` moves the solver onto the far side of each breakpoint.
fn integrate<'a, S: OdeSolverMethod<'a, Equations<'a>>>(
    mut solver: S,
    request: SolveRequest<'_>,
    times: TimePlan<'_>,
    mut statistics: SolverStatistics,
    restart: impl FnMut(&mut S, f64) -> Result<(), CoreError>,
) -> Result<SolveOutcome, CoreError> {
    let eqn = &solver.problem().eqn;
    let n_points = times.eval.len();
    let mut recorder = Recorder::new(
        eqn,
        n_points,
        request.outputs,
        request.sensitivities,
        &solver.state(),
    );
    let termination = drive_segments(
        &mut solver,
        times,
        &mut recorder,
        request.interrupt,
        restart,
    )?;
    statistics.solver = solver.get_statistics().clone();
    Ok(recorder.finish(termination, &solver.state(), statistics))
}

/// Step one `t_stop` segment at a time, recording every output column.
///
/// On an event, the solver is left wound back to its root.
fn drive_segments<'a, S: OdeSolverMethod<'a, Equations<'a>>>(
    solver: &mut S,
    times: TimePlan<'_>,
    recorder: &mut Recorder<'_>,
    interrupt: Option<&dyn Interrupt>,
    mut restart: impl FnMut(&mut S, f64) -> Result<(), CoreError>,
) -> Result<Termination, CoreError> {
    let t_eval = times.eval;
    let mut col = 0;
    for (i, range) in segment_ranges(t_eval, times.stop).into_iter().enumerate() {
        let last = range.end - 1;
        if i > 0 {
            // The far side of the ULP-bracketed corner, where the new branch is evaluable.
            restart(solver, t_eval[range.start])?;
        }
        recorder.begin(&solver.state(), t_eval[range.start]);
        // A consistent-state solve can jump past a root the root finder would then miss.
        if let Some(index) = violated_event(solver) {
            let t = solver.state().t;
            // A restart that stays on the last column's time ends the solve without a new one.
            if let Some(last_time) = recorder.last_time.filter(|&last_time| t <= last_time) {
                return Ok(Termination::Event {
                    t: last_time,
                    index,
                });
            }
            recorder.record(solver, ColumnSource::CurrentState(t))?;
            return Ok(Termination::Event { t, index });
        }
        grant_step_budget(solver);
        match solver.set_stop_time(t_eval[last]) {
            Ok(()) => loop {
                if interrupted(interrupt) {
                    return Err(CoreError::Interrupted);
                }
                let reason = solver.step()?;
                // A column on a root is filed once, as the root's own column below.
                let reached = |t: f64| match reason {
                    OdeSolverStopReason::InternalTimestep | OdeSolverStopReason::TstopReached => {
                        t <= solver.state().t
                    },
                    OdeSolverStopReason::RootFound(t_root, _) => t < t_root,
                };
                while col <= last && reached(t_eval[col]) {
                    recorder.record(solver, ColumnSource::Interpolated(t_eval[col]))?;
                    col += 1;
                }
                match reason {
                    OdeSolverStopReason::InternalTimestep => {},
                    OdeSolverStopReason::TstopReached => break,
                    OdeSolverStopReason::RootFound(t_root, index) => {
                        solver.state_mut_back(t_root)?;
                        if col <= last {
                            recorder.record(solver, ColumnSource::CurrentState(t_root))?;
                        }
                        return Ok(Termination::Event { t: t_root, index });
                    },
                }
            },
            // diffsol counts the stop as reached already, and has moved `t` onto it.
            Err(DiffsolError::OdeSolverError(OdeSolverError::StopTimeAtCurrentTime)) => {},
            Err(error) => return Err(error.into()),
        }
        // Left only by a stop already reached on entry: diffsol lands a stepped segment on its
        // stop exactly, so these lie within round-off of where the state stopped.
        for &t in &t_eval[col..=last] {
            recorder.record(solver, ColumnSource::CurrentState(t))?;
        }
        col = last + 1;
    }
    Ok(Termination::Completed)
}

/// Whether `interrupt` asks the solve to stop.
fn interrupted(interrupt: Option<&dyn Interrupt>) -> bool {
    interrupt.is_some_and(Interrupt::interrupted)
}

/// Give `solver` its whole step budget again, from the steps it has taken so far.
///
/// diffsol counts the budget over a solver's life and refreshes it this way for adjoint
/// replay. IDAS counts `mxstep` per call instead, so each stretch between stop times gets
/// the whole budget rather than a solve with many stops running out.
fn grant_step_budget<'a, S: OdeSolverMethod<'a, Equations<'a>>>(solver: &mut S) {
    let budget = solver.problem().ode_options.max_number_timesteps;
    let taken = solver.get_statistics().number_of_steps;
    *solver.config_mut().as_base_mut().maximum_number_timesteps = taken.saturating_add(budget);
}

/// The most negative termination event at the solver's current state, if any is non-positive.
fn violated_event<'a, S: OdeSolverMethod<'a, Equations<'a>>>(solver: &S) -> Option<usize> {
    let events = solver.problem().eqn.root()?;
    let state = solver.state();
    let mut values = FaerVec::zeros(events.nout(), *state.y.context());
    events.call_inplace(state.y, state.t, &mut values);
    lane(&values)
        .iter()
        .enumerate()
        .filter(|(_, value)| **value <= 0.0)
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(index, _)| index)
}

/// Move a restart at a corner onto its far side, `t_next`, where the new branch holds.
fn cross_corner(state: &mut StateRefMut<'_, FaerVec<f64>>, t_next: f64) {
    if within_round_off(*state.t, t_next) {
        *state.t = t_next;
    }
}

/// Whether `from` and `to` are one instant to diffsol's stop round-off, without its step term.
///
/// `PyBaMM`'s ULP-apart discontinuity brackets collapse to the earlier, pre-discontinuity time.
fn within_round_off(from: f64, to: f64) -> bool {
    (to - from).abs() <= 100.0 * f64::EPSILON * from.abs().max(to.abs())
}

/// One range of `t_eval` per stretch between consecutive stop times.
///
/// A stop time not on the output grid is integrated through rather than ending a segment.
fn segment_ranges(t_eval: &[f64], t_stop: &[f64]) -> Vec<Range<usize>> {
    let last = t_eval.len().saturating_sub(1);
    let mut cuts: Vec<usize> = Vec::new();
    for stop in t_stop {
        let idx = t_eval.partition_point(|t| t < stop);
        // Bit equality, not tolerance: the value was copied from this grid.
        let on_grid = idx < t_eval.len() && t_eval[idx].to_bits() == stop.to_bits();
        if !(on_grid && idx > 0 && idx < last) {
            continue;
        }
        // Keeps cuts increasing, so an unsorted `t_stop` cannot cause a slice panic.
        let previous = cuts.last().copied().unwrap_or(0);
        if idx <= previous {
            continue;
        }
        if within_round_off(t_eval[previous], t_eval[idx]) {
            continue;
        }
        cuts.push(idx);
    }

    let mut ranges = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0;
    for cut in cuts {
        ranges.push(start..cut + 1);
        start = cut + 1;
    }
    ranges.push(start..t_eval.len());
    ranges
}

/// A column-major trajectory accumulated one output column at a time.
struct DenseTrajectory {
    t: Vec<f64>,
    y: Vec<f64>,
    /// `dy/dt` columns sharing `y`'s layout, when stored.
    yp: Option<Vec<f64>>,
    /// Trajectory width: states, or outputs on the output paths.
    n_rows: usize,
}

impl DenseTrajectory {
    fn with_capacity(n_rows: usize, n_points: usize, store_yp: bool) -> Self {
        Self {
            t: Vec::with_capacity(n_points),
            y: Vec::with_capacity(n_rows * n_points),
            yp: store_yp.then(|| Vec::with_capacity(n_rows * n_points)),
            n_rows,
        }
    }

    fn push_column(&mut self, t: f64, y: &[f64], yp: Option<&[f64]>) {
        debug_assert_eq!(y.len(), self.n_rows, "column width mismatch");
        debug_assert_eq!(
            yp.is_some(),
            self.yp.is_some(),
            "every column must carry yp exactly when the trajectory stores it"
        );
        self.t.push(t);
        self.y.extend_from_slice(y);
        if let (Some(buffer), Some(column)) = (self.yp.as_mut(), yp) {
            debug_assert_eq!(column.len(), self.n_rows, "yp column width mismatch");
            buffer.extend_from_slice(column);
        }
    }

    /// Append one column per entry of `t`, stored back to back in `y`, storing no `yp`.
    fn push_columns(&mut self, t: &[f64], y: &[f64]) {
        debug_assert_eq!(
            y.len(),
            t.len() * self.n_rows,
            "column block width mismatch"
        );
        debug_assert!(self.yp.is_none(), "a column block carries no yp");
        self.t.extend_from_slice(t);
        self.y.extend_from_slice(y);
    }
}

#[cfg(test)]
mod segment_tests {
    use super::segment_ranges;

    #[test]
    fn no_stop_times_is_one_segment() {
        let t = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(segment_ranges(&t, &[]), vec![0..4]);
    }

    #[test]
    fn an_interior_stop_time_ends_a_segment_on_itself() {
        let t = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(segment_ranges(&t, &[2.0]), vec![0..3, 3..4]);
    }

    #[test]
    fn the_span_endpoints_are_not_interior_stop_times() {
        let t = [0.0, 1.0, 2.0];
        assert_eq!(segment_ranges(&t, &[0.0, 2.0]), vec![0..3]);
    }

    #[test]
    fn a_stop_time_on_the_last_point_leaves_no_trailing_segment() {
        let t = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(segment_ranges(&t, &[2.0, 3.0]), vec![0..3, 3..4]);
    }

    #[test]
    fn stop_times_absent_from_the_output_grid_are_ignored() {
        let t = [0.0, 1.0, 2.0];
        assert_eq!(segment_ranges(&t, &[1.5]), vec![0..3]);
    }

    #[test]
    fn consecutive_output_points_can_each_be_a_stop_time() {
        let t = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(segment_ranges(&t, &[1.0, 2.0]), vec![0..2, 2..3, 3..4]);
    }

    #[test]
    fn a_discontinuity_bracket_collapses_to_its_earlier_side() {
        // diffsol rejects the second of a ULP-apart pair as a stop already reached.
        let below = f64::from_bits(2.0f64.to_bits() - 1);
        let t = [0.0, 1.0, below, 2.0, 3.0];
        assert_eq!(segment_ranges(&t, &[below, 2.0]), vec![0..3, 3..5]);
    }

    #[test]
    fn unsorted_stop_times_are_skipped_not_reversed_into_a_panic() {
        let t = [0.0, 1.0, 2.0, 3.0, 4.0];
        assert_eq!(segment_ranges(&t, &[3.0, 1.0]), vec![0..4, 4..5]);
    }

    #[test]
    fn a_repeated_stop_time_does_not_cut_twice() {
        let t = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(segment_ranges(&t, &[2.0, 2.0]), vec![0..3, 3..4]);
    }

    #[test]
    fn a_bracket_at_the_end_of_the_span_still_cuts() {
        // The final point restarts on the far side of the corner, as a mid-span bracket does.
        let below = f64::from_bits(3.0f64.to_bits() - 1);
        let t = [0.0, 1.0, below, 3.0];
        assert_eq!(segment_ranges(&t, &[below]), vec![0..3, 3..4]);
    }
}
#[cfg(test)]
mod tests {
    use diffsol::{Matrix, NonLinearOpSens, OdeEquations, Op, Vector};

    use super::*;
    use crate::arena::{Arena, NodeId};
    use crate::model::test_fixtures::differential_then_algebraic_mass;
    use crate::model::test_fixtures::{compile, compile_with_sens, identity_mass_matrix, input};
    use crate::node::{CsrData, Node, Shape};
    use crate::observable::ObservableKind;
    use crate::params::ParamIdx;
    use crate::solver::test_fixtures::{
        decay, decay_with_output_and_event, structurally_singular_dae,
    };
    use crate::test_support::bits;

    /// `dy/dt = -a * y` and `0 = y - z`, with sensitivities wrt `a`.
    fn build_small_dae_with_param() -> CompiledModel {
        let mut arena = Arena::new();
        let sv0 = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let sv1 = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let neg_a_y = {
            let neg = arena.alloc(Node::Scalar(-1.0));
            let neg_a = arena.alloc(Node::Mul(neg, a));
            arena.alloc(Node::Mul(neg_a, sv0))
        };
        let algebraic_residual = arena.alloc(Node::Sub(sv0, sv1));
        let rhs = arena.alloc(Node::Concat(vec![neg_a_y, algebraic_residual]));
        let mass = differential_then_algebraic_mass();
        compile_with_sens(&arena, rhs, mass, 2, 1, &[ParamIdx::new(0)])
    }

    /// A Heaviside node constructor, such as `Node::EqualHeaviside`.
    type Switch = fn(NodeId, NodeId) -> Node;

    /// `dv/dt = -a*v` with `0 = z - v*(1 - 2*H)`, `H = switch(0.5, t)`: `z` jumps from `v` to `-v`.
    fn build_dae_with_algebraic_jump(switch: Switch, terminate: bool) -> CompiledModel {
        let mut arena = Arena::new();
        let v = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let z = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let neg = arena.alloc(Node::Scalar(-1.0));
        let neg_a = arena.alloc(Node::Mul(neg, a));
        let dvdt = arena.alloc(Node::Mul(neg_a, v));
        let t = arena.alloc(Node::Time);
        let corner = arena.alloc(Node::Scalar(0.5));
        let after = arena.alloc(switch(corner, t));
        let two = arena.alloc(Node::Scalar(2.0));
        let one = arena.alloc(Node::Scalar(1.0));
        let two_after = arena.alloc(Node::Mul(two, after));
        let sign = arena.alloc(Node::Sub(one, two_after));
        let target = arena.alloc(Node::Mul(v, sign));
        let constraint = arena.alloc(Node::Sub(z, target));
        let rhs = arena.alloc(Node::Concat(vec![dvdt, constraint]));
        let mass = differential_then_algebraic_mass();
        let mut model = compile_with_sens(&arena, rhs, mass, 2, 1, &[ParamIdx::new(0)]);
        model
            .set_observables(ObservableKind::Outputs, &arena, &[z])
            .expect("a valid output");
        if terminate {
            model
                .set_observables(ObservableKind::Events, &arena, &[z])
                .expect("a valid event");
        }
        model
    }

    #[test]
    fn each_stretch_between_stop_times_gets_the_whole_step_budget() {
        let t_eval: Vec<f64> = (0..=40).map(|i| f64::from(i) * 0.05).collect();
        // Each stretch takes at most 46 steps here, and one stretch over the span 135.
        let budget = 80;
        let options = SolverOptions {
            max_number_timesteps: budget,
            ..SolverOptions::default()
        };
        let prepared = PreparedSolver::new(
            decay(),
            SolverConfig {
                options,
                ..SolverConfig::new(1e-10, &[1e-10])
            },
        )
        .expect("prepare");
        let set = InputSet::new(&[1.0], &[]);
        let request = SolveRequest::new(&t_eval);

        let stopped = prepared
            .solve(request.with_stop_times(&t_eval), set)
            .expect("no stretch between stop times spends the budget");
        assert!(
            stopped.statistics.solver.number_of_steps > budget,
            "a budget over the whole solve would have failed, else the test proves nothing"
        );

        let err = prepared
            .solve(request, set)
            .expect_err("one stretch over the same span spends more than the budget");
        assert!(
            matches!(
                err,
                CoreError::Diffsol(DiffsolError::OdeSolverError(
                    OdeSolverError::TooManyTimesteps { .. }
                ))
            ),
            "{err:?}"
        );
    }

    #[test]
    fn a_corner_restart_lands_the_algebraic_state_on_the_new_branch() {
        // PyBaMM brackets `t > 0.5` with 0.5 and the time one ULP above it.
        let above = f64::from_bits(0.5f64.to_bits() + 1);
        let t_eval = [0.0, 0.25, 0.5, above, 0.75, 1.0, 1.5, 2.0];
        let a = 0.1;
        let request = SolveRequest::new(&t_eval).with_stop_times(&t_eval);
        let prepared = PreparedSolver::new(
            build_dae_with_algebraic_jump(Node::NotEqualHeaviside, false),
            SolverConfig::new(1e-6, &[1e-6, 1e-6]),
        )
        .expect("prepare");
        for request in [request, request.with_sensitivities()] {
            let result = prepared
                .solve(request, InputSet::new(&[1.0, 1.0], &[a]))
                .expect("a jump in an algebraic state at a corner must not stall the solve");

            for (j, &t) in t_eval.iter().enumerate() {
                let sign = if t > 0.5 { -1.0 } else { 1.0 };
                let v = (-a * t).exp();
                let got = &result.y[j * result.n_rows..(j + 1) * result.n_rows];
                assert!(
                    (got[0] - v).abs() < 2e-6,
                    "v({t}) = {} but expected {v}",
                    got[0]
                );
                assert!((got[1] - sign * v).abs() < 2e-6, "z({t}) = {}", got[1]);
                if let Some(sens) = &result.sensitivities {
                    let dv_da = -t * v;
                    let got = &sens[0][j * result.n_rows..(j + 1) * result.n_rows];
                    assert!((got[0] - dv_da).abs() < 5e-6, "dv/da({t}) = {}", got[0]);
                    assert!(
                        (got[1] - sign * dv_da).abs() < 5e-6,
                        "dz/da({t}) = {}",
                        got[1]
                    );
                }
            }
        }
    }

    #[test]
    fn a_corner_restart_reports_a_termination_event_crossed_by_the_jump() {
        let above = f64::from_bits(0.5f64.to_bits() + 1);
        let times = [0.0, 0.25, 0.5, above, 0.75, 1.0];
        let request = SolveRequest::new(&times).with_stop_times(&times);
        let prepared = PreparedSolver::new(
            build_dae_with_algebraic_jump(Node::NotEqualHeaviside, true),
            SolverConfig::new(1e-8, &[1e-8, 1e-8]),
        )
        .expect("prepare");

        for request in [
            request,
            request.with_outputs(),
            request.with_sensitivities(),
            request.with_outputs().with_sensitivities(),
        ] {
            let result = prepared
                .solve(request, InputSet::new(&[1.0, 1.0], &[0.1]))
                .expect("solve");
            assert_eq!(
                result.termination,
                Termination::Event { t: above, index: 0 }
            );
            assert_eq!(result.t, times[..4]);
            let event_state = result.y_event.expect("event state");
            assert!((event_state[0] - (-0.05_f64).exp()).abs() < 2e-9);
            assert!((event_state[1] + (-0.05_f64).exp()).abs() < 2e-9);
        }
    }

    #[test]
    fn a_termination_column_at_a_restart_carries_the_consistent_derivative() {
        // On the new branch z = -v, so dz/dt = a v where set_consistent leaves zero.
        let above = f64::from_bits(0.5f64.to_bits() + 1);
        let times = [0.0, 0.25, 0.5, above, 0.75, 1.0];
        let a = 0.1;
        let prepared = PreparedSolver::new(
            build_dae_with_algebraic_jump(Node::NotEqualHeaviside, true),
            SolverConfig {
                store_yp: true,
                ..SolverConfig::new(1e-8, &[1e-8, 1e-8])
            },
        )
        .expect("prepare");
        let request = SolveRequest::new(&times).with_stop_times(&times);
        for request in [request, request.with_sensitivities()] {
            let result = prepared
                .solve(request, InputSet::new(&[1.0, 1.0], &[a]))
                .expect("solve");
            assert_eq!(result.t, times[..4], "{request:?}");
            let yp = result.yp.expect("yp requested");
            let root = &yp[3 * result.n_rows..];
            let v = (-a * above).exp();
            assert!((root[0] + a * v).abs() < 2e-10, "dv/dt = {}", root[0]);
            assert!((root[1] - a * v).abs() < 2e-10, "dz/dt = {}", root[1]);
        }
    }

    #[test]
    // The termination is reported at the time of the column already filed.
    fn an_event_violated_by_a_restart_in_place_adds_no_column() {
        // 0.5 is no corner bracket, so the restart stays at the time the last segment ended.
        let prepared = build_decay_param_output_event_storing_yp(true);
        let t_eval = [0.0, 0.25, 0.5, 0.75, 1.0];
        let times = TimePlan::new(&t_eval, &[0.5]).expect("sorted grid");
        let set = InputSet::new(&[1.0], &[1.0]);
        let problem = prepared.build_problem(set, 0.0, false).expect("problem");
        let state = problem.bdf_state::<SparseLu>().expect("IC");
        let solver = problem.bdf_solver::<SparseLu>(state).expect("solver");
        let request = SolveRequest::new(&t_eval).with_stop_times(&[0.5]);
        let statistics = SolverStatistics::default();
        // Drops the state past the event at y = 0.4, as a jump in an algebraic state can.
        let result = integrate(solver, request, times, statistics, |solver, _| {
            lane_mut(solver.state_mut().y)[0] = 0.3;
            Ok(())
        })
        .expect("solve");

        assert_eq!(result.termination, Termination::Event { t: 0.5, index: 0 });
        assert_eq!(result.t, t_eval[..3]);
        assert_eq!(result.yp.expect("yp requested").len(), 3);
        assert_eq!(result.y_event, Some(vec![0.3]));
    }

    #[test]
    fn a_bracket_at_the_end_of_the_span_restarts_on_the_new_branch() {
        // PyBaMM brackets a switch at t_end as [0.5, above] for `t > 0.5`, [below, 0.5] for `>=`.
        let below = f64::from_bits(0.5f64.to_bits() - 1);
        let above = f64::from_bits(0.5f64.to_bits() + 1);
        let a = 0.1;
        let v = (-a * 0.5f64).exp();
        let brackets: [(Switch, [f64; 2]); 2] = [
            (Node::NotEqualHeaviside, [0.5, above]),
            (Node::EqualHeaviside, [below, 0.5]),
        ];
        for (switch, bracket) in brackets {
            let t_eval = [0.0, 0.25, bracket[0], bracket[1]];
            let prepared = PreparedSolver::new(
                build_dae_with_algebraic_jump(switch, false),
                SolverConfig::new(1e-8, &[1e-8, 1e-8]),
            )
            .expect("prepare");
            let request = SolveRequest::new(&t_eval).with_stop_times(&t_eval);
            for request in [request, request.with_sensitivities()] {
                let result = prepared
                    .solve(request, InputSet::new(&[1.0, 1.0], &[a]))
                    .expect("a switch at the final time must not stall the solve");
                let end = &result.y[3 * result.n_rows..];
                assert!((end[0] - v).abs() < 2e-9, "v = {}, {request:?}", end[0]);
                assert!((end[1] + v).abs() < 2e-9, "z = {}, {request:?}", end[1]);
                if let Some(blocks) = &result.sensitivities {
                    // dz/da = -dv/da = t v on the new branch.
                    let dz_da = blocks[0][3 * result.n_rows + 1];
                    assert!((dz_da - 0.5 * v).abs() < 1e-8, "dz/da = {dz_da}");
                }
            }
        }
    }

    /// `0 = atan(z - v - 3*(t > 0.5))`: a jump too far for an undamped Newton step.
    fn build_dae_with_a_far_algebraic_jump() -> CompiledModel {
        let mut arena = Arena::new();
        let v = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let z = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let neg = arena.alloc(Node::Scalar(-1.0));
        let neg_a = arena.alloc(Node::Mul(neg, a));
        let dvdt = arena.alloc(Node::Mul(neg_a, v));
        let t = arena.alloc(Node::Time);
        let corner = arena.alloc(Node::Scalar(0.5));
        let after = arena.alloc(Node::NotEqualHeaviside(corner, t));
        let three = arena.alloc(Node::Scalar(3.0));
        let jump = arena.alloc(Node::Mul(three, after));
        let target = arena.alloc(Node::Add(v, jump));
        let offset = arena.alloc(Node::Sub(z, target));
        let constraint = arena.alloc(Node::Arctan(offset));
        let rhs = arena.alloc(Node::Concat(vec![dvdt, constraint]));
        compile(&arena, rhs, differential_then_algebraic_mass(), 2, 1)
    }

    #[test]
    fn a_corner_restart_line_searches_a_far_algebraic_jump() {
        let above = f64::from_bits(0.5f64.to_bits() + 1);
        let t_eval = [0.0, 0.25, 0.5, above, 1.0];
        let a = 0.1;
        let prepared = PreparedSolver::new(
            build_dae_with_a_far_algebraic_jump(),
            SolverConfig::new(1e-6, &[1e-6, 1e-6]),
        )
        .expect("prepare");
        let result = prepared
            .solve(
                SolveRequest::new(&t_eval).with_stop_times(&t_eval),
                InputSet::new(&[1.0, 1.0], &[a]),
            )
            .expect("the restart's Newton must reach a far branch, as diffsol's own IC does");

        let j = t_eval.len() - 1;
        let z = result.y[j * result.n_rows + 1];
        let expected = (-a).exp() + 3.0;
        assert!(
            (z - expected).abs() < 5e-7,
            "z(1) = {z} but expected {expected}"
        );
    }

    /// `dy/dt = -a*y` with `0 = 2y - z - z^3`, so the IC Newton stops short of consistency.
    fn build_nonlinear_dae() -> CompiledModel {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let z = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let neg = arena.alloc(Node::Scalar(-1.0));
        let neg_a = arena.alloc(Node::Mul(neg, a));
        let dydt = arena.alloc(Node::Mul(neg_a, y));
        let two = arena.alloc(Node::Scalar(2.0));
        let two_y = arena.alloc(Node::Mul(two, y));
        let z2 = arena.alloc(Node::Mul(z, z));
        let z3 = arena.alloc(Node::Mul(z2, z));
        let z_plus_z3 = arena.alloc(Node::Add(z, z3));
        let constraint = arena.alloc(Node::Sub(two_y, z_plus_z3));
        let rhs = arena.alloc(Node::Concat(vec![dydt, constraint]));
        compile(&arena, rhs, differential_then_algebraic_mass(), 2, 1)
    }

    #[test]
    fn the_first_column_stores_the_consistent_derivative() {
        // From y = 1 the constraint gives z = 1 and dz/dt = 2 dy/dt / (1 + 3z^2) = -0.5.
        let prepared = PreparedSolver::new(
            build_nonlinear_dae(),
            SolverConfig {
                store_yp: true,
                ..SolverConfig::new(1e-6, &[1e-6, 1e-6])
            },
        )
        .expect("prepare");
        let t_eval: Vec<f64> = (0..=4).map(|i| f64::from(i) * 0.5).collect();
        let result = prepared
            .solve(
                SolveRequest::new(&t_eval),
                InputSet::new(&[1.0, 3.0], &[1.0]),
            )
            .expect("solve");

        assert!(
            (result.y_start[1] - 1.0).abs() < 2e-6,
            "z(0) = {}",
            result.y_start[1]
        );
        let yp = result.yp.expect("yp requested");
        assert_eq!(yp[0], -1.0, "dy/dt(0)");
        assert!((yp[1] + 0.5).abs() < 1e-6, "dz/dt(0) = {}", yp[1]);
    }

    #[test]
    // The same held derivative fills both columns, bit for bit.
    fn a_single_column_solve_stores_the_consistent_derivative_too() {
        let prepared = PreparedSolver::new(
            build_nonlinear_dae(),
            SolverConfig {
                store_yp: true,
                ..SolverConfig::new(1e-6, &[1e-6, 1e-6])
            },
        )
        .expect("prepare");
        let set = InputSet::new(&[1.0, 3.0], &[1.0]);
        let full = prepared
            .solve(SolveRequest::new(&[0.0, 0.5, 1.0]), set)
            .expect("solve");
        let single = prepared
            .solve(SolveRequest::new(&[0.0]), set)
            .expect("a one-point span must solve");
        assert_eq!(bits(&single.y), bits(&single.y_start));
        assert_eq!(
            bits(&single.yp.expect("yp requested")),
            bits(&full.yp.expect("yp requested")[..2])
        );
    }

    /// States `[u0, v0, u1, v1]` with `v` algebraic, coupled through a non-diagonal `g_v`.
    fn build_coupled_dae() -> CompiledModel {
        let mut arena = Arena::new();
        let [u0, v0, u1, v1] = [0, 1, 2, 3].map(|i| {
            arena.alloc(Node::StateVector {
                start: i,
                end: i + 1,
            })
        });
        let neg = arena.alloc(Node::Scalar(-1.0));
        let half = arena.alloc(Node::Scalar(0.5));
        let t = arena.alloc(Node::Time);
        let du0 = arena.alloc(Node::Mul(neg, v1));
        let u1v0 = arena.alloc(Node::Mul(u1, v0));
        let du1 = arena.alloc(Node::Mul(neg, u1v0));
        let hv1 = arena.alloc(Node::Mul(half, v1));
        let g0 = arena.alloc(Node::Add(v0, hv1));
        let g0 = arena.alloc(Node::Sub(g0, u0));
        let sin_t = arena.alloc(Node::Sin(t));
        let g0 = arena.alloc(Node::Sub(g0, sin_t));
        let v0v1 = arena.alloc(Node::Mul(v0, v1));
        let g1 = arena.alloc(Node::Add(v1, v0v1));
        let g1 = arena.alloc(Node::Sub(g1, u1));
        let rhs = arena.alloc(Node::Concat(vec![du0, g0, du1, g1]));
        let mass = CsrData {
            indptr: vec![0, 1, 1, 2, 2],
            indices: vec![0, 2],
            data: vec![1.0, 1.0],
            shape: Shape::matrix(4, 4),
        };
        compile(&arena, rhs, mass, 4, 0)
    }

    #[test]
    fn a_coupled_constraint_keeps_its_first_slope_on_the_constraint() {
        // dg/dt = g_y dy + ∂g/∂t must vanish on both algebraic rows, through a non-diagonal
        // g_v and the `sin t` that row 1 reads.
        let prepared = PreparedSolver::new(
            build_coupled_dae(),
            SolverConfig {
                store_yp: true,
                ..SolverConfig::new(1e-10, &[1e-10; 4])
            },
        )
        .expect("prepare");
        let result = prepared
            .solve(
                SolveRequest::new(&[0.0, 0.5, 1.0]),
                InputSet::new(&[1.0, 0.2, 0.5, -0.3], &[]),
            )
            .expect("solve");
        let (y, yp) = (&result.y[..4], &result.yp.expect("yp requested")[..4]);

        let compiled = &prepared.compiled;
        let mut ws = compiled.create_workspace();
        let (mut g_y_dy, mut g_t) = ([0.0; 4], [0.0; 4]);
        compiled.jac_action(&mut ws, 0.0, y, &[], yp, &mut g_y_dy);
        compiled.eval_time_derivative(&mut ws, 0.0, y, &[], &mut g_t);
        assert!(g_t[1] != 0.0, "fixture is vacuous: row 1 does not read t");
        for row in [1, 3] {
            let rate = g_y_dy[row] + g_t[row];
            assert!(rate.abs() < 1e-12, "row {row}: dg/dt = {rate}");
        }
    }

    #[test]
    fn a_time_dependent_constraint_takes_its_first_slope_from_the_time_derivative() {
        // dy/dt = -a*y with 0 = z - t: only df/dt gives dz/dt = 1 at t0.
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let z = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let neg = arena.alloc(Node::Scalar(-1.0));
        let neg_a = arena.alloc(Node::Mul(neg, a));
        let dydt = arena.alloc(Node::Mul(neg_a, y));
        let t = arena.alloc(Node::Time);
        let constraint = arena.alloc(Node::Sub(z, t));
        let rhs = arena.alloc(Node::Concat(vec![dydt, constraint]));
        let mass = differential_then_algebraic_mass();
        let model = compile_with_sens(&arena, rhs, mass, 2, 1, &[ParamIdx::new(0)]);
        let prepared = PreparedSolver::new(
            model,
            SolverConfig {
                store_yp: true,
                ..SolverConfig::new(1e-8, &[1e-8, 1e-8])
            },
        )
        .expect("prepare");
        let t_eval = [0.0, 0.5, 1.0];

        for request in [
            SolveRequest::new(&t_eval),
            SolveRequest::new(&t_eval).with_sensitivities(),
        ] {
            let result = prepared
                .solve(request, InputSet::new(&[1.0, 0.0], &[1.0]))
                .expect("solve");
            let yp = result.yp.expect("yp requested");
            assert_eq!(yp[1], 1.0, "dz/dt(0)");
        }
    }

    #[test]
    fn every_state_path_stores_the_derivative_of_every_column() {
        // With z = y every slope is -a*y on both rows; a stop at every time carries none over.
        let prepared = PreparedSolver::new(
            build_small_dae_with_param(),
            SolverConfig {
                store_yp: true,
                ..SolverConfig::new(1e-10, &[1e-10, 1e-10])
            },
        )
        .expect("prepare");
        let (y0, inputs, t_eval) = small_dae_setup();
        let plain = SolveRequest::new(&t_eval);
        let stops = plain.with_stop_times(&t_eval);
        for request in [
            plain,
            stops,
            plain.with_sensitivities(),
            stops.with_sensitivities(),
        ] {
            let result = prepared
                .solve(request, InputSet::new(&y0, &inputs))
                .expect("solve");
            let yp = result.yp.expect("yp requested");
            assert_eq!(yp.len(), result.y.len());
            for j in 0..result.t.len() {
                let expected = -inputs[0] * result.y[j * result.n_rows];
                for row in 0..result.n_rows {
                    let got = yp[j * result.n_rows + row];
                    assert!(
                        (got - expected).abs() <= 2e-8 * expected.abs(),
                        "yp[{row}, {j}] = {got} but -a*y = {expected}, {request:?}",
                    );
                }
            }
        }
    }

    #[test]
    fn y_start_is_the_consistent_state_whatever_the_payload() {
        let prepared = build_small_dae_prepared_with_sens();
        let (y0, inputs, t_eval) = small_dae_setup();
        for request in [
            SolveRequest::new(&t_eval),
            SolveRequest::new(&t_eval).with_sensitivities(),
        ] {
            let result = prepared
                .solve(request, InputSet::new(&y0, &inputs))
                .expect("solve");
            assert_eq!(result.y_start[0], 1.0);
            assert_eq!(result.y_start[1], 1.0, "z(0)");
        }
    }

    /// Like `build_small_dae_with_param` with a second input: `dy/dt = -a*y + b`.
    fn build_small_dae_two_inputs(sens: &[ParamIdx]) -> CompiledModel {
        let mut arena = Arena::new();
        let sv0 = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let sv1 = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let b = input(&mut arena, "b", 1, 1, 1);
        let ode = {
            let neg = arena.alloc(Node::Scalar(-1.0));
            let neg_a = arena.alloc(Node::Mul(neg, a));
            let neg_a_y = arena.alloc(Node::Mul(neg_a, sv0));
            arena.alloc(Node::Add(neg_a_y, b))
        };
        let algebraic_residual = arena.alloc(Node::Sub(sv0, sv1));
        let rhs = arena.alloc(Node::Concat(vec![ode, algebraic_residual]));
        compile_with_sens(&arena, rhs, differential_then_algebraic_mass(), 2, 2, sens)
    }

    fn build_small_dae_prepared_with_sens() -> PreparedSolver {
        let model = build_small_dae_with_param();
        PreparedSolver::new(model, SolverConfig::new(1e-8, &[1e-8, 1e-8]))
            .expect("PreparedSolver failed")
    }

    fn blocks(outcome: &SolveOutcome) -> &[Vec<f64>] {
        outcome
            .sensitivities
            .as_deref()
            .expect("the request asked for sensitivities")
    }

    fn small_dae_setup() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let y0 = vec![1.0, 0.0]; // algebraic IC deliberately inconsistent
        let inputs = vec![1.0];
        let t_eval: Vec<f64> = (0..=5).map(|i| f64::from(i) * 0.2).collect();
        (y0, inputs, t_eval)
    }

    #[test]
    fn the_first_column_of_a_pure_ode_solves_against_its_mass() {
        // M dy/dt = -y: diag(2, 4) halves and quarters f, and [[2, 1], [0, 1]] mixes it.
        let cases = [
            ("diagonal", diagonal_mass(), [1.0, 2.0], [-0.5, -0.5]),
            ("general", general_mass(), [1.0, 0.5], [-0.25, -0.5]),
        ];
        for (name, mass, y0, expected) in cases {
            let prepared = PreparedSolver::new(
                ode_with_mass_and_sens(mass),
                SolverConfig {
                    store_yp: true,
                    ..SolverConfig::new(1e-8, &[1e-8, 1e-8])
                },
            )
            .expect("prepare");
            let result = prepared
                .solve(
                    SolveRequest::new(&[0.0, 0.5, 1.0]),
                    InputSet::new(&y0, &[1.0]),
                )
                .expect("solve");
            let yp = result.yp.expect("yp requested");
            assert_eq!(yp[..2], expected, "{name} M");
        }
    }

    #[test]
    fn a_breakpoint_restart_refreshes_a_pure_ode_dy_against_its_mass() {
        let a = 2.0;
        for (name, mass) in [
            ("identity", identity_mass_matrix(2)),
            ("general", general_mass()),
        ] {
            let m = mass.clone();
            let prepared = PreparedSolver::new(
                ode_with_mass_and_sens(mass),
                SolverConfig::new(1e-8, &[1e-8, 1e-8]),
            )
            .expect("prepare");
            let inputs = [a];
            let set = InputSet::new(&[1.0, 2.0], &inputs);
            let problem = prepared.build_problem(set, 0.0, false).expect("build");
            let state = problem.bdf_state::<SparseLu>().expect("state");
            let mut solver = problem.bdf_solver::<SparseLu>(state).expect("solver");
            // Step away from t0 so `dy` holds a BDF slope rather than its initial seed.
            solver.solve_dense(&[0.0, 0.5, 1.0]).expect("solve");

            let residual = |y: &[f64], dy: &[f64]| {
                (0..2)
                    .map(|row| (m.row_dot(row, dy) + a * y[row]).abs())
                    .fold(0.0, f64::max)
            };
            let state = solver.state();
            let stale = residual(lane(state.y), lane(state.dy));
            BreakpointRestarter::new(&problem.ic_options)
                .restart(&mut solver, 2.0)
                .expect("restart");

            let state = solver.state();
            let after = residual(lane(state.y), lane(state.dy));
            assert!(
                stale > 1e-12,
                "{name} M: fixture is vacuous, dy already solved M dy = f"
            );
            assert!(
                after <= 1e-14,
                "{name} M: M dy - f = {after} after the restart"
            );
        }
    }

    #[test]
    // Every column is the untouched start state.
    fn a_span_that_never_leaves_t0_reports_every_column_at_the_start() {
        let prepared = build_decay_param_output_event_storing_yp(true);
        for t_eval in [&[0.0][..], &[0.0, 0.0]] {
            let base = SolveRequest::new(t_eval).with_stop_times(t_eval);
            for request in [
                base,
                base.with_outputs(),
                base.with_sensitivities(),
                base.with_outputs().with_sensitivities(),
            ] {
                let result = prepared
                    .solve(request, InputSet::new(&[1.0], &[1.0]))
                    .expect("a span of zero length must not be an error");
                assert_eq!(result.t, t_eval, "{request:?}");
                assert_eq!(result.termination, Termination::Completed);
                let expected: f64 = if request.outputs { 2.0 } else { 1.0 };
                assert!(
                    result.y.iter().all(|y| y.to_bits() == expected.to_bits()),
                    "{request:?}"
                );
                // dy/dt = -a y at y = a = 1; an outputs trajectory stores no yp.
                let yp = result.yp.unwrap_or_default();
                assert_eq!(yp.len(), if request.outputs { 0 } else { t_eval.len() });
                assert!(
                    yp.iter().all(|d| d.to_bits() == (-1.0f64).to_bits()),
                    "{request:?}"
                );
                if let Some(blocks) = &result.sensitivities {
                    assert!(blocks[0].iter().all(|&s| s == 0.0), "{request:?}");
                }
            }
        }
    }

    #[test]
    fn output_points_within_round_off_of_a_segment_end_are_all_reported() {
        // Points a few ULPs below the end each still get a column of their own.
        let prepared = build_decay_param_output_event();
        for i in 0..100 {
            let t_end = 1e-6 * (0.2 + 0.0123 * f64::from(i));
            for k in 0..=4 {
                let below = f64::from_bits(t_end.to_bits() - k);
                let t_eval = [0.0, below, t_end];
                for request in [
                    SolveRequest::new(&t_eval),
                    SolveRequest::new(&t_eval).with_sensitivities(),
                ] {
                    let result = prepared
                        .solve(request, InputSet::new(&[1.0], &[1e-3]))
                        .expect("solve");
                    assert_eq!(result.t, t_eval, "t_end = {t_end}, k = {k}");
                }
            }
        }
    }

    #[test]
    fn solve_empty_t_eval_returns_error_not_panic() {
        let prepared = build_small_dae_prepared_with_sens();
        let (y0, inputs, _t) = small_dae_setup();
        let err = prepared
            .solve(SolveRequest::new(&[]), InputSet::new(&y0, &inputs))
            .expect_err("empty t_eval must be a returned error, not a panic");
        assert!(
            matches!(err, CoreError::EmptyTimePoints),
            "expected EmptyTimePoints, got: {err:?}"
        );
    }

    #[test]
    fn an_unsorted_or_non_finite_t_eval_is_an_error_not_a_wrong_trajectory() {
        let prepared = build_small_dae_prepared_with_sens();
        let (y0, inputs, _t) = small_dae_setup();
        let rejected = |t_eval: &[f64]| {
            prepared
                .solve(SolveRequest::new(t_eval), InputSet::new(&y0, &inputs))
                .expect_err("a bad t_eval must be an error, not a trajectory")
        };
        for t_eval in [[0.0, 2.0, 1.0], [0.0, 0.5, 0.2]] {
            let err = rejected(&t_eval);
            assert!(
                matches!(err, CoreError::UnsortedTimePoints { index: 2, .. }),
                "{t_eval:?}: {err:?}"
            );
        }
        // -inf once reported every column at the start state; +inf integrated to y = 0.
        for (t_eval, index) in [
            (vec![0.0, f64::NAN, 1.0], 1),
            (vec![f64::NEG_INFINITY, 0.0], 0),
            (vec![0.0, f64::INFINITY], 1),
            (vec![f64::NAN], 0),
        ] {
            let err = rejected(&t_eval);
            assert!(
                matches!(err, CoreError::NonFiniteTimePoint { index: i, .. } if i == index),
                "{t_eval:?}: {err:?}"
            );
        }
    }

    #[test]
    fn output_solves_reject_a_model_without_output_variables() {
        let prepared = build_small_dae_prepared_with_sens(); // no outputs
        let (y0, inputs, t_eval) = small_dae_setup();
        let err = prepared
            .solve(
                SolveRequest::new(&t_eval).with_outputs(),
                InputSet::new(&y0, &inputs),
            )
            .expect_err("an outputs solve on a model with none must be an error");
        assert!(
            matches!(err, CoreError::NoOutputVariables),
            "expected NoOutputVariables, got: {err:?}"
        );
        let err = prepared
            .solve(
                SolveRequest::new(&t_eval)
                    .with_outputs()
                    .with_sensitivities(),
                InputSet::new(&y0, &inputs),
            )
            .expect_err("an outputs sensitivity solve on a model with none must be an error");
        assert!(
            matches!(err, CoreError::NoOutputVariables),
            "expected NoOutputVariables, got: {err:?}"
        );
    }

    #[test]
    fn solve_repeated_t_eval_still_solves() {
        let prepared = build_small_dae_prepared_with_sens();
        let (y0, inputs, _t) = small_dae_setup();
        let t_eval = vec![0.0, 0.2, 0.2, 0.4];
        let r = prepared
            .solve(SolveRequest::new(&t_eval), InputSet::new(&y0, &inputs))
            .expect("a repeated time must still solve");
        assert_eq!(r.t.len(), t_eval.len());
    }

    #[test]
    fn solve_y0_length_mismatch_returns_error_not_panic() {
        let prepared = build_small_dae_prepared_with_sens(); // n_states = 2
        let (_y0, inputs, t_eval) = small_dae_setup();
        let err = prepared
            .solve(SolveRequest::new(&t_eval), InputSet::new(&[1.0], &inputs))
            .expect_err("y0 length mismatch must be a returned error, not a panic");
        assert!(
            matches!(
                err,
                CoreError::Y0Length {
                    got: 1,
                    expected: 2
                }
            ),
            "expected Y0Length {{ got: 1, expected: 2 }}, got: {err:?}"
        );
    }

    #[test]
    fn solve_inputs_length_mismatch_is_a_clear_input_error() {
        let prepared = build_small_dae_prepared_with_sens(); // needs 1 packed input
        let (y0, _inputs, t_eval) = small_dae_setup();
        let err = prepared
            .solve(SolveRequest::new(&t_eval), InputSet::new(&y0, &[]))
            .expect_err("too-short inputs must be an error");
        assert!(
            matches!(
                err,
                CoreError::InputsLength {
                    got: 0,
                    expected: 1
                }
            ),
            "expected InputsLength {{ got: 0, expected: 1 }}, got: {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("inputs") && msg.contains("parameter"),
            "expected a clear inputs-length error, got: {msg}"
        );
    }

    #[test]
    fn an_atol_of_another_length_is_rejected() {
        let model = build_small_dae_with_param(); // n_states = 2
        let err = PreparedSolver::new(model, SolverConfig::new(1e-8, &[1e-8]))
            .expect_err("atol length mismatch must be a returned error");
        assert!(
            matches!(
                err,
                CoreError::AtolLength {
                    got: 1,
                    expected: 2
                }
            ),
            "expected AtolLength {{ got: 1, expected: 2 }}, got: {err:?}"
        );
    }

    #[test]
    fn tolerances_idas_would_reject_are_rejected_up_front() {
        let good = [1e-8, 1e-8];
        let cases = [
            (f64::NAN, good, "rtol", None),
            (f64::INFINITY, good, "rtol", None),
            (-1e-8, good, "rtol", None),
            (1e-8, [1e-8, f64::NAN], "atol", Some(1)),
            (1e-8, [f64::NEG_INFINITY, 1e-8], "atol", Some(0)),
            (1e-8, [1e-8, -1e-8], "atol", Some(1)),
            (0.0, [1e-8, 0.0], "atol", Some(1)),
        ];
        for (rtol, atol, name, index) in cases {
            let err =
                PreparedSolver::new(build_small_dae_with_param(), SolverConfig::new(rtol, &atol))
                    .expect_err("an invalid tolerance must be rejected");
            assert!(
                matches!(err, CoreError::Tolerance { name: n, index: i, .. } if n == name && i == index),
                "rtol={rtol}, atol={atol:?}: got {err:?}"
            );
        }
        let err = PreparedSolver::new(
            build_small_dae_with_param(),
            SolverConfig::new(0.0, &[1e-8, 0.0]),
        )
        .expect_err("rtol and atol both zero");
        assert_eq!(
            err.to_string(),
            "atol[1] = 0 is not a valid tolerance: rtol and atol must be finite and >= 0, and not both zero"
        );
    }

    #[test]
    fn a_mass_non_zero_beside_a_zero_diagonal_is_refused() {
        // `M[1][1]` is zero, with `M[0][1]` set in its column, then `M[1][0]` in its row.
        for (indptr, indices) in [(vec![0, 2, 2], vec![0, 1]), (vec![0, 1, 2], vec![0, 0])] {
            let mut arena = Arena::new();
            let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
            let mass = CsrData::try_new(indptr, indices, vec![1.0, 1.0], Shape::matrix(2, 2))
                .expect("a valid mass matrix");
            let err = PreparedSolver::new(
                compile(&arena, y, mass, 2, 0),
                SolverConfig::new(1e-6, &[1e-8; 2]),
            )
            .expect_err("diffsol's consistent-state solve would drop the off-diagonal entry");
            assert!(
                matches!(err, CoreError::MassNotSemiExplicit { state: 1 }),
                "{err:?}"
            );
        }
    }

    #[test]
    fn a_zero_rtol_or_a_zero_atol_alone_is_a_valid_tolerance() {
        for (rtol, atol) in [(0.0, [1e-8, 1e-8]), (1e-8, [0.0, 1e-8])] {
            PreparedSolver::new(build_small_dae_with_param(), SolverConfig::new(rtol, &atol))
                .expect("IDAS accepts a zero on one side");
        }
    }

    /// Check sensitivity block 0 against a central difference at the final time.
    ///
    /// `perturbed(h)` is the `(y0, inputs)` the parameter moved by `h` gives.
    fn assert_matches_fd(
        prepared: &PreparedSolver,
        set: InputSet<'_>,
        perturbed: impl Fn(f64) -> (Vec<f64>, Vec<f64>),
    ) -> SolveOutcome {
        let (_, _, t_eval) = small_dae_setup();
        let outcome = prepared
            .solve(SolveRequest::new(&t_eval).with_sensitivities(), set)
            .expect("sensitivity solve failed");
        let h = 1e-6;
        let [plus, minus] = [h, -h].map(|step| {
            let (y0, inputs) = perturbed(step);
            prepared
                .solve(SolveRequest::new(&t_eval), InputSet::new(&y0, &inputs))
                .expect("perturbed solve failed")
        });
        let last = (t_eval.len() - 1) * outcome.n_rows;
        for row in 0..outcome.n_rows {
            let fd = (plus.y[last + row] - minus.y[last + row]) / (2.0 * h);
            let got = blocks(&outcome)[0][last + row];
            assert!((got - fd).abs() < 2e-7, "row {row}: got {got}, fd {fd}");
        }
        outcome
    }

    #[test]
    fn a_sensitivity_request_matches_finite_difference_on_inputs() {
        let prepared = build_small_dae_prepared_with_sens();
        let (y0, inputs, _) = small_dae_setup();
        assert_matches_fd(&prepared, InputSet::new(&y0, &inputs), |h| {
            (y0.clone(), vec![inputs[0] + h])
        });
    }

    #[test]
    fn a_subset_sens_solve_integrates_only_the_requested_column() {
        // [b] is a non-prefix subset: it catches a truncating seed that [a] would hide.
        let (y0, inputs) = ([1.0, 0.0], [1.0, 0.5]);
        for param in [0, 1] {
            let model = build_small_dae_two_inputs(&[ParamIdx::from_usize(param)]);
            let prepared = PreparedSolver::new(model, SolverConfig::new(1e-8, &[1e-8, 1e-8]))
                .expect("prepare");
            let outcome = assert_matches_fd(&prepared, InputSet::new(&y0, &inputs), |h| {
                let mut moved = inputs.to_vec();
                moved[param] += h;
                (y0.to_vec(), moved)
            });
            assert_eq!(blocks(&outcome).len(), 1, "2 inputs, 1 requested");
        }
    }

    #[test]
    fn seeded_y0_sens_matches_finite_difference_through_the_initial_condition() {
        // y0 itself is `a`, so d/da picks up the seed as well as the rhs term.
        let prepared = build_small_dae_prepared_with_sens();
        let a = 1.0;
        let (y0, inputs) = ([a, a], [a]);
        let seeded = assert_matches_fd(
            &prepared,
            InputSet::new(&y0, &inputs).with_sens_seed(&[1.0, 1.0]),
            |h| (vec![a + h, a + h], vec![a + h]),
        );

        let (_, _, t_eval) = small_dae_setup();
        let unseeded = prepared
            .solve(
                SolveRequest::new(&t_eval).with_sensitivities(),
                InputSet::new(&y0, &inputs),
            )
            .expect("unseeded sensitivity solve failed");
        let last = (t_eval.len() - 1) * seeded.n_rows;
        assert!(
            (blocks(&unseeded)[0][last] - blocks(&seeded)[0][last]).abs() > 1e-3,
            "the seed has to move the answer, else the test proves nothing",
        );
    }

    #[test]
    fn a_sensitivity_request_without_sensitivity_params_is_an_error() {
        // Reported as itself, ahead of the seed and row space.
        let prepared =
            PreparedSolver::new(decay(), SolverConfig::new(1e-8, &[1e-8])).expect("prepare");
        let request = SolveRequest::new(&[0.0, 0.1]).with_sensitivities();
        let set = InputSet::new(&[1.0], &[]);
        for (request, set) in [
            (request, set),
            (request, set.with_sens_seed(&[0.5])),
            (request.with_outputs(), set),
        ] {
            let err = prepared
                .solve(request, set)
                .expect_err("a sensitivity request the model cannot supply must be an error");
            assert!(
                matches!(err, CoreError::NoSensitivityParams),
                "{request:?}, {set:?}: got {err:?}"
            );
        }
    }

    /// The shared decay fixture, its sensitivities too held to tolerances tight enough for
    /// analytic checks.
    fn build_decay_param_output_event() -> PreparedSolver {
        build_decay_param_output_event_storing_yp(false)
    }

    /// [`build_decay_param_output_event`], storing `yp` when `store_yp`.
    fn build_decay_param_output_event_storing_yp(store_yp: bool) -> PreparedSolver {
        PreparedSolver::new(
            decay_with_output_and_event(),
            SolverConfig {
                sens_error_control: true,
                store_yp,
                ..SolverConfig::new(1e-10, &[1e-10])
            },
        )
        .expect("PreparedSolver failed")
    }

    /// Two states, three outputs, one sensitivity parameter and an event: row spaces differ.
    fn build_two_state_three_output_with_sens() -> PreparedSolver {
        let mut arena = Arena::new();
        let y0 = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let y1 = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let neg = arena.alloc(Node::Scalar(-1.0));
        let neg_a = arena.alloc(Node::Mul(neg, a));
        let two = arena.alloc(Node::Scalar(2.0));
        let neg_two_a = arena.alloc(Node::Mul(neg_a, two));
        let rhs = {
            let d0 = arena.alloc(Node::Mul(neg_a, y0));
            let d1 = arena.alloc(Node::Mul(neg_two_a, y1));
            arena.alloc(Node::Concat(vec![d0, d1]))
        };
        let mass = identity_mass_matrix(2);
        let mut model = compile_with_sens(&arena, rhs, mass, 2, 1, &[ParamIdx::new(0)]);
        let out0 = arena.alloc(Node::Mul(two, y0));
        let out1 = arena.alloc(Node::Add(y0, y1));
        let out2 = arena.alloc(Node::Mul(two, y1));
        model
            .set_observables(ObservableKind::Outputs, &arena, &[out0, out1, out2])
            .expect("valid outputs");
        let threshold = arena.alloc(Node::Scalar(0.4));
        let event = arena.alloc(Node::Sub(y0, threshold));
        model
            .set_observables(ObservableKind::Events, &arena, &[event])
            .expect("a valid event");

        PreparedSolver::new(
            model,
            SolverConfig {
                store_yp: true,
                ..SolverConfig::new(1e-10, &[1e-10, 1e-10])
            },
        )
        .expect("PreparedSolver failed")
    }

    #[test]
    fn every_payload_combination_honours_one_layout_contract() {
        let prepared = build_two_state_three_output_with_sens();
        let (n_states, n_outputs) = (2, 3);
        // Runs past the event at y0 = 0.4, so every combination terminates on a root.
        let t_eval: Vec<f64> = (0..=40).map(|i| f64::from(i) * 0.05).collect();
        let set = InputSet::new(&[1.0, 1.0], &[1.0]);

        for outputs in [false, true] {
            for sensitivities in [false, true] {
                let mut request = SolveRequest::new(&t_eval);
                if outputs {
                    request = request.with_outputs();
                }
                if sensitivities {
                    request = request.with_sensitivities();
                }
                let label = format!("outputs={outputs}, sensitivities={sensitivities}");
                let outcome = prepared.solve(request, set).expect(&label);

                let expected_rows = if outputs { n_outputs } else { n_states };
                assert_eq!(outcome.n_rows, expected_rows, "{label}: row space");
                assert_eq!(
                    outcome.y.len(),
                    outcome.n_rows * outcome.t.len(),
                    "{label}: trajectory size"
                );

                assert_eq!(outcome.yp.is_some(), !outputs, "{label}: yp presence");
                if let Some(yp) = &outcome.yp {
                    assert_eq!(yp.len(), outcome.y.len(), "{label}: yp layout");
                }

                assert_eq!(
                    outcome.sensitivities.is_some(),
                    sensitivities,
                    "{label}: sensitivity presence"
                );
                if let Some(blocks) = &outcome.sensitivities {
                    assert_eq!(blocks.len(), 1, "{label}: one block per parameter");
                    for (i, block) in blocks.iter().enumerate() {
                        assert_eq!(block.len(), outcome.y.len(), "{label}: block {i} layout");
                    }
                }

                let Termination::Event { t: t_event, .. } = outcome.termination else {
                    panic!("{label}: the event should have fired");
                };
                assert_eq!(
                    t_event,
                    outcome.t[outcome.t.len() - 1],
                    "{label}: the trajectory should end at the root"
                );
                let y_event = outcome.y_event.as_ref().expect("y_event missing");
                assert_eq!(y_event.len(), n_states, "{label}: y_event is a full state");
                if outputs {
                    // The root column holds the outputs of the very state y_event reports.
                    let root = &outcome.y[outcome.y.len() - n_outputs..];
                    let (y0, y1) = (y_event[0], y_event[1]);
                    assert_eq!(root, [2.0 * y0, y0 + y1, 2.0 * y1], "{label}");
                }
            }
        }
    }

    #[test]
    // Bit-identical is the property under test.
    fn a_row_space_change_leaves_the_termination_fields_untouched() {
        let prepared = build_two_state_three_output_with_sens();
        let t_eval: Vec<f64> = (0..=40).map(|i| f64::from(i) * 0.05).collect();
        let set = InputSet::new(&[1.0, 1.0], &[1.0]);

        let states = prepared
            .solve(SolveRequest::new(&t_eval), set)
            .expect("state solve failed");
        let outputs = prepared
            .solve(SolveRequest::new(&t_eval).with_outputs(), set)
            .expect("output solve failed");

        assert_eq!(bits(&states.t), bits(&outputs.t));
        assert_eq!(states.t.len(), outputs.t.len());
        assert_eq!(states.termination, outputs.termination);
        assert_eq!(
            states.y_event.as_deref().map(bits),
            outputs.y_event.as_deref().map(bits)
        );
        assert_eq!(
            states.statistics.solver.number_of_steps,
            outputs.statistics.solver.number_of_steps
        );
    }

    #[test]
    // Bit-identical is the property under test: doubling is exact.
    fn an_outputs_request_keeps_every_column_across_batch_windows() {
        // Two full windows and a partial one, ending before the event at t = ln 2.5.
        let prepared = build_decay_param_output_event();
        let n_points = 2 * OUTPUT_BATCH_LANES + 3;
        let t_eval: Vec<f64> = (0..n_points).map(|i| i as f64 * 1e-3).collect();
        let set = InputSet::new(&[1.0], &[1.0]);

        let states = prepared
            .solve(SolveRequest::new(&t_eval), set)
            .expect("state solve failed");
        let outputs = prepared
            .solve(SolveRequest::new(&t_eval).with_outputs(), set)
            .expect("output solve failed");

        assert_eq!(outputs.termination, Termination::Completed);
        assert_eq!(outputs.t, t_eval);
        let doubled: Vec<f64> = states.y.iter().map(|y| 2.0 * y).collect();
        assert_eq!(bits(&outputs.y), bits(&doubled));
    }

    #[test]
    fn an_outputs_sensitivity_request_matches_analytic() {
        // Stops before the event at t = ln 2.5, so this is the final-time path.
        let prepared = build_decay_param_output_event();
        let t_eval: Vec<f64> = (0..=5).map(|i| f64::from(i) * 0.1).collect();
        let r = prepared
            .solve(
                SolveRequest::new(&t_eval)
                    .with_outputs()
                    .with_sensitivities(),
                InputSet::new(&[1.0], &[1.0]),
            )
            .expect("outputs sensitivity solve failed");

        assert_eq!(r.termination, Termination::Completed);
        assert_eq!(r.n_rows, 1);
        assert_eq!(blocks(&r).len(), 1);
        assert_eq!(blocks(&r)[0].len(), r.t.len());
        for (j, &t) in r.t.iter().enumerate() {
            let out = r.y[j];
            let sens = blocks(&r)[0][j];
            let expected_out = 2.0 * (-t).exp();
            let expected_sens = -2.0 * t * (-t).exp();
            assert!(
                (out - expected_out).abs() < 2e-10,
                "t={t}: out={out}, want {expected_out}"
            );
            assert!(
                (sens - expected_sens).abs() < 1e-9,
                "t={t}: d(out)/da={sens}, want {expected_sens}"
            );
        }
        let y_event = r.y_event.expect("terminal state missing");
        assert_eq!(y_event.len(), 1);
        assert!(
            (y_event[0] - (-0.5f64).exp()).abs() < 1e-10,
            "terminal state {} diverges from exp(-0.5)",
            y_event[0]
        );
    }

    #[test]
    fn solve_event_reports_grid_times_then_the_root() {
        let prepared = build_decay_param_output_event();
        let t_eval: Vec<f64> = (0..=20).map(|i| f64::from(i) * 0.1).collect();
        let r = prepared
            .solve(SolveRequest::new(&t_eval), InputSet::new(&[1.0], &[1.0]))
            .expect("solve failed");

        let Termination::Event { t: t_event, .. } = r.termination else {
            panic!("expected event termination");
        };
        assert!((t_event - 2.5f64.ln()).abs() < 5e-9, "t_event = {t_event}");
        let drained = t_eval.iter().filter(|&&t| t < t_event).count();
        assert_eq!(
            r.t.len(),
            drained + 1,
            "one root column past the grid points"
        );
        assert_eq!(r.n_rows, 1);
        for (j, (&got, &want)) in r.t.iter().zip(&t_eval).take(drained).enumerate() {
            assert_eq!(got, want, "column {j} moved off its requested time");
        }
        assert_eq!(r.t[drained], t_event, "last column is not the root time");
        let y_root = r.y[drained];
        assert!((y_root - 0.4).abs() < 5e-14, "y at the root={y_root}");
        let y_event = r.y_event.expect("y_event missing");
        assert!((y_event[0] - 0.4).abs() < 5e-14, "y_event={}", y_event[0]);
    }

    #[test]
    fn a_root_on_a_grid_time_files_one_column() {
        let prepared = build_decay_param_output_event();
        let set = InputSet::new(&[1.0], &[1.0]);
        let first = prepared
            .solve(SolveRequest::new(&[0.0, 2.0]), set)
            .expect("solve failed");
        let Termination::Event { t: t_root, .. } = first.termination else {
            panic!("expected event termination");
        };
        // Interior grid times are only interpolated, so the same steps find the same root.
        let t_eval = [0.0, 0.5, t_root, 1.5, 2.0];
        let plain = SolveRequest::new(&t_eval);

        for request in [plain, plain.with_outputs()] {
            let r = prepared.solve(request, set).expect("solve failed");

            let Termination::Event { t, .. } = r.termination else {
                panic!("expected event termination, {request:?}");
            };
            assert_eq!(t, t_root, "{request:?}");
            assert_eq!(r.t, [0.0, 0.5, t_root], "{request:?}");
        }
    }

    #[test]
    fn the_termination_names_the_event_that_ended_the_solve() {
        // dy/dt = -y with events y - 0.1 and y - 0.5: the second is crossed first.
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let neg = arena.alloc(Node::Scalar(-1.0));
        let rhs = arena.alloc(Node::Mul(neg, y));
        let mut model = compile(&arena, rhs, identity_mass_matrix(1), 1, 0);
        let events = [0.1, 0.5].map(|threshold| {
            let threshold = arena.alloc(Node::Scalar(threshold));
            arena.alloc(Node::Sub(y, threshold))
        });
        model
            .set_observables(ObservableKind::Events, &arena, &events)
            .expect("valid events");
        let prepared =
            PreparedSolver::new(model, SolverConfig::new(1e-10, &[1e-10])).expect("prepare");
        let t_eval: Vec<f64> = (0..=30).map(|i| f64::from(i) * 0.1).collect();

        // From 0.05 both are violated at the start; the further below zero is reported.
        for (y0, t_root) in [(1.0, 2.0f64.ln()), (0.3, 0.0), (0.05, 0.0)] {
            let result = prepared
                .solve(SolveRequest::new(&t_eval), InputSet::new(&[y0], &[]))
                .expect("solve");
            let Termination::Event { t, index } = result.termination else {
                panic!("y0 = {y0}: an event should have fired");
            };
            assert_eq!(index, 1, "y0 = {y0}");
            assert!((t - t_root).abs() < 5e-9, "y0 = {y0}: t = {t}");
        }
    }

    #[test]
    fn every_solve_path_reports_its_own_integration_time() {
        let prepared = build_decay_param_output_event();
        let t_eval: Vec<f64> = (0..=5).map(|i| f64::from(i) * 0.1).collect();
        let base = SolveRequest::new(&t_eval);
        for request in [
            base,
            base.with_outputs(),
            base.with_sensitivities(),
            base.with_outputs().with_sensitivities(),
        ] {
            let statistics = prepared
                .solve(request, InputSet::new(&[1.0], &[1.0]))
                .expect("solve")
                .statistics;
            assert!(
                statistics.integration_time_secs > 0.0,
                "{request:?} reported no integration time",
            );
            assert!(
                statistics.integration_time_secs
                    >= statistics.ic_time_secs + statistics.solver_setup_time_secs,
                "{request:?} reported less time than the phases it contains",
            );
        }
    }

    #[test]
    fn yp_is_absent_unless_requested() {
        let prepared = build_small_dae_prepared_with_sens();
        let (y0, inputs, t_eval) = small_dae_setup();
        let result = prepared
            .solve(SolveRequest::new(&t_eval), InputSet::new(&y0, &inputs))
            .expect("solve");
        assert!(result.yp.is_none());
    }

    #[test]
    fn the_root_column_carries_the_wound_back_derivative() {
        // yp must be the root-time slope after state_mut_back, not the overshot step's.
        let prepared = build_decay_param_output_event_storing_yp(true);
        let t_eval: Vec<f64> = (0..=20).map(|i| f64::from(i) * 0.1).collect();
        let r = prepared
            .solve(SolveRequest::new(&t_eval), InputSet::new(&[1.0], &[1.0]))
            .expect("solve failed");
        assert!(matches!(r.termination, Termination::Event { .. }));
        let yp = r.yp.expect("yp requested");
        let root = r.t.len() - 1;
        assert!(
            (yp[root] - (-0.4)).abs() < 2e-9,
            "yp at the y = 0.4 root is {}, want -0.4",
            yp[root],
        );
    }

    #[test]
    fn an_outputs_sensitivity_request_ends_at_the_event_root() {
        // Runs past the event at y = 0.4 (t = ln 2.5), where dy/da = -t y.
        let prepared = build_decay_param_output_event();
        let t_eval: Vec<f64> = (0..=20).map(|i| f64::from(i) * 0.1).collect();
        let r = prepared
            .solve(
                SolveRequest::new(&t_eval)
                    .with_outputs()
                    .with_sensitivities(),
                InputSet::new(&[1.0], &[1.0]),
            )
            .expect("outputs sensitivity solve failed");

        let Termination::Event { t: t_event, .. } = r.termination else {
            panic!("expected event termination");
        };
        let ln2p5 = 2.5f64.ln();
        assert!(
            (t_event - ln2p5).abs() < 2e-9,
            "t_event={t_event}, want {ln2p5}"
        );
        assert_eq!(blocks(&r)[0].len(), r.t.len());
        let y_event = r.y_event.as_deref().expect("y_event missing");
        assert!(
            (y_event[0] - 0.4).abs() < 5e-14,
            "y_event={}, expected state 0.4",
            y_event[0]
        );
        let out_last = r.y[r.t.len() - 1];
        assert!((out_last - 0.8).abs() < 5e-14, "out at root={out_last}");
        let sens_last = blocks(&r)[0][r.t.len() - 1];
        let expected = -2.0 * t_event * 0.4;
        assert!(
            (sens_last - expected).abs() < 1e-8,
            "d(out)/da at root={sens_last}, want {expected}"
        );

        let start = r.y_start_sens.as_deref().expect("y_start_sens missing");
        let end = r.y_event_sens.as_deref().expect("y_event_sens missing");
        assert_eq!((start.len(), start[0].len()), (1, 1));
        assert_eq!((end.len(), end[0].len()), (1, 1));
        assert_eq!(start[0][0], 0.0, "dy/da at start");
        let expected = -t_event * 0.4;
        assert!(
            (end[0][0] - expected).abs() < 5e-9,
            "dy/da at root={}, want {expected}",
            end[0][0]
        );
    }

    #[test]
    fn end_state_sensitivities_follow_y_event() {
        // Ends before the event: only the outputs request reports a (terminal) y_event.
        let prepared = build_decay_param_output_event();
        let t_eval = [0.0, 0.25, 0.5];
        for outputs in [false, true] {
            let request = SolveRequest::new(&t_eval).with_sensitivities();
            let request = if outputs {
                request.with_outputs()
            } else {
                request
            };
            let r = prepared
                .solve(request, InputSet::new(&[1.0], &[1.0]))
                .expect("sensitivity solve failed");
            assert!(r.y_start_sens.is_some());
            assert_eq!(r.y_event.is_some(), outputs);
            assert_eq!(r.y_event_sens.is_some(), outputs);
            if let Some(end) = r.y_event_sens.as_deref() {
                let expected = -0.5 * (-0.5f64).exp();
                assert!(
                    (end[0][0] - expected).abs() < 5e-10,
                    "dy/da at t=0.5 is {}, want {expected}",
                    end[0][0]
                );
            }
        }

        let r = prepared
            .solve(
                SolveRequest::new(&t_eval).with_outputs(),
                InputSet::new(&[1.0], &[1.0]),
            )
            .expect("outputs solve failed");
        assert!(r.y_start_sens.is_none() && r.y_event_sens.is_none());
    }

    /// The two-input fixture prepared with the given sensitivity subset.
    fn two_input_prepared(sens: &[ParamIdx]) -> PreparedSolver {
        let model = build_small_dae_two_inputs(sens);
        let prepared = PreparedSolver::new(model, SolverConfig::new(1e-8, &[1e-8, 1e-8]))
            .expect("PreparedSolver failed");
        assert_eq!(prepared.compiled.n_sens_params(), sens.len());
        prepared
    }

    /// The equations of `prepared` at `y0` over its sensitivity subset.
    fn rhs_at_y0(prepared: &PreparedSolver) -> Equations<'_> {
        prepared.test_equations(InputSet::new(&[1.0, 0.0], &[1.0, 0.5]))
    }

    fn dense_columns(m: &FaerSparseMat<f64>, n: usize, ncols: usize) -> Vec<f64> {
        let mut got = vec![0.0; n * ncols];
        let (indices, values) = m.triplet_iter();
        for ((i, j), val) in indices.zip(values) {
            got[j * n + i] = val;
        }
        got
    }

    #[test]
    fn rhs_sens_assembles_the_requested_subset_in_order() {
        // Reordered subset [b, a]: column order follows the subset, not the input vector.
        let prepared = two_input_prepared(&[ParamIdx::new(1), ParamIdx::new(0)]);
        let eqn = rhs_at_y0(&prepared);
        let rhs = eqn.rhs();
        let ctx = *rhs.context();
        let mut x = FaerVec::<f64>::zeros(2, ctx);
        x.set_index(0, 1.0);
        let (n, np) = (rhs.nout(), rhs.nparams());
        assert_eq!(np, 2);
        // f = [-a*y + b, y - z], so df/db = [1, 0] and df/da = [-y, 0] = [-1, 0].
        let expected = [1.0, 0.0, -1.0, 0.0];

        let mut m = FaerSparseMat::<f64>::new_from_sparsity(n, np, rhs.sens_sparsity(), ctx);
        rhs.sens_inplace(&x, 0.0, &mut m);
        assert_eq!(dense_columns(&m, n, np), expected);

        let mut v = FaerVec::<f64>::zeros(np, ctx);
        let mut col = FaerVec::<f64>::zeros(n, ctx);
        for j in 0..np {
            v.set_index(j, 1.0);
            rhs.sens_mul_inplace(&x, 0.0, &v, &mut col);
            assert_eq!(lane(&col), &expected[j * n..(j + 1) * n], "column {j}");
            v.set_index(j, 0.0);
        }
    }

    #[test]
    fn sens_inplace_runs_one_primal_pass_regardless_of_k() {
        let one = [ParamIdx::new(0)];
        let two = [ParamIdx::new(1), ParamIdx::new(0)];
        for sens in [&one[..], &two[..]] {
            let prepared = two_input_prepared(sens);
            let eqn = rhs_at_y0(&prepared);
            let rhs = eqn.rhs();
            let ctx = *rhs.context();
            let mut x = FaerVec::<f64>::zeros(2, ctx);
            x.set_index(0, 1.0);

            eqn.workspace.borrow_mut().sens_primal_passes = 0;
            let (n, np) = (rhs.nout(), rhs.nparams());
            assert_eq!(np, sens.len(), "subset width should equal k");
            let mut m = FaerSparseMat::<f64>::new_from_sparsity(n, np, rhs.sens_sparsity(), ctx);
            rhs.sens_inplace(&x, 0.0, &mut m);

            assert_eq!(eqn.workspace.borrow().sens_primal_passes, 1, "k = {np}");
        }
    }

    #[test]
    fn a_wrongly_sized_y0_sens_is_an_error_not_a_panic() {
        let prepared = build_small_dae_prepared_with_sens();
        let (y0, inputs, t_eval) = small_dae_setup();
        let err = prepared
            .solve(
                SolveRequest::new(&t_eval).with_sensitivities(),
                InputSet::new(&y0, &inputs).with_sens_seed(&[1.0]),
            )
            .expect_err("a 1-entry seed for a 2-state model must be rejected");
        assert!(matches!(
            err,
            CoreError::Y0SensLength {
                got: 1,
                expected: 2
            }
        ));
    }

    #[test]
    fn sens_atol_tightens_differential_and_algebraic_states_alike() {
        let model = build_small_dae_two_inputs(&[ParamIdx::new(0)]);
        let prepared = PreparedSolver::new(
            model,
            SolverConfig {
                sens_atol_factor: 1e-3,
                sens_error_control: true,
                ..SolverConfig::new(1e-8, &[1e-8, 1e-8])
            },
        )
        .expect("PreparedSolver failed");
        // With a = 1, the parameter scale |a| leaves diffsol's tolerance at atol * factor.
        let set = InputSet::new(&[1.0, 1.0], &[1.0, 0.5]);
        let problem = prepared.build_problem(set, 0.0, true).expect("problem");
        let sens_atol = problem.sens_atol.as_ref().expect("under error control");
        assert_eq!(lane(sens_atol), [1e-8 * 1e-3, 1e-8 * 1e-3]);
    }

    #[test]
    fn a_zero_parameter_under_sensitivity_error_control_solves() {
        // diffsol's builder refuses a zero parameter scale, so |b| = 0 has to fall back.
        let prepared = PreparedSolver::new(
            build_small_dae_two_inputs(&[ParamIdx::new(1)]),
            SolverConfig {
                sens_error_control: true,
                ..SolverConfig::new(1e-10, &[1e-10, 1e-10])
            },
        )
        .expect("PreparedSolver failed");
        let t_eval = [0.0, 0.5, 1.0];

        let result = prepared
            .solve(
                SolveRequest::new(&t_eval).with_sensitivities(),
                InputSet::new(&[1.0, 1.0], &[1.0, 0.0]),
            )
            .expect("a zero parameter must still solve");

        // dy/dt = -y + b with z = y: both rows' dy/db at t = 1 is 1 - exp(-1).
        let expected = 1.0 - (-1.0f64).exp();
        let at_one = &blocks(&result)[0][4..];
        for (row, value) in at_one.iter().enumerate() {
            assert!((value - expected).abs() < 1e-7, "row {row}: {value}");
        }
    }

    #[test]
    fn a_non_positive_or_non_finite_sens_atol_factor_is_rejected() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let model = build_small_dae_two_inputs(&[ParamIdx::new(0)]);
            let config = SolverConfig {
                sens_atol_factor: bad,
                ..SolverConfig::new(1e-8, &[1e-8, 1e-8])
            };
            assert!(
                matches!(
                    PreparedSolver::new(model, config),
                    Err(CoreError::SensAtolFactor { .. })
                ),
                "factor {bad} should be rejected"
            );
        }
    }

    #[test]
    fn a_sensitivity_solve_reports_an_initial_condition_failure_as_itself() {
        // `0 = z^2 + 1` has no real root, whatever the sensitivity tolerances are.
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let z = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let neg = arena.alloc(Node::Scalar(-1.0));
        let neg_a = arena.alloc(Node::Mul(neg, a));
        let dydt = arena.alloc(Node::Mul(neg_a, y));
        let one = arena.alloc(Node::Scalar(1.0));
        let z2 = arena.alloc(Node::Mul(z, z));
        let constraint = arena.alloc(Node::Add(z2, one));
        let rhs = arena.alloc(Node::Concat(vec![dydt, constraint]));
        let mass = differential_then_algebraic_mass();
        let model = compile_with_sens(&arena, rhs, mass, 2, 1, &[ParamIdx::new(0)]);
        let prepared =
            PreparedSolver::new(model, SolverConfig::new(1e-8, &[1e-8, 1e-8])).expect("prepare");
        let err = prepared
            .solve(
                SolveRequest::new(&[0.0, 1.0]).with_sensitivities(),
                InputSet::new(&[1.0, 0.0], &[1.0]),
            )
            .expect_err("an inconsistent IC must fail");
        assert!(
            matches!(err, CoreError::Diffsol(_)),
            "expected the IC failure itself, got: {err:?}"
        );
    }

    /// `dy/dt = -y + k*p*(t > 0.5)` with sensitivities wrt `p`.
    ///
    /// At `p = 0` the state never sees the switch, but `ds/dt` jumps by `k` at `t = 0.5`.
    fn build_decay_with_a_switched_sensitivity(k: f64) -> CompiledModel {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let p = input(&mut arena, "p", 0, 0, 1);
        let neg = arena.alloc(Node::Scalar(-1.0));
        let decay = arena.alloc(Node::Mul(neg, y));
        let t = arena.alloc(Node::Time);
        let corner = arena.alloc(Node::Scalar(0.5));
        let after = arena.alloc(Node::NotEqualHeaviside(corner, t));
        let k = arena.alloc(Node::Scalar(k));
        let kp = arena.alloc(Node::Mul(k, p));
        let forcing = arena.alloc(Node::Mul(kp, after));
        let rhs = arena.alloc(Node::Add(decay, forcing));
        let mass = identity_mass_matrix(1);
        compile_with_sens(&arena, rhs, mass, 1, 1, &[ParamIdx::new(0)])
    }

    #[test]
    fn a_sensitivity_error_control_cannot_resolve_fails_the_solve() {
        let t_eval: Vec<f64> = (0..=10).map(|i| f64::from(i) * 0.1).collect();
        let set = InputSet::new(&[1.0], &[0.0]);
        let request = SolveRequest::new(&t_eval);
        // Resolving a jump of 1e6 in ds/dt takes a step below this floor.
        let options = SolverOptions {
            min_timestep: 1e-13,
            ..SolverOptions::default()
        };
        let prepare = |k| {
            PreparedSolver::new(
                build_decay_with_a_switched_sensitivity(k),
                SolverConfig {
                    options: options.clone(),
                    sens_error_control: true,
                    ..SolverConfig::new(1e-8, &[1e-8])
                },
            )
            .expect("prepare")
        };
        prepare(1.0)
            .solve(request.with_sensitivities(), set)
            .expect("a small jump must solve, else the test proves nothing");

        let sharp = prepare(1e6);
        sharp
            .solve(request, set)
            .expect("the state never sees the switch, so only the sensitivity can fail");
        let err = sharp
            .solve(request.with_sensitivities(), set)
            .expect_err("a sensitivity error control cannot resolve must fail the solve");
        assert!(matches!(err, CoreError::Diffsol(_)), "{err:?}");
    }

    #[test]
    fn a_jump_only_the_sensitivity_sees_needs_a_stop_time_or_error_control() {
        // PyBaMM brackets `t > 0.5` with 0.5 and the time one ULP above it.
        let above = f64::from_bits(0.5f64.to_bits() + 1);
        let t_eval = [0.0, 0.25, 0.5, above, 0.75, 1.0];
        let set = InputSet::new(&[1.0], &[0.0]);
        let request = SolveRequest::new(&t_eval).with_sensitivities();
        let exact = 1.0 - (-0.5f64).exp();
        let prepare = |sens_error_control| {
            let config = SolverConfig {
                sens_error_control,
                ..SolverConfig::new(1e-8, &[1e-8])
            };
            PreparedSolver::new(build_decay_with_a_switched_sensitivity(1.0), config)
                .expect("prepare")
        };
        let error = |prepared: &PreparedSolver, request: SolveRequest<'_>| {
            let outcome = prepared.solve(request, set).expect("solve");
            (blocks(&outcome)[0][t_eval.len() - 1] - exact).abs() / exact
        };

        // Uncontrolled, the steps follow the state, which never sees the jump.
        let hidden = error(&prepare(false), request);
        let stopped = error(&prepare(false), request.with_stop_times(&[0.5, above]));
        let controlled = error(&prepare(true), request);
        assert!(stopped < 1e-6, "a stop time resolves it: {stopped:e}");
        assert!(
            controlled < 1e-6,
            "error control resolves it: {controlled:e}"
        );
        assert!(
            hidden > 1e3 * stopped,
            "a hidden jump must go unresolved, else the test proves nothing: {hidden:e}"
        );
    }

    #[test]
    fn a_panic_inside_diffsol_fails_the_solve_instead_of_unwinding() {
        let prepared = PreparedSolver::new(
            structurally_singular_dae(),
            SolverConfig::new(1e-6, &[1e-6; 2]),
        )
        .expect("prepare");
        let err = prepared
            .solve(
                SolveRequest::new(&[0.0, 1.0]),
                InputSet::new(&[1.0, 0.0], &[]),
            )
            .expect_err("a structurally singular iteration matrix cannot be factorised");

        assert!(matches!(err, CoreError::SolverPanic(_)), "{err:?}");
        assert!(err.to_string().contains("factorise"), "{err}");
    }

    /// `M dy/dt = -a y` on two states, with `df/da` compiled.
    fn ode_with_mass_and_sens(mass: CsrData) -> CompiledModel {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let neg = arena.alloc(Node::Scalar(-1.0));
        let neg_a = arena.alloc(Node::Mul(neg, a));
        let rhs = arena.alloc(Node::Mul(neg_a, y));
        compile_with_sens(&arena, rhs, mass, 2, 1, &[ParamIdx::new(0)])
    }

    /// `diag(2, 4)`.
    fn diagonal_mass() -> CsrData {
        CsrData {
            indptr: vec![0, 1, 2],
            indices: vec![0, 1],
            data: vec![2.0, 4.0],
            shape: Shape::matrix(2, 2),
        }
    }

    /// `[[2, 1], [0, 1]]`, with an off-diagonal entry.
    fn general_mass() -> CsrData {
        CsrData {
            indptr: vec![0, 2, 3],
            indices: vec![0, 1, 1],
            data: vec![2.0, 1.0, 1.0],
            shape: Shape::matrix(2, 2),
        }
    }

    /// `dy/dt = -a M⁻¹ y` on two states with an identity mass, given `M⁻¹`.
    fn explicit_twin(inverse: CsrData) -> CompiledModel {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let neg = arena.alloc(Node::Scalar(-1.0));
        let neg_a = arena.alloc(Node::Mul(neg, a));
        let inverse = arena.alloc(Node::SparseMatrix(Box::new(inverse)));
        let inverse_y = arena.alloc(Node::MatMul(inverse, y));
        let rhs = arena.alloc(Node::Mul(neg_a, inverse_y));
        compile(&arena, rhs, identity_mass_matrix(2), 2, 1)
    }

    #[test]
    fn a_pure_ode_with_a_mass_picks_the_first_step_of_its_explicit_twin() {
        // Comparing M⁻¹f(y0) against an unscaled f(y1), the diagonal M stepped 8x too short.
        let diagonal_inverse = CsrData {
            indptr: vec![0, 1, 2],
            indices: vec![0, 1],
            data: vec![0.5, 0.25],
            shape: Shape::matrix(2, 2),
        };
        let general_inverse = CsrData {
            indptr: vec![0, 2, 3],
            indices: vec![0, 1, 1],
            data: vec![0.5, -0.5, 1.0],
            shape: Shape::matrix(2, 2),
        };
        let first_step = |model: CompiledModel| {
            let prepared = PreparedSolver::new(model, SolverConfig::new(1e-8, &[1e-8, 1e-8]))
                .expect("prepare");
            let set = InputSet::new(&[1.0, 2.0], &[1.0]);
            let problem = prepared.build_problem(set, 0.0, false).expect("build");
            let mut state = problem.bdf_state::<SparseLu>().expect("state");
            prepared.seed_ode_slopes(&problem, &mut state.as_mut(), false);
            state.as_ref().h
        };

        for (name, mass, inverse) in [
            ("diagonal", diagonal_mass(), diagonal_inverse),
            ("general", general_mass(), general_inverse),
        ] {
            let got = first_step(ode_with_mass_and_sens(mass));
            let want = first_step(explicit_twin(inverse));
            assert!(
                (got - want).abs() <= 1e-14 * want,
                "{name} M: {got} vs {want}"
            );
        }
    }

    #[test]
    fn a_pure_ode_with_a_mass_takes_its_first_steps_from_the_true_slope() {
        // Seeded with f rather than M⁻¹f, these failed 8 and 9 error tests.
        let t_eval: Vec<f64> = (0..=20).map(|i| f64::from(i) * 0.1).collect();
        let set = InputSet::new(&[1.0, 2.0], &[1.0]);
        for (name, mass) in [("diagonal", diagonal_mass()), ("general", general_mass())] {
            let prepared = PreparedSolver::new(
                ode_with_mass_and_sens(mass),
                SolverConfig::new(1e-8, &[1e-8, 1e-8]),
            )
            .expect("prepare");
            let plain = SolveRequest::new(&t_eval);
            for request in [plain, plain.with_sensitivities()] {
                let outcome = prepared.solve(request, set).expect("solve");
                let failures = outcome.statistics.solver.number_of_error_test_failures;
                assert_eq!(failures, 0, "{name} M, {request:?}");
            }
        }
    }

    #[test]
    fn a_pure_ode_divides_its_sensitivity_slope_by_the_mass() {
        // y_i = y0_i exp(-a t / m_i), so dy_i/da = -(t / m_i) y_i; without M⁻¹ on ds the
        // restarts left an error of 1.6e-6.
        let prepared = PreparedSolver::new(
            ode_with_mass_and_sens(diagonal_mass()),
            SolverConfig::new(1e-8, &[1e-8, 1e-8]),
        )
        .expect("prepare");
        let t_eval: Vec<f64> = (0..=20).map(|i| f64::from(i) * 0.1).collect();
        let restarts: Vec<f64> = t_eval.iter().copied().step_by(4).collect();
        let (y0, m) = ([1.0, 2.0], [2.0, 4.0]);
        for stops in [&[][..], &restarts[..]] {
            let request = SolveRequest::new(&t_eval)
                .with_stop_times(stops)
                .with_sensitivities();

            let outcome = prepared
                .solve(request, InputSet::new(&y0, &[1.0]))
                .expect("solve");

            let sens = &blocks(&outcome)[0];
            for (j, &t) in t_eval.iter().enumerate() {
                for i in 0..2 {
                    let exact = -(t / m[i]) * y0[i] * (-t / m[i]).exp();
                    let got = sens[i + 2 * j];
                    assert!(
                        (got - exact).abs() < 1e-7,
                        "{} stops, t = {t}, row {i}: {got} vs {exact}",
                        stops.len()
                    );
                }
            }
        }
    }
}
