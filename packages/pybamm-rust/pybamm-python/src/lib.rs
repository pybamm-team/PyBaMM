//! `PyO3` bindings that expose `pybamm-core` to Python as `pybamm.rust._core`.
//!
//! Bindings own the boundary checks, so core code can assume valid lengths and
//! indices; classes carry `module = "pybamm.rust"` so pickle can import them.
//!
//! The module supports free-threaded Python: every class is frozen, and the state a call
//! mutates sits behind a lock that waits detached from the interpreter.

#[cfg(feature = "module")]
use pyo3::prelude::*;

mod arrays;
mod compiled_function;
mod dag_view;
mod errors;
mod evaluator_capsule;
mod expr;
mod function_metadata;
mod jacobian;
mod model;
mod preconditioner;
#[cfg(feature = "parallel")]
mod rayon_pool;
mod release;
mod scratch_pool;
#[cfg(feature = "parallel")]
mod signal_watch;
#[cfg(all(feature = "diffsol", feature = "module"))]
mod solver;

/// Components for native modules that build their own expression graphs. A module
/// must compile its own model. Classes from a separately loaded extension are distinct.
pub mod bindings {
    pub use crate::arrays::{IndexVector, RealMatrix, RealVector};
    pub use crate::compiled_function::CompiledFunction;
    pub use crate::dag_view::DagView;
    pub use crate::errors::{IntegrationError, InvalidInputError, UnsupportedExpressionError};
    pub use crate::expr::{Expr, ExprGraph};
    pub use crate::jacobian::CompiledJacobian;
    pub use crate::model::CompiledModel;
    pub use crate::preconditioner::{BlockAnalysis, ExternalBlockSolver};
    #[cfg(feature = "parallel")]
    pub use crate::rayon_pool::pool_for;
    #[cfg(feature = "parallel")]
    pub use crate::signal_watch::{Polling, SignalWatch};
    pub use pybamm_core;
}

/// The `pybamm.rust._core` extension module.
#[cfg(feature = "module")]
#[pymodule(gil_used = false)]
mod _core {
    #[pymodule_export]
    use crate::compiled_function::CompiledFunction;
    #[pymodule_export]
    use crate::dag_view::DagView;
    #[pymodule_export]
    use crate::errors::{IntegrationError, InvalidInputError, UnsupportedExpressionError};
    #[pymodule_export]
    use crate::expr::{Expr, ExprGraph};
    #[pymodule_export]
    use crate::jacobian::CompiledJacobian;
    #[pymodule_export]
    use crate::model::CompiledModel;
    #[pymodule_export]
    use crate::preconditioner::BlockAnalysis;
    #[cfg(feature = "diffsol")]
    #[pymodule_export]
    use crate::rayon_pool::pool_ids;
    #[cfg(feature = "diffsol")]
    #[pymodule_export]
    use crate::solver::{PreparedSolver, SolveOutcome, SolverStatistics, default_solver_options};
}
