//! `PyO3` bindings that expose `pybamm-core` to Python as `pybamm.rust._core`.
//!
//! Bindings own the boundary checks, so core code can assume valid lengths and
//! indices; classes carry `module = "pybamm.rust"` so pickle can import them.
//!
//! The module supports free-threaded Python: every class is frozen, and the state a call
//! mutates sits behind a lock that waits detached from the interpreter.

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
#[cfg(feature = "diffsol")]
mod rayon_pool;
mod release;
mod scratch_pool;
#[cfg(feature = "diffsol")]
mod signal_watch;
#[cfg(feature = "diffsol")]
mod solver;

/// The `pybamm.rust._core` extension module.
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
    use crate::preconditioner::{PyBlockAnalysis, PyBlockPreconditioner, example_block_solver};
    #[cfg(feature = "diffsol")]
    #[pymodule_export]
    use crate::rayon_pool::pool_ids;
    #[cfg(feature = "diffsol")]
    #[pymodule_export]
    use crate::solver::{PreparedSolver, SolveOutcome, SolverStatistics, default_solver_options};
}
