//! `PyO3` bindings that expose `pybamm-core` to Python as `pybamm.rust._core`.
//!
//! Bindings own the boundary checks, so core code can assume valid lengths and
//! indices; classes carry `module = "pybamm.rust"` so pickle can import them.

use pyo3::prelude::*;

mod arrays;
mod compiled_function;
mod errors;
mod evaluator_capsule;
mod expr;
mod function_metadata;
mod jacobian;
mod model;
#[cfg(feature = "diffsol")]
mod rayon_pool;
mod scratch_pool;
#[cfg(feature = "diffsol")]
mod solver;

/// The `pybamm.rust._core` extension module.
#[pymodule]
mod _core {
    #[pymodule_export]
    use crate::compiled_function::CompiledFunction;
    #[pymodule_export]
    use crate::errors::{IntegrationError, InvalidInputError, UnsupportedExpressionError};
    #[pymodule_export]
    use crate::expr::{Expr, ExprGraph};
    #[pymodule_export]
    use crate::jacobian::CompiledJacobian;
    #[pymodule_export]
    use crate::model::CompiledModel;
    #[cfg(feature = "diffsol")]
    #[pymodule_export]
    use crate::rayon_pool::pool_ids;
    #[cfg(feature = "diffsol")]
    #[pymodule_export]
    use crate::solver::{PreparedSolver, SolveOutcome, SolverStatistics, default_solver_options};
}
