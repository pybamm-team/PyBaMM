//! The exceptions the bindings raise, and the mapping of core errors onto them.
//!
//! Each class subclasses the builtin the bindings raised for the same failure before, so a
//! caller catching `ValueError`, `NotImplementedError` or `RuntimeError` still catches it.
//! Array arguments refused for their type are the exception: they raised `TypeError`.

use pybamm_core::preconditioner::PreconditionerError;
use pybamm_core::{CoreError, GraphError};
use pyo3::PyErr;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};

pyo3::create_exception!(
    pybamm.rust,
    InvalidInputError,
    PyValueError,
    "An argument the Rust backend refuses: a wrong length, shape, dtype or index, an invalid \
     tolerance or option, or a malformed expression graph."
);

pyo3::create_exception!(
    pybamm.rust,
    UnsupportedExpressionError,
    PyNotImplementedError,
    "An expression the Rust backend cannot lower; a CasADi-backed model can still run it."
);

pyo3::create_exception!(
    pybamm.rust,
    IntegrationError,
    PyRuntimeError,
    "A solve that could not finish: an integration failure, an integrator that panicked, or \
     a worker pool that could not start."
);

/// A failure on its way to Python, so `?` raises a core error as the class it maps to.
///
/// `CoreError` and `PyErr` are both foreign to this crate, so no `From` can join them
/// directly; this newtype is `PyO3`'s pattern for that.
#[derive(Debug)]
pub struct BindingError(PyErr);

/// The result of a binding that calls into the core.
pub type BindingResult<T> = Result<T, BindingError>;

impl From<PyErr> for BindingError {
    fn from(err: PyErr) -> Self {
        Self(err)
    }
}

impl From<BindingError> for PyErr {
    fn from(err: BindingError) -> Self {
        err.0
    }
}

impl From<GraphError> for BindingError {
    fn from(err: GraphError) -> Self {
        Self(match err {
            GraphError::Unsupported(msg) => UnsupportedExpressionError::new_err(format!(
                "Rust conversion does not support this expression: {msg}. Use a \
                 CasADi-backed model (set `model.convert_to_format = 'casadi'`)."
            )),
            GraphError::Invalid(msg) => {
                InvalidInputError::new_err(format!("Invalid Rust expression graph: {msg}"))
            },
        })
    }
}

impl From<PreconditionerError> for BindingError {
    fn from(err: PreconditionerError) -> Self {
        Self(InvalidInputError::new_err(err.to_string()))
    }
}

impl From<CoreError> for BindingError {
    fn from(err: CoreError) -> Self {
        match err {
            CoreError::Graph(graph) => graph.into(),
            #[cfg(feature = "diffsol")]
            CoreError::Diffsol(source) => Self(IntegrationError::new_err(format!(
                "diffsol error: {source}"
            ))),
            failure @ (CoreError::SolverPanic(_) | CoreError::Interrupted) => {
                Self(IntegrationError::new_err(failure.to_string()))
            },
            other => Self(InvalidInputError::new_err(other.to_string())),
        }
    }
}

/// The exception for a lock that a panic on another call left poisoned.
pub fn poisoned(what: &str) -> PyErr {
    PyRuntimeError::new_err(format!(
        "{what} is unusable: an earlier call panicked while modifying it"
    ))
}
