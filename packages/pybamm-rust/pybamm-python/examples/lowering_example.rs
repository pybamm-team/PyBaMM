//! A second Python extension with its own graph, compiler and exception classes.
use pyo3::prelude::*;

#[pymodule(gil_used = false)]
mod lowering_example {
    #[pymodule_export]
    use _core::bindings::{CompiledFunction, CompiledModel, ExprGraph, InvalidInputError};
}
