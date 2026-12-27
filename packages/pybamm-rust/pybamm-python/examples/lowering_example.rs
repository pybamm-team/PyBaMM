//! A second Python extension with its own graph, compiler and exception classes.
use pyo3::prelude::*;

#[pymodule(gil_used = false)]
mod lowering_example {
    use std::sync::Arc;

    use _core::bindings::pybamm_core;
    use pyo3::pyfunction;

    #[pymodule_export]
    use _core::bindings::{
        CompiledFunction, CompiledJacobian, CompiledModel, DagView, ExprGraph, InvalidInputError,
    };

    #[pyfunction]
    fn n_states(model: &CompiledModel) -> usize {
        let compiled: Arc<pybamm_core::CompiledModel> = model.compiled_model();
        compiled.n_states()
    }
}
