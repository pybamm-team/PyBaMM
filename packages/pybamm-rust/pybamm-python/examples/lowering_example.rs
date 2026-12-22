//! A second Python extension with its own graph, compiler and exception classes.
use pyo3::prelude::*;

#[pymodule(gil_used = false)]
mod lowering_example {
    use std::sync::Arc;

    use _core::bindings::pybamm_core::preconditioner::{
        BlockSolver, BlockSolverFactory, PreconditionerError, SetupFailure,
    };
    use _core::bindings::{ExternalBlockSolver, pybamm_core};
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

    /// A block solver for pybamm's preconditioners: the inverse of the block's diagonal.
    #[derive(Debug)]
    struct Diagonal {
        entries: Vec<usize>,
        inverse: Vec<f64>,
    }

    impl BlockSolver for Diagonal {
        fn setup(&mut self, values: &[f64]) -> Result<(), SetupFailure> {
            self.inverse = self.entries.iter().map(|&e| 1.0 / values[e]).collect();
            if self.inverse.iter().all(|x| x.is_finite()) {
                Ok(())
            } else {
                Err(SetupFailure)
            }
        }

        fn solve(&mut self, x: &mut [f64]) {
            for (x, inverse) in x.iter_mut().zip(&self.inverse) {
                *x *= inverse;
            }
        }
    }

    #[derive(Debug)]
    struct DiagonalFactory;

    impl BlockSolverFactory for DiagonalFactory {
        fn create(
            &self,
            indptr: &[usize],
            indices: &[usize],
        ) -> Result<Box<dyn BlockSolver>, PreconditionerError> {
            let columns = indptr.windows(2).enumerate();
            let diagonal = |(c, w): (usize, &[usize])| (w[0]..w[1]).find(|&e| indices[e] == c);
            Ok(Box::new(Diagonal {
                entries: columns.filter_map(diagonal).collect(),
                inverse: Vec::new(),
            }))
        }
    }

    #[pyfunction]
    fn diagonal_solver() -> ExternalBlockSolver {
        ExternalBlockSolver::new(DiagonalFactory)
    }
}
