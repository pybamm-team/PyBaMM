//! Block preconditioner bindings, and block solvers implemented by extensions.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyType};

use pybamm_core::ffi::{PRECONDITIONER_CAPSULE, PreconditionerHandle};
use pybamm_core::preconditioner as core;
use pybamm_core::preconditioner::{
    BlockSolverFactory, BlockSpec, Ilu, Lu, SchurComplement, StageSpec,
};

use crate::arrays::IndexVector;
use crate::errors::{BindingResult, InvalidInputError};

/// A block solver implemented in Rust by the extension that made it.
#[pyclass(frozen, module = "pybamm.rust")]
#[derive(Debug)]
pub struct ExternalBlockSolver(Arc<dyn BlockSolverFactory>);

impl ExternalBlockSolver {
    pub fn new(factory: impl BlockSolverFactory + 'static) -> Self {
        Self(Arc::new(factory))
    }
}

#[pymethods]
impl ExternalBlockSolver {
    /// Each extension defines its own analysis class, the only one that takes its solvers.
    #[classattr]
    #[pyo3(name = "BlockAnalysis")]
    fn block_analysis(py: Python<'_>) -> Bound<'_, PyType> {
        py.get_type::<BlockAnalysis>()
    }
}

/// A stage, as `pybamm.preconditioners.analyse` specifies it.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Stage<'py> {
    composition: String,
    schur_complement: String,
    blocks: Vec<Block<'py>>,
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Block<'py> {
    states: Vec<[usize; 2]>,
    solver: Bound<'py, PyAny>,
    #[pyo3(default)]
    fill: usize,
    #[pyo3(default = usize::MAX)]
    bandwidth: usize,
}

fn unknown(what: &str, name: &str) -> PyErr {
    InvalidInputError::new_err(format!("unknown {what} \"{name}\""))
}

fn stage_spec(stage: Stage<'_>) -> PyResult<StageSpec> {
    let blocks = stage.blocks.into_iter().map(block_spec);
    Ok(StageSpec {
        blocks: blocks.collect::<PyResult<_>>()?,
        multiplicative: match stage.composition.as_str() {
            "additive" => false,
            "multiplicative" => true,
            other => return Err(unknown("composition", other)),
        },
        schur_complement: match stage.schur_complement.as_str() {
            "exact" => SchurComplement::Exact,
            "diagonal" => SchurComplement::Diagonal,
            "none" => SchurComplement::None,
            other => return Err(unknown("Schur complement", other)),
        },
    })
}

fn block_spec(block: Block<'_>) -> PyResult<BlockSpec> {
    let (fill, bandwidth) = (block.fill, block.bandwidth);
    let solver: Arc<dyn BlockSolverFactory> = if let Ok(name) = block.solver.extract::<String>() {
        match name.as_str() {
            "lu" => Arc::new(Lu),
            "ilu" => Arc::new(Ilu { fill, bandwidth }),
            other => return Err(unknown("block solver", other)),
        }
    } else if let Ok(external) = block.solver.cast::<ExternalBlockSolver>() {
        Arc::clone(&external.get().0)
    } else {
        return Err(InvalidInputError::new_err(
            "an external block solver needs the BlockAnalysis of its own extension",
        ));
    };
    let states = block.states.into_iter().map(|[start, stop]| start..stop);
    Ok(BlockSpec {
        states: states.collect(),
        solver,
    })
}

/// A preconditioner's stages analysed against the iteration matrix's CSC pattern.
#[pyclass(frozen, module = "pybamm.rust")]
#[derive(Debug)]
pub struct BlockAnalysis(core::BlockAnalysis);

#[pymethods]
impl BlockAnalysis {
    /// Analyse `stages` against a CSC pattern whose columns' rows are sorted.
    #[new]
    fn new(
        py: Python<'_>,
        stages: Vec<Stage<'_>>,
        indptr: IndexVector,
        indices: IndexVector,
    ) -> BindingResult<Self> {
        let stages = stages.into_iter().map(stage_spec);
        let stages = stages.collect::<PyResult<_>>()?;
        let analysis = py.detach(|| core::BlockAnalysis::new(stages, indptr.0, indices.0))?;
        Ok(Self(analysis))
    }

    /// Whether applying the preconditioner solves the linear system exactly.
    #[getter]
    const fn exact(&self) -> bool {
        self.0.exact
    }

    /// A new preconditioner for one solver, in a `pybamm.rust.preconditioner` capsule.
    fn preconditioner<'py>(&self, py: Python<'py>) -> BindingResult<Bound<'py, PyCapsule>> {
        let handle = PreconditionerHandle::new(self.0.preconditioner()?);
        Ok(PyCapsule::new_with_value(
            py,
            handle,
            PRECONDITIONER_CAPSULE,
        )?)
    }
}
