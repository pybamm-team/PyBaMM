//! Block preconditioner bindings: a tree analysed against a pattern, and preconditioners
//! applying it.

use std::sync::{Arc, Mutex};

use numpy::PyArray1;
use pyo3::exceptions::PyRuntimeError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyList};

use pybamm_core::preconditioner::example::EXAMPLE_BLOCK_SOLVER;
use pybamm_core::preconditioner::ffi::{
    ANALYSIS_CAPSULE, BlockAnalysisHandle, pybamm_rust_preconditioner_release,
};
use pybamm_core::preconditioner::{
    BlockAnalysis, BlockPreconditioner, EXTERNAL_BLOCK_SOLVER_CAPSULE, ExternalBlockSolver,
    ExternalBlockSolverAbi, LeafSolver, PreconditionerError, SchurComplement, TreeSpec,
};

use crate::arrays;
use crate::errors::InvalidInputError;

fn refused(err: &PreconditionerError) -> PyErr {
    InvalidInputError::new_err(err.to_string())
}

fn item<'py>(node: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    node.get_item(key)?.ok_or_else(|| {
        InvalidInputError::new_err(format!("preconditioner tree node is missing \"{key}\""))
    })
}

fn index_array(value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let array = value.cast::<PyArray1<i64>>().map_err(|_| {
        InvalidInputError::new_err("preconditioner indices must be a 1D int64 array")
    })?;
    let array = arrays::readonly(array)?;
    array
        .as_slice()?
        .iter()
        .map(|&i| usize::try_from(i))
        .collect::<Result<_, _>>()
        .map_err(|_| InvalidInputError::new_err("preconditioner indices must be non-negative"))
}

/// A plugin's table from its `pybamm_block_solver` capsule.
#[allow(unsafe_code)]
fn external_solver(capsule: &Bound<'_, PyAny>, options: &str) -> PyResult<ExternalBlockSolver> {
    let capsule = capsule.cast::<PyCapsule>().map_err(|_| {
        InvalidInputError::new_err("an external block solver must be given as a capsule")
    })?;
    let name = EXTERNAL_BLOCK_SOLVER_CAPSULE;
    // SAFETY: `capsule` is a live capsule; `PyCapsule_IsValid` raises nothing.
    if unsafe { ffi::PyCapsule_IsValid(capsule.as_ptr(), name.as_ptr()) } != 1 {
        return Err(InvalidInputError::new_err(format!(
            "an external block solver must be a capsule named \"{}\"",
            name.to_string_lossy()
        )));
    }
    // SAFETY: a valid capsule of this name points to a plugin's static table, which lives as
    // long as its extension module, and so for the rest of the process.
    let abi = unsafe {
        *ffi::PyCapsule_GetPointer(capsule.as_ptr(), name.as_ptr()).cast::<ExternalBlockSolverAbi>()
    };
    ExternalBlockSolver::new(abi, options).map_err(|err| refused(&err))
}

/// A tree from a preconditioner specification's nested dictionaries.
fn tree_spec(node: &Bound<'_, PyAny>) -> PyResult<TreeSpec> {
    let node = node
        .cast::<PyDict>()
        .map_err(|_| InvalidInputError::new_err("a preconditioner tree node must be a dict"))?;
    let kind: String = item(node, "type")?.extract()?;
    let children = || -> PyResult<Vec<TreeSpec>> {
        item(node, "children")?
            .cast::<PyList>()
            .map_err(|_| InvalidInputError::new_err("a node's children must be a list"))?
            .iter()
            .map(|child| tree_spec(&child))
            .collect()
    };
    Ok(match kind.as_str() {
        "leaf" => {
            let solver: String = item(node, "solver")?.extract()?;
            let solver = match solver.as_str() {
                "lu" => LeafSolver::Lu,
                "ilu" => LeafSolver::Ilu {
                    fill: item(node, "fill")?.extract()?,
                },
                "jacobi" => LeafSolver::Jacobi,
                "tridiagonal" => LeafSolver::Tridiagonal,
                "external" => LeafSolver::External(external_solver(
                    &item(node, "capsule")?,
                    &item(node, "options")?.extract::<String>()?,
                )?),
                other => {
                    return Err(InvalidInputError::new_err(format!(
                        "unknown block solver \"{other}\""
                    )));
                },
            };
            TreeSpec::Leaf {
                indices: index_array(&item(node, "indices")?)?,
                solver,
            }
        },
        "additive" => TreeSpec::Additive(children()?),
        "multiplicative" => TreeSpec::Multiplicative(children()?),
        "schur" => {
            let complement: String = item(node, "schur_complement")?.extract()?;
            let complement = match complement.as_str() {
                "exact" => SchurComplement::Exact,
                "diagonal" => SchurComplement::Diagonal,
                "none" => SchurComplement::None,
                other => {
                    return Err(InvalidInputError::new_err(format!(
                        "unknown Schur complement \"{other}\""
                    )));
                },
            };
            let [eliminated, remaining]: [TreeSpec; 2] = children()?
                .try_into()
                .map_err(|_| InvalidInputError::new_err("a Schur node needs two children"))?;
            TreeSpec::Schur {
                complement,
                eliminated: Box::new(eliminated),
                remaining: Box::new(remaining),
            }
        },
        other => {
            return Err(InvalidInputError::new_err(format!(
                "unknown preconditioner tree node \"{other}\""
            )));
        },
    })
}

/// A preconditioner tree analysed against the iteration matrix's CSC pattern.
#[pyclass(frozen, module = "pybamm.rust", name = "BlockAnalysis")]
#[derive(Debug)]
pub struct PyBlockAnalysis {
    analysis: Arc<BlockAnalysis>,
}

#[pymethods]
impl PyBlockAnalysis {
    /// Analyse `tree`, a preconditioner specification, against a CSC pattern whose columns'
    /// rows are sorted.
    #[new]
    fn new(
        py: Python<'_>,
        tree: &Bound<'_, PyAny>,
        indptr: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let tree = tree_spec(tree)?;
        let indptr = index_array(indptr)?;
        let indices = index_array(indices)?;
        let analysis = py
            .detach(|| BlockAnalysis::new(&tree, &indptr, &indices))
            .map_err(|err| refused(&err))?;
        Ok(Self {
            analysis: Arc::new(analysis),
        })
    }

    /// Whether applying the tree solves the linear system exactly.
    #[getter]
    fn exact(&self) -> bool {
        self.analysis.exact()
    }

    /// The number of states.
    #[getter]
    fn size(&self) -> usize {
        self.analysis.size()
    }

    /// Sorted positions of the iteration matrix's CSC data that the tree reads.
    #[getter]
    fn read_entries<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        arrays::indices(py, self.analysis.read_entries())
    }

    /// A new preconditioner applying this analysis.
    fn preconditioner(&self) -> PyResult<PyBlockPreconditioner> {
        let preconditioner =
            BlockPreconditioner::new(Arc::clone(&self.analysis)).map_err(|err| refused(&err))?;
        Ok(PyBlockPreconditioner {
            preconditioner: Mutex::new(preconditioner),
        })
    }

    /// The analysis in a `pybamm.rust.block_analysis` capsule, which a solver claims and then
    /// owns.
    #[allow(unsafe_code)]
    fn capsule<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let handle = BlockAnalysisHandle::into_raw(Arc::clone(&self.analysis));
        // SAFETY: `handle` is live until released, and only `release_unclaimed` or the
        // consumer that renames the capsule releases it.
        unsafe {
            PyCapsule::new_with_pointer_and_destructor(
                py,
                handle.cast(),
                ANALYSIS_CAPSULE,
                Some(release_unclaimed),
            )
        }
        // SAFETY: no capsule was made, so nothing else holds `handle`.
        .inspect_err(|_| unsafe { pybamm_rust_preconditioner_release(handle.as_ptr()) })
    }
}

/// Release the capsule's handle, unless a consumer claimed it by renaming the capsule.
#[allow(unsafe_code)]
unsafe extern "C" fn release_unclaimed(capsule: *mut ffi::PyObject) {
    let name = ANALYSIS_CAPSULE.as_ptr();
    // SAFETY: CPython passes the capsule it is destroying; `PyCapsule_IsValid` raises nothing,
    // and only an unclaimed capsule still holds a handle this side must release.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule, name) == 1 {
            pybamm_rust_preconditioner_release(ffi::PyCapsule_GetPointer(capsule, name).cast());
        }
    }
}

/// A block preconditioner, for applying an analysis from Python.
#[pyclass(frozen, module = "pybamm.rust", name = "BlockPreconditioner")]
#[derive(Debug)]
pub struct PyBlockPreconditioner {
    preconditioner: Mutex<BlockPreconditioner>,
}

impl PyBlockPreconditioner {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, BlockPreconditioner>> {
        self.preconditioner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("a block preconditioner call panicked"))
    }
}

#[pymethods]
impl PyBlockPreconditioner {
    /// Set up from the iteration matrix's CSC data; 0 on success, 1 if a block is singular.
    fn setup(&self, matrix_data: &Bound<'_, PyArray1<f64>>) -> PyResult<i32> {
        let data = arrays::readonly(matrix_data)?;
        let data = data.as_slice()?;
        let mut preconditioner = self.lock()?;
        if preconditioner
            .analysis()
            .read_entries()
            .last()
            .is_some_and(|&last| last >= data.len())
        {
            return Err(InvalidInputError::new_err(
                "matrix_data is shorter than the pattern the preconditioner was analysed on",
            ));
        }
        Ok(i32::from(preconditioner.setup(data).is_err()))
    }

    /// Apply the preconditioner: `z = P^-1 r`.
    fn solve<'py>(
        &self,
        py: Python<'py>,
        r: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mut z = arrays::readonly(r)?.as_slice()?.to_vec();
        {
            let mut preconditioner = self.lock()?;
            if z.len() != preconditioner.size() {
                return Err(InvalidInputError::new_err(format!(
                    "r has length {} but the preconditioner has {} states",
                    z.len(),
                    preconditioner.size()
                )));
            }
            preconditioner.solve_in_place(&mut z);
        }
        Ok(PyArray1::from_vec(py, z))
    }
}

/// A capsule of an example block solver plugin (Jacobi), for testing external block
/// solvers.
#[pyfunction]
#[allow(unsafe_code)]
pub fn example_block_solver(py: Python<'_>) -> PyResult<Bound<'_, PyCapsule>> {
    let table = std::ptr::NonNull::from(&EXAMPLE_BLOCK_SOLVER).cast();
    // SAFETY: the table is a static the capsule only points to, and never frees.
    unsafe {
        PyCapsule::new_with_pointer_and_destructor(py, table, EXTERNAL_BLOCK_SOLVER_CAPSULE, None)
    }
}
