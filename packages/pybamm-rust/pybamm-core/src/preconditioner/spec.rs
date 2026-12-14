//! The specification of a preconditioner tree: which states each block holds, how blocks
//! combine, and the solver each leaf applies.

use std::ffi::{CString, c_char, c_int, c_void};

use super::PreconditionerError;

/// Version of [`ExternalBlockSolverAbi`] this build calls through.
pub const EXTERNAL_BLOCK_SOLVER_ABI_VERSION: c_int = 1;

/// Name of the Python capsule an external block solver plugin hands its table over in.
pub const EXTERNAL_BLOCK_SOLVER_CAPSULE: &std::ffi::CStr = c"pybamm_block_solver";

/// The C table of an external block solver plugin, `pybamm_block_solver` in
/// `pybamm_block_solver.h`.
///
/// For each block, `create` is called once with the block's CSC pattern (sorted rows) and the
/// solver's options as a JSON object, `setup` whenever the block's values change, and `solve`
/// on every application, from one thread per context.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExternalBlockSolverAbi {
    /// [`EXTERNAL_BLOCK_SOLVER_ABI_VERSION`] of the header the plugin was built with.
    pub abi_version: c_int,
    /// A context for a `size x size` block with this pattern; null on failure.
    pub create:
        Option<unsafe extern "C" fn(i64, *const i64, *const i64, *const c_char) -> *mut c_void>,
    /// Set up from the block's values, in the pattern's order; zero on success.
    pub setup: Option<unsafe extern "C" fn(*mut c_void, *const f64) -> c_int>,
    /// Overwrite `x` with the approximate solution of `A x = x`.
    pub solve: Option<unsafe extern "C" fn(*mut c_void, *mut f64)>,
    /// Free a context from `create`.
    pub destroy: Option<unsafe extern "C" fn(*mut c_void)>,
}

/// A plugin's table, checked, and the options it is created with.
#[derive(Debug, Clone)]
pub struct ExternalBlockSolver {
    pub abi: ExternalBlockSolverAbi,
    pub options: CString,
}

impl ExternalBlockSolver {
    /// Check a plugin's table and pair it with its options.
    ///
    /// # Errors
    ///
    /// If the table is for another ABI version, misses an entry, or the options hold a nul.
    pub fn new(abi: ExternalBlockSolverAbi, options: &str) -> Result<Self, PreconditionerError> {
        if abi.abi_version != EXTERNAL_BLOCK_SOLVER_ABI_VERSION {
            return Err(PreconditionerError::ExternalAbi {
                got: abi.abi_version,
                expected: EXTERNAL_BLOCK_SOLVER_ABI_VERSION,
            });
        }
        if abi.create.is_none() || abi.setup.is_none() || abi.solve.is_none() {
            return Err(PreconditionerError::ExternalIncomplete);
        }
        let options = CString::new(options).map_err(|_| PreconditionerError::ExternalOptions)?;
        Ok(Self { abi, options })
    }
}

/// The solver a leaf block applies.
#[derive(Debug, Clone)]
pub enum LeafSolver {
    /// Sparse LU, exact.
    Lu,
    /// Incomplete LU with this level of fill.
    Ilu {
        /// Level of fill; zero keeps the block's own pattern.
        fill: usize,
    },
    /// The inverse of the block's diagonal.
    Jacobi,
    /// The block's tridiagonal part, solved exactly.
    Tridiagonal,
    /// A plugin, called through its C table.
    External(ExternalBlockSolver),
}

/// How a Schur node approximates the complement `M11 - M10 M00^-1 M01`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchurComplement {
    /// With the exact inverse of `M00`.
    Exact,
    /// With `M00` replaced by its diagonal.
    Diagonal,
    /// As `M11`.
    None,
}

/// A node of a preconditioner tree, over the states of the iteration matrix.
#[derive(Debug, Clone)]
pub enum TreeSpec {
    /// A block of these states, solved by one solver.
    Leaf {
        /// The block's states, as indices into the iteration matrix.
        indices: Vec<usize>,
        solver: LeafSolver,
    },
    /// Blocks applied independently (block Jacobi).
    Additive(Vec<Self>),
    /// Blocks applied in order, each after the couplings from earlier ones (block
    /// Gauss-Seidel).
    Multiplicative(Vec<Self>),
    /// The first child eliminated, the second solved on the Schur complement.
    Schur {
        /// How the complement is formed.
        complement: SchurComplement,
        /// The eliminated block.
        eliminated: Box<Self>,
        /// The block solved on the complement.
        remaining: Box<Self>,
    },
}

impl TreeSpec {
    /// Every state the tree covers, in no particular order.
    pub fn collect_indices(&self, out: &mut Vec<usize>) {
        match self {
            Self::Leaf { indices, .. } => out.extend_from_slice(indices),
            Self::Additive(children) | Self::Multiplicative(children) => {
                for child in children {
                    child.collect_indices(out);
                }
            },
            Self::Schur {
                eliminated,
                remaining,
                ..
            } => {
                eliminated.collect_indices(out);
                remaining.collect_indices(out);
            },
        }
    }

    /// Every state the tree covers, sorted.
    ///
    /// # Errors
    ///
    /// If a state appears twice.
    pub fn sorted_indices(&self) -> Result<Vec<usize>, PreconditionerError> {
        let mut out = Vec::new();
        self.collect_indices(&mut out);
        out.sort_unstable();
        if let Some(pair) = out.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(PreconditionerError::RepeatedState { state: pair[0] });
        }
        Ok(out)
    }
}
