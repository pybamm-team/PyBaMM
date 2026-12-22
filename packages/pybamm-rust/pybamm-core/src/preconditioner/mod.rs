//! Block preconditioners of the iteration matrix.
//!
//! The states are split into stages of blocks, each block with a solver of its own. The stages
//! are eliminated in order, each solved on the Schur complement the earlier ones leave.
//! [`BlockAnalysis`] does the symbolic work once per pattern, and makes a [`Preconditioner`]
//! for each IDA solver.

use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;

mod solvers;
mod stages;
#[cfg(test)]
mod tests;

pub use solvers::{Ilu, Lu};
pub use stages::{BlockAnalysis, Preconditioner};

/// Stages or a pattern the analysis refuses.
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum PreconditionerError {
    #[error("the iteration matrix's pattern is not CSC with sorted, unique rows in each column")]
    Pattern,

    #[error("the preconditioner's blocks must cover each of the {size} states exactly once")]
    Coverage { size: usize },

    #[error("a preconditioner block has a row with no entry to pivot on")]
    NoPivot,

    #[error("a sparse LU block could not be analysed")]
    Factorisation,
}

/// A recoverable set-up failure: a singular or non-finite block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SetupFailure;

/// A solver for one block, used from one thread at a time.
pub trait BlockSolver: Debug + Send {
    /// Set up from the block's CSC values, in the order of its pattern.
    fn setup(&mut self, values: &[f64]) -> Result<(), SetupFailure>;

    /// Replace `x` by an approximation of `A^-1 x`, after a successful set-up.
    fn solve(&mut self, x: &mut [f64]);
}

/// Makes the [`BlockSolver`] of each block it is applied to.
///
/// Both methods take a block's CSC pattern, each column's rows sorted.
pub trait BlockSolverFactory: Debug + Send + Sync {
    /// A solver for the block.
    fn create(
        &self,
        indptr: &[usize],
        indices: &[usize],
    ) -> Result<Box<dyn BlockSolver>, PreconditionerError>;

    /// Whether that solver is exact.
    fn is_exact(&self, _indptr: &[usize], _indices: &[usize]) -> bool {
        false
    }
}

/// The states of a block, as runs of consecutive ones, and what solves it.
#[derive(Debug, Clone)]
pub struct BlockSpec {
    pub states: Vec<Range<usize>>,
    pub solver: Arc<dyn BlockSolverFactory>,
}

/// How a stage's elimination approximates the Schur complement `M11 - M10 M00^-1 M01`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchurComplement {
    /// With the stage's block solvers for the inverse of `M00`.
    Exact,
    /// With `M00` replaced by its diagonal.
    Diagonal,
    /// As `M11`.
    None,
}

/// Blocks solved together, then eliminated from the later stages.
#[derive(Debug, Clone)]
pub struct StageSpec {
    pub blocks: Vec<BlockSpec>,
    /// Whether each block is solved after subtracting its couplings to the ones before it (block
    /// Gauss-Seidel), or independently (block Jacobi).
    pub multiplicative: bool,
    pub schur_complement: SchurComplement,
}
