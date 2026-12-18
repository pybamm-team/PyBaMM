//! Block preconditioners of the iteration matrix.
//!
//! A [`TreeSpec`] partitions the states into blocks combined additively, multiplicatively or
//! by Schur elimination. [`BlockAnalysis`] does the symbolic work once per pattern and is
//! shared; each solver owns a [`BlockPreconditioner`]. IDAKLU reaches one through [`ffi`].

mod analysis;
mod apply;
pub mod example;
pub mod ffi;
mod spec;

pub use analysis::BlockAnalysis;
pub use apply::{BlockPreconditioner, SetupFailure};
pub use spec::{
    EXTERNAL_BLOCK_SOLVER_ABI_VERSION, EXTERNAL_BLOCK_SOLVER_CAPSULE, ExternalBlockSolver,
    ExternalBlockSolverAbi, LeafSolver, SchurComplement, TreeSpec,
};

/// A preconditioner tree or pattern the analysis refuses.
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum PreconditionerError {
    #[error("the iteration matrix pattern is malformed: {0}")]
    Pattern(&'static str),

    #[error("state {state} appears in two preconditioner blocks")]
    RepeatedState { state: usize },

    #[error("the preconditioner tree must cover each of the {size} states exactly once")]
    Coverage { size: usize },

    #[error(
        "a diagonal Schur complement divides by a diagonal entry of the eliminated block that \
         is structurally zero"
    )]
    ZeroSchurDiagonal,

    #[error("a sparse LU block could not be analysed")]
    Factorisation,

    #[error("the external block solver was built for interface version {got}, not {expected}")]
    ExternalAbi { got: i32, expected: i32 },

    #[error("the external block solver lacks create, setup or solve")]
    ExternalIncomplete,

    #[error("the external block solver's options contain a nul byte")]
    ExternalOptions,

    #[error("the external block solver could not be created")]
    ExternalCreate,
}

#[cfg(test)]
mod tests;
