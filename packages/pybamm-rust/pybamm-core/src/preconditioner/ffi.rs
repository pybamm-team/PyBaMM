//! C ABI for IDAKLU's block preconditioners.
//!
//! A [`BlockAnalysisHandle`] carries its build's [`PreconditionerTable`], so IDAKLU resolves no
//! symbols. Within an ABI version, table entries are only appended. `Option<&T>` and
//! `Option<Box<T>>` are nullable pointers in the C ABI, so only entries reading caller arrays
//! need `unsafe`.

#![allow(unsafe_code)]

use std::ffi::{CStr, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use super::{BlockAnalysis, BlockPreconditioner};

/// Major version of the ABI, which a consumer must match exactly.
pub const PRECONDITIONER_ABI_VERSION: u32 = 1;

/// Name of the Python capsule holding a [`BlockAnalysisHandle`].
pub const ANALYSIS_CAPSULE: &CStr = c"pybamm.rust.block_analysis";

/// Set-up succeeded.
pub const SUCCESS: c_int = 0;
/// Set-up met a singular or non-finite block; another call may succeed.
pub const RECOVERABLE: c_int = 1;
/// A null pointer was passed.
pub const ERROR_NULL_POINTER: c_int = -1;
/// A panic was caught.
pub const ERROR_PANIC: c_int = -2;
/// The matrix data is shorter than the positions the analysis reads.
pub const ERROR_LENGTH: c_int = -3;

/// An analysis and the entry points of the build that made it.
#[repr(C)]
#[derive(Debug)]
pub struct BlockAnalysisHandle {
    /// Entry points for `analysis`.
    pub table: &'static PreconditionerTable,
    /// A share of the analysis.
    pub analysis: Box<Arc<BlockAnalysis>>,
}

impl BlockAnalysisHandle {
    /// A handle holding a share of `analysis`.
    #[must_use]
    pub fn new(analysis: Arc<BlockAnalysis>) -> Self {
        Self {
            table: &PRECONDITIONER_TABLE,
            analysis: Box::new(analysis),
        }
    }
}

/// Entry points shared by every [`BlockAnalysisHandle`] one build makes.
#[repr(C)]
#[derive(Debug)]
pub struct PreconditionerTable {
    pub abi_version: u32,
    /// `size_of::<PreconditionerTable>()` in the build that made the handle.
    pub size: u32,
    /// A new handle sharing a handle's analysis, for the caller to release; null on null.
    pub share: extern "C" fn(Option<&BlockAnalysisHandle>) -> Option<Box<BlockAnalysisHandle>>,
    /// Free a handle from `share`; a null does nothing.
    pub release: extern "C" fn(Option<Box<BlockAnalysisHandle>>),
    /// A new preconditioner applying a handle's analysis; null on failure.
    pub create: extern "C" fn(Option<&BlockAnalysisHandle>) -> Option<Box<BlockPreconditioner>>,
    /// Free a preconditioner from `create`; a null does nothing.
    pub destroy: extern "C" fn(Option<Box<BlockPreconditioner>>),
    /// Set up a preconditioner from `n` values of the iteration matrix's CSC data.
    pub setup: unsafe extern "C" fn(Option<&mut BlockPreconditioner>, *const f64, i64) -> c_int,
    /// Apply a preconditioner: `z = P^-1 r`, with `r` and `z` one value per state each.
    pub solve:
        unsafe extern "C" fn(Option<&mut BlockPreconditioner>, *const f64, *mut f64) -> c_int,
}

/// The table every handle of this build points to.
pub static PRECONDITIONER_TABLE: PreconditionerTable = PreconditionerTable {
    abi_version: PRECONDITIONER_ABI_VERSION,
    size: table_size(),
    share,
    release,
    create,
    destroy,
    setup,
    solve,
};

const fn table_size() -> u32 {
    let size = size_of::<PreconditionerTable>();
    assert!(size <= u32::MAX as usize);
    #[allow(clippy::cast_possible_truncation)]
    {
        size as u32
    }
}

extern "C" fn share(handle: Option<&BlockAnalysisHandle>) -> Option<Box<BlockAnalysisHandle>> {
    let analysis = Arc::clone(&handle?.analysis);
    Some(Box::new(BlockAnalysisHandle::new(analysis)))
}

extern "C" fn release(handle: Option<Box<BlockAnalysisHandle>>) {
    drop(handle);
}

extern "C" fn create(handle: Option<&BlockAnalysisHandle>) -> Option<Box<BlockPreconditioner>> {
    let analysis = Arc::clone(&handle?.analysis);
    catch_unwind(AssertUnwindSafe(|| BlockPreconditioner::new(analysis)))
        .ok()?
        .ok()
        .map(Box::new)
}

extern "C" fn destroy(preconditioner: Option<Box<BlockPreconditioner>>) {
    drop(preconditioner);
}

/// # Safety
///
/// `data` holds `n` values that the caller does not write during the call.
unsafe extern "C" fn setup(
    preconditioner: Option<&mut BlockPreconditioner>,
    data: *const f64,
    n: i64,
) -> c_int {
    let Some(preconditioner) = preconditioner else {
        return ERROR_NULL_POINTER;
    };
    let Ok(n) = usize::try_from(n) else {
        return ERROR_LENGTH;
    };
    if data.is_null() {
        return ERROR_NULL_POINTER;
    }
    if !preconditioner.analysis().reads_within(n) {
        return ERROR_LENGTH;
    }
    // SAFETY: the caller passes `n` values it does not write during the call.
    let data = unsafe { std::slice::from_raw_parts(data, n) };
    match catch_unwind(AssertUnwindSafe(|| preconditioner.setup(data))) {
        Ok(Ok(())) => SUCCESS,
        Ok(Err(_)) => RECOVERABLE,
        Err(_) => ERROR_PANIC,
    }
}

/// # Safety
///
/// `r` and `z` each hold one value per state and do not overlap.
unsafe extern "C" fn solve(
    preconditioner: Option<&mut BlockPreconditioner>,
    r: *const f64,
    z: *mut f64,
) -> c_int {
    let Some(preconditioner) = preconditioner else {
        return ERROR_NULL_POINTER;
    };
    if r.is_null() || z.is_null() {
        return ERROR_NULL_POINTER;
    }
    let n = preconditioner.size();
    // SAFETY: the caller passes `n` values in each, and they do not overlap.
    let (r, z) = unsafe {
        (
            std::slice::from_raw_parts(r, n),
            std::slice::from_raw_parts_mut(z, n),
        )
    };
    z.copy_from_slice(r);
    match catch_unwind(AssertUnwindSafe(|| preconditioner.solve_in_place(z))) {
        Ok(()) => SUCCESS,
        Err(_) => ERROR_PANIC,
    }
}
