//! C ABI through which IDAKLU builds and applies block preconditioners.
//!
//! A [`BlockAnalysisHandle`] carries an analysis and its build's [`PreconditionerTable`], so
//! IDAKLU calls only through that table and nothing is resolved by symbol name. IDAKLU creates
//! one preconditioner per solver from it. The table leads with its ABI version, which IDAKLU
//! must match (`PYBAMM_RUST_PRECONDITIONER_ABI_VERSION`), and its size; within a version
//! entries are only appended.

#![allow(unsafe_code)]

use std::ffi::{CStr, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;
use std::sync::Arc;

use super::{BlockAnalysis, BlockPreconditioner};

/// Major version of the ABI, which a consumer must match exactly.
pub const PRECONDITIONER_ABI_VERSION: u32 = 1;

/// Name of a Python capsule holding a [`BlockAnalysisHandle`] nothing has claimed.
pub const ANALYSIS_CAPSULE: &CStr = c"pybamm.rust.block_analysis";

/// The name a consumer gives that capsule as it takes the handle; then only it releases it.
pub const CLAIMED_ANALYSIS_CAPSULE: &CStr = c"pybamm.rust.block_analysis.claimed";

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
    pub ffi: &'static PreconditionerTable,
    /// A boxed `Arc<BlockAnalysis>`.
    pub analysis: *mut c_void,
}

impl BlockAnalysisHandle {
    /// Box a share of `analysis` into a handle, which only [`PreconditionerTable::release`]
    /// frees.
    pub fn into_raw(analysis: Arc<BlockAnalysis>) -> NonNull<Self> {
        let analysis = Box::into_raw(Box::new(analysis)).cast::<c_void>();
        NonNull::from(Box::leak(Box::new(Self {
            ffi: &PRECONDITIONER_TABLE,
            analysis,
        })))
    }
}

/// Entry points shared by every [`BlockAnalysisHandle`] one build makes.
#[repr(C)]
#[derive(Debug)]
pub struct PreconditionerTable {
    pub abi_version: u32,
    /// `size_of::<PreconditionerTable>()` in the build that made the handle.
    pub size: u32,
    /// Free a handle and its share of the analysis.
    pub release: unsafe extern "C" fn(*mut BlockAnalysisHandle),
    /// The number of states of an analysis.
    pub n_states: unsafe extern "C" fn(*const c_void) -> i64,
    /// A new preconditioner applying an analysis; null on failure.
    pub create: unsafe extern "C" fn(*const c_void) -> *mut c_void,
    /// Free a preconditioner from `create`.
    pub destroy: unsafe extern "C" fn(*mut c_void),
    /// Set up a preconditioner from `n` values of the iteration matrix's CSC data.
    pub setup: unsafe extern "C" fn(*mut c_void, *const f64, i64) -> c_int,
    /// Apply a preconditioner: `z = P^-1 r`, with `r` and `z` one value per state each.
    pub solve: unsafe extern "C" fn(*mut c_void, *const f64, *mut f64) -> c_int,
}

/// The table every handle of this build points to.
pub static PRECONDITIONER_TABLE: PreconditionerTable = PreconditionerTable {
    abi_version: PRECONDITIONER_ABI_VERSION,
    size: table_size(),
    release: pybamm_rust_preconditioner_release,
    n_states,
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

/// Free a handle and its share of the analysis; a null does nothing.
///
/// # Safety
///
/// `handle` is null or came from [`BlockAnalysisHandle::into_raw`] and is released once.
pub unsafe extern "C" fn pybamm_rust_preconditioner_release(handle: *mut BlockAnalysisHandle) {
    if handle.is_null() {
        return;
    }
    // SAFETY: the caller hands over the only reference to a handle `into_raw` boxed, whose
    // `analysis` is the boxed `Arc` it made.
    unsafe {
        let handle = Box::from_raw(handle);
        drop(Box::from_raw(handle.analysis.cast::<Arc<BlockAnalysis>>()));
    }
}

/// # Safety
///
/// `analysis` is a handle's `analysis`.
unsafe extern "C" fn n_states(analysis: *const c_void) -> i64 {
    if analysis.is_null() {
        return i64::from(ERROR_NULL_POINTER);
    }
    // SAFETY: a handle's `analysis` is a live boxed `Arc<BlockAnalysis>`.
    let analysis = unsafe { &*analysis.cast::<Arc<BlockAnalysis>>() };
    i64::try_from(analysis.size()).unwrap_or(i64::MAX)
}

/// # Safety
///
/// `analysis` is a handle's `analysis`.
unsafe extern "C" fn create(analysis: *const c_void) -> *mut c_void {
    if analysis.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: a handle's `analysis` is a live boxed `Arc<BlockAnalysis>`.
    let analysis = unsafe { &*analysis.cast::<Arc<BlockAnalysis>>() };
    catch_unwind(AssertUnwindSafe(|| {
        BlockPreconditioner::new(Arc::clone(analysis))
    }))
    .ok()
    .and_then(Result::ok)
    .map_or(std::ptr::null_mut(), |preconditioner| {
        Box::into_raw(Box::new(preconditioner)).cast()
    })
}

/// # Safety
///
/// `preconditioner` is null or came from `create` and is destroyed once.
unsafe extern "C" fn destroy(preconditioner: *mut c_void) {
    if !preconditioner.is_null() {
        // SAFETY: the caller hands over the box `create` made.
        drop(unsafe { Box::from_raw(preconditioner.cast::<BlockPreconditioner>()) });
    }
}

/// # Safety
///
/// `preconditioner` came from `create`, no other call is using it, and `data` holds `n`
/// values.
unsafe extern "C" fn setup(preconditioner: *mut c_void, data: *const f64, n: i64) -> c_int {
    if preconditioner.is_null() || data.is_null() {
        return ERROR_NULL_POINTER;
    }
    // SAFETY: the caller gives exclusive use of a live preconditioner.
    let preconditioner = unsafe { &mut *preconditioner.cast::<BlockPreconditioner>() };
    let Ok(n) = usize::try_from(n) else {
        return ERROR_LENGTH;
    };
    if preconditioner
        .analysis()
        .read_entries()
        .last()
        .is_some_and(|&last| last >= n)
    {
        return ERROR_LENGTH;
    }
    // SAFETY: `data` holds `n` values the caller does not write during the call.
    let data = unsafe { std::slice::from_raw_parts(data, n) };
    match catch_unwind(AssertUnwindSafe(|| preconditioner.setup(data))) {
        Ok(Ok(())) => SUCCESS,
        Ok(Err(_)) => RECOVERABLE,
        Err(_) => ERROR_PANIC,
    }
}

/// # Safety
///
/// `preconditioner` came from `create`, no other call is using it, and `r` and `z` each hold
/// one value per state and do not overlap.
unsafe extern "C" fn solve(preconditioner: *mut c_void, r: *const f64, z: *mut f64) -> c_int {
    if preconditioner.is_null() || r.is_null() || z.is_null() {
        return ERROR_NULL_POINTER;
    }
    // SAFETY: the caller gives exclusive use of a live preconditioner.
    let preconditioner = unsafe { &mut *preconditioner.cast::<BlockPreconditioner>() };
    let n = preconditioner.size();
    // SAFETY: `r` and `z` each hold `n` values and do not overlap.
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
