//! A Jacobi block solver plugin written against [`ExternalBlockSolverAbi`], for testing the
//! external block solver interface end to end.

#![allow(unsafe_code)]

use std::ffi::{c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::spec::{EXTERNAL_BLOCK_SOLVER_ABI_VERSION, ExternalBlockSolverAbi};

struct Jacobi {
    diagonal: Vec<Option<usize>>,
    inverse: Vec<f64>,
}

/// # Safety
///
/// `indptr` holds `size + 1` column pointers and `indices` the rows they delimit.
unsafe extern "C" fn create(
    size: i64,
    indptr: *const i64,
    indices: *const i64,
    _options: *const c_char,
) -> *mut c_void {
    let Ok(n) = usize::try_from(size) else {
        return std::ptr::null_mut();
    };
    let built = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the caller passes `n + 1` column pointers.
        let indptr = unsafe { std::slice::from_raw_parts(indptr, n + 1) };
        let nnz = usize::try_from(indptr[n]).unwrap_or(0);
        // SAFETY: the column pointers delimit `nnz` rows.
        let indices = unsafe { std::slice::from_raw_parts(indices, nnz) };
        let mut diagonal = vec![None; n];
        for (c, entry) in diagonal.iter_mut().enumerate() {
            let start = usize::try_from(indptr[c]).unwrap_or(0);
            let end = usize::try_from(indptr[c + 1]).unwrap_or(0);
            *entry = (start..end).find(|&e| usize::try_from(indices[e]) == Ok(c));
        }
        Jacobi {
            diagonal,
            inverse: vec![0.0; n],
        }
    }));
    built.map_or(std::ptr::null_mut(), |jacobi| {
        Box::into_raw(Box::new(jacobi)).cast()
    })
}

/// # Safety
///
/// `context` came from `create`, and `values` holds one value per entry of its pattern.
unsafe extern "C" fn setup(context: *mut c_void, values: *const f64) -> c_int {
    // SAFETY: the caller gives exclusive use of a live context.
    let jacobi = unsafe { &mut *context.cast::<Jacobi>() };
    for (inverse, entry) in jacobi.inverse.iter_mut().zip(&jacobi.diagonal) {
        let Some(e) = *entry else { return 1 };
        // SAFETY: `e` is a position in the pattern, so in `values`.
        let value = unsafe { *values.add(e) };
        if value == 0.0 {
            return 1;
        }
        *inverse = value.recip();
    }
    0
}

/// # Safety
///
/// `context` came from `create`, and `x` holds one value per state of its block.
unsafe extern "C" fn solve(context: *mut c_void, x: *mut f64) {
    // SAFETY: the caller gives use of a live context.
    let jacobi = unsafe { &*context.cast::<Jacobi>() };
    // SAFETY: `x` holds one value per state.
    let x = unsafe { std::slice::from_raw_parts_mut(x, jacobi.inverse.len()) };
    for (xi, inverse) in x.iter_mut().zip(&jacobi.inverse) {
        *xi *= inverse;
    }
}

/// # Safety
///
/// `context` came from `create` and is destroyed once.
unsafe extern "C" fn destroy(context: *mut c_void) {
    // SAFETY: the caller hands over the box `create` made.
    drop(unsafe { Box::from_raw(context.cast::<Jacobi>()) });
}

/// The example plugin's table.
pub static EXAMPLE_BLOCK_SOLVER: ExternalBlockSolverAbi = ExternalBlockSolverAbi {
    abi_version: EXTERNAL_BLOCK_SOLVER_ABI_VERSION,
    create: Some(create),
    setup: Some(setup),
    solve: Some(solve),
    destroy: Some(destroy),
};
