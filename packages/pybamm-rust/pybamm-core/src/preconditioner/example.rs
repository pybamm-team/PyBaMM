//! A Jacobi block solver plugin written against [`ExternalBlockSolverAbi`], for testing the
//! external block solver interface end to end.

#![allow(unsafe_code)]

use std::ffi::{c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::spec::{EXTERNAL_BLOCK_SOLVER_ABI_VERSION, ExternalBlockSolverAbi};

struct Jacobi {
    /// Position of each state's diagonal entry in the pattern, if stored.
    diagonal: Vec<Option<usize>>,
    nnz: usize,
    inverse: Vec<f64>,
}

impl Jacobi {
    fn new(indptr: &[i64], indices: &[i64]) -> Self {
        let n = indptr.len() - 1;
        let position = |k: i64| usize::try_from(k).unwrap_or(0);
        let diagonal = (0..n)
            .map(|c| {
                (position(indptr[c])..position(indptr[c + 1]))
                    .find(|&e| usize::try_from(indices[e]) == Ok(c))
            })
            .collect();
        Self {
            diagonal,
            nnz: indices.len(),
            inverse: vec![0.0; n],
        }
    }

    fn setup(&mut self, values: &[f64]) -> c_int {
        for (inverse, entry) in self.inverse.iter_mut().zip(&self.diagonal) {
            match entry.map(|e| values[e]) {
                Some(value) if value != 0.0 => *inverse = value.recip(),
                _ => return 1,
            }
        }
        0
    }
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
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the caller passes `n + 1` column pointers and the rows they delimit.
        let (indptr, indices) = unsafe {
            let indptr = std::slice::from_raw_parts(indptr, n + 1);
            let nnz = usize::try_from(indptr[n]).unwrap_or(0);
            (indptr, std::slice::from_raw_parts(indices, nnz))
        };
        Jacobi::new(indptr, indices)
    }))
    .map_or(std::ptr::null_mut(), |jacobi| {
        Box::into_raw(Box::new(jacobi)).cast()
    })
}

/// # Safety
///
/// `context` came from `create`, and `values` holds one value per entry of its pattern.
unsafe extern "C" fn setup(context: *mut c_void, values: *const f64) -> c_int {
    // SAFETY: the caller gives exclusive use of a live context and its pattern's values.
    let (jacobi, values) = unsafe {
        let jacobi = &mut *context.cast::<Jacobi>();
        let values = std::slice::from_raw_parts(values, jacobi.nnz);
        (jacobi, values)
    };
    jacobi.setup(values)
}

/// # Safety
///
/// `context` came from `create`, and `x` holds one value per state of its block.
unsafe extern "C" fn solve(context: *mut c_void, x: *mut f64) {
    // SAFETY: the caller gives use of a live context and one value per state.
    let (jacobi, x) = unsafe {
        let jacobi = &*context.cast::<Jacobi>();
        (
            jacobi,
            std::slice::from_raw_parts_mut(x, jacobi.inverse.len()),
        )
    };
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
