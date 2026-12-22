//! C ABI for the C++ IDAKLU solver: each [`EvaluatorHandle`] and [`PreconditionerHandle`]
//! carries its build's [`FfiTable`].
//!
//! Entries on an evaluator, other than `release`, return `SUCCESS` (or a count),
//! `ERROR_NULL_POINTER` on a null, or `ERROR_PANIC` on a caught panic. All require `user_data`
//! to be a handle's `model` no other call is using, `inputs` to hold `input_width` elements (or
//! be null at width zero), each buffer to hold the count its `# Safety` names, and no output to
//! overlap another argument.

#![allow(unsafe_code)]

use crate::model::{AlgebraicBlock, CompiledModel, Workspace};
use crate::observable::ObservableKind;
use crate::preconditioner::Preconditioner;
use std::ffi::{CStr, c_void};
use std::os::raw::c_int;
use std::ptr::NonNull;
use std::sync::Arc;

/// Success return code.
pub const SUCCESS: c_int = 0;

/// Error: null pointer passed to function.
pub const ERROR_NULL_POINTER: c_int = -1;

/// Error: panic occurred during execution.
pub const ERROR_PANIC: c_int = -2;

/// Error: a non-positive block count (`n_dirs` or `n_points`) supplied to a batched FFI fn.
pub const ERROR_INVALID_PARAM: c_int = -3;

/// Error: invalid output-variable index supplied to an output-related FFI fn.
pub const ERROR_INVALID_OUTPUT: c_int = -4;

/// Error: caller invoked a sensitivity FFI on a model with no sensitivities.
pub const ERROR_NO_SENS: c_int = -6;

/// Error: caller invoked an output FFI on a model with no output variables.
pub const ERROR_NO_OUTPUTS: c_int = -7;

/// Error: caller invoked an algebraic FFI on a model with no algebraic block.
pub const ERROR_NO_ALG: c_int = -8;

/// Error: caller invoked an event FFI on a model with no events.
pub const ERROR_NO_EVENTS: c_int = -9;

/// Error: caller invoked an upsampling FFI on a model with no upsampling output.
pub const ERROR_NO_UPSAMPLING: c_int = -10;

/// Major version of the ABI, which a consumer must match exactly.
///
/// Appending an [`FfiTable`] entry keeps it; any other change to the table, an entry's
/// signature or meaning, or [`EvaluatorHandle`] bumps it, with `PYBAMM_RUST_ABI_VERSION`. The
/// `test_ffi_abi_contract` drift test holds the layout this version froze.
pub const RUST_ABI_VERSION: u32 = 2;

/// Name of a Python capsule holding an [`EvaluatorHandle`] nothing has claimed.
pub const EVALUATOR_CAPSULE: &CStr = c"pybamm.rust.evaluator";

/// The name a consumer gives that capsule as it takes the handle, after which only the
/// consumer may release it.
pub const CLAIMED_EVALUATOR_CAPSULE: &CStr = c"pybamm.rust.evaluator.claimed";

/// Name of a Python capsule owning a [`PreconditionerHandle`], for one solver to use.
pub const PRECONDITIONER_CAPSULE: &CStr = c"pybamm.rust.preconditioner";

/// What an [`EvaluatorHandle`]'s `model` points to: a shared model and the handle's own
/// scratch.
#[derive(Debug)]
pub struct FfiEvaluator {
    compiled: Arc<CompiledModel>,
    workspace: Workspace,
}

impl FfiEvaluator {
    /// Bind a fresh [`Workspace`] to an already-compiled model, without recompiling.
    pub fn new(compiled: Arc<CompiledModel>) -> Self {
        let workspace = compiled.create_workspace();
        Self {
            compiled,
            workspace,
        }
    }
}

/// One evaluator and the entry points of the build that made it.
///
/// `ffi` leads in every version, so a consumer can reach the version check through a handle of
/// any version; the rest is fixed within one.
#[repr(C)]
#[derive(Debug)]
pub struct EvaluatorHandle {
    /// Entry points for `model`.
    pub ffi: &'static FfiTable,
    /// The `user_data` every entry point takes: a boxed [`FfiEvaluator`].
    pub model: *mut c_void,
}

impl EvaluatorHandle {
    /// Box `evaluator` into a handle, which only [`FfiTable::release`] frees.
    pub fn into_raw(evaluator: FfiEvaluator) -> NonNull<Self> {
        let model = Box::into_raw(Box::new(evaluator)).cast::<c_void>();
        NonNull::from(Box::leak(Box::new(Self {
            ffi: &FFI_TABLE,
            model,
        })))
    }
}

/// One solver's block preconditioner.
///
/// Rust owns the buffers its caller fills and reads, and takes the handle as a nullable
/// reference, so the `preconditioner_*` entries need no `unsafe`.
#[repr(C)]
#[derive(Debug)]
pub struct PreconditionerHandle {
    /// Entry points for the handle.
    pub ffi: &'static FfiTable,
    preconditioner: Preconditioner,
}

impl PreconditionerHandle {
    pub const fn new(preconditioner: Preconditioner) -> Self {
        Self {
            ffi: &FFI_TABLE,
            preconditioner,
        }
    }
}

/// Entry points shared by every handle one build makes.
///
/// `abi_version` and `size` lead every version's table, so a consumer can refuse a mismatch
/// before reading an entry. Entries are only appended within a version, and a consumer needs
/// `size` to cover every entry it reads.
#[repr(C)]
#[derive(Debug)]
pub struct FfiTable {
    pub abi_version: u32,
    /// `size_of::<FfiTable>()` in the build that made the handle.
    pub size: u32,
    pub release: unsafe extern "C" fn(*mut EvaluatorHandle),
    pub n_states: unsafe extern "C" fn(*const c_void) -> c_int,
    pub n_inputs: unsafe extern "C" fn(*const c_void) -> c_int,
    pub jac_nnz: unsafe extern "C" fn(*const c_void) -> c_int,
    pub n_sens_params: unsafe extern "C" fn(*const c_void) -> c_int,
    pub eval_rhs: unsafe extern "C" fn(f64, *const f64, *const f64, *mut f64, *mut c_void) -> c_int,
    pub jac_assemble:
        unsafe extern "C" fn(f64, *const f64, *const f64, f64, *mut f64, *mut c_void) -> c_int,
    pub jac_action: unsafe extern "C" fn(
        f64,
        *const f64,
        *const f64,
        *const f64,
        *mut f64,
        *mut c_void,
    ) -> c_int,
    pub jac_action_batch: unsafe extern "C" fn(
        f64,
        *const f64,
        *const f64,
        c_int,
        *const f64,
        *mut f64,
        *mut c_void,
    ) -> c_int,
    pub mass_action: unsafe extern "C" fn(*const f64, *mut f64, *mut c_void) -> c_int,
    pub sens_eval_all:
        unsafe extern "C" fn(f64, *const f64, *const f64, *mut f64, *mut c_void) -> c_int,
    pub output_sens_project: unsafe extern "C" fn(
        f64,
        *const f64,
        *const f64,
        *const f64,
        *mut f64,
        *mut c_void,
    ) -> c_int,
    pub n_outputs: unsafe extern "C" fn(*const c_void) -> c_int,
    pub output_len: unsafe extern "C" fn(*const c_void, c_int) -> c_int,
    pub output_eval_batch: unsafe extern "C" fn(
        *const f64,
        *const f64,
        c_int,
        *const f64,
        *mut f64,
        *mut c_void,
    ) -> c_int,
    pub n_algebraic: unsafe extern "C" fn(*const c_void) -> c_int,
    pub alg_jac_nnz: unsafe extern "C" fn(*const c_void) -> c_int,
    pub alg_res: unsafe extern "C" fn(f64, *const f64, *const f64, *mut f64, *mut c_void) -> c_int,
    pub alg_jac_assemble:
        unsafe extern "C" fn(f64, *const f64, *const f64, *mut f64, *mut c_void) -> c_int,
    pub total_event_len: unsafe extern "C" fn(*const c_void) -> c_int,
    pub events_eval: unsafe extern "C" fn(
        f64,
        *const f64,
        *const f64,
        *const f64,
        *mut f64,
        *mut c_void,
    ) -> c_int,
    pub upsampling_len: unsafe extern "C" fn(*const c_void) -> c_int,
    pub upsampling_eval:
        unsafe extern "C" fn(f64, *const f64, *const f64, *mut f64, *mut c_void) -> c_int,
    pub jac_pattern: unsafe extern "C" fn(*const c_void, *mut i64, *mut i64) -> c_int,
    pub state_ids: unsafe extern "C" fn(*const c_void, *mut f64) -> c_int,
    pub alg_jac_pattern: unsafe extern "C" fn(*const c_void, *mut i64, *mut i64) -> c_int,
    pub events_read_y_dot: unsafe extern "C" fn(*const c_void, *mut c_int) -> c_int,
    pub preconditioner_matrix: extern "C" fn(Option<&mut PreconditionerHandle>, c_int) -> *mut f64,
    pub preconditioner_vector: extern "C" fn(Option<&mut PreconditionerHandle>, c_int) -> *mut f64,
    pub preconditioner_setup: extern "C" fn(Option<&mut PreconditionerHandle>) -> c_int,
    pub preconditioner_solve: extern "C" fn(Option<&mut PreconditionerHandle>) -> c_int,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the assertion below bounds the table far inside u32"
)]
const FFI_TABLE_SIZE: u32 = size_of::<FfiTable>() as u32;
const _: () = assert!(size_of::<FfiTable>() < 1 << 16);

// Every version's consumer reads these offsets before it knows the version.
const _: () = {
    assert!(std::mem::offset_of!(EvaluatorHandle, ffi) == 0);
    assert!(std::mem::offset_of!(PreconditionerHandle, ffi) == 0);
    assert!(std::mem::offset_of!(FfiTable, abi_version) == 0);
    assert!(std::mem::offset_of!(FfiTable, size) == 4);
};

/// The table every handle this build makes points to.
pub static FFI_TABLE: FfiTable = FfiTable {
    abi_version: RUST_ABI_VERSION,
    size: FFI_TABLE_SIZE,
    release: pybamm_rust_release,
    n_states: pybamm_rust_n_states,
    n_inputs: pybamm_rust_n_inputs,
    jac_nnz: pybamm_rust_jac_nnz,
    n_sens_params: pybamm_rust_n_sens_params,
    eval_rhs: pybamm_rust_eval_rhs,
    jac_assemble: pybamm_rust_jac_assemble,
    jac_action: pybamm_rust_jac_action,
    jac_action_batch: pybamm_rust_jac_action_batch,
    mass_action: pybamm_rust_mass_action,
    sens_eval_all: pybamm_rust_sens_eval_all,
    output_sens_project: pybamm_rust_output_sens_project,
    n_outputs: pybamm_rust_n_outputs,
    output_len: pybamm_rust_output_len,
    output_eval_batch: pybamm_rust_output_eval_batch,
    n_algebraic: pybamm_rust_n_algebraic,
    alg_jac_nnz: pybamm_rust_alg_jac_nnz,
    alg_res: pybamm_rust_alg_res,
    alg_jac_assemble: pybamm_rust_alg_jac_assemble,
    total_event_len: pybamm_rust_total_event_len,
    events_eval: pybamm_rust_events_eval,
    upsampling_len: pybamm_rust_upsampling_len,
    upsampling_eval: pybamm_rust_upsampling_eval,
    jac_pattern: pybamm_rust_jac_pattern,
    state_ids: pybamm_rust_state_ids,
    alg_jac_pattern: pybamm_rust_alg_jac_pattern,
    events_read_y_dot: pybamm_rust_events_read_y_dot,
    preconditioner_matrix: pybamm_rust_preconditioner_matrix,
    preconditioner_vector: pybamm_rust_preconditioner_vector,
    preconditioner_setup: pybamm_rust_preconditioner_setup,
    preconditioner_solve: pybamm_rust_preconditioner_solve,
};

/// Free a handle from [`EvaluatorHandle::into_raw`], and its evaluator; null is a no-op.
///
/// # Safety
///
/// `handle` must be null or a handle not yet released, which no call is using or will use.
pub unsafe extern "C" fn pybamm_rust_release(handle: *mut EvaluatorHandle) {
    if handle.is_null() {
        return;
    }
    // SAFETY: the caller hands back a live handle from `into_raw`, whose `model` it boxed.
    unsafe {
        let handle = Box::from_raw(handle);
        drop(Box::from_raw(handle.model.cast::<FfiEvaluator>()));
    }
}

/// Run `body` on the model behind `user_data`, rejecting nulls and containing panics.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`, not mutably aliased for the call.
#[inline]
unsafe fn with_model<const N: usize, F>(
    user_data: *const c_void,
    required: [*const c_void; N],
    body: F,
) -> c_int
where
    F: FnOnce(&CompiledModel) -> c_int,
{
    if user_data.is_null() || any_null(required) {
        return ERROR_NULL_POINTER;
    }
    // SAFETY: null-checked above; the caller guarantees a live `FfiEvaluator`.
    let model = unsafe { &*user_data.cast::<FfiEvaluator>() };
    caught(|| body(&model.compiled)).unwrap_or(ERROR_PANIC)
}

/// Like [`with_model`], but also lends the evaluator's workspace and its `inputs` buffer.
///
/// Null `inputs` is accepted only when the model declares no input parameters. A caught panic
/// also rebuilds the workspace, so no scratch state from an interrupted call survives.
///
/// # Safety
///
/// `user_data` must point to a live, unaliased `FfiEvaluator`. When the model declares input
/// parameters, `inputs` must point to at least that many `f64`.
#[inline]
unsafe fn with_model_and_inputs<const N: usize, F>(
    user_data: *mut c_void,
    required: [*const c_void; N],
    inputs: *const f64,
    body: F,
) -> c_int
where
    F: FnOnce(&CompiledModel, &mut Workspace, &[f64]) -> c_int,
{
    if user_data.is_null() || any_null(required) {
        return ERROR_NULL_POINTER;
    }
    // SAFETY: null-checked above; the caller guarantees a live `FfiEvaluator`.
    let FfiEvaluator {
        compiled,
        workspace,
    } = unsafe { &mut *user_data.cast::<FfiEvaluator>() };
    let input_width = compiled.input_width().get();
    if input_width != 0 && inputs.is_null() {
        return ERROR_NULL_POINTER;
    }
    let inputs: &[f64] = if input_width == 0 {
        &[]
    } else {
        // SAFETY: non-null per the check above; the caller guarantees `input_width` elements.
        unsafe { borrow_slice(inputs, input_width) }
    };
    caught(|| body(compiled, workspace, inputs)).unwrap_or_else(|| {
        // Cannot unwind: `FfiEvaluator::new` built the same workspace.
        *workspace = compiled.create_workspace();
        ERROR_PANIC
    })
}

#[inline]
fn any_null<const N: usize>(pointers: [*const c_void; N]) -> bool {
    pointers.iter().any(|pointer| pointer.is_null())
}

/// Run `body`, returning `None` on an unwind so it never crosses back into C.
///
/// `AssertUnwindSafe` holds because a panic is reported, never resumed: the caller discards its
/// outputs, and [`with_model_and_inputs`] replaces the workspace, the only state a body mutates.
/// A payload whose own drop panics escapes this, and the `extern "C"` boundary then aborts.
#[inline]
fn caught<F: FnOnce() -> c_int>(body: F) -> Option<c_int> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).ok()
}

/// `count` as a C `int`, panicking (so `ERROR_PANIC`) where a cast would wrap it.
///
/// A wrapped positive count would size the caller's buffer smaller than Rust then writes.
#[inline]
fn c_count(count: usize) -> c_int {
    c_int::try_from(count).expect("count exceeds the C int range")
}

/// `index` as a position in `0..len`, or `None` when negative or out of range.
#[inline]
fn checked_index(index: c_int, len: usize) -> Option<usize> {
    usize::try_from(index).ok().filter(|&index| index < len)
}

/// `count` as a block count, or `None` unless it is positive.
#[inline]
fn positive_count(count: c_int) -> Option<usize> {
    usize::try_from(count).ok().filter(|&count| count > 0)
}

/// Element count of `blocks` contiguous blocks of `width`, panicking rather than wrapping.
///
/// No caller buffer can hold an overflowing count, so overflow is a contract violation.
#[inline]
const fn blocks_len(blocks: usize, width: usize) -> usize {
    blocks
        .checked_mul(width)
        .expect("buffer length overflows usize")
}

/// Copy `indices` into `out` as C's `int64_t`, panicking (so `ERROR_PANIC`) on a length
/// mismatch or an index past its range.
#[inline]
fn write_indices(out: &mut [i64], indices: &[usize]) {
    assert_eq!(out.len(), indices.len(), "index buffer length");
    for (out, &index) in out.iter_mut().zip(indices) {
        *out = i64::try_from(index).expect("index exceeds the int64_t range");
    }
}

/// Borrow `len` elements of a caller-provided buffer.
///
/// # Safety
///
/// `pointer` must be non-null and point to `len` initialized `T`, unaliased for the borrow.
#[inline]
const unsafe fn borrow_slice<'a, T>(pointer: *const T, len: usize) -> &'a [T] {
    // SAFETY: guaranteed by this function's own contract.
    unsafe { std::slice::from_raw_parts(pointer, len) }
}

/// Borrow `len` writable elements of a caller-provided buffer.
///
/// # Safety
///
/// `pointer` must be non-null and point to `len` writable `T`, unaliased for the borrow.
#[inline]
const unsafe fn borrow_slice_mut<'a, T>(pointer: *mut T, len: usize) -> &'a mut [T] {
    // SAFETY: guaranteed by this function's own contract.
    unsafe { std::slice::from_raw_parts_mut(pointer, len) }
}

/// Evaluate the right-hand side `f(t, y)` into `f_out`.
///
/// # Safety
///
/// `y` and `f_out` must hold `n_states` elements.
pub unsafe extern "C" fn pybamm_rust_eval_rhs(
    t: f64,
    y: *const f64,
    inputs: *const f64,
    f_out: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [y.cast(), f_out.cast()],
            inputs,
            |model, ws, inputs| {
                let n_states = model.n_states();
                model.eval_rhs(
                    ws,
                    t,
                    borrow_slice(y, n_states),
                    inputs,
                    borrow_slice_mut(f_out, n_states),
                );
                SUCCESS
            },
        )
    }
}

/// Number of states in the model.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`.
pub unsafe extern "C" fn pybamm_rust_n_states(user_data: *const c_void) -> c_int {
    // SAFETY: the caller keeps `user_data` live, and `with_model` null-checks it.
    unsafe { with_model(user_data, [], |model| c_count(model.n_states())) }
}

/// Packed width of the model's `inputs` buffer.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`.
pub unsafe extern "C" fn pybamm_rust_n_inputs(user_data: *const c_void) -> c_int {
    // SAFETY: the caller keeps `user_data` live, and `with_model` null-checks it.
    unsafe { with_model(user_data, [], |model| c_count(model.input_width().get())) }
}

/// Assemble `J = df/dy - cj*M` into a pre-allocated CSC data buffer.
///
/// # Safety
///
/// `y` must hold `n_states` elements and `jac_data` `nnz` elements.
pub unsafe extern "C" fn pybamm_rust_jac_assemble(
    t: f64,
    y: *const f64,
    inputs: *const f64,
    cj: f64,
    jac_data: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [y.cast(), jac_data.cast()],
            inputs,
            |model, ws, inputs| {
                let (n_states, nnz) = (model.n_states(), model.nnz());
                model.assemble_jacobian_csc_into(
                    ws,
                    t,
                    borrow_slice(y, n_states),
                    inputs,
                    cj,
                    borrow_slice_mut(jac_data, nnz),
                );
                SUCCESS
            },
        )
    }
}

/// Number of non-zeros in the Jacobian.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`.
pub unsafe extern "C" fn pybamm_rust_jac_nnz(user_data: *const c_void) -> c_int {
    // SAFETY: the caller keeps `user_data` live, and `with_model` null-checks it.
    unsafe { with_model(user_data, [], |model| c_count(model.nnz())) }
}

/// Jacobian-vector product `df/dy @ v`, without the mass term.
///
/// # Safety
///
/// `y`, `v` and `jv` must hold `n_states` elements.
pub unsafe extern "C" fn pybamm_rust_jac_action(
    t: f64,
    y: *const f64,
    inputs: *const f64,
    v: *const f64,
    jv: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [y.cast(), v.cast(), jv.cast()],
            inputs,
            |model, ws, inputs| {
                let n_states = model.n_states();
                model.jac_action(
                    ws,
                    t,
                    borrow_slice(y, n_states),
                    inputs,
                    borrow_slice(v, n_states),
                    borrow_slice_mut(jv, n_states),
                );
                SUCCESS
            },
        )
    }
}

/// Jacobian-vector products `df/dy @ v` in `n_dirs` directions, sharing one primal pass.
///
/// `vs` and `jvs` hold one `n_states` block per direction, contiguously, and each block matches
/// [`pybamm_rust_jac_action`] bitwise. Also returns `ERROR_INVALID_PARAM` for a non-positive
/// `n_dirs`.
///
/// # Safety
///
/// `y` must hold `n_states` elements, and `vs` and `jvs` `n_dirs * n_states`.
pub unsafe extern "C" fn pybamm_rust_jac_action_batch(
    t: f64,
    y: *const f64,
    inputs: *const f64,
    n_dirs: c_int,
    vs: *const f64,
    jvs: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [y.cast(), vs.cast(), jvs.cast()],
            inputs,
            |model, ws, inputs| {
                let Some(dirs) = positive_count(n_dirs) else {
                    return ERROR_INVALID_PARAM;
                };
                let n_states = model.n_states();
                let len = blocks_len(dirs, n_states);
                model
                    .jac_action_at(ws, t, borrow_slice(y, n_states), inputs)
                    .apply_lanes(
                        borrow_slice(vs, len).chunks_exact(n_states),
                        borrow_slice_mut(jvs, len).chunks_exact_mut(n_states),
                    );
                SUCCESS
            },
        )
    }
}

/// Mass-matrix action `mv = M @ v`.
///
/// # Safety
///
/// `v` and `mv` must hold `n_states` elements.
pub unsafe extern "C" fn pybamm_rust_mass_action(
    v: *const f64,
    mv: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model(user_data, [v.cast(), mv.cast()], |model| {
            let n_states = model.n_states();
            model.mass_action(borrow_slice(v, n_states), borrow_slice_mut(mv, n_states));
            SUCCESS
        })
    }
}

/// Number of forward-sensitivity parameters configured on the model.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`.
pub unsafe extern "C" fn pybamm_rust_n_sens_params(user_data: *const c_void) -> c_int {
    // SAFETY: the caller keeps `user_data` live, and `with_model` null-checks it.
    unsafe { with_model(user_data, [], |model| c_count(model.n_sens_params())) }
}

/// Evaluate `df/dp` for all sensitivity parameters into `df_dp_out`.
///
/// Layout: `df_dp_out[i*n_states + j] = ∂f_j/∂p_i`. Also returns `ERROR_NO_SENS`.
///
/// # Safety
///
/// `y` must hold `n_states` elements and `df_dp_out` `n_sens_params * n_states`.
pub unsafe extern "C" fn pybamm_rust_sens_eval_all(
    t: f64,
    y: *const f64,
    inputs: *const f64,
    df_dp_out: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [y.cast(), df_dp_out.cast()],
            inputs,
            |model, ws, inputs| {
                if model.n_sens_params() == 0 {
                    return ERROR_NO_SENS;
                }
                let n_states = model.n_states();
                let n_sens = model.n_sens_params();
                model.eval_sens_all(
                    ws,
                    t,
                    borrow_slice(y, n_states),
                    inputs,
                    borrow_slice_mut(df_dp_out, blocks_len(n_sens, n_states)),
                );
                SUCCESS
            },
        )
    }
}

/// Project state sensitivities onto output sensitivities for every output.
///
/// `dvar/dp_k = dH/dp . e_k + dH/dy . y_sens_k`, with layouts `y_sens[k*n_states + j]`
/// and `out[k*n_out + o]`. Also returns `ERROR_NO_OUTPUTS` or `ERROR_NO_SENS`.
///
/// # Safety
///
/// `y` must hold `n_states`, `y_sens` `n_sens_params * n_states` and `out`
/// `n_sens_params * total_output_len` elements.
pub unsafe extern "C" fn pybamm_rust_output_sens_project(
    t: f64,
    y: *const f64,
    inputs: *const f64,
    y_sens: *const f64,
    out: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [y.cast(), y_sens.cast(), out.cast()],
            inputs,
            |model, ws, inputs| {
                if model.n_outputs() == 0 {
                    return ERROR_NO_OUTPUTS;
                }
                if model.n_sens_params() == 0 {
                    return ERROR_NO_SENS;
                }
                let n_states = model.n_states();
                let (n_sens, n_out) = (model.n_sens_params(), model.total_output_len());
                model.output_sens_project(
                    ws,
                    t,
                    borrow_slice(y, n_states),
                    inputs,
                    borrow_slice(y_sens, blocks_len(n_sens, n_states)),
                    borrow_slice_mut(out, blocks_len(n_sens, n_out)),
                );
                SUCCESS
            },
        )
    }
}

/// Number of compiled output-variable expressions on the model.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`.
pub unsafe extern "C" fn pybamm_rust_n_outputs(user_data: *const c_void) -> c_int {
    // SAFETY: the caller keeps `user_data` live, and `with_model` null-checks it.
    unsafe { with_model(user_data, [], |model| c_count(model.n_outputs())) }
}

/// Length of output variable `var_idx`, or `ERROR_INVALID_OUTPUT` if out of range.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`.
pub unsafe extern "C" fn pybamm_rust_output_len(user_data: *const c_void, var_idx: c_int) -> c_int {
    // SAFETY: the caller keeps `user_data` live, and `with_model` null-checks it.
    unsafe {
        with_model(user_data, [], |model| {
            checked_index(var_idx, model.n_outputs()).map_or(ERROR_INVALID_OUTPUT, |var| {
                c_count(model.output_len_at(var))
            })
        })
    }
}

/// Evaluate every output variable at `n_points` trajectory points.
///
/// `ys` is `(n_states, n_points)` F-contiguous and `out` holds each point's stacked outputs
/// contiguously; results match per-point evaluation bitwise. Also returns
/// `ERROR_INVALID_PARAM` for a non-positive `n_points`, or `ERROR_NO_OUTPUTS`.
///
/// # Safety
///
/// `ts` must hold `n_points`, `ys` `n_points * n_states` and `out`
/// `n_points * total_output_len` elements.
pub unsafe extern "C" fn pybamm_rust_output_eval_batch(
    ts: *const f64,
    ys: *const f64,
    n_points: c_int,
    inputs: *const f64,
    out: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [ts.cast(), ys.cast(), out.cast()],
            inputs,
            |model, ws, inputs| {
                let Some(points) = positive_count(n_points) else {
                    return ERROR_INVALID_PARAM;
                };
                if model.n_outputs() == 0 {
                    return ERROR_NO_OUTPUTS;
                }
                let n_states = model.n_states();
                let total = model.total_output_len();
                model.eval_outputs_batch(
                    ws,
                    borrow_slice(ts, points),
                    borrow_slice(ys, blocks_len(points, n_states)),
                    inputs,
                    borrow_slice_mut(out, blocks_len(points, total)),
                );
                SUCCESS
            },
        )
    }
}

/// Number of algebraic variables, the algebraic residual's length, or 0 without a block.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`.
pub unsafe extern "C" fn pybamm_rust_n_algebraic(user_data: *const c_void) -> c_int {
    // SAFETY: the caller keeps `user_data` live, and `with_model` null-checks it.
    unsafe {
        with_model(user_data, [], |model| {
            c_count(model.algebraic().map_or(0, AlgebraicBlock::n_variables))
        })
    }
}

/// Number of non-zeros in the algebraic Jacobian, or 0 without a block.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`.
pub unsafe extern "C" fn pybamm_rust_alg_jac_nnz(user_data: *const c_void) -> c_int {
    // SAFETY: the caller keeps `user_data` live, and `with_model` null-checks it.
    unsafe {
        with_model(user_data, [], |model| {
            c_count(model.algebraic().map_or(0, |block| block.jacobian().nnz()))
        })
    }
}

/// Evaluate the algebraic residual `g(t, y)`, or return `ERROR_NO_ALG` without one.
///
/// # Safety
///
/// `y` must hold `n_states` elements and `output` `n_algebraic`.
pub unsafe extern "C" fn pybamm_rust_alg_res(
    t: f64,
    y: *const f64,
    inputs: *const f64,
    output: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [y.cast(), output.cast()],
            inputs,
            |model, ws, inputs| {
                let Some(block) = model.algebraic() else {
                    return ERROR_NO_ALG;
                };
                block.eval_residual(
                    ws,
                    t,
                    borrow_slice(y, model.n_states()),
                    inputs,
                    borrow_slice_mut(output, block.n_variables()),
                );
                SUCCESS
            },
        )
    }
}

/// Assemble the algebraic Jacobian `dg/dy_alg`, or return `ERROR_NO_ALG` without one.
///
/// # Safety
///
/// `y` must hold `n_states` elements and `output` `alg_jac_nnz`.
pub unsafe extern "C" fn pybamm_rust_alg_jac_assemble(
    t: f64,
    y: *const f64,
    inputs: *const f64,
    output: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [y.cast(), output.cast()],
            inputs,
            |model, ws, inputs| {
                let Some(block) = model.algebraic() else {
                    return ERROR_NO_ALG;
                };
                block.assemble_jacobian_into(
                    ws,
                    t,
                    borrow_slice(y, model.n_states()),
                    inputs,
                    borrow_slice_mut(output, block.jacobian().nnz()),
                );
                SUCCESS
            },
        )
    }
}

/// Total length of all events concatenated.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`.
pub unsafe extern "C" fn pybamm_rust_total_event_len(user_data: *const c_void) -> c_int {
    // SAFETY: the caller keeps `user_data` live, and `with_model` null-checks it.
    unsafe { with_model(user_data, [], |model| c_count(model.total_event_len())) }
}

/// Evaluate all events, concatenated in order, or return `ERROR_NO_EVENTS` without any.
///
/// `y_dot` may be null when no event reads it; otherwise a null `y_dot` is `ERROR_NULL_POINTER`.
///
/// # Safety
///
/// `y`, and a non-null `y_dot`, must hold `n_states` elements and `output` `total_event_len`.
pub unsafe extern "C" fn pybamm_rust_events_eval(
    t: f64,
    y: *const f64,
    y_dot: *const f64,
    inputs: *const f64,
    output: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [y.cast(), output.cast()],
            inputs,
            |model, ws, inputs| {
                if model.n_events() == 0 {
                    return ERROR_NO_EVENTS;
                }
                let n_states = model.n_states();
                let y_dot: &[f64] = if !y_dot.is_null() {
                    borrow_slice(y_dot, n_states)
                } else if model.events_read_y_dot().contains(&true) {
                    return ERROR_NULL_POINTER;
                } else {
                    &[]
                };
                let total_len = model.total_event_len();
                model.eval_observables(
                    ws,
                    ObservableKind::Events,
                    t,
                    borrow_slice(y, n_states),
                    y_dot,
                    inputs,
                    borrow_slice_mut(output, total_len),
                );
                SUCCESS
            },
        )
    }
}

/// Length of the upsampling output: 0 if the model has none.
///
/// # Safety
///
/// `user_data` must point to a live `FfiEvaluator`.
pub unsafe extern "C" fn pybamm_rust_upsampling_len(user_data: *const c_void) -> c_int {
    // SAFETY: the caller keeps `user_data` live, and `with_model` null-checks it.
    unsafe { with_model(user_data, [], |model| c_count(model.upsampling_len())) }
}

/// Evaluate the upsampling output, or return `ERROR_NO_UPSAMPLING` without one.
///
/// # Safety
///
/// `y` must hold `n_states` elements and `output` `upsampling_len`.
pub unsafe extern "C" fn pybamm_rust_upsampling_eval(
    t: f64,
    y: *const f64,
    inputs: *const f64,
    output: *mut f64,
    user_data: *mut c_void,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model_and_inputs(
            user_data,
            [y.cast(), output.cast()],
            inputs,
            |model, ws, inputs| {
                let len = model.upsampling_len();
                if len == 0 {
                    return ERROR_NO_UPSAMPLING;
                }
                let n_states = model.n_states();
                model.eval_observables(
                    ws,
                    ObservableKind::Upsampling,
                    t,
                    borrow_slice(y, n_states),
                    &[],
                    inputs,
                    borrow_slice_mut(output, len),
                );
                SUCCESS
            },
        )
    }
}

/// Write the CSC pattern `jac_assemble` fills: `n_states + 1` column pointers and `jac_nnz` row
/// indices, each column's rows ascending.
///
/// # Safety
///
/// `colptrs` must hold `n_states + 1` elements and `rowvals` `jac_nnz`.
pub unsafe extern "C" fn pybamm_rust_jac_pattern(
    user_data: *const c_void,
    colptrs: *mut i64,
    rowvals: *mut i64,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model(user_data, [colptrs.cast(), rowvals.cast()], |model| {
            let csc = model.csc_sparsity();
            write_indices(
                borrow_slice_mut(colptrs, model.n_states() + 1),
                csc.colptr(),
            );
            write_indices(borrow_slice_mut(rowvals, model.nnz()), csc.rowind());
            SUCCESS
        })
    }
}

/// Write IDA's `id` for each state: `1.0` differential, `0.0` algebraic.
///
/// # Safety
///
/// `ids` must hold `n_states` elements.
pub unsafe extern "C" fn pybamm_rust_state_ids(user_data: *const c_void, ids: *mut f64) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model(user_data, [ids.cast()], |model| {
            model
                .state_kinds()
                .write_ida_id(borrow_slice_mut(ids, model.n_states()));
            SUCCESS
        })
    }
}

/// Write the COO pattern `alg_jac_assemble` fills, rows indexing the algebraic block and
/// columns the state. Also returns `ERROR_NO_ALG`.
///
/// # Safety
///
/// `rows` and `cols` must each hold `alg_jac_nnz` elements.
pub unsafe extern "C" fn pybamm_rust_alg_jac_pattern(
    user_data: *const c_void,
    rows: *mut i64,
    cols: *mut i64,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model(user_data, [rows.cast(), cols.cast()], |model| {
            let Some(block) = model.algebraic() else {
                return ERROR_NO_ALG;
            };
            let nnz = block.jacobian().nnz();
            let (block_rows, block_cols) = block.jacobian_coo();
            write_indices(borrow_slice_mut(rows, nnz), block_rows);
            write_indices(borrow_slice_mut(cols, nnz), block_cols);
            SUCCESS
        })
    }
}

/// Write `1` for each event component that reads `y_dot` and `0` for each that does not, in
/// the order `events_eval` writes them. Also returns `ERROR_NO_EVENTS`.
///
/// # Safety
///
/// `flags` must hold `total_event_len` elements.
pub unsafe extern "C" fn pybamm_rust_events_read_y_dot(
    user_data: *const c_void,
    flags: *mut c_int,
) -> c_int {
    // SAFETY: the `# Safety` counts size every borrow, and the guard null-checks each pointer.
    unsafe {
        with_model(user_data, [flags.cast()], |model| {
            if model.n_events() == 0 {
                return ERROR_NO_EVENTS;
            }
            let flags = borrow_slice_mut(flags, model.total_event_len());
            for (flag, reads) in flags.iter_mut().zip(model.event_components_read_y_dot()) {
                *flag = c_int::from(reads);
            }
            SUCCESS
        })
    }
}

/// `buffer` for the caller to fill or read, or null if it does not hold `len` values.
fn lent(buffer: Option<&mut [f64]>, len: c_int) -> *mut f64 {
    buffer
        .filter(|buffer| usize::try_from(len) == Ok(buffer.len()))
        .map_or(std::ptr::null_mut(), <[f64]>::as_mut_ptr)
}

/// The iteration matrix's CSC data, `nnz` values that `preconditioner_setup` reads.
pub extern "C" fn pybamm_rust_preconditioner_matrix(
    handle: Option<&mut PreconditionerHandle>,
    nnz: c_int,
) -> *mut f64 {
    lent(handle.map(|handle| handle.preconditioner.matrix()), nnz)
}

/// The `n_states` values that `preconditioner_solve` replaces.
pub extern "C" fn pybamm_rust_preconditioner_vector(
    handle: Option<&mut PreconditionerHandle>,
    n_states: c_int,
) -> *mut f64 {
    lent(
        handle.map(|handle| handle.preconditioner.vector()),
        n_states,
    )
}

/// Set up from the matrix; 1, a recoverable failure, if a block is singular.
pub extern "C" fn pybamm_rust_preconditioner_setup(
    handle: Option<&mut PreconditionerHandle>,
) -> c_int {
    let Some(handle) = handle else {
        return ERROR_NULL_POINTER;
    };
    caught(|| c_int::from(handle.preconditioner.setup().is_err())).unwrap_or(ERROR_PANIC)
}

/// Replace the vector `r` by `P^-1 r`, after a successful set-up.
pub extern "C" fn pybamm_rust_preconditioner_solve(
    handle: Option<&mut PreconditionerHandle>,
) -> c_int {
    let Some(handle) = handle else {
        return ERROR_NULL_POINTER;
    };
    caught(|| {
        handle.preconditioner.solve();
        SUCCESS
    })
    .unwrap_or(ERROR_PANIC)
}

#[cfg(test)]
// Each test owns the pointers it passes, so its setup is the safety argument.
#[allow(clippy::undocumented_unsafe_blocks)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::arena::{Arena, NodeId};
    use crate::jacobian::tests::banded_nonlinear;
    use crate::model::test_fixtures::{
        compile, compile_with, compile_with_sens, doubling_model, element, identity_mass_matrix,
        input, observing, split_algebraic_model,
    };
    use crate::node::Node;
    use crate::params::ParamIdx;
    use crate::preconditioner::{BlockAnalysis, BlockSpec, Lu, SchurComplement, StageSpec};

    /// An evaluator over `model`, as C++ receives one.
    fn evaluator(model: CompiledModel) -> Box<FfiEvaluator> {
        Box::new(FfiEvaluator::new(Arc::new(model)))
    }

    /// `f(y) = 2*y` with an identity mass matrix.
    fn create_test_model() -> Box<FfiEvaluator> {
        evaluator(doubling_model(2))
    }

    #[test]
    fn a_handle_serves_its_model_through_its_own_table() {
        let handle = EvaluatorHandle::into_raw(FfiEvaluator::new(Arc::new(doubling_model(2))));
        let (ffi, model) = unsafe { (handle.as_ref().ffi, handle.as_ref().model) };
        assert!(std::ptr::eq(ffi, &raw const FFI_TABLE));
        assert_eq!(
            (ffi.abi_version, ffi.size as usize),
            (RUST_ABI_VERSION, size_of::<FfiTable>())
        );

        let y = [1.0, 3.0];
        let mut f_out = [0.0; 2];
        let status =
            unsafe { (ffi.eval_rhs)(0.0, y.as_ptr(), std::ptr::null(), f_out.as_mut_ptr(), model) };
        assert_eq!(status, SUCCESS);
        assert_eq!(f_out.map(f64::to_bits), [2.0_f64, 6.0].map(f64::to_bits));
        unsafe { (ffi.release)(handle.as_ptr()) };
    }

    #[test]
    fn releasing_a_null_handle_does_nothing() {
        unsafe { (FFI_TABLE.release)(std::ptr::null_mut()) };
    }

    #[test]
    fn a_preconditioner_handle_solves_in_the_buffers_it_lends() {
        let stage = StageSpec {
            blocks: vec![BlockSpec {
                states: std::iter::once(0..2).collect(),
                solver: Arc::new(Lu),
            }],
            multiplicative: false,
            schur_complement: SchurComplement::Exact,
        };
        let analysis = BlockAnalysis::new(vec![stage], vec![0, 1, 2], vec![0, 1]).unwrap();
        let mut handle = PreconditionerHandle::new(analysis.preconditioner().unwrap());
        let ffi = handle.ffi;
        let matrix = (ffi.preconditioner_matrix)(Some(&mut handle), 2);
        assert_eq!(matrix, handle.preconditioner.matrix().as_mut_ptr());
        let vector = (ffi.preconditioner_vector)(Some(&mut handle), 2);
        assert_eq!(vector, handle.preconditioner.vector().as_mut_ptr());

        // A caller expecting another length must not write past the buffer
        assert!((ffi.preconditioner_matrix)(Some(&mut handle), 3).is_null());
        assert!((ffi.preconditioner_vector)(Some(&mut handle), -1).is_null());
        assert!((ffi.preconditioner_vector)(None, 2).is_null());
        assert_eq!((ffi.preconditioner_setup)(None), ERROR_NULL_POINTER);
        assert_eq!((ffi.preconditioner_solve)(None), ERROR_NULL_POINTER);
        // Not yet set up
        assert_eq!((ffi.preconditioner_solve)(Some(&mut handle)), ERROR_PANIC);

        handle.preconditioner.matrix().copy_from_slice(&[2.0, 4.0]);
        handle.preconditioner.vector().copy_from_slice(&[2.0, 2.0]);
        assert_eq!((ffi.preconditioner_setup)(Some(&mut handle)), SUCCESS);
        assert_eq!((ffi.preconditioner_solve)(Some(&mut handle)), SUCCESS);
        let solution = handle.preconditioner.vector();
        assert!((solution[0] - 1.0).abs() < 1e-15 && (solution[1] - 0.5).abs() < 1e-15);
        handle.preconditioner.matrix()[0] = 0.0;
        assert_eq!((ffi.preconditioner_setup)(Some(&mut handle)), 1);
    }

    #[test]
    fn test_rust_jac_action_uses_inputs() {
        // df/dy @ v = k * v with k = 7; dropped inputs would read k = 0.
        let mut model = create_sens_test_model();
        let y = [3.0, 4.0];
        let inputs = [7.0];
        let v = [1.0, 0.0];
        let mut jv = [0.0, 0.0];

        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let result = unsafe {
            pybamm_rust_jac_action(
                0.0,
                y.as_ptr(),
                inputs.as_ptr(),
                v.as_ptr(),
                jv.as_mut_ptr(),
                user_data,
            )
        };

        assert_eq!(result, SUCCESS);
        assert!(
            (jv[0] - 7.0).abs() < 1e-12,
            "expected jv[0]=7, got {}",
            jv[0]
        );
        assert!(jv[1].abs() < 1e-12, "expected jv[1]=0, got {}", jv[1]);
    }

    #[test]
    fn test_rust_eval_rhs_success() {
        let mut model = create_test_model();

        let y = [1.0, 2.0];
        let mut f_out = [0.0, 0.0];

        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let result = unsafe {
            pybamm_rust_eval_rhs(
                0.0,
                y.as_ptr(),
                std::ptr::null::<f64>(),
                f_out.as_mut_ptr(),
                user_data,
            )
        };

        assert_eq!(result, SUCCESS);
        assert!(
            (f_out[0] - 2.0).abs() < 1e-14,
            "Expected f_out[0] = 2.0, got {}",
            f_out[0]
        );
        assert!(
            (f_out[1] - 4.0).abs() < 1e-14,
            "Expected f_out[1] = 4.0, got {}",
            f_out[1]
        );
    }

    #[test]
    fn test_rust_alg_res_no_algebraic_block() {
        let mut model = create_test_model();
        let y = [1.0, 2.0];
        let mut out = [0.0, 0.0];
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let result = unsafe {
            pybamm_rust_alg_res(
                0.0,
                y.as_ptr(),
                std::ptr::null::<f64>(),
                out.as_mut_ptr(),
                user_data,
            )
        };
        assert_eq!(result, ERROR_NO_ALG);
    }

    #[test]
    fn test_rust_alg_res_success() {
        let mut model = evaluator(split_algebraic_model());
        let y = [10.0, 2.0, 3.0];
        let mut out = [0.0, 0.0];
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let result = unsafe {
            pybamm_rust_alg_res(
                0.0,
                y.as_ptr(),
                std::ptr::null::<f64>(),
                out.as_mut_ptr(),
                user_data,
            )
        };

        assert_eq!(result, SUCCESS);
        assert!((out[0] - 16.0).abs() < 1e-12, "expected 16, got {}", out[0]);
        assert!((out[1] - 11.0).abs() < 1e-12, "expected 11, got {}", out[1]);
    }

    #[test]
    fn test_rust_alg_jac_assemble_success() {
        let mut model = evaluator(split_algebraic_model());
        let y = [10.0, 2.0, 3.0];
        let nnz = (model.compiled.algebraic()).map_or(0, |block| block.jacobian().nnz());
        let mut jac = vec![0.0; nnz];
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let result = unsafe {
            pybamm_rust_alg_jac_assemble(
                0.0,
                y.as_ptr(),
                std::ptr::null::<f64>(),
                jac.as_mut_ptr(),
                user_data,
            )
        };

        assert_eq!(result, SUCCESS);
        // CSC order, matching the (rows, cols) the model publishes beside it.
        assert_eq!(jac, vec![3.0, 1.0, 2.0, 6.0]);
    }

    #[test]
    fn test_rust_jac_assemble_success() {
        let mut model = create_test_model();

        // J = df/dy - cj*M = 2*I - 0.5*I
        let y = [1.0, 2.0];
        let mut jac_data = vec![0.0; model.compiled.nnz()];

        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let result = unsafe {
            pybamm_rust_jac_assemble(
                0.0,
                y.as_ptr(),
                std::ptr::null::<f64>(),
                0.5,
                jac_data.as_mut_ptr(),
                user_data,
            )
        };

        assert_eq!(result, SUCCESS);
        for &val in &jac_data {
            assert!((val - 1.5).abs() < 1e-14, "Expected 1.5, got {val}");
        }
    }

    #[test]
    fn jac_action_batch_matches_one_jac_action_per_direction_bitwise() {
        let n = 64;
        let (arena, rhs) = banded_nonlinear(n, 3);
        let mut model = evaluator(compile(&arena, rhs, identity_mass_matrix(n), n, 0));
        let stats = model.compiled.jacobian_stats();
        assert!(stats.jac_lane_width > 1, "the fixture must batch");
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let y: Vec<f64> = (0..n)
            .map(|i| f64::from(u8::try_from(i).unwrap()) / 27.0)
            .collect();
        // 11 directions: a full 8-lane block, then a 4-lane block with a spare lane.
        let vs: Vec<f64> = (0..11 * n)
            .map(|k| f64::from(u8::try_from((k * 7 + k / n * 3) % 11).unwrap()) - 5.0)
            .collect();
        let mut batched = vec![f64::NAN; vs.len()];
        let mut batch = |n_dirs| unsafe {
            pybamm_rust_jac_action_batch(
                0.5,
                y.as_ptr(),
                std::ptr::null(),
                n_dirs,
                vs.as_ptr(),
                batched.as_mut_ptr(),
                user_data,
            )
        };
        assert_eq!(batch(0), ERROR_INVALID_PARAM);
        assert_eq!(batch(-1), ERROR_INVALID_PARAM);
        assert_eq!(batch(11), SUCCESS);

        let mut single = vec![f64::NAN; n];
        for (v, got) in vs.chunks_exact(n).zip(batched.chunks_exact(n)) {
            let status = unsafe {
                pybamm_rust_jac_action(
                    0.5,
                    y.as_ptr(),
                    std::ptr::null(),
                    v.as_ptr(),
                    single.as_mut_ptr(),
                    user_data,
                )
            };
            assert_eq!(status, SUCCESS);
            assert!(
                got.iter()
                    .map(|x| x.to_bits())
                    .eq(single.iter().map(|x| x.to_bits()))
            );
        }
    }

    #[test]
    fn test_rust_mass_action_success() {
        let model = create_test_model();

        let v = [3.0, 4.0];
        let mut mv = [0.0, 0.0];

        let user_data: *const c_void = std::ptr::from_ref(model.as_ref()).cast();
        let result =
            unsafe { pybamm_rust_mass_action(v.as_ptr(), mv.as_mut_ptr(), user_data.cast_mut()) };

        assert_eq!(result, SUCCESS);
        assert!(
            (mv[0] - v[0]).abs() < 1e-14,
            "Expected mv[0] = {}, got {}",
            v[0],
            mv[0]
        );
        assert!(
            (mv[1] - v[1]).abs() < 1e-14,
            "Expected mv[1] = {}, got {}",
            v[1],
            mv[1]
        );
    }

    /// `f(y) = k*y` with input `k`, and sensitivities for `k`.
    fn create_sens_test_model() -> Box<FfiEvaluator> {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let k = input(&mut arena, "k", 0, 0, 1);
        let rhs = arena.alloc(Node::Mul(k, y));
        let sens = [ParamIdx::new(0)];
        evaluator(compile_with_sens(
            &arena,
            rhs,
            identity_mass_matrix(2),
            2,
            1,
            &sens,
        ))
    }

    #[test]
    fn test_rust_sens_eval_all_no_sensitivities() {
        let mut model = create_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let y = [1.0, 2.0];
        let mut out = [0.0; 2];
        let result = unsafe {
            pybamm_rust_sens_eval_all(
                0.0,
                y.as_ptr(),
                std::ptr::null(),
                out.as_mut_ptr(),
                user_data,
            )
        };
        assert_eq!(result, ERROR_NO_SENS);
    }

    #[test]
    fn test_rust_sens_eval_all_basic() {
        let mut model = create_sens_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let y = [3.0, 4.0];
        let inputs = [7.0];
        let mut out = [0.0; 2];
        let result = unsafe {
            pybamm_rust_sens_eval_all(
                0.0,
                y.as_ptr(),
                inputs.as_ptr(),
                out.as_mut_ptr(),
                user_data,
            )
        };
        assert_eq!(result, SUCCESS);
        assert!((out[0] - 3.0).abs() < 1e-12);
        assert!((out[1] - 4.0).abs() < 1e-12);
    }

    fn create_output_test_model() -> Box<FfiEvaluator> {
        observed_test_model(ObservableKind::Outputs, |arena, y| {
            let y0 = element(arena, y, 0);
            let two = arena.alloc(Node::Scalar(2.0));
            arena.alloc(Node::Mul(two, y0))
        })
    }

    fn create_event_test_model() -> Box<FfiEvaluator> {
        observed_test_model(ObservableKind::Events, |arena, y| {
            let y0 = element(arena, y, 0);
            let threshold = arena.alloc(Node::Scalar(0.5));
            arena.alloc(Node::Sub(y0, threshold))
        })
    }

    fn create_upsampling_test_model() -> Box<FfiEvaluator> {
        observed_test_model(ObservableKind::Upsampling, |arena, y| {
            let y1 = element(arena, y, 1);
            let three = arena.alloc(Node::Scalar(3.0));
            arena.alloc(Node::Mul(three, y1))
        })
    }

    /// `f(y) = y` on two states, with the root `build` returns as its only observable of `kind`.
    fn observed_test_model(
        kind: ObservableKind,
        build: impl FnOnce(&mut Arena, NodeId) -> NodeId,
    ) -> Box<FfiEvaluator> {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let root = build(&mut arena, y);
        let mass = identity_mass_matrix(2);
        evaluator(compile_with(
            &arena,
            y,
            mass,
            2,
            0,
            observing(kind, &[root]),
        ))
    }

    #[test]
    fn count_queries_report_the_compiled_sizes() {
        type CountQuery = unsafe extern "C" fn(*const c_void) -> c_int;
        let (plain, sens) = (create_test_model(), create_sens_test_model());
        let (outputs, events) = (create_output_test_model(), create_event_test_model());
        let upsampling = create_upsampling_test_model();
        let algebraic = evaluator(split_algebraic_model());
        let queries: [(&str, CountQuery, &FfiEvaluator, c_int); 12] = [
            ("n_states", pybamm_rust_n_states, &plain, 2),
            ("jac_nnz", pybamm_rust_jac_nnz, &plain, 2),
            ("n_inputs", pybamm_rust_n_inputs, &sens, 1),
            ("n_sens_params", pybamm_rust_n_sens_params, &sens, 1),
            ("n_outputs", pybamm_rust_n_outputs, &outputs, 1),
            ("total_event_len", pybamm_rust_total_event_len, &events, 1),
            ("upsampling_len", pybamm_rust_upsampling_len, &upsampling, 1),
            ("n_algebraic", pybamm_rust_n_algebraic, &algebraic, 2),
            ("alg_jac_nnz", pybamm_rust_alg_jac_nnz, &algebraic, 4),
            // Without a block there is nothing to size, rather than an error.
            ("n_algebraic", pybamm_rust_n_algebraic, &plain, 0),
            ("alg_jac_nnz", pybamm_rust_alg_jac_nnz, &plain, 0),
            ("upsampling_len", pybamm_rust_upsampling_len, &plain, 0),
        ];
        for (name, query, model, expected) in queries {
            let user_data: *const c_void = std::ptr::from_ref(model).cast();
            assert_eq!(unsafe { query(user_data) }, expected, "{name}");
        }
    }

    #[test]
    fn test_rust_output_len() {
        let model = create_output_test_model();
        let user_data: *const c_void = std::ptr::from_ref(model.as_ref()).cast();
        assert_eq!(unsafe { pybamm_rust_output_len(user_data, 0) }, 1);
        assert_eq!(
            unsafe { pybamm_rust_output_len(user_data, 5) },
            ERROR_INVALID_OUTPUT
        );
    }

    #[test]
    fn negative_indices_are_rejected_not_wrapped() {
        let model = create_output_test_model();
        let user_data: *const c_void = std::ptr::from_ref(model.as_ref()).cast();
        assert_eq!(
            unsafe { pybamm_rust_output_len(user_data, -1) },
            ERROR_INVALID_OUTPUT
        );
    }

    #[test]
    fn output_eval_batch_lays_out_each_point_contiguously() {
        let mut model = create_output_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let ts = [0.0, 1.0];
        let ys = [3.0, 4.0, 5.0, 6.0];
        let mut out = [0.0; 2];
        let mut batch = |n_points| unsafe {
            pybamm_rust_output_eval_batch(
                ts.as_ptr(),
                ys.as_ptr(),
                n_points,
                std::ptr::null(),
                out.as_mut_ptr(),
                user_data,
            )
        };
        assert_eq!(batch(0), ERROR_INVALID_PARAM);
        assert_eq!(batch(-1), ERROR_INVALID_PARAM);
        assert_eq!(batch(2), SUCCESS);
        assert_eq!(out.map(f64::to_bits), [6.0, 10.0].map(f64::to_bits));
    }

    #[test]
    fn counts_and_lengths_that_do_not_fit_panic_instead_of_wrapping() {
        let max = usize::try_from(c_int::MAX).expect("c_int::MAX fits in usize");
        assert_eq!(c_count(max), c_int::MAX);
        assert_eq!(blocks_len(3, 4), 12);

        let model = create_test_model();
        let shared: *const c_void = std::ptr::from_ref(model.as_ref()).cast();
        assert_eq!(
            unsafe { with_model(shared, [], |_| c_count(max + 1)) },
            ERROR_PANIC
        );
        assert_eq!(
            unsafe { with_model(shared, [], |_| c_count(blocks_len(usize::MAX, 2))) },
            ERROR_PANIC
        );
    }

    #[test]
    fn test_rust_events_eval_no_events() {
        let mut model = create_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let y = [1.0, 2.0];
        let mut out = [0.0];
        let result = unsafe {
            pybamm_rust_events_eval(
                0.0,
                y.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                out.as_mut_ptr(),
                user_data,
            )
        };
        assert_eq!(result, ERROR_NO_EVENTS);
    }

    #[test]
    fn test_rust_events_eval_success() {
        let mut model = create_event_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let mut out = [f64::NAN];
        for (y0, expected) in [(0.7, 0.2), (0.5, 0.0)] {
            let y = [y0, 1.0];
            let result = unsafe {
                pybamm_rust_events_eval(
                    0.0,
                    y.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    out.as_mut_ptr(),
                    user_data,
                )
            };
            assert_eq!(result, SUCCESS);
            assert!(
                (out[0] - expected).abs() < 1e-12,
                "y0 = {y0}: got {}",
                out[0]
            );
        }
    }

    #[test]
    fn test_rust_events_eval_reads_y_dot() {
        // g = y_dot[0] + 1, the shape of an event on `x.diff(pybamm.t)`
        let mut model = observed_test_model(ObservableKind::Events, |arena, _| {
            let y_dot = arena.alloc(Node::StateVectorDot { start: 0, end: 2 });
            let y_dot0 = element(arena, y_dot, 0);
            let one = arena.alloc(Node::Scalar(1.0));
            arena.alloc(Node::Add(y_dot0, one))
        });
        assert_eq!(model.compiled.events_read_y_dot(), [true]);
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let (y, y_dot) = ([1.0, 2.0], [-3.0, 4.0]);
        let mut out = [f64::NAN];
        let eval = |y_dot: *const f64, out: &mut [f64; 1]| unsafe {
            pybamm_rust_events_eval(
                0.0,
                y.as_ptr(),
                y_dot,
                std::ptr::null(),
                out.as_mut_ptr(),
                user_data,
            )
        };
        assert_eq!(eval(y_dot.as_ptr(), &mut out), SUCCESS);
        assert!((out[0] + 2.0).abs() < 1e-12, "got {}", out[0]);
        assert_eq!(
            eval(std::ptr::null(), &mut out),
            ERROR_NULL_POINTER,
            "an event reading y_dot needs it"
        );
    }

    #[test]
    fn upsampling_eval_without_an_upsampling_output_is_an_error() {
        let mut model = create_event_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let y = [1.0, 2.0];
        let mut out = [0.0];
        let result = unsafe {
            pybamm_rust_upsampling_eval(
                0.0,
                y.as_ptr(),
                std::ptr::null(),
                out.as_mut_ptr(),
                user_data,
            )
        };
        assert_eq!(result, ERROR_NO_UPSAMPLING);
    }

    #[test]
    fn upsampling_eval_writes_the_upsampling_output() {
        let mut model = create_upsampling_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let y = [7.0, 1.5];
        let mut out = [f64::NAN];
        let result = unsafe {
            pybamm_rust_upsampling_eval(
                0.0,
                y.as_ptr(),
                std::ptr::null(),
                out.as_mut_ptr(),
                user_data,
            )
        };
        assert_eq!(result, SUCCESS);
        assert_eq!(out[0].to_bits(), 4.5_f64.to_bits());
    }

    #[test]
    fn guard_maps_a_panicking_body_to_error_panic() {
        let model = create_test_model();
        let shared: *const c_void = std::ptr::from_ref(model.as_ref()).cast();
        assert_eq!(
            unsafe { with_model(shared, [], |_| panic!("boom")) },
            ERROR_PANIC
        );

        let mut model = create_test_model();
        let owned: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        assert_eq!(
            unsafe { with_model_and_inputs(owned, [], std::ptr::null(), |_, _, _| panic!("boom")) },
            ERROR_PANIC
        );
    }

    #[test]
    fn guard_rejects_nulls_without_running_the_body() {
        let model = create_test_model();
        let shared: *const c_void = std::ptr::from_ref(model.as_ref()).cast();
        let unreachable = |_: &CompiledModel| unreachable!("guard let a null through");

        assert_eq!(
            unsafe { with_model(std::ptr::null(), [], unreachable) },
            ERROR_NULL_POINTER
        );
        assert_eq!(
            unsafe { with_model(shared, [std::ptr::null()], unreachable) },
            ERROR_NULL_POINTER
        );
        assert_eq!(
            unsafe { with_model(shared, [shared, std::ptr::null(), shared], unreachable) },
            ERROR_NULL_POINTER
        );
    }

    #[test]
    fn null_inputs_are_rejected_for_a_model_that_takes_parameters() {
        let mut model = create_sens_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let y = [3.0, 4.0];
        let mut f_out = [0.0; 2];

        let mut call = |inputs| unsafe {
            pybamm_rust_eval_rhs(0.0, y.as_ptr(), inputs, f_out.as_mut_ptr(), user_data)
        };
        assert_eq!(call(std::ptr::null()), ERROR_NULL_POINTER);

        let inputs = [3.0];
        assert_eq!(call(inputs.as_ptr()), SUCCESS);
        assert!((f_out[0] - 9.0).abs() < 1e-12, "got {}", f_out[0]);
    }

    #[test]
    fn a_supplied_inputs_buffer_is_ignored_when_the_model_takes_none() {
        let mut model = create_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let y = [1.0, 2.0];
        let stray = [99.0];
        let mut f_out = [0.0; 2];

        let result = unsafe {
            pybamm_rust_eval_rhs(
                0.0,
                y.as_ptr(),
                stray.as_ptr(),
                f_out.as_mut_ptr(),
                user_data,
            )
        };
        assert_eq!(result, SUCCESS);
        assert!((f_out[0] - 2.0).abs() < 1e-14, "got {}", f_out[0]);
    }

    /// Every entry point's status for a null `user_data`, given these buffer pointers.
    fn statuses_for_null_user_data(
        input: *const f64,
        output: *mut f64,
    ) -> [(&'static str, c_int); 26] {
        let nil_data = std::ptr::null_mut::<c_void>();
        [
            ("pybamm_rust_eval_rhs", unsafe {
                pybamm_rust_eval_rhs(0.0, input, input, output, nil_data)
            }),
            ("pybamm_rust_n_states", unsafe {
                pybamm_rust_n_states(std::ptr::null())
            }),
            ("pybamm_rust_n_inputs", unsafe {
                pybamm_rust_n_inputs(std::ptr::null())
            }),
            ("pybamm_rust_jac_assemble", unsafe {
                pybamm_rust_jac_assemble(0.0, input, input, 1.0, output, nil_data)
            }),
            ("pybamm_rust_jac_nnz", unsafe {
                pybamm_rust_jac_nnz(std::ptr::null())
            }),
            ("pybamm_rust_jac_action", unsafe {
                pybamm_rust_jac_action(0.0, input, input, input, output, nil_data)
            }),
            // Also pins the order: nulls outrank the `n_dirs > 0` rule.
            ("pybamm_rust_jac_action_batch", unsafe {
                pybamm_rust_jac_action_batch(0.0, input, input, 0, input, output, nil_data)
            }),
            ("pybamm_rust_mass_action", unsafe {
                pybamm_rust_mass_action(input, output, nil_data)
            }),
            ("pybamm_rust_n_sens_params", unsafe {
                pybamm_rust_n_sens_params(std::ptr::null())
            }),
            ("pybamm_rust_sens_eval_all", unsafe {
                pybamm_rust_sens_eval_all(0.0, input, input, output, nil_data)
            }),
            ("pybamm_rust_output_sens_project", unsafe {
                pybamm_rust_output_sens_project(0.0, input, input, input, output, nil_data)
            }),
            ("pybamm_rust_n_outputs", unsafe {
                pybamm_rust_n_outputs(std::ptr::null())
            }),
            ("pybamm_rust_output_len", unsafe {
                pybamm_rust_output_len(std::ptr::null(), 0)
            }),
            // Also pins the order: nulls outrank the `n_points > 0` rule.
            ("pybamm_rust_output_eval_batch", unsafe {
                pybamm_rust_output_eval_batch(input, input, 0, input, output, nil_data)
            }),
            ("pybamm_rust_n_algebraic", unsafe {
                pybamm_rust_n_algebraic(std::ptr::null())
            }),
            ("pybamm_rust_alg_jac_nnz", unsafe {
                pybamm_rust_alg_jac_nnz(std::ptr::null())
            }),
            ("pybamm_rust_alg_res", unsafe {
                pybamm_rust_alg_res(0.0, input, input, output, nil_data)
            }),
            ("pybamm_rust_alg_jac_assemble", unsafe {
                pybamm_rust_alg_jac_assemble(0.0, input, input, output, nil_data)
            }),
            ("pybamm_rust_total_event_len", unsafe {
                pybamm_rust_total_event_len(std::ptr::null())
            }),
            ("pybamm_rust_events_eval", unsafe {
                pybamm_rust_events_eval(0.0, input, input, input, output, nil_data)
            }),
            ("pybamm_rust_upsampling_len", unsafe {
                pybamm_rust_upsampling_len(std::ptr::null())
            }),
            ("pybamm_rust_upsampling_eval", unsafe {
                pybamm_rust_upsampling_eval(0.0, input, input, output, nil_data)
            }),
            ("pybamm_rust_jac_pattern", unsafe {
                pybamm_rust_jac_pattern(std::ptr::null(), output.cast(), output.cast())
            }),
            ("pybamm_rust_state_ids", unsafe {
                pybamm_rust_state_ids(std::ptr::null(), output)
            }),
            ("pybamm_rust_alg_jac_pattern", unsafe {
                pybamm_rust_alg_jac_pattern(std::ptr::null(), output.cast(), output.cast())
            }),
            ("pybamm_rust_events_read_y_dot", unsafe {
                pybamm_rust_events_read_y_dot(std::ptr::null(), output.cast())
            }),
        ]
    }

    #[test]
    fn every_entry_point_rejects_a_null_user_data() {
        let (source, mut sink) = ([0.0f64; 4], [0.0f64; 4]);
        let all_null = statuses_for_null_user_data(std::ptr::null(), std::ptr::null_mut());
        // Valid buffers isolate `user_data` as the null that must trip the guard.
        let only_user_data = statuses_for_null_user_data(source.as_ptr(), sink.as_mut_ptr());
        for (name, status) in all_null.into_iter().chain(only_user_data) {
            assert_eq!(
                status, ERROR_NULL_POINTER,
                "{name} accepted a null user_data"
            );
        }
    }

    /// The model has no optional blocks, so this also pins nulls outranking those error codes.
    #[test]
    fn every_required_buffer_of_the_solver_callbacks_is_null_checked() {
        let mut model = create_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let mut scratch = [0.0f64; 4];
        let ok = scratch.as_mut_ptr();
        let ok_const: *const f64 = ok;
        let nil = std::ptr::null::<f64>();
        let nil_mut = std::ptr::null_mut::<f64>();

        let eval_rhs = |y, f_out| unsafe { pybamm_rust_eval_rhs(0.0, y, nil, f_out, user_data) };
        assert_eq!(eval_rhs(nil, ok), ERROR_NULL_POINTER, "y");
        assert_eq!(eval_rhs(ok_const, nil_mut), ERROR_NULL_POINTER, "f_out");

        let jac_assemble =
            |y, jac| unsafe { pybamm_rust_jac_assemble(0.0, y, nil, 1.0, jac, user_data) };
        assert_eq!(jac_assemble(nil, ok), ERROR_NULL_POINTER, "y");
        assert_eq!(
            jac_assemble(ok_const, nil_mut),
            ERROR_NULL_POINTER,
            "jac_data"
        );

        let jac_action =
            |y, v, jv| unsafe { pybamm_rust_jac_action(0.0, y, nil, v, jv, user_data) };
        assert_eq!(jac_action(nil, ok_const, ok), ERROR_NULL_POINTER, "y");
        assert_eq!(jac_action(ok_const, nil, ok), ERROR_NULL_POINTER, "v");
        assert_eq!(
            jac_action(ok_const, ok_const, nil_mut),
            ERROR_NULL_POINTER,
            "jv"
        );

        let jac_action_batch = |y, vs, jvs| unsafe {
            pybamm_rust_jac_action_batch(0.0, y, nil, 1, vs, jvs, user_data)
        };
        assert_eq!(jac_action_batch(nil, ok_const, ok), ERROR_NULL_POINTER, "y");
        assert_eq!(
            jac_action_batch(ok_const, nil, ok),
            ERROR_NULL_POINTER,
            "vs"
        );
        assert_eq!(
            jac_action_batch(ok_const, ok_const, nil_mut),
            ERROR_NULL_POINTER,
            "jvs"
        );

        let mass_action = |v, mv| unsafe { pybamm_rust_mass_action(v, mv, user_data) };
        assert_eq!(mass_action(nil, ok), ERROR_NULL_POINTER, "v");
        assert_eq!(mass_action(ok_const, nil_mut), ERROR_NULL_POINTER, "mv");
    }

    #[test]
    fn every_required_buffer_of_the_sensitivity_and_output_calls_is_null_checked() {
        let mut model = create_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let mut scratch = [0.0f64; 4];
        let ok = scratch.as_mut_ptr();
        let ok_const: *const f64 = ok;
        let nil = std::ptr::null::<f64>();
        let nil_mut = std::ptr::null_mut::<f64>();

        let sens_all = |y, out| unsafe { pybamm_rust_sens_eval_all(0.0, y, nil, out, user_data) };
        assert_eq!(sens_all(nil, ok), ERROR_NULL_POINTER, "y");
        assert_eq!(sens_all(ok_const, nil_mut), ERROR_NULL_POINTER, "df_dp_out");

        let project = |y, y_sens, out| unsafe {
            pybamm_rust_output_sens_project(0.0, y, nil, y_sens, out, user_data)
        };
        assert_eq!(project(nil, ok_const, ok), ERROR_NULL_POINTER, "y");
        assert_eq!(project(ok_const, nil, ok), ERROR_NULL_POINTER, "y_sens");
        assert_eq!(
            project(ok_const, ok_const, nil_mut),
            ERROR_NULL_POINTER,
            "out"
        );

        let batch =
            |ts, ys, out| unsafe { pybamm_rust_output_eval_batch(ts, ys, 1, nil, out, user_data) };
        assert_eq!(batch(nil, ok_const, ok), ERROR_NULL_POINTER, "ts");
        assert_eq!(batch(ok_const, nil, ok), ERROR_NULL_POINTER, "ys");
        assert_eq!(
            batch(ok_const, ok_const, nil_mut),
            ERROR_NULL_POINTER,
            "out"
        );
    }

    #[test]
    fn every_required_buffer_of_the_algebraic_and_event_calls_is_null_checked() {
        let mut model = create_test_model();
        let user_data: *mut c_void = std::ptr::from_mut(model.as_mut()).cast();
        let mut scratch = [0.0f64; 4];
        let ok = scratch.as_mut_ptr();
        let ok_const: *const f64 = ok;
        let nil = std::ptr::null::<f64>();
        let nil_mut = std::ptr::null_mut::<f64>();

        let alg_res = |y, out| unsafe { pybamm_rust_alg_res(0.0, y, nil, out, user_data) };
        assert_eq!(alg_res(nil, ok), ERROR_NULL_POINTER, "y");
        assert_eq!(alg_res(ok_const, nil_mut), ERROR_NULL_POINTER, "output");

        let alg_jac = |y, out| unsafe { pybamm_rust_alg_jac_assemble(0.0, y, nil, out, user_data) };
        assert_eq!(alg_jac(nil, ok), ERROR_NULL_POINTER, "y");
        assert_eq!(alg_jac(ok_const, nil_mut), ERROR_NULL_POINTER, "output");

        let events = |y, out| unsafe { pybamm_rust_events_eval(0.0, y, nil, nil, out, user_data) };
        assert_eq!(events(nil, ok), ERROR_NULL_POINTER, "y");
        assert_eq!(events(ok_const, nil_mut), ERROR_NULL_POINTER, "output");
    }

    #[test]
    fn jac_pattern_writes_the_jacobian_in_csc_order() {
        // f = [y1, y1] with M = I: entries (0,0), (0,1), (1,1), which CSR would order otherwise.
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let y1 = element(&mut arena, y, 1);
        let rhs = arena.alloc(Node::Concat(vec![y1, y1]));
        let model = evaluator(compile(&arena, rhs, identity_mass_matrix(2), 2, 0));
        let user_data: *const c_void = std::ptr::from_ref(model.as_ref()).cast();

        let (mut colptrs, mut rowvals) = ([-1_i64; 3], [-1_i64; 3]);
        let status = unsafe {
            pybamm_rust_jac_pattern(user_data, colptrs.as_mut_ptr(), rowvals.as_mut_ptr())
        };
        assert_eq!(status, SUCCESS);
        assert_eq!((colptrs, rowvals), ([0, 1, 3], [0, 0, 1]));
    }

    #[test]
    fn state_ids_mark_the_states_the_mass_matrix_leaves_out_as_algebraic() {
        let model = evaluator(split_algebraic_model());
        let user_data: *const c_void = std::ptr::from_ref(model.as_ref()).cast();
        let mut ids = [f64::NAN; 3];
        assert_eq!(
            unsafe { pybamm_rust_state_ids(user_data, ids.as_mut_ptr()) },
            SUCCESS
        );
        // M has one entry, on state 0.
        assert_eq!(ids.map(f64::to_bits), [1.0_f64, 0.0, 0.0].map(f64::to_bits));
    }

    #[test]
    fn alg_jac_pattern_matches_the_order_alg_jac_assemble_fills() {
        let model = evaluator(split_algebraic_model());
        let user_data: *const c_void = std::ptr::from_ref(model.as_ref()).cast();
        let (mut rows, mut cols) = ([-1_i64; 4], [-1_i64; 4]);
        let status =
            unsafe { pybamm_rust_alg_jac_pattern(user_data, rows.as_mut_ptr(), cols.as_mut_ptr()) };
        assert_eq!(status, SUCCESS);
        // `test_rust_alg_jac_assemble_success` fills [y2, 1, y1, 2*y2] in this order; columns
        // index the state, not the block.
        assert_eq!((rows, cols), ([0, 1, 0, 1], [1, 1, 2, 2]));

        let plain = create_test_model();
        let user_data: *const c_void = std::ptr::from_ref(plain.as_ref()).cast();
        let status =
            unsafe { pybamm_rust_alg_jac_pattern(user_data, rows.as_mut_ptr(), cols.as_mut_ptr()) };
        assert_eq!(status, ERROR_NO_ALG);
    }

    #[test]
    fn events_read_y_dot_flags_every_component_of_each_event() {
        // A scalar event on y, then a two-component event on y_dot.
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let y0 = element(&mut arena, y, 0);
        let y_dot = arena.alloc(Node::StateVectorDot { start: 0, end: 2 });
        let model = evaluator(compile_with(
            &arena,
            y,
            identity_mass_matrix(2),
            2,
            0,
            observing(ObservableKind::Events, &[y0, y_dot]),
        ));
        let user_data: *const c_void = std::ptr::from_ref(model.as_ref()).cast();
        let mut flags: [c_int; 3] = [-1; 3];
        assert_eq!(
            unsafe { pybamm_rust_events_read_y_dot(user_data, flags.as_mut_ptr()) },
            SUCCESS
        );
        assert_eq!(flags, [0, 1, 1]);

        let plain = create_test_model();
        let user_data: *const c_void = std::ptr::from_ref(plain.as_ref()).cast();
        assert_eq!(
            unsafe { pybamm_rust_events_read_y_dot(user_data, flags.as_mut_ptr()) },
            ERROR_NO_EVENTS
        );
    }

    /// The model has no events, so this also pins nulls outranking `ERROR_NO_EVENTS`.
    #[test]
    fn every_buffer_of_the_layout_queries_is_null_checked() {
        let model = evaluator(split_algebraic_model());
        let user_data: *const c_void = std::ptr::from_ref(model.as_ref()).cast();
        let (mut indices, mut values) = ([0_i64; 4], [0.0_f64; 4]);
        let ok = indices.as_mut_ptr();
        let nil = std::ptr::null_mut::<i64>();

        let jac_pattern =
            |colptrs, rowvals| unsafe { pybamm_rust_jac_pattern(user_data, colptrs, rowvals) };
        assert_eq!(jac_pattern(nil, ok), ERROR_NULL_POINTER, "colptrs");
        assert_eq!(jac_pattern(ok, nil), ERROR_NULL_POINTER, "rowvals");

        let alg_jac_pattern =
            |rows, cols| unsafe { pybamm_rust_alg_jac_pattern(user_data, rows, cols) };
        assert_eq!(alg_jac_pattern(nil, ok), ERROR_NULL_POINTER, "rows");
        assert_eq!(alg_jac_pattern(ok, nil), ERROR_NULL_POINTER, "cols");

        let state_ids = |ids| unsafe { pybamm_rust_state_ids(user_data, ids) };
        assert_eq!(state_ids(std::ptr::null_mut()), ERROR_NULL_POINTER, "ids");
        assert_eq!(state_ids(values.as_mut_ptr()), SUCCESS);

        let flags = unsafe { pybamm_rust_events_read_y_dot(user_data, std::ptr::null_mut()) };
        assert_eq!(flags, ERROR_NULL_POINTER, "flags");
    }
}
