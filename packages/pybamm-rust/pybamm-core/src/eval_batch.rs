//! Lane-batched (K-wide) primal evaluator: slot `i` maps to lanes `[i*k, (i+1)*k)`,
//! with results bitwise identical to `k` independent `eval` calls.

// The op helpers must inline as one chain into the interpreter loop.
#![allow(clippy::inline_always)]

use crate::accumulate::dispatch;
use crate::branch_regions::active_branch;
use crate::eval::{
    CompiledExpr, arg_reduce, check_scratch, interp_cubic_1d, interp_cubic_1d_deriv,
    interp_linear_1d, interp_linear_1d_by, interp_linear_1d_deriv, interp_linear_1d_slope_by,
    interp_nd_lanes, max_reduce, min_reduce, split_read_write, split_two_read_write, unary_apply,
    with_binary_op, with_unary_op, zip_apply,
};
use crate::ir::ids::{BlockSpan, BufSlot};
use crate::ir::{BinaryOp, BroadcastKind, ConstPool, Instruction, Slot};
use crate::node::InputInterpolantData;
use crate::products::{CsrLanesProduct, DenseLanesProduct};

/// Error returned when a tape cannot be evaluated by the primal batch path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BatchEvalError {
    #[error("eval_batch is primal-only but the tape reads tangent seeds")]
    NonPrimalInstruction,
    #[error("eval_batch does not supply y_dot but the tape references state derivatives")]
    StateDotUnsupported,
}

/// What refuses a walk of several points over `instructions` anywhere on the tape, branch
/// blocks included: the first `y_dot` read or tangent load.
pub fn batch_refusal(instructions: &[Instruction]) -> Option<BatchEvalError> {
    instructions.iter().find_map(refusal)
}

/// What refuses `instruction` in [`eval_batch_instructions`], which must refuse the same set.
///
/// Exhaustive, so a new instruction is classified here as it is there.
const fn refusal(instruction: &Instruction) -> Option<BatchEvalError> {
    match instruction {
        Instruction::LoadStateVectorDot { .. } => Some(BatchEvalError::StateDotUnsupported),
        Instruction::LoadTangentState { .. }
        | Instruction::LoadTangentParameter { .. }
        | Instruction::InputInterp1DLinearTangent { .. } => {
            Some(BatchEvalError::NonPrimalInstruction)
        },
        Instruction::LoadScalar { .. }
        | Instruction::LoadTime { .. }
        | Instruction::LoadArray { .. }
        | Instruction::FillZero { .. }
        | Instruction::LoadStateVector { .. }
        | Instruction::LoadInputParameter { .. }
        | Instruction::Binary { .. }
        | Instruction::Unary { .. }
        | Instruction::MaxReduce { .. }
        | Instruction::MinReduce { .. }
        | Instruction::ReduceArgSelect { .. }
        | Instruction::Index { .. }
        | Instruction::Concat { .. }
        | Instruction::MatMul { .. }
        | Instruction::DenseMatMul { .. }
        | Instruction::Interp1DLinear { .. }
        | Instruction::Interp1DLinearDeriv { .. }
        | Instruction::InputInterp1DLinear { .. }
        | Instruction::InputInterp1DLinearDeriv { .. }
        | Instruction::ExprInterp1DLinear { .. }
        | Instruction::ExprInterp1DLinearDeriv { .. }
        | Instruction::Interp1DCubic { .. }
        | Instruction::Interp1DCubicDeriv { .. }
        | Instruction::InterpNd { .. }
        | Instruction::InterpNdPartial { .. }
        | Instruction::Conditional { .. }
        | Instruction::Dispatch { .. } => None,
    }
}

/// Apply a binary broadcast op over `k` lanes with a monomorphic closure.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn batch_broadcast_apply<F: Fn(f64, f64) -> f64>(
    buf: &mut [f64],
    k: usize,
    f: F,
    a: usize,
    b: usize,
    dst: usize,
    len: usize,
    kind: BroadcastKind,
) {
    match kind {
        // A scalar-scalar op has `len == 1`.
        BroadcastKind::ScalarScalar | BroadcastKind::VectorVector => {
            zip_apply(buf, f, a * k, b * k, dst * k, len * k);
        },
        BroadcastKind::ScalarVector => {
            let (scalar, b_s, d_s) =
                split_two_read_write(buf, (a * k, k), (b * k, len * k), (dst * k, len * k));
            for (d_chunk, b_chunk) in d_s.chunks_exact_mut(k).zip(b_s.chunks_exact(k)) {
                for ((o, &s), &y) in d_chunk.iter_mut().zip(scalar).zip(b_chunk) {
                    *o = f(s, y);
                }
            }
        },
        BroadcastKind::VectorScalar => {
            let (a_s, scalar, d_s) =
                split_two_read_write(buf, (a * k, len * k), (b * k, k), (dst * k, len * k));
            for (d_chunk, a_chunk) in d_s.chunks_exact_mut(k).zip(a_s.chunks_exact(k)) {
                for ((o, &x), &s) in d_chunk.iter_mut().zip(a_chunk).zip(scalar) {
                    *o = f(x, s);
                }
            }
        },
    }
}

/// Fill the front of `dst` with `values` repeated across `lanes` lanes, lane-minor.
#[inline]
pub fn broadcast_lanes(dst: &mut [f64], lanes: usize, values: &[f64]) {
    for (chunk, &value) in dst[..values.len() * lanes]
        .chunks_exact_mut(lanes)
        .zip(values)
    {
        chunk.fill(value);
    }
}

/// Lane `l` of a lane-minor window `k` wide: its elements `l`, `l + k`, `l + 2k`, ...
#[inline(always)]
fn lane(window: &[f64], k: usize, l: usize) -> impl Iterator<Item = f64> {
    window.iter().skip(l).step_by(k).copied()
}

/// Where a batched walk reads each lane's states.
#[derive(Clone, Copy, Debug)]
enum LaneStates<'a> {
    /// The `(n_states, k)` column-major matrix: lane `l`'s states are contiguous.
    Columns(&'a [f64]),
    /// Lane-minor: state `e` of lane `l` at `e * k + l`, the buffer's own layout.
    LaneMinor(&'a [f64]),
}

/// Where a batched walk reads each lane's input parameters.
#[derive(Clone, Copy, Debug)]
enum LaneInputs<'a> {
    /// One packed input vector for every lane.
    Shared(&'a [f64]),
    /// Lane-minor: input `i` of lane `l` at `i * k + l`.
    LaneMinor(&'a [f64]),
}

/// The evaluation point of every lane, shared by a whole batched walk.
#[derive(Clone, Copy)]
struct BatchInputs<'a> {
    /// Lane count.
    k: usize,
    ts: &'a [f64],
    states: LaneStates<'a>,
    n_states: usize,
    inputs: LaneInputs<'a>,
    /// Lower `x^c` for a few constant `c` to multiplies and square roots: a few ulps from
    /// `pow`, and apart from it at `-0` and `-inf`.
    fast_pow: bool,
}

/// `x^c` by multiplies and square roots when every lane's exponent is the same small `c`;
/// `false` leaves the instruction to `pow`.
#[allow(clippy::too_many_arguments, clippy::float_cmp)]
fn power_by_constant(
    buf: &mut [f64],
    k: usize,
    a: usize,
    b: usize,
    dst: usize,
    len: usize,
    kind: BroadcastKind,
) -> bool {
    let exponents = &buf[b * k..(b + 1) * k];
    let c = exponents[0];
    if exponents.iter().any(|&e| e != c) {
        return false;
    }
    match c {
        2.0 => batch_broadcast_apply(buf, k, |x, _| x * x, a, b, dst, len, kind),
        3.0 => batch_broadcast_apply(buf, k, |x, _| x * x * x, a, b, dst, len, kind),
        0.5 => batch_broadcast_apply(buf, k, |x: f64, _| x.sqrt(), a, b, dst, len, kind),
        1.5 => batch_broadcast_apply(buf, k, |x: f64, _| x * x.sqrt(), a, b, dst, len, kind),
        -1.0 => batch_broadcast_apply(buf, k, |x, _| 1.0 / x, a, b, dst, len, kind),
        _ => return false,
    }
    true
}

/// Branches of one `Dispatch` that a single pass over the lanes marks, as bits on the stack.
const BRANCH_WINDOW: usize = 1024;

/// Which of the branches `first..first + BRANCH_WINDOW` (of `n`) some lane of `selectors` takes.
///
/// One pass over the lanes.
fn branches_taken(selectors: &[f64], n: usize, first: usize) -> [u64; BRANCH_WINDOW / 64] {
    let mut taken = [0_u64; BRANCH_WINDOW / 64];
    for &selector in selectors {
        if let Some(offset) = active_branch(selector, n).and_then(|b| b.checked_sub(first))
            && offset < BRANCH_WINDOW
        {
            taken[offset / 64] |= 1 << (offset % 64);
        }
    }
    taken
}

/// Run each of a `Dispatch`'s `blocks` that some lane's `selector` takes, in tape order.
///
/// `dispatched` starts at the `Dispatch`. Costs one pass over the lanes per [`BRANCH_WINDOW`]
/// branches, plus the blocks they select. Out of line, so the interpreter's loop compiles as it
/// would without this arm.
#[inline(never)]
fn run_taken_blocks(
    buf: &mut [f64],
    dispatched: &[Instruction],
    consts: &ConstPool,
    lanes: BatchInputs<'_>,
    selector: BufSlot,
    blocks: &[BlockSpan],
) -> Result<(), BatchEvalError> {
    let (n, k) = (blocks.len(), lanes.k);
    // No block writes the selector: the `Conditional` after them still reads it.
    let selectors = selector.index() * k..(selector.index() + 1) * k;
    for first in (0..n).step_by(BRANCH_WINDOW) {
        let taken = branches_taken(&buf[selectors.clone()], n, first);
        for (word, mut bits) in taken.into_iter().enumerate() {
            while bits != 0 {
                let b = first + 64 * word + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                eval_batch_instructions(buf, &dispatched[blocks[b].bounds(0)], consts, lanes)?;
            }
        }
    }
    Ok(())
}

/// Interpolate (or, with `slope`, differentiate) each lane over its own ordinates.
///
/// `slots` are the lane-scaled `[values, src, dst]` offsets. Out of line, so the interpreter's
/// loop compiles as it would without this arm.
#[inline(never)]
fn expr_interp_lanes(
    buf: &mut [f64],
    k: usize,
    knots: &[f64],
    [values, src, dst]: [usize; 3],
    len: usize,
    slope: bool,
) {
    let (ordinates, xs, out) = split_two_read_write(
        buf,
        (values, knots.len() * k),
        (src, len * k),
        (dst, len * k),
    );
    for (element, (o, &x)) in out.iter_mut().zip(xs).enumerate() {
        let lane = element % k;
        let ordinate = |knot: usize| ordinates[knot * k + lane];
        *o = if slope {
            interp_linear_1d_slope_by(knots, x, ordinate)
        } else {
            interp_linear_1d_by(knots, x, ordinate)
        };
    }
}

/// Interpolate (or, with `slope`, differentiate) over an input interpolant's ordinates.
///
/// Shared inputs give every lane the same ordinates; lane-minor inputs give each lane its
/// own. `slots` are the lane-scaled `[src, dst]` offsets. Out of line, so the interpreter's
/// loop is compiled as it is without one.
#[inline(never)]
fn input_interp_lanes(
    buf: &mut [f64],
    k: usize,
    interp: &InputInterpolantData,
    inputs: LaneInputs<'_>,
    [src, dst]: [usize; 2],
    len: usize,
    slope: bool,
) {
    let knots = &interp.knots;
    let (xs, out) = split_read_write(buf, src, len * k, dst, len * k);
    match inputs {
        // Inputs are shared by every lane, so the ordinates are too.
        LaneInputs::Shared(inputs) => {
            let ordinate = |j| interp.ordinate(inputs, j);
            for (o, &x) in out.iter_mut().zip(xs) {
                *o = if slope {
                    interp_linear_1d_slope_by(knots, x, ordinate)
                } else {
                    interp_linear_1d_by(knots, x, ordinate)
                };
            }
        },
        LaneInputs::LaneMinor(inputs) => {
            for (element, (o, &x)) in out.iter_mut().zip(xs).enumerate() {
                let lane = element % k;
                let ordinate = |j| interp.ordinate_by(j, |offset| inputs[offset * k + lane]);
                *o = if slope {
                    interp_linear_1d_slope_by(knots, x, ordinate)
                } else {
                    interp_linear_1d_by(knots, x, ordinate)
                };
            }
        },
    }
}

/// Execute a primal instruction slice against a lane-batched buffer.
///
/// `Dispatch` runs every block any lane selects; `Conditional` still selects per lane.
fn eval_batch_instructions(
    buf: &mut [f64],
    instructions: &[Instruction],
    consts: &ConstPool,
    lanes: BatchInputs<'_>,
) -> Result<(), BatchEvalError> {
    let BatchInputs {
        k,
        ts,
        states,
        n_states,
        inputs,
        fast_pow,
    } = lanes;
    let mut pc = 0_usize;
    while pc < instructions.len() {
        match instructions[pc] {
            Instruction::Dispatch {
                selector,
                blocks_idx,
                blocks_len,
                span_len,
            } => {
                let blocks = &consts.branch_blocks[blocks_idx.index()..][..blocks_len.index()];
                run_taken_blocks(buf, &instructions[pc..], consts, lanes, selector, blocks)?;
                pc += span_len.index();
                continue;
            },
            Instruction::LoadScalar { value, dst } => {
                let base = dst.index() * k;
                buf[base..base + k].fill(value);
            },
            Instruction::LoadTime { dst } => {
                let base = dst.index() * k;
                buf[base..base + k].copy_from_slice(&ts[..k]);
            },
            Instruction::LoadArray { data_idx, len, dst } => {
                broadcast_lanes(
                    &mut buf[dst.index() * k..],
                    k,
                    consts.get_array(data_idx, len),
                );
            },
            Instruction::FillZero { dst, len } => {
                let base = dst.index() * k;
                buf[base..base + len.index() * k].fill(0.0);
            },
            Instruction::LoadStateVector { start, width, dst } => {
                let base = dst.index() * k;
                match states {
                    LaneStates::Columns(y_cols) => {
                        for e in 0..width.index() {
                            let o = base + e * k;
                            let row = start.index() + e;
                            for l in 0..k {
                                buf[o + l] = y_cols[l * n_states + row];
                            }
                        }
                    },
                    LaneStates::LaneMinor(y) => {
                        let n = width.index() * k;
                        let src = start.index() * k;
                        buf[base..base + n].copy_from_slice(&y[src..src + n]);
                    },
                }
            },
            Instruction::LoadStateVectorDot { .. } => {
                return Err(BatchEvalError::StateDotUnsupported);
            },
            Instruction::LoadInputParameter { offset, width, dst } => match inputs {
                LaneInputs::Shared(inputs) => {
                    let values = &inputs[offset.index()..offset.index() + width.index()];
                    broadcast_lanes(&mut buf[dst.index() * k..], k, values);
                },
                LaneInputs::LaneMinor(inputs) => {
                    let n = width.index() * k;
                    let (src, base) = (offset.index() * k, dst.index() * k);
                    buf[base..base + n].copy_from_slice(&inputs[src..src + n]);
                },
            },
            Instruction::LoadTangentState { .. }
            | Instruction::LoadTangentParameter { .. }
            | Instruction::InputInterp1DLinearTangent { .. } => {
                return Err(BatchEvalError::NonPrimalInstruction);
            },

            Instruction::Binary {
                op,
                a,
                b,
                dst,
                len,
                kind,
            } => {
                let (a, b, dst, len) = (a.index(), b.index(), dst.index(), len.index());
                let scalar_exponent = matches!(
                    kind,
                    BroadcastKind::VectorScalar | BroadcastKind::ScalarScalar
                );
                if fast_pow
                    && op == BinaryOp::Pow
                    && scalar_exponent
                    && power_by_constant(buf, k, a, b, dst, len, kind)
                {
                    pc += 1;
                    continue;
                }
                with_binary_op!(op, f => batch_broadcast_apply(buf, k, f, a, b, dst, len, kind));
            },

            Instruction::Unary { op, src, dst, len } => {
                let (src, dst, len) = (src.index(), dst.index(), len.index());
                with_unary_op!(op, f => unary_apply(buf, f, src * k, dst * k, len * k));
            },

            Instruction::MaxReduce { src, src_len, dst } => {
                let (src, src_len, dst) = (src.index(), src_len.index(), dst.index());
                for l in 0..k {
                    buf[dst * k + l] = max_reduce(lane(&buf[src * k..(src + src_len) * k], k, l));
                }
            },

            Instruction::MinReduce { src, src_len, dst } => {
                let (src, src_len, dst) = (src.index(), src_len.index(), dst.index());
                for l in 0..k {
                    buf[dst * k + l] = min_reduce(lane(&buf[src * k..(src + src_len) * k], k, l));
                }
            },

            Instruction::ReduceArgSelect {
                basis_src,
                picker_src,
                len,
                is_max,
                dst,
            } => {
                let (basis, picker, len) = (basis_src.index(), picker_src.index(), len.index());
                let dbase = dst.index() * k;
                for l in 0..k {
                    let best = arg_reduce(lane(&buf[picker * k..(picker + len) * k], k, l), is_max);
                    buf[dbase + l] = buf[(basis + best) * k + l];
                }
            },

            Instruction::Index {
                src,
                start,
                dst,
                len,
            } => {
                let s = src.offset_by(start) * k;
                let n = len.index() * k;
                buf.copy_within(s..s + n, dst.index() * k);
            },

            Instruction::Concat {
                sources_idx,
                sources_len,
                dst,
            } => {
                let mut write_pos = dst.index() * k;
                for i in 0..sources_len.index() {
                    let slot = consts.concat_sources[sources_idx.index() + i];
                    let n = slot.len_usize() * k;
                    buf.copy_within(
                        slot.offset_usize() * k..slot.offset_usize() * k + n,
                        write_pos,
                    );
                    write_pos += n;
                }
            },

            Instruction::MatMul {
                csr_idx,
                vec_src,
                dst,
            } => {
                let csr = &consts.csr_data[csr_idx.index()];
                let (x, out) = split_read_write(
                    buf,
                    vec_src.index() * k,
                    csr.shape.cols * k,
                    dst.index() * k,
                    csr.shape.rows * k,
                );
                dispatch(CsrLanesProduct { csr, x, out, k });
            },

            Instruction::DenseMatMul {
                mat_src,
                rows,
                cols,
                vec_src,
                dst,
            } => {
                let (rows, cols) = (rows.index(), cols.index());
                let (m, v, out) = split_two_read_write(
                    buf,
                    (mat_src.index() * k, rows * cols * k),
                    (vec_src.index() * k, cols * k),
                    (dst.index() * k, rows * k),
                );
                dispatch(DenseLanesProduct { m, v, out, cols, k });
            },

            Instruction::Interp1DLinear {
                interp_idx,
                src,
                dst,
                len,
            } => {
                let interp = &consts.interpolants[interp_idx.index()];
                let f = |x| interp_linear_1d(interp, x);
                unary_apply(buf, f, src.index() * k, dst.index() * k, len.index() * k);
            },

            Instruction::Interp1DLinearDeriv {
                interp_idx,
                src,
                dst,
                len,
            } => {
                let interp = &consts.interpolants[interp_idx.index()];
                let f = |x| interp_linear_1d_deriv(interp, x);
                unary_apply(buf, f, src.index() * k, dst.index() * k, len.index() * k);
            },

            Instruction::InputInterp1DLinear {
                interp_idx,
                src,
                dst,
                len,
            }
            | Instruction::InputInterp1DLinearDeriv {
                interp_idx,
                src,
                dst,
                len,
            } => {
                let slope = matches!(
                    instructions[pc],
                    Instruction::InputInterp1DLinearDeriv { .. }
                );
                let interp = &consts.input_interpolants[interp_idx.index()];
                let slots = [src, dst].map(|slot| slot.index() * k);
                input_interp_lanes(buf, k, interp, inputs, slots, len.index(), slope);
            },

            Instruction::ExprInterp1DLinear {
                interp_idx,
                values,
                src,
                dst,
                len,
            }
            | Instruction::ExprInterp1DLinearDeriv {
                interp_idx,
                values,
                src,
                dst,
                len,
            } => {
                let slope = matches!(
                    instructions[pc],
                    Instruction::ExprInterp1DLinearDeriv { .. }
                );
                let knots = &consts.expr_interpolants[interp_idx.index()].knots;
                let slots = [values, src, dst].map(|slot| slot.index() * k);
                expr_interp_lanes(buf, k, knots, slots, len.index(), slope);
            },

            Instruction::Interp1DCubic {
                interp_idx,
                src,
                dst,
                len,
            } => {
                let interp = &consts.cubic_interpolants[interp_idx.index()];
                let f = |x| interp_cubic_1d(&interp.breakpoints, &interp.coeffs, x);
                unary_apply(buf, f, src.index() * k, dst.index() * k, len.index() * k);
            },

            Instruction::Interp1DCubicDeriv {
                interp_idx,
                src,
                dst,
                len,
            } => {
                let interp = &consts.cubic_interpolants[interp_idx.index()];
                let f = |x| interp_cubic_1d_deriv(&interp.breakpoints, &interp.coeffs, x);
                unary_apply(buf, f, src.index() * k, dst.index() * k, len.index() * k);
            },

            Instruction::InterpNd {
                interp_idx,
                sources_idx,
                dst,
                len,
            } => {
                let out = Slot::new(dst, len);
                interp_nd_lanes(buf, k, consts, interp_idx, sources_idx, None, out);
            },

            Instruction::InterpNdPartial {
                interp_idx,
                sources_idx,
                axis,
                dst,
                len,
            } => {
                let (axis, out) = (Some(axis.index()), Slot::new(dst, len));
                interp_nd_lanes(buf, k, consts, interp_idx, sources_idx, axis, out);
            },

            Instruction::Conditional {
                selector,
                branches_idx,
                branches_len,
                dst,
                out_len,
            } => {
                let sel_base = selector.index() * k;
                let dst = dst.index();
                let out_len = out_len.index();
                for l in 0..k {
                    match active_branch(buf[sel_base + l], branches_len.index()) {
                        Some(i) => {
                            let bbase =
                                consts.branch_offsets[branches_idx.index() + i].offset_usize();
                            for e in 0..out_len {
                                buf[(dst + e) * k + l] = buf[(bbase + e) * k + l];
                            }
                        },
                        None => {
                            for e in 0..out_len {
                                buf[(dst + e) * k + l] = 0.0;
                            }
                        },
                    }
                }
            },
        }
        pc += 1;
    }
    Ok(())
}

impl CompiledExpr {
    /// Evaluate the tape for `k` lanes (time points) at once: the kernel under
    /// [`TrajectoryTape`](crate::trajectory::TrajectoryTape), which picks `k` and the layout.
    ///
    /// `scratch` needs `scratch_len() * k` elements; `y_cols` is the `(n_states, k)`
    /// column-major state matrix. Returns the root slot lane-minor (element `e`, lane
    /// `l` at `e*k + l`), bitwise identical to `k` [`eval`](Self::eval) calls.
    ///
    /// # Panics
    /// If `k` is zero, `ts` holds fewer than `k` times, `y_cols` does not hold exactly
    /// `n_states * k` values, or `scratch` is shorter than `k` times
    /// [`scratch_len`](CompiledExpr::scratch_len).
    pub fn eval_batch<'s>(
        &self,
        scratch: &'s mut [f64],
        k: usize,
        ts: &[f64],
        y_cols: &[f64],
        n_states: usize,
        inputs: &[f64],
    ) -> Result<&'s [f64], BatchEvalError> {
        assert!(k >= 1, "eval_batch needs at least one lane");
        assert_eq!(
            y_cols.len(),
            n_states * k,
            "eval_batch needs n_states = {n_states} values for each of {k} lanes"
        );
        assert!(
            ts.len() >= k,
            "eval_batch needs a time for each of {k} lanes"
        );
        let lanes = BatchInputs {
            k,
            ts,
            states: LaneStates::Columns(y_cols),
            n_states,
            inputs: LaneInputs::Shared(inputs),
            fast_pow: false,
        };
        self.walk_lanes(scratch, lanes)
    }

    /// Evaluate the tape at `lanes`' points in one walk: the kernel under
    /// [`TrajectoryTape::eval_lanes`](crate::trajectory::TrajectoryTape::eval_lanes), which
    /// checks the points' widths. Returns the root slot lane-minor, as the points are.
    ///
    /// Bitwise identical to one [`eval`](Self::eval) per point unless `fast_pow`.
    ///
    /// # Panics
    /// If `scratch` is shorter than the points' count times
    /// [`scratch_len`](CompiledExpr::scratch_len).
    pub(crate) fn eval_lanes<'s>(
        &self,
        scratch: &'s mut [f64],
        points: crate::trajectory::LanePoints<'_>,
        fast_pow: bool,
    ) -> Result<&'s [f64], BatchEvalError> {
        let lanes = BatchInputs {
            k: points.count(),
            ts: points.ts,
            states: LaneStates::LaneMinor(points.states),
            n_states: points.n_states,
            inputs: LaneInputs::LaneMinor(points.inputs),
            fast_pow,
        };
        self.walk_lanes(scratch, lanes)
    }

    /// Run the tape over `lanes`' points, returning its root slot lane-minor.
    fn walk_lanes<'s>(
        &self,
        scratch: &'s mut [f64],
        lanes: BatchInputs<'_>,
    ) -> Result<&'s [f64], BatchEvalError> {
        let (ir, k) = (self.ir(), lanes.k);
        check_scratch(scratch.len(), ir.buffer_size() * k);
        eval_batch_instructions(scratch, ir.instructions(), ir.consts(), lanes)?;
        let root = ir.root_slot();
        Ok(&scratch[root.offset_usize() * k..(root.offset_usize() + root.len_usize()) * k])
    }
}
