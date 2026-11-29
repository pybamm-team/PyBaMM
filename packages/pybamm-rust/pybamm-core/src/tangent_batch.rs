//! Batched tangent walks: one walk of the tangent tape for `K` seed directions.
//!
//! Primal slots are shared across lanes and tangent slots are lane-minor; each lane
//! accumulates in the scalar sweep's order, so results are bitwise identical.

use crate::accumulate::dispatch;
use crate::branch_regions::active_branch;
use crate::eval::{
    SplitCompiledExpr, check_scratch, lerp, locate_fraction, split_read_write,
    split_two_read_write, unary_apply, with_binary_op, with_unary_op,
};
use crate::eval_batch::broadcast_lanes;
use crate::ir::ids::BufSlot;
use crate::ir::{BinaryOp, BroadcastKind, ConstPool, Instruction, SplitEvalInfo, TypedIr, UnaryOp};
use crate::node::Ordinate;
use crate::products::CsrTangentLanesProduct;

/// Lane counts the batched sweep is instantiated for, widest first.
pub const SUPPORTED_LANES: [usize; 2] = [8, 4];

/// The widest lane count [`run_tangent_batch`] supports.
pub const MAX_LANES: usize = SUPPORTED_LANES[0];

#[derive(Clone, Copy)]
enum Operand {
    Primal(usize),
    /// Lane-minor tangent index, already scaled by `K`.
    Tangent(usize),
}

#[inline]
const fn operand<const K: usize>(offset: usize, primal_len: usize) -> Operand {
    if offset < primal_len {
        Operand::Primal(offset)
    } else {
        Operand::Tangent((offset - primal_len) * K)
    }
}

/// Whether every instruction in the tangent section has a batched form.
///
/// Only a `Concat`, a `Conditional` or an `InputInterp1DLinearTangent`, which reads parameter
/// seeds itself, may read nothing but primal slots; any other reader of only primal slots would
/// be seed-independent, so a tape holding one sweeps scalar instead.
/// Branch selectors must be primal, so every lane takes the same branch. A tape seeds either
/// states or parameters, never both, so one seed array serves every load.
pub fn section_is_batchable(ir: &TypedIr, split: SplitEvalInfo) -> bool {
    let tangent = |slot: BufSlot| slot.index() >= split.primal_buffer_size;
    let section = &ir.instructions()[split.primal_end..];
    if seed_loads(section) == (true, true) {
        return false;
    }
    section.iter().all(|instr| match *instr {
        Instruction::LoadTangentState { .. }
        | Instruction::LoadTangentParameter { .. }
        | Instruction::Concat { .. } => true,
        // Only over a primal argument, so every lane reads its own seeds at one segment.
        Instruction::InputInterp1DLinearTangent { src, .. } => !tangent(src),
        // Likewise, over each lane's own ordinates.
        Instruction::ExprInterp1DLinear { values, src, .. } => tangent(values) && !tangent(src),
        Instruction::Unary { src, .. } | Instruction::Index { src, .. } => tangent(src),
        Instruction::MatMul { vec_src, .. } => tangent(vec_src),
        Instruction::Binary { a, b, .. } => tangent(a) || tangent(b),
        Instruction::Conditional { selector, .. } | Instruction::Dispatch { selector, .. } => {
            !tangent(selector)
        },
        _ => false,
    })
}

/// Whether a tangent `section` loads state seeds, and whether it loads parameter seeds.
pub fn seed_loads(section: &[Instruction]) -> (bool, bool) {
    let loads = |is_load: fn(&Instruction) -> bool| section.iter().any(is_load);
    (
        loads(|instr| matches!(instr, Instruction::LoadTangentState { .. })),
        loads(|instr| {
            matches!(
                instr,
                Instruction::LoadTangentParameter { .. }
                    | Instruction::InputInterp1DLinearTangent { .. }
            )
        }),
    )
}

/// Whether the root is primal, i.e. the tangent folded to a seed-independent constant.
const fn root_is_primal(ir: &TypedIr, primal_len: usize) -> bool {
    ir.root_slot().offset_usize() < primal_len
}

/// Scratch length the tangent region needs for `lanes` lanes.
///
/// A primal root gets an extra tail that the sweep broadcasts it into.
pub const fn tangent_scratch_len(expr: &SplitCompiledExpr, lanes: usize) -> usize {
    let (ir, primal_len) = (expr.ir(), expr.split_info().primal_buffer_size);
    let spill = if root_is_primal(ir, primal_len) {
        ir.root_slot().len_usize() * lanes
    } else {
        0
    };
    (ir.buffer_size() - primal_len) * lanes + spill
}

/// Run the tangent section of `expr` for `lanes` seed vectors at once.
///
/// `primal` holds the primal section's values; `seeds` is `(n_seeds, lanes)` lane-minor, seed
/// `i` being state `i` on a `dy` tape and parameter index `i` on a `dp` tape, and the result is
/// `(out_len, lanes)` lane-minor.
///
/// # Panics
/// If `lanes` is not 8 or 4, `expr` is not batchable, `primal` is shorter than the primal
/// section or `tan` shorter than [`tangent_scratch_len`].
pub fn run_tangent_batch<'t>(
    expr: &SplitCompiledExpr,
    lanes: usize,
    primal: &[f64],
    tan: &'t mut [f64],
    seeds: &[f64],
) -> &'t [f64] {
    assert!(
        expr.is_batchable(),
        "the tangent section has an instruction with no batched form"
    );
    check_scratch(primal.len(), expr.split_info().primal_buffer_size);
    check_scratch(tan.len(), tangent_scratch_len(expr, lanes));
    match lanes {
        8 => sweep::<8>(expr, primal, tan, seeds),
        4 => sweep::<4>(expr, primal, tan, seeds),
        other => panic!("no batched tangent sweep has {other} lanes"),
    }
}

fn sweep<'t, const K: usize>(
    expr: &SplitCompiledExpr,
    primal: &[f64],
    tan: &'t mut [f64],
    seeds: &[f64],
) -> &'t [f64] {
    let (ir, split) = (expr.ir(), expr.split_info());
    let primal_len = split.primal_buffer_size;
    let instructions = &ir.instructions()[split.primal_end..];
    run_block::<K>(instructions, primal, tan, seeds, primal_len, ir.consts());

    let root = ir.root_slot();
    if root_is_primal(ir, primal_len) {
        let spill = (ir.buffer_size() - primal_len) * K;
        broadcast_lanes(&mut tan[spill..], K, &primal[root.bounds()]);
        return &tan[spill..spill + root.len_usize() * K];
    }
    let base = (root.offset_usize() - primal_len) * K;
    &tan[base..base + root.len_usize() * K]
}

/// Run `instructions` lane by lane, entering only the active block of each `Dispatch`.
///
/// Selectors are primal, so the branch taken is the scalar sweep's, for every lane.
fn run_block<const K: usize>(
    instructions: &[Instruction],
    primal: &[f64],
    tan: &mut [f64],
    seeds: &[f64],
    primal_len: usize,
    consts: &ConstPool,
) {
    let mut pc = 0;
    while pc < instructions.len() {
        match instructions[pc] {
            Instruction::Dispatch {
                selector,
                blocks_idx,
                blocks_len,
                span_len,
            } => {
                if let Some(active) = active_branch(primal[selector.index()], blocks_len.index()) {
                    let block = consts.branch_blocks[blocks_idx.index() + active].bounds(pc);
                    run_block::<K>(&instructions[block], primal, tan, seeds, primal_len, consts);
                }
                pc += span_len.index();
            },
            instr => {
                if !writes_nothing(&instr, consts) {
                    exec::<K>(instr, primal, tan, seeds, primal_len, consts);
                }
                pc += 1;
            },
        }
    }
}

/// Whether `instr` writes no element: its zero-width slot sits at offset 0, in the primal region.
fn writes_nothing(instr: &Instruction, consts: &ConstPool) -> bool {
    match *instr {
        Instruction::LoadTangentState { width: len, .. }
        | Instruction::Index { len, .. }
        | Instruction::Unary { len, .. }
        | Instruction::InputInterp1DLinearTangent { len, .. }
        | Instruction::ExprInterp1DLinear { len, .. }
        | Instruction::Binary { len, .. } => len.index() == 0,
        Instruction::Concat {
            sources_idx,
            sources_len,
            ..
        } => consts.concat_sources[sources_idx.index()..][..sources_len.index()]
            .iter()
            .all(|slot| slot.len_usize() == 0),
        Instruction::MatMul { csr_idx, .. } => consts.csr_data[csr_idx.index()].shape.rows == 0,
        Instruction::Conditional { out_len, .. } => out_len.index() == 0,
        _ => false,
    }
}

fn exec<const K: usize>(
    instr: Instruction,
    primal: &[f64],
    tan: &mut [f64],
    seeds: &[f64],
    primal_len: usize,
    consts: &ConstPool,
) {
    match instr {
        Instruction::LoadTangentState { start, width, dst } => {
            let dst = tangent_base::<K>(dst.index(), primal_len);
            let len = width.index() * K;
            tan[dst..dst + len].copy_from_slice(&seeds[start.index() * K..][..len]);
        },
        Instruction::LoadTangentParameter { index, dst } => {
            let dst = tangent_base::<K>(dst.index(), primal_len);
            tan[dst..dst + K].copy_from_slice(&seeds[index.index() * K..][..K]);
        },

        Instruction::Index {
            src,
            start,
            dst,
            len,
        } => {
            let src = tangent_base::<K>(src.offset_by(start), primal_len);
            let dst = tangent_base::<K>(dst.index(), primal_len);
            tan.copy_within(src..src + len.index() * K, dst);
        },

        Instruction::Concat {
            sources_idx,
            sources_len,
            dst,
        } => {
            let mut write = tangent_base::<K>(dst.index(), primal_len);
            for i in 0..sources_len.index() {
                let slot = consts.concat_sources[sources_idx.index() + i];
                let len = slot.len_usize();
                match operand::<K>(slot.offset_usize(), primal_len) {
                    Operand::Tangent(src) => tan.copy_within(src..src + len * K, write),
                    Operand::Primal(src) => {
                        broadcast_lanes(&mut tan[write..], K, &primal[src..src + len]);
                    },
                }
                write += len * K;
            }
        },

        Instruction::Unary { op, src, dst, len } => unary::<K>(
            op,
            tangent_base::<K>(src.index(), primal_len),
            tangent_base::<K>(dst.index(), primal_len),
            len.index(),
            tan,
        ),

        Instruction::Binary {
            op,
            a,
            b,
            dst,
            len,
            kind,
        } => binary_op::<K>(
            op,
            operand::<K>(a.index(), primal_len),
            operand::<K>(b.index(), primal_len),
            tangent_base::<K>(dst.index(), primal_len),
            len.index(),
            kind,
            primal,
            tan,
        ),

        Instruction::MatMul {
            csr_idx,
            vec_src,
            dst,
        } => {
            let csr = &consts.csr_data[csr_idx.index()];
            let (x, out) = split_read_write(
                tan,
                tangent_base::<K>(vec_src.index(), primal_len),
                csr.shape.cols * K,
                tangent_base::<K>(dst.index(), primal_len),
                csr.shape.rows * K,
            );
            dispatch(CsrTangentLanesProduct::<K> { csr, x, out });
        },

        Instruction::Conditional {
            selector,
            branches_idx,
            branches_len,
            dst,
            out_len,
        } => {
            let (dst, len) = (tangent_base::<K>(dst.index(), primal_len), out_len.index());
            match active_branch(primal[selector.index()], branches_len.index()) {
                Some(i) => {
                    let slot = consts.branch_offsets[branches_idx.index() + i];
                    match operand::<K>(slot.offset_usize(), primal_len) {
                        Operand::Tangent(src) => tan.copy_within(src..src + len * K, dst),
                        Operand::Primal(src) => {
                            broadcast_lanes(&mut tan[dst..], K, &primal[src..src + len]);
                        },
                    }
                },
                None => tan[dst..dst + len * K].fill(0.0),
            }
        },

        Instruction::InputInterp1DLinearTangent {
            interp_idx,
            src,
            dst,
            len,
        } => {
            let interp = &consts.input_interpolants[interp_idx.index()];
            let dst = tangent_base::<K>(dst.index(), primal_len);
            let (out, _) = tan[dst..dst + len.index() * K].as_chunks_mut::<K>();
            let zeros = [0.0; K];
            for (lanes, &x) in out.iter_mut().zip(&primal[src.index()..]) {
                // One knot search per element serves the seeds of every lane.
                let (lo, t) = locate_fraction(&interp.knots, x);
                // A constant ordinate carries no seed.
                let [below, above] = [lo, lo + 1].map(|knot| match interp.ordinates[knot] {
                    Ordinate::Input { index, .. } => &seeds[index * K..][..K],
                    Ordinate::Constant(_) => &zeros[..],
                });
                for ((o, &y0), &y1) in lanes.iter_mut().zip(below).zip(above) {
                    *o = lerp(y0, y1, t);
                }
            }
        },

        Instruction::ExprInterp1DLinear {
            interp_idx,
            values,
            src,
            dst,
            len,
        } => {
            let knots = &consts.expr_interpolants[interp_idx.index()].knots;
            let xs = &primal[src.index()..][..len.index()];
            let [values, dst] =
                [values, dst].map(|slot| tangent_base::<K>(slot.index(), primal_len));
            expr_interp_tangent_lanes::<K>(tan, knots, values, xs, dst);
        },

        other => unreachable!("instruction {other:?} has no batched form"),
    }
}

/// Interpolate each element of `xs` over every lane's tangent ordinates at `values` into `dst`.
///
/// Out of line, so the batched walk compiles as it would without this arm.
#[inline(never)]
fn expr_interp_tangent_lanes<const K: usize>(
    tan: &mut [f64],
    knots: &[f64],
    values: usize,
    xs: &[f64],
    dst: usize,
) {
    let (ordinates, out) = split_read_write(tan, values, knots.len() * K, dst, xs.len() * K);
    let (ordinates, _) = ordinates.as_chunks::<K>();
    let (out, _) = out.as_chunks_mut::<K>();
    for (lanes, &x) in out.iter_mut().zip(xs) {
        // One knot search per element serves every lane's ordinates.
        let (lo, t) = locate_fraction(knots, x);
        let (below, above) = (&ordinates[lo], &ordinates[lo + 1]);
        for ((o, &y0), &y1) in lanes.iter_mut().zip(below).zip(above) {
            *o = lerp(y0, y1, t);
        }
    }
}

/// The lane-minor index of tangent slot `offset`.
#[inline]
fn tangent_base<const K: usize>(offset: usize, primal_len: usize) -> usize {
    debug_assert!(
        offset >= primal_len,
        "a batchable section reads only tangent slots here"
    );
    (offset - primal_len) * K
}

#[allow(clippy::too_many_arguments)]
fn binary_op<const K: usize>(
    op: BinaryOp,
    a: Operand,
    b: Operand,
    dst: usize,
    len: usize,
    kind: BroadcastKind,
    primal: &[f64],
    tan: &mut [f64],
) {
    with_binary_op!(op, f => binary::<K, _>(f, a, b, dst, len, kind, primal, tan));
}

fn unary<const K: usize>(op: UnaryOp, src: usize, dst: usize, len: usize, tan: &mut [f64]) {
    // Lane-minor, an element-wise op over `len` elements is one over `len * K` values.
    with_unary_op!(op, f => unary_apply(tan, f, src, dst, len * K));
}

/// `out[e] = f(a(e), b(e))` lane by lane, for each element `e` of `out`.
// Like `eval`'s op helpers, it must inline so the operand closures fuse into one loop.
#[allow(clippy::inline_always)]
#[inline(always)]
fn zip_lanes<const K: usize>(
    out: &mut [[f64; K]],
    f: &impl Fn(f64, f64) -> f64,
    a: impl Fn(usize) -> [f64; K],
    b: impl Fn(usize) -> [f64; K],
) {
    for (e, out) in out.iter_mut().enumerate() {
        for ((o, x), y) in out.iter_mut().zip(a(e)).zip(b(e)) {
            *o = f(x, y);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn binary<const K: usize, F: Fn(f64, f64) -> f64>(
    f: F,
    a: Operand,
    b: Operand,
    dst: usize,
    len: usize,
    kind: BroadcastKind,
    primal: &[f64],
    tan: &mut [f64],
) {
    use BroadcastKind::{ScalarScalar, ScalarVector, VectorScalar, VectorVector};
    if len == 1 {
        // Splitting windows costs more than one element's op, which dominates scalar-row tapes.
        let mut out = [0.0_f64; K];
        match (a, b) {
            (Operand::Tangent(a), Operand::Tangent(b)) => {
                for ((o, &x), &y) in out.iter_mut().zip(&tan[a..][..K]).zip(&tan[b..][..K]) {
                    *o = f(x, y);
                }
            },
            (Operand::Primal(a), Operand::Tangent(b)) => {
                let x = primal[a];
                for (o, &y) in out.iter_mut().zip(&tan[b..][..K]) {
                    *o = f(x, y);
                }
            },
            (Operand::Tangent(a), Operand::Primal(b)) => {
                let y = primal[b];
                for (o, &x) in out.iter_mut().zip(&tan[a..][..K]) {
                    *o = f(x, y);
                }
            },
            (Operand::Primal(_), Operand::Primal(_)) => {
                unreachable!("a batchable section has no binary over two primal operands")
            },
        }
        tan[dst..][..K].copy_from_slice(&out);
        return;
    }
    // Lane-minor, a vector operand is `len` chunks of `K` lanes and a broadcast one a single chunk.
    let a_len = if matches!(kind, VectorScalar | VectorVector) {
        len
    } else {
        1
    };
    let b_len = if matches!(kind, ScalarVector | VectorVector) {
        len
    } else {
        1
    };
    match (a, b) {
        (Operand::Tangent(a), Operand::Tangent(b)) => {
            let (x, y, out) =
                split_two_read_write(tan, (a, a_len * K), (b, b_len * K), (dst, len * K));
            let (x, y, out) = (
                x.as_chunks::<K>().0,
                y.as_chunks::<K>().0,
                out.as_chunks_mut::<K>().0,
            );
            match kind {
                ScalarScalar | VectorVector => zip_lanes(out, &f, |e| x[e], |e| y[e]),
                ScalarVector => zip_lanes(out, &f, |_| x[0], |e| y[e]),
                VectorScalar => zip_lanes(out, &f, |e| x[e], |_| y[0]),
            }
        },
        (Operand::Primal(a), Operand::Tangent(b)) => {
            let (y, out) = split_read_write(tan, b, b_len * K, dst, len * K);
            let (y, out) = (y.as_chunks::<K>().0, out.as_chunks_mut::<K>().0);
            let x = &primal[a..a + a_len];
            match kind {
                ScalarScalar | VectorVector => zip_lanes(out, &f, |e| [x[e]; K], |e| y[e]),
                ScalarVector => zip_lanes(out, &f, |_| [x[0]; K], |e| y[e]),
                VectorScalar => zip_lanes(out, &f, |e| [x[e]; K], |_| y[0]),
            }
        },
        (Operand::Tangent(a), Operand::Primal(b)) => {
            let (x, out) = split_read_write(tan, a, a_len * K, dst, len * K);
            let (x, out) = (x.as_chunks::<K>().0, out.as_chunks_mut::<K>().0);
            let y = &primal[b..b + b_len];
            match kind {
                ScalarScalar | VectorVector => zip_lanes(out, &f, |e| x[e], |e| [y[e]; K]),
                ScalarVector => zip_lanes(out, &f, |_| x[0], |e| [y[e]; K]),
                VectorScalar => zip_lanes(out, &f, |e| x[e], |_| [y[0]; K]),
            }
        },
        (Operand::Primal(_), Operand::Primal(_)) => {
            unreachable!("a batchable section has no binary over two primal operands")
        },
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::arena::{Arena, DagRef, NodeId};
    use crate::node::Node;
    use crate::tangent::{tangent_wrt_params, tangent_wrt_states};

    /// `[sum_i p_i * y0, sum_i exp(p_i * y1), p0 * sin(p1 * y0)]` over `n_params` parameters.
    pub fn parametric_rhs(arena: &mut Arena, n_params: usize) -> NodeId {
        let y0 = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let y1 = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let params: Vec<NodeId> = (0..n_params)
            .map(|i| {
                arena.alloc(Node::InputParameter {
                    name: format!("p{i}"),
                    index: i,
                    offset: i,
                    width: 1,
                })
            })
            .collect();
        let (mut linear, mut exponential) = (Vec::new(), Vec::new());
        for &p in &params {
            linear.push(arena.alloc(Node::Mul(p, y0)));
            let scaled = arena.alloc(Node::Mul(p, y1));
            exponential.push(arena.alloc(Node::Exp(scaled)));
        }
        let sum = |arena: &mut Arena, terms: Vec<NodeId>| {
            terms
                .into_iter()
                .reduce(|acc, term| arena.alloc(Node::Add(acc, term)))
                .expect("at least one parameter")
        };
        let first = sum(arena, linear);
        let second = sum(arena, exponential);
        let inner = arena.alloc(Node::Mul(params[1], y0));
        let sine = arena.alloc(Node::Sin(inner));
        let third = arena.alloc(Node::Mul(params[0], sine));
        arena.alloc(Node::Concat(vec![first, second, third]))
    }

    #[test]
    fn a_tape_seeding_states_and_parameters_does_not_batch() {
        let mut arena = Arena::new();
        let root = parametric_rhs(&mut arena, 2);
        let by_states = tangent_wrt_states(&mut arena, root);
        let by_params = tangent_wrt_params(&mut arena, root);
        let both = arena.alloc(Node::Add(by_states, by_params));
        let expr = SplitCompiledExpr::compile(DagRef::new(&arena, both));
        assert!(!expr.is_batchable());
    }
}
