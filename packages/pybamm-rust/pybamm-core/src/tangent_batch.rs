//! Batched tangent sweeps: one walk of the tangent tape for `K` seed directions.
//!
//! Primal slots are shared across lanes and tangent slots are lane-minor; each lane
//! accumulates in the scalar sweep's order, so results are bitwise identical.

use std::ops::Range;

use crate::accumulate::dispatch;
use crate::branch_regions::active_branch;
use crate::eval::{
    PrimalCache, SplitCompiledExpr, TangentInputs, check_scratch, lerp, locate_fraction,
    split_read_write, split_two_read_write, unary_apply, with_binary_op, with_unary_op,
};
use crate::eval_batch::broadcast_lanes;
use crate::ir::ids::BufSlot;
use crate::ir::{BinaryOp, BroadcastKind, ConstPool, Instruction, SplitEvalInfo, TypedIr, UnaryOp};
use crate::node::Ordinate;
use crate::params::ParamIdx;
use crate::products::CsrTangentLanesProduct;

/// Lane counts the batched sweep is instantiated for, widest first.
const SUPPORTED_LANES: [usize; 2] = [8, 4];

/// The widest lane count [`run_tangent_batch`] supports.
pub(crate) const MAX_LANES: usize = SUPPORTED_LANES[0];

/// Scratch ceiling for one batched tangent region.
const LANE_SCRATCH_BUDGET: usize = 32 << 20;

/// What transposing one state of a dense direction into one lane costs, in [`walk_costs`]'
/// units (fitted on Apple M4).
const SEED_TRANSPOSE: usize = 3;

/// How a caller seeds each walk of a tangent tape, which decides what batching costs it.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Seeding {
    /// Seeds a scalar walk writes too, such as colour columns or unit parameters, so a
    /// batched walk pays no more to seed.
    Sparse,
    /// Dense state directions, which a scalar walk reads in place but a batched one must
    /// transpose into lanes: charged once per lane for each state the tape loads.
    DenseStates,
}

/// How many lanes each walk of one tangent tape carries, chosen once from the tape's shape
/// and how it is seeded.
///
/// Per-lane arithmetic is width-independent, so a plan moves no bits, only time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LanePlan {
    /// Per [`SUPPORTED_LANES`] entry, the fewest seeds left at which a walk that wide pays.
    min_seeds: [Option<usize>; 2],
}

impl LanePlan {
    /// One scalar walk per seed.
    pub(crate) const SCALAR: Self = Self {
        min_seeds: [None; 2],
    };

    /// The cheapest plan for walking `expr` seeded by `seeding`, by [`walk_costs`] and
    /// [`SEED_TRANSPOSE`]; scalar when `expr` is not batchable.
    pub(crate) fn new(expr: &SplitCompiledExpr, seeding: Seeding) -> Self {
        if !expr.is_batchable() {
            return Self::SCALAR;
        }
        // What seeding costs a batched walk per lane, beyond what a scalar walk pays
        let per_lane = match seeding {
            Seeding::Sparse => 0,
            Seeding::DenseStates => {
                let loaded: usize = state_seed_ranges(expr)
                    .iter()
                    .map(ExactSizeIterator::len)
                    .sum();
                SEED_TRANSPOSE * loaded
            },
        };
        let (scalar, batched) = walk_costs(expr);
        let fits =
            |lanes| tangent_scratch_len(expr, lanes) * size_of::<f64>() <= LANE_SCRATCH_BUDGET;
        let mut wide = [None; 2];
        for ((slot, cost), lanes) in wide.iter_mut().zip(batched).zip(SUPPORTED_LANES) {
            *slot = fits(lanes).then_some(cost + per_lane * lanes);
        }
        Self::from_costs(scalar, wide)
    }

    /// The plan for a scalar walk costing `scalar` and, per [`SUPPORTED_LANES`] entry, a walk
    /// that wide costing `wide` (`None` where it may not run).
    fn from_costs(scalar: usize, wide: [Option<usize>; 2]) -> Self {
        let mut plan = Self::SCALAR;
        // Narrowest first, so each width is weighed against the plan of the narrower ones.
        for (i, &lanes) in SUPPORTED_LANES.iter().enumerate().rev() {
            let Some(cost) = wide[i] else { continue };
            plan.min_seeds[i] = (1..=lanes).find(|&seeds| cost < plan.cost(seeds, scalar, wide));
        }
        plan
    }

    /// Lanes for the next walk with `seeds` seeds left: 1, or a [`SUPPORTED_LANES`] entry.
    ///
    /// Never fewer than for fewer seeds, so a scratch sized for the first walk fits every walk.
    pub(crate) fn lanes(self, seeds: usize) -> usize {
        self.width_index(seeds).map_or(1, |i| SUPPORTED_LANES[i])
    }

    /// The most lanes any walk carries.
    pub(crate) fn widest(self) -> usize {
        self.lanes(usize::MAX)
    }

    fn width_index(self, seeds: usize) -> Option<usize> {
        self.min_seeds
            .iter()
            .position(|min| min.is_some_and(|min| seeds >= min))
    }

    /// What walking `seeds` seeds by this plan costs.
    fn cost(self, mut seeds: usize, scalar: usize, wide: [Option<usize>; 2]) -> usize {
        let mut total = 0;
        while seeds > 0 {
            let walk = self.width_index(seeds);
            total += walk.and_then(|i| wide[i]).unwrap_or(scalar);
            seeds -= walk.map_or(1, |i| SUPPORTED_LANES[i]).min(seeds);
        }
        total
    }
}

/// The state ranges `expr`'s tangent section loads seeds from, ascending and merged.
pub(crate) fn state_seed_ranges(expr: &SplitCompiledExpr) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = expr.ir().instructions()[expr.split_info().primal_end..]
        .iter()
        .filter_map(|instr| match *instr {
            Instruction::LoadTangentState { start, width, .. } => {
                Some(start.index()..start.index() + width.index())
            },
            _ => None,
        })
        .collect();
    ranges.sort_unstable_by_key(|range| range.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    merged
}

/// Estimated cost of one walk of `expr`'s tangent section, scalar and at each
/// [`SUPPORTED_LANES`] entry, in scalar element-wise operations (fitted on Apple M4).
///
/// A batched walk dispatches each instruction once for all its lanes and runs a sparse
/// product's latency-bound row sums side by side, but repeats element-wise work per lane.
fn walk_costs(expr: &SplitCompiledExpr) -> (usize, [usize; 2]) {
    /// Per instruction, a scalar and a batched walk's dispatch.
    const DISPATCH: (usize, usize) = (15, 32);
    /// Per stored matrix entry of a sparse product, a scalar and a batched walk's row sums.
    const ENTRY: (usize, usize) = (5, 7);
    /// Per element of an element-wise instruction, a walk at each [`SUPPORTED_LANES`] entry.
    const ELEMENT: [usize; 2] = [7, 4];
    /// Lane-minor values past which an operand outgrows L1, costing half again per element.
    const CACHED_VALUES: usize = 2048;
    let (ir, split) = (expr.ir(), expr.split_info());
    let consts = ir.consts();
    let mut scalar = 0;
    let mut batched = [0; 2];
    for instr in &ir.instructions()[split.primal_end..] {
        let (elements, entries) = match *instr {
            Instruction::LoadTangentState { width: len, .. }
            | Instruction::Binary { len, .. }
            | Instruction::Unary { len, .. }
            | Instruction::Index { len, .. }
            | Instruction::InputInterp1DLinearTangent { len, .. }
            | Instruction::ExprInterp1DLinear { len, .. }
            | Instruction::Conditional { out_len: len, .. } => (len.index(), 0),
            Instruction::LoadTangentParameter { .. } => (1, 0),
            Instruction::Concat {
                sources_idx,
                sources_len,
                ..
            } => {
                let sources = &consts.concat_sources[sources_idx.index()..][..sources_len.index()];
                (sources.iter().map(|slot| slot.len_usize()).sum(), 0)
            },
            Instruction::MatMul { csr_idx, .. } => (0, consts.csr_data[csr_idx.index()].data.len()),
            _ => (0, 0),
        };
        scalar += DISPATCH.0 + elements + ENTRY.0 * entries;
        for ((cost, lanes), per_element) in batched.iter_mut().zip(SUPPORTED_LANES).zip(ELEMENT) {
            let mut work = elements * per_element;
            if elements * lanes > CACHED_VALUES {
                work += work / 2;
            }
            *cost += DISPATCH.1 + work + ENTRY.1 * entries;
        }
    }
    (scalar, batched)
}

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
pub(crate) fn section_is_batchable(ir: &TypedIr, split: SplitEvalInfo) -> bool {
    let tangent = |slot: BufSlot| slot.index() >= split.primal_buffer_size;
    let section = &ir.instructions()[split.primal_end..];
    let seeds = |is_load: fn(&Instruction) -> bool| section.iter().any(is_load);
    let reads_parameter_seeds = |instr: &Instruction| {
        matches!(
            instr,
            Instruction::LoadTangentParameter { .. }
                | Instruction::InputInterp1DLinearTangent { .. }
        )
    };
    if seeds(|i| matches!(i, Instruction::LoadTangentState { .. })) && seeds(reads_parameter_seeds)
    {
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
pub(crate) fn run_tangent_batch<'t>(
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

/// Write the tangent of each unit parameter seed `params[i]` into `out[i * stride..]`.
///
/// Walks as many seeds at once as `plan` says, each column bitwise what a scalar sweep of
/// `primal` writes. `dp` is the scalar seed buffer; `tangent_lanes` must fit `plan`'s widest walk.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unit_param_columns(
    primal: &mut PrimalCache<'_>,
    plan: LanePlan,
    params: &[ParamIdx],
    dp: &mut [f64],
    tangent_lanes: &mut [f64],
    seed_lanes: &mut Vec<f64>,
    stride: usize,
    out: &mut [f64],
) {
    // `dp` is zeroed once and `seed_lanes` once per lane width, and a walk clears the seeds it
    // set: zeroing per walk would cost the square of the column count.
    dp.fill(0.0);
    let mut zeroed_lanes = 0;
    let mut k = 0;
    while k < params.len() {
        let lanes = plan.lanes(params.len() - k);
        if lanes == 1 {
            let seed = params[k].index();
            dp[seed] = 1.0;
            let tangent = TangentInputs {
                dy: None,
                dp: Some(dp),
            };
            let result = primal.eval_tangent(&tangent);
            out[k * stride..][..result.len()].copy_from_slice(result);
            dp[seed] = 0.0;
            k += 1;
            continue;
        }
        if zeroed_lanes != lanes {
            seed_lanes.clear();
            seed_lanes.resize(dp.len() * lanes, 0.0);
            zeroed_lanes = lanes;
        }
        // Surplus lanes of a part-empty walk keep zero seeds, and nothing reads them.
        let carried = &params[k..k + lanes.min(params.len() - k)];
        for (lane, param) in carried.iter().enumerate() {
            seed_lanes[param.index() * lanes + lane] = 1.0;
        }
        let result = primal.eval_tangent_batch(lanes, tangent_lanes, seed_lanes);
        for lane in 0..carried.len() {
            let lane_values = result.iter().skip(lane).step_by(lanes);
            for (dst, &value) in out[(k + lane) * stride..].iter_mut().zip(lane_values) {
                *dst = value;
            }
        }
        for (lane, param) in carried.iter().enumerate() {
            seed_lanes[param.index() * lanes + lane] = 0.0;
        }
        k += carried.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::{Arena, DagRef, NodeId};
    use crate::jacobian::tangent_dag;
    use crate::node::Node;
    use crate::simplify::simplify_pipeline;
    use crate::tangent::{tangent_wrt_params, tangent_wrt_states};

    /// `[sum_i p_i * y0, sum_i exp(p_i * y1), p0 * sin(p1 * y0)]` over `n_params` parameters.
    fn parametric_rhs(arena: &mut Arena, n_params: usize) -> NodeId {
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
    fn batched_parameter_columns_match_scalar_sweeps_bit_for_bit() {
        let n_params = 11;
        let mut arena = Arena::new();
        let root = parametric_rhs(&mut arena, n_params);
        let tangent = simplify_pipeline(tangent_dag(DagRef::new(&arena, root), tangent_wrt_params));
        let expr = SplitCompiledExpr::compile(tangent.as_ref());
        assert!(expr.is_batchable(), "a dp tape batches");

        let (y, inputs) = (
            [0.3, -1.7],
            (0..n_params).map(|i| 0.1 * i as f64).collect::<Vec<_>>(),
        );
        // Every second parameter, out of order, as sensitivity columns can be.
        let params: Vec<ParamIdx> = (0..11_u32).rev().step_by(2).map(ParamIdx::new).collect();
        let n_out = 3;
        let mut tape = vec![0.0; expr.scratch_len()];
        let mut dp = vec![0.0; n_params];

        let mut want = vec![0.0; params.len() * n_out];
        let mut primal = expr.eval_primal(&mut tape, 0.0, &y, &[], &inputs);
        for (column, param) in want.chunks_exact_mut(n_out).zip(&params) {
            dp.fill(0.0);
            dp[param.index()] = 1.0;
            let tangent = TangentInputs {
                dy: None,
                dp: Some(&dp),
            };
            column.copy_from_slice(primal.eval_tangent(&tangent));
        }

        // Dispatch-bound costs: six columns walk as one part-empty 8-lane block.
        let plan = LanePlan::from_costs(100, [Some(260), Some(230)]);
        assert_eq!(walks(plan, params.len()), [8]);
        let mut tangent_lanes = vec![0.0; tangent_scratch_len(&expr, plan.widest())];
        let mut seed_lanes = Vec::new();
        let mut got = vec![f64::NAN; params.len() * n_out];
        let mut primal = expr.eval_primal(&mut tape, 0.0, &y, &[], &inputs);
        unit_param_columns(
            &mut primal,
            plan,
            &params,
            &mut dp,
            &mut tangent_lanes,
            &mut seed_lanes,
            n_out,
            &mut got,
        );
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want));
    }

    /// Assert the first `n_columns` parameter columns of `root`, walked by a plan that batches
    /// them as `widths`, are bitwise what one scalar sweep each writes.
    fn assert_planned_columns_match_scalar_sweeps(
        arena: &Arena,
        root: NodeId,
        (y, inputs): (&[f64], &[f64]),
        n_columns: usize,
        widths: &[usize],
    ) {
        let tangent = simplify_pipeline(tangent_dag(DagRef::new(arena, root), tangent_wrt_params));
        let expr = SplitCompiledExpr::compile(tangent.as_ref());
        assert!(expr.is_batchable(), "a dp tape batches");
        let n_out = expr.ir().output_len();
        let mut tape = vec![0.0; expr.scratch_len()];
        let plan = LanePlan::from_costs(100, [Some(260), Some(230)]);
        assert_eq!(walks(plan, n_columns), widths);
        let mut tangent_lanes = vec![0.0; tangent_scratch_len(&expr, plan.widest())];
        // Stale from an earlier call, as a reused workspace's buffers are.
        let mut dp = vec![f64::NAN; inputs.len()];
        let mut seed_lanes = vec![f64::NAN; 5];

        let params: Vec<ParamIdx> = (0..n_columns).map(ParamIdx::from_usize).collect();
        let mut got = vec![f64::NAN; n_columns * n_out];
        let mut primal = expr.eval_primal(&mut tape, 0.0, y, &[], inputs);
        unit_param_columns(
            &mut primal,
            plan,
            &params,
            &mut dp,
            &mut tangent_lanes,
            &mut seed_lanes,
            n_out,
            &mut got,
        );

        let mut unit = vec![0.0; inputs.len()];
        for (column, param) in got.chunks_exact(n_out).zip(&params) {
            unit.fill(0.0);
            unit[param.index()] = 1.0;
            let tangent = TangentInputs {
                dy: None,
                dp: Some(&unit),
            };
            let want = primal.eval_tangent(&tangent);
            assert_eq!(
                column.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "column of parameter {param:?} among {n_columns}"
            );
        }
    }

    #[test]
    fn parameter_columns_ignore_the_seeds_earlier_walks_and_calls_left() {
        let n_params = 11;
        let mut arena = Arena::new();
        let root = parametric_rhs(&mut arena, n_params);
        let point: (&[f64], &[f64]) = (&[0.3, -1.7], &[0.25; 11]);
        // Each narrower walk follows a wider one, whose seeds it must not read.
        assert_planned_columns_match_scalar_sweeps(&arena, root, point, 11, &[8, 4]);
        assert_planned_columns_match_scalar_sweeps(&arena, root, point, 9, &[8, 1]);
    }

    #[test]
    fn an_input_interpolants_ordinate_columns_batch_bit_for_bit() {
        // `[q * table(y0), table(y)]`, ten ordinates registered after `q` in reverse and, beside
        // `y0`, a constant.
        let n_knots = 11_usize;
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let y0 = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let q = arena.alloc(Node::InputParameter {
            name: "q".to_string(),
            index: 0,
            offset: 0,
            width: 1,
        });
        let knots: Vec<f64> = (0..n_knots).map(|i| 0.1 * i as f64).collect();
        let slots: Vec<usize> = (1..=n_knots).rev().collect();
        let mut ordinates = crate::node::input_ordinates(&slots, &slots);
        ordinates[4] = Ordinate::Constant(2.5);
        let data = crate::node::InputInterpolantData::try_new(knots, ordinates);
        let data = Box::new(data.expect("valid table"));
        let of_y0 = arena.alloc(Node::InputInterpolant1DLinear {
            data: data.clone(),
            child: y0,
        });
        let of_y = arena.alloc(Node::InputInterpolant1DLinear { data, child: y });
        let scaled = arena.alloc(Node::Mul(q, of_y0));
        let root = arena.alloc(Node::Concat(vec![scaled, of_y]));

        // One state between knots, the other past the last one.
        let inputs: Vec<f64> = (0..=n_knots).map(|i| (i as f64).sin() + 2.0).collect();
        let point: (&[f64], &[f64]) = (&[0.37, 1.4], &inputs);
        assert_planned_columns_match_scalar_sweeps(&arena, root, point, 12, &[8, 4]);
        assert_planned_columns_match_scalar_sweeps(&arena, root, point, 9, &[8, 1]);
    }

    #[test]
    fn an_expr_interpolants_value_columns_batch_bit_for_bit() {
        // `[q * table(y0), table(y)]` over eleven values: parameters registered after `q`, one
        // of them, beside `y0`, a product of two others.
        let n_knots = 11_usize;
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let y0 = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let input = |arena: &mut Arena, index: usize| {
            arena.alloc(Node::InputParameter {
                name: format!("p{index}"),
                index,
                offset: index,
                width: 1,
            })
        };
        let q = input(&mut arena, 0);
        let mut entries: Vec<NodeId> = (1..=n_knots).map(|i| input(&mut arena, i)).collect();
        entries[4] = arena.alloc(Node::Mul(entries[3], entries[5]));
        let values = arena.alloc(Node::Concat(entries));
        let knots: Vec<f64> = (0..n_knots).map(|i| 0.1 * i as f64).collect();
        let data = crate::node::ExprInterpolantData::try_new(knots).expect("valid knots");
        let data = Box::new(data);
        let of_y0 = arena.alloc(Node::ExprInterpolant1DLinear {
            data: data.clone(),
            values,
            child: y0,
        });
        let of_y = arena.alloc(Node::ExprInterpolant1DLinear {
            data,
            values,
            child: y,
        });
        let scaled = arena.alloc(Node::Mul(q, of_y0));
        let root = arena.alloc(Node::Concat(vec![scaled, of_y]));

        // One state between knots, the other past the last one.
        let inputs: Vec<f64> = (0..=n_knots).map(|i| (i as f64).sin() + 2.0).collect();
        let point: (&[f64], &[f64]) = (&[0.37, 1.4], &inputs);
        assert_planned_columns_match_scalar_sweeps(&arena, root, point, 12, &[8, 4]);
        assert_planned_columns_match_scalar_sweeps(&arena, root, point, 9, &[8, 1]);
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

    /// `tangent_wrt_states` of `root`, compiled.
    fn state_tangent(arena: &Arena, root: NodeId) -> SplitCompiledExpr {
        let tangent = simplify_pipeline(tangent_dag(DagRef::new(arena, root), tangent_wrt_states));
        SplitCompiledExpr::compile(tangent.as_ref())
    }

    #[test]
    fn state_seed_ranges_merge_the_loads_of_a_tape() {
        let mut arena = Arena::new();
        let [low, middle, high] = [(2, 5), (4, 8), (10, 12)]
            .map(|(start, end)| arena.alloc(Node::StateVector { start, end }));
        let sine = arena.alloc(Node::Sin(low));
        let square = arena.alloc(Node::Mul(middle, middle));
        let cosine = arena.alloc(Node::Cos(high));
        let root = arena.alloc(Node::Concat(vec![sine, square, cosine]));

        let ranges = state_seed_ranges(&state_tangent(&arena, root));
        assert_eq!(ranges, [2..8, 10..12]);
    }

    #[test]
    fn a_batched_walk_pays_for_transposing_the_states_it_loads() {
        let plans = |tape: &SplitCompiledExpr| {
            (
                LanePlan::new(tape, Seeding::Sparse),
                LanePlan::new(tape, Seeding::DenseStates),
            )
        };
        // A scaled field of 60 states, as an electrolyte concentration output reads them:
        // the walk is cheap, so transposing 60 seeds per lane outweighs what batching saves
        let n = 60;
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: n });
        let scale = arena.alloc(Node::Scalar(1.5));
        let field = arena.alloc(Node::Mul(scale, y));
        let tape = state_tangent(&arena, field);
        assert_eq!(state_seed_ranges(&tape), vec![0..n]);
        let (sparse, dense) = plans(&tape);
        assert!(sparse.widest() > 1, "the walk alone batches");
        assert_eq!(dense, LanePlan::SCALAR);

        // With many nonlinear terms per loaded state, batching still earns its seeds back
        let root = parametric_rhs(&mut arena, 11);
        let tape = state_tangent(&arena, root);
        assert_eq!(state_seed_ranges(&tape), vec![0..2]);
        let (sparse, dense) = plans(&tape);
        assert!(sparse.widest() > 1, "the walk batches");
        assert_eq!(dense, sparse, "two seeds per lane change nothing");
    }

    /// The lanes of each walk that `seeds` seeds take under `plan`.
    fn walks(plan: LanePlan, seeds: usize) -> Vec<usize> {
        let mut left = seeds;
        std::iter::from_fn(|| {
            let lanes = (left > 0).then(|| plan.lanes(left))?;
            left -= lanes.min(left);
            Some(lanes)
        })
        .collect()
    }

    #[test]
    fn a_wider_walk_runs_only_where_it_is_cheaper() {
        // (scalar, 8-lane, 4-lane) walk costs, then the walks for 2, 3, 5, 7, 9 and 11 seeds.
        type Case = (usize, [Option<usize>; 2], [&'static [usize]; 6]);
        let cases: [Case; 4] = [
            // Dispatch-bound: a part-empty walk beats three or more scalar ones.
            (
                100,
                [Some(260), Some(230)],
                [&[1, 1], &[4], &[8], &[8], &[8, 1], &[8, 4]],
            ),
            // Long element-wise vectors: even a full walk loses.
            (
                100,
                [Some(1000), Some(420)],
                [&[1, 1], &[1; 3], &[1; 5], &[1; 7], &[1; 9], &[1; 11]],
            ),
            // In between: only (nearly) full walks pay.
            (
                100,
                [Some(640), Some(350)],
                [&[1, 1], &[1; 3], &[4, 1], &[8], &[8, 1], &[8, 1, 1, 1]],
            ),
            // 8 lanes over the scratch budget.
            (
                100,
                [None, Some(230)],
                [&[1, 1], &[4], &[4, 1], &[4, 4], &[4, 4, 1], &[4, 4, 4]],
            ),
        ];
        for (scalar, wide, plans) in cases {
            let plan = LanePlan::from_costs(scalar, wide);
            for (seeds, want) in [2, 3, 5, 7, 9, 11].into_iter().zip(plans) {
                assert_eq!(
                    walks(plan, seeds),
                    want,
                    "{seeds} seeds at costs {scalar}, {wide:?}"
                );
            }
            let lanes: Vec<usize> = (1..=20).map(|seeds| plan.lanes(seeds)).collect();
            assert!(
                lanes.is_sorted(),
                "lanes must not shrink with more seeds: {lanes:?}"
            );
        }
    }
}
