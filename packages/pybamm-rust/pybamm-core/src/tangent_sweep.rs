//! Tangent sweeps: a tangent tape, the plan for walking it, and every walk that seeds it.
//!
//! A [`TangentSweep`] walks any set of seed directions, as many at once as its plan says pays,
//! and hands each direction's tangent back bitwise what a scalar sweep of it writes.

use std::ops::Range;
use std::sync::Arc;

use crate::eval::{PrimalCache, SplitCompiledExpr, TangentInputs};
use crate::ir::Instruction;
use crate::tangent::Wrt;
use crate::tangent_batch::{MAX_LANES, SUPPORTED_LANES, seed_loads, tangent_scratch_len};

/// Scratch ceiling for one batched tangent region.
const LANE_SCRATCH_BUDGET: usize = 32 << 20;

/// What transposing one state of a dense direction into one lane costs, in [`walk_costs`]'
/// units (fitted on Apple M4).
const SEED_TRANSPOSE: usize = 3;

/// How a caller seeds each walk of a tangent tape, which decides what batching costs it.
#[derive(Debug, Clone, Copy)]
pub enum Seeding {
    /// Unit seeds, such as colour columns or unit parameters, which a scalar walk writes too,
    /// so a batched walk pays no more to seed: [`SweepAt::walk_units`].
    Units,
    /// Dense state directions, which a scalar walk reads in place but a batched one must
    /// transpose into lanes, charged once per lane for each state the tape loads:
    /// [`SweepAt::walk_directions`].
    Directions,
}

/// A split tangent tape and how its walks batch.
///
/// Walks any set of seed directions, as many at once as pays. Per-lane arithmetic is
/// width-independent, so how the walks split moves no bits, only time.
#[derive(Debug)]
pub struct TangentSweep {
    tape: Arc<SplitCompiledExpr>,
    /// Whether the tape's seeds stand for states or parameters, as its loads say.
    wrt: Wrt,
    plan: LanePlan,
    /// The state ranges the tape loads, ascending and merged: the only seeds a batched
    /// [`SweepAt::walk_directions`] transposes.
    loaded: Box<[Range<usize>]>,
}

impl TangentSweep {
    /// Walks of `tape` planned for `seeding`.
    ///
    /// # Panics
    /// If `tape` loads both state and parameter seeds, which no one seed vector serves.
    pub fn new(tape: Arc<SplitCompiledExpr>, seeding: Seeding) -> Self {
        Self::planned(tape, |tape, loaded| LanePlan::new(tape, seeding, loaded))
    }

    /// Walks of `tape` that carry 8 directions while at least `eight_from` are left, else 4
    /// while at least `four_from` are, else one, wherever the tape batches; `None` never walks
    /// that wide. For comparing how walks split.
    ///
    /// # Panics
    /// As [`Self::new`] does.
    // Integration tests force every walk plan, including those the cost model skips.
    #[doc(hidden)]
    pub fn with_lanes(
        tape: Arc<SplitCompiledExpr>,
        eight_from: Option<usize>,
        four_from: Option<usize>,
    ) -> Self {
        Self::planned(tape, |tape, _| {
            LanePlan::from_min_seeds(tape, [eight_from, four_from])
        })
    }

    /// Walks of `tape` by the plan `plan` makes from it and the state ranges it loads.
    fn planned(
        tape: Arc<SplitCompiledExpr>,
        plan: impl FnOnce(&SplitCompiledExpr, &[Range<usize>]) -> LanePlan,
    ) -> Self {
        let wrt = match seed_loads(&tape.ir().instructions()[tape.split_info().primal_end..]) {
            (true, true) => {
                panic!("a tape loading state and parameter seeds has no one seed space")
            },
            (false, true) => Wrt::Params,
            // A tape that loads no seed reads none, so either seed space serves.
            _ => Wrt::States,
        };
        let loaded = state_seed_ranges(&tape);
        Self {
            plan: plan(&tape, &loaded),
            tape,
            wrt,
            loaded: loaded.into(),
        }
    }

    /// The tape every walk runs.
    #[inline]
    pub const fn tape(&self) -> &Arc<SplitCompiledExpr> {
        &self.tape
    }

    /// Lanes the first walk over `seeds` directions carries: 1, or a batched width.
    #[inline]
    pub fn lanes(&self, seeds: usize) -> usize {
        self.plan.lanes(seeds)
    }

    /// The most lanes any walk carries.
    #[inline]
    pub fn widest(&self) -> usize {
        self.plan.widest()
    }

    /// The tangent along `seed` at `(t, y)`, both sections in one walk.
    ///
    /// `seed` spans the tape's seed space: states, or parameters by registration index.
    ///
    /// # Panics
    /// If `scratch` is shorter than the tape's [`scratch_len`](SplitCompiledExpr::scratch_len).
    pub fn eval_along<'s>(
        &self,
        scratch: &'s mut [f64],
        t: f64,
        y: &[f64],
        y_dot: &[f64],
        inputs: &[f64],
        seed: &[f64],
    ) -> &'s [f64] {
        let tangent = TangentInputs::along(self.wrt, seed);
        self.tape
            .eval_with_tangent(scratch, t, y, y_dot, inputs, &tangent)
    }

    /// Run the primal pass at `(t, y)` into `scratch`, returning the walks that share it.
    ///
    /// # Panics
    /// If `scratch` is shorter than the tape's [`scratch_len`](SplitCompiledExpr::scratch_len).
    pub fn at<'a>(
        &'a self,
        scratch: &'a mut [f64],
        t: f64,
        y: &[f64],
        y_dot: &[f64],
        inputs: &[f64],
    ) -> SweepAt<'a> {
        SweepAt {
            sweep: self,
            primal: self.tape.eval_primal(scratch, t, y, y_dot, inputs),
        }
    }

    /// Lanes the next walk carries with `left` directions to go.
    fn width(&self, left: usize, scalar: bool) -> usize {
        if scalar { 1 } else { self.plan.lanes(left) }
    }

    /// One walk `width` lanes wide over lane-minor `seeds`, growing `tangent` to fit it.
    fn run<'t>(
        &self,
        primal: &PrimalCache<'_>,
        width: usize,
        tangent: &'t mut Vec<f64>,
        seeds: &[f64],
    ) -> &'t [f64] {
        let len = tangent_scratch_len(&self.tape, width);
        if tangent.len() < len {
            tangent.resize(len, 0.0);
        }
        primal.eval_tangent_batch(width, tangent, seeds)
    }

    /// One past the highest state the tape loads.
    fn loaded_end(&self) -> usize {
        self.loaded.last().map_or(0, |range| range.end)
    }
}

/// A [`TangentSweep`] whose primal pass has run at one point, walking seed directions there.
#[derive(Debug)]
pub struct SweepAt<'a> {
    sweep: &'a TangentSweep,
    primal: PrimalCache<'a>,
}

impl SweepAt<'_> {
    /// Walk `n` unit directions, direction `i` seeding 1 at each index `seeds(i)` yields, and
    /// hand each tangent to `take` with its direction, in order.
    ///
    /// `seeds(i)` runs once to set direction `i`'s seeds and again to clear them, so it must
    /// yield the same indices both times. `seed` spans the tape's seed space; it is zeroed here,
    /// and left zero.
    pub fn walk_units<I: IntoIterator<Item = usize>>(
        &mut self,
        lanes: &mut SweepLanes,
        seed: &mut [f64],
        n: usize,
        seeds: impl Fn(usize) -> I,
        mut take: impl FnMut(usize, Lane<'_>),
    ) {
        let Self { sweep, primal } = self;
        let SweepLanes {
            tangent,
            seeds: seed_lanes,
            scalar,
        } = lanes;
        // `seed` is zeroed once and `seed_lanes` once per lane width, and a walk clears the seeds
        // it set: zeroing per walk would cost the square of the direction count.
        seed.fill(0.0);
        let mut zeroed_for = 0;
        let mut k = 0;
        while k < n {
            let width = sweep.width(n - k, *scalar);
            if width == 1 {
                for index in seeds(k) {
                    seed[index] = 1.0;
                }
                let tangent = primal.eval_tangent(&TangentInputs::along(sweep.wrt, seed));
                take(k, Lane::scalar(tangent));
                for index in seeds(k) {
                    seed[index] = 0.0;
                }
                k += 1;
                continue;
            }
            if zeroed_for != width {
                seed_lanes.clear();
                seed_lanes.resize(seed.len() * width, 0.0);
                zeroed_for = width;
            }
            // Surplus lanes of a part-empty walk keep zero seeds, and nothing reads them.
            let carried = width.min(n - k);
            for lane in 0..carried {
                for index in seeds(k + lane) {
                    seed_lanes[index * width + lane] = 1.0;
                }
            }
            let values = sweep.run(primal, width, tangent, seed_lanes);
            for lane in 0..carried {
                take(k + lane, Lane::of(values, width, lane));
            }
            for lane in 0..carried {
                for index in seeds(k + lane) {
                    seed_lanes[index * width + lane] = 0.0;
                }
            }
            k += carried;
        }
    }

    /// Walk each state direction `directions` yields, indexed like `y`, and hand its tangent to
    /// `take` with the payload it came with, in order.
    ///
    /// Stops early if `directions` yields fewer than it reports.
    ///
    /// # Panics
    /// If the tape loads parameter seeds, or a direction stops short of a state the tape loads.
    pub fn walk_directions<'d, T>(
        &mut self,
        lanes: &mut SweepLanes,
        mut directions: impl ExactSizeIterator<Item = (&'d [f64], T)>,
        mut take: impl FnMut(T, Lane<'_>),
    ) {
        let Self { sweep, primal } = self;
        assert!(
            matches!(sweep.wrt, Wrt::States),
            "a dense direction seeds states, but this tape loads parameter seeds"
        );
        let SweepLanes {
            tangent,
            seeds,
            scalar,
        } = lanes;
        let mut left = directions.len();
        while left > 0 {
            let width = sweep.width(left, *scalar);
            if width == 1 {
                let Some((direction, payload)) = directions.next() else {
                    return;
                };
                let tangent = primal.eval_tangent(&TangentInputs::along(sweep.wrt, direction));
                take(payload, Lane::scalar(tangent));
                left -= 1;
                continue;
            }
            let mut carried_directions: [&[f64]; MAX_LANES] = [&[]; MAX_LANES];
            let mut payloads: [Option<T>; MAX_LANES] = std::array::from_fn(|_| None);
            let mut carried = 0;
            for (direction, payload) in directions.by_ref().take(width.min(left)) {
                carried_directions[carried] = direction;
                payloads[carried] = Some(payload);
                carried += 1;
            }
            if carried == 0 {
                return;
            }
            // Every seed the walk reads is written, so stale ones need no zeroing; a part-empty
            // walk's surplus lanes get zero seeds, and nothing reads them.
            let len = sweep.loaded_end() * width;
            if seeds.len() < len {
                seeds.resize(len, 0.0);
            }
            for state in sweep.loaded.iter().flat_map(Range::clone) {
                let (written, surplus) =
                    seeds[state * width..(state + 1) * width].split_at_mut(carried);
                for (seed, direction) in written.iter_mut().zip(&carried_directions) {
                    *seed = direction[state];
                }
                surplus.fill(0.0);
            }
            let values = sweep.run(primal, width, tangent, seeds);
            for (lane, payload) in payloads.iter_mut().take(carried).enumerate() {
                let payload = payload.take().expect("every carried lane has a payload");
                take(payload, Lane::of(values, width, lane));
            }
            left -= carried;
        }
    }
}

/// Lane-minor buffers for [`TangentSweep`] walks, grown to fit each walk.
///
/// Sweeps that never walk at once can share one: no walk reads a value an earlier one left.
#[derive(Debug, Default)]
pub struct SweepLanes {
    /// Lane-minor tangent region.
    tangent: Vec<f64>,
    /// Lane-minor seeds.
    seeds: Vec<f64>,
    /// Whether every walk carries one direction, for comparing against batched walks.
    scalar: bool,
}

impl SweepLanes {
    /// Buffers that walk every direction alone, as the scalar path does.
    #[cfg(test)]
    pub(crate) fn scalar() -> Self {
        Self {
            scalar: true,
            ..Self::default()
        }
    }

    /// Overwrite every buffer with `value`, as an unwound walk could leave them.
    #[cfg(test)]
    pub(crate) fn poison(&mut self, value: f64) {
        crate::test_support::poison_grown(&mut self.tangent, value);
        crate::test_support::poison_grown(&mut self.seeds, value);
    }
}

/// One direction's tangent: a lane of a walk's lane-minor result.
#[derive(Debug, Clone, Copy)]
pub struct Lane<'r> {
    values: &'r [f64],
    /// Lanes the walk carried, the distance between one component and the next.
    stride: usize,
    /// This lane's position among them.
    offset: usize,
}

impl<'r> Lane<'r> {
    const fn scalar(values: &'r [f64]) -> Self {
        Self::of(values, 1, 0)
    }

    const fn of(values: &'r [f64], stride: usize, offset: usize) -> Self {
        Self {
            values,
            stride,
            offset,
        }
    }

    /// Components of the tangent, the tape's output length.
    const fn len(self) -> usize {
        self.values.len() / self.stride
    }

    #[inline]
    pub const fn get(self, row: usize) -> f64 {
        self.values[row * self.stride + self.offset]
    }

    /// Every component, in order.
    pub fn iter(self) -> impl ExactSizeIterator<Item = f64> + 'r {
        self.values
            .iter()
            .skip(self.offset)
            .step_by(self.stride)
            .copied()
    }

    /// Write the tangent over the front of `out`.
    ///
    /// # Panics
    /// If `out` is shorter than the tangent.
    pub fn copy_to(self, out: &mut [f64]) {
        let out = &mut out[..self.len()];
        if self.stride == 1 {
            out.copy_from_slice(self.values);
            return;
        }
        for (dst, value) in out.iter_mut().zip(self.iter()) {
            *dst = value;
        }
    }

    /// Add the tangent into the front of `out`, component by component.
    ///
    /// # Panics
    /// If `out` is shorter than the tangent.
    pub fn add_to(self, out: &mut [f64]) {
        for (dst, term) in out[..self.len()].iter_mut().zip(self.iter()) {
            *dst += term;
        }
    }
}

/// How many lanes each walk of one tangent tape carries, chosen once from the tape's shape
/// and how it is seeded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LanePlan {
    /// Per [`SUPPORTED_LANES`] entry, the fewest seeds left at which a walk that wide pays.
    min_seeds: [Option<usize>; 2],
}

impl LanePlan {
    /// One scalar walk per seed.
    const SCALAR: Self = Self {
        min_seeds: [None; 2],
    };

    /// The cheapest plan for walking `expr`, which loads the states in `loaded`, seeded by
    /// `seeding`, by [`walk_costs`] and [`SEED_TRANSPOSE`]; scalar when `expr` is not batchable.
    fn new(expr: &SplitCompiledExpr, seeding: Seeding, loaded: &[Range<usize>]) -> Self {
        if !expr.is_batchable() {
            return Self::SCALAR;
        }
        // What seeding costs a batched walk per lane, beyond what a scalar walk pays
        let per_lane = match seeding {
            Seeding::Units => 0,
            Seeding::Directions => {
                SEED_TRANSPOSE * loaded.iter().map(ExactSizeIterator::len).sum::<usize>()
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

    /// The plan `min_seeds` sets out where `expr` batches; scalar where it does not.
    const fn from_min_seeds(expr: &SplitCompiledExpr, min_seeds: [Option<usize>; 2]) -> Self {
        if expr.is_batchable() {
            Self { min_seeds }
        } else {
            Self::SCALAR
        }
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
    /// Never fewer than for fewer seeds.
    fn lanes(self, seeds: usize) -> usize {
        self.width_index(seeds).map_or(1, |i| SUPPORTED_LANES[i])
    }

    /// The most lanes any walk carries.
    fn widest(self) -> usize {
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
fn state_seed_ranges(expr: &SplitCompiledExpr) -> Vec<Range<usize>> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::{Arena, DagRef, NodeId};
    use crate::derivation::ValidatedRoots;
    use crate::node::{Node, Ordinate};
    use crate::params::ParamIdx;
    use crate::tangent::{Wrt, tangent_wrt};
    use crate::tangent_batch::tests::parametric_rhs;
    use crate::test_support::bits;

    /// `root`'s split tangent tape with respect to `wrt`, as a model compiles one.
    fn tangent_tape(arena: &Arena, root: NodeId, wrt: Wrt) -> Arc<SplitCompiledExpr> {
        let simplified = ValidatedRoots::new(arena, &[root])
            .expect("a valid root")
            .simplify();
        Arc::new(simplified.root(0).split_tangent_tape(wrt))
    }

    /// Dispatch-bound costs, so walks batch from three seeds up: 2, 3, 5, 9 and 11 seeds walk
    /// as `[1, 1]`, `[4]`, `[8]`, `[8, 1]` and `[8, 4]`.
    fn dispatch_bound() -> LanePlan {
        LanePlan::from_costs(100, [Some(260), Some(230)])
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

    /// Assert `params`' columns of `root`, walked by [`dispatch_bound`] as `widths` on buffers
    /// an earlier call left dirty, are bitwise one scalar sweep each.
    fn assert_parameter_columns_match_scalar_sweeps(
        arena: &Arena,
        root: NodeId,
        (y, inputs): (&[f64], &[f64]),
        params: &[ParamIdx],
        widths: &[usize],
    ) {
        let tape = tangent_tape(arena, root, Wrt::Params);
        assert!(tape.is_batchable(), "a dp tape batches");
        let sweep = TangentSweep::planned(Arc::clone(&tape), |_, _| dispatch_bound());
        assert_eq!(walks(sweep.plan, params.len()), widths);
        let n_out = tape.ir().output_len();
        let mut scratch = vec![0.0; tape.scratch_len()];
        let mut seed = vec![f64::NAN; inputs.len()];
        let mut lanes = SweepLanes::default();
        lanes.poison(f64::NAN);

        let mut got = vec![f64::NAN; params.len() * n_out];
        sweep.at(&mut scratch, 0.0, y, &[], inputs).walk_units(
            &mut lanes,
            &mut seed,
            params.len(),
            |k| [params[k].index()],
            |k, column| column.copy_to(&mut got[k * n_out..]),
        );

        let mut unit = vec![0.0; inputs.len()];
        let mut primal = tape.eval_primal(&mut scratch, 0.0, y, &[], inputs);
        for (column, param) in got.chunks_exact(n_out).zip(params) {
            unit.fill(0.0);
            unit[param.index()] = 1.0;
            let want = primal.eval_tangent(&TangentInputs::along(Wrt::Params, &unit));
            assert_eq!(
                bits(column),
                bits(want),
                "column of parameter {param:?} among {}",
                params.len()
            );
        }
    }

    fn first_params(n: usize) -> Vec<ParamIdx> {
        (0..n).map(ParamIdx::from_usize).collect()
    }

    #[test]
    fn parameter_columns_match_scalar_sweeps_however_the_walks_split() {
        let mut arena = Arena::new();
        let root = parametric_rhs(&mut arena, 11);
        // Distinct parameters, so no two columns agree and a misrouted lane shows.
        let inputs: Vec<f64> = (0..11).map(|i| 0.1 * f64::from(i)).collect();
        let point: (&[f64], &[f64]) = (&[0.3, -1.7], &inputs);
        // Every second parameter, out of order, as sensitivity columns can be.
        let scattered: Vec<ParamIdx> = (0..11_u32).rev().step_by(2).map(ParamIdx::new).collect();
        assert_parameter_columns_match_scalar_sweeps(&arena, root, point, &scattered, &[8]);
        // Each narrower walk follows a wider one, whose seeds it must not read.
        let all = first_params(11);
        assert_parameter_columns_match_scalar_sweeps(&arena, root, point, &all, &[8, 4]);
        let nine = first_params(9);
        assert_parameter_columns_match_scalar_sweeps(&arena, root, point, &nine, &[8, 1]);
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
        let (twelve, nine) = (first_params(12), first_params(9));
        assert_parameter_columns_match_scalar_sweeps(&arena, root, point, &twelve, &[8, 4]);
        assert_parameter_columns_match_scalar_sweeps(&arena, root, point, &nine, &[8, 1]);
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
        let (twelve, nine) = (first_params(12), first_params(9));
        assert_parameter_columns_match_scalar_sweeps(&arena, root, point, &twelve, &[8, 4]);
        assert_parameter_columns_match_scalar_sweeps(&arena, root, point, &nine, &[8, 1]);
    }

    #[test]
    fn state_directions_match_scalar_sweeps_however_the_walks_split() {
        let mut arena = Arena::new();
        let root = parametric_rhs(&mut arena, 11);
        let tape = tangent_tape(&arena, root, Wrt::States);
        let sweep = TangentSweep::planned(Arc::clone(&tape), |_, _| dispatch_bound());
        // Two states past the two the tape loads, whose seeds go untransposed.
        let y = [0.3, -1.7, 0.9, 1.1];
        let inputs: Vec<f64> = (0..11).map(|i| 0.1 * f64::from(i)).collect();
        let n_out = tape.ir().output_len();
        let mut scratch = vec![0.0; tape.scratch_len()];
        let mut lanes = SweepLanes::default();
        for n_directions in [2, 3, 9, 11] {
            let directions: Vec<f64> = (0..n_directions * y.len())
                .map(|i| ((i * 37) % 23) as f64 / 23.0 - 0.4)
                .collect();
            lanes.poison(f64::NAN);
            let mut got = vec![f64::NAN; n_directions * n_out];
            let pairs = directions
                .chunks_exact(y.len())
                .zip(got.chunks_exact_mut(n_out));
            sweep
                .at(&mut scratch, 0.0, &y, &[], &inputs)
                .walk_directions(&mut lanes, pairs, |out, tangent| tangent.copy_to(out));

            let mut primal = tape.eval_primal(&mut scratch, 0.0, &y, &[], &inputs);
            for (direction, column) in directions
                .chunks_exact(y.len())
                .zip(got.chunks_exact(n_out))
            {
                let want = primal.eval_tangent(&TangentInputs::along(Wrt::States, direction));
                assert_eq!(bits(column), bits(want), "{n_directions} directions");
            }
        }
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

        let ranges = state_seed_ranges(&tangent_tape(&arena, root, Wrt::States));
        assert_eq!(ranges, [2..8, 10..12]);
    }

    #[test]
    fn a_batched_walk_pays_for_transposing_the_states_it_loads() {
        let plans = |tape: &Arc<SplitCompiledExpr>| {
            let plan = |seeding| TangentSweep::new(Arc::clone(tape), seeding).plan;
            (plan(Seeding::Units), plan(Seeding::Directions))
        };
        // A scaled field of 60 states, as an electrolyte concentration output reads them:
        // the walk is cheap, so transposing 60 seeds per lane outweighs what batching saves
        let n = 60;
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: n });
        let scale = arena.alloc(Node::Scalar(1.5));
        let field = arena.alloc(Node::Mul(scale, y));
        let tape = tangent_tape(&arena, field, Wrt::States);
        assert_eq!(state_seed_ranges(&tape), vec![0..n]);
        let (units, directions) = plans(&tape);
        assert!(units.widest() > 1, "the walk alone batches");
        assert_eq!(directions, LanePlan::SCALAR);

        // With many nonlinear terms per loaded state, batching still earns its seeds back
        let root = parametric_rhs(&mut arena, 11);
        let tape = tangent_tape(&arena, root, Wrt::States);
        assert_eq!(state_seed_ranges(&tape), vec![0..2]);
        let (units, directions) = plans(&tape);
        assert!(units.widest() > 1, "the walk batches");
        assert_eq!(directions, units, "two seeds per lane change nothing");
    }

    #[test]
    fn a_set_plan_walks_as_it_says_only_where_the_tape_batches() {
        let mut arena = Arena::new();
        let root = parametric_rhs(&mut arena, 2);
        let tape = tangent_tape(&arena, root, Wrt::States);
        let plan = LanePlan::from_min_seeds(&tape, [Some(9), Some(4)]);
        assert_eq!(walks(plan, 15), [8, 4, 1, 1, 1]);
        let by_states = tangent_wrt(&mut arena, root, Wrt::States);
        let by_params = tangent_wrt(&mut arena, root, Wrt::Params);
        let both = arena.alloc(Node::Add(by_states, by_params));
        let unbatchable = SplitCompiledExpr::compile(DagRef::new(&arena, both));
        let plan = LanePlan::from_min_seeds(&unbatchable, [Some(1), Some(1)]);
        assert_eq!(plan, LanePlan::SCALAR);
    }

    #[test]
    #[should_panic(expected = "no one seed space")]
    fn a_tape_loading_state_and_parameter_seeds_is_refused() {
        let mut arena = Arena::new();
        let root = parametric_rhs(&mut arena, 2);
        let by_states = tangent_wrt(&mut arena, root, Wrt::States);
        let by_params = tangent_wrt(&mut arena, root, Wrt::Params);
        let both = arena.alloc(Node::Add(by_states, by_params));
        let tape = Arc::new(SplitCompiledExpr::compile(DagRef::new(&arena, both)));
        let _ = TangentSweep::new(tape, Seeding::Units);
    }

    #[test]
    #[should_panic(expected = "this tape loads parameter seeds")]
    fn dense_directions_refuse_a_tape_that_loads_parameter_seeds() {
        let mut arena = Arena::new();
        let root = parametric_rhs(&mut arena, 2);
        let tape = tangent_tape(&arena, root, Wrt::Params);
        let sweep = TangentSweep::new(tape, Seeding::Directions);
        let mut scratch = vec![0.0; sweep.tape().scratch_len()];
        let none = std::iter::empty::<(&[f64], ())>();
        sweep
            .at(&mut scratch, 0.0, &[0.3, -1.7], &[], &[0.1, 0.2])
            .walk_directions(&mut SweepLanes::default(), none, |(), _| {});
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
