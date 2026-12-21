//! Evaluating one tape at many points.
//!
//! The module owns how many points each walk carries, the scratch that takes, states rebuilt
//! between solver knots and a derivative along two directions. Every result matches
//! evaluating the points one at a time, bit for bit, whatever the lane count.

use std::ops::Range;

use crate::eval::{CompiledExpr, TangentInputs};
use crate::eval_batch::BatchEvalError;
use crate::tangent::Wrt;

/// Working-set size (~1 MiB) one walk's scratch aims for.
const TARGET_BYTES: usize = 1 << 20;

/// Panic message for a batched walk refused on a tape proven to admit one.
const PROVEN_BATCHABLE: &str = "a trajectory tape holds no instruction a batched walk refuses";

/// Points one walk carries for a tape of `scratch_len` slots: as many as keep the walk's
/// scratch near [`TARGET_BYTES`], clamped to `8..=64`.
fn lanes_for(scratch_len: usize) -> usize {
    (TARGET_BYTES / scratch_len.max(1).saturating_mul(8)).clamp(8, 64)
}

/// Times, each with its state: `states` is `(n_states, ts.len())` column-major.
#[derive(Clone, Copy, Debug)]
pub struct Points<'a> {
    ts: &'a [f64],
    states: &'a [f64],
    n_states: usize,
}

impl<'a> Points<'a> {
    /// # Panics
    /// If `states` does not hold exactly `n_states` values for each time.
    pub fn new(ts: &'a [f64], states: &'a [f64], n_states: usize) -> Self {
        assert_eq!(
            states.len(),
            n_states * ts.len(),
            "a trajectory needs n_states = {n_states} values for each of {} times",
            ts.len()
        );
        Self {
            ts,
            states,
            n_states,
        }
    }

    #[inline]
    pub const fn len(self) -> usize {
        self.ts.len()
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.ts.is_empty()
    }

    /// The state at point `j`.
    fn state(self, j: usize) -> &'a [f64] {
        &self.states[j * self.n_states..(j + 1) * self.n_states]
    }

    /// The times and states of the points `range`.
    fn range(self, range: Range<usize>) -> (&'a [f64], &'a [f64]) {
        let n = self.n_states;
        (
            &self.ts[range.clone()],
            &self.states[range.start * n..range.end * n],
        )
    }
}

/// Points that each carry their own time, state and inputs, lane-minor: element `e` of point
/// `l` at `e * k + l`, where `k` is the total number of points.
#[derive(Clone, Copy, Debug)]
pub struct LanePoints<'a> {
    pub(crate) ts: &'a [f64],
    pub(crate) states: &'a [f64],
    n_states: usize,
    pub(crate) inputs: &'a [f64],
    input_width: usize,
}

impl<'a> LanePoints<'a> {
    /// One point per time in `ts`, each with `n_states` states and `input_width` inputs.
    ///
    /// # Panics
    /// If there are no points, or `states` or `inputs` does not hold exactly that many
    /// values for each.
    pub fn new(
        ts: &'a [f64],
        states: &'a [f64],
        n_states: usize,
        inputs: &'a [f64],
        input_width: usize,
    ) -> Self {
        let k = ts.len();
        assert!(k >= 1, "lane points need at least one point");
        assert_eq!(
            states.len(),
            n_states.checked_mul(k).expect("lane state size overflow"),
            "lane points need n_states = {n_states} values for each of {k} points"
        );
        assert_eq!(
            inputs.len(),
            input_width
                .checked_mul(k)
                .expect("lane input size overflow"),
            "lane points need {input_width} inputs for each of {k} points"
        );
        Self {
            ts,
            states,
            n_states,
            inputs,
            input_width,
        }
    }

    /// Points, at least one.
    #[inline]
    pub const fn count(self) -> usize {
        self.ts.len()
    }
}

/// Why knots cannot carry cubic Hermite interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum KnotError {
    #[error("need >= 2 knots for Hermite interpolation, got {0}")]
    TooFew(usize),
    #[error("knot times must be finite and strictly increasing")]
    NotIncreasing,
}

/// Solver knots to rebuild states between by cubic Hermite interpolation: finite, strictly
/// increasing times, each with its state and that state's time derivative, both
/// `(n_states, n_knots)` column-major.
#[derive(Clone, Copy, Debug)]
pub struct HermiteKnots<'a> {
    ts: &'a [f64],
    ys: &'a [f64],
    yps: &'a [f64],
    n_states: usize,
}

impl<'a> HermiteKnots<'a> {
    /// Refuses fewer than two knots, or times that are not finite and strictly increasing.
    ///
    /// # Panics
    /// If `ys` or `yps` does not hold exactly `n_states` values for each knot.
    pub fn new(
        ts: &'a [f64],
        ys: &'a [f64],
        yps: &'a [f64],
        n_states: usize,
    ) -> Result<Self, KnotError> {
        for (name, values) in [("ys", ys), ("yps", yps)] {
            assert_eq!(
                values.len(),
                n_states * ts.len(),
                "{name} needs n_states = {n_states} values for each of {} knots",
                ts.len()
            );
        }
        if ts.len() < 2 {
            return Err(KnotError::TooFew(ts.len()));
        }
        if !ts.iter().all(|t| t.is_finite()) || !ts.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(KnotError::NotIncreasing);
        }
        Ok(Self {
            ts,
            ys,
            yps,
            n_states,
        })
    }

    /// Write rows `reads` of the state at `t` into `out`, `n_states` long, on the cubic through
    /// the knots that bracket it, or past either end, the end interval's cubic continued.
    fn write_state(self, t: f64, reads: &[Range<usize>], out: &mut [f64]) {
        let (ts, n) = (self.ts, self.n_states);
        let i = locate_interval(ts, t);
        let h = ts[i + 1] - ts[i];
        let s = (t - ts[i]) / h;
        let (s2, s3) = (s * s, s * s * s);
        // Cubic-Hermite basis; the derivative terms are scaled by the step `h`.
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        let column = |values: &'a [f64], j: usize| &values[j * n..(j + 1) * n];
        let (y0, y1) = (column(self.ys, i), column(self.ys, i + 1));
        let (yp0, yp1) = (column(self.yps, i), column(self.yps, i + 1));
        // Zipped per-range slices carry no bounds checks, so the inner loop vectorises.
        for range in reads {
            let [y0, y1, yp0, yp1] = [y0, y1, yp0, yp1].map(|column| &column[range.clone()]);
            let rows = out[range.clone()]
                .iter_mut()
                .zip(y0)
                .zip(y1)
                .zip(yp0)
                .zip(yp1);
            for ((((value, y0), y1), yp0), yp1) in rows {
                *value = h00 * y0 + h10 * h * yp0 + h01 * y1 + h11 * h * yp1;
            }
        }
    }
}

/// Bracketing interval of `x` in strictly increasing `ts` (at least two), clamped to
/// `[0, ts.len() - 2]`.
fn locate_interval(ts: &[f64], x: f64) -> usize {
    if x <= ts[0] {
        return 0;
    }
    ts[1..ts.len() - 1].partition_point(|&t| t <= x)
}

/// Read ranges at most this many rows apart are rebuilt as one: rebuilding a short gap costs
/// less than restarting the loop.
const MAX_REBUILT_GAP: usize = 4;

/// The state rows to rebuild for `expr`: the ranges it reads, joined across gaps of at most
/// [`MAX_REBUILT_GAP`] rows. The rest are never read.
fn rebuilt_rows(expr: &CompiledExpr) -> Vec<Range<usize>> {
    let mut rows: Vec<Range<usize>> = Vec::new();
    for read in crate::adjoint::merged_state_reads(expr.ir()) {
        match rows.last_mut() {
            Some(last) if read.start - last.end <= MAX_REBUILT_GAP => last.end = read.end,
            _ => rows.push(read),
        }
    }
    rows
}

/// Working space for this module's evaluations, each buffer grown to the most it has needed;
/// concurrent evaluations need one each.
#[derive(Debug, Default)]
pub struct TrajectoryScratch {
    /// One point's tape scratch, for the tangent tapes.
    point: Vec<f64>,
    /// One walk's tape scratch, scaled by its lane count.
    walk: Vec<f64>,
    /// One walk's rebuilt states, `(n_states, k)` column-major.
    rebuilt: Vec<f64>,
}

#[cfg(test)]
impl TrajectoryScratch {
    /// Overwrite every buffer with `value`, as an unwound call could leave them.
    pub fn poison(&mut self, value: f64) {
        for buffer in [&mut self.point, &mut self.walk, &mut self.rebuilt] {
            crate::test_support::poison_grown(buffer, value);
        }
    }
}

/// The front `len` values of `buffer`, grown first when it is shorter.
fn grown(buffer: &mut Vec<f64>, len: usize) -> &mut [f64] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

/// A primal tape that walks several points at once: nowhere does it read `y_dot` or load a
/// tangent.
#[derive(Clone, Copy, Debug)]
pub struct TrajectoryTape<'e> {
    expr: &'e CompiledExpr,
}

impl<'e> TrajectoryTape<'e> {
    /// `expr`, refused if any instruction on it, in a branch block or not, refuses a batched
    /// walk.
    pub fn new(expr: &'e CompiledExpr) -> Result<Self, BatchEvalError> {
        expr.batch_widths()?;
        Ok(Self { expr })
    }

    /// Points each walk carries.
    #[inline]
    pub fn lanes(self) -> usize {
        lanes_for(self.expr.scratch_len())
    }

    /// Evaluate at every point into `out`, `(output_len, points.len())` column-major.
    ///
    /// # Panics
    /// If `out` does not hold `output_len` values for each point, or `inputs` is narrower than
    /// the tape reads.
    pub fn eval(
        self,
        scratch: &mut TrajectoryScratch,
        points: Points<'_>,
        inputs: &[f64],
        out: &mut [f64],
    ) {
        let n_states = points.n_states;
        self.walk(&mut scratch.walk, points.len(), out, |walk, range| {
            let (ts, states) = points.range(range);
            self.expr
                .eval_batch(walk, ts.len(), ts, states, n_states, inputs)
        });
    }

    /// Rebuild the state at each time of `query` from `knots`, then evaluate there, into `out`,
    /// `(output_len, query.len())` column-major.
    ///
    /// # Panics
    /// As [`eval`](Self::eval).
    pub fn eval_hermite(
        self,
        scratch: &mut TrajectoryScratch,
        query: &[f64],
        knots: HermiteKnots<'_>,
        inputs: &[f64],
        out: &mut [f64],
    ) {
        let TrajectoryScratch { walk, rebuilt, .. } = scratch;
        let n = knots.n_states;
        let reads = rebuilt_rows(self.expr);
        let rebuilt = grown(rebuilt, n * self.lanes().min(query.len()));
        self.walk(walk, query.len(), out, |walk, range| {
            let ts = &query[range];
            let states = &mut rebuilt[..n * ts.len()];
            for (j, &t) in ts.iter().enumerate() {
                knots.write_state(t, &reads, &mut states[j * n..(j + 1) * n]);
            }
            self.expr.eval_batch(walk, ts.len(), ts, states, n, inputs)
        });
    }

    /// Evaluate points with independent inputs, writing the root lane-minor into
    /// the front of `out`. Each walk needs at most [`Self::lanes`] points of scratch.
    ///
    /// # Panics
    /// If the tape reads more states or inputs than a point provides, or `out`
    /// holds fewer than `output_len * points.count()` values.
    pub fn eval_lanes(
        self,
        scratch: &mut TrajectoryScratch,
        points: LanePoints<'_>,
        out: &mut [f64],
    ) {
        let widths = self.expr.batch_widths().expect(PROVEN_BATCHABLE);
        let count = points.count();
        assert!(
            points.n_states >= widths.states,
            "fewer states than the tape reads"
        );
        assert!(
            points.input_width >= widths.inputs,
            "fewer inputs than the tape reads, including branches no point takes"
        );
        let size = self
            .expr
            .output_len()
            .checked_mul(count)
            .expect("lane output size overflow");
        let dst = &mut out[..size];
        let per_walk = self.lanes().min(count);
        let walk = grown(&mut scratch.walk, self.expr.scratch_len() * per_walk);
        for start in (0..count).step_by(per_walk) {
            let range = start..(start + per_walk).min(count);
            let values = self
                .expr
                .eval_lanes(walk, points, range.clone())
                .expect(PROVEN_BATCHABLE);
            if per_walk == count {
                dst.copy_from_slice(values);
                return;
            }
            for (row, values) in dst
                .chunks_exact_mut(count)
                .zip(values.chunks_exact(range.len()))
            {
                row[range.clone()].copy_from_slice(values);
            }
        }
    }

    /// Walk points `0..n_points` [`lanes`](Self::lanes) at a time, gathering each point's
    /// values into `out` point-major.
    ///
    /// `evaluate(scratch, range)` evaluates the points `range` in `scratch`, grown from
    /// `buffer`, returning the tape's root lane-minor.
    fn walk(
        self,
        buffer: &mut Vec<f64>,
        n_points: usize,
        out: &mut [f64],
        mut evaluate: impl FnMut(&mut [f64], Range<usize>) -> Result<&[f64], BatchEvalError>,
    ) {
        let output_len = self.expr.output_len();
        assert_eq!(
            out.len(),
            output_len * n_points,
            "out needs output_len = {output_len} values for each of {n_points} points"
        );
        let per_walk = self.lanes();
        let scratch = grown(buffer, self.expr.scratch_len() * per_walk.min(n_points));
        for start in (0..n_points).step_by(per_walk) {
            let range = start..(start + per_walk).min(n_points);
            let k = range.len();
            let root = evaluate(scratch, range.clone()).expect(PROVEN_BATCHABLE);
            let dst = &mut out[range.start * output_len..range.end * output_len];
            // Lane-minor `root[e * k + l]` (element `e`, lane `l`) into point-major `dst`.
            for l in 0..k {
                for (e, o) in dst[l * output_len..(l + 1) * output_len]
                    .iter_mut()
                    .enumerate()
                {
                    *o = root[e * k + l];
                }
            }
        }
    }
}

/// A tape's forward-mode derivative along a state direction, plus an input direction when one
/// is given: `df/dy · v_y + df/dp · v_p`.
#[derive(Clone, Copy, Debug)]
pub struct Jvp<'a> {
    /// The tape's tangent tape along the states.
    states: &'a CompiledExpr,
    /// Its tangent tape along the inputs, with the direction, indexed by registration.
    inputs: Option<(&'a CompiledExpr, &'a [f64])>,
}

impl<'a> Jvp<'a> {
    /// The derivative by `states`, a tangent tape along the states, plus, when given, by a
    /// tangent tape along the inputs with its direction.
    pub const fn new(
        states: &'a CompiledExpr,
        inputs: Option<(&'a CompiledExpr, &'a [f64])>,
    ) -> Self {
        Self { states, inputs }
    }

    /// The derivative at `(t, y)` along `vy` into `out`, which holds `output_len` values.
    ///
    /// # Panics
    /// If `out` is not `output_len` long, or `y`, `vy` or `inputs` is narrower than the tapes
    /// read.
    pub fn at(
        self,
        scratch: &mut TrajectoryScratch,
        t: f64,
        y: &[f64],
        inputs: &[f64],
        vy: &[f64],
        out: &mut [f64],
    ) {
        let scratch_len = self
            .inputs
            .map_or(0, |(tape, _)| tape.scratch_len())
            .max(self.states.scratch_len());
        let tape = grown(&mut scratch.point, scratch_len);
        let along_y = TangentInputs::along(Wrt::States, vy);
        out.copy_from_slice(
            self.states
                .eval_with_tangent(tape, t, y, &[], inputs, &along_y),
        );
        if let Some((inputs_tape, vp)) = self.inputs {
            let along_p = TangentInputs::along(Wrt::Params, vp);
            let along_p = inputs_tape.eval_with_tangent(tape, t, y, &[], inputs, &along_p);
            for (o, c) in out.iter_mut().zip(along_p) {
                *o += *c;
            }
        }
    }

    /// The derivative at every point, each along its own column of `vy`, `(n_states, n)`
    /// column-major, into `out`, `(output_len, n)` column-major.
    ///
    /// # Panics
    /// If `vy` is not shaped as the points' states, or as [`at`](Self::at).
    pub fn along(
        self,
        scratch: &mut TrajectoryScratch,
        points: Points<'_>,
        vy: &[f64],
        inputs: &[f64],
        out: &mut [f64],
    ) {
        let vy = Points::new(points.ts, vy, points.n_states);
        let output_len = self.states.output_len();
        assert_eq!(
            out.len(),
            output_len * points.len(),
            "out needs output_len = {output_len} values for each of {} points",
            points.len()
        );
        for (j, &t) in points.ts.iter().enumerate() {
            let dst = &mut out[j * output_len..(j + 1) * output_len];
            self.at(scratch, t, points.state(j), inputs, vy.state(j), dst);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::{Arena, DagRef, NodeId};
    use crate::node::Node;
    use crate::test_support::{bits, simplified};

    /// `[y0 * y1 + p0 + t, sin(y1)]` over two states and one input.
    fn build_pair(arena: &mut Arena) -> NodeId {
        let y0 = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let y1 = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let p0 = arena.alloc(Node::InputParameter {
            name: "p0".to_string(),
            index: 0,
            offset: 0,
            width: 1,
        });
        let time = arena.alloc(Node::Time);
        let product = arena.alloc(Node::Mul(y0, y1));
        let shifted = arena.alloc(Node::Add(product, p0));
        let first = arena.alloc(Node::Add(shifted, time));
        let second = arena.alloc(Node::Sin(y1));
        arena.alloc(Node::Concat(vec![first, second]))
    }

    /// The pair compiled, and its tangent tapes along the states and the input.
    fn pair_tapes() -> (CompiledExpr, CompiledExpr, CompiledExpr) {
        let mut arena = Arena::new();
        let root = build_pair(&mut arena);
        let roots = simplified(&arena, &[root]);
        let root = roots.root(0);
        (
            root.primal(),
            root.tangent_tape(Wrt::States),
            root.tangent_tape(Wrt::Params),
        )
    }

    /// `n` points with distinct times and states, two states each.
    fn points_data(n: usize) -> (Vec<f64>, Vec<f64>) {
        let ts = (0..n).map(|j| 0.25 * j as f64).collect();
        let states = (0..2 * n).map(|i| 0.5 + 0.125 * i as f64).collect();
        (ts, states)
    }

    /// `expr` at each point in turn, point-major.
    fn per_point(expr: &CompiledExpr, ts: &[f64], states: &[f64], inputs: &[f64]) -> Vec<f64> {
        let mut scratch = vec![0.0; expr.scratch_len()];
        let n = states.len() / ts.len().max(1);
        ts.iter()
            .enumerate()
            .flat_map(|(j, &t)| {
                expr.eval(&mut scratch, t, &states[j * n..(j + 1) * n], &[], inputs)
                    .to_vec()
            })
            .collect()
    }

    #[test]
    fn lanes_keep_a_walk_near_its_target_and_within_bounds() {
        assert_eq!(lanes_for(0), 64);
        assert_eq!(lanes_for(1), 64);
        assert_eq!(lanes_for(TARGET_BYTES / (8 * 32)), 32);
        assert_eq!(lanes_for(usize::MAX), 8);
    }

    #[test]
    fn walks_cover_every_point_once_in_order() {
        // Point counts on, inside and across walk boundaries.
        let (primal, _, _) = pair_tapes();
        let tape = TrajectoryTape::new(&primal).expect("a primal tape walks in lanes");
        let per_walk = tape.lanes();
        let inputs = [7.0];
        for n_points in [0, 1, per_walk - 1, per_walk, per_walk + 1, 3 * per_walk + 5] {
            let (ts, states) = points_data(n_points);
            let mut out = vec![f64::NAN; primal.output_len() * n_points];
            let points = Points::new(&ts, &states, 2);
            tape.eval(&mut TrajectoryScratch::default(), points, &inputs, &mut out);
            assert_eq!(
                bits(&out),
                bits(&per_point(&primal, &ts, &states, &inputs)),
                "n_points = {n_points}"
            );
        }
    }

    /// One of the module's evaluations, writing into its output.
    type Evaluation<'a> = dyn Fn(&mut TrajectoryScratch, &mut [f64]) + 'a;

    #[test]
    fn no_evaluation_reads_what_its_scratch_held() {
        // Each evaluation from fresh scratch, then from scratch poisoned as an unwound call leaves it.
        let (primal, along_y, along_p) = pair_tapes();
        let tape = TrajectoryTape::new(&primal).expect("a primal tape walks in lanes");
        let (ts, states) = points_data(70);
        let points = Points::new(&ts, &states, 2);
        let knots = HermiteKnots::new(&ts, &states, &states, 2).expect("valid knots");
        let query: Vec<f64> = (0..70).map(|i| 0.2 * f64::from(i)).collect();
        let vy: Vec<f64> = states.iter().map(|y| 1.0 - y).collect();
        let jvp = Jvp::new(&along_y, Some((&along_p, &[3.0])));
        let evaluations: [&Evaluation<'_>; 3] = [
            &|scratch, out| tape.eval(scratch, points, &[7.0], out),
            &|scratch, out| tape.eval_hermite(scratch, &query, knots, &[7.0], out),
            &|scratch, out| jvp.along(scratch, points, &vy, &[7.0], out),
        ];
        for (index, evaluate) in evaluations.into_iter().enumerate() {
            let (mut want, mut got) = (vec![0.0; 140], vec![0.0; 140]);
            evaluate(&mut TrajectoryScratch::default(), &mut want);
            let mut scratch = TrajectoryScratch::default();
            scratch.poison(f64::NAN);
            evaluate(&mut scratch, &mut got);
            assert_eq!(bits(&got), bits(&want), "evaluation {index}");
        }
    }

    #[test]
    fn a_tape_reading_y_dot_or_a_tangent_is_refused_as_the_kernel_refuses_it() {
        let mut arena = Arena::new();
        let y_dot = arena.alloc(Node::StateVectorDot { start: 0, end: 2 });
        let reads_y_dot = CompiledExpr::new(DagRef::new(&arena, y_dot));
        let (_, along_y, along_p) = pair_tapes();
        for (expr, refusal) in [
            (&reads_y_dot, BatchEvalError::StateDotUnsupported),
            (&along_y, BatchEvalError::NonPrimalInstruction),
            (&along_p, BatchEvalError::NonPrimalInstruction),
        ] {
            assert_eq!(TrajectoryTape::new(expr).err(), Some(refusal));
            let mut scratch = vec![0.0; expr.scratch_len()];
            let kernel = expr.eval_batch(&mut scratch, 1, &[0.0], &[1.0, 2.0], 2, &[7.0]);
            assert_eq!(kernel.err(), Some(refusal));
        }
    }

    #[test]
    fn a_y_dot_read_in_a_branch_no_point_takes_still_refuses_the_tape() {
        // A fact of the tape, not of the points: a walk would skip the branch, yet one may not.
        let mut arena = Arena::new();
        let selector = arena.alloc(Node::InputParameter {
            name: "s".to_string(),
            index: 0,
            offset: 0,
            width: 1,
        });
        let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let taken = arena.alloc(Node::Sin(y));
        let y_dot = arena.alloc(Node::StateVectorDot { start: 0, end: 1 });
        let skipped = arena.alloc(Node::Exp(y_dot));
        let root = arena.alloc(Node::Conditional {
            selector,
            branches: vec![taken, skipped],
        });
        let expr = CompiledExpr::new(DagRef::new(&arena, root));
        assert_eq!(
            expr.ir().dispatch_count(),
            1,
            "the read sits in a branch block"
        );
        let mut scratch = vec![0.0; 2 * expr.scratch_len()];
        let kernel = expr.eval_batch(&mut scratch, 2, &[0.0, 1.0], &[0.5, 1.5], 1, &[1.0]);
        assert!(
            kernel.is_ok(),
            "the kernel skips a branch no lane takes: {kernel:?}"
        );
        assert_eq!(
            expr.batch_widths().err(),
            Some(BatchEvalError::StateDotUnsupported)
        );
    }

    #[test]
    #[should_panic(expected = "n_states = 2 values for each of 2 times")]
    fn points_with_states_of_the_wrong_length_are_refused() {
        // Trailing values once shifted a batched walk's lanes.
        let _ = Points::new(&[0.0, 1.0], &[3.0, 5.0, 1.0, 2.0, -4.0, 0.5], 2);
    }

    /// Point-major `values` of `k` points as lane-minor.
    fn lane_minor(values: &[f64], k: usize) -> Vec<f64> {
        let width = values.len() / k;
        (0..width)
            .flat_map(|e| (0..k).map(move |l| values[l * width + e]))
            .collect()
    }

    #[test]
    fn lane_points_with_their_own_inputs_match_each_point_bit_for_bit() {
        let (expr, _, _) = pair_tapes();
        let tape = TrajectoryTape::new(&expr).expect("a primal tape walks in lanes");
        let k = 2 * tape.lanes() + 3;
        let (ts, states) = points_data(k);
        let inputs: Vec<f64> = (0..k).map(|l| 0.3 * l as f64 - 0.4).collect();
        let want: Vec<f64> = (0..k)
            .flat_map(|l| per_point(&expr, &ts[l..=l], &states[2 * l..2 * l + 2], &inputs[l..=l]))
            .collect();
        let lane_states = lane_minor(&states, k);
        let points = LanePoints::new(&ts, &lane_states, 2, &inputs, 1);
        let mut scratch = TrajectoryScratch::default();
        let mut got = vec![f64::NAN; expr.output_len() * points.count()];
        tape.eval_lanes(&mut scratch, points, &mut got);
        assert_eq!(bits(&got), bits(&lane_minor(&want, k)));
        assert_eq!(scratch.walk.len(), tape.lanes() * expr.scratch_len());
        scratch.poison(f64::NAN);
        got.fill(f64::NAN);
        tape.eval_lanes(&mut scratch, points, &mut got);
        assert_eq!(bits(&got), bits(&lane_minor(&want, k)));
    }

    fn input_interpolant() -> CompiledExpr {
        use crate::node::{InputInterpolantData, input_ordinates};

        let mut arena = Arena::new();
        let child = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let data = Box::new(
            InputInterpolantData::try_new(
                vec![0.0, 1.0, 2.0],
                input_ordinates(&[0, 1, 2], &[3, 0, 1]),
            )
            .expect("valid table"),
        );
        let values = arena.alloc(Node::InputInterpolant1DLinear {
            data: data.clone(),
            child,
        });
        let slopes = arena.alloc(Node::InputInterpolant1DLinearDeriv { data, child });
        let root = arena.alloc(Node::Concat(vec![values, slopes]));
        CompiledExpr::new(DagRef::new(&arena, root))
    }

    #[test]
    fn each_lane_uses_its_own_input_interpolant_values_and_slopes() {
        let expr = input_interpolant();
        let tape = TrajectoryTape::new(&expr).expect("primal tape");
        let k = tape.lanes() + 1;
        let ts = vec![0.0; k];
        let states: Vec<_> = [[0.25, 1.5], [1.25, -1.0], [2.5, 1.0]]
            .into_iter()
            .cycle()
            .take(k)
            .flatten()
            .collect();
        let inputs: Vec<_> = (0..k)
            .map(|i| i as f64)
            .flat_map(|x| [x + 1.0, 4.0 - x, f64::NAN, 2.0 * x])
            .collect();
        let expected: Vec<_> = (0..k)
            .flat_map(|i| {
                per_point(
                    &expr,
                    &ts[i..=i],
                    &states[2 * i..2 * i + 2],
                    &inputs[4 * i..4 * i + 4],
                )
            })
            .collect();
        let states = lane_minor(&states, k);
        let inputs = lane_minor(&inputs, k);
        let points = LanePoints::new(&ts, &states, 2, &inputs, 4);
        let mut got = vec![f64::NAN; expected.len() + 1];
        tape.eval_lanes(&mut TrajectoryScratch::default(), points, &mut got);
        assert_eq!(
            bits(&got[..expected.len()]),
            bits(&lane_minor(&expected, k))
        );
        assert!(got[expected.len()].is_nan());
    }

    #[test]
    #[should_panic(expected = "fewer inputs than the tape reads")]
    fn an_input_read_only_by_an_interpolant_counts_towards_the_width() {
        let expr = input_interpolant();
        let points = LanePoints::new(&[0.0], &[1.5, 2.0], 2, &[1.0, 2.0, 3.0], 3);
        TrajectoryTape::new(&expr).unwrap().eval_lanes(
            &mut TrajectoryScratch::default(),
            points,
            &mut [0.0; 4],
        );
    }

    /// `y0^p0` on one state and one input.
    fn power() -> CompiledExpr {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let p0 = arena.alloc(Node::InputParameter {
            name: "p0".to_string(),
            index: 0,
            offset: 0,
            width: 1,
        });
        let root = arena.alloc(Node::Pow(y, p0));
        CompiledExpr::new(DagRef::new(&arena, root))
    }

    #[test]
    fn powers_match_single_evaluations_bit_for_bit() {
        let expr = power();
        let tape = TrajectoryTape::new(&expr).unwrap();
        let ts = [0.0; 4];
        let states = [0.7, 1.9, 2.5, -0.0];
        let mut scratch = TrajectoryScratch::default();
        for inputs in [
            [3.0; 4],
            [0.5; 4],
            [1.5; 4],
            [-1.0; 4],
            [2.0; 4],
            [3.0, 0.5, 1.5, -1.0],
        ] {
            let points = LanePoints::new(&ts, &states, 1, &inputs, 1);
            let mut got = [0.0; 4];
            tape.eval_lanes(&mut scratch, points, &mut got);
            let expected: Vec<_> = (0..ts.len())
                .flat_map(|i| per_point(&expr, &ts[i..=i], &states[i..=i], &inputs[i..=i]))
                .collect();
            assert_eq!(bits(&got), bits(&expected), "exponents = {inputs:?}");
        }
    }

    #[test]
    #[should_panic(expected = "fewer inputs than the tape reads")]
    fn a_point_with_missing_inputs_is_refused_before_evaluation() {
        let expr = power();
        let points = LanePoints::new(&[0.0], &[1.0], 1, &[], 0);
        TrajectoryTape::new(&expr).unwrap().eval_lanes(
            &mut TrajectoryScratch::default(),
            points,
            &mut [0.0],
        );
    }

    #[test]
    #[should_panic(expected = "fewer states than the tape reads")]
    fn a_point_with_missing_states_is_refused_before_evaluation() {
        let expr = identity();
        let points = LanePoints::new(&[0.0], &[1.0], 1, &[], 0);
        TrajectoryTape::new(&expr).unwrap().eval_lanes(
            &mut TrajectoryScratch::default(),
            points,
            &mut [0.0; 2],
        );
    }

    #[test]
    #[should_panic(expected = "lane points need 1 inputs for each of 2 points")]
    fn lane_points_with_inputs_of_the_wrong_width_are_refused() {
        let _ = LanePoints::new(&[0.0, 1.0], &[0.0; 4], 2, &[0.0; 3], 1);
    }

    /// The identity on two states, so an evaluation shows the state it was handed.
    fn identity() -> CompiledExpr {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        CompiledExpr::new(DagRef::new(&arena, y))
    }

    #[test]
    fn hermite_rebuilds_a_cubic_exactly_and_lands_on_each_knot() {
        // `y = [t^3 - t, 2 - t^2]`: a cubic per state, which Hermite reproduces.
        let state = |t: f64| [t * t * t - t, 2.0 - t * t];
        let slope = |t: f64| [3.0 * t * t - 1.0, -2.0 * t];
        let ts = [0.0, 0.5, 1.25, 2.0];
        let ys: Vec<f64> = ts.iter().flat_map(|&t| state(t)).collect();
        let yps: Vec<f64> = ts.iter().flat_map(|&t| slope(t)).collect();
        let knots = HermiteKnots::new(&ts, &ys, &yps, 2).expect("valid knots");
        let expr = identity();
        let tape = TrajectoryTape::new(&expr).expect("a primal tape walks in lanes");

        let mut out = vec![0.0; 2 * ts.len()];
        let mut scratch = TrajectoryScratch::default();
        tape.eval_hermite(&mut scratch, &ts, knots, &[], &mut out);
        assert_eq!(bits(&out), bits(&ys));

        // Before, between and past the knots: the end cubics continue.
        let query: Vec<f64> = (0..90).map(|i| -0.25 + 0.03 * f64::from(i)).collect();
        let mut out = vec![0.0; 2 * query.len()];
        tape.eval_hermite(&mut scratch, &query, knots, &[], &mut out);
        for (j, &t) in query.iter().enumerate() {
            for (m, want) in state(t).into_iter().enumerate() {
                let got = out[2 * j + m];
                assert!(
                    (got - want).abs() < 1e-12,
                    "t = {t}, state {m}: {got} != {want}"
                );
            }
        }
    }

    #[test]
    fn hermite_matches_evaluating_each_rebuilt_state() {
        // Bit for bit across walk boundaries, against the tape at each rebuilt state.
        let (primal, _, _) = pair_tapes();
        let tape = TrajectoryTape::new(&primal).expect("a primal tape walks in lanes");
        let ts = [0.0, 1.0, 3.0];
        let ys = [1.0, 2.0, 0.5, -1.0, 2.0, 0.25];
        let yps = [0.5, -0.5, 1.0, 1.5, -2.0, 0.0];
        let knots = HermiteKnots::new(&ts, &ys, &yps, 2).expect("valid knots");
        let query: Vec<f64> = (0..2 * tape.lanes() + 3).map(|i| 0.02 * i as f64).collect();
        let mut states = vec![0.0; 2 * query.len()];
        for (j, &t) in query.iter().enumerate() {
            knots.write_state(
                t,
                std::slice::from_ref(&(0..2)),
                &mut states[2 * j..2 * (j + 1)],
            );
        }
        let mut out = vec![0.0; 2 * query.len()];
        let mut scratch = TrajectoryScratch::default();
        tape.eval_hermite(&mut scratch, &query, knots, &[7.0], &mut out);
        assert_eq!(
            bits(&out),
            bits(&per_point(&primal, &query, &states, &[7.0]))
        );
    }

    #[test]
    fn hermite_rebuilds_only_the_rows_the_tape_reads() {
        // Overlapping 1..3 and 2..4, 6..7 a short gap later and 12..13 a long one, over a
        // partial final walk: rows 1..7 and 12 are rebuilt, the rest keep the sentinel.
        let mut arena = Arena::new();
        let reads = [1..3, 2..4, 6..7, 12..13].map(|r| {
            arena.alloc(Node::StateVector {
                start: r.start,
                end: r.end,
            })
        });
        let root = arena.alloc(Node::Concat(reads.to_vec()));
        let primal = simplified(&arena, &[root]).root(0).primal();
        let tape = TrajectoryTape::new(&primal).expect("a primal tape walks in lanes");
        let n = 14;
        let ts = [0.0, 1.0, 3.0];
        let ys: Vec<f64> = (0..n * ts.len()).map(|i| 0.5 + 0.25 * i as f64).collect();
        let yps: Vec<f64> = (0..n * ts.len()).map(|i| 1.0 - 0.125 * i as f64).collect();
        let knots = HermiteKnots::new(&ts, &ys, &yps, n).expect("valid knots");
        let query: Vec<f64> = (0..=tape.lanes()).map(|i| 0.04 * i as f64).collect();

        let mut states = vec![0.0; n * query.len()];
        for (j, &t) in query.iter().enumerate() {
            knots.write_state(
                t,
                std::slice::from_ref(&(0..n)),
                &mut states[j * n..(j + 1) * n],
            );
        }
        let mut scratch = TrajectoryScratch {
            rebuilt: vec![f64::NAN; n * tape.lanes()],
            ..TrajectoryScratch::default()
        };
        let mut out = vec![0.0; primal.output_len() * query.len()];
        tape.eval_hermite(&mut scratch, &query, knots, &[], &mut out);

        assert_eq!(bits(&out), bits(&per_point(&primal, &query, &states, &[])));
        assert_eq!(rebuilt_rows(&primal), [1..7, 12..13]);
        for column in scratch.rebuilt.chunks_exact(n) {
            let unread = [0, 7, 8, 9, 10, 11, 13].map(|m| column[m]);
            assert!(unread.iter().all(|v| v.is_nan()), "{column:?}");
        }
    }

    #[test]
    fn knots_too_few_or_out_of_order_are_refused() {
        let check = |ts: &[f64]| {
            let ys = vec![0.0; ts.len()];
            HermiteKnots::new(ts, &ys, &ys, 1).err()
        };
        assert_eq!(check(&[1.0]), Some(KnotError::TooFew(1)));
        assert_eq!(check(&[0.0, 1.0, 1.0]), Some(KnotError::NotIncreasing));
        assert_eq!(check(&[1.0, 0.0]), Some(KnotError::NotIncreasing));
        assert_eq!(check(&[0.0, f64::NAN]), Some(KnotError::NotIncreasing));
        assert_eq!(check(&[0.0, f64::INFINITY]), Some(KnotError::NotIncreasing));
        assert_eq!(check(&[0.0, 1.0]), None);
    }

    #[test]
    fn a_jvp_matches_finite_differences_along_both_directions() {
        // `[y0 * y1 + p0 + t, sin(y1)]` moved along `(vy, vp)` together.
        let (primal, along_y, along_p) = pair_tapes();
        let (t, y, p) = (0.5, [1.5, -0.75], [2.0]);
        let (vy, vp) = ([0.25, -1.0], [3.0]);
        let mut out = [0.0; 2];
        let mut scratch = TrajectoryScratch::default();
        Jvp::new(&along_y, Some((&along_p, &vp))).at(&mut scratch, t, &y, &p, &vy, &mut out);

        let eps = 1e-6;
        let shift = |sign: f64| {
            let y: Vec<f64> = y.iter().zip(vy).map(|(y, v)| y + sign * eps * v).collect();
            let p = [p[0] + sign * eps * vp[0]];
            let mut tape = vec![0.0; primal.scratch_len()];
            primal.eval(&mut tape, t, &y, &[], &p).to_vec()
        };
        let (up, down) = (shift(1.0), shift(-1.0));
        for row in 0..2 {
            let want = (up[row] - down[row]) / (2.0 * eps);
            assert!(
                (out[row] - want).abs() < 1e-8,
                "row {row}: {} != {want}",
                out[row]
            );
        }
    }

    #[test]
    fn a_jvp_sums_two_tangent_walks_each_in_its_own_scratch() {
        // The sum as it was formed with a buffer per tape, though both tapes now share one.
        let (_, along_y, along_p) = pair_tapes();
        let (ts, states) = points_data(5);
        let vy: Vec<f64> = (0..10).map(|i| 1.0 - 0.3 * f64::from(i)).collect();
        let points = Points::new(&ts, &states, 2);
        let mut scratch = TrajectoryScratch::default();
        for vp in [None, Some([3.0].as_slice())] {
            let mut along = vec![0.0; 10];
            Jvp::new(&along_y, vp.map(|vp| (&along_p, vp))).along(
                &mut scratch,
                points,
                &vy,
                &[7.0],
                &mut along,
            );
            for j in 0..5 {
                let (y, v) = (&states[2 * j..2 * j + 2], &vy[2 * j..2 * j + 2]);
                let walk = |tape: &CompiledExpr, tangent: &TangentInputs<'_>| {
                    let mut own = vec![0.0; tape.scratch_len()];
                    tape.eval_with_tangent(&mut own, ts[j], y, &[], &[7.0], tangent)
                        .to_vec()
                };
                let mut want = walk(&along_y, &TangentInputs::along(Wrt::States, v));
                if let Some(vp) = vp {
                    let contribution = walk(&along_p, &TangentInputs::along(Wrt::Params, vp));
                    for (w, c) in want.iter_mut().zip(contribution) {
                        *w += c;
                    }
                }
                assert_eq!(bits(&along[2 * j..2 * j + 2]), bits(&want), "point {j}");
            }
        }
    }
}
