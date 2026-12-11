//! The one order every tape and Jacobian derives in: validate the roots, simplify them together
//! once, then differentiate and simplify again for a derivative, then lower.
//!
//! A caller names the tape it wants, never the stages. Tapes of one [`SimplifiedRoots`] derive
//! from one simplified graph, so they agree, and each root carries its width and what it reads
//! as built.

use crate::arena::{Arena, Dag, DagRef, NodeId, ReadExtents};
use crate::eval::{CompiledExpr, SplitCompiledExpr};
use crate::ir::{GraphError, infer_sizes, validate_widths};
use crate::node::Node;
use crate::simplify::{copy_reachable, simplify_pipeline_tracking};
use crate::tangent::{Wrt, derivative_wrt_time, tangent_wrt, tangent_wrt_subset};

/// Roots that [`validate`](crate::validate) accepts, copied out of their arena with only the
/// nodes they reach.
#[derive(Clone, Debug)]
pub struct ValidatedRoots {
    arena: Arena,
    /// Each root's node in `arena`, in the order the roots were given.
    roots: Vec<NodeId>,
    /// Each root's width, in the same order.
    output_lens: Vec<usize>,
    /// What each root reads as built, in the same order.
    reads: Vec<ReadExtents>,
}

impl ValidatedRoots {
    /// Validate `roots` of `arena`, then copy what they reach.
    pub fn new(arena: &Arena, roots: &[NodeId]) -> Result<Self, GraphError> {
        let [validated] = Self::families(arena, [roots])?;
        Ok(validated)
    }

    /// Validate every family's roots of `arena` in one walk, then copy what each family
    /// reaches on its own, so each simplifies apart from the others.
    pub fn families<const N: usize>(
        arena: &Arena,
        families: [&[NodeId]; N],
    ) -> Result<[Self; N], GraphError> {
        let widths = validate_widths(
            arena,
            families.iter().flat_map(|roots| roots.iter().copied()),
        )?;
        Ok(families.map(|roots| {
            let (copy, moved) = copy_reachable(arena, roots);
            let mut copied = roots.to_vec();
            moved.remap(&mut copied);
            // Measured before simplifying, which can drop a read the caller's buffers must cover.
            let each = ReadExtents::of_each(&copy);
            let reads = copied.iter().map(|root| each[root.index()]).collect();
            Self {
                arena: copy,
                roots: copied,
                output_lens: roots.iter().map(|&root| widths.measured(root)).collect(),
                reads,
            }
        }))
    }

    /// The roots joined, in order, into one `Concat` root of the copy.
    ///
    /// # Errors
    /// If the joined width is past the tape's `u32` index range.
    pub fn concatenated(self) -> Result<Self, GraphError> {
        let Self {
            mut arena,
            roots,
            output_lens,
            reads,
        } = self;
        let width = output_lens
            .iter()
            .try_fold(0_usize, |sum, &len| sum.checked_add(len))
            .filter(|&width| u32::try_from(width).is_ok())
            .ok_or_else(|| {
                GraphError::Invalid(
                    "the roots' joined width is past the tape's u32 index range".to_owned(),
                )
            })?;
        let root = arena.alloc(Node::Concat(roots));
        Ok(Self {
            arena,
            roots: vec![root],
            output_lens: vec![width],
            reads: vec![union_of(&reads)],
        })
    }

    /// The width of root `index`: the rows its tape writes.
    #[inline]
    pub fn output_len(&self, index: usize) -> usize {
        self.output_lens[index]
    }

    /// What root `index` reads as built.
    #[inline]
    pub fn reads(&self, index: usize) -> ReadExtents {
        self.reads[index]
    }

    /// What any root reads as built.
    pub fn reads_any(&self) -> ReadExtents {
        union_of(&self.reads)
    }

    /// Whether there are no roots.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    /// Simplify the roots together, so what they share is simplified once.
    ///
    /// # Panics
    /// If there are no roots.
    #[must_use]
    pub fn simplify(self) -> SimplifiedRoots {
        let Self {
            mut arena,
            mut roots,
            output_lens,
            reads,
        } = self;
        let fused = match *roots.as_slice() {
            [] => panic!("simplifying needs at least one root"),
            [lone] => lone,
            _ => arena.alloc(Node::Concat(roots.clone())),
        };
        let dag = simplify_pipeline_tracking(Dag::new(arena, fused), &mut roots);
        debug_assert!(
            {
                let arena = dag.arena();
                let widths = infer_sizes(arena, &arena.topological_order_of(roots.iter().copied()));
                roots
                    .iter()
                    .map(|root| widths[root.index()])
                    .eq(output_lens.iter().copied())
            },
            "simplifying kept every root's width"
        );
        SimplifiedRoots {
            dag,
            roots,
            output_lens,
            reads,
        }
    }

    /// The copy as built, and each root's node in it.
    pub(crate) fn into_parts(self) -> (Arena, Vec<NodeId>) {
        (self.arena, self.roots)
    }
}

/// What any of `reads` reads.
fn union_of(reads: &[ReadExtents]) -> ReadExtents {
    reads
        .iter()
        .copied()
        .fold(ReadExtents::default(), ReadExtents::union)
}

/// Validated roots simplified together once: the graph every tape of theirs derives from.
///
/// A root stays in the graph even where simplification folds the fused `Concat` away.
#[derive(Debug)]
pub struct SimplifiedRoots {
    /// The lone root, or a `Concat` of every root, as simplified.
    dag: Dag,
    roots: Vec<NodeId>,
    /// Each root's width, in root order.
    output_lens: Vec<usize>,
    /// What each root read as built, in root order.
    reads: Vec<ReadExtents>,
}

impl SimplifiedRoots {
    #[inline]
    pub fn root(&self, index: usize) -> Simplified<'_> {
        Simplified {
            dag: DagRef::new(self.dag.arena(), self.roots[index]),
            output_len: self.output_lens[index],
            reads: self.reads[index],
        }
    }

    /// Each root as simplified, in the order the roots were given.
    pub fn roots(&self) -> impl ExactSizeIterator<Item = Simplified<'_>> {
        (0..self.roots.len()).map(|index| self.root(index))
    }

    /// Every root together: the lone root, or a `Concat` of them all.
    #[inline]
    pub fn fused(&self) -> Simplified<'_> {
        Simplified {
            dag: self.dag.as_ref(),
            output_len: self.output_lens.iter().sum(),
            reads: union_of(&self.reads),
        }
    }

    /// Every root's tangent with respect to `wrt`, followed by the roots `keep` names,
    /// simplified together as [`Simplified::tangent`] simplifies one tangent.
    pub(crate) fn tangents_keeping(&self, wrt: Wrt, keep: &[usize]) -> (Arena, Vec<NodeId>) {
        let kept: Vec<NodeId> = keep.iter().map(|&index| self.roots[index]).collect();
        let (dag, nodes) = derive(self.dag.arena(), &self.roots, &kept, |arena, node| {
            tangent_wrt(arena, node, wrt)
        });
        (dag.into_parts().0, nodes)
    }

    /// The simplified graph, and each root's node in it.
    pub(crate) fn into_parts(self) -> (Arena, Vec<NodeId>) {
        (self.dag.into_parts().0, self.roots)
    }
}

/// A root of [`SimplifiedRoots`], or all of them fused, as simplified, with its width and what
/// it read as built.
#[derive(Clone, Copy, Debug)]
pub struct Simplified<'f> {
    dag: DagRef<'f>,
    output_len: usize,
    reads: ReadExtents,
}

impl<'f> Simplified<'f> {
    /// The simplified graph.
    #[inline]
    pub const fn dag(self) -> DagRef<'f> {
        self.dag
    }

    /// Its width: the rows its tape writes.
    #[inline]
    pub const fn output_len(self) -> usize {
        self.output_len
    }

    /// What it read as built: the `y`, `y_dot` and inputs a caller must supply, though
    /// simplifying may have dropped some of those reads.
    #[inline]
    pub const fn reads(self) -> ReadExtents {
        self.reads
    }

    /// What its primal tape reads, which simplifying may have narrowed below [`Self::reads`].
    #[must_use]
    pub fn primal_reads(self) -> ReadExtents {
        ReadExtents::scan(self.dag.arena(), self.dag.root())
    }

    /// The tape that evaluates it.
    #[must_use]
    pub fn primal(self) -> CompiledExpr {
        CompiledExpr::new(self.dag)
    }

    /// Its derivative with respect to `wrt`, simplified again: the graph every derivative
    /// tape lowers.
    #[must_use]
    pub fn tangent(self, wrt: Wrt) -> Dag {
        tangent_graph(self.dag, |arena, node| tangent_wrt(arena, node, wrt))
    }

    /// Its tangent seeding only the state nodes that overlap `states`, simplified again.
    ///
    /// # Panics
    /// If `states` does not ascend.
    #[must_use]
    pub(crate) fn state_subset_tangent(self, states: &[usize]) -> Dag {
        tangent_graph(self.dag, |arena, node| {
            tangent_wrt_subset(arena, node, states)
        })
    }

    /// Its derivative lowered as one tape, which evaluates the primal on every call.
    #[must_use]
    pub fn tangent_tape(self, wrt: Wrt) -> CompiledExpr {
        CompiledExpr::new(self.tangent(wrt).as_ref())
    }

    /// Its derivative lowered with the primal section apart, so one primal pass serves every
    /// direction.
    #[must_use]
    pub fn split_tangent_tape(self, wrt: Wrt) -> SplitCompiledExpr {
        SplitCompiledExpr::compile(self.tangent(wrt).as_ref())
    }

    /// Its partial derivative in time, holding states and inputs fixed, lowered as one tape.
    #[must_use]
    pub fn time_derivative_tape(self) -> CompiledExpr {
        CompiledExpr::new(tangent_graph(self.dag, derivative_wrt_time).as_ref())
    }
}

/// `primal`, already simplified, differentiated by `differentiate` and simplified again.
fn tangent_graph(
    primal: DagRef<'_>,
    differentiate: impl FnMut(&mut Arena, NodeId) -> NodeId,
) -> Dag {
    derive(primal.arena(), &[primal.root()], &[], differentiate).0
}

/// The tangent of `primal` as given, not simplified first, derived as every tape's is: for
/// testing a pass on shapes simplification would fold away.
#[cfg(test)]
pub(crate) fn tangent_of_unsimplified(primal: DagRef<'_>, wrt: Wrt) -> Dag {
    tangent_graph(primal, |arena, node| tangent_wrt(arena, node, wrt))
}

/// Each of `of`, nodes of the simplified `arena`, differentiated, then simplified together with
/// `keep` carried along; returns the tangents then the kept nodes, as they land.
///
/// The one place a tangent is derived, so a derivative tape and an inspection of it agree.
fn derive(
    arena: &Arena,
    of: &[NodeId],
    keep: &[NodeId],
    mut differentiate: impl FnMut(&mut Arena, NodeId) -> NodeId,
) -> (Dag, Vec<NodeId>) {
    let sources: Vec<NodeId> = of.iter().chain(keep).copied().collect();
    let (mut copy, moved) = copy_reachable(arena, &sources);
    let mut tracked: Vec<NodeId> = of
        .iter()
        .map(|&node| differentiate(&mut copy, moved.rebuilt(node)))
        .collect();
    tracked.extend(keep.iter().map(|&node| moved.rebuilt(node)));
    let root = match *tracked.as_slice() {
        [lone] => lone,
        _ => copy.alloc(Node::Concat(tracked.clone())),
    };
    let dag = simplify_pipeline_tracking(Dag::new(copy, root), &mut tracked);
    (dag, tracked)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::TangentInputs;
    use crate::simplify::{dce, simplify_pipeline};
    use crate::test_support::{bits, simplified};
    use crate::zero_propagate::tests::eval;

    #[test]
    fn roots_simplify_together_as_the_pipeline_does_each_alone() {
        let mut arena = Arena::new();
        let x = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let y = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let zero = arena.alloc(Node::Scalar(0.0));
        let padded = arena.alloc(Node::Add(x, zero));
        let shared = arena.alloc(Node::Mul(padded, y));
        let first = arena.alloc(Node::Sin(shared));
        let second = arena.alloc(Node::Add(shared, x));

        let simplified = simplified(&arena, &[first, second]);
        let values = [0.3, -1.2];
        for (together, root) in simplified.roots().zip([first, second]) {
            let alone = simplify_pipeline(dce(DagRef::new(&arena, root)));
            assert_eq!(
                bits(&eval(together.dag(), &values)),
                bits(&eval(alone.as_ref(), &values))
            );
        }
        let nodes = simplified.fused().dag().arena().nodes();
        let products = nodes.iter().filter(|node| matches!(node, Node::Mul(..)));
        assert_eq!(
            products.count(),
            1,
            "the roots share one simplified product"
        );
    }

    #[test]
    fn each_root_survives_where_zero_propagation_folds_the_concat() {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let cancelled = arena.alloc(Node::Sub(y, y));
        let zero = arena.alloc(Node::Scalar(0.0));
        let scaled = arena.alloc(Node::Mul(zero, y));

        let simplified = simplified(&arena, &[cancelled, scaled]);
        let fused = simplified.fused().dag();
        assert!(!matches!(fused.arena()[fused.root()], Node::Concat(_)));
        for root in simplified.roots() {
            assert_eq!(bits(&eval(root.dag(), &[1.0, 2.0])), bits(&[0.0; 2]));
        }
    }

    #[test]
    fn roots_validate_before_anything_compiles() {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let product = arena.alloc(Node::MatMul(y, y));
        assert!(matches!(
            ValidatedRoots::new(&arena, &[product]),
            Err(GraphError::Unsupported(_))
        ));
        let internal = arena.alloc(Node::ZeroVector { len: 2 });
        let sum = arena.alloc(Node::Add(y, internal));
        assert!(matches!(
            ValidatedRoots::new(&arena, &[y, sum]),
            Err(GraphError::Invalid(_))
        ));
        assert!(
            ValidatedRoots::new(&arena, &[])
                .expect("no roots")
                .is_empty()
        );
    }

    #[test]
    fn families_validate_together_and_copy_apart() {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let sin = arena.alloc(Node::Sin(y));
        let exp = arena.alloc(Node::Exp(y));
        let head = arena.alloc(Node::Index {
            child: sin,
            start: 0,
            end: 1,
        });
        let product = arena.alloc(Node::MatMul(y, y));

        let refused = ValidatedRoots::families(&arena, [&[sin][..], &[], &[exp, product]]);
        assert!(matches!(refused, Err(GraphError::Unsupported(_))));

        // Each family copies only what its own roots reach, and knows each root's width.
        let families = ValidatedRoots::families(&arena, [&[sin][..], &[], &[exp, head]])
            .expect("valid families");
        let copied = families.map(|family| (family.arena.len(), family.output_lens));
        assert_eq!(copied, [(2, vec![2]), (0, vec![]), (4, vec![2, 1])]);
    }

    #[test]
    fn concatenated_roots_match_a_concat_validated_in_place() {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let input = arena.alloc(Node::InputParameter {
            name: "k".to_owned(),
            index: 0,
            offset: 0,
            width: 1,
        });
        let scaled = arena.alloc(Node::Mul(input, y));
        let dot = arena.alloc(Node::StateVectorDot { start: 1, end: 3 });
        let roots = [scaled, dot, y];

        let joined = ValidatedRoots::new(&arena, &roots)
            .expect("valid roots")
            .concatenated()
            .expect("narrow enough");
        let concat = arena.alloc(Node::Concat(roots.to_vec()));
        let in_place = ValidatedRoots::new(&arena, &[concat]).expect("valid concat");

        assert_eq!(joined.roots.len(), 1);
        assert_eq!(joined.output_len(0), in_place.output_len(0));
        assert_eq!(joined.reads(0), in_place.reads(0));
        assert_eq!(
            format!(
                "{:?}",
                joined.simplify().root(0).primal().ir().instructions()
            ),
            format!(
                "{:?}",
                in_place.simplify().root(0).primal().ir().instructions()
            )
        );
    }

    #[test]
    fn concatenated_refuses_a_width_past_the_tape_index_range() {
        let half = 1_usize << 31;
        let mut arena = Arena::new();
        let low = arena.alloc(Node::StateVector {
            start: 0,
            end: half,
        });
        let high = arena.alloc(Node::StateVector {
            start: 1,
            end: half + 1,
        });
        let roots = ValidatedRoots::new(&arena, &[low, high]).expect("each fits");
        assert!(matches!(
            roots.concatenated(),
            Err(GraphError::Invalid(message)) if message.contains("u32 index range")
        ));
    }

    /// A root reads what it was built to read, though simplifying drops the read.
    #[test]
    fn each_root_reads_what_it_was_built_to() {
        let mut arena = Arena::new();
        let head = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let tail = arena.alloc(Node::StateVector { start: 4, end: 5 });
        let rate = arena.alloc(Node::StateVectorDot { start: 0, end: 2 });
        let zero = arena.alloc(Node::Scalar(0.0));
        let dropped = arena.alloc(Node::Mul(zero, tail));
        let first = arena.alloc(Node::Add(head, dropped));
        let second = arena.alloc(Node::Sin(rate));

        let validated = ValidatedRoots::new(&arena, &[first, second]).expect("valid roots");
        let reads = [
            validated.reads(0),
            validated.reads(1),
            validated.reads_any(),
        ];
        let simplified = validated.simplify();
        let first = simplified.root(0);
        assert_eq!(first.primal_reads().y, 1, "simplifying dropped the read");
        assert_eq!(first.reads(), reads[0]);
        assert_eq!((reads[0].y, reads[0].y_dot), (5, None));
        assert_eq!((reads[1].y, reads[1].y_dot), (0, Some(2)));
        assert_eq!(simplified.fused().reads(), reads[2]);
        assert_eq!((reads[2].y, reads[2].y_dot), (5, Some(2)));
        assert_eq!(simplified.fused().output_len(), 3);
    }

    /// `exp(y0 * 1) * p + sin(y1)` and `exp(y0) * 2`, sharing `exp(y0)` once simplified.
    fn shared_pair() -> (Arena, [NodeId; 2], NodeId) {
        let mut arena = Arena::new();
        let y0 = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let y1 = arena.alloc(Node::StateVector { start: 1, end: 2 });
        let one = arena.alloc(Node::Scalar(1.0));
        let padded = arena.alloc(Node::Mul(y0, one));
        let exp = arena.alloc(Node::Exp(padded));
        let p = arena.alloc(Node::InputParameter {
            name: "p".into(),
            index: 0,
            offset: 0,
            width: 1,
        });
        let scaled = arena.alloc(Node::Mul(exp, p));
        let sin = arena.alloc(Node::Sin(y1));
        let first = arena.alloc(Node::Add(scaled, sin));
        let two = arena.alloc(Node::Scalar(2.0));
        let second = arena.alloc(Node::Mul(exp, two));
        (arena, [first, second], exp)
    }

    /// Carrying other roots and their tangents along leaves a root's tangent tape as a
    /// derivative of that root alone compiles it.
    #[test]
    fn tangents_kept_together_lower_to_each_roots_own_tape() {
        let (arena, roots, exp) = shared_pair();
        let alone = simplified(&arena, &roots);
        let with_tracked = simplified(&arena, &[roots[0], roots[1], exp]);
        for wrt in [Wrt::States, Wrt::Params] {
            let (together, nodes) = with_tracked.tangents_keeping(wrt, &[2]);
            assert_eq!(nodes.len(), 4, "three tangents, then the kept node");
            for (index, &tangent) in nodes[..2].iter().enumerate() {
                let own = alone.root(index).split_tangent_tape(wrt);
                let kept = SplitCompiledExpr::compile(DagRef::new(&together, tangent));
                assert_eq!(
                    format!("{:?}", kept.ir().instructions()),
                    format!("{:?}", own.ir().instructions()),
                );
            }
        }
    }

    #[test]
    fn whole_and_split_tangent_tapes_agree() {
        let (arena, roots, _) = shared_pair();
        let simplified = simplified(&arena, &roots);
        let (y, inputs) = ([0.4, -0.9], [1.5]);
        let tangent = TangentInputs {
            dy: Some(&[0.25, -2.0]),
            dp: Some(&[0.5]),
        };
        for wrt in [Wrt::States, Wrt::Params] {
            let whole = simplified.fused().tangent_tape(wrt);
            let split = simplified.fused().split_tangent_tape(wrt);
            let mut scratch = vec![0.0; whole.scratch_len()];
            let mut split_scratch = vec![0.0; split.scratch_len()];
            let expected = whole.eval_with_tangent(&mut scratch, 0.3, &y, &[], &inputs, &tangent);
            let got = split.eval_with_tangent(&mut split_scratch, 0.3, &y, &[], &inputs, &tangent);
            assert_eq!(bits(got), bits(expected), "{wrt:?}");
        }
    }

    /// A tangent copies only the nodes its root reaches; every tape must still match one derived
    /// over a whole-arena copy.
    #[cfg(feature = "serialize")]
    #[test]
    fn a_reachable_copy_derives_what_a_whole_arena_copy_does() {
        let bytes = include_bytes!("../benches/fixtures/dfn.bin");
        let snapshot = crate::DagSnapshot::from_bytes(bytes).expect("fixture decodes");
        let arena = snapshot.dag().arena();
        let Node::Concat(rows) = &arena[snapshot.dag().root()] else {
            panic!("the fixture's rhs is a concatenation");
        };
        let tape = |dag: &Dag| format!("{:?}", SplitCompiledExpr::compile(dag.as_ref()));
        // Interior blocks, so the whole arena holds nodes a reachable copy drops.
        for &root in &rows[1..rows.len() - 1] {
            for wrt in [Wrt::States, Wrt::Params] {
                let mut whole = Dag::new(arena.clone(), root);
                whole.rewrite_in_place(|arena, node| tangent_wrt(arena, node, wrt));
                assert_eq!(
                    tape(&tangent_of_unsimplified(DagRef::new(arena, root), wrt)),
                    tape(&simplify_pipeline(whole)),
                );
            }
        }
    }

    #[test]
    fn a_tangent_runs_the_pipeline_once() {
        let (arena, roots, _) = shared_pair();
        let simplified = simplified(&arena, &roots);
        let before = crate::simplify::PIPELINE_RUNS.with(std::cell::Cell::get);
        let _ = simplified.root(0).tangent(Wrt::States);
        let after = crate::simplify::PIPELINE_RUNS.with(std::cell::Cell::get);
        assert_eq!(after - before, 1);
    }
}
