//! The one order every compiled tape is derived in: validate the roots, simplify them
//! together once, then differentiate and simplify again for a derivative, then lower.
//!
//! A caller names what it wants, a root's primal tape or its tangent tape with respect to
//! states, parameters or time, and never the stages that produce it. Every tape of one
//! [`SimplifiedRoots`] derives from the same simplified graph, so they agree with each other.

use crate::arena::{Arena, Dag, DagRef, NodeId};
use crate::eval::{CompiledExpr, SplitCompiledExpr};
use crate::ir::{GraphError, validate_widths};
use crate::node::Node;
use crate::simplify::{copy_reachable, simplify_pipeline_tracking};
use crate::tangent::{DiffTarget, derivative_wrt_time, tangent_wrt_params, tangent_wrt_states};

/// What a tangent differentiates with respect to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrt {
    /// `(d/dy) dy`, seeded from `TangentInputs::dy`.
    States,
    /// `(d/dp) dp`, seeded from `TangentInputs::dp`.
    Params,
    /// `d/dt`, holding states and inputs fixed.
    Time,
}

impl Wrt {
    /// The rewrite that builds this derivative of a node.
    fn differentiate(self) -> fn(&mut Arena, NodeId) -> NodeId {
        match self {
            Self::States => tangent_wrt_states,
            Self::Params => tangent_wrt_params,
            Self::Time => derivative_wrt_time,
        }
    }
}

impl From<DiffTarget> for Wrt {
    fn from(target: DiffTarget) -> Self {
        match target {
            DiffTarget::States => Self::States,
            DiffTarget::Params => Self::Params,
        }
    }
}

/// Roots that [`validate`] accepts, copied out of their arena with only the nodes they reach.
#[derive(Clone, Debug)]
pub struct ValidatedRoots {
    arena: Arena,
    /// Each root's node in `arena`, in the order the roots were given.
    roots: Vec<NodeId>,
    /// Each root's width, in the same order.
    output_lens: Vec<usize>,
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
            Self {
                arena: copy,
                roots: copied,
                output_lens: roots.iter().map(|&root| widths.measured(root)).collect(),
            }
        }))
    }

    /// The width of root `index`: the rows its tape writes.
    #[inline]
    pub fn output_len(&self, index: usize) -> usize {
        self.output_lens[index]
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
            ..
        } = self;
        let fused = match *roots.as_slice() {
            [] => panic!("simplifying needs at least one root"),
            [lone] => lone,
            _ => arena.alloc(Node::Concat(roots.clone())),
        };
        let dag = simplify_pipeline_tracking(Dag::new(arena, fused), &mut roots);
        SimplifiedRoots { dag, roots }
    }

    /// The copy as built, and each root's node in it.
    pub(crate) fn into_parts(self) -> (Arena, Vec<NodeId>) {
        (self.arena, self.roots)
    }
}

/// Validated roots simplified together once: the graph every tape of theirs derives from.
///
/// A root stays in the graph even where simplification folds the fused `Concat` away.
#[derive(Debug)]
pub struct SimplifiedRoots {
    /// The lone root, or a `Concat` of every root, as simplified.
    dag: Dag,
    roots: Vec<NodeId>,
}

impl SimplifiedRoots {
    #[inline]
    pub fn root(&self, index: usize) -> Simplified<'_> {
        Simplified {
            dag: DagRef::new(self.dag.arena(), self.roots[index]),
        }
    }

    /// Each root as simplified, in the order the roots were given.
    pub fn roots(&self) -> impl ExactSizeIterator<Item = Simplified<'_>> {
        (0..self.roots.len()).map(|index| self.root(index))
    }

    /// Every root together: the lone root, or a `Concat` of them all.
    #[inline]
    pub const fn fused(&self) -> Simplified<'_> {
        Simplified {
            dag: self.dag.as_ref(),
        }
    }

    /// Every root's tangent with respect to `wrt`, followed by the roots `keep` names,
    /// simplified together as [`Simplified::tangent`] simplifies one tangent.
    pub(crate) fn tangents_keeping(&self, wrt: Wrt, keep: &[usize]) -> (Arena, Vec<NodeId>) {
        let kept: Vec<NodeId> = keep.iter().map(|&index| self.roots[index]).collect();
        let (dag, nodes) = derive(self.dag.arena(), &self.roots, &kept, wrt.differentiate());
        (dag.into_parts().0, nodes)
    }

    /// The simplified graph, and each root's node in it.
    pub(crate) fn into_parts(self) -> (Arena, Vec<NodeId>) {
        (self.dag.into_parts().0, self.roots)
    }
}

/// A root of [`SimplifiedRoots`], or all of them fused, as simplified.
#[derive(Clone, Copy, Debug)]
pub struct Simplified<'f> {
    dag: DagRef<'f>,
}

impl<'f> Simplified<'f> {
    /// The simplified graph.
    #[inline]
    pub const fn dag(self) -> DagRef<'f> {
        self.dag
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
        tangent_graph(self.dag, wrt.differentiate())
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
}

/// `primal`, already simplified, differentiated by `differentiate` and simplified again.
pub(crate) fn tangent_graph(
    primal: DagRef<'_>,
    differentiate: impl FnMut(&mut Arena, NodeId) -> NodeId,
) -> Dag {
    derive(primal.arena(), &[primal.root()], &[], differentiate).0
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
    use crate::zero_propagate::tests::eval;

    fn simplify(arena: &Arena, roots: &[NodeId]) -> SimplifiedRoots {
        ValidatedRoots::new(arena, roots)
            .expect("valid roots")
            .simplify()
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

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

        let simplified = simplify(&arena, &[first, second]);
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

        let simplified = simplify(&arena, &[cancelled, scaled]);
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
        let alone = simplify(&arena, &roots);
        let with_tracked = simplify(&arena, &[roots[0], roots[1], exp]);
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
        let simplified = simplify(&arena, &roots);
        let (y, inputs) = ([0.4, -0.9], [1.5]);
        let tangent = TangentInputs {
            dy: Some(&[0.25, -2.0]),
            dp: Some(&[0.5]),
        };
        for wrt in [Wrt::States, Wrt::Params, Wrt::Time] {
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
                whole.rewrite_in_place(wrt.differentiate());
                assert_eq!(
                    tape(&tangent_graph(
                        DagRef::new(arena, root),
                        wrt.differentiate()
                    )),
                    tape(&simplify_pipeline(whole)),
                );
            }
        }
    }

    #[test]
    fn a_tangent_runs_the_pipeline_once() {
        let (arena, roots, _) = shared_pair();
        let simplified = simplify(&arena, &roots);
        let before = crate::simplify::PIPELINE_RUNS.with(std::cell::Cell::get);
        let _ = simplified.root(0).tangent(Wrt::States);
        let after = crate::simplify::PIPELINE_RUNS.with(std::cell::Cell::get);
        assert_eq!(after - before, 1);
    }
}
