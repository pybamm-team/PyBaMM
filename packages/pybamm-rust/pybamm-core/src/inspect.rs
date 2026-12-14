//! Read-only views of an expression DAG for inspection tools: the graph at each stage of
//! compilation, the value each node takes at one point, and the tape it lowers to.
//!
//! [`stage`] validates its roots and derives each stage as [`derivation`](crate::derivation)
//! derives the compiled tapes. Every other function expects a graph [`validate`](crate::validate)
//! accepts, or one [`stage`] built, and panics on anything else.

use rustc_hash::FxHashMap;

use crate::arena::{Arena, Dag, DagRef, NodeId};
use crate::derivation::{check_joined_width, copy_roots, tangents_keeping};
use crate::eval::{CompiledExpr, TangentInputs};
use crate::ir::{
    BroadcastKind, GraphError, Instruction, Slot, TypedIr, infer_sizes, instruction_dst_extent,
    instruction_src_extents, validate,
};
use crate::node::Node;
use crate::simplify::{copy_reachable, simplify_pipeline_tracking};
use crate::tangent::Wrt;

/// A form a graph takes on its way to a compiled tape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// As built, before any rewrite.
    Built,
    /// After simplification, zero propagation and CSE, where every compiled tape starts.
    Simplified,
    /// The Jacobian-vector product of the simplified graph, simplified again, as the
    /// Jacobian assembly compiles it.
    Tangent(Wrt),
}

/// A graph at one [`Stage`], holding only what its roots and tracked nodes reach.
#[derive(Clone, Debug)]
pub struct StagedGraph {
    pub stage: Stage,
    pub arena: Arena,
    /// Each root at this stage: a copy, its simplified form, or its tangent.
    pub roots: Vec<NodeId>,
    /// Each tracked node at this stage, kept alive through every rewrite.
    pub tracked: Vec<NodeId>,
    /// At a tangent stage, each tracked node's tangent; otherwise empty.
    pub tracked_tangents: Vec<NodeId>,
}

/// Carry `roots` and `tracked` of `arena` to `stage`, once [`validate`](crate::validate)
/// accepts them.
///
/// Tracking a node, e.g. a named one, keeps it through the rewrites so the caller can find
/// it again. A tangent stage differentiates each root, and tracks both each tracked node
/// and its tangent.
///
/// # Panics
/// If `roots` is empty.
pub fn stage(
    arena: &Arena,
    roots: &[NodeId],
    tracked: &[NodeId],
    stage: Stage,
) -> Result<StagedGraph, GraphError> {
    assert!(!roots.is_empty(), "a staged graph needs at least one root");
    // A view tracks independent nodes. Only a tape that joins their values needs a fused width.
    let mut members: Vec<NodeId> = roots.iter().chain(tracked).copied().collect();
    validate(arena, members.iter().copied())?;
    let mut arena = copy_roots(arena, &mut members);
    if stage != Stage::Built {
        let dag = simplify_pipeline_tracking(Dag::new(arena, members[0]), &mut members);
        arena = dag.into_parts().0;
    }
    if let Stage::Tangent(wrt) = stage {
        (arena, members) = tangents_keeping(&arena, &members, &members[roots.len()..], wrt);
    }
    let (roots, rest) = members.split_at(roots.len());
    let (tracked_tangents, tracked) = rest.split_at(rest.len() - tracked.len());
    Ok(StagedGraph {
        stage,
        arena,
        roots: roots.to_vec(),
        tracked: tracked.to_vec(),
        tracked_tangents: tracked_tangents.to_vec(),
    })
}

/// One node of a DAG, as an inspection tool shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeSummary {
    pub id: NodeId,
    /// The [`Node`] variant's name.
    pub kind: &'static str,
    /// The node's own payload in brief, e.g. `y[0:20]`; empty for a plain operator.
    pub detail: String,
    /// Number of values the node evaluates to.
    pub width: usize,
    pub children: Vec<NodeId>,
}

/// Summaries of the nodes `roots` reach, children before parents.
pub fn summarise(arena: &Arena, roots: &[NodeId]) -> Vec<NodeSummary> {
    let order = arena.topological_order_of(roots.iter().copied());
    let widths = infer_sizes(arena, &order);
    order
        .into_iter()
        .map(|id| {
            let node = &arena[id];
            let mut children = Vec::new();
            node.for_each_child(|child| children.push(child));
            NodeSummary {
                id,
                kind: node.name(),
                detail: detail(node),
                width: widths[id.index()],
                children,
            }
        })
        .collect()
}

/// Every node's value at one point, in [`summarise`] order.
///
/// Node `i` holds `values[indptr[i]..indptr[i + 1]]`. That span is empty for a zero-width
/// vector, and for a constant matrix, which only a matrix product reads ([`is_matrix`]).
#[derive(Clone, Debug, PartialEq)]
pub struct NodeValues {
    pub ids: Vec<NodeId>,
    pub indptr: Vec<usize>,
    pub values: Vec<f64>,
}

/// The point a graph is evaluated at: time, state, state derivative and packed inputs.
#[derive(Clone, Copy, Debug)]
pub struct EvalPoint<'a> {
    pub t: f64,
    pub y: &'a [f64],
    pub y_dot: &'a [f64],
    pub inputs: &'a [f64],
}

/// Evaluate every node `roots` reach at `point`, with the seeds `tangent`.
///
/// Every branch of a `Conditional` is evaluated, so a branch the selector skips can hold
/// values the compiled tape never computes, NaN included.
///
/// # Errors
/// If the combined values exceed the tape's index range.
///
/// # Panics
/// If a buffer or seed is shorter than the nodes read; check with
/// [`ReadExtents`](crate::ReadExtents) first.
pub fn node_values(
    arena: &Arena,
    roots: &[NodeId],
    point: &EvalPoint<'_>,
    tangent: &TangentInputs<'_>,
) -> Result<NodeValues, GraphError> {
    let ids = arena.topological_order_of(roots.iter().copied());
    let widths = infer_sizes(arena, &ids);
    let has_value = |id: NodeId| !is_matrix(&arena[id]);
    let mut outputs: Vec<NodeId> = ids.iter().copied().filter(|&id| has_value(id)).collect();
    check_joined_width(outputs.iter().map(|id| widths[id.index()]))?;
    // Only the reached nodes, so the gathering concat costs no more than the graph shown.
    let (mut gathered, moved) = copy_reachable(arena, roots);
    moved.remap(&mut outputs);
    let root = gathered.alloc(Node::Concat(outputs));
    let compiled = CompiledExpr::from_ir(TypedIr::try_from_dag(DagRef::new(&gathered, root))?);
    let mut scratch = vec![0.0; compiled.scratch_len()];
    let values = compiled
        .eval_with_tangent(
            &mut scratch,
            point.t,
            point.y,
            point.y_dot,
            point.inputs,
            tangent,
        )
        .to_vec();
    let mut indptr = Vec::with_capacity(ids.len() + 1);
    indptr.push(0);
    let mut end = 0;
    for &id in &ids {
        if has_value(id) {
            end += widths[id.index()];
        }
        indptr.push(end);
    }
    Ok(NodeValues {
        ids,
        indptr,
        values,
    })
}

/// One instruction of a tape, as an inspection tool shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstructionSummary {
    /// The instruction's operation, e.g. `Mul` or `LoadStateVector`.
    pub op: String,
    /// Its operands in brief, e.g. `y[0:20]`.
    pub detail: String,
    /// The buffer window it writes; `None` for a `Dispatch`.
    pub writes: Option<Slot>,
    /// The buffer windows it reads.
    pub reads: Vec<Slot>,
    /// One writer per non-empty read, in operand order, including repeated writers.
    pub deps: Vec<usize>,
    /// The node it lowers, when the tape was built from the graph as given.
    pub node: Option<NodeId>,
}

/// A compiled tape, as an inspection tool shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapeSummary {
    pub instructions: Vec<InstructionSummary>,
    /// Elements in the evaluation buffer.
    pub buffer_size: usize,
    /// The buffer window holding the result.
    pub output: Slot,
    /// Where the tangent section starts, on a split tape.
    pub tangent_start: Option<usize>,
}

/// The tape `root` lowers to: split into primal and tangent sections when `split`, as the
/// Jacobian sweep compiles a tangent graph, else as a function compiles.
///
/// Instructions inside a `Dispatch` block run only when their branch is taken, but count
/// as writers here, so a dependency on one is conservative.
///
/// # Errors
/// If a buffer offset exceeds the tape's index range.
pub fn summarise_tape(arena: &Arena, root: NodeId, split: bool) -> Result<TapeSummary, GraphError> {
    let traced = TypedIr::from_dag_traced(DagRef::new(arena, root), split)?;
    let ir = &traced.ir;
    let consts = ir.consts();
    // Track slots by start, so describing a wide vector never allocates its buffer.
    let mut last_writer = FxHashMap::default();
    let mut instructions = Vec::with_capacity(ir.instructions().len());
    for (pc, instr) in ir.instructions().iter().enumerate() {
        let reads = instruction_src_extents(instr, consts);
        let deps = reads
            .iter()
            .filter(|slot| slot.len_usize() != 0)
            .map(|slot| {
                // Only Index can start reading partway through its source slot.
                let source = match *instr {
                    Instruction::Index { src, .. } => src,
                    _ => slot.offset,
                };
                last_writer[&source]
            })
            .collect();
        let writes = instruction_dst_extent(instr, consts);
        if let Some(slot) = writes.filter(|slot| slot.len_usize() != 0) {
            last_writer.insert(slot.offset, pc);
        }
        instructions.push(InstructionSummary {
            op: op_name(instr),
            detail: instruction_detail(instr, ir),
            writes,
            reads,
            deps,
            node: traced.origins.as_ref().map(|origins| origins[pc]),
        });
    }
    Ok(TapeSummary {
        instructions,
        buffer_size: ir.buffer_size(),
        output: ir.root_slot(),
        tangent_start: traced.split.map(|split| split.primal_end),
    })
}

/// The operation `instr` performs: the operator of an element-wise instruction, else the
/// instruction's variant name.
fn op_name(instr: &Instruction) -> String {
    match instr {
        Instruction::Binary { op, .. } => format!("{op:?}"),
        Instruction::Unary { op, .. } => format!("{op:?}"),
        // Instructions are 24 bytes with no heap payload, so their debug text is short.
        other => format!("{other:?}")
            .split(|c: char| !c.is_alphanumeric())
            .next()
            .unwrap_or_default()
            .to_owned(),
    }
}

/// The operands of `instr` in brief; empty when its windows say it all.
fn instruction_detail(instr: &Instruction, ir: &TypedIr) -> String {
    let range = |start: usize, len: usize| format!("[{start}:{}]", start + len);
    match *instr {
        Instruction::LoadScalar { value, .. } => number(value),
        Instruction::LoadStateVector { start, width, .. } => {
            format!("y{}", range(start.index(), width.index()))
        },
        Instruction::LoadStateVectorDot { start, width, .. } => {
            format!("y_dot{}", range(start.index(), width.index()))
        },
        Instruction::LoadTangentState { start, width, .. } => {
            format!("dy{}", range(start.index(), width.index()))
        },
        Instruction::LoadTangentParameter { index, .. } => format!("dp[{}]", index.index()),
        Instruction::LoadInputParameter { offset, width, .. } => {
            format!("p{}", range(offset.index(), width.index()))
        },
        Instruction::Binary { kind, .. } => match kind {
            BroadcastKind::VectorVector => String::new(),
            BroadcastKind::ScalarScalar => "scalar".into(),
            BroadcastKind::ScalarVector => "scalar, vector".into(),
            BroadcastKind::VectorScalar => "vector, scalar".into(),
        },
        Instruction::MatMul { csr_idx, .. } => {
            let csr = &ir.consts().csr_data[csr_idx.index()];
            format!(
                "{}, {} nnz",
                shape(csr.shape.rows, csr.shape.cols),
                csr.data.len()
            )
        },
        Instruction::DenseMatMul { rows, cols, .. } => {
            format!("{} dense", shape(rows.index(), cols.index()))
        },
        Instruction::Index { start, len, .. } => range(start.index(), len.index()),
        Instruction::Concat { sources_len, .. } => format!("{} parts", sources_len.index()),
        Instruction::Conditional { branches_len, .. } => {
            format!("{} branches", branches_len.index())
        },
        Instruction::Dispatch {
            blocks_len,
            span_len,
            ..
        } => format!(
            "{} blocks over {} instructions",
            blocks_len.index(),
            span_len.index()
        ),
        _ => String::new(),
    }
}

/// Whether `node` is a constant matrix, which has no vector value of its own.
pub fn is_matrix(node: &Node) -> bool {
    match node {
        Node::SparseMatrix(_) => true,
        Node::Array(array) => array.shape.cols > 1,
        _ => false,
    }
}

/// The payload of `node` in brief; empty when the kind says it all.
fn detail(node: &Node) -> String {
    match node {
        Node::Scalar(value) => number(*value),
        Node::Array(array) => shape(array.shape.rows, array.shape.cols),
        Node::ZeroVector { len } => len.to_string(),
        Node::SparseMatrix(csr) => format!(
            "{}, {} nnz",
            shape(csr.shape.rows, csr.shape.cols),
            csr.data.len()
        ),
        Node::StateVector { start, end } => format!("y[{start}:{end}]"),
        Node::StateVectorDot { start, end } => format!("y_dot[{start}:{end}]"),
        Node::TangentStateVector { start, end } => format!("dy[{start}:{end}]"),
        Node::TangentParameter { index } => format!("dp[{index}]"),
        Node::InputParameter { name, width, .. } if *width > 1 => format!("{name} [{width}]"),
        Node::InputParameter { name, .. } => name.clone(),
        Node::Index { start, end, .. } => format!("[{start}:{end}]"),
        Node::Interpolant1DLinear { data, .. } | Node::Interpolant1DLinearDeriv { data, .. } => {
            format!("{} knots", data.x_data.len())
        },
        Node::Interpolant1DCubic { data, .. } | Node::Interpolant1DCubicDeriv { data, .. } => {
            format!("{} breakpoints", data.breakpoints.len())
        },
        Node::InterpolantNd { data, .. } => format!("{}-D", data.breakpoints.len()),
        Node::InterpolantNdPartial { data, axis, .. } => {
            format!("{}-D, axis {axis}", data.breakpoints.len())
        },
        Node::InputInterpolant1DLinear { data, .. }
        | Node::InputInterpolant1DLinearDeriv { data, .. }
        | Node::InputInterpolant1DLinearTangent { data, .. } => {
            format!("{} knots", data.knots.len())
        },
        Node::ExprInterpolant1DLinear { data, .. }
        | Node::ExprInterpolant1DLinearDeriv { data, .. } => format!("{} knots", data.knots.len()),
        Node::Conditional { branches, .. } => format!("{} branches", branches.len()),
        Node::ReduceArgSelect { is_max, .. } => (if *is_max { "argmax" } else { "argmin" }).into(),
        _ => String::new(),
    }
}

/// `rows`, or `rowsxcols` for a matrix.
fn shape(rows: usize, cols: usize) -> String {
    if cols == 1 {
        rows.to_string()
    } else {
        format!("{rows}x{cols}")
    }
}

/// `value` to four significant figures, as `%.4g` prints it but with no `+` or padding in
/// the exponent.
fn number(value: f64) -> String {
    let scientific = format!("{value:.3e}");
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        // Infinite or NaN.
        return scientific;
    };
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if value == 0.0 || !(-4..4).contains(&exponent) {
        return if value == 0.0 {
            "0".into()
        } else {
            format!("{}e{exponent}", trim_zeros(mantissa))
        };
    }
    let decimals = usize::try_from(3 - exponent).unwrap_or(0);
    trim_zeros(&format!("{value:.decimals$}")).to_owned()
}

/// `text` without the trailing zeros, or the point, of its fractional part.
fn trim_zeros(text: &str) -> &str {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::{CsrData, Shape};

    const NO_SEEDS: TangentInputs<'static> = TangentInputs { dy: None, dp: None };

    /// `exp(y[0:2]) * 2 + A @ y[0:2]` with `A` a 1x2 sparse matrix.
    fn sample() -> (Arena, NodeId) {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::state_vector(0, 2).unwrap());
        let exp = arena.alloc(Node::Exp(y));
        let two = arena.alloc(Node::Scalar(2.0));
        let scaled = arena.alloc(Node::Mul(exp, two));
        let matrix = CsrData::try_new(vec![0, 2], vec![0, 1], vec![1.0, 1.0], Shape::matrix(1, 2));
        let matrix = arena.alloc(Node::SparseMatrix(Box::new(matrix.unwrap())));
        let product = arena.alloc(Node::MatMul(matrix, y));
        let root = arena.alloc(Node::Add(scaled, product));
        (arena, root)
    }

    /// `(y[0:1] * 1) * y[0:1] + 0`, which simplifies to `y * y`.
    fn foldable() -> (Arena, NodeId, NodeId) {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::state_vector(0, 1).unwrap());
        let one = arena.alloc(Node::Scalar(1.0));
        let scaled = arena.alloc(Node::Mul(y, one));
        let square = arena.alloc(Node::Mul(scaled, y));
        let zero = arena.alloc(Node::Scalar(0.0));
        let root = arena.alloc(Node::Add(square, zero));
        (arena, root, square)
    }

    fn at(y: &[f64]) -> EvalPoint<'_> {
        EvalPoint {
            t: 0.0,
            y,
            y_dot: &[],
            inputs: &[],
        }
    }

    fn assert_close(got: &[f64], expected: &[f64]) {
        assert_eq!(got.len(), expected.len());
        for (g, e) in got.iter().zip(expected) {
            assert!(
                (g - e).abs() <= 1e-14 * e.abs().max(1.0),
                "{got:?} != {expected:?}"
            );
        }
    }

    fn value_of(values: &NodeValues, id: NodeId) -> &[f64] {
        let at = values.ids.iter().position(|&v| v == id).unwrap();
        &values.values[values.indptr[at]..values.indptr[at + 1]]
    }

    #[test]
    fn summaries_list_children_before_parents() {
        let (arena, root) = sample();
        let nodes = summarise(&arena, &[root]);
        let position = |id: NodeId| nodes.iter().position(|node| node.id == id).unwrap();
        for node in &nodes {
            for &child in &node.children {
                assert!(position(child) < position(node.id));
            }
        }
        assert_eq!(nodes.len(), arena.len());
        let leaf = &nodes[position(NodeId::from(0))];
        assert_eq!(
            (leaf.kind, leaf.detail.as_str(), leaf.width),
            ("StateVector", "y[0:2]", 2)
        );
        let matrix = &nodes[position(NodeId::from(4))];
        assert_eq!(
            (matrix.kind, matrix.detail.as_str()),
            ("SparseMatrix", "1x2, 2 nnz")
        );
        assert_eq!(nodes.last().unwrap().kind, "Add");
    }

    #[test]
    fn values_skip_matrices_and_match_each_node() {
        let (arena, root) = sample();
        let y = [0.0, 1.0];
        let result = node_values(&arena, &[root], &at(&y), &NO_SEEDS).unwrap();
        let e = 1.0_f64.exp();
        assert_close(value_of(&result, NodeId::from(0)), &y);
        assert_close(value_of(&result, NodeId::from(1)), &[1.0, e]);
        assert_eq!(value_of(&result, NodeId::from(4)).len(), 0);
        assert_close(value_of(&result, NodeId::from(5)), &[1.0]);
        assert_close(value_of(&result, root), &[3.0, 2.0 * e + 1.0]);
        assert_eq!(result.indptr.len(), result.ids.len() + 1);
    }

    #[test]
    fn values_leave_unreached_nodes_out() {
        let (mut arena, root) = sample();
        let stray = arena.alloc(Node::Scalar(7.0));
        let result = node_values(&arena, &[root], &at(&[0.0, 1.0]), &NO_SEEDS).unwrap();
        assert!(!result.ids.contains(&stray));
    }

    #[test]
    fn simplified_stage_folds_identities_and_keeps_tracked_nodes() {
        let (arena, root, square) = foldable();
        let built = stage(&arena, &[root], &[square], Stage::Built).expect("valid roots");
        assert_eq!(summarise(&built.arena, &built.roots).len(), arena.len());

        let simplified = stage(&arena, &[root], &[square], Stage::Simplified).expect("valid roots");
        let kinds: Vec<&str> = summarise(&simplified.arena, &simplified.roots)
            .iter()
            .map(|node| node.kind)
            .collect();
        assert_eq!(kinds, ["StateVector", "Mul"]);
        // The tracked product is the simplified root itself.
        assert_eq!(simplified.tracked, simplified.roots);
    }

    #[test]
    fn tangent_stage_differentiates_each_root() {
        let (arena, root, square) = foldable();
        let tangent =
            stage(&arena, &[root], &[square], Stage::Tangent(Wrt::States)).expect("valid roots");
        let nodes = summarise(&tangent.arena, &tangent.roots);
        assert!(nodes.iter().any(|node| node.kind == "TangentStateVector"));
        let extents = crate::ReadExtents::scan_all(&tangent.arena, tangent.roots.clone());
        assert_eq!(extents.seed_y, 1);
        // d(y^2)/dy · dy = 2 y dy
        let seeds = TangentInputs {
            dy: Some(&[0.5]),
            dp: None,
        };
        let roots = [tangent.roots[0], tangent.tracked[0]];
        let values = node_values(&tangent.arena, &roots, &at(&[3.0]), &seeds).unwrap();
        assert_close(value_of(&values, tangent.roots[0]), &[3.0]);
        // The primal product is still there, tracked, and so is its tangent.
        assert_close(value_of(&values, tangent.tracked[0]), &[9.0]);
        assert_eq!(tangent.tracked_tangents, tangent.roots);
    }

    #[test]
    fn tape_dependencies_point_at_earlier_writers() {
        let (arena, root) = sample();
        let tape = summarise_tape(&arena, root, false).unwrap();
        for (pc, instr) in tape.instructions.iter().enumerate() {
            assert!(instr.deps.iter().all(|&dep| dep < pc));
            assert!(instr.node.is_some());
        }
        let last = tape.instructions.last().unwrap();
        assert_eq!(
            (last.op.as_str(), last.node, last.writes),
            ("Add", Some(root), Some(tape.output))
        );
        let load = tape
            .instructions
            .iter()
            .position(|instr| instr.op == "LoadStateVector")
            .unwrap();
        assert_eq!(tape.instructions[load].detail, "y[0:2]");
        assert!(
            tape.instructions
                .iter()
                .filter(|instr| instr.op == "Exp")
                .all(|instr| instr.deps == [load])
        );
        assert_eq!(tape.tangent_start, None);
    }

    #[test]
    fn tape_tracks_slices_by_their_source_slot() {
        let mut arena = Arena::new();
        let end = 1 << 31;
        let y = arena.alloc(Node::StateVector { start: 0, end });
        let root = arena.alloc(Node::Index {
            child: y,
            start: end - 1,
            end,
        });
        let tape = summarise_tape(&arena, root, false).unwrap();
        let slice = &tape.instructions[1];
        assert_eq!(slice.reads[0].bounds(), end - 1..end);
        assert_eq!(slice.deps, [0]);
    }

    #[test]
    fn split_tape_marks_its_tangent_section() {
        let (arena, root, square) = foldable();
        let tangent =
            stage(&arena, &[root], &[square], Stage::Tangent(Wrt::States)).expect("valid roots");
        let tape = summarise_tape(&tangent.arena, tangent.roots[0], true).unwrap();
        let start = tape.tangent_start.unwrap();
        assert!(
            tape.instructions[start..]
                .iter()
                .any(|instr| instr.op == "LoadTangentState")
        );
        assert!(
            tape.instructions[..start]
                .iter()
                .all(|instr| instr.op != "LoadTangentState")
        );
    }

    /// The simplified view lowers to the residual's tape and each tangent view to its
    /// Jacobian's full action tape, instruction for instruction, even with every equation as
    /// a root and their nodes tracked.
    #[cfg(feature = "serialize")]
    #[test]
    fn stages_compile_the_residual_and_full_jacobian_action_tapes() {
        use crate::{DagSnapshot, JacobianData, ValidatedRoots};

        // This DFN reads an input, so its parameter tangent is not all zeros.
        let bytes = include_bytes!("../benches/fixtures/solve/dfn.bin");
        let snapshot = DagSnapshot::from_bytes(bytes).expect("fixture decodes");
        let n_params = snapshot.packed_input_width.get();
        assert!(n_params > 0, "the fixture reads an input");
        let (arena, root) = (snapshot.dag().arena(), snapshot.dag().root());
        let simplified = ValidatedRoots::new(arena, &[root])
            .expect("valid")
            .simplify();
        let primal = simplified.root(0).primal();

        let Node::Concat(equations) = &arena[root] else {
            panic!("the fixture's rhs is a concatenation");
        };
        let roots: Vec<NodeId> = std::iter::once(root).chain(equations.clone()).collect();
        let tracked: Vec<NodeId> = equations
            .iter()
            .flat_map(|&equation| arena.topological_order(equation))
            .step_by(7)
            .collect();
        let tape_of = |staged: &StagedGraph, split: bool| {
            TypedIr::from_dag_traced(DagRef::new(&staged.arena, staged.roots[0]), split).unwrap()
        };

        let staged = stage(arena, &roots, &tracked, Stage::Simplified).expect("valid roots");
        let view = tape_of(&staged, false);
        assert_eq!(
            format!("{:?}", view.ir.instructions()),
            format!("{:?}", primal.ir().instructions())
        );

        let jacobians = [
            (
                Wrt::States,
                JacobianData::new_wrt_states(simplified.root(0), snapshot.n_states),
            ),
            (
                Wrt::Params,
                JacobianData::new_wrt_params(simplified.root(0), n_params),
            ),
        ];
        for (wrt, jacobian) in jacobians {
            let staged = stage(arena, &roots, &tracked, Stage::Tangent(wrt)).expect("valid roots");
            let view = tape_of(&staged, true);
            let jvp = jacobian.action_tape();
            assert_eq!(
                format!("{:?}", view.ir.instructions()),
                format!("{:?}", jvp.ir().instructions()),
                "{wrt:?}"
            );
            assert_eq!(view.split.unwrap().primal_end, jvp.split_info().primal_end);
        }
    }

    #[test]
    fn stages_refuse_a_graph_validate_refuses() {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::state_vector(0, 2).unwrap());
        let product = arena.alloc(Node::MatMul(y, y));
        for which in [Stage::Built, Stage::Simplified, Stage::Tangent(Wrt::Params)] {
            assert!(matches!(
                stage(&arena, &[y], &[product], which),
                Err(GraphError::Unsupported(_))
            ));
        }
    }

    #[test]
    fn numbers_print_to_four_significant_figures() {
        assert_eq!(number(0.5), "0.5");
        assert_eq!(number(0.0), "0");
        assert_eq!(number(1.006_086_321_111_634_7), "1.006");
        assert_eq!(number(0.007_594), "0.007594");
        assert_eq!(number(1e-10), "1e-10");
        assert_eq!(number(-96485.33212), "-9.649e4");
        assert_eq!(number(-1_416_982.325_497_466_4), "-1.417e6");
        assert_eq!(number(3e7), "3e7");
        assert_eq!(number(f64::INFINITY), "inf");
    }
}
