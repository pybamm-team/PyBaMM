// PyO3 bindings require specific argument types that clippy flags incorrectly
#![allow(clippy::needless_pass_by_value)]

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashMap;
#[cfg(feature = "serialize")]
use std::path::PathBuf;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use numpy::PyArray1;
use pyo3::Borrowed;
use pyo3::prelude::*;
use pyo3::sync::RwLockExt;
use pyo3::types::{PyDict, PyType};

use pybamm_core::{
    Arena, ArrayData, CompiledExpr, CubicInterpolantData, DagRef, ExprInterpolantData,
    InputInterpolantData, InterpolantData, NdInterpolantData, Node, NodeId, Ordinate, ParamIdx,
    ParamRegistry, ReadExtents, Shape, infer_sizes, validate,
};

use crate::arrays::{IndexVector, RealVector};
use crate::compiled_function::CompileRequest;
use crate::dag_view::{DagView, parse_stage};
use crate::errors::{BindingResult, InvalidInputError, poisoned};

/// Wrapper type for the rust-core [`Arena`] struct
///
/// Frozen, so threads share it; a build waits, detached, for any call using the graph.
#[pyclass(frozen, module = "pybamm.rust")]
#[derive(Debug)]
pub struct ExprGraph {
    state: RwLock<GraphState>,
}

/// The arena an [`ExprGraph`] builds into, and the inputs registered in it.
#[derive(Debug)]
pub struct GraphState {
    arena: Arena,
    /// Names, registration indices and packed slots of the inputs in `arena`.
    params: ParamRegistry,
    /// The node each registered input was first built as, which a repeat lookup returns.
    input_nodes: HashMap<ParamIdx, NodeId>,
}

/// Wrapper type for the rust-core [`NodeId`] struct
#[pyclass(frozen, module = "pybamm.rust")]
pub struct Expr {
    node_id: NodeId,
    graph: Py<ExprGraph>,
}

impl std::fmt::Debug for Expr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Expr")
            .field("node_id", &self.node_id)
            .finish_non_exhaustive()
    }
}

impl Expr {
    /// Node id, validated to belong to `graph` so it cannot index the wrong arena.
    pub(crate) fn node_id_in(&self, graph: &Py<ExprGraph>) -> PyResult<NodeId> {
        if self.graph.is(graph) {
            Ok(self.node_id)
        } else {
            Err(InvalidInputError::new_err(
                "Expr belongs to a different ExprGraph than the graph being built into",
            ))
        }
    }
}

impl GraphState {
    fn new() -> Self {
        Self {
            arena: Arena::new(),
            params: ParamRegistry::new(),
            input_nodes: HashMap::new(),
        }
    }

    pub(crate) const fn arena(&self) -> &Arena {
        &self.arena
    }

    /// `raw` as a node of this graph, or an error if it is out of range.
    pub(crate) fn checked_root(&self, raw: u32) -> PyResult<NodeId> {
        let root = NodeId::from(raw);
        let n_nodes = self.arena.len();
        if root.index() >= n_nodes {
            return Err(InvalidInputError::new_err(format!(
                "_rebuild: root {raw} is out of range for a graph of {n_nodes} nodes"
            )));
        }
        Ok(root)
    }

    /// The arena as it stood when it held `n_nodes` nodes, which is a prefix of it, since
    /// nodes are only ever appended.
    pub(crate) fn arena_at(&self, n_nodes: usize) -> PyResult<Cow<'_, Arena>> {
        match n_nodes.cmp(&self.arena.len()) {
            Ordering::Equal => Ok(Cow::Borrowed(&self.arena)),
            Ordering::Less => {
                let mut prefix = Arena::new();
                for id in node_ids(&self.arena).take(n_nodes) {
                    let _ = prefix.alloc(self.arena[id].clone());
                }
                Ok(Cow::Owned(prefix))
            },
            Ordering::Greater => Err(InvalidInputError::new_err(format!(
                "n_nodes={n_nodes} exceeds the graph's {} nodes",
                self.arena.len()
            ))),
        }
    }

    /// The registry as it stood at `vp_len` registration indices (all of them for `None`),
    /// refusing a cut that drops an input the expression `reads`.
    pub(crate) fn registry_at(
        &self,
        vp_len: Option<usize>,
        reads: &ReadExtents,
    ) -> PyResult<ParamRegistry> {
        let Some(vp_len) = vp_len else {
            return Ok(self.params.clone());
        };
        let registry = self.params.truncated(vp_len).ok_or_else(|| {
            InvalidInputError::new_err(format!(
                "_rebuild: vp_len={vp_len} exceeds the graph's {} input indices",
                self.params.index_extent()
            ))
        })?;
        // Registration appends, so a dropped input's values sit past the kept ones.
        if reads.inputs > registry.packed_width().get() {
            let last_read = reads.inputs - 1;
            let name = self
                .params
                .registered()
                .find(|(_, _, slot)| {
                    (slot.offset.index()..slot.offset.index() + slot.width.index())
                        .contains(&last_read)
                })
                .map_or("<unregistered>", |(_, name, _)| name);
            return Err(InvalidInputError::new_err(format!(
                "_rebuild: the expression reads input '{name}', which vp_len={vp_len} excludes"
            )));
        }
        Ok(registry)
    }

    /// A `Concat` of `children`: one the graph already holds, else a new node.
    pub(crate) fn concat_of(&mut self, children: &[NodeId]) -> NodeId {
        let existing = node_ids(&self.arena)
            .rev()
            .find(|&id| matches!(&self.arena[id], Node::Concat(other) if other == children));
        existing.unwrap_or_else(|| self.arena.alloc(Node::Concat(children.to_vec())))
    }

    /// Validate that the graphs rooted at `roots` can be lowered safely, in one walk.
    pub(crate) fn check_supported(
        &self,
        roots: impl IntoIterator<Item = NodeId>,
    ) -> BindingResult<()> {
        Ok(validate(&self.arena, roots)?)
    }

    /// `root` compiled as built, unsimplified, once it is supported and its reads fit buffers
    /// of lengths `y`, `y_dot` and `inputs`.
    fn compile_as_built(
        &self,
        root: NodeId,
        method: &str,
        y: usize,
        y_dot: usize,
        inputs: usize,
    ) -> BindingResult<CompiledExpr> {
        self.check_supported([root])?;
        let dag = DagRef::new(&self.arena, root);
        check_read_extents(dag, method, y, y_dot, inputs)?;
        Ok(CompiledExpr::new(dag))
    }

    /// Where each element of `values` reads from, if it concatenates scalar input parameters
    /// and constants.
    fn ordinates(&self, values: NodeId) -> Option<Vec<Ordinate>> {
        let Node::Concat(children) = &self.arena[values] else {
            return None;
        };
        children
            .iter()
            .map(|&id| match self.arena[id] {
                Node::InputParameter {
                    index,
                    offset,
                    width: 1,
                    ..
                } => Some(Ordinate::Input { index, offset }),
                Node::Scalar(value) => Some(Ordinate::Constant(value)),
                _ => None,
            })
            .collect()
    }

    /// Refuse `values` unless it is supported and holds one element per knot.
    fn check_ordinate_width(&self, values: NodeId, n_knots: usize) -> BindingResult<()> {
        self.check_supported([values])?;
        let order = self.arena.topological_order_of([values]);
        let width = infer_sizes(&self.arena, &order)[values.index()];
        if width != n_knots {
            return Err(InvalidInputError::new_err(format!(
                "interpolant_1d_linear: y_data has width {width}; expected {n_knots}, one per knot"
            ))
            .into());
        }
        Ok(())
    }

    /// Replace this empty graph with the serialized arena `state`, rebuilding its registry.
    #[cfg(feature = "serialize")]
    fn restore(&mut self, state: &[u8]) -> BindingResult<()> {
        // Live `Expr`s and compiled artifacts hold ids into this arena; a swap would repoint them.
        if !self.arena.is_empty() {
            return Err(InvalidInputError::new_err(format!(
                "ExprGraph.__setstate__ restores into an empty graph only; this one has {} nodes",
                self.arena.len()
            ))
            .into());
        }
        let arena: Arena = bincode::deserialize(state).map_err(|e| {
            InvalidInputError::new_err(format!("ExprGraph deserialize failed: {e}"))
        })?;
        self.params = ParamRegistry::from_arena(&arena)?;
        self.input_nodes.clear();
        for id in node_ids(&arena) {
            if let Node::InputParameter { index, .. } = &arena[id] {
                self.input_nodes
                    .entry(ParamIdx::from_usize(*index))
                    .or_insert(id);
            }
        }
        self.arena = arena;
        Ok(())
    }
}

impl ExprGraph {
    /// Shared access, waiting detached while another thread builds into the graph.
    pub(crate) fn read(&self, py: Python<'_>) -> PyResult<RwLockReadGuard<'_, GraphState>> {
        self.state
            .read_py_attached(py)
            .map_err(|_| poisoned("ExprGraph"))
    }

    /// Exclusive access, waiting detached while another thread uses the graph.
    pub(crate) fn write(&self, py: Python<'_>) -> PyResult<RwLockWriteGuard<'_, GraphState>> {
        self.state
            .write_py_attached(py)
            .map_err(|_| poisoned("ExprGraph"))
    }

    /// Allocate `node` in `slf` and hand back its `Expr`.
    fn alloc(slf: Py<Self>, py: Python<'_>, node: Node) -> PyResult<Expr> {
        let id = slf.get().write(py)?.arena.alloc(node);
        Ok(Expr {
            node_id: id,
            graph: slf,
        })
    }

    /// Allocate `make(child)` after checking `a` belongs to `slf`.
    fn alloc_unary(
        slf: Py<Self>,
        py: Python<'_>,
        a: &Expr,
        make: impl FnOnce(NodeId) -> Node,
    ) -> PyResult<Expr> {
        let a_id = a.node_id_in(&slf)?;
        Self::alloc(slf, py, make(a_id))
    }

    /// Allocate `make(left, right)` after checking both operands belong to `slf`.
    fn alloc_binary(
        slf: Py<Self>,
        py: Python<'_>,
        a: &Expr,
        b: &Expr,
        make: impl FnOnce(NodeId, NodeId) -> Node,
    ) -> PyResult<Expr> {
        let a_id = a.node_id_in(&slf)?;
        let b_id = b.node_id_in(&slf)?;
        Self::alloc(slf, py, make(a_id, b_id))
    }

    /// Node ids of `exprs`, each checked to belong to `slf`.
    fn node_ids_in(slf: &Py<Self>, exprs: &[Bound<'_, Expr>]) -> PyResult<Vec<NodeId>> {
        exprs.iter().map(|e| e.get().node_id_in(slf)).collect()
    }
}

/// A linear interpolant's ordinates: one expression with an element per knot, or numbers.
enum LinearOrdinates<'py> {
    Expr(Bound<'py, Expr>),
    Fixed(RealVector<'py>),
}

impl<'py> FromPyObject<'_, 'py> for LinearOrdinates<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        // An expression first: refusing numbers as one costs one failed cast, while refusing an
        // expression as numbers would build an object array first.
        if let Ok(expr) = obj.extract() {
            return Ok(Self::Expr(expr));
        }
        obj.extract().map(Self::Fixed)
    }
}

/// Every node id of `arena`, in allocation order.
fn node_ids(arena: &Arena) -> impl DoubleEndedIterator<Item = NodeId> {
    (0..arena.len()).filter_map(|at| u32::try_from(at).ok().map(NodeId::from))
}

/// Reject a buffer shorter than `dag` reads, which would otherwise panic.
fn check_read_extents(
    dag: DagRef<'_>,
    method: &str,
    y: usize,
    y_dot: usize,
    inputs: usize,
) -> PyResult<()> {
    let extents = ReadExtents::scan(dag.arena(), dag.root());
    check_lengths(
        method,
        [
            ("y", y, extents.y),
            ("y_dot", y_dot, extents.y_dot.unwrap_or(0)),
            ("inputs", inputs, extents.inputs),
        ],
    )
}

/// Reject a buffer shorter than the expression reads, given `(name, got, needed)` for each.
pub fn check_lengths<'a>(
    method: &str,
    lengths: impl IntoIterator<Item = (&'a str, usize, usize)>,
) -> PyResult<()> {
    for (name, got, needed) in lengths {
        if got < needed {
            return Err(InvalidInputError::new_err(format!(
                "{method}: the expression reads {needed} value(s) of {name}, got {got}"
            )));
        }
    }
    Ok(())
}

#[pymethods]
impl ExprGraph {
    /// Bump when Python lowering needs a new graph member or when construction,
    /// signatures or semantics change incompatibly.
    #[classattr]
    const LOWERING_API_VERSION: u32 = 2;

    /// Each extension defines its own exception class, even when the names match.
    #[classattr]
    #[pyo3(name = "InvalidInputError")]
    fn invalid_input_error(py: Python<'_>) -> Bound<'_, PyType> {
        py.get_type::<InvalidInputError>()
    }

    #[new]
    fn new() -> Self {
        Self {
            state: RwLock::new(GraphState::new()),
        }
    }

    fn scalar(slf: Py<Self>, py: Python<'_>, value: f64) -> PyResult<Expr> {
        Self::alloc(slf, py, Node::Scalar(value))
    }

    fn time(slf: Py<Self>, py: Python<'_>) -> PyResult<Expr> {
        Self::alloc(slf, py, Node::Time)
    }

    fn state_vector(
        slf: Py<Self>,
        py: Python<'_>,
        start: usize,
        end: usize,
    ) -> BindingResult<Expr> {
        let node = Node::state_vector(start, end)?;
        Ok(Self::alloc(slf, py, node)?)
    }

    fn state_vector_dot(
        slf: Py<Self>,
        py: Python<'_>,
        start: usize,
        end: usize,
    ) -> BindingResult<Expr> {
        let node = Node::state_vector_dot(start, end)?;
        Ok(Self::alloc(slf, py, node)?)
    }

    /// Total packed width of the registered inputs (the stacked `p` length).
    fn n_inputs(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.read(py)?.params.packed_width().get())
    }

    /// Registration index (not packed offset) of `name`, or `None` if unregistered.
    fn input_index(&self, py: Python<'_>, name: &str) -> PyResult<Option<usize>> {
        Ok(self.read(py)?.params.index_of(name).map(ParamIdx::index))
    }

    /// Number of nodes in the expression arena.
    #[getter]
    fn n_nodes(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.read(py)?.arena.len())
    }

    /// Register a named input parameter of `width` packed values, or look up its node.
    #[pyo3(signature = (name, width = 1))]
    fn input_parameter(
        slf: Py<Self>,
        py: Python<'_>,
        name: &str,
        width: usize,
    ) -> BindingResult<Expr> {
        let id = {
            let mut guard = slf.get().write(py)?;
            let GraphState {
                arena,
                params,
                input_nodes,
            } = &mut *guard;
            let (index, slot) = params.register(name, width)?;
            let id = *input_nodes.entry(index).or_insert_with(|| {
                arena.alloc(Node::InputParameter {
                    name: name.to_string(),
                    index: index.index(),
                    offset: slot.offset.index(),
                    width: slot.width.index(),
                })
            });
            drop(guard);
            id
        };
        Ok(Expr {
            node_id: id,
            graph: slf,
        })
    }

    fn array(slf: Py<Self>, py: Python<'_>, data: RealVector<'_>) -> BindingResult<Expr> {
        let values = data.values().into_owned();
        let len = values.len();
        let array = ArrayData::try_new(values, Shape::vector(len))?;
        Ok(Self::alloc(slf, py, Node::Array(Box::new(array)))?)
    }

    /// Dense matrix constant from row-major data (rows × cols).
    fn dense_matrix(
        slf: Py<Self>,
        py: Python<'_>,
        data: RealVector<'_>,
        rows: usize,
        cols: usize,
    ) -> BindingResult<Expr> {
        let values = data.values().into_owned();
        let array = ArrayData::try_new(values, Shape::matrix(rows, cols))?;
        Ok(Self::alloc(slf, py, Node::Array(Box::new(array)))?)
    }

    fn add(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::Add)
    }

    fn sub(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::Sub)
    }

    fn mul(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::Mul)
    }

    fn div(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::Div)
    }

    fn neg(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Neg)
    }

    fn abs(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Abs)
    }

    fn pow(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::Pow)
    }

    fn sqrt(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Sqrt)
    }

    fn exp(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Exp)
    }

    fn log(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Log)
    }

    fn sin(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Sin)
    }

    fn cos(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Cos)
    }

    fn tanh(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Tanh)
    }

    fn sinh(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Sinh)
    }

    fn cosh(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Cosh)
    }

    fn arcsinh(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Arcsinh)
    }

    fn arctan(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Arctan)
    }

    fn erf(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Erf)
    }

    fn sign(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Sign)
    }

    fn floor(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Floor)
    }

    fn ceiling(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::Ceiling)
    }

    fn max_reduce(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::MaxReduce)
    }

    fn min_reduce(slf: Py<Self>, py: Python<'_>, a: &Expr) -> PyResult<Expr> {
        Self::alloc_unary(slf, py, a, Node::MinReduce)
    }

    /// Build a 1D linear interpolant over `x_data`.
    ///
    /// `y_data` holds its ordinates: numbers, or one expression with an element per knot. A
    /// concatenation of scalar input parameters and constants is read in place, the parameters
    /// in any registration order, and constants alone make the fixed table; any other expression
    /// is evaluated as the table's values.
    fn interpolant_1d_linear(
        slf: Py<Self>,
        py: Python<'_>,
        x_data: RealVector<'_>,
        y_data: LinearOrdinates<'_>,
        child: &Expr,
    ) -> BindingResult<Expr> {
        let child_id = child.node_id_in(&slf)?;
        let x_data = x_data.values().into_owned();
        let values = match y_data {
            LinearOrdinates::Fixed(y_data) => {
                let data = InterpolantData::try_new(x_data, y_data.values().into_owned())?;
                let node = Node::Interpolant1DLinear {
                    data: Box::new(data),
                    child: child_id,
                };
                return Ok(Self::alloc(slf, py, node)?);
            },
            LinearOrdinates::Expr(values) => values.get().node_id_in(&slf)?,
        };
        let node = {
            let graph = slf.get().read(py)?;
            graph.check_ordinate_width(values, x_data.len())?;
            if let Some(ordinates) = graph.ordinates(values) {
                let constants: Option<Vec<f64>> = ordinates
                    .iter()
                    .map(|ordinate| match *ordinate {
                        Ordinate::Constant(value) => Some(value),
                        Ordinate::Input { .. } => None,
                    })
                    .collect();
                if let Some(y_data) = constants {
                    // No inputs to read: the fixed table of the same values.
                    Node::Interpolant1DLinear {
                        data: Box::new(InterpolantData::try_new(x_data, y_data)?),
                        child: child_id,
                    }
                } else {
                    Node::InputInterpolant1DLinear {
                        data: Box::new(InputInterpolantData::try_new(x_data, ordinates)?),
                        child: child_id,
                    }
                }
            } else {
                Node::ExprInterpolant1DLinear {
                    data: Box::new(ExprInterpolantData::try_new(x_data)?),
                    values,
                    child: child_id,
                }
            }
        };
        Ok(Self::alloc(slf, py, node)?)
    }

    /// Build a 1D cubic/pchip interpolant.
    ///
    /// `coeffs` is flat row-major `[c0,c1,c2,c3, c0,c1,c2,c3, ...]`, four per segment.
    fn interpolant_1d_cubic(
        slf: Py<Self>,
        py: Python<'_>,
        breakpoints: RealVector<'_>,
        coeffs: RealVector<'_>,
        child: &Expr,
    ) -> BindingResult<Expr> {
        let child_id = child.node_id_in(&slf)?;
        let data = CubicInterpolantData::try_from_flat(
            breakpoints.values().into_owned(),
            &coeffs.values(),
        )?;
        let node = Node::Interpolant1DCubic {
            data: Box::new(data),
            child: child_id,
        };
        Ok(Self::alloc(slf, py, node)?)
    }

    /// Build an N-D (2 or 3 axis) tensor-product interpolant, one child per axis.
    ///
    /// `coeffs` is cell-major (axis-0 slowest), then `order^ndim` ascending power
    /// coeffs per cell; `order` is 2 (multilinear) or 4 (tensor cubic).
    fn interpolant_nd(
        slf: Py<Self>,
        py: Python<'_>,
        breakpoints: Vec<RealVector<'_>>,
        coeffs: RealVector<'_>,
        order: usize,
        children: Vec<Bound<'_, Expr>>,
    ) -> BindingResult<Expr> {
        let order_u32 = u32::try_from(order).map_err(|_| {
            InvalidInputError::new_err(format!("interpolant_nd: order {order} is too large"))
        })?;
        let breakpoints = breakpoints
            .iter()
            .map(|axis| axis.values().into_owned())
            .collect();
        let data =
            NdInterpolantData::try_new(breakpoints, coeffs.values().into_owned(), order_u32)?;
        let child_ids = Self::node_ids_in(&slf, &children)?;
        let node = Node::interpolant_nd(data, child_ids)?;
        Ok(Self::alloc(slf, py, node)?)
    }

    fn index(
        slf: Py<Self>,
        py: Python<'_>,
        child: &Expr,
        start: usize,
        end: usize,
    ) -> BindingResult<Expr> {
        let child_id = child.node_id_in(&slf)?;
        let node = Node::index(child_id, start, end)?;
        Ok(Self::alloc(slf, py, node)?)
    }

    fn concat(slf: Py<Self>, py: Python<'_>, children: Vec<Bound<'_, Expr>>) -> PyResult<Expr> {
        let child_ids = Self::node_ids_in(&slf, &children)?;
        Self::alloc(slf, py, Node::Concat(child_ids))
    }

    fn matmul(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::MatMul)
    }

    fn minimum(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::Minimum)
    }

    fn maximum(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::Maximum)
    }

    fn modulo(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::Modulo)
    }

    fn hypot(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::Hypot)
    }

    fn equal_heaviside(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::EqualHeaviside)
    }

    fn not_equal_heaviside(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::NotEqualHeaviside)
    }

    fn equality(slf: Py<Self>, py: Python<'_>, a: &Expr, b: &Expr) -> PyResult<Expr> {
        Self::alloc_binary(slf, py, a, b, Node::Equality)
    }

    /// Conditional expression; branch i (1-based) is active when i - 0.5 < selector < i + 0.5.
    ///
    /// With no branch active (a selector out of range, exactly i + 0.5, or NaN), the result is
    /// zero.
    fn conditional(
        slf: Py<Self>,
        py: Python<'_>,
        selector: &Expr,
        branches: Vec<Bound<'_, Expr>>,
    ) -> BindingResult<Expr> {
        let selector_id = selector.node_id_in(&slf)?;
        let branch_ids = Self::node_ids_in(&slf, &branches)?;
        let node = Node::conditional(selector_id, branch_ids)?;
        Ok(Self::alloc(slf, py, node)?)
    }

    fn sparse_matrix(
        slf: Py<Self>,
        py: Python<'_>,
        indptr: IndexVector,
        indices: IndexVector,
        data: RealVector<'_>,
        rows: usize,
        cols: usize,
    ) -> BindingResult<Expr> {
        let csr = pybamm_core::CsrData::try_new(
            indptr.0,
            indices.0,
            data.values().into_owned(),
            Shape::matrix(rows, cols),
        )?;
        Ok(Self::alloc(slf, py, Node::SparseMatrix(Box::new(csr)))?)
    }

    /// Evaluate a one-element `expr` at one point, as built: no simplification runs first.
    fn eval_to_float(
        slf: Py<Self>,
        py: Python<'_>,
        expr: &Expr,
        t: f64,
        y: RealVector<'_>,
        y_dot: RealVector<'_>,
        inputs: RealVector<'_>,
    ) -> BindingResult<f64> {
        let node_id = expr.node_id_in(&slf)?;
        let (y, y_dot, inputs) = (y.values(), y_dot.values(), inputs.values());
        let compiled = slf.get().read(py)?.compile_as_built(
            node_id,
            "eval_to_float",
            y.len(),
            y_dot.len(),
            inputs.len(),
        )?;
        if compiled.output_len() != 1 {
            return Err(InvalidInputError::new_err(format!(
                "eval_to_float: expression evaluates to {} values, not one; use eval_to_array",
                compiled.output_len()
            ))
            .into());
        }
        let mut scratch = vec![0.0; compiled.scratch_len()];
        Ok(compiled.eval(&mut scratch, t, &y, &y_dot, &inputs)[0])
    }

    /// Evaluate `expr` at one point into a new array, as built: no simplification runs first.
    fn eval_to_array<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        expr: &Expr,
        t: f64,
        y: RealVector<'_>,
        y_dot: RealVector<'_>,
        inputs: RealVector<'_>,
    ) -> BindingResult<Bound<'py, PyArray1<f64>>> {
        let node_id = expr.node_id_in(&slf)?;
        let (y, y_dot, inputs) = (y.values(), y_dot.values(), inputs.values());
        let compiled = slf.get().read(py)?.compile_as_built(
            node_id,
            "eval_to_array",
            y.len(),
            y_dot.len(),
            inputs.len(),
        )?;
        let mut scratch = vec![0.0; compiled.scratch_len()];
        let result = compiled.eval(&mut scratch, t, &y, &y_dot, &inputs);
        Ok(PyArray1::from_slice(py, result))
    }

    /// The graph `roots` reach at a compilation `stage`, carrying `track` along.
    ///
    /// `stage` is `"built"`, `"simplified"`, `"jvp_y"` or `"jvp_p"`; tracked nodes survive
    /// every rewrite, so a caller can find them again.
    #[pyo3(signature = (roots, stage = "built", track = None))]
    fn view<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        roots: Vec<Bound<'py, Expr>>,
        stage: &str,
        track: Option<Vec<Bound<'py, Expr>>>,
    ) -> BindingResult<DagView> {
        let stage = parse_stage(stage)?;
        if roots.is_empty() {
            return Err(InvalidInputError::new_err("view requires at least one root").into());
        }
        let root_ids = Self::node_ids_in(&slf, &roots)?;
        let tracked_ids = Self::node_ids_in(&slf, &track.unwrap_or_default())?;
        let graph = slf.get().read(py)?;
        let arena = graph.arena();
        // Simplifying and differentiating are compile-scale work.
        let staged =
            py.detach(|| pybamm_core::inspect::stage(arena, &root_ids, &tracked_ids, stage))?;
        let vp_len = graph.params.index_extent();
        drop(graph);
        Ok(DagView::new(staged, vp_len))
    }

    /// Compile a model using this graph's own native types.
    #[pyo3(signature = (
        expr, mass_data, mass_indptr, mass_indices,
        sens_param_indices = IndexVector::default(), output_exprs = vec![],
        algebraic_expr = None, algebraic_variable_indices = IndexVector::default(),
        event_exprs = vec![], upsampling_expr = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_model(
        slf: Py<Self>,
        py: Python<'_>,
        expr: &Expr,
        mass_data: RealVector<'_>,
        mass_indptr: IndexVector,
        mass_indices: IndexVector,
        sens_param_indices: IndexVector,
        output_exprs: Vec<Bound<'_, Expr>>,
        algebraic_expr: Option<&Expr>,
        algebraic_variable_indices: IndexVector,
        event_exprs: Vec<Bound<'_, Expr>>,
        upsampling_expr: Option<&Expr>,
    ) -> BindingResult<crate::model::CompiledModel> {
        crate::model::CompiledModel::from_expr(
            py,
            slf,
            expr,
            mass_data,
            mass_indptr,
            mass_indices,
            sens_param_indices,
            output_exprs,
            algebraic_expr,
            algebraic_variable_indices,
            event_exprs,
            upsampling_expr,
        )
    }

    /// Compile an expression into an immutable, shareable `CompiledFunction`.
    ///
    /// `n_states` overrides the scanned state extent, e.g. to the full system width.
    #[pyo3(signature = (expr, name = None, n_states = None))]
    fn compile(
        slf: Py<Self>,
        py: Python<'_>,
        expr: &Expr,
        name: Option<String>,
        n_states: Option<usize>,
    ) -> BindingResult<crate::compiled_function::CompiledFunction> {
        let node_id = expr.node_id_in(&slf)?;
        let request = CompileRequest {
            name,
            n_states,
            vp_len: None,
        };
        crate::compiled_function::CompiledFunction::build(py, slf, node_id, request)
    }

    /// Compile a named set of outputs into one shared tape as a `CompiledFunction`.
    #[pyo3(signature = (outputs, name = None, n_states = None))]
    fn compile_outputs(
        slf: Py<Self>,
        py: Python<'_>,
        outputs: &Bound<'_, PyDict>,
        name: Option<String>,
        n_states: Option<usize>,
    ) -> BindingResult<crate::compiled_function::CompiledFunction> {
        let (names, ids): (Vec<String>, Vec<NodeId>) = outputs
            .iter()
            .map(|(key, value)| {
                let name = key.extract::<String>()?;
                let id = value.cast::<Expr>()?.get().node_id_in(&slf)?;
                Ok((name, id))
            })
            .collect::<PyResult<_>>()?;
        if ids.is_empty() {
            return Err(
                InvalidInputError::new_err("compile_outputs requires at least one output").into(),
            );
        }
        let request = CompileRequest {
            name,
            n_states,
            vp_len: None,
        };
        crate::compiled_function::CompiledFunction::build_outputs(py, slf, names, ids, request)
    }

    /// Write the graph `expr` reaches to `path` as a serialized `DagSnapshot`.
    ///
    /// `n_states` overrides the scanned state extent, e.g. to the full system width; the
    /// packed input width is the graph's.
    #[cfg(feature = "serialize")]
    #[pyo3(signature = (expr, path, model_name, n_states = None))]
    fn dump_dag(
        slf: Py<Self>,
        py: Python<'_>,
        expr: &Expr,
        path: PathBuf,
        model_name: &str,
        n_states: Option<usize>,
    ) -> BindingResult<()> {
        let node_id = expr.node_id_in(&slf)?;
        let snapshot = {
            let graph = slf.get().read(py)?;
            graph.check_supported([node_id])?;
            let dag = DagRef::new(&graph.arena, node_id);
            let extent = ReadExtents::scan(dag.arena(), dag.root()).n_states();
            pybamm_core::DagSnapshot {
                dag: pybamm_core::dce(dag),
                n_states: pybamm_core::resolve_state_count(n_states, extent)?,
                packed_input_width: graph.params.packed_width(),
                mass_matrix: None,
                model_name: model_name.to_string(),
            }
        };
        std::fs::write(path, snapshot.to_bytes()).map_err(PyErr::from)?;
        Ok(())
    }

    /// Serialize the graph to bytes (pickle protocol).
    ///
    /// The arena alone: the registry is rebuilt from its `InputParameter` nodes, so the two
    /// cannot disagree.
    #[cfg(feature = "serialize")]
    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let bytes = bincode::serialize(&self.read(py)?.arena)
            .map_err(|e| InvalidInputError::new_err(format!("ExprGraph serialize failed: {e}")))?;
        Ok(pyo3::types::PyBytes::new(py, &bytes))
    }

    /// Restore the graph from bytes (pickle protocol), into a fresh graph only.
    #[cfg(feature = "serialize")]
    fn __setstate__(&self, py: Python<'_>, state: &[u8]) -> BindingResult<()> {
        self.write(py)?.restore(state)
    }
}

#[pymethods]
impl Expr {
    #[getter]
    const fn id(&self) -> u32 {
        self.node_id.raw()
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        ExprGraph::add(self.graph.clone_ref(py), py, self, other)
    }

    fn __sub__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        ExprGraph::sub(self.graph.clone_ref(py), py, self, other)
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        ExprGraph::mul(self.graph.clone_ref(py), py, self, other)
    }

    fn __truediv__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        ExprGraph::div(self.graph.clone_ref(py), py, self, other)
    }

    fn __pow__(
        &self,
        py: Python<'_>,
        other: &Self,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "pow() with a modulus is not supported for Expr",
            ));
        }
        ExprGraph::pow(self.graph.clone_ref(py), py, self, other)
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        ExprGraph::neg(self.graph.clone_ref(py), py, self)
    }
}

#[cfg(all(test, feature = "serialize"))]
mod tests {
    use super::*;

    #[test]
    fn restore_fills_only_an_empty_graph() {
        let mut source = GraphState::new();
        let _ = source.arena.alloc(Node::Time);
        let state = bincode::serialize(&source.arena).expect("an arena serializes");

        let mut fresh = GraphState::new();
        assert!(fresh.restore(&state).is_ok());
        assert_eq!(fresh.arena.len(), 1);
        assert!(
            fresh.restore(&state).is_err(),
            "a populated graph must refuse a new arena"
        );
        assert_eq!(fresh.arena.len(), 1);
    }
}
