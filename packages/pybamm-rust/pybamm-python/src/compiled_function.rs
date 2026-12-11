//! `CompiledFunction`: the central prepared artifact.

// PyO3 bindings require specific argument types that clippy flags incorrectly
#![allow(clippy::needless_pass_by_value)]

use std::sync::Arc;

use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyMapping, PySlice, PyTuple};

use pybamm_core::trajectory::{HermiteKnots, Jvp, Points, TrajectoryScratch, TrajectoryTape};
use pybamm_core::{CompiledExpr, JacobianData, NodeId, ValidatedRoots, Wrt};

use crate::arrays::{RealMatrix, RealOutput, RealVector, column_major};
use crate::errors::{BindingResult, InvalidInputError};
use crate::expr::{ExprGraph, GraphState};
use crate::function_metadata::FunctionMetadata;
use crate::jacobian::CompiledJacobian;
use crate::release;
use crate::scratch_pool::ScratchPool;

/// The `_rebuild` argument tuple, in its parameter order.
type RebuildArgs = (
    Py<ExprGraph>,
    u32,
    Option<String>,
    Option<usize>,
    usize,
    Option<Vec<String>>,
    Option<Vec<usize>>,
);

/// Which rows of a multi-output tape belong to which declared name.
#[derive(Debug, Clone)]
struct OutputLayout {
    names: Vec<String>,
    lens: Vec<usize>,
}

impl OutputLayout {
    /// Pair each output name with its length, refusing lengths that don't sum to `output_len`.
    fn new(names: Vec<String>, lens: Vec<usize>, output_len: usize) -> PyResult<Self> {
        if names.len() != lens.len() {
            return Err(InvalidInputError::new_err(format!(
                "output layout: {} name(s) but {} length(s)",
                names.len(),
                lens.len()
            )));
        }
        // Checked, so pickled lengths cannot wrap around to the tape's length.
        let Some(total) = lens
            .iter()
            .try_fold(0_usize, |sum, &len| sum.checked_add(len))
        else {
            return Err(InvalidInputError::new_err(
                "output layout: the declared lengths overflow",
            ));
        };
        if total != output_len {
            return Err(InvalidInputError::new_err(format!(
                "output layout: the declared lengths tile {total} value(s) but the \
                 compiled tape produces {output_len}"
            )));
        }
        Ok(Self { names, lens })
    }

    /// `(offset, len)` per output, in declared order.
    fn spans(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.lens.iter().scan(0, |offset, &len| {
            let start = *offset;
            *offset += len;
            Some((start, len))
        })
    }
}

/// What a caller asks of a compile, beyond the graph and its roots.
#[derive(Debug)]
pub struct CompileRequest {
    /// The function's name, for errors and introspection.
    pub(crate) name: Option<String>,
    /// States the function takes, at least as many as it reads; that many for `None`.
    pub(crate) n_states: Option<usize>,
    /// Inputs it takes, those registered below this index; every one the graph holds for
    /// `None`.
    pub(crate) vp_len: Option<usize>,
}

impl CompileRequest {
    /// What a function compiled from `source`'s one root takes and returns, refusing one that
    /// reads more states than [`Self::n_states`] or an input [`Self::vp_len`] drops.
    fn metadata(
        self,
        graph: &GraphState,
        source: &ValidatedRoots,
    ) -> BindingResult<FunctionMetadata> {
        let (reads, output_len) = (source.reads(0), source.output_len(0));
        let n_states = resolve_n_states(reads.n_states(), self.n_states, self.name.as_deref())?;
        Ok(FunctionMetadata {
            params: graph.registry_at(self.vp_len, &reads)?,
            n_states,
            uses_y_dot: reads.y_dot.is_some(),
            output_len,
            name: self.name,
        })
    }
}

/// One expression compiled into one tape: `f(t, y, p)`, plus `y_dot` when read.
///
/// `p` is a name-keyed mapping or an already-packed array; derivatives are memoised.
#[pyclass(frozen, module = "pybamm.rust")]
pub struct CompiledFunction {
    expr: Arc<CompiledExpr>,
    metadata: FunctionMetadata,
    pool: ScratchPool<Box<[f64]>>,
    /// Retained for lazy derivation (jacobian/jvp).
    graph: Py<ExprGraph>,
    root: NodeId,
    /// Row layout when compiled from named outputs.
    layout: Option<OutputLayout>,
    /// Derivatives, each built once on first use, however many threads ask for it at once.
    tangent_y: PyOnceLock<CompiledExpr>,
    tangent_p: PyOnceLock<CompiledExpr>,
    /// Working space for the JVPs, which evaluate one point at a time.
    jvp_pool: ScratchPool<TrajectoryScratch>,
    jac_y: PyOnceLock<Py<CompiledJacobian>>,
    jac_p: PyOnceLock<Py<CompiledJacobian>>,
}

impl std::fmt::Debug for CompiledFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledFunction")
            .field("metadata", &self.metadata)
            .finish_non_exhaustive()
    }
}

impl CompiledFunction {
    /// Compile `root` of `graph`, refusing a graph the core cannot lower or one `request`
    /// refuses.
    pub(crate) fn build(
        py: Python<'_>,
        graph: Py<ExprGraph>,
        root: NodeId,
        request: CompileRequest,
    ) -> BindingResult<Self> {
        let g = graph.get().read(py)?;
        // A reachable copy, so simplifying leaves the retained graph untouched.
        let source = ValidatedRoots::new(g.arena(), &[root])?;
        let metadata = request.metadata(&g, &source)?;
        drop(g);
        Ok(Self::compile_validated(py, graph, root, source, metadata))
    }

    /// Compile `source`, the validated copy of `root`.
    fn compile_validated(
        py: Python<'_>,
        graph: Py<ExprGraph>,
        root: NodeId,
        source: ValidatedRoots,
        metadata: FunctionMetadata,
    ) -> Self {
        let expr = py.detach(|| source.simplify().root(0).primal());
        Self {
            expr: Arc::new(expr),
            metadata,
            pool: ScratchPool::default(),
            graph,
            root,
            layout: None,
            tangent_y: PyOnceLock::new(),
            tangent_p: PyOnceLock::new(),
            jvp_pool: ScratchPool::default(),
            jac_y: PyOnceLock::new(),
            jac_p: PyOnceLock::new(),
        }
    }

    /// Compile named outputs into one tape via a `Concat`, so shared subexpressions run once.
    pub(crate) fn build_outputs(
        py: Python<'_>,
        graph: Py<ExprGraph>,
        names: Vec<String>,
        ids: Vec<NodeId>,
        request: CompileRequest,
    ) -> BindingResult<Self> {
        let (root, source, metadata, layout) = {
            let mut g = graph.get().write(py)?;
            let outputs = ValidatedRoots::new(g.arena(), &ids)?;
            let lens = (0..ids.len())
                .map(|index| outputs.output_len(index))
                .collect();
            // Joined in the copy and checked first, so a refused call leaves the graph as it was.
            let source = outputs.concatenated()?;
            let metadata = request.metadata(&g, &source)?;
            let layout = OutputLayout::new(names, lens, metadata.output_len)?;
            // Kept in the graph, which `_rebuild` and the derivatives compile from.
            (g.concat_of(&ids), source, metadata, layout)
        };
        let mut this = Self::compile_validated(py, graph, root, source, metadata);
        this.layout = Some(layout);
        Ok(this)
    }

    /// A view sharing `expr`, which a model compiled from `root` over `metadata.n_states`
    /// states once it refused a root reading past them.
    pub(crate) fn from_shared(
        expr: Arc<CompiledExpr>,
        graph: Py<ExprGraph>,
        root: NodeId,
        metadata: FunctionMetadata,
    ) -> Self {
        Self {
            expr,
            metadata,
            pool: ScratchPool::default(),
            graph,
            root,
            layout: None,
            tangent_y: PyOnceLock::new(),
            tangent_p: PyOnceLock::new(),
            jvp_pool: ScratchPool::default(),
            jac_y: PyOnceLock::new(),
            jac_p: PyOnceLock::new(),
        }
    }

    /// Evaluate at one point into `out`, after checking every argument's length.
    fn eval_inner(
        &self,
        py: Python<'_>,
        t: f64,
        y: &[f64],
        p: &[f64],
        y_dot: Option<&[f64]>,
        out: &mut [f64],
    ) -> PyResult<()> {
        self.metadata
            .check_len("y", y.len(), self.metadata.n_states)?;
        if self.metadata.uses_y_dot {
            match y_dot {
                Some(yd) => self
                    .metadata
                    .check_len("y_dot", yd.len(), self.metadata.n_states)?,
                None => {
                    return Err(InvalidInputError::new_err(format!(
                        "{}: expression uses y_dot; pass y_dot=",
                        self.metadata.display_name()
                    )));
                },
            }
        }
        let scratch_len = self.expr.scratch_len();
        release::detach_if_long(py, self.expr.ir().estimated_element_count(), || {
            let mut scratch = self.pool.acquire_buffer(scratch_len);
            self.expr
                .eval_into(&mut scratch, t, y, y_dot.unwrap_or(&[]), p, out);
            self.pool.release(scratch);
        });
        Ok(())
    }

    /// The tangent tape for `wrt`, derived on first use.
    fn tangent_tape(&self, py: Python<'_>, wrt: Wrt) -> PyResult<&CompiledExpr> {
        let cell = match wrt {
            Wrt::States => &self.tangent_y,
            Wrt::Params => &self.tangent_p,
        };
        cell.get_or_try_init(py, || {
            let source = self.source(py)?;
            Ok(py.detach(|| source.simplify().root(0).tangent_tape(wrt)))
        })
    }

    /// The JVP along the states, plus along `vp` over the inputs when given, with the elements
    /// its tapes process at one point; derives the tangent tapes it needs.
    fn jvp_of<'a>(&'a self, py: Python<'_>, vp: Option<&'a [f64]>) -> PyResult<(Jvp<'a>, usize)> {
        let along_y = self.tangent_tape(py, Wrt::States)?;
        let along_p = vp
            .map(|vp| self.tangent_tape(py, Wrt::Params).map(|tape| (tape, vp)))
            .transpose()?;
        let estimated_element_count = along_y
            .ir()
            .estimated_element_count()
            .saturating_add(along_p.map_or(0, |(tape, _)| tape.ir().estimated_element_count()));
        Ok((Jvp::new(along_y, along_p), estimated_element_count))
    }

    /// The primal tape, walking several points at once.
    fn trajectory_tape(&self) -> PyResult<TrajectoryTape<'_>> {
        TrajectoryTape::new(&self.expr).map_err(|err| InvalidInputError::new_err(err.to_string()))
    }

    /// A validated, reachable copy of the retained root, for a derivative to simplify then
    /// differentiate.
    ///
    /// Re-simplifying it, as the primal tape was, keeps each derivative in step with the
    /// primal. That repeats work once per derivative, rather than holding the simplified
    /// graph for the function's lifetime.
    fn source(&self, py: Python<'_>) -> BindingResult<ValidatedRoots> {
        let g = self.graph.get().read(py)?;
        Ok(ValidatedRoots::new(g.arena(), &[self.root])?)
    }

    /// `wrt` as what a derivative is taken with respect to: `"y"` or `"p"`.
    fn parse_wrt(&self, wrt: &str) -> PyResult<Wrt> {
        match wrt {
            "y" => Ok(Wrt::States),
            "p" => Ok(Wrt::Params),
            other => Err(InvalidInputError::new_err(format!(
                "{}: wrt must be 'y' or 'p', got {other:?}",
                self.metadata.display_name()
            ))),
        }
    }
}

#[pymethods]
impl CompiledFunction {
    #[pyo3(signature = (t, y, p, y_dot = None))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        y: RealVector<'_>,
        p: &Bound<'_, PyAny>,
        y_dot: Option<RealVector<'_>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let p = self.metadata.extract_p(p)?;
        let packed = p.values();
        let mut out = vec![0.0; self.metadata.output_len];
        let y_dot = y_dot.as_ref().map(RealVector::values);
        self.eval_inner(py, t, &y.values(), &packed, y_dot.as_deref(), &mut out)?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// Alias for `__call__`.
    #[pyo3(signature = (t, y, p, y_dot = None))]
    fn eval<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        y: RealVector<'_>,
        p: &Bound<'_, PyAny>,
        y_dot: Option<RealVector<'_>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.__call__(py, t, y, p, y_dot)
    }

    /// Evaluate into `out`, a contiguous, writeable array of `output_len` values.
    #[pyo3(signature = (t, y, p, out, y_dot = None))]
    fn eval_into(
        &self,
        py: Python<'_>,
        t: f64,
        y: RealVector<'_>,
        p: &Bound<'_, PyAny>,
        mut out: RealOutput<'_>,
        y_dot: Option<RealVector<'_>>,
    ) -> PyResult<()> {
        let p = self.metadata.extract_p(p)?;
        let packed = p.values();
        let out = out.values()?;
        self.metadata
            .check_len("out", out.len(), self.metadata.output_len)?;
        let y_dot = y_dot.as_ref().map(RealVector::values);
        self.eval_inner(py, t, &y.values(), &packed, y_dot.as_deref(), out)
    }

    /// Pack a {name: value} mapping into the stacked input layout.
    fn pack<'py>(
        &self,
        py: Python<'py>,
        mapping: &Bound<'_, PyMapping>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(PyArray1::from_vec(py, self.metadata.pack(mapping)?))
    }

    #[getter]
    fn input_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.metadata.params.names())
    }
    /// Length of a `vp` direction: one entry per input registration index, not the packed
    /// input width.
    #[getter]
    const fn vp_len(&self) -> usize {
        self.metadata.vp_len()
    }
    #[getter]
    const fn n_states(&self) -> usize {
        self.metadata.n_states
    }
    #[getter]
    const fn output_len(&self) -> usize {
        self.metadata.output_len
    }
    /// Declared output names, or `None` for a single-expression function.
    #[getter]
    fn output_names<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.layout
            .as_ref()
            .map(|layout| PyTuple::new(py, &layout.names))
            .transpose()
    }
    /// Rows each declared output owns, ordered as `output_names`.
    #[getter]
    fn output_lens<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.layout
            .as_ref()
            .map(|layout| PyTuple::new(py, &layout.lens))
            .transpose()
    }
    /// One view (not a copy) per declared output, sliced along the leading axis.
    fn split<'py>(&self, values: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let Some(layout) = self.layout.as_ref() else {
            return Err(InvalidInputError::new_err(format!(
                "{}: split needs named outputs; this function was compiled from a \
                 single expression",
                self.metadata.display_name()
            )));
        };
        let n_rows: usize = values
            .getattr("shape")
            .and_then(|shape| shape.get_item(0))
            .and_then(|rows| rows.extract())
            .map_err(|_| {
                InvalidInputError::new_err(format!(
                    "{}: split expects an array with a leading axis of {} row(s)",
                    self.metadata.display_name(),
                    self.metadata.output_len
                ))
            })?;
        if n_rows != self.metadata.output_len {
            return Err(InvalidInputError::new_err(format!(
                "{}: split expects {} row(s), got {}",
                self.metadata.display_name(),
                self.metadata.output_len,
                n_rows
            )));
        }
        let py = values.py();
        layout
            .spans()
            .map(|(offset, len)| {
                let rows = PySlice::new(
                    py,
                    isize::try_from(offset).unwrap_or(isize::MAX),
                    isize::try_from(offset + len).unwrap_or(isize::MAX),
                    1,
                );
                values.get_item(rows)
            })
            .collect()
    }
    #[getter]
    const fn uses_y_dot(&self) -> bool {
        self.metadata.uses_y_dot
    }
    #[getter]
    fn name(&self) -> Option<String> {
        self.metadata.name.clone()
    }
    /// Instruction count excluding conditional branch blocks (one dispatch each).
    #[getter]
    fn n_instructions(&self) -> usize {
        self.expr.ir().common_instruction_count()
    }
    /// Raw tape length, branch blocks included.
    #[getter]
    fn n_instructions_total(&self) -> usize {
        self.expr.ir().instructions().len()
    }
    /// How many dispatches `n_instructions` includes, one per conditional.
    #[getter]
    fn n_dispatches(&self) -> usize {
        self.expr.ir().dispatch_count()
    }
    /// Per-branch block lengths, in tape order.
    #[getter]
    fn branch_block_lens<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.expr.ir().branch_block_lens())
    }

    /// Forward-mode JVP: df/dy @ vy (+ df/dp @ vp when given).
    #[pyo3(signature = (t, y, p, vy, vp = None))]
    fn jvp<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        y: RealVector<'_>,
        p: &Bound<'_, PyAny>,
        vy: RealVector<'_>,
        vp: Option<RealVector<'_>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.metadata.reject_y_dot("jvp")?;
        let p = self.metadata.extract_p(p)?;
        let packed = p.values();
        let (y, vy) = (y.values(), vy.values());
        self.metadata
            .check_len("y", y.len(), self.metadata.n_states)?;
        self.metadata
            .check_len("vy", vy.len(), self.metadata.n_states)?;
        let vp = vp.as_ref().map(RealVector::values);
        let vp = vp.as_deref();
        if let Some(vp) = vp {
            self.metadata.check_vp(vp.len())?;
        }

        let (jvp, estimated_element_count) = self.jvp_of(py, vp)?;
        let mut out = vec![0.0; self.metadata.output_len];
        release::detach_if_long(py, estimated_element_count, || {
            let mut scratch = self.jvp_pool.acquire(TrajectoryScratch::default);
            jvp.at(&mut scratch, t, &y, &packed, &vy, &mut out);
            self.jvp_pool.release(scratch);
        });
        Ok(PyArray1::from_vec(py, out))
    }

    /// Lazy, cached-per-wrt prepared jacobian.
    #[pyo3(signature = (wrt = "y"))]
    fn jacobian(&self, py: Python<'_>, wrt: &str) -> PyResult<Py<CompiledJacobian>> {
        self.metadata.reject_y_dot("jacobian")?;
        let wrt = self.parse_wrt(wrt)?;
        let cell = match wrt {
            Wrt::States => &self.jac_y,
            Wrt::Params => &self.jac_p,
        };
        cell.get_or_try_init(py, || {
            let source = self.source(py)?;
            let data = py.detach(|| {
                let roots = source.simplify();
                match wrt {
                    Wrt::States => {
                        JacobianData::new_wrt_states(roots.root(0), self.metadata.n_states)
                    },
                    Wrt::Params => {
                        JacobianData::new_wrt_params(roots.root(0), self.metadata.vp_len())
                    },
                }
            });
            Py::new(
                py,
                CompiledJacobian::build(Arc::new(data), self.metadata.clone())?,
            )
        })
        .map(|j| j.clone_ref(py))
    }

    /// Evaluate along a trajectory, returning `(output_len, n_t)` F-contiguous.
    fn eval_trajectory<'py>(
        &self,
        py: Python<'py>,
        ts: RealVector<'_>,
        y_traj: RealMatrix<'_>,
        p: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.metadata.reject_y_dot("eval_trajectory")?;
        let p = self.metadata.extract_p(p)?;
        let packed = p.values();
        let ts = ts.values();
        let (n_rows, n_t) = y_traj.shape();
        self.metadata
            .check_trajectory("y_traj", n_rows, n_t, ts.len())?;
        let tape = self.trajectory_tape()?;
        let y_cols = y_traj.columns();

        let out_len = self.metadata.output_len;
        let estimated_element_count = self.expr.ir().estimated_element_count().saturating_mul(n_t);
        let out = release::detach_if_long(py, estimated_element_count, || {
            let mut out = vec![0.0; out_len * n_t];
            let points = Points::new(&ts, &y_cols, n_rows);
            tape.eval(&mut TrajectoryScratch::default(), points, &packed, &mut out);
            out
        });
        column_major(py, out, (out_len, n_t))
    }

    /// Forward-mode JVP per time column: `df/dy @ vy_j (+ df/dp @ vp when given)`.
    ///
    /// `vy_traj` is `(n_states, n_t)`; `vp` has `vp_len` entries, not the packed
    /// width. Returns `(output_len, n_t)` F-contiguous.
    #[pyo3(signature = (ts, y_traj, p, vy_traj, vp = None))]
    fn jvp_trajectory<'py>(
        &self,
        py: Python<'py>,
        ts: RealVector<'_>,
        y_traj: RealMatrix<'_>,
        p: &Bound<'_, PyAny>,
        vy_traj: RealMatrix<'_>,
        vp: Option<RealVector<'_>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.metadata.reject_y_dot("jvp_trajectory")?;
        let p = self.metadata.extract_p(p)?;
        let packed = p.values();
        let vp = vp.as_ref().map(RealVector::values);
        let vp = vp.as_deref();
        if let Some(vp) = vp {
            self.metadata.check_vp(vp.len())?;
        }
        let ts = ts.values();
        let (n_rows, n_t) = y_traj.shape();
        self.metadata
            .check_trajectory("y_traj", n_rows, n_t, ts.len())?;
        if vy_traj.shape() != (n_rows, n_t) {
            return Err(InvalidInputError::new_err(format!(
                "{}: vy_traj shape must be (n_states, n_t) = ({n_rows}, {n_t}), got {:?}",
                self.metadata.display_name(),
                vy_traj.shape()
            )));
        }
        let (y_cols, vy_cols) = (y_traj.columns(), vy_traj.columns());
        let (jvp, elements_per_point) = self.jvp_of(py, vp)?;

        let out_len = self.metadata.output_len;
        let mut out = vec![0.0_f64; out_len * n_t];
        release::detach_if_long(py, elements_per_point.saturating_mul(n_t), || {
            let mut scratch = self.jvp_pool.acquire(TrajectoryScratch::default);
            let points = Points::new(&ts, &y_cols, n_rows);
            jvp.along(&mut scratch, points, &vy_cols, &packed, &mut out);
            self.jvp_pool.release(scratch);
        });
        column_major(py, out, (out_len, n_t))
    }

    /// Cubic-Hermite reconstruct the state at each `t_query` from the solver
    /// knots (`ts`, `ys`, `yps`), then evaluate; returns `(output_len, n_query)`.
    ///
    /// `ts` must be finite and strictly increasing.
    #[pyo3(signature = (t_query, ts, ys, yps, p))]
    fn eval_trajectory_hermite<'py>(
        &self,
        py: Python<'py>,
        t_query: RealVector<'_>,
        ts: RealVector<'_>,
        ys: RealMatrix<'_>,
        yps: RealMatrix<'_>,
        p: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.metadata.reject_y_dot("eval_trajectory_hermite")?;
        let p = self.metadata.extract_p(p)?;
        let packed = p.values();
        let (t_query, ts) = (t_query.values(), ts.values());
        let (n_rows, n_knots) = ys.shape();
        self.metadata
            .check_trajectory("ys", n_rows, n_knots, ts.len())?;
        if yps.shape() != (n_rows, n_knots) {
            return Err(InvalidInputError::new_err(format!(
                "{}: yps shape must equal ys shape ({n_rows}, {n_knots}), got {:?}",
                self.metadata.display_name(),
                yps.shape()
            )));
        }
        let tape = self.trajectory_tape()?;
        let (y_cols, yp_cols) = (ys.columns(), yps.columns());
        let knots = HermiteKnots::new(&ts, &y_cols, &yp_cols, n_rows).map_err(|err| {
            InvalidInputError::new_err(format!("{}: {err}", self.metadata.display_name()))
        })?;

        let out_len = self.metadata.output_len;
        let n_query = t_query.len();
        // Each query also reconstructs a state column.
        let elements_per_query = self
            .expr
            .ir()
            .estimated_element_count()
            .saturating_add(n_rows);
        let out = release::detach_if_long(py, elements_per_query.saturating_mul(n_query), || {
            let mut out = vec![0.0; out_len * n_query];
            let mut scratch = TrajectoryScratch::default();
            tape.eval_hermite(&mut scratch, &t_query, knots, &packed, &mut out);
            out
        });
        column_major(py, out, (out_len, n_query))
    }

    fn __repr__(&self) -> String {
        let outputs = self.layout.as_ref().map_or_else(String::new, |layout| {
            format!(", outputs={:?}", layout.names)
        });
        format!(
            "CompiledFunction(name={:?}, inputs={:?}, n_states={}, output_len={}{}, \
             uses_y_dot={})",
            self.metadata.display_name(),
            self.metadata.params.names(),
            self.metadata.n_states,
            self.metadata.output_len,
            outputs,
            self.metadata.uses_y_dot
        )
    }

    /// Rebuild from the retained `(graph, root)` (pickle protocol).
    ///
    /// `n_states` is re-pinned exactly so a user-widened system round-trips, and the inputs are
    /// cut back to the `vp_len` registration indices the function was compiled with.
    #[staticmethod]
    #[pyo3(
        name = "_rebuild",
        signature = (
            graph,
            root,
            name,
            n_states,
            vp_len,
            output_names = None,
            output_lens = None,
        )
    )]
    #[allow(clippy::too_many_arguments)]
    fn rebuild(
        py: Python<'_>,
        graph: Py<ExprGraph>,
        root: u32,
        name: Option<String>,
        n_states: Option<usize>,
        vp_len: usize,
        output_names: Option<Vec<String>>,
        output_lens: Option<Vec<usize>>,
    ) -> BindingResult<Self> {
        let root = graph.get().read(py)?.checked_root(root)?;
        let request = CompileRequest {
            name,
            n_states,
            vp_len: Some(vp_len),
        };
        let mut this = Self::build(py, graph, root, request)?;
        this.layout = match (output_names, output_lens) {
            (Some(names), Some(lens)) => {
                Some(OutputLayout::new(names, lens, this.metadata.output_len)?)
            },
            (None, None) => None,
            _ => {
                return Err(InvalidInputError::new_err(
                    "_rebuild: output_names and output_lens must be given together",
                )
                .into());
            },
        };
        Ok(this)
    }

    /// `(callable, args)` pickle pair that rebuilds from the retained graph and root.
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, RebuildArgs)> {
        let this = slf.get();
        let rebuild = slf.get_type().getattr("_rebuild")?;
        let (output_names, output_lens) = this.layout.as_ref().map_or((None, None), |layout| {
            (Some(layout.names.clone()), Some(layout.lens.clone()))
        });
        Ok((
            rebuild,
            (
                this.graph.clone_ref(py),
                this.root.raw(),
                this.name(),
                Some(this.n_states()),
                this.vp_len(),
                output_names,
                output_lens,
            ),
        ))
    }
}

/// Resolve an `n_states` override against the scanned extent; a smaller one would
/// admit a too-short `y` and panic inside the tape.
fn resolve_n_states(
    scanned: usize,
    requested: Option<usize>,
    name: Option<&str>,
) -> PyResult<usize> {
    pybamm_core::resolve_state_count(requested, scanned).map_err(|err| {
        InvalidInputError::new_err(format!("{}: {err}", name.unwrap_or("<anonymous>")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_layout_rejects_lengths_that_wrap_to_the_tape_length() {
        let names = vec!["a".to_string(), "b".to_string()];
        // usize::MAX + 3 wraps to 2, the tape length.
        assert!(OutputLayout::new(names.clone(), vec![usize::MAX, 3], 2).is_err());
        let layout = OutputLayout::new(names, vec![1, 1], 2).ok();
        let spans: Option<Vec<_>> = layout.map(|layout| layout.spans().collect());
        assert_eq!(spans, Some(vec![(0, 1), (1, 1)]));
    }
}
