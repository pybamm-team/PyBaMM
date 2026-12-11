// PyO3 bindings require specific argument types that clippy flags incorrectly
#![allow(clippy::needless_pass_by_value)]

use std::sync::Arc;

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyCapsule, PyDict, PyTuple};

use pybamm_core::ffi::FfiEvaluator;
use pybamm_core::model as core_model;
use pybamm_core::{
    CompiledExpr, CoreError, CsrData, DagRef, NodeId, ObservableKind, ParamIdx, ParamRegistry,
    Shape,
};

use crate::arrays::{self, IndexVector, RealOutput, RealVector};
use crate::compiled_function::CompiledFunction;
use crate::errors::{BindingResult, InvalidInputError};
use crate::evaluator_capsule::evaluator_capsule;
use crate::expr::{Expr, ExprGraph};
use crate::function_metadata::FunctionMetadata;
use crate::jacobian::{CompiledJacobian, assembly_element_count};
use crate::release;
use crate::scratch_pool::ScratchPool;

/// The `_rebuild` argument tuple, in its parameter order.
///
/// Arrays rather than lists, so a large model pickles as bytes; lists still load.
type RebuildArgs<'py> = (
    Py<ExprGraph>,
    u32,
    Vec<u32>,
    Vec<u32>,
    Option<u32>,
    Option<u32>,
    Bound<'py, PyAny>,
    (
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
    ),
    usize,
    Vec<usize>,
);

/// A sparsity pattern's two int64 index arrays.
type IndexPair<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

/// Pair an algebraic root with its variable indices, refusing indices that have no root.
fn algebraic_block(
    root: Option<NodeId>,
    variable_indices: Vec<usize>,
) -> PyResult<Option<(NodeId, Vec<usize>)>> {
    match root {
        Some(root) => Ok(Some((root, variable_indices))),
        None if variable_indices.is_empty() => Ok(None),
        None => Err(InvalidInputError::new_err(
            "algebraic_variable_indices need an algebraic_expr to index",
        )),
    }
}

/// The Python face of [`core_model::CompiledModel`], with bundle views over its tapes.
#[pyclass(frozen, module = "pybamm.rust")]
pub struct CompiledModel {
    pub(crate) compiled: Arc<core_model::CompiledModel>,
    /// Workspaces for the direct `eval_*`/`assemble_*` helpers.
    scratch_pool: ScratchPool<core_model::Workspace>,
    /// Element counts used to decide whether a residual or Jacobian evaluation releases the GIL.
    residual_element_count: usize,
    jacobian_element_count: usize,
    /// Retained derivation source for the bundle views.
    graph: Py<ExprGraph>,
    /// How many nodes the graph held when compiled; nodes are only appended, so the graph as
    /// compiled, without any input registered since, is its first `n_nodes`.
    n_nodes: usize,
    rhs_root: NodeId,
    output_roots: Vec<NodeId>,
    event_roots: Vec<NodeId>,
    upsampling_root: Option<NodeId>,
    /// The algebraic block's root and its strictly-ascending global state indices.
    algebraic: Option<(NodeId, Vec<usize>)>,
    // Cached so every accessor hands back the same prepared artifact.
    rhs_view: PyOnceLock<Py<CompiledFunction>>,
    jac_view: PyOnceLock<Py<CompiledJacobian>>,
    outputs_view: PyOnceLock<Vec<Py<CompiledFunction>>>,
    events_view: PyOnceLock<Vec<Py<CompiledFunction>>>,
    upsampling_view: PyOnceLock<Option<Py<CompiledFunction>>>,
    algebraic_residual_view: PyOnceLock<Option<Py<CompiledFunction>>>,
    algebraic_jacobian_view: PyOnceLock<Option<Py<CompiledJacobian>>>,
}

impl std::fmt::Debug for CompiledModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledModel")
            .field("n_states", &self.compiled.n_states())
            .field("n_inputs", &self.compiled.input_width().get())
            .field("output_len", &self.compiled.output_len())
            .field("n_colors", &self.compiled.n_colors())
            .finish_non_exhaustive()
    }
}

impl CompiledModel {
    /// Run `body` against the artifact and a pooled [`core_model::Workspace`].
    ///
    /// The workspace returns to the pool only when `body` does, so no scratch state from an
    /// interrupted call survives into the next.
    fn with_scratch<R>(
        &self,
        body: impl FnOnce(&core_model::CompiledModel, &mut core_model::Workspace) -> R,
    ) -> R {
        let mut workspace = self
            .scratch_pool
            .acquire(|| self.compiled.create_workspace());
        let result = body(&self.compiled, &mut workspace);
        self.scratch_pool.release(workspace);
        result
    }

    /// Reject `y`, `yp` or packed `inputs` of another length than the model takes.
    fn check_eval_args(
        &self,
        method: &str,
        y: usize,
        yp: Option<usize>,
        inputs: usize,
    ) -> PyResult<()> {
        let n_states = self.compiled.n_states();
        let checks = [
            ("y", Some(y), n_states),
            ("yp", yp, n_states),
            ("inputs", Some(inputs), self.compiled.input_width().get()),
        ];
        for (name, got, expected) in checks {
            if let Some(got) = got
                && got != expected
            {
                return Err(InvalidInputError::new_err(format!(
                    "CompiledModel.{method}: expected {name} of length {expected}, got {got}"
                )));
            }
        }
        Ok(())
    }

    /// One `CompiledFunction` view per observable of `kind`, named `label[i]`.
    fn observable_views(
        &self,
        py: Python<'_>,
        kind: ObservableKind,
        roots: &[NodeId],
        label: &str,
    ) -> PyResult<Vec<Py<CompiledFunction>>> {
        let exprs = self.compiled.observable_exprs(kind);
        // Only events may read y_dot
        let reads_y_dot = match kind {
            ObservableKind::Events => self.compiled.events_read_y_dot(),
            ObservableKind::Outputs | ObservableKind::Upsampling => &[],
        };
        (exprs.zip(roots).enumerate())
            .map(|(i, (expr, &root))| {
                let uses_y_dot = reads_y_dot.get(i).copied().unwrap_or(false);
                let name = format!("{label}[{i}]");
                self.shared_view(py, Arc::clone(expr), root, name, uses_y_dot)
            })
            .collect()
    }

    /// A `CompiledFunction` view of `expr`, compiled from `root`, named `name`.
    fn shared_view(
        &self,
        py: Python<'_>,
        expr: Arc<CompiledExpr>,
        root: NodeId,
        name: String,
        uses_y_dot: bool,
    ) -> PyResult<Py<CompiledFunction>> {
        let metadata = FunctionMetadata {
            uses_y_dot,
            ..self.view_metadata(expr.output_len(), name)
        };
        Py::new(
            py,
            CompiledFunction::from_shared(py, expr, self.graph.clone_ref(py), root, metadata)?,
        )
    }

    /// Build a [`FunctionMetadata`] for a bundle view: the model's states and inputs, no `y_dot`.
    fn view_metadata(&self, output_len: usize, name: String) -> FunctionMetadata {
        FunctionMetadata {
            params: self.compiled.params().clone(),
            n_states: self.compiled.n_states(),
            // Only events may read y_dot, and their views say so themselves.
            uses_y_dot: false,
            output_len,
            name: Some(name),
        }
    }

    /// Build from already-resolved roots, the CSR `(data, indptr, indices)` mass matrix and
    /// the options.
    #[allow(clippy::too_many_arguments)]
    fn build_from_parts(
        py: Python<'_>,
        graph: Py<ExprGraph>,
        rhs_root: NodeId,
        output_roots: Vec<NodeId>,
        event_roots: Vec<NodeId>,
        upsampling_root: Option<NodeId>,
        algebraic: Option<(NodeId, Vec<usize>)>,
        (mass_data, mass_indptr, mass_indices): (Vec<f64>, Vec<usize>, Vec<usize>),
        n_nodes: Option<usize>,
        sens_param_indices: Vec<usize>,
    ) -> BindingResult<Self> {
        let sens_param_indices = sens_param_indices
            .into_iter()
            .map(|index| {
                u32::try_from(index).map(ParamIdx::new).map_err(|_| {
                    InvalidInputError::new_err(format!(
                        "sensitivity index {index} names no input parameter"
                    ))
                })
            })
            .collect::<PyResult<Vec<ParamIdx>>>()?;
        // The mass matrix is square, so its row count is the state count.
        let Some(n) = mass_indptr.len().checked_sub(1) else {
            return Err(
                InvalidInputError::new_err("mass_indptr must have at least 1 element").into(),
            );
        };
        let mass = CsrData::try_new(mass_indptr, mass_indices, mass_data, Shape::matrix(n, n))?;

        let g = graph.get().read(py)?;
        let n_nodes = n_nodes.unwrap_or_else(|| g.arena().len());
        let arena = g.arena_at(n_nodes)?;
        let mut roots = std::iter::once(rhs_root)
            .chain(output_roots.iter().copied())
            .chain(event_roots.iter().copied())
            .chain(upsampling_root)
            .chain(algebraic.as_ref().map(|&(root, _)| root));
        if let Some(root) = roots.find(|root| root.index() >= n_nodes) {
            return Err(InvalidInputError::new_err(format!(
                "CompiledModel: root {} is not among the {n_nodes} nodes it was compiled from",
                root.raw()
            ))
            .into());
        }
        // A model takes every input the graph had registered when it compiled
        let input_width = ParamRegistry::from_arena(&arena)?.packed_width();

        let compiled = py.detach(|| -> Result<_, CoreError> {
            let options = core_model::CompiledModelOptions {
                sensitivities: &sens_param_indices,
                algebraic: algebraic.as_ref().map(|(residual, variable_indices)| {
                    core_model::AlgebraicBlockSpec {
                        residual: *residual,
                        variable_indices,
                    }
                }),
            };
            let mut compiled = core_model::CompiledModel::new(
                DagRef::new(&arena, rhs_root),
                mass,
                n,
                input_width,
                options,
            )?;
            let families = [
                (ObservableKind::Outputs, output_roots.as_slice()),
                (ObservableKind::Events, event_roots.as_slice()),
                (ObservableKind::Upsampling, upsampling_root.as_slice()),
            ];
            for (kind, roots) in families {
                compiled.set_observables(kind, &arena, roots)?;
            }
            Ok(compiled)
        })?;
        drop(arena);
        drop(g);

        Ok(Self {
            residual_element_count: compiled.primal_expr_arc().ir().estimated_element_count(),
            jacobian_element_count: assembly_element_count(&compiled.jacobian_data()),
            compiled: Arc::new(compiled),
            scratch_pool: ScratchPool::default(),
            graph,
            n_nodes,
            rhs_root,
            output_roots,
            event_roots,
            upsampling_root,
            algebraic,
            rhs_view: PyOnceLock::new(),
            jac_view: PyOnceLock::new(),
            outputs_view: PyOnceLock::new(),
            events_view: PyOnceLock::new(),
            upsampling_view: PyOnceLock::new(),
            algebraic_residual_view: PyOnceLock::new(),
            algebraic_jacobian_view: PyOnceLock::new(),
        })
    }
}

#[pymethods]
impl CompiledModel {
    /// Create a compiled model from an expression graph and a CSR mass matrix.
    ///
    /// It takes every input the graph has registered, packed in registration order.
    #[staticmethod]
    #[pyo3(signature = (
        graph,
        expr,
        mass_data,
        mass_indptr,
        mass_indices,
        sens_param_indices = IndexVector::default(),
        output_exprs = vec![],
        algebraic_expr = None,
        algebraic_variable_indices = IndexVector::default(),
        event_exprs = vec![],
        upsampling_expr = None,
    ))]
    #[allow(clippy::too_many_arguments)] // PyO3 keyword args, all distinct concerns
    fn from_expr(
        py: Python<'_>,
        graph: Py<ExprGraph>,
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
    ) -> BindingResult<Self> {
        let roots_of = |exprs: &[Bound<'_, Expr>]| -> PyResult<Vec<NodeId>> {
            exprs.iter().map(|e| e.get().node_id_in(&graph)).collect()
        };
        let rhs_root = expr.node_id_in(&graph)?;
        let output_roots = roots_of(&output_exprs)?;
        let event_roots = roots_of(&event_exprs)?;
        let upsampling_root = upsampling_expr.map(|e| e.node_id_in(&graph)).transpose()?;
        let algebraic_root = algebraic_expr.map(|e| e.node_id_in(&graph)).transpose()?;
        let algebraic = algebraic_block(algebraic_root, algebraic_variable_indices.0)?;

        Self::build_from_parts(
            py,
            graph,
            rhs_root,
            output_roots,
            event_roots,
            upsampling_root,
            algebraic,
            (
                mass_data.values().into_owned(),
                mass_indptr.0,
                mass_indices.0,
            ),
            None,
            sens_param_indices.0,
        )
    }

    /// Rebuild from the retained graph, roots and mass CSR (pickle protocol).
    ///
    /// It compiles from the first `n_nodes` nodes of `graph`, the graph it was compiled from,
    /// so inputs registered since do not change its inputs.
    #[staticmethod]
    #[pyo3(name = "_rebuild")]
    #[allow(clippy::too_many_arguments)]
    fn rebuild(
        py: Python<'_>,
        graph: Py<ExprGraph>,
        rhs_root: u32,
        output_roots: Vec<u32>,
        event_roots: Vec<u32>,
        upsampling_root: Option<u32>,
        algebraic_root: Option<u32>,
        algebraic_variable_indices: IndexVector,
        mass: (RealVector<'_>, IndexVector, IndexVector),
        n_nodes: usize,
        sens_param_indices: IndexVector,
    ) -> BindingResult<Self> {
        let (rhs_root, output_roots, event_roots, upsampling_root, algebraic_root) = {
            let g = graph.get().read(py)?;
            let checked = |roots: Vec<u32>| -> PyResult<Vec<NodeId>> {
                roots.into_iter().map(|raw| g.checked_root(raw)).collect()
            };
            (
                g.checked_root(rhs_root)?,
                checked(output_roots)?,
                checked(event_roots)?,
                upsampling_root.map(|raw| g.checked_root(raw)).transpose()?,
                algebraic_root.map(|raw| g.checked_root(raw)).transpose()?,
            )
        };
        let algebraic = algebraic_block(algebraic_root, algebraic_variable_indices.0)?;
        let (mass_data, mass_indptr, mass_indices) = mass;

        Self::build_from_parts(
            py,
            graph,
            rhs_root,
            output_roots,
            event_roots,
            upsampling_root,
            algebraic,
            (
                mass_data.values().into_owned(),
                mass_indptr.0,
                mass_indices.0,
            ),
            Some(n_nodes),
            sens_param_indices.0,
        )
    }

    /// `(callable, args)` pickle pair that rebuilds from the retained graph and roots.
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, RebuildArgs<'py>)> {
        let this = slf.get();
        let rebuild = slf.get_type().getattr("_rebuild")?;
        let mass = this.compiled.mass_matrix();
        let (algebraic_root, algebraic_variable_indices) = this
            .algebraic
            .as_ref()
            .map_or((None, &[][..]), |(root, indices)| {
                (Some(root.raw()), indices.as_slice())
            });
        Ok((
            rebuild,
            (
                this.graph.clone_ref(py),
                this.rhs_root.raw(),
                this.output_roots.iter().map(|r| r.raw()).collect(),
                this.event_roots.iter().map(|r| r.raw()).collect(),
                this.upsampling_root.map(NodeId::raw),
                algebraic_root,
                arrays::compact_indices(py, algebraic_variable_indices)?,
                (
                    PyArray1::from_slice(py, mass.data()),
                    arrays::compact_indices(py, mass.indptr())?,
                    arrays::compact_indices(py, mass.indices())?,
                ),
                this.n_nodes,
                this.compiled
                    .sens_param_indices()
                    .iter()
                    .copied()
                    .map(ParamIdx::index)
                    .collect::<Vec<usize>>(),
            ),
        ))
    }

    /// Primal f(t, y, p) as a shareable `CompiledFunction` view.
    #[getter]
    fn rhs(&self, py: Python<'_>) -> PyResult<Py<CompiledFunction>> {
        self.rhs_view
            .get_or_try_init(py, || {
                self.shared_view(
                    py,
                    self.compiled.primal_expr_arc(),
                    self.rhs_root,
                    "rhs".to_string(),
                    false,
                )
            })
            .map(|f| f.clone_ref(py))
    }

    /// The retained derivation graph; roots lowered into it share the solve's indices.
    #[getter]
    fn graph(&self, py: Python<'_>) -> Py<ExprGraph> {
        self.graph.clone_ref(py)
    }

    /// Pure df/dy (cj = 0, no mass): the bundle's composed `JacobianData`.
    #[getter]
    fn jacobian(&self, py: Python<'_>) -> PyResult<Py<CompiledJacobian>> {
        self.jac_view
            .get_or_try_init(py, || {
                let metadata = self.view_metadata(self.compiled.output_len(), "rhs".to_string());
                Py::new(
                    py,
                    CompiledJacobian::build(self.compiled.jacobian_data(), metadata)?,
                )
            })
            .map(|j| j.clone_ref(py))
    }

    /// Output-variable expressions as shareable `CompiledFunction` views.
    #[getter]
    fn outputs(&self, py: Python<'_>) -> PyResult<Vec<Py<CompiledFunction>>> {
        let views = self.outputs_view.get_or_try_init(py, || {
            self.observable_views(py, ObservableKind::Outputs, &self.output_roots, "output")
        })?;
        Ok(views.iter().map(|f| f.clone_ref(py)).collect())
    }

    /// Event expressions as shareable `CompiledFunction` views.
    #[getter]
    fn events(&self, py: Python<'_>) -> PyResult<Vec<Py<CompiledFunction>>> {
        let views = self.events_view.get_or_try_init(py, || {
            self.observable_views(py, ObservableKind::Events, &self.event_roots, "event")
        })?;
        Ok(views.iter().map(|f| f.clone_ref(py)).collect())
    }

    /// The upsampling output as a shareable `CompiledFunction` view, or `None` without one.
    #[getter]
    fn upsampling(&self, py: Python<'_>) -> PyResult<Option<Py<CompiledFunction>>> {
        let view = self.upsampling_view.get_or_try_init(py, || {
            let roots: Vec<NodeId> = self.upsampling_root.into_iter().collect();
            self.observable_views(py, ObservableKind::Upsampling, &roots, "upsampling")
                .map(|mut views| views.pop())
        })?;
        Ok(view.as_ref().map(|f| f.clone_ref(py)))
    }

    /// Algebraic residual g(t, y, p) as a shareable view, or `None` for ODEs.
    #[getter]
    fn algebraic_residual(&self, py: Python<'_>) -> PyResult<Option<Py<CompiledFunction>>> {
        let cached = self.algebraic_residual_view.get_or_try_init(py, || {
            let Some((block, &(root, _))) = self.compiled.algebraic().zip(self.algebraic.as_ref())
            else {
                return PyResult::Ok(None);
            };
            self.shared_view(
                py,
                Arc::clone(block.residual_expr()),
                root,
                "algebraic_residual".to_string(),
                false,
            )
            .map(Some)
        })?;
        Ok(cached.as_ref().map(|f| f.clone_ref(py)))
    }

    /// `dg/dy_alg` as a prepared jacobian (`n_algebraic` x `n_algebraic`), or `None` for ODEs.
    #[getter]
    fn algebraic_jacobian(&self, py: Python<'_>) -> PyResult<Option<Py<CompiledJacobian>>> {
        let cached = self.algebraic_jacobian_view.get_or_try_init(py, || {
            let Some(block) = self.compiled.algebraic() else {
                return PyResult::Ok(None);
            };
            let data = Arc::clone(block.jacobian());
            let metadata = self.view_metadata(data.n_rows(), "algebraic_residual".to_string());
            Ok(Some(Py::new(py, CompiledJacobian::build(data, metadata)?)?))
        })?;
        Ok(cached.as_ref().map(|j| j.clone_ref(py)))
    }

    /// Compute residual r = M*y' - f(t,y) and return as a new array.
    fn eval_residual<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        y: RealVector<'_>,
        yp: RealVector<'_>,
        inputs: RealVector<'_>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (y, yp, inputs) = (y.values(), yp.values(), inputs.values());
        self.check_eval_args("eval_residual", y.len(), Some(yp.len()), inputs.len())?;
        let mut output = vec![0.0; self.compiled.output_len()];

        release::detach_if_long(py, self.residual_element_count, || {
            self.with_scratch(|compiled, ws| {
                compiled.eval_residual(ws, t, &y, &yp, &inputs, &mut output);
            });
        });

        Ok(PyArray1::from_vec(py, output))
    }

    /// Compute residual r = M*y' - f(t,y) into a pre-allocated output array.
    fn eval_residual_into(
        &self,
        py: Python<'_>,
        t: f64,
        y: RealVector<'_>,
        yp: RealVector<'_>,
        inputs: RealVector<'_>,
        mut output: RealOutput<'_>,
    ) -> PyResult<()> {
        const METHOD: &str = "eval_residual_into";
        let (y, yp, inputs) = (y.values(), yp.values(), inputs.values());
        self.check_eval_args(METHOD, y.len(), Some(yp.len()), inputs.len())?;
        let output = output.values()?;

        if output.len() < self.compiled.n_states() {
            return Err(InvalidInputError::new_err(format!(
                "CompiledModel.{METHOD}: output array too small: need {} elements, got {}",
                self.compiled.n_states(),
                output.len()
            )));
        }

        // A longer buffer is allowed; the model writes its first n_states entries.
        let output = &mut output[..self.compiled.n_states()];
        release::detach_if_long(py, self.residual_element_count, || {
            self.with_scratch(|compiled, ws| {
                compiled.eval_residual(ws, t, &y, &yp, &inputs, output);
            });
        });
        Ok(())
    }

    /// Get the number of states in the model.
    #[getter]
    fn n_states(&self) -> usize {
        self.compiled.n_states()
    }

    /// Get the packed width of the model's input parameters.
    #[getter]
    fn n_inputs(&self) -> usize {
        self.compiled.input_width().get()
    }

    /// Algebraic-state IDs in IDA's convention: `1.0` differential, `0.0` algebraic.
    fn algebraic_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let n = self.compiled.n_states();
        let mut buf = vec![0.0; n];
        self.compiled.state_kinds().write_ida_id(&mut buf);
        PyArray1::from_vec(py, buf)
    }

    /// Number of algebraic states in the compiled sub-block, or 0 without one.
    #[getter]
    fn n_algebraic(&self) -> usize {
        self.compiled
            .algebraic()
            .map_or(0, core_model::AlgebraicBlock::n_variables)
    }

    /// Number of forward-sensitivity parameters configured.
    #[getter]
    fn n_sens_params(&self) -> usize {
        self.compiled.n_sens_params()
    }

    /// Number of compiled output-variable expressions.
    #[getter]
    fn n_outputs(&self) -> usize {
        self.compiled.n_outputs()
    }

    /// Number of compiled event expressions.
    #[getter]
    fn n_events(&self) -> usize {
        self.compiled.n_events()
    }

    /// Whether each event reads `y_dot`, in event order.
    #[getter]
    fn events_read_y_dot(&self) -> Vec<bool> {
        self.compiled.events_read_y_dot().to_vec()
    }

    /// Length of the compiled upsampling output: 0 without one.
    #[getter]
    fn upsampling_len(&self) -> usize {
        self.compiled.upsampling_len()
    }

    /// Get the output length of f(t, y).
    #[getter]
    fn output_len(&self) -> usize {
        self.compiled.output_len()
    }

    /// CSR `(indptr, indices)` of `df/dy` merged with the mass pattern.
    fn sparsity_pattern<'py>(&self, py: Python<'py>) -> PyResult<IndexPair<'py>> {
        let pattern = self.compiled.sparsity();
        Ok((
            arrays::indices(py, pattern.indptr())?,
            arrays::indices(py, pattern.indices())?,
        ))
    }

    /// Number of colors in the Jacobian coloring, reduced when dense rows are split out.
    #[getter]
    fn n_colors(&self) -> usize {
        self.compiled.n_colors()
    }

    /// Assemble J = df/dy - cj*M into a pre-allocated CSC data buffer of length `nnz`.
    fn assemble_jacobian_csc_into(
        &self,
        py: Python<'_>,
        t: f64,
        y: RealVector<'_>,
        cj: f64,
        inputs: RealVector<'_>,
        mut jac_data: RealOutput<'_>,
    ) -> PyResult<()> {
        const METHOD: &str = "assemble_jacobian_csc_into";
        let (y, inputs) = (y.values(), inputs.values());
        self.check_eval_args(METHOD, y.len(), None, inputs.len())?;
        let jac_data = jac_data.values()?;

        let nnz = self.compiled.nnz();
        if jac_data.len() < nnz {
            return Err(InvalidInputError::new_err(format!(
                "CompiledModel.{METHOD}: jac_data buffer too small: need {nnz} elements, got {}",
                jac_data.len()
            )));
        }

        let jac_data = &mut jac_data[..nnz];
        release::detach_if_long(py, self.jacobian_element_count, || {
            self.with_scratch(|compiled, ws| {
                compiled.assemble_jacobian_csc_into(ws, t, &y, &inputs, cj, jac_data);
            });
        });
        Ok(())
    }

    /// Get the number of non-zeros in the Jacobian.
    #[getter]
    fn nnz(&self) -> usize {
        self.compiled.nnz()
    }

    /// Jacobian assembly stats for benchmarking and debug attribution.
    fn jacobian_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = self.compiled.jacobian_stats();
        let dict = PyDict::new(py);
        dict.set_item("n_colors", stats.n_colors)?;
        dict.set_item("nnz", stats.nnz)?;
        dict.set_item("n_dense_rows", stats.n_dense_rows)?;
        dict.set_item("n_dense_row_candidates", stats.n_dense_row_candidates)?;
        dict.set_item("n_constant_entries", stats.n_constant_entries)?;
        dict.set_item("n_swept_columns", stats.n_swept_columns)?;
        dict.set_item("jac_lane_width", stats.jac_lane_width)?;
        dict.set_item("dense_row_entries", stats.dense_row_entries)?;
        dict.set_item(
            "dense_row_tape_instructions",
            stats.dense_row_tape_instructions,
        )?;
        dict.set_item(
            "split_eval_primal_instructions",
            stats.split_eval_primal_instructions,
        )?;
        dict.set_item(
            "split_eval_total_instructions",
            stats.split_eval_total_instructions,
        )?;
        dict.set_item(
            "split_eval_raw_instructions",
            stats.split_eval_raw_instructions,
        )?;
        dict.set_item("split_eval_dispatch_count", stats.split_eval_dispatch_count)?;
        dict.set_item(
            "branch_block_lens",
            PyTuple::new(py, &stats.branch_block_lens)?,
        )?;
        Ok(dict)
    }

    /// Get the CSC sparsity pattern as `(colptr, rowind)`.
    fn csc_sparsity_pattern<'py>(&self, py: Python<'py>) -> PyResult<IndexPair<'py>> {
        let csc = self.compiled.csc_sparsity();
        Ok((
            arrays::indices(py, csc.colptr())?,
            arrays::indices(py, csc.rowind())?,
        ))
    }

    /// A new evaluator over this model's tapes, with its own scratch, for one solver.
    ///
    /// It comes in a `pybamm.rust.evaluator` capsule, which a solver claims and then owns.
    fn evaluator<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        evaluator_capsule(py, FfiEvaluator::new(Arc::clone(&self.compiled)))
    }
}
