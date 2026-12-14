//! [`DagView`], an expression graph at one compilation stage, for inspection tools.

// PyO3 bindings require specific argument types that clippy flags incorrectly
#![allow(clippy::needless_pass_by_value)]

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use pybamm_core::inspect::{
    EvalPoint, Stage, StagedGraph, is_matrix, node_values, summarise, summarise_tape,
};
use pybamm_core::ir::Slot;
use pybamm_core::tangent::Wrt;
use pybamm_core::{NodeId, ReadExtents, TangentInputs};

use crate::arrays::RealVector;
use crate::errors::{BindingResult, InvalidInputError};
use crate::expr::check_lengths;
use crate::function_metadata::check_vp_length;

/// Each stage's Python name.
const STAGES: [(&str, Stage); 4] = [
    ("built", Stage::Built),
    ("simplified", Stage::Simplified),
    ("jvp_y", Stage::Tangent(Wrt::States)),
    ("jvp_p", Stage::Tangent(Wrt::Params)),
];

/// The stage `name` names.
pub fn parse_stage(name: &str) -> PyResult<Stage> {
    STAGES
        .iter()
        .find(|(known, _)| *known == name)
        .map(|&(_, stage)| stage)
        .ok_or_else(|| {
            let known: Vec<&str> = STAGES.iter().map(|(known, _)| *known).collect();
            InvalidInputError::new_err(format!(
                "view: unknown stage {name:?}; expected one of {known:?}"
            ))
        })
}

/// An expression graph at one compilation stage, holding only what its roots reach.
///
/// Frozen and immutable, so threads share it without a lock.
#[pyclass(frozen, module = "pybamm.rust")]
#[derive(Debug)]
pub struct DagView {
    graph: StagedGraph,
    // A rewrite can drop unused parameters, but their indices still belong to the seed.
    vp_len: usize,
}

impl DagView {
    pub(crate) const fn new(graph: StagedGraph, vp_len: usize) -> Self {
        Self { graph, vp_len }
    }
}

fn raw(ids: &[NodeId]) -> Vec<u32> {
    ids.iter().map(|id| id.raw()).collect()
}

/// `slot` as `(offset, length)`.
fn window(slot: Slot) -> (usize, usize) {
    let bounds = slot.bounds();
    (bounds.start, bounds.len())
}

#[pymethods]
impl DagView {
    /// The stage: `"built"`, `"simplified"`, `"jvp_y"` or `"jvp_p"`.
    #[getter]
    fn stage(&self) -> &'static str {
        STAGES
            .iter()
            .find(|(_, stage)| *stage == self.graph.stage)
            .map_or("", |(name, _)| name)
    }

    /// Each root's node in this view, in the order the roots were given.
    #[getter]
    fn roots(&self) -> Vec<u32> {
        raw(&self.graph.roots)
    }

    /// Each tracked node's node in this view, in the order they were given.
    #[getter]
    fn tracked(&self) -> Vec<u32> {
        raw(&self.graph.tracked)
    }

    /// At a tangent stage, each tracked node's tangent in this view; otherwise empty.
    #[getter]
    fn tracked_tangents(&self) -> Vec<u32> {
        raw(&self.graph.tracked_tangents)
    }

    /// `(id, kind, detail, width, children)` of each node the roots reach, children first.
    fn nodes(&self) -> Vec<(u32, &'static str, String, usize, Vec<u32>)> {
        summarise(&self.graph.arena, &self.graph.roots)
            .into_iter()
            .map(|node| {
                let children = raw(&node.children);
                (node.id.raw(), node.kind, node.detail, node.width, children)
            })
            .collect()
    }

    /// The value of each node the roots reach at one point, in `nodes` order; `None` for a
    /// constant matrix.
    ///
    /// A tangent stage also reads `vy` (states) or `vp` (one value per parameter registered
    /// when the view was built, shared by all components of a vector parameter).
    #[pyo3(signature = (t, y, y_dot, inputs, vy = None, vp = None))]
    #[allow(clippy::too_many_arguments)]
    fn node_values<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        y: RealVector<'_>,
        y_dot: RealVector<'_>,
        inputs: RealVector<'_>,
        vy: Option<RealVector<'_>>,
        vp: Option<RealVector<'_>>,
    ) -> BindingResult<Vec<Option<Bound<'py, PyArray1<f64>>>>> {
        let (arena, roots) = (&self.graph.arena, self.graph.roots.as_slice());
        let (y, y_dot, inputs) = (y.values(), y_dot.values(), inputs.values());
        let (vy, vp) = (
            vy.as_ref().map(RealVector::values),
            vp.as_ref().map(RealVector::values),
        );
        if let (Stage::Tangent(Wrt::Params), Some(seed)) = (self.graph.stage, &vp) {
            check_vp_length("node_values", seed.len(), self.vp_len)?;
        }
        let extents = ReadExtents::scan_all(arena, roots.iter().copied());
        check_lengths(
            "node_values",
            [
                ("y", y.len(), extents.y),
                ("y_dot", y_dot.len(), extents.y_dot.unwrap_or(0)),
                ("inputs", inputs.len(), extents.inputs),
                ("vy", vy.as_deref().map_or(0, <[f64]>::len), extents.seed_y),
                ("vp", vp.as_deref().map_or(0, <[f64]>::len), extents.seed_p),
            ],
        )?;
        let point = EvalPoint {
            t,
            y: &y,
            y_dot: &y_dot,
            inputs: &inputs,
        };
        let seeds = TangentInputs {
            dy: vy.as_deref(),
            dp: vp.as_deref(),
        };
        // Compiling every node as an output is compile-scale work.
        let values = py.detach(|| node_values(arena, roots, &point, &seeds))?;
        Ok(values
            .ids
            .iter()
            .zip(values.indptr.windows(2))
            .map(|(&id, span)| {
                (!is_matrix(&arena[id]))
                    .then(|| PyArray1::from_slice(py, &values.values[span[0]..span[1]]))
            })
            .collect())
    }

    /// The tape the first root compiles to; a tangent stage's is the full JVP, split into
    /// primal and tangent sections.
    ///
    /// Each instruction is `(op, detail, writes, reads, deps, node)`: windows are
    /// `(offset, length)`, `writes` is `None` for a `Dispatch`, `deps` gives the writer of
    /// each non-empty read in order, and `node` the node it lowers, when known.
    fn tape<'py>(&self, py: Python<'py>) -> BindingResult<Bound<'py, PyDict>> {
        let split = matches!(self.graph.stage, Stage::Tangent(_));
        let tape = py.detach(|| summarise_tape(&self.graph.arena, self.graph.roots[0], split))?;
        let instructions: Vec<_> = tape
            .instructions
            .into_iter()
            .map(|instr| {
                let reads: Vec<(usize, usize)> = instr.reads.into_iter().map(window).collect();
                (
                    instr.op,
                    instr.detail,
                    instr.writes.map(window),
                    reads,
                    instr.deps,
                    instr.node.map(NodeId::raw),
                )
            })
            .collect();
        let dict = PyDict::new(py);
        dict.set_item("instructions", instructions)?;
        dict.set_item("buffer_size", tape.buffer_size)?;
        dict.set_item("output", window(tape.output))?;
        dict.set_item("tangent_start", tape.tangent_start)?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "DagView(stage={:?}, roots={}, nodes={})",
            self.stage(),
            self.graph.roots.len(),
            self.graph
                .arena
                .topological_order_of(self.graph.roots.iter().copied())
                .len()
        )
    }
}
