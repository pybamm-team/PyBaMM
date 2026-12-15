//! Borrow the compiled model's scatter tables and reverse tapes for code generation.

use super::{JacobianData, JacobianLayout};
use crate::SplitCompiledExpr;
use crate::adjoint::AdjointTape;

/// A state seed and its `(tangent row, CSC slot)` scatter.
pub type ColorSweep = (Vec<f64>, Vec<(usize, usize)>);

/// Assemble `df/dy` by copying the template, then filling coloured and dense slots.
#[derive(Debug)]
pub struct AssemblyPlan<'a> {
    /// The tangent tape for the colour sweeps, with dense rows masked off.
    pub tape: &'a SplitCompiledExpr,
    /// One full state seed per colour, allocated when the plan is requested.
    pub colors: Vec<ColorSweep>,
    /// Each group shares a single forward pass across its reverse sweeps.
    pub dense: Vec<DenseBlock<'a>>,
    /// Constant entries in place, zero elsewhere, including mass-only slots.
    pub template: &'a [f64],
}

/// One reverse tape for a group of dense rows.
#[derive(Debug)]
pub struct DenseBlock<'a> {
    pub tape: &'a AdjointTape,
    /// Global output row for each local row of the tape.
    pub rows: &'a [usize],
    /// For each local row, the `(state, CSC slot)` pairs its gradient fills.
    pub scatter: &'a [Vec<(usize, usize)>],
}

impl JacobianData {
    pub(crate) fn assembly_plan<'a>(&'a self, layout: &'a JacobianLayout) -> AssemblyPlan<'a> {
        let colors = (0..self.coloring.n_colors())
            .map(|color| {
                let mut seed = vec![0.0; self.seed_dim];
                for &col in self.coloring.columns_with_color(color) {
                    seed[self.global_column(col)] = 1.0;
                }
                let scatter = layout.color_to_slots[color]
                    .iter()
                    .map(|entry| (entry.row, entry.slot))
                    .collect();
                (seed, scatter)
            })
            .collect();
        let dense = self
            .dense_rows
            .iter()
            .zip(&layout.dense_row_slots)
            .map(|(split, scatter)| DenseBlock {
                tape: &split.tape,
                rows: &split.rows,
                scatter,
            })
            .collect();
        AssemblyPlan {
            tape: self.assembly_tape(),
            colors,
            dense,
            template: &layout.template,
        }
    }
}
