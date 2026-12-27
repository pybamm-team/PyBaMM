//! Read-only views of a compiled model's full state Jacobian and merged CSC layout.

use super::{ColorScatterEntry, JacobianData, JacobianLayout};
use crate::SplitCompiledExpr;
use crate::adjoint::AdjointTape;
use crate::coloring::ColumnColoring;

/// Assemble `df/dy` by copying the template, then filling coloured and dense slots.
#[derive(Debug, Clone, Copy)]
pub struct AssemblyPlan<'a> {
    pub(crate) jac: &'a JacobianData,
    pub(crate) layout: &'a JacobianLayout,
}

impl<'a> AssemblyPlan<'a> {
    /// The tangent tape for colour sweeps. Rows with no swept entries may be
    /// masked off, including dense rows and rows with only constant entries.
    pub fn tape(self) -> &'a SplitCompiledExpr {
        self.jac.assembly_tape()
    }

    /// Constant entries in place, zero elsewhere, including mass-only slots.
    pub fn template(self) -> &'a [f64] {
        &self.layout.template
    }

    /// Forward sweeps in colour order. The model's columns are global state indices.
    pub fn colors(self) -> impl ExactSizeIterator<Item = ColorSweep<'a>> {
        self.layout
            .color_to_slots
            .iter()
            .enumerate()
            .map(move |(color, entries)| ColorSweep {
                coloring: &self.jac.coloring,
                color,
                entries,
            })
    }

    /// Each group shares a single forward pass across its reverse sweeps.
    pub fn dense(self) -> impl ExactSizeIterator<Item = DenseBlock<'a>> {
        self.jac
            .dense_rows
            .iter()
            .zip(&self.layout.dense_row_slots)
            .map(|(split, scatter)| DenseBlock {
                tape: &split.tape,
                rows: &split.rows,
                scatter,
            })
    }
}

/// One forward sweep and the entries it supplies.
#[derive(Debug, Clone, Copy)]
pub struct ColorSweep<'a> {
    coloring: &'a ColumnColoring,
    color: usize,
    entries: &'a [ColorScatterEntry],
}

impl<'a> ColorSweep<'a> {
    /// States seeded with one, in ascending order. All other seeds are zero.
    pub fn columns(self) -> &'a [usize] {
        self.coloring.columns_with_color(self.color)
    }

    /// Whether the sweep seeds this state, in constant time.
    ///
    /// # Panics
    /// If `state` is outside the model's state vector.
    pub const fn seeds(self, state: usize) -> bool {
        self.coloring.colors()[state] == self.color
    }

    /// Each `(tangent row, CSC slot)` this sweep fills.
    pub fn scatter(self) -> impl ExactSizeIterator<Item = (usize, usize)> + 'a {
        self.entries.iter().map(|entry| (entry.row, entry.slot))
    }
}

/// One reverse tape for a group of dense rows.
#[derive(Debug, Clone, Copy)]
pub struct DenseBlock<'a> {
    pub tape: &'a AdjointTape,
    /// Global output row for each local row of the tape.
    pub rows: &'a [usize],
    /// For each local row, the `(state, CSC slot)` pairs its gradient fills.
    pub scatter: &'a [Vec<(usize, usize)>],
}
