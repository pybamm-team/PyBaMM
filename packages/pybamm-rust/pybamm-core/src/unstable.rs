//! Experimental views of compiled models, enabled by `unstable-codegen`.
//!
//! Pin the exact core revision. These functions and the representation they expose
//! can change whenever the compiler changes.

use std::ops::Range;

pub use crate::branch_regions::active_branch;
use crate::ir::ids::{ArrayIdx, Width};
use crate::ir::{BinaryOp, ConstPool, Slot, TypedIr, UnaryOp};
pub use crate::jacobian::plan::{AssemblyPlan, ColorSweep, DenseBlock};
pub use crate::model::codegen::{jacobian_plan, mass_slots};
use crate::node::{
    CsrData, CubicInterpolantData, ExprInterpolantData, InputInterpolantData, InterpolantData,
    Ordinate,
};
use crate::{CompiledExpr, CompiledModel, ObservableKind, eval};

/// The fused tape in declaration order, the only observable, or no tape for an empty family.
pub fn observable_tape(model: &CompiledModel, kind: ObservableKind) -> Option<&CompiledExpr> {
    model.observables(kind).primal()
}

/// State ranges read by the tape, with overlapping reads merged.
pub fn merged_state_reads(ir: &TypedIr) -> Vec<Range<usize>> {
    crate::adjoint::merged_state_reads(ir)
}

/// Location of the result in the evaluation buffer.
pub const fn root_slot(ir: &TypedIr) -> Slot {
    ir.root_slot()
}

/// Constant values for a `LoadArray` instruction.
///
/// # Panics
/// If the range falls outside the pool's array data.
pub fn array(pool: &ConstPool, index: ArrayIdx, width: Width) -> &[f64] {
    pool.get_array(index, width)
}

/// Stored column indices and values of each sparse row.
pub fn rows(csr: &CsrData) -> impl Iterator<Item = (&[usize], &[f64])> {
    csr.rows()
}

/// Fold a binary instruction using the evaluator's arithmetic.
pub fn binary(op: BinaryOp, x: f64, y: f64) -> f64 {
    op.apply(x, y)
}

/// Fold a unary instruction using the evaluator's arithmetic.
pub fn unary(op: UnaryOp, x: f64) -> f64 {
    op.apply(x)
}

/// Knot positions, ordinates and slopes between successive knots.
pub fn linear_table(table: &InterpolantData) -> (&[f64], &[f64], &[f64]) {
    (&table.x_data, &table.y_data, &table.slopes)
}

/// Knot positions and the source of each ordinate.
pub fn input_table(table: &InputInterpolantData) -> (&[f64], &[Ordinate]) {
    (&table.knots, &table.ordinates)
}

/// Knots for ordinates computed by another expression.
pub fn expr_knots(table: &ExprInterpolantData) -> &[f64] {
    &table.knots
}

/// Segment boundaries and polynomial coefficients in ascending powers.
pub fn cubic_table(table: &CubicInterpolantData) -> (&[f64], &[[f64; 4]]) {
    (&table.breakpoints, &table.coeffs)
}

/// Fold a linear interpolation or its derivative on a constant table.
pub fn linear(table: &InterpolantData, x: f64, derivative: bool) -> f64 {
    if derivative {
        eval::interp_linear_1d_deriv(table, x)
    } else {
        eval::interp_linear_1d(table, x)
    }
}

/// Fold a linear interpolation or its derivative with computed ordinates.
///
/// Pass the strictly increasing knots from the table. A single knot is constant.
///
/// # Panics
/// If `knots` is empty.
pub fn linear_by(knots: &[f64], x: f64, ordinate: impl Fn(usize) -> f64, derivative: bool) -> f64 {
    match knots {
        [] => panic!("linear interpolation needs at least one knot"),
        [_] if derivative => 0.0,
        [_] => ordinate(0),
        _ if derivative => eval::interp_linear_1d_slope_by(knots, x, ordinate),
        _ => eval::interp_linear_1d_by(knots, x, ordinate),
    }
}

#[cfg(test)]
mod tests;
