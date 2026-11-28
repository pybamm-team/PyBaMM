//! Mass matrix operator over the constant CSR `M`.
//!
//! A zero *column* `i` makes state `i` algebraic. diffsol's init partition tests the diagonal
//! instead, which disagrees only on a zero diagonal beside an off-diagonal non-zero.

use diffsol::matrix::sparse_faer::FaerSparseMat;
use diffsol::vector::faer_serial::FaerVec;
use diffsol::{FaerContext, LinearOp, Matrix, Op, Vector};

use super::equations::Equations;
use super::values_mut;

/// Mass operator `M`, constant in `t` and `p`.
#[derive(Debug)]
pub struct MassOp<'a>(pub(super) &'a Equations<'a>);

impl Op for MassOp<'_> {
    type T = f64;
    type V = FaerVec<f64>;
    type M = FaerSparseMat<f64>;
    type C = FaerContext;

    fn nstates(&self) -> usize {
        self.0.compiled().n_states()
    }
    fn nout(&self) -> usize {
        self.0.compiled().n_states()
    }
    fn nparams(&self) -> usize {
        0
    }
    fn context(&self) -> &Self::C {
        &self.0.context
    }
}

impl LinearOp for MassOp<'_> {
    /// Compute `y = M @ x + beta * y` for each lane of `x` and `y`.
    fn gemv_inplace(&self, x: &FaerVec<f64>, _t: f64, beta: f64, y: &mut FaerVec<f64>) {
        let compiled = self.0.compiled();
        FaerVec::for_each_batch_mut_host([y], [x], |[y], [x], _| {
            compiled.mass_gemv(x, beta, y);
        });
    }

    /// Copy M's precomputed values into `y`, which uses this operator's `sparsity`.
    fn matrix_inplace(&self, _t: f64, y: &mut FaerSparseMat<f64>) {
        values_mut(y).copy_from_slice(self.0.mass_csc_values());
    }

    fn sparsity(&self) -> Option<<FaerSparseMat<f64> as Matrix>::Sparsity> {
        Some(self.0.mass_sparsity().clone())
    }
}
