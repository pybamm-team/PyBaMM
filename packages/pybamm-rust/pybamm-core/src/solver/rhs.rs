//! Right-hand-side operator: `f(t, y; p)`, its sparse `df/dy`, and `df/dp`.
//!
//! `df/dp` columns are numbered by position in the parameter subset, not registration index.

use diffsol::matrix::sparse_faer::FaerSparseMat;
use diffsol::vector::faer_serial::FaerVec;
use diffsol::{
    Context, FaerContext, Matrix, NonLinearOp, NonLinearOpJacobian, NonLinearOpSens, Op, Vector,
};

use super::equations::Equations;
use super::{FaerSparsity, dense_faer_sparsity, lane, lane_mut, lanes, lanes_mut, values_mut};

/// RHS operator `f(t, y; p)`.
#[derive(Debug)]
pub struct RhsOp<'a>(pub(super) &'a Equations<'a>);

impl Op for RhsOp<'_> {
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
        self.0.binding.len()
    }
    fn context(&self) -> &Self::C {
        &self.0.context
    }
}

impl NonLinearOp for RhsOp<'_> {
    fn call_inplace(&self, x: &FaerVec<f64>, t: f64, y: &mut FaerVec<f64>) {
        let eqn = self.0;
        let mut ws = eqn.workspace.borrow_mut();
        eqn.compiled()
            .eval_rhs(&mut ws, t, lane(x), &eqn.inputs, lane_mut(y));
    }
}

impl NonLinearOpJacobian for RhsOp<'_> {
    /// Write `df/dy · v` into `y` for each lane of `v`, all at state `x`.
    fn jac_mul_inplace(&self, x: &FaerVec<f64>, t: f64, v: &FaerVec<f64>, y: &mut FaerVec<f64>) {
        assert_eq!(
            v.context().nbatch(),
            y.context().nbatch(),
            "jac_mul direction and output lanes differ"
        );
        let eqn = self.0;
        let mut ws = eqn.workspace.borrow_mut();
        eqn.compiled()
            .jac_action_at(&mut ws, t, lane(x), &eqn.inputs)
            .apply_lanes(lanes(v), lanes_mut(y));
    }

    fn jacobian_inplace(&self, x: &FaerVec<f64>, t: f64, y: &mut FaerSparseMat<f64>) {
        let eqn = self.0;
        let mut ws = eqn.workspace.borrow_mut();
        eqn.compiled().assemble_jacobian_csc_no_mass(
            &mut ws,
            t,
            lane(x),
            &eqn.inputs,
            values_mut(y),
        );
    }

    fn jacobian_sparsity(&self) -> Option<<FaerSparseMat<f64> as Matrix>::Sparsity> {
        Some(self.0.prepared.jac_sparsity().clone())
    }
}

impl NonLinearOpSens for RhsOp<'_> {
    fn sens_mul_inplace(&self, x: &FaerVec<f64>, t: f64, v: &FaerVec<f64>, y: &mut FaerVec<f64>) {
        let eqn = self.0;
        let mut ws = eqn.workspace.borrow_mut();
        eqn.compiled()
            .sens_action(&mut ws, t, lane(x), &eqn.inputs, lane(v), lane_mut(y));
    }

    /// Batched `df/dp`: one primal pass, then a tangent-only sweep per column.
    ///
    /// `y` must use the dense pattern of [`Self::sens_sparsity`].
    fn sens_inplace(&self, x: &FaerVec<f64>, t: f64, y: &mut FaerSparseMat<f64>) {
        let eqn = self.0;
        let mut ws = eqn.workspace.borrow_mut();
        eqn.compiled()
            .eval_sens_all(&mut ws, t, lane(x), &eqn.inputs, values_mut(y));
    }

    /// Dense pattern for `df/dp`: every state may depend on every parameter.
    fn sens_sparsity(&self) -> Option<FaerSparsity> {
        Some(dense_faer_sparsity(self.nstates(), self.nparams()))
    }
}
