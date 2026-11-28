//! Observable operator: the model's events as diffsol's `root` function.

use diffsol::matrix::sparse_faer::FaerSparseMat;
use diffsol::vector::faer_serial::FaerVec;
use diffsol::{FaerContext, NonLinearOp, NonLinearOpJacobian, NonLinearOpSens, Op};

use super::equations::Equations;
use super::{lane, lane_mut};
use crate::observable::ObservableKind;

/// The concatenated events as `H(t, y; p)`.
#[derive(Debug)]
pub struct ObservableOp<'a>(pub(super) &'a Equations<'a>);

/// The only family a solve hands diffsol.
const KIND: ObservableKind = ObservableKind::Events;

impl Op for ObservableOp<'_> {
    type T = f64;
    type V = FaerVec<f64>;
    type M = FaerSparseMat<f64>;
    type C = FaerContext;

    fn nstates(&self) -> usize {
        self.0.compiled().n_states()
    }
    /// The events' concatenated length.
    fn nout(&self) -> usize {
        self.0.compiled().observables(KIND).total_len()
    }
    fn nparams(&self) -> usize {
        self.0.binding.len()
    }
    fn context(&self) -> &Self::C {
        &self.0.context
    }
}

impl NonLinearOp for ObservableOp<'_> {
    fn call_inplace(&self, x: &FaerVec<f64>, t: f64, y: &mut FaerVec<f64>) {
        let eqn = self.0;
        let mut ws = eqn.workspace.borrow_mut();
        // diffsol gives no y_dot; PreparedSolver::new refuses events that read it
        eqn.compiled()
            .eval_observables(&mut ws, KIND, t, lane(x), &[], &eqn.params, lane_mut(y));
    }
}

/// Why the event tangents are never called, though diffsol's sensitivity bounds require them.
const NO_EVENT_TANGENTS: &str =
    "diffsol differentiates events only to apply a reset, and no solve sets one";

impl NonLinearOpJacobian for ObservableOp<'_> {
    fn jac_mul_inplace(
        &self,
        _x: &FaerVec<f64>,
        _t: f64,
        _v: &FaerVec<f64>,
        _y: &mut FaerVec<f64>,
    ) {
        unreachable!("{NO_EVENT_TANGENTS}");
    }
}

impl NonLinearOpSens for ObservableOp<'_> {
    fn sens_mul_inplace(
        &self,
        _x: &FaerVec<f64>,
        _t: f64,
        _v: &FaerVec<f64>,
        _y: &mut FaerVec<f64>,
    ) {
        unreachable!("{NO_EVENT_TANGENTS}");
    }
}
