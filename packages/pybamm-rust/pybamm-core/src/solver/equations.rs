//! The equation bundle diffsol solves.
//!
//! Operator views are minted per call, since diffsol's operator traits borrow per call.

use std::cell::RefCell;

use diffsol::matrix::sparse_faer::FaerSparseMat;
use diffsol::vector::faer_serial::FaerVec;
use diffsol::{
    FaerContext, OdeEquations, OdeEquationsImplicitSens, OdeEquationsRef, Op, UnitCallable,
};

use super::init::InitOp;
use super::mass::MassOp;
use super::observable::ObservableOp;
use super::rhs::RhsOp;
use super::solve::PreparedSolver;
use super::{FaerSparsity, lane, lane_mut};
use crate::model::{CompiledModel, Workspace};
use crate::params::ParamBinding;

/// One solve's state over a shared [`PreparedSolver`], as diffsol's `OdeEquations`.
pub struct Equations<'p> {
    pub(super) prepared: &'p PreparedSolver,
    /// Borrowed per call by the operator views.
    pub(super) workspace: RefCell<Workspace>,
    pub(super) params: Vec<f64>,
    /// The packed inputs, or one differentiated parameter per entry on the sens path.
    pub(super) binding: ParamBinding,
    pub(super) y0: Vec<f64>,
    /// `dy0/dp`, column-major `n_states x binding.len()`; empty means zero.
    pub(super) y0_sens: Vec<f64>,
    pub(super) context: FaerContext,
}

impl<'p> Equations<'p> {
    pub(super) fn compiled(&self) -> &'p CompiledModel {
        self.prepared.compiled()
    }

    pub(super) const fn jac_sparsity(&self) -> &'p FaerSparsity {
        self.prepared.jac_sparsity()
    }

    pub(super) const fn mass_sparsity(&self) -> &'p FaerSparsity {
        self.prepared.mass_sparsity()
    }

    pub(super) fn mass_csc_values(&self) -> &'p [f64] {
        self.prepared.mass_csc_values()
    }
}

impl std::fmt::Debug for Equations<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Equations")
            .field("n_states", &self.compiled().n_states())
            .field("nparams", &self.binding.len())
            .finish_non_exhaustive()
    }
}

impl Op for Equations<'_> {
    type T = f64;
    type V = FaerVec<f64>;
    type M = FaerSparseMat<f64>;
    type C = FaerContext;

    fn nstates(&self) -> usize {
        self.compiled().n_states()
    }
    fn nout(&self) -> usize {
        self.compiled().n_states()
    }
    fn nparams(&self) -> usize {
        self.binding.len()
    }
    fn context(&self) -> &Self::C {
        &self.context
    }
}

impl<'a> OdeEquationsRef<'a> for Equations<'_> {
    type Rhs = RhsOp<'a>;
    type Mass = MassOp<'a>;
    type Root = ObservableOp<'a>;
    type Init = InitOp<'a>;
    /// Never constructed: the solve loop evaluates output variables itself.
    type Out = UnitCallable<FaerSparseMat<f64>>;
    /// Never constructed: `PyBaMM` events terminate the solve rather than reset it.
    type Reset = UnitCallable<FaerSparseMat<f64>>;
}

impl OdeEquations for Equations<'_> {
    fn rhs(&self) -> RhsOp<'_> {
        RhsOp(self)
    }

    fn mass(&self) -> Option<MassOp<'_>> {
        Some(MassOp(self))
    }

    fn root(&self) -> Option<ObservableOp<'_>> {
        (self.compiled().total_event_len() > 0).then_some(ObservableOp(self))
    }

    fn out(&self) -> Option<UnitCallable<FaerSparseMat<f64>>> {
        None
    }

    fn init(&self) -> InitOp<'_> {
        InitOp(self)
    }

    /// Splice `p` into the packed inputs, leaving those it does not cover unchanged.
    fn set_params(&mut self, p: &FaerVec<f64>) {
        self.binding.splice_into(&mut self.params, lane(p));
    }

    /// Read `p` back out of the packed input vector.
    fn get_params(&self, p: &mut FaerVec<f64>) {
        self.binding.gather_from(&self.params, lane_mut(p));
    }
}

// Compile-time check that `Equations` meets the `OdeEquationsImplicitSens` bounds.
const _: fn() = || {
    const fn assert_implicit_sens<T: OdeEquationsImplicitSens>() {}
    assert_implicit_sens::<Equations<'_>>();
};
