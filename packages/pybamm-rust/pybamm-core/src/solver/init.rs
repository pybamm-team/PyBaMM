//! Initial-condition operator, with a per-solve `dy0/dp` seed (empty means zero).

use diffsol::matrix::sparse_faer::FaerSparseMat;
use diffsol::vector::faer_serial::FaerVec;
use diffsol::{ConstantOp, ConstantOpSens, FaerContext, Op};

use super::equations::Equations;
use super::{FaerSparsity, dense_faer_sparsity, lane, lane_mut, values_mut};

/// Initial-condition operator returning the stored `y0`.
#[derive(Debug)]
pub struct InitOp<'a>(pub(super) &'a Equations<'a>);

impl Op for InitOp<'_> {
    type T = f64;
    type V = FaerVec<f64>;
    type M = FaerSparseMat<f64>;
    type C = FaerContext;

    fn nstates(&self) -> usize {
        0
    }
    fn nout(&self) -> usize {
        self.0.y0.len()
    }
    fn nparams(&self) -> usize {
        self.0.binding.len()
    }
    fn context(&self) -> &Self::C {
        &self.0.context
    }
}

impl ConstantOp for InitOp<'_> {
    fn call_inplace(&self, _t: f64, y: &mut FaerVec<f64>) {
        lane_mut(y).copy_from_slice(&self.0.y0);
    }
}

impl ConstantOpSens for InitOp<'_> {
    /// Write `dy0/dp · v` into `y`, or zeros if no seed was given.
    fn sens_mul_inplace(&self, _t: f64, v: &FaerVec<f64>, y: &mut FaerVec<f64>) {
        let out = lane_mut(y);
        out.fill(0.0);
        let y0_sens = &self.0.y0_sens;
        if y0_sens.is_empty() {
            return;
        }
        let n_states = self.nout();
        for (col, &v_col) in lane(v).iter().enumerate() {
            if v_col == 0.0 {
                continue;
            }
            let offset = col * n_states;
            for (out_i, &s_i) in out.iter_mut().zip(&y0_sens[offset..offset + n_states]) {
                *out_i += v_col * s_i;
            }
        }
    }

    /// Write the full `dy0/dp` matrix into `y`, or zeros if no seed was given.
    ///
    /// `y` uses the dense column-major pattern of `y0_sens`, so values copy directly.
    fn sens_inplace(&self, _t: f64, y: &mut FaerSparseMat<f64>) {
        let values = values_mut(y);
        if self.0.y0_sens.is_empty() {
            values.fill(0.0);
        } else {
            values.copy_from_slice(&self.0.y0_sens);
        }
    }

    fn sens_sparsity(&self) -> Option<FaerSparsity> {
        Some(dense_faer_sparsity(self.nout(), self.nparams()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;
    use crate::model::test_fixtures::{compile_with_sens, identity_mass_matrix, input};
    use crate::node::Node;
    use crate::params::ParamIdx;
    use crate::solver::solve::{InputSet, PreparedSolver, SolverConfig};
    use diffsol::{Context, Matrix, OdeEquations, Vector};

    /// Run `test` on the init operator of three states and two sensitivity parameters, seeded
    /// with `y0_sens`.
    fn with_init_op(y0_sens: &[f64], test: impl FnOnce(&InitOp<'_>)) {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 3 });
        let a = input(&mut arena, "a", 0, 0, 1);
        let b = input(&mut arena, "b", 1, 1, 1);
        let ab = arena.alloc(Node::Mul(a, b));
        let scaled = arena.alloc(Node::Mul(ab, y));
        let rhs = arena.alloc(Node::Neg(scaled));
        let params = [ParamIdx::new(0), ParamIdx::new(1)];
        let model = compile_with_sens(&arena, rhs, identity_mass_matrix(3), 3, 2, &params);
        let prepared =
            PreparedSolver::new(model, SolverConfig::new(1e-8, &[1e-8; 3])).expect("prepare");
        let set = InputSet::new(&[0.0; 3], &[0.0; 2]).with_sens_seed(y0_sens);
        test(&prepared.test_equations(set).init());
    }

    fn sens_column(op: &InitOp<'_>, col: usize) -> Vec<f64> {
        let ctx = FaerContext::default();
        let mut v = ctx.vector_zeros::<FaerVec<f64>>(op.nparams());
        v.set_index(col, 1.0);
        let mut y = ctx.vector_zeros::<FaerVec<f64>>(op.nout());
        op.sens_mul_inplace(0.0, &v, &mut y);
        lane(&y).to_vec()
    }

    #[test]
    fn empty_seed_is_all_zero() {
        with_init_op(&[], |op| {
            assert_eq!(sens_column(op, 0), vec![0.0; 3]);
            assert_eq!(sens_column(op, 1), vec![0.0; 3]);
        });
    }

    #[test]
    fn mixed_direction_is_the_matvec() {
        with_init_op(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], |op| {
            let ctx = FaerContext::default();
            let mut v = ctx.vector_zeros::<FaerVec<f64>>(2);
            v.set_index(0, 2.0);
            v.set_index(1, -1.0);
            let mut y = ctx.vector_zeros::<FaerVec<f64>>(3);
            op.sens_mul_inplace(0.0, &v, &mut y);
            assert_eq!(lane(&y), &[2.0 - 4.0, 4.0 - 5.0, 6.0 - 6.0]);
        });
    }

    fn dense_sens_matrix(op: &InitOp<'_>) -> FaerSparseMat<f64> {
        FaerSparseMat::new_from_sparsity(
            op.nout(),
            op.nparams(),
            op.sens_sparsity(),
            FaerContext::default(),
        )
    }

    #[test]
    fn sens_inplace_copies_the_seed_the_probing_default_reads() {
        let seed = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        with_init_op(&seed, |op| {
            let mut copied = dense_sens_matrix(op);
            let mut probed = dense_sens_matrix(op);
            op.sens_inplace(0.0, &mut copied);
            op._default_sens_inplace(0.0, &mut probed);
            assert_eq!(values_mut(&mut copied), &seed);
            assert_eq!(values_mut(&mut copied), values_mut(&mut probed));
        });
    }

    #[test]
    fn sens_inplace_of_an_empty_seed_overwrites_with_zeros() {
        with_init_op(&[], |op| {
            let mut m = dense_sens_matrix(op);
            values_mut(&mut m).fill(9.0);
            op.sens_inplace(0.0, &mut m);
            assert_eq!(values_mut(&mut m), &[0.0; 6]);
        });
    }

    #[test]
    fn output_is_overwritten_not_accumulated() {
        with_init_op(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], |op| {
            let ctx = FaerContext::default();
            let mut v = ctx.vector_zeros::<FaerVec<f64>>(2);
            v.set_index(0, 1.0);
            let mut y = ctx.vector_zeros::<FaerVec<f64>>(3);
            y.set_index(0, 99.0);
            op.sens_mul_inplace(0.0, &v, &mut y);
            assert_eq!(lane(&y), &[1.0, 2.0, 3.0]);
        });
    }
}
