//! Models shared by the solver's test modules.

use crate::arena::Arena;
use crate::model::test_fixtures::{
    compile, compile_with, differential_then_algebraic_mass, identity_mass_matrix, input,
};
use crate::model::{CompiledModel, CompiledModelOptions};
use crate::node::Node;
use crate::params::ParamIdx;

/// `dy/dt = -y` on one state, with no inputs and so no sensitivity parameters.
pub fn decay() -> CompiledModel {
    let mut arena = Arena::new();
    let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
    let neg = arena.alloc(Node::Scalar(-1.0));
    let rhs = arena.alloc(Node::Mul(neg, y));
    compile(&arena, rhs, identity_mass_matrix(1), 1, 0)
}

/// `dy/dt = -a*y`, output `2*y`, event `y - 0.4`, sensitivities wrt `a`.
///
/// From `y = 1` with `a = 1` the event fires at `t = ln 2.5`.
pub fn decay_with_output_and_event() -> CompiledModel {
    let mut arena = Arena::new();
    let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
    let a = input(&mut arena, "a", 0, 0, 1);
    let neg = arena.alloc(Node::Scalar(-1.0));
    let neg_a = arena.alloc(Node::Mul(neg, a));
    let rhs = arena.alloc(Node::Mul(neg_a, y));
    let two = arena.alloc(Node::Scalar(2.0));
    let output = arena.alloc(Node::Mul(two, y));
    let threshold = arena.alloc(Node::Scalar(0.4));
    let event = arena.alloc(Node::Sub(y, threshold));
    let options = CompiledModelOptions {
        sensitivities: &[ParamIdx::new(0)],
        outputs: &[output],
        events: &[event],
        ..CompiledModelOptions::default()
    };
    compile_with(&arena, rhs, identity_mass_matrix(1), 1, 1, options)
}

/// `dv/dt = -v` with `0 = v - 1`: `z` appears in no equation, so `M - cJ` has an empty column.
pub fn structurally_singular_dae() -> CompiledModel {
    let mut arena = Arena::new();
    let v = arena.alloc(Node::StateVector { start: 0, end: 1 });
    let neg = arena.alloc(Node::Scalar(-1.0));
    let dvdt = arena.alloc(Node::Mul(neg, v));
    let one = arena.alloc(Node::Scalar(1.0));
    let constraint = arena.alloc(Node::Sub(v, one));
    let rhs = arena.alloc(Node::Concat(vec![dvdt, constraint]));
    compile(&arena, rhs, differential_then_algebraic_mass(), 2, 0)
}
