#![cfg(feature = "unstable-codegen")]

use pybamm_core::unstable::jacobian_plan;
use pybamm_core::{
    Arena, CompiledModel, CompiledModelOptions, CoreError, CsrData, DagRef, Node, PackedWidth,
    Shape,
};

#[test]
fn public_plan_exposes_both_sweeps_and_dense_row_gradients() -> Result<(), CoreError> {
    const N: usize = 20;
    let mut arena = Arena::new();
    let y = arena.alloc(Node::StateVector { start: 0, end: N });
    let maximum = arena.alloc(Node::MaxReduce(y));
    let tail = arena.alloc(Node::StateVector { start: 1, end: N });
    let squares = arena.alloc(Node::Mul(tail, tail));
    let rhs = arena.alloc(Node::Concat(vec![maximum, squares]));
    let mass = CsrData::try_new(vec![0; N + 1], vec![], vec![], Shape::matrix(N, N))?;
    let model = CompiledModel::new(
        DagRef::new(&arena, rhs),
        mass,
        N,
        PackedWidth::new(0),
        CompiledModelOptions::default(),
    )?;

    let plan = jacobian_plan(&model);
    let color = plan.colors().next().expect("diagonal sweep");
    assert!(!color.seeds(0));
    assert_eq!(color.scatter().len(), N - 1);
    let block = plan.dense().next().expect("dense maximum row");
    assert_eq!(block.rows, &[0]);
    assert_eq!(block.scatter[0].len(), N);

    let mut state = [0.0; N];
    state[0] = 1.0;
    let mut values = vec![0.0; block.tape.scratch_len()];
    let mut bar = vec![0.0; values.len()];
    let mut gradient = [0.0; N];
    block.tape.eval_forward(&mut values, 0.0, &state, &[], &[]);
    block
        .tape
        .assemble_row(&values, &[], &mut bar, &mut gradient, 0);
    assert_eq!(gradient.as_slice(), &state);
    Ok(())
}
