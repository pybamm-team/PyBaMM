#![cfg(feature = "unstable-codegen")]

use pybamm_core::unstable::jacobian_plan;
use pybamm_core::{
    Arena, CompiledModel, CompiledModelOptions, CoreError, CsrData, DagRef, Node, PackedWidth,
    Shape, TangentInputs, Wrt,
};

#[test]
fn public_plan_exposes_both_sweeps_and_dense_row_gradients() -> Result<(), CoreError> {
    const N: usize = 20;
    let mut arena = Arena::new();
    let y = arena.alloc(Node::StateVector { start: 0, end: N });
    let maximum = arena.alloc(Node::MaxReduce(y));
    let tail = arena.alloc(Node::StateVector { start: 1, end: N });
    let scale = arena.alloc(Node::InputParameter {
        name: "scale".to_string(),
        index: 0,
        offset: 0,
        width: 1,
    });
    let peak = arena.alloc(Node::Mul(scale, maximum));
    let diagonal = arena.alloc(Node::Mul(scale, tail));
    let rhs = arena.alloc(Node::Concat(vec![peak, diagonal]));
    let mass = CsrData::try_new(vec![0; N + 1], vec![], vec![], Shape::matrix(N, N))?;
    let model = CompiledModel::new(
        DagRef::new(&arena, rhs),
        mass,
        N,
        PackedWidth::new(1),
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
    let inputs = [2.0];
    let mut seed = [0.0; N];
    for &column in color.columns() {
        seed[column] = 1.0;
    }
    let mut scratch = vec![0.0; plan.tape().scratch_len()];
    let mut primal = plan
        .tape()
        .eval_primal(&mut scratch, 0.0, &state, &[], &inputs);
    let tangent = primal.eval_tangent(&TangentInputs::along(Wrt::States, &seed));
    assert_eq!(&tangent[1..], &[2.0; N - 1]);

    let mut values = vec![0.0; block.tape.scratch_len()];
    let mut bar = vec![0.0; values.len()];
    let mut gradient = [0.0; N];
    block
        .tape
        .eval_forward(&mut values, 0.0, &state, &[], &inputs);
    block
        .tape
        .assemble_row(&values, &inputs, &mut bar, &mut gradient, 0);
    let mut expected = [0.0; N];
    expected[0] = 2.0;
    assert_eq!(gradient, expected);
    Ok(())
}
