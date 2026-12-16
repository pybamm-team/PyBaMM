//! Compare the experimental views with evaluation by the compiled model.

use super::*;
use crate::model::test_fixtures::{compile, compile_with, dense_row_model, identity_mass_matrix};
use crate::test_support::bits;
use crate::{Arena, CompiledModelOptions, Node, Shape, TangentInputs, Wrt};

fn check_assembly(model: &CompiledModel, state: &[f64], dense_rows: &[usize]) {
    let plan = jacobian_plan(model);
    let mut assembled = plan.template().to_vec();
    let mut scratch = vec![0.0; plan.tape().scratch_len()];
    let mut primal = plan.tape().eval_primal(&mut scratch, 0.0, state, &[], &[]);
    let mut seed = vec![0.0; state.len()];
    for color in plan.colors() {
        for &column in color.columns() {
            seed[column] = 1.0;
        }
        for (i, &value) in seed.iter().enumerate() {
            assert_eq!(color.seeds(i), value != 0.0);
        }
        let values = primal.eval_tangent(&TangentInputs::along(Wrt::States, &seed));
        for (row, slot) in color.scatter() {
            assembled[slot] = values[row];
        }
        for &column in color.columns() {
            seed[column] = 0.0;
        }
    }

    let mut rows = Vec::new();
    let mut grad = vec![0.0; state.len()];
    for block in plan.dense() {
        let mut values = vec![0.0; block.tape.scratch_len()];
        let mut bar = vec![0.0; values.len()];
        block.tape.eval_forward(&mut values, 0.0, state, &[], &[]);
        for (local, scatter) in block.scatter.iter().enumerate() {
            rows.push(block.rows[local]);
            block
                .tape
                .assemble_row(&values, &[], &mut bar, &mut grad, local);
            for &(column, slot) in scatter {
                assembled[slot] = grad[column];
            }
        }
        block.tape.clear_state_reads(&mut grad);
    }
    assert_eq!(rows, dense_rows);

    let mut expected = vec![0.0; model.nnz()];
    let mut ws = model.create_workspace();
    model.assemble_jacobian_csc_no_mass(&mut ws, 0.0, state, &[], &mut expected);
    assert_eq!(bits(&assembled), bits(&expected));

    let cj = 1.25;
    for (&slot, &mass) in mass_slots(model).iter().zip(model.mass_matrix().data()) {
        assembled[slot] -= cj * mass;
    }
    model.assemble_jacobian_csc_into(&mut ws, 0.0, state, &[], cj, &mut expected);
    assert_eq!(bits(&assembled), bits(&expected));
}

#[test]
fn colour_sweeps_reproduce_the_merged_jacobian() {
    let mut arena = Arena::new();
    let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
    let rhs = arena.alloc(Node::Mul(y, y));
    let mass = CsrData::try_new(
        vec![0, 1, 2],
        vec![1, 0],
        vec![3.0, -0.5],
        Shape::matrix(2, 2),
    )
    .expect("off-diagonal mass");
    let model = compile(&arena, rhs, mass, 2, 0);
    check_assembly(&model, &[3.0, -2.0], &[]);
}

#[test]
fn colors_skip_constant_columns_and_keep_global_state_indices() {
    let mut arena = Arena::new();
    let x = arena.alloc(Node::StateVector { start: 0, end: 1 });
    let y = arena.alloc(Node::StateVector { start: 1, end: 2 });
    let z = arena.alloc(Node::StateVector { start: 2, end: 3 });
    let product = arena.alloc(Node::Mul(x, z));
    let rhs = arena.alloc(Node::Concat(vec![product, y, z]));
    let model = compile(&arena, rhs, identity_mass_matrix(3), 3, 0);
    let plan = jacobian_plan(&model);
    assert_eq!(plan.colors().len(), 2);
    assert!(plan.colors().all(|color| !color.seeds(1)));
    check_assembly(&model, &[3.0, -2.0, 7.0], &[]);

    let linear = compile(&arena, x, identity_mass_matrix(1), 1, 0);
    assert_eq!(jacobian_plan(&linear).colors().len(), 0);
}

#[test]
fn dense_reverse_sweeps_handle_shared_and_mass_only_slots() {
    let n = 20;
    let state: Vec<_> = (0..n).map(|i| (i as f64).cos() + 0.6).collect();
    let first = dense_row_model(n, 1..n, true, identity_mass_matrix(n));
    let last = dense_row_model(n, 0..n, false, identity_mass_matrix(n));
    check_assembly(&first, &state, &[0]);
    check_assembly(&last, &state, &[n - 1]);
}

#[test]
fn dense_rows_share_a_forward_pass_and_scatter_separate_gradients() {
    let n = 32;
    let mut arena = Arena::new();
    let y = arena.alloc(Node::StateVector { start: 0, end: n });
    let squares = arena.alloc(Node::Mul(y, y));
    let weights = CsrData::try_new(
        vec![0, n, 2 * n],
        (0..n).chain(0..n).collect(),
        (1..=2 * n).map(|i| i as f64).collect(),
        Shape::matrix(2, n),
    )
    .expect("two dense rows");
    let weights = arena.alloc(Node::SparseMatrix(Box::new(weights)));
    let dense = arena.alloc(Node::MatMul(weights, squares));
    let rest = arena.alloc(Node::StateVector { start: 2, end: n });
    let diagonal = arena.alloc(Node::Sin(rest));
    let rhs = arena.alloc(Node::Concat(vec![dense, diagonal]));
    let model = compile(&arena, rhs, identity_mass_matrix(n), n, 0);
    let plan = jacobian_plan(&model);
    assert_eq!(plan.dense().len(), 1);
    assert_eq!(plan.dense().next().expect("one block").rows, &[0, 1]);
    let state: Vec<_> = (0..n).map(|i| i as f64 + 0.25).collect();
    check_assembly(&model, &state, &[0, 1]);
}

#[test]
fn dense_blocks_can_reuse_a_gradient_when_their_state_reads_differ() {
    let n = 24;
    let mut arena = Arena::new();
    let y = arena.alloc(Node::StateVector { start: 0, end: n });
    let tail = arena.alloc(Node::StateVector { start: 1, end: n });
    let maximum = arena.alloc(Node::MaxReduce(y));
    let tail_maximum = arena.alloc(Node::MaxReduce(tail));
    let diagonal = arena.alloc(Node::StateVector { start: 5, end: n });
    // The first tape writes grad[0], which the second tape never touches.
    let mut rows = vec![maximum; 4];
    rows.extend([tail_maximum, diagonal]);
    let rhs = arena.alloc(Node::Concat(rows));
    let model = compile(&arena, rhs, identity_mass_matrix(n), n, 0);
    assert_eq!(jacobian_plan(&model).dense().len(), 2);

    let mut state = vec![0.0; n];
    state[0] = 2.0;
    state[1] = 1.0;
    check_assembly(&model, &state, &[0, 1, 2, 3, 4]);
}

#[test]
fn the_observable_tape_returns_outputs_in_declaration_order() {
    let mut arena = Arena::new();
    let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
    let rhs = arena.alloc(Node::Mul(y, y));
    let options = CompiledModelOptions {
        outputs: &[rhs, y],
        ..CompiledModelOptions::default()
    };
    let model = compile_with(&arena, rhs, identity_mass_matrix(1), 1, 0, options);
    assert!(observable_tape(&model, ObservableKind::Events).is_none());
    let tape = observable_tape(&model, ObservableKind::Outputs).expect("compiled outputs");
    let mut scratch = vec![0.0; tape.scratch_len()];
    assert_eq!(tape.eval(&mut scratch, 0.0, &[3.0], &[], &[]), &[9.0, 3.0]);
}

#[test]
fn computed_ordinates_match_constant_ordinates() {
    let table = InterpolantData::try_new(vec![0.0, 2.0, 3.0], vec![1.0, 5.0, 4.0])
        .expect("a valid linear table");
    let (knots, values, slopes) = linear_table(&table);
    assert_eq!(slopes, &[2.0, -1.0]);
    for x in [-0.5, 0.0, 1.0, 2.0, 2.5, 3.5] {
        for derivative in [false, true] {
            let computed = linear_by(knots, x, |k| values[k], derivative);
            assert_eq!(computed.to_bits(), linear(&table, x, derivative).to_bits());
        }
    }
}

#[test]
fn one_knot_has_constant_value_and_zero_slope() {
    let table = InterpolantData::try_new(vec![0.0], vec![3.0]).expect("a valid constant table");
    let (knots, values, _) = linear_table(&table);
    for x in [-1.0, 0.0, 1.0] {
        for derivative in [false, true] {
            let computed = linear_by(knots, x, |k| values[k], derivative);
            assert_eq!(computed.to_bits(), linear(&table, x, derivative).to_bits());
        }
    }
}
