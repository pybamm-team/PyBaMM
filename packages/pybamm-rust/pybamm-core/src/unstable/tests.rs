use super::*;
use crate::model::test_fixtures::{compile, compile_with, dense_row_model, identity_mass_matrix};
use crate::test_support::bits;
use crate::{Arena, CompiledModelOptions, Node, TangentInputs, Wrt};

fn check_assembly(model: &CompiledModel, state: &[f64], dense_rows: &[usize]) {
    let plan = jacobian_plan(model);
    let mut assembled = plan.template.to_vec();
    let tape = CompiledExpr::from_ir(plan.tape.ir().clone());
    let mut scratch = vec![0.0; tape.scratch_len()];
    for (seed, scatter) in plan.colors {
        let values = tape.eval_with_tangent(
            &mut scratch,
            0.0,
            state,
            &[],
            &[],
            &TangentInputs::along(Wrt::States, &seed),
        );
        for (row, slot) in scatter {
            assembled[slot] = values[row];
        }
    }

    let mut rows = Vec::new();
    for block in plan.dense {
        let mut values = vec![0.0; block.tape.scratch_len()];
        let mut bar = vec![0.0; values.len()];
        let mut grad = vec![0.0; state.len()];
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
    let model = compile(&arena, rhs, identity_mass_matrix(2), 2, 0);
    check_assembly(&model, &[3.0, -2.0], &[]);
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
fn a_generator_can_fold_the_same_table_with_constant_or_computed_ordinates() {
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
