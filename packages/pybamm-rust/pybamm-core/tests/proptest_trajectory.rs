//! Evaluating a tape along a trajectory, against one point at a time and finite differences.

mod common;

use common::cases::{
    ALL_EXTRAS, DagCase, Extra, TangentCase, arb_eval_case_with, arb_smooth_tangent_case_with,
    eval_dag,
};
use common::numeric_eq::{assert_bitwise_eq, assert_close};
use proptest::prelude::*;
use pybamm_core::trajectory::{Jvp, LanePoints, Points, TrajectoryScratch, TrajectoryTape};
use pybamm_core::{CompiledExpr, DagRef, Wrt};

const FD_STEP: f64 = 1e-5;
/// As `proptest_tangent_fd`: deep smooth compositions amplify FD truncation.
const RTOL: f64 = 1e-4;
const ATOL: f64 = 2e-6;
/// The registration index, packed offset and width of each `Extra::Inputs` leaf.
const INPUTS: [(usize, usize, usize); 3] = [(0, 0, 1), (1, 1, 2), (2, 3, 3)];
/// All but `Structural`, whose input tables seed ordinates under an index other than the one
/// owning their offsets, so no finite difference over the packed inputs follows them.
const FD_EXTRAS: &[Extra] = &[
    Extra::Inputs,
    Extra::Pow,
    Extra::MinMax,
    Extra::Zeros,
    Extra::Elementwise,
    Extra::Time,
];

/// `(case, ts, states)`: up to three walks of points, read at `|t| <= 1.5`.
fn arb_trajectory(min_points: usize) -> impl Strategy<Value = (DagCase, Vec<f64>, Vec<f64>)> {
    (arb_eval_case_with(ALL_EXTRAS), min_points..=140).prop_flat_map(|(case, n_points)| {
        let n_states = case.n_states;
        (
            Just(case),
            prop::collection::vec(-1.5_f64..1.5, n_points),
            prop::collection::vec(0.1_f64..10.0, n_states * n_points),
        )
    })
}

/// A smooth case with inputs, `n_points` times and an input direction.
fn arb_jvp_case() -> impl Strategy<Value = (TangentCase, Vec<f64>, Vec<f64>)> {
    (arb_smooth_tangent_case_with(FD_EXTRAS), 1_usize..=4).prop_flat_map(|(case, n_points)| {
        (
            Just(case),
            prop::collection::vec(-1.5_f64..1.5, n_points),
            prop::collection::vec(-1.0_f64..1.0, INPUTS.len()),
        )
    })
}

/// `expr` at each point in turn, point-major.
fn per_point(
    expr: &CompiledExpr,
    ts: &[f64],
    states: &[f64],
    n: usize,
    inputs: &[f64],
) -> Vec<f64> {
    let mut scratch = vec![0.0; expr.scratch_len()];
    ts.iter()
        .enumerate()
        .flat_map(|(j, &t)| {
            expr.eval(&mut scratch, t, &states[j * n..(j + 1) * n], &[], inputs)
                .to_vec()
        })
        .collect()
}

/// `inputs` moved by `step` along `vp`, each registration index moving its whole width.
fn shifted_inputs(inputs: &[f64], vp: &[f64], step: f64) -> Vec<f64> {
    let mut shifted = inputs.to_vec();
    for (index, offset, width) in INPUTS {
        for value in &mut shifted[offset..offset + width] {
            *value += step * vp[index];
        }
    }
    shifted
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn a_trajectory_matches_one_point_at_a_time((case, ts, states) in arb_trajectory(0)) {
        let expr = CompiledExpr::new(DagRef::new(&case.arena, case.root));
        let tape = TrajectoryTape::new(&expr).expect("a generated primal tape walks in lanes");
        let mut out = vec![f64::NAN; expr.output_len() * ts.len()];
        let points = Points::new(&ts, &states, case.n_states);
        tape.eval(&mut TrajectoryScratch::default(), points, &case.inputs, &mut out);
        assert_bitwise_eq(&out, &per_point(&expr, &ts, &states, case.n_states, &case.inputs));
    }

    #[test]
    fn independent_inputs_match_one_point_at_a_time(
        (case, ts, states, inputs) in arb_trajectory(1).prop_flat_map(|(case, ts, states)| {
            let inputs = prop::collection::vec(0.5_f64..2.0, case.inputs.len() * ts.len());
            (Just(case), Just(ts), Just(states), inputs)
        })
    ) {
        let expr = CompiledExpr::new(DagRef::new(&case.arena, case.root));
        let tape = TrajectoryTape::new(&expr).expect("a generated primal tape walks in lanes");
        let points = LanePoints::new(&ts, &states, case.n_states, &inputs, case.inputs.len());
        let mut out = vec![f64::NAN; expr.output_len() * ts.len()];
        tape.eval_lanes(&mut TrajectoryScratch::default(), points, &mut out);

        let mut scratch = vec![0.0; expr.scratch_len()];
        for (i, &t) in ts.iter().enumerate() {
            let lane = |values: &[f64]| {
                values.chunks_exact(ts.len()).map(|row| row[i]).collect::<Vec<_>>()
            };
            let expected = expr.eval(&mut scratch, t, &lane(&states), &[], &lane(&inputs));
            assert_bitwise_eq(&lane(&out), expected);
        }
    }

    #[test]
    fn a_jvp_along_a_trajectory_matches_finite_differences((case, ts, vp) in arb_jvp_case()) {
        // Every point at the case's state, each along its own seed, as the tapes a model derives.
        prop_assume!(case.inputs.len() == 6);
        let n = case.n_states;
        let roots = case.simplified_roots();
        let (along_y, along_p) = (
            roots.root(0).tangent_tape(Wrt::States),
            roots.root(0).tangent_tape(Wrt::Params),
        );
        let vy: Vec<f64> = (0..ts.len())
            .flat_map(|j| case.seeds[j % case.seeds.len()].iter().copied())
            .collect();
        let states: Vec<f64> = ts.iter().flat_map(|_| case.y.iter().copied()).collect();
        let points = Points::new(&ts, &states, n);
        let output_len = along_y.output_len();
        let mut out = vec![0.0; output_len * ts.len()];
        Jvp::new(&along_y, Some((&along_p, &vp)))
            .along(&mut TrajectoryScratch::default(), points, &vy, &case.inputs, &mut out);

        for (j, &t) in ts.iter().enumerate() {
            let probe = |sign: f64| {
                let step = sign * FD_STEP;
                let y: Vec<f64> = case.y.iter().zip(&vy[j * n..]).map(|(y, v)| y + step * v).collect();
                eval_dag(&case.arena, case.root, t, &y, &shifted_inputs(&case.inputs, &vp, step))
            };
            let (up, down) = (probe(1.0), probe(-1.0));
            prop_assume!(up.iter().chain(&down).all(|v| v.is_finite()));
            let fd: Vec<f64> = up.iter().zip(&down).map(|(u, d)| (u - d) / (2.0 * FD_STEP)).collect();
            assert_close(&out[j * output_len..(j + 1) * output_len], &fd, RTOL, ATOL);
        }
    }
}
