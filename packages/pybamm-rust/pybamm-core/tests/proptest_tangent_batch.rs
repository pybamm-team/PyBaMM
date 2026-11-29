//! Every walk of a tangent sweep, however the walks split, writes bitwise one scalar sweep per
//! direction.

mod common;

use std::sync::Arc;

use common::cases::{
    ALL_EXTRAS, TangentCase, arb_split_eval_case, arb_split_eval_case_with,
    targeted_split_eval_cases,
};
use common::numeric_eq::assert_bitwise_eq;
use proptest::prelude::*;
use pybamm_core::ir::Instruction;
use pybamm_core::tangent_sweep::{SweepLanes, TangentSweep};
use pybamm_core::{Arena, ArrayData, DiffTarget, Node, Shape, SplitCompiledExpr, TangentInputs};

/// Directions each plan walks, enough for every plan below to switch width.
const N_DIRECTIONS: usize = 15;

/// Walk plans as `(eight_from, four_from)`, each with the lanes of the walks that
/// [`N_DIRECTIONS`] directions take under it on a tape that batches.
const PLANS: [(Option<usize>, Option<usize>, &[usize]); 6] = [
    (None, None, &[1; N_DIRECTIONS]),
    (None, Some(1), &[4, 4, 4, 4]),
    (Some(1), None, &[8, 8]),
    // 8 lanes, then 4, the last of them part-empty.
    (Some(9), Some(1), &[8, 4, 4]),
    // Full walks only: 8 lanes, then 4, then one at a time.
    (Some(8), Some(4), &[8, 4, 1, 1, 1]),
    (Some(9), None, &[8, 1, 1, 1, 1, 1, 1, 1]),
];

/// Each walk of the case's state tangents, by dense directions and by unit seeds, matches its
/// scalar sweeps bit for bit under every plan in [`PLANS`], for the tangent a model compiles and
/// for the unsimplified one.
fn check_walks_match_scalar(case: &TangentCase) {
    let directions = dense_directions(case);
    let units = unit_states(case);
    let unit_seeds: Vec<Vec<f64>> = units
        .iter()
        .map(|states| {
            let mut seed = vec![0.0; case.y.len()];
            for &state in states {
                seed[state] = 1.0;
            }
            seed
        })
        .collect();
    for tangent in case.state_tangents() {
        let tape = Arc::new(SplitCompiledExpr::compile(tangent.as_ref()));
        let want_directions = scalar_sweeps(case, &tape, &directions);
        let want_units = scalar_sweeps(case, &tape, &unit_seeds);
        // One set of buffers throughout, so every walk starts on what others left in them.
        let mut lanes = SweepLanes::default();
        for (eight_from, four_from, walks) in PLANS {
            let sweep = TangentSweep::with_lanes(Arc::clone(&tape), eight_from, four_from);
            if tape.is_batchable() {
                assert_eq!(
                    walk_lanes(&sweep),
                    walks,
                    "plan ({eight_from:?}, {four_from:?})"
                );
            }
            let got = walk_directions(case, &sweep, &mut lanes, &directions);
            assert_all_bitwise_eq(&want_directions, &got);
            let got = walk_units(case, &sweep, &mut lanes, &units);
            assert_all_bitwise_eq(&want_units, &got);
        }
    }
}

fn tangent_section(compiled: &SplitCompiledExpr) -> &[Instruction] {
    &compiled.ir().instructions()[compiled.split_info().primal_end..]
}

/// The case's seeds, reused rescaled, so no lane rides along as zeros.
fn dense_directions(case: &TangentCase) -> Vec<Vec<f64>> {
    (0..N_DIRECTIONS)
        .map(|i| match case.seeds.len() {
            0 => vec![0.0; case.y.len()],
            len => {
                let scale = (i / len + 1) as f64;
                case.seeds[i % len].iter().map(|v| v * scale).collect()
            },
        })
        .collect()
}

/// Unit `i` seeds state `i`, and every odd unit one more, as a colour seeds its columns.
fn unit_states(case: &TangentCase) -> Vec<Vec<usize>> {
    let n_states = case.y.len();
    (0..N_DIRECTIONS)
        .map(|i| {
            let mut states = vec![i % n_states];
            if i % 2 == 1 {
                states.push((i + 2) % n_states);
            }
            states
        })
        .collect()
}

/// Each seed's scalar sweep at the case's point.
fn scalar_sweeps(
    case: &TangentCase,
    tape: &SplitCompiledExpr,
    seeds: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let mut scratch = vec![0.0; tape.scratch_len()];
    let mut primal = tape.eval_primal(&mut scratch, 0.0, &case.y, &[], &case.inputs);
    seeds
        .iter()
        .map(|seed| {
            let tangent = TangentInputs::along(DiffTarget::States, seed);
            primal.eval_tangent(&tangent).to_vec()
        })
        .collect()
}

/// The lanes of each walk [`N_DIRECTIONS`] directions take under `sweep`'s plan.
fn walk_lanes(sweep: &TangentSweep) -> Vec<usize> {
    let mut left = N_DIRECTIONS;
    std::iter::from_fn(|| {
        let lanes = (left > 0).then(|| sweep.lanes(left))?;
        left -= lanes.min(left);
        Some(lanes)
    })
    .collect()
}

fn walk_directions(
    case: &TangentCase,
    sweep: &TangentSweep,
    lanes: &mut SweepLanes,
    directions: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let mut scratch = vec![0.0; sweep.tape().scratch_len()];
    let mut got = vec![Vec::new(); directions.len()];
    let pairs = directions
        .iter()
        .map(Vec::as_slice)
        .zip(0..directions.len());
    sweep
        .at(&mut scratch, 0.0, &case.y, &[], &case.inputs)
        .walk_directions(lanes, pairs, |i, tangent| got[i] = tangent.iter().collect());
    got
}

fn walk_units(
    case: &TangentCase,
    sweep: &TangentSweep,
    lanes: &mut SweepLanes,
    units: &[Vec<usize>],
) -> Vec<Vec<f64>> {
    let mut scratch = vec![0.0; sweep.tape().scratch_len()];
    let mut seed = vec![f64::NAN; case.y.len()];
    let mut got = vec![Vec::new(); units.len()];
    sweep
        .at(&mut scratch, 0.0, &case.y, &[], &case.inputs)
        .walk_units(
            lanes,
            &mut seed,
            units.len(),
            |i| units[i].iter().copied(),
            |i, tangent| got[i] = tangent.iter().collect(),
        );
    // The walk leaves its seed zero.
    assert_bitwise_eq(&seed, &vec![0.0; case.y.len()]);
    got
}

fn assert_all_bitwise_eq(want: &[Vec<f64>], got: &[Vec<f64>]) {
    assert_eq!(want.len(), got.len());
    for (want, got) in want.iter().zip(got) {
        assert_bitwise_eq(want, got);
    }
}

#[test]
fn targeted_batched_tangent_matches_scalar() {
    for case in targeted_split_eval_cases() {
        check_walks_match_scalar(&case);
    }
}

/// Zero-width loads, slices and concatenations sit at offset 0, inside the primal region.
#[test]
fn zero_width_tangent_nodes_sweep_batched() {
    let mut arena = Arena::new();
    let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
    let sin = arena.alloc(Node::Sin(y));
    let empty_state = arena.alloc(Node::StateVector { start: 2, end: 2 });
    let empty_slice = arena.alloc(Node::Index {
        child: sin,
        start: 1,
        end: 1,
    });
    let empty_concat = arena.alloc(Node::Concat(vec![empty_state]));
    let root = arena.alloc(Node::Concat(vec![
        sin,
        empty_state,
        empty_slice,
        empty_concat,
    ]));
    let case = TangentCase {
        arena,
        root,
        y: vec![0.3, 0.7],
        seeds: vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.5, -2.0]],
        n_states: 2,
        inputs: Vec::new(),
    };

    for tangent in case.state_tangents() {
        let compiled = SplitCompiledExpr::compile(tangent.as_ref());
        assert!(
            compiled.is_batchable(),
            "the case must take the batched sweep"
        );
        assert!(
            tangent_section(&compiled).iter().any(|instr| matches!(
                instr,
                Instruction::LoadTangentState { width, .. } if width.index() == 0
            )),
            "a zero-width load must reach the tangent section"
        );
    }
    check_walks_match_scalar(&case);
}

/// Short-circuited branches sweep batched, each lane taking the branch the scalar sweep takes;
/// the literal branch's tangent is primal, and out-of-range selectors pick no branch.
#[test]
fn dispatched_conditional_tangents_sweep_batched() {
    let mut arena = Arena::new();
    let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
    let sel = arena.alloc(Node::InputParameter {
        name: "s".to_string(),
        index: 0,
        offset: 0,
        width: 1,
    });
    let mut sines = y;
    for _ in 0..3 {
        sines = arena.alloc(Node::Sin(sines));
    }
    let mut exps = y;
    for _ in 0..4 {
        exps = arena.alloc(Node::Exp(exps));
    }
    let literal = ArrayData::try_new(vec![2.0, -3.0], Shape::vector(2)).expect("valid array");
    let literal = arena.alloc(Node::Array(Box::new(literal)));
    let root = arena.alloc(Node::Conditional {
        selector: sel,
        branches: vec![sines, exps, literal],
    });

    let case_at = |selector: f64| TangentCase {
        arena: arena.clone(),
        root,
        y: vec![0.3, -0.2],
        seeds: vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.5, -2.0]],
        n_states: 2,
        inputs: vec![selector],
    };
    for tangent in case_at(1.0).state_tangents() {
        let compiled = SplitCompiledExpr::compile(tangent.as_ref());
        assert!(
            tangent_section(&compiled)
                .iter()
                .any(|instr| matches!(instr, Instruction::Dispatch { .. })),
            "the tangent section must short-circuit its branches"
        );
        assert!(
            compiled.is_batchable(),
            "the case must take the batched sweep"
        );
    }

    for selector in [1.0, 2.0, 3.0, 0.0, 4.0, f64::NAN] {
        check_walks_match_scalar(&case_at(selector));
    }
}

proptest! {
    #[test]
    fn batched_tangent_matches_scalar(case in arb_split_eval_case()) {
        check_walks_match_scalar(&case);
    }

    /// Steps, interpolants and reductions, whose tangents fold to primal roots and constants.
    #[test]
    fn batched_tangent_matches_scalar_with_every_extra(
        case in arb_split_eval_case_with(ALL_EXTRAS),
    ) {
        check_walks_match_scalar(&case);
    }
}
