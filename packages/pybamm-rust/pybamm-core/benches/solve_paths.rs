//! Benchmark: each path through `PreparedSolver::solve`, on solvable Chen2020 models.
//!
//! Prints diffsol's counters for every case first. They are deterministic, so a change that
//! moves one has changed the algorithm, whatever the timings say.

mod helpers;

use std::hint::black_box;
use std::time::Duration;

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, BenchmarkId, Criterion, criterion_group, criterion_main};
use helpers::{SolveFixture, solve_fixtures};
use pybamm_core::solver::solve::{
    InputSet, PreparedSolver, SolveOutcome, SolveRequest, Termination,
};
use pybamm_core::{CompiledModel, Node, NodeId, ObservableKind};

/// `DiffsolSolver`'s defaults.
const RTOL: f64 = 1e-4;
const ATOL: f64 = 1e-6;
/// 101 output columns over 2700 s, close to `DiffsolSolver`'s 100-point default grid.
const N_INTERVALS: u32 = 100;
const T_END: f64 = 2700.0;
/// Synthetic output variables and events, each one residual row.
const N_OBSERVABLES: usize = 10;
const LU_THREADS: [usize; 4] = [1, 2, 4, 8];
const BATCH_SETS: usize = 8;

fn output_grid() -> Vec<f64> {
    (0..=N_INTERVALS)
        .map(|i| T_END * f64::from(i) / f64::from(N_INTERVALS))
        .collect()
}

/// The grid with each jump bracketed as `t > t_k` is in Python: `t_k`, then the next float.
fn bracketed(grid: &[f64], jumps: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut times = grid.to_vec();
    let mut stops = vec![grid[0], T_END];
    for &jump in jumps {
        let after = f64::from_bits(jump.to_bits() + 1);
        times.extend([jump, after]);
        stops.extend([jump, after]);
    }
    for list in [&mut times, &mut stops] {
        list.sort_by(f64::total_cmp);
        list.dedup();
    }
    (times, stops)
}

/// The model with output variables and events that read residual rows, as `compile.rs` builds
/// them; each event stays far above zero, so none ends the solve.
fn with_observables(fixture: &SolveFixture, mut model: CompiledModel) -> CompiledModel {
    let mut arena = fixture.snap.dag().arena().clone();
    let root = fixture.snap.dag().root();
    let n = fixture.snap.n_states;
    let offset = arena.alloc(Node::Scalar(1e30));
    let rows: Vec<NodeId> = (0..N_OBSERVABLES)
        .map(|i| {
            let start = i * n / N_OBSERVABLES;
            arena.alloc(Node::Index {
                child: root,
                start,
                end: start + 1,
            })
        })
        .collect();
    let events: Vec<NodeId> = rows
        .iter()
        .map(|&row| arena.alloc(Node::Add(row, offset)))
        .collect();
    model
        .set_observables(ObservableKind::Outputs, &arena, &rows)
        .expect("valid outputs");
    model
        .set_observables(ObservableKind::Events, &arena, &events)
        .expect("valid events");
    model
}

fn prepare(fixture: &SolveFixture, model: CompiledModel) -> PreparedSolver {
    let atol = vec![ATOL; fixture.snap.n_states];
    PreparedSolver::new(model, RTOL, &atol).expect("valid tolerances")
}

/// Print diffsol's counters, summed over `outcomes`.
fn print_counters(case: &str, outcomes: &[SolveOutcome]) {
    let total = |count: fn(&SolveOutcome) -> usize| outcomes.iter().map(count).sum::<usize>();
    println!(
        "counters {case:<34} steps {:>5}  lu setups {:>4}  newton {:>5}  \
         error-test fails {:>3}  newton fails {:>3}",
        total(|o| o.statistics.solver.number_of_steps),
        total(|o| o.statistics.solver.number_of_linear_solver_setups),
        total(|o| o.statistics.solver.number_of_nonlinear_solver_iterations),
        total(|o| o.statistics.solver.number_of_error_test_failures),
        total(|o| o.statistics.solver.number_of_nonlinear_solver_fails),
    );
}

/// One solve to print the counters and check it runs to the end, then the timed loop.
fn bench_solve(
    group: &mut BenchmarkGroup<'_, WallTime>,
    case: &str,
    model: &str,
    prepared: &PreparedSolver,
    request: SolveRequest<'_>,
    set: InputSet<'_>,
) {
    let id = format!("{case}/{model}");
    let outcome = prepared.solve(request, set).expect("the fixture solves");
    assert_eq!(outcome.termination, Termination::Completed, "{id}");
    print_counters(&id, &[outcome]);
    group.bench_function(BenchmarkId::new(case, model), |b| {
        b.iter(|| black_box(prepared.solve(black_box(request), black_box(set))));
    });
}

fn bench_solve_paths(c: &mut Criterion) {
    let [spm, dfn, stepped] = solve_fixtures();
    let grid = output_grid();
    let ends = [grid[0], T_END];

    let mut group = c.benchmark_group("solve_paths");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(10));

    let states = prepare(&dfn, dfn.compile(false));
    let set = InputSet::new(&dfn.y0, &dfn.inputs);
    let request = SolveRequest::new(&grid).with_stop_times(&ends);
    bench_solve(&mut group, "states", dfn.name, &states, request, set);

    let observed = prepare(&dfn, with_observables(&dfn, dfn.compile(false)));
    bench_solve(
        &mut group,
        "outputs",
        dfn.name,
        &observed,
        request.with_outputs(),
        set,
    );

    let sens = prepare(&dfn, dfn.compile(true));
    bench_solve(
        &mut group,
        "sensitivities",
        dfn.name,
        &sens,
        request.with_sensitivities(),
        set,
    );

    let observed_sens = prepare(&dfn, with_observables(&dfn, dfn.compile(true)));
    bench_solve(
        &mut group,
        "outputs_sensitivities",
        dfn.name,
        &observed_sens,
        request.with_outputs().with_sensitivities(),
        set,
    );

    // Every tenth output time a stop, none of them a discontinuity.
    let stops: Vec<f64> = grid.iter().copied().step_by(10).collect();
    bench_solve(
        &mut group,
        "stops_no_corner",
        dfn.name,
        &states,
        SolveRequest::new(&grid).with_stop_times(&stops),
        set,
    );

    let yp = prepare(&dfn, dfn.compile(false)).with_store_yp(true);
    bench_solve(&mut group, "yp", dfn.name, &yp, request, set);

    let (times, corners) = bracketed(&grid, &stepped.discontinuities);
    let stepped_set = InputSet::new(&stepped.y0, &stepped.inputs);
    let stepped_request = SolveRequest::new(&times).with_stop_times(&corners);
    let stepped_states = prepare(&stepped, stepped.compile(false));
    bench_solve(
        &mut group,
        "corners",
        stepped.name,
        &stepped_states,
        stepped_request,
        stepped_set,
    );

    let stepped_sens = prepare(&stepped, stepped.compile(true));
    bench_solve(
        &mut group,
        "corners_sensitivities",
        stepped.name,
        &stepped_sens,
        stepped_request.with_sensitivities(),
        stepped_set,
    );

    // As `DiffsolSolver` prepares it: stored slopes also compile `dF/dt`.
    let stepped_yp = prepare(&stepped, stepped.compile(false))
        .with_store_yp(true)
        .with_time_derivative(stepped.snap.dag())
        .expect("dF/dt compiles");
    bench_solve(
        &mut group,
        "corners_yp",
        stepped.name,
        &stepped_yp,
        stepped_request,
        stepped_set,
    );

    for fixture in [&dfn, &spm] {
        let prepared = prepare(fixture, fixture.compile(false));
        let set = InputSet::new(&fixture.y0, &fixture.inputs);
        for threads in LU_THREADS {
            bench_solve(
                &mut group,
                &format!("lu_threads_{threads}"),
                fixture.name,
                &prepared,
                request.with_lu_threads(threads),
                set,
            );
        }
    }

    // Currents from 1.5 A to 5 A, so no set runs the cell flat inside the span.
    let currents: Vec<[f64; 1]> = (0..BATCH_SETS)
        .map(|i| [0.5f64.mul_add(i as f64, 1.5)])
        .collect();
    let sets: Vec<InputSet<'_>> = currents
        .iter()
        .map(|current| InputSet::new(&dfn.y0, current))
        .collect();
    let outcomes: Vec<SolveOutcome> = states
        .solve_batch(request, &sets)
        .into_iter()
        .map(|outcome| outcome.expect("every set solves"))
        .collect();
    assert!(
        outcomes
            .iter()
            .all(|outcome| outcome.termination == Termination::Completed)
    );
    print_counters(&format!("batch_{BATCH_SETS}/{} (sum)", dfn.name), &outcomes);
    group.bench_function(
        BenchmarkId::new(format!("batch_{BATCH_SETS}"), dfn.name),
        |b| {
            b.iter(|| black_box(states.solve_batch(black_box(request), black_box(&sets))));
        },
    );

    group.finish();
}

criterion_group!(benches, bench_solve_paths);
criterion_main!(benches);
