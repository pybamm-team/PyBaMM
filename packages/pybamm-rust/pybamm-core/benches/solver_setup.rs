//! Benchmark: prepare-once cost, and that cost with one solve after it.
//! Per-solve diffsol setup runs inside `solve`; read it off `SolverStatistics`.
//! `solve_paths` times solves that reuse one handle.

mod helpers;

use std::hint::black_box;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use helpers::solve_fixtures;
use pybamm_core::CompiledModel;
use pybamm_core::solver::solve::{InputSet, PreparedSolver, SolveRequest, SolverConfig};

fn prepare(model: CompiledModel) -> PreparedSolver {
    let atol = vec![1e-6; model.n_states()];
    PreparedSolver::new(model, SolverConfig::new(1e-6, &atol)).expect("valid tolerances")
}

/// `PreparedSolver::new()` only, excluding model compilation.
fn bench_solver_setup(c: &mut Criterion) {
    let mut group = c.benchmark_group("solver_setup");
    group.sample_size(100);

    for fixture in solve_fixtures() {
        group.bench_function(BenchmarkId::from_parameter(fixture.name), |b| {
            b.iter_batched(
                || fixture.compile(false),
                |model| black_box(prepare(model)),
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

/// A fresh `PreparedSolver::new()` and one `solve()`, with no handle reused.
fn bench_fresh_setup_and_solve(c: &mut Criterion) {
    let mut group = c.benchmark_group("fresh_setup_and_solve");
    group.sample_size(50);
    let t_eval: Vec<f64> = (0..=100).map(|i| f64::from(i) * 27.0).collect();

    // A stepped current needs its jumps as stop times; `solve_paths` times that path.
    let fixtures = solve_fixtures().into_iter();
    for fixture in fixtures.filter(|fixture| fixture.discontinuities.is_empty()) {
        let set = InputSet::new(&fixture.y0, &fixture.inputs);
        group.bench_function(BenchmarkId::from_parameter(fixture.name), |b| {
            b.iter_batched(
                || fixture.compile(false),
                |model| {
                    let request = SolveRequest::new(black_box(&t_eval));
                    black_box(
                        prepare(model)
                            .solve(request, set)
                            .expect("the fixture solves"),
                    )
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

criterion_group!(benches, bench_solver_setup, bench_fresh_setup_and_solve);
criterion_main!(benches);
