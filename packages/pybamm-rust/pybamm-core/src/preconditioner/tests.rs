use std::iter::once;

use super::*;

/// A diagonally dominant CSC matrix with the entries `keep(row, col)` off its diagonal.
struct Matrix {
    indptr: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
}

impl Matrix {
    fn new(n: usize, keep: impl Fn(usize, usize) -> bool) -> Self {
        let (mut indptr, mut indices, mut values) = (vec![0], Vec::new(), Vec::new());
        for col in 0..n {
            for row in (0..n).filter(|&row| row == col || keep(row, col)) {
                indices.push(row);
                #[allow(clippy::cast_precision_loss)]
                let coupling = ((row * 7 + col * 3) % 5) as f64 * 0.1 - 0.2;
                values.push(if row == col { 4.0 + coupling } else { coupling });
            }
            indptr.push(indices.len());
        }
        Self {
            indptr,
            indices,
            values,
        }
    }

    fn analyse(&self, stages: Vec<StageSpec>) -> Result<BlockAnalysis, PreconditionerError> {
        BlockAnalysis::new(stages, self.indptr.clone(), self.indices.clone())
    }
}

const JACOBI: Ilu = ilu(0, 0);
const TRIDIAGONAL: Ilu = ilu(0, 1);
const EXACT: SchurComplement = SchurComplement::Exact;

const fn ilu(fill: usize, bandwidth: usize) -> Ilu {
    Ilu { fill, bandwidth }
}

fn block(states: Range<usize>, solver: impl BlockSolverFactory + 'static) -> BlockSpec {
    BlockSpec {
        states: once(states).collect(),
        solver: Arc::new(solver),
    }
}

fn stage(blocks: Vec<BlockSpec>, schur_complement: SchurComplement) -> StageSpec {
    StageSpec {
        blocks,
        multiplicative: false,
        schur_complement,
    }
}

/// Whether the stages claim to be exact, and the error in solving `A x = b` with them alone.
fn apply(n: usize, keep: impl Fn(usize, usize) -> bool, stages: Vec<StageSpec>) -> (bool, f64) {
    let matrix = Matrix::new(n, keep);
    let analysis = matrix.analyse(stages).unwrap();
    let mut preconditioner = analysis.preconditioner().unwrap();
    preconditioner.matrix().copy_from_slice(&matrix.values);
    preconditioner.setup().unwrap();
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.25).collect();
    for (row, col, e) in solvers::entries(&matrix.indptr, &matrix.indices) {
        preconditioner.vector()[row] += matrix.values[e] * x[col];
    }
    preconditioner.solve();
    let errors = x.iter().zip(preconditioner.vector());
    let error = errors.map(|(x, y)| (x - *y).abs()).fold(0.0, f64::max);
    (analysis.exact, error)
}

fn assert_exact((claimed, error): (bool, f64)) {
    assert!(claimed && error < 1e-12, "claimed: {claimed}, {error}");
}

fn assert_approximate((claimed, error): (bool, f64)) {
    assert!(!claimed && error > 1e-6, "claimed: {claimed}, {error}");
}

#[test]
fn block_solvers_are_exact_where_they_say_so() {
    let within = |bandwidth| move |row: usize, col: usize| row.abs_diff(col) <= bandwidth;
    let solve = |bandwidth, solver| apply(8, within(bandwidth), vec![stage(vec![solver], EXACT)]);
    assert_exact(solve(8, block(0..8, Lu)));
    assert_exact(solve(0, block(0..8, JACOBI)));
    assert_approximate(solve(1, block(0..8, JACOBI)));
    assert_exact(solve(1, block(0..8, TRIDIAGONAL)));
    assert_approximate(solve(2, block(0..8, TRIDIAGONAL)));
    // Full fill is exact, though not claimed to be
    let (claimed, error) = solve(8, block(0..8, ilu(8, usize::MAX)));
    assert!(!claimed && error < 1e-12);
}

#[test]
fn ilu_keeps_fill_up_to_its_level() {
    // A periodic tridiagonal matrix fills in along its last row and column
    let ring = |row: usize, col: usize| matches!(row.abs_diff(col), 1 | 7);
    let solve = |fill| apply(8, ring, vec![stage(vec![block(0..8, ilu(fill, 8))], EXACT)]).1;
    let errors: Vec<f64> = (0..8).map(solve).collect();
    assert!(errors.windows(2).all(|pair| pair[1] <= pair[0]));
    assert!(errors[0] > 1e-6 && errors[7] < 1e-12);
}

#[test]
fn a_multiplicative_stage_keeps_the_couplings_to_earlier_blocks() {
    let solve = |multiplicative, keep: fn(usize, usize) -> bool| {
        let blocks = vec![block(0..3, Lu), block(3..5, Lu)];
        let stages = vec![StageSpec {
            multiplicative,
            ..stage(blocks, EXACT)
        }];
        apply(5, keep, stages)
    };
    assert_exact(solve(true, |row, col| row >= 3 || col < 3));
    assert_approximate(solve(true, |_, _| true));
    assert_approximate(solve(false, |row, col| row >= 3 || col < 3));
}

#[test]
fn exact_stages_eliminate_exactly() {
    // The blocks of the first stage are not coupled to each other
    let keep = |row: usize, col: usize| row >= 4 || col >= 4 || (row < 2) == (col < 2);
    let split = BlockSpec {
        states: vec![6..7, 4..5],
        solver: Arc::new(Lu),
    };
    let stages = |last| {
        let first = vec![block(2..4, Lu), block(0..2, Lu)];
        vec![stage(first, EXACT), stage(vec![split.clone()], EXACT), last]
    };
    let last = BlockSpec {
        states: vec![7..8, 5..6],
        solver: Arc::new(Lu),
    };
    assert_exact(apply(8, keep, stages(stage(vec![last], EXACT))));
}

#[test]
fn approximate_complements_are_not_exact() {
    let solve = |complement, keep: fn(usize, usize) -> bool| {
        let first = stage(vec![block(0..3, Lu)], complement);
        apply(5, keep, vec![first, stage(vec![block(3..5, Lu)], EXACT)])
    };
    for complement in [SchurComplement::Diagonal, SchurComplement::None] {
        assert_approximate(solve(complement, |_, _| true));
        // With nothing to add to the later block, any complement is
        assert_exact(solve(complement, |row, col| row >= 3 || col < 3));
    }
    // The diagonal is the inverse of a diagonal block, though not claimed to be exact
    let diagonal = |row, col| row >= 3 || col >= 3;
    let (claimed, error) = solve(SchurComplement::Diagonal, diagonal);
    assert!(!claimed && error < 1e-12);
}

#[test]
fn a_singular_or_non_finite_block_fails_its_setup() {
    let matrix = Matrix::new(3, |_, _| true);
    for value in [0.0, f64::NAN, f64::INFINITY] {
        for solver in [block(0..3, JACOBI), block(0..3, Lu)] {
            let analysis = matrix.analyse(vec![stage(vec![solver], EXACT)]).unwrap();
            let mut preconditioner = analysis.preconditioner().unwrap();
            preconditioner.matrix().fill(value);
            assert_eq!(preconditioner.setup(), Err(SetupFailure));
            // The next set-up starts afresh
            preconditioner.matrix().copy_from_slice(&matrix.values);
            assert_eq!(preconditioner.setup(), Ok(()));
        }
    }
}

#[test]
fn the_analysis_refuses_bad_stages_and_patterns() {
    let matrix = Matrix::new(3, |_, _| true);
    let analyse = |blocks| matrix.analyse(vec![stage(blocks, EXACT)]).unwrap_err();
    let coverage = PreconditionerError::Coverage { size: 3 };
    let overlap = vec![block(0..2, Lu), block(1..3, Lu)];
    for blocks in [overlap, vec![block(0..2, Lu)], vec![block(0..4, Lu)]] {
        assert_eq!(analyse(blocks), coverage);
    }
    let one = |solver| vec![stage(vec![solver], EXACT)];
    assert_eq!(
        BlockAnalysis::new(one(block(0..1, Lu)), vec![0, 2], vec![0, 0]).unwrap_err(),
        PreconditionerError::Pattern
    );
    // Neither Jacobi nor a diagonal complement can invert a missing diagonal entry
    let (indptr, indices) = (vec![0, 1, 2], vec![1, 0]);
    let analysis = BlockAnalysis::new(one(block(0..2, JACOBI)), indptr.clone(), indices.clone());
    assert_eq!(
        analysis.unwrap().preconditioner().unwrap_err(),
        PreconditionerError::NoPivot
    );
    let first = stage(vec![block(0..1, Lu)], SchurComplement::Diagonal);
    let stages = vec![first, stage(vec![block(1..2, Lu)], EXACT)];
    assert_eq!(
        BlockAnalysis::new(stages, indptr, indices).unwrap_err(),
        PreconditionerError::NoPivot
    );
}
