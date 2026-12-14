use std::sync::Arc;

use super::*;

/// A dense test matrix stored as CSC with every entry kept: a strictly diagonally dominant
/// pattern with couplings between all states, so every tree here is well posed.
struct Dense {
    n: usize,
    values: Vec<f64>,
}

impl Dense {
    fn new(n: usize, keep: impl Fn(usize, usize) -> bool) -> (Self, Vec<usize>, Vec<usize>) {
        let mut indptr = vec![0];
        let mut indices = Vec::new();
        let mut values = Vec::new();
        for c in 0..n {
            for r in 0..n {
                if r == c || keep(r, c) {
                    indices.push(r);
                    #[allow(clippy::cast_precision_loss)]
                    let off = ((r * 7 + c * 3) % 5) as f64 * 0.1 - 0.2;
                    #[allow(clippy::cast_precision_loss)]
                    values.push(if r == c { 4.0 + r as f64 * 0.1 } else { off });
                }
            }
            indptr.push(indices.len());
        }
        (Self { n, values }, indptr, indices)
    }

    fn matvec(&self, indptr: &[usize], indices: &[usize], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        for c in 0..self.n {
            for e in indptr[c]..indptr[c + 1] {
                y[indices[e]] += self.values[e] * x[c];
            }
        }
        y
    }
}

fn leaf(indices: std::ops::Range<usize>, solver: LeafSolver) -> TreeSpec {
    TreeSpec::Leaf {
        indices: indices.collect(),
        solver,
    }
}

/// Apply `tree` to `A x` and return the result, which is `x` when the tree is exact.
fn round_trip(
    tree: &TreeSpec,
    n: usize,
    keep: impl Fn(usize, usize) -> bool,
) -> (bool, Vec<f64>, Vec<f64>) {
    let (matrix, indptr, indices) = Dense::new(n, keep);
    let analysis = Arc::new(BlockAnalysis::new(tree, &indptr, &indices).expect("analysis"));
    let mut preconditioner = BlockPreconditioner::new(Arc::clone(&analysis)).expect("create");
    preconditioner.setup(&matrix.values).expect("setup");
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.25).collect();
    let mut y = matrix.matvec(&indptr, &indices, &x);
    preconditioner.solve_in_place(&mut y);
    (analysis.exact(), x, y)
}

fn assert_close(a: &[f64], b: &[f64]) {
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-10, "{a:?} != {b:?}");
    }
}

#[test]
fn lu_leaf_is_exact() {
    let (exact, x, y) = round_trip(&leaf(0..6, LeafSolver::Lu), 6, |_, _| true);
    assert!(exact);
    assert_close(&x, &y);
}

#[test]
fn exact_schur_elimination_is_exact() {
    for complement_leaf in [LeafSolver::Lu, LeafSolver::Ilu { fill: 8 }] {
        let tree = TreeSpec::Schur {
            complement: SchurComplement::Exact,
            eliminated: Box::new(TreeSpec::Additive(vec![
                leaf(0..2, LeafSolver::Lu),
                leaf(2..4, LeafSolver::Lu),
            ])),
            remaining: Box::new(leaf(4..7, complement_leaf)),
        };
        // The eliminated blocks are decoupled from each other, so the additive node is exact
        let (_, x, y) = round_trip(&tree, 7, |r, c| !(r < 4 && c < 4 && (r < 2) != (c < 2)));
        assert_close(&x, &y);
    }
}

#[test]
fn multiplicative_with_lower_couplings_is_exact() {
    let tree =
        TreeSpec::Multiplicative(vec![leaf(0..3, LeafSolver::Lu), leaf(3..5, LeafSolver::Lu)]);
    let (exact, x, y) = round_trip(&tree, 5, |r, c| !(r < 3 && c >= 3));
    assert!(exact);
    assert_close(&x, &y);
    // An upper coupling makes block Gauss-Seidel approximate
    let (exact, ..) = round_trip(&tree, 5, |_, _| true);
    assert!(!exact);
}

#[test]
fn diagonal_schur_with_diagonal_eliminated_block_is_exact() {
    let tree = TreeSpec::Schur {
        complement: SchurComplement::Diagonal,
        eliminated: Box::new(leaf(0..3, LeafSolver::Jacobi)),
        remaining: Box::new(leaf(3..5, LeafSolver::Lu)),
    };
    let (exact, x, y) = round_trip(&tree, 5, |r, c| !(r < 3 && c < 3));
    assert!(exact);
    assert_close(&x, &y);
}

#[test]
fn tridiagonal_and_ilu_are_exact_on_a_tridiagonal_block() {
    let tridiagonal = |r: usize, c: usize| r.abs_diff(c) <= 1;
    let (exact, x, y) = round_trip(&leaf(0..8, LeafSolver::Tridiagonal), 8, tridiagonal);
    assert!(exact);
    assert_close(&x, &y);
    // ILU(0) has no fill on a tridiagonal pattern, so it is exact there though not flagged
    let (exact, x, y) = round_trip(&leaf(0..8, LeafSolver::Ilu { fill: 0 }), 8, tridiagonal);
    assert!(!exact);
    assert_close(&x, &y);
}

#[test]
fn full_fill_ilu_is_exact() {
    let (_, x, y) = round_trip(&leaf(0..6, LeafSolver::Ilu { fill: 6 }), 6, |_, _| true);
    assert_close(&x, &y);
}

#[test]
fn singular_block_fails_setup_recoverably() {
    let (matrix, indptr, indices) = Dense::new(3, |_, _| true);
    let analysis = Arc::new(
        BlockAnalysis::new(&leaf(0..3, LeafSolver::Jacobi), &indptr, &indices).expect("analysis"),
    );
    let mut preconditioner = BlockPreconditioner::new(analysis).expect("create");
    let mut values = matrix.values;
    values[0] = 0.0;
    assert_eq!(preconditioner.setup(&values), Err(SetupFailure));
}

#[test]
fn analysis_refuses_bad_trees() {
    let (_, indptr, indices) = Dense::new(3, |_, _| true);
    let overlap = TreeSpec::Additive(vec![leaf(0..2, LeafSolver::Lu), leaf(1..3, LeafSolver::Lu)]);
    assert_eq!(
        BlockAnalysis::new(&overlap, &indptr, &indices).unwrap_err(),
        PreconditionerError::RepeatedState { state: 1 }
    );
    assert_eq!(
        BlockAnalysis::new(&leaf(0..2, LeafSolver::Lu), &indptr, &indices).unwrap_err(),
        PreconditionerError::Coverage { size: 3 }
    );
}

#[test]
fn read_entries_skip_dropped_couplings() {
    let (_, indptr, indices) = Dense::new(4, |_, _| true);
    let tree = TreeSpec::Additive(vec![leaf(0..2, LeafSolver::Lu), leaf(2..4, LeafSolver::Lu)]);
    let analysis = BlockAnalysis::new(&tree, &indptr, &indices).expect("analysis");
    // Only the two diagonal 2x2 blocks are read
    assert_eq!(analysis.read_entries().len(), 8);
}
