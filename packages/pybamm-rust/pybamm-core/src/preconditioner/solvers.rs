//! The built-in block solvers.

use std::collections::BTreeMap;
use std::ops::Range;

use faer::MatMut;
use faer::sparse::linalg::lu::{LuSymbolicParams, NumericLu, SymbolicLu, factorize_symbolic_lu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMat};

use super::{BlockSolver, BlockSolverFactory, PreconditionerError, SetupFailure};
use crate::lu::{factor_numeric, lu_solve_in_place};
use crate::sparsity::transpose;

/// The row, column and position of every entry of a CSC pattern.
pub fn entries<'a>(
    indptr: &'a [usize],
    indices: &'a [usize],
) -> impl Iterator<Item = (usize, usize, usize)> + 'a {
    let columns = indptr.windows(2).enumerate();
    columns.flat_map(move |(col, span)| (span[0]..span[1]).map(move |e| (indices[e], col, e)))
}

pub fn reciprocal(pivot: f64) -> Result<f64, SetupFailure> {
    if pivot != 0.0 && pivot.is_finite() {
        Ok(pivot.recip())
    } else {
        Err(SetupFailure)
    }
}

/// Incomplete LU of the block's entries near its diagonal.
#[derive(Debug, Clone, Copy)]
pub struct Ilu {
    /// The highest level of fill kept; zero keeps none.
    pub fill: usize,
    /// How far from the diagonal entries are kept: 0 for Jacobi, 1 for a tridiagonal solve.
    pub bandwidth: usize,
}

impl BlockSolverFactory for Ilu {
    fn create(
        &self,
        indptr: &[usize],
        indices: &[usize],
    ) -> Result<Box<dyn BlockSolver>, PreconditionerError> {
        let size = indptr.len() - 1;
        let (row_ptr, by_row) = transpose(size, indptr, indices);
        let mut lu = IncompleteLu {
            indptr: vec![0],
            position_of: vec![0; size],
            ..IncompleteLu::default()
        };
        // The (column, level of fill) of each row's entries right of its diagonal
        let mut upper: Vec<Vec<(usize, usize)>> = Vec::with_capacity(size);
        for i in 0..size {
            let own = by_row[row_ptr[i]..row_ptr[i + 1]].iter();
            let own = own.filter(|&&(col, _)| col.abs_diff(i) <= self.bandwidth);
            let mut levels: BTreeMap<_, _> = own.clone().map(|&(col, _)| (col, 0)).collect();
            if levels.is_empty() {
                return Err(PreconditionerError::NoPivot);
            }
            levels.entry(i).or_insert(0); // the pivot
            let mut start = 0;
            while let Some((&k, &level_ik)) = levels.range(start..i).next() {
                for &(j, level_kj) in &upper[k] {
                    let level = level_ik + level_kj + 1;
                    if level <= self.fill {
                        let kept = levels.entry(j).or_insert(level);
                        *kept = level.min(*kept);
                    }
                }
                start = k + 1;
            }
            let mut own = own.peekable();
            for &j in levels.keys() {
                if let Some(&(_, e)) = own.next_if(|&&(col, _)| col == j) {
                    lu.sources.push((lu.indices.len(), e));
                }
                if j == i {
                    lu.diagonal.push(lu.indices.len());
                }
                lu.indices.push(j);
            }
            lu.indptr.push(lu.indices.len());
            upper.push(levels.split_off(&(i + 1)).into_iter().collect());
        }
        lu.values = vec![0.0; lu.indices.len()];
        Ok(Box::new(lu))
    }

    fn is_exact(&self, indptr: &[usize], indices: &[usize]) -> bool {
        // Elimination in a band this narrow has no fill
        self.bandwidth <= 1
            && entries(indptr, indices).all(|(row, col, _)| row.abs_diff(col) <= self.bandwidth)
    }
}

/// An incomplete LU in CSR form, on a pattern that already holds its fill.
#[derive(Debug, Default)]
struct IncompleteLu {
    /// The position in `values` of each of the block's values that is kept.
    sources: Vec<(usize, usize)>,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    diagonal: Vec<usize>,
    /// The factors, with the inverse of each pivot on the diagonal.
    values: Vec<f64>,
    /// Scratch: the position of each column's last entry so far.
    position_of: Vec<usize>,
}

impl BlockSolver for IncompleteLu {
    fn setup(&mut self, values: &[f64]) -> Result<(), SetupFailure> {
        let (a, indptr, indices) = (&mut self.values, &self.indptr, &self.indices);
        a.fill(0.0);
        for &(position, e) in &self.sources {
            a[position] = values[e];
        }
        self.position_of.fill(0);
        for (i, &diagonal) in self.diagonal.iter().enumerate() {
            let start = indptr[i];
            for p in start..indptr[i + 1] {
                self.position_of[indices[p]] = p;
            }
            for p in start..diagonal {
                let k = indices[p];
                let factor = a[p] * a[self.diagonal[k]];
                a[p] = factor;
                for q in self.diagonal[k] + 1..indptr[k + 1] {
                    // A position before `start` is of an earlier row, so this one drops the entry
                    let position = self.position_of[indices[q]];
                    if position >= start {
                        a[position] -= factor * a[q];
                    }
                }
            }
            a[diagonal] = reciprocal(a[diagonal])?;
        }
        Ok(())
    }

    fn solve(&mut self, x: &mut [f64]) {
        let a = &self.values;
        let eliminate = |x: &[f64], i: usize, row: Range<usize>| {
            row.fold(x[i], |sum, p| sum - a[p] * x[self.indices[p]])
        };
        for (i, &diagonal) in self.diagonal.iter().enumerate() {
            x[i] = eliminate(x, i, self.indptr[i]..diagonal);
        }
        for (i, &diagonal) in self.diagonal.iter().enumerate().rev() {
            x[i] = eliminate(x, i, diagonal + 1..self.indptr[i + 1]) * a[diagonal];
        }
    }
}

/// Sparse LU, exact.
#[derive(Debug, Clone, Copy)]
pub struct Lu;

impl BlockSolverFactory for Lu {
    fn create(
        &self,
        indptr: &[usize],
        indices: &[usize],
    ) -> Result<Box<dyn BlockSolver>, PreconditionerError> {
        let size = indptr.len() - 1;
        let (col_ptr, row_idx) = (indptr.to_vec(), indices.to_vec());
        let pattern = SymbolicSparseColMat::new_checked(size, size, col_ptr, None, row_idx);
        let symbolic = factorize_symbolic_lu(pattern.as_ref(), LuSymbolicParams::default())
            .map_err(|_| PreconditionerError::Factorisation)?;
        Ok(Box::new(SparseLu {
            pattern,
            symbolic,
            numeric: None,
        }))
    }

    fn is_exact(&self, _indptr: &[usize], _indices: &[usize]) -> bool {
        true
    }
}

#[derive(Debug)]
struct SparseLu {
    pattern: SymbolicSparseColMat<usize>,
    symbolic: SymbolicLu<usize>,
    numeric: Option<NumericLu<usize, f64>>,
}

impl BlockSolver for SparseLu {
    fn setup(&mut self, values: &[f64]) -> Result<(), SetupFailure> {
        let matrix = SparseColMatRef::new(self.pattern.as_ref(), values);
        let numeric = self.numeric.take().unwrap_or_default();
        self.numeric = factor_numeric(&self.symbolic, numeric, matrix);
        if self.numeric.is_none() {
            return Err(SetupFailure);
        }
        // A zero pivot leaves non-finite factors rather than an error
        let mut probe = vec![1.0; self.pattern.ncols()];
        self.solve(&mut probe);
        let finite = probe.iter().all(|x| x.is_finite());
        finite.then_some(()).ok_or(SetupFailure)
    }

    fn solve(&mut self, x: &mut [f64]) {
        let numeric = self.numeric.as_ref().expect("a successful set-up");
        let size = x.len();
        let x = MatMut::from_column_major_slice_mut(x, size, 1);
        lu_solve_in_place(&self.symbolic, numeric, x);
    }
}
