//! The analysis of a preconditioner's stages, and their set-up and solution.

use std::ops::Range;
use std::sync::Arc;

use super::solvers::{entries, reciprocal};
use super::{
    BlockSolver, BlockSolverFactory, BlockSpec, PreconditionerError, SchurComplement, SetupFailure,
    StageSpec,
};
use crate::coloring::color_columns;
use crate::sparsity::CsrPattern;

/// An entry's row, column and slot in its matrix's values.
type Entry = (usize, usize, usize);

/// Where a state is solved: its stage, its block in that stage and its index in that block.
type Place = (usize, usize, usize);

/// A block of a stage: its CSC pattern, and the slot of each entry in the stage's matrix.
#[derive(Debug)]
struct Block {
    states: Vec<Range<usize>>,
    solver: Arc<dyn BlockSolverFactory>,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    slots: Vec<usize>,
    /// The entries coupling it to earlier blocks of a multiplicative stage.
    couplings: Vec<Entry>,
}

impl Block {
    fn new(BlockSpec { states, solver }: BlockSpec) -> Self {
        Self {
            indptr: vec![0; states.iter().map(Range::len).sum::<usize>() + 1],
            indices: Vec::new(),
            slots: Vec::new(),
            couplings: Vec::new(),
            states,
            solver,
        }
    }
}

/// Columns of `M01` that share one solve, as no two reach the same component of `M00`.
#[derive(Debug, Clone, Default)]
struct Colour {
    /// The columns' `(row, slot)` pairs, summed into the right-hand side `t`.
    rhs: Vec<(usize, usize)>,
    /// `(position, slot, state)` of each update `S[position] -= M10[slot] t[state]`.
    updates: Vec<Entry>,
}

/// A stage of a preconditioner, on its matrix `M`: the iteration matrix, or the Schur complement
/// `S` of the stages before it.
///
/// `M` numbers states as the iteration matrix does. Its part `M00` couples the stage's own
/// states, `M01` and `M10` couple them to the later ones, and `M11` those to each other.
#[derive(Debug, Default)]
struct Stage {
    nnz: usize,
    blocks: Vec<Block>,
    m01: Vec<Entry>,
    m10: Vec<Entry>,
    /// The `(position in S, slot)` of each entry of `M11`.
    m11: Vec<(usize, usize)>,
    /// The `(state, slot)` of each diagonal entry of `M00`, if that stands in for `M00` in `S`.
    diagonal: Vec<(usize, usize)>,
    colours: Vec<Colour>,
}

/// The connected component of each state, named by one of its states.
fn components(size: usize, couplings: impl Iterator<Item = Entry>) -> Vec<usize> {
    const fn root(parent: &mut [usize], mut state: usize) -> usize {
        while parent[state] != state {
            parent[state] = parent[parent[state]];
            state = parent[state];
        }
        state
    }
    let mut parent: Vec<usize> = (0..size).collect();
    for (row, col, _) in couplings {
        let (a, b) = (root(&mut parent, row), root(&mut parent, col));
        parent[a.max(b)] = a.min(b);
    }
    (0..size).map(|state| root(&mut parent, state)).collect()
}

/// The square pattern of these `(major, minor)` pairs, which may repeat.
fn compress(size: usize, pairs: impl Iterator<Item = (usize, usize)>) -> CsrPattern {
    let mut pairs: Vec<_> = pairs.collect();
    pairs.sort_unstable();
    pairs.dedup();
    let mut ptr = vec![0; size + 1];
    for &(major, _) in &pairs {
        ptr[major + 1] += 1;
    }
    accumulate(&mut ptr);
    let minors = pairs.into_iter().map(|(_, minor)| minor).collect();
    CsrPattern::new_unchecked(size, size, ptr, minors)
}

/// Turn the count of each major's entries into where they start.
fn accumulate(ptr: &mut [usize]) {
    let mut total = 0;
    for count in ptr {
        total += *count;
        *count = total;
    }
}

/// `x -= A x`, for the matrix with these entries, one at a time.
fn subtract(couplings: &[Entry], values: &[f64], x: &mut [f64]) {
    for &(row, col, slot) in couplings {
        x[row] -= values[slot] * x[col];
    }
}

impl Stage {
    /// Stage `k` on the matrix with this CSC pattern, and whether solving its blocks is exact.
    fn new(k: usize, spec: StageSpec, matrix: &CsrPattern, places: &[Place]) -> (Self, bool) {
        let mut stage = Self {
            nnz: matrix.nnz(),
            blocks: spec.blocks.into_iter().map(Block::new).collect(),
            ..Self::default()
        };
        let mut exact = true;
        for entry @ (row, col, slot) in entries(matrix.indptr(), matrix.indices()) {
            let ((row_stage, i, row), (col_stage, j, col)) = (places[row], places[col]);
            match (row_stage == k, col_stage == k) {
                (true, true) if i == j => {
                    stage.blocks[i].indptr[col + 1] += 1;
                    stage.blocks[i].indices.push(row);
                    stage.blocks[i].slots.push(slot);
                },
                (true, true) if i > j && spec.multiplicative => {
                    stage.blocks[i].couplings.push(entry);
                },
                (true, true) => exact = false, // a dropped coupling
                (true, false) => stage.m01.push(entry),
                (false, true) => stage.m10.push(entry),
                (false, false) => {},
            }
        }
        for block in &mut stage.blocks {
            accumulate(&mut block.indptr);
            exact &= block.solver.is_exact(&block.indptr, &block.indices);
        }
        (stage, exact)
    }

    /// Work out how the Schur complement `S = M11 - M10 M00^-1 M01` is formed; returns its
    /// pattern.
    fn eliminate(
        &mut self,
        k: usize,
        complement: SchurComplement,
        matrix: &CsrPattern,
        places: &[Place],
    ) -> Result<CsrPattern, PreconditionerError> {
        let size = places.len();
        let part = |is_part: fn(usize, usize) -> bool| {
            let all = entries(matrix.indptr(), matrix.indices());
            all.filter(move |&(row, col, _)| is_part(places[row].0, k) && is_part(places[col].0, k))
        };
        let (m00, m11) = (
            || part(|stage, k| stage == k),
            || part(|stage, k| stage > k),
        );
        if complement == SchurComplement::Diagonal {
            let diagonal = m00().filter(|(row, col, _)| row == col);
            self.diagonal = diagonal.map(|(row, _, slot)| (row, slot)).collect();
            if self.diagonal.len() != places.iter().filter(|place| place.0 == k).count() {
                return Err(PreconditionerError::NoPivot);
            }
        }
        // The inverse of M00 couples only the states of one component
        let exact = complement == SchurComplement::Exact;
        let component = components(size, m00().filter(|_| exact));
        let m01 = if complement == SchurComplement::None {
            &[]
        } else {
            &self.m01[..]
        };
        let reach = compress(size, m01.iter().map(|&(row, col, _)| (component[row], col)));
        let colouring = color_columns(&reach);

        // Every `S[row, col] -= M10[slot] t[state]`, for `t` the solution for column `col` of M01
        let updates = || {
            self.m10.iter().flat_map(|&(row, state, slot)| {
                let cols = &reach.indices()[reach.row_span(component[state])];
                cols.iter().map(move |&col| (row, col, slot, state))
            })
        };
        let own = m11().map(|(row, col, _)| (col, row));
        let s = compress(size, own.chain(updates().map(|(row, col, ..)| (col, row))));
        let position = |row, col| {
            let column = s.row_span(col);
            let found = s.indices()[column.clone()].binary_search(&row);
            column.start + found.expect("an entry of S")
        };

        let mut colours = vec![Colour::default(); colouring.n_colors()];
        for &(row, col, slot) in m01 {
            colours[colouring.colors()[col]].rhs.push((row, slot));
        }
        for (row, col, slot, state) in updates() {
            let update = (position(row, col), slot, state);
            colours[colouring.colors()[col]].updates.push(update);
        }
        colours.retain(|colour| !colour.updates.is_empty());
        self.colours = colours;
        let own = m11().map(|(row, col, slot)| (position(row, col), slot));
        self.m11 = own.collect();
        Ok(s)
    }

    /// Replace the stage's states in `x` by the solutions of its blocks.
    fn solve(
        &self,
        values: &[f64],
        solvers: &mut [Box<dyn BlockSolver>],
        local: &mut Vec<f64>,
        x: &mut [f64],
    ) {
        for (block, solver) in self.blocks.iter().zip(solvers) {
            subtract(&block.couplings, values, x);
            local.clear();
            for run in &block.states {
                local.extend_from_slice(&x[run.clone()]);
            }
            solver.solve(local);
            let mut start = 0;
            for run in &block.states {
                x[run.clone()].copy_from_slice(&local[start..start + run.len()]);
                start += run.len();
            }
        }
    }

    fn copy_states(&self, from: &[f64], to: &mut [f64]) {
        for run in self.blocks.iter().flat_map(|block| &block.states) {
            to[run.clone()].copy_from_slice(&from[run.clone()]);
        }
    }
}

/// A preconditioner's stages analysed against the pattern of the iteration matrix.
#[derive(Debug)]
pub struct BlockAnalysis {
    stages: Arc<Vec<Stage>>,
    size: usize,
    /// Whether the preconditioner solves the linear system exactly.
    pub exact: bool,
}

impl BlockAnalysis {
    /// Analyse `stages`, in the order they are eliminated, against a CSC pattern of the
    /// iteration matrix, in the order of the data its preconditioners are set up from.
    ///
    /// # Errors
    ///
    /// If the pattern is malformed or unsorted, the blocks do not cover every state once, or a
    /// diagonal that stands in for a stage's block is incomplete.
    pub fn new(
        mut stages: Vec<StageSpec>,
        indptr: Vec<usize>,
        indices: Vec<usize>,
    ) -> Result<Self, PreconditionerError> {
        let size = indptr.len().saturating_sub(1);
        // A square matrix's CSC pattern is the CSR pattern of its transpose
        let mut matrix = CsrPattern::try_new(size, size, indptr, indices)
            .map_err(|_| PreconditionerError::Pattern)?;
        let mut places: Vec<Option<Place>> = vec![None; size];
        for (k, stage) in stages.iter_mut().enumerate() {
            for (i, block) in stage.blocks.iter_mut().enumerate() {
                block.states.sort_unstable_by_key(|run| run.start);
                for (index, state) in block.states.iter().cloned().flatten().enumerate() {
                    let place = places.get_mut(state).filter(|place| place.is_none());
                    *place.ok_or(PreconditionerError::Coverage { size })? = Some((k, i, index));
                }
            }
        }
        let places: Option<Vec<Place>> = places.into_iter().collect();
        let places = places.ok_or(PreconditionerError::Coverage { size })?;

        let (n_stages, mut exact) = (stages.len(), true);
        let mut analysed = Vec::with_capacity(n_stages);
        for (k, spec) in stages.into_iter().enumerate() {
            let complement = spec.schur_complement;
            let (mut stage, blocks_exact) = Stage::new(k, spec, &matrix, &places);
            exact &= blocks_exact;
            if k + 1 < n_stages {
                exact &= complement == SchurComplement::Exact
                    || stage.m01.is_empty()
                    || stage.m10.is_empty();
                matrix = stage.eliminate(k, complement, &matrix, &places)?;
            }
            analysed.push(stage);
        }
        Ok(Self {
            stages: Arc::new(analysed),
            size,
            exact,
        })
    }

    /// A new preconditioner, for one solver.
    ///
    /// # Errors
    ///
    /// If a block solver refuses its block.
    pub fn preconditioner(&self) -> Result<Preconditioner, PreconditionerError> {
        let create = |block: &Block| block.solver.create(&block.indptr, &block.indices);
        let solvers = |stage: &Stage| stage.blocks.iter().map(create).collect();
        Ok(Preconditioner {
            values: self.stages.iter().map(|s| vec![0.0; s.nnz]).collect(),
            solvers: self.stages.iter().map(solvers).collect::<Result<_, _>>()?,
            vector: vec![0.0; self.size],
            work: vec![0.0; self.size],
            local: Vec::new(),
            stages: Arc::clone(&self.stages),
        })
    }
}

/// One solver's preconditioner `P`, and the buffers its caller fills and reads.
#[derive(Debug)]
pub struct Preconditioner {
    stages: Arc<Vec<Stage>>,
    /// Each stage's matrix, the first of them the iteration matrix.
    values: Vec<Vec<f64>>,
    solvers: Vec<Vec<Box<dyn BlockSolver>>>,
    vector: Vec<f64>,
    work: Vec<f64>,
    local: Vec<f64>,
}

impl Preconditioner {
    /// The iteration matrix's CSC data, which [`setup`](Self::setup) reads.
    pub fn matrix(&mut self) -> &mut [f64] {
        self.values.first_mut().map_or(&mut [], Vec::as_mut_slice)
    }

    /// The vector `r`, which [`solve`](Self::solve) replaces by `P^-1 r`.
    pub fn vector(&mut self) -> &mut [f64] {
        &mut self.vector
    }

    /// Set up from the iteration matrix's data.
    ///
    /// # Errors
    ///
    /// If a block is singular or not finite.
    pub fn setup(&mut self) -> Result<(), SetupFailure> {
        for (k, stage) in self.stages.iter().enumerate() {
            let (done, later) = self.values.split_at_mut(k + 1);
            let (values, solvers) = (&done[k], &mut self.solvers[k]);
            for (block, solver) in stage.blocks.iter().zip(&mut *solvers) {
                self.local.clear();
                let own = block.slots.iter().map(|&slot| values[slot]);
                self.local.extend(own);
                solver.setup(&self.local)?;
            }
            let Some(s) = later.first_mut() else { break };
            s.fill(0.0);
            for &(position, slot) in &stage.m11 {
                s[position] = values[slot];
            }
            for colour in &stage.colours {
                let t = &mut self.work;
                t.fill(0.0);
                for &(row, slot) in &colour.rhs {
                    t[row] += values[slot];
                }
                if stage.diagonal.is_empty() {
                    stage.solve(values, solvers, &mut self.local, t);
                }
                for &(state, slot) in &stage.diagonal {
                    t[state] *= reciprocal(values[slot])?;
                }
                for &(position, slot, state) in &colour.updates {
                    s[position] -= values[slot] * t[state];
                }
            }
        }
        Ok(())
    }

    /// Replace the vector `r` by `P^-1 r`, after a successful set-up.
    pub fn solve(&mut self) {
        let x = &mut self.vector;
        let steps = self.stages.iter().zip(&self.values).zip(&mut self.solvers);
        // x0 = M00^-1 b0, then b1 -= M10 x0 for the later stages
        for ((stage, values), solvers) in steps {
            stage.copy_states(x, &mut self.work);
            stage.solve(values, solvers, &mut self.local, x);
            subtract(&stage.m10, values, x);
        }
        // x0 = M00^-1 (b0 - M01 x1), once those are solved
        let steps = self.stages.iter().zip(&self.values).zip(&mut self.solvers);
        for ((stage, values), solvers) in steps.rev().skip(1) {
            stage.copy_states(&self.work, x);
            subtract(&stage.m01, values, x);
            stage.solve(values, solvers, &mut self.local, x);
        }
    }
}
