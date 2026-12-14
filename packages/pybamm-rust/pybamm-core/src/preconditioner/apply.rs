//! Applying an analysed tree: set-up reads each node's matrix from a source array and factors
//! it, and solve applies the tree's inverse in place.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::sync::Arc;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::lu::partial_pivoting::factor::PartialPivLuParams;
use faer::reborrow::Reborrow;
use faer::sparse::linalg::lu::{
    LuRef, LuSymbolicParams, NumericLu, SymbolicLu, factorize_symbolic_lu,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMat};
use faer::{Conj, MatMut, Par, Spec};

use super::PreconditionerError;
use super::analysis::{
    BlockAnalysis, CompositeData, LeafData, LeafKind, NO_SLOT, NodeData, SchurData,
};

/// A recoverable set-up failure: a singular or non-finite block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SetupFailure;

fn usable_pivot(value: f64) -> bool {
    value != 0.0 && value.is_finite()
}

fn gather(values: &mut [f64], slots: &[usize], source: &[f64]) {
    for (value, &slot) in values.iter_mut().zip(slots) {
        *value = if slot == NO_SLOT { 0.0 } else { source[slot] };
    }
}

/// A block preconditioner: one per solver, from an analysis they share.
#[derive(Debug)]
pub struct BlockPreconditioner {
    analysis: Arc<BlockAnalysis>,
    root: Node,
}

impl BlockPreconditioner {
    /// A preconditioner applying `analysis`, not yet set up.
    ///
    /// # Errors
    ///
    /// If an external block solver cannot create a context, or a sparse LU cannot be analysed.
    pub fn new(analysis: Arc<BlockAnalysis>) -> Result<Self, PreconditionerError> {
        let root = Node::new(&analysis.root)?;
        Ok(Self { analysis, root })
    }

    /// The analysis this preconditioner applies.
    #[must_use]
    pub const fn analysis(&self) -> &Arc<BlockAnalysis> {
        &self.analysis
    }

    /// The number of states.
    #[must_use]
    pub fn size(&self) -> usize {
        self.analysis.size
    }

    /// Set up from the iteration matrix's CSC data, in the order of the analysed pattern.
    ///
    /// # Errors
    ///
    /// [`SetupFailure`] if a block is singular or not finite; another call may succeed.
    ///
    /// # Panics
    ///
    /// If `matrix_data` is shorter than a position the analysis reads.
    pub fn setup(&mut self, matrix_data: &[f64]) -> Result<(), SetupFailure> {
        self.root.setup(&self.analysis.root, matrix_data)
    }

    /// Apply the preconditioner in place: `x <- P^-1 x`.
    ///
    /// # Panics
    ///
    /// If `x` does not have one value per state.
    pub fn solve_in_place(&mut self, x: &mut [f64]) {
        assert_eq!(x.len(), self.analysis.size, "one value per state");
        self.root.solve(&self.analysis.root, x);
    }
}

#[derive(Debug)]
enum Node {
    Leaf(Leaf),
    Composite(Composite),
    Schur(Box<Schur>),
}

impl Node {
    fn new(data: &NodeData) -> Result<Self, PreconditionerError> {
        Ok(match data {
            NodeData::Leaf(leaf) => Self::Leaf(Leaf::new(leaf)?),
            NodeData::Composite(composite) => Self::Composite(Composite::new(composite)?),
            NodeData::Schur(schur) => Self::Schur(Box::new(Schur::new(schur)?)),
        })
    }

    fn setup(&mut self, data: &NodeData, source: &[f64]) -> Result<(), SetupFailure> {
        match (self, data) {
            (Self::Leaf(node), NodeData::Leaf(data)) => node.setup(data, source),
            (Self::Composite(node), NodeData::Composite(data)) => node.setup(data, source),
            (Self::Schur(node), NodeData::Schur(data)) => node.setup(data, source),
            _ => unreachable!("a node is built from its own data"),
        }
    }

    fn solve(&mut self, data: &NodeData, x: &mut [f64]) {
        match (self, data) {
            (Self::Leaf(node), NodeData::Leaf(data)) => node.solve(data, x),
            (Self::Composite(node), NodeData::Composite(data)) => node.solve(data, x),
            (Self::Schur(node), NodeData::Schur(data)) => node.solve(data, x),
            _ => unreachable!("a node is built from its own data"),
        }
    }
}

#[derive(Debug)]
struct Leaf {
    values: Vec<f64>,
    state: LeafState,
}

#[derive(Debug)]
enum LeafState {
    Lu(Box<SparseLu>),
    Ilu { marker: Vec<usize> },
    Direct,
    External(ExternalContext),
}

impl Leaf {
    fn new(data: &LeafData) -> Result<Self, PreconditionerError> {
        let state = match &data.kind {
            LeafKind::Lu { indptr, indices } => {
                LeafState::Lu(Box::new(SparseLu::new(data.size, indptr, indices)?))
            },
            LeafKind::Ilu { .. } => LeafState::Ilu {
                marker: vec![NO_SLOT; data.size],
            },
            LeafKind::Jacobi | LeafKind::Tridiagonal => LeafState::Direct,
            LeafKind::External {
                indptr,
                indices,
                solver,
            } => LeafState::External(ExternalContext::new(data.size, indptr, indices, solver)?),
        };
        Ok(Self {
            values: vec![0.0; data.gather.len()],
            state,
        })
    }

    fn setup(&mut self, data: &LeafData, source: &[f64]) -> Result<(), SetupFailure> {
        gather(&mut self.values, &data.gather, source);
        let values = &mut self.values;
        match (&mut self.state, &data.kind) {
            (LeafState::Lu(lu), _) => lu.factor(values),
            (
                LeafState::Ilu { marker },
                LeafKind::Ilu {
                    indptr,
                    indices,
                    diagonal,
                },
            ) => factor_ilu(values, marker, indptr, indices, diagonal),
            (LeafState::Direct, LeafKind::Jacobi) => factor_jacobi(values),
            (LeafState::Direct, LeafKind::Tridiagonal) => factor_tridiagonal(values),
            (LeafState::External(context), _) => context.setup(values),
            _ => unreachable!("a leaf's state matches its kind"),
        }
    }

    fn solve(&mut self, data: &LeafData, x: &mut [f64]) {
        let a = &self.values;
        match (&mut self.state, &data.kind) {
            (LeafState::Lu(lu), _) => lu.solve_in_place(x),
            (LeafState::External(context), _) => context.solve(x),
            (LeafState::Direct, LeafKind::Jacobi) => {
                for (xi, inverse) in x.iter_mut().zip(a) {
                    *xi *= inverse;
                }
            },
            (LeafState::Direct, LeafKind::Tridiagonal) => {
                // Rows of (sub-diagonal, inverse pivot, scaled super-diagonal)
                let m = x.len();
                for i in 0..m {
                    let previous = if i > 0 { a[3 * i] * x[i - 1] } else { 0.0 };
                    x[i] = (x[i] - previous) * a[3 * i + 1];
                }
                for i in (0..m.saturating_sub(1)).rev() {
                    x[i] -= a[3 * i + 2] * x[i + 1];
                }
            },
            (
                LeafState::Ilu { .. },
                LeafKind::Ilu {
                    indptr,
                    indices,
                    diagonal,
                },
            ) => {
                for i in 0..x.len() {
                    let mut sum = x[i];
                    for p in indptr[i]..diagonal[i] {
                        sum -= a[p] * x[indices[p]];
                    }
                    x[i] = sum;
                }
                for i in (0..x.len()).rev() {
                    let mut sum = x[i];
                    for p in diagonal[i] + 1..indptr[i + 1] {
                        sum -= a[p] * x[indices[p]];
                    }
                    x[i] = sum / a[diagonal[i]];
                }
            },
            _ => unreachable!("a leaf's state matches its kind"),
        }
    }
}

/// ILU(0) on the stored pattern, which already holds any level-of-fill entries.
fn factor_ilu(
    a: &mut [f64],
    marker: &mut [usize],
    indptr: &[usize],
    indices: &[usize],
    diagonal: &[usize],
) -> Result<(), SetupFailure> {
    for i in 0..diagonal.len() {
        for p in indptr[i]..indptr[i + 1] {
            marker[indices[p]] = p;
        }
        for p in indptr[i]..diagonal[i] {
            let k = indices[p];
            let pivot = a[diagonal[k]];
            if !usable_pivot(pivot) {
                return Err(SetupFailure);
            }
            a[p] /= pivot;
            for q in diagonal[k] + 1..indptr[k + 1] {
                let position = marker[indices[q]];
                if position != NO_SLOT {
                    a[position] -= a[p] * a[q];
                }
            }
        }
        for p in indptr[i]..indptr[i + 1] {
            marker[indices[p]] = NO_SLOT;
        }
        if !usable_pivot(a[diagonal[i]]) {
            return Err(SetupFailure);
        }
    }
    Ok(())
}

fn factor_jacobi(values: &mut [f64]) -> Result<(), SetupFailure> {
    for value in values {
        if !usable_pivot(*value) {
            return Err(SetupFailure);
        }
        *value = value.recip();
    }
    Ok(())
}

/// The Thomas algorithm: rows of (sub, diagonal, super) become (sub, inverse pivot,
/// super / pivot).
fn factor_tridiagonal(values: &mut [f64]) -> Result<(), SetupFailure> {
    for i in 0..values.len() / 3 {
        let carried = if i > 0 {
            values[3 * i] * values[3 * i - 1]
        } else {
            0.0
        };
        let pivot = values[3 * i + 1] - carried;
        if !usable_pivot(pivot) {
            return Err(SetupFailure);
        }
        values[3 * i + 1] = pivot.recip();
        values[3 * i + 2] *= values[3 * i + 1];
    }
    Ok(())
}

/// A sparse LU of one block, its symbolic analysis and scratch kept across set-ups.
struct SparseLu {
    pattern: SymbolicSparseColMat<usize>,
    symbolic: SymbolicLu<usize>,
    numeric: NumericLu<usize, f64>,
    factor_scratch: MemBuffer,
    solve_scratch: MemBuffer,
    factored: bool,
}

impl std::fmt::Debug for SparseLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseLu")
            .field("size", &self.pattern.ncols())
            .field("factored", &self.factored)
            .finish_non_exhaustive()
    }
}

impl SparseLu {
    fn new(size: usize, indptr: &[usize], indices: &[usize]) -> Result<Self, PreconditionerError> {
        let pattern =
            SymbolicSparseColMat::new_checked(size, size, indptr.to_vec(), None, indices.to_vec());
        let symbolic = factorize_symbolic_lu(pattern.rb(), LuSymbolicParams::default())
            .map_err(|_| PreconditionerError::Factorisation)?;
        let factor_scratch =
            MemBuffer::new(symbolic.factorize_numeric_lu_scratch::<f64>(Par::Seq, Spec::default()));
        let solve_scratch = MemBuffer::new(symbolic.solve_in_place_scratch::<f64>(1, Par::Seq));
        Ok(Self {
            pattern,
            symbolic,
            numeric: NumericLu::new(),
            factor_scratch,
            solve_scratch,
            factored: false,
        })
    }

    fn factor(&mut self, values: &[f64]) -> Result<(), SetupFailure> {
        self.factored = false;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(SetupFailure);
        }
        let matrix = SparseColMatRef::new(self.pattern.rb(), values);
        self.symbolic
            .factorize_numeric_lu(
                &mut self.numeric,
                matrix,
                Par::Seq,
                MemStack::new(&mut self.factor_scratch),
                Spec::<PartialPivLuParams, f64>::default(),
            )
            .map_err(|_| SetupFailure)?;
        // A zero pivot leaves non-finite factors rather than an error
        let mut probe = vec![1.0; self.pattern.ncols()];
        self.factored = true;
        self.solve_in_place(&mut probe);
        if probe.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            self.factored = false;
            Err(SetupFailure)
        }
    }

    fn solve_in_place(&mut self, x: &mut [f64]) {
        assert!(
            self.factored,
            "a block is solved only after a successful set-up"
        );
        let n = x.len();
        let lu = LuRef::new_unchecked(&self.symbolic, &self.numeric);
        let rhs = MatMut::from_column_major_slice_mut(x, n, 1);
        lu.solve_in_place_with_conj(
            Conj::No,
            rhs,
            Par::Seq,
            MemStack::new(&mut self.solve_scratch),
        );
    }
}

/// A plugin's context for one block, destroyed with it.
#[derive(Debug)]
struct ExternalContext {
    context: *mut c_void,
    abi: super::spec::ExternalBlockSolverAbi,
}

// SAFETY: the plugin interface allows a context to be used from any one thread at a time, and
// `&mut self` on every call through it rules out concurrent use.
unsafe impl Send for ExternalContext {}

impl ExternalContext {
    fn new(
        size: usize,
        indptr: &[i64],
        indices: &[i64],
        solver: &super::spec::ExternalBlockSolver,
    ) -> Result<Self, PreconditionerError> {
        let create = solver
            .abi
            .create
            .ok_or(PreconditionerError::ExternalIncomplete)?;
        let size = i64::try_from(size).map_err(|_| PreconditionerError::ExternalCreate)?;
        // SAFETY: the pattern has `size + 1` column pointers and their rows, and the options
        // are a nul-terminated string; all outlive the call.
        let context = unsafe {
            create(
                size,
                indptr.as_ptr(),
                indices.as_ptr(),
                solver.options.as_ptr(),
            )
        };
        if context.is_null() {
            return Err(PreconditionerError::ExternalCreate);
        }
        Ok(Self {
            context,
            abi: solver.abi,
        })
    }

    fn setup(&mut self, values: &[f64]) -> Result<(), SetupFailure> {
        let setup = self
            .abi
            .setup
            .expect("checked when the solver was specified");
        // SAFETY: `context` is live, and `values` holds one value per entry of its pattern.
        let flag = unsafe { setup(self.context, values.as_ptr()) };
        if flag == 0 { Ok(()) } else { Err(SetupFailure) }
    }

    fn solve(&mut self, x: &mut [f64]) {
        let solve = self
            .abi
            .solve
            .expect("checked when the solver was specified");
        // SAFETY: `context` is live, and `x` holds one value per state of its block.
        unsafe { solve(self.context, x.as_mut_ptr()) };
    }
}

impl Drop for ExternalContext {
    fn drop(&mut self) {
        if let Some(destroy) = self.abi.destroy {
            // SAFETY: `context` came from this plugin's `create` and is destroyed once.
            unsafe { destroy(self.context) };
        }
    }
}

/// Additive (block Jacobi) or multiplicative (block Gauss-Seidel) children.
#[derive(Debug)]
struct Composite {
    children: Vec<Node>,
    local: Vec<f64>,
    sweep: Vec<f64>,
}

impl Composite {
    fn new(data: &CompositeData) -> Result<Self, PreconditionerError> {
        let largest = data.positions.iter().map(Vec::len).max().unwrap_or(0);
        Ok(Self {
            children: data
                .children
                .iter()
                .map(Node::new)
                .collect::<Result<_, _>>()?,
            local: vec![0.0; largest],
            sweep: vec![0.0; data.sweep.slot.len()],
        })
    }

    fn setup(&mut self, data: &CompositeData, source: &[f64]) -> Result<(), SetupFailure> {
        gather(&mut self.sweep, &data.sweep.slot, source);
        for (child, child_data) in self.children.iter_mut().zip(&data.children) {
            child.setup(child_data, source)?;
        }
        Ok(())
    }

    fn solve(&mut self, data: &CompositeData, x: &mut [f64]) {
        for (c, (child, child_data)) in self.children.iter_mut().zip(&data.children).enumerate() {
            if data.multiplicative {
                // `x` holds the solutions of the earlier children
                for e in data.sweep_ptr[c]..data.sweep_ptr[c + 1] {
                    x[data.sweep.row[e]] -= self.sweep[e] * x[data.sweep.col[e]];
                }
            }
            let position = &data.positions[c];
            let local = &mut self.local[..position.len()];
            for (value, &i) in local.iter_mut().zip(position) {
                *value = x[i];
            }
            child.solve(child_data, local);
            for (&value, &i) in local.iter().zip(position) {
                x[i] = value;
            }
        }
    }
}

#[derive(Debug)]
struct Schur {
    eliminated: Node,
    remaining: Node,
    x0: Vec<f64>,
    x1: Vec<f64>,
    t: Vec<f64>,
    s: Vec<f64>,
    m01: Vec<f64>,
    m10: Vec<f64>,
}

impl Schur {
    fn new(data: &SchurData) -> Result<Self, PreconditionerError> {
        let n0 = data.eliminated_positions.len();
        Ok(Self {
            eliminated: Node::new(&data.eliminated)?,
            remaining: Node::new(&data.remaining)?,
            x0: vec![0.0; n0],
            x1: vec![0.0; data.remaining_positions.len()],
            t: vec![0.0; n0],
            s: vec![0.0; data.s_gather.len()],
            m01: vec![0.0; data.m01.slot.len()],
            m10: vec![0.0; data.m10.slot.len()],
        })
    }

    fn setup(&mut self, data: &SchurData, source: &[f64]) -> Result<(), SetupFailure> {
        self.eliminated.setup(&data.eliminated, source)?;
        gather(&mut self.m01, &data.m01.slot, source);
        gather(&mut self.m10, &data.m10.slot, source);
        gather(&mut self.s, &data.s_gather, source);
        // S = M11 - M10 M00^-1 M01, exactly or with M00 replaced by its diagonal
        for u in 0..data.diagonal_s.len() {
            let pivot = source[data.diagonal_m00[u]];
            if !usable_pivot(pivot) {
                return Err(SetupFailure);
            }
            self.s[data.diagonal_s[u]] -=
                source[data.diagonal_m10[u]] * source[data.diagonal_m01[u]] / pivot;
        }
        // No two columns of a colour reach the same independent block of M00, so one solve
        // per colour separates them
        let colours = data.colour_ptr.len().saturating_sub(1);
        for c in 0..colours {
            self.t.fill(0.0);
            for e in data.colour_ptr[c]..data.colour_ptr[c + 1] {
                self.t[data.colour_row[e]] += source[data.colour_slot[e]];
            }
            self.eliminated.solve(&data.eliminated, &mut self.t);
            for u in data.update_ptr[c]..data.update_ptr[c + 1] {
                self.s[data.update_s[u]] -=
                    source[data.update_m10[u]] * self.t[data.update_state[u]];
            }
        }
        self.remaining.setup(&data.remaining, &self.s)
    }

    fn solve(&mut self, data: &SchurData, x: &mut [f64]) {
        let (e, c) = (&data.eliminated_positions, &data.remaining_positions);
        for (value, &i) in self.x0.iter_mut().zip(e) {
            *value = x[i];
        }
        for (value, &i) in self.x1.iter_mut().zip(c) {
            *value = x[i];
        }
        self.eliminated.solve(&data.eliminated, &mut self.x0);
        for k in 0..self.m10.len() {
            self.x1[data.m10.row[k]] -= self.m10[k] * self.x0[data.m10.col[k]];
        }
        self.remaining.solve(&data.remaining, &mut self.x1);
        self.t.fill(0.0);
        for k in 0..self.m01.len() {
            self.t[data.m01.row[k]] += self.m01[k] * self.x1[data.m01.col[k]];
        }
        self.eliminated.solve(&data.eliminated, &mut self.t);
        for ((&i, &x0), &t) in e.iter().zip(&self.x0).zip(&self.t) {
            x[i] = x0 - t;
        }
        for (&i, &x1) in c.iter().zip(&self.x1) {
            x[i] = x1;
        }
    }
}
