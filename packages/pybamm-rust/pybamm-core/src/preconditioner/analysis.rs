//! Symbolic analysis of a preconditioner tree against the iteration matrix's CSC pattern.
//!
//! Analysis fixes, once per pattern, every block's own pattern, where each of its entries is
//! read from, the structure of each Schur complement and each incomplete factorisation's fill.
//! Set-up then only gathers values.

use std::collections::BTreeMap;

use super::PreconditionerError;
use super::spec::{ExternalBlockSolver, LeafSolver, SchurComplement, TreeSpec};

/// A position that reads nothing: an entry structurally zero in its source.
pub const NO_SLOT: usize = usize::MAX;

/// A block of a matrix pattern in CSC form; `slot[k]` is where entry `k` is read from.
#[derive(Debug, Clone, Default)]
struct Block {
    rows: usize,
    cols: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    slot: Vec<usize>,
}

impl Block {
    const fn nnz(&self) -> usize {
        self.indices.len()
    }

    fn for_each_entry(&self, mut f: impl FnMut(usize, usize, usize)) {
        for c in 0..self.cols {
            for e in self.indptr[c]..self.indptr[c + 1] {
                f(self.indices[e], c, self.slot[e]);
            }
        }
    }

    /// The `rows x cols` sub-block, for sorted local index lists.
    fn extract(&self, rows: &[usize], cols: &[usize]) -> Self {
        let mut row_map = vec![NO_SLOT; self.rows];
        for (k, &r) in rows.iter().enumerate() {
            row_map[r] = k;
        }
        let mut block = Self {
            rows: rows.len(),
            cols: cols.len(),
            indptr: Vec::with_capacity(cols.len() + 1),
            ..Self::default()
        };
        block.indptr.push(0);
        for &c in cols {
            for e in self.indptr[c]..self.indptr[c + 1] {
                let r = row_map[self.indices[e]];
                if r != NO_SLOT {
                    block.indices.push(r);
                    block.slot.push(self.slot[e]);
                }
            }
            block.indptr.push(block.nnz());
        }
        block
    }

    /// A square block from unique, sorted `(column, row)` pairs, each slot its own position.
    fn assemble(size: usize, col_row: &mut Vec<(usize, usize)>) -> Self {
        col_row.sort_unstable();
        col_row.dedup();
        let mut indptr = vec![0; size + 1];
        let mut indices = Vec::with_capacity(col_row.len());
        for &(c, r) in col_row.iter() {
            indptr[c + 1] += 1;
            indices.push(r);
        }
        for c in 0..size {
            indptr[c + 1] += indptr[c];
        }
        Self {
            rows: size,
            cols: size,
            slot: (0..indices.len()).collect(),
            indptr,
            indices,
        }
    }

    fn position(&self, r: usize, c: usize) -> usize {
        let column = &self.indices[self.indptr[c]..self.indptr[c + 1]];
        let offset = column
            .binary_search(&r)
            .expect("a Schur complement update lands on an assembled entry");
        self.indptr[c] + offset
    }

    /// Labels of the connected components of the symmetrised pattern of a square block.
    fn components(&self) -> Vec<usize> {
        const fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        let mut parent: Vec<usize> = (0..self.rows).collect();
        self.for_each_entry(|r, c, _| {
            let a = find(&mut parent, r);
            let d = find(&mut parent, c);
            if a != d {
                parent[a.max(d)] = a.min(d);
            }
        });
        let mut id = vec![NO_SLOT; self.rows];
        let mut next = 0;
        (0..self.rows)
            .map(|i| {
                let root = find(&mut parent, i);
                if id[root] == NO_SLOT {
                    id[root] = next;
                    next += 1;
                }
                id[root]
            })
            .collect()
    }
}

/// Group positions by `key[e]` in `0..number_of_keys`: returns the group pointers and the
/// positions in group order, stable within a group.
fn group(key: &[usize], number_of_keys: usize) -> (Vec<usize>, Vec<usize>) {
    let mut ptr = vec![0; number_of_keys + 1];
    for &k in key {
        ptr[k + 1] += 1;
    }
    for k in 0..number_of_keys {
        ptr[k + 1] += ptr[k];
    }
    let mut next = ptr[..number_of_keys].to_vec();
    let mut order = vec![0; key.len()];
    for (e, &k) in key.iter().enumerate() {
        order[next[k]] = e;
        next[k] += 1;
    }
    (ptr, order)
}

fn permuted(values: &[usize], order: &[usize]) -> Vec<usize> {
    order.iter().map(|&k| values[k]).collect()
}

/// An analysed leaf: its stored pattern and where each stored entry is read from.
#[derive(Debug, Clone)]
pub struct LeafData {
    pub size: usize,
    pub kind: LeafKind,
    /// The source position of every stored value, [`NO_SLOT`] for a structural zero.
    pub gather: Vec<usize>,
    pub exact: bool,
}

#[derive(Debug, Clone)]
pub enum LeafKind {
    /// CSC pattern.
    Lu {
        indptr: Vec<usize>,
        indices: Vec<usize>,
    },
    /// CSR pattern with fill, and the position of each row's diagonal.
    Ilu {
        indptr: Vec<usize>,
        indices: Vec<usize>,
        diagonal: Vec<usize>,
    },
    /// Values are the diagonal.
    Jacobi,
    /// Values are rows of (sub-diagonal, diagonal, super-diagonal).
    Tridiagonal,
    /// CSC pattern in the plugin's index type.
    External {
        indptr: Vec<i64>,
        indices: Vec<i64>,
        solver: ExternalBlockSolver,
    },
}

/// The entries of an off-diagonal block as parallel lists.
#[derive(Debug, Clone, Default)]
pub struct Coupling {
    pub row: Vec<usize>,
    pub col: Vec<usize>,
    pub slot: Vec<usize>,
}

impl Coupling {
    fn of(block: &Block) -> Self {
        let mut coupling = Self::default();
        block.for_each_entry(|r, c, slot| {
            coupling.row.push(r);
            coupling.col.push(c);
            coupling.slot.push(slot);
        });
        coupling
    }
}

#[derive(Debug, Clone)]
pub struct CompositeData {
    pub multiplicative: bool,
    pub children: Vec<NodeData>,
    pub positions: Vec<Vec<usize>>,
    /// Multiplicative: entries coupling each child to earlier ones, grouped by child.
    pub sweep_ptr: Vec<usize>,
    pub sweep: Coupling,
    pub exact: bool,
}

#[derive(Debug, Clone)]
pub struct SchurData {
    pub eliminated: Box<NodeData>,
    pub remaining: Box<NodeData>,
    pub eliminated_positions: Vec<usize>,
    pub remaining_positions: Vec<usize>,
    pub m01: Coupling,
    pub m10: Coupling,
    /// Source position of each stored entry of the complement, [`NO_SLOT`] for fill.
    pub s_gather: Vec<usize>,
    /// Exact: right-hand sides of `M01` columns, one per colour, grouped by colour.
    pub colour_ptr: Vec<usize>,
    pub colour_row: Vec<usize>,
    pub colour_slot: Vec<usize>,
    /// Exact: `S[update_s] -= M10[update_m10] * t[update_state]`, grouped by colour.
    pub update_ptr: Vec<usize>,
    pub update_s: Vec<usize>,
    pub update_m10: Vec<usize>,
    pub update_state: Vec<usize>,
    /// Diagonal: `S[s] -= M10[m10] M01[m01] / M00[m00]`, as source positions.
    pub diagonal_s: Vec<usize>,
    pub diagonal_m10: Vec<usize>,
    pub diagonal_m01: Vec<usize>,
    pub diagonal_m00: Vec<usize>,
    pub exact: bool,
}

/// One node of an analysed tree. A node reads its matrix from a source array: the iteration
/// matrix's CSC data at the root, or the complement of the nearest Schur ancestor.
#[derive(Debug, Clone)]
pub enum NodeData {
    Leaf(LeafData),
    Composite(CompositeData),
    Schur(Box<SchurData>),
}

impl NodeData {
    pub const fn exact(&self) -> bool {
        match self {
            Self::Leaf(leaf) => leaf.exact,
            Self::Composite(composite) => composite.exact,
            Self::Schur(schur) => schur.exact,
        }
    }
}

/// A preconditioner tree analysed against the pattern of the iteration matrix.
///
/// Shared read-only by every preconditioner built from it.
#[derive(Debug, Clone)]
pub struct BlockAnalysis {
    pub root: NodeData,
    pub size: usize,
    read_entries: Vec<usize>,
}

impl BlockAnalysis {
    /// Analyse `tree` against a CSC pattern of the iteration matrix.
    ///
    /// `indptr` and `indices` give the pattern in the order of the data the preconditioner is
    /// set up from; each column's rows must be sorted.
    ///
    /// # Errors
    ///
    /// If the pattern is malformed or unsorted, the tree does not cover every state exactly
    /// once, or a Schur node's complement cannot be formed.
    pub fn new(
        tree: &TreeSpec,
        indptr: &[usize],
        indices: &[usize],
    ) -> Result<Self, PreconditionerError> {
        let size = indptr
            .len()
            .checked_sub(1)
            .ok_or(PreconditionerError::Pattern(
                "the column pointers are empty",
            ))?;
        if indptr[0] != 0 || indptr[size] != indices.len() || indptr.windows(2).any(|w| w[0] > w[1])
        {
            return Err(PreconditionerError::Pattern(
                "the column pointers do not delimit the row indices",
            ));
        }
        for c in 0..size {
            let column = &indices[indptr[c]..indptr[c + 1]];
            if column.windows(2).any(|w| w[0] >= w[1]) {
                return Err(PreconditionerError::Pattern(
                    "each column's rows must be sorted and unique",
                ));
            }
            if column.last().is_some_and(|&r| r >= size) {
                return Err(PreconditionerError::Pattern("a row index is out of range"));
            }
        }
        let states = tree.sorted_indices()?;
        if states.len() != size || states.iter().enumerate().any(|(k, &s)| k != s) {
            return Err(PreconditionerError::Coverage { size });
        }
        let pattern = Block {
            rows: size,
            cols: size,
            indptr: indptr.to_vec(),
            indices: indices.to_vec(),
            slot: (0..indices.len()).collect(),
        };
        let mut local_of = vec![NO_SLOT; size];
        let root = lower(tree, &pattern, &states, &mut local_of)?;
        let mut read_entries = Vec::new();
        collect_reads(&root, &mut read_entries);
        read_entries.sort_unstable();
        read_entries.dedup();
        Ok(Self {
            root,
            size,
            read_entries,
        })
    }

    /// Whether applying the tree solves the linear system exactly.
    #[must_use]
    pub const fn exact(&self) -> bool {
        self.root.exact()
    }

    /// The number of states.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Sorted positions of the iteration matrix's CSC data that the tree reads.
    #[must_use]
    pub fn read_entries(&self) -> &[usize] {
        &self.read_entries
    }
}

fn lower(
    spec: &TreeSpec,
    pattern: &Block,
    node_indices: &[usize],
    local_of: &mut [usize],
) -> Result<NodeData, PreconditionerError> {
    let children: Vec<&TreeSpec> = match spec {
        TreeSpec::Leaf { solver, .. } => return Ok(NodeData::Leaf(lower_leaf(solver, pattern))),
        TreeSpec::Additive(children) | TreeSpec::Multiplicative(children) => {
            children.iter().collect()
        },
        TreeSpec::Schur {
            eliminated,
            remaining,
            ..
        } => vec![eliminated, remaining],
    };
    for (k, &state) in node_indices.iter().enumerate() {
        local_of[state] = k;
    }
    let mut child_indices = Vec::with_capacity(children.len());
    let mut positions = Vec::with_capacity(children.len());
    for child in &children {
        let indices = child.sorted_indices()?;
        positions.push(indices.iter().map(|&s| local_of[s]).collect::<Vec<_>>());
        child_indices.push(indices);
    }

    if let TreeSpec::Schur { complement, .. } = spec {
        return lower_schur(
            *complement,
            pattern,
            [children[0], children[1]],
            positions,
            child_indices,
            local_of,
        );
    }
    let multiplicative = matches!(spec, TreeSpec::Multiplicative(_));
    let mut label = vec![NO_SLOT; pattern.rows];
    for (k, position) in positions.iter().enumerate() {
        for &i in position {
            label[i] = k;
        }
    }
    let mut decoupled = true;
    let mut sweep_child = Vec::new();
    let mut sweep = Coupling::default();
    pattern.for_each_entry(|r, c, slot| {
        if label[r] == label[c] {
            return;
        }
        if multiplicative && label[r] > label[c] {
            // Entries from earlier children are applied before each child's solve
            sweep_child.push(label[r]);
            sweep.row.push(r);
            sweep.col.push(c);
            sweep.slot.push(slot);
        } else {
            decoupled = false;
        }
    });
    let mut sweep_ptr = Vec::new();
    if multiplicative {
        let (ptr, order) = group(&sweep_child, positions.len());
        sweep_ptr = ptr;
        sweep = Coupling {
            row: permuted(&sweep.row, &order),
            col: permuted(&sweep.col, &order),
            slot: permuted(&sweep.slot, &order),
        };
    }
    let mut exact = decoupled;
    let mut lowered = Vec::with_capacity(children.len());
    for (k, child) in children.iter().enumerate() {
        let block = pattern.extract(&positions[k], &positions[k]);
        let node = lower(child, &block, &child_indices[k], local_of)?;
        exact &= node.exact();
        lowered.push(node);
    }
    Ok(NodeData::Composite(CompositeData {
        multiplicative,
        children: lowered,
        positions,
        sweep_ptr,
        sweep,
        exact,
    }))
}

fn lower_leaf(solver: &LeafSolver, p: &Block) -> LeafData {
    let m = p.rows;
    match solver {
        LeafSolver::Lu => LeafData {
            size: m,
            kind: LeafKind::Lu {
                indptr: p.indptr.clone(),
                indices: p.indices.clone(),
            },
            gather: p.slot.clone(),
            exact: true,
        },
        LeafSolver::External(external) => LeafData {
            size: m,
            kind: LeafKind::External {
                indptr: p.indptr.iter().map(|&x| to_i64(x)).collect(),
                indices: p.indices.iter().map(|&x| to_i64(x)).collect(),
                solver: external.clone(),
            },
            gather: p.slot.clone(),
            exact: false,
        },
        LeafSolver::Jacobi => {
            let mut gather = vec![NO_SLOT; m];
            let mut diagonal_only = true;
            p.for_each_entry(|r, c, slot| {
                if r == c {
                    gather[r] = slot;
                } else {
                    diagonal_only = false;
                }
            });
            LeafData {
                size: m,
                kind: LeafKind::Jacobi,
                gather,
                exact: diagonal_only,
            }
        },
        LeafSolver::Tridiagonal => {
            let mut gather = vec![NO_SLOT; 3 * m];
            let mut retained = true;
            p.for_each_entry(|r, c, slot| {
                if r == c {
                    gather[3 * r + 1] = slot;
                } else if r == c + 1 {
                    gather[3 * r] = slot;
                } else if r + 1 == c {
                    gather[3 * r + 2] = slot;
                } else {
                    retained = false;
                }
            });
            LeafData {
                size: m,
                kind: LeafKind::Tridiagonal,
                gather,
                exact: retained,
            }
        },
        LeafSolver::Ilu { fill } => lower_ilu(p, *fill),
    }
}

fn to_i64(x: usize) -> i64 {
    i64::try_from(x).expect("a block index fits in i64")
}

/// ILU(k): the pattern with every fill entry of level at most `fill`, each row's diagonal
/// stored so it can pivot.
fn lower_ilu(p: &Block, fill: usize) -> LeafData {
    let m = p.rows;
    // Rows of (column, slot)
    let mut rows: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m];
    p.for_each_entry(|r, c, slot| rows[r].push((c, slot)));
    let mut upper: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m];
    let mut indptr = vec![0];
    let mut indices = Vec::new();
    let mut diagonal = Vec::with_capacity(m);
    let mut gather = Vec::new();
    for (i, entries) in rows.iter().enumerate() {
        // column -> (level, slot)
        let mut row: BTreeMap<usize, (usize, usize)> =
            entries.iter().map(|&(c, slot)| (c, (0, slot))).collect();
        row.entry(i).or_insert((0, NO_SLOT));
        if fill > 0 {
            let mut k_cursor = row.range(..i).next().map(|(&k, _)| k);
            while let Some(k) = k_cursor {
                let level_ik = row[&k].0;
                for &(j, level_kj) in &upper[k] {
                    let level = level_ik + level_kj + 1;
                    if level > fill {
                        continue;
                    }
                    row.entry(j)
                        .and_modify(|entry| entry.0 = entry.0.min(level))
                        .or_insert((level, NO_SLOT));
                }
                k_cursor = row.range(k + 1..i).next().map(|(&next, _)| next);
            }
        }
        for (&j, &(level, slot)) in &row {
            if j == i {
                diagonal.push(indices.len());
            }
            indices.push(j);
            gather.push(slot);
            if j > i {
                upper[i].push((j, level));
            }
        }
        indptr.push(indices.len());
    }
    LeafData {
        size: m,
        kind: LeafKind::Ilu {
            indptr,
            indices,
            diagonal,
        },
        gather,
        exact: false,
    }
}

#[allow(clippy::too_many_lines)]
fn lower_schur(
    complement: SchurComplement,
    p: &Block,
    children: [&TreeSpec; 2],
    mut positions: Vec<Vec<usize>>,
    mut child_indices: Vec<Vec<usize>>,
    local_of: &mut [usize],
) -> Result<NodeData, PreconditionerError> {
    let remaining_positions = positions.pop().expect("two children");
    let eliminated_positions = positions.pop().expect("two children");
    let (e, c) = (&eliminated_positions, &remaining_positions);
    let m00 = p.extract(e, e);
    let m01 = p.extract(e, c);
    let m10 = p.extract(c, e);
    let m11 = p.extract(c, c);
    let coupling01 = Coupling::of(&m01);
    let coupling10 = Coupling::of(&m10);

    let nc = m11.rows;
    // (column, row) of every entry of the complement
    let mut s_entries = Vec::new();
    m11.for_each_entry(|r, col, _| s_entries.push((col, r)));

    let mut update_row = Vec::new();
    let mut update_col = Vec::new();
    let mut data = SchurData {
        eliminated: Box::new(NodeData::Leaf(LeafData {
            size: 0,
            kind: LeafKind::Jacobi,
            gather: Vec::new(),
            exact: true,
        })),
        remaining: Box::new(NodeData::Leaf(LeafData {
            size: 0,
            kind: LeafKind::Jacobi,
            gather: Vec::new(),
            exact: true,
        })),
        eliminated_positions: Vec::new(),
        remaining_positions: Vec::new(),
        m01: Coupling::default(),
        m10: Coupling::default(),
        s_gather: Vec::new(),
        colour_ptr: Vec::new(),
        colour_row: Vec::new(),
        colour_slot: Vec::new(),
        update_ptr: Vec::new(),
        update_s: Vec::new(),
        update_m10: Vec::new(),
        update_state: Vec::new(),
        diagonal_s: Vec::new(),
        diagonal_m10: Vec::new(),
        diagonal_m01: Vec::new(),
        diagonal_m00: Vec::new(),
        exact: false,
    };
    match complement {
        SchurComplement::Exact => {
            // M00^-1 couples only states in one connected component of M00, so columns of
            // M01 touching disjoint components share a solve
            let component = m00.components();
            let number_of_components = component.iter().max().map_or(0, |&k| k + 1);
            let mut columns_of: Vec<Vec<usize>> = vec![Vec::new(); number_of_components];
            let mut colours_of: Vec<Vec<usize>> = vec![Vec::new(); number_of_components];
            let mut colour = vec![0; nc];
            let mut stamp = vec![NO_SLOT; number_of_components];
            let mut taken = Vec::new();
            for (j, colour_j) in colour.iter_mut().enumerate() {
                let mut touched = Vec::new();
                for q in m01.indptr[j]..m01.indptr[j + 1] {
                    let k = component[m01.indices[q]];
                    if stamp[k] != j {
                        stamp[k] = j;
                        touched.push(k);
                    }
                }
                taken.clear();
                for &k in &touched {
                    taken.extend_from_slice(&colours_of[k]);
                }
                taken.sort_unstable();
                let mut free = 0;
                for &t in &taken {
                    if t == free {
                        free += 1;
                    } else if t > free {
                        break;
                    }
                }
                *colour_j = free;
                for &k in &touched {
                    colours_of[k].push(free);
                    columns_of[k].push(j);
                }
            }
            let number_of_colours = colour.iter().max().map_or(0, |&k| k + 1);

            let entry_colour: Vec<usize> = coupling01.col.iter().map(|&j| colour[j]).collect();
            let (colour_ptr, order) = group(&entry_colour, number_of_colours);
            data.colour_ptr = colour_ptr;
            data.colour_row = permuted(&coupling01.row, &order);
            data.colour_slot = permuted(&coupling01.slot, &order);

            let mut update_m10 = Vec::new();
            let mut update_state = Vec::new();
            let mut update_colour = Vec::new();
            for q in 0..coupling10.row.len() {
                let i = coupling10.col[q];
                for &j in &columns_of[component[i]] {
                    update_row.push(coupling10.row[q]);
                    update_col.push(j);
                    update_m10.push(coupling10.slot[q]);
                    update_state.push(i);
                    update_colour.push(colour[j]);
                }
            }
            for (&col, &row) in update_col.iter().zip(&update_row) {
                s_entries.push((col, row));
            }
            let (update_ptr, order) = group(&update_colour, number_of_colours);
            data.update_ptr = update_ptr;
            update_row = permuted(&update_row, &order);
            update_col = permuted(&update_col, &order);
            data.update_m10 = permuted(&update_m10, &order);
            data.update_state = permuted(&update_state, &order);
        },
        SchurComplement::Diagonal => {
            let mut m00_diagonal = vec![NO_SLOT; m00.rows];
            m00.for_each_entry(|r, col, slot| {
                if r == col {
                    m00_diagonal[r] = slot;
                }
            });
            // M01 by row: (column, slot)
            let mut m01_rows: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m01.rows];
            m01.for_each_entry(|r, col, slot| m01_rows[r].push((col, slot)));
            for q in 0..coupling10.row.len() {
                let i = coupling10.col[q];
                if m00_diagonal[i] == NO_SLOT {
                    return Err(PreconditionerError::ZeroSchurDiagonal);
                }
                for &(j, slot01) in &m01_rows[i] {
                    update_row.push(coupling10.row[q]);
                    update_col.push(j);
                    data.diagonal_m10.push(coupling10.slot[q]);
                    data.diagonal_m01.push(slot01);
                    data.diagonal_m00.push(m00_diagonal[i]);
                    s_entries.push((j, coupling10.row[q]));
                }
            }
        },
        SchurComplement::None => {},
    }

    let s = Block::assemble(nc, &mut s_entries);
    data.s_gather = vec![NO_SLOT; s.nnz()];
    m11.for_each_entry(|r, col, slot| data.s_gather[s.position(r, col)] = slot);
    let targets: Vec<usize> = update_row
        .iter()
        .zip(&update_col)
        .map(|(&r, &col)| s.position(r, col))
        .collect();
    if complement == SchurComplement::Exact {
        data.update_s = targets;
    } else {
        data.diagonal_s = targets;
    }

    let remaining_indices = child_indices.pop().expect("two children");
    let eliminated_indices = child_indices.pop().expect("two children");
    let eliminated = lower(children[0], &m00, &eliminated_indices, local_of)?;
    let remaining = lower(children[1], &s, &remaining_indices, local_of)?;
    let mut exact = eliminated.exact() && remaining.exact();
    match complement {
        SchurComplement::Exact => {},
        SchurComplement::Diagonal => {
            let mut diagonal_only = true;
            m00.for_each_entry(|r, col, _| diagonal_only &= r == col);
            exact &= diagonal_only;
        },
        SchurComplement::None => exact &= m01.nnz() == 0 || m10.nnz() == 0,
    }
    data.exact = exact;
    data.eliminated = Box::new(eliminated);
    data.remaining = Box::new(remaining);
    data.eliminated_positions = eliminated_positions;
    data.remaining_positions = remaining_positions;
    data.m01 = coupling01;
    data.m10 = coupling10;
    Ok(NodeData::Schur(Box::new(data)))
}

/// Positions a node reads in its source array. A Schur complement's second child reads the
/// complement's own array, which the Schur node gathers from the source.
fn collect_reads(node: &NodeData, out: &mut Vec<usize>) {
    let mut append = |slots: &[usize]| out.extend(slots.iter().copied().filter(|&s| s != NO_SLOT));
    match node {
        NodeData::Leaf(leaf) => append(&leaf.gather),
        NodeData::Composite(composite) => {
            append(&composite.sweep.slot);
            for child in &composite.children {
                collect_reads(child, out);
            }
        },
        NodeData::Schur(schur) => {
            append(&schur.m01.slot);
            append(&schur.m10.slot);
            append(&schur.s_gather);
            append(&schur.diagonal_m00);
            collect_reads(&schur.eliminated, out);
        },
    }
}
