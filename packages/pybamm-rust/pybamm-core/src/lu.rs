//! Serial sparse LU factorisation, through faer.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::SparseColMatRef;
use faer::sparse::linalg::lu::{LuRef, NumericLu, SymbolicLu};
use faer::{Conj, MatMut, Par, Spec};

/// The parallelism of every sparse LU, and through diffsol's context of its sparse and dense
/// products: serial, and explicit rather than faer's global setting, which a host may disable.
pub const LU_PAR: Par = Par::Seq;

/// Factor `matrix`, which has the pattern `symbolic` was built from, into the storage of
/// `numeric`, or return `None` if it is singular.
pub fn factor_numeric(
    symbolic: &SymbolicLu<usize>,
    mut numeric: NumericLu<usize, f64>,
    matrix: SparseColMatRef<'_, usize, f64>,
) -> Option<NumericLu<usize, f64>> {
    let scratch = symbolic.factorize_numeric_lu_scratch::<f64>(LU_PAR, Spec::default());
    let mut scratch = MemBuffer::try_new(scratch).ok()?;
    symbolic
        .factorize_numeric_lu(
            &mut numeric,
            matrix,
            LU_PAR,
            MemStack::new(&mut scratch),
            Spec::default(),
        )
        .ok()?;
    Some(numeric)
}

/// Overwrite `rhs` with `A⁻¹ rhs`, for `A` factored into `symbolic` and `numeric`.
pub fn lu_solve_in_place(
    symbolic: &SymbolicLu<usize>,
    numeric: &NumericLu<usize, f64>,
    rhs: MatMut<'_, f64>,
) {
    let mut scratch = MemBuffer::new(symbolic.solve_in_place_scratch::<f64>(rhs.ncols(), LU_PAR));
    LuRef::new_unchecked(symbolic, numeric).solve_in_place_with_conj(
        Conj::No,
        rhs,
        LU_PAR,
        MemStack::new(&mut scratch),
    );
}
