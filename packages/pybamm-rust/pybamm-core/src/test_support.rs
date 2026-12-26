//! Assertion helpers shared by the crate's test modules.

use crate::arena::{Arena, NodeId};
use crate::derivation::{SimplifiedRoots, ValidatedRoots};

/// `roots` of `arena` validated and simplified together, as a model's are.
pub fn simplified(arena: &Arena, roots: &[NodeId]) -> SimplifiedRoots {
    ValidatedRoots::new(arena, roots)
        .expect("valid roots")
        .simplify()
}

/// The bit patterns of `values`, so `assert_eq!` on them asserts bit-identical results.
pub fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().copied().map(f64::to_bits).collect()
}

/// Fill a buffer grown on demand with `value`, first growing it past any test model's need so
/// that the next call finds it long enough and must not trust its contents.
pub fn poison_grown(buffer: &mut Vec<f64>, value: f64) {
    buffer.resize(buffer.len().max(1 << 16), value);
    buffer.fill(value);
}

#[cfg(feature = "diffsol")]
pub fn block_bits(blocks: &[Vec<f64>]) -> Vec<Vec<u64>> {
    blocks.iter().map(|block| bits(block)).collect()
}
