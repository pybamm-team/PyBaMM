//! When an evaluation releases the GIL: once its work repays detaching's fixed cost.
//!
//! A short call stays attached; a long one detaches so other Python threads, and on a
//! free-threaded build the garbage collector, are not held up behind it.

use pyo3::Python;
use pyo3::marker::Ungil;

/// Minimum estimated number of scalar elements a call processes to release the GIL.
pub const DETACH_MIN_ELEMENTS: usize = 4096;

/// Run `work`, detached from Python when its estimate reaches [`DETACH_MIN_ELEMENTS`].
pub fn detach_if_long<T: Ungil>(
    py: Python<'_>,
    estimated_element_count: usize,
    work: impl Ungil + FnOnce() -> T,
) -> T {
    if estimated_element_count >= DETACH_MIN_ELEMENTS {
        py.detach(work)
    } else {
        work()
    }
}
