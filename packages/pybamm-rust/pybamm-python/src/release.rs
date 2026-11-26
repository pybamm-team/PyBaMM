//! When an evaluation releases the GIL: once its work repays detaching's fixed cost.
//!
//! A short call stays attached; a long one detaches so other Python threads, and on a
//! free-threaded build the garbage collector, are not held up behind it.

use pyo3::Python;
use pyo3::marker::Ungil;

/// Tape slots a call writes before it releases the GIL, the work proxy that tracks run time.
pub const DETACH_MIN_SLOTS: usize = 4096;

/// Run `work`, detached from Python when its `slots` reach [`DETACH_MIN_SLOTS`].
pub fn detach_if_long<T: Ungil>(
    py: Python<'_>,
    slots: usize,
    work: impl Ungil + FnOnce() -> T,
) -> T {
    if slots >= DETACH_MIN_SLOTS {
        py.detach(work)
    } else {
        work()
    }
}
