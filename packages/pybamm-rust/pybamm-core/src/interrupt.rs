//! Cooperative cancellation for integrators.
use std::sync::atomic::{AtomicBool, Ordering};

/// Asks a running solve to stop; a solve polls it before every integration step.
///
/// A solve that sees it set returns [`crate::CoreError::Interrupted`], so in a batch every set
/// still running stops too.
pub trait Interrupt: Sync + std::fmt::Debug {
    fn interrupted(&self) -> bool;
}

impl Interrupt for AtomicBool {
    fn interrupted(&self) -> bool {
        self.load(Ordering::Relaxed)
    }
}
