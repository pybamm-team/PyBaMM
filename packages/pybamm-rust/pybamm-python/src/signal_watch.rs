//! Ctrl-C during a solve that runs detached from Python.
//!
//! Python runs signal handlers on its main thread only, so a solve called from any other
//! is never polled. On the main thread the caller runs them while the solve is in flight,
//! and workers read the stop flag it sets once one raises.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use pybamm_core::solver::solve::Interrupt;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use rayon::ThreadPool;

/// How often the main thread runs Python's signal handlers during a solve.
///
/// Each run takes the GIL, so a shorter interval stalls the solve behind busy threads more.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

/// A poll that waits for the GIL defers the next by this many times its wait, up to
/// [`MAX_POLL_DEFERRAL`], so a solve beside a busy thread spends about 1% of its time polling.
const POLL_WAIT_FACTOR: u32 = 100;

/// The longest a slow poll defers the next, which bounds how late Ctrl-C is noticed.
const MAX_POLL_DEFERRAL: Duration = Duration::from_secs(1);

/// The most steps between clock reads when the solve itself polls, however cheap a step.
const MAX_STEPS_PER_CLOCK_READ: u32 = 1024;

/// Where the signal handlers run while a solve is in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polling {
    /// Between steps, by a solve running on the calling thread.
    BetweenSteps,
    /// Between waits, by the calling thread in [`SignalWatch::run_on`], while a pool solves.
    BetweenWaits,
}

/// Runs Python's signal handlers from the calling thread while a solve runs, and stops the
/// solve once one raises.
pub struct SignalWatch {
    /// Where the handlers run, or `None` off the main thread, where they cannot.
    polling: Option<Polling>,
    stop: AtomicBool,
    /// Steps left before the clock is next read; only the calling thread touches it.
    steps_left: AtomicU32,
    clock: Mutex<Clock>,
    raised: Mutex<Option<PyErr>>,
}

/// How a solve that polls for itself paces its clock reads and its polls.
#[derive(Debug)]
struct Clock {
    read_at: Instant,
    /// Steps between reads: more while steps outpace the clock, one once a step is slow.
    stride: u32,
    next_poll: Instant,
}

impl std::fmt::Debug for SignalWatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SignalWatch")
            .field("polling", &self.polling)
            .field("stop", &self.stop)
            .finish_non_exhaustive()
    }
}

impl SignalWatch {
    /// A watch for a solve the calling thread is about to start, polled as `polling` says.
    pub fn new(py: Python<'_>, polling: Polling) -> PyResult<Self> {
        Ok(Self::polled(on_main_thread(py)?.then_some(polling)))
    }

    fn polled(polling: Option<Polling>) -> Self {
        let now = Instant::now();
        Self {
            polling,
            stop: AtomicBool::new(false),
            steps_left: AtomicU32::new(0),
            clock: Mutex::new(Clock {
                read_at: now,
                stride: 1,
                next_poll: now + POLL_INTERVAL,
            }),
            raised: Mutex::new(None),
        }
    }

    /// Run the signal handlers now, stopping the solve if one raised.
    // The suggested `Python::check_signals` path is not general over `Python`'s lifetime.
    #[allow(clippy::redundant_closure_for_method_calls)]
    fn poll(&self) {
        if let Err(err) = Python::attach(|py| py.check_signals()) {
            *self.raised.lock().unwrap_or_else(PoisonError::into_inner) = Some(err);
            self.stop.store(true, Ordering::Relaxed);
        }
    }

    /// Raise the exception a signal handler raised during the solve, if one did.
    pub fn finish(self) -> PyResult<()> {
        self.raised
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
            .map_or(Ok(()), Err)
    }

    /// Run `work` on `pool` while this thread runs the signal handlers between waits.
    ///
    /// `None` only if `work` panicked, which the pool raises again as this returns.
    pub fn run_on<T: Send>(&self, pool: &ThreadPool, work: impl FnOnce() -> T + Send) -> Option<T> {
        if self.polling.is_none() {
            return Some(pool.install(work));
        }
        let handoff = Handoff {
            state: Mutex::new((false, None)),
            ready: Condvar::new(),
        };
        pool.in_place_scope(|scope| {
            scope.spawn(|_| {
                let done = Done(&handoff);
                let value = work();
                done.0.lock().1 = Some(value);
            });
            let mut state = handoff.lock();
            while !state.0 {
                let (next, wait) = handoff
                    .ready
                    .wait_timeout(state, POLL_INTERVAL)
                    .unwrap_or_else(PoisonError::into_inner);
                state = next;
                if wait.timed_out() && !state.0 {
                    drop(state);
                    self.poll();
                    state = handoff.lock();
                }
            }
            state.1.take()
        })
    }

    /// Whether the signal handlers are due, by a clock read once per stride of steps.
    fn poll_due(&self) -> bool {
        let left = self.steps_left.load(Ordering::Relaxed);
        if left > 0 {
            self.steps_left.store(left - 1, Ordering::Relaxed);
            return false;
        }
        let now = Instant::now();
        let mut clock = self.clock.lock().unwrap_or_else(PoisonError::into_inner);
        // A stride spans a small part of the poll interval, so a slow step delays no poll
        // and a cheap one seldom pays for the clock.
        let spanned = now.duration_since(clock.read_at);
        if spanned > POLL_INTERVAL {
            clock.stride = 1;
        } else if spanned > POLL_INTERVAL / 4 {
            clock.stride = (clock.stride / 2).max(1);
        } else if spanned < POLL_INTERVAL / 16 {
            clock.stride = (clock.stride * 2).min(MAX_STEPS_PER_CLOCK_READ);
        }
        clock.read_at = now;
        self.steps_left.store(clock.stride - 1, Ordering::Relaxed);
        if now < clock.next_poll {
            return false;
        }
        clock.next_poll = now + POLL_INTERVAL;
        true
    }
}

/// Whether the calling thread is Python's main thread, the only one that runs signal handlers.
fn on_main_thread(py: Python<'_>) -> PyResult<bool> {
    static GET_IDENT: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    static MAIN_THREAD: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let ident = GET_IDENT.import(py, "threading", "get_ident")?.call0()?;
    let main = MAIN_THREAD
        .import(py, "threading", "main_thread")?
        .call0()?;
    ident.eq(main.getattr(intern!(py, "ident"))?)
}

/// A pool job's result, handed to the waiting thread: whether the job ended, and its value.
///
/// A condition variable, not a channel: std parks threads through libdispatch on macOS,
/// which traps in a process forked from a threaded parent.
struct Handoff<T> {
    state: Mutex<(bool, Option<T>)>,
    ready: Condvar,
}

impl<T> Handoff<T> {
    fn lock(&self) -> MutexGuard<'_, (bool, Option<T>)> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Marks a [`Handoff`] ended when dropped, so a waiter wakes even if the job panics.
struct Done<'a, T>(&'a Handoff<T>);

impl<T> Drop for Done<'_, T> {
    fn drop(&mut self) {
        self.0.lock().0 = true;
        self.0.ready.notify_all();
    }
}

impl Interrupt for SignalWatch {
    fn interrupted(&self) -> bool {
        if self.stop.load(Ordering::Relaxed) {
            return true;
        }
        if self.polling == Some(Polling::BetweenSteps) && self.poll_due() {
            let started = Instant::now();
            self.poll();
            let deferral = (started.elapsed() * POLL_WAIT_FACTOR).min(MAX_POLL_DEFERRAL);
            let deferred = Instant::now() + deferral;
            let mut clock = self.clock.lock().unwrap_or_else(PoisonError::into_inner);
            clock.next_poll = clock.next_poll.max(deferred);
        }
        self.stop.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stepping_watch() -> SignalWatch {
        SignalWatch::polled(Some(Polling::BetweenSteps))
    }

    fn stride(watch: &SignalWatch) -> u32 {
        watch.clock.lock().expect("clock lock").stride
    }

    #[test]
    fn slow_steps_are_polled_once_per_interval() {
        let watch = stepping_watch();
        let mut polls = 0;
        for _ in 0..8 {
            std::thread::sleep(POLL_INTERVAL / 2);
            polls += usize::from(watch.poll_due());
        }
        // Eight half-interval steps span four intervals, or more when a sleep runs long.
        assert!(polls >= 3, "{polls} polls in eight slow steps");
    }

    #[test]
    fn cheap_steps_seldom_read_the_clock() {
        let watch = stepping_watch();
        for _ in 0..200_000 {
            let _ = watch.poll_due();
        }
        // Short of the cap only if the scheduler stalled this thread mid-run.
        let stride = stride(&watch);
        assert!(stride >= MAX_STEPS_PER_CLOCK_READ / 4, "stride {stride}");
    }

    #[test]
    fn a_stride_that_overruns_the_interval_reads_every_step_again() {
        let watch = stepping_watch();
        for _ in 0..200_000 {
            let _ = watch.poll_due();
        }
        std::thread::sleep(POLL_INTERVAL + POLL_INTERVAL / 2);
        // The stride in flight ends at the next clock read, which finds the overrun.
        while watch.steps_left.load(Ordering::Relaxed) > 0 {
            let _ = watch.poll_due();
        }
        let _ = watch.poll_due();
        assert_eq!(stride(&watch), 1);
    }

    #[test]
    fn a_watch_off_the_main_thread_never_polls() {
        let watch = SignalWatch::polled(None);
        std::thread::sleep(POLL_INTERVAL + POLL_INTERVAL / 2);
        // A due poll would attach to an interpreter this test never starts.
        assert!(!watch.interrupted());
    }
}
