"""Long native calls must release the GIL while they run."""

import sys
import threading
import time

import numpy as np
import pytest

from pybamm.rust import CompiledModel, ExprGraph, PreparedSolver


def _decay_prepared_solver(n_states):
    """Native prepared solver for a decoupled linear decay system dy_i/dt=-y_i."""
    g = ExprGraph()
    terms = [g.mul(g.scalar(-1.0), g.state_vector(i, i + 1)) for i in range(n_states)]
    rhs = g.concat(terms)
    model = CompiledModel.from_expr(
        g,
        rhs,
        np.ones(n_states),  # identity mass matrix (CSR)
        np.arange(n_states + 1, dtype=np.int64),
        np.arange(n_states, dtype=np.int64),
        sens_param_indices=[],
        output_exprs=[],
        event_exprs=[],
    )
    return PreparedSolver(model, 1e-8, 1e-8)


def _assert_releases_gil_throughout(call):
    """Fail unless a ticking thread keeps running throughout repeated ``call()``s.

    The gaps it bounds include scheduling delays, so ``call`` must last far longer than
    those: hundreds of milliseconds.
    """
    call()  # warm up (the first call builds internal state)

    stop = threading.Event()
    ticks = []

    def worker():
        # Sleeping keeps this thread off the CPU so it never competes with the call.
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.001)

    t = threading.Thread(target=worker)
    t.start()
    calls = []
    try:
        # Baseline tick cadence: sleep granularity varies by platform.
        time.sleep(0.1)
        quiet_cadence = np.percentile(np.diff(ticks[:]), 95)

        # A coarse sleep timer needs several calls to span enough ticks.
        while sum(end - start for start, end in calls) < 8 * quiet_cadence:
            start = time.perf_counter()
            call()
            calls.append((start, time.perf_counter()))
    finally:
        stop.set()
        t.join()

    for start, end in calls:
        wall = end - start
        # A held GIL blocks the worker outright, so it records no tick inside the call.
        during = [tick for tick in ticks if start < tick < end]
        assert during, (
            f"worker ran zero times during a {wall * 1e3:.1f} ms native "
            "call: the GIL was not released"
        )

        # Bound the longest quiet stretch, not throughput, which tracks CPU contention.
        longest_gap = np.diff([start, *during, end]).max()
        assert longest_gap < 0.5 * wall, (
            f"worker stalled for {longest_gap * 1e3:.1f} ms inside a "
            f"{wall * 1e3:.1f} ms native call: the GIL was held for part of it"
        )


def _assert_releases_gil(call, attempts=200):
    """Fail unless another thread gets to run during one of ``attempts`` ``call()``s.

    No timing is compared, so a loaded machine cannot fail a call that does release the
    GIL, however short the call.
    """
    call()  # warm up (the first call builds internal state)

    stop = threading.Event()
    ticks = [0]

    def worker():
        # Sleeping hands the GIL straight back, so the calling thread is never held up.
        while not stop.is_set():
            ticks[0] += 1
            time.sleep(0.0002)

    interval = sys.getswitchinterval()
    t = threading.Thread(target=worker)
    t.start()
    try:
        # No forced switch for the loop's duration: from here the worker runs only when
        # this thread lets go of the GIL, which nothing in the loop but ``call`` can do.
        sys.setswitchinterval(1000.0)
        # A thread already waiting for the GIL still times out on the old interval.
        time.sleep(0.05)
        before = ticks[0]
        for _ in range(attempts):
            call()
            if ticks[0] != before:
                break
        ran_during_a_call = ticks[0] != before
    finally:
        sys.setswitchinterval(interval)
        stop.set()
        t.join()
    assert ran_during_a_call, f"no thread ran during {attempts} calls: the GIL was held"


class TestRustGilRelease:
    def test_native_solve_releases_gil(self):
        n_states = 100
        ps = _decay_prepared_solver(n_states)
        y0 = np.ones(n_states)
        inputs = np.array([], dtype=np.float64)
        no_stops = np.array([], dtype=np.float64)
        # A fine output grid makes one native solve take hundreds of milliseconds.
        t_eval = np.linspace(0.0, 5.0, 400_000)
        _assert_releases_gil_throughout(lambda: ps.solve(t_eval, no_stops, y0, inputs))

    def test_a_large_evaluation_releases_gil(self):
        n = 2_000_000
        g = ExprGraph()
        f = g.compile(g.sin(g.exp(g.state_vector(0, n))))
        y = np.linspace(0.0, 1.0, n)
        no_inputs = np.array([], dtype=np.float64)
        _assert_releases_gil(lambda: f(0.0, y, no_inputs))

    def test_a_long_tape_with_small_scratch_releases_the_gil(self):
        graph = ExprGraph()
        node = graph.state_vector(0, 1)
        for _ in range(1500):
            node = graph.sin(node)
        function = graph.compile(node)
        times = np.arange(1024, dtype=np.float64)
        states = np.ones((1, times.size))
        inputs = np.empty(0)
        _assert_releases_gil(lambda: function.eval_trajectory(times, states, inputs))

    @pytest.mark.skipif(
        not getattr(sys, "_is_gil_enabled", lambda: True)(),
        reason="there is no GIL to keep",
    )
    def test_a_small_evaluation_keeps_the_gil(self):
        g = ExprGraph()
        f = g.compile(g.sin(g.exp(g.state_vector(0, 2))))
        y = np.array([0.5, 2.0])
        no_inputs = np.array([], dtype=np.float64)
        with pytest.raises(AssertionError, match=r"the GIL was held"):
            _assert_releases_gil(lambda: f(0.0, y, no_inputs), attempts=2000)
