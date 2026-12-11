import gc
import tracemalloc
import weakref

import pybamm


class TestMemoryAccumulation:
    """
    Tests that verify memory doesn't grow unboundedly over repeated operations.

    Uses tracemalloc to measure Python memory growth. This approach handles
    C++ extension memory correctly (idaklu solver, CasADi), unlike memray's
    limit_leaks which can show false positives from extension allocations.
    """

    def test_repeated_solve_bounded_memory(self):
        """
        Repeated solves on the same simulation should have bounded memory.

        After warmup, memory should plateau - not grow linearly with solves.
        """
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model)
        sim.solve([0, 3600])  # warmup

        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]

        # Run enough iterations to detect linear growth vs plateau
        for _ in range(100):
            sim.solve([0, 3600])

        gc.collect()
        final, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        retained_kb = (final - baseline) / 1024
        # Memory should plateau well under 200 KB for 100 solves
        # Linear leak of 2 KB/solve would show as 200 KB
        assert retained_kb < 200, (
            f"Memory grew to {retained_kb:.1f} KB after 100 solves. "
            f"Expected bounded growth (plateau), not linear accumulation."
        )

    def test_repeated_dfn_solve_bounded_memory(self):
        """Repeated DFN solves should have bounded memory."""
        model = pybamm.lithium_ion.DFN()
        param = pybamm.ParameterValues("Chen2020")
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.solve([0, 3600])  # warmup

        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]

        for _ in range(50):
            sim.solve([0, 3600])

        gc.collect()
        final, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        retained_kb = (final - baseline) / 1024
        assert retained_kb < 200, (
            f"Memory grew to {retained_kb:.1f} KB after 50 DFN solves."
        )

    def test_repeated_experiment_bounded_memory(self):
        """Repeated experiment solves should have bounded memory."""
        experiment = pybamm.Experiment(
            ["Discharge at C/10 for 30 minutes", "Rest for 10 minutes"] * 3
        )
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model, experiment=experiment)
        sim.solve()  # warmup

        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]

        for _ in range(20):
            sim.solve()

        gc.collect()
        final, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        retained_kb = (final - baseline) / 1024
        assert retained_kb < 300, (
            f"Memory grew to {retained_kb:.1f} KB after 20 experiment solves."
        )

    def test_simulation_creation_bounded_memory(self):
        """Creating many simulations should have bounded memory."""
        # Warmup - populate shared caches
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model)
        sim.solve([0, 3600])

        tracemalloc.start(25)
        baseline = tracemalloc.get_traced_memory()[0]

        # First batch - caches fill up
        for _ in range(20):
            model = pybamm.lithium_ion.SPM()
            sim = pybamm.Simulation(model)
            sim.solve([0, 3600])

        gc.collect()
        after_first_batch, _ = tracemalloc.get_traced_memory()
        snap_first = tracemalloc.take_snapshot()  # DEBUG

        # Second batch - should not grow significantly if bounded
        for _ in range(20):
            model = pybamm.lithium_ion.SPM()
            sim = pybamm.Simulation(model)
            sim.solve([0, 3600])

        gc.collect()
        after_second_batch, _ = tracemalloc.get_traced_memory()
        top = tracemalloc.take_snapshot().compare_to(snap_first, "traceback")[
            :8
        ]  # DEBUG
        debug = "\n".join(  # DEBUG
            f"{t.size_diff / 1024:.0f} KB {t.count_diff}x\n  "
            + "\n  ".join(t.traceback.format()[-12:])
            for t in top
        )
        tracemalloc.stop()

        first_batch_kb = (after_first_batch - baseline) / 1024
        second_batch_growth_kb = (after_second_batch - after_first_batch) / 1024

        # First batch fills caches (can be several MB)
        # Second batch should add minimal memory if caches are bounded
        assert second_batch_growth_kb < 200, (
            f"Memory grew {second_batch_growth_kb:.1f} KB in second batch of 20 "
            f"simulations. First batch used {first_batch_kb:.1f} KB for cache "
            f"population. Second batch growth should be minimal if caches bounded.\n"
            + debug
        )


class TestSolutionMemory:
    """Tests for Solution object memory behavior."""

    def test_solution_variable_access_bounded(self):
        """
        Repeated access to solution variables should have bounded memory.

        Variables are cached on first access. Repeated access should
        hit the cache without new allocations.
        """
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model)
        sol = sim.solve([0, 3600])

        # Warmup: first access populates variable cache (including the
        # expression -> casadi conversion, paid once per variable)
        _ = sol["Voltage [V]"].entries
        _ = sol["Current [A]"].entries
        _ = sol["Time [h]"].entries
        _ = sol["Terminal voltage [V]"].entries

        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]

        # Repeated access should hit cache
        for _ in range(200):
            _ = sol["Voltage [V]"].entries
            _ = sol["Current [A]"].entries
            _ = sol["Time [h]"].entries
            _ = sol["Terminal voltage [V]"].entries

        gc.collect()
        final, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        retained_kb = (final - baseline) / 1024
        # Cached access should add minimal memory
        assert retained_kb < 100, (
            f"Memory grew {retained_kb:.1f} KB after 200 variable accesses. "
            f"Expected minimal growth since variables should be cached."
        )


class TestExperimentMemory:
    """Tests for experiment-specific memory behavior."""

    def test_cycle_count_memory_scaling(self):
        """Memory should NOT scale linearly with cycle count."""
        # Time-bounded steps (no event terminations) with a fixed period so
        # each cycle produces the same number of stored samples; this isolates
        # the cycle-count effect on _setup/Solution scaling from per-step
        # variability in IDA's adaptive step count.
        cycle = [
            "Discharge at C/4 for 30 minutes",
            "Rest for 5 minutes",
            "Charge at C/5 for 30 minutes",
            "Rest for 5 minutes",
        ]
        period = "1000000 seconds"

        # Warmup
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(
            model, experiment=pybamm.Experiment(cycle * 2, period=period)
        )
        sim.solve()

        # Measure memory for different cycle counts
        gc.collect()
        tracemalloc.start()
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(
            model, experiment=pybamm.Experiment(cycle * 5, period=period)
        )
        sim.solve()
        gc.collect()
        mem_5_cycles, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        gc.collect()
        tracemalloc.start()
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(
            model, experiment=pybamm.Experiment(cycle * 20, period=period)
        )
        sim.solve()
        gc.collect()
        mem_20_cycles, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Linear growth (4x) means each step rebuilds the model. On a ~1.86 MB fixed
        # footprint, ~33 KB/cycle growth gives ~1.25x, so 1.3 bounds allocator noise.
        ratio = mem_20_cycles / mem_5_cycles
        assert ratio < 1.3, (
            f"Memory grew {ratio:.2f}x for 4x more cycles. "
            f"Expected sub-linear growth (<1.3x). "
            f"This may indicate termination hashing is broken (see #5453)."
        )

    def test_long_cycling_bounded_memory(self):
        """Long experiments should not cause memory blowup."""
        cycle = [
            "Discharge at C/5 for 30 minutes or until 3.0 V",
            "Rest for 5 minutes",
            "Charge at C/5 for 30 minutes or until 4.2 V",
            "Rest for 5 minutes",
        ]
        experiment = pybamm.Experiment(cycle * 10)
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model, experiment=experiment)

        tracemalloc.start()
        sim.solve()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_mb = peak / 1024 / 1024
        assert peak_mb < 6, (
            f"Peak memory {peak_mb:.1f} MB during 40-step experiment is excessive."
        )

    def test_cccv_memory(self):
        """CCCV protocol should have bounded memory."""
        experiment = pybamm.Experiment(
            [
                "Discharge at 1C until 3.0 V",
                "Charge at 0.5C until 4.2 V",
                "Hold at 4.2 V until C/50",
            ]
            * 5
        )
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model, experiment=experiment)

        tracemalloc.start()
        sim.solve()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_mb = peak / 1024 / 1024
        assert peak_mb < 6, f"Peak memory {peak_mb:.1f} MB for CCCV is excessive."

    def test_gitt_memory(self):
        """GITT protocol should have bounded memory."""
        experiment = pybamm.Experiment(
            ["Discharge at C/20 for 1 hour", "Rest for 1 hour"] * 10,
            period="6 minutes",
        )
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model, experiment=experiment)

        tracemalloc.start()
        sim.solve()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_mb = peak / 1024 / 1024
        assert peak_mb < 6, f"Peak memory {peak_mb:.1f} MB for GITT is excessive."

    def test_unsaved_cycles_are_freed_before_the_experiment_ends(self):
        # Each cycle is folded from its steps by Solution.__add__, so a cycle
        # that save_at_cycles leaves out must not keep its sum alive
        def live_sums_at_experiment_end(number_of_cycles):
            sums = []
            original = pybamm.Solution.__add__

            def recording(self, other):
                result = original(self, other)
                sums.append(weakref.ref(result))
                return result

            class CountLiveSums(pybamm.callbacks.Callback):
                def on_experiment_end(self, logs):
                    gc.collect()
                    self.live = sum(ref() is not None for ref in sums)

            callback = CountLiveSums()
            experiment = pybamm.Experiment(
                [("Discharge at 1C for 5 minutes", "Rest for 2 minutes")]
                * number_of_cycles
            )
            pybamm.Solution.__add__ = recording
            try:
                pybamm.Simulation(
                    pybamm.lithium_ion.SPM(), experiment=experiment
                ).solve(save_at_cycles=[1, number_of_cycles], callbacks=callback)
            finally:
                pybamm.Solution.__add__ = original
            return callback.live

        assert live_sums_at_experiment_end(6) == live_sums_at_experiment_end(3)

    def test_processed_variable_computed_initialise_is_lazy(self):
        # Variables of discarded cycles are never read, so initialise_* waits for a read
        unroll_calls = 0
        original = pybamm.ProcessedVariableComputed.unroll_0D

        def counting(self, realdata=None):
            nonlocal unroll_calls
            unroll_calls += 1
            return original(self, realdata=realdata)

        pybamm.ProcessedVariableComputed.unroll_0D = counting
        try:
            num_cycles = 50
            cycle = (
                "Discharge at 1C until 3.0 V",
                "Charge at 1C until 4.2 V",
            )
            sim = pybamm.Simulation(
                pybamm.lithium_ion.SPM(),
                experiment=pybamm.Experiment([cycle] * num_cycles, period=300),
                solver=pybamm.IDAKLUSolver(output_variables=["Voltage [V]"]),
            )
            sim.solve(save_at_cycles=num_cycles)
        finally:
            pybamm.ProcessedVariableComputed.unroll_0D = original

        # Eager init: hundreds of calls (grows with N_cycles via _concat).
        # Lazy init: only instances actually read (cycle summary boundaries).
        assert unroll_calls < num_cycles, (
            f"unroll_0D called {unroll_calls} times during a {num_cycles}-cycle "
            f"solve. ProcessedVariableComputed.initialise_* must defer to first "
            f"data read so instances in discarded cycles don't run heavy work."
        )

    def test_idaklu_event_termination_no_python_event_reeval(self):
        """
        IDAKLUSolver with output_variables on a long event-terminated experiment
        must not re-walk every TERMINATION event's symbolic expression on the
        Python side after each step. That path goes through
        StateVector._base_evaluate (per-leaf numpy fancy-indexing) and dominated
        per-step allocation churn before the closest_event_idx fix.

        Allocations are transient (immediately freed each step), so peak-RSS /
        tracemalloc snapshots can't see them. Count direct calls to
        _base_evaluate instead — deterministic across runs.
        """
        original = pybamm.StateVector._base_evaluate
        call_count = 0

        def counting(self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return original(self, *args, **kwargs)

        pybamm.StateVector._base_evaluate = counting
        try:
            experiment = pybamm.Experiment(
                [
                    (
                        "Discharge at 1C until 3.0 V",
                        "Charge at 1C until 4.2 V",
                        "Hold at 4.2 V until C/50",
                    )
                ]
                * 5,
                period=300,
            )
            sim = pybamm.Simulation(
                pybamm.lithium_ion.SPM(),
                experiment=experiment,
                solver=pybamm.IDAKLUSolver(output_variables=["Voltage [V]"]),
            )
            sim.solve()
        finally:
            pybamm.StateVector._base_evaluate = original

        # Solve-time setup paths legitimately call _base_evaluate (initial
        # conditions, event setup) — those scale with the model, not the
        # cycle count. Per-step re-evaluation pushes the count past 1000 on
        # a 5-cycle SPM run; the fix keeps it under 200.
        assert call_count < 300, (
            f"StateVector._base_evaluate was called {call_count} times during "
            f"a 5-cycle solve. IDAKLUSolver should set closest_event_idx so "
            f"BaseSolver.get_termination_reason short-circuits instead of "
            f"re-walking event expressions on every step."
        )
