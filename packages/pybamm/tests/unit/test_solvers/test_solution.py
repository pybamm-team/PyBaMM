#
# Tests for the Solution class
#
import bz2
import copyreg
import functools
import gc
import gzip
import io
import json
import logging
import lzma
import operator
import os
import pickle
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np
import pytest
import scipy
from scipy.io import loadmat
from scipy.sparse import csr_matrix

import pybamm
from pybamm.solvers.solution import (
    _DEFAULT_SOLUTION_OPTIONS,
    _write_csv,
    make_cycle_solution,
)
from tests import concatenated_states, get_discretisation_for_testing


class _PicklerBeforeVariableObservers(pickle.Pickler):
    """Pickles ProcessedVariables in their earlier layout, which keeps the CasADi
    functions as ``base_variables_casadi``."""

    def reducer_override(self, obj):
        if not isinstance(obj, pybamm.ProcessedVariable):
            return NotImplemented
        state = dict(obj.__dict__)
        state["base_variables_casadi"] = state.pop("_observer").leaves
        return copyreg.__newobj__, (type(obj),), state


def _round_trip_before_variable_observers(obj):
    buffer = io.BytesIO()
    _PicklerBeforeVariableObservers(buffer, pickle.HIGHEST_PROTOCOL).dump(obj)
    return pickle.loads(buffer.getvalue())


class TestSolution:
    def test_init(self):
        t = np.linspace(0, 1)
        y = np.tile(t, (20, 1))
        sol = pybamm.Solution(t, y, pybamm.BaseModel(), {})
        np.testing.assert_array_equal(sol.t, t)
        np.testing.assert_array_equal(sol.all_ys[0], y)
        assert sol.t_event is None
        assert sol.y_event is None
        assert sol.termination == "final time"
        assert sol.all_inputs == [{}]
        assert isinstance(sol.all_models[0], pybamm.BaseModel)

    def test_sub_solutions_no_self_ref_cycle(self):
        # A fresh Solution must not appear in its own _sub_solutions list,
        # otherwise the resulting refcount cycle would keep large solutions
        # alive past their last strong reference.
        import weakref

        sol = pybamm.Solution(
            np.linspace(0, 1),
            np.tile(np.linspace(0, 1), (2, 1)),
            pybamm.BaseModel(),
            {},
        )
        assert sol._sub_solutions == []
        # Property still exposes [self] so downstream consumers see the
        # current solution as its own single sub-solution.
        assert sol.sub_solutions == [sol]

        # Refcount alone (no gc) must reap the solution.
        ref = weakref.ref(sol)
        del sol
        assert ref() is None

    def test_sub_solutions_concat_after_add(self):
        # __add__ must record both operands as sub-solutions (the
        # property's empty-list fallback to [self] is what makes this work
        # even though neither operand stored itself).
        t = np.linspace(0, 1)
        y = np.tile(t, (2, 1))
        a = pybamm.Solution(t, y, pybamm.BaseModel(), {})
        b = pybamm.Solution(t + 1, y, pybamm.BaseModel(), {})
        c = a + b
        assert c.sub_solutions == [a, b]

    def test_yp(self):
        t = np.linspace(0, 1)
        y = np.tile(t, (20, 1))
        yp = np.tile(t, (20, 1)) * 2  # time derivatives

        # Without yps, yp should be None
        sol_no_yp = pybamm.Solution(t, y, pybamm.BaseModel(), {})
        assert sol_no_yp.hermite_interpolation is False
        assert sol_no_yp.all_yps is None

        # With yps, yp should return the concatenated time derivatives
        sol_with_yp = pybamm.Solution(t, y, pybamm.BaseModel(), {}, all_yps=yp)
        assert sol_with_yp.hermite_interpolation is True
        np.testing.assert_array_equal(sol_with_yp.all_yps[0], yp)

    def test_sensitivities(self):
        t = np.linspace(0, 1)
        y = np.tile(t, (20, 1))
        with pytest.raises(TypeError):
            pybamm.Solution(t, y, pybamm.BaseModel(), {}, sensitivities=1.0)

    def test_errors(self):
        bad_ts_single_segment = [np.array([1, 2, 3, -1])]
        with pytest.raises(
            ValueError, match=r"must be unique and sorted in increasing order"
        ):
            _ = pybamm.Solution(
                bad_ts_single_segment, [np.ones((1, 3))], pybamm.BaseModel(), {}
            )

        bad_ts_multiple_segments = [np.array([1, 2, 3]), np.array([2, 3, 4])]
        with pytest.raises(
            ValueError,
            match=r"must be strictly increasing across all segments of the sub-solutions",
        ):
            _ = pybamm.Solution(
                bad_ts_multiple_segments,
                [np.ones((1, 3)), np.ones((1, 3))],
                pybamm.BaseModel(),
                {},
            )

        # Create a mock solution with an SPM
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model)
        t = [0, 1]
        sol = sim.solve(t, t_interp=t)

        ts = sol.all_ts[0]
        bad_ys = np.full_like(sol.all_ys[0], pybamm.settings.max_y_value + 1)
        model = sol.all_models[0]

        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.ERROR)
        logger = logging.getLogger("pybamm.logger")
        logger.addHandler(handler)
        pybamm.Solution(ts, bad_ys, model, {})
        log_output = log_capture.getvalue()
        assert "exceeds the maximum" in log_output
        logger.removeHandler(handler)

        with pytest.raises(TypeError, match=r"sensitivities arg needs to be a dict"):
            pybamm.Solution(ts, bad_ys, model, {}, all_sensitivities="bad")

        sol = pybamm.Solution(ts, bad_ys, model, {}, all_sensitivities={})

    def test_all_t_evals_default(self):
        """When all_t_evals is None, it defaults to all_ts."""
        t = np.linspace(0, 1, 10)
        y = np.tile(t, (5, 1))
        sol = pybamm.Solution(t, y, pybamm.BaseModel(), {})
        assert sol.all_t_evals is sol._all_ts

    def test_all_t_evals_explicit(self):
        """Explicit all_t_evals (non-list ndarray) is wrapped in a list."""
        t = np.linspace(0, 1, 20)
        y = np.tile(t, (5, 1))
        t_eval = np.array([0.0, 0.5, 1.0])
        sol = pybamm.Solution(t, y, pybamm.BaseModel(), {}, all_t_evals=t_eval)
        assert isinstance(sol.all_t_evals, list)
        assert len(sol.all_t_evals) == 1
        np.testing.assert_array_equal(sol.all_t_evals[0], t_eval)

    def test_all_t_evals_as_list(self):
        """Explicit all_t_evals provided as a list of arrays."""
        t = np.linspace(0, 1, 20)
        y = np.tile(t, (5, 1))
        t_eval = [np.array([0.0, 0.5, 1.0])]
        sol = pybamm.Solution(t, y, pybamm.BaseModel(), {}, all_t_evals=t_eval)
        assert len(sol.all_t_evals) == 1
        np.testing.assert_array_equal(sol.all_t_evals[0], t_eval[0])

    def test_t_eval_property(self):
        """t_eval property concatenates all_t_evals."""
        t1 = np.linspace(0, 1, 10)
        t2_start = np.nextafter(1.0, np.inf)
        t2 = np.linspace(t2_start, 2, 10)
        y1 = np.tile(t1, (5, 1))
        y2 = np.tile(t2, (5, 1))
        te1 = np.array([0.0, 0.5, 1.0])
        te2 = np.array([t2_start, 1.5, 2.0])
        sol = pybamm.Solution(
            [t1, t2],
            [y1, y2],
            pybamm.BaseModel(),
            [{}, {}],
            all_t_evals=[te1, te2],
        )
        expected = np.concatenate([te1, te2])
        np.testing.assert_array_equal(sol.t_eval, expected)

    def test_ensure_t_evals_mismatched_length(self):
        """Mismatched segment count raises ValueError."""
        t = np.linspace(0, 1, 10)
        y = np.tile(t, (5, 1))
        bad_t_evals = [np.array([0.0, 1.0]), np.array([1.0, 2.0])]
        with pytest.raises(ValueError, match=r"must match the length"):
            pybamm.Solution(t, y, pybamm.BaseModel(), {}, all_t_evals=bad_t_evals)

    def test_ensure_t_evals_unsorted(self):
        """Unsorted t_evals raises ValueError."""
        t = np.linspace(0, 1, 10)
        y = np.tile(t, (5, 1))
        bad_t_evals = [np.array([1.0, 0.5, 0.0])]
        with pytest.raises(ValueError, match=r"sorted in increasing order"):
            pybamm.Solution(t, y, pybamm.BaseModel(), {}, all_t_evals=bad_t_evals)

    def test_ensure_t_evals_out_of_range(self):
        """t_eval values outside all_ts range raise ValueError."""
        t = np.linspace(0, 1, 10)
        y = np.tile(t, (5, 1))
        # t_eval starts before t
        with pytest.raises(ValueError, match=r"within the same interval"):
            pybamm.Solution(
                t,
                y,
                pybamm.BaseModel(),
                {},
                all_t_evals=[np.array([-0.1, 0.5, 1.0])],
            )
        # t_eval ends after t
        with pytest.raises(ValueError, match=r"within the same interval"):
            pybamm.Solution(
                t,
                y,
                pybamm.BaseModel(),
                {},
                all_t_evals=[np.array([0.0, 0.5, 1.1])],
            )

    def test_all_t_evals_copy(self):
        """all_t_evals is preserved through copy."""
        t = np.linspace(0, 1, 10)
        y = np.tile(t, (5, 1))
        t_eval = [np.array([0.0, 0.5, 1.0])]
        sol = pybamm.Solution(t, y, pybamm.BaseModel(), {}, all_t_evals=t_eval)
        sol_copy = sol.copy()
        np.testing.assert_array_equal(sol_copy.all_t_evals[0], t_eval[0])

    def test_all_t_evals_add_overlapping(self):
        """all_t_evals propagation when adding solutions with overlapping first time."""
        t1 = np.linspace(0, 1, 10)
        y1 = np.tile(t1, (5, 1))
        te1 = np.array([0.0, 0.5, 1.0])
        sol1 = pybamm.Solution(t1, y1, pybamm.BaseModel(), {"a": 1}, all_t_evals=te1)
        sol1.solve_time = 1.0
        sol1.integration_time = 0.1

        t2 = np.linspace(1, 2, 10)
        y2 = np.tile(t2, (5, 1))
        te2 = np.array([1.0, 1.5, 2.0])
        sol2 = pybamm.Solution(t2, y2, pybamm.BaseModel(), {"a": 2}, all_t_evals=te2)
        sol2.solve_time = 1.0
        sol2.integration_time = 0.1

        sol_sum = sol1 + sol2
        # First time overlaps: te2[0] == te1[-1], so te2[1:] is used
        assert len(sol_sum.all_t_evals) == 2
        np.testing.assert_array_equal(sol_sum.all_t_evals[0], te1)
        np.testing.assert_array_equal(sol_sum.all_t_evals[1], te2[1:])

    def test_all_t_evals_add_non_overlapping(self):
        """all_t_evals propagation when adding solutions without overlapping first time."""
        t1 = np.linspace(0, 1, 10)
        y1 = np.tile(t1, (5, 1))
        te1 = np.array([0.0, 0.5, 1.0])
        sol1 = pybamm.Solution(t1, y1, pybamm.BaseModel(), {"a": 1}, all_t_evals=te1)
        sol1.solve_time = 1.0
        sol1.integration_time = 0.1

        t2 = np.linspace(1.5, 2.5, 10)
        y2 = np.tile(t2, (5, 1))
        te2 = np.array([1.5, 2.0, 2.5])
        sol2 = pybamm.Solution(t2, y2, pybamm.BaseModel(), {"a": 2}, all_t_evals=te2)
        sol2.solve_time = 1.0
        sol2.integration_time = 0.1

        sol_sum = sol1 + sol2
        assert len(sol_sum.all_t_evals) == 2
        np.testing.assert_array_equal(sol_sum.all_t_evals[0], te1)
        np.testing.assert_array_equal(sol_sum.all_t_evals[1], te2)

    def test_all_t_evals_add_none_fallback(self):
        """When one solution has no all_t_evals, result falls back to None then all_ts."""
        t1 = np.linspace(0, 1, 10)
        y1 = np.tile(t1, (5, 1))
        te1 = np.array([0.0, 0.5, 1.0])
        sol1 = pybamm.Solution(t1, y1, pybamm.BaseModel(), {"a": 1}, all_t_evals=te1)
        sol1.solve_time = 1.0
        sol1.integration_time = 0.1

        t2 = np.linspace(1.5, 2.5, 10)
        y2 = np.tile(t2, (5, 1))
        sol2 = pybamm.Solution(t2, y2, pybamm.BaseModel(), {"a": 2})
        sol2.solve_time = 1.0
        sol2.integration_time = 0.1
        # Manually set _all_t_evals to None to simulate missing t_evals
        sol2._all_t_evals = None

        sol_sum = sol1 + sol2
        # When one is None, result should have all_t_evals == None,
        # which means the constructor will set it to all_ts
        # But in __add__, all_t_evals=None is passed, so in constructor it becomes all_ts
        assert sol_sum._all_t_evals is sol_sum._all_ts

    def test_add_solutions(self):
        # Set up first solution
        t1 = np.linspace(0, 1)
        y1 = np.tile(t1, (20, 1))
        yp1 = np.tile(t1, (30, 1))
        sol1 = pybamm.Solution(t1, y1, pybamm.BaseModel(), {"a": 1}, all_yps=yp1)
        sol1.solve_time = 1.5
        sol1.integration_time = 0.3

        # Set up second solution
        t2 = np.linspace(1, 2)
        y2 = np.tile(t2, (20, 1))
        yp2 = np.tile(t1, (30, 1))
        sol2 = pybamm.Solution(t2, y2, pybamm.BaseModel(), {"a": 2}, all_yps=yp2)
        sol2.solve_time = 1
        sol2.integration_time = 0.5

        sol_sum = sol1 + sol2

        # Test
        assert sol_sum.integration_time == 0.8
        np.testing.assert_array_equal(sol_sum.t, np.concatenate([t1, t2[1:]]))
        np.testing.assert_array_equal(
            concatenated_states(sol_sum.all_ys), np.concatenate([y1, y2[:, 1:]], axis=1)
        )
        np.testing.assert_array_equal(sol_sum.all_inputs, [{"a": 1}, {"a": 2}])
        assert sol_sum.all_inputs_stacked[0] is sol1.all_inputs_stacked[0]
        assert sol_sum.all_inputs_stacked[1] is sol2.all_inputs_stacked[0]
        assert sol_sum.all_inputs_casadi[0] is sol1.all_inputs_casadi[0]
        assert sol_sum.all_inputs_casadi[1] is sol2.all_inputs_casadi[0]

        # Test sub-solutions
        assert len(sol_sum.sub_solutions) == 2
        np.testing.assert_array_equal(sol_sum.sub_solutions[0].t, t1)
        np.testing.assert_array_equal(sol_sum.sub_solutions[1].t, t2)
        assert sol_sum.sub_solutions[0].all_models[0] == sol_sum.all_models[0]
        np.testing.assert_array_equal(sol_sum.sub_solutions[0].all_inputs[0]["a"], 1)
        assert sol_sum.sub_solutions[1].all_models[0] == sol2.all_models[0]
        assert sol_sum.all_models[1] == sol2.all_models[0]
        np.testing.assert_array_equal(sol_sum.sub_solutions[1].all_inputs[0]["a"], 2)

        # Add solution already contained in existing solution
        t3 = np.array([2])
        y3 = np.ones((1, 1))
        sol3 = pybamm.Solution(t3, y3, pybamm.BaseModel(), {"a": 3})
        assert (sol_sum + sol3).all_ts == sol_sum.copy().all_ts

        # add None
        sol4 = sol3 + None
        assert sol3.all_ys == sol4.all_ys

        # radd
        sol5 = None + sol3
        assert sol3.all_ys == sol5.all_ys

        # radd failure
        with pytest.raises(
            pybamm.SolverError,
            match=r"Only a Solution or None can be added to a Solution",
        ):
            sol3 + 2
        with pytest.raises(
            pybamm.SolverError,
            match=r"Only a Solution or None can be added to a Solution",
        ):
            2 + sol3

        sol1 = pybamm.Solution(
            t1,
            y1,
            pybamm.BaseModel(),
            {},
            all_sensitivities={"test": [np.ones((1, 3))]},
        )
        sol1 = pybamm.Solution(t1, y3, pybamm.BaseModel(), {})
        sol2 = pybamm.Solution(t3, y3, pybamm.BaseModel(), {}, all_sensitivities={})
        sol3 = sol1 + sol2
        assert not sol3._all_sensitivities

    def test_add_does_not_mutate_operand_sensitivities(self):
        t1 = np.linspace(0, 1, 5)
        t2 = np.linspace(1, 2, 5)
        a = pybamm.Solution(
            t1,
            np.tile(t1, (2, 1)),
            pybamm.BaseModel(),
            {},
            all_sensitivities={"p": [np.ones((2, 1))]},
        )
        b = pybamm.Solution(
            t2,
            np.tile(t2, (2, 1)),
            pybamm.BaseModel(),
            {},
            all_sensitivities={"p": [np.ones((2, 1))]},
        )
        before = len(a._all_sensitivities["p"])
        _ = a + b
        assert len(a._all_sensitivities["p"]) == before  # a unchanged
        assert len(b._all_sensitivities["p"]) == 1  # b unchanged

    @pytest.mark.parametrize("join", ["add", "from_sub_solutions"])
    def test_join_sensitivities_at_shared_boundary(self, join):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.InputParameter("a")
        model.rhs = {u: a + 0 * u}
        model.initial_conditions = {u: 0}
        model.variables = {"2u": 2 * u}
        solver = pybamm.IDAKLUSolver()
        # The second segment starts at the time the first ends, from u = 0
        first, later = (
            solver.solve(
                model,
                [t0, t0 + 1],
                t_interp=np.array([t0, t0 + 0.5, t0 + 1]),
                inputs={"a": 1.0},
                calculate_sensitivities=True,
            )
            for t0 in (0, 1)
        )

        if join == "add":
            joined = first + later
        else:
            joined = pybamm.Solution.from_sub_solutions([first, later])

        # The join keeps the first segment's sample at t = 1
        expected = np.array([0, 0.5, 1, 0.5, 1])
        np.testing.assert_allclose(joined.sensitivities["a"][:, 0], expected, atol=1e-6)
        np.testing.assert_allclose(
            joined.sensitivities["all"][:, 0], expected, atol=1e-6
        )
        np.testing.assert_allclose(
            joined["2u"].sensitivities["a"], 2 * expected, atol=1e-6
        )

    def test_add_validates_only_boundary(self):
        # __add__ must validate only the joined region, not re-scan the whole
        # accumulation (that re-scan was the O(N^2) source).
        base = None
        for i in range(5):
            t = np.array([3.0 * i, 3.0 * i + 1.0])  # non-adjacent, no strip
            s = pybamm.Solution(t, np.tile(t, (3, 1)), pybamm.BaseModel(), {})
            base = s if base is None else base + s
        nseg = len(base.all_ts)
        assert nseg >= 4
        t = np.array([3.0 * 5, 3.0 * 5 + 1.0])
        nxt = pybamm.Solution(t, np.tile(t, (3, 1)), pybamm.BaseModel(), {})
        with mock.patch.object(
            pybamm.Solution,
            "_ensure_sorted_t",
            wraps=pybamm.Solution._ensure_sorted_t,
        ) as spy:
            _ = base + nxt
        # every validation is on a bounded boundary slice, never the full
        # nseg+1 segment list (that re-scan was the O(N^2) source)
        assert spy.call_count >= 1
        for call in spy.call_args_list:
            assert len(call[0][0]) < nseg

    def test_add_out_of_order_raises(self):
        # The boundary re-scan preserves the strictly-increasing invariant the
        # full re-scan used to enforce.
        t1 = np.linspace(0, 2)
        t2 = np.linspace(1, 3)  # starts before sol1 ends
        sol1 = pybamm.Solution(t1, np.tile(t1, (5, 1)), pybamm.BaseModel(), {})
        sol2 = pybamm.Solution(t2, np.tile(t2, (5, 1)), pybamm.BaseModel(), {})
        with pytest.raises(ValueError, match=r"strictly increasing across"):
            _ = sol1 + sol2

    def test_add_duplicate_junction_raises(self):
        # A segment like [10, 10, 11] passes per-segment sort (<= allows
        # equal), so `other` is a valid solution; merging it onto a solution
        # ending at 10 leaves a non-strictly-increasing junction after the
        # repeated-boundary strip. The boundary re-scan must catch it.
        t1 = np.array([0.0, 5.0, 10.0])
        t2 = np.array([10.0, 10.0, 11.0])
        sol1 = pybamm.Solution(t1, np.tile(t1, (5, 1)), pybamm.BaseModel(), {})
        sol2 = pybamm.Solution(t2, np.tile(t2, (5, 1)), pybamm.BaseModel(), {})
        with pytest.raises(ValueError, match=r"strictly increasing across"):
            _ = sol1 + sol2

    def test_add_validates_t_evals_only_at_boundary(self):
        # all_t_evals gets the same bounded boundary re-scan as all_ts: one
        # call on the joined region, not the whole accumulation.
        base = None
        for i in range(5):
            t = np.array([3.0 * i, 3.0 * i + 1.0])  # non-adjacent, no strip
            s = pybamm.Solution(
                t, np.tile(t, (3, 1)), pybamm.BaseModel(), {}, all_t_evals=t
            )
            base = s if base is None else base + s
        nseg = len(base.all_ts)
        assert nseg >= 4
        t = np.array([15.0, 16.0])
        nxt = pybamm.Solution(
            t, np.tile(t, (3, 1)), pybamm.BaseModel(), {}, all_t_evals=t
        )
        with mock.patch.object(
            pybamm.Solution,
            "_ensure_t_evals",
            wraps=pybamm.Solution._ensure_t_evals,
        ) as spy:
            _ = base + nxt
        assert spy.call_count == 1
        assert len(spy.call_args.kwargs["all_t_evals"]) < nseg

    def test_check_solution_false_still_validates_time(self):
        # check_solution controls only the large-y scan; time structure is
        # still validated, so unsorted segments raise regardless.
        bad_ts = [np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0])]
        bad_ys = [np.ones((1, 3)), np.ones((1, 3))]
        with pytest.raises(ValueError, match=r"strictly increasing"):
            pybamm.Solution(
                bad_ts, bad_ys, pybamm.BaseModel(), [{}, {}], check_solution=False
            )

    def test_check_solution_false_skips_only_large_y(self):
        # check_solution=False skips check_ys_are_not_too_large but not the
        # time-structure validation.
        t = np.linspace(0, 1)
        y = np.tile(t, (5, 1))
        with (
            mock.patch.object(pybamm.Solution, "check_ys_are_not_too_large") as large_y,
            mock.patch.object(pybamm.Solution, "_ensure_sorted_t") as sorted_t,
        ):
            pybamm.Solution(t, y, pybamm.BaseModel(), {}, check_solution=False)
        large_y.assert_not_called()
        sorted_t.assert_called_once()

    def test_validate_time_structure_false_skips_time_validation(self):
        # The private fast path used by __add__/copy: unsorted segments are
        # accepted only when time validation is explicitly disabled.
        bad_ts = [np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0])]
        bad_ys = [np.ones((1, 3)), np.ones((1, 3))]
        sol = pybamm.Solution(
            bad_ts, bad_ys, pybamm.BaseModel(), [{}, {}], _validate_time_structure=False
        )
        assert len(sol.all_ts) == 2

    def test_observable_computed_lazily(self):
        # `observable` scans all_models; computing it eagerly on every
        # construction makes accumulation O(N^2). It must be deferred to
        # first access and then cached.
        t1 = np.linspace(0, 1)
        t2 = np.linspace(1, 2)
        sol1 = pybamm.Solution(t1, np.tile(t1, (5, 1)), pybamm.BaseModel(), {})
        sol2 = pybamm.Solution(t2, np.tile(t2, (5, 1)), pybamm.BaseModel(), {})
        sol_sum = sol1 + sol2
        assert sol_sum._observable is None  # not computed during __add__
        expected = bool(sol_sum.all_models) and all(
            m.solution_observable for m in sol_sum.all_models
        )
        assert sol_sum.observable == expected  # computed on access
        assert sol_sum._observable == expected  # and cached

    def test_vector_field_variable(self, mesh_2d):
        # structured 2D FV does not support reading VectorField solution variables
        model = pybamm.BaseModel()
        var = pybamm.Variable(
            "var", domain=["negative electrode", "separator", "positive electrode"]
        )
        model.rhs = {var: pybamm.Scalar(-1)}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        model.variables = {"var": var, "flux": pybamm.VectorField(var, 2 * var)}

        disc = pybamm.Discretisation(mesh_2d, {"macroscale": pybamm.FiniteVolume2D()})
        disc.process_model(model)
        solution = pybamm.IDAKLUSolver().solve(model, np.linspace(0, 1, 5))

        with pytest.raises(
            NotImplementedError, match=r"structured 2D finite-volume meshes"
        ):
            solution["flux"]

    def test_add_solutions_different_models(self):
        # Set up first solution
        t1 = np.linspace(0, 1)
        y1 = np.tile(t1, (20, 1))
        sol1 = pybamm.Solution(t1, y1, pybamm.BaseModel(), {"a": 1})
        sol1.solve_time = 1.5
        sol1.integration_time = 0.3

        # Set up second solution
        t2 = np.linspace(1, 2)
        y2 = np.tile(t2, (10, 1))
        sol2 = pybamm.Solution(t2, y2, pybamm.BaseModel(), {"a": 2})
        sol2.solve_time = 1
        sol2.integration_time = 0.5
        sol_sum = sol1 + sol2

        # Test
        np.testing.assert_array_equal(sol_sum.t, np.concatenate([t1, t2[1:]]))
        with (
            pytest.warns(DeprecationWarning),
            pytest.raises(
                pybamm.SolverError,
                match=r"The solution is made up from different models",
            ),
        ):
            sol_sum.y

    def test_add_solutions_with_computed_variables(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: 1 * v}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 1}
        model.variables = {"2u": 2 * u}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        # Set up first solution
        t1 = np.linspace(0, 1, 50)
        solver = pybamm.IDAKLUSolver(output_variables=["2u"])

        sol1 = solver.solve(model, t1)

        # second solution
        t2 = np.linspace(2, 3, 50)
        sol2 = solver.solve(model, t2)

        sol_sum = sol1 + sol2

        # check varaibles concat appropriately
        assert sol_sum["2u"].data[0] == sol1["2u"].data[0]
        assert sol_sum["2u"].data[-1] == sol2["2u"].data[-1]
        # Check functions still work
        sol_sum["2u"].unroll()
        # check solution still tagged as 'variables_returned'
        assert sol_sum.variables_returned is True

    @pytest.mark.parametrize("join", ["add", "from_sub_solutions"])
    def test_join_computed_variables_at_shared_boundaries(self, join):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: pybamm.Scalar(1)}
        model.initial_conditions = {u: 0}
        model.variables = {"2u": 2 * u}
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver(output_variables=["2u"])
        # Each segment starts at the time the previous one ends, from u = 0
        segments = [
            solver.solve(model, [t0, t0 + 1], t_interp=np.array([t0, t0 + 0.5, t0 + 1]))
            for t0 in range(3)
        ]

        if join == "add":
            joined = segments[0] + segments[1] + segments[2]
        else:
            joined = pybamm.Solution.from_sub_solutions(segments)

        t = np.linspace(0, 3, 7)
        # The join keeps the earlier segment's sample at each shared time
        expected = 2 * (t - np.array([0, 0, 0, 1, 1, 2, 2]))
        np.testing.assert_array_equal(joined.t, t)
        np.testing.assert_allclose(joined["2u"].entries, expected, atol=1e-6)
        np.testing.assert_allclose(joined["2u"](t), expected, atol=1e-6)

    def test_copy(self):
        # Set up first solution
        t1 = [np.linspace(0, 1), np.linspace(1, 2, 5)]
        # make sure the second solution is not exactly the same as the first
        t1[1][0] = np.nextafter(t1[1][0], np.inf)

        y1 = [np.tile(t1[0], (20, 1)), np.tile(t1[1], (20, 1))]
        sol1 = pybamm.Solution(t1, y1, pybamm.BaseModel(), [{"a": 1}, {"a": 2}])

        sol1.set_up_time = 0.5
        sol1.solve_time = 1.5
        sol1.integration_time = 0.3

        sol_copy = sol1.copy()
        assert sol_copy.all_ts == sol1.all_ts
        for ys_copy, ys1 in zip(sol_copy.all_ys, sol1.all_ys, strict=False):
            np.testing.assert_array_equal(ys_copy, ys1)
        assert sol_copy.all_inputs == sol1.all_inputs
        assert sol_copy.all_inputs_stacked is sol1.all_inputs_stacked
        assert sol_copy.all_inputs_casadi is sol1.all_inputs_casadi
        assert sol_copy.set_up_time == sol1.set_up_time
        assert sol_copy.solve_time == sol1.solve_time
        assert sol_copy.integration_time == sol1.integration_time

    def test_states_are_deprecated(self):
        t = np.linspace(0, 1)
        y = np.tile(t, (2, 1))
        solution = pybamm.Solution(t, y, pybamm.BaseModel(), {}, all_yps=2 * y)
        with pytest.warns(
            DeprecationWarning,
            match=r"`Solution\.y` is deprecated and will be removed in 27\.2",
        ):
            np.testing.assert_array_equal(solution.y, y)
        with pytest.warns(
            DeprecationWarning,
            match=r"`Solution\.yp` is deprecated and will be removed in 27\.2",
        ):
            np.testing.assert_array_equal(solution.yp, 2 * y)

    def test_t_additive(self):
        model = pybamm.BaseModel()
        t1, t2, t3 = np.linspace(0, 1), np.linspace(1, 2), np.linspace(2, 3)
        plain = pybamm.Solution(t1, np.tile(t1, (2, 1)), model, {})
        assert plain.t_additive is None
        np.testing.assert_array_equal(plain.t, t1)
        sol1, sol2, sol3 = (
            pybamm.Solution(t, np.tile(t, (2, 1)), model, {}, t_additive=t_additive)
            for t, t_additive in [
                (t1, np.array([0.25])),
                (t2, None),
                (t3, np.array([2.5])),
            ]
        )
        assert (plain + sol2).t_additive is None
        for joined in [
            sol1 + sol2 + sol3,
            pybamm.Solution.from_sub_solutions([sol1, sol2, sol3]),
        ]:
            np.testing.assert_array_equal(joined.t_additive, [0.25, 2.5])
            # The single-point states hold no added times
            for state in [joined.first_state, joined.last_state]:
                assert state.t_additive is None
                assert state.t.size == 1
        np.testing.assert_array_equal(sol1.copy().t_additive, [0.25])
        np.testing.assert_array_equal(sol1.t, np.union1d(t1, [0.25]))
        np.testing.assert_array_equal(
            pickle.loads(pickle.dumps(sol1)).t_additive, [0.25]
        )

    def test_copy_with_computed_variables(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: 1 * v}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 1}
        model.variables = {"2u": 2 * u}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        # Set up first solution
        t1 = np.linspace(0, 1, 50)
        solver = pybamm.IDAKLUSolver(output_variables=["2u"])

        sol1 = solver.solve(model, t1)

        sol2 = sol1.copy()

        assert (sol1._variables[k] == sol2._variables[k] for k in sol1._variables)
        assert sol2.variables_returned is True

    def test_all_inputs(self):
        t = [np.linspace(0, 1, 10), np.linspace(1, 2, 10)]
        t[1][0] = np.nextafter(t[1][0], np.inf)
        y = [np.tile(t[0], (5, 1)), np.tile(t[1], (5, 1))]
        inputs = [{"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 4.0, "b": 5.0, "c": 6.0}]
        sol = pybamm.Solution(t, y, pybamm.BaseModel(), inputs)

        stacked = sol.all_inputs_stacked
        assert len(stacked) == 2
        for s, inp in zip(stacked, inputs, strict=True):
            assert isinstance(s, np.ndarray)
            # check that it's a vector
            assert s.shape == (len(inp),)
            np.testing.assert_array_equal(s, np.array(list(inp.values())))

        casadi_inputs = sol.all_inputs_casadi
        assert len(casadi_inputs) == 2
        for c, s in zip(casadi_inputs, stacked, strict=True):
            np.testing.assert_array_equal(np.array(c).flatten(), s)

    def test_all_inputs_stacked_mixed_scalar_and_vector(self):
        t = np.linspace(0, 1, 10)
        y = np.tile(t, (5, 1))
        inputs = {"a": 1.0, "b": np.array([2.0, 3.0]), "c": np.array([[4.0]])}
        sol = pybamm.Solution(t, y, pybamm.BaseModel(), inputs)

        (stacked,) = sol.all_inputs_stacked
        np.testing.assert_array_equal(stacked, [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(
            np.array(sol.all_inputs_casadi[0]).flatten(), stacked
        )

        sol = pybamm.Solution(t, y, pybamm.BaseModel(), {})
        (stacked,) = sol.all_inputs_stacked
        assert stacked.shape == (0,)

        # Reading a variable stacks the inputs
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b", expected_size=2)
        model.rhs = {u: a * pybamm.Index(b, 1)}
        model.initial_conditions = {u: 0}
        model.variables = {"u": u}
        pybamm.Discretisation().process_model(model)
        sol = pybamm.IDAKLUSolver().solve(
            model, [0, 1], inputs={"a": 2.0, "b": np.array([3.0, 4.0])}
        )
        np.testing.assert_allclose(sol["u"](t=1.0), 8.0, rtol=1e-6)

    def test_sensitivity_names(self):
        t = np.linspace(0, 1, 10)
        y = np.tile(t, (2, 1))
        sol = pybamm.Solution(t, y, pybamm.BaseModel(), {})
        assert sol.sensitivity_names == []

        sensitivities = {
            "b": np.ones((20, 1)),
            "a": np.ones((20, 2)),
            "all": np.ones((20, 3)),
        }
        sol = pybamm.Solution(
            t,
            y,
            pybamm.BaseModel(),
            {"a": np.array([1.0, 2.0]), "b": 3.0},
            all_sensitivities=sensitivities,
        )
        assert sol.sensitivity_names == ["b", "a"]

    def test_last_state(self):
        # Set up first solution
        t1 = [np.linspace(0, 1), np.linspace(1, 2, 5)]
        t1[1][0] = np.nextafter(t1[1][0], np.inf)
        y1 = [np.tile(t1[0], (20, 1)), np.tile(t1[1], (20, 1))]
        sol1 = pybamm.Solution(t1, y1, pybamm.BaseModel(), [{"a": 1}, {"a": 2}])

        sol1.set_up_time = 0.5
        sol1.solve_time = 1.5
        sol1.integration_time = 0.3

        sol_last_state = sol1.last_state
        assert sol_last_state.all_ts[0] == 2
        np.testing.assert_array_equal(sol_last_state.all_ys[0], 2)
        assert sol_last_state.all_inputs == sol1.all_inputs[-1:]
        assert sol_last_state.all_inputs_stacked == sol1.all_inputs_stacked[-1:]
        assert sol_last_state.all_inputs_casadi == sol1.all_inputs_casadi[-1:]
        assert sol_last_state.all_models == sol1.all_models[-1:]
        assert sol_last_state.set_up_time == 0
        assert sol_last_state.solve_time == 0
        assert sol_last_state.integration_time == 0

    @pytest.mark.parametrize("output_variables", [None, ["u"]])
    def test_first_and_last_state_sensitivities(self, output_variables):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        a = pybamm.InputParameter("a")
        model.rhs = {u: a + 0 * u, v: 2 * a + 0 * v}
        model.initial_conditions = {u: a, v: 3 * a}
        model.variables = {"u": u}
        solution = pybamm.IDAKLUSolver(output_variables=output_variables).solve(
            model,
            [0, 1],
            t_interp=np.array([0, 0.5, 1]),
            inputs={"a": 1.0},
            calculate_sensitivities=True,
        )

        # u = a (1 + t) and v = a (3 + 2 t), both states even when only u is output
        for state, expected in [
            (solution.first_state, [1, 3]),
            (solution.last_state, [2, 5]),
        ]:
            np.testing.assert_allclose(
                state.sensitivities["a"][:, 0], expected, atol=1e-6
            )
            np.testing.assert_allclose(
                state.sensitivities["all"][:, 0], expected, atol=1e-6
            )

    def test_first_and_last_state_of_output_variables_solve(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        a = pybamm.InputParameter("a")
        model.rhs = {u: a + 0 * u, v: 2 * a + 0 * v}
        model.initial_conditions = {u: a, v: 3 * a}
        model.variables = {"u": u}
        solver = pybamm.IDAKLUSolver(output_variables=["u"])
        first, later = (
            solver.solve(
                model,
                [t0, t0 + 1],
                inputs={"a": a_value},
                calculate_sensitivities=True,
            )
            for t0, a_value in [(0, 1.0), (1, 2.0)]
        )

        # Re-solving must not change first's initial state or put sensitivities in it
        for solution in (
            first,
            first.copy(),
            first + later,
            pybamm.Solution.from_sub_solutions([first, later]),
        ):
            np.testing.assert_allclose(
                solution.first_state.all_ys[0], [[1], [3]], rtol=1e-12
            )
            # u = a (1 + t - t0) and v = a (3 + 2 (t - t0)) in each solve
            np.testing.assert_allclose(
                solution.first_state.sensitivities["a"], [[1], [3]], rtol=1e-6
            )
            np.testing.assert_allclose(
                solution.last_state.sensitivities["a"], [[2], [5]], rtol=1e-6
            )

    def test_first_state_of_output_variables_solve_is_consistent(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -u}
        model.algebraic = {v: v - 2 * u}
        # Consistent initialization corrects this guess for v to 2 u
        model.initial_conditions = {u: 1, v: 0}
        model.variables = {"u": u}
        full_solution, solution = (
            pybamm.IDAKLUSolver(output_variables=output_variables).solve(model, [0, 1])
            for output_variables in (None, ["u"])
        )

        np.testing.assert_allclose(
            solution.first_state.all_ys[0], [[1], [2]], rtol=1e-6
        )
        np.testing.assert_allclose(
            solution.first_state.all_ys[0],
            full_solution.first_state.all_ys[0],
            rtol=1e-6,
        )

    def test_first_last_state_empty_y(self):
        # check that first and last state work when y is empty
        # due to only variables being returned (required for experiments)
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: 1 * v}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 1}
        model.variables = {"2u": 2 * u, "4u": 4 * u}
        model._summary_variables = {"4u": model.variables["4u"]}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        # Set up first solution
        t1 = np.linspace(0, 1, 50)
        solver = pybamm.IDAKLUSolver(output_variables=["2u"])

        sol1 = solver.solve(model, t1)

        np.testing.assert_array_equal(
            sol1.first_state.all_ys[0], np.array([[0.0], [1.0]])
        )
        # check summay variables not in the solve can be evaluated at the final timestep
        # via 'last_state
        np.testing.assert_allclose(
            sol1.last_state["4u"].entries, np.array([4.0]), rtol=1e-7, atol=1e-6
        )

    def test_cycles(self):
        model = pybamm.lithium_ion.SPM()
        experiment = pybamm.Experiment(
            [
                ("Discharge at C/20 for 0.5 hours", "Charge at C/20 for 15 minutes"),
                ("Discharge at C/20 for 0.5 hours", "Charge at C/20 for 15 minutes"),
            ]
        )
        sim = pybamm.Simulation(model, experiment=experiment)
        sol = sim.solve()
        assert len(sol.cycles) == 2
        len_cycle_1 = len(sol.cycles[0].t)

        assert isinstance(sol.cycles[0], pybamm.Solution)
        np.testing.assert_array_equal(sol.cycles[0].t, sol.t[:len_cycle_1])
        np.testing.assert_array_equal(
            concatenated_states(sol.cycles[0].all_ys),
            concatenated_states(sol.all_ys)[:, :len_cycle_1],
        )

        assert isinstance(sol.cycles[1], pybamm.Solution)
        np.testing.assert_array_equal(sol.cycles[1].t, sol.t[len_cycle_1:])
        np.testing.assert_allclose(
            concatenated_states(sol.cycles[1].all_ys),
            concatenated_states(sol.all_ys)[:, len_cycle_1:],
        )

    def test_solutions_reject_undefined_attributes(self):
        # An experiment keeps several solutions per step, so none carries a __dict__
        t = np.linspace(0, 1)
        solution = pybamm.Solution(t, np.tile(t, (2, 1)), pybamm.BaseModel(), {})
        eis_solution = pybamm.EISSolution(np.array([1.0]), np.array([1 + 1j]))
        for sol in (solution, solution.first_state, eis_solution):
            assert not hasattr(sol, "__dict__")
            with pytest.raises(AttributeError, match=r"label"):
                sol.label = "extra"

    @pytest.mark.skipif(
        sys.version_info < (3, 13), reason="__static_attributes__ is new in 3.13"
    )
    def test_attributes_set_by_methods_are_slots(self):
        # An attribute a method sets without a slot raises AttributeError, which
        # a rarely run path could otherwise hide
        classes = pybamm.Solution.__mro__[:-1]
        slots = {name for cls in classes for name in cls.__slots__}
        properties = {
            name
            for cls in classes
            for name, value in vars(cls).items()
            if isinstance(value, property)
        }
        for cls in classes:
            assert set(cls.__static_attributes__) <= slots | properties

    def test_pickle_keeps_slots(self):
        t = np.linspace(0, 1)
        solution = pybamm.Solution(t, np.tile(t, (2, 1)), pybamm.BaseModel(), {})
        first_state = solution.first_state
        loaded = pickle.loads(pickle.dumps(solution))
        np.testing.assert_array_equal(loaded.t, t)
        np.testing.assert_array_equal(
            loaded.first_state.all_ys[0], first_state.all_ys[0]
        )

    def test_total_time(self):
        sol = pybamm.Solution(np.array([0]), np.array([[1, 2]]), pybamm.BaseModel(), {})
        sol.set_up_time = 0.5
        sol.solve_time = 1.2
        assert sol.total_time == 1.7

    def test_getitem(self):
        model = pybamm.BaseModel()
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables["c"] = c
        model.variables["2c"] = 2 * c

        solution = pybamm.ScipySolver().solve(model, np.linspace(0, 1))

        # test create a new processed variable
        c_sol = solution["c"]
        assert isinstance(c_sol, pybamm.ProcessedVariable)
        np.testing.assert_array_equal(c_sol.entries, c_sol(solution.t))

        # test call an already created variable
        solution.update("2c")
        twoc_sol = solution["2c"]
        assert isinstance(twoc_sol, pybamm.ProcessedVariable)
        np.testing.assert_array_equal(twoc_sol.entries, twoc_sol(solution.t))
        np.testing.assert_array_equal(twoc_sol.entries, 2 * c_sol.entries)

    def test_plot(self):
        model = pybamm.BaseModel()
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables["c"] = c
        model.variables["2c"] = 2 * c

        solution = pybamm.ScipySolver().solve(model, np.linspace(0, 1))

        solution.plot(["c", "2c"], show_plot=False)

    @pytest.mark.parametrize("to_format", ["pickle", "matlab", "csv", "json"])
    @pytest.mark.parametrize(
        "short_names, colliding",
        [
            ({"c": "value", "2c": "value"}, ("c", "2c")),
            ({"2c": "c"}, ("c", "2c")),
        ],
    )
    def test_save_data_name_collision(
        self, tmp_path, to_format, short_names, colliding
    ):
        model = pybamm.BaseModel()
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables = {"c": c, "2c": 2 * c}
        solution = pybamm.IDAKLUSolver().solve(model, np.linspace(0, 1))

        filename = tmp_path / "collision"
        match = (
            rf"Output name '\w+' is used by both '{colliding[0]}' and '{colliding[1]}'"
        )
        with pytest.raises(ValueError, match=match):
            solution.save_data(
                filename,
                variables=["c", "2c"],
                to_format=to_format,
                short_names=short_names,
            )
        assert not filename.exists()

    def test_save(self, tmp_path):
        test_stub = tmp_path / "test"

        model = pybamm.BaseModel()
        # create both 1D and 2D variables
        c = pybamm.Variable("c")
        d = pybamm.Variable("d", domain="negative electrode")
        model.rhs = {c: -c, d: 1}
        model.initial_conditions = {c: 1, d: 2}
        model.variables = {"c": c, "d": d, "2c": 2 * c, "c + d": c + d}

        disc = get_discretisation_for_testing()
        disc.process_model(model)
        solution = pybamm.ScipySolver().solve(model, np.linspace(0, 1))

        # test save data
        with pytest.raises(ValueError):
            solution.save_data(f"{test_stub}.pickle")

        # set variables first then save
        solution.update(["c", "d"])
        with pytest.raises(ValueError, match=r"pickle"):
            solution.save_data(to_format="pickle")
        solution.save_data(f"{test_stub}.pickle")

        data_load = pybamm.load(f"{test_stub}.pickle")
        np.testing.assert_array_equal(solution.data["c"], data_load["c"])
        np.testing.assert_array_equal(solution.data["d"], data_load["d"])

        # to matlab
        solution.save_data(f"{test_stub}.mat", to_format="matlab")
        data_load = loadmat(f"{test_stub}.mat")
        np.testing.assert_array_equal(solution.data["c"], data_load["c"].flatten())
        np.testing.assert_array_equal(solution.data["d"], data_load["d"])

        with pytest.raises(ValueError, match=r"matlab"):
            solution.save_data(to_format="matlab")

        # to matlab with bad variables name fails
        solution.update(["c + d"])
        with pytest.raises(ValueError, match=r"Invalid character"):
            solution.save_data(f"{test_stub}.mat", to_format="matlab")
        # Works if providing alternative name
        solution.save_data(
            f"{test_stub}.mat",
            to_format="matlab",
            short_names={"c + d": "c_plus_d"},
        )
        data_load = loadmat(f"{test_stub}.mat")
        np.testing.assert_array_equal(solution.data["c + d"], data_load["c_plus_d"])

        # to csv
        with pytest.raises(ValueError, match=r"only 0D variables can be saved to csv"):
            solution.save_data(f"{test_stub}.csv", to_format="csv")
        # only save "c" and "2c"
        solution.save_data(f"{test_stub}.csv", ["c", "2c"], to_format="csv")
        csv_str = solution.save_data(variables=["c", "2c"], to_format="csv")

        # check string is the same as the file
        with open(f"{test_stub}.csv") as f:
            # need to strip \r chars for windows
            assert csv_str.replace("\r", "") == f.read()

        # read csv
        with open(f"{test_stub}.csv") as f:
            assert f.readline().rstrip() == "c,2c"
        csv_data = np.loadtxt(f"{test_stub}.csv", delimiter=",", skiprows=1)
        np.testing.assert_allclose(
            csv_data[:, 0], solution.data["c"], rtol=1e-7, atol=1e-6
        )
        np.testing.assert_allclose(
            csv_data[:, 1], solution.data["2c"], rtol=1e-7, atol=1e-6
        )

        # to json
        solution.save_data(f"{test_stub}.json", to_format="json")
        json_str = solution.save_data(to_format="json")

        # check string is the same as the file
        with open(f"{test_stub}.json") as f:
            # need to strip \r chars for windows
            assert json_str.replace("\r", "") == f.read()

        # check if string has the right values
        json_data = json.loads(json_str)
        np.testing.assert_allclose(
            json_data["c"], solution.data["c"], rtol=1e-7, atol=1e-6
        )
        np.testing.assert_allclose(
            json_data["d"], solution.data["d"], rtol=1e-7, atol=1e-6
        )

        # raise error if format is unknown
        with pytest.raises(ValueError, match=r"format 'wrong_format' not recognised"):
            solution.save_data(f"{test_stub}.csv", to_format="wrong_format")

        # test save whole solution
        solution.save(f"{test_stub}.pickle")
        solution_load = pybamm.load(f"{test_stub}.pickle")
        assert solution.all_models[0].name == solution_load.all_models[0].name
        np.testing.assert_array_equal(solution["c"].entries, solution_load["c"].entries)
        np.testing.assert_array_equal(solution["d"].entries, solution_load["d"].entries)

    def test_write_csv_format(self, tmp_path):
        data = {
            "Time [s]": np.array([0.0, 1e-7, 1e16]),
            "a,b": np.array([np.nan, -0.0, np.inf]),
            'say "hi"': np.array([1, 2, 3]),
            "Cycle": np.float64(1.0),
            "Z": np.array([1 + 2j, np.nan, 2 - 0.5j]),
            "single": np.array([0.1, 0.25, 1 / 3], dtype=np.float32),
        }
        expected = os.linesep.join(
            [
                'Time [s],"a,b","say ""hi""",Cycle,Z,single',
                "0.0,,1,1.0,(1+2j),0.1",
                "1e-07,-0.0,2,1.0,,0.25",
                "1e+16,inf,3,1.0,(2-0.5j),0.33333334",
                "",
            ]
        )
        assert _write_csv(data) == expected
        path = tmp_path / "data.csv"
        assert _write_csv(data, str(path)) is None
        assert path.read_bytes() == expected.encode()

        # a lone empty field is quoted, so its row is not blank
        assert _write_csv({"a": np.array([np.nan])}) == os.linesep.join(["a", '""', ""])
        assert _write_csv({}) == os.linesep

        with pytest.raises(ValueError, match=r"same length"):
            _write_csv({"a": np.arange(2.0), "b": np.arange(3.0)})
        with pytest.raises(ValueError, match=r"1-dimensional"):
            _write_csv({"a": np.ones((2, 2))})
        with pytest.raises(ValueError, match=r"not a scalar"):
            _write_csv({"a": 1.0})

    @pytest.mark.parametrize(
        ("suffix", "opener"),
        [
            (".csv", open),
            (".csv.gz", gzip.open),
            (".csv.bz2", bz2.open),
            (".csv.xz", lzma.open),
        ],
    )
    def test_write_csv_compresses_by_extension(self, tmp_path, suffix, opener):
        data = {"a": np.array([1.0, 2.0])}
        path = tmp_path / f"data{suffix}"
        _write_csv(data, path)
        with opener(path, "rt", newline="", encoding="utf-8") as file:
            assert file.read() == _write_csv(data)

    @pytest.mark.parametrize("suffix", [".csv.zip", ".csv.ZST", ".tar", ".tar.gz"])
    def test_write_csv_rejects_other_compressions(self, tmp_path, suffix):
        path = tmp_path / f"data{suffix}"
        with pytest.raises(ValueError, match=r"compressed only as \.gz, \.bz2 or \.xz"):
            _write_csv({"a": np.array([1.0])}, path)
        assert not path.exists()

    @pytest.mark.parametrize("chunk_cells", [1, 7, 12])
    def test_write_csv_in_chunks(self, monkeypatch, chunk_cells):
        data = {
            "a": np.array([np.nan, 1.0, 2.5, -0.0, 1e16]),
            "Cycle": np.float64(1.0),
            "n": np.arange(5),
        }
        in_one_chunk = _write_csv(data)
        # With 3 columns: 1, 2 and 4 rows a chunk
        monkeypatch.setattr("pybamm.solvers.solution._CSV_CHUNK_CELLS", chunk_cells)
        assert _write_csv(data) == in_one_chunk

    def test_write_csv_to_a_text_file_and_object_columns(self):
        # None in an object column is missing, like NaN
        data = {"a": np.array([1.5, None, "x,y"], dtype=object)}
        buffer = io.StringIO()
        assert _write_csv(data, buffer) is None
        assert buffer.getvalue() == os.linesep.join(["a", "1.5", '""', '"x,y"', ""])

    def test_write_csv_to_a_binary_file(self, tmp_path):
        data = {"Voltage [V]": np.array([4.2, 3.0]), "µ": np.array([1.0, 2.0])}
        expected = _write_csv(data).encode("utf-8")
        buffer = io.BytesIO()
        assert _write_csv(data, buffer) is None
        # getvalue fails on a closed buffer, so this also checks it stays open
        assert buffer.getvalue() == expected

        # Not an io class, so binary by its mode
        with tempfile.NamedTemporaryFile(dir=tmp_path) as file:
            _write_csv(data, file)
            file.seek(0)
            assert file.read() == expected

    def test_write_csv_to_a_binary_file_raises_the_first_error(self):
        class UnwritableField:
            def __str__(self):
                raise RuntimeError("cannot write this field")

        class UnflushableFile(io.BytesIO):
            def flush(self):
                raise OSError("cannot flush")

        data = {"x": np.array([1.0, UnwritableField()], dtype=object)}
        file = UnflushableFile()
        with pytest.raises(RuntimeError, match="cannot write this field"):
            _write_csv(data, file)
        # Nothing left holding the file closes it later
        gc.collect()
        assert not file.closed

    def test_get_data_cycles_steps(self):
        model = pybamm.BaseModel()
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables["c"] = c

        solver = pybamm.IDAKLUSolver()
        sol1 = solver.solve(model, np.linspace(0, 1))
        sol2 = solver.solve(model, np.linspace(1, 2))
        sol3 = solver.solve(model, np.linspace(2, 3))
        sol4 = solver.solve(model, np.linspace(3.1, 4))
        sol5 = solver.solve(model, np.linspace(4.1, 5))

        sola = sol1 + sol2  # duplicate time point at 1 dropped from sol2
        solb = sol3 + sol4  # no duplicate time point between sol3 and sol4
        # duplicate time point at 2 dropped from solb, no duplicate time point between solb and sol5
        sol = sola + solb + sol5
        sol.cycles = [sola, solb, sol5]
        sol.cycles[0].steps = [sol1, sol2]
        sol.cycles[1].steps = [sol3, sol4]
        sol.cycles[2].steps = [sol5]

        data = sol.get_data_dict("c")
        assert len(data["Step"]) == len(data["Cycle"]) == len(data["c"])
        np.testing.assert_array_equal(
            data["Cycle"],
            np.concatenate(
                [
                    np.zeros(len(sola.t)),
                    np.ones(len(solb.t) - 1),  # duplicate time point at 2
                    2 * np.ones(len(sol5.t)),
                ]
            ),
        )
        np.testing.assert_array_equal(
            data["Step"],
            np.concatenate(
                [
                    np.zeros(len(sol1.t)),
                    np.ones(len(sol2.t) - 1),  # duplicate time point at 1
                    np.zeros(len(sol3.t) - 1),  # duplicate time point at 2
                    np.ones(len(sol4.t)),
                    np.zeros(len(sol5.t)),
                ]
            ),
        )

        # test that the data can be saved to csv and read back in correctly
        csv_str = sol.save_data(variables=["c"], to_format="csv")
        csv_data = np.genfromtxt(io.StringIO(csv_str), delimiter=",", names=True)
        np.testing.assert_array_equal(csv_data["Cycle"], data["Cycle"])
        np.testing.assert_array_equal(csv_data["Step"], data["Step"])
        np.testing.assert_allclose(csv_data["c"], data["c"], rtol=1e-7, atol=1e-6)

    def test_pickle_first_states_across_processes(self, tmp_path):
        # Regression test for #5444: a Solution pickled in one process and
        # unpickled in another (different PYTHONHASHSEED) must still allow
        # access to variables in `all_first_states`. The bug was that
        # Symbol._id is computed via hash() of strings, which is randomised
        # per process; after unpickle the cached _id was inconsistent with
        # the current process's hash, breaking Discretisation.y_slices
        # lookups for any variable not already cached in
        # model._variables_processed.
        pkl = tmp_path / "sol.pkl"
        # repr() so Windows backslashes survive being parsed as a Python literal
        pkl_literal = repr(str(pkl))
        observe = (
            'v = src.all_first_states[0]["Discharge capacity [A.h]"]\n'
            'print("DATA", repr(v.data.tolist()))\n'
        )
        save_code = (
            "import pybamm\n"
            "sim = pybamm.Simulation(\n"
            "    pybamm.lithium_ion.SPM(),\n"
            "    experiment=pybamm.Experiment(\n"
            '        ["Discharge at 1C for 1 minute", "Rest for 1 minute"]\n'
            "    ),\n"
            ")\n"
            "sim.solve()\n"
            f"sim.solution.save({pkl_literal})\n"
            "src = sim.solution\n" + observe
        )
        load_code = f"import pybamm\nsrc = pybamm.load({pkl_literal})\n" + observe
        save_result = subprocess.run(
            [sys.executable, "-c", save_code],
            check=True,
            capture_output=True,
            text=True,
        )
        load_result = subprocess.run(
            [sys.executable, "-c", load_code],
            check=True,
            capture_output=True,
            text=True,
        )
        # The variable resolves identically in the saving process and in a
        # fresh process loading the pickle.
        assert "DATA" in save_result.stdout
        assert save_result.stdout == load_result.stdout

    def test_load_solution_pickled_before_variable_observers(self):
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=pybamm.Experiment(
                ["Discharge at 1C for 1 minute", "Rest for 1 minute"]
            ),
        )
        solution = sim.solve(calc_esoh=False)
        t = np.linspace(0, 120, 7)
        solution["Voltage [V]"].entries

        loaded = _round_trip_before_variable_observers(solution)

        np.testing.assert_allclose(
            loaded["Voltage [V]"](t), solution["Voltage [V]"](t), rtol=1e-12
        )
        np.testing.assert_allclose(
            loaded["Current [A]"](t), solution["Current [A]"](t), rtol=1e-12
        )
        np.testing.assert_allclose(
            loaded.first_state["Voltage [V]"].entries,
            solution.first_state["Voltage [V]"].entries,
        )
        joined = loaded.sub_solutions[0] + loaded.sub_solutions[1]
        np.testing.assert_allclose(
            joined["Voltage [V]"](t), solution["Voltage [V]"](t), rtol=1e-12
        )
        summary = solution.summary_variables.get_summary_variables()
        loaded_summary = loaded.summary_variables.get_summary_variables()
        assert loaded_summary.keys() == summary.keys()
        for name, value in summary.items():
            np.testing.assert_allclose(loaded_summary[name], value, rtol=1e-12)

    def test_load_processed_variable_pickled_before_observers(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.update({"Current function [A]": "[input]"})
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), parameter_values=parameter_values
        )
        solution = sim.solve(
            [0, 600],
            inputs={"Current function [A]": 1.0},
            calculate_sensitivities=True,
        )
        voltage = solution["Voltage [V]"]
        t = np.linspace(0, 600, 7)

        loaded = _round_trip_before_variable_observers(voltage)

        assert "base_variables_casadi" not in loaded.__dict__
        np.testing.assert_allclose(loaded(t), voltage(t), rtol=1e-12)
        np.testing.assert_allclose(
            loaded.sensitivities["Current function [A]"],
            voltage.sensitivities["Current function [A]"],
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            loaded.as_computed().entries, voltage.entries, rtol=1e-12
        )

    def test_update_rebuilds_every_listed_variable(self):
        model = pybamm.BaseModel()
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables = {"c": c, "2c": 2 * c}
        solution = pybamm.IDAKLUSolver().solve(model, [0, 1])
        built = solution["c"]

        solution.update(["c", "2c"])

        assert solution["c"] is not built
        np.testing.assert_allclose(solution["c"].entries, built.entries)
        assert "2c" in solution._variables

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_update_stores_nothing_when_a_listed_variable_fails(
        self, convert_to_format
    ):
        model = pybamm.BaseModel()
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables = {"c": c, "2c": 2 * c}
        model.convert_to_format = convert_to_format
        solution = pybamm.IDAKLUSolver().solve(model, [0, 1])
        built = solution["c"]

        with pytest.raises(KeyError, match=r"missing"):
            solution.update(["c", "2c", "missing"])

        assert solution._variables["c"] is built
        assert "2c" not in solution._variables

    def test_solution_save_load_rust_backend(self, tmp_path):
        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = "rust"
        sim = pybamm.Simulation(model, solver=pybamm.IDAKLUSolver())
        sol = sim.solve([0, 3600])
        expected = sol["Voltage [V]"].data
        path = tmp_path / "sol.pkl"
        sol.save(str(path))
        loaded = pybamm.load(str(path))
        np.testing.assert_allclose(loaded["Voltage [V]"].data, expected)

    def test_solution_evals_with_inputs(self):
        model = pybamm.lithium_ion.SPM()
        geometry = model.default_geometry
        param = model.default_parameter_values
        param.update({"Negative electrode conductivity [S.m-1]": "[input]"})
        var_pts = {"x_n": 5, "x_s": 5, "x_p": 5, "r_n": 10, "r_p": 10}
        spatial_methods = model.default_spatial_methods
        solver = model.default_solver
        sim = pybamm.Simulation(
            model=model,
            geometry=geometry,
            parameter_values=param,
            var_pts=var_pts,
            spatial_methods=spatial_methods,
            solver=solver,
        )
        inputs = {"Negative electrode conductivity [S.m-1]": 0.1}
        sim.solve(t_eval=[0, 10], t_interp=np.linspace(0, 10, 10), inputs=inputs)
        time = sim.solution["Time [h]"](sim.solution.t)
        assert len(time) == 10

    def test_discrete_data_sum_errors(self):
        data_times = np.array([0.0, 1.0])
        data_values = np.array([1.0, 2.0])
        data = pybamm.DiscreteTimeData(data_times, data_values, "test_data")
        dts = pybamm.DiscreteTimeSum(data)

        model = pybamm.BaseModel(name="test_model2")
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables["dts"] = pybamm.t * dts
        solver = pybamm.IDAKLUSolver()
        with pytest.raises(
            ValueError,
            match=r"time or state vector nodes should only appear within the time integral node",
        ):
            solver.solve(model, t_eval=[0, 0.1])["dts"]

        model = pybamm.BaseModel(name="test_model2")
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables["dts"] = dts * dts
        solver = pybamm.IDAKLUSolver()
        with pytest.raises(
            ValueError,
            match=r"More than one time integral node found",
        ):
            solver.solve(model, t_eval=[0, 0.1])["dts"]

        data2 = pybamm.DiscreteTimeData(data_times, np.array([3.0, 4.0]), "test_data2")
        dts2 = pybamm.DiscreteTimeSum(data2)
        model = pybamm.BaseModel(name="test_model2")
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables["dts"] = dts * dts2
        solver = pybamm.IDAKLUSolver()
        with pytest.raises(
            ValueError,
            match=r"More than one time integral node found",
        ):
            solver.solve(model, t_eval=[0, 0.1])["dts"]

    def test_from_pybamm_var_no_integral_shared_subtree(self, monkeypatch):
        original_pre_order = pybamm.Symbol.pre_order
        yielded_nodes = []

        def recording_pre_order(self, unique=False):
            for node in original_pre_order(self, unique=unique):
                yielded_nodes.append(node)
                yield node

        c = pybamm.Variable("c")
        shared = c * c
        var = shared + shared

        monkeypatch.setattr(pybamm.Symbol, "pre_order", recording_pre_order)

        assert (
            pybamm.ProcessedVariableTimeIntegral.from_pybamm_var(var, nstates=1) is None
        )
        assert len(yielded_nodes) == 3
        assert len({id(node) for node in yielded_nodes}) == len(yielded_nodes)

    _solver_classes = [
        (pybamm.CasadiSolver, False, False),
        (pybamm.IDAKLUSolver, False, False),
        (pybamm.CasadiSolver, True, False),
        (pybamm.IDAKLUSolver, True, False),
        (pybamm.IDAKLUSolver, False, True),
        (pybamm.IDAKLUSolver, True, True),
    ]

    @pytest.mark.parametrize(
        "solver_class,use_post_sum,use_output_var", _solver_classes
    )
    def test_discrete_data_sum(self, solver_class, use_post_sum, use_output_var):
        model = pybamm.BaseModel(name="test_model")
        c = pybamm.Variable("c")
        model.rhs = {c: -2 * c}
        model.initial_conditions = {c: 1}
        model.variables["c"] = c

        data_times = np.linspace(0, 1, 10)
        if solver_class == pybamm.IDAKLUSolver:
            t_eval = [data_times[0], data_times[-1]]
            t_interp = data_times
        else:
            t_eval = data_times
            t_interp = None
        solver = solver_class()
        data_values = solver.solve(model, t_eval=t_eval, t_interp=t_interp)["c"].entries

        data = pybamm.DiscreteTimeData(data_times, data_values, "test_data")
        if use_post_sum:
            data_comparison = (pybamm.DiscreteTimeSum((c - data) ** 2)) ** 0.5
        else:
            data_comparison = pybamm.DiscreteTimeSum((c - data) ** 2)

        model = pybamm.BaseModel(name="test_model2")
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")
        c2 = pybamm.Variable("c2")
        model.rhs = {c: b * -a * c, c2: -2 * c2}
        model.initial_conditions = {c: 1, c2: 1}
        model.variables["data_comparison"] = data_comparison
        model.variables["data"] = data
        model.variables["c"] = c

        if use_output_var:
            output_variables = ["data_comparison", "c", "data"]
            solver = solver_class(output_variables=output_variables)
        else:
            solver = solver_class()
        range = [0.5, 1.0, 2.0]
        range2 = np.ones(3)
        for a, b in zip(range, range2, strict=False):
            sol = solver.solve(
                model, t_eval=t_eval, t_interp=t_interp, inputs={"a": a, "b": b}
            )
            y_sol = np.exp(b * -a * data_times)
            if use_post_sum:
                expected = np.sqrt(np.sum((y_sol - data_values) ** 2))
            else:
                expected = np.sum((y_sol - data_values) ** 2)
            np.testing.assert_allclose(
                sol["data_comparison"](), expected, rtol=1e-3, atol=1e-2
            )
            assert isinstance(sol["data_comparison"].data, np.ndarray)
            assert sol["data_comparison"].data.shape == (1,)

            # sensitivity calculation only supported for IDAKLUSolver
            if solver_class == pybamm.IDAKLUSolver:
                sol = solver.solve(
                    model,
                    t_eval=t_eval,
                    t_interp=t_interp,
                    inputs={"a": a, "b": b},
                    calculate_sensitivities=True,
                )
                y_sol = np.exp(b * -a * data_times)
                dy_sol_da = -data_times * y_sol
                if use_post_sum:
                    # expected is the square root of the sum
                    expected_sens = np.sum(2 * (y_sol - data_values) * dy_sol_da) / (
                        2 * expected
                    )
                else:
                    expected_sens = np.sum(2 * (y_sol - data_values) * dy_sol_da)

                np.testing.assert_allclose(
                    sol["data"].sensitivities["a"].flatten(),
                    np.zeros_like(data_times),
                    rtol=1e-3,
                    atol=1e-2,
                )
                np.testing.assert_allclose(
                    sol["c"].data,
                    y_sol,
                    rtol=1e-3,
                    atol=1e-2,
                )
                np.testing.assert_allclose(
                    sol["c"].sensitivities["a"].flatten(),
                    dy_sol_da,
                    rtol=1e-3,
                    atol=1e-2,
                )
                # At a = 2 the model reproduces the data, and the square root of a
                # zero sum has no derivative
                if not (use_post_sum and a == 2.0):
                    np.testing.assert_allclose(
                        sol["data_comparison"].sensitivities["a"],
                        expected_sens,
                        rtol=1e-3,
                        atol=1e-2,
                    )
                assert isinstance(sol["data_comparison"].sensitivities["a"], np.ndarray)
                assert sol["data_comparison"].sensitivities["a"].shape == (1,)

                # Without t_interp only a full-state value reaches the data times
                if use_output_var:
                    with pytest.raises(
                        pybamm.SolverError, match=r"are not solution times"
                    ):
                        solver.solve(
                            model,
                            t_eval=t_eval,
                            inputs={"a": a, "b": b},
                            calculate_sensitivities=True,
                        )
                else:
                    sol = solver.solve(
                        model,
                        t_eval=t_eval,
                        inputs={"a": a, "b": b},
                        calculate_sensitivities=True,
                    )
                    np.testing.assert_allclose(
                        sol["data_comparison"](), expected, rtol=1e-3, atol=1e-2
                    )
                    with pytest.raises(
                        pybamm.SolverError, match=r"are not solution times"
                    ):
                        sol["data_comparison"].sensitivities

    @pytest.mark.parametrize(
        "solver_class,use_post_sum,use_output_var", _solver_classes
    )
    def test_explicit_time_integral(self, solver_class, use_post_sum, use_output_var):
        times = np.linspace(0, 1, 10)
        c = pybamm.Variable("c")
        if solver_class == pybamm.IDAKLUSolver:
            t_eval = [times[0], times[-1]]
            t_interp = times
        else:
            t_eval = times
            t_interp = None

        if use_post_sum:
            integral = pybamm.ExplicitTimeIntegral(c, 0) ** 2
        else:
            integral = pybamm.ExplicitTimeIntegral(c, 0)

        model = pybamm.BaseModel(name="test_model")
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")
        c2 = pybamm.Variable("c2")
        model.rhs = {c: b * -a * c, c2: -2 * c2}
        model.initial_conditions = {c: 1, c2: 1}
        model.variables["integral"] = integral
        model.variables["c"] = c

        if use_output_var:
            output_variables = ["integral", "c"]
            solver = solver_class(output_variables=output_variables)
        else:
            solver = solver_class()
        range = [0.5, 1.0, 2.0]
        range2 = np.ones(3)
        for a, b in zip(range, range2, strict=False):
            sol = solver.solve(
                model, t_eval=t_eval, t_interp=t_interp, inputs={"a": a, "b": b}
            )
            y_sol = np.exp(b * -a * times)
            integral = -(1.0 / b / a) * (
                np.exp(b * -a * times[-1]) - np.exp(b * -a * times[0])
            )
            expected = integral**2 if use_post_sum else integral
            np.testing.assert_allclose(
                sol["integral"](), expected, rtol=1e-3, atol=1e-2
            )
            assert isinstance(sol["integral"].data, np.ndarray)

            # sensitivity calculation only supported for IDAKLUSolver
            if solver_class == pybamm.IDAKLUSolver:
                sol = solver.solve(
                    model,
                    t_eval=t_eval,
                    t_interp=t_interp,
                    inputs={"a": a, "b": b},
                    calculate_sensitivities=True,
                )
                y_sol = np.exp(b * -a * times)
                dy_sol_da = -b * times * y_sol
                expected_sens = scipy.integrate.trapezoid(dy_sol_da, times)
                if use_post_sum:
                    expected_sens = 2 * integral * expected_sens

                np.testing.assert_allclose(
                    sol["c"].data,
                    y_sol,
                    rtol=1e-3,
                    atol=1e-2,
                )
                np.testing.assert_allclose(
                    sol["c"].sensitivities["a"].flatten(),
                    dy_sol_da,
                    rtol=1e-3,
                    atol=1e-2,
                )
                np.testing.assert_allclose(
                    sol["integral"].sensitivities["a"],
                    expected_sens,
                    rtol=1e-3,
                    atol=1e-2,
                )
                assert isinstance(sol["integral"].sensitivities["a"], np.ndarray)

    def test_explicit_time_integral_integer_initial_condition(self):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        model.rhs = {y: 0 * y}
        model.initial_conditions = {y: 1.0}
        initial_condition = pybamm.Conditional(pybamm.Scalar(5), pybamm.Scalar(1))
        assert type(initial_condition.evaluate()) is int
        model.variables["integral"] = pybamm.ExplicitTimeIntegral(
            pybamm.Scalar(2.0), initial_condition
        )
        sol = pybamm.IDAKLUSolver().solve(model, [0, 1], t_interp=[0.0, 1.0])
        np.testing.assert_allclose(sol["integral"](), [2.0])

    def test_explicit_time_integral_rejects_unsupported_initial_condition(self):
        class BoolSymbol(pybamm.Scalar):
            def _base_evaluate(self, *args, **kwargs):
                return True

        cases = [
            (pybamm.Matrix(csr_matrix([[1.0]])), "csr_matrix"),
            (BoolSymbol(1.0), "bool"),
        ]
        for initial_condition, name in cases:
            integral = pybamm.ExplicitTimeIntegral(
                pybamm.Scalar(1.0), initial_condition
            )
            processed = pybamm.ProcessedVariableTimeIntegral.from_pybamm_var(
                integral, nstates=1
            )
            with pytest.raises(
                TypeError,
                match=rf"must be a number or array, not {name}",
            ):
                processed.initial_condition_value({})

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_explicit_time_integral_initial_condition_sensitivity(
        self, use_output_var, convert_to_format
    ):
        times = np.linspace(0, 1, 10)
        model = pybamm.BaseModel()
        model.convert_to_format = convert_to_format
        c = pybamm.Variable("c")
        a = pybamm.InputParameter("a")
        model.rhs = {c: -a * c}
        model.initial_conditions = {c: 1}
        model.variables["integral"] = pybamm.ExplicitTimeIntegral(c, pybamm.Scalar(5))
        solver = pybamm.IDAKLUSolver(
            output_variables=["integral"] if use_output_var else None
        )

        sol = solver.solve(
            model,
            [0, 1],
            t_interp=times,
            inputs={"a": 1.0},
            calculate_sensitivities=True,
        )

        # The initial condition does not depend on a, so only the integral does
        expected = scipy.integrate.trapezoid(-times * np.exp(-times), times)
        np.testing.assert_allclose(sol["integral"](), [5 + 1 - np.exp(-1)], rtol=1e-3)
        np.testing.assert_allclose(
            sol["integral"].sensitivities["a"], [expected], rtol=1e-3
        )

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    @pytest.mark.parametrize("use_post_sum", [False, True])
    @pytest.mark.parametrize(
        "t_later", [[1, 3], [2, 4]], ids=["shared-boundary", "gap"]
    )
    def test_explicit_time_integral_sensitivity_over_joined_solutions(
        self, t_later, use_post_sum, convert_to_format
    ):
        model = pybamm.BaseModel()
        model.convert_to_format = convert_to_format
        y = pybamm.Variable("y")
        a = pybamm.InputParameter("a")
        model.rhs = {y: 0 * y}
        model.initial_conditions = {y: 1}
        time_integral = pybamm.ExplicitTimeIntegral(a * y, pybamm.Scalar(1))
        model.variables["integral"] = (
            time_integral**2 if use_post_sum else time_integral
        )
        solver = pybamm.IDAKLUSolver()
        first, later = (
            solver.solve(model, t_eval, inputs={"a": 2.0}, calculate_sensitivities=True)
            for t_eval in ([0, 1], t_later)
        )

        joined = (first + later)["integral"]

        # One second plus two seconds of a * y = 2, with initial condition 1.
        value, sensitivity = 7.0, 3.0
        if use_post_sum:
            value, sensitivity = value**2, 2 * value * sensitivity
        for variable in (joined, joined.as_computed()):
            np.testing.assert_allclose(variable(), [value], rtol=1e-6)
            np.testing.assert_allclose(
                variable.sensitivities["a"], [sensitivity], rtol=1e-6
            )

    @pytest.mark.parametrize("outputs", [False, True])
    def test_integral_uses_each_segments_own_boundary_value(self, outputs):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        model.rhs = {y: 0 * y}
        model.initial_conditions = {y: pybamm.InputParameter("y0")}
        model.variables = {"Integral": pybamm.ExplicitTimeIntegral(y**2, 0)}
        solver = pybamm.IDAKLUSolver(output_variables=["Integral"] if outputs else None)
        first, later = (
            solver.solve(
                model,
                times,
                t_interp=np.asarray(times),
                inputs={"y0": y0},
                calculate_sensitivities=True,
            )
            for times, y0 in (([0, 1], 1.0), ([1, 2], 3.0))
        )
        variable = (first + later)["Integral"]

        # Each segment contributes one second of its own constant integrand.
        np.testing.assert_allclose(variable(), [1.0 + 9.0])
        np.testing.assert_allclose(variable.sensitivities["y0"], [2.0 + 6.0])

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    @pytest.mark.parametrize("use_output_var", [False, True])
    @pytest.mark.parametrize("sensitivity_name", ["a", "b"])
    def test_explicit_time_integral_post_sum_sensitivity_to_one_input(
        self, sensitivity_name, use_output_var, convert_to_format
    ):
        model = pybamm.BaseModel()
        model.convert_to_format = convert_to_format
        c = pybamm.Variable("c")
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")
        model.rhs = {c: -a * c}
        model.initial_conditions = {c: 1}
        model.variables["value"] = pybamm.ExplicitTimeIntegral(c, 0) ** 2 * b
        solver = pybamm.IDAKLUSolver(
            output_variables=["value"] if use_output_var else None,
            rtol=1e-8,
            atol=1e-10,
        )
        times = np.linspace(0, 1, 11)

        sol = solver.solve(
            model,
            [0, 1],
            t_interp=times,
            inputs={"a": 1.0, "b": 2.0},
            calculate_sensitivities=[sensitivity_name],
        )

        # value = I^2 b, with I and dI/da the trapezoid rule over the solution times
        integral = scipy.integrate.trapezoid(np.exp(-times), times)
        dintegral_da = scipy.integrate.trapezoid(-times * np.exp(-times), times)
        expected = {
            "a": 2 * integral * 2.0 * dintegral_da,
            "b": integral**2,
        }[sensitivity_name]
        np.testing.assert_allclose(sol["value"].entries, [integral**2 * 2.0], rtol=1e-6)
        sensitivities = sol["value"].sensitivities
        assert sorted(sensitivities) == sorted(["all", sensitivity_name])
        np.testing.assert_allclose(sensitivities["all"], [[expected]], rtol=1e-6)
        np.testing.assert_allclose(
            sensitivities[sensitivity_name], [expected], rtol=1e-6
        )

    @staticmethod
    def _discrete_sum_model(data_times):
        """dy/dt = -k y from y0 until y = y_min, and the sum of y^2 at data_times."""
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        model.rhs = {y: -pybamm.InputParameter("k") * y}
        model.initial_conditions = {y: pybamm.InputParameter("y0")}
        model.events = [pybamm.Event("y = y_min", y - pybamm.InputParameter("y_min"))]
        data = pybamm.DiscreteTimeData(data_times, np.zeros_like(data_times), "data")
        model.variables = {"y": y, "sum": pybamm.DiscreteTimeSum((y - data) ** 2)}
        return model

    def _solve_discrete_sum(self, use_output_var, t_interp, y_min=0.0):
        data_times = np.linspace(0, 5, 11)
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10,
            atol=1e-12,
            output_variables=["sum"] if use_output_var else None,
        )
        return data_times, solver.solve(
            self._discrete_sum_model(data_times),
            [0, 5],
            inputs={"k": 0.3, "y0": 2.0, "y_min": y_min},
            t_interp=t_interp,
            calculate_sensitivities=["k", "y0"],
        )

    @staticmethod
    def _assert_discrete_sum(variable, data_times):
        y_squared = 4.0 * np.exp(-0.6 * data_times)
        expected = np.sum(y_squared)
        np.testing.assert_allclose(variable(), [expected], rtol=1e-7)
        sensitivities = variable.sensitivities
        np.testing.assert_allclose(
            sensitivities["k"], [np.sum(-2 * data_times * y_squared)], rtol=1e-6
        )
        np.testing.assert_allclose(sensitivities["y0"], [expected], rtol=1e-6)

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_discrete_time_sum_reads_only_its_own_times(self, use_output_var, caplog):
        # The solution holds five times as many points as the data
        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            data_times, sol = self._solve_discrete_sum(
                use_output_var, np.linspace(0, 5, 51)
            )
            self._assert_discrete_sum(sol["sum"], data_times)

        assert "after the solution ends" not in caplog.text

    def test_discrete_time_sum_value_interpolates_full_state(self):
        data_times, sol = self._solve_discrete_sum(False, None)
        variable = sol["sum"]

        # Hermite data reaches the data times for the value, not its sensitivities
        expected = np.sum(4.0 * np.exp(-0.6 * data_times))
        np.testing.assert_allclose(variable(), [expected], rtol=1e-6)
        with pytest.raises(pybamm.SolverError, match=r"9 of its discrete times"):
            variable.sensitivities

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_discrete_time_sum_missing_its_times(self, use_output_var):
        # Without Hermite data, nothing reaches the data times the solution misses
        t_interp = np.linspace(0, 5, 6)
        if use_output_var:
            with pytest.raises(pybamm.SolverError, match=r"are not solution times"):
                self._solve_discrete_sum(use_output_var, t_interp)
        else:
            _, sol = self._solve_discrete_sum(use_output_var, t_interp)
            with pytest.raises(pybamm.SolverError, match=r"are not solution times"):
                sol["sum"]()

    def test_discrete_time_sum_missing_its_times_raises_before_initialising(self):
        model = self._discrete_sum_model(np.linspace(0, 5, 11))
        solver = pybamm.IDAKLUSolver(output_variables=["sum"])
        # y0 = 2 starts below y_min = 3, so initialising the solve would fail
        inputs = {"k": 0.3, "y0": 2.0, "y_min": 3.0}
        with pytest.raises(pybamm.SolverError, match=r"non-positive at initial"):
            solver.solve(model, [0, 5], t_interp=np.linspace(0, 5, 11), inputs=inputs)

        with pytest.raises(pybamm.SolverError, match=r"are not solution times"):
            solver.solve(model, [0, 5], t_interp=np.linspace(0, 5, 6), inputs=inputs)

    def test_discrete_time_sum_missing_its_times_raises_on_read_after_a_step(self):
        # A step keeps the solve's other outputs; only the sum has no value
        model = self._discrete_sum_model(np.linspace(0, 5, 11))
        solver = pybamm.IDAKLUSolver(output_variables=["y", "sum"])
        step = solver.step(
            None,
            model,
            5,
            t_interp=np.linspace(0, 5, 6),
            inputs={"k": 0.3, "y0": 2.0, "y_min": 0.0},
            calculate_sensitivities=["k"],
        )

        t = np.linspace(0, 5, 6)
        np.testing.assert_allclose(step["y"](t), 2 * np.exp(-0.3 * t), rtol=1e-3)
        with pytest.raises(pybamm.SolverError, match=r"are not solution times"):
            step["sum"]()
        with pytest.raises(pybamm.SolverError, match=r"are not solution times"):
            step["sum"].sensitivities

    def test_experiment_keeps_its_outputs_beside_a_discrete_sum(self):
        # Each step starts at its own time, so its outputs miss the data times
        model = pybamm.lithium_ion.SPM()
        voltage = model.variables["Voltage [V]"]
        data = pybamm.DiscreteTimeData(
            np.array([100.0, 2000.0]), np.array([3.8, 3.7]), "data"
        )
        model.variables["sum"] = pybamm.DiscreteTimeSum((voltage - data) ** 2)
        experiment = pybamm.Experiment(
            ["Discharge at 1C for 20 minutes", "Rest for 20 minutes"]
        )
        # output_variables needs a solver of its own
        solver = pybamm.IDAKLUSolver(output_variables=["Voltage [V]", "sum"])
        simulation = pybamm.Simulation(model, experiment=experiment, solver=solver)
        solution = simulation.solve()

        assert solution.t[-1] == pytest.approx(2400)
        assert np.isfinite(solution["Voltage [V]"](np.array([600.0, 1800.0]))).all()
        with pytest.raises(pybamm.SolverError, match=r"are not solution times"):
            solution.cycles[0].steps[0]["sum"]()
        # Joined over the steps, the sum keeps the reason it has no value
        with pytest.raises(pybamm.SolverError, match=r"are not solution times"):
            solution["sum"]()

    def test_experiment_discrete_sum_at_step_boundaries_joins(self):
        # Every step outputs at its ends, so data there is read in both paths
        def solve(output_variables):
            model = pybamm.lithium_ion.SPM()
            voltage = model.variables["Voltage [V]"]
            data_times = np.array([0.0, 600.0, 1200.0, 1800.0])
            data = pybamm.DiscreteTimeData(data_times, np.full(4, 3.7), "data")
            model.variables["sum"] = pybamm.DiscreteTimeSum((voltage - data) ** 2)
            experiment = pybamm.Experiment(
                [
                    "Discharge at 1C for 10 minutes",
                    "Rest for 10 minutes",
                    "Discharge at 1C for 10 minutes",
                ]
            )
            solver = pybamm.IDAKLUSolver(output_variables=output_variables)
            return pybamm.Simulation(
                model, experiment=experiment, solver=solver
            ).solve()

        full = solve(None)
        computed = solve(["Voltage [V]", "sum"])

        # A data time on a step boundary counts once, at the earlier step's end
        expected = sum(
            (step["Voltage [V]"](step.t[index]) - 3.7) ** 2
            for step, index in [
                (full.cycles[0].steps[0], 0),
                (full.cycles[0].steps[0], -1),
                (full.cycles[1].steps[0], -1),
                (full.cycles[2].steps[0], -1),
            ]
        )
        np.testing.assert_allclose(full["sum"](), [expected], rtol=1e-10)
        np.testing.assert_allclose(computed["sum"](), [expected], rtol=1e-6)

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_discrete_time_sum_over_event_terminated_solution(
        self, use_output_var, caplog
    ):
        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            data_times, sol = self._solve_discrete_sum(
                use_output_var, np.linspace(0, 5, 11), y_min=1.0
            )
            # Both paths warn when the value is read, not when the solve ends
            assert "after the solution ends" not in caplog.text
            # y reaches 1 at t = ln(2) / 0.3, so only the data times before count
            self._assert_discrete_sum(
                sol["sum"], data_times[data_times < np.log(2) / 0.3]
            )

        assert sol.termination == "event: y = y_min"
        messages = [
            record.getMessage()
            for record in caplog.records
            if "after the solution ends" in record.getMessage()
        ]
        assert len(messages) == 1
        assert '"sum": 6 of its 11 discrete times are after' in messages[0]

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_discrete_time_sum_ending_before_its_times_warns_on_read(
        self, use_output_var, caplog
    ):
        # The solve reaches its final time, before the last data times
        model = self._discrete_sum_model(np.linspace(0, 5, 11))
        solver = pybamm.IDAKLUSolver(
            output_variables=["sum"] if use_output_var else None
        )
        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            sol = solver.solve(
                model,
                [0, 3],
                inputs={"k": 0.3, "y0": 2.0, "y_min": 0.0},
                t_interp=np.linspace(0, 3, 7),
            )
            assert "after the solution ends" not in caplog.text
            sol["sum"]()
            sol["sum"]()

        assert sol.termination == "final time"
        messages = [
            record.getMessage()
            for record in caplog.records
            if "after the solution ends" in record.getMessage()
        ]
        expected = (
            'Discrete-time-sum variable "sum": 4 of its 11 discrete times are after '
            "the solution ends at t = 3, so the sum leaves them out."
        )
        assert messages == [expected]

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_experiment_ending_before_discrete_times_warns_on_read(
        self, use_output_var, caplog
    ):
        # The experiment stops at its 3.8 V termination, at about 740 s
        model = pybamm.lithium_ion.SPM()
        data_times = np.array([0.0, 600.0, 1200.0, 7200.0])
        data = pybamm.DiscreteTimeData(data_times, np.full(4, 3.7), "data")
        voltage = model.variables["Voltage [V]"]
        model.variables["sum"] = pybamm.DiscreteTimeSum((voltage - data) ** 2)
        experiment = pybamm.Experiment(
            ["Discharge at 1C until 3.7V (1 minute period)"], termination="3.8V"
        )
        solver = pybamm.IDAKLUSolver(
            # The termination reads the battery voltage
            output_variables=["Battery voltage [V]", "sum"] if use_output_var else None
        )
        simulation = pybamm.Simulation(model, experiment=experiment, solver=solver)
        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            solution = simulation.solve()
            assert "after the solution ends" not in caplog.text
            solution["sum"]()

        assert solution.termination == "experiment voltage limit reached"
        messages = [
            record.getMessage()
            for record in caplog.records
            if "after the solution ends" in record.getMessage()
        ]
        assert len(messages) == 1
        assert '"sum": 2 of its 4 discrete times are after' in messages[0]

    def test_discrete_time_sum_joined_after_an_event_does_not_warn(self, caplog):
        # The full-state solve stops at an event; the later solve covers the rest
        data_times = np.linspace(0, 5, 11)
        first = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12).solve(
            self._discrete_sum_model(data_times),
            [0, 5],
            inputs={"k": 0.3, "y0": 2.0, "y_min": 1.5},
            t_interp=data_times,
        )
        t_restart = first.t[-1]
        later_times = data_times[data_times > t_restart]
        later = pybamm.IDAKLUSolver(
            rtol=1e-10, atol=1e-12, output_variables=["sum"]
        ).solve(
            self._discrete_sum_model(data_times),
            [t_restart, 5],
            inputs={"k": 0.3, "y0": 2.0, "y_min": 0.0},
            t_interp=np.concatenate([[t_restart], later_times]),
        )
        assert first.termination == "event: y = y_min"

        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            joined = (first + later)["sum"]
            joined()

        assert "after the solution ends" not in caplog.text

    @pytest.mark.parametrize("use_output_var", [False, True])
    @pytest.mark.parametrize(
        "t_switch", [2.7, 2.5, 2.0], ids=["between", "on-data-time", "on-power-of-2"]
    )
    def test_discrete_time_sum_over_a_split_solve(
        self, t_switch, use_output_var, caplog
    ):
        # The rate and the summand double at t_switch, which splits the solve
        data_times = np.linspace(0, 5, 11)
        model = self._discrete_sum_model(data_times)
        y = model.variables["y"]
        switch = pybamm.t > pybamm.InputParameter("t_switch")
        model.rhs = {y: -pybamm.InputParameter("k") * y * (1 + switch)}
        data = pybamm.DiscreteTimeData(data_times, np.zeros_like(data_times), "data")
        model.variables["sum"] = pybamm.DiscreteTimeSum((1 + switch) * (y - data) ** 2)
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10,
            atol=1e-12,
            output_variables=["sum"] if use_output_var else None,
        )
        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            sol = solver.solve(
                model,
                [0, 5],
                inputs={"k": 0.3, "y0": 2.0, "y_min": 0.0, "t_switch": t_switch},
                t_interp=data_times,
                calculate_sensitivities=["k", "y0"],
            )
            variable = sol["sum"]
            value = variable()

        # A data time on the switch is in both segments; it counts once, at the
        # value before the switch, as `t > t_switch` gives there
        exponent = np.where(
            data_times <= t_switch, data_times, 2 * data_times - t_switch
        )
        terms = np.where(data_times <= t_switch, 1, 2) * 4.0 * np.exp(-0.6 * exponent)
        assert len(sol.sub_solutions) == 2
        assert "after the solution ends" not in caplog.text
        np.testing.assert_allclose(value, [np.sum(terms)], rtol=1e-7)
        np.testing.assert_allclose(
            variable.sensitivities["k"], [np.sum(-2 * exponent * terms)], rtol=1e-6
        )
        np.testing.assert_allclose(
            variable.sensitivities["y0"], [np.sum(terms)], rtol=1e-6
        )

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_explicit_time_integral_initial_condition_depends_on_input(
        self, use_output_var
    ):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        charge = pybamm.Variable("charge")
        k = pybamm.InputParameter("k")
        model.rhs = {y: -k * y, charge: k * y}
        model.initial_conditions = {y: 1, charge: pybamm.InputParameter("charge0")}
        model.variables = {"charge": charge}
        # charge leaves rhs and is read as a time integral from its initial condition
        disc = pybamm.Discretisation(remove_independent_variables_from_rhs=True)
        disc.process_model(model)
        assert len(model.rhs) == 1
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10,
            atol=1e-12,
            output_variables=["charge"] if use_output_var else None,
        )
        times = np.linspace(0, 2, 101)

        sol = solver.solve(
            model,
            [0, 2],
            inputs={"k": 1.3, "charge0": 0.5},
            t_interp=times,
            calculate_sensitivities=True,
        )

        # The trapezoid rule of k exp(-k t) over the solution times
        decay = np.exp(-1.3 * times)
        expected = 0.5 + scipy.integrate.trapezoid(1.3 * decay, times)
        expected_dk = scipy.integrate.trapezoid((1 - 1.3 * times) * decay, times)
        variable = sol["charge"]
        np.testing.assert_allclose(variable(), [expected], rtol=1e-7)
        np.testing.assert_allclose(
            variable.sensitivities["k"], [expected_dk], rtol=1e-6
        )
        np.testing.assert_allclose(variable.sensitivities["charge0"], [1.0])

    @staticmethod
    def _decay_model_1d():
        """
        dy/dt = -k (1 + x) y from y = 1 on x in [0, 1] and dw/dt = -k w from w = 1,
        with time integrals of y and w.
        """
        model = pybamm.BaseModel()
        x = pybamm.SpatialVariable("x", "line")
        y = pybamm.Variable("y", domain="line")
        # A second state, so the model has more states than the integral has entries
        w = pybamm.Variable("w")
        k = pybamm.InputParameter("k")
        model.rhs = {y: -k * (1 + x) * y, w: -k * w}
        model.initial_conditions = {y: 1, w: 1}
        q0 = pybamm.InputParameter("q0")
        integral = pybamm.ExplicitTimeIntegral(y, q0)
        model.variables = {
            "integral": integral,
            "twice integral": 2 * integral,
            "integral over x": pybamm.Integral(integral, x),
            "broadcast integral of w": pybamm.PrimaryBroadcast(
                pybamm.ExplicitTimeIntegral(w, q0), "line"
            ),
        }
        geometry = {"line": {x: {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(geometry, {"line": pybamm.Uniform1DSubMesh}, {"x": 6})
        disc = pybamm.Discretisation(mesh, {"line": pybamm.FiniteVolume()})
        disc.process_model(model)
        return model, mesh["line"].nodes

    def _solve_decay_model_1d(self, output_variables):
        """Solve the spatial decay model with sensitivities to the rate and initial integral."""
        model, nodes = self._decay_model_1d()
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10,
            atol=1e-12,
            output_variables=output_variables,
        )
        times = np.linspace(0, 2, 101)

        sol = solver.solve(
            model,
            [0, 2],
            inputs={"k": 0.7, "q0": 0.4},
            t_interp=times,
            calculate_sensitivities=True,
        )
        return sol, nodes, times

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_explicit_time_integral_of_1d_variable(self, use_output_var):
        names = ["integral", "twice integral"] if use_output_var else None
        sol, nodes, times = self._solve_decay_model_1d(names)

        # One value per node: the trapezoid rule over the solution times
        rate = 1 + nodes[:, np.newaxis]
        assert type(sol["integral"]) is (
            pybamm.ProcessedVariableComputed
            if use_output_var
            else pybamm.solvers.processed_variable.ProcessedVariable1D
        )
        decay = np.exp(-0.7 * rate * times)
        expected = 0.4 + scipy.integrate.trapezoid(decay, times, axis=1)
        expected_dk = scipy.integrate.trapezoid(-rate * times * decay, times, axis=1)
        integral = sol["integral"]
        np.testing.assert_allclose(integral(), expected[:, np.newaxis], rtol=1e-7)
        np.testing.assert_allclose(
            integral(x=nodes[2:4]), expected[2:4, np.newaxis], rtol=1e-7
        )
        np.testing.assert_allclose(integral.sensitivities["k"], expected_dk, rtol=1e-6)
        np.testing.assert_allclose(integral.sensitivities["q0"], np.ones_like(nodes))
        twice = sol["twice integral"]
        np.testing.assert_allclose(twice(), 2 * integral(), rtol=1e-12)
        np.testing.assert_allclose(twice.sensitivities["k"], 2 * expected_dk, rtol=1e-6)
        np.testing.assert_allclose(twice.sensitivities["q0"], 2 * np.ones_like(nodes))

        reloaded = pickle.loads(pickle.dumps(sol))["integral"]  # nosec B301
        np.testing.assert_array_equal(reloaded(), integral())
        np.testing.assert_allclose(
            reloaded.sensitivities["k"], integral.sensitivities["k"], rtol=1e-12
        )

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_explicit_time_integral_expression_changes_its_shape(self, use_output_var):
        names = ["integral over x", "broadcast integral of w"]
        sol, nodes, times = self._solve_decay_model_1d(
            names if use_output_var else None
        )

        # The uniform mesh's integral over x is the mean over its nodes
        rate = 1 + nodes[:, np.newaxis]
        decay = np.exp(-0.7 * rate * times)
        reduced = sol["integral over x"]
        np.testing.assert_allclose(
            reduced(),
            [0.4 + np.mean(scipy.integrate.trapezoid(decay, times, axis=1))],
            rtol=1e-7,
        )
        expected_dk = scipy.integrate.trapezoid(-rate * times * decay, times, axis=1)
        np.testing.assert_allclose(
            reduced.sensitivities["k"], [np.mean(expected_dk)], rtol=1e-6
        )
        np.testing.assert_allclose(reduced.sensitivities["q0"], [1.0])
        # A 0D integral broadcast in x is the same at every node
        w_decay = np.exp(-0.7 * times)
        w_integral = 0.4 + scipy.integrate.trapezoid(w_decay, times)
        broadcast = sol["broadcast integral of w"]
        np.testing.assert_allclose(
            broadcast(), np.full((len(nodes), 1), w_integral), rtol=1e-7
        )
        np.testing.assert_allclose(
            broadcast(x=nodes[2:4]), np.full((2, 1), w_integral), rtol=1e-7
        )
        np.testing.assert_allclose(
            broadcast.sensitivities["k"],
            np.full(len(nodes), scipy.integrate.trapezoid(-times * w_decay, times)),
            rtol=1e-6,
        )
        np.testing.assert_allclose(broadcast.sensitivities["q0"], np.ones(len(nodes)))

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_discrete_time_sum_of_1d_variable(self, use_output_var):
        model = pybamm.BaseModel()
        x = pybamm.SpatialVariable("x", "line")
        y = pybamm.Variable("y", domain="line")
        model.rhs = {y: -pybamm.InputParameter("k") * (1 + x) * y}
        model.initial_conditions = {y: 1}
        data_times = np.linspace(0, 5, 11)
        data = pybamm.DiscreteTimeData(data_times, np.zeros_like(data_times), "data")
        model.variables = {"sum": pybamm.DiscreteTimeSum((y - data) ** 2)}
        mesh = pybamm.Mesh(
            {"line": {x: {"min": 0, "max": 1}}},
            {"line": pybamm.Uniform1DSubMesh},
            {"x": 4},
        )
        pybamm.Discretisation(mesh, {"line": pybamm.FiniteVolume()}).process_model(
            model
        )
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10,
            atol=1e-12,
            output_variables=["sum"] if use_output_var else None,
        )

        sol = solver.solve(
            model,
            [0, 5],
            inputs={"k": 0.3},
            t_interp=np.linspace(0, 5, 51),
            calculate_sensitivities=True,
        )

        # One sum per node, of y^2 = exp(-2 k (1 + x) t) at the data times only
        rate = 1 + mesh["line"].nodes[:, np.newaxis]
        y_squared = np.exp(-0.6 * rate * data_times)
        variable = sol["sum"]
        np.testing.assert_allclose(
            variable(), np.sum(y_squared, axis=1, keepdims=True), rtol=1e-7
        )
        np.testing.assert_allclose(
            variable.sensitivities["k"],
            np.sum(-2 * rate * data_times * y_squared, axis=1),
            rtol=1e-6,
        )

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_explicit_time_integral_of_2d_variable_raises(self, use_output_var):
        model = pybamm.lithium_ion.SPM()
        name = "Time-integrated particle concentration [mol.m-3.s]"
        model.variables[name] = pybamm.ExplicitTimeIntegral(
            model.variables["Negative particle concentration [mol.m-3]"],
            pybamm.Scalar(0),
        )
        # output_variables makes the solver compile the variable at set-up
        solver = pybamm.IDAKLUSolver(
            output_variables=[name] if use_output_var else None
        )
        sim = pybamm.Simulation(model, solver=solver)

        with pytest.raises(NotImplementedError, match=r"one spatial dimension"):
            sim.solve([0, 60])[name]

    @pytest.mark.parametrize("use_output_var", [False, True])
    def test_explicit_time_integral_of_2d_variable_reduced(self, use_output_var):
        model = pybamm.lithium_ion.SPM()
        concentration = model.variables["Negative particle concentration [mol.m-3]"]
        zero = pybamm.Scalar(0)
        model.variables["reduced after"] = pybamm.x_average(
            pybamm.ExplicitTimeIntegral(concentration, zero)
        )
        model.variables["reduced before"] = pybamm.ExplicitTimeIntegral(
            pybamm.x_average(concentration), zero
        )
        names = ["reduced after", "reduced before"]
        solver = pybamm.IDAKLUSolver(output_variables=names if use_output_var else None)

        solution = pybamm.Simulation(model, solver=solver).solve(
            [0, 600], t_interp=np.linspace(0, 600, 31)
        )

        # x-averaging commutes with the trapezoid rule in time
        np.testing.assert_allclose(
            solution["reduced after"](),
            solution["reduced before"](),
            rtol=1e-10,
        )

    def test_observe(self):
        """Test the observe method with pybamm symbols, comparing with model variables."""
        # Set up a simple model
        model = pybamm.lithium_ion.SPM()
        parameter_values = pybamm.ParameterValues("Chen2020")

        # Solve the model
        sim = pybamm.Simulation(model, parameter_values=parameter_values)
        sol = sim.solve([0, 3600])

        # Test observing "Voltage [V]" symbol - should match exactly with model variable
        voltage_symbol = model.variables["Voltage [V]"]
        observed_voltage = sol.observe(voltage_symbol)

        # Compare with the actual variable from solution
        actual_voltage = sol["Voltage [V]"]

        # They should match exactly
        np.testing.assert_array_equal(observed_voltage.data, actual_voltage.data)
        np.testing.assert_array_equal(observed_voltage.entries, actual_voltage.entries)

        # Test with "Current [A]" - another model variable
        current_symbol = model.variables["Current [A]"]
        observed_current = sol.observe(current_symbol)
        actual_current = sol["Current [A]"]
        np.testing.assert_array_equal(observed_current.data, actual_current.data)
        np.testing.assert_array_equal(observed_current.entries, actual_current.entries)

        # Test that observe returns a ProcessedVariable
        assert isinstance(observed_voltage, pybamm.ProcessedVariable)
        assert isinstance(observed_current, pybamm.ProcessedVariable)

        # Test that we can call observe multiple times and get the same result
        observed_voltage2 = sol.observe(voltage_symbol)
        np.testing.assert_array_equal(observed_voltage2.data, observed_voltage.data)

        # Test that the cache works - verify it's the same object (not just equal)
        observed_voltage3 = sol.observe(voltage_symbol)
        assert observed_voltage3 is observed_voltage  # Should be the same cached object

    def test_observe_with_numeric_inputs(self):
        """Test that observe works with numeric inputs like 0, which get converted to symbols."""
        # Set up a simple model
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model)

        sol = sim.solve([0, 1])

        # Test observing a scalar value (0) - should convert to pybamm.Scalar(0)
        observed_zero = sol.observe(0)
        assert isinstance(observed_zero, pybamm.ProcessedVariable)
        # Should be a constant array of zeros
        np.testing.assert_array_equal(observed_zero.data, np.zeros(len(sol.t)))

        # Test that numeric inputs are cached correctly
        observed_zero2 = sol.observe(0)
        assert observed_zero2 is observed_zero  # cached

    def test_observe_failure(self):
        """Test that observe raises an error if the solver includes `output_variables`."""
        # 1. Input is invalid
        t_eval = [0, 1]
        model = pybamm.lithium_ion.SPM()
        parameter_values = pybamm.ParameterValues("Chen2020")
        sim = pybamm.Simulation(model, parameter_values=parameter_values)
        sol = sim.solve(t_eval)

        with pytest.raises(ValueError, match=r"Input cannot be converted"):
            sol.observe(None)
        # Time derivatives need the state derivatives, which aren't stored
        with pytest.raises(pybamm.ModelError, match=r"Must provide a 'y_dot'"):
            sol.observe(model.variables["Voltage [V]"].diff(pybamm.t))

        # 2. Trying to observe a symbol which is not part of the parameter_values or model
        symbol = pybamm.Parameter("_not_in_model")
        with pytest.raises(KeyError, match=r"not found"):
            sol.observe(symbol)

        # 3. Solver includes `output_variables` - solution not observable but models
        # can still process symbols
        solver = pybamm.IDAKLUSolver(output_variables=["Voltage [V]"])
        sim = pybamm.Simulation(model, parameter_values=parameter_values, solver=solver)
        sol = sim.solve(t_eval)
        assert sol.observable is False
        # Models can still process symbols (delayed variable processing is enabled)
        assert all(model.can_process_symbols for model in sol.all_models)

        with pytest.raises(ValueError, match=r"solver includes `output_variables`"):
            sol.observe(model.variables["Current [A]"])

        # 4. `disable_solution_observability` is called on the model - solution not
        # observable but models can still process symbols
        model = pybamm.lithium_ion.SPM()
        model.disable_solution_observability(pybamm.ModelSolutionObservability.DISABLED)
        sim = pybamm.Simulation(model)
        sol = sim.solve(t_eval)
        assert sol.observable is False
        assert all(model.can_process_symbols for model in sol.all_models)

        with pytest.raises(ValueError, match=r"disable_solution_observability"):
            sol.observe(model.variables["Current [A]"])

        # 5. Missing non-strictly required input parameters - solution unobservable
        # but models can still process symbols
        model = pybamm.lithium_ion.SPM()
        parameter_values = pybamm.ParameterValues("Chen2020")
        input_names = sorted(
            ["dummy", "Positive electrode active material volume fraction"]
        )
        parameter_values.update({k: "[input]" for k in input_names})
        sim = pybamm.Simulation(model, parameter_values=parameter_values)

        # purposefully missing the dummy input
        inputs = {name: 0.5 for name in input_names if name != "dummy"}

        # check that BaseSolver raises a warning about missing inputs,
        # and is unobservable, but it is still solvable
        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.WARNING)
        logger = logging.getLogger("pybamm.logger")
        logger.addHandler(handler)

        sol = sim.solve(t_eval, inputs=inputs)

        log_output = log_capture.getvalue()
        assert "No value provided for input" in log_output
        assert "dummy" in log_output
        assert "can no longer be observed" in log_output
        logger.removeHandler(handler)

        assert sol.observable is False
        assert all(not model.solution_observable for model in sol.all_models)

        model = sol.all_models[0]
        assert {ip.name for ip in model.input_parameters} == set(input_names)
        assert {ip.name for ip in model.required_input_parameters} == set(inputs.keys())
        # check that missing input is set to DUMMY_INPUT_PARAMETER_VALUE (np.nan)
        assert np.isnan(sol.all_inputs[0]["dummy"])

        with pytest.raises(ValueError, match=r"input parameters were not provided"):
            sol.observe(model.variables["Current [A]"])

        # 6. Model is partially processed before simulation is built - models cannot
        # process symbols at all
        model = pybamm.lithium_ion.SPM()
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.process_model(model)
        sim = pybamm.Simulation(model, parameter_values=parameter_values)
        sol = sim.solve(t_eval)
        assert sol.observable is False
        assert all(not model.can_process_symbols for model in sol.all_models)
        model = sol.all_models[0]

        with pytest.raises(ValueError, match=r"re-parameterised"):
            sol.observe(model.variables["Current [A]"])

    def test_observe_a_model_without_parameter_values(self):
        # Discretised but never parameterised, so it cannot process new symbols
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -u}
        model.initial_conditions = {u: 1}
        pybamm.Discretisation().process_model(model)
        sol = pybamm.IDAKLUSolver().solve(model, [0, 1])

        with pytest.raises(
            ValueError,
            match=r"not observable: the model was not processed by both "
            r"`ParameterValues.process_model\(\)` and",
        ):
            sol.observe(2 * u)

    def _make_trivial_solution(self, options=None):
        t = [np.linspace(0, 1), np.linspace(1, 2, 5)]
        t[1][0] = np.nextafter(t[1][0], np.inf)
        y = [np.tile(t[0], (20, 1)), np.tile(t[1], (20, 1))]
        return pybamm.Solution(
            t, y, pybamm.BaseModel(), [{"a": 1}, {"a": 2}], options=options
        )

    def test_options_default(self):
        sol = self._make_trivial_solution()
        assert sol.user_options == {}
        assert sol.options == _DEFAULT_SOLUTION_OPTIONS
        assert sol.options["compile"] is False
        assert sol.options is not _DEFAULT_SOLUTION_OPTIONS

    def test_options_custom_merged(self):
        user = {"compile": True, "cse": False}
        sol = self._make_trivial_solution(options=user)

        assert sol.user_options == user
        assert sol.options["compile"] is True
        assert sol.options["cse"] is False
        for key, default in _DEFAULT_SOLUTION_OPTIONS.items():
            if key not in user:
                assert sol.options[key] == default

    def test_options_copy(self):
        sol = self._make_trivial_solution(options={"compile": True})
        sol_copy = sol.copy()
        assert sol_copy.user_options == sol.user_options
        assert sol_copy.options == sol.options
        assert sol_copy.options["compile"] is True

    def test_options_first_last_state(self):
        sol = self._make_trivial_solution(options={"compile": True})
        assert sol.first_state.user_options == sol.user_options
        assert sol.first_state.options["compile"] is True
        assert sol.last_state.user_options == sol.user_options
        assert sol.last_state.options["compile"] is True

    def test_options_add_merges_user_options(self):
        sol_left = self._make_trivial_solution(options={"compile": True})

        t2 = [np.linspace(2, 3)]
        y2 = [np.tile(t2[0], (20, 1))]
        sol_right = pybamm.Solution(
            t2, y2, pybamm.BaseModel(), [{"a": 3}], options={"cse": False}
        )

        summed = sol_left + sol_right
        assert summed.user_options == {"compile": True, "cse": False}
        assert summed.options["compile"] is True
        assert summed.options["cse"] is False

    def test_options_add_right_hand_wins_on_conflict(self):
        sol_left = self._make_trivial_solution(options={"compile": True})

        t2 = [np.linspace(2, 3)]
        y2 = [np.tile(t2[0], (20, 1))]
        sol_right = pybamm.Solution(
            t2, y2, pybamm.BaseModel(), [{"a": 3}], options={"compile": False}
        )

        summed = sol_left + sol_right
        assert summed.user_options == {"compile": False}
        assert summed.options["compile"] is False

    def test_options_add_empty_solution(self):
        sol = self._make_trivial_solution(options={"compile": True})
        empty = pybamm.EmptySolution(termination="event", t=0.0)
        assert (sol + empty).user_options == sol.user_options
        assert (empty + sol).user_options == sol.user_options

    def test_options_make_cycle_solution(self):
        class _DummyModel(pybamm.BaseModel):
            summary_variables = []

        t1 = [np.linspace(0, 1), np.linspace(1, 2, 5)]
        t1[1][0] = np.nextafter(t1[1][0], np.inf)
        y1 = [np.tile(t1[0], (20, 1)), np.tile(t1[1], (20, 1))]
        sol_a = pybamm.Solution(
            t1,
            y1,
            _DummyModel(),
            [{"a": 1}, {"a": 2}],
            options={"compile": True},
        )

        t2 = [np.linspace(2, 3)]
        y2 = [np.tile(t2[0], (20, 1))]
        sol_b = pybamm.Solution(
            t2, y2, _DummyModel(), [{"a": 3}], options={"compile": True}
        )

        cycle_sol, _, _ = make_cycle_solution([sol_a, sol_b], save_this_cycle=True)
        assert cycle_sol.user_options == {"compile": True}
        assert cycle_sol.options["compile"] is True

    def test_options_pickle_roundtrip(self, tmp_path):
        model = pybamm.BaseModel()
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables = {"c": c}

        disc = get_discretisation_for_testing()
        disc.process_model(model)

        user = {"compile": True, "cse": False}
        solution = pybamm.ScipySolver().solve(model, np.linspace(0, 1))
        solution._user_options = dict(user)
        solution._options = _DEFAULT_SOLUTION_OPTIONS | solution._user_options

        test_stub = tmp_path / "sol_options"
        solution.save(f"{test_stub}.pickle")
        solution_load = pybamm.load(f"{test_stub}.pickle")

        assert solution_load.user_options == user
        assert solution_load.options == solution.options
        assert solution_load.options["compile"] is True

    def test_options_affect_casadi_function_opts(self):
        model = pybamm.BaseModel()
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables = {"c": c, "2c": 2 * c}

        disc = get_discretisation_for_testing()
        disc.process_model(model)

        t_eval = np.linspace(0, 1, 10)
        base = pybamm.ScipySolver().solve(model, t_eval)

        flipped = base.copy()
        flipped._user_options = {"cse": False}
        flipped._options = {**base.options, "cse": False}

        np.testing.assert_allclose(
            base["2c"].entries, flipped["2c"].entries, rtol=1e-12, atol=1e-12
        )

    def test_from_sub_solutions_matches_repeated_add(self):
        # from_sub_solutions must equal a left-fold of __add__.
        sols = []
        for i in range(4):
            t = np.linspace(i, i + 1, 10)
            sols.append(
                pybamm.Solution(t, np.tile(t, (3, 1)), pybamm.BaseModel(), {"a": i})
            )
        batch = pybamm.Solution.from_sub_solutions(sols)
        folded = functools.reduce(operator.add, [s.copy() for s in sols])

        np.testing.assert_array_equal(batch.t, folded.t)
        np.testing.assert_array_equal(
            concatenated_states(batch.all_ys), concatenated_states(folded.all_ys)
        )
        assert [len(s) for s in batch.all_ts] == [len(s) for s in folded.all_ts]
        assert len(batch.sub_solutions) == len(folded.sub_solutions)
        assert batch.all_inputs == folded.all_inputs

    @staticmethod
    def _solution(t0, t1):
        t = np.linspace(t0, t1, 5)
        return pybamm.Solution(t, np.tile(t, (2, 1)), pybamm.BaseModel(), {})

    @pytest.mark.parametrize(
        ("start", "gaps"),
        [(1.0, ()), (np.nextafter(1.0, np.inf), ()), (3.0, ((1.0, 3.0),))],
        ids=["repeated", "float after", "gap"],
    )
    def test_a_join_records_a_gap_unless_the_solutions_touch(self, start, gaps):
        first, later = self._solution(0, 1), self._solution(start, 4)

        np.testing.assert_array_equal((first + later)._gaps, gaps)
        np.testing.assert_array_equal(
            pybamm.Solution.from_sub_solutions([first, later])._gaps, gaps
        )

    def test_joins_keep_every_gap(self):
        solutions = [self._solution(*span) for span in ((0, 1), (2, 3), (3, 4), (5, 6))]
        gaps = ((1.0, 2.0), (4.0, 5.0))

        folded = functools.reduce(operator.add, solutions)

        np.testing.assert_array_equal(folded._gaps, gaps)
        np.testing.assert_array_equal(
            pybamm.Solution.from_sub_solutions(solutions)._gaps, gaps
        )
        np.testing.assert_array_equal(folded.copy()._gaps, gaps)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(folded))._gaps, gaps)

    def test_a_solution_pickled_before_joins_recorded_gaps_has_none_known(self):
        first = self._solution(0, 1)
        constructor, arguments, (instance_state, slot_state) = first.__reduce_ex__(
            pickle.HIGHEST_PROTOCOL
        )[:3]
        del slot_state["_gaps"]
        loaded = constructor(*arguments)
        loaded.__setstate__((instance_state, slot_state))

        assert loaded._gaps is None
        assert (loaded + self._solution(3, 4))._gaps is None

    def test_from_sub_solutions_filters_empty_and_none(self):
        t = np.linspace(0, 1, 5)
        a = pybamm.Solution(t, np.tile(t, (2, 1)), pybamm.BaseModel(), {})
        b = pybamm.Solution(t + 1, np.tile(t, (2, 1)), pybamm.BaseModel(), {})
        out = pybamm.Solution.from_sub_solutions([None, a, pybamm.EmptySolution(), b])
        assert len(out.sub_solutions) == 2

    def test_from_sub_solutions_all_empty_preserves_termination(self):
        # An all-empty input folds to the last operand's copy (reduce parity),
        # so its termination must survive.
        empties = [
            pybamm.EmptySolution(termination="early"),
            pybamm.EmptySolution(termination="event: foo"),
        ]
        out = pybamm.Solution.from_sub_solutions(empties)
        assert isinstance(out, pybamm.EmptySolution)
        assert out.termination == "event: foo"

    def test_from_sub_solutions_single_returns_copy(self):
        t = np.linspace(0, 1, 5)
        a = pybamm.Solution(t, np.tile(t, (2, 1)), pybamm.BaseModel(), {})
        out = pybamm.Solution.from_sub_solutions([a])
        assert out is not a
        np.testing.assert_array_equal(out.t, a.t)

    def test_from_sub_solutions_strips_repeated_boundary(self):
        # b starts exactly where a ends: the duplicate sample is dropped once.
        t1 = np.array([0.0, 0.5, 1.0])
        t2 = np.array([1.0, 1.5, 2.0])
        a = pybamm.Solution(t1, np.tile(t1, (2, 1)), pybamm.BaseModel(), {})
        b = pybamm.Solution(t2, np.tile(t2, (2, 1)), pybamm.BaseModel(), {})
        out = pybamm.Solution.from_sub_solutions([a, b])
        np.testing.assert_array_equal(out.t, np.array([0.0, 0.5, 1.0, 1.5, 2.0]))

    def test_from_sub_solutions_sums_timers(self):
        t = np.linspace(0, 1, 5)
        a = pybamm.Solution(t, np.tile(t, (2, 1)), pybamm.BaseModel(), {})
        b = pybamm.Solution(t + 1, np.tile(t, (2, 1)), pybamm.BaseModel(), {})
        a.integration_time, b.integration_time = 0.3, 0.5
        a.solve_time, b.solve_time = 1.0, 2.0
        a.set_up_time, b.set_up_time = 0.1, 0.1
        out = pybamm.Solution.from_sub_solutions([a, b])
        assert out.integration_time == 0.8
        assert out.solve_time == 3.0
        assert out.set_up_time == 0.2

    def test_from_sub_solutions_single_timestep_duplicate(self):
        # A single-timestep solution duplicating the previous end is dropped,
        # matching __add__'s special case (no empty segment, no IndexError).
        ta = np.array([0.0, 0.5, 1.0])
        a = pybamm.Solution(ta, np.tile(ta, (2, 1)), pybamm.BaseModel(), {})
        tb = np.array([1.0])
        b = pybamm.Solution(tb, np.tile(tb, (2, 1)), pybamm.BaseModel(), {})
        out = pybamm.Solution.from_sub_solutions([a, b])
        folded = a.copy() + b
        np.testing.assert_array_equal(out.t, folded.t)
        np.testing.assert_array_equal(out.t, np.array([0.0, 0.5, 1.0]))

    def test_make_cycle_solution_matches_legacy(self):
        # The cycle solution built via from_sub_solutions must match a manual fold.
        # make_cycle_solution builds SummaryVariables, which reads
        # `model.summary_variables`; a bare BaseModel only has `_summary_variables`
        # and raises AttributeError, so use the same _DummyModel shim that the
        # existing test_options_make_cycle_solution uses.
        import functools
        import operator

        class _DummyModel(pybamm.BaseModel):
            summary_variables = []

        steps = []
        for i in range(3):
            t = np.linspace(i, i + 1, 6)
            steps.append(pybamm.Solution(t, np.tile(t, (2, 1)), _DummyModel(), {}))
        cycle_sol, _, _ = pybamm.make_cycle_solution(steps, save_this_cycle=True)
        folded = functools.reduce(operator.add, [s.copy() for s in steps])
        np.testing.assert_array_equal(cycle_sol.t, folded.t)
        assert cycle_sol.steps == steps

    def test_from_sub_solutions_trailing_duplicate_keeps_event_idx(self):
        # __add__'s single-sample short-circuit keeps the running solution's
        # closest_event_idx (not the duplicate's), so a trailing duplicate must
        # not overwrite it. termination/events still come from the last segment.
        import functools
        import operator

        ta = np.array([0.0, 0.5, 1.0])
        tb = np.array([1.0, 1.5, 2.0])
        a = pybamm.Solution(ta, np.tile(ta, (2, 1)), pybamm.BaseModel(), {})
        b = pybamm.Solution(tb, np.tile(tb, (2, 1)), pybamm.BaseModel(), {})
        dup = pybamm.Solution(
            np.array([2.0]),
            np.tile(np.array([2.0]), (2, 1)),
            pybamm.BaseModel(),
            {},
            termination="event",
        )
        a.closest_event_idx, b.closest_event_idx, dup.closest_event_idx = 0, 5, 99

        out = pybamm.Solution.from_sub_solutions([a, b, dup])
        folded = functools.reduce(operator.add, [a.copy(), b.copy(), dup.copy()])

        assert out.closest_event_idx == folded.closest_event_idx == 5
        assert out.termination == folded.termination == "event"

    def test_from_sub_solutions_hermite_matches_add(self):
        # all_yps (hermite) path matches the left-fold and stays hermite.
        import functools
        import operator

        sols = []
        for i in range(3):
            t = np.linspace(i, i + 1, 5)
            y = np.tile(t, (2, 1))
            sols.append(pybamm.Solution(t, y, pybamm.BaseModel(), {}, all_yps=y * 0.1))
        out = pybamm.Solution.from_sub_solutions(sols)
        folded = functools.reduce(operator.add, [s.copy() for s in sols])

        assert out.hermite_interpolation
        np.testing.assert_array_equal(
            concatenated_states(out.all_yps), concatenated_states(folded.all_yps)
        )

    def test_from_sub_solutions_mixed_hermite_is_not_hermite(self):
        # If any segment lacks yps, the fold is non-hermite (mirrors __add__'s AND).
        t1 = np.linspace(0, 1, 5)
        t2 = np.linspace(1, 2, 5)
        a = pybamm.Solution(
            t1, np.tile(t1, (2, 1)), pybamm.BaseModel(), {}, all_yps=np.tile(t1, (2, 1))
        )
        b = pybamm.Solution(t2, np.tile(t2, (2, 1)), pybamm.BaseModel(), {})
        out = pybamm.Solution.from_sub_solutions([a, b])
        assert out.hermite_interpolation is False
        assert out.all_yps is None

    def test_from_sub_solutions_t_evals_matches_add(self):
        # explicit all_t_evals (distinct from all_ts) propagates and is validated.
        import functools
        import operator

        t1 = np.linspace(0, 1, 5)
        t2 = np.linspace(1, 2, 5)
        a = pybamm.Solution(
            t1, np.tile(t1, (2, 1)), pybamm.BaseModel(), {}, all_t_evals=t1
        )
        b = pybamm.Solution(
            t2, np.tile(t2, (2, 1)), pybamm.BaseModel(), {}, all_t_evals=t2
        )
        out = pybamm.Solution.from_sub_solutions([a, b])
        folded = functools.reduce(operator.add, [a.copy(), b.copy()])

        assert out.all_t_evals is not out.all_ts  # explicit, not defaulted to all_ts
        np.testing.assert_array_equal(out.t_eval, folded.t_eval)

    def test_from_sub_solutions_sensitivities_match_add(self):
        # sensitivities are concatenated per key and the inputs are not mutated.
        import functools
        import operator

        t1 = np.linspace(0, 1, 5)
        t2 = np.linspace(1, 2, 5)
        a = pybamm.Solution(
            t1,
            np.tile(t1, (2, 1)),
            pybamm.BaseModel(),
            {},
            all_sensitivities={"p": [np.ones((2, 1))]},
        )
        b = pybamm.Solution(
            t2,
            np.tile(t2, (2, 1)),
            pybamm.BaseModel(),
            {},
            all_sensitivities={"p": [2 * np.ones((2, 1))]},
        )
        out = pybamm.Solution.from_sub_solutions([a, b])
        folded = functools.reduce(operator.add, [a.copy(), b.copy()])

        assert list(out._all_sensitivities) == list(folded._all_sensitivities)
        assert len(out._all_sensitivities["p"]) == 2
        for got, exp in zip(
            out._all_sensitivities["p"], folded._all_sensitivities["p"], strict=True
        ):
            np.testing.assert_array_equal(got, exp)
        assert len(a._all_sensitivities["p"]) == 1  # inputs untouched
        assert len(b._all_sensitivities["p"]) == 1

    def test_from_sub_solutions_skipped_duplicate_excluded_from_timers(self):
        # A skipped single-sample boundary duplicate must not contribute its
        # timers: __add__ short-circuits it to a copy, so its solve_time etc.
        # are dropped. The duplicate sits between two real segments.
        import functools
        import operator

        a = pybamm.Solution(
            np.array([0.0, 0.5, 1.0]),
            np.tile(np.array([0.0, 0.5, 1.0]), (2, 1)),
            pybamm.BaseModel(),
            {},
        )
        dup = pybamm.Solution(
            np.array([1.0]), np.tile(np.array([1.0]), (2, 1)), pybamm.BaseModel(), {}
        )
        b = pybamm.Solution(
            np.array([1.0, 1.5, 2.0]),
            np.tile(np.array([1.0, 1.5, 2.0]), (2, 1)),
            pybamm.BaseModel(),
            {},
        )
        a.solve_time, dup.solve_time, b.solve_time = 1.0, 10.0, 2.0
        a.integration_time, dup.integration_time, b.integration_time = 0.5, 5.0, 0.7
        a.set_up_time, dup.set_up_time, b.set_up_time = 0.1, 9.0, 0.2

        out = pybamm.Solution.from_sub_solutions([a.copy(), dup.copy(), b.copy()])
        folded = functools.reduce(operator.add, [a.copy(), dup.copy(), b.copy()])

        assert out.solve_time == folded.solve_time
        assert out.integration_time == folded.integration_time
        assert out.set_up_time == folded.set_up_time

    def test_from_sub_solutions_skipped_duplicate_excluded_from_sensitivities(self):
        # A skipped duplicate's sensitivities must not be folded in.
        import functools
        import operator

        a = pybamm.Solution(
            np.array([0.0, 0.5, 1.0]),
            np.tile(np.array([0.0, 0.5, 1.0]), (2, 1)),
            pybamm.BaseModel(),
            {},
            all_sensitivities={"p": [np.ones((2, 1))]},
        )
        dup = pybamm.Solution(
            np.array([1.0]),
            np.tile(np.array([1.0]), (2, 1)),
            pybamm.BaseModel(),
            {},
            all_sensitivities={"p": [9 * np.ones((2, 1))]},
        )
        b = pybamm.Solution(
            np.array([1.0, 1.5, 2.0]),
            np.tile(np.array([1.0, 1.5, 2.0]), (2, 1)),
            pybamm.BaseModel(),
            {},
            all_sensitivities={"p": [2 * np.ones((2, 1))]},
        )

        out = pybamm.Solution.from_sub_solutions([a.copy(), dup.copy(), b.copy()])
        folded = functools.reduce(operator.add, [a.copy(), dup.copy(), b.copy()])

        assert len(out._all_sensitivities["p"]) == len(folded._all_sensitivities["p"])
        for got, exp in zip(
            out._all_sensitivities["p"], folded._all_sensitivities["p"], strict=True
        ):
            np.testing.assert_array_equal(got, exp)

    def test_from_sub_solutions_skipped_duplicate_excluded_from_user_options(self):
        # A skipped duplicate's user_options must not leak into the merged result.
        import functools
        import operator

        a = pybamm.Solution(
            np.array([0.0, 0.5, 1.0]),
            np.tile(np.array([0.0, 0.5, 1.0]), (2, 1)),
            pybamm.BaseModel(),
            {},
        )
        dup = pybamm.Solution(
            np.array([1.0]), np.tile(np.array([1.0]), (2, 1)), pybamm.BaseModel(), {}
        )
        dup._user_options = {"only_in_dup": True}

        out = pybamm.Solution.from_sub_solutions([a.copy(), dup.copy()])
        folded = functools.reduce(operator.add, [a.copy(), dup.copy()])

        assert out.user_options == folded.user_options

    def test_from_sub_solutions_skipped_duplicate_excluded_from_variables_returned(
        self,
    ):
        # variables_returned must mirror __add__: a skipped duplicate's flag is
        # ignored because the short-circuit copies the running solution.
        import functools
        import operator

        a = pybamm.Solution(
            np.array([0.0, 0.5, 1.0]),
            np.tile(np.array([0.0, 0.5, 1.0]), (2, 1)),
            pybamm.BaseModel(),
            {},
        )
        dup = pybamm.Solution(
            np.array([1.0]), np.tile(np.array([1.0]), (2, 1)), pybamm.BaseModel(), {}
        )
        a.variables_returned = False
        dup.variables_returned = True

        out = pybamm.Solution.from_sub_solutions([a.copy(), dup.copy()])
        folded = functools.reduce(operator.add, [a.copy(), dup.copy()])

        assert out.variables_returned == folded.variables_returned

    def test_from_sub_solutions_skipped_duplicate_preserves_hermite(self):
        # Real segments are hermite; a trailing single-sample duplicate is not.
        # __add__ short-circuits the duplicate to a copy, so the result stays
        # hermite. The hermite flag must be derived from included segments only.
        import functools
        import operator

        a = pybamm.Solution(
            np.array([0.0, 0.5, 1.0]),
            np.tile(np.array([0.0, 0.5, 1.0]), (2, 1)),
            pybamm.BaseModel(),
            {},
            all_yps=np.tile(np.array([0.0, 0.5, 1.0]), (2, 1)),
        )
        b = pybamm.Solution(
            np.array([1.0, 1.5, 2.0]),
            np.tile(np.array([1.0, 1.5, 2.0]), (2, 1)),
            pybamm.BaseModel(),
            {},
            all_yps=np.tile(np.array([1.0, 1.5, 2.0]), (2, 1)),
        )
        dup = pybamm.Solution(
            np.array([2.0]), np.tile(np.array([2.0]), (2, 1)), pybamm.BaseModel(), {}
        )

        out = pybamm.Solution.from_sub_solutions([a.copy(), b.copy(), dup.copy()])
        folded = functools.reduce(operator.add, [a.copy(), b.copy(), dup.copy()])

        assert out.hermite_interpolation == folded.hermite_interpolation
        assert out.hermite_interpolation is True
        np.testing.assert_array_equal(
            concatenated_states(out.all_yps), concatenated_states(folded.all_yps)
        )

    def test_join_trailing_last_state_keeps_event_sensitivities(self):
        # Simulation carries last_state over a cycle whose steps are all infeasible;
        # it holds no event sensitivities, so the join keeps the solve's own
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        a = pybamm.InputParameter("a")
        model.rhs = {u: a + 0 * u, v: 2 * a + 0 * v}
        model.initial_conditions = {u: a, v: 3 * a}
        model.variables = {"u": u}
        solution = pybamm.IDAKLUSolver(output_variables=["u"]).solve(
            model,
            [0, 1],
            t_interp=np.array([0, 0.5, 1]),
            inputs={"a": 1.0},
            calculate_sensitivities=True,
        )
        carried_over = solution.last_state

        for joined in (
            solution + carried_over,
            pybamm.Solution.from_sub_solutions([solution, carried_over]),
        ):
            # u = a (1 + t) and v = a (3 + 2 t)
            np.testing.assert_allclose(
                joined.last_state.sensitivities["a"], [[2], [5]], rtol=1e-6
            )


class TestSolutionSolverStatistics:
    @staticmethod
    def _solution(start, statistics):
        t = np.linspace(start, start + 1, 5)
        solution = pybamm.Solution(t, np.tile(t, (2, 1)), pybamm.BaseModel(), {})
        solution.solver_statistics = statistics
        return solution

    def test_statistics_add_field_wise(self):
        total = pybamm.SolverStatistics(1, 2, 3, 4, 5) + pybamm.SolverStatistics(
            10, 20, 30, 40, 50
        )
        assert total == pybamm.SolverStatistics(11, 22, 33, 44, 55)
        assert pybamm.SolverStatistics() == pybamm.SolverStatistics(0, 0, 0, 0, 0)
        with pytest.raises(TypeError):
            pybamm.SolverStatistics() + 1

    def test_a_new_solution_has_no_statistics(self):
        t = np.linspace(0, 1)
        solution = pybamm.Solution(t, np.tile(t, (2, 1)), pybamm.BaseModel(), {})
        assert solution.solver_statistics is None

    def test_add_sums_statistics(self):
        first = self._solution(0, pybamm.SolverStatistics(1, 2, 3, 4, 5))
        second = self._solution(1, pybamm.SolverStatistics(10, 20, 30, 40, 50))
        assert (first + second).solver_statistics == pybamm.SolverStatistics(
            11, 22, 33, 44, 55
        )

    def test_add_is_none_when_a_side_has_no_statistics(self):
        statistics = pybamm.SolverStatistics(1, 2, 3, 4, 5)
        with_none_after = self._solution(0, statistics) + self._solution(1, None)
        assert with_none_after.solver_statistics is None
        with_none_before = self._solution(0, None) + self._solution(1, statistics)
        assert with_none_before.solver_statistics is None

    def test_copy_and_adding_nothing_keep_statistics(self):
        statistics = pybamm.SolverStatistics(1, 2, 3, 4, 5)
        solution = self._solution(0, statistics)
        assert solution.copy().solver_statistics == statistics
        assert (solution + None).solver_statistics == statistics
        assert (None + solution).solver_statistics == statistics
        assert (pybamm.EmptySolution() + solution).solver_statistics == statistics

    def test_from_sub_solutions_sums_statistics(self):
        solutions = [
            self._solution(i, pybamm.SolverStatistics(i, i, i, i, i)) for i in range(4)
        ]
        combined = pybamm.Solution.from_sub_solutions(solutions)
        assert combined.solver_statistics == pybamm.SolverStatistics(6, 6, 6, 6, 6)
        solutions[2].solver_statistics = None
        assert pybamm.Solution.from_sub_solutions(solutions).solver_statistics is None

    def test_add_sums_statistics_of_a_single_sample_duplicate(self):
        first = self._solution(0, pybamm.SolverStatistics(1, 2, 3, 4, 5))
        duplicate = pybamm.Solution(
            np.array([1.0]), np.ones((2, 1)), pybamm.BaseModel(), {}
        )
        duplicate.solver_statistics = pybamm.SolverStatistics(10, 20, 30, 40, 50)
        combined = first + duplicate
        assert combined.t[-1] == pytest.approx(1.0)
        assert combined.solver_statistics == pybamm.SolverStatistics(11, 22, 33, 44, 55)

    def test_from_sub_solutions_sums_statistics_of_a_skipped_duplicate(self):
        import functools
        import operator

        first = self._solution(0, pybamm.SolverStatistics(1, 1, 1, 1, 1))
        duplicate = pybamm.Solution(
            np.array([1.0]), np.ones((2, 1)), pybamm.BaseModel(), {}
        )
        duplicate.solver_statistics = pybamm.SolverStatistics(10, 10, 10, 10, 10)
        second = self._solution(1, pybamm.SolverStatistics(100, 100, 100, 100, 100))
        solutions = [first, duplicate, second]
        combined = pybamm.Solution.from_sub_solutions(solutions)
        folded = functools.reduce(operator.add, solutions)
        assert combined.solver_statistics == pybamm.SolverStatistics(
            111, 111, 111, 111, 111
        )
        assert folded.solver_statistics == combined.solver_statistics

    def test_first_and_last_state_report_no_work(self):
        solution = self._solution(0, pybamm.SolverStatistics(1, 2, 3, 4, 5))
        assert solution.first_state.solver_statistics == pybamm.SolverStatistics()
        assert solution.last_state.solver_statistics == pybamm.SolverStatistics()

    def test_statistics_stay_small_across_retained_states(self):
        # An experiment keeps a first and last state for every step
        solution = self._solution(0, pybamm.SolverStatistics(1, 2, 3, 4, 5))
        assert (
            solution.first_state.solver_statistics
            is solution.last_state.solver_statistics
        )
        assert not hasattr(solution.solver_statistics, "__dict__")

    def test_statistics_survive_pickling(self):
        statistics = pybamm.SolverStatistics(1, 2, 3, 4, 5)
        solution = self._solution(0, statistics)
        assert pickle.loads(pickle.dumps(solution)).solver_statistics == statistics

    def test_statistics_pickled_before_the_diffsol_fields_load(self):
        # Such a pickle holds a value for each of the five earlier fields only
        earlier_fields = (
            "number_of_steps",
            "number_of_linear_solver_setups",
            "number_of_nonlinear_solver_iterations",
            "number_of_nonlinear_solver_fails",
            "number_of_error_test_failures",
        )
        statistics = pybamm.SolverStatistics(1, 2, 3, 4, 5)
        state = [getattr(statistics, name) for name in earlier_fields]

        class EarlierPickle:
            def __reduce__(self):
                return object.__new__, (pybamm.SolverStatistics,), state

        loaded = pickle.loads(pickle.dumps(EarlierPickle()))
        assert loaded == statistics
        assert loaded + statistics == pybamm.SolverStatistics(2, 4, 6, 8, 10)

    def test_solution_pickled_before_slots_loads(self, caplog):
        solution = self._solution(0, pybamm.SolverStatistics(1, 2, 3, 4, 5))
        first_state = solution.first_state
        # A solution pickled before Solution had slots holds one dict, without
        # solver_statistics, with the cached first state under its name
        state = {
            name: getattr(solution, name)
            for cls in type(solution).__mro__
            for name in getattr(cls, "__slots__", ())
            if not name.startswith("__") and hasattr(solution, name)
        }
        del state["solver_statistics"], state["_first_state"], state["_last_state"]
        state["first_state"] = first_state
        # and perhaps with an attribute a caller attached
        state["label"] = "extra"

        class PreSlotsPickle:
            def __reduce__(self):
                return object.__new__, (pybamm.Solution,), state

        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            loaded = pickle.loads(pickle.dumps(PreSlotsPickle()))
        assert "Dropped attributes ['label']" in caplog.text
        assert not hasattr(loaded, "label")
        assert loaded.solver_statistics is None
        np.testing.assert_array_equal(loaded.t, solution.t)
        np.testing.assert_array_equal(
            loaded.first_state.all_ys[0], first_state.all_ys[0]
        )
        assert loaded.last_state.t[0] == pytest.approx(solution.t[-1])


def _join(join, solutions):
    if join == "add":
        return functools.reduce(operator.add, solutions)
    return pybamm.Solution.from_sub_solutions(solutions)


class TestJoinedSensitivities:
    """Joins of segments solved for sensitivities to different parameters.

    In each segment, solved from ``t0``, ``y = y0 exp(-k (t - t0))``.
    """

    _INPUTS = {"k": 0.3, "y0": 2.0}

    @staticmethod
    def _solve(t0, calculate_sensitivities, output_variables=None):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        model.rhs = {y: -pybamm.InputParameter("k") * y}
        model.initial_conditions = {y: pybamm.InputParameter("y0")}
        model.variables = {"y": y}
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10, atol=1e-12, output_variables=output_variables
        )
        return solver.solve(
            model,
            [t0, t0 + 1],
            t_interp=np.linspace(t0, t0 + 1, 6),
            inputs=TestJoinedSensitivities._INPUTS,
            calculate_sensitivities=calculate_sensitivities,
        )

    @pytest.mark.parametrize("join", ["add", "from_sub_solutions"])
    @pytest.mark.parametrize("output_variables", [None, ["y"]])
    def test_adjacent_times_keep_every_row(self, join, output_variables):
        first = self._solve(0, True, output_variables)
        later = self._solve(np.nextafter(1.0, np.inf), True, output_variables)
        joined = _join(join, [first, later])

        np.testing.assert_array_equal(joined.t, np.concatenate((first.t, later.t)))
        for name in self._INPUTS:
            np.testing.assert_array_equal(
                joined["y"].sensitivities[name],
                np.concatenate(
                    (first["y"].sensitivities[name], later["y"].sensitivities[name])
                ),
            )

    @pytest.mark.parametrize("output_variables", [None, ["y"]])
    def test_point_solutions_keep_their_own_rows(self, output_variables):
        solution = self._solve(0, True, output_variables)
        for point in (solution.first_state, solution.last_state):
            for snapshot in (point.first_state, point.last_state):
                np.testing.assert_array_equal(
                    snapshot.sensitivities["all"], point.sensitivities["all"]
                )

    @pytest.mark.parametrize("join", ["add", "from_sub_solutions"])
    @pytest.mark.parametrize("output_variables", [None, ["y"]])
    def test_a_join_with_some_parameters_in_common_has_no_sensitivities(
        self, join, output_variables
    ):
        first = self._solve(0, ["k"], output_variables)
        later = self._solve(1, True, output_variables)
        assert later.sensitivity_names == ["k", "y0"]

        joined = _join(join, [first, later])

        match = r"different parameters \(\['k'\]; \['k', 'y0'\]\)"
        assert joined.sensitivity_names == []
        with pytest.raises(pybamm.SolverError, match=match):
            _ = joined.sensitivities
        with pytest.raises(pybamm.SolverError, match=match):
            _ = joined["y"].sensitivities
        # A state at either end keeps its own segment's parameters
        k = self._INPUTS["k"]
        assert joined.first_state.sensitivity_names == ["k"]
        assert joined.last_state.sensitivity_names == ["k", "y0"]
        np.testing.assert_allclose(
            joined.last_state.sensitivities["y0"], [[np.exp(-k)]], rtol=1e-6
        )

    @pytest.mark.parametrize("join", ["add", "from_sub_solutions"])
    @pytest.mark.parametrize("output_variables", [None, ["y"]])
    @pytest.mark.parametrize("first_has_sensitivities", [True, False])
    def test_a_join_with_no_shared_parameter_has_no_sensitivities(
        self, join, output_variables, first_has_sensitivities
    ):
        first = self._solve(0, first_has_sensitivities, output_variables)
        later = self._solve(1, not first_has_sensitivities, output_variables)

        joined = _join(join, [first, later])

        match = r"different parameters"
        for solution in (joined, joined.copy(), joined + self._solve(2, True)):
            assert solution.sensitivity_names == []
            with pytest.raises(pybamm.SolverError, match=match):
                _ = solution.sensitivities
            with pytest.raises(pybamm.SolverError, match=match):
                _ = solution["y"].sensitivities
        # The values still join
        k, y0 = self._INPUTS["k"], self._INPUTS["y0"]
        np.testing.assert_allclose(
            joined["y"](np.array([0.4, 1.4])), y0 * np.exp(-k * 0.4), rtol=1e-6
        )

    def test_missing_input_values_are_rejected(self):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        model.rhs = {y: -pybamm.InputParameter("k") * y}
        model.initial_conditions = {y: 1}
        model.variables = {"ky": y * pybamm.InputParameter("k")}
        pybamm.Discretisation().process_model(model)
        t = np.linspace(0, 1, 5)
        # Sensitivities to "p", which none of the segment's inputs provide
        solution = pybamm.Solution(
            t,
            np.exp(-t)[np.newaxis, :],
            model,
            {"k": 1.0},
            all_sensitivities={"p": np.zeros((5, 1)), "all": np.zeros((5, 1))},
        )
        with pytest.raises(pybamm.SolverError, match=r"no input values for \['p'\]"):
            _ = solution["ky"].sensitivities

    def test_state_sensitivities_of_the_wrong_shape_are_rejected(self):
        solution = self._solve(0, True)
        solution._all_sensitivities = {
            key: [value[0][:, :1]] for key, value in solution._all_sensitivities.items()
        }
        with pytest.raises(
            pybamm.SolverError, match=r"state sensitivities have shape \(6, 1\)"
        ):
            _ = solution["y"].sensitivities

    def test_stacked_sensitivities_share_one_buffer(self):
        single = self._solve(0, True)
        joined = single + self._solve(1, True)
        for solution in (single, joined):
            sensitivities = solution.sensitivities
            for name in ["k", "y0"]:
                assert np.shares_memory(sensitivities[name], sensitivities["all"])
        # A single segment's sensitivities are not copied
        assert np.shares_memory(
            single.sensitivities["all"], single._all_sensitivities["all"][0]
        )

    def test_sensitivities_are_read_only(self):
        single = self._solve(0, True)
        joined = single + self._solve(1, True)
        expected = single["y"].sensitivities["k"].copy()

        for solution in (single, joined):
            for key in ["all", "k", "y0"]:
                with pytest.raises(ValueError, match=r"read-only"):
                    solution.sensitivities[key][:] = 0
        # The stored arrays, which a variable and a restart read, are unchanged
        single._variables.pop("y")
        np.testing.assert_array_equal(single["y"].sensitivities["k"], expected)
        assert single._all_sensitivities["all"][0].flags.writeable

    @pytest.mark.parametrize("output_variables", [None, ["y"]])
    def test_variable_sensitivities_of_a_solve_without_them(self, output_variables):
        solution = self._solve(0, False, output_variables)
        with pytest.raises(
            pybamm.SolverError,
            match=r"Variable 'y' has no sensitivities because its solve did not "
            r"calculate any",
        ):
            _ = solution["y"].sensitivities
