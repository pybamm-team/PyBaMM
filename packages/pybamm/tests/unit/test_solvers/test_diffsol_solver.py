"""General ``DiffsolSolver`` behaviour on small models."""

import _thread
import concurrent.futures
import contextlib
import logging
import multiprocessing
import pickle
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest
from hypothesis import given

import pybamm
from pybamm.solvers.observation import _native_segments
from pybamm.solvers.rust_lowering import RustModelLowering
from pybamm.solvers.variable_observer import NativeObserver
from tests.shared import get_broken_input_model as _broken_input_model
from tests.strategies import solve_settings
from tests.strategies.input_sweeps import decay_rate_sweeps


def _decay_model(with_event=False, with_input=False, input_initial_state=False):
    """``dv/dt = -v`` (or ``-k*v``) from 1 (or from ``k``), so every value is
    analytically known."""
    model = pybamm.BaseModel()
    v = pybamm.Variable("v")
    k = pybamm.InputParameter("k")
    model.rhs = {v: -k * v if with_input else -v}
    model.initial_conditions = {v: k if input_initial_state else 1.0}
    model.variables = {"v": v, "2v": 2 * v}
    if with_event:
        model.events = [pybamm.Event("v = 0.5", v - 0.5)]
    model.convert_to_format = "rust"
    pybamm.Discretisation().process_model(model)
    return model


class TestDiffsolOutputsOnlyStates:
    """Outputs-only solves must still expose observable first and last states."""

    def _solve_outputs(self, model, t_eval):
        solver = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10, output_variables=["2v"])
        return solver.solve(model, t_eval)

    def test_last_state_carries_the_terminal_state(self):
        sol = self._solve_outputs(_decay_model(), np.linspace(0, 1, 5))
        assert sol.termination == "final time"
        assert _native_segments(sol) is not None
        last = sol.last_state
        np.testing.assert_allclose(last["v"].data, np.exp(-1.0), rtol=1e-8)
        np.testing.assert_allclose(last["2v"].data, 2 * np.exp(-1.0), rtol=1e-8)

    def test_first_state_rebuilds_from_initial_conditions(self):
        sol = self._solve_outputs(_decay_model(), np.linspace(0, 1, 5))
        np.testing.assert_allclose(sol.first_state["v"].data, 1.0, rtol=1e-10)

    def test_event_terminated_last_state_is_the_root_state(self):
        sol = self._solve_outputs(_decay_model(with_event=True), np.linspace(0, 2, 9))
        assert sol.termination.startswith("event")
        np.testing.assert_allclose(sol.t[-1], np.log(2.0), rtol=1e-6)
        np.testing.assert_allclose(sol.last_state["v"].data, 0.5, rtol=1e-6)

    def test_last_state_matches_the_full_state_solve(self):
        t_eval = np.linspace(0, 1, 5)
        sol_out = self._solve_outputs(_decay_model(), t_eval)
        sol_full = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10).solve(
            _decay_model(), t_eval
        )
        # Integrator state vs dense interpolation: each errs at the solve tolerance.
        for solution in (sol_out, sol_full):
            np.testing.assert_allclose(
                solution.last_state["v"].data, np.exp(-1.0), rtol=1e-9
            )
        np.testing.assert_allclose(
            sol_out.last_state["v"].data,
            sol_full.last_state["v"].data,
            rtol=1e-8,
        )

    def _solve_outputs_with_sensitivities(self, model, t_eval):
        solver = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10, output_variables=["2v"])
        return solver.solve(
            model, t_eval, inputs={"k": 0.7}, calculate_sensitivities=True
        )

    def test_first_and_last_state_carry_state_sensitivities(self):
        # v = exp(-k t), so dv/dk = -t exp(-k t)
        sol = self._solve_outputs_with_sensitivities(
            _decay_model(with_input=True), np.linspace(0, 1, 5)
        )
        np.testing.assert_allclose(
            sol.first_state["v"].sensitivities["k"], 0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            sol.last_state["v"].sensitivities["k"], -np.exp(-0.7), rtol=1e-6
        )

    def test_event_terminated_last_state_carries_the_root_sensitivity(self):
        sol = self._solve_outputs_with_sensitivities(
            _decay_model(with_event=True, with_input=True), np.linspace(0, 2, 9)
        )
        assert sol.termination.startswith("event")
        t_root = np.log(2.0) / 0.7
        np.testing.assert_allclose(
            sol.last_state["v"].sensitivities["k"], -t_root * 0.5, rtol=1e-5
        )

    def test_a_sensitivity_solve_continues_from_an_outputs_only_step(self):
        model = _decay_model(with_input=True)
        solver = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10, output_variables=["2v"])
        kwargs = {"inputs": {"k": 0.7}, "calculate_sensitivities": True}
        sol = solver.step(None, model, 1.0, t_interp=np.linspace(0, 1, 5), **kwargs)
        sol = solver.step(sol, model, 1.0, t_interp=np.linspace(0, 1, 5), **kwargs)
        # 2v = 2 exp(-k t), so d(2v)/dk = -4 exp(-2 k) at t = 2
        np.testing.assert_allclose(
            sol["2v"].sensitivities["k"][-1], -4 * np.exp(-1.4), rtol=1e-6
        )


def _rate_switch_model(t_switch):
    """``dv/dt = -v``, doubling its rate at ``t_switch``."""
    model = pybamm.BaseModel()
    v = pybamm.Variable("v")
    model.rhs = {v: -(1 + (pybamm.t > t_switch)) * v}
    model.initial_conditions = {v: 1.0}
    model.variables = {"v": v}
    model.convert_to_format = "rust"
    pybamm.Discretisation().process_model(model)
    return model


def _rate_switch_exact(t, t_switch):
    return np.where(t <= t_switch, np.exp(-t), np.exp(-t_switch - 2 * (t - t_switch)))


class TestDiffsolTInterp:
    def test_t_interp_merges_with_a_multi_point_t_eval(self):
        t_eval = np.array([0.0, 0.5, 1.0])
        t_interp = np.linspace(0.0, 1.0, 21)
        sol = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10).solve(
            _decay_model(), t_eval, t_interp=t_interp
        )
        np.testing.assert_array_equal(sol.t, np.union1d(t_eval, t_interp))
        np.testing.assert_allclose(sol["v"](t_interp), np.exp(-t_interp), rtol=1e-8)

    def test_a_multi_point_t_eval_is_merged_with_the_default_grid(self):
        # Off-grid reads between distant stop times would be one long cubic.
        t_eval = np.array([0.0, 0.5, 1.0])
        sol = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10).solve(_decay_model(), t_eval)
        np.testing.assert_array_equal(
            sol.t, np.union1d(t_eval, np.linspace(0.0, 1.0, 100))
        )
        t_check = np.array([0.13, 0.31, 0.77])
        np.testing.assert_allclose(
            sol["v"](t_check), np.exp(-t_check), rtol=0, atol=1e-8
        )

    def test_empty_t_interp_keeps_t_eval(self):
        t_eval = np.linspace(0, 1, 5)
        sol = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10).solve(
            _decay_model(), t_eval, t_interp=np.array([])
        )
        np.testing.assert_array_equal(sol.t, t_eval)

    def test_bare_span_t_eval_densifies_the_output_grid(self):
        # A two-point solution would make every later sol[...](t) read a single chord.
        sol = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10).solve(_decay_model(), [0, 1])
        np.testing.assert_array_equal(sol.t, np.linspace(0.0, 1.0, 100))
        np.testing.assert_allclose(sol["v"](sol.t), np.exp(-sol.t), rtol=1e-8)

    def test_bare_span_off_grid_reads_are_not_a_chord(self):
        sol = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10).solve(_decay_model(), [0, 1])
        t_check = np.array([0.31, 0.5, 0.77])
        np.testing.assert_allclose(
            sol["v"](t_check), np.exp(-t_check), rtol=0, atol=2e-5
        )

    def test_bare_span_stays_dense_across_a_time_discontinuity(self):
        # Its stop time must not make the span read as an explicit three-point grid.
        sol = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10).solve(
            _rate_switch_model(0.5), [0, 1]
        )
        assert np.isin(np.linspace(0.0, 1.0, 100), sol.t).all()
        t_check = np.array([0.13, 0.49, 0.51, 0.77])
        np.testing.assert_allclose(
            sol["v"](t_check), _rate_switch_exact(t_check, 0.5), rtol=1e-8
        )

    def test_t_interp_is_shared_out_between_discontinuity_segments(self):
        # An input-dependent switch time is solved as two segments.
        t_interp = np.linspace(0.0, 1.0, 11)
        sol = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10).solve(
            _rate_switch_model(pybamm.InputParameter("t_switch")),
            np.array([0.0, 1.0]),
            inputs={"t_switch": 0.5},
            t_interp=t_interp,
        )
        assert len(sol.sub_solutions) == 2
        assert np.all(np.diff(sol.t) > 0)
        np.testing.assert_allclose(
            sol["v"](t_interp), _rate_switch_exact(t_interp, 0.5), rtol=1e-5
        )

    def test_outputs_only_rows_follow_the_merged_grid(self):
        t_eval = np.array([0.0, 1.0])
        t_interp = np.linspace(0.0, 1.0, 33)
        solver = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10, output_variables=["2v"])
        sol = solver.solve(_decay_model(), t_eval, t_interp=t_interp)
        np.testing.assert_allclose(
            sol["2v"](t_interp), 2.0 * np.exp(-t_interp), rtol=1e-8
        )


class TestDiffsolHermiteInterpolation:
    def _solve(self, model, t_eval, hermite=True, **solve_kwargs):
        solver = pybamm.DiffsolSolver(
            rtol=1e-10, atol=1e-10, hermite_interpolation=hermite
        )
        return solver.solve(model, t_eval, **solve_kwargs)

    def test_off_grid_reads_beat_the_chord(self):
        t_eval = np.linspace(0, 1, 6)
        t_check = t_eval[:-1] + 0.1  # knot-interval midpoints
        hermite = self._solve(_decay_model(), t_eval, t_interp=t_eval)
        linear = self._solve(_decay_model(), t_eval, hermite=False, t_interp=t_eval)
        hermite_error = np.max(np.abs(hermite["v"](t_check) - np.exp(-t_check)))
        linear_error = np.max(np.abs(linear["v"](t_check) - np.exp(-t_check)))
        assert hermite_error < 1e-5
        assert linear_error > 1e-3

    def test_yp_matches_the_analytic_derivative(self):
        sol = self._solve(_decay_model(), np.linspace(0, 1, 5))
        assert sol.hermite_interpolation
        # The t0 knot stores the consistent derivative; later ones are ~1e-9 off.
        np.testing.assert_allclose(sol.yp[0], -np.exp(-sol.t), rtol=1e-5)
        np.testing.assert_allclose(sol.yp[0][0], -1.0, rtol=1e-12)

    def test_disabling_hermite_reads_through_the_native_observer(self):
        sol = self._solve(_decay_model(), np.linspace(0, 1, 5), hermite=False)
        assert not sol.hermite_interpolation
        assert sol.all_yps is None
        assert isinstance(sol["v"]._observer, NativeObserver)
        np.testing.assert_allclose(sol["v"].entries, np.exp(-sol.t), rtol=1e-8)

    def test_a_diffsol_solve_leaves_how_an_idaklu_solution_is_read(self):
        model = _decay_model()
        idaklu = pybamm.IDAKLUSolver(options={"hermite_interpolation": False})
        earlier = idaklu.solve(model, np.linspace(0, 1, 5))
        before = earlier["v"]

        self._solve(model, np.linspace(0, 1, 5), hermite=False)
        earlier.update("v")

        assert type(earlier["v"]) is type(before)
        np.testing.assert_array_equal(earlier["v"].entries, before.entries)

    def test_a_dense_grid_keeps_the_derivatives(self):
        # As in IDAKLU, no output-column count drops the slopes cubic reads need.
        sol = self._solve(_decay_model(), [0, 1], t_interp=np.linspace(0, 1, 4097))
        assert sol.hermite_interpolation
        assert sol.all_yps is not None

    def test_hermite_observation_is_the_native_processed_variable(self):
        sol = self._solve(_decay_model(), np.linspace(0, 1, 5))
        assert not isinstance(sol["v"], pybamm.ProcessedVariableComputed)
        np.testing.assert_allclose(sol["v"].data, np.exp(-sol.t), rtol=1e-8)

    def test_outputs_only_solves_store_no_derivatives(self):
        solver = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10, output_variables=["2v"])
        sol = solver.solve(_decay_model(), np.linspace(0, 1, 5))
        assert sol.all_yps is None
        assert _native_segments(sol) is not None
        assert isinstance(sol.first_state["v"]._observer, NativeObserver)

    def test_the_event_root_column_carries_the_wound_back_slope(self):
        # Coarse grid, so the root at ln 2 lands mid-interval.
        sol = self._solve(_decay_model(with_event=True), np.linspace(0, 2, 5))
        assert sol.termination.startswith("event")
        np.testing.assert_allclose(sol.yp[0, -1], -0.5, rtol=1e-6)
        t_check = np.array([0.6, 0.69])
        np.testing.assert_allclose(
            sol["v"](t_check), np.exp(-t_check), rtol=0, atol=1e-5
        )

    def test_sensitivities_survive_the_native_hermite_path(self):
        sol = self._solve(
            _decay_model(with_input=True),
            np.linspace(0, 1, 9),
            inputs={"k": 0.5},
            calculate_sensitivities=True,
        )
        t = sol.t
        np.testing.assert_allclose(
            sol["v"].sensitivities["k"],
            -t * np.exp(-0.5 * t),
            rtol=1e-5,
            atol=1e-8,
        )

    def test_stepped_solve_keeps_hermite_across_segments(self):
        model = _decay_model()
        solver = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10)
        sol = None
        for _ in range(2):
            sol = solver.step(sol, model, dt=0.5, t_eval=np.linspace(0, 0.5, 6))
        assert sol.hermite_interpolation
        t_check = np.array([0.25, 0.75])
        np.testing.assert_allclose(
            sol["v"](t_check), np.exp(-t_check), rtol=0, atol=1e-6
        )

    def test_a_time_discontinuity_corner_is_not_smoothed(self):
        # Each side of the corner's ULP bracket must use its own branch's slope.
        solver = pybamm.DiffsolSolver(rtol=1e-8, atol=1e-8)
        sol = solver.solve(_ramp_then_hold_model(), np.linspace(0, 10, 11))
        t_check = np.array([4.75, 5.25])
        np.testing.assert_allclose(
            sol["v"](t_check), np.array([4.75, 5.0]), rtol=0, atol=1e-6
        )


class TestDiffsolStep:
    def test_stepped_solve_stays_observable_across_segments(self):
        model = _decay_model()
        solver = pybamm.DiffsolSolver(rtol=1e-10, atol=1e-10)
        sol = None
        for _ in range(2):
            sol = solver.step(sol, model, dt=0.5, t_eval=np.linspace(0, 0.5, 6))

        assert len(sol.sub_solutions) == 2
        assert _native_segments(sol) is not None
        # One on-grid point per segment, so grid interpolation adds no error.
        t_check = np.array([0.2, 0.7])
        np.testing.assert_allclose(sol["v"](t_check), np.exp(-t_check), rtol=1e-6)
        np.testing.assert_allclose(sol.last_state["v"].data, np.exp(-1.0), rtol=1e-6)


class TestDiffsolTerminationEvent:
    @pytest.mark.parametrize("output_variables", [None, ["2v"]])
    def test_the_solution_records_which_event_ended_it(self, output_variables):
        # The second event is crossed first, so the first one is not a lucky default.
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        model.rhs = {v: -v}
        model.initial_conditions = {v: 1.0}
        model.variables = {"v": v, "2v": 2 * v}
        model.events = [
            pybamm.Event("v = 0.1", v - 0.1),
            pybamm.Event("v = 0.5", v - 0.5),
        ]
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)

        solver = pybamm.DiffsolSolver(output_variables=output_variables)
        solution = solver.solve(model, np.linspace(0, 3, 31))
        assert solution.closest_event_idx == 1
        assert solution.termination == "event: v = 0.5"

    def test_an_event_on_a_time_derivative_is_refused(self):
        # diffsol's root function is given no state derivatives, unlike IDAKLU's
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        model.rhs = {v: -v}
        model.initial_conditions = {v: 1.0}
        model.events = [pybamm.Event("dv/dt > -0.5", v.diff(pybamm.t) + 0.5)]
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        with pytest.raises(pybamm.ModelError, match=r"Must provide a 'y_dot'"):
            pybamm.DiffsolSolver().solve(model, [0, 3])

    def test_a_voltage_cut_off_ends_a_battery_model_solve(self):
        params = pybamm.ParameterValues("Chen2020")
        params["Lower voltage cut-off [V]"] = 3.5
        model = pybamm.lithium_ion.SPMe()
        model.convert_to_format = "rust"
        sim = pybamm.Simulation(
            model, parameter_values=params, solver=pybamm.DiffsolSolver()
        )
        sol = sim.solve(np.linspace(0, 3600, 100))
        assert sol.termination.startswith("event:"), sol.termination
        assert float(sol.t[-1]) < 3600.0


class TestDiffsolFailureHandling:
    @pytest.mark.parametrize("on_failure", ["warn", "ignore"])
    def test_an_on_failure_needing_a_partial_solution_is_rejected(self, on_failure):
        with pytest.raises(pybamm.SolverError, match=r"on_failure must be 'error'"):
            pybamm.DiffsolSolver(on_failure=on_failure)

    def test_integrating_before_set_up_raises_solver_error(self):
        with pytest.raises(pybamm.SolverError, match=r"requires set_up\(\)"):
            pybamm.DiffsolSolver()._integrate(_decay_model(), np.array([0.0, 1.0]))

    def test_integration_failure_raises_solver_error(self):
        # dv/dt = v^2 with v(0) = 1 blows up at t = 1.
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        model.rhs = {v: v**2}
        model.initial_conditions = {v: 1.0}
        model.variables = {"v": v}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)

        with pytest.raises(pybamm.SolverError, match=r"diffsol error"):
            pybamm.DiffsolSolver().solve(model, np.linspace(0, 2, 10))

    def test_an_invalid_request_is_a_solver_error(self):
        with pytest.raises(pybamm.SolverError, match=r"^t_eval must be finite"):
            pybamm.DiffsolSolver().solve(_decay_model(), np.array([0.0, np.inf]))

    def test_a_failed_sensitivity_solve_is_a_solver_error(self):
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        model.rhs = {v: pybamm.InputParameter("k") * v**2}
        model.initial_conditions = {v: 1.0}
        model.variables = {"v": v}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)

        with pytest.raises(pybamm.SolverError, match=r"^input set 0: diffsol error"):
            pybamm.DiffsolSolver().solve(
                model,
                np.linspace(0, 2, 10),
                inputs={"k": 1.0},
                calculate_sensitivities=["k"],
            )


def _algebraic_model(z_guess, event=None):
    """``dv/dt = -v`` with ``0 = 2v - z - z^3``, consistent at ``z = 1``."""
    model = pybamm.BaseModel()
    v = pybamm.Variable("v")
    z = pybamm.Variable("z")
    model.rhs = {v: -v}
    model.algebraic = {z: 2 * v - z - z**3}
    model.initial_conditions = {v: 1.0, z: z_guess}
    model.variables = {"v": v, "z": z}
    if event is not None:
        name, expression = event
        model.events = [pybamm.Event(name, expression(z))]
    model.convert_to_format = "rust"
    pybamm.Discretisation().process_model(model)
    return model


def _exact_z(t):
    """The real root of ``z^3 + z = 2 exp(-t)``, by Cardano."""
    q = np.exp(-np.asarray(t))
    root = np.sqrt(q**2 + 1 / 27)
    return np.cbrt(q + root) + np.cbrt(q - root)


class TestDiffsolInitialConditions:
    """Events and stored derivatives use the consistent state, not the guess."""

    def test_native_initialisation_is_the_default(self):
        model = _algebraic_model(5.0)
        native = pybamm.DiffsolSolver()
        python = pybamm.DiffsolSolver(calc_ic=False)
        native.solve(model, [0, 1])
        python.solve(_algebraic_model(5.0), [0, 1])

        assert native._internal_initialisation
        assert native.root_method is None
        assert not python._internal_initialisation
        assert isinstance(python.root_method, pybamm.NonlinearSolver)

    @pytest.mark.parametrize("calc_ic", [True, False])
    def test_both_initialisations_reach_the_consistent_state(self, calc_ic):
        t_eval = np.linspace(0, 1, 6)
        solver = pybamm.DiffsolSolver(rtol=1e-8, atol=1e-8, calc_ic=calc_ic)
        sol = solver.solve(_algebraic_model(5.0), t_eval)
        np.testing.assert_allclose(sol["z"](t_eval), _exact_z(t_eval), rtol=1e-6)

    @pytest.mark.parametrize("root_method", ["lm", "hybr"])
    def test_a_generic_root_method_reaches_the_consistent_state(self, root_method):
        t_eval = np.linspace(0, 1, 6)
        solver = pybamm.DiffsolSolver(
            rtol=1e-8, atol=1e-8, calc_ic=False, root_method=root_method
        )
        sol = solver.solve(_algebraic_model(5.0), t_eval)
        np.testing.assert_allclose(sol["z"](t_eval), _exact_z(t_eval), rtol=1e-6)

    @pytest.mark.parametrize("calc_ic", [True, False])
    def test_off_grid_reads_in_the_first_interval_follow_the_solution(self, calc_ic):
        t_eval = np.linspace(0, 1, 6)
        solver = pybamm.DiffsolSolver(rtol=1e-6, atol=1e-6, calc_ic=calc_ic)
        sol = solver.solve(_algebraic_model(5.0), t_eval)
        # Inside the first output interval, so the reads lean on the stored t0 slope
        t_check = sol.t[1] * np.linspace(0.1, 0.9, 9)
        np.testing.assert_allclose(sol["z"](t_check), _exact_z(t_check), atol=2e-5)
        # dz/dt = 2 dv/dt / (1 + 3 z^2) = -0.5 at t = 0
        np.testing.assert_allclose(sol.yp[1, 0], -0.5, rtol=1e-6)

    @pytest.mark.parametrize("output_variables", [None, ["z"]])
    def test_a_guess_on_an_event_boundary_does_not_trip_it(self, output_variables):
        # The guess z = 0.5 sits exactly on the event; the consistent z = 1 does not.
        model = _algebraic_model(0.5, event=("z above 0.5", lambda z: z - 0.5))
        solver = pybamm.DiffsolSolver(output_variables=output_variables)
        sol = solver.solve(model, np.linspace(0, 0.1, 3))
        assert sol.termination == "final time"

    @pytest.mark.parametrize("calc_ic", [True, False])
    @pytest.mark.parametrize("output_variables", [None, ["z"]])
    def test_an_event_violated_at_the_consistent_state_raises(
        self, calc_ic, output_variables
    ):
        # The guess z = 0.5 clears the event; the consistent z = 1 violates it.
        model = _algebraic_model(0.5, event=("z below 0.9", lambda z: 0.9 - z))
        solver = pybamm.DiffsolSolver(
            calc_ic=calc_ic, output_variables=output_variables
        )
        with pytest.raises(
            pybamm.SolverError,
            match=re.escape("Events ['z below 0.9'] are non-positive at initial"),
        ):
            solver.solve(model, np.linspace(0, 1, 6))

    @pytest.mark.parametrize("output_variables", [None, ["z"]])
    def test_a_violation_only_diffsol_sees_raises_without_calc_ic(
        self, monkeypatch, output_variables
    ):
        # Stands in for a root solve that clears the event by less than diffsol's
        # own refinement then moves the state, so only the solve can name it.
        model = _algebraic_model(0.5, event=("z below 0.9", lambda z: 0.9 - z))
        solver = pybamm.DiffsolSolver(calc_ic=False, output_variables=output_variables)
        monkeypatch.setattr(
            solver, "_check_event_violation_on_initialisation", lambda *_: None
        )
        with pytest.raises(
            pybamm.SolverError,
            match=re.escape("Events ['z below 0.9'] are non-positive at initial"),
        ):
            solver.solve(model, np.linspace(0, 1, 6))

    def test_outputs_only_first_state_is_the_consistent_state(self):
        solver = pybamm.DiffsolSolver(output_variables=["z"])
        sol = solver.solve(_algebraic_model(5.0), np.linspace(0, 1, 6))
        np.testing.assert_allclose(sol.first_state["z"](0), 1.0, rtol=1e-6)
        np.testing.assert_allclose(sol.first_state["v"](0), 1.0, rtol=1e-12)

    @pytest.mark.parametrize("sensitivities", [False, ["k"]])
    def test_time_dependent_constraint_has_the_analytic_initial_slope(
        self, sensitivities
    ):
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        z = pybamm.Variable("z")
        model.rhs = {v: -pybamm.InputParameter("k") * v}
        # dz/dt = 1000 at t0 comes only from the constraint's time derivative
        model.algebraic = {z: z - 1000 * pybamm.t * (1 + 1000 * pybamm.t)}
        model.initial_conditions = {v: 1.0, z: 0.0}
        model.variables = {"v": v, "z": z}

        solution = pybamm.DiffsolSolver(rtol=1e-9, atol=1e-9).solve(
            model,
            np.array([0.0, 0.001, 0.01]),
            inputs={"k": 1.0},
            calculate_sensitivities=sensitivities,
        )

        np.testing.assert_allclose(solution.yp[1, 0], 1000.0, rtol=1e-12)
        # The first interval's reads lean on dz/dt(0): 6-55% off without the time derivative
        t_first = solution.t[1] * np.array([0.25, 0.5, 0.75])
        exact = 1000 * t_first * (1 + 1000 * t_first)
        np.testing.assert_allclose(solution["z"](t_first), exact, rtol=1e-9)


class TestDiffsolPickling:
    def test_a_solved_solver_pickles_and_solves_again(self):
        t_eval = np.linspace(0, 1, 10)
        solver = pybamm.DiffsolSolver()
        first = solver.solve(_decay_model(), t_eval)

        restored = pickle.loads(pickle.dumps(solver))
        assert restored._prepared_solver is None
        second = restored.solve(_decay_model(), t_eval)

        np.testing.assert_array_equal(second.y, first.y)


class TestDiffsolSolverOptions:
    def test_defaults_are_used_when_no_options_are_given(self):
        solver = pybamm.DiffsolSolver()
        assert solver._options == pybamm.DiffsolSolver.DEFAULT_OPTIONS

    def test_an_override_leaves_the_other_defaults_alone(self):
        solver = pybamm.DiffsolSolver(options={"max_error_test_failures": 7})
        assert solver._options["max_error_test_failures"] == 7
        untouched = set(pybamm.DiffsolSolver.DEFAULT_OPTIONS) - {
            "max_error_test_failures"
        }
        for key in untouched:
            assert solver._options[key] == pybamm.DiffsolSolver.DEFAULT_OPTIONS[key]

    def test_defaults_match_the_rust_defaults(self):
        # Catches silent drift in diffsol's OdeSolverOptions defaults on a bump.
        from pybamm.rust import default_solver_options

        assert pybamm.DiffsolSolver._INTEGRATOR_DEFAULTS == default_solver_options()

    def test_arguments_after_the_tolerances_are_keyword_only(self):
        # IDAKLUSolver orders them differently, so a positional call would mix them up.
        with pytest.raises(TypeError, match=r"positional argument"):
            pybamm.DiffsolSolver(1e-6, 1e-6, None)

    def test_an_unknown_option_is_rejected(self):
        # A typo would otherwise be dropped silently, leaving the default.
        with pytest.raises(pybamm.SolverError, match=r"Unknown diffsol solver option"):
            pybamm.DiffsolSolver(options={"max_error_test_failure": 7})

    def test_sensitivity_error_control_is_an_off_by_default_bool(self):
        options = pybamm.DiffsolSolver.DEFAULT_OPTIONS
        assert options["sensitivity_error_control"] is False
        with pytest.raises(pybamm.SolverError, match=r"must be a bool"):
            pybamm.DiffsolSolver(options={"sensitivity_error_control": 1})

    def test_the_step_budget_default_is_idaklus_not_diffsols(self):
        # diffsol's own 5000 would fail a long drive cycle that IDAKLU solves.
        assert pybamm.DiffsolSolver.DEFAULT_OPTIONS["max_number_timesteps"] == 100000

    def test_options_reach_the_integrator(self):
        model = _decay_model()
        starved = pybamm.DiffsolSolver(
            options={"max_nonlinear_solver_failures": 0, "min_timestep": 0.5}
        )
        with pytest.raises(pybamm.SolverError, match=r"diffsol error"):
            starved.solve(model, np.linspace(0, 1, 5))

        assert pybamm.DiffsolSolver().solve(model, np.linspace(0, 1, 5)) is not None

    def test_the_step_budget_option_reaches_diffsol(self):
        solver = pybamm.DiffsolSolver(options={"max_number_timesteps": 3})
        with pytest.raises(
            pybamm.SolverError, match=r"maximum number of timesteps \(3\)"
        ):
            solver.solve(_decay_model(), np.array([0.0, 2.0]))

    def test_an_out_of_range_option_is_rejected_by_the_solver(self):
        model = _decay_model()
        solver = pybamm.DiffsolSolver(options={"nonlinear_solver_tolerance": -1.0})
        with pytest.raises(pybamm.SolverError, match=r"nonlinear_solver_tolerance"):
            solver.solve(model, np.linspace(0, 1, 5))

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("max_nonlinear_solver_iterations", -1),
            ("max_error_test_failures", 2.5),
            ("max_nonlinear_solver_failures", True),
            ("update_jacobian_after_steps", 10**30),
            ("min_timestep", None),
            ("min_timestep", "1e-3"),
            ("max_timestep_growth", "2"),
            ("pi_control_integral", False),
        ],
    )
    def test_an_option_of_the_wrong_type_is_rejected_up_front(self, name, value):
        with pytest.raises(pybamm.SolverError, match=rf"^{name} must be"):
            pybamm.DiffsolSolver(options={name: value})

    def test_numpy_scalars_and_an_unset_bound_reach_the_integrator(self):
        solver = pybamm.DiffsolSolver(
            options={
                "max_error_test_failures": np.int64(7),
                "min_timestep": np.float32(1e-10),
                "max_timestep_growth": None,
            }
        )
        options = solver._integrator_options()
        assert type(options["max_error_test_failures"]) is int
        assert type(options["min_timestep"]) is float
        assert options["max_timestep_growth"] is None
        solution = solver.solve(_decay_model(), np.linspace(0, 1, 5))
        np.testing.assert_allclose(solution["v"].data, np.exp(-solution.t), rtol=1e-3)

    @pytest.mark.parametrize(
        ("rtol", "atol"), [(-1e-6, 1e-6), (1e-6, np.nan)], ids=["rtol", "atol"]
    )
    def test_an_invalid_tolerance_is_rejected_by_the_solver(self, rtol, atol):
        model = _decay_model()
        solver = pybamm.DiffsolSolver(rtol=rtol, atol=atol)
        with pytest.raises(pybamm.SolverError, match=r"not a valid tolerance"):
            solver.solve(model, np.linspace(0, 1, 5))

    def test_a_failed_set_up_keeps_the_last_good_one(self):
        model = _decay_model()
        solver = pybamm.DiffsolSolver()
        solver.solve(model, np.linspace(0, 1, 5))
        kept = (solver._prepared_solver, solver._output_assembly)
        other_model = _decay_model(with_event=True)
        pybamm.DiffsolSolver().solve(other_model, np.linspace(0, 1, 5))

        solver.rtol = -1e-6
        with pytest.raises(pybamm.SolverError, match=r"not a valid tolerance"):
            solver._set_up_rust_integrator(
                model, RustModelLowering.current(other_model).compiled
            )

        now = (solver._prepared_solver, solver._output_assembly)
        assert all(got is want for got, want in zip(now, kept, strict=True))

    @pytest.mark.parametrize("rtol", ["tight", None])
    def test_a_relative_tolerance_that_is_no_number_is_rejected(self, rtol):
        solver = pybamm.DiffsolSolver(rtol=rtol)
        with pytest.raises(pybamm.SolverError, match=r"rtol must be a number"):
            solver.solve(_decay_model(), np.linspace(0, 1, 5))


def _solve_both_ways(inputs_list, num_threads, t_eval, with_event=True):
    """The same sweep solved at ``num_threads`` and serially."""
    parallel = pybamm.DiffsolSolver(
        rtol=1e-8, atol=1e-10, options={"num_threads": num_threads}
    ).solve(
        _decay_model(with_event=with_event, with_input=True), t_eval, inputs=inputs_list
    )
    serial = pybamm.DiffsolSolver(rtol=1e-8, atol=1e-10).solve(
        _decay_model(with_event=with_event, with_input=True), t_eval, inputs=inputs_list
    )
    return parallel, serial


def _assert_sweeps_identical(parallel, serial):
    """Bit-identical, not close: the batch fans out over the same entry point."""
    for i, (got, want) in enumerate(zip(parallel, serial, strict=True)):
        np.testing.assert_array_equal(got.t, want.t, err_msg=f"set {i} times")
        np.testing.assert_array_equal(got.y, want.y, err_msg=f"set {i} states")
        assert got.termination == want.termination, f"set {i} termination"
        assert (
            got.solver_statistics.number_of_steps
            == want.solver_statistics.number_of_steps
        ), f"set {i} step count"


class TestDiffsolNumThreads:
    """``num_threads`` solves that many input sets at once."""

    @staticmethod
    def _sweep(n):
        return [{"k": 0.3 * (i + 1)} for i in range(n)]

    def test_a_batch_that_cannot_start_raises_a_solver_error(self):
        class NoPool:
            def solve_batch(self, *args, **kwargs):
                raise pybamm.rust.IntegrationError("could not build a rayon pool")

        model = _decay_model(with_input=True)
        solver = pybamm.DiffsolSolver(options={"num_threads": 2})
        solver.solve(model, [0, 1], inputs=self._sweep(2))
        solver._prepared_solver = NoPool()
        with pytest.raises(pybamm.SolverError, match=r"could not build a rayon pool"):
            solver.solve(model, [0, 1], inputs=self._sweep(2))

    @pytest.mark.parametrize("num_threads", [1, 2, 8])
    @pytest.mark.parametrize("with_event", [False, True])
    def test_a_parallel_sweep_is_identical_to_the_serial_one(
        self, num_threads, with_event
    ):
        parallel, serial = _solve_both_ways(
            self._sweep(6), num_threads, np.linspace(0, 3, 40), with_event=with_event
        )
        _assert_sweeps_identical(parallel, serial)

    @pytest.mark.parametrize(
        "input_initial_state", [False, True], ids=["v(0) = 1", "v(0) = k"]
    )
    def test_a_parallel_sensitivity_sweep_is_identical_to_the_serial_one(
        self, input_initial_state
    ):
        inputs_list = self._sweep(4)

        def solve(num_threads):
            return pybamm.DiffsolSolver(
                rtol=1e-8, atol=1e-10, options={"num_threads": num_threads}
            ).solve(
                _decay_model(with_input=True, input_initial_state=input_initial_state),
                np.linspace(0, 3, 40),
                inputs=inputs_list,
                calculate_sensitivities=True,
            )

        for inputs, got, want in zip(inputs_list, solve(4), solve(1), strict=True):
            np.testing.assert_array_equal(
                got.sensitivities["k"], want.sensitivities["k"]
            )
            k, t = inputs["k"], got.t
            v0, dv0_dk = (k, 1.0) if input_initial_state else (1.0, 0.0)
            # v = v0 exp(-k t), so dv/dk = (dv0/dk - v0 t) exp(-k t)
            np.testing.assert_allclose(
                np.ravel(got.sensitivities["k"]),
                (dv0_dk - v0 * t) * np.exp(-k * t),
                rtol=1e-5,
                atol=1e-8,
            )

    @solve_settings
    @given(rates=decay_rate_sweeps())
    def test_a_batch_is_indistinguishable_from_the_serial_loop(self, rates):
        parallel, serial = _solve_both_ways(
            [{"k": rate} for rate in rates], 4, np.linspace(0, 3, 40)
        )
        _assert_sweeps_identical(parallel, serial)

    def test_results_follow_input_order_not_completion_order(self):
        # Descending solve cost, so returning completion order would reverse it.
        t_eval = np.linspace(0, 3, 40)
        inputs_list = [{"k": k} for k in (0.1, 0.5, 2.0, 9.0)]
        solutions = pybamm.DiffsolSolver(
            rtol=1e-10, atol=1e-12, options={"num_threads": 4}
        ).solve(_decay_model(with_input=True), t_eval, inputs=inputs_list)

        for inputs, solution in zip(inputs_list, solutions, strict=True):
            assert solution.all_inputs[0] == inputs
            np.testing.assert_allclose(
                solution["v"](t_eval),
                np.exp(-inputs["k"] * t_eval),
                rtol=1e-6,
                atol=1e-12,
            )

    @pytest.mark.parametrize("num_threads", [1, 4])
    def test_every_failing_set_is_named_whether_batched_or_serial(self, num_threads):
        model = _broken_input_model()
        inputs_list = [{"k": k} for k in (1.0, -1.0, 2.0, -2.0, 3.0)]
        solver = pybamm.DiffsolSolver(options={"num_threads": num_threads})
        with pytest.raises(pybamm.SolverError) as excinfo:
            solver.solve(model, np.linspace(0, 1, 10), inputs=inputs_list)
        message = str(excinfo.value)
        assert re.findall(r"input set (\d+): diffsol error", message) == ["1", "3"]

    def test_a_single_input_set_failure_is_named(self):
        with pytest.raises(pybamm.SolverError, match=r"^input set 0: diffsol error"):
            pybamm.DiffsolSolver().solve(
                _broken_input_model(), np.linspace(0, 1, 10), inputs=[{"k": -1.0}]
            )

    def test_one_pool_is_shared_by_every_solver_of_the_same_width(self):
        from pybamm.rust._core import _pool_ids

        t_eval = np.linspace(0, 1, 10)
        inputs_list = self._sweep(8)
        first = pybamm.DiffsolSolver(options={"num_threads": 8})
        first.solve(_decay_model(with_input=True), t_eval, inputs=inputs_list)
        pool_id = _pool_ids()[8]

        second = pybamm.DiffsolSolver(options={"num_threads": 8})
        second.solve(_decay_model(with_input=True), t_eval, inputs=inputs_list)
        assert _pool_ids()[8] == pool_id

    def test_a_single_set_solves_serially_whatever_num_threads(self):
        from pybamm.rust._core import _pool_ids

        # A width no other test uses, so only this solve could build its pool.
        pybamm.DiffsolSolver(options={"num_threads": 5}).solve(
            _decay_model(with_input=True), np.linspace(0, 3, 40), inputs={"k": 0.6}
        )
        assert 5 not in _pool_ids()

    @pytest.mark.skipif(
        "fork" not in multiprocessing.get_all_start_methods(), reason="needs fork"
    )
    def test_a_forked_child_builds_its_own_pool(self):
        # Fork a fresh interpreter: a fork of the test process stops OpenBLAS
        # restarting its threads, and a later JAX solve there deadlocks on its lock
        script = textwrap.dedent(
            """
            import multiprocessing
            import sys

            import numpy as np

            import pybamm


            def solve():
                model = pybamm.BaseModel()
                v = pybamm.Variable("v")
                model.rhs = {v: -pybamm.InputParameter("k") * v}
                model.initial_conditions = {v: 1.0}
                model.convert_to_format = "rust"
                pybamm.Discretisation().process_model(model)
                pybamm.DiffsolSolver(options={"num_threads": 3}).solve(
                    model,
                    np.linspace(0, 1, 10),
                    inputs=[{"k": 0.3 * (i + 1)} for i in range(4)],
                )


            if __name__ == "__main__":
                # Solve first, so the child inherits the parent's pool and not its workers
                solve()
                child = multiprocessing.get_context("fork").Process(target=solve)
                child.start()
                child.join(timeout=60)
                if child.is_alive():
                    child.kill()
                    child.join()
                    sys.exit("the forked child hung on the pool it inherited")
                sys.exit(child.exitcode)
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert result.returncode == 0, result.stderr

    def test_the_default_builds_no_pool_at_all(self):
        from pybamm.rust._core import _pool_ids

        pybamm.DiffsolSolver().solve(
            _decay_model(with_input=True), np.linspace(0, 1, 10), inputs=self._sweep(4)
        )
        assert 1 not in _pool_ids()

    def test_pools_are_keyed_on_the_configured_width_not_the_sweep(self):
        from pybamm.rust._core import _pool_ids

        # The cache is process-wide, so only the keys this solver adds are ours.
        before = set(_pool_ids())
        model = _decay_model(with_input=True)
        solver = pybamm.DiffsolSolver(options={"num_threads": 7})
        for n_sets in (2, 3):
            solver.solve(model, np.linspace(0, 1, 10), inputs=self._sweep(n_sets))
        added = set(_pool_ids()) - before
        assert 7 in _pool_ids()
        assert added.isdisjoint({2, 3})

    def test_the_binding_rejects_zero_threads(self):
        # rayon reads a zero-width pool as one worker per CPU
        solver = pybamm.DiffsolSolver()
        solver.solve(_decay_model(with_input=True), [0, 1], inputs={"k": 0.3})
        prepared = solver._prepared_solver
        t = np.array([0.0, 1.0])
        y0, inputs = np.ones((2, 1)), np.full((2, 1), 0.3)
        with pytest.raises(ValueError, match=r"num_threads must be at least 1"):
            prepared.solve_batch(t, t, y0, inputs, 0)

    def test_the_binding_rejects_batch_arguments_of_different_widths(self):
        solver = pybamm.DiffsolSolver()
        solver.solve(_decay_model(with_input=True), [0, 1], inputs={"k": 0.3})
        prepared = solver._prepared_solver
        t = np.array([0.0, 1.0])
        y0, inputs = np.ones((2, 1)), np.full((3, 1), 0.3)
        with pytest.raises(
            ValueError, match=r"2 initial state\(s\) and 3 input vector"
        ):
            prepared.solve_batch(t, t, y0, inputs, 1)

    @pytest.mark.parametrize("num_threads", [0, -1, 2.5, "4", True, None, 10**30])
    def test_a_num_threads_that_is_not_a_count_is_rejected(self, num_threads):
        with pytest.raises(pybamm.SolverError, match=r"num_threads must be an integer"):
            pybamm.DiffsolSolver(options={"num_threads": num_threads})

    def test_num_threads_does_not_reach_the_integrator_options(self):
        solver = pybamm.DiffsolSolver(options={"num_threads": 4})
        assert "num_threads" not in solver._integrator_options()
        assert set(solver._integrator_options()) == set(
            pybamm.DiffsolSolver._INTEGRATOR_DEFAULTS
        )


class TestDiffsolIntegrationTime:
    def test_each_set_gets_its_own_integration_time(self):
        # Batched wall clocks overlap, so a Python timer would report the batch time.
        inputs_list = [{"k": 0.3 * (i + 1)} for i in range(4)]
        solutions = pybamm.DiffsolSolver(options={"num_threads": 4}).solve(
            _decay_model(with_input=True), np.linspace(0, 2, 30), inputs=inputs_list
        )
        times = [solution.integration_time for solution in solutions]
        assert all(time > 0 for time in times)
        assert len(set(times)) > 1

    def test_the_reported_time_covers_setup_and_integration(self):
        solution = pybamm.DiffsolSolver().solve(_decay_model(), np.linspace(0, 2, 30))
        statistics = solution.solver_statistics
        assert solution.integration_time >= (
            statistics.ic_time_secs + statistics.solver_setup_time_secs
        )


def _python_callable(x):
    return x


class TestDiffsolModelFormat:
    def test_a_casadi_model_is_converted_with_a_warning(self, caplog):
        model = _decay_model()
        model.convert_to_format = "casadi"
        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            pybamm.DiffsolSolver().solve(model, np.linspace(0, 1, 5))
        assert "converts Unnamed model from convert_to_format='casadi'" in caplog.text
        assert model.convert_to_format == "rust"


class TestDiffsolUnsupportedModels:
    def test_a_custom_lowering_error_is_kept_as_the_cause(self, mocker):
        class LoweringError(NotImplementedError):
            def __init__(self, message, *, operator):
                super().__init__(message)
                self.operator = operator

        refused = LoweringError("unsupported operator", operator="custom")
        mocker.patch.object(pybamm.BaseSolver, "set_up", side_effect=refused)
        model = pybamm.BaseModel()
        model.convert_to_format = "casadi"

        with pytest.raises(
            NotImplementedError, match=r"use pybamm\.IDAKLUSolver"
        ) as info:
            pybamm.DiffsolSolver().set_up(model)
        assert info.value.__cause__ is refused
        assert model.convert_to_format == "casadi"

    def test_an_expression_rust_cannot_lower_points_at_idaklu(self):
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        model.rhs = {v: -pybamm.Function(_python_callable, v)}
        model.initial_conditions = {v: 1.0}
        model.variables = {"v": v}
        model.convert_to_format = "casadi"
        pybamm.Discretisation().process_model(model)

        with pytest.raises(NotImplementedError, match=r"use pybamm\.IDAKLUSolver"):
            pybamm.DiffsolSolver().solve(model, np.linspace(0, 1, 5))
        # The advice holds: the model keeps its format, so IDAKLUSolver solves it
        assert model.convert_to_format == "casadi"
        solution = pybamm.IDAKLUSolver().solve(model, np.linspace(0, 1, 5))
        np.testing.assert_allclose(
            solution["v"](solution.t), np.exp(-solution.t), rtol=1e-3
        )

    def test_an_expression_the_rust_core_refuses_keeps_its_class(self):
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        k = pybamm.InputParameter("k")
        # Python lowers the product, but the core takes only a constant matrix on the left
        model.rhs = {v: -((k * pybamm.Matrix([[1.0]])) @ v)}
        model.initial_conditions = {v: 1.0}
        pybamm.Discretisation().process_model(model)

        with pytest.raises(
            pybamm.rust.UnsupportedExpressionError, match=r"use pybamm\.IDAKLUSolver"
        ):
            pybamm.DiffsolSolver().solve(model, [0, 1], inputs={"k": 1.0})


class TestDiffsolSensitivityConfigErrors:
    def test_unknown_sensitivity_parameter_is_a_single_clear_error(self):
        model = _decay_model(with_input=True)
        with pytest.raises(
            pybamm.SolverError,
            match=r"Cannot calculate sensitivities with respect to \['not_an_input'\]",
        ):
            pybamm.DiffsolSolver().solve(
                model,
                np.linspace(0, 1, 5),
                inputs={"k": 1.0},
                calculate_sensitivities=["not_an_input"],
            )


def _two_scale_model():
    """``du/dt = -u`` and ``dw/dt = -w`` with ``u`` at O(1) and ``w`` at O(1e4)."""
    model = pybamm.BaseModel()
    u = pybamm.Variable("u")
    w = pybamm.Variable("w")
    model.rhs = {u: -u, w: -w}
    model.initial_conditions = {u: 1.0, w: 1e4}
    model.variables = {"u": u, "w": w}
    model.convert_to_format = "rust"
    pybamm.Discretisation().process_model(model)
    return model


@pytest.mark.parametrize("solver_class", [pybamm.DiffsolSolver, pybamm.IDAKLUSolver])
class TestPerStateAtol:
    def _steps(self, solver_class, atol):
        solution = solver_class(rtol=1e-6, atol=atol).solve(
            _two_scale_model(), np.linspace(0, 1, 5)
        )
        return solution.solver_statistics.number_of_steps

    def test_a_uniform_array_matches_the_scalar(self, solver_class):
        t_eval = np.linspace(0, 1, 5)
        scalar = solver_class(rtol=1e-8, atol=1e-8).solve(_two_scale_model(), t_eval)
        array = solver_class(rtol=1e-8, atol=np.full(2, 1e-8)).solve(
            _two_scale_model(), t_eval
        )
        np.testing.assert_array_equal(array["u"](t_eval), scalar["u"](t_eval))
        np.testing.assert_array_equal(array["w"](t_eval), scalar["w"](t_eval))

    def test_every_entry_reaches_its_own_state(self, solver_class):
        loose = self._steps(solver_class, np.full(2, 1e-1))
        assert self._steps(solver_class, 1e-1) == loose
        assert self._steps(solver_class, np.array([1e-12, 1e-1])) > loose
        assert self._steps(solver_class, np.array([1e-1, 1e-12])) > loose

    def test_a_per_state_model_atol_wins_over_the_solvers(self, solver_class):
        model = _two_scale_model()
        model.atol = np.full(2, 1e-1)
        solution = solver_class(rtol=1e-6, atol=1e-12).solve(
            model, np.linspace(0, 1, 5)
        )
        loose = self._steps(solver_class, 1e-1)
        assert solution.solver_statistics.number_of_steps == loose
        assert loose < self._steps(solver_class, 1e-12)

    def test_a_per_state_atol_survives_a_dae_solve(self, solver_class):
        # The initial-condition root solver takes a scalar tolerance, not the array.
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        z = pybamm.Variable("z")
        model.rhs = {u: -u}
        model.algebraic = {z: z - 2 * u}
        model.initial_conditions = {u: 1.0, z: 2.0}
        model.variables = {"u": u, "z": z}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)

        t_eval = np.linspace(0, 1, 5)
        solution = solver_class(rtol=1e-8, atol=np.array([1e-9, 1e-7])).solve(
            model, t_eval
        )
        np.testing.assert_allclose(
            solution["z"](t_eval), 2 * np.exp(-t_eval), rtol=1e-6
        )

    def test_a_config_round_trip_keeps_the_per_state_atol(self, solver_class):
        # to_config puts the array through JSON, which has no arrays to put back.
        atol = np.array([1e-1, 1e-12])
        restored = pybamm.BaseSolver.from_config(
            solver_class(rtol=1e-6, atol=atol).to_config()
        )
        assert self._steps(solver_class, restored.atol) == self._steps(
            solver_class, atol
        )

    def test_a_wrong_width_atol_is_rejected(self, solver_class):
        solver = solver_class(atol=np.full(3, 1e-6))
        with pytest.raises(pybamm.SolverError, match=r"shape \(3,\) but \(2,\)"):
            solver.solve(_two_scale_model(), np.linspace(0, 1, 5))

    def test_a_wrong_width_atol_is_refused_before_anything_compiles(self, solver_class):
        model = _two_scale_model()
        with pytest.raises(pybamm.SolverError, match=r"shape \(3,\) but \(2,\)"):
            solver_class(atol=np.full(3, 1e-6)).set_up(model)
        assert RustModelLowering.current(model) is None

    @pytest.mark.parametrize(
        ("bad_atol", "message"),
        [
            ("tight", r"must be a float, or a list, tuple or array"),
            (["tight", "loose"], r"must be real numbers"),
            (np.array(["tight", "loose"]), r"must be real numbers"),
            ([True, 1e-6], r"not booleans"),
        ],
    )
    def test_a_non_numeric_atol_is_rejected(self, solver_class, bad_atol, message):
        solver = solver_class(atol=bad_atol)
        with pytest.raises(pybamm.SolverError, match=message):
            solver.solve(_two_scale_model(), np.linspace(0, 1, 5))


def _ramp_then_hold_model():
    """``dv/dt = 1`` until t = 5 and 0 after, so ``v(t) = min(t, 5)``."""
    model = pybamm.BaseModel()
    v = pybamm.Variable("v")
    model.rhs = {v: pybamm.t < 5}
    model.initial_conditions = {v: pybamm.Scalar(0)}
    model.variables = {"v": v}
    model.convert_to_format = "rust"
    pybamm.Discretisation().process_model(model)
    return model


def _algebraic_jump_model(rate=0.1, terminate=False):
    """``dv/dt = -rate v`` with ``z = v`` until t = 0.5 and ``z = -v`` after."""
    model = pybamm.BaseModel()
    v = pybamm.Variable("v")
    z = pybamm.Variable("z")
    model.rhs = {v: -rate * v}
    model.algebraic = {z: z - v * (1 - 2 * (pybamm.t > 0.5))}
    model.initial_conditions = {v: 1.0, z: 1.0}
    model.variables = {"v": v, "z": z}
    if terminate:
        model.events = [pybamm.Event("positive z", z)]
    model.convert_to_format = "rust"
    pybamm.Discretisation().process_model(model)
    return model


def _switch_at_the_end_model(switch):
    """``dv/dt = -v/10`` with ``z = v * switch(t)``, for a switch that flips at the end."""
    model = pybamm.BaseModel()
    v = pybamm.Variable("v")
    z = pybamm.Variable("z")
    model.rhs = {v: -0.1 * v}
    model.algebraic = {z: z - v * switch(pybamm.t)}
    model.initial_conditions = {v: 1.0, z: 1.0}
    model.variables = {"v": v, "z": z}
    model.convert_to_format = "rust"
    pybamm.Discretisation().process_model(model)
    return model


def _jump_just_after_start_model():
    """``dv/dt = -k v`` with ``z`` stepping from 0 to 1 at t = 1e-8."""
    model = pybamm.BaseModel()
    v = pybamm.Variable("v")
    z = pybamm.Variable("z")
    model.rhs = {v: -pybamm.InputParameter("k") * v}
    model.algebraic = {z: z - (pybamm.t > 1e-8)}
    model.initial_conditions = {v: 1.0, z: 0.0}
    model.variables = {"v": v, "z": z}
    model.convert_to_format = "rust"
    pybamm.Discretisation().process_model(model)
    return model


class TestDiffsolTimeDiscontinuities:
    """A constant time discontinuity reaches diffsol as a stop time, as for IDAKLU."""

    @pytest.mark.parametrize(
        "solver_class", [pybamm.DiffsolSolver, pybamm.IDAKLUSolver]
    )
    def test_a_heaviside_in_time_is_solved_in_one_pass(self, solver_class):
        solver = solver_class(rtol=1e-8, atol=1e-8)
        solution = solver.solve(_ramp_then_hold_model(), np.linspace(0, 10, 21))

        assert len(solution.sub_solutions) == 1
        np.testing.assert_allclose(
            solution["v"](np.array([2.5, 5.0, 7.5])),
            np.array([2.5, 5.0, 5.0]),
            rtol=1e-6,
            atol=1e-6,
        )

    @pytest.mark.parametrize(
        "solver_class", [pybamm.DiffsolSolver, pybamm.IDAKLUSolver]
    )
    def test_an_algebraic_jump_restarts_on_the_new_branch(self, solver_class):
        solver = solver_class(rtol=1e-8, atol=1e-8)
        solution = solver.solve(_algebraic_jump_model(), np.linspace(0, 2, 9))

        t_check = np.array([0.4, 0.5, 0.6, 1.0, 2.0])
        v = np.exp(-0.1 * t_check)
        np.testing.assert_allclose(solution["v"](t_check), v, rtol=1e-6)
        np.testing.assert_allclose(
            solution["z"](t_check), np.where(t_check > 0.5, -v, v), rtol=1e-6
        )

    @pytest.mark.parametrize("output_variables", [None, ["z"]])
    @pytest.mark.parametrize("sensitivities", [False, ["k"]])
    def test_an_algebraic_jump_terminates_when_it_exceeds_an_event(
        self, output_variables, sensitivities
    ):
        model = _algebraic_jump_model(rate=pybamm.InputParameter("k"), terminate=True)
        solution = pybamm.DiffsolSolver(output_variables=output_variables).solve(
            model,
            np.linspace(0, 2, 9),
            inputs={"k": 0.1},
            calculate_sensitivities=sensitivities,
        )

        assert solution.termination == "event: positive z"
        assert solution.t[-1] > 0.5
        np.testing.assert_allclose(solution.t[-1], 0.5, rtol=0, atol=1e-15)
        np.testing.assert_allclose(
            solution["z"](solution.t[-1]), -np.exp(-0.05), rtol=1e-5
        )
        np.testing.assert_allclose(
            solution.last_state["v"](solution.t[-1]), np.exp(-0.05), rtol=1e-5
        )

    @pytest.mark.parametrize(
        ("switch", "t_end"),
        [
            (lambda t: 1 - 2 * (t >= 0.5), 0.5),
            # A sawtooth drive whose span is a whole number of periods.
            (lambda t: 1 + t % 0.25, 1.0),
        ],
        ids=["heaviside", "sawtooth"],
    )
    def test_a_switch_at_the_final_time_restarts_on_its_far_side(self, switch, t_end):
        # IDAKLU reports the pre-switch value at t_end instead.
        solution = pybamm.DiffsolSolver(rtol=1e-8, atol=1e-8).solve(
            _switch_at_the_end_model(switch), [0, t_end]
        )

        t_check = np.array([0.1, t_end])
        v = np.exp(-0.1 * t_check)
        np.testing.assert_allclose(solution["v"](t_check), v, rtol=1e-6)
        np.testing.assert_allclose(
            solution["z"](t_check), v * [switch(t) for t in t_check], rtol=1e-6
        )

    @pytest.mark.parametrize("sensitivities", [False, ["k"]])
    def test_a_jump_just_after_the_start_stays_out_of_its_slope(self, sensitivities):
        solution = pybamm.DiffsolSolver().solve(
            _jump_just_after_start_model(),
            np.linspace(0, 1, 5),
            inputs={"k": 1.0},
            calculate_sensitivities=sensitivities,
        )

        np.testing.assert_allclose(solution.yp[1, 0], 0.0, atol=1e-12)
        np.testing.assert_allclose(
            solution["z"](np.array([0.0, 2.5e-9, 5e-9, 0.5, 1.0])),
            [0.0, 0.0, 0.0, 1.0, 1.0],
            atol=1e-12,
        )


# The native solver's ``t_stop`` when a solve has no discontinuity to stop at
_NO_STOPS = np.array([], dtype=np.float64)


def _native_prepared_solver(with_sens=False):
    """``dy/dt = -k*y`` natively, with two outputs against its single state."""
    from pybamm.rust import CompiledModel, ExprGraph, PreparedSolver

    g = ExprGraph()
    y = g.state_vector(0, 1)
    rate = g.mul(g.mul(g.scalar(-1.0), g.input_parameter("k")), y)
    model = CompiledModel.from_expr(
        g,
        rate,
        np.ones(1),
        np.arange(2, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        sens_param_indices=[0] if with_sens else [],
        output_exprs=[g.mul(g.scalar(2.0), y), g.mul(g.scalar(3.0), y)],
        event_exprs=[],
    )
    return PreparedSolver(model, 1e-10, 1e-10)


class TestNativeSolveRequest:
    _T_EVAL = np.linspace(0.0, 1.0, 11)

    def _solve(self, solver, **flags):
        return solver.solve(
            self._T_EVAL, _NO_STOPS, np.array([1.0]), np.array([1.0]), **flags
        )

    def test_the_row_space_follows_the_outputs_flag(self):
        solver = _native_prepared_solver()
        states = self._solve(solver)
        outputs = self._solve(solver, outputs=True)

        # One state, two outputs (2y, 3y): the flag swaps the rows, not the columns.
        assert states.y.shape == (1, self._T_EVAL.size)
        assert outputs.y.shape == (2, self._T_EVAL.size)
        np.testing.assert_allclose(outputs.y[0], 2.0 * states.y[0], rtol=1e-8)
        np.testing.assert_allclose(outputs.y[1], 3.0 * states.y[0], rtol=1e-8)

    def test_payloads_not_asked_for_read_as_none(self):
        solver = _native_prepared_solver(with_sens=True)

        assert self._solve(solver).yS is None
        assert self._solve(solver, sensitivities=True).yS is not None
        # yp is the state trajectory's slopes, and this solver does not store them.
        assert self._solve(solver).yp is None

    def test_a_seed_without_sensitivities_is_rejected(self):
        solver = _native_prepared_solver(with_sens=True)

        # Ignoring the seed would return zero sensitivities that look computed.
        with pytest.raises(ValueError, match=r"y0_sens was given but"):
            self._solve(solver, y0_sens=np.array([0.5]))

    def test_a_batch_answers_one_shared_request(self):
        solver = _native_prepared_solver(with_sens=True)
        rates = [0.5, 1.0, 2.0]

        results = solver.solve_batch(
            self._T_EVAL,
            _NO_STOPS,
            np.ones((len(rates), 1)),
            np.array(rates).reshape(-1, 1),
            1,
            outputs=True,
            sensitivities=True,
        )

        assert len(results) == len(rates)
        for i, (result, rate) in enumerate(zip(results, rates, strict=True)):
            serial = solver.solve(
                self._T_EVAL,
                _NO_STOPS,
                np.array([1.0]),
                np.array([rate]),
                outputs=True,
                sensitivities=True,
            )
            assert result.yS is not None, f"set {i} dropped its blocks"
            np.testing.assert_array_equal(result.y, serial.y, err_msg=f"set {i}")
            np.testing.assert_array_equal(
                result.yS[0], serial.yS[0], err_msg=f"set {i} sensitivities"
            )


def _two_state_model():
    """``dy_i/dt = -k_i * y_i`` for two states, each with its own rate input."""
    from pybamm.rust import CompiledModel, ExprGraph

    g = ExprGraph()
    y = g.state_vector(0, 2)
    rates = g.concat([g.input_parameter("k0"), g.input_parameter("k1")])
    return CompiledModel.from_expr(
        g,
        g.mul(g.mul(g.scalar(-1.0), rates), y),
        np.ones(2),
        np.arange(3),
        np.arange(2),
    )


def _two_state_prepared_solver():
    from pybamm.rust import PreparedSolver

    return PreparedSolver(_two_state_model(), 1e-10, 1e-10)


class TestNativeSolveOutcome:
    _T_EVAL = np.linspace(0.0, 1.0, 11)

    def _solve(self, solver, y0=None, inputs=None, **flags):
        y0 = np.array([1.0, 2.0]) if y0 is None else np.asarray(y0, dtype=float)
        inputs = (
            np.array([0.5, 2.0]) if inputs is None else np.asarray(inputs, dtype=float)
        )
        return solver.solve(self._T_EVAL, _NO_STOPS, y0, inputs, **flags)

    def test_every_read_returns_the_same_object(self):
        result = self._solve(
            _native_prepared_solver(with_sens=True), [1.0], [1.0], sensitivities=True
        )
        for name in ("t", "y", "y_start", "statistics", "yS", "yS_start"):
            assert getattr(result, name) is getattr(result, name), name
        assert isinstance(result.yS, tuple)
        # Each array is a view of the solver's own buffer, which it keeps alive
        assert result.y.flags.owndata is False
        assert result.y.flags.f_contiguous

    def test_array_likes_solve_like_float64_arrays(self):
        solver = _two_state_prepared_solver()
        expected = self._solve(solver)
        result = solver.solve(
            list(self._T_EVAL), [], [1, 2], np.array([0.5, 2.0], dtype=np.float32)
        )
        np.testing.assert_allclose(result.y, expected.y, rtol=1e-12)

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_a_batch_reads_its_rows_in_either_memory_order(self, order):
        solver = _two_state_prepared_solver()
        y0 = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        inputs = np.array([[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]])

        results = solver.solve_batch(
            self._T_EVAL,
            _NO_STOPS,
            np.asarray(y0, order=order),
            np.asarray(inputs, order=order),
            1,
        )

        for i, result in enumerate(results):
            serial = self._solve(solver, y0[i], inputs[i])
            np.testing.assert_array_equal(result.y, serial.y, err_msg=f"set {i}")

    def test_threads_share_one_prepared_solver(self):
        solver = _two_state_prepared_solver()
        rates = [(0.1 * i, 0.2 * i) for i in range(1, 17)]
        serial = [self._solve(solver, inputs=rate).y for rate in rates]

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            threaded = list(
                pool.map(lambda rate: self._solve(solver, inputs=rate), rates)
            )

        for i, result in enumerate(threaded):
            np.testing.assert_array_equal(result.y, serial[i], err_msg=f"set {i}")
            assert result.y is result.y


class TestNativeAbsoluteTolerance:
    @pytest.mark.parametrize(
        "atol",
        [1e-10, np.float32(1e-10), np.full(2, 1e-10), [1e-10, 1e-10]],
        ids=["float", "NumPy scalar", "array", "list"],
    )
    def test_a_real_number_or_one_per_state_is_taken(self, atol):
        from pybamm.rust import PreparedSolver

        model = _two_state_model()
        y0, inputs = np.array([1.0, 2.0]), np.array([0.5, 2.0])
        t_eval = np.linspace(0.0, 1.0, 11)
        expected = PreparedSolver(model, 1e-10, 1e-10).solve(
            t_eval, _NO_STOPS, y0, inputs
        )
        result = PreparedSolver(model, 1e-10, atol).solve(t_eval, _NO_STOPS, y0, inputs)
        np.testing.assert_allclose(result.y, expected.y, rtol=1e-8)

    @pytest.mark.parametrize(
        ("atol", "message"),
        [
            (np.array([1j, 1e-10]), r"dtype complex128"),
            (np.full((2, 1), 1e-10), r"got a 2-D array of dtype float64"),
            (
                "tight",
                r"expected a real number or a 1-D array of real numbers, got str",
            ),
        ],
        ids=["complex", "2-D", "str"],
    )
    def test_anything_else_is_invalid_input(self, atol, message):
        from pybamm.rust import InvalidInputError, PreparedSolver

        with pytest.raises(InvalidInputError, match=message):
            PreparedSolver(_two_state_model(), 1e-10, atol)


def _structurally_singular_prepared_solver():
    """``dv/dt = -v`` with ``0 = v - 1``: ``z`` appears in no equation."""
    from pybamm.rust import CompiledModel, ExprGraph, PreparedSolver

    g = ExprGraph()
    v = g.state_vector(0, 1)
    rhs = g.concat([g.mul(g.scalar(-1.0), v), g.sub(v, g.scalar(1.0))])
    model = CompiledModel.from_expr(
        g,
        rhs,
        np.ones(1),  # diag(1, 0): v differential, z algebraic
        np.array([0, 1, 1], dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        sens_param_indices=[],
        output_exprs=[],
        event_exprs=[],
    )
    return PreparedSolver(model, 1e-6, 1e-6)


def _oscillator_prepared_solver():
    """``y'' = -w2 * y``, which a long span makes take seconds of tiny steps."""
    from pybamm.rust import (
        CompiledModel,
        ExprGraph,
        PreparedSolver,
        default_solver_options,
    )

    g = ExprGraph()
    y, dy = g.state_vector(0, 1), g.state_vector(1, 2)
    w2 = g.input_parameter("w2")
    model = CompiledModel.from_expr(
        g,
        g.concat([dy, g.mul(g.mul(g.scalar(-1.0), w2), y)]),
        np.ones(2),
        np.arange(3),
        np.arange(2),
    )
    options = default_solver_options() | {"max_number_timesteps": 10**9}
    return PreparedSolver(model, 1e-10, 1e-10, options=options)


class _CtrlC(BaseException):
    """Ctrl-C in these tests: like KeyboardInterrupt, no ``except Exception`` catches it,
    but one arriving late fails the test rather than stopping the whole session."""


def _raise_ctrl_c(signum, frame):
    raise _CtrlC


@contextlib.contextmanager
def _ctrl_c_after(seconds):
    """Deliver Ctrl-C to the main thread after ``seconds``, as a terminal does."""
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("Python runs signal handlers on the main thread only")
    previous = signal.signal(signal.SIGINT, _raise_ctrl_c)
    timer = threading.Timer(seconds, _thread.interrupt_main)
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        timer.join()
        signal.signal(signal.SIGINT, previous)


class TestNativeSolveInterrupt:
    # About ten seconds of integration when nothing stops it
    _SPAN = np.array([0.0, 1500.0])
    _Y0 = np.array([1.0, 0.0])
    _W2 = np.array([(2 * np.pi * 100) ** 2])

    def test_ctrl_c_stops_a_solve(self):
        solver = _oscillator_prepared_solver()
        start = time.perf_counter()
        with _ctrl_c_after(0.2), pytest.raises(_CtrlC):
            solver.solve(self._SPAN, _NO_STOPS, self._Y0, self._W2)
        assert time.perf_counter() - start < 3.0
        # The solver is left fit for the next solve
        short = solver.solve(np.array([0.0, 0.01]), _NO_STOPS, self._Y0, self._W2)
        assert short.flag == 0

    def test_ctrl_c_stops_a_solve_beside_a_thread_holding_the_gil(self):
        solver = _oscillator_prepared_solver()
        stop = threading.Event()

        def spin():
            # Pure Python, so it holds the GIL until the interpreter switches it out
            while not stop.is_set():
                pass

        spinner = threading.Thread(target=spin)
        spinner.start()
        try:
            start = time.perf_counter()
            with _ctrl_c_after(0.2), pytest.raises(_CtrlC):
                solver.solve(self._SPAN, _NO_STOPS, self._Y0, self._W2)
            # Polls slowed by the busy thread are deferred, but never past a second
            assert time.perf_counter() - start < 3.0
        finally:
            stop.set()
            spinner.join()

    def test_ctrl_c_stops_every_set_of_a_batch(self):
        solver = _oscillator_prepared_solver()
        start = time.perf_counter()
        with _ctrl_c_after(0.2), pytest.raises(_CtrlC):
            solver.solve_batch(
                self._SPAN,
                _NO_STOPS,
                np.tile(self._Y0, (4, 1)),
                np.tile(self._W2, (4, 1)),
                2,
            )
        assert time.perf_counter() - start < 3.0

    def test_ctrl_c_reaches_the_diffsol_solver_caller(self):
        model = pybamm.BaseModel()
        y, dy = pybamm.Variable("y"), pybamm.Variable("dy")
        model.rhs = {y: dy, dy: -((2 * np.pi * 100) ** 2) * y}
        model.initial_conditions = {y: 1, dy: 0}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        solver = pybamm.DiffsolSolver(
            rtol=1e-10, atol=1e-10, options={"max_number_timesteps": 10**9}
        )
        solver.solve(model, [0, 0.01])
        start = time.perf_counter()
        with _ctrl_c_after(0.2), pytest.raises(_CtrlC):
            solver.solve(model, [0, 1500])
        assert time.perf_counter() - start < 3.0
        # The solver is left fit for the next solve
        np.testing.assert_allclose(solver.solve(model, [0, 0.01]).t[-1], 0.01)

    def test_a_solve_on_another_thread_is_left_to_finish(self):
        solver = _oscillator_prepared_solver()
        # A few tenths of a second, far longer than Ctrl-C takes to arrive
        span = np.array([0.0, 60.0])

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(solver.solve, span, _NO_STOPS, self._Y0, self._W2)
            # Python hands Ctrl-C to the main thread alone, here as it waits on the solve
            with _ctrl_c_after(0.05), pytest.raises(_CtrlC):
                running.result()
            finished = running.result()
        assert finished.flag == 0
        assert finished.t[-1] == span[-1]


class TestNativeSolverPanics:
    # z's empty column makes diffsol's sparse LU panic as it factorises
    _T_EVAL = np.linspace(0.0, 1.0, 5)
    _Y0 = np.array([1.0, 0.0])

    def test_a_panic_raises_an_integration_error(self):
        solver = _structurally_singular_prepared_solver()
        with pytest.raises(pybamm.rust.IntegrationError, match=r"panicked.*factorise"):
            solver.solve(self._T_EVAL, _NO_STOPS, self._Y0, np.array([]))

    def test_panicking_sets_each_return_an_error_in_a_batch(self):
        solver = _structurally_singular_prepared_solver()
        results = solver.solve_batch(
            self._T_EVAL,
            _NO_STOPS,
            np.vstack([self._Y0, self._Y0]),
            np.zeros((2, 0)),
            2,
        )
        assert len(results) == 2
        for result in results:
            assert isinstance(result, pybamm.rust.IntegrationError)
            assert "factorise" in str(result)
