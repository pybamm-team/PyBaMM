import functools
import io
import itertools
import json
import logging
import os
import pickle
import re
import shutil
import subprocess
import sys
import textwrap
import warnings
from contextlib import redirect_stdout

import casadi
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.interpolate import CubicHermiteSpline
from scipy.sparse import csc_matrix

import pybamm
import pybamm.solvers.idaklu_solver as idaklu_solver_module
from pybamm.solvers.rust_lowering import RustModelLowering
from pybamm.solvers.variable_observer import NativeObserver
from tests import (
    get_broken_input_model,
    get_discretisation_for_testing,
    no_internet_connection,
)


def _rust_decay_model(with_input=True):
    """``dvar/dt = -rate*var`` (or ``-var``), lowered to the Rust backend."""
    model = pybamm.BaseModel()
    var = pybamm.Variable("var")
    rate = pybamm.InputParameter("rate") if with_input else 1
    model.rhs = {var: -rate * var}
    model.initial_conditions = {var: 2 if with_input else 1}
    model.convert_to_format = "rust"
    pybamm.Discretisation().process_model(model)
    return model


def _hermite_wrms(sol_base, sol_reduced, atol, rtol) -> list[tuple[int, float]]:
    """
    Compute the integral L2 WRMS error between two Hermite-interpolated solutions
    using Gauss quadrature

    Parameters
    ----------
    sol_base : pybamm.Solution
    sol_reduced : pybamm.Solution
    atol : float
    rtol : float

    Returns
    -------
    list[tuple[int, float]]
        A list of tuples, each containing the segment index and the WRMS error
    """
    n_states = sol_base.all_ys[0].shape[0]
    atol_vec = np.full(n_states, atol)
    wrms_values = []

    def cubic_hermite_spline(sol):
        tb = np.asarray(sol.all_ts[0])
        yb = np.asarray(sol.all_ys[0])
        ypb = np.asarray(sol.all_yps[0])
        return CubicHermiteSpline(tb, yb.T, ypb.T)

    for seg in range(len(sol_base.all_ts)):
        tb = sol_base.all_ts[seg]
        tr = sol_reduced.all_ts[seg]

        if len(tb) < 2 or len(tr) < 2:
            continue
        sub = sol_base.sub_solutions[seg]
        itp_base = cubic_hermite_spline(sub)
        itp_red = cubic_hermite_spline(sol_reduced.sub_solutions[seg])

        t_span = tb[-1] - tb[0]

        def integrand(t, itp_base, itp_red, atol_vec, rtol):
            y_b = itp_base(t)
            y_r = itp_red(t)
            w = 1.0 / (atol_vec + rtol * np.abs(y_b))
            return (w * (y_b - y_r)) ** 2

        t_evals = np.asarray(sub.all_t_evals[0])
        points = t_evals[(t_evals > tb[0]) & (t_evals < tb[-1])]

        integral, _ = quad_vec(
            integrand,
            tb[0],
            tb[-1],
            points=points,
            args=(itp_base, itp_red, atol_vec, rtol),
        )
        wrms = np.sqrt(np.mean(integral) / t_span)
        wrms_values.append((seg, wrms))

    return wrms_values


@pytest.fixture(params=["casadi", "rust"])
def model_format(request, monkeypatch):
    """Give every model the test builds each backend's format by default."""
    monkeypatch.setattr(pybamm.BaseModel, "_DEFAULT_CONVERT_TO_FORMAT", request.param)
    return request.param


@pytest.fixture
def decay_model():
    """Discretised ``du/dt = -a u``, with ``a`` as the only input parameter."""
    model = pybamm.BaseModel()
    u = pybamm.Variable("u")
    model.rhs = {u: -pybamm.InputParameter("a") * u}
    model.initial_conditions = {u: 1}
    model.variables = {"u": u}
    pybamm.Discretisation().process_model(model)
    return model


def _part_way_failure_model(convert_to_format="casadi"):
    """Discretised ``du/dt = sqrt(k - t)``, with ``k`` as the only input parameter.

    Its residual is NaN once ``t > k``, so a solve past ``t = k > 0`` fails
    part-way and one with ``k < 0`` fails from the start.
    """
    model = pybamm.BaseModel()
    u = pybamm.Variable("u")
    model.rhs = {u: pybamm.sqrt(pybamm.InputParameter("k") - pybamm.t)}
    model.initial_conditions = {u: 0}
    model.variables = {"u": u}
    pybamm.Discretisation().process_model(model)
    model.convert_to_format = convert_to_format
    return model


class TestIDAKLUSolver:
    def test_ida_roberts_klu(self):
        # this test implements a python version of the ida Roberts
        # example provided in sundials
        # see sundials ida examples pdf
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: 0.1 * v}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 1}
        model.events = [pybamm.Event("1", 0.2 - u), pybamm.Event("2", v)]

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()

        # Test
        t_eval = [0, 3]
        solution = solver.solve(model, t_eval)

        # test that final time is time of event
        # y = 0.1 t + y0 so y=0.2 when t=2
        np.testing.assert_allclose(solution.t[-1], 2.0, rtol=1e-7, atol=1e-6)

        # test that final value is the event value
        np.testing.assert_allclose(solution.all_ys[0][0, -1], 0.2, rtol=1e-7, atol=1e-6)

        # test that y[1] remains constant
        np.testing.assert_allclose(
            solution.all_ys[0][1, :], np.ones(solution.t.shape), rtol=1e-7, atol=1e-6
        )

        # test that y[0] = to true solution
        true_solution = 0.1 * solution.t
        np.testing.assert_allclose(
            solution.all_ys[0][0, :], true_solution, rtol=1e-7, atol=1e-6
        )

    def test_multiple_inputs(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        rate = pybamm.InputParameter("rate")
        model.rhs = {var: -rate * var}
        model.initial_conditions = {var: 2}
        disc = pybamm.Discretisation()
        disc.process_model(model)

        for num_threads, num_solvers in [
            [1, None],
            [2, None],
            [8, None],
            [8, 1],
            [8, 2],
            [8, 7],
        ]:
            options = {"num_threads": num_threads}
            if num_solvers is not None:
                options["num_solvers"] = num_solvers
            solver = pybamm.IDAKLUSolver(rtol=1e-5, atol=1e-5, options=options)
            t_eval = [0, 1]
            t_interp = np.linspace(t_eval[0], t_eval[-1], 10)
            ninputs = 8
            inputs_list = [{"rate": 0.01 * (i + 1)} for i in range(ninputs)]

            solutions = solver.solve(
                model, t_eval, inputs=inputs_list, t_interp=t_interp
            )

            # check solution
            for inputs, solution in zip(inputs_list, solutions, strict=False):
                print("checking solution", inputs, solution.all_inputs)
                np.testing.assert_array_equal(solution.t, t_interp)
                np.testing.assert_allclose(
                    solution.all_ys[0][0],
                    2 * np.exp(-inputs["rate"] * solution.t),
                    atol=1e-4,
                    rtol=1e-4,
                )

    def test_multiple_inputs_rust_solves_in_parallel(self):
        model = _rust_decay_model()

        t_eval = [0, 1]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 10)
        inputs_list = [{"rate": 0.01 * (i + 1)} for i in range(4)]

        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-10, options={"num_threads": 4})
        batched_solutions = solver.solve(
            model, t_eval, inputs=inputs_list, t_interp=t_interp
        )

        sequential_solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-10)
        for inputs, batched in zip(inputs_list, batched_solutions, strict=True):
            sequential = sequential_solver.solve(
                model, t_eval, inputs=inputs, t_interp=t_interp
            )
            np.testing.assert_array_equal(batched.t, sequential.t)
            np.testing.assert_allclose(
                batched.y[0], sequential.y[0], rtol=1e-8, atol=1e-10
            )

    @pytest.mark.parametrize(
        ("num_threads", "num_solvers"), [(4, None), (4, 1), (4, 2), (1, 1)]
    )
    def test_rust_runs_one_solver_per_thread(self, num_threads, num_solvers):
        # Equal counts give one thread per solver, avoiding OpenMP N_Vectors.
        model = _rust_decay_model()

        options = {"num_threads": num_threads}
        if num_solvers is not None:
            options["num_solvers"] = num_solvers
        solver = pybamm.IDAKLUSolver(rtol=1e-5, atol=1e-5, options=options)
        solver.solve(model, [0, 1], inputs=[{"rate": 0.01 * (i + 1)} for i in range(4)])

        # The override is scoped to the rust set-up; the user's options are kept
        assert solver._options["num_threads"] == num_threads
        assert solver._options["num_solvers"] == (num_solvers or num_threads)
        assert len(solver._setup["rust_evaluators"]) == num_threads

    def test_rust_logs_that_compile_has_no_effect(self, caplog):
        solver = pybamm.IDAKLUSolver(options={"compile": True})
        with caplog.at_level(logging.WARNING, logger=pybamm.logger.name):
            solver.solve(_rust_decay_model(), [0, 1], inputs={"rate": 0.1})
        assert "options['compile'] has no effect" in caplog.text

    def test_each_rust_solver_claims_its_own_evaluator(self):
        solver = pybamm.IDAKLUSolver(options={"num_threads": 3})
        solver.set_up(_rust_decay_model(with_input=False))
        capsules = solver._setup["rust_evaluators"]

        assert len(capsules) == 3
        # A claim renames the capsule, which then leaves the evaluator to its solver
        for capsule in capsules:
            assert repr(capsule).startswith(
                '<capsule object "pybamm.rust.evaluator.claimed"'
            )
        fresh = solver._setup["rust_model"].evaluator()
        assert repr(fresh).startswith('<capsule object "pybamm.rust.evaluator"')

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_every_failing_input_set_is_named(self, convert_to_format):
        model = get_broken_input_model(convert_to_format)
        solver = pybamm.IDAKLUSolver(options={"num_threads": 4})
        inputs_list = [{"k": k} for k in (1.0, -1.0, 2.0, -2.0, 3.0)]
        with pytest.raises(pybamm.SolverError) as error:
            solver.solve(model, np.linspace(0, 1, 10), inputs=inputs_list)
        assert re.findall(r"input set (\d+): ", str(error.value)) == ["1", "3"]

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    @pytest.mark.parametrize("calculate_sensitivities", [False, True])
    def test_a_single_input_set_failure_is_named(
        self, convert_to_format, calculate_sensitivities
    ):
        model = get_broken_input_model(convert_to_format)
        # The first step's own error, not IDA_BAD_K from reading back that step
        with pytest.raises(
            pybamm.SolverError, match=r"^input set 0: IDASolve at t0: IDA_CONV_FAIL"
        ):
            pybamm.IDAKLUSolver().solve(
                model,
                [0, 1],
                inputs={"k": -1.0},
                calculate_sensitivities=calculate_sensitivities,
            )

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_every_input_set_failing_part_way_is_named(self, convert_to_format):
        model = _part_way_failure_model(convert_to_format)
        solver = pybamm.IDAKLUSolver(options={"num_threads": 4})
        inputs_list = [{"k": k} for k in (2.0, 0.5, 2.0, 0.3)]
        with pytest.raises(pybamm.SolverError) as error:
            solver.solve(model, [0, 1], inputs=inputs_list)
        assert re.findall(r"input set (\d+): IDA_", str(error.value)) == ["1", "3"]

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_each_partial_solution_warning_names_its_input_set(self, convert_to_format):
        model = _part_way_failure_model(convert_to_format)
        solver = pybamm.IDAKLUSolver(options={"num_threads": 4}, on_failure="warn")
        inputs_list = [{"k": k} for k in (2.0, 0.5, 2.0, 0.3)]
        with pytest.warns(
            pybamm.SolverWarning, match="returning a partial solution"
        ) as record:
            solutions = solver.solve(model, [0, 1], inputs=inputs_list)
        pattern = r"input set (\d+): .*, returning a partial solution\.$"
        named = [re.match(pattern, str(w.message)) for w in record]
        assert [match.group(1) for match in named if match] == ["1", "3"]
        assert [solution.termination for solution in solutions] == [
            "final time",
            "failure",
            "final time",
            "failure",
        ]

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_a_throwing_input_set_also_names_the_part_way_failures(
        self, convert_to_format
    ):
        model = _part_way_failure_model(convert_to_format)
        solver = pybamm.IDAKLUSolver(options={"num_threads": 4})
        # Set 2 fails from the start, sets 1 and 4 part-way
        inputs_list = [{"k": k} for k in (2.0, 0.5, -1.0, 2.0, 0.3)]
        with pytest.raises(pybamm.SolverError) as error:
            solver.solve(model, [0, 1], inputs=inputs_list)
        assert re.findall(r"input set (\d+): ", str(error.value)) == ["1", "2", "4"]

    def test_every_input_set_is_solved_by_a_smaller_team(self):
        # The OpenMP runtime reads OMP_THREAD_LIMIT once, so this needs a fresh
        # process; the team then has fewer threads than the solver has solvers.
        script = textwrap.dedent(
            """
            import json

            import numpy as np

            import pybamm

            model = pybamm.BaseModel()
            u = pybamm.Variable("u")
            model.rhs = {u: -pybamm.InputParameter("a") * u}
            model.initial_conditions = {u: 1}
            model.variables = {"u": u}
            pybamm.Discretisation().process_model(model)
            solver = pybamm.IDAKLUSolver(
                rtol=1e-8, atol=1e-10, options={"num_threads": 4}
            )
            inputs = [{"a": 1.0 + i} for i in range(6)]
            solutions = solver.solve(model, [0, 1], inputs=inputs)
            print(json.dumps([float(np.squeeze(s["u"](1.0))) for s in solutions]))
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "OMP_THREAD_LIMIT": "2"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        values = json.loads(result.stdout.strip().splitlines()[-1])
        np.testing.assert_allclose(values, np.exp(-(1.0 + np.arange(6))), rtol=1e-6)

    def test_model_events(self):
        # Create model
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: 0.1 * var}
        model.initial_conditions = {var: 1}

        # create discretisation
        disc = pybamm.Discretisation()
        model_disc = disc.process_model(model, inplace=False)
        # Solve
        solver = pybamm.IDAKLUSolver(
            rtol=1e-8,
            atol=1e-8,
        )

        t_eval = [0, 1]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 100)

        solution = solver.solve(model_disc, t_eval, t_interp=t_interp)
        np.testing.assert_array_equal(
            solution.t,
            t_interp,
        )
        np.testing.assert_allclose(
            solution.all_ys[0][0],
            np.exp(0.1 * solution.t),
            rtol=1e-6,
            atol=1e-5,
        )

        # Check invalid atol type raises an error
        with pytest.raises(pybamm.SolverError):
            solver._check_atol_type({"key": "value"}, model)

        # enforce events that won't be triggered
        model.events = [pybamm.Event("an event", var + 1)]
        model_disc = disc.process_model(model, inplace=False)
        solver = pybamm.IDAKLUSolver(
            rtol=1e-8,
            atol=1e-8,
        )
        solution = solver.solve(model_disc, t_eval, t_interp=t_interp)
        np.testing.assert_array_equal(solution.t, t_interp)
        np.testing.assert_allclose(
            solution.all_ys[0][0],
            np.exp(0.1 * solution.t),
            rtol=1e-6,
            atol=1e-5,
        )

        # enforce events that will be triggered
        model.events = [pybamm.Event("an event", 1.01 - var)]
        model_disc = disc.process_model(model, inplace=False)
        solver = pybamm.IDAKLUSolver(
            rtol=1e-8,
            atol=1e-8,
        )
        solution = solver.solve(model_disc, t_eval, t_interp=t_interp)
        assert len(solution.t) < len(t_interp)
        np.testing.assert_allclose(
            solution.all_ys[0][0],
            np.exp(0.1 * solution.t),
            rtol=1e-6,
            atol=1e-5,
        )

        # bigger dae model with multiple events
        model = pybamm.BaseModel()
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        var1 = pybamm.Variable("var1", domain=whole_cell)
        var2 = pybamm.Variable("var2", domain=whole_cell)
        model.rhs = {var1: 0.1 * var1}
        model.algebraic = {var2: 2 * var1 - var2}
        model.initial_conditions = {var1: 1, var2: 2}
        model.events = [
            pybamm.Event("var1 = 1.5", pybamm.min(1.5 - var1)),
            pybamm.Event("var2 = 2.5", pybamm.min(2.5 - var2)),
        ]
        disc = get_discretisation_for_testing()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver(
            rtol=1e-8,
            atol=1e-8,
        )
        t_eval = np.array([0, 5])
        solution = solver.solve(model, t_eval)
        np.testing.assert_array_less(solution.all_ys[0][0, :-1], 1.5)
        np.testing.assert_array_less(solution.all_ys[0][-1, :-1], 2.5)
        np.testing.assert_equal(solution.t_event[0], solution.t[-1])
        np.testing.assert_array_equal(solution.y_event[:, 0], solution.all_ys[0][:, -1])
        np.testing.assert_allclose(
            solution.all_ys[0][0],
            np.exp(0.1 * solution.t),
            rtol=1e-6,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            solution.all_ys[0][-1],
            2 * np.exp(0.1 * solution.t),
            rtol=1e-6,
            atol=1e-5,
        )

    def test_an_input_free_model_takes_zero_width_inputs_rows(self):
        # An empty input stack is 1 x 0, so each solver must copy no values from a row
        model = pybamm.BaseModel()
        model.convert_to_format = "casadi"
        u = pybamm.Variable("u")
        model.rhs = {u: -u}
        model.initial_conditions = {u: 1}
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver()
        t_eval = np.array([0.0, 1.0])
        solution = solver.solve(model, t_eval)
        np.testing.assert_allclose(
            solution["u"](t_eval), np.exp(-t_eval), rtol=1e-3, atol=1e-6
        )

        group = solver._setup["solver"]
        with pytest.raises(
            ValueError, match=r"wrong number of cols\. Expected 0 but got 1"
        ):
            group.solve(
                t_eval,
                np.array([]),
                np.ones((1, 1)),
                np.zeros((1, 1)),
                np.ones((1, 1)),
            )

    def test_input_params(self):
        # test a mix of scalar and vector input params
        model = pybamm.BaseModel()
        u1 = pybamm.Variable("u1")
        u2 = pybamm.Variable("u2")
        u3 = pybamm.Variable("u3")
        v = pybamm.Variable("v")
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b", expected_size=2)
        model.rhs = {u1: a * v, u2: pybamm.Index(b, 0), u3: pybamm.Index(b, 1)}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u1: 0, u2: 0, u3: 0, v: 1}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()

        t_eval = [0, 3]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 100)
        a_value = 0.1
        b_value = np.array([[0.2], [0.3]])

        sol = solver.solve(
            model,
            t_eval,
            inputs={"a": a_value, "b": b_value},
            t_interp=t_interp,
        )

        # test that y[3] remains constant
        np.testing.assert_allclose(
            sol.all_ys[0][3],
            np.ones(sol.t.shape),
            rtol=1e-7,
            atol=1e-6,
        )

        # test that y[0] = to true solution
        true_solution = a_value * sol.t
        np.testing.assert_allclose(
            sol.all_ys[0][0],
            true_solution,
            rtol=1e-7,
            atol=1e-6,
        )

        # test that y[1:3] = to true solution
        true_solution = b_value * sol.t
        np.testing.assert_allclose(
            sol.all_ys[0][1:3],
            true_solution,
            rtol=1e-7,
            atol=1e-6,
        )

    @pytest.mark.usefixtures("model_format")
    @pytest.mark.parametrize("output_variables", [None, ["y", "2y", "y sum"]])
    def test_sensitivities_with_vector_input_not_differentiated(self, output_variables):
        # dy_i/dt = -a_i c y_i, y_i(0) = d, with a vector-valued input a
        model = pybamm.BaseModel()
        x = pybamm.SpatialVariable("x_n", ["negative electrode"])
        y = pybamm.Variable("y", domain="negative electrode")
        a = pybamm.InputParameter("a", domain="negative electrode")
        c = pybamm.InputParameter("c")
        d = pybamm.InputParameter("d")
        model.rhs = {y: -a * c * y}
        model.initial_conditions = {y: d}
        model.variables = {"y": y, "2y": 2 * y, "y sum": pybamm.Integral(y, x)}
        mesh = pybamm.Mesh(
            {"negative electrode": {x: {"min": 0, "max": 1}}},
            {"negative electrode": pybamm.Uniform1DSubMesh},
            {"x_n": 3},
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        disc.process_model(model)

        kwargs = (
            {} if output_variables is None else {"output_variables": output_variables}
        )
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12, **kwargs)
        a_value = np.array([[1.0], [2.0], [3.0]])
        c_value, d_value = 0.7, 1.3
        t = np.linspace(0, 1, 11)
        sol = solver.solve(
            model,
            [0, 1],
            inputs={"a": a_value, "c": c_value, "d": d_value},
            calculate_sensitivities=["c", "d"],
            t_interp=t,
        )
        assert sol.sensitivity_names == ["c", "d"]

        nodes = mesh["negative electrode"].nodes
        y_exact = d_value * np.exp(-a_value * c_value * t)
        dy_dc = -a_value * t * y_exact
        dy_dd = y_exact / d_value
        np.testing.assert_allclose(sol["y"](t=t, x=nodes), y_exact, rtol=1e-6)
        np.testing.assert_allclose(sol["2y"](t=t, x=nodes), 2 * y_exact, rtol=1e-6)

        # Sensitivity rows run over the states at each time in turn
        def by_state(sensitivity):
            return sensitivity.reshape(len(t), -1).T

        sens = sol["y"].sensitivities
        np.testing.assert_allclose(by_state(sens["c"]), dy_dc, rtol=1e-5, atol=1e-9)
        np.testing.assert_allclose(by_state(sens["d"]), dy_dd, rtol=1e-5, atol=1e-9)
        np.testing.assert_allclose(
            by_state(sol["2y"].sensitivities["c"]), 2 * dy_dc, rtol=1e-5, atol=1e-9
        )
        np.testing.assert_allclose(
            sol["y sum"].sensitivities["c"].ravel(),
            dy_dc.mean(axis=0),
            rtol=1e-5,
            atol=1e-9,
        )

    @pytest.mark.parametrize(
        "compile_functions",
        [
            False,
            pytest.param(
                True,
                marks=pytest.mark.skipif(
                    not (shutil.which("gcc") or shutil.which("cc")),
                    reason="No C compiler available for AOT compilation",
                ),
            ),
        ],
    )
    @pytest.mark.usefixtures("model_format")
    @pytest.mark.parametrize("calculate_sensitivities", [False, True])
    def test_output_variables_with_special_characters(
        self, calculate_sensitivities, compile_functions, caplog, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("PYBAMM_CASADI_AOT_CACHE", str(tmp_path))
        # These names wrangle to CasADi names that are invalid or that collide
        names = [
            "Entropic change [V/K]",
            "a+b*c",
            "a/b",
            "a_b",
            "x",
            "x jac",
        ]
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        k = pybamm.InputParameter("k")
        model.rhs = {y: -k * y}
        model.initial_conditions = {y: 1.0}
        model.variables = {name: (i + 2) * y for i, name in enumerate(names)}
        pybamm.Discretisation().process_model(model)

        t = np.linspace(0, 1, 6)
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10,
            atol=1e-12,
            output_variables=names,
            options={"compile": compile_functions},
        )
        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            sol = solver.solve(
                model,
                [0, 1],
                inputs={"k": 0.4},
                calculate_sensitivities=calculate_sensitivities,
                t_interp=t,
            )
        # Compiling links every function into one library, so names must differ
        assert "Failed to compile" not in caplog.text
        y_exact = np.exp(-0.4 * t)
        for i, name in enumerate(names):
            np.testing.assert_allclose(sol[name](t), (i + 2) * y_exact, rtol=1e-6)
            if calculate_sensitivities:
                np.testing.assert_allclose(
                    sol[name].sensitivities["k"].ravel(),
                    -(i + 2) * t * y_exact,
                    rtol=1e-5,
                    atol=1e-10,
                )

    def test_vector_input_parameter_rust(self):
        # `check_p` must compare against total input width, not input count.
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b", expected_size=2)
        model.rhs = {u: -a * u * (pybamm.Index(b, 0) + pybamm.Index(b, 1))}
        model.initial_conditions = {u: 1}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver()
        inputs = {"a": 0.5, "b": np.array([[0.2], [0.3]])}
        sol = solver.solve(model, np.linspace(0, 1, 10), inputs=inputs)
        np.testing.assert_allclose(
            sol["u"].data, np.exp(-0.5 * 0.5 * sol.t), rtol=1e-3, atol=1e-5
        )

    def test_calculate_sensitivities_rejects_vector_width_input_parameter(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        b = pybamm.InputParameter("b", expected_size=2)
        model.rhs = {u: -(pybamm.Index(b, 0) + pybamm.Index(b, 1)) * u}
        model.initial_conditions = {u: 1}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver()
        with pytest.raises(
            pybamm.SolverError, match=r"vector-valued input\(s\) \['b'\]"
        ):
            solver.solve(
                model,
                np.linspace(0, 1, 10),
                inputs={"b": np.array([0.2, 0.3])},
                calculate_sensitivities=["b"],
            )

    def test_rust_set_up_refuses_sensitivities_for_a_vector_width_input(self):
        # solve() refuses these first; a direct set_up reaches the Rust check
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        b = pybamm.InputParameter("b", expected_size=2)
        model.rhs = {u: -(pybamm.Index(b, 0) + pybamm.Index(b, 1)) * u}
        model.initial_conditions = {u: 1}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        model.calculate_sensitivities = ["b"]
        with pytest.raises(
            pybamm.SolverError, match=r"vector-width input parameters.*'b'"
        ):
            pybamm.IDAKLUSolver().set_up(model, inputs={"b": np.array([0.2, 0.3])})

    @pytest.mark.parametrize(
        ("convert_to_format", "error", "message"),
        [
            ("casadi", pybamm.SolverError, r"inputs has wrong number of cols"),
            (
                "rust",
                pybamm.SolverError,
                r"Input 'b' has 1 value\(s\), but the model expects 2",
            ),
        ],
    )
    def test_an_inputs_row_of_another_width_is_rejected(
        self, convert_to_format, error, message
    ):
        # Each solver copies its set-up input width from a row, reading past a narrower one
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        b = pybamm.InputParameter("b", expected_size=2)
        model.rhs = {u: -(pybamm.Index(b, 0) + pybamm.Index(b, 1)) * u}
        model.initial_conditions = {u: 1}
        model.convert_to_format = convert_to_format
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver()
        t_eval = np.array([0.0, 1.0])
        solver.solve(model, t_eval, inputs={"b": np.array([1.0, 2.0])})

        with pytest.raises(error, match=message):
            solver.solve(model, t_eval, inputs={"b": np.array([1.0])})

        # The solver group refuses it itself, whatever checks run before it
        group = solver._setup["solver"]
        for width in (1, 3):
            with pytest.raises(
                ValueError, match=rf"wrong number of cols\. Expected 2 but got {width}"
            ):
                group.solve(
                    t_eval,
                    np.array([]),
                    np.ones((1, 1)),
                    np.zeros((1, 1)),
                    np.ones((1, width)),
                )

    def test_scalar_sensitivities_with_wide_input_registered_first(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.InputParameter("a", expected_size=2)
        c = pybamm.InputParameter("c")
        model.rhs = {u: -c * (pybamm.Index(a, 0) + pybamm.Index(a, 1)) * u}
        model.initial_conditions = {u: 1}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-10)
        sol = solver.solve(
            model,
            np.linspace(0, 1, 11),
            inputs={"a": np.array([0.4, 0.6]), "c": 0.5},
            calculate_sensitivities=["c"],
        )
        # u = exp(-c*(a0+a1)*t) with a0+a1 = 1: du/dc = -t*exp(-0.5*t)
        analytic = -sol.t * np.exp(-0.5 * sol.t)
        np.testing.assert_allclose(
            np.asarray(sol["u"].sensitivities["c"]).ravel(),
            analytic,
            rtol=1e-5,
            atol=1e-8,
        )

    def test_ida_roberts_klu_sensitivities(self):
        # this test implements a python version of the ida Roberts
        # example provided in sundials
        # see sundials ida examples pdf
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        a = pybamm.InputParameter("a")
        model.rhs = {u: a * v}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 1}
        model.variables = {"2u": 2 * u}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()

        t_eval = [0, 3]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 100)
        a_value = 0.1

        # solve first without sensitivities
        sol = solver.solve(
            model,
            t_eval,
            inputs={"a": a_value},
            t_interp=t_interp,
        )

        # test that y[1] remains constant
        np.testing.assert_allclose(
            sol.all_ys[0][1, :],
            np.ones(sol.t.shape),
            rtol=1e-7,
            atol=1e-6,
        )

        # test that y[0] = to true solution
        true_solution = a_value * sol.t
        np.testing.assert_allclose(
            sol.all_ys[0][0, :],
            true_solution,
            rtol=1e-7,
            atol=1e-6,
        )

        # should be no sensitivities calculated
        with pytest.raises(KeyError):
            print(sol.sensitivities["a"])

        # now solve with sensitivities (this should cause set_up to be run again)
        sol = solver.solve(
            model,
            t_eval,
            inputs={"a": a_value},
            calculate_sensitivities=True,
            t_interp=t_interp,
        )

        # test that y[1] remains constant
        np.testing.assert_allclose(
            sol.all_ys[0][1, :],
            np.ones(sol.t.shape),
            rtol=1e-7,
            atol=1e-6,
        )

        # test that y[0] = to true solution
        true_solution = a_value * sol.t
        np.testing.assert_allclose(
            sol.all_ys[0][0, :],
            true_solution,
            rtol=1e-7,
            atol=1e-6,
        )

        # evaluate the sensitivities using idas
        dyda_ida = sol.sensitivities["a"]

        # evaluate the sensitivities using finite difference
        h = 1e-6
        sol_plus = solver.solve(
            model, t_eval, inputs={"a": a_value + 0.5 * h}, t_interp=t_interp
        )
        sol_neg = solver.solve(
            model, t_eval, inputs={"a": a_value - 0.5 * h}, t_interp=t_interp
        )
        dyda_fd = (sol_plus.all_ys[0] - sol_neg.all_ys[0]) / h
        dyda_fd = dyda_fd.transpose().reshape(-1, 1)

        np.testing.assert_allclose(
            dyda_ida,
            dyda_fd,
            rtol=1e-7,
            atol=1e-6,
        )

        # get the sensitivities for the variable
        d2uda = sol["2u"].sensitivities["a"]
        np.testing.assert_allclose(
            2 * dyda_ida[0:200:2].flatten(),
            d2uda,
            rtol=1e-7,
            atol=1e-6,
        )

    def test_ida_roberts_consistent_initialization(self):
        # this test implements a python version of the ida Roberts
        # example provided in sundials
        # see sundials ida examples pdf
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: 0.1 * v}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 2}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()

        # Solve a short interval -- consistent IC is computed in C++
        # by the Newton solver and IDACalcIC during solve()
        t_eval = np.linspace(0, 1, 10)
        sol = solver.solve(model, t_eval)

        # u(t0) = 0, v(t0) = 1 (corrected from v=2 by Newton IC solver)
        np.testing.assert_allclose(
            sol.all_ys[0][:, 0],
            [0, 1],
            rtol=1e-7,
            atol=1e-6,
        )

    def test_sensitivities_with_events(self):
        # this test implements a python version of the ida Roberts
        # example provided in sundials
        # see sundials ida examples pdf
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")
        model.rhs = {u: a * v + b}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 1}
        model.events = [pybamm.Event("1", 0.2 - u)]

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()

        t_eval = [0, 3]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 100)

        a_value = 0.1
        b_value = 0.0

        # solve first without sensitivities
        sol = solver.solve(
            model,
            t_eval,
            inputs={"a": a_value, "b": b_value},
            calculate_sensitivities=True,
            t_interp=t_interp,
        )

        # test that y[1] remains constant
        np.testing.assert_allclose(
            sol.all_ys[0][1, :],
            np.ones(sol.t.shape),
            rtol=1e-7,
            atol=1e-6,
        )

        # test that y[0] = to true solution
        true_solution = a_value * sol.t
        np.testing.assert_allclose(
            sol.all_ys[0][0, :],
            true_solution,
            rtol=1e-7,
            atol=1e-6,
        )

        # evaluate the sensitivities using idas
        dyda_ida = sol.sensitivities["a"]
        dydb_ida = sol.sensitivities["b"]

        # evaluate the sensitivities using finite difference
        h = 1e-6
        sol_plus = solver.solve(
            model,
            t_eval,
            inputs={"a": a_value + 0.5 * h, "b": b_value},
            t_interp=t_interp,
        )
        sol_neg = solver.solve(
            model,
            t_eval,
            inputs={"a": a_value - 0.5 * h, "b": b_value},
            t_interp=t_interp,
        )
        max_index = min(sol_plus.all_ys[0].shape[1], sol_neg.all_ys[0].shape[1]) - 1
        dyda_fd = (
            sol_plus.all_ys[0][:, :max_index] - sol_neg.all_ys[0][:, :max_index]
        ) / h
        dyda_fd = dyda_fd.transpose().reshape(-1, 1)

        np.testing.assert_allclose(
            dyda_ida[: (2 * max_index), :],
            dyda_fd,
            rtol=1e-7,
            atol=1e-6,
        )

        sol_plus = solver.solve(
            model,
            t_eval,
            inputs={"a": a_value, "b": b_value + 0.5 * h},
            t_interp=t_interp,
        )
        sol_neg = solver.solve(
            model,
            t_eval,
            inputs={"a": a_value, "b": b_value - 0.5 * h},
            t_interp=t_interp,
        )
        max_index = min(sol_plus.all_ys[0].shape[1], sol_neg.all_ys[0].shape[1]) - 1
        dydb_fd = (
            sol_plus.all_ys[0][:, :max_index] - sol_neg.all_ys[0][:, :max_index]
        ) / h
        dydb_fd = dydb_fd.transpose().reshape(-1, 1)

        np.testing.assert_allclose(
            dydb_ida[: (2 * max_index), :],
            dydb_fd,
            rtol=1e-7,
            atol=1e-6,
        )

    def test_failures(self):
        # this test implements a python version of the ida Roberts
        # example provided in sundials
        # see sundials ida examples pdf
        model = pybamm.BaseModel()
        model.use_jacobian = False
        u = pybamm.Variable("u")
        model.rhs = {u: -0.1 * u}
        model.initial_conditions = {u: 1}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()

        t_eval = [0, 3]
        with pytest.raises(pybamm.SolverError, match=r"KLU requires the Jacobian"):
            solver.solve(model, t_eval)

        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -0.1 * u}
        model.initial_conditions = {u: 1}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()

        # will give solver error
        t_eval = [0, -3]
        with pytest.raises(
            pybamm.SolverError, match=r"t_eval must increase monotonically"
        ):
            solver.solve(model, t_eval)

        # try and solve model with numerical issues so the solver fails
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -0.1 / u}
        model.initial_conditions = {u: 0}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()

        t_eval = [0, 3]
        with pytest.raises(pybamm.SolverError):
            solver.solve(model, t_eval)

    def test_rust_klu_requires_jacobian(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -u}
        model.initial_conditions = {u: 1}
        model.use_jacobian = False
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        with pytest.raises(pybamm.SolverError, match=r"KLU requires the Jacobian"):
            pybamm.IDAKLUSolver().solve(model, np.array([0.0, 1.0]))

    def test_dae_solver_algebraic_model(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.algebraic = {var: var + 1}
        model.initial_conditions = {var: 0}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()
        t_eval = [0, 1]
        solution = solver.solve(model, t_eval)
        np.testing.assert_array_equal(solution.all_ys[0], -1)

        # change initial_conditions and re-solve (to test if ics_only works)
        model.concatenated_initial_conditions = pybamm.Vector(np.array([[1]]))
        solution = solver.solve(model, t_eval)
        np.testing.assert_array_equal(solution.all_ys[0], -1)

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_banded(self, convert_to_format):
        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = convert_to_format
        param = model.default_parameter_values
        param.process_model(model)
        geometry = model.default_geometry
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)

        t_eval = [0, 3600]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 100)
        solver = pybamm.IDAKLUSolver()
        soln = solver.solve(model, t_eval, t_interp=t_interp)

        options = {
            "jacobian": "banded",
            "linear_solver": "SUNLinSol_Band",
        }
        solver_banded = pybamm.IDAKLUSolver(options=options)
        soln_banded = solver_banded.solve(model, t_eval, t_interp=t_interp)

        np.testing.assert_allclose(
            soln.all_ys[0], soln_banded.all_ys[0], rtol=1e-6, atol=1e-5
        )

    def test_banded_rust_model_takes_its_band_from_the_jacobian(self):
        # x2 and x3 read the states two before them: two subdiagonals, no superdiagonal,
        # so a band read the wrong way round would leave those entries out
        model = pybamm.BaseModel()
        x = [pybamm.Variable(f"x{i}") for i in range(4)]
        model.rhs = {x[0]: -x[0], x[1]: -x[1], x[2]: x[0] - x[2], x[3]: x[1] - x[3]}
        model.initial_conditions = dict.fromkeys(x, pybamm.Scalar(1))
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)

        options = {"jacobian": "banded", "linear_solver": "SUNLinSol_Band"}
        solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10, options=options)
        t_interp = np.linspace(0, 1, 11)
        solution = solver.solve(model, [0, 1], t_interp=t_interp)

        # x0 = exp(-t), and x2' = exp(-t) - x2 from 1 gives (1 + t) exp(-t)
        np.testing.assert_allclose(
            solution.y[2], (1 + solution.t) * np.exp(-solution.t), rtol=1e-6
        )

    @pytest.mark.parametrize(
        ("num_threads", "n_inputs"),
        [
            # One solver, so every solve runs on the GIL-holding thread
            (1, 2),
            # More solvers than input sets, so the team is capped at one thread
            # per set and the worker buffers its set
            (4, 2),
            # More input sets than threads, so each thread solves several
            (2, 4),
        ],
    )
    def test_diagnostics_emitted_once_per_input_set(
        self, decay_model, num_threads, n_inputs, caplog, capsys
    ):
        t_eval = np.linspace(0, 1, 3)
        inputs = [{"a": 1.0 + i} for i in range(n_inputs)]
        solver = pybamm.IDAKLUSolver(
            options={"print_stats": True, "num_threads": num_threads}
        )

        # Send the log to stdout too, so it can be ordered against py::print
        handler = logging.StreamHandler(sys.stdout)
        pybamm.logger.addHandler(handler)
        try:
            with caplog.at_level(logging.DEBUG, logger=pybamm.logger.name):
                solver.solve(decay_model, t_eval, t_interp=t_eval, inputs=inputs)
        finally:
            pybamm.logger.removeHandler(handler)

        lines = capsys.readouterr().out.splitlines()
        starts = [i for i, line in enumerate(lines) if line.startswith("Integrating")]
        stats = [i for i, line in enumerate(lines) if line.startswith("Solver Stats:")]
        assert len(starts) == len(stats) == n_inputs
        # Values are printed through py::print, so the tab prefix is preserved
        assert "\tNumber of steps =" in "\n".join(lines)
        # The calling thread streams its first set live, so that set's
        # statistics come before every later trace
        assert stats[0] < starts[1]

    def test_debug_log_emitted_when_solve_fails(self, caplog):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.InputParameter("a")
        model.rhs = {u: a * u**2}
        model.initial_conditions = {u: 1}
        model.variables = {"u": u}
        pybamm.Discretisation().process_model(model)

        # More input sets than threads, so the worker thread buffers the sets it
        # takes and only the flush after the parallel region can emit them
        solver = pybamm.IDAKLUSolver(options={"num_threads": 2})
        inputs = [{"a": 1.0 + i} for i in range(4)]
        # u' = a u^2 blows up at t = 1/a, so integrating to t = 5 fails
        with (
            caplog.at_level(logging.DEBUG, logger=pybamm.logger.name),
            pytest.raises(pybamm.SolverError, match="IDA_ERR_FAIL"),
        ):
            solver.solve(model, np.array([0.0, 5.0]), inputs=inputs)

        # A partial solution is still returned, so every set is solved and the
        # worker's traces prove its buffer was drained
        starts = [m for m in caplog.messages if m.startswith("Integrating from t =")]
        assert len(starts) == len(inputs)
        assert any(m.startswith("Step ") for m in caplog.messages)

    def test_debug_log_flushed_when_solve_raises(self, caplog):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.InputParameter("a")
        # The residual is NaN from t = 0, so the C++ solve throws instead of
        # returning a partial solution, taking the rethrow path out of the group
        model.rhs = {u: a * pybamm.sqrt(-u)}
        model.initial_conditions = {u: 1}
        model.variables = {"u": u}
        pybamm.Discretisation().process_model(model)

        # More input sets than threads, so the worker thread buffers its sets
        solver = pybamm.IDAKLUSolver(options={"num_threads": 2})
        inputs = [{"a": 1.0 + i} for i in range(4)]
        with (
            caplog.at_level(logging.DEBUG, logger=pybamm.logger.name),
            pytest.raises(pybamm.SolverError),
        ):
            solver.solve(model, np.array([0.0, 5.0]), inputs=inputs)

        # A failing set does not stop the others, and the worker's traces can
        # only come from the flush before the rethrow
        starts = [m for m in caplog.messages if m.startswith("Integrating from t =")]
        assert len(starts) == 4

    def test_solve_interrupted_from_debug_logger(self, caplog, monkeypatch):
        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
        _debug_logger = pybamm.logger.debug

        # applies a ctrl-C to keyboard interrupt on the first step of the simulation
        def logger_interrupts_on_first_step(msg, *args, **kwargs):
            _debug_logger(msg, *args, **kwargs)
            if isinstance(msg, str) and msg.startswith("Step "):
                raise KeyboardInterrupt

        monkeypatch.setattr(pybamm.logger, "debug", logger_interrupts_on_first_step)
        with (
            caplog.at_level(logging.DEBUG, logger=pybamm.logger.name),
            pytest.raises(KeyboardInterrupt),
        ):
            sim.solve([0, 3600])

        assert not any(m.startswith("Integration complete") for m in caplog.messages)

    @staticmethod
    def _count_sets_started_after_interrupt(
        model, num_threads, n_inputs, caplog, monkeypatch
    ):
        _debug_logger = pybamm.logger.debug
        interrupted = []

        # Interrupts only once, so the flush after the parallel region still
        # emits the traces other threads buffered
        def logger_interrupts_on_first_step(msg, *args, **kwargs):
            _debug_logger(msg, *args, **kwargs)
            if not interrupted and isinstance(msg, str) and msg.startswith("Step "):
                interrupted.append(msg)
                raise KeyboardInterrupt

        monkeypatch.setattr(pybamm.logger, "debug", logger_interrupts_on_first_step)
        solver = pybamm.IDAKLUSolver(options={"num_threads": num_threads})
        inputs = [{"a": 1.0 + i} for i in range(n_inputs)]
        with (
            caplog.at_level(logging.DEBUG, logger=pybamm.logger.name),
            pytest.raises(KeyboardInterrupt),
        ):
            solver.solve(model, np.array([0.0, 5.0]), inputs=inputs)
        return sum(m.startswith("Integrating from t =") for m in caplog.messages)

    def test_solve_interrupted_stops_later_input_sets(
        self, decay_model, caplog, monkeypatch
    ):
        started = self._count_sets_started_after_interrupt(
            decay_model, 1, 5, caplog, monkeypatch
        )
        assert started == 1

    def test_solve_interrupted_stops_every_thread(
        self, decay_model, caplog, monkeypatch
    ):
        # The other thread may finish the set it holds, but takes no more. Enough
        # sets that it cannot finish them all before thread 0's first step
        n_inputs = 4000
        started = self._count_sets_started_after_interrupt(
            decay_model, 2, n_inputs, caplog, monkeypatch
        )
        assert started < n_inputs

    def test_setup_options(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -0.1 * u}
        model.algebraic = {v: v - u}
        model.initial_conditions = {u: 1, v: 1}
        disc = pybamm.Discretisation()
        disc.process_model(model)

        t_eval = np.linspace(0, 1, 3)
        t_interp = t_eval
        solver = pybamm.IDAKLUSolver()
        soln_base = solver.solve(model, t_eval, t_interp=t_interp)

        # test print_stats
        solver = pybamm.IDAKLUSolver(options={"print_stats": True})
        f = io.StringIO()
        with redirect_stdout(f):
            solver.solve(model, t_eval, t_interp=t_interp)
        s = f.getvalue()
        assert "Solver Stats" in s

        solver = pybamm.IDAKLUSolver(options={"print_stats": False})
        f = io.StringIO()
        with redirect_stdout(f):
            solver.solve(model, t_eval, t_interp=t_interp)
        s = f.getvalue()
        assert len(s) == 0

        jacobians = ["none", "dense", "sparse", "matrix-free", "garbage"]
        linear_solvers = [
            "SUNLinSol_SPBCGS",
            "SUNLinSol_Dense",
            "SUNLinSol_KLU",
            "SUNLinSol_SPFGMR",
            "SUNLinSol_SPGMR",
            "SUNLinSol_SPTFQMR",
            "garbage",
        ]
        preconditions = ["none", "BBDP"]

        # Test jacobian/linear_solver/preconditioner combinations
        for jacobian, linear_solver, precon in itertools.product(
            jacobians, linear_solvers, preconditions
        ):
            options = {
                "jacobian": jacobian,
                "linear_solver": linear_solver,
                "preconditioner": precon,
            }
            solver = pybamm.IDAKLUSolver(
                atol=1e-8,
                rtol=1e-8,
                options=options,
            )
            works = (
                (jacobian == "none" and (linear_solver == "SUNLinSol_Dense"))
                or (jacobian == "dense" and (linear_solver == "SUNLinSol_Dense"))
                or (
                    jacobian == "sparse"
                    and (
                        linear_solver != "SUNLinSol_Dense"
                        and linear_solver != "garbage"
                    )
                )
                or (
                    jacobian == "matrix-free"
                    and (
                        linear_solver != "SUNLinSol_KLU"
                        and linear_solver != "SUNLinSol_Dense"
                        and linear_solver != "garbage"
                    )
                )
            )

            if works:
                soln = solver.solve(model, t_eval, t_interp=t_interp)
                np.testing.assert_allclose(
                    soln.all_ys[0], soln_base.all_ys[0], rtol=1e-5, atol=1e-4
                )
            else:
                with pytest.raises(ValueError):
                    _ = solver.solve(model, t_eval, t_interp=t_interp)

    def test_rust_dense_jacobian_matches_sparse(self):
        # The structural zero at (0, v) exercises the dense scatter path.
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -0.1 * u}
        model.algebraic = {v: v - u}
        model.initial_conditions = {u: 1, v: 1}
        model.convert_to_format = "rust"
        disc = pybamm.Discretisation()
        disc.process_model(model)

        t_eval = np.array([0.0, 1.0])
        t_interp = np.linspace(0, 1, 100)
        base = pybamm.IDAKLUSolver(atol=1e-8, rtol=1e-8).solve(
            model, t_eval, t_interp=t_interp
        )
        for jacobian, linsol in [
            ("dense", "SUNLinSol_Dense"),
            ("none", "SUNLinSol_Dense"),
        ]:
            options = {
                "jacobian": jacobian,
                "linear_solver": linsol,
                "preconditioner": "none",
                "max_num_steps": 10_000,
            }
            solver = pybamm.IDAKLUSolver(atol=1e-8, rtol=1e-8, options=options)
            soln = solver.solve(model, t_eval, t_interp=t_interp)
            np.testing.assert_allclose(soln.y, base.y, rtol=1e-5, atol=1e-4)

    @pytest.mark.parametrize("root_method", ["lm", "hybr"])
    def test_rust_dae_generic_root_method(self, root_method):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -v}
        model.algebraic = {v: v - 2 * u}
        # Inconsistent, so the root method must solve for v(0) = 2
        model.initial_conditions = {u: 1, v: 1}
        model.variables = {"u": u, "v": v}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)

        t_interp = np.linspace(0, 1, 11)
        solver = pybamm.IDAKLUSolver(root_method=root_method, rtol=1e-8, atol=1e-10)
        solution = solver.solve(model, [0, 1], t_interp=t_interp)

        np.testing.assert_allclose(solution["v"](0.0), 2, rtol=1e-6)
        np.testing.assert_allclose(
            solution["u"](t_interp), np.exp(-2 * t_interp), rtol=1e-5
        )

    def test_rust_pure_algebraic_jacobian_diagonal(self):
        # The empty rhs's derivative must not widen to length 1 and shift the diagonal.
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.algebraic = {var: var + 1}
        model.initial_conditions = {var: 0}
        model.convert_to_format = "rust"

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()
        solution = solver.solve(model, [0, 1])
        np.testing.assert_array_equal(solution.y, -1)

    def test_an_unknown_option_is_rejected(self):
        # Merging a misspelt key through leaves the caller on the default.
        with pytest.raises(pybamm.SolverError, match=r"Unknown IDAKLU solver option"):
            pybamm.IDAKLUSolver(options={"num_thread": 4})

    def test_solver_options(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -0.1 * u}
        model.algebraic = {v: v - u}
        model.initial_conditions = {u: 1, v: 1}
        disc = pybamm.Discretisation()
        disc.process_model(model)

        t_eval = [0, 1]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 100)
        solver = pybamm.IDAKLUSolver()
        soln_base = solver.solve(model, t_eval, t_interp=t_interp)

        options_success = {
            "max_order_bdf": 4,
            "max_num_steps": 490,
            "dt_init": 0.01,
            "dt_min": 1e-6,
            "dt_max": 1000.9,
            "max_error_test_failures": 11,
            "max_nonlinear_iterations": 5,
            "max_convergence_failures": 11,
            "nonlinear_convergence_coefficient": 1.0,
            "suppress_algebraic_error": True,
            "nonlinear_convergence_coefficient_ic": 0.01,
            "max_num_steps_ic": 6,
            "max_num_jacobians_ic": 5,
            "max_num_iterations_ic": 11,
            "max_linesearch_backtracks_ic": 101,
            "linesearch_off_ic": True,
            "init_all_y_ic": False,
            "linear_solver": "SUNLinSol_KLU",
            "linsol_max_iterations": 6,
            "klu_pivot_tolerance": 1.0,
            "epsilon_linear_tolerance": 0.06,
            "increment_factor": 0.99,
            "linear_solution_scaling": False,
            "hermite_reduction_factor": 1.1,
        }

        # test everything works
        for option, value in options_success.items():
            options = {option: value}
            solver = pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-6, options=options)
            soln = solver.solve(model, t_eval)
            # Hermite upsample y
            itp = CubicHermiteSpline(soln.t, soln.all_ys[0], soln.all_yps[0], axis=1)
            y_upsampled = itp(t_interp)

            # Asserts
            assert all(v == solver.options[k] for k, v in options.items())
            np.testing.assert_allclose(
                y_upsampled, soln_base.all_ys[0], rtol=1e-5, atol=1e-4
            )

        options_fail = {
            "max_order_bdf": -1,
            "max_num_steps_ic": -1,
            "max_num_jacobians_ic": -1,
            "max_num_iterations_ic": -1,
            "max_linesearch_backtracks_ic": -1,
            "epsilon_linear_tolerance": -1.0,
            "increment_factor": -1.0,
            "hermite_reduction_factor": -1.0,
            "klu_pivot_tolerance": 0.0,
        }

        # test that the solver throws a warning
        for option, value in options_fail.items():
            options = {option: value}
            with pytest.raises(pybamm.SolverError):
                solver = pybamm.IDAKLUSolver(options=options)
                solver.solve(model, t_eval)

    @pytest.mark.parametrize("value", [0, -1])
    def test_max_linesearch_backtracks_ic_must_be_positive(self, value):
        with pytest.raises(pybamm.SolverError, match="max_linesearch_backtracks_ic"):
            pybamm.IDAKLUSolver(options={"max_linesearch_backtracks_ic": value})

    @pytest.mark.parametrize("value", [-0.1, 0.0, 1.5, True, "0.1"])
    def test_klu_pivot_tolerance_must_be_in_unit_interval(self, value):
        with pytest.raises(pybamm.SolverError, match="klu_pivot_tolerance"):
            pybamm.IDAKLUSolver(options={"klu_pivot_tolerance": value})

    def test_with_output_variables(self):
        # Construct a model and solve for all variables, then test
        # the 'output_variables' option for each variable in turn, confirming
        # equivalence
        input_parameters = {}  # Sensitivities dictionary
        t_eval = [0, 3600]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 100)

        # construct model
        def construct_model():
            model = pybamm.lithium_ion.DFN()
            geometry = model.default_geometry
            param = model.default_parameter_values
            param.update({key: "[input]" for key in input_parameters})
            param.process_model(model)
            param.process_geometry(geometry)
            var_pts = {"x_n": 50, "x_s": 50, "x_p": 50, "r_n": 5, "r_p": 5}
            mesh = pybamm.Mesh(geometry, model.default_submesh_types, var_pts)
            disc = pybamm.Discretisation(
                mesh,
                model.default_spatial_methods,
                remove_independent_variables_from_rhs=True,
            )
            disc.process_model(model)
            return model

        options = {
            "linear_solver": "SUNLinSol_KLU",
            "jacobian": "sparse",
            "num_threads": 4,
        }

        # Use a selection of variables of different types
        output_variables = [
            "Voltage [V]",
            "Time [min]",
            "Current [A]",
            "r_n [m]",
            "x [m]",
            "x_s [m]",
            "Gradient of negative electrolyte potential [V.m-1]",
            "Negative particle flux [mol.m-2.s-1]",
            "Discharge capacity [A.h]",  # ExplicitTimeIntegral
            "Throughput capacity [A.h]",  # ExplicitTimeIntegral
        ]

        # vars that are not in the output_variables list, but are still accessible as
        # they are either model parameters, or do not require access to the state vector
        model_vars = [
            "Time [s]",
            "C-rate",
            "Ambient temperature [K]",
            "Porosity",
        ]

        # A list of variables that are not in the model and cannot be computed
        inaccessible_vars = [
            "Terminal voltage [V]",
            "Negative particle surface stoichiometry",
            "Electrode current density [A.m-2]",
            "Power [W]",
            "Resistance [Ohm]",
        ]

        # Use the full model as comparison (tested separately)
        solver_all = pybamm.IDAKLUSolver(
            atol=1e-8,
            rtol=1e-8,
            options=options,
        )
        sol_all = solver_all.solve(
            construct_model(),
            t_eval,
            inputs=input_parameters,
            calculate_sensitivities=True,
            t_interp=t_interp,
        )

        # Solve for a subset of variables and compare results
        solver = pybamm.IDAKLUSolver(
            atol=1e-8,
            rtol=1e-8,
            options=options,
            output_variables=output_variables,
        )
        sol = solver.solve(
            construct_model(),
            t_eval,
            inputs=input_parameters,
            t_interp=t_interp,
        )

        # Compare output to sol_all
        for varname in [*output_variables, *model_vars]:
            np.testing.assert_allclose(
                sol[varname](t_eval), sol_all[varname](t_eval), rtol=1e-4, atol=1e-3
            )

        # Check that the missing variables are not available in the solution
        for varname in inaccessible_vars:
            with pytest.raises(KeyError):
                sol[varname].data

        # Check Solution is marked
        assert sol.variables_returned is True

    def test_with_sparse_output_variables_and_sensitivities(self):
        # These outputs have structural zeros, so the solver returns fewer rows
        # than entries; their sensitivities must match a full-state solve's
        output_variables = [
            "Negative particle flux [mol.m-2.s-1]",
            "Gradient of electrolyte potential [V.m-1]",
            "Voltage [V]",
        ]
        params = pybamm.ParameterValues("Chen2020")
        params.update({"Current function [A]": "[input]"})
        var_pts = {"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 3, "r_p": 3}
        solutions = []
        for solver_output_variables in (None, output_variables):
            solver = pybamm.IDAKLUSolver(output_variables=solver_output_variables)
            sim = pybamm.Simulation(
                pybamm.lithium_ion.SPMe(),
                parameter_values=params,
                var_pts=var_pts,
                solver=solver,
            )
            solutions.append(
                sim.solve(
                    [0, 600],
                    inputs={"Current function [A]": 5.0},
                    calculate_sensitivities=True,
                    t_interp=np.linspace(0, 600, 7),
                )
            )
        full, outputs_only = solutions

        for name in output_variables:
            expected = full[name].sensitivities["Current function [A]"]
            assert np.any(expected != 0)
            np.testing.assert_allclose(
                outputs_only[name].sensitivities["Current function [A]"],
                expected,
                rtol=1e-8,
                atol=1e-14,
            )

    def test_sparse_discrete_sum_output_variable_joins_with_sensitivities(self):
        # The gradient has structural zeros, which a product keeps, so the solver
        # returns fewer rows than entries; the term at t = 300 must count once
        name = "Gradient of electrolyte potential [V.m-1]"
        data_times = np.linspace(0, 600, 7)
        params = pybamm.ParameterValues("Chen2020")
        params.update({"Current function [A]": "[input]"})
        var_pts = {"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 3, "r_p": 3}

        def solve(t_eval, output_variables):
            model = pybamm.lithium_ion.SPMe()
            data = pybamm.DiscreteTimeData(
                data_times, np.zeros_like(data_times), "data"
            )
            model.variables["Sum"] = pybamm.DiscreteTimeSum(
                model.variables[name] * (1 + data)
            )
            sim = pybamm.Simulation(
                model,
                parameter_values=params,
                var_pts=var_pts,
                solver=pybamm.IDAKLUSolver(output_variables=output_variables),
            )
            in_span = (data_times >= t_eval[0]) & (data_times <= t_eval[1])
            return sim.solve(
                t_eval,
                inputs={"Current function [A]": 5.0},
                calculate_sensitivities=True,
                t_interp=data_times[in_span],
            )

        full, outputs_only = (
            (solve([0, 300], output_variables) + solve([300, 600], output_variables))[
                "Sum"
            ]
            for output_variables in (None, ["Sum"])
        )

        expected = full.sensitivities["Current function [A]"]
        assert np.any(expected != 0)
        np.testing.assert_allclose(outputs_only.entries, full.entries, rtol=1e-6)
        np.testing.assert_allclose(
            outputs_only.sensitivities["Current function [A]"],
            expected,
            rtol=1e-5,
            atol=1e-10,
        )

    @pytest.mark.parametrize("output_variables", [["zero"], ["zero", "u"]])
    def test_output_variable_with_no_structural_nonzeros(self, output_variables):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -u}
        model.initial_conditions = {u: 1}
        # The solver returns no rows for a variable with no structural nonzeros
        model.variables = {"u": u, "zero": pybamm.Matrix(csc_matrix((1, 1)))}
        t_interp = np.linspace(0, 1, 5)

        sol = pybamm.IDAKLUSolver(output_variables=output_variables).solve(
            model, [0, 1], t_interp=t_interp
        )

        np.testing.assert_array_equal(sol["zero"](t_interp), np.zeros(5))
        if "u" in output_variables:
            np.testing.assert_allclose(sol["u"](t_interp), np.exp(-t_interp), rtol=1e-3)

    def test_output_variables_sensitivities_to_some_inputs(self):
        model = pybamm.BaseModel()
        c = pybamm.Variable("c")
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")
        model.rhs = {c: -a * c}
        model.initial_conditions = {c: 1}
        model.variables = {"w": b * c}
        t_interp = np.linspace(0, 1, 11)

        solver = pybamm.IDAKLUSolver(output_variables=["w"], rtol=1e-8, atol=1e-10)
        sol = solver.solve(
            model,
            [0, 1],
            t_interp=t_interp,
            inputs={"a": 1.0, "b": 2.0},
            calculate_sensitivities=["b"],
        )

        # dw/db = c = e^-t; a is not a sensitivity input, so it has no entry
        sensitivities = sol["w"].sensitivities
        assert sorted(sensitivities) == ["all", "b"]
        np.testing.assert_allclose(
            sensitivities["all"], np.exp(-t_interp)[:, np.newaxis], rtol=1e-6
        )
        np.testing.assert_allclose(sensitivities["b"], np.exp(-t_interp), rtol=1e-6)

    def test_output_variables_sensitivities_to_more_inputs_than_times(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a, b, c = (pybamm.InputParameter(name) for name in "abc")
        model.rhs = {u: a + 2 * b + 3 * c}
        model.initial_conditions = {u: 0}
        model.variables = {"u": u}

        sol = pybamm.IDAKLUSolver(output_variables=["u"]).solve(
            model,
            [0, 1],
            t_interp=np.array([0.0, 1.0]),
            inputs={"a": 1.0, "b": 1.0, "c": 1.0},
            calculate_sensitivities=True,
        )

        # u = (a + 2 b + 3 c) t
        for name, factor in zip("abc", [1, 2, 3], strict=True):
            np.testing.assert_allclose(
                sol["u"].sensitivities[name], [0, factor], atol=1e-10
            )
            np.testing.assert_allclose(
                sol.last_state.sensitivities[name], [[factor]], rtol=1e-10
            )

    @pytest.mark.parametrize("output_variables", [None, ["u"], ["u", "v"]])
    def test_step_with_output_variables_and_sensitivities(self, output_variables):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        a = pybamm.InputParameter("a")
        model.rhs = {u: a * v, v: -v}
        model.initial_conditions = {u: 0, v: 1}
        model.variables = {"u": u, "v": v}
        solver = pybamm.IDAKLUSolver(
            output_variables=output_variables, rtol=1e-8, atol=1e-10
        )

        sol = None
        for _ in range(2):
            sol = solver.step(
                sol, model, 1.0, inputs={"a": 2.0}, calculate_sensitivities=True
            )

        # du/da is the integral of v = e^-t, continued from the first step
        np.testing.assert_allclose(
            sol["u"].sensitivities["a"], 1 - np.exp(-sol.t), rtol=1e-6, atol=1e-9
        )

    def test_sparse_output_variable_sensitivities_rust_matches_casadi(self):
        # Rust outputs are always dense, so the sparse-output guard never applies.
        input_parameters = {
            "Current function [A]": 0.222,
            "Separator porosity": 0.3,
        }
        var_name = "Negative particle flux [mol.m-2.s-1]"

        model_ref = pybamm.lithium_ion.DFN()
        model_ref.convert_to_format = "casadi"
        params_ref = model_ref.default_parameter_values
        params_ref.update({"Current function [A]": "[input]"})
        rtol, atol = 1e-8, 1e-10
        sim_ref = pybamm.Simulation(
            model_ref,
            solver=pybamm.IDAKLUSolver(rtol=rtol, atol=atol),
            parameter_values=params_ref,
        )
        # both solves output the same times, whatever steps they take
        t_interp = np.linspace(0, 100, 11)
        sol_ref = sim_ref.solve(
            [0, 100],
            t_interp=t_interp,
            inputs=input_parameters,
            calculate_sensitivities=True,
        )

        model = pybamm.lithium_ion.DFN()
        model.convert_to_format = "rust"
        params = model.default_parameter_values
        params.update({"Current function [A]": "[input]"})
        solver = pybamm.IDAKLUSolver(rtol=rtol, atol=atol, output_variables=[var_name])
        sim = pybamm.Simulation(model, solver=solver, parameter_values=params)
        sol = sim.solve(
            [0, 100],
            t_interp=t_interp,
            inputs=input_parameters,
            calculate_sensitivities=True,
        )

        # two separate solves agree to within a small multiple of their tolerances
        np.testing.assert_allclose(
            sol[var_name].data,
            sol_ref[var_name].data,
            rtol=100 * rtol,
            atol=100 * atol,
        )
        np.testing.assert_allclose(
            np.asarray(sol[var_name].sensitivities["Current function [A]"]),
            np.asarray(sol_ref[var_name].sensitivities["Current function [A]"]),
            rtol=1e-5,
            atol=1e-9,
        )

    def test_with_output_variables_and_sensitivities(self):
        # Construct a model and solve for all variables, then test
        # the 'output_variables' option for each variable in turn, confirming
        # equivalence
        input_parameters = {  # Sensitivities dictionary
            "Current function [A]": 0.222,
            "Separator porosity": 0.3,
        }

        # construct model
        model = pybamm.lithium_ion.DFN()
        geometry = model.default_geometry
        param = model.default_parameter_values
        param.update({key: "[input]" for key in input_parameters})
        param.process_model(model)
        param.process_geometry(geometry)
        var_pts = {"x_n": 50, "x_s": 50, "x_p": 50, "r_n": 5, "r_p": 5}
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)

        t_eval = [0, 100]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 5)

        options = {
            "linear_solver": "SUNLinSol_KLU",
            "jacobian": "sparse",
            "num_threads": 4,
            "max_num_steps": 1000,
        }

        # Use a selection of variables of different types
        output_variables = [
            "Voltage [V]",  # 0D
            "x [m]",  # 1D, empty sensitivities
            "Negative electrode potential [V]",  # 1D
            "Negative particle concentration [mol.m-3]",  # 2D
            "Throughput capacity [A.h]",  # ExplicitTimeIntegral
        ]

        # Use the full model as comparison (tested separately)
        solver_all = pybamm.IDAKLUSolver(
            atol=1e-8,
            rtol=1e-8,
            options=options,
        )
        sol_all = solver_all.solve(
            model,
            t_eval,
            inputs=input_parameters,
            calculate_sensitivities=True,
            t_interp=t_interp,
        )

        # Solve for a subset of variables and compare results
        solver = pybamm.IDAKLUSolver(
            atol=1e-8,
            rtol=1e-8,
            options=options,
            output_variables=output_variables,
        )
        sol = solver.solve(
            model,
            t_eval,
            inputs=input_parameters,
            calculate_sensitivities=True,
            t_interp=t_interp,
        )

        # Compare output to sol_all
        tol = 1e-5
        for varname in output_variables:
            np.testing.assert_allclose(
                sol[varname](t_interp),
                sol_all[varname](t_interp),
                rtol=tol,
                atol=tol,
            )

            # Test `all` key shape
            assert (
                sol[varname].sensitivities["all"].shape
                == sol_all[varname].sensitivities["all"].shape
            )

        # test each of the sensitivity calculations match
        for varname in output_variables:
            for key in input_parameters:
                np.testing.assert_allclose(
                    sol[varname].sensitivities[key],
                    sol_all[varname].sensitivities[key],
                    rtol=tol,
                    atol=tol,
                    err_msg=f"Failed for '{varname}', sensitivity '{key}'",
                )

    def test_output_variables_sensitivities_are_keyed_by_sensitivity_parameters(
        self,
    ):
        # An input that no sensitivity was requested for takes no key or column.
        parameter_values = pybamm.ParameterValues("Chen2020")
        inputs = {
            "Current function [A]": 0.68,
            "Electrode height [m]": parameter_values["Electrode height [m]"],
        }
        parameter_values.update({key: "[input]" for key in inputs})
        name = "Voltage [V]"
        t_interp = np.linspace(0, 600, 11)

        def voltage_sensitivities(output_variables):
            sim = pybamm.Simulation(
                pybamm.lithium_ion.SPM(),
                parameter_values=parameter_values,
                solver=pybamm.IDAKLUSolver(output_variables=output_variables),
            )
            solution = sim.solve(
                [0, 600],
                t_interp=t_interp,
                inputs=inputs,
                calculate_sensitivities=["Current function [A]"],
            )
            return solution[name].sensitivities

        full = voltage_sensitivities(None)
        outputs_only = voltage_sensitivities([name])
        assert set(outputs_only) == {"all", "Current function [A]"}
        np.testing.assert_allclose(
            outputs_only["Current function [A]"],
            full["Current function [A]"],
            rtol=1e-6,
            atol=1e-10,
        )

    def test_with_output_variables_and_event_termination(self):
        model = pybamm.lithium_ion.DFN()
        parameter_values = pybamm.ParameterValues("Chen2020")

        sim = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            solver=pybamm.IDAKLUSolver(output_variables=["Terminal voltage [V]"]),
        )
        sol = sim.solve(np.linspace(0, 3600, 2))
        assert sol.termination == "event: Minimum voltage [V]"

        # create an event that doesn't require the state vector
        eps_p = model.variables["Positive electrode porosity"]
        model.events.append(
            pybamm.Event(
                "Zero positive electrode porosity cut-off",
                pybamm.min(eps_p),
                pybamm.EventType.TERMINATION,
            )
        )

        sim3 = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            solver=pybamm.IDAKLUSolver(output_variables=["Terminal voltage [V]"]),
        )
        sol3 = sim3.solve(np.linspace(0, 3600, 2))
        assert sol3.termination == "event: Minimum voltage [V]"

    def test_closest_event_idx_set_after_root_return(self):
        # IDAKLU must populate Solution.closest_event_idx after a root return so
        # BaseSolver.get_termination_reason short-circuits instead of re-walking
        # every TERMINATION event's symbolic expression on the Python side. That
        # slow path generated tens of thousands of small numpy allocations per
        # long event-terminated cycling run.
        cycle = (
            "Discharge at 1C until 3.0 V",
            "Charge at 1C until 4.2 V",
            "Hold at 4.2 V until C/50",
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=pybamm.Experiment([cycle] * 2, period=300),
            solver=pybamm.IDAKLUSolver(output_variables=["Voltage [V]"]),
        )
        sim.solve()

        event_steps = [
            step
            for cycle_sol in sim.solution.cycles
            for step in cycle_sol.steps
            if step.termination.startswith("event:")
        ]
        assert event_steps, "expected at least one event-terminated step"
        # The index must also resolve to the same event name the slow path in
        # BaseSolver.get_termination_reason would have picked.
        for step in event_steps:
            assert step.closest_event_idx is not None, (
                f"event-terminated step {step.termination!r} has "
                f"closest_event_idx=None — BaseSolver will fall back to "
                f"per-step Python event re-evaluation"
            )
            terminate_events = [
                e
                for e in step.all_models[-1].events
                if e.event_type == pybamm.EventType.TERMINATION
            ]
            picked = terminate_events[step.closest_event_idx].name
            assert step.termination == f"event: {picked}", (
                f"closest_event_idx={step.closest_event_idx} resolves to "
                f"{picked!r}, but step.termination is {step.termination!r}"
            )

    @staticmethod
    def _state_derivative_event_model(events, convert_to_format="casadi"):
        # y' = -y and algebraic z = y^2, so z' = -2 y^2 by the chain rule
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        z = pybamm.Variable("z")
        model.rhs = {y: -y}
        model.algebraic = {z: z - y**2}
        model.initial_conditions = {y: 1, z: 1}
        model.variables = {"y": y, "z": z}
        model.events = [pybamm.Event(name, fn(y, z)) for name, fn in events.items()]
        model.convert_to_format = convert_to_format
        pybamm.Discretisation().process_model(model)
        return model

    @pytest.mark.parametrize("output_variables", [None, ["y"]])
    @pytest.mark.parametrize("calc_ic", [True, False])
    @pytest.mark.parametrize(
        ("event_fn", "t_event"),
        [
            # differential state: y' = -y > -0.5 until y = 0.5
            (lambda y, z: -0.5 - y.diff(pybamm.t), np.log(2)),
            # algebraic state: z' = -2 y^2 > -0.5 until y = 0.5
            (lambda y, z: -0.5 - z.diff(pybamm.t), np.log(2)),
            # observable, by the chain rule: d(y z)/dt = -3 y^3 > -3/8 until y = 0.5
            (lambda y, z: -3 / 8 - (y * z).diff(pybamm.t), np.log(2)),
            # z' = -2 y^2 < -1 until y^2 = 0.5, though IDA's initial yp has z' = 0
            (lambda y, z: -1 - z.diff(pybamm.t), np.log(2) / 2),
            # a root inside the first step, just after t0, is still reported
            (lambda y, z: y - (1 - 1e-10), 1e-10),
            # the same for an event reading yp, which IDA skips in its first step
            (lambda y, z: y - (1 - 1e-10) + 1e-20 * z.diff(pybamm.t), 1e-10),
        ],
    )
    # 0.2 is a breakpoint, where IDA is reinitialized
    @pytest.mark.parametrize("t_eval", [[0, 5], np.array([0, 0.2, 5])])
    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_state_derivative_event(
        self, convert_to_format, event_fn, t_event, t_eval, calc_ic, output_variables
    ):
        model = self._state_derivative_event_model(
            {"derivative event": event_fn}, convert_to_format=convert_to_format
        )
        solver = pybamm.IDAKLUSolver(
            rtol=1e-8,
            atol=1e-8,
            options={"calc_ic": calc_ic},
            output_variables=output_variables,
        )
        solution = solver.solve(model, t_eval)
        assert solution.termination == "event: derivative event"
        np.testing.assert_allclose(solution.t[-1], t_event, rtol=1e-5)

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    @pytest.mark.parametrize("output_variables", [None, ["y"]])
    @pytest.mark.parametrize("calc_ic", [True, False])
    def test_state_derivative_event_violated_at_initial_conditions(
        self, convert_to_format, calc_ic, output_variables
    ):
        # z' = -2 at t = 0, so z' > -1 is violated before the first step
        model = self._state_derivative_event_model(
            {"derivative event": lambda y, z: z.diff(pybamm.t) + 1},
            convert_to_format=convert_to_format,
        )
        solver = pybamm.IDAKLUSolver(
            options={"calc_ic": calc_ic}, output_variables=output_variables
        )
        with pytest.raises(
            pybamm.SolverError, match=r"\['derivative event'\] are non-positive"
        ):
            solver.solve(model, [0, 5])

    @pytest.mark.parametrize(
        ("plain_event", "match"),
        [
            # an event not reading yp is known at t0, ahead of the failed step
            (lambda y: y - 2, r"\['plain'\] are non-positive at initial"),
            # with none at t0, the events reading yp are unknown: the failure stands
            (lambda y: y - 0.5, r"IDASolve at t0"),
        ],
    )
    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_state_derivative_event_with_failed_first_step(
        self, convert_to_format, plain_event, match
    ):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        z = pybamm.Variable("z")
        model.rhs = {y: -y}
        # the algebraic residual is NaN for t > 0, so the first step fails
        model.algebraic = {z: z - pybamm.sqrt(-pybamm.t)}
        model.initial_conditions = {y: 1, z: 0}
        model.events = [
            pybamm.Event("plain", plain_event(y)),
            pybamm.Event("derivative", y.diff(pybamm.t) + 10),
        ]
        model.convert_to_format = convert_to_format
        pybamm.Discretisation().process_model(model)
        with pytest.raises(pybamm.SolverError, match=match):
            pybamm.IDAKLUSolver().solve(model, [0, 5])

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_state_derivative_event_at_t0_precedes_root_in_first_step(
        self, convert_to_format
    ):
        # z' = -2 at t0 violates z' > -1 there, ahead of y's root at 1e-10
        model = self._state_derivative_event_model(
            {
                "in step": lambda y, z: y - (1 - 1e-10),
                "derivative event": lambda y, z: z.diff(pybamm.t) + 1,
            },
            convert_to_format=convert_to_format,
        )
        with pytest.raises(
            pybamm.SolverError, match=r"\['derivative event'\] are non-positive"
        ):
            pybamm.IDAKLUSolver().solve(model, [0, 5])

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_state_derivative_event_after_step_change(self, convert_to_format):
        # q' = -I jumps when the algebraic current I steps from 0 to I_app at t0
        model = pybamm.BaseModel()
        q = pybamm.Variable("q")
        current = pybamm.Variable("I")
        model.rhs = {q: -current}
        model.algebraic = {current: current - pybamm.InputParameter("I_app")}
        model.initial_conditions = {q: 1, current: 0}
        model.events = [pybamm.Event("dq/dt < -1", q.diff(pybamm.t) + 1)]
        model.convert_to_format = convert_to_format
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver()
        solution = solver.solve(model, [0, 1], inputs={"I_app": 0.5})
        assert solution.termination == "final time"
        with pytest.raises(pybamm.SolverError, match=r"non-positive at initial"):
            solver.solve(model, [0, 1], inputs={"I_app": 2})

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_state_derivative_event_restart_keeps_stats(self, convert_to_format):
        # y's root at 1e-10 is crossed in the first step, retaken after a restart
        model = self._state_derivative_event_model(
            {"in step": lambda y, z: y - (1 - 1e-10) + 1e-20 * z.diff(pybamm.t)},
            convert_to_format=convert_to_format,
        )
        solution = pybamm.IDAKLUSolver().solve(model, [0, 5])
        # the discarded step counts too
        assert solution.solver_statistics.number_of_steps == 2

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_state_derivative_event_not_named_before_first_step(
        self, convert_to_format
    ):
        # 'plain' stops the solve before the first step gives yp, so 'derivative',
        # which reads z' = 0 from the initial yp, is not named
        model = self._state_derivative_event_model(
            {
                "plain": lambda y, z: y - 2,
                "derivative": lambda y, z: -z.diff(pybamm.t) - 1,
            },
            convert_to_format=convert_to_format,
        )
        with pytest.raises(pybamm.SolverError, match=r"Events \['plain'\] are"):
            pybamm.IDAKLUSolver().solve(model, [0, 5])

    @staticmethod
    def _current_jump_model(events, jump=1.5, strict=False, convert_to_format="casadi"):
        # I jumps from 0.5 to 2 at the breakpoint t = 0.2, and so does -q';
        # with strict, it jumps just after 0.2
        model = pybamm.BaseModel()
        q = pybamm.Variable("q")
        current = pybamm.Variable("I")
        model.rhs = {q: -current}
        switch = (pybamm.t > 0.2) if strict else (pybamm.t >= 0.2)
        model.algebraic = {current: current - (0.5 + jump * switch)}
        model.initial_conditions = {q: 1, current: 0.5}
        model.variables = {"I": current}
        model.events = [
            pybamm.Event(name, fn(q, current)) for name, fn in events.items()
        ]
        model.convert_to_format = convert_to_format
        pybamm.Discretisation().process_model(model)
        return model

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    @pytest.mark.parametrize("with_derivative_event", [False, True])
    def test_event_violated_after_breakpoint(
        self, convert_to_format, with_derivative_event
    ):
        # IDA finds no sign change in an event already violated after a
        # breakpoint, whether or not another event reads yp
        events = {"I < 1.5": lambda q, current: 1.5 - current}
        if with_derivative_event:
            events["dq/dt > -100"] = lambda q, current: q.diff(pybamm.t) + 100
        model = self._current_jump_model(events, convert_to_format=convert_to_format)
        solution = pybamm.IDAKLUSolver().solve(model, np.array([0, 0.2, 1]))
        assert solution.termination == "final time"

    @pytest.mark.skipif(
        not (shutil.which("gcc") or shutil.which("cc")),
        reason="No C compiler available for AOT compilation",
    )
    def test_compiled_events_on_states_do_not_read_yp(self):
        # CasADi cannot see inside a compiled rootfn, so which events read yp
        # must come from the symbolic one
        model = self._current_jump_model({"I < 1.5": lambda q, current: 1.5 - current})
        solver = pybamm.IDAKLUSolver(options={"compile": True})
        solution = solver.solve(model, np.array([0, 0.2, 1]))
        assert solver._setup["events_read_yp"] == [False]
        assert solution.termination == "final time"

    @pytest.mark.skipif(
        not (shutil.which("gcc") or shutil.which("cc")),
        reason="No C compiler available for AOT compilation",
    )
    def test_compiled_state_derivative_event(self):
        model = self._current_jump_model(
            {
                "I < 3": lambda q, current: 3 - current,
                "dq/dt > -1": lambda q, current: q.diff(pybamm.t) + 1,
            }
        )
        solver = pybamm.IDAKLUSolver(options={"compile": True})
        solution = solver.solve(model, np.array([0, 0.2, 1]))
        assert solver._setup["events_read_yp"] == [False, True]
        assert solution.termination == "event: dq/dt > -1"
        assert solution.t[-1] == pytest.approx(0.2)

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_event_violated_after_breakpoint_is_named(self, convert_to_format):
        # q' + 1 = -1 at the restart is further from zero than the other event
        model = self._current_jump_model(
            {
                "dq/dt > -1": lambda q, current: q.diff(pybamm.t) + 1,
                "always positive": lambda q, current: 0.01 + 0 * q,
            },
            convert_to_format=convert_to_format,
        )
        solution = pybamm.IDAKLUSolver().solve(model, np.array([0, 0.2, 1]))
        assert solution.termination == "event: dq/dt > -1"

    @pytest.mark.parametrize(
        ("output_variables", "options"),
        [
            (None, None),
            (["I"], None),
            (None, {"hermite_reduction_factor": 2.0}),
            # IDA, not the Newton solver, reinitialises at the breakpoint
            (None, {"calc_ic": False}),
        ],
    )
    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_state_derivative_event_violated_after_breakpoint(
        self, convert_to_format, output_variables, options
    ):
        # q' = -2 just after the breakpoint violates q' > -1 there
        model = self._current_jump_model(
            {"dq/dt > -1": lambda q, current: q.diff(pybamm.t) + 1},
            convert_to_format=convert_to_format,
        )
        solver = pybamm.IDAKLUSolver(output_variables=output_variables, options=options)
        solution = solver.solve(model, np.array([0, 0.2, 1]))
        assert solution.termination == "event: dq/dt > -1"
        assert solution.t[-1] == pytest.approx(0.2)
        # the event state is the one after the breakpoint's reinitialisation
        np.testing.assert_allclose(solution.y_event.ravel(), [0.9, 2], rtol=1e-6)
        # and it is the last saved point, with the state before the jump just before
        t_event = solution.t[-1]
        assert np.all(np.diff(solution.t) > 0)
        np.testing.assert_allclose(solution["I"](t_event), 2, rtol=1e-6)
        np.testing.assert_allclose(solution["I"](np.nextafter(t_event, 0)), 0.5)
        np.testing.assert_allclose(solution.last_state["I"].entries, [2], rtol=1e-6)
        if output_variables is None:
            np.testing.assert_array_equal(
                solution.all_ys[-1][:, -1], solution.y_event.ravel()
            )
            np.testing.assert_allclose(
                solution.all_yps[-1][:, -1], [-2, 0], rtol=1e-6, atol=1e-8
            )

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    @pytest.mark.parametrize("output_variables", [None, ["I"]])
    def test_state_derivative_event_violated_after_breakpoint_sensitivities(
        self, convert_to_format, output_variables
    ):
        # dI/djump is 1 once the breakpoint's reinitialisation has applied the jump
        model = self._current_jump_model(
            {"dq/dt > -1": lambda q, current: q.diff(pybamm.t) + 1},
            jump=pybamm.InputParameter("jump"),
            convert_to_format=convert_to_format,
        )
        solver = pybamm.IDAKLUSolver(output_variables=output_variables)
        solution = solver.solve(
            model,
            np.array([0, 0.2, 1]),
            inputs={"jump": 1.5},
            calculate_sensitivities=True,
        )
        assert solution.termination == "event: dq/dt > -1"
        for final in (solution, solution.last_state):
            np.testing.assert_allclose(
                np.ravel(final["I"].sensitivities["jump"])[-1], 1, rtol=1e-6
            )

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_state_derivative_event_violated_when_starting_at_a_discontinuity(
        self, convert_to_format
    ):
        # t > 0.2 adds a t_eval point a float after t0 = 0.2, where IDA restarts
        # after its first step, and q' = -2 there violates q' > -1
        model = self._current_jump_model(
            {"dq/dt > -1": lambda q, current: q.diff(pybamm.t) + 1},
            jump=pybamm.InputParameter("jump"),
            strict=True,
            convert_to_format=convert_to_format,
        )
        solution = pybamm.IDAKLUSolver().solve(
            model, [0.2, 1], inputs={"jump": 1.5}, calculate_sensitivities=True
        )
        assert solution.termination == "event: dq/dt > -1"
        # The event point follows t0, which keeps the state before the jump
        np.testing.assert_array_equal(solution.t, [0.2, np.nextafter(0.2, 1)])
        np.testing.assert_allclose(solution["I"](solution.t), [0.5, 2], rtol=1e-6)
        np.testing.assert_allclose(solution.y_event.ravel(), [1, 2], rtol=1e-6)
        np.testing.assert_allclose(
            np.ravel(solution["I"].sensitivities["jump"]), [0, 1], atol=1e-6
        )

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_state_derivative_event_with_inputs_threads_and_sensitivities(
        self, convert_to_format
    ):
        # y' = -k y < -0.5 until y = 0.5 / k, at t = ln(2 k) / k
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        k = pybamm.InputParameter("k")
        model.rhs = {y: -k * y}
        model.initial_conditions = {y: 1}
        model.variables = {"y": y}
        model.events = [pybamm.Event("dy/dt > -0.5", -0.5 - y.diff(pybamm.t))]
        model.convert_to_format = convert_to_format
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver(
            rtol=1e-8, atol=1e-8, options={"num_threads": 2, "num_solvers": 2}
        )
        rates = [1.0, 1.5, 2.0]
        solutions = solver.solve(
            model,
            [0, 5],
            inputs=[{"k": rate} for rate in rates],
            calculate_sensitivities=True,
        )
        for solution, rate in zip(solutions, rates, strict=True):
            assert solution.termination == "event: dy/dt > -0.5"
            np.testing.assert_allclose(
                solution.t[-1], np.log(2 * rate) / rate, rtol=1e-6
            )
            np.testing.assert_allclose(
                solution.t_event_sensitivities["k"],
                (1 - np.log(2 * rate)) / rate**2,
                rtol=1e-5,
            )
            # dy/dk = -t exp(-k t)
            t = solution.t
            np.testing.assert_allclose(
                solution["y"].sensitivities["k"].ravel(),
                -t * np.exp(-rate * t),
                rtol=1e-5,
                atol=1e-8,
            )

    @pytest.mark.parametrize(
        "model_class",
        [pybamm.lithium_ion.SPM, pybamm.lithium_ion.SPMe, pybamm.lithium_ion.DFN],
    )
    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_voltage_derivative_event(self, convert_to_format, model_class):
        # dV/dt by the chain rule through the observable's states, at 1C discharge
        model = model_class()
        model.convert_to_format = convert_to_format
        voltage = model.variables["Voltage [V]"]
        model.events.append(
            pybamm.Event("dV/dt > -1e-4 V/s", -voltage.diff(pybamm.t) - 1e-4)
        )
        solution = pybamm.Simulation(model).solve([0, 3600])
        assert solution.termination == "event: dV/dt > -1e-4 V/s"

        t = solution.t[-1]
        half_window = 0.05
        assert half_window < t < 3600 - half_window
        # tight tolerances decouple the reference from the event solve's errors;
        # stopping either side of t avoids interpolating between solver steps
        reference = pybamm.Simulation(
            model_class(), solver=pybamm.IDAKLUSolver(rtol=1e-9, atol=1e-11)
        ).solve(np.array([0, t - half_window, t + half_window, 3600]))["Voltage [V]"]
        slope = (reference(t + half_window) - reference(t - half_window)) / (
            2 * half_window
        )
        np.testing.assert_allclose(slope, -1e-4, rtol=1e-2)

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_state_derivative_termination_in_experiment(self, convert_to_format):
        def current_settled(threshold):
            return pybamm.step.CustomTermination(
                f"|dI/dt| < {threshold} A/s",
                lambda variables: (
                    abs(variables["Current [A]"].diff(pybamm.t)) - threshold
                ),
            )

        experiment = pybamm.Experiment(
            [
                "Charge at 1C until 4.1 V",
                # already settled when the hold starts, so it is skipped
                pybamm.step.voltage(4.1, termination=current_settled(1)),
                pybamm.step.voltage(4.1, termination=current_settled(1e-5)),
            ]
        )
        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = convert_to_format
        sim = pybamm.Simulation(model, experiment=experiment)
        solution = sim.solve()

        assert len(solution.cycles) == 2
        hold = solution.cycles[-1]
        assert hold.termination == "event: |dI/dt| < 1e-05 A/s [experiment]"
        t = hold.t
        current = hold["Current [A]"](t)
        # second order at the end point, where the last solver step can be long
        slope = np.gradient(current, t, edge_order=2)[-1]
        np.testing.assert_allclose(np.abs(slope), 1e-5, rtol=0.05)

    @pytest.mark.parametrize(
        ("output_variables", "options"),
        [(["dy/dt"], None), (None, {"upsampling_tolerance": 1e-3})],
    )
    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_a_time_derivative_output_needs_y_dot(
        self, convert_to_format, output_variables, options
    ):
        # Unlike an event, an output or the upsampling variable is given no y_dot
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        model.rhs = {y: -y}
        model.initial_conditions = {y: 1}
        model.variables = {"y": y, "dy/dt": y.diff(pybamm.t)}
        model.upsampling_variable = "dy/dt"
        model.convert_to_format = convert_to_format
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver(output_variables=output_variables, options=options)
        with pytest.raises(pybamm.ModelError, match=r"Must provide a 'y_dot'"):
            solver.solve(model, [0, 1])

    def test_pickle_roundtrip_preserves_closest_event_idx(self):
        # The pickle drops _setup; the next solve rebuilds it from the model.
        import pickle

        solver = pybamm.IDAKLUSolver(output_variables=["Voltage [V]"])
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=pybamm.Experiment(
                [("Discharge at 1C until 3.0 V", "Charge at 1C until 4.2 V")]
            ),
            solver=solver,
        )
        sim.solve()

        roundtripped = pickle.loads(pickle.dumps(solver))
        sim2 = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=pybamm.Experiment(
                [("Discharge at 1C until 3.0 V", "Charge at 1C until 4.2 V")]
            ),
            solver=roundtripped,
        )
        sim2.solve()

        for step in sim2.solution.cycles[0].steps:
            if step.termination.startswith("event:"):
                assert step.closest_event_idx is not None, (
                    "round-tripped IDAKLUSolver must still set "
                    "closest_event_idx after a root return"
                )

    def test_closest_event_idx_set_after_root_return_rust(self):
        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = "rust"
        cycle = (
            "Discharge at 1C until 3.0 V",
            "Charge at 1C until 4.2 V",
            "Hold at 4.2 V until C/50",
        )
        sim = pybamm.Simulation(
            model,
            experiment=pybamm.Experiment([cycle] * 2, period=300),
            solver=pybamm.IDAKLUSolver(output_variables=["Voltage [V]"]),
        )
        sim.solve()

        event_steps = [
            step
            for cycle_sol in sim.solution.cycles
            for step in cycle_sol.steps
            if step.termination.startswith("event:")
        ]
        assert event_steps, "expected at least one event-terminated step"
        for step in event_steps:
            assert step.all_models[-1].convert_to_format == "rust"
            assert step.closest_event_idx is not None, (
                f"event-terminated step {step.termination!r} has "
                f"closest_event_idx=None — BaseSolver will fall back to "
                f"per-step Python event re-evaluation"
            )
            terminate_events = [
                e
                for e in step.all_models[-1].events
                if e.event_type == pybamm.EventType.TERMINATION
            ]
            picked = terminate_events[step.closest_event_idx].name
            assert step.termination == f"event: {picked}", (
                f"closest_event_idx={step.closest_event_idx} resolves to "
                f"{picked!r}, but step.termination is {step.termination!r}"
            )

    @staticmethod
    def _rust_model_with_a_vector_event():
        model = pybamm.BaseModel()
        v = pybamm.Variable("v", domain="negative electrode")
        model.rhs = {v: -v}
        model.initial_conditions = {v: pybamm.Scalar(1.0)}
        model.variables = {"v": v}
        model.events = [pybamm.Event("Vector event", v - 0.5)]
        geometry = {"negative electrode": {"x_n": {"min": 0.0, "max": 1.0}}}
        submesh_types = {"negative electrode": pybamm.Uniform1DSubMesh}
        mesh = pybamm.Mesh(geometry, submesh_types, {"x_n": 4})
        spatial_methods = {"negative electrode": pybamm.FiniteVolume()}
        pybamm.Discretisation(mesh, spatial_methods).process_model(model)
        model.convert_to_format = "rust"
        return model

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_a_model_without_states_is_refused(self, convert_to_format):
        model = pybamm.BaseModel()
        model.variables = {"x": 2 * pybamm.t}
        model.convert_to_format = convert_to_format
        pybamm.Discretisation().process_model(model)

        with pytest.raises(pybamm.SolverError, match=r"no states"):
            pybamm.IDAKLUSolver().solve(model, [0, 1])

    def test_vector_event_is_rejected_rust(self):
        model = self._rust_model_with_a_vector_event()
        with pytest.raises(pybamm.SolverError, match=r"'Vector event' has shape"):
            pybamm.IDAKLUSolver().solve(model, [0, 1])

    def test_rust_backend_rejects_a_vector_upsampling_output_past_the_lowering(
        self, monkeypatch
    ):
        # IDAKLU evaluates the upsampling output into one scalar, so a vector would overrun it
        def lower_without_the_scalar_check(lowering, name, symbol):
            return lowering.lower(symbol)

        monkeypatch.setattr(
            RustModelLowering, "_lower_upsampling", lower_without_the_scalar_check
        )
        model = self._rust_model_with_a_vector_event()
        model.events = []
        model.upsampling_variable = "v"
        solver = pybamm.IDAKLUSolver(options={"upsampling_tolerance": 1e-3})
        with pytest.raises(ValueError, match=r"upsampling output has 4 components"):
            solver.solve(model, [0, 1])

    @staticmethod
    def _rust_dae_model():
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -v}
        model.algebraic = {v: v - 2 * u}
        model.initial_conditions = {u: 1, v: 2}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        return model

    def test_rust_solver_group_refuses_an_atol_of_another_length(self, monkeypatch):
        # IDA reads one tolerance per state, at the count the evaluator gives
        idaklu = pybamm.solvers.idaklu_solver.idaklu

        class ShortAtolIdaklu:
            def __getattr__(self, name):
                return getattr(idaklu, name)

            def create_rust_solver_group(self, **kwargs):
                return idaklu.create_rust_solver_group(
                    **{**kwargs, "atol": kwargs["atol"][:-1]}
                )

        monkeypatch.setattr(pybamm.solvers.idaklu_solver, "idaklu", ShortAtolIdaklu())
        with pytest.raises(
            ValueError, match=r"atol has length 1 but the Rust model has 2 states\."
        ):
            pybamm.IDAKLUSolver().solve(self._rust_dae_model(), [0, 1])

    def test_rust_solver_group_refuses_evaluators_of_different_models(
        self, monkeypatch
    ):
        # The group sizes every solver's results from its first evaluator
        idaklu = pybamm.solvers.idaklu_solver.idaklu
        other = RustModelLowering.of(_rust_decay_model(with_input=False), [])
        other_evaluator = other.compile_model().evaluator()

        class MixedIdaklu:
            def __getattr__(self, name):
                return getattr(idaklu, name)

            def create_rust_solver_group(self, **kwargs):
                first, *_ = kwargs["rust_evaluators"]
                return idaklu.create_rust_solver_group(
                    **{**kwargs, "rust_evaluators": [first, other_evaluator]}
                )

        monkeypatch.setattr(pybamm.solvers.idaklu_solver, "idaklu", MixedIdaklu())
        solver = pybamm.IDAKLUSolver(options={"num_threads": 2})
        with pytest.raises(ValueError, match=r"evaluator 1 differs from evaluator 0\."):
            solver.solve(self._rust_dae_model(), [0, 1])

    def test_rust_backend_refuses_a_sub_block_over_only_some_algebraic_states(
        self, monkeypatch
    ):
        # IDAKLU sizes the IC sub-block from the mass matrix, and Rust writes the
        # block's residual into it
        def lower_only_the_last_state(lowering):
            model = lowering.model
            last = list(model.algebraic.values())[-1]
            return lowering.lower(last), [model.len_rhs_and_alg - 1]

        monkeypatch.setattr(
            RustModelLowering, "_lower_algebraic_block", lower_only_the_last_state
        )
        model = pybamm.BaseModel()
        u, v, w = (pybamm.Variable(name) for name in "uvw")
        model.rhs = {u: -v}
        model.algebraic = {v: v - 2 * u, w: w - u}
        model.initial_conditions = {u: 1, v: 2, w: 1}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        with pytest.raises(
            ValueError, match=r"block covers 1 of the 2 states its mass matrix marks"
        ):
            pybamm.IDAKLUSolver().solve(model, [0, 1])

    def test_rust_jacobian_sparsity_is_the_compiled_pattern(self):
        solver = pybamm.IDAKLUSolver()
        solver.set_up(self._rust_dae_model())
        compiled = solver._setup["rust_model"]
        colptrs, rowvals = compiled.csc_sparsity_pattern()

        sparsity = solver.get_jacobian_sparsity()

        assert sparsity.shape == (compiled.n_states, compiled.n_states)
        np.testing.assert_array_equal(sparsity.indptr, colptrs)
        np.testing.assert_array_equal(sparsity.indices, rowvals)

    def test_rust_fused_events_parity_with_casadi(self):
        # SPMe has >= 2 termination events, so Rust evaluates them via the fused tape.
        def _solve(fmt):
            params = pybamm.ParameterValues("Chen2020")
            params["Lower voltage cut-off [V]"] = 3.5
            model = pybamm.lithium_ion.SPMe()
            model.convert_to_format = fmt
            sim = pybamm.Simulation(
                model, parameter_values=params, solver=pybamm.IDAKLUSolver()
            )
            return sim.solve(np.linspace(0, 3600, 100))

        sol_rust = _solve("rust")
        sol_casadi = _solve("casadi")

        assert sol_rust.termination.startswith("event:"), (
            f"expected an event to fire, got {sol_rust.termination!r}"
        )
        assert sol_rust.termination == sol_casadi.termination
        assert sol_rust.closest_event_idx == sol_casadi.closest_event_idx
        np.testing.assert_allclose(
            float(sol_rust.t_event[0]), float(sol_casadi.t_event[0]), rtol=1e-4
        )

    def test_rust_events_survive_compiled_model_pickle(self):
        import pickle

        model = pybamm.lithium_ion.SPMe()
        model.convert_to_format = "rust"
        sim = pybamm.Simulation(model, solver=pybamm.IDAKLUSolver())
        sol = sim.solve(np.linspace(0, 3600, 10))

        rust_model = sim._solver._setup["rust_model"]
        assert rust_model.n_events >= 2  # fusion is active

        y = np.ascontiguousarray(sol.all_ys[0][:, 0], dtype=np.float64)
        p = np.zeros(rust_model.n_inputs, dtype=np.float64)
        t = float(sol.all_ts[0][0])
        before = [np.asarray(fn(t, y, p)).ravel() for fn in rust_model.events]

        restored = pickle.loads(pickle.dumps(rust_model))
        assert restored.n_events == rust_model.n_events
        after = [np.asarray(fn(t, y, p)).ravel() for fn in restored.events]
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_rust_upsamples_at_the_times_casadi_does(self):
        # Through the C ABI and IDAKLU, against the CasADi path
        t_additive = {}
        for convert_to_format in ["casadi", "rust"]:
            model = pybamm.BaseModel()
            x = pybamm.Variable("x")
            model.rhs = {x: -x}
            model.initial_conditions = {x: 20}
            # The input reaches only the upsampling variable
            model.variables = {"x": x, "kx": pybamm.InputParameter("k") * x}
            model.upsampling_variable = "kx"
            model.convert_to_format = convert_to_format
            solver = pybamm.IDAKLUSolver(options={"upsampling_tolerance": 1e-4})
            solution = solver.solve(model, [0, 3], inputs={"k": 0.3})
            t_additive[convert_to_format] = solution.t_additive
        assert t_additive["rust"].size > 0
        np.testing.assert_allclose(t_additive["rust"], t_additive["casadi"], rtol=1e-12)

    def test_rust_upsampling_survives_compiled_model_pickle(self):
        import pickle

        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = "rust"
        solver = pybamm.IDAKLUSolver(options={"upsampling_tolerance": 1e-3})
        sim = pybamm.Simulation(model, solver=solver)
        sim.solve([0, 600])

        rust_model = sim._solver._setup["rust_model"]
        assert rust_model.upsampling_len == 1
        restored = pickle.loads(pickle.dumps(rust_model))
        assert restored.upsampling_len == 1
        # Past the graph, the rebuild arguments name the same roots, upsampling's included
        np.testing.assert_equal(
            restored.__reduce__()[1][1:], rust_model.__reduce__()[1][1:]
        )

    def test_simulation_period(self):
        model = pybamm.lithium_ion.DFN()
        parameter_values = pybamm.ParameterValues("Chen2020")
        solver = pybamm.IDAKLUSolver()

        experiment = pybamm.Experiment(
            ["Charge at C/10 for 10 seconds"], period="0.1 seconds"
        )

        sim = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            experiment=experiment,
            solver=solver,
        )
        sol = sim.solve()

        np.testing.assert_allclose(sol.t, np.arange(0, 10.1, 0.1), rtol=1e-5, atol=1e-5)

    def test_interpolate_time_step_start_offset(self):
        model = pybamm.lithium_ion.SPM()

        def experiment_setup(period=None):
            return pybamm.Experiment(
                [
                    "Discharge at C/10 for 10 seconds",
                    "Charge at C/10 for 10 seconds",
                ],
                period=period,
            )

        experiment_1s = experiment_setup(period="1 seconds")
        solver = pybamm.IDAKLUSolver()
        sim_1s = pybamm.Simulation(model, experiment=experiment_1s, solver=solver)
        sol_1s = sim_1s.solve()
        np.testing.assert_equal(
            np.nextafter(sol_1s.sub_solutions[0].t[-1], np.inf),
            sol_1s.sub_solutions[1].t[0],
        )

        assert not sol_1s.hermite_interpolation

        experiment = experiment_setup(period=None)
        sim = pybamm.Simulation(model, experiment=experiment, solver=solver)
        sol = sim.solve(model)

        assert sol.hermite_interpolation

        rtol = solver.rtol
        atol = solver.atol
        np.testing.assert_allclose(
            sol_1s["Voltage [V]"].data,
            sol["Voltage [V]"](sol_1s.t),
            rtol=rtol,
            atol=atol,
        )

    def test_idaklu_forces_casadi_format(self):
        model = pybamm.BaseModel()
        model.convert_to_format = "python"
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: 0.1 * v}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 1}
        model.events = [pybamm.Event("1", 0.2 - u), pybamm.Event("2", v)]

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()
        assert model.convert_to_format == "python"
        solver.set_up(model)
        assert model.convert_to_format == "casadi"

    def test_extrapolation_events_with_output_variables(self):
        # Make sure the extrapolation checks work with output variables
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        c = pybamm.Variable("c")
        model.variables = {"v": v, "c": c}
        model.rhs = {v: -1, c: 0}
        model.initial_conditions = {v: 1, c: 2}
        model.events.append(
            pybamm.Event(
                "Triggered event",
                v - 0.5,
                pybamm.EventType.INTERPOLANT_EXTRAPOLATION,
            )
        )
        solver = pybamm.IDAKLUSolver(output_variables=["c"])
        solver.set_up(model)

        with pytest.warns(pybamm.SolverWarning, match=r"extrapolation occurred for"):
            solver.solve(model, t_eval=[0, 1])

    def test_model_solver_with_non_identity_mass(self):
        model = pybamm.BaseModel()
        var1 = pybamm.Variable("var1", domain="negative electrode")
        var2 = pybamm.Variable("var2", domain="negative electrode")
        model.rhs = {var1: var1}
        model.algebraic = {var2: 2 * var1 - var2}
        model.initial_conditions = {var1: 1, var2: 2}
        disc = get_discretisation_for_testing()
        disc.process_model(model)

        # FV discretisation has identity mass. Manually set the mass matrix to
        # be a diag of 10s here for testing. Note that the algebraic part is all
        # zeros
        mass_matrix = 10 * model.mass_matrix.entries
        model.mass_matrix = pybamm.Matrix(mass_matrix)

        assert not model.is_standard_form_dae

        # Solve
        solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-8)
        t_eval = [0, 1]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 100)
        solution = solver.solve(model, t_eval, t_interp=t_interp)
        np.testing.assert_array_equal(solution.t, t_interp)
        np.testing.assert_allclose(solution.all_ys[0][0], np.exp(0.1 * solution.t))
        np.testing.assert_allclose(solution.all_ys[0][-1], 2 * np.exp(0.1 * solution.t))

    def test_multiple_initial_conditions_single_variable(self):
        model = pybamm.BaseModel()
        model.convert_to_format = "casadi"
        u = pybamm.Variable("u")
        u0 = pybamm.InputParameter("u0")
        model.rhs = {u: -u}
        model.initial_conditions = {u: u0}
        model.variables = {"u": u}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver(options={"num_threads": 1})

        n_sims = 3
        initial_condition_inputs = [{"u0": i + 1} for i in range(n_sims)]
        t_eval = np.array([0, 1])
        t_interp = np.linspace(0, 1, 10)

        solutions = solver.solve(
            model,
            t_eval,
            inputs=initial_condition_inputs,
            t_interp=t_interp,
        )

        assert len(solutions) == n_sims
        for i, solution in enumerate(solutions):
            expected_initial_value = i + 1
            np.testing.assert_allclose(solution["u"](0), expected_initial_value)
            np.testing.assert_allclose(
                solution["u"](t_eval),
                expected_initial_value * np.exp(-t_eval),
                rtol=1e-3,
                atol=1e-5,
            )

    def test_single_initial_condition_single_variable(self):
        model = pybamm.BaseModel()
        model.convert_to_format = "casadi"
        u = pybamm.Variable("u")
        u0 = pybamm.InputParameter("u0")
        model.rhs = {u: -u}
        model.initial_conditions = {u: u0}
        model.variables = {"u": u}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()

        initial_condition_input = {"u0": 5}
        t_eval = np.array([0, 1])
        t_interp = np.linspace(0, 1, 10)

        solution = solver.solve(
            model, t_eval, inputs=initial_condition_input, t_interp=t_interp
        )

        np.testing.assert_allclose(solution["u"](0), 5)
        np.testing.assert_allclose(
            solution["u"](t_eval), 5 * np.exp(-t_eval), rtol=1e-3, atol=1e-5
        )

    def test_multiple_initial_conditions_multiple_variables(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        u0 = pybamm.InputParameter("u0")
        v0 = pybamm.InputParameter("v0")
        model.rhs = {u: -u, v: -2 * v}
        model.initial_conditions = {u: u0, v: v0}
        model.variables = {"u": u, "v": v}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        # Use default solver tolerances
        solver = pybamm.IDAKLUSolver()

        initial_conditions = [{"u0": 3, "v0": 4}, {"u0": 5, "v0": 6}]

        t_eval = np.array([0, 1])
        t_interp = np.linspace(0, 1, 10)

        solutions = solver.solve(
            model,
            t_eval,
            inputs=initial_conditions,
            t_interp=t_interp,
        )

        assert len(solutions) == 2

        np.testing.assert_allclose(solutions[0]["u"](0), 3)
        np.testing.assert_allclose(solutions[0]["v"](0), 4)
        np.testing.assert_allclose(
            solutions[0]["u"](t_eval), 3 * np.exp(-t_eval), rtol=1e-3, atol=1e-5
        )
        np.testing.assert_allclose(
            solutions[0]["v"](t_eval), 4 * np.exp(-2 * t_eval), rtol=1e-3, atol=1e-5
        )

        np.testing.assert_allclose(solutions[1]["u"](0), 5)
        np.testing.assert_allclose(solutions[1]["v"](0), 6)
        np.testing.assert_allclose(
            solutions[1]["u"](t_eval), 5 * np.exp(-t_eval), rtol=1e-3, atol=1e-5
        )
        np.testing.assert_allclose(
            solutions[1]["v"](t_eval), 6 * np.exp(-2 * t_eval), rtol=1e-3, atol=1e-5
        )

    def test_interpolant_extrapolate(self):
        x = np.linspace(0, 2)
        var = pybamm.Variable("var")
        rhs = pybamm.FunctionParameter("func", {"var": var})

        model = pybamm.BaseModel()
        model.rhs[var] = rhs
        model.initial_conditions[var] = pybamm.Scalar(1)

        # Bug: we need to set the interpolant via parameter values for the extrapolation
        # to be detected
        def func(var):
            return pybamm.Interpolant(x, x, var, interpolator="linear")

        parameter_values = pybamm.ParameterValues({"func": func})
        parameter_values.process_model(model)

        # Test with on_extrapolation="error"
        solver = pybamm.IDAKLUSolver(on_extrapolation="error")
        t_eval = [0, 5]

        with pytest.raises(pybamm.SolverError, match=r"interpolation bounds"):
            solver.solve(model, t_eval)

        # Test with on_extrapolation="warn"
        solver = pybamm.IDAKLUSolver(on_extrapolation="warn")
        t_eval = [0, 5]

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            solver.solve(model, t_eval)
            assert len(w) > 0
            assert "extrapolation occurred" in str(w[0].message)

        # Test with on_extrapolation="ignore"
        solver = pybamm.IDAKLUSolver(on_extrapolation="ignore")
        t_eval = [0, 5]

        # Should not raise an error or warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            solver.solve(model, t_eval)
            assert len(w) == 0

    def test_on_failure_option(self):
        input_parameters = {"Positive electrode active material volume fraction": 0.01}
        t_eval = [0, 100]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 10)

        model = pybamm.lithium_ion.DFN()
        model.events = []  # Requires events to be off
        geometry = model.default_geometry
        param = model.default_parameter_values
        param.update({key: "[input]" for key in input_parameters})
        param.process_model(model)
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(
            mesh,
            model.default_spatial_methods,
            remove_independent_variables_from_rhs=True,
        )
        disc.process_model(model)

        # Test default "raise"
        solver = pybamm.IDAKLUSolver()
        with pytest.raises(pybamm.SolverError):
            solver.solve(
                model, t_eval=t_eval, t_interp=t_interp, inputs=input_parameters
            )

        # Test "ignore"
        solver = pybamm.IDAKLUSolver(on_failure="ignore")
        sol = solver.solve(
            model, t_eval=t_eval, t_interp=t_interp, inputs=input_parameters
        )
        assert sol.termination == "failure"

        # Test "warn"
        solver = pybamm.IDAKLUSolver(on_failure="warn")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            solver.solve(
                model, t_eval=t_eval, t_interp=t_interp, inputs=input_parameters
            )
            assert len(w) > 0
            assert "_FAIL" in str(w[0].message)

    def test_no_progress_early_termination(self):
        # SPM at rest
        model = pybamm.lithium_ion.SPM()
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.update({"Current function [A]": 0})

        t_eval = [0, 10000]

        options_successes = [
            # Case 1: feature disabled because num_steps_no_progress is default (0)
            # even if t_no_progress is huge
            {
                "t_no_progress": 1e10,
                "num_steps_no_progress": 0,
            },
            # Case 2: feature disabled because t_no_progress is default (0.0)
            # even if num_steps_no_progress is positive
            {
                "num_steps_no_progress": 5,
                "t_no_progress": 0.0,
            },
        ]

        for options in options_successes:
            solver = pybamm.IDAKLUSolver(on_failure="ignore", options=options)
            sim = pybamm.Simulation(
                model, parameter_values=parameter_values, solver=solver
            )
            sol = sim.solve(t_eval)
            assert sol.termination == "final time"

        ## Check failure
        options_failures = {
            "num_steps_no_progress": 5,
            "t_no_progress": 1e10,
        }
        solver = pybamm.IDAKLUSolver(on_failure="ignore", options=options_failures)
        sim = pybamm.Simulation(model, parameter_values=parameter_values, solver=solver)
        sol = sim.solve(t_eval)
        assert sol.termination == "failure"

        assert len(sol.t) == options_failures["num_steps_no_progress"]
        assert sol.t[-1] < options_failures["t_no_progress"]

    @pytest.mark.skipif(
        no_internet_connection(),
        reason="Network not available to download files from registry",
    )
    def test_drive_cycle_knot_reduction(self):
        """Test knot reduction with a drive cycle (many t_eval breakpoints).

        Verifies that:
          1. The reduced solution has fewer points than the baseline.
          2. All derivatives are finite (no NaN from LS solve).
          3. The Hermite spline error (integral L2 WRMS) stays below 1.0.
        """
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        data_loader = pybamm.DataLoader()
        drive_cycle = np.loadtxt(
            pybamm.get_parameters_filepath(data_loader.get_data("US06.csv")),
            delimiter=",",
        )
        current_interpolant = pybamm.Interpolant(
            drive_cycle[:, 0], drive_cycle[:, 1], pybamm.t
        )
        param["Current function [A]"] = current_interpolant

        rtol = 1e-4
        atol = 1e-6
        hermite_reduction_factor = 2.0

        # Baseline: no knot reduction
        solver_base = pybamm.IDAKLUSolver(rtol=rtol, atol=atol)
        sim_base = pybamm.Simulation(model, parameter_values=param, solver=solver_base)
        sol_base = sim_base.solve()

        # Reduced: with knot reduction (and optionally LS refinement)
        solver_red = pybamm.IDAKLUSolver(
            rtol=rtol,
            atol=atol,
            options={"hermite_reduction_factor": hermite_reduction_factor},
        )
        sim_red = pybamm.Simulation(model, parameter_values=param, solver=solver_red)
        sol_red = sim_red.solve()

        # 1. Fewer points
        n_base = sum(len(s) for s in sol_base.all_ts)
        n_red = sum(len(s) for s in sol_red.all_ts)
        assert n_red < n_base, (
            f"Knot reduction should reduce points: {n_red} >= {n_base}"
        )

        # 2. All derivatives must be finite (no NaN from LS)
        for seg in range(len(sol_red.all_ts)):
            yp = np.asarray(sol_red.all_yps[seg])
            assert np.all(np.isfinite(yp)), f"Non-finite derivatives in segment {seg}"

        # 3. Integral L2 WRMS error must be bounded
        for seg, wrms in _hermite_wrms(sol_base, sol_red, atol, rtol):
            assert wrms < 1.0, f"Segment {seg} integral L2 WRMS too large: {wrms:.4e}"

    def test_reduce_solution_errors(self):
        """Test that reduce_solution raises on invalid inputs."""
        model = pybamm.lithium_ion.SPM()
        solver_base = pybamm.IDAKLUSolver(rtol=1e-4, atol=1e-6)
        sim = pybamm.Simulation(model, solver=solver_base)
        sol = sim.solve([0, 3600])

        # No Hermite data: disable all_yps
        sol_no_hermite = sol.copy()
        sol_no_hermite._all_yps = None
        with pytest.raises(pybamm.SolverError, match="Hermite interpolation data"):
            solver_base.reduce_solution(sol_no_hermite)

        # Solver had reduction active
        solver_active = pybamm.IDAKLUSolver(
            rtol=1e-4,
            atol=1e-6,
            options={"hermite_reduction_factor": 2.0},
        )
        with pytest.raises(pybamm.SolverError, match=r"hermite_reduction_factor = 1.0"):
            solver_active.reduce_solution(sol)

    def test_hermite_reduction_factor_incompatible(self):
        """Test errors/warnings when hermite_reduction_factor conflicts with other options."""
        # Error at construction: hermite_reduction_factor + output_variables
        with pytest.raises(pybamm.SolverError, match="output_variables"):
            pybamm.IDAKLUSolver(
                options={"hermite_reduction_factor": 2.0},
                output_variables=["Voltage [V]"],
            )

        # Error at construction: hermite_reduction_factor + hermite_interpolation disabled
        with pytest.raises(pybamm.SolverError, match="hermite_interpolation"):
            pybamm.IDAKLUSolver(
                options={
                    "hermite_reduction_factor": 2.0,
                    "hermite_interpolation": False,
                },
            )

        # Warning at solve: hermite_reduction_factor + sensitivities
        model_sens = pybamm.lithium_ion.SPM()
        param = model_sens.default_parameter_values
        param["Current function [A]"] = pybamm.InputParameter("I")
        solver = pybamm.IDAKLUSolver(options={"hermite_reduction_factor": 2.0})
        sim = pybamm.Simulation(model_sens, parameter_values=param, solver=solver)
        with pytest.warns(pybamm.SolverWarning, match="not currently supported"):
            sim.solve([0, 1], inputs={"I": 1.0}, calculate_sensitivities=True)

    def test_hermite_reduction_factor_sensitivities_warning_rust(self):
        # Regression: _set_up_rust skipped the hermite_reduction_factor warning.
        model_sens = pybamm.lithium_ion.SPM()
        model_sens.convert_to_format = "rust"
        param = model_sens.default_parameter_values
        param["Current function [A]"] = pybamm.InputParameter("I")
        solver = pybamm.IDAKLUSolver(options={"hermite_reduction_factor": 2.0})
        sim = pybamm.Simulation(model_sens, parameter_values=param, solver=solver)
        with pytest.warns(pybamm.SolverWarning, match="not currently supported"):
            sim.solve([0, 1], inputs={"I": 1.0}, calculate_sensitivities=True)

    def test_reduce_solution_basic(self):
        """Test basic post-hoc reduce_solution: fewer points, finite yps, bounded error."""
        model = pybamm.lithium_ion.SPM()
        rtol = 1e-4
        atol = 1e-6
        solver = pybamm.IDAKLUSolver(rtol=rtol, atol=atol)
        sim = pybamm.Simulation(model, solver=solver)
        sol = sim.solve([0, 3600])

        reduced = solver.reduce_solution(sol, hermite_reduction_factor=2.0)

        # 1. Fewer points
        n_orig = sum(len(s) for s in sol.all_ts)
        n_red = sum(len(s) for s in reduced.all_ts)
        assert n_red < n_orig, (
            f"reduce_solution should reduce points: {n_red} >= {n_orig}"
        )

        # 2. All derivatives finite
        for seg in range(len(reduced.all_ts)):
            yp = np.asarray(reduced.all_yps[seg])
            assert np.all(np.isfinite(yp)), f"Non-finite derivatives in segment {seg}"

        # 3. Bounded WRMS error
        for seg, wrms in _hermite_wrms(sol, reduced, atol, rtol):
            assert wrms < 1.0, f"Segment {seg} integral L2 WRMS too large: {wrms:.4e}"

    def test_reduce_solution_metadata(self):
        """Test that reduce_solution preserves metadata from the original solution."""
        model = pybamm.lithium_ion.SPM()
        solver = pybamm.IDAKLUSolver(rtol=1e-4, atol=1e-6)
        sim = pybamm.Simulation(model, solver=solver)
        sol = sim.solve([0, 3600])

        reduced = solver.reduce_solution(sol, hermite_reduction_factor=2.0)

        assert reduced.termination == sol.termination
        assert reduced.all_inputs == sol.all_inputs
        assert len(reduced.all_models) == len(sol.all_models)
        for rm, sm in zip(reduced.all_models, sol.all_models, strict=True):
            assert rm is sm
        if sol.t_event is not None:
            np.testing.assert_array_equal(reduced.t_event, sol.t_event)
        if sol.y_event is not None:
            np.testing.assert_array_equal(reduced.y_event, sol.y_event)
        # all_t_evals preserved
        assert len(reduced.all_t_evals) == len(sol.all_t_evals)
        for rte, ste in zip(reduced.all_t_evals, sol.all_t_evals, strict=True):
            np.testing.assert_array_equal(rte, ste)

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_get_jacobian_sparsity(self, convert_to_format):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: 0.1 * v}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 1}
        model.convert_to_format = convert_to_format

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()
        solver.set_up(model)
        J = solver.get_jacobian_sparsity()

        assert J.shape == (2, 2)
        assert J.nnz > 0
        assert isinstance(J, csc_matrix)

    def test_get_jacobian_sparsity_not_set_up(self):
        solver = pybamm.IDAKLUSolver()
        with pytest.raises(pybamm.SolverError, match="Solver not set up"):
            solver.get_jacobian_sparsity()

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_spy(self, convert_to_format):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: 0.1 * v}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 1}
        model.convert_to_format = convert_to_format

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.IDAKLUSolver()
        solver.set_up(model)

        import matplotlib

        matplotlib.use("Agg")
        ax = solver.spy(show_plot=False)
        assert ax is not None
        assert "nnz" in ax.get_title()

        import matplotlib.pyplot as plt

        _, existing_axes = plt.subplots(1, 2)
        ax = solver.spy(ax=existing_axes[1], show_plot=False)
        assert ax is existing_axes[1]
        assert "nnz" in ax.get_title()
        plt.close("all")

    def test_reduce_solution_keeps_native_observation(self):
        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = "rust"
        solver = pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8)
        sol = pybamm.Simulation(model, solver=solver).solve([0, 3600])
        leaf = sol["Terminal voltage [V]"]._observer.leaves[0]

        reduced = solver.reduce_solution(sol, hermite_reduction_factor=2.0)

        assert reduced.all_models == sol.all_models
        assert isinstance(reduced["Terminal voltage [V]"]._observer, NativeObserver)
        assert reduced["Terminal voltage [V]"]._observer.leaves[0] is leaf
        t = np.linspace(0, 3600, 51)
        np.testing.assert_allclose(
            reduced["Terminal voltage [V]"](t),
            sol["Terminal voltage [V]"](t),
            rtol=0,
            atol=1e-4,
        )

    def test_reduce_solution_keeps_sensitivities_at_the_kept_knots(self, decay_model):
        solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10)
        sol = solver.solve(
            decay_model, [0, 5], inputs={"a": 0.3}, calculate_sensitivities=True
        )

        reduced = solver.reduce_solution(sol, hermite_reduction_factor=4.0)

        assert len(reduced.t) < len(sol.t)
        # The kept knots are original time points, so their sensitivities are too
        rows = np.searchsorted(sol.t, reduced.t)
        np.testing.assert_array_equal(sol.t[rows], reduced.t)
        for key in ["a", "all"]:
            np.testing.assert_array_equal(
                reduced.sensitivities[key], sol.sensitivities[key][rows]
            )
        assert np.shares_memory(
            reduced._all_sensitivities["a"][0], reduced._all_sensitivities["all"][0]
        )
        # u = exp(-a t), so du/da = -t u
        np.testing.assert_allclose(
            reduced["u"].sensitivities["a"],
            -reduced.t * np.exp(-0.3 * reduced.t),
            rtol=1e-5,
            atol=1e-10,
        )

    @pytest.mark.parametrize("first_has_sensitivities", [True, False])
    def test_reduce_solution_preserves_mismatch_and_endpoints(
        self, decay_model, first_has_sensitivities
    ):
        solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10)
        inputs = {"a": 0.3}
        first, later = (
            solver.solve(
                decay_model, times, inputs=inputs, calculate_sensitivities=enabled
            )
            for times, enabled in [
                ([0, 5], first_has_sensitivities),
                ([5, 10], not first_has_sensitivities),
            ]
        )
        joined = first + later

        reduced = solver.reduce_solution(joined, hermite_reduction_factor=4.0)

        for sol in (
            reduced,
            reduced.copy(),
            reduced + solver.solve(decay_model, [10, 11], inputs=inputs),
        ):
            with pytest.raises(pybamm.SolverError, match=r"different parameters"):
                _ = sol.sensitivities
            with pytest.raises(pybamm.SolverError, match=r"different parameters"):
                _ = sol["u"].sensitivities
        assert reduced.first_state.sensitivity_names == first.sensitivity_names
        assert reduced.last_state.sensitivity_names == later.sensitivity_names
        np.testing.assert_allclose(reduced["u"](7.5), joined["u"](7.5), rtol=1e-4)
        if not first_has_sensitivities:
            restarted = solver.step(
                reduced,
                decay_model,
                1.0,
                inputs=inputs,
                calculate_sensitivities=True,
                save=False,
            )
            np.testing.assert_allclose(
                restarted.last_state.sensitivities["a"],
                -6 * np.exp(-0.3 * 6),
                rtol=1e-5,
            )

    def test_reduce_solution_keeps_an_empty_segment(self, decay_model):
        solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10)
        first, second = (
            solver.solve(
                decay_model,
                [t0, t0 + 5],
                inputs={"a": 0.3},
                calculate_sensitivities=True,
            )
            for t0 in (0, 5)
        )
        # The last state repeats the end of the join, so its segment is emptied
        joined = first + (first.last_state + second)
        assert len(joined.all_ts[1]) == 0

        reduced = solver.reduce_solution(joined, hermite_reduction_factor=4.0)

        assert len(reduced.all_ts[1]) == 0
        rows = np.searchsorted(joined.t, reduced.t)
        np.testing.assert_array_equal(joined.t[rows], reduced.t)
        np.testing.assert_array_equal(
            reduced.sensitivities["all"], joined.sensitivities["all"][rows]
        )

    def test_sensitivities_share_one_buffer(self, decay_model):
        sol = pybamm.IDAKLUSolver().solve(
            decay_model, [0, 1], inputs={"a": 0.3}, calculate_sensitivities=True
        )

        all_sensitivities = sol._all_sensitivities["all"][0]
        assert all_sensitivities.shape == (len(sol.t), 1)
        assert np.shares_memory(sol._all_sensitivities["a"][0], all_sensitivities)

    def test_reduce_solution_vs_online(self):
        """Compare post-hoc reduce_solution with online knot reduction on a drive cycle.

        Verifies that:
          1. Post-hoc reduction produces similar point counts to online reduction.
          2. Both have finite derivatives.
          3. Both have bounded WRMS error vs the uncompressed baseline.
        """
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values

        time = np.arange(100)
        np.random.seed(0)
        current = 1 + 0.1 * np.random.rand(time.size)
        current_interpolant = pybamm.Interpolant(time, current, pybamm.t)
        param["Current function [A]"] = current_interpolant

        rtol = 1e-4
        atol = 1e-6
        hermite_reduction_factor = 2.0

        # Baseline: no reduction
        solver_base = pybamm.IDAKLUSolver(rtol=rtol, atol=atol)
        sim_base = pybamm.Simulation(model, parameter_values=param, solver=solver_base)
        sol_base = sim_base.solve()

        # Online reduction
        solver_online = pybamm.IDAKLUSolver(
            rtol=rtol,
            atol=atol,
            options={"hermite_reduction_factor": hermite_reduction_factor},
        )
        sim_online = pybamm.Simulation(
            model, parameter_values=param, solver=solver_online
        )
        sol_online = sim_online.solve()

        # Post-hoc reduction
        sol_posthoc = solver_base.reduce_solution(
            sol_base, hermite_reduction_factor=hermite_reduction_factor
        )

        n_base = sum(len(s) for s in sol_base.all_ts)
        n_online = sum(len(s) for s in sol_online.all_ts)
        n_posthoc = sum(len(s) for s in sol_posthoc.all_ts)

        # Point counts should be equal
        assert n_posthoc == n_online

        # Time arrays should be equal
        np.testing.assert_array_equal(sol_posthoc.t, sol_online.t)

        # Both should reduce points
        assert n_online < n_base

        sols = {
            "online": sol_online,
            "posthoc": sol_posthoc,
        }

        for label, sol_r in sols.items():
            # Both must have finite derivatives
            for seg in range(len(sol_r.all_ts)):
                yp = np.asarray(sol_r.all_yps[seg])
                assert np.all(np.isfinite(yp)), (
                    f"{label}: non-finite derivatives in segment {seg}"
                )

            # WRMS error bounded for both
            for seg, wrms in _hermite_wrms(sol_base, sol_r, atol, rtol):
                assert wrms < 1.0, (
                    f"{label} segment {seg} integral L2 WRMS too large: {wrms:.4e}"
                )

    def test_solution_user_options_forwarded(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: 0.1 * v}
        model.algebraic = {v: 1 - v}
        model.initial_conditions = {u: 0, v: 1}
        disc = pybamm.Discretisation()
        disc.process_model(model)
        t_eval = [0, 1]

        sol_default = pybamm.IDAKLUSolver().solve(model, t_eval)
        assert sol_default.user_options == {"compile": False}
        assert sol_default.options["compile"] is False

        sol_vm = pybamm.IDAKLUSolver(
            options={"compile": False, "num_threads": 2}
        ).solve(model, t_eval)
        assert sol_vm.user_options == {"compile": False}
        assert "num_threads" not in sol_vm.user_options

    def test_solution_user_options_survive_pickle(self, tmp_path):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -u}
        model.initial_conditions = {u: 1}
        model.variables = {"u": u, "2u": 2 * u}
        disc = pybamm.Discretisation()
        disc.process_model(model)

        sol = pybamm.IDAKLUSolver().solve(model, [0, 1])
        path = tmp_path / "idaklu_sol.pickle"
        sol.save(path)
        loaded = pybamm.load(path)

        assert loaded.user_options == sol.user_options
        assert loaded.options == sol.options
        np.testing.assert_allclose(
            loaded["2u"].entries, sol["2u"].entries, rtol=1e-12, atol=1e-12
        )

    def test_idaklu_dispatch_is_flag_driven(self):
        with pytest.raises(TypeError):
            pybamm.IDAKLUSolver(evaluator="rust")
        from tests.unit.test_solvers.test_process_rust import _toy_dae

        model = _toy_dae("rust")
        solver = pybamm.IDAKLUSolver()
        solver.set_up(model, inputs=[{"a": 0.5}])
        assert "rust_model" in solver._setup
        assert model.convert_to_format == "rust"

    def test_idaklu_rust_output_sensitivities_set_up_ok(self):
        from tests.unit.test_solvers.test_process_rust import _toy_dae

        model = _toy_dae("rust")
        model.calculate_sensitivities = ["a"]
        solver = pybamm.IDAKLUSolver(output_variables=["u"])
        solver.set_up(model, inputs=[{"a": 0.5}])
        assert model.convert_to_format == "rust"

    def test_idaklu_rust_output_values_ok_without_sens(self):
        from tests.unit.test_solvers.test_process_rust import _toy_dae

        model = _toy_dae("rust")
        solver = pybamm.IDAKLUSolver(output_variables=["u"])
        solver.set_up(model, inputs=[{"a": 0.5}])
        assert model.convert_to_format == "rust"

    def test_rhs_dot_consistent_init_rust_inputs(self):
        # Regression: inputs must be stacked, not handed to the RustEvaluator as a dict.
        from tests.unit.test_solvers.test_process_rust import _toy_dae

        model = _toy_dae("rust")
        solver = pybamm.IDAKLUSolver()
        solver.set_up(model, inputs=[{"a": 0.5}])
        y0 = np.asarray(model.y0_list[0]).ravel()
        ydot0 = solver._rhs_dot_consistent_initialization(y0, model, 0.0, {"a": 0.5})
        assert ydot0.shape == y0.shape

    def test_sensitivity_consistent_init_gate_fires_for_rust(self):
        from tests.unit.test_solvers.test_process_rust import _toy_dae

        model = _toy_dae("rust")
        model.calculate_sensitivities = ["a"]
        solver = pybamm.IDAKLUSolver()
        solver.set_up(model, inputs=[{"a": 0.5}])
        solver._set_consistent_initialization(model, 0.0, [{"a": 0.5}])
        # 1 sens param: y0full should be len_rhs_and_alg * 2
        assert model.y0full[0].shape[0] == model.len_rhs_and_alg * 2


class TestIDAKLUNativeObservation:
    def _solve(self, convert_to_format, calculate_sensitivities=False, t_interp=None):
        model = pybamm.lithium_ion.SPM()
        geometry = model.default_geometry
        param = model.default_parameter_values
        if calculate_sensitivities:
            param.update({"Current function [A]": "[input]"})
        param.process_model(model)
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)
        model.convert_to_format = convert_to_format
        solver = pybamm.IDAKLUSolver()
        t_eval = [0, 3600]
        sol = solver.solve(
            model,
            t_eval,
            t_interp=t_interp,
            inputs={"Current function [A]": 0.68} if calculate_sensitivities else None,
            calculate_sensitivities=calculate_sensitivities,
        )
        return sol, solver

    def test_offgrid_values_match_casadi(self):
        t_interp = np.linspace(0, 3600, 97)
        cas, _ = self._solve("casadi", t_interp=t_interp)
        rust, _ = self._solve("rust", t_interp=t_interp)
        for name in [
            "Terminal voltage [V]",
            "X-averaged negative particle concentration [mol.m-3]",
        ]:
            np.testing.assert_allclose(
                rust[name](t_interp), cas[name](t_interp), rtol=1e-6, atol=1e-6
            )

    def test_native_processed_variable_matches_casadi_direct(self):
        t_interp = np.linspace(0, 3600, 41)
        cas, _ = self._solve("casadi", calculate_sensitivities=True, t_interp=t_interp)
        sol, _ = self._solve("rust", calculate_sensitivities=True, t_interp=t_interp)

        name = "Terminal voltage [V]"
        vars_pybamm = [m.get_processed_variable_or_event(name) for m in sol.all_models]
        rust_fns = [
            RustModelLowering.current(m).function(vp, name)
            for m, vp in zip(sol.all_models, vars_pybamm, strict=True)
        ]
        pv = pybamm.process_variable(
            name, vars_pybamm, NativeObserver(rust_fns), sol, time_integral=None
        )

        np.testing.assert_allclose(pv.entries, cas[name].entries, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            pv(t_interp), cas[name](t_interp), rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            pv.sensitivities["Current function [A]"],
            cas[name].sensitivities["Current function [A]"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_flip_compiles_no_casadi_observe(self):
        rust, _ = self._solve("rust")
        v = rust["Terminal voltage [V]"]
        _ = v.entries  # force observation
        assert isinstance(v._observer, NativeObserver)
        assert not any(isinstance(f, casadi.Function) for f in v._observer.leaves)

    def test_offgrid_values_native_backed(self):
        rust, _ = self._solve("rust")
        for name in [
            "Terminal voltage [V]",
            "X-averaged negative particle concentration [mol.m-3]",
        ]:
            v = rust[name]
            _ = v.entries
            assert isinstance(v._observer, NativeObserver)
            assert not any(isinstance(f, casadi.Function) for f in v._observer.leaves)

    def test_sensitivities_match_casadi(self):
        cas, _ = self._solve("casadi", calculate_sensitivities=True)
        rust, _ = self._solve("rust", calculate_sensitivities=True)
        for name in ["Terminal voltage [V]"]:
            assert isinstance(rust[name]._observer, NativeObserver)
            np.testing.assert_allclose(
                rust[name].sensitivities["Current function [A]"],
                cas[name].sensitivities["Current function [A]"],
                rtol=1e-5,
                atol=1e-6,
            )

    def _solve_output_vars(
        self, convert_to_format, output_variables, model=None, inputs=None, var_pts=None
    ):
        if model is None:
            model = pybamm.lithium_ion.SPM()
        geometry = model.default_geometry
        param = model.default_parameter_values
        if inputs is None:
            inputs = {"Current function [A]": 0.68}
        param.update({key: "[input]" for key in inputs})
        param.process_model(model)
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(
            geometry, model.default_submesh_types, var_pts or model.default_var_pts
        )
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)
        model.convert_to_format = convert_to_format
        solver = pybamm.IDAKLUSolver(output_variables=output_variables)
        # The lowerings step differently, so t_interp puts both on one grid.
        sol = solver.solve(
            model,
            [0, 3600],
            inputs=inputs,
            calculate_sensitivities=True,
            t_interp=np.linspace(0, 3600, 100),
        )
        return sol, solver

    def test_output_variables_sensitivities_match_casadi(self):
        ov = ["Terminal voltage [V]"]
        cas, _ = self._solve_output_vars("casadi", ov)
        rust, _ = self._solve_output_vars("rust", ov)
        np.testing.assert_allclose(
            rust["Terminal voltage [V]"].sensitivities["Current function [A]"],
            cas["Terminal voltage [V]"].sensitivities["Current function [A]"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_output_variables_sensitivities_match_casadi_spme(self):
        ov = ["Terminal voltage [V]"]
        cas, _ = self._solve_output_vars("casadi", ov, model=pybamm.lithium_ion.SPMe())
        rust, _ = self._solve_output_vars("rust", ov, model=pybamm.lithium_ion.SPMe())
        np.testing.assert_allclose(
            rust["Terminal voltage [V]"].sensitivities["Current function [A]"],
            cas["Terminal voltage [V]"].sensitivities["Current function [A]"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_output_variables_sensitivities_match_casadi_dfn(self):
        # A coarse mesh bounds the cost of the heavier DFN solve.
        ov = ["Terminal voltage [V]"]
        var_pts = {"x_n": 10, "x_s": 10, "x_p": 10, "r_n": 5, "r_p": 5}
        cas, _ = self._solve_output_vars(
            "casadi", ov, model=pybamm.lithium_ion.DFN(), var_pts=var_pts
        )
        rust, _ = self._solve_output_vars(
            "rust", ov, model=pybamm.lithium_ion.DFN(), var_pts=var_pts
        )
        np.testing.assert_allclose(
            rust["Terminal voltage [V]"].sensitivities["Current function [A]"],
            cas["Terminal voltage [V]"].sensitivities["Current function [A]"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_output_variables_multi_param_sensitivities_match_casadi(self):
        # Params arrive reversed from the sorted yS column order, exposing mislabelling.
        ov = ["Terminal voltage [V]"]
        inputs = {
            "Negative electrode active material volume fraction": 0.6,
            "Current function [A]": 0.68,
        }
        cas, _ = self._solve_output_vars("casadi", ov, inputs=inputs)
        rust, _ = self._solve_output_vars("rust", ov, inputs=inputs)
        for name in inputs:
            np.testing.assert_allclose(
                rust["Terminal voltage [V]"].sensitivities[name],
                cas["Terminal voltage [V]"].sensitivities[name],
                rtol=1e-5,
                atol=1e-6,
                err_msg=f"sensitivity mismatch for param '{name}'",
            )

    def test_multi_output_multi_param_sensitivities_match_casadi(self):
        # A transposed (output, param) write agrees on the diagonal; both must be > 1.
        ov = ["Terminal voltage [V]", "Discharge capacity [A.h]"]
        inputs = {
            "Negative electrode active material volume fraction": 0.6,
            "Current function [A]": 0.68,
        }
        cas, _ = self._solve_output_vars("casadi", ov, inputs=inputs)
        rust, _ = self._solve_output_vars("rust", ov, inputs=inputs)
        for var in ov:
            for name in inputs:
                np.testing.assert_allclose(
                    rust[var].sensitivities[name],
                    cas[var].sensitivities[name],
                    rtol=1e-5,
                    atol=1e-6,
                    err_msg=f"sensitivity mismatch for '{var}', parameter '{name}'",
                )

    def test_output_variables_time_integral_sensitivities_match_casadi(self):
        ov = ["Discharge capacity [A.h]"]
        cas, _ = self._solve_output_vars("casadi", ov)
        rust, _ = self._solve_output_vars("rust", ov)
        np.testing.assert_allclose(
            rust["Discharge capacity [A.h]"].sensitivities["Current function [A]"],
            cas["Discharge capacity [A.h]"].sensitivities["Current function [A]"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_output_variables_sensitivities_no_casadi_compiled(self):
        ov = ["Terminal voltage [V]"]
        rust, solver = self._solve_output_vars("rust", ov)
        assert solver.computed_var_fcns == {}
        assert solver.computed_dvar_dy_fcns == {}
        assert solver.computed_dvar_dp_fcns == {}
        assert "var_fcns" not in solver._setup
        assert "dvar_dy_idaklu_fcns" not in solver._setup
        assert "dvar_dp_idaklu_fcns" not in solver._setup
        assert rust.variables_returned is True

    @staticmethod
    def _discretise_dfn(convert_to_format):
        model = pybamm.lithium_ion.DFN()
        geometry = model.default_geometry
        param = model.default_parameter_values
        param.process_model(model)
        param.process_geometry(geometry)
        var_pts = {"x_n": 20, "x_s": 20, "x_p": 20, "r_n": 10, "r_p": 10}
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)
        model.convert_to_format = convert_to_format
        return model

    def test_spatial_1d_2d_variables_match_casadi(self):
        t_interp = np.linspace(0, 3600, 51)
        # Tight enough that the backends agree to within 0.07 of the comparison
        # tolerance however their steps diverge; at rtol 1e-4 they can differ by 1.1
        tolerances = {"rtol": 1e-9, "atol": 1e-11}
        cas = pybamm.IDAKLUSolver(**tolerances).solve(
            self._discretise_dfn("casadi"), [0, 3600], t_interp=t_interp
        )
        rust = pybamm.IDAKLUSolver(**tolerances).solve(
            self._discretise_dfn("rust"), [0, 3600], t_interp=t_interp
        )
        off = t_interp[:-1] + np.diff(t_interp) / 3
        for name in [
            "Electrolyte concentration [mol.m-3]",  # 1D in x
            "Negative particle concentration [mol.m-3]",  # 2D (r, x)
        ]:
            assert isinstance(rust[name]._observer, NativeObserver)
            np.testing.assert_allclose(
                rust[name](off), cas[name](off), rtol=1e-6, atol=1e-6
            )

    @staticmethod
    def _discretise_spm(convert_to_format, as_input=False):
        model = pybamm.lithium_ion.SPM()
        geometry = model.default_geometry
        param = model.default_parameter_values
        if as_input:
            param.update({"Current function [A]": "[input]"})
        param.process_model(model)
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)
        model.convert_to_format = convert_to_format
        return model

    def test_multi_segment_experiment_matches_casadi(self):
        def stepped(convert_to_format):
            model = self._discretise_spm(convert_to_format)
            solver = pybamm.IDAKLUSolver()
            sol = None
            for _ in range(2):
                sol = solver.step(sol, model, dt=1800)
            return sol

        cas = stepped("casadi")
        rust = stepped("rust")
        assert len(rust.all_ys) == 2
        off = np.linspace(0, rust.t[-1], 73)[1:-1] + 5.0
        off = off[off < rust.t[-1]]
        for name in ["Terminal voltage [V]"]:
            assert isinstance(rust[name]._observer, NativeObserver)
            np.testing.assert_allclose(
                rust[name](off), cas[name](off), rtol=1e-6, atol=1e-6
            )

    def test_event_termination_matches_casadi(self):
        cas = pybamm.IDAKLUSolver().solve(self._discretise_spm("casadi"), [0, 100000])
        rust = pybamm.IDAKLUSolver().solve(self._discretise_spm("rust"), [0, 100000])
        assert rust.termination.startswith("event:")
        name = "Terminal voltage [V]"
        assert isinstance(rust[name]._observer, NativeObserver)
        t_end = min(rust.t[-1], cas.t[-1])
        off = np.linspace(0, t_end, 40)[1:-1] + 1.0
        off = off[off < t_end]
        np.testing.assert_allclose(
            rust[name](off), cas[name](off), rtol=1e-6, atol=1e-6
        )

    def test_hermite_off_still_native_no_casadi(self):
        solver_kwargs = {"options": {"hermite_interpolation": False}}
        cas = pybamm.IDAKLUSolver(**solver_kwargs).solve(
            self._discretise_spm("casadi"), [0, 3600]
        )
        rust = pybamm.IDAKLUSolver(**solver_kwargs).solve(
            self._discretise_spm("rust"), [0, 3600]
        )
        assert not rust.hermite_interpolation
        v = rust["Terminal voltage [V]"]
        assert isinstance(v._observer, NativeObserver)
        assert not any(isinstance(f, casadi.Function) for f in v._observer.leaves)
        np.testing.assert_allclose(
            v.entries, cas["Terminal voltage [V]"].entries, rtol=1e-6, atol=1e-6
        )

    def test_time_integral_sensitivities_match_casadi(self):
        inputs = {"Current function [A]": 0.68}
        cas = pybamm.IDAKLUSolver().solve(
            self._discretise_spm("casadi", as_input=True),
            [0, 3600],
            inputs=inputs,
            calculate_sensitivities=True,
        )
        rust = pybamm.IDAKLUSolver().solve(
            self._discretise_spm("rust", as_input=True),
            [0, 3600],
            inputs=inputs,
            calculate_sensitivities=True,
        )
        name = "Discharge capacity [A.h]"
        assert isinstance(rust[name]._observer, NativeObserver)
        np.testing.assert_allclose(
            rust[name].sensitivities["Current function [A]"],
            cas[name].sensitivities["Current function [A]"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_output_variables_first_last_state_observe_natively(self):
        def solve(output_variables):
            model = self._discretise_spm("rust")
            solver = pybamm.IDAKLUSolver(output_variables=output_variables)
            return solver.solve(model, [0, 3600])

        full = solve(None)
        outputs_only = solve(["Voltage [V]"])
        name = "Total lithium in electrolyte [mol]"
        assert isinstance(outputs_only.last_state[name]._observer, NativeObserver)
        np.testing.assert_array_equal(
            outputs_only.last_state[name].data, full.last_state[name].data
        )

    def test_output_variables_stay_aligned_across_the_batch_window(self):
        # 200 points cross the Rust FFI's 128-point batched-evaluation window.
        t_interp = np.linspace(0, 3600, 200)
        names = [
            "Voltage [V]",
            "Negative particle surface concentration [mol.m-3]",
        ]

        def solve(output_variables):
            model = self._discretise_spm("rust")
            solver = pybamm.IDAKLUSolver(output_variables=output_variables)
            return solver.solve(model, [0, 3600], t_interp=t_interp)

        full = solve(None)
        outputs_only = solve(names)
        for name in names:
            np.testing.assert_allclose(
                np.asarray(outputs_only[name](t_interp)),
                np.asarray(full[name](t_interp)),
                rtol=1e-7,
                atol=1e-9,
                err_msg=name,
            )

    def test_output_variables_genuine_time_integral_matches_casadi(self):
        # remove_independent_variables_from_rhs makes capacity a genuine time integral.
        def solve(convert_to_format):
            model = pybamm.lithium_ion.SPM()
            geometry = model.default_geometry
            param = model.default_parameter_values
            param.update({"Current function [A]": "[input]"})
            param.process_model(model)
            param.process_geometry(geometry)
            mesh = pybamm.Mesh(
                geometry, model.default_submesh_types, model.default_var_pts
            )
            disc = pybamm.Discretisation(
                mesh,
                model.default_spatial_methods,
                remove_independent_variables_from_rhs=True,
            )
            disc.process_model(model)
            model.convert_to_format = convert_to_format
            solver = pybamm.IDAKLUSolver(output_variables=["Discharge capacity [A.h]"])
            return solver.solve(
                model,
                [0, 3600],
                inputs={"Current function [A]": 0.68},
                calculate_sensitivities=True,
            )

        cas = solve("casadi")
        rust = solve("rust")
        name = "Discharge capacity [A.h]"
        assert rust[name].data.shape == (1,)
        np.testing.assert_allclose(
            rust[name].data, cas[name].data, rtol=1e-6, atol=1e-8
        )
        np.testing.assert_allclose(
            rust[name].sensitivities["Current function [A]"],
            cas[name].sensitivities["Current function [A]"],
            rtol=1e-6,
            atol=1e-8,
        )


class TestIDAKLUSensitivityScales:
    """IDAS ``pbar``, the scale of each differentiated parameter."""

    @staticmethod
    def _rescalable_model():
        """``du/dt = -(a / s) u``: at ``a = s``, ``u = exp(-t)`` whatever the
        magnitude of ``s``, and ``a du/da = -t exp(-t)``."""
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.InputParameter("a")
        s = pybamm.InputParameter("s")
        model.rhs = {u: -(a / s) * u}
        model.initial_conditions = {u: 1}
        model.variables = {"u": u}
        pybamm.Discretisation().process_model(model)
        return model

    def test_scales_are_the_parameter_magnitudes_in_column_order(self):
        # Dict order would have the right length too, so a mix-up would
        # degrade the weighting silently instead of raising.
        scales = pybamm.solvers.idaklu_solver._sensitivity_scales(
            {"a": -3.0, "b": 4e-15, "c": 1.0}, ["b", "a"]
        )
        np.testing.assert_allclose(scales, [4e-15, 3.0])

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (np.array([-2.0]), 2.0),
            (np.array([[7.0]]), 7.0),
            # The solver owns the zero clamp, so a raw 0 reaches it.
            (0.0, 0.0),
            (np.array([]), 0.0),
        ],
    )
    def test_scale_of_each_input_form(self, value, expected):
        scales = pybamm.solvers.idaklu_solver._sensitivity_scales({"a": value}, ["a"])
        np.testing.assert_allclose(scales, [expected])

    def test_a_zero_parameter_still_solves(self):
        # IDAS rejects pbar = 0, so the solver has to clamp it to the unit scale.
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.InputParameter("a")
        model.rhs = {u: -u + a}
        model.initial_conditions = {u: 1}
        model.variables = {"u": u}
        pybamm.Discretisation().process_model(model)

        solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-8)
        sol = solver.solve(
            model,
            np.linspace(0, 1, 10),
            inputs={"a": 0.0},
            calculate_sensitivities=True,
        )
        # du/da = 1 - exp(-t) regardless of a, so the clamp must not skew it.
        np.testing.assert_allclose(
            np.asarray(sol["u"].sensitivities["a"]).ravel(),
            1.0 - np.exp(-sol.t),
            rtol=1e-5,
            atol=1e-7,
        )

    def test_each_input_set_hands_over_its_own_row(self):
        model = self._rescalable_model()
        solver = pybamm.IDAKLUSolver()
        solve_kwargs = {
            "inputs": [{"a": 1e-14, "s": 1e-14}, {"a": 1e3, "s": 1e3}],
            "calculate_sensitivities": ["a"],
        }
        # Solve once so the second solve reuses this group rather than rebuilding
        # it, which would discard the spy.
        solver.solve(model, [0, 1], **solve_kwargs)

        seen = {}
        original = solver._setup["solver"].solve

        def spy(*args, **kwargs):
            seen["pbar"] = np.asarray(kwargs["pbar"])
            return original(*args, **kwargs)

        solver._setup["solver"] = type("Spy", (), {"solve": staticmethod(spy)})()
        solver.solve(model, [0, 1], **solve_kwargs)
        np.testing.assert_allclose(seen["pbar"], [[1e-14], [1e3]])

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_each_input_set_is_solved_at_its_own_scale(self, convert_to_format):
        # a = s is one problem in different units, so pbar = |a| hands IDAS the
        # same scaled system; powers of two make that scaling exact.
        scales = [2.0**-47, 2.0**10]
        model = self._rescalable_model()
        model.convert_to_format = convert_to_format
        solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-8)
        solutions = solver.solve(
            model,
            [0, 3],
            inputs=[{"a": scale, "s": scale} for scale in scales],
            calculate_sensitivities=["a"],
        )
        tiny, large = (
            scale * np.asarray(sol["u"].sensitivities["a"]).ravel()
            for scale, sol in zip(scales, solutions, strict=True)
        )
        np.testing.assert_array_equal(solutions[0].t, solutions[1].t)
        np.testing.assert_array_equal(tiny, large)
        np.testing.assert_allclose(
            tiny, -solutions[0].t * np.exp(-solutions[0].t), rtol=1e-5, atol=1e-7
        )

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_a_tight_dfn_diffusivity_gradient_matches_finite_differences(
        self, convert_to_format
    ):
        # D_p is 4e-15, so dy/dD_p reaches ~1e14: at the unit scale no absolute
        # tolerance can hold that column and the corrector fails to converge.
        name = "Positive particle diffusivity [m2.s-1]"
        parameter_values = pybamm.ParameterValues("Chen2020")
        nominal = parameter_values[name]
        parameter_values[name] = pybamm.InputParameter("D_p")
        model = pybamm.lithium_ion.DFN()
        model.convert_to_format = convert_to_format
        simulation = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            solver=pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-10),
        )
        t_eval = [0, 3000]
        t_interp = np.linspace(0, 3000, 31)
        sol = simulation.solve(
            t_eval,
            inputs={"D_p": nominal},
            calculate_sensitivities=["D_p"],
            t_interp=t_interp,
        )
        gradient = np.asarray(sol["Voltage [V]"].sensitivities["D_p"]).ravel()

        step = 1e-3 * nominal
        plus, minus = (
            simulation.solve(t_eval, inputs={"D_p": value}, t_interp=t_interp)[
                "Voltage [V]"
            ](sol.t)
            for value in (nominal + step, nominal - step)
        )
        finite_difference = (plus - minus) / (2 * step)
        np.testing.assert_allclose(
            gradient,
            finite_difference,
            rtol=1e-4,
            atol=1e-5 * np.abs(finite_difference).max(),
        )


class TestIDAKLUClosedFormSensitivities:
    """Sensitivities of ``du/dt = -a u``, ``u(0) = b``, ``v = k u`` and ``w = d v``.

    ``v`` is either an algebraic state or an output of the ODE, so ``b`` enters only
    an initial condition, ``k`` only the algebraic equation or an output, and ``d``
    only an output.
    """

    inputs = {"a": 0.7, "b": 2.0, "k": 1.5, "d": 3.0}

    @staticmethod
    def _model(algebraic):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a, b, k, d = (pybamm.InputParameter(name) for name in "abkd")
        model.rhs = {u: -a * u}
        if algebraic:
            v = pybamm.Variable("v")
            model.algebraic = {v: v - k * u}
            # An inconsistent guess, so the solver finds v(0) and its gradient
            model.initial_conditions = {u: b, v: 0}
        else:
            v = k * u
            model.initial_conditions = {u: b}
        model.variables = {"u": u, "v": v, "w": d * v}
        pybamm.Discretisation().process_model(model)
        return model

    def _closed_form(self, t):
        a, b, k, d = (self.inputs[name] for name in "abkd")
        u = b * np.exp(-a * t)
        zero = np.zeros_like(t)
        du = {"a": -t * u, "b": u / b, "k": zero, "d": zero}
        dv = {name: k * gradient for name, gradient in du.items()} | {"k": u}
        dw = {name: d * gradient for name, gradient in dv.items()} | {"d": k * u}
        return {"u": du, "v": dv, "w": dw}

    @pytest.mark.parametrize("algebraic", [False, True], ids=["ODE", "DAE"])
    @pytest.mark.parametrize(
        "output_variables", [None, ["u", "v", "w"]], ids=["full state", "outputs"]
    )
    @pytest.mark.parametrize(
        "t_interp", [None, np.linspace(0, 2, 9)], ids=["adaptive", "t_interp"]
    )
    @pytest.mark.parametrize("hermite", [True, False], ids=["hermite", "no hermite"])
    def test_sensitivities_match_closed_form(
        self, algebraic, output_variables, t_interp, hermite
    ):
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10,
            atol=1e-12,
            output_variables=output_variables,
            options={"hermite_interpolation": hermite},
        )
        solution = solver.solve(
            self._model(algebraic),
            [0, 2],
            inputs=self.inputs,
            calculate_sensitivities=True,
            t_interp=t_interp,
        )
        if t_interp is not None:
            np.testing.assert_array_equal(solution.t, t_interp)
        # The gradients are of order one and the global error about 20 * rtol
        for output, gradients in self._closed_form(solution.t).items():
            for name, gradient in gradients.items():
                np.testing.assert_allclose(
                    np.ravel(solution[output].sensitivities[name]),
                    gradient,
                    rtol=1e-7,
                    atol=1e-7,
                    err_msg=f"d{output}/d{name}",
                )


def _threshold_model(
    *,
    algebraic=False,
    events=True,
    reads_start_time=False,
    absolute_rate=0,
    elapsed_output=False,
    flat_start=False,
    switch=False,
    rate_event=False,
):
    """Discretised ``dy/dt = -a c y``, ``y(0) = 2``, that stops when the watched
    variable, ``y`` or the algebraic ``z = b y``, falls to ``thr``.

    With ``reads_start_time`` the rate is ``a (1 + t - s)`` instead, where ``s``
    is the experiment's "start time" input, or ``a (1 + max(t - s - 1/2, 0)^2)``,
    flat at first, with ``flat_start``. With ``switch`` the rate gains ``a``
    after the "t_switch" input, where IDAKLU restarts because the time depends
    on an input. With ``rate_event`` the model also stops when the rate reaches
    "rate_thr".
    """
    model = pybamm.BaseModel()
    y = pybamm.Variable("y")
    a = pybamm.InputParameter("a")
    thr = pybamm.InputParameter("thr")
    rate = a * pybamm.InputParameter("c")
    if reads_start_time:
        time_since_start = pybamm.t - pybamm.InputParameter("start time")
        if flat_start:
            time_since_start = pybamm.maximum(time_since_start - 0.5, 0) ** 2
        rate = a * (1 + time_since_start)
    if absolute_rate:
        rate = rate + absolute_rate * pybamm.t
    if switch:
        rate = rate + a * (pybamm.t > pybamm.InputParameter("t_switch"))
    model.rhs = {y: -rate * y}
    model.initial_conditions = {y: 2.0}
    model.variables = {
        "y": y,
        "int y": pybamm.ExplicitTimeIntegral(y, pybamm.Scalar(0.0)),
        "Time [s]": pybamm.t,
        "rate": rate,
        "thr": thr,
    }
    if elapsed_output:
        model.variables["elapsed"] = pybamm.t - pybamm.InputParameter("start time")
    watched = y
    if algebraic:
        z = pybamm.Variable("z")
        model.algebraic = {z: z - pybamm.InputParameter("b") * y}
        model.initial_conditions[z] = 1.0
        model.variables["z"] = z
        watched = z
    if events:
        model.events = [pybamm.Event("threshold [experiment]", watched - thr)]
    if rate_event:
        model.events.append(
            pybamm.Event(
                "rate threshold [experiment]",
                pybamm.InputParameter("rate_thr") - rate,
            )
        )
    pybamm.Discretisation().process_model(model)
    return model


def _sensitivity(solution, variable, name):
    return np.asarray(solution[variable].sensitivities[name]).ravel()


class TestIDAKLUEventTimeSensitivities:
    """``dt_event/dp`` and fixed-time sensitivities across moving step starts."""

    a, thr, b, duration = 0.3, 0.5, 1.5, 2.0

    def _solve(self, *, algebraic=False, output_variables=None, backend="casadi"):
        model = _threshold_model(algebraic=algebraic)
        model.convert_to_format = backend
        inputs = {"a": self.a, "thr": self.thr, "c": 1.0}
        if algebraic:
            inputs["b"] = self.b
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10, atol=1e-12, output_variables=output_variables or []
        )
        names = sorted(set(inputs) - {"c"})
        solution = solver.solve(
            model, [0, 20], inputs=inputs, calculate_sensitivities=names
        )
        return solution, inputs, names

    def _exact_event(self, algebraic):
        b = self.b if algebraic else 1.0
        t_event = np.log(2 * b / self.thr) / self.a
        dt_event = {
            "a": -t_event / self.a,
            "thr": -1 / (self.a * self.thr),
            "b": 1 / (self.a * b),
        }
        return b, t_event, dt_event

    @pytest.mark.parametrize("algebraic", [False, True])
    @pytest.mark.parametrize("output_variables", [None, ["y", "int y"]])
    @pytest.mark.parametrize("backend", ["casadi", "rust"])
    def test_event_time_and_last_state_are_total_derivatives(
        self, algebraic, output_variables, backend
    ):
        solution, _, names = self._solve(
            algebraic=algebraic, output_variables=output_variables, backend=backend
        )
        b, t_event, dt_event = self._exact_event(algebraic)
        np.testing.assert_allclose(solution.t[-1], t_event, rtol=1e-8)

        t_event_sensitivities = solution.t_event_sensitivities
        for name in names:
            np.testing.assert_allclose(
                t_event_sensitivities[name], [dt_event[name]], rtol=1e-6
            )
        np.testing.assert_allclose(
            t_event_sensitivities["all"],
            [[dt_event[name] for name in names]],
            rtol=1e-6,
        )

        # The final y is thr / b whatever a, so its total derivative ignores a
        last_y = solution.last_state["y"].sensitivities
        exact_y = {"a": 0.0, "thr": 1 / b, "b": -self.thr / b**2}
        for name in names:
            np.testing.assert_allclose(
                last_y[name], [exact_y[name]], rtol=1e-6, atol=1e-8
            )

        # Rows stay partial derivatives at fixed time
        t = solution.t
        np.testing.assert_allclose(
            _sensitivity(solution, "y", "a"),
            -2 * t * np.exp(-self.a * t),
            rtol=1e-5,
            atol=1e-8,
        )
        np.testing.assert_allclose(_sensitivity(solution, "y", "thr"), 0.0, atol=1e-8)

        # The integral up to the event gains f(t_e) dt_e/dp
        integral = solution["int y"].sensitivities
        exact_integral = {
            "a": -(2 - self.thr / b) / self.a**2,
            "thr": -1 / (self.a * b),
            "b": self.thr / (self.a * b**2),
        }
        for name in names:
            np.testing.assert_allclose(
                integral[name], [exact_integral[name]], rtol=1e-4
            )

    @pytest.mark.parametrize("backend", ["casadi", "rust"])
    def test_last_state_includes_explicit_time_dependence(self, backend):
        solution, _, names = self._solve(backend=backend)
        time = solution.last_state["Time [s]"].sensitivities
        for name in names:
            np.testing.assert_allclose(
                time[name], solution.t_event_sensitivities[name], rtol=1e-12
            )

    def test_a_moving_time_reuses_its_chain_rule(self, monkeypatch):
        last_state = self._solve()[0].last_state
        expected = last_state["Time [s]"].sensitivities["all"].copy()
        last_state._variables.clear()
        chain_rule = pybamm.solvers.variable_observer._ChainRule
        build = chain_rule._function
        built = []

        def counted_build(self, moving):
            if moving not in self._functions:
                built.append(moving)
            return build(self, moving)

        monkeypatch.setattr(chain_rule, "_function", counted_build)
        sensitivities = last_state["Time [s]"].sensitivities["all"]

        # The moving-time function and its map are kept from the first read
        assert built == []
        np.testing.assert_array_equal(sensitivities, expected)

    def test_a_join_takes_its_last_segments_event_time_sensitivities(self):
        later, inputs, _ = self._solve()
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
        earlier = solver.solve(
            _threshold_model(), [-1, 0], inputs=inputs, calculate_sensitivities=["a"]
        )

        joined = earlier + later

        with pytest.raises(pybamm.SolverError, match=r"different parameters"):
            _ = joined.sensitivities
        np.testing.assert_array_equal(
            joined.t_event_sensitivities["all"], later.t_event_sensitivities["all"]
        )
        assert later.first_state.t_event_sensitivities is None
        assert later.first_state.copy().t_event_sensitivities is None

    @pytest.mark.parametrize("algebraic", [False, True])
    @pytest.mark.parametrize("output_variables", [None, ["y", "int y"]])
    def test_step_after_event_has_fixed_time_sensitivities(
        self, algebraic, output_variables
    ):
        solution, inputs, names = self._solve(
            algebraic=algebraic, output_variables=output_variables
        )
        b, _, dt_event = self._exact_event(algebraic)
        t_event = solution.t[-1]
        # The next step decays twice as fast, so y' jumps at the moving t_e
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10, atol=1e-12, output_variables=output_variables or []
        )
        stepped = solver.step(
            solution,
            _threshold_model(algebraic=algebraic, events=False),
            self.duration,
            t_eval=np.linspace(0, self.duration, 11),
            inputs=dict(inputs, c=2.0),
            calculate_sensitivities=names,
        )
        after = stepped.t > solution.t[-1]
        t = stepped.t[after]
        y = self.thr / b * np.exp(-2 * self.a * (t - t_event))
        exact = {"a": -2 * t * y, "thr": -y / self.thr, "b": y / b}
        for name in names:
            np.testing.assert_allclose(
                _sensitivity(stepped, "y", name)[after],
                exact[name],
                rtol=1e-6,
                atol=1e-9,
            )

        # The end moves with the start, and the integral spans both moving ends
        for name in names:
            np.testing.assert_allclose(
                stepped.last_state["Time [s]"].sensitivities[name],
                dt_event[name],
                rtol=1e-6,
            )
        decay = (1 - np.exp(-2 * self.a * self.duration)) / (2 * self.a)
        np.testing.assert_allclose(
            stepped["int y"].sensitivities["thr"],
            [(decay - 1 / self.a) / b],
            rtol=1e-4,
        )

    def test_step_split_at_discontinuity_after_event(self):
        solution, inputs, names = self._solve()
        t_event = solution.t[-1]
        _, _, dt_event = self._exact_event(algebraic=False)
        # The rate steps from 2a to 3a at a fixed time inside the next step
        t_switch = t_event + self.duration / 2
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
        stepped = solver.step(
            solution,
            _threshold_model(events=False, switch=True),
            self.duration,
            t_eval=np.linspace(0, self.duration, 11),
            inputs=dict(inputs, c=2.0, t_switch=t_switch),
            calculate_sensitivities=names,
        )
        assert len(stepped.sub_solutions) == 3
        after = stepped.t > t_event
        t = stepped.t[after]
        decay_before = np.exp(-2 * self.a * (np.minimum(t, t_switch) - t_event))
        decay_after = np.exp(-3 * self.a * np.maximum(t - t_switch, 0))
        y = self.thr * decay_before * decay_after
        exact = {
            "a": np.where(t > t_switch, t_switch - 3 * t, -2 * t) * y,
            "thr": -y / self.thr,
        }
        for name in names:
            np.testing.assert_allclose(
                _sensitivity(stepped, "y", name)[after],
                exact[name],
                rtol=1e-6,
                atol=1e-9,
            )

        # Only the step's end moves with its start, not the switch inside it
        t_end = stepped.t[-1]
        y_end = y[-1]
        for name in names:
            np.testing.assert_allclose(
                stepped.last_state["Time [s]"].sensitivities[name],
                dt_event[name],
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                stepped.last_state["y"].sensitivities[name],
                [exact[name][-1] - 3 * self.a * y_end * dt_event[name]],
                rtol=1e-6,
            )
        E1 = np.exp(-2 * self.a * (t_switch - t_event))
        E2 = np.exp(-3 * self.a * (t_end - t_switch))
        step_integral = self.thr * (
            (1 - E1) / (2 * self.a) + E1 * (1 - E2) / (3 * self.a)
        )
        np.testing.assert_allclose(
            stepped["int y"].sensitivities["thr"],
            [-step_integral / self.thr - y_end / (self.a * self.thr)],
            rtol=1e-4,
        )

    @pytest.mark.parametrize("backend", ["casadi", "rust"])
    @pytest.mark.parametrize("outputs", [None, ["y", "elapsed"]])
    @pytest.mark.parametrize("relative", [True, False])
    def test_absolute_time_with_a_moving_start(self, backend, outputs, relative):
        solution, inputs, names = self._solve(backend=backend)
        start = solution.t[-1]
        model = _threshold_model(
            events=False,
            reads_start_time=relative,
            absolute_rate=0.2,
            elapsed_output=True,
        )
        model.convert_to_format = backend
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12, output_variables=outputs)
        step = solver.step(
            solution,
            model,
            self.duration,
            inputs={**inputs, "start time": start},
            calculate_sensitivities=names,
            save=False,
        )
        tau = step.t - start
        # Integral of a*(1 + relative*(t-start)) + 0.2*t over the second step.
        exponent = tau + relative * tau**2 / 2
        y = self.thr * np.exp(-self.a * exponent - 0.1 * (step.t**2 - start**2))
        start_rate = self.a * (1 + relative * tau) + 0.2 * start
        assert step.sensitivity_names == names
        for name in names:
            dt = solution.t_event_sensitivities[name].item()
            direct = -exponent if name == "a" else 1 / self.thr
            np.testing.assert_allclose(
                _sensitivity(step, "y", name),
                y * (direct + start_rate * dt),
                rtol=1e-6,
                atol=1e-8,
            )
            np.testing.assert_allclose(
                _sensitivity(step, "elapsed", name), -dt, rtol=1e-8
            )

    @pytest.mark.parametrize("outputs", [None, ["y"]])
    def test_split_step_keeps_the_start_derivative(self, outputs):
        solution, inputs, names = self._solve(output_variables=outputs)
        start = solution.t[-1]
        switch = start + self.duration / 2
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12, output_variables=outputs)
        step = solver.step(
            solution,
            _threshold_model(events=False, reads_start_time=True, switch=True),
            self.duration,
            inputs={**inputs, "start time": start, "t_switch": switch},
            calculate_sensitivities=names,
            save=False,
        )
        tau = step.t - start
        exponent = tau + tau**2 / 2 + np.maximum(step.t - switch, 0)
        y = self.thr * np.exp(-self.a * exponent)
        np.testing.assert_allclose(
            _sensitivity(step, "y", "a"), -y * (exponent + (1 + tau) * start), rtol=1e-6
        )
        np.testing.assert_allclose(
            _sensitivity(step, "y", "thr"), -tau * y / self.thr, rtol=1e-6, atol=1e-8
        )

    def test_step_with_fixed_end_time(self):
        solution, inputs, names = self._solve()
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
        stepped = solver.step(
            solution,
            _threshold_model(events=False),
            self.duration,
            inputs=dict(inputs, c=2.0),
            calculate_sensitivities=names,
            end_time_fixed=True,
        )
        last = stepped.last_state
        for name in names:
            np.testing.assert_allclose(
                last["y"].sensitivities[name],
                _sensitivity(stepped, "y", name)[-1:],
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                last["Time [s]"].sensitivities[name], 0.0, atol=1e-12
            )

    # A flat start has no start-time dependence near the step's first time
    @pytest.mark.parametrize("flat_start", [False, True])
    @pytest.mark.parametrize("backend", ["casadi", "rust"])
    def test_step_that_reads_its_start_time(self, flat_start, backend):
        solution, inputs, names = self._solve(backend=backend)
        # The solver's event time, which the closed forms below are relative to
        t_event = solution.t[-1]
        # The sensitivity has a kink even when the trajectory is smooth.
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10, atol=1e-12, options={"sensitivity_error_control": True}
        )
        model = _threshold_model(
            events=False, reads_start_time=True, flat_start=flat_start
        )
        model.convert_to_format = backend
        stepped = solver.step(
            solution,
            model,
            self.duration,
            t_eval=np.linspace(0, self.duration, 11),
            inputs={**inputs, "start time": solution.t[-1]},
            calculate_sensitivities=names,
        )
        after = stepped.t > solution.t[-1]
        tau = stepped.t[after] - t_event
        # rate = a R(tau), with tau = t - s and y = thr exp(-a E(tau)), E' = R
        if flat_start:
            flat = np.maximum(tau - 0.5, 0)
            exponent, rate, rate_slope = tau + flat**3 / 3, 1 + flat**2, 2 * flat
        else:
            exponent, rate, rate_slope = tau + tau**2 / 2, 1 + tau, 1.0
        y = self.thr * np.exp(-self.a * exponent)
        exact_y = {
            "a": y * (-exponent - rate * t_event),
            "thr": -(rate - 1) * y / self.thr,
        }
        # The rate reads t - s, and s moves with t_e
        exact_rate = {"a": rate + rate_slope * t_event, "thr": rate_slope / self.thr}
        for name in names:
            np.testing.assert_allclose(
                _sensitivity(stepped, "y", name)[after],
                exact_y[name],
                rtol=1e-6,
                atol=1e-9,
            )
            np.testing.assert_allclose(
                _sensitivity(stepped, "rate", name)[after],
                exact_rate[name],
                rtol=1e-6,
                atol=1e-9,
            )

    def test_event_that_reads_the_moving_start_time(self):
        solution, inputs, names = self._solve()
        _, _, dt_start = self._exact_event(algebraic=False)
        rate_thr = 2 * self.a
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
        stepped = solver.step(
            solution,
            _threshold_model(events=False, reads_start_time=True, rate_event=True),
            self.duration,
            inputs={**inputs, "start time": solution.t[-1], "rate_thr": rate_thr},
            calculate_sensitivities=names,
        )
        assert stepped.termination == "event: rate threshold [experiment]"
        # a (1 + t - s) reaches rate_thr at t_e = s + rate_thr / a - 1
        exact = {"a": dt_start["a"] - rate_thr / self.a**2, "thr": dt_start["thr"]}
        for name in names:
            np.testing.assert_allclose(
                stepped.t_event_sensitivities[name], [exact[name]], rtol=1e-6
            )

    def test_time_sensitivities_survive_copy_join_and_pickle(self):
        solution, inputs, names = self._solve()
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
        step = solver.step(
            solution,
            _threshold_model(events=False),
            self.duration,
            inputs=dict(inputs, c=2.0),
            calculate_sensitivities=names,
            save=False,
        )
        joined = solution + step
        assert joined.t_event_sensitivities is None
        np.testing.assert_array_equal(
            joined.last_state["Time [s]"].sensitivities["all"],
            step.last_state["Time [s]"].sensitivities["all"],
        )

        folded = pybamm.Solution.from_sub_solutions([solution, step])
        np.testing.assert_allclose(
            folded["int y"].sensitivities["all"],
            joined["int y"].sensitivities["all"],
            rtol=1e-12,
        )

        for copied in (
            solution.copy(),
            pickle.loads(pickle.dumps(solution)),
            solution.last_state,
            solution.last_state.last_state,
        ):
            np.testing.assert_array_equal(
                copied.t_event_sensitivities["all"],
                solution.t_event_sensitivities["all"],
            )
            np.testing.assert_allclose(
                copied.last_state["y"].sensitivities["thr"], [1.0], rtol=1e-8
            )

        # The first state of a step is a total derivative along its moving start
        first = step.first_state
        np.testing.assert_allclose(first["y"].sensitivities["thr"], [1.0], rtol=1e-8)

    def test_solution_without_event_has_no_event_time_sensitivities(self):
        model = _threshold_model(events=False)
        solution = pybamm.IDAKLUSolver().solve(
            model,
            [0, 1],
            inputs={"a": self.a, "thr": self.thr, "c": 1.0},
            calculate_sensitivities=["a"],
        )
        assert solution.t_event_sensitivities is None
        assert solution._all_time_sensitivities is None

    @pytest.mark.parametrize("output_variables", [None, ["y"]])
    @pytest.mark.parametrize(
        ("event_fn", "exact"),
        [
            # y' = -k y > -0.5 until y = 0.5 / k, at t_e = ln(2 k) / k
            (
                lambda y, z: -0.5 - y.diff(pybamm.t),
                lambda k: ((1 - np.log(2 * k)) / k**2, -0.5 / k**2),
            ),
            # z' = -2 k y^2 > -0.5 until y = 0.5 / sqrt(k), at t_e = ln(2 sqrt(k)) / k
            (
                lambda y, z: -0.5 - z.diff(pybamm.t),
                lambda k: (
                    (0.5 - np.log(2 * np.sqrt(k))) / k**2,
                    -0.25 / k**1.5,
                ),
            ),
        ],
    )
    def test_event_on_state_derivatives(self, event_fn, exact, output_variables):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        z = pybamm.Variable("z")
        k = pybamm.InputParameter("k")
        model.rhs = {y: -k * y}
        model.algebraic = {z: z - y**2}
        model.initial_conditions = {y: 1, z: 1}
        model.variables = {"y": y}
        model.events = [pybamm.Event("derivative event", event_fn(y, z))]
        pybamm.Discretisation().process_model(model)
        rate = 1.5
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10, atol=1e-12, output_variables=output_variables
        )
        solution = solver.solve(
            model, [0, 5], inputs={"k": rate}, calculate_sensitivities=True
        )

        dt_event, dy_event = exact(rate)
        assert solution.termination == "event: derivative event"
        np.testing.assert_allclose(
            solution.t_event_sensitivities["k"], [dt_event], rtol=1e-6
        )
        np.testing.assert_allclose(
            solution.last_state["y"].sensitivities["k"], [dy_event], rtol=1e-6
        )

    @pytest.mark.parametrize("backend", ["casadi", "rust"])
    def test_event_with_explicit_time_in_the_algebraic_equation(self, backend):
        model = pybamm.BaseModel()
        model.convert_to_format = backend
        y = pybamm.Variable("y")
        z = pybamm.Variable("z")
        k = pybamm.InputParameter("k")
        model.rhs = {y: -0.3 * y * z}
        model.algebraic = {z: z - 1.5 * y - k * pybamm.t**2}
        model.initial_conditions = {y: 2, z: 3}
        model.variables = {"y": y, "z": z}
        model.events = [pybamm.Event("cutoff", y * z - 0.5)]
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)

        def at_event(value):
            sol = solver.solve(model, [0, 30], inputs={"k": value})
            assert sol.termination == "event: cutoff"
            return np.array([sol.t[-1], sol["y"](sol.t[-1]), sol["z"](sol.t[-1])])

        delta = 1e-5
        expected = (at_event(0.01 + delta) - at_event(0.01 - delta)) / (2 * delta)
        sol = solver.solve(
            model, [0, 30], inputs={"k": 0.01}, calculate_sensitivities=True
        )
        np.testing.assert_allclose(
            sol.t_event_sensitivities["k"], expected[0], rtol=1e-4
        )
        for name, derivative in zip(["y", "z"], expected[1:], strict=True):
            np.testing.assert_allclose(
                sol.last_state[name].sensitivities["k"], derivative, rtol=1e-4
            )

    def test_event_time_sensitivities_are_read_only(self):
        solution, _, _ = self._solve()
        with pytest.raises(ValueError, match="read-only"):
            solution.t_event_sensitivities["all"][0, 0] = 0.0

    def test_nearly_tangent_event_preserves_a_large_finite_derivative(self):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        p = pybamm.InputParameter("p")
        slope = 2.0**-30
        model.rhs = {y: pybamm.Scalar(1)}
        model.initial_conditions = {y: 0}
        # y = t, so the root is p / slope despite cancellation in its derivative.
        model.events = [
            pybamm.Event("threshold", (y - pybamm.t) + p - slope * pybamm.t)
        ]
        solution = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12).solve(
            model, [0, 2], inputs={"p": slope}, calculate_sensitivities=True
        )
        np.testing.assert_allclose(solution.t_event_sensitivities["p"], [1 / slope])
        np.testing.assert_allclose(
            solution.last_state.sensitivities["p"], [[1 / slope]]
        )

    @pytest.mark.parametrize("outputs", [None, ["y", "int y"]])
    def test_a_tangent_event_marks_the_last_state_and_next_step_undefined(
        self, monkeypatch, outputs
    ):
        # An event flat along the trajectory, as at a tangent, has no time derivative
        build = idaklu_solver_module._time_sensitivity_functions

        def flat_events(*args):
            functions = build(*args)
            events = functions.get("events")
            if events is not None:
                functions["events"] = lambda *values: [
                    np.zeros(np.shape(value)) for value in events(*values)
                ]
            return functions

        monkeypatch.setattr(
            idaklu_solver_module, "_time_sensitivity_functions", flat_events
        )
        with pytest.warns(pybamm.SolverWarning, match="tangent to the trajectory"):
            solution, inputs, names = self._solve(output_variables=outputs)
        assert np.isnan(solution.t_event_sensitivities["all"]).all()
        assert np.isnan(solution.last_state.sensitivities["all"]).all()
        assert np.isnan(solution["int y"].sensitivities["all"]).all()
        assert np.isfinite(solution["y"].sensitivities["all"]).all()

        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12, output_variables=outputs)
        step = solver.step(
            solution,
            _threshold_model(events=False),
            self.duration,
            inputs=dict(inputs, c=2.0),
            calculate_sensitivities=names,
            save=False,
        )
        assert np.isnan(step["y"].sensitivities["all"]).all()
        assert np.isnan(step.last_state.sensitivities["all"]).all()
        assert np.isfinite(step["y"](step.t)).all()

    def test_an_undefined_input_leaves_the_others_moving(self, monkeypatch):
        reference, _, names = self._solve()
        # The event's derivative with respect to the first input is unbounded
        build = idaklu_solver_module._time_sensitivity_functions

        def unbounded_first_input(*args):
            functions = build(*args)
            events = functions["events"]

            def derivatives(*values):
                dg_dt, dg_dy, dg_dp, dg_dstart = (
                    np.array(value) for value in events(*values)
                )
                dg_dp[:, 0] = np.inf
                return dg_dt, dg_dy, dg_dp, dg_dstart

            functions["events"] = derivatives
            return functions

        monkeypatch.setattr(
            idaklu_solver_module, "_time_sensitivity_functions", unbounded_first_input
        )
        with pytest.warns(pybamm.SolverWarning, match=rf"to \['{names[0]}'\]"):
            solution, _, _ = self._solve()

        assert not np.isfinite(solution.t_event_sensitivities[names[0]]).any()
        np.testing.assert_allclose(
            solution.t_event_sensitivities[names[1]],
            reference.t_event_sensitivities[names[1]],
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            solution.last_state["y"].sensitivities[names[1]],
            reference.last_state["y"].sensitivities[names[1]],
            rtol=1e-12,
        )
        assert np.isnan(solution.last_state.sensitivities[names[0]]).all()
        assert np.isfinite(solution.last_state.sensitivities[names[1]]).all()
        monkeypatch.setattr(idaklu_solver_module, "_time_sensitivity_functions", build)
        step = pybamm.IDAKLUSolver().step(
            solution,
            _threshold_model(events=False, switch=True),
            self.duration,
            inputs={
                "a": self.a,
                "c": 2.0,
                "thr": self.thr,
                "t_switch": solution.t[-1] + 1,
            },
            calculate_sensitivities=names,
            save=False,
        )
        assert np.isnan(step["y"].sensitivities[names[0]]).all()
        assert np.isfinite(step["y"].sensitivities[names[1]]).all()

    def test_stop_at_a_step_time_moves_with_the_step_start(self):
        # The first solve ends at t = 0.5 / k, and the step after it stops one
        # second later, at its own time where dI/dt jumps from 0 to 5
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        current = pybamm.Variable("I")
        k = pybamm.InputParameter("k")
        stage = pybamm.InputParameter("stage")
        cycle = pybamm.Interpolant(
            np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 0.0, 5.0]),
            pybamm.t - pybamm.InputParameter(pybamm.Simulation._START_TIME_INPUT),
        )
        model.rhs = {y: -k}
        model.algebraic = {current: current - cycle}
        model.initial_conditions = {y: 1, current: 0}
        model.variables = {"y": y, "I": current}
        model.events = [
            pybamm.Event("y > 0.5 [experiment]", y - 0.5 + 10 * stage),
            pybamm.Event("dI/dt < 1", 1 - current.diff(pybamm.t) + 10 * (1 - stage)),
        ]
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
        rate = 2.0
        inputs = {"k": rate, "stage": 0, pybamm.Simulation._START_TIME_INPUT: 0.0}
        first = solver.solve(
            model, [0, 5], inputs=inputs, calculate_sensitivities=["k"]
        )

        inputs.update(stage=1, **{pybamm.Simulation._START_TIME_INPUT: first.t[-1]})
        step = solver.step(
            first,
            model,
            2.0,
            t_eval=np.array([0.0, 1.0, 2.0]),
            inputs=inputs,
            calculate_sensitivities=["k"],
            save=False,
        )

        assert step.termination == "event: dI/dt < 1"
        assert step.t[-1] == pytest.approx(0.5 / rate + 1)
        np.testing.assert_allclose(
            step.t_event_sensitivities["k"], [-0.5 / rate**2], rtol=1e-6
        )

    @pytest.mark.parametrize("output_variables", [None, ["I"]])
    def test_event_violated_at_a_breakpoint_ends_at_its_fixed_time(
        self, output_variables
    ):
        # q' + 1 < 0 once I jumps at the breakpoint t = 0.2, so the solve stops there
        model = TestIDAKLUSolver._current_jump_model(
            {"dq/dt > -1": lambda q, current: q.diff(pybamm.t) + 1},
            jump=pybamm.InputParameter("jump"),
        )
        solver = pybamm.IDAKLUSolver(output_variables=output_variables)
        solution = solver.solve(
            model,
            np.array([0, 0.2, 1]),
            inputs={"jump": 1.5},
            calculate_sensitivities=True,
        )
        assert solution.t[-1] == pytest.approx(0.2)
        np.testing.assert_array_equal(solution.t_event_sensitivities["jump"], [0.0])
        np.testing.assert_allclose(
            solution.last_state["I"].sensitivities["jump"], [1.0], rtol=1e-6
        )


class TestIDAKLUAtol:
    def _two_state_model(self, atol=None):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        w = pybamm.Variable("w")
        model.rhs = {u: -u, w: -2 * w}
        model.initial_conditions = {u: 1.0, w: 1.0}
        model.variables = {"u": u, "w": w}
        pybamm.Discretisation().process_model(model)
        if atol is not None:
            model.atol = atol
        return model

    def _steps(self, model, atol):
        solution = pybamm.IDAKLUSolver(rtol=1e-6, atol=atol).solve(
            model, np.linspace(0, 1, 5)
        )
        return solution.solver_statistics.number_of_steps

    def test_a_per_state_model_atol_wins_over_the_solvers(self):
        tight = self._steps(self._two_state_model(), 1e-12)
        loose = self._steps(self._two_state_model(), 1e-1)
        assert self._steps(self._two_state_model(np.full(2, 1e-1)), 1e-12) == loose
        assert loose < tight

    def test_a_wrong_width_model_atol_is_rejected(self):
        model = self._two_state_model(np.full(3, 1e-6))
        with pytest.raises(pybamm.SolverError, match=r"shape \(3,\) but \(2,\)"):
            self._steps(model, 1e-6)

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_a_wrong_width_atol_is_refused_before_the_model_converts(
        self, convert_to_format
    ):
        model = self._two_state_model()
        model.convert_to_format = convert_to_format
        with pytest.raises(pybamm.SolverError, match=r"shape \(3,\) but \(2,\)"):
            pybamm.IDAKLUSolver(atol=np.full(3, 1e-6)).set_up(model)
        assert getattr(model, "rhs_eval", None) is None

    @pytest.mark.parametrize(
        "atol",
        [
            1e-3,
            1,
            np.float32(1e-3),
            np.array(1e-3),
            [1e-3, 1e-3],
            (1e-3, 1e-3),
            np.full(2, 1e-3),
            np.full((2, 1), 1e-3),
        ],
    )
    def test_accepted_atol_widens_to_one_value_per_state(self, atol):
        model = self._two_state_model()
        widened = pybamm.IDAKLUSolver()._check_atol_type(atol, model)
        assert widened.dtype == np.float64
        assert widened.shape == (2,)
        np.testing.assert_allclose(widened, np.full(2, float(np.ravel(atol)[0])))

    @pytest.mark.parametrize(
        ("atol", "match"),
        [
            (True, r"must be a float, or a list, tuple or array"),
            ({"u": 1e-3}, r"must be a float, or a list, tuple or array"),
            ("1e-3", r"must be a float, or a list, tuple or array"),
            ([True, False], r"must be real numbers"),
            ([True, 1e-3], r"must be real numbers, not booleans"),
            ((1e-3, np.False_), r"must be real numbers, not booleans"),
            ([[1e-3], [True]], r"must be real numbers, not booleans"),
            (["a", "b"], r"must be real numbers"),
            (np.array([1e-3 + 1j, 1e-3]), r"must be real numbers"),
            ([[1e-3], [1e-3, 1e-3]], r"must be a flat list"),
            ([1e-3, 1e-3, 1e-3], r"shape \(3,\) but \(2,\)"),
            (np.full((1, 2), 1e-3), r"shape \(1, 2\) but \(2,\)"),
            (np.full((2, 2), 1e-3), r"shape \(2, 2\) but \(2,\)"),
        ],
    )
    def test_invalid_atol_is_rejected(self, atol, match):
        model = self._two_state_model()
        with pytest.raises(pybamm.SolverError, match=match):
            pybamm.IDAKLUSolver()._check_atol_type(atol, model)

    @pytest.mark.parametrize("sequence", [list, tuple])
    def test_solve_with_a_sequence_atol(self, sequence):
        model = self._two_state_model()
        t_eval = np.linspace(0, 1, 5)
        expected = pybamm.IDAKLUSolver(atol=np.array([1e-3, 1e-9])).solve(model, t_eval)
        solution = pybamm.IDAKLUSolver(atol=sequence([1e-3, 1e-9])).solve(model, t_eval)
        assert solution.solver_statistics == expected.solver_statistics
        np.testing.assert_allclose(
            solution.all_ys[0], expected.all_ys[0], rtol=1e-12, atol=0
        )

    def test_per_state_atol_survives_a_config_round_trip(self):
        model = self._two_state_model()
        t_eval = np.linspace(0, 1, 5)
        solver = pybamm.IDAKLUSolver(atol=np.array([1e-3, 1e-9]))
        restored = pybamm.BaseSolver.from_config(solver.to_config())
        assert isinstance(restored.atol, list)
        expected = solver.solve(model, t_eval)
        solution = restored.solve(model, t_eval)
        assert solution.solver_statistics == expected.solver_statistics


def _van_der_pol_model():
    """Discretised stiff van der Pol oscillator."""
    model = pybamm.BaseModel()
    x = pybamm.Variable("x")
    y = pybamm.Variable("y")
    model.rhs = {x: y, y: 1000 * (1 - x**2) * y - x}
    model.initial_conditions = {x: 2, y: 0}
    model.variables = {"x": x}
    pybamm.Discretisation().process_model(model)
    return model


class TestIDAKLUSolverStatistics:
    def test_statistics_match_the_printed_statistics(self):
        # A cap of two Newton iterations makes every counter nonzero
        solver = pybamm.IDAKLUSolver(
            options={"print_stats": True, "max_nonlinear_iterations": 2}
        )
        printed = io.StringIO()
        with redirect_stdout(printed):
            solution = solver.solve(_van_der_pol_model(), [0, 3000])

        def printed_count(label):
            return int(re.search(rf"\t{label} = (\d+)", printed.getvalue())[1])

        stats = solution.solver_statistics
        assert stats == pybamm.SolverStatistics(
            number_of_steps=printed_count("Number of steps"),
            number_of_linear_solver_setups=printed_count(
                "Number of linear solver setup calls"
            ),
            number_of_nonlinear_solver_iterations=printed_count(
                "Number of nonlinear iterations performed"
            ),
            number_of_nonlinear_solver_fails=printed_count(
                "Number of nonlinear convergence failures"
            ),
            number_of_error_test_failures=printed_count(
                "Number of error test failures"
            ),
        )
        # Only the fields IDAS reports; the diffsol-only ones stay at zero
        assert all(
            getattr(stats, name) > 0
            for name in pybamm.solvers.idaklu_solver._IDAS_STATISTICS
        )
        assert stats.number_of_nonlinear_solver_iterations >= stats.number_of_steps

    def test_statistics_accumulate_across_a_breakpoint(self, decay_model):
        solver = pybamm.IDAKLUSolver()
        inputs = {"a": 50.0}
        first = solver.solve(decay_model, [0, 1], inputs=inputs).solver_statistics
        # The breakpoint at t = 1 reinitialises the integrator, which resets
        # its own counters; the tail after it takes far fewer steps than [0, 1]
        both = solver.solve(
            decay_model, np.array([0.0, 1.0, 2.0]), inputs=inputs
        ).solver_statistics
        assert both.number_of_steps > first.number_of_steps
        assert (
            both.number_of_nonlinear_solver_iterations
            > first.number_of_nonlinear_solver_iterations
        )

    def test_each_input_set_has_its_own_statistics(self, decay_model):
        rates = (0.1, 1.0, 10.0, 100.0)
        solutions = pybamm.IDAKLUSolver(options={"num_threads": 2}).solve(
            decay_model, [0, 1], inputs=[{"a": a} for a in rates]
        )
        alone = [
            pybamm.IDAKLUSolver().solve(decay_model, [0, 1], inputs={"a": a})
            for a in rates
        ]
        assert [s.solver_statistics for s in solutions] == [
            s.solver_statistics for s in alone
        ]
        assert len({s.solver_statistics.number_of_steps for s in solutions}) > 1

    def test_reused_solver_resets_statistics(self, decay_model):
        solver = pybamm.IDAKLUSolver()
        first = solver.solve(decay_model, [0, 1], inputs={"a": 10.0})
        second = solver.solve(decay_model, [0, 1], inputs={"a": 10.0})
        assert second.solver_statistics == first.solver_statistics

    def test_step_with_save_sums_statistics(self, decay_model):
        solver = pybamm.IDAKLUSolver()
        first = solver.step(None, decay_model, 1, inputs={"a": 10.0})
        second = solver.step(first, decay_model, 1, inputs={"a": 10.0}, save=False)
        combined = solver.step(first, decay_model, 1, inputs={"a": 10.0})
        assert combined.solver_statistics == (
            first.solver_statistics + second.solver_statistics
        )

    def test_experiment_solution_sums_its_steps(self):
        experiment = pybamm.Experiment(
            [
                (
                    "Discharge at 1C for 10 minutes",
                    "Rest for 5 minutes",
                    "Charge at 1C until 4.1 V",
                )
            ]
            * 2
        )
        solution = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), experiment=experiment
        ).solve()
        steps = [step for cycle in solution.cycles for step in cycle.steps]
        assert all(step.solver_statistics is not None for step in steps)
        total = sum(
            (step.solver_statistics for step in steps), pybamm.SolverStatistics()
        )
        assert solution.solver_statistics == total
        assert solution.cycles[0].solver_statistics.number_of_steps > 0

    def test_experiment_solution_counts_the_cycles_it_does_not_save(self):
        experiment = pybamm.Experiment(
            [("Discharge at 1C for 10 minutes", "Rest for 5 minutes")] * 4
        )
        every_cycle = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), experiment=experiment
        ).solve()
        some_cycles = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), experiment=experiment
        ).solve(save_at_cycles=3)
        # Cycle 2 is solved but not saved
        assert some_cycles.cycles[1] is None
        assert some_cycles.solver_statistics == every_cycle.solver_statistics

    def test_reduced_solution_keeps_statistics(self, decay_model):
        solver = pybamm.IDAKLUSolver(options={"hermite_reduction_factor": 1.0})
        solution = solver.solve(decay_model, [0, 1], inputs={"a": 10.0})
        reduced = solver.reduce_solution(solution)
        assert reduced.solver_statistics == solution.solver_statistics

    @pytest.mark.parametrize(
        ("preconditioner", "uses_preconditioner"), [("none", False), ("BBDP", True)]
    )
    def test_iterative_linear_solver_statistics(
        self, preconditioner, uses_preconditioner
    ):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -pybamm.InputParameter("a") * u}
        model.algebraic = {v: v - u}
        model.initial_conditions = {u: 1, v: 1}
        model.variables = {"u": u}
        pybamm.Discretisation().process_model(model)
        # Output variables with sensitivities fill the model data that a BBD
        # counter read without a BBD preconditioner would alias
        solver = pybamm.IDAKLUSolver(
            output_variables=["u"],
            options={
                "linear_solver": "SUNLinSol_SPBCGS",
                "preconditioner": preconditioner,
                "print_stats": True,
            },
        )
        printed = io.StringIO()
        with redirect_stdout(printed):
            solution = solver.solve(
                model,
                np.linspace(0, 1, 3),
                inputs={"a": 0.1},
                calculate_sensitivities=True,
            )

        evaluations = re.search(
            r"residual function in preconditioner = (-?\d+)", printed.getvalue()
        )
        if uses_preconditioner:
            assert int(evaluations[1]) > 0
        else:
            assert int(evaluations[1]) == 0
        stats = solution.solver_statistics
        assert stats.number_of_steps > 0
        assert stats.number_of_nonlinear_solver_iterations >= stats.number_of_steps


@pytest.mark.usefixtures("model_format")
class TestUpsampling:
    @staticmethod
    def _solve(options=None, **solver_kwargs):
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values["Current function [A]"] = 10
        solver = pybamm.IDAKLUSolver(options=options, **solver_kwargs)
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), parameter_values=parameter_values, solver=solver
        )
        return sim.solve([0, 3600])

    def test_t_additive(self):
        baseline = self._solve()
        assert baseline.t_additive is None

        options = {"upsampling_tolerance": 1e-4}
        upsampled = self._solve(options)
        # The added times leave the stored states untouched
        stored = np.concatenate(upsampled.all_ts)
        np.testing.assert_array_equal(stored, baseline.t)
        assert upsampled.all_ys[0].shape == baseline.all_ys[0].shape
        t_additive = upsampled.t_additive
        assert t_additive.size > 0
        assert np.all(np.diff(t_additive) > 0)
        assert not np.any(np.isin(t_additive, stored))
        # t and the variables' entries cover both
        expected = np.union1d(stored, t_additive)
        np.testing.assert_array_equal(upsampled.t, expected)
        assert upsampled["Voltage [V]"].entries.shape == expected.shape

        # Reducing a finished solution keeps its added times and the knots it
        # removes, so `t` is unchanged
        solver = pybamm.IDAKLUSolver()
        post_reduced = solver.reduce_solution(upsampled)
        post_stored = np.concatenate(post_reduced.all_ts)
        assert post_stored.size < stored.size
        np.testing.assert_array_equal(
            post_reduced.t_additive,
            np.union1d(t_additive, np.setdiff1d(stored, post_stored)),
        )
        np.testing.assert_array_equal(post_reduced.t, upsampled.t)
        assert solver.reduce_solution(baseline).t_additive is None

        # Reduction upsamples its own spline: every midpoint is within tolerance
        reduced = self._solve(options | {"hermite_reduction_factor": 2.0})
        reduced_stored = np.concatenate(reduced.all_ts)
        assert reduced_stored.size < stored.size
        assert not np.any(np.isin(reduced.t_additive, reduced_stored))
        voltage = reduced["Voltage [V]"]
        t_mid = 0.5 * (reduced.t[:-1] + reduced.t[1:])
        linear = 0.5 * (voltage.entries[:-1] + voltage.entries[1:])
        assert np.max(np.abs(linear - voltage(t_mid))) <= 1.0001e-4

        # Without Hermite data the added times are saved into the solution
        no_hermite = self._solve(options | {"hermite_interpolation": False})
        outputs_only = self._solve(options, output_variables=["Voltage [V]"])
        for solution in [no_hermite, outputs_only]:
            assert solution.t_additive is None
            np.testing.assert_array_equal(solution.t, expected)
        # The Hermite interpolant matches IDA's own one to within tolerance
        np.testing.assert_allclose(
            outputs_only["Voltage [V]"].entries,
            upsampled["Voltage [V]"].entries,
            rtol=1e-5,
        )

    def test_each_thread_upsamples_its_own_input_set(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values["Current function [A]"] = "[input]"
        inputs = [{"Current function [A]": current} for current in (5.0, 10.0)]

        def solve(inputs, num_threads):
            solver = pybamm.IDAKLUSolver(
                options={"upsampling_tolerance": 1e-4, "num_threads": num_threads}
            )
            sim = pybamm.Simulation(
                pybamm.lithium_ion.SPM(),
                parameter_values=parameter_values,
                solver=solver,
            )
            return sim.solve([0, 3600], inputs=inputs)

        together = solve(inputs, num_threads=2)
        alone = [solve(one, num_threads=1) for one in inputs]
        # The two currents place different points, so swapped evaluators would show
        assert not np.array_equal(alone[0].t_additive, alone[1].t_additive)
        for parallel, serial in zip(together, alone, strict=True):
            np.testing.assert_array_equal(parallel.t_additive, serial.t_additive)

    def test_resolves_voltage_linear_interpolant(self):
        reference = self._solve(rtol=1e-10, atol=1e-12)
        errors = []
        for tolerance in [None, 1e-3, 1e-4]:
            solution = self._solve({"upsampling_tolerance": tolerance})
            t = solution.t
            if solution.t_additive is not None:
                t = np.union1d(t, solution.t_additive)
            voltage = solution["Voltage [V]"](t)
            t_mid = 0.5 * (t[:-1] + t[1:])
            linear = 0.5 * (voltage[:-1] + voltage[1:])
            errors.append(np.max(np.abs(linear - reference["Voltage [V]"](t_mid))))
        assert errors[0] > 1e-2
        assert errors[1] < 1.5e-3
        assert errors[2] < 1.5e-4

    def test_scale(self, model_format):
        model = pybamm.BaseModel()
        x = pybamm.Variable("x", scale=10)
        model.rhs = {x: -x}
        model.initial_conditions = {x: 20}
        model.variables = {"x": x, "2x": 2 * x}
        # A variable without a scale is used as is
        for name, expected in [("x", 2.0), ("2x", 40.0)]:
            model.upsampling_variable = name
            solver = pybamm.IDAKLUSolver(options={"upsampling_tolerance": 1e-3})
            solver.solve(model, [0, 1])
            y0 = model.concatenated_initial_conditions.evaluate()
            # The function the backend compiled, not the symbol it was given
            if model_format == "rust":
                upsampling = solver._setup["rust_model"].upsampling
                value = upsampling(0.0, y0.ravel(), np.zeros(0))
            else:
                value = solver._upsampling_fcn(model, {})(0, y0, [])
            np.testing.assert_allclose(np.asarray(value).item(), expected)

    def test_sensitivities(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values["Current function [A]"] = "[input]"
        inputs = {"Current function [A]": 5}
        options = {"upsampling_tolerance": 1e-4}

        def solve(options, t_interp=None, output_variables=None, **solver_kwargs):
            sim = pybamm.Simulation(
                pybamm.lithium_ion.SPM(),
                parameter_values=parameter_values,
                solver=pybamm.IDAKLUSolver(
                    options=options, output_variables=output_variables, **solver_kwargs
                ),
            )
            return sim.solve(
                [0, 3600],
                inputs=inputs,
                calculate_sensitivities=True,
                t_interp=t_interp,
            )

        # With sensitivities the added points are saved into the solution, carrying
        # the integrator's own interpolated sensitivities
        baseline = solve({})
        upsampled = solve(options)
        assert upsampled.t_additive is None
        assert upsampled.t.size > baseline.t.size
        # The added points store their own derivatives, so Hermite interpolation
        # between them is as accurate as without upsampling
        exact = solve({}, rtol=1e-10, atol=1e-12)["Voltage [V]"]
        t_mid = 0.5 * (upsampled.t[:-1] + upsampled.t[1:])
        errors = [
            np.max(np.abs(solution["Voltage [V]"](t_mid) - exact(t_mid)))
            for solution in [baseline, upsampled]
        ]
        assert errors[1] < 1.1 * errors[0]

        reference = solve({}, t_interp=upsampled.t)
        outputs_only = solve(options, output_variables=["Voltage [V]"])
        np.testing.assert_array_equal(outputs_only.t, upsampled.t)
        for solution in [upsampled, outputs_only]:
            np.testing.assert_allclose(
                solution["Voltage [V]"].sensitivities["Current function [A]"],
                reference["Voltage [V]"].sensitivities["Current function [A]"],
                rtol=1e-10,
                atol=1e-12,
            )

    def test_option_errors(self):
        for tolerance in [0.0, -1e-3]:
            with pytest.raises(pybamm.SolverError, match=r"must be None or > 0"):
                pybamm.IDAKLUSolver(options={"upsampling_tolerance": tolerance})
        model = pybamm.lithium_ion.SPM()
        model.upsampling_variable = "Negative particle concentration [mol.m-3]"
        solver = pybamm.IDAKLUSolver(options={"upsampling_tolerance": 1e-3})
        sim = pybamm.Simulation(model, solver=solver)
        with pytest.raises(pybamm.SolverError, match="needs a scalar variable"):
            sim.solve([0, 600])

    def test_skips_algebraic_and_missing_variables(self, caplog):
        experiment = pybamm.Experiment(
            ["Charge at 1C until 4.1 V", "Hold at 4.1 V for 10 minutes"]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.IDAKLUSolver(options={"upsampling_tolerance": 1e-3}),
        )
        sim.solve()
        charge, hold = experiment.steps
        solver = sim._get_built_experiment_solver(charge)
        model = sim._get_built_experiment_model(charge)
        assert solver._upsampling_variable(model) is not None
        model.upsampling_variable = "Not a variable"
        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            assert solver._upsampling_variable(model) is None
        assert "no 'Not a variable' variable" in caplog.text

        # In a voltage hold the current is an algebraic state
        solver = sim._get_built_experiment_solver(hold)
        model = sim._get_built_experiment_model(hold)
        assert model.upsampling_variable == "Current [A]"
        assert solver._upsampling_variable(model) is None

    def test_t_additive_survives_saving_and_joining(self, tmp_path):
        experiment = pybamm.Experiment(
            [
                ("Discharge at 1C until 3.5 V", "Rest for 10 minutes"),
                "Charge at 1C until 4 V",
            ]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.IDAKLUSolver(options={"upsampling_tolerance": 1e-4}),
        )
        solution = sim.solve()
        t_additive = solution.t_additive
        assert t_additive.size > 0
        sim.save(tmp_path / "sim.pkl")
        solution.save(tmp_path / "solution.pkl")
        for other in [
            solution.copy(),
            pybamm.load(tmp_path / "solution.pkl"),
            pybamm.load_sim(tmp_path / "sim.pkl").solution,
            pybamm.Solution.from_sub_solutions(solution.sub_solutions),
            solution.cycles[0] + solution.cycles[1],
        ]:
            np.testing.assert_array_equal(other.t_additive, t_additive)
            np.testing.assert_array_equal(other.t, solution.t)
        # The cycles and steps split the added times between them
        steps = [step for cycle in solution.cycles for step in cycle.steps]
        np.testing.assert_array_equal(
            np.concatenate([step.t_additive for step in steps]), t_additive
        )

    @pytest.mark.parametrize("mode", ["legacy", "unified"])
    def test_experiment_sets_variable_at_build(self, mode):
        experiment = pybamm.Experiment(
            ["Discharge at 1C until 3.0 V", "Hold at 3.0 V for 10 minutes"]
        )
        sims = [
            pybamm.Simulation(
                pybamm.lithium_ion.SPM(),
                experiment=experiment,
                solver=pybamm.IDAKLUSolver(options={"upsampling_tolerance": tolerance}),
                experiment_model_mode=mode,
            )
            for tolerance in [None, 1e-4]
        ]
        solutions = [sim.solve() for sim in sims]
        models = [
            sims[1]._get_built_experiment_model(step) for step in experiment.steps
        ]
        if mode == "legacy":
            assert [model.upsampling_variable for model in models] == [
                "Voltage [V]",
                "Current [A]",
            ]
        else:
            # One model serves every step, so it selects the step's output
            model = models[0]
            assert model.upsampling_variable == "Experiment upsampling variable"
            assert isinstance(
                model.variables["Experiment upsampling variable"], pybamm.Conditional
            )
            # Without upsampling the model gets no extra variable
            off_model = sims[0]._get_built_experiment_model(experiment.steps[0])
            assert "Experiment upsampling variable" not in off_model.variables
        assert solutions[0].t_additive is None
        np.testing.assert_array_equal(
            np.concatenate(solutions[1].all_ts), solutions[0].t
        )
        discharge, hold = solutions[1].cycles
        assert discharge.t_additive.size > 0
        # The hold's current is an algebraic state, so it is not upsampled
        if mode == "legacy":
            assert hold.t_additive is None
        else:
            assert hold.t_additive.size == 0
        np.testing.assert_array_equal(discharge.t_additive, solutions[1].t_additive)


def _inconsistent_dae_model():
    """Discretised ``du/dt = -a u``, ``0 = v - b u``, with ``v`` started off its
    consistent value ``b``, so the initial conditions have to be solved for."""
    model = pybamm.BaseModel()
    u = pybamm.Variable("u")
    v = pybamm.Variable("v")
    a = pybamm.InputParameter("a")
    b = pybamm.InputParameter("b")
    model.rhs = {u: -a * u}
    model.algebraic = {v: v - b * u}
    model.initial_conditions = {u: 1, v: 1}
    model.variables = {"u": u, "v": v}
    pybamm.Discretisation().process_model(model)
    return model


def _small_dae():
    model = pybamm.BaseModel()
    u = pybamm.Variable("u")
    v = pybamm.Variable("v")
    model.rhs = {u: -pybamm.InputParameter("a") * u + 0.1 * v}
    model.algebraic = {v: v - 2 * u + pybamm.sin(v) * 0.01}
    model.initial_conditions = {u: 1, v: 1}
    model.variables = {"u": u, "v": v}
    pybamm.Discretisation().process_model(model)
    return model


@pytest.mark.usefixtures("model_format")
class TestIDAKLUNonFiniteResiduals:
    """A NaN or inf residual makes IDAS cut the step rather than accept it."""

    @staticmethod
    def _square_root_decay_model():
        """``du/dt = -a sqrt(u) + b``: a full step overshoots ``u`` below zero,
        where the residual is NaN, so the solver has to cut the step."""
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")
        model.rhs = {u: -a * pybamm.sqrt(u) + b}
        model.initial_conditions = {u: 1}
        model.variables = {"u": u}
        pybamm.Discretisation().process_model(model)
        return model

    def test_a_nan_iterate_is_rejected_with_sensitivities(self):
        # The simultaneous corrector accepted this NaN state; its norm drops NaN
        model = self._square_root_decay_model()
        t_eval = np.linspace(0, 5, 6)
        inputs = {"a": 10.0, "b": 1e-3}
        solver = pybamm.IDAKLUSolver()
        reference = solver.solve(model, t_eval, inputs=inputs)
        solution = solver.solve(
            model, t_eval, inputs=inputs, calculate_sensitivities=True
        )

        assert solution.termination == "final time"
        assert np.all(np.isfinite(solution.y))
        np.testing.assert_allclose(
            solution["u"](t_eval), reference["u"](t_eval), rtol=1e-3, atol=1e-6
        )
        for name in inputs:
            assert np.all(np.isfinite(solution["u"].sensitivities[name]))

    @pytest.mark.parametrize("sensitivity_error_control", [False, True])
    def test_a_state_that_reaches_the_nan_region_fails(self, sensitivity_error_control):
        # u reaches 0 at t = 0.2, where a converged step can land just below it and
        # error control's residual check there retried without restoring the step
        solver = pybamm.IDAKLUSolver(
            options={"sensitivity_error_control": sensitivity_error_control}
        )
        with pytest.raises(pybamm.SolverError, match=r"^input set 0: IDA_"):
            solver.solve(
                self._square_root_decay_model(),
                np.linspace(0, 5, 6),
                inputs={"a": 10.0, "b": 0.0},
                calculate_sensitivities=True,
            )

    @pytest.mark.parametrize("output_variables", [None, ["u"]])
    @pytest.mark.parametrize("calculate_sensitivities", [False, True])
    def test_a_residual_that_stays_nan_fails(
        self, calculate_sensitivities, output_variables
    ):
        # NaN for every state once t > 0.5, so no step past it can succeed
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.InputParameter("a")
        model.rhs = {u: -a * u + pybamm.sqrt(0.5 - pybamm.t)}
        model.initial_conditions = {u: 1}
        model.variables = {"u": u}
        pybamm.Discretisation().process_model(model)

        solver = pybamm.IDAKLUSolver(output_variables=output_variables)
        with pytest.raises(pybamm.SolverError, match=r"^input set 0: IDA_"):
            solver.solve(
                model,
                np.linspace(0, 1, 5),
                inputs={"a": 2.0},
                calculate_sensitivities=calculate_sensitivities,
            )

    @pytest.mark.parametrize("calculate_sensitivities", [False, True])
    def test_a_failing_step_after_a_breakpoint_reports_its_own_error(
        self, calculate_sensitivities
    ):
        # Smooth up to the breakpoint at t = 0.5 and NaN after it, where the
        # restarted solver has no step to read back the derivatives of
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        c = pybamm.InputParameter("c")
        model.rhs = {u: -2 * u + c * pybamm.log(0.5 - pybamm.t)}
        model.initial_conditions = {u: 1}
        model.variables = {"u": u}
        pybamm.Discretisation().process_model(model)

        # IDAS's Newton test fails on a NaN residual itself
        with pytest.raises(pybamm.SolverError, match=r"^input set 0: IDA_CONV_FAIL"):
            pybamm.IDAKLUSolver().solve(
                model,
                np.linspace(0, 1, 5),
                inputs={"c": 0.0},
                calculate_sensitivities=calculate_sensitivities,
            )

    def test_a_newton_initialisation_step_into_the_nan_region_is_cut(self):
        # The full Newton step from z = 1 lands on z = -0.8, where sqrt(z) is NaN
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        z = pybamm.Variable("z")
        model.rhs = {u: -u}
        model.algebraic = {z: pybamm.sqrt(z) - 0.1}
        model.initial_conditions = {u: 1, z: 1}
        model.variables = {"z": z}
        pybamm.Discretisation().process_model(model)

        t_eval = np.linspace(0, 1, 3)
        solution = pybamm.IDAKLUSolver().solve(model, t_eval)

        np.testing.assert_allclose(solution["z"](t_eval), 0.01, rtol=1e-6)

    def test_an_infinite_sensitivity_residual_fails(self):
        # d sqrt(k) / dk is infinite at k = 0, though the residual is not
        with pytest.raises(pybamm.SolverError, match=r"IDA_REP_SRES_ERR"):
            pybamm.IDAKLUSolver().solve(
                get_broken_input_model(),
                [0, 1],
                inputs={"k": 0.0},
                calculate_sensitivities=True,
            )


@pytest.mark.usefixtures("model_format")
class TestIDAKLUFullNewtonIterativeLinearSolver:
    """``newton_mode="full"`` with an iterative linear solver, which IDA must
    set up before its linear solver can be driven."""

    @pytest.mark.parametrize("calculate_sensitivities", [False, True])
    @pytest.mark.parametrize(
        ("jacobian", "preconditioner"),
        [
            ("sparse", "BBDP"),
            ("sparse", "none"),
            ("matrix-free", "BBDP"),
            ("matrix-free", "none"),
        ],
    )
    def test_initial_conditions_and_solution(
        self, jacobian, preconditioner, calculate_sensitivities
    ):
        a, b = 2.0, 3.0
        solver = pybamm.IDAKLUSolver(
            rtol=1e-8,
            atol=1e-10,
            options={
                "newton_mode": "full",
                "linear_solver": "SUNLinSol_SPGMR",
                "jacobian": jacobian,
                "preconditioner": preconditioner,
            },
        )
        t = np.linspace(0, 1, 11)
        solution = solver.solve(
            _inconsistent_dae_model(),
            t,
            inputs={"a": a, "b": b},
            calculate_sensitivities=calculate_sensitivities,
        )

        decay = np.exp(-a * t)
        np.testing.assert_allclose(solution["u"](t), decay, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(solution["v"](t), b * decay, rtol=1e-5, atol=1e-8)
        if calculate_sensitivities:
            sensitivities = solution["v"].sensitivities
            np.testing.assert_allclose(
                sensitivities["b"].ravel()[[0, -1]], decay[[0, -1]], atol=1e-5
            )
            np.testing.assert_allclose(
                sensitivities["a"].ravel()[[0, -1]],
                (-b * t * decay)[[0, -1]],
                atol=1e-5,
            )


@pytest.mark.usefixtures("model_format")
class TestIDAKLUSensitivityErrorControl:
    """The ``sensitivity_error_control`` option."""

    @staticmethod
    def _forced_model(algebraic=False, switch=False):
        """``du/dt = -u / 10 + p sin(2 t)`` at ``p = 0``: ``u`` decays slowly,
        so only error control on ``du/dp`` resolves its oscillation.

        Parameters
        ----------
        algebraic : bool, optional
            Add ``0 = v - b u``, with ``v`` started off its consistent value.
        switch : bool, optional
            Add ``(t > t_switch) / 10`` to ``du/dt``, which leaves ``du/dp`` as
            it is.
        """
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        p = pybamm.InputParameter("p")
        rhs = -u / 10 + p * pybamm.sin(2 * pybamm.t)
        if switch:
            rhs = rhs + (pybamm.t > pybamm.InputParameter("t_switch")) / 10
        model.rhs = {u: rhs}
        initial_conditions = {u: 1}
        variables = {"u": u}
        if algebraic:
            v = pybamm.Variable("v")
            model.algebraic = {v: v - pybamm.InputParameter("b") * u}
            initial_conditions[v] = 1
            variables["v"] = v
        model.initial_conditions = initial_conditions
        model.variables = variables
        pybamm.Discretisation().process_model(model)
        return model

    @staticmethod
    def _forced_sensitivity(t):
        """``du/dp`` of :meth:`_forced_model` at ``p = 0``."""
        return (np.sin(2 * t) / 10 - 2 * np.cos(2 * t) + 2 * np.exp(-t / 10)) / 4.01

    @staticmethod
    def _solver(output_variables=None, **options):
        """An ``IDAKLUSolver`` at tight tolerances with sensitivity error control."""
        return pybamm.IDAKLUSolver(
            rtol=1e-6,
            atol=1e-6,
            output_variables=output_variables,
            options={"sensitivity_error_control": True, **options},
        )

    def test_defaults_to_off(self):
        assert pybamm.IDAKLUSolver().options["sensitivity_error_control"] is False

    @pytest.mark.parametrize("value", [1, "True", None])
    def test_must_be_a_bool(self, value):
        with pytest.raises(pybamm.SolverError, match="sensitivity_error_control"):
            pybamm.IDAKLUSolver(options={"sensitivity_error_control": value})

    @pytest.mark.parametrize("output_variables", [None, ["u"]])
    # Breakpoints reinitialise the sensitivities, in the staggered corrector too
    @pytest.mark.parametrize("t_eval", [[0, 20], np.array([0, 7, 13, 20])])
    def test_sensitivities_meet_the_tolerances(self, t_eval, output_variables):
        t = np.linspace(0, 20, 101)
        solution = self._solver(output_variables).solve(
            self._forced_model(),
            t_eval,
            inputs={"p": 0.0},
            calculate_sensitivities=True,
            t_interp=t,
        )
        np.testing.assert_allclose(
            solution["u"].sensitivities["p"].ravel(),
            self._forced_sensitivity(t),
            atol=1e-4,
        )

    def test_dae_sensitivities_meet_the_tolerances(self):
        b = 3.0
        t = np.linspace(0, 20, 101)
        solution = self._solver().solve(
            self._forced_model(algebraic=True),
            [0, 20],
            inputs={"p": 0.0, "b": b},
            calculate_sensitivities=True,
            t_interp=t,
        )
        sensitivities = solution["v"].sensitivities
        np.testing.assert_allclose(
            sensitivities["p"].ravel(), b * self._forced_sensitivity(t), atol=1e-4
        )
        np.testing.assert_allclose(
            sensitivities["b"].ravel(), np.exp(-t / 10), atol=1e-4
        )

    @pytest.mark.parametrize("output_variables", [None, ["u"]])
    def test_stays_on_after_a_restart(self, output_variables):
        solution = self._solver(output_variables).solve(
            self._forced_model(switch=True),
            [0, 20],
            inputs={"p": 0.0, "t_switch": 7.0},
            calculate_sensitivities=["p"],
            t_interp=np.linspace(0, 20, 101),
        )
        # An input-dependent switch time makes the solver restart there
        assert len(solution.sub_solutions) == 2
        np.testing.assert_allclose(
            solution["u"].sensitivities["p"].ravel(),
            self._forced_sensitivity(solution.t),
            atol=1e-4,
        )

    def test_max_nonlinear_iterations_caps_the_sensitivity_corrector(self):
        def number_of_steps(max_nonlinear_iterations):
            solver = self._solver(max_nonlinear_iterations=max_nonlinear_iterations)
            solution = solver.solve(
                self._forced_model(),
                [0, 20],
                inputs={"p": 0.0},
                calculate_sensitivities=True,
            )
            return solution.solver_statistics.number_of_steps

        # The states converge in one iteration, so only the staggered
        # corrector's cap of one iteration makes the solver cut its steps
        assert number_of_steps(1) > 2 * number_of_steps(40)


def _coupled_dae(mass_scale=1.0, switch=None):
    """Discretised ``m y' = -a y + z``, ``0 = z - b y - c s(t)``.

    ``m`` is ``mass_scale``, ``s`` is ``switch`` (zero if None), ``y(0) = 1``, and
    ``z(0) = 0`` is an inconsistent guess, so the algebraic sensitivities at t0
    must be computed by the solver.
    """
    model = pybamm.BaseModel()
    y = pybamm.Variable("y")
    z = pybamm.Variable("z")
    a = pybamm.InputParameter("a")
    b = pybamm.InputParameter("b")
    residual = z - b * y
    if switch is not None:
        residual = residual - pybamm.InputParameter("c") * switch
    model.rhs = {y: -a * y + z}
    model.algebraic = {z: residual}
    model.initial_conditions = {y: 1, z: 0}
    model.variables = {"y": y, "z": z, "2z": 2 * z}
    pybamm.Discretisation().process_model(model)
    if mass_scale != 1:
        model.mass_matrix = pybamm.Matrix(mass_scale * model.mass_matrix.entries)
    return model


def _coupled_dae_solution(t, a, b, c=0.0, mass_scale=1.0, t0=0.0):
    """Closed-form ``(y, z)`` of :func:`_coupled_dae` with ``s(t) = [t > 0.5]``,
    from ``y(t0) = 1`` with ``t0 <= 0.5``."""
    rate = (b - a) / mass_scale
    y_half = np.exp(rate * (0.5 - t0))
    after = t > 0.5
    shift = np.where(after, t - 0.5, 0.0)
    y = np.where(
        after,
        y_half * np.exp(rate * shift)
        + c / mass_scale / rate * (np.exp(rate * shift) - 1),
        np.exp(rate * (t - t0)),
    )
    return {"y": y, "z": b * y + c * after}


def _closed_form_sensitivities(closed_form, t, inputs, step=1e-6):
    """Central differences of a closed-form solution, ``{(name, input): ...}``."""
    sensitivities = {}
    for name in inputs:
        plus = dict(inputs, **{name: inputs[name] + step})
        minus = dict(inputs, **{name: inputs[name] - step})
        values_plus = closed_form(t, **plus)
        values_minus = closed_form(t, **minus)
        for variable in values_plus:
            sensitivities[variable, name] = (
                values_plus[variable] - values_minus[variable]
            ) / (2 * step)
    return sensitivities


class TestIDAKLUSensitivityInitialConditions:
    inputs = {"a": 2.0, "b": 0.5, "c": 1.0}

    def _assert_matches(self, solution, closed_form, inputs, scales=None):
        """Assert the states and their sensitivities at every stored time."""
        scales = scales or {}
        t = solution.t
        exact = closed_form(t, **inputs)
        exact_sensitivities = _closed_form_sensitivities(closed_form, t, inputs)
        for variable, values in exact.items():
            name, scale = scales.get(variable, (variable, 1))
            np.testing.assert_allclose(
                solution[name](t), scale * values, rtol=1e-7, atol=1e-8
            )
            for parameter in inputs:
                np.testing.assert_allclose(
                    np.ravel(solution[name].sensitivities[parameter]),
                    scale * exact_sensitivities[variable, parameter],
                    rtol=1e-6,
                    atol=1e-7,
                    err_msg=f"d{name}/d{parameter}",
                )

    @pytest.mark.parametrize(
        ("mass_scale", "options", "output_variables"),
        [
            (1.0, {}, []),
            (1.0, {}, ["2z"]),
            (1.0, {"calc_ic": False}, []),
            (1.0, {"newton_mode": "full"}, []),
            (1.0, {"hermite_interpolation": False}, []),
            (10.0, {}, []),
        ],
    )
    def test_sensitivities_across_a_discontinuity(
        self, mass_scale, options, output_variables
    ):
        # z(0) = 0 is inconsistent, and t > 0.5 adds a t_eval point a float after it
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10, atol=1e-12, options=options, output_variables=output_variables
        )
        solution = solver.solve(
            _coupled_dae(mass_scale, switch=pybamm.t > 0.5),
            [0, 1],
            inputs=self.inputs,
            calculate_sensitivities=True,
        )

        assert np.nextafter(0.5, 1) in solution.t

        def closed_form(t, a, b, c):
            values = _coupled_dae_solution(t, a, b, c, mass_scale=mass_scale)
            return {"z": values["z"]} if output_variables else values

        scales = {"z": ("2z", 2)} if output_variables else None
        self._assert_matches(solution, closed_form, self.inputs, scales=scales)
        if output_variables:
            # The full initial sensitivities, dz/db = y(0) = 1
            np.testing.assert_allclose(
                solution._y0_sensitivities["b"].ravel(), [0, 1], atol=1e-10
            )

    def test_three_points_around_a_discontinuity(self):
        # t >= 0.5 adds a t_eval point a float before 0.5, and t > 0.5 one after
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
        solution = solver.solve(
            _coupled_dae(switch=(pybamm.t > 0.5) * (pybamm.t >= 0.5)),
            [0, 1],
            inputs=self.inputs,
            calculate_sensitivities=True,
        )

        np.testing.assert_array_equal(
            solution.t[np.abs(solution.t - 0.5) < 1e-15],
            [np.nextafter(0.5, 0), 0.5, np.nextafter(0.5, 1)],
        )
        self._assert_matches(solution, _coupled_dae_solution, self.inputs)

    @pytest.mark.parametrize("output_variables", [[], ["2z"]])
    def test_start_at_a_discontinuity(self, output_variables):
        # As for a step that starts at the switch, t_eval[1] is a float after t0
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10, atol=1e-12, output_variables=output_variables
        )
        solution = solver.solve(
            _coupled_dae(switch=pybamm.t > 0.5),
            [0.5, 1],
            inputs=self.inputs,
            calculate_sensitivities=True,
        )

        np.testing.assert_array_equal(solution.t[:2], [0.5, np.nextafter(0.5, 1)])

        def closed_form(t, a, b, c):
            values = _coupled_dae_solution(t, a, b, c, t0=0.5)
            return {"z": values["z"]} if output_variables else values

        scales = {"z": ("2z", 2)} if output_variables else None
        self._assert_matches(solution, closed_form, self.inputs, scales=scales)

    def test_end_just_after_a_discontinuity(self):
        # The last t_eval point is the one a float after the switch
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
        solution = solver.solve(
            _coupled_dae(switch=pybamm.t > 0.5),
            [0, np.nextafter(0.5, 1)],
            inputs=self.inputs,
            calculate_sensitivities=True,
        )

        np.testing.assert_array_equal(solution.t[-2:], [0.5, np.nextafter(0.5, 1)])
        self._assert_matches(solution, _coupled_dae_solution, self.inputs)

    @pytest.mark.parametrize(
        "t_end", [1.0, np.nextafter(0.5, 1)], ids=["steps", "jump"]
    )
    def test_init_all_y_ic_sensitivities_ignore_the_previous_solve(self, t_end):
        # IDAS's staggered IDA_Y_INIT reads ypS from workspace that the last step,
        # or the restart a float after a jump, leaves behind
        model = _coupled_dae(10.0, switch=pybamm.t > 0.5)
        solver = pybamm.IDAKLUSolver(
            rtol=1e-8, atol=1e-10, options={"init_all_y_ic": True}
        )
        first, second = (
            solver.solve(
                model,
                [0, t_end],
                inputs=self.inputs,
                calculate_sensitivities=True,
            )
            for _ in range(2)
        )

        for parameter in self.inputs:
            np.testing.assert_allclose(
                second["y"].sensitivities[parameter],
                first["y"].sensitivities[parameter],
                rtol=1e-10,
                atol=1e-12,
                err_msg=parameter,
            )

    def test_interpolation_times_around_a_discontinuity(self):
        right = np.nextafter(0.5, 1)
        t_interp = np.array([0, 0.25, 0.5, right, 0.75, 1])
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
        solution = solver.solve(
            _coupled_dae(switch=pybamm.t > 0.5),
            [0, 1],
            inputs=self.inputs,
            calculate_sensitivities=True,
            t_interp=t_interp,
        )

        np.testing.assert_array_equal(solution.t, t_interp)
        self._assert_matches(solution, _coupled_dae_solution, self.inputs)

    def test_interpolation_just_after_a_discontinuity(self):
        solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
        solution = solver.solve(
            _coupled_dae(switch=pybamm.t > 0.5),
            [0, 1],
            inputs=self.inputs,
            calculate_sensitivities=True,
        )

        # Midpoints of the first steps after the restart, whose start is t_R
        first_after = np.flatnonzero(solution.t > 0.5)[0]
        stored = solution.t[first_after : first_after + 4]
        t = (stored[:-1] + stored[1:]) / 2
        np.testing.assert_allclose(
            solution["z"](t),
            _coupled_dae_solution(t, **self.inputs)["z"],
            rtol=1e-7,
            atol=1e-8,
        )

    def test_singular_algebraic_jacobian_at_a_breakpoint(self, caplog):
        # z is undetermined at t = 0.5 only, which the steps after it resolve
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        z = pybamm.Variable("z")
        model.rhs = {y: -y}
        model.algebraic = {z: (pybamm.t - 0.5) * (z - pybamm.InputParameter("b") * y)}
        model.initial_conditions = {y: 1, z: 1}
        model.variables = {"z": z}
        pybamm.Discretisation().process_model(model)
        # Tighter tolerances fail before t = 0.5, with or without sensitivities
        solver = pybamm.IDAKLUSolver(
            rtol=1e-6, atol=1e-6, options={"silence_sundials_errors": True}
        )
        t_eval = np.array([0, 0.25, 0.5, 0.75, 1])

        def solve():
            caplog.clear()
            with caplog.at_level(logging.DEBUG, logger=pybamm.logger.name):
                solution = solver.solve(
                    model, t_eval, inputs={"b": 1.0}, calculate_sensitivities=True
                )
            failures = [m for m in caplog.messages if "consistent sensitivities" in m]
            return solution, failures

        solution, failures = solve()
        assert solution.termination == "final time"
        t = np.array([0.75, 1])
        np.testing.assert_allclose(
            solution["z"].sensitivities["b"][np.isin(solution.t, t)].ravel(),
            np.exp(-t),
            rtol=1e-4,
        )
        # The singular factorisation leaves the next solve's sub-block working
        assert len(failures) == 1
        assert solve()[1] == failures


_CCCV = [
    "Discharge at 1C until 3.0 V",
    "Rest for 10 minutes",
    "Charge at 1C until 4.1 V",
    "Hold at 4.1 V until C/50",
]


def _particles_eliminated():
    P = pybamm.preconditioners
    return {
        "Negative particle concentration [mol.m-3]": P.LU(stage=0),
        "Positive particle concentration [mol.m-3]": P.LU(stage=0),
    }


@functools.cache
def _cccv_reference():
    experiment = pybamm.Experiment(_CCCV)
    return pybamm.Simulation(pybamm.lithium_ion.DFN(), experiment=experiment).solve()


def _assert_cccv_matches(options, preconditioner, atol):
    reference = _cccv_reference()
    solver = pybamm.IDAKLUSolver(options=options)
    solution = pybamm.Simulation(
        pybamm.lithium_ion.DFN(),
        experiment=pybamm.Experiment(_CCCV),
        solver=solver,
        preconditioner=preconditioner,
    ).solve()
    assert len(solution.cycles) == len(_CCCV)
    # The C/50 end of the hold is sensitive to the step history
    np.testing.assert_allclose(solution.t[-1], reference.t[-1], rtol=5e-3)
    # Away from the steep end of discharge, which moves with the step history
    times = np.concatenate(
        [np.linspace(0, 3000, 40), np.linspace(4500, reference.t[-1] - 100, 40)]
    )
    np.testing.assert_allclose(
        solution["Voltage [V]"](times),
        reference["Voltage [V]"](times),
        rtol=0,
        atol=atol,
    )


class TestIDAKLUBlockPreconditioner:
    @pytest.mark.parametrize(
        "linear_solver",
        [
            "SUNLinSol_SPGMR",
            "SUNLinSol_SPFGMR",
            "SUNLinSol_SPBCGS",
            "SUNLinSol_SPTFQMR",
        ],
    )
    def test_dfn_matches_klu(self, linear_solver):
        t_eval = [0, 3600]
        times = np.linspace(0, 3600, 50)
        reference = pybamm.Simulation(pybamm.lithium_ion.DFN()).solve(t_eval)
        solver = pybamm.IDAKLUSolver(
            options={"linear_solver": linear_solver, "preconditioner": "block"}
        )
        solution = pybamm.Simulation(
            pybamm.lithium_ion.DFN(),
            solver=solver,
            preconditioner=_particles_eliminated(),
        ).solve(t_eval)
        np.testing.assert_allclose(
            solution["Voltage [V]"](times),
            reference["Voltage [V]"](times),
            rtol=0,
            atol=1e-3,
        )

    @pytest.mark.parametrize(
        "preconditioner",
        [
            {},
            _particles_eliminated(),
            {
                **_particles_eliminated(),
                "Electrolyte potential [V]": pybamm.preconditioners.ILU(fill=1),
            },
        ],
    )
    def test_cccv(self, preconditioner):
        _assert_cccv_matches(
            {"linear_solver": "SUNLinSol_SPGMR", "preconditioner": "block"},
            preconditioner,
            atol=2e-3,
        )

    def test_inputs_change_between_solves(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.update({"Electrode height [m]": "[input]"})
        times = np.linspace(0, 3600, 50)
        default = pybamm.Simulation(
            pybamm.lithium_ion.DFN(), parameter_values=parameter_values
        )
        block = pybamm.Simulation(
            pybamm.lithium_ion.DFN(),
            parameter_values=parameter_values,
            solver=pybamm.IDAKLUSolver(
                options={"linear_solver": "SUNLinSol_SPGMR", "preconditioner": "block"}
            ),
            preconditioner=_particles_eliminated(),
        )
        for height in [0.065, 0.08]:
            inputs = {"Electrode height [m]": height}
            reference = default.solve([0, 3600], inputs=inputs)
            solution = block.solve([0, 3600], inputs=inputs)
            np.testing.assert_allclose(
                solution["Voltage [V]"](times),
                reference["Voltage [V]"](times),
                rtol=0,
                atol=1e-3,
            )

    def test_sensitivities(self):
        model = _small_dae()
        t_eval = np.linspace(0, 2, 5)
        inputs = {"a": 0.5}
        reference = pybamm.IDAKLUSolver().solve(
            model, t_eval, inputs=inputs, calculate_sensitivities=True
        )
        solution = pybamm.IDAKLUSolver(
            options={"linear_solver": "SUNLinSol_SPGMR", "preconditioner": "block"}
        ).solve(model, t_eval, inputs=inputs, calculate_sensitivities=True)
        for name in ["u", "v"]:
            np.testing.assert_allclose(
                solution[name](t_eval), reference[name](t_eval), rtol=1e-3
            )
            np.testing.assert_allclose(
                solution[name].sensitivities["a"],
                reference[name].sensitivities["a"],
                rtol=1e-2,
                atol=1e-6,
            )


class TestIDAKLUBlockLinearSolver:
    @pytest.mark.parametrize(
        "preconditioner",
        [
            {},
            _particles_eliminated(),
            {
                "Negative particle concentration [mol.m-3]": (
                    pybamm.preconditioners.LU(stage=0)
                ),
                "Positive particle concentration [mol.m-3]": (
                    pybamm.preconditioners.LU(stage=1)
                ),
            },
        ],
    )
    def test_cccv(self, preconditioner):
        _assert_cccv_matches({"linear_solver": "block"}, preconditioner, atol=1e-3)

    def test_needs_a_compiled_preconditioner(self):
        model = _small_dae()
        model.preconditioner = None
        solver = pybamm.IDAKLUSolver(
            options={"linear_solver": "SUNLinSol_SPGMR", "preconditioner": "block"}
        )
        with pytest.raises(pybamm.SolverError, match=r"no compiled preconditioner"):
            solver.solve(model, [0, 1], inputs={"a": 0.5})

    def test_needs_exact_preconditioner(self):
        sim = pybamm.Simulation(
            pybamm.lithium_ion.DFN(),
            solver=pybamm.IDAKLUSolver(options={"linear_solver": "block"}),
            preconditioner={"Electrolyte potential [V]": pybamm.preconditioners.ILU()},
        )
        with pytest.raises(pybamm.SolverError, match=r"must be exact"):
            sim.solve([0, 10])

    def test_sensitivities(self):
        model = _small_dae()
        t_eval = np.linspace(0, 2, 5)
        inputs = {"a": 0.5}
        reference = pybamm.IDAKLUSolver().solve(
            model, t_eval, inputs=inputs, calculate_sensitivities=True
        )
        solution = pybamm.IDAKLUSolver(options={"linear_solver": "block"}).solve(
            model, t_eval, inputs=inputs, calculate_sensitivities=True
        )
        np.testing.assert_allclose(
            solution["u"].sensitivities["a"],
            reference["u"].sensitivities["a"],
            rtol=1e-6,
            atol=1e-10,
        )

    def test_needs_sparse_jacobian(self):
        with pytest.raises(pybamm.SolverError, match=r"needs jacobian='sparse'"):
            pybamm.IDAKLUSolver(options={"linear_solver": "block", "jacobian": "dense"})


@pytest.mark.usefixtures("model_format")
class TestIDAKLUBlockModelFormats:
    @pytest.mark.parametrize(
        "options",
        [
            {"linear_solver": "block"},
            {"linear_solver": "SUNLinSol_SPGMR", "preconditioner": "block"},
        ],
    )
    def test_dfn_matches_klu(self, options):
        times = np.linspace(0, 3600, 50)
        reference = pybamm.Simulation(pybamm.lithium_ion.DFN()).solve([0, 3600])
        solution = pybamm.Simulation(
            pybamm.lithium_ion.DFN(),
            solver=pybamm.IDAKLUSolver(options=options),
            preconditioner=_particles_eliminated(),
        ).solve([0, 3600])
        np.testing.assert_allclose(
            solution["Voltage [V]"](times),
            reference["Voltage [V]"](times),
            rtol=0,
            atol=1e-3,
        )


@pytest.mark.usefixtures("model_format")
class TestIDAKLUBlockInitialConditions:
    @pytest.mark.parametrize(
        "options",
        [
            {"linear_solver": "block"},
            {"linear_solver": "SUNLinSol_SPGMR", "preconditioner": "block"},
        ],
    )
    def test_reuses_block_solver_in_full_mode(self, options, caplog):
        # The IC Newton solve must run on the full system through the block
        # solver or preconditioner, not a separate algebraic sub-block solver
        model = pybamm.lithium_ion.DFN()
        solver = pybamm.IDAKLUSolver(options=options)
        assert not solver._newton_sub_block
        sim = pybamm.Simulation(model, solver=solver)
        with caplog.at_level(logging.DEBUG, logger="pybamm.logger"):
            pybamm.set_logging_level("DEBUG")
            try:
                sim.solve([0, 10])
            finally:
                pybamm.set_logging_level("WARNING")
        n = sim.built_model.len_rhs_and_alg
        assert f"n_alg = {n}" in caplog.text
        assert "Newton converged" in caplog.text
        assert "Newton FAILED" not in caplog.text


class TestIDAKLUFullNewtonInitialConditions:
    def test_direct_full_mode_converges(self, caplog):
        # The full-system Newton solves only for the algebraic states, so its
        # differential rows are identity rows
        model = pybamm.lithium_ion.DFN()
        solver = pybamm.IDAKLUSolver(options={"newton_mode": "full"})
        with caplog.at_level(logging.DEBUG, logger="pybamm.logger"):
            pybamm.set_logging_level("DEBUG")
            try:
                pybamm.Simulation(model, solver=solver).solve([0, 10])
            finally:
                pybamm.set_logging_level("WARNING")
        assert "Newton converged" in caplog.text
        assert "Newton FAILED" not in caplog.text

    @pytest.mark.parametrize("jacobian", ["sparse", "matrix-free"])
    def test_iterative_without_preconditioner(self, jacobian):
        # IDA's own state is unset before the first step, so the IC linear
        # solves must not read it
        model = _small_dae()
        t_eval = np.linspace(0, 1, 5)
        reference = pybamm.IDAKLUSolver().solve(model, t_eval, inputs={"a": 0.3})
        solution = pybamm.IDAKLUSolver(
            options={
                "linear_solver": "SUNLinSol_SPGMR",
                "preconditioner": "none",
                "jacobian": jacobian,
                "newton_mode": "full",
            }
        ).solve(model, t_eval, inputs={"a": 0.3})
        for name in ["u", "v"]:
            np.testing.assert_allclose(
                solution[name](t_eval), reference[name](t_eval), rtol=1e-3
            )
