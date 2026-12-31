#
# Tests for the Algebraic Solver class
#

import numpy as np
import pytest
from scipy import optimize
from scipy.sparse import issparse

import pybamm
from tests import get_discretisation_for_testing


class TestAlgebraicSolver:
    def test_algebraic_solver_init(self):
        solver = pybamm.AlgebraicSolver(
            method="hybr", tol=1e-4, extra_options={"maxfev": 100}
        )
        assert solver.method == "hybr"
        assert solver.extra_options == {"xtol": 1e-12, "gtol": 1e-12, "maxfev": 100}
        assert solver.tol == 1e-4

        solver.method = "krylov"
        assert solver.method == "krylov"
        solver.tol = 1e-5
        assert solver.tol == 1e-5

    def test_wrong_solver(self):
        # Create model
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: var}
        model.algebraic = {var: var - 1}

        # test errors
        solver = pybamm.AlgebraicSolver()
        with pytest.raises(
            pybamm.SolverError,
            match=r"Cannot use algebraic solver to solve model with time derivatives",
        ):
            solver.solve(model)

    def test_simple_root_find(self):
        # Simple system: a single algebraic equation
        class Model(pybamm.BaseModel):
            y0_list = [np.array([2])]
            y0S_list = None
            rhs = {}
            jac_algebraic_eval = None
            len_rhs_and_alg = 1

            def __init__(self):
                super().__init__()
                self.convert_to_format = "python"

            def algebraic_eval(self, t, y, inputs):
                return y + 2

        # Try passing extra options to solver
        solver = pybamm.AlgebraicSolver(extra_options={"maxiter": 100})
        model = Model()
        solutions = solver._integrate(model, np.array([0]))
        np.testing.assert_array_equal(solutions[0].all_ys[0], -2)

    def test_root_find_fail(self):
        class Model(pybamm.BaseModel):
            y0_list = [np.array([2])]
            y0S_list = None
            rhs = {}
            jac_algebraic_eval = None
            len_rhs_and_alg = 1

            def __init__(self):
                super().__init__()
                self.convert_to_format = "python"

            def algebraic_eval(self, t, y, inputs):
                # algebraic equation has no real root
                return y**2 + 1

        model = Model()

        solver = pybamm.AlgebraicSolver(method="hybr")
        with pytest.raises(
            pybamm.SolverError,
            match=r"Could not find acceptable solution",
        ):
            solver._integrate(model, np.array([0]))

        solver = pybamm.AlgebraicSolver()
        with pytest.raises(
            pybamm.SolverError,
            match=r"Could not find acceptable solution",
        ):
            solver._integrate(model, np.array([0]))

    @pytest.mark.parametrize(
        "method", ["lm", "lsq", "lsq__dogbox", "lsq__lm", "minimize"]
    )
    @pytest.mark.parametrize("convert_to_format", ["python", "casadi"])
    def test_rejects_nonroot_original_residual(self, method, convert_to_format):
        model = pybamm.BaseModel()
        model.convert_to_format = convert_to_format
        x = pybamm.Variable("x")
        # No real root: the minimum residual is 5e-4, but its square is below tol.
        model.algebraic = {x: x**2 + 0.0005}
        model.initial_conditions = {x: 0.0}
        solver = pybamm.AlgebraicSolver(method=method, tol=1e-6)

        with pytest.raises(pybamm.SolverError, match="maximum solution error"):
            solver.solve(model, [0])

    def test_least_squares_rejects_stationary_nonroot(self):
        model = pybamm.BaseModel()
        x = pybamm.Variable("x")
        # Roots are 0.3 and 0.7; the guess 0.5 has zero derivative, not zero residual.
        model.algebraic = {x: (x - 0.5) ** 2 - 0.04}
        model.initial_conditions = {x: 0.5}

        with pytest.raises(pybamm.SolverError, match="maximum solution error"):
            pybamm.AlgebraicSolver("lsq", tol=1e-6).solve(model, [0])

    @pytest.mark.parametrize("method", ["lm", "lsq", "minimize"])
    def test_checks_every_original_residual(self, method):
        model = pybamm.BaseModel()
        x, y = pybamm.Variable("x"), pybamm.Variable("y")
        # The first equation is solved exactly; only the second has no real root.
        model.algebraic = {x: x - 1, y: y**2 + 0.0005}
        model.initial_conditions = {x: 1.0, y: 0.0}

        with pytest.raises(pybamm.SolverError, match="maximum solution error"):
            pybamm.AlgebraicSolver(method, tol=1e-6).solve(model, [0])

    @pytest.mark.parametrize(
        "offset, constant",
        [
            pytest.param(0, 0.0005, id="rootless"),
            pytest.param(0.5, -0.04, id="stationary-with-real-roots"),
        ],
    )
    def test_least_squares_does_not_repeat_an_unchanged_state(
        self, offset, constant, monkeypatch
    ):
        model = pybamm.BaseModel()
        x = pybamm.Variable("x")
        # Both guesses have zero derivative and a residual above tolerance.
        model.algebraic = {x: (x - offset) ** 2 + constant}
        model.initial_conditions = {x: offset}
        attempts = []
        least_squares = optimize.least_squares

        def record_attempt(*args, **kwargs):
            result = least_squares(*args, **kwargs)
            attempts.append(result)
            return result

        monkeypatch.setattr(optimize, "least_squares", record_attempt)
        with pytest.raises(
            pybamm.SolverError,
            match="Could not find acceptable solution: maximum solution error",
        ) as error:
            pybamm.AlgebraicSolver("lsq").solve(model, [0])

        assert len(attempts) == 1
        assert attempts[0].success
        assert f"SciPy termination: {attempts[0].message}" in str(error.value)

    def test_least_squares_retries_while_the_state_changes(self, monkeypatch):
        equation_scale = 1e-8
        residual_tolerance = 1e-10
        target = 0.75
        model = pybamm.BaseModel()
        x = pybamm.Variable("x", bounds=(0, 1))
        # Scaling makes residual changes tiny despite useful progress in x.
        # A residual below 1e-10 still requires x within 1e-2 of the root.
        model.algebraic = {x: equation_scale * (x - target)}
        model.initial_conditions = {x: 0.5}
        model.variables = {"x": x}
        attempts = []
        least_squares = optimize.least_squares

        def record_attempt(*args, **kwargs):
            result = least_squares(*args, **kwargs)
            attempts.append(result.x.copy())
            return result

        monkeypatch.setattr(optimize, "least_squares", record_attempt)
        # Disable the tiny-gradient stop; two evaluations per attempt force retries.
        solver = pybamm.AlgebraicSolver(
            "lsq",
            tol=residual_tolerance,
            extra_options={"gtol": None, "max_nfev": 2},
        )
        solution = solver.solve(model, [0])

        assert len(attempts) > 1
        state_errors = np.abs(np.asarray(attempts).ravel() - target)
        assert np.all(np.diff(state_errors) < 0)
        assert float(solution["x"](0)) == pytest.approx(
            target, abs=residual_tolerance / equation_scale
        )

    def test_with_jacobian(self):
        A = np.array([[4, 3], [1, -1]])
        b = np.array([0, 7])

        class Model(pybamm.BaseModel):
            y0_list = [np.zeros(2)]
            y0S_list = None
            rhs = {}
            len_rhs_and_alg = 2

            def __init__(self):
                super().__init__()
                self.convert_to_format = "python"

            def algebraic_eval(self, t, y, inputs):
                return A @ y - b

            def jac_algebraic_eval(self, t, y, inputs):
                return A

        model = Model()
        sol = np.array([3, -4])[:, np.newaxis]

        solver = pybamm.AlgebraicSolver()
        solutions = solver._integrate(model, np.array([0]))
        np.testing.assert_allclose(solutions[0].all_ys[0], sol, rtol=1e-7, atol=1e-6)

    def test_model_solver(self):
        # Create model
        model = pybamm.BaseModel()
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        var1 = pybamm.Variable("var1", domain=whole_cell)
        var2 = pybamm.Variable("var2", domain=whole_cell)
        model.algebraic = {var1: var1 - 3, var2: 2 * var1 - var2}
        model.initial_conditions = {var1: pybamm.Scalar(1), var2: pybamm.Scalar(4)}
        model.variables = {"var1": var1, "var2": var2}
        disc = get_discretisation_for_testing()
        disc.process_model(model)

        sol = np.concatenate((np.ones(100) * 3, np.ones(100) * 6))[:, np.newaxis]

        # Solve
        solver = pybamm.AlgebraicSolver()
        solution = solver.solve(model)
        np.testing.assert_array_equal(
            model.get_processed_variable("var1").evaluate(t=None, y=solution.all_ys[0]),
            sol[:100],
        )
        np.testing.assert_array_equal(
            model.get_processed_variable("var2").evaluate(t=None, y=solution.all_ys[0]),
            sol[100:],
        )

        # Test without Jacobian
        model.use_jacobian = False
        solver.models_set_up = set()
        solution_no_jac = solver.solve(model)
        np.testing.assert_array_equal(
            model.get_processed_variable("var1").evaluate(
                t=None, y=solution_no_jac.all_ys[0]
            ),
            sol[:100],
        )
        np.testing.assert_array_equal(
            model.get_processed_variable("var2").evaluate(
                t=None, y=solution_no_jac.all_ys[0]
            ),
            sol[100:],
        )

    def test_model_solver_least_squares(self):
        # Create model
        model = pybamm.BaseModel()
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        var1 = pybamm.Variable("var1", domain=whole_cell)
        var2 = pybamm.Variable("var2", domain=whole_cell)
        model.algebraic = {var1: var1 - 3, var2: 2 * var1 - var2}
        model.initial_conditions = {var1: pybamm.Scalar(1), var2: pybamm.Scalar(4)}
        model.variables = {"var1": var1, "var2": var2}
        disc = get_discretisation_for_testing()
        disc.process_model(model)

        sol = np.concatenate((np.ones(100) * 3, np.ones(100) * 6))[:, np.newaxis]

        # Solve
        solver = pybamm.AlgebraicSolver("lsq")
        solution = solver.solve(model)
        np.testing.assert_allclose(
            model.get_processed_variable("var1").evaluate(t=None, y=solution.all_ys[0]),
            sol[:100],
            rtol=1e-7,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            model.get_processed_variable("var2").evaluate(t=None, y=solution.all_ys[0]),
            sol[100:],
            rtol=1e-7,
            atol=1e-6,
        )

        # Test without jacobian and with a different method
        model.use_jacobian = False
        solver = pybamm.AlgebraicSolver("lsq__trf")
        solution_no_jac = solver.solve(model)
        np.testing.assert_allclose(
            model.get_processed_variable("var1").evaluate(
                t=None, y=solution_no_jac.all_ys[0]
            ),
            sol[:100],
            rtol=1e-7,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            model.get_processed_variable("var2").evaluate(
                t=None, y=solution_no_jac.all_ys[0]
            ),
            sol[100:],
            rtol=1e-7,
            atol=1e-6,
        )

    @pytest.mark.parametrize(
        "stopping, expected_status",
        [pytest.param("gtol", 1, id="gradient"), pytest.param("xtol", 3, id="step")],
    )
    @pytest.mark.parametrize(
        "has_root",
        [pytest.param(True, id="root"), pytest.param(False, id="bounded-nonroot")],
    )
    def test_least_squares_stopping_requires_a_root(
        self, stopping, expected_status, has_root, monkeypatch
    ):
        # x = target is feasible at 0.75, but lies outside the bounds at 2.
        # Either xtol or gtol may stop the optimizer without finding a root.
        target = 0.75 if has_root else 2.0
        model = pybamm.BaseModel()
        x = pybamm.Variable("x", bounds=(0, 1))
        model.algebraic = {x: x - target}
        model.initial_conditions = {x: 0.5}
        model.variables = {"x": x}
        options = {}
        if stopping == "xtol":
            options["gtol"] = None
            if not has_root:
                options["xtol"] = 0.01
        solver = pybamm.AlgebraicSolver("lsq", tol=1e-6, extra_options=options)
        terminations = []
        least_squares = optimize.least_squares

        def record_termination(*args, **kwargs):
            result = least_squares(*args, **kwargs)
            terminations.append(result.status)
            return result

        monkeypatch.setattr(optimize, "least_squares", record_termination)
        if has_root:
            solution = solver.solve(model, [0])
            assert float(solution["x"](0)) == pytest.approx(target, abs=solver.tol)
        else:
            with pytest.raises(pybamm.SolverError, match="maximum solution error"):
                solver.solve(model, [0])
        assert expected_status in terminations

    def test_model_solver_minimize(self):
        # Create model
        model = pybamm.BaseModel()
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        var1 = pybamm.Variable("var1", domain=whole_cell)
        var2 = pybamm.Variable("var2", domain=whole_cell)
        model.algebraic = {var1: var1 - 3, var2: 2 * var1 - var2}
        model.initial_conditions = {var1: pybamm.Scalar(1), var2: pybamm.Scalar(4)}
        model.variables = {"var1": var1, "var2": var2}
        disc = get_discretisation_for_testing()
        disc.process_model(model)

        sol = np.concatenate((np.ones(100) * 3, np.ones(100) * 6))[:, np.newaxis]

        # Solve
        solver = pybamm.AlgebraicSolver("minimize", tol=1e-8)
        solution = solver.solve(model)
        np.testing.assert_allclose(
            model.get_processed_variable("var1").evaluate(t=None, y=solution.all_ys[0]),
            sol[:100],
            rtol=1e-7,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            model.get_processed_variable("var2").evaluate(t=None, y=solution.all_ys[0]),
            sol[100:],
            rtol=1e-7,
            atol=1e-6,
        )

        # Test without jacobian and with a different method
        model.use_jacobian = False
        solver = pybamm.AlgebraicSolver("minimize__BFGS")
        solution_no_jac = solver.solve(model)
        np.testing.assert_allclose(
            model.get_processed_variable("var1").evaluate(
                t=None, y=solution_no_jac.all_ys[0]
            ),
            sol[:100],
            rtol=1e-7,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            model.get_processed_variable("var2").evaluate(
                t=None, y=solution_no_jac.all_ys[0]
            ),
            sol[100:],
            rtol=1e-7,
            atol=1e-6,
        )

    @pytest.mark.parametrize("convert_to_format", ["python", "casadi"])
    def test_minimize_gradient_matches_finite_differences(
        self, convert_to_format, monkeypatch
    ):
        model = pybamm.BaseModel()
        model.convert_to_format = convert_to_format
        var1 = pybamm.Variable("var1")
        var2 = pybamm.Variable("var2")
        model.algebraic = {var1: var1 + 2 * var2 - 3, var2: 3 * var1 - 4 * var2 + 1}
        model.initial_conditions = {var1: pybamm.Scalar(5), var2: pybamm.Scalar(-2)}
        pybamm.Discretisation().process_model(model)

        gradients = []
        minimize = optimize.minimize

        def recording_minimize(fun, x0, jac=None, **kwargs):
            gradients.append((jac(x0), optimize.approx_fprime(x0, fun, 1e-7)))
            return minimize(fun, x0, jac=jac, **kwargs)

        monkeypatch.setattr(optimize, "minimize", recording_minimize)
        pybamm.AlgebraicSolver("minimize", tol=1e-8).solve(model)

        # 2 J^T f at the initial guess, where f = (-2, 24)
        gradient, finite_difference = gradients[0]
        np.testing.assert_allclose(gradient, [140, -200])
        np.testing.assert_allclose(gradient, finite_difference, rtol=1e-5)

    def test_model_solver_least_squares_with_bounds(self):
        # Note: we need a better test case to test this functionality properly
        # Create model
        model = pybamm.BaseModel()
        var1 = pybamm.Variable("var1", bounds=(0, 10))
        model.algebraic = {var1: pybamm.sin(var1) + 1}
        model.initial_conditions = {var1: pybamm.Scalar(3)}
        model.variables = {"var1": var1}

        # Solve
        solver = pybamm.AlgebraicSolver("lsq", tol=1e-5)
        solution = solver.solve(model)
        np.testing.assert_allclose(
            model.get_processed_variable("var1").evaluate(t=None, y=solution.all_ys[0]),
            3 * np.pi / 2,
            rtol=1e-3,
            atol=1e-2,
        )

    def test_model_solver_minimize_with_bounds(self):
        # Note: we need a better test case to test this functionality properly
        # The root at 3*pi/2 is flat and comfortably inside the bounds.
        model = pybamm.BaseModel()
        var1 = pybamm.Variable("var1", bounds=(0, 10))
        model.algebraic = {var1: pybamm.sin(var1) + 1}
        model.initial_conditions = {var1: pybamm.Scalar(3)}
        model.variables = {"var1": var1}

        # Bounds select L-BFGS-B. A tiny squared cost near this flat root must
        # not stop it before the equation meets the requested residual tolerance.
        solver = pybamm.AlgebraicSolver("minimize", tol=1e-8)
        solution = solver.solve(model)
        residual = model.concatenated_algebraic.evaluate(t=0, y=solution.all_ys[0])
        assert np.max(np.abs(residual)) < solver.tol
        np.testing.assert_allclose(
            model.get_processed_variable("var1").evaluate(t=None, y=solution.all_ys[0]),
            3 * np.pi / 2,
            rtol=1e-5,
            atol=1e-4,
        )

    def test_model_solver_with_time(self):
        # Create model
        model = pybamm.BaseModel()
        var1 = pybamm.Variable("var1")
        var2 = pybamm.Variable("var2")
        model.algebraic = {var1: var1 - 3 * pybamm.t, var2: 2 * var1 - var2}
        model.initial_conditions = {var1: pybamm.Scalar(1), var2: pybamm.Scalar(4)}
        model.variables = {"var1": var1, "var2": var2}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        # Solve
        t_eval = np.linspace(0, 1)
        solver = pybamm.AlgebraicSolver()
        solution = solver.solve(model, t_eval)

        sol = np.vstack((3 * t_eval, 6 * t_eval))
        np.testing.assert_array_equal(solution.all_ys[0], sol)
        np.testing.assert_array_equal(
            model.get_processed_variable("var1")
            .evaluate(t=t_eval, y=solution.all_ys[0])
            .flatten(),
            sol[0, :],
        )
        np.testing.assert_array_equal(
            model.get_processed_variable("var2")
            .evaluate(t=t_eval, y=solution.all_ys[0])
            .flatten(),
            sol[1, :],
        )

    @pytest.mark.parametrize(
        ("convert_to_format", "sparse"), [("python", True), ("casadi", False)]
    )
    @pytest.mark.parametrize("method", ["lm", "lsq"])
    @pytest.mark.parametrize("use_jacobian", [True, False])
    def test_time_varying_jacobian(
        self, convert_to_format, sparse, method, use_jacobian, monkeypatch
    ):
        model = pybamm.BaseModel()
        model.convert_to_format = convert_to_format
        model.use_jacobian = use_jacobian
        time = pybamm.t
        x = pybamm.Variable("x")
        y = pybamm.Variable("y")
        a = 1 - 2 * time
        b = 4 * time * (1 - time)
        dx = x - 2 * time
        dy = y + 3 * time
        model.algebraic = {x: a * dx - b * dy, y: b * dx + a * dy}
        model.initial_conditions = {x: pybamm.Scalar(0), y: pybamm.Scalar(0)}
        model.variables = {"x": x, "y": y}

        function_name = "root" if method == "lm" else "least_squares"
        run_optimizer = getattr(optimize, function_name)
        callbacks = []

        def recording_optimizer(fun, x0, *, jac, **kwargs):
            if callable(jac):
                callbacks.append(np.asarray(jac(x0), dtype=float))
            return run_optimizer(fun, x0, jac=jac, **kwargs)

        monkeypatch.setattr(optimize, function_name, recording_optimizer)
        times = np.array([0.0, 0.5, 1.0])
        solution = pybamm.AlgebraicSolver(method=method).solve(model, times)

        if use_jacobian:
            raw_jacobian = model.jac_algebraic_eval(0, np.zeros(2), np.zeros((0, 1)))
            assert issparse(raw_jacobian) == sparse
            expected_matrices = [
                [[1, 0], [0, 1]],
                [[0, -1], [1, 0]],
                [[-1, 0], [0, -1]],
            ]
            np.testing.assert_array_equal(callbacks, expected_matrices)
        else:
            assert model.jac_algebraic_eval is None
            assert callbacks == []
        np.testing.assert_array_equal(solution.all_ts[0], times)
        np.testing.assert_allclose(
            solution.all_ys[0],
            np.stack((2 * times, -3 * times)),
            rtol=0,
            atol=1e-12,
        )

    def test_solve_with_input(self):
        # Simple system: a single algebraic equation
        var = pybamm.Variable("var")
        model = pybamm.BaseModel()
        model.algebraic = {var: var + pybamm.InputParameter("value")}
        model.initial_conditions = {var: 2}

        # create discretisation
        disc = pybamm.Discretisation()
        disc.process_model(model)

        # Solve
        solver = pybamm.AlgebraicSolver()
        solution = solver.solve(model, np.linspace(0, 1, 10), inputs={"value": 7})
        np.testing.assert_array_equal(solution.all_ys[0], -7)
