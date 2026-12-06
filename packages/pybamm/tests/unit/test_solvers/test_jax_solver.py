import subprocess
import sys
import textwrap

import numpy as np
import pytest

import pybamm
from tests import get_mesh_for_testing

if pybamm.has_jax():
    import jax


@pytest.mark.skipif(not pybamm.has_jax(), reason="jax or jaxlib is not installed")
class TestJaxSolver:
    def test_model_solver(self):
        # Create model
        model = pybamm.BaseModel()
        model.convert_to_format = "jax"
        domain = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=domain)
        model.rhs = {var: 0.1 * var}
        model.initial_conditions = {var: 1.0}
        # No need to set parameters; can use base discretisation (no spatial operators)

        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        for method in ["RK45", "BDF"]:
            # Solve
            solver = pybamm.JaxSolver(method=method, rtol=1e-8, atol=1e-8)
            t_eval = np.linspace(0, 1, 80)
            solution = solver.solve(model, t_eval)
            np.testing.assert_array_equal(solution.t, t_eval)
            np.testing.assert_allclose(
                solution.all_ys[0][0], np.exp(0.1 * solution.t), rtol=1e-6, atol=1e-6
            )

            # Test time
            assert solution.total_time == solution.solve_time + solution.set_up_time
            assert solution.termination == "final time"

            second_solution = solver.solve(model, t_eval)

            np.testing.assert_array_equal(second_solution.all_ys[0], solution.all_ys[0])

    def test_semi_explicit_model(self):
        # Create model
        model = pybamm.BaseModel()
        model.convert_to_format = "jax"
        domain = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=domain)
        var2 = pybamm.Variable("var2", domain=domain)
        model.rhs = {var: 0.1 * var}
        model.algebraic = {var2: var2 - 2.0 * var}
        # give inconsistent initial conditions, should calculate correct ones
        model.initial_conditions = {var: 1.0, var2: 1.0}
        # No need to set parameters; can use base discretisation (no spatial operators)

        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        # Solve
        solver = pybamm.JaxSolver(method="BDF", rtol=1e-8, atol=1e-8)
        t_eval = np.linspace(0, 1, 80)
        solution = solver.solve(model, t_eval)
        np.testing.assert_array_equal(solution.t, t_eval)
        soln = np.exp(0.1 * solution.t)
        np.testing.assert_allclose(solution.all_ys[0][0], soln, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(
            solution.all_ys[0][-1], 2 * soln, rtol=1e-7, atol=1e-7
        )

        # Test time
        assert solution.total_time == solution.solve_time + solution.set_up_time
        assert solution.termination == "final time"

        second_solution = solver.solve(model, t_eval)
        np.testing.assert_array_equal(second_solution.all_ys[0], solution.all_ys[0])

    def test_solver_sensitivities(self):
        # Create model
        model = pybamm.BaseModel()
        model.convert_to_format = "jax"
        domain = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=domain)
        model.rhs = {var: -pybamm.InputParameter("rate") * var}
        model.initial_conditions = {var: 1.0}
        # No need to set parameters; can use base discretisation (no spatial operators)

        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        for method in ["RK45", "BDF"]:
            # Solve
            solver = pybamm.JaxSolver(method=method, rtol=1e-8, atol=1e-8)
            t_eval = np.linspace(0, 1, 80)

            h = 0.0001
            rate = 0.1

            # need to solve the model once to get it set up by the base solver
            solver.solve(model, t_eval, inputs={"rate": rate})
            solve = solver.get_solve(model, t_eval)

            # create a dummy "model" where we calculate the sum of the time series
            def solve_model(rate, solve=solve):
                return jax.numpy.sum(solve(model.y0, {"rate": rate}))

            # check answers with finite difference
            eval_plus = solve_model(rate + h)
            eval_neg = solve_model(rate - h)
            grad_num = (eval_plus - eval_neg) / (2 * h)

            grad_solve = jax.jit(jax.grad(solve_model))
            grad = grad_solve(rate)

            np.testing.assert_allclose(grad, grad_num, rtol=0, atol=0.1)

    def test_solver_only_works_with_jax(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: -pybamm.sqrt(var)}
        model.initial_conditions = {var: 1}
        # No need to set parameters; can use base discretisation (no spatial operators)

        # create discretisation
        disc = pybamm.Discretisation()
        disc.process_model(model)

        t_eval = np.linspace(0, 3, 100)

        for convert_to_format in ["casadi", "python"]:
            model.convert_to_format = convert_to_format

            solver = pybamm.JaxSolver()
            with pytest.raises(RuntimeError, match=r"must be converted to JAX"):
                solver.solve(model, t_eval)

    def test_solver_doesnt_support_events(self):
        # Create model
        model = pybamm.BaseModel()
        model.convert_to_format = "jax"
        domain = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=domain)
        model.rhs = {var: -0.1 * var}
        model.initial_conditions = {var: 1}
        # needs to work with multiple events (to avoid bug where only last event is
        # used)
        model.events = [
            pybamm.Event("var=0.5", pybamm.min(var - 0.5)),
            pybamm.Event("var=-0.5", pybamm.min(var + 0.5)),
        ]
        # No need to set parameters; can use base discretisation (no spatial operators)

        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)
        # Solve
        solver = pybamm.JaxSolver()
        t_eval = np.linspace(0, 10, 100)
        with pytest.raises(RuntimeError, match=r"Terminate events not supported"):
            solver.solve(model, t_eval)

    def test_failed_solve_raises_instead_of_hanging(self):
        # a hang inside compiled code cannot be interrupted, so the solve runs in
        # its own process with a timeout
        script = textwrap.dedent(
            """
            import numpy as np

            import pybamm

            model = pybamm.BaseModel()
            model.convert_to_format = "jax"
            y = pybamm.Variable("y")
            z = pybamm.Variable("z")
            model.rhs = {y: -y}
            # no real z satisfies this after t = 1
            model.algebraic = {z: z**2 - (1 - pybamm.t)}
            model.initial_conditions = {y: 1.0, z: 1.0}
            pybamm.Discretisation().process_model(model)
            pybamm.JaxSolver().solve(model, np.linspace(0, 2, 5))
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert "SolverError: JaxSolver failed for input sets [0]" in result.stderr

    def test_model_solver_with_inputs(self):
        # Create model
        model = pybamm.BaseModel()
        model.convert_to_format = "jax"
        domain = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=domain)
        model.rhs = {var: -pybamm.InputParameter("rate") * var}
        model.initial_conditions = {var: 1}
        # No need to set parameters; can use base discretisation (no spatial
        # operators)

        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)
        # Solve
        solver = pybamm.JaxSolver(rtol=1e-8, atol=1e-8)
        t_eval = np.linspace(0, 5, 80)
        solution = solver.solve(model, t_eval, inputs={"rate": 0.1})

        np.testing.assert_allclose(
            solution.all_ys[0][0], np.exp(-0.1 * solution.t), rtol=1e-6, atol=1e-6
        )

        solution = solver.solve(model, t_eval, inputs={"rate": 0.2})

        np.testing.assert_allclose(
            solution.all_ys[0][0], np.exp(-0.2 * solution.t), rtol=1e-6, atol=1e-6
        )

    def test_get_solve(self):
        # Create model
        model = pybamm.BaseModel()
        model.convert_to_format = "jax"
        domain = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=domain)
        model.rhs = {var: -pybamm.InputParameter("rate") * var}
        model.initial_conditions = {var: 1}
        # No need to set parameters; can use base discretisation (no spatial
        # operators)

        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        # test that another method string gives error
        with pytest.raises(ValueError):
            solver = pybamm.JaxSolver(method="not_real")

        # Solve
        solver = pybamm.JaxSolver(rtol=1e-8, atol=1e-8)
        t_eval = np.linspace(0, 5, 80)

        with pytest.raises(RuntimeError, match=r"Model is not set up for solving"):
            solver.get_solve(model, t_eval)

        solver.solve(model, t_eval, inputs={"rate": 0.1})
        solver = solver.get_solve(model, t_eval)
        y = solver(model.y0, {"rate": 0.1})

        np.testing.assert_allclose(y[0], np.exp(-0.1 * t_eval), rtol=1e-6, atol=1e-6)

        y = solver(model.y0, {"rate": 0.2})
        np.testing.assert_allclose(y[0], np.exp(-0.2 * t_eval), rtol=1e-6, atol=1e-6)

        # Reset solver, test passing `calculate_sensitivities`
        for method in ["RK45", "BDF"]:
            solver = pybamm.JaxSolver(method=method, rtol=1e-8, atol=1e-8)
            solution_sens = solver.solve(
                model, t_eval, inputs={"rate": 0.1}, calculate_sensitivities=True
            )
            assert len(solution_sens.sensitivities) == 0

    def test_model_solver_multiple_inputs_jax_format(self, subtests):
        # Create model
        model = pybamm.BaseModel()
        model.convert_to_format = "jax"
        domain = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=domain)
        model.rhs = {var: -pybamm.InputParameter("rate") * var}
        model.initial_conditions = {var: 1}
        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        solver = pybamm.JaxSolver(rtol=1e-8, atol=1e-8, method="RK45")
        t_eval = np.linspace(0, 10, 100)
        ninputs = 8
        inputs_list = [{"rate": 0.01 * (i + 1)} for i in range(ninputs)]

        solutions = solver.solve(model, t_eval, inputs=inputs_list, nproc=2)
        for i in range(ninputs):
            with subtests.test(i=i):
                solution = solutions[i]
                np.testing.assert_array_equal(solution.t, t_eval)
                np.testing.assert_allclose(
                    solution.all_ys[0][0], np.exp(-0.01 * (i + 1) * solution.t)
                )

    def test_model_solver_multiple_input_params_jax_format(self, subtests):
        # Create model
        model = pybamm.BaseModel()
        model.convert_to_format = "jax"
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        u0 = pybamm.InputParameter("u0")
        v0 = pybamm.InputParameter("v0")
        model.rhs = {u: -u, v: -2 * v}
        model.initial_conditions = {u: u0, v: v0}
        model.variables = {"u": u, "v": v}
        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        solver = pybamm.JaxSolver(rtol=1e-8, atol=1e-8, method="RK45")
        t_eval = np.linspace(0, 10, 100)
        initial_conditions = [{"u0": 3, "v0": 4}, {"u0": 5, "v0": 6}]

        single_solutions = []
        for ic in initial_conditions:
            sol = solver.solve(model, t_eval, inputs=ic)
            single_solutions.append(sol)

        solutions = solver.solve(model, t_eval, inputs=initial_conditions, nproc=2)
        for i, ic in enumerate(initial_conditions):
            with subtests.test(i=i):
                multi_sol = solutions[i]
                np.testing.assert_equal(multi_sol["u"](0), ic["u0"])
                np.testing.assert_equal(multi_sol["v"](0), ic["v0"])

                single_sol = single_solutions[i]
                np.testing.assert_array_equal(single_sol.all_ys[0], multi_sol.all_ys[0])
