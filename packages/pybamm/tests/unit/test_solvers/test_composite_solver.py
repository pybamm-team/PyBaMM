#
# Tests for the CompositeSolver class
#

import numpy as np
import pytest

import pybamm


class TestCompositeSolver:
    def test_init(self):
        solver1 = pybamm.AlgebraicSolver()
        solver2 = pybamm.CasadiAlgebraicSolver()
        composite = pybamm.CompositeSolver([solver1, solver2])
        assert composite.sub_solvers == [solver1, solver2]

    def test_init_no_solvers(self):
        with pytest.raises(ValueError, match="No sub_solvers provided"):
            pybamm.CompositeSolver([])

        with pytest.raises(ValueError, match="No sub_solvers provided"):
            pybamm.CompositeSolver(None)

    def test_first_solver_succeeds(self):
        # Create a simple algebraic model
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.algebraic = {var: var - 3}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        model.variables = {"var": var}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        # Both solvers can solve this, first should be used
        solver1 = pybamm.AlgebraicSolver()
        solver2 = pybamm.CasadiAlgebraicSolver()
        composite = pybamm.CompositeSolver([solver1, solver2])

        solution = composite.solve(model)
        np.testing.assert_allclose(solution.all_ys[0], 3, rtol=1e-6)

    def test_fallback_to_second_solver(self):
        # Create a model that the first solver will fail on
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.algebraic = {var: var - 3}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        model.variables = {"var": var}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        # Create a mock solver that always fails
        class FailingSolver(pybamm.BaseSolver):
            def solve(self, *args, **kwargs):
                raise pybamm.SolverError("Intentional failure")

        failing_solver = FailingSolver()
        working_solver = pybamm.CasadiAlgebraicSolver()
        model.convert_to_format = "casadi"
        composite = pybamm.CompositeSolver([failing_solver, working_solver])

        solution = composite.solve(model)
        np.testing.assert_allclose(solution.all_ys[0], 3, rtol=1e-6)

    def test_invalid_least_squares_reaches_composite_fallback(self):
        model = pybamm.BaseModel()
        x = pybamm.Variable("x")
        # Roots are 0.3 and 0.7; the guess 0.5 has zero derivative, not zero residual.
        model.algebraic = {x: (x - 0.5) ** 2 - 0.04}
        model.initial_conditions = {x: 0.5}
        model.variables = {"x": x}

        class RestartedSolver(pybamm.AlgebraicSolver):
            def solve(self, model, *args, **kwargs):
                # Leave the stationary guess so LM can reach the root at 0.3.
                model.set_initial_conditions_from({"x": 0.2})
                return super().solve(model, *args, **kwargs)

        solver = pybamm.CompositeSolver(
            [pybamm.AlgebraicSolver("lsq"), RestartedSolver("lm")]
        )
        solution = solver.solve(model, [0])
        assert float(solution["x"](0)) == pytest.approx(0.3)

    def test_all_solvers_fail(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.algebraic = {var: var - 3}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        model.variables = {"var": var}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        # Create mock solvers that always fail
        class FailingSolver(pybamm.BaseSolver):
            def __init__(self, name):
                self.name = name

            def solve(self, *args, **kwargs):
                raise pybamm.SolverError(f"{self.name} failed")

        solver1 = FailingSolver("Solver1")
        solver2 = FailingSolver("Solver2")
        composite = pybamm.CompositeSolver([solver1, solver2])

        with pytest.raises(
            pybamm.SolverError, match="All sub_solvers failed"
        ) as exc_info:
            composite.solve(model)

        cause = exc_info.value.__cause__
        assert isinstance(cause, ExceptionGroup)
        assert [str(error) for error in cause.exceptions] == [
            "Solver1 failed",
            "Solver2 failed",
        ]
