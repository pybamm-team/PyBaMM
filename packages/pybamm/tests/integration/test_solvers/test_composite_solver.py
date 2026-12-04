from __future__ import annotations

import pytest

import pybamm


class TestCompositeSolver:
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
