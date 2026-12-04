import numpy as np
import pytest

import pybamm
from tests import get_mesh_for_testing

if pybamm.has_jax():
    import jax
    import jax.extend

    from pybamm.solvers import jax_bdf_solver


@pytest.mark.skipif(not pybamm.has_jax(), reason="jax or jaxlib is not installed")
class TestJaxBDFSolver:
    def test_solver_(self):  # Trailing _ manipulates the random seed
        # Create model
        model = pybamm.BaseModel()
        model.convert_to_format = "jax"
        domain = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=domain)
        model.rhs = {var: 0.1 * var}
        model.initial_conditions = {var: 1}
        # No need to set parameters; can use base discretisation (no spatial operators)

        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        # Solve
        t_eval = np.linspace(0.0, 1.0, 80)
        y0 = model.concatenated_initial_conditions.evaluate().reshape(-1)
        rhs = pybamm.EvaluatorJax(model.concatenated_rhs)

        def fun(y, t):
            return rhs(t=t, y=y).reshape(-1)

        y = pybamm.jax_bdf_integrate(fun, y0, t_eval, rtol=1e-8, atol=1e-8)

        # test accuracy
        np.testing.assert_allclose(y[:, 0], np.exp(0.1 * t_eval), rtol=1e-6, atol=1e-6)

        y = pybamm.jax_bdf_integrate(fun, y0, t_eval, rtol=1e-8, atol=1e-8)

        # test second run is accurate
        np.testing.assert_allclose(y[:, 0], np.exp(0.1 * t_eval), rtol=1e-6, atol=1e-6)

    def test_mass_matrix(self):
        # Solve
        t_eval = np.linspace(0.0, 1.0, 80)

        def fun(y, t):
            return jax.numpy.stack([0.1 * y[0], y[1] - 2.0 * y[0]])

        mass = jax.numpy.array([[2.0, 0.0], [0.0, 0.0]])

        # give some bad initial conditions, solver should calculate correct ones using
        # this as a guess
        y0 = jax.numpy.array([1.0, 1.5])

        y = pybamm.jax_bdf_integrate(fun, y0, t_eval, mass=mass, rtol=1e-8, atol=1e-8)

        # test accuracy
        soln = np.exp(0.05 * t_eval)
        np.testing.assert_allclose(y[:, 0], soln, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(y[:, 1], 2.0 * soln, rtol=1e-7, atol=1e-7)

        y = pybamm.jax_bdf_integrate(fun, y0, t_eval, mass=mass, rtol=1e-8, atol=1e-8)

        # test second run is accurate
        np.testing.assert_allclose(y[:, 0], np.exp(0.05 * t_eval), rtol=1e-7, atol=1e-7)

    def test_solver_sensitivities(self):
        # Create model
        model = pybamm.BaseModel()
        model.convert_to_format = "jax"
        domain = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=domain)
        model.rhs = {var: -pybamm.InputParameter("rate") * var}
        model.initial_conditions = {var: 1}

        # create discretisation
        mesh = get_mesh_for_testing(xpts=10)
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        # Solve
        t_eval = np.linspace(0, 10, 4)
        y0 = model.concatenated_initial_conditions.evaluate().reshape(-1)
        rhs = pybamm.EvaluatorJax(model.concatenated_rhs)

        def fun(y, t, inputs):
            return rhs(t=t, y=y, inputs=inputs).reshape(-1)

        h = 0.0001
        rate = 0.1

        # create a dummy "model" where we calculate the sum of the time series
        @jax.jit
        def solve_bdf(rate):
            return jax.numpy.sum(
                pybamm.jax_bdf_integrate(
                    fun, y0, t_eval, {"rate": rate}, rtol=1e-9, atol=1e-9
                )
            )

        # check answers with finite difference
        eval_plus = solve_bdf(rate + h)
        eval_neg = solve_bdf(rate - h)
        grad_num = (eval_plus - eval_neg) / (2 * h)

        grad_solve_bdf = jax.jit(jax.grad(solve_bdf))
        grad_bdf = grad_solve_bdf(rate)

        np.testing.assert_allclose(grad_bdf, grad_num, rtol=0, atol=0.001)

    def test_mass_matrix_with_sensitivities(self):
        # Solve
        t_eval = np.linspace(0.0, 1.0, 80)

        def fun(y, t, inputs):
            return jax.numpy.stack([inputs["rate"] * y[0], y[1] - 2.0 * y[0]])

        mass = jax.numpy.array([[2.0, 0.0], [0.0, 0.0]])

        y0 = jax.numpy.array([1.0, 2.0])

        h = 0.0001
        rate = 0.1

        # create a dummy "model" where we calculate the sum of the time series
        @jax.jit
        def solve_bdf(rate):
            return jax.numpy.sum(
                pybamm.jax_bdf_integrate(
                    fun, y0, t_eval, {"rate": rate}, mass=mass, rtol=1e-9, atol=1e-9
                )
            )

        # check answers with finite difference
        eval_plus = solve_bdf(rate + h)
        eval_neg = solve_bdf(rate - h)
        grad_num = (eval_plus - eval_neg) / (2 * h)

        grad_solve_bdf = jax.jit(jax.grad(solve_bdf))
        grad_bdf = grad_solve_bdf(rate)

        np.testing.assert_allclose(grad_bdf, grad_num, rtol=0, atol=0.001)

    def test_solver_with_inputs(self):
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

        # Solve
        t_eval = np.linspace(0, 10, 80)
        y0 = model.concatenated_initial_conditions.evaluate().reshape(-1)
        rhs = pybamm.EvaluatorJax(model.concatenated_rhs)

        def fun(y, t, inputs):
            return rhs(t=t, y=y, inputs=inputs).reshape(-1)

        y = pybamm.jax_bdf_integrate(
            fun, y0, t_eval, {"rate": 0.1}, rtol=1e-9, atol=1e-9
        )

        np.testing.assert_allclose(y[:, 0].reshape(-1), np.exp(-0.1 * t_eval))

    def test_initialisation_far_from_consistent(self):
        def fun(y, t):
            return jax.numpy.stack([-0.1 * y[0], y[1] ** 3 - 8.0 * y[0] ** 3])

        # the consistent value is 2.0; a Jacobian frozen at the guess 1.0 diverges
        y0 = jax.numpy.array([1.0, 1.0])
        mass = np.diag([1.0, 0.0])

        state = jax.jit(
            lambda y: jax_bdf_solver._bdf_init(
                fun, jax.jacfwd(fun), mass, 0.0, y, 0.1, 1e-8, 1e-8
            )
        )(y0)

        np.testing.assert_allclose(state.D[0], [1.0, 2.0], rtol=1e-8)
        assert not state.consistent_y0_failed

    def test_step_loop_has_one_factorisation_site(self):
        # vmap makes a cond with a batched predicate a select that runs both
        # branches, so each factorisation site in the step loop runs every attempt
        def fun(y, t, k):
            return -k * y

        def solve(k):
            return pybamm.jax_bdf_integrate(
                fun, jax.numpy.ones(2), jax.numpy.linspace(0.0, 1.0, 5), k
            )

        def count_lu(jaxpr):
            n = 0
            for eqn in jaxpr.eqns:
                n += eqn.primitive.name == "lu"
                for param in eqn.params.values():
                    for sub in param if isinstance(param, tuple | list) else [param]:
                        if isinstance(sub, jax.extend.core.ClosedJaxpr):
                            n += count_lu(sub.jaxpr)
                        elif isinstance(sub, jax.extend.core.Jaxpr):
                            n += count_lu(sub)
            return n

        jaxpr = jax.make_jaxpr(jax.vmap(solve))(jax.numpy.array([0.5, 1.0]))

        # one in _bdf_init and one in the step loop (an ODE, so no consistent
        # initialisation)
        assert count_lu(jaxpr.jaxpr) == 2
