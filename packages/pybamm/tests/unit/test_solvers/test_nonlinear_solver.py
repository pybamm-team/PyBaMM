"""Tests for pybamm.NonlinearSolver (C++ Newton algebraic solver wrapper)."""

import logging
import pickle

import numpy as np
import pytest

import pybamm


class TestNonlinearSolver:
    def test_nonlinear_solver_init(self):
        solver = pybamm.NonlinearSolver(
            atol=1e-8,
            rtol=1e-6,
            step_tol=1e-5,
            max_iter=200,
            max_backtracks=10,
            use_sparse=False,
        )
        assert solver.atol == 1e-8
        assert solver.rtol == 1e-6
        assert solver.step_tol == 1e-5
        assert solver.max_iter == 200
        assert solver.max_backtracks == 10
        assert solver.use_sparse is False
        assert solver._algebraic_solver is True

        solver.tol = 1e-9
        assert solver.tol == 1e-9
        solver.step_tol = 1e-6
        assert solver.step_tol == 1e-6

    def test_an_unknown_option_is_rejected(self):
        with pytest.raises(
            pybamm.SolverError, match=r"Unknown Nonlinear solver option\(s\): compiel"
        ):
            pybamm.NonlinearSolver(options={"compiel": True})
        assert pybamm.NonlinearSolver(options={"compile": True})._options == {
            "compile": True,
            "klu_pivot_tolerance": 0.1,
        }

    def test_simple_root_find(self):
        var = pybamm.Variable("var")
        model = pybamm.BaseModel()
        model.algebraic = {var: var + 2}
        model.initial_conditions = {var: 2}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.NonlinearSolver()
        solution = solver.solve(model, np.linspace(0, 1, 10))
        np.testing.assert_array_almost_equal(solution.all_ys[0], -2, decimal=8)

    def test_solve_with_input(self):
        var = pybamm.Variable("var")
        model = pybamm.BaseModel()
        model.algebraic = {var: var + pybamm.InputParameter("param")}
        model.initial_conditions = {var: 2}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.NonlinearSolver()
        solution = solver.solve(
            model,
            np.linspace(0, 1, 10),
            inputs={"param": 7},
        )
        np.testing.assert_array_almost_equal(solution.all_ys[0], -7, decimal=8)

    def test_model_solver_with_time(self):
        model = pybamm.BaseModel()
        var1 = pybamm.Variable("var1")
        var2 = pybamm.Variable("var2")
        model.algebraic = {var1: var1 - 3 * pybamm.t, var2: 2 * var1 - var2}
        model.initial_conditions = {var1: pybamm.Scalar(1), var2: pybamm.Scalar(4)}
        model.variables = {"var1": var1, "var2": var2}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        t_eval = np.linspace(0, 1)
        solver = pybamm.NonlinearSolver()
        solution = solver.solve(model, t_eval)

        sol = np.vstack((3 * t_eval, 6 * t_eval))
        np.testing.assert_allclose(solution.all_ys[0], sol, rtol=1e-7, atol=1e-6)
        np.testing.assert_allclose(
            solution["var1"].data.flatten(),
            sol[0, :],
            rtol=1e-7,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            solution["var2"].data.flatten(),
            sol[1, :],
            rtol=1e-7,
            atol=1e-6,
        )

    def test_model_solver_with_time_not_changing(self):
        model = pybamm.BaseModel()
        var1 = pybamm.Variable("var1")
        var2 = pybamm.Variable("var2")
        model.algebraic = {var1: var1 - 3, var2: 2 * var1 - var2}
        model.initial_conditions = {var1: pybamm.Scalar(1), var2: pybamm.Scalar(4)}
        model.variables = {"var1": var1, "var2": var2}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        t_eval = np.linspace(0, 1)
        solver = pybamm.NonlinearSolver()
        solution = solver.solve(model, t_eval)

        sol = np.vstack((3 + 0 * t_eval, 6 + 0 * t_eval))
        np.testing.assert_allclose(solution.all_ys[0], sol, rtol=1e-7, atol=1e-6)

    def test_solver_caching(self):
        var = pybamm.Variable("var")
        model = pybamm.BaseModel()
        model.algebraic = {var: var + 2}
        model.initial_conditions = {var: 2}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.NonlinearSolver()
        solver.solve(model, [0])
        cached_solver = model.algebraic_root_solver
        assert cached_solver is not None

        solver.solve(model, [0])
        assert model.algebraic_root_solver is cached_solver

    def test_pickle_round_trip(self):
        var = pybamm.Variable("var")
        model = pybamm.BaseModel()
        model.algebraic = {var: var + 3}
        model.initial_conditions = {var: 0}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.NonlinearSolver()
        sol_pre = solver.solve(model, [0])
        np.testing.assert_array_almost_equal(sol_pre.all_ys[0], -3, decimal=8)
        # Sanity: live C++ solver was built and attached to the model.
        assert model.algebraic_root_solver

        # Pickle the model alongside the solver: BaseSolver caches the
        # model object identity in ``_model_set_up``, so reusing the same
        # solver requires the same (unpickled) model instance. The native
        # Newton solver attached to the model is dropped on pickle and
        # rebuilt lazily on the next solve.
        restored_solver, restored_model = pickle.loads(pickle.dumps((solver, model)))
        assert not restored_model.algebraic_root_solver

        sol_post = restored_solver.solve(restored_model, [0])
        np.testing.assert_array_almost_equal(sol_post.all_ys[0], -3, decimal=8)
        assert restored_model.algebraic_root_solver

    def test_sparse_and_dense_modes(self):
        model_sparse = pybamm.BaseModel()
        var_s = pybamm.Variable("var")
        model_sparse.algebraic = {var_s: var_s - 5}
        model_sparse.initial_conditions = {var_s: 1}
        pybamm.Discretisation().process_model(model_sparse)

        model_dense = pybamm.BaseModel()
        var_d = pybamm.Variable("var")
        model_dense.algebraic = {var_d: var_d - 5}
        model_dense.initial_conditions = {var_d: 1}
        pybamm.Discretisation().process_model(model_dense)

        t_eval = np.linspace(0, 1, 5)
        sol_s = pybamm.NonlinearSolver(use_sparse=True).solve(model_sparse, t_eval)
        sol_d = pybamm.NonlinearSolver(use_sparse=False).solve(model_dense, t_eval)

        np.testing.assert_allclose(sol_s.all_ys[0], sol_d.all_ys[0], atol=1e-10)

    def test_klu_pivot_tolerance(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.algebraic = {var: var**3 - 8}
        model.initial_conditions = {var: 1}
        pybamm.Discretisation().process_model(model)

        t_eval = np.linspace(0, 1, 5)
        solutions = [
            pybamm.NonlinearSolver(options={"klu_pivot_tolerance": value}).solve(
                model, t_eval
            )
            for value in [0.001, 1.0]
        ]
        np.testing.assert_allclose(solutions[0].all_ys[0], 2, rtol=1e-6)
        np.testing.assert_allclose(
            solutions[1].all_ys[0], solutions[0].all_ys[0], rtol=1e-10
        )

        with pytest.raises(pybamm.SolverError, match="klu_pivot_tolerance"):
            pybamm.NonlinearSolver(options={"klu_pivot_tolerance": 2.0})

    def test_matches_casadi_algebraic_solver(self):
        from pybamm.models.full_battery_models.lithium_ion.electrode_soh import (
            _ElectrodeSOH,
        )

        li_param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Chen2020")

        esoh_model = _ElectrodeSOH(param=li_param)
        parameter_values.process_model(esoh_model)

        Q_n = parameter_values.evaluate(li_param.n.Q_init)
        Q_p = parameter_values.evaluate(li_param.p.Q_init)
        Q_Li = parameter_values.evaluate(li_param.Q_Li_particles_init)
        inputs = {"Q_Li": Q_Li, "Q_n": Q_n, "Q_p": Q_p}

        sol_newton = pybamm.NonlinearSolver(atol=1e-10, step_tol=0).solve(
            esoh_model,
            [0],
            inputs=inputs,
        )

        model2 = _ElectrodeSOH(param=li_param)
        parameter_values.process_model(model2)
        sol_casadi = pybamm.CasadiAlgebraicSolver(tol=1e-10).solve(
            model2,
            [0],
            inputs=inputs,
        )

        np.testing.assert_allclose(
            sol_newton.all_ys[0], sol_casadi.all_ys[0], rtol=1e-3, atol=1e-5
        )

    def test_used_in_composite_solver(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.algebraic = {var: var - 7}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        model.variables = {"var": var}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        composite = pybamm.CompositeSolver(
            [
                pybamm.NonlinearSolver(),
                pybamm.CasadiAlgebraicSolver(),
            ]
        )
        solution = composite.solve(model)
        np.testing.assert_allclose(solution.all_ys[0], 7, rtol=1e-6)

    def test_convergence_failure_raises(self):
        var = pybamm.Variable("var")
        model = pybamm.BaseModel()
        model.algebraic = {var: var**2 + 1}
        model.initial_conditions = {var: 2}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.NonlinearSolver(max_iter=50)
        with pytest.raises(pybamm.SolverError, match="Could not find acceptable"):
            solver.solve(model, [0])

    def test_a_failed_solve_returns_the_last_iterate(self):
        # sqrt(var) is NaN at the guess, so the Newton stops there
        var = pybamm.Variable("var")
        model = pybamm.BaseModel()
        model.algebraic = {var: pybamm.sqrt(var) - 0.1}
        model.initial_conditions = {var: -1}
        model.variables = {"var": var}
        pybamm.Discretisation().process_model(model)

        with pytest.warns(pybamm.SolverWarning, match="did not converge"):
            warned = pybamm.NonlinearSolver(on_failure="warn").solve(model, [0])
        ignored = pybamm.NonlinearSolver(on_failure="ignore").solve(model, [0])

        for solution in (warned, ignored):
            np.testing.assert_array_equal(solution["var"](0.0), -1.0)

    def test_debug_log_reports_newton_iterations(self, caplog):
        var = pybamm.Variable("var")
        model = pybamm.BaseModel()
        model.algebraic = {var: var**3 - 2}
        model.initial_conditions = {var: 1}

        disc = pybamm.Discretisation()
        disc.process_model(model)

        solver = pybamm.NonlinearSolver()
        with caplog.at_level(logging.DEBUG, logger=pybamm.logger.name):
            solver.solve(model, [0])

        messages = [m.strip() for m in caplog.messages]
        assert any(m.startswith("Newton solve at t =") for m in messages)
        assert any(m.startswith("Newton iter") for m in messages)
        assert any(m.startswith("Newton converged") for m in messages)
