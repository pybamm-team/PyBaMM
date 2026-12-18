"""Tests for pybamm.NonlinearSolver (C++ Newton algebraic solver wrapper)."""

import gc
import logging
import pickle

import numpy as np
import pytest

import pybamm
from pybamm.solvers.nonlinear_solver import _NonlinearSolverSetup
from pybamm.solvers.rust_lowering import RustModelLowering

FORMATS = pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])


def _discretised(model, convert_to_format):
    """Discretise ``model`` in place and set its format."""
    pybamm.Discretisation().process_model(model)
    model.convert_to_format = convert_to_format
    return model


def _root_model(residual, initial, convert_to_format):
    """A discretised model with one algebraic state, ``var``, a root of ``residual``."""
    var = pybamm.Variable("var")
    model = pybamm.BaseModel()
    model.algebraic = {var: residual(var)}
    model.initial_conditions = {var: initial}
    model.variables = {"var": var}
    return _discretised(model, convert_to_format)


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

    @FORMATS
    def test_simple_root_find(self, convert_to_format):
        model = _root_model(lambda var: var + 2, 2, convert_to_format)
        solution = pybamm.NonlinearSolver().solve(model, np.linspace(0, 1, 10))
        np.testing.assert_allclose(solution.all_ys[0], -2, atol=1e-8)

    @FORMATS
    def test_solve_with_input(self, convert_to_format):
        model = _root_model(
            lambda var: var + pybamm.InputParameter("param"), 2, convert_to_format
        )
        solution = pybamm.NonlinearSolver().solve(
            model, np.linspace(0, 1, 10), inputs={"param": 7}
        )
        np.testing.assert_allclose(solution.all_ys[0], -7, atol=1e-8)

    @FORMATS
    def test_model_solver_with_time(self, convert_to_format):
        model = pybamm.BaseModel()
        var1 = pybamm.Variable("var1")
        var2 = pybamm.Variable("var2")
        model.algebraic = {var1: var1 - 3 * pybamm.t, var2: 2 * var1 - var2}
        model.initial_conditions = {var1: pybamm.Scalar(1), var2: pybamm.Scalar(4)}
        model.variables = {"var1": var1, "var2": var2}
        _discretised(model, convert_to_format)

        t_eval = np.linspace(0, 1)
        solution = pybamm.NonlinearSolver().solve(model, t_eval)

        sol = np.vstack((3 * t_eval, 6 * t_eval))
        np.testing.assert_allclose(solution.all_ys[0], sol, rtol=1e-7, atol=1e-6)
        np.testing.assert_allclose(
            solution["var1"](t_eval), sol[0, :], rtol=1e-7, atol=1e-6
        )
        np.testing.assert_allclose(
            solution["var2"](t_eval), sol[1, :], rtol=1e-7, atol=1e-6
        )

    @FORMATS
    def test_model_solver_with_time_not_changing(self, convert_to_format):
        model = pybamm.BaseModel()
        var1 = pybamm.Variable("var1")
        var2 = pybamm.Variable("var2")
        model.algebraic = {var1: var1 - 3, var2: 2 * var1 - var2}
        model.initial_conditions = {var1: pybamm.Scalar(1), var2: pybamm.Scalar(4)}
        model.variables = {"var1": var1, "var2": var2}
        _discretised(model, convert_to_format)

        t_eval = np.linspace(0, 1)
        solution = pybamm.NonlinearSolver().solve(model, t_eval)

        sol = np.vstack((3 + 0 * t_eval, 6 + 0 * t_eval))
        np.testing.assert_allclose(solution.all_ys[0], sol, rtol=1e-7, atol=1e-6)

    @FORMATS
    def test_solver_caching(self, convert_to_format):
        model = _root_model(lambda var: var + 2, 2, convert_to_format)

        solver = pybamm.NonlinearSolver()
        solver.solve(model, [0])
        cached_solver = model.algebraic_root_solver
        assert cached_solver is not None

        solver.solve(model, [0])
        assert model.algebraic_root_solver is cached_solver

    @FORMATS
    def test_pickle_round_trip(self, convert_to_format):
        model = _root_model(lambda var: var + 3, 0, convert_to_format)

        solver = pybamm.NonlinearSolver()
        sol_pre = solver.solve(model, [0])
        np.testing.assert_allclose(sol_pre.all_ys[0], -3, atol=1e-8)
        assert model.algebraic_root_solver

        # BaseSolver keys its set-ups by model identity, so the model travels with
        # the solver; its native Newton solver is dropped and rebuilt on solve
        restored_solver, restored_model = pickle.loads(pickle.dumps((solver, model)))
        assert not restored_model.algebraic_root_solver

        sol_post = restored_solver.solve(restored_model, [0])
        np.testing.assert_allclose(sol_post.all_ys[0], -3, atol=1e-8)
        assert restored_model.algebraic_root_solver

    @FORMATS
    def test_sparse_and_dense_modes(self, convert_to_format):
        t_eval = np.linspace(0, 1, 5)
        solutions = [
            pybamm.NonlinearSolver(use_sparse=use_sparse).solve(
                _root_model(lambda var: var - 5, 1, convert_to_format), t_eval
            )
            for use_sparse in (True, False)
        ]
        np.testing.assert_allclose(
            solutions[0].all_ys[0], solutions[1].all_ys[0], atol=1e-10
        )

    @FORMATS
    def test_klu_pivot_tolerance(self, convert_to_format, monkeypatch):
        nonlinear_solver = pybamm.solvers.nonlinear_solver
        idaklu = nonlinear_solver.idaklu
        received = []

        class RecordingIdaklu:
            def __getattr__(self, name):
                return getattr(idaklu, name)

            def StandaloneNewtonSolver(self, **kwargs):
                received.append(kwargs["klu_pivot_tolerance"])
                return idaklu.StandaloneNewtonSolver(**kwargs)

        monkeypatch.setattr(nonlinear_solver, "idaklu", RecordingIdaklu())
        t_eval = np.linspace(0, 1, 5)
        solutions = [
            pybamm.NonlinearSolver(
                use_sparse=True, options={"klu_pivot_tolerance": value}
            ).solve(_root_model(lambda var: var**3 - 8, 1, convert_to_format), t_eval)
            for value in [0.001, 1.0]
        ]

        np.testing.assert_array_equal(received, [0.001, 1.0])
        np.testing.assert_allclose(solutions[0].all_ys[0], 2, rtol=1e-6)
        np.testing.assert_allclose(
            solutions[1].all_ys[0], solutions[0].all_ys[0], rtol=1e-10
        )

        with pytest.raises(pybamm.SolverError, match="klu_pivot_tolerance"):
            pybamm.NonlinearSolver(options={"klu_pivot_tolerance": 2.0})

    @FORMATS
    def test_matches_casadi_algebraic_solver(self, convert_to_format):
        from pybamm.models.full_battery_models.lithium_ion.electrode_soh import (
            _ElectrodeSOH,
        )

        li_param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Chen2020")

        esoh_model = _ElectrodeSOH(param=li_param)
        parameter_values.process_model(esoh_model)
        esoh_model.convert_to_format = convert_to_format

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
        model2.convert_to_format = "casadi"
        sol_casadi = pybamm.CasadiAlgebraicSolver(tol=1e-10).solve(
            model2,
            [0],
            inputs=inputs,
        )

        np.testing.assert_allclose(
            sol_newton.all_ys[0], sol_casadi.all_ys[0], rtol=1e-3, atol=1e-5
        )

    def test_used_in_composite_solver(self):
        model = _root_model(lambda var: var - 7, pybamm.Scalar(1), "casadi")
        composite = pybamm.CompositeSolver(
            [
                pybamm.NonlinearSolver(),
                pybamm.CasadiAlgebraicSolver(),
            ]
        )
        solution = composite.solve(model)
        np.testing.assert_allclose(solution.all_ys[0], 7, rtol=1e-6)

    @FORMATS
    def test_convergence_failure_raises(self, convert_to_format):
        model = _root_model(lambda var: var**2 + 1, 2, convert_to_format)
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

    @FORMATS
    def test_debug_log_reports_newton_iterations(self, convert_to_format, caplog):
        model = _root_model(lambda var: var**3 - 2, 1, convert_to_format)
        solver = pybamm.NonlinearSolver()
        with caplog.at_level(logging.DEBUG, logger=pybamm.logger.name):
            solver.solve(model, [0])

        messages = [m.strip() for m in caplog.messages]
        assert any(m.startswith("Newton solve at t =") for m in messages)
        assert any(m.startswith("Newton iter") for m in messages)
        assert any(m.startswith("Newton converged") for m in messages)


class TestNonlinearSolverRust:
    """The Rust Newton path: what it refuses, and the evaluator it owns."""

    _NEWTON_OPTIONS = {
        "rtol": 1e-4,
        "step_tol": 1e-4,
        "max_iter": 100,
        "max_backtracks": 5,
        "eps_newt": 0.33,
        "use_sparse": True,
    }

    @staticmethod
    def _input_model(n_vars=1):
        model = pybamm.BaseModel()
        param = pybamm.InputParameter("param")
        for i in range(n_vars):
            var = pybamm.Variable(f"var{i}")
            model.algebraic[var] = var + param
            model.initial_conditions[var] = pybamm.Scalar(2)
        return _discretised(model, "rust")

    @staticmethod
    def _quadratic_model(convert_to_format):
        # Roots at 1 and 2 for a = 3; Newton from 3 converges to 2
        return _root_model(
            lambda var: var**2 - pybamm.InputParameter("a") * var + 2,
            3.0,
            convert_to_format,
        )

    def test_matches_casadi_newton(self):
        y = {
            convert_to_format: pybamm.NonlinearSolver()
            .solve(self._quadratic_model(convert_to_format), [0], inputs={"a": 3.0})
            .all_ys[0]
            for convert_to_format in ("casadi", "rust")
        }
        np.testing.assert_allclose(y["rust"], y["casadi"], rtol=1e-10)
        np.testing.assert_allclose(y["rust"], 2.0, rtol=1e-8)

    def test_compile_option_is_rejected(self):
        model = _root_model(lambda var: var + 2, 2, "rust")
        solver = pybamm.NonlinearSolver(options={"compile": True})
        with pytest.raises(pybamm.SolverError, match=r"CasADi-only"):
            solver.solve(model, np.linspace(0, 1, 5))

    def test_sensitivity_extended_states_are_rejected(self):
        model = self._input_model()
        # A sensitivity-extended state block reaches the root solver as a longer y0
        model.y0_list = [np.zeros(model.len_rhs_and_alg + 1)]

        solver = pybamm.NonlinearSolver()
        with pytest.raises(pybamm.SolverError, match=r"sensitivity-extended"):
            solver._set_up_root_solver_rust(model, {"param": 7.0})

    @pytest.mark.parametrize(
        ("y0_alg", "p_vec", "match"),
        [
            ([2.0], [], r"\[y_diff; inputs\] of length 1 but got 0"),
            ([2.0], [7.0, 1.0], r"\[y_diff; inputs\] of length 1 but got 2"),
            ([2.0, 2.0], [7.0], r"y0_alg of length 1 but got 2"),
        ],
    )
    def test_buffers_of_another_length_are_rejected(self, y0_alg, p_vec, match):
        # C++ reads both at the set-up lengths, so a short one would be overrun
        setup = pybamm.NonlinearSolver()._set_up_root_solver_rust(
            self._input_model(), {"param": 7.0}
        )
        with pytest.raises(pybamm.SolverError, match=match):
            setup.solve_batch(np.zeros(1), np.array(y0_alg), np.array(p_vec))
        success, y = setup.solve_batch(np.zeros(1), np.array([2.0]), np.array([7.0]))
        assert success
        np.testing.assert_allclose(y, -7.0)

    def test_a_rust_model_of_another_size_is_rejected(self, monkeypatch):
        other = RustModelLowering.of(
            self._input_model(n_vars=2), {"param": 7.0}
        ).compile_model()
        monkeypatch.setattr(
            RustModelLowering, "compile_model", lambda lowering, **kwargs: other
        )

        solver = pybamm.NonlinearSolver()
        with pytest.raises(
            pybamm.SolverError, match=r"has 2 states, 2 of them algebraic.*1 and 1"
        ):
            solver._set_up_root_solver_rust(self._input_model(), {"param": 7.0})

    def test_a_rust_newton_solver_takes_only_atol_s_size_from_python(self):
        # The evaluator gives the block's size and pattern, so atol is all left to check
        from pybammsolvers import idaklu

        lowering = RustModelLowering.of(self._input_model(n_vars=2), {"param": 7.0})
        rust_model = lowering.compile_model()
        # Each solver claims and owns its evaluator, so one cannot serve two
        evaluator = rust_model.evaluator()
        idaklu.StandaloneNewtonSolver(
            rust_evaluator=evaluator, atol=[1e-6] * 2, **self._NEWTON_OPTIONS
        )
        with pytest.raises(ValueError, match=r"already claimed by a solver"):
            idaklu.StandaloneNewtonSolver(
                rust_evaluator=evaluator, atol=[1e-6] * 2, **self._NEWTON_OPTIONS
            )

        with pytest.raises(
            ValueError,
            match=r"atol has length 1 but the Rust model has 2 algebraic states\.",
        ):
            idaklu.StandaloneNewtonSolver(
                rust_evaluator=rust_model.evaluator(),
                atol=[1e-6],
                **self._NEWTON_OPTIONS,
            )

    def test_a_rust_newton_solver_refuses_a_model_without_algebraic_states(self):
        from pybammsolvers import idaklu

        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}
        rust_model = RustModelLowering.of(
            _discretised(model, "rust"), []
        ).compile_model()

        with pytest.raises(ValueError, match=r"has no algebraic block for the Newton"):
            idaklu.StandaloneNewtonSolver(
                rust_evaluator=rust_model.evaluator(), atol=[], **self._NEWTON_OPTIONS
            )

    def test_a_rust_newton_solver_refuses_a_bare_address(self):
        from pybammsolvers import idaklu

        with pytest.raises(
            ValueError, match=r"expected a 'pybamm\.rust\.evaluator' capsule, got int"
        ):
            idaklu.StandaloneNewtonSolver(
                rust_evaluator=0xDEAD0, atol=[1e-8], **self._NEWTON_OPTIONS
            )

    def test_a_rust_newton_solver_owns_its_evaluator(self):
        setup = pybamm.NonlinearSolver()._set_up_root_solver_rust(
            self._quadratic_model("rust"), {"a": 3.0}
        )
        # Only the C++ solver still holds the evaluator it claimed
        gc.collect()
        success, y = setup.solve_batch(
            np.array([0.0]), np.array([3.0]), np.array([3.0])
        )
        assert success
        np.testing.assert_allclose(y[:, 0], [2.0], rtol=1e-6)

    def test_a_rust_newton_set_up_pickles_to_inert(self):
        # The C++ Newton set-up owns the evaluator it claimed, which cannot travel
        setup = pybamm.NonlinearSolver()._set_up_root_solver_rust(
            self._quadratic_model("rust"), {"a": 3.0}
        )
        assert bool(setup) is True
        restored = pickle.loads(pickle.dumps(setup))
        assert isinstance(restored, _NonlinearSolverSetup)
        assert restored._setup is None
        assert bool(restored) is False

    def test_a_dae_s_algebraic_states_solve_at_its_differential_states(
        self, monkeypatch
    ):
        # Without calc_ic, set-up's Newton solve holds the trailing algebraic state:
        # v - 2u = 0 at u = 1
        set_ups = []
        set_up = pybamm.NonlinearSolver._set_up_root_solver_rust

        def recording_set_up(solver, model, inputs_dict):
            set_ups.append(model.len_rhs)
            return set_up(solver, model, inputs_dict)

        monkeypatch.setattr(
            pybamm.NonlinearSolver, "_set_up_root_solver_rust", recording_set_up
        )
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -v}
        model.algebraic = {v: v - 2 * u}
        model.initial_conditions = {u: 1, v: 5}
        _discretised(model, "rust")

        solution = pybamm.IDAKLUSolver(options={"calc_ic": False}).solve(model, [0, 1])

        assert set_ups == [1]
        np.testing.assert_allclose(solution.all_ys[0][:, 0], [1.0, 2.0], rtol=1e-6)

    def test_a_dae_matches_casadi_newton(self):
        # A Newton solve of the trailing algebraic block, behind the rhs states
        t_eval = np.linspace(0, 1, 20)
        ys = {}
        for convert_to_format in ("casadi", "rust"):
            model = pybamm.BaseModel()
            u = pybamm.Variable("u")
            w = pybamm.Variable("w")
            a = pybamm.InputParameter("a")
            model.rhs = {u: -a * u}
            model.algebraic = {w: w**2 - a * w + 2 * u}
            model.initial_conditions = {u: 1.0, w: 3.0}
            _discretised(model, convert_to_format)
            solver = pybamm.IDAKLUSolver(
                rtol=1e-8, atol=1e-10, root_method="nonlinear_solver"
            )
            solution = solver.solve(model, t_eval, inputs={"a": 3.0}, t_interp=t_eval)
            ys[convert_to_format] = np.hstack(solution.all_ys)
        np.testing.assert_allclose(ys["rust"], ys["casadi"], rtol=1e-6)
