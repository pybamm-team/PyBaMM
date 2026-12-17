import logging

import numpy as np
import pytest
import scipy.sparse

import pybamm
from tests import get_discretisation_for_testing

casadi = pytest.importorskip("casadi")


class TestCompiledFunctionADContract:
    def _cf(self, n_states=2):
        # f(t, y, a) = [y0*a - y1, y0 + y1*y1] over a 2-state system, 1 input.
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        a = graph.input_parameter("a")
        y0 = graph.state_vector(0, 1)
        y1 = graph.state_vector(1, 2)
        expr = graph.concat([y0 * a - y1, y0 + y1 * y1])
        return graph.compile(expr, name="rhs", n_states=n_states)

    def test_primal_eval(self):
        cf = self._cf()
        out = cf(0.0, np.array([1.5, -2.0]), np.array([3.0]))
        np.testing.assert_allclose(np.asarray(out).ravel(), [6.5, 5.5])

    def test_p_accepts_dict_or_array(self):
        cf = self._cf()
        y = np.array([1.5, -2.0])
        np.testing.assert_allclose(
            np.asarray(cf(0.0, y, np.array([3.0]))).ravel(),
            np.asarray(cf(0.0, y, {"a": 3.0})).ravel(),
        )

    def test_jacobian_y_is_scipy_csc(self):
        cf = self._cf()
        jac = cf.jacobian("y")(0.0, np.array([1.5, -2.0]), np.array([3.0]))
        assert scipy.sparse.issparse(jac)
        np.testing.assert_allclose(jac.toarray(), [[3.0, -1.0], [1.0, -4.0]])

    def test_jvp_matches_jac_matvec(self):
        cf = self._cf()
        y, p, v = np.array([1.5, -2.0]), np.array([3.0]), np.array([0.3, 0.7])
        jv = np.asarray(cf.jvp(0.0, y, p, v)).ravel()
        full = cf.jacobian("y")(0.0, y, p).toarray() @ v
        np.testing.assert_allclose(jv, full)

    def test_jacobian_p_columns(self):
        cf = self._cf()
        # df/da = [y0 = 1.5, 0.0]
        jp = cf.jacobian("p")(0.0, np.array([1.5, -2.0]), np.array([3.0]))
        np.testing.assert_allclose(jp.toarray()[:, 0], [1.5, 0.0])

    def test_rectangular_group_jacobian(self):
        # output_len (1) != n_states (2): the rhs sub-block of a DAE.
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        y0 = graph.state_vector(0, 1)
        y1 = graph.state_vector(1, 2)
        cf = graph.compile(graph.concat([y0 * y1]), name="RHS", n_states=2)
        jac = cf.jacobian("y")(0.0, np.array([1.5, -2.0]), np.empty(0))
        assert jac.shape == (1, 2)
        np.testing.assert_allclose(jac.toarray(), [[-2.0, 1.5]])


class TestTrajectoryFFILooseDtypes:
    """Trajectory time params coerce lists, float32 and non-contiguous slices."""

    def _cf(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        expr = (2 * pybamm.StateVector(slice(0, 1))).to_rust(graph, {})
        return graph.compile(expr, name="f", n_states=1)

    def _named(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        expr = (2 * pybamm.StateVector(slice(0, 1))).to_rust(graph, {})
        return graph.compile_outputs({"double": expr})

    def test_eval_trajectory_hermite_accepts_loose_t_query(self):
        cf = self._cf()
        ts = np.array([0.0, 1.0])
        ys = np.array([[1.0, 2.0]])
        yps = np.array([[1.0, 1.0]])
        query = [0.25, 0.75]
        expected = np.asarray(
            cf.eval_trajectory_hermite(np.array(query), ts, ys, yps, np.array([]))
        )

        as_list = query
        as_float32 = np.array(query, dtype=np.float32)
        # Two elements: a length-1 strided slice is trivially contiguous.
        strided = np.array([0.25, -1.0, 0.75, -1.0])[::2]
        assert not strided.flags["C_CONTIGUOUS"]

        for t_query in (as_list, as_float32, strided):
            out = np.asarray(
                cf.eval_trajectory_hermite(t_query, ts, ys, yps, np.array([]))
            )
            np.testing.assert_allclose(out, expected)

    def test_eval_trajectory_hermite_accepts_loose_ts(self):
        cf = self._cf()
        ys = np.array([[1.0, 2.0]])
        yps = np.array([[1.0, 1.0]])
        tq = np.array([0.5])
        expected = np.asarray(
            cf.eval_trajectory_hermite(tq, np.array([0.0, 1.0]), ys, yps, np.array([]))
        )
        for ts in ([0.0, 1.0], np.array([0.0, 1.0], dtype=np.float32)):
            out = np.asarray(cf.eval_trajectory_hermite(tq, ts, ys, yps, np.array([])))
            np.testing.assert_allclose(out, expected)

    def test_eval_trajectory_accepts_loose_ts(self):
        cf = self._cf()
        y_traj = np.array([[1.0, 2.0, 3.0]])
        p = np.array([])
        expected = np.asarray(cf.eval_trajectory(np.array([0.0, 0.5, 1.0]), y_traj, p))
        for ts in ([0.0, 0.5, 1.0], np.array([0.0, 0.5, 1.0], dtype=np.float32)):
            out = np.asarray(cf.eval_trajectory(ts, y_traj, p))
            np.testing.assert_allclose(out, expected)

    def test_jvp_trajectory_accepts_loose_ts(self):
        cf = self._cf()
        y_traj = np.array([[1.0, 2.0, 3.0]])
        vy_traj = np.array([[0.1, 0.2, 0.3]])
        p = np.array([])
        expected = np.asarray(
            cf.jvp_trajectory(np.array([0.0, 0.5, 1.0]), y_traj, p, vy_traj)
        )
        for ts in ([0.0, 0.5, 1.0], np.array([0.0, 0.5, 1.0], dtype=np.float32)):
            out = np.asarray(cf.jvp_trajectory(ts, y_traj, p, vy_traj))
            np.testing.assert_allclose(out, expected)

    def test_named_outputs_eval_trajectory_accepts_loose_ts(self):
        fn = self._named()
        y_traj = np.array([[1.0, 2.0, 3.0]])
        p = np.array([])
        (expected,) = fn.split(fn.eval_trajectory(np.array([0.0, 0.5, 1.0]), y_traj, p))
        for ts in ([0.0, 0.5, 1.0], np.array([0.0, 0.5, 1.0], dtype=np.float32)):
            (out,) = fn.split(fn.eval_trajectory(ts, y_traj, p))
            np.testing.assert_allclose(np.asarray(out), np.asarray(expected))

    def test_named_outputs_eval_trajectory_hermite_accepts_loose_t_query(self):
        fn = self._named()
        ts = np.array([0.0, 1.0])
        ys = np.array([[1.0, 2.0]])
        yps = np.array([[1.0, 1.0]])
        p = np.array([])
        (expected,) = fn.split(
            fn.eval_trajectory_hermite(np.array([0.5]), ts, ys, yps, p)
        )
        for t_query in ([0.5], np.array([0.5], dtype=np.float32)):
            (out,) = fn.split(fn.eval_trajectory_hermite(t_query, ts, ys, yps, p))
            np.testing.assert_allclose(np.asarray(out), np.asarray(expected))


class TestDenseMatrixToRust:
    def test_dense_matrix_matmul_to_rust(self):
        from pybamm.rust import ExprGraph
        from pybamm.solvers.rust_evaluator import RustEvaluator

        A = np.arange(6.0).reshape(2, 3)
        y = pybamm.StateVector(slice(0, 3))
        expr = pybamm.Matrix(A) @ y
        graph = ExprGraph()
        cf = graph.compile(expr.to_rust(graph, {}), name="f", n_states=3)
        yv = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(
            np.asarray(cf(0.0, yv, np.array([]))).ravel(), A @ yv
        )
        # Jacobian path: d(A @ y)/dy == A.
        ev = RustEvaluator(cf, "jac")
        np.testing.assert_allclose(ev(0.0, yv, np.array([])).toarray(), A)


class TestMatMulLhsValidation:
    def test_matmul_non_constant_lhs_raises_clean_error(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        lhs = graph.state_vector(0, 2)
        rhs = graph.state_vector(0, 2)
        mm = graph.matmul(lhs, rhs)
        with pytest.raises(NotImplementedError, match=r"MatMul left operand"):
            graph.compile(mm, name="f", n_states=2)

    def test_matmul_non_constant_lhs_raises_on_eval_to_array(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        sv = graph.state_vector(0, 2)
        mm = graph.matmul(sv, sv)
        with pytest.raises(NotImplementedError, match=r"MatMul left operand"):
            graph.eval_to_array(mm, 0.0, np.array([1.0, 2.0]), np.array([]), [])


class TestExpressionShapeValidation:
    def test_incompatible_binary_widths_raise_before_evaluation(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        short = graph.state_vector(0, 2)
        long = graph.state_vector(2, 5)
        invalid = short + long

        with pytest.raises(ValueError, match=r"incompatible operand widths 2 and 3"):
            graph.compile(invalid, name="invalid", n_states=5)


class TestRustEvaluatorWrappers:
    def _cf(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        a = graph.input_parameter("a")
        y0 = graph.state_vector(0, 1)
        y1 = graph.state_vector(1, 2)
        expr = graph.concat([y0 * a - y1, y0 + y1 * y1])
        return graph.compile(expr, name="rhs", n_states=2)

    def test_func_returns_column(self):
        from pybamm.solvers.rust_evaluator import RustEvaluator

        cf = self._cf()
        out = RustEvaluator(cf, "func")(0.0, np.array([[1.5], [-2.0]]), np.array([3.0]))
        assert out.shape == (2, 1)
        np.testing.assert_allclose(out.ravel(), [6.5, 5.5])

    def test_jac_returns_scipy_csc(self):
        from pybamm.solvers.rust_evaluator import RustEvaluator

        cf = self._cf()
        jac = RustEvaluator(cf, "jac")(0.0, np.array([1.5, -2.0]), np.array([3.0]))
        assert scipy.sparse.issparse(jac)
        np.testing.assert_allclose(jac.toarray(), [[3.0, -1.0], [1.0, -4.0]])

    def test_rows_select_the_output_rows(self):
        from pybamm.solvers.rust_evaluator import RustEvaluator

        cf = self._cf()
        y, p = np.array([1.5, -2.0]), np.array([3.0])
        rows = slice(1, 2)
        np.testing.assert_allclose(
            RustEvaluator(cf, "func", rows=rows)(0.0, y, p), [[5.5]]
        )
        jac = RustEvaluator(cf, "jac", rows=rows)(0.0, y, p)
        np.testing.assert_allclose(jac.toarray(), [[1.0, -4.0]])

    def test_a_prepared_jacobian_is_used_as_given(self):
        from pybamm.solvers.rust_evaluator import RustEvaluator

        cf = self._cf()
        prepared = cf.jacobian("y")
        ev = RustEvaluator(cf, "jac", jacobian=prepared)
        ev(0.0, np.array([1.5, -2.0]), np.array([3.0]))
        assert ev._jac is prepared

    def test_jacp_tuple_per_param(self):
        from pybamm.solvers.rust_evaluator import RustEvaluator

        cf = self._cf()
        out = RustEvaluator(cf, "jacp", sens_indices=[0])(
            0.0, np.array([1.5, -2.0]), np.array([3.0])
        )
        assert isinstance(out, tuple) and len(out) == 1
        np.testing.assert_allclose(out[0].ravel(), [1.5, 0.0])

    def test_jacp_without_indices_raises(self):
        from pybamm.solvers.rust_evaluator import RustEvaluator

        cf = self._cf()
        y, p = np.array([1.5, -2.0]), np.array([3.0])
        with pytest.raises(pybamm.SolverError, match="needs sens_indices"):
            RustEvaluator(cf, "jacp")(0.0, y, p)

    def test_jacobian_is_derived_lazily(self):
        from pybamm.solvers.rust_evaluator import RustEvaluator

        cf = self._cf()
        ev = RustEvaluator(cf, "jac")
        assert ev._jac is None
        ev(0.0, np.array([1.5, -2.0]), np.array([3.0]))
        assert ev._jac is not None

    def test_func_accepts_eval_only(self):
        from pybamm.solvers.rust_evaluator import RustEvaluator

        cf = self._cf()
        out = RustEvaluator(cf, "func")(0.0, np.array([1.5, -2.0]), np.array([3.0]))
        assert out.shape == (2, 1)
        np.testing.assert_allclose(out.ravel(), [6.5, 5.5])


def _jacp_as_list(result):
    """Normalise a jacp result to a list of 1-D arrays (casadi returns a bare DM)."""
    if isinstance(result, casadi.DM):
        result = (result,)
    return [np.asarray(j).ravel() for j in result]


def _dense(value):
    """A CasADi or Rust evaluator's output as a dense array."""
    if isinstance(value, casadi.DM):
        return np.asarray(value.full())
    return value.toarray() if scipy.sparse.issparse(value) else np.asarray(value)


def _toy_dae(convert_to_format):
    model = pybamm.BaseModel()
    u = pybamm.Variable("u")
    v = pybamm.Variable("v")
    a = pybamm.InputParameter("a")
    model.rhs = {u: -2 * u + a * v}
    model.algebraic = {v: 2 * u - v}
    model.initial_conditions = {u: 1.0, v: 2.0}
    model.events = [pybamm.Event("u-0.05", u - 0.05)]
    model.variables = {"u": u, "v": v}
    disc = pybamm.Discretisation()
    disc.process_model(model)
    model.convert_to_format = convert_to_format
    return model


class TestProcessRustParity:
    @pytest.fixture
    def pair(self):
        from pybamm.solvers.base_solver import BaseSolver

        inputs = {"a": 0.5}
        out = {}
        for fmt in ("casadi", "rust"):
            model = _toy_dae(fmt)
            model.calculate_sensitivities = ["a"]
            vars_ = BaseSolver._get_vars_for_processing(model, inputs)
            rhs_alg = pybamm.numpy_concatenation(
                model.concatenated_rhs, model.concatenated_algebraic
            )
            out[fmt] = (model, vars_, rhs_alg)
        return out

    def _stack(self, fmt, inputs):
        if fmt == "casadi":
            return casadi.vertcat(*inputs.values())
        return np.array(list(inputs.values()), dtype=np.float64)

    def test_the_model_views_match_casadi(self):
        from pybamm.solvers.base_solver import BaseSolver

        t, y, inputs = 0.3, np.array([1.1, 0.4]), {"a": 0.5}
        results = {}
        for fmt in ("casadi", "rust"):
            model = _toy_dae(fmt)
            BaseSolver().set_up(model, inputs=[inputs])
            p = self._stack(fmt, inputs)
            results[fmt] = {
                name: _dense(getattr(model, name)(t, y, p))
                for name in (
                    "rhs_eval",
                    "algebraic_eval",
                    "rhs_algebraic_eval",
                    "jac_rhs_eval",
                    "jac_algebraic_eval",
                    "jac_rhs_algebraic_eval",
                )
            }
        for name, value in results["rust"].items():
            np.testing.assert_allclose(
                value, results["casadi"][name], rtol=1e-12, atol=1e-14, err_msg=name
            )

    def test_event_and_ic_eval_only(self, pair):
        from pybamm.solvers.base_solver import process

        t, y, inputs = 0.0, np.array([1.0, 2.0]), {"a": 0.5}
        vals = {}
        for fmt, (model, vars_, _) in pair.items():
            ev = process(
                model.events[0].expression, "event_0", vars_, use_jacobian=False
            )[0]
            ic = process(
                model.concatenated_initial_conditions,
                "initial_conditions",
                vars_,
                use_jacobian=False,
            )[0]
            p = self._stack(fmt, inputs)
            vals[fmt] = (
                float(np.asarray(ev(t, y, p)).item()),
                np.asarray(ic(t, np.zeros((2, 1)), p)).ravel(),
            )
        assert vals["rust"][0] == pytest.approx(vals["casadi"][0], rel=1e-12)
        np.testing.assert_allclose(vals["rust"][1], vals["casadi"][1], rtol=1e-12)

    def test_state_derivative_event_matches_casadi(self, pair):
        from pybamm.solvers.base_solver import process
        from pybamm.solvers.rust_lowering import RustModelLowering

        t, y, y_dot = 0.0, np.array([1.0, 2.0]), np.array([-1.5, 0.5])
        u, v = pybamm.StateVector(slice(0, 1)), pybamm.StateVector(slice(1, 2))
        expression = 1 + u.diff(pybamm.t) * v
        p = {fmt: self._stack(fmt, {"a": 0.5}) for fmt in pair}
        _, vars_, _ = pair["casadi"]
        event = process(
            expression, "event_0", vars_, use_jacobian=False, use_state_derivatives=True
        )[0]
        rust_model = pair["rust"][0]
        rust_model.events = [pybamm.Event("event_0", expression)]
        compiled = RustModelLowering.of(rust_model, {"a": 0.5}).compile_model()

        rust_value = compiled.events[0](t, y, p["rust"], y_dot)
        casadi_value = event(t, y, p["casadi"], y_dot)
        assert float(np.asarray(rust_value).item()) == pytest.approx(
            float(np.asarray(casadi_value).item()), rel=1e-12
        )

    @pytest.mark.parametrize("fmt", ["casadi", "rust"])
    def test_state_derivative_event_needs_state_derivatives(self, pair, fmt):
        from pybamm.solvers.base_solver import process

        _model, vars_, _ = pair[fmt]
        expression = pybamm.StateVector(slice(0, 1)).diff(pybamm.t) + 1
        with pytest.raises(pybamm.ModelError, match=r"Must provide a 'y_dot'"):
            process(expression, "event_0", vars_, use_jacobian=False)


class TestRustModelSetUp:
    def test_every_solver_views_its_evaluators_from_the_compiled_model(self):
        from pybamm.solvers.base_solver import BaseSolver
        from pybamm.solvers.rust_lowering import RustModelLowering

        model = _toy_dae("rust")

        BaseSolver().set_up(model, inputs=[{"a": 0.5}])

        compiled = RustModelLowering.current(model).compiled
        assert model.rhs_eval._cf is compiled.rhs
        assert model.rhs_algebraic_eval._cf is compiled.rhs
        assert model.algebraic_eval._cf is compiled.algebraic_residual
        assert model.jac_rhs_algebraic_eval._jac is compiled.jacobian
        assert model.jac_rhs_action_eval is None
        assert model.jacp_rhs_eval is None

    def test_rust_output_block_skipped(self, monkeypatch):
        from pybamm.solvers.base_solver import BaseSolver

        model = _toy_dae("rust")
        solver = BaseSolver(output_variables=["u"])

        monkeypatch.setattr(
            BaseSolver, "_set_initial_conditions", lambda *a, **kw: None
        )
        monkeypatch.setattr(
            BaseSolver,
            "_set_up_events",
            lambda *a, **kw: ([], [], [], {}, [], []),
        )

        solver.set_up(model, inputs=[{"a": 0.5}])

        assert solver.computed_var_fcns == {}


class TestStackedInputPredicate:
    def test_stack_inputs_rust_is_ndarray(self):
        from pybamm.solvers.base_solver import stack_inputs

        out = stack_inputs({"a": 1.0, "b": np.array([2.0, 3.0])}, "rust")
        np.testing.assert_allclose(out, [1.0, 2.0, 3.0])
        assert stack_inputs({}, "rust").size == 0

    def test_stack_inputs_defaults_to_a_casadi_column(self):
        from pybamm.solvers.base_solver import stack_inputs

        out = stack_inputs({"a": 1.0, "b": np.array([2.0, 3.0])})
        assert isinstance(out, casadi.DM)
        np.testing.assert_allclose(out.full(), [[1.0], [2.0], [3.0]])

    def test_set_initial_conditions_and_event_check_rust(self):
        from pybamm.solvers.base_solver import BaseSolver

        class _DaeSolver(BaseSolver):
            def _run(self, *a, **kw):  # pragma: no cover
                raise NotImplementedError

        model = _toy_dae("rust")
        solver = _DaeSolver()
        solver.set_up(model, inputs=[{"a": 0.5}], ics_only=True)
        y0 = np.asarray(model.y0_list[0]).ravel()
        np.testing.assert_allclose(y0, [1.0, 2.0])
        model.terminate_events_eval = []
        solver._check_event_violation([0.0], model, y0, {"a": 0.5})


class TestRustSolverGuards:
    def test_casadi_solver_converts_rust_model_with_a_warning(self, caplog):
        model = _toy_dae("rust")
        with caplog.at_level(logging.WARNING, logger=pybamm.logger.name):
            pybamm.CasadiSolver()._check_and_prepare_model_inplace(model)
        assert model.convert_to_format == "casadi"
        assert "Converting" in caplog.text

    def test_casadi_root_method_is_kept_while_rust_models_use_newton(self):
        class _DaeSolver(pybamm.BaseSolver):
            def _run(self, *a, **kw):  # pragma: no cover
                raise NotImplementedError

        model = _toy_dae("rust")
        solver = _DaeSolver()
        solver.root_method = "casadi"
        solver._check_and_prepare_model_inplace(model)
        assert isinstance(solver.root_method, pybamm.CasadiAlgebraicSolver)
        assert model.convert_to_format == "rust"  # never silently forced

        newton = solver._root_method_for(model)
        assert isinstance(newton, pybamm.NonlinearSolver)
        assert solver._root_method_for(model) is newton
        assert solver._root_method_for(_toy_dae("casadi")) is solver.root_method
        solver.on_failure = "warn"
        assert newton.on_failure == "warn"

    @pytest.mark.parametrize(
        ("value", "width"),
        [(2.0, 1), (np.ones(1), 1), (np.ones(3), 3)],
        ids=["float", "one-element-array", "three-element-array"],
    )
    def test_an_input_of_another_width_is_a_solver_error(self, value, width):
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        b = pybamm.InputParameter("b", expected_size=2)
        model.algebraic = {v: v - pybamm.Index(b, 0) - pybamm.Index(b, 1)}
        model.initial_conditions = {v: 0}
        pybamm.Discretisation().process_model(model)
        model.convert_to_format = "rust"
        solver = pybamm.AlgebraicSolver()
        solution = solver.solve(model, [0], inputs={"b": np.array([1.0, 2.0])})
        np.testing.assert_allclose(solution.y, 3.0, rtol=1e-6, atol=1e-6)

        with pytest.raises(
            pybamm.SolverError,
            match=rf"Input 'b' has {width} value\(s\), but the model expects 2",
        ):
            solver.solve(model, [0], inputs={"b": value})

    def test_inputs_read_before_discretising_take_their_mesh_width(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u", domain="negative electrode")
        a = pybamm.InputParameter("a", domain="negative electrode")
        model.rhs = {u: -a * u}
        model.initial_conditions = {u: 1}
        model.variables = {"u": u}
        # Caches the input before discretisation gives it the mesh's width
        assert model.input_parameters == [a]
        disc = get_discretisation_for_testing()
        disc.process_model(model)
        model.convert_to_format = "rust"

        decay_rates = np.linspace(1, 2, disc.mesh["negative electrode"].npts)
        solution = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10).solve(
            model, [0, 1], inputs={"a": decay_rates}
        )
        np.testing.assert_allclose(
            solution["u"](1.0).ravel(), np.exp(-decay_rates), rtol=1e-6
        )

    def test_a_vector_input_only_variables_use_must_be_given(self):
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        model.algebraic = {v: v - 1}
        model.initial_conditions = {v: 0}
        model.variables = {"v plus b": v + pybamm.Parameter("b")}
        parameter_values = pybamm.ParameterValues(
            {"b": pybamm.InputParameter("b", expected_size=2)}
        )
        parameter_values.process_model(model)
        pybamm.Discretisation().process_model(model)
        model.convert_to_format = "rust"
        solver = pybamm.AlgebraicSolver()

        with pytest.raises(
            pybamm.SolverError,
            match=r"No value provided for vector input\(s\): \['b'\]",
        ):
            solver.solve(model, [0])
        # The refused call must not have disabled observability
        enabled = pybamm.ModelSolutionObservability.ENABLED
        assert model.solution_observable_status == enabled
        solution = solver.solve(model, [0], inputs={"b": np.array([1.0, 2.0])})
        np.testing.assert_allclose(solution.y, 1.0, rtol=1e-6, atol=1e-6)
        assert model.solution_observable_status == enabled

    def test_process_derives_a_jacobian_on_its_first_call(self):
        from pybamm.solvers.base_solver import BaseSolver, process

        model = _toy_dae("rust")
        model.calculate_sensitivities = []
        vars_ = BaseSolver._get_vars_for_processing(model, {"a": 0.5})
        _, jac, _, jac_action = process(model.concatenated_rhs, "RHS", vars_)

        assert jac._jac is None and jac_action is None
        value = jac(0.0, np.array([3.0, 4.0]), np.array([0.5]))
        np.testing.assert_allclose(value.toarray(), [[-2.0, 0.5]])

    @pytest.mark.parametrize(
        ("option", "match"),
        [
            ("use_state_derivatives", r"cannot read y_dot"),
            ("return_jacp_stacked", r"return_jacp_stacked"),
        ],
    )
    def test_process_refuses_what_a_rust_model_does_not_convert(self, option, match):
        from pybamm.solvers.base_solver import BaseSolver, process

        model = _toy_dae("rust")
        model.calculate_sensitivities = ["a"]
        vars_ = BaseSolver._get_vars_for_processing(model, {"a": 0.5})
        nodes = vars_["lowering"].graph.n_nodes
        with pytest.raises(pybamm.SolverError, match=match):
            process(model.concatenated_rhs, "RHS", vars_, **{option: True})
        assert vars_["lowering"].graph.n_nodes == nodes

    def test_return_jacp_stacked_without_sensitivities_compiles(self):
        # Output variables always pass return_jacp_stacked, with or without sensitivities
        from pybamm.solvers.base_solver import BaseSolver, process

        model = _toy_dae("rust")
        model.calculate_sensitivities = []
        vars_ = BaseSolver._get_vars_for_processing(model, {"a": 0.5})
        func, _, jacp, _ = process(
            model.concatenated_rhs, "RHS", vars_, return_jacp_stacked=True
        )

        assert jacp is None
        # -2 u + a v at u = 3, v = 4, a = 0.5
        value = func(0.0, np.array([3.0, 4.0]), np.array([0.5]))
        np.testing.assert_allclose(np.ravel(value), [-4.0], rtol=0, atol=0)


class TestRustAlgebraicMinimize:
    def test_minimize_converges_on_rust_model(self):
        # jac_norm's broadcasting must hold for numpy jacobians as well as casadi DM.
        model = pybamm.BaseModel()
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        var1 = pybamm.Variable("var1", domain=whole_cell)
        var2 = pybamm.Variable("var2", domain=whole_cell)
        model.algebraic = {var1: var1 - 3, var2: 2 * var1 - var2}
        model.initial_conditions = {var1: pybamm.Scalar(1), var2: pybamm.Scalar(4)}
        model.variables = {"var1": var1, "var2": var2}
        disc = get_discretisation_for_testing()
        disc.process_model(model)
        model.convert_to_format = "rust"

        solution = pybamm.AlgebraicSolver("minimize", tol=1e-8).solve(model)
        np.testing.assert_allclose(
            model.get_processed_variable("var1").evaluate(t=None, y=solution.y),
            3,
            rtol=1e-7,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            model.get_processed_variable("var2").evaluate(t=None, y=solution.y),
            6,
            rtol=1e-7,
            atol=1e-6,
        )


class TestVectorWidthInputParameter:
    def test_default_width_is_scalar(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        graph.input_parameter("a")
        assert graph.n_inputs() == 1

    def test_n_inputs_is_total_packed_width_not_name_count(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        graph.input_parameter("a")
        graph.input_parameter("b", 2)
        assert graph.n_inputs() == 3

    def test_vector_input_indexes_into_packed_offset(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        a = graph.input_parameter("a")  # width 1, offset 0
        b = graph.input_parameter("b", 2)  # width 2, offset 1
        y0 = graph.state_vector(0, 1)
        b0 = graph.index(b, 0, 1)
        b1 = graph.index(b, 1, 2)
        expr = graph.concat([(b0 + b1) * a * y0])
        cf = graph.compile(expr, name="f", n_states=1)
        out = np.asarray(cf(0.0, np.array([2.0]), np.array([3.0, 0.2, 0.3])))
        np.testing.assert_allclose(out, [3.0 * (0.2 + 0.3) * 2.0])

    def test_check_p_reports_total_width_not_name_count(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        a = graph.input_parameter("a")
        b = graph.input_parameter("b", 2)
        expr = graph.concat([a + graph.index(b, 0, 1) + graph.index(b, 1, 2)])
        cf = graph.compile(expr, name="f", n_states=0)
        with pytest.raises(
            ValueError,
            match=r"f: expected 3 input values \(2 parameters\), got 2",
        ):
            cf(0.0, np.empty(0), np.array([1.0, 2.0]))

    def test_pack_dict_path_validates_vector_length(self):
        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        a = graph.input_parameter("a")
        b = graph.input_parameter("b", 2)
        expr = graph.concat([a + graph.index(b, 0, 1) + graph.index(b, 1, 2)])
        cf = graph.compile(expr, name="f", n_states=0)
        via_array = np.asarray(cf(0.0, np.empty(0), np.array([1.0, 0.2, 0.3])))
        via_dict = np.asarray(
            cf(0.0, np.empty(0), {"a": 1.0, "b": np.array([[0.2], [0.3]])})
        )
        np.testing.assert_allclose(via_array, via_dict)
        with pytest.raises(
            ValueError, match=r"input 'b' must have 2 value\(s\), got 3"
        ):
            cf(0.0, np.empty(0), {"a": 1.0, "b": np.array([0.2, 0.3, 0.4])})


class TestPickle:
    def test_expr_graph_pickle_roundtrip(self):
        import pickle

        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        (pybamm.InputParameter("a") * pybamm.StateVector(slice(0, 2))).to_rust(
            graph, {}
        )
        g2 = pickle.loads(pickle.dumps(graph))
        expr2 = (pybamm.InputParameter("a") * pybamm.StateVector(slice(0, 2))).to_rust(
            g2, {}
        )
        cf = g2.compile(expr2, name="f", n_states=2)
        np.testing.assert_allclose(
            np.asarray(cf(0.0, np.array([1.0, 2.0]), np.array([3.0]))).ravel(),
            [3.0, 6.0],
        )

    def test_pickle_preserves_input_registration_indices(self):
        import pickle

        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        graph.input_parameter("a")
        graph.input_parameter("b")
        g2 = pickle.loads(pickle.dumps(graph))
        # "b" must still resolve to index 1, not 0, on the restored graph.
        expr_b = (pybamm.InputParameter("b") * pybamm.StateVector(slice(0, 2))).to_rust(
            g2, {}
        )
        cf = g2.compile(expr_b, name="fb", n_states=2)
        np.testing.assert_allclose(
            np.asarray(cf(0.0, np.array([1.0, 2.0]), np.array([5.0, 7.0]))).ravel(),
            [7.0, 14.0],
        )

    def test_pickle_preserves_input_widths(self):
        import pickle

        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        graph.input_parameter("a")
        graph.input_parameter("b", 2)
        g2 = pickle.loads(pickle.dumps(graph))
        with pytest.raises(ValueError, match=r"'b'.*width 1.*width 2"):
            g2.input_parameter("b", 1)
        # "b" must keep packed offset 1 and width 2 on the restored graph.
        b = pybamm.InputParameter("b", expected_size=2)
        expr_b = (pybamm.Index(b, 0) + pybamm.Index(b, 1)).to_rust(g2, {})
        cf = g2.compile(expr_b, name="fb", n_states=0)
        np.testing.assert_allclose(
            np.asarray(cf(0.0, np.empty(0), np.array([5.0, 7.0, 11.0]))),
            [18.0],
        )

    def test_compiled_function_pickle_roundtrip(self):
        import pickle

        from pybamm.rust import ExprGraph

        graph = ExprGraph()
        expr = (pybamm.InputParameter("a") * pybamm.StateVector(slice(0, 2))).to_rust(
            graph, {}
        )
        cf = graph.compile(expr, name="f", n_states=2)
        cf2 = pickle.loads(pickle.dumps(cf))
        y, p = np.array([1.0, 2.0]), np.array([3.0])
        np.testing.assert_allclose(
            np.asarray(cf2(0.0, y, p)), np.asarray(cf(0.0, y, p))
        )
        np.testing.assert_allclose(
            cf2.jacobian("y")(0.0, y, p).toarray(),
            cf.jacobian("y")(0.0, y, p).toarray(),
        )

    def test_rebuild_rejects_out_of_range_root(self):
        from pybamm.rust import CompiledFunction, ExprGraph

        graph = ExprGraph()
        graph.state_vector(0, 2)
        with pytest.raises(ValueError, match=r"out of range"):
            CompiledFunction._rebuild(graph, 2**31, None, None, 0)

    def test_rebuild_rejects_unsupported_root(self):
        from pybamm.rust import CompiledFunction, ExprGraph

        graph = ExprGraph()
        # _rebuild must apply the same check_supported gate as graph.compile.
        mm = graph.matmul(graph.state_vector(0, 2), graph.state_vector(0, 2))
        with pytest.raises(NotImplementedError, match=r"MatMul left operand"):
            CompiledFunction._rebuild(graph, mm.id, None, None, 0)

    def test_rebuild_rejects_more_inputs_than_the_graph_registered(self):
        from pybamm.rust import CompiledFunction, ExprGraph

        graph = ExprGraph()
        expr = graph.state_vector(0, 1) * graph.input_parameter("x")
        with pytest.raises(ValueError, match=r"vp_len=2 exceeds the graph's 1"):
            CompiledFunction._rebuild(graph, expr.id, None, None, 2)

    def test_rebuild_rejects_dropping_an_input_the_expression_reads(self):
        from pybamm.rust import CompiledFunction, ExprGraph

        graph = ExprGraph()
        expr = graph.state_vector(0, 1) * graph.input_parameter("x")
        with pytest.raises(ValueError, match=r"reads input 'x'.*vp_len=0"):
            CompiledFunction._rebuild(graph, expr.id, None, None, 0)

    def test_rebuild_rejects_names_without_lengths(self):
        from pybamm.rust import CompiledFunction, ExprGraph

        graph = ExprGraph()
        expr = graph.state_vector(0, 1)
        with pytest.raises(ValueError, match=r"output_names and output_lens"):
            CompiledFunction._rebuild(graph, expr.id, None, None, 0, ["y"])

    def test_compiled_model_pickle_roundtrip(self):
        import pickle

        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: 0.1 * v}
        model.algebraic = {v: 2 * u - v}
        model.initial_conditions = {u: 0, v: 0}
        model.convert_to_format = "rust"
        disc = pybamm.Discretisation()
        disc.process_model(model)
        solver = pybamm.IDAKLUSolver()
        solver.solve(model, np.array([0.0, 1.0]))
        rm = solver._setup["rust_model"]
        rm2 = pickle.loads(pickle.dumps(rm))
        assert rm2.nnz == rm.nnz
        np.testing.assert_array_equal(
            rm2.csc_sparsity_pattern()[0], rm.csc_sparsity_pattern()[0]
        )

    def test_rust_evaluator_pickle_rederives_jacobian(self):
        import pickle

        from pybamm.rust import ExprGraph
        from pybamm.solvers.rust_evaluator import RustEvaluator

        graph = ExprGraph()
        expr = (3 * pybamm.StateVector(slice(0, 2))).to_rust(graph, {})
        ev = RustEvaluator(graph.compile(expr, name="f", n_states=2), "jac")
        y, p = np.array([1.0, 2.0]), np.array([])
        expected = ev(0.0, y, p).toarray()  # populates the _jac cache
        ev2 = pickle.loads(pickle.dumps(ev))
        np.testing.assert_allclose(ev2(0.0, y, p).toarray(), expected)
