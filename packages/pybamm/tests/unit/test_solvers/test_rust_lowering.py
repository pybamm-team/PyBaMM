"""Invariants every Rust-backed solver's model lowering must share."""

import numpy as np
import pytest

import pybamm
from pybamm.solvers.rust_lowering import RustModelLowering

_VECTOR_VAR = "Negative particle surface concentration [mol.m-3]"
_OUTPUTS = ["Voltage [V]", _VECTOR_VAR, "Current [A]"]


def _built_model(with_input=False, options=None):
    """Build an SPM pinned to the Rust format, not the ambient default."""
    model = pybamm.lithium_ion.SPM(options)
    model.convert_to_format = "rust"
    params = model.default_parameter_values
    if with_input:
        params["Current function [A]"] = "[input]"
    sim = pybamm.Simulation(model, parameter_values=params)
    sim.build()
    built = sim.built_model
    built.convert_to_format = "rust"
    return built


def _termination_events(model):
    return [
        event
        for event in model.events
        if event.event_type == pybamm.EventType.TERMINATION
    ]


class TestOutputLengths:
    def test_lengths_are_the_flattened_component_counts(self):
        compiled = RustModelLowering.of(_built_model(), {}).compile_model(
            output_variables=_OUTPUTS
        )

        lengths = [output.output_len for output in compiled.outputs]
        assert lengths[0] == 1
        assert lengths[1] > 1, "a spatial variable gives every value"
        assert lengths[2] == 1

    def test_tensor_field_output_is_rejected(self):
        model = _built_model()
        lowering = RustModelLowering.of(model, {})
        component = model.get_processed_variable_or_event(_VECTOR_VAR)
        model.variables_and_events["field"] = pybamm.VectorField(component, component)

        with pytest.raises(pybamm.SolverError, match=r"'field' is a tensor field"):
            lowering.compile_model(output_variables=["field"])

    def test_idaklu_and_diffsol_agree_on_output_lengths(self):
        t_eval = np.linspace(0, 100, 5)

        idaklu = pybamm.IDAKLUSolver(output_variables=_OUTPUTS)
        idaklu.solve(_built_model(), t_eval)

        diffsol = pybamm.DiffsolSolver(output_variables=_OUTPUTS)
        diffsol.solve(_built_model(), t_eval)

        assert idaklu._setup["output_assembly"]._rows == diffsol._output_assembly._rows


class TestLocalBindings:
    def test_graph_and_compiler_come_from_the_same_bindings(self):
        from unittest.mock import Mock

        import pybamm.rust

        model = _built_model(with_input=True)
        name = "Current function [A]"
        shared = RustModelLowering.of(model, [name])
        previous = shared.compile_model()
        bindings = Mock()
        bindings.ExprGraph.side_effect = pybamm.rust.ExprGraph
        bindings.CompiledModel.from_expr.side_effect = (
            pybamm.rust.CompiledModel.from_expr
        )

        local = pybamm.RustModelLowering(model, bindings=bindings)
        compiled = local.compile_model(
            output_variables=["Voltage [V]"], allow_y_dot_events=False
        )
        bindings.ExprGraph.assert_called_once_with()
        bindings.CompiledModel.from_expr.assert_called_once()
        assert bindings.CompiledModel.from_expr.call_args.args[0] is local.graph
        assert local.graph is not shared.graph
        assert local.compiled is compiled
        assert compiled.outputs[0].output_len == 1
        assert RustModelLowering.of(model, [name]) is shared
        assert shared.compiled is previous

    def test_default_and_explicit_input_layout(self):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        pair = pybamm.InputParameter("pair", expected_size=2)
        model.rhs = {y: -pybamm.Index(pair, 0) * y}
        model.initial_conditions = {y: pybamm.InputParameter("initial")}
        model = pybamm.Discretisation().process_model(model)

        for names, expected, parameters in [
            (None, [("initial", 1), ("pair", 2)], [3.0, 2.0, 1.0]),
            (["pair", "initial"], [("pair", 2), ("initial", 1)], [2.0, 1.0, 3.0]),
        ]:
            lowering = pybamm.RustModelLowering(model, names)
            assert list(lowering.input_widths.items()) == expected
            assert lowering.graph.input_index(expected[0][0]) == 0
            initial = lowering.function(model.concatenated_initial_conditions, "ic")
            np.testing.assert_array_equal(initial(0.0, [0.0], parameters), [3.0])
        assert RustModelLowering.current(model) is None


class TestInputRegistration:
    def test_graph_input_order_follows_the_inputs_dict(self):
        model = _built_model(with_input=True)
        inputs = {"Current function [A]": 0.5}

        lowering = RustModelLowering.of(model, inputs)

        assert lowering.input_name_order == list(inputs)
        assert lowering.graph.input_index("Current function [A]") == 0

    def test_sensitivities_are_compiled_for_the_named_inputs(self):
        model = _built_model(with_input=True)
        lowering = RustModelLowering.of(model, {"Current function [A]": 0.5})

        compiled = lowering.compile_model(sensitivities=["Current function [A]"])

        assert compiled.n_sens_params == 1

    def test_sensitivity_names_not_supplied_as_inputs_are_rejected(self):
        model = _built_model(with_input=True)
        lowering = RustModelLowering.of(model, {"Current function [A]": 0.5})

        with pytest.raises(
            pybamm.SolverError,
            match=r"Sensitivities were requested for \['Not an input'\]",
        ):
            lowering.compile_model(
                sensitivities=["Current function [A]", "Not an input"]
            )

    def test_an_input_the_graph_does_not_register_is_refused(self):
        model = _built_model()
        lowering = RustModelLowering.of(model, {})

        with pytest.raises(pybamm.SolverError, match=r"'other' is not one of"):
            lowering.lower(pybamm.InputParameter("other") * pybamm.t)

        assert lowering.graph.input_index("other") is None
        assert lowering.graph.n_inputs() == 0


class TestCompileModel:
    def test_dae_residual_spans_every_state(self):
        model = _built_model(options={"surface form": "algebraic"})

        compiled = RustModelLowering.of(model, {}).compile_model()

        assert compiled.n_states == model.len_rhs_and_alg
        assert compiled.n_algebraic == model.len_alg

    def test_a_model_without_states_compiles(self):
        model = pybamm.BaseModel()
        model.variables = {"v": pybamm.Scalar(1)}
        model.events = [pybamm.Event("t > 5", 5 - pybamm.t)]
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)

        compiled = RustModelLowering.of(model, {}).compile_model()

        assert compiled.n_states == 0
        np.testing.assert_allclose(compiled.events[0](3.0, [], []), [2.0])

    def test_a_failed_compile_keeps_the_previous_one(self):
        model = _built_model()
        lowering = RustModelLowering.of(model, {})
        compiled = lowering.compile_model(output_variables=["Voltage [V]"])
        component = model.get_processed_variable_or_event(_VECTOR_VAR)
        model.variables_and_events["field"] = pybamm.VectorField(component, component)

        with pytest.raises(pybamm.SolverError, match=r"tensor field"):
            lowering.compile_model(output_variables=["field"])

        assert lowering.compiled is compiled


class TestTerminationEvents:
    def test_a_vector_valued_event_is_rejected(self):
        model = _built_model()
        surface = model.get_processed_variable_or_event(_VECTOR_VAR)
        model.events = [*model.events, pybamm.Event("Vector event", surface - 1.0)]

        with pytest.raises(pybamm.SolverError, match=r"'Vector event' has shape"):
            RustModelLowering.of(model, {}).compile_model()

    def test_scalar_events_are_all_lowered(self):
        model = _built_model()

        compiled = RustModelLowering.of(model, {}).compile_model()

        assert compiled.n_events == len(_termination_events(model))

    def test_an_event_reading_y_dot_is_refused_unless_allowed(self):
        model = _built_model()
        rate = pybamm.StateVector(slice(0, 1)).diff(pybamm.t)
        model.events = [pybamm.Event("rate", rate + 1)]
        lowering = RustModelLowering.of(model, {})

        with pytest.raises(pybamm.ModelError, match=r"Must provide a 'y_dot'"):
            lowering.compile_model(allow_y_dot_events=False)

        assert lowering.compile_model().events_read_y_dot == [True]


def _set_up(model, solver=None):
    """Set ``model`` up, by an IDAKLUSolver unless ``solver`` is given."""
    (solver or pybamm.IDAKLUSolver()).set_up(model, inputs={})
    return RustModelLowering.current(model).compiled


class TestModelViews:
    def test_the_rhs_is_the_residual_s_differential_rows(self):
        model = _built_model(options={"surface form": "algebraic"})
        assert model.len_alg > 0, "expected a DAE"
        compiled = _set_up(model)

        y0 = np.asarray(model.concatenated_initial_conditions.evaluate()).reshape(-1)
        residual = np.asarray(compiled.rhs(0.0, y0, np.array([]))).reshape(-1)
        rhs = model.rhs_eval(0.0, y0, np.array([]))

        assert rhs.shape == (model.len_rhs, 1)
        np.testing.assert_array_equal(rhs.ravel(), residual[: model.len_rhs])

    def test_every_evaluator_views_the_compiled_model(self):
        model = _built_model(options={"surface form": "algebraic"})
        compiled = _set_up(model)

        assert model.rhs_eval._cf is compiled.rhs
        assert model.rhs_algebraic_eval._cf is compiled.rhs
        assert model.jac_rhs_algebraic_eval._jac is compiled.jacobian
        assert model.algebraic_eval._cf is compiled.algebraic_residual
        assert [event._cf for event in model.terminate_events_eval] == compiled.events

    def test_the_algebraic_jacobian_spans_every_state(self):
        model = _built_model(options={"surface form": "algebraic"})
        _set_up(model)

        y0 = np.asarray(model.concatenated_initial_conditions.evaluate()).reshape(-1)
        jacobian = model.jac_algebraic_eval(0.0, y0, np.array([]))

        assert jacobian.shape == (model.len_alg, model.len_rhs_and_alg)

    def test_bound_events_follow_model_events_order(self):
        model = _built_model()
        _set_up(model)

        events = _termination_events(model)
        assert len(model.terminate_events_eval) == len(events)
        y0 = np.asarray(model.concatenated_initial_conditions.evaluate()).reshape(-1)
        for event, evaluator in zip(events, model.terminate_events_eval, strict=True):
            np.testing.assert_allclose(
                float(np.asarray(evaluator(0.0, y0, np.array([]))).ravel()[0]),
                float(np.asarray(event.expression.evaluate(0.0, y0, inputs={})).item()),
                rtol=1e-12,
            )

    @pytest.mark.parametrize(
        "solver_class",
        [pybamm.IDAKLUSolver, pybamm.DiffsolSolver, pybamm.ScipySolver],
    )
    def test_every_solver_views_the_compiled_model(self, solver_class):
        """An unbound events slot would silently skip the event-violation check."""
        model = _built_model()
        events = _termination_events(model)
        assert events, "expected events the check could silently skip"

        compiled = _set_up(model, solver_class())

        assert model.rhs_eval._cf is compiled.rhs
        assert len(model.terminate_events_eval) == len(events)

    @pytest.mark.parametrize(
        "solver_class", [pybamm.IDAKLUSolver, pybamm.DiffsolSolver]
    )
    def test_a_dae_compiles_its_algebraic_block_for_every_solver(self, solver_class):
        model = _built_model(options={"surface form": "algebraic"})

        compiled = _set_up(model, solver_class())

        assert compiled.n_algebraic == model.len_alg > 0


class TestSetUpFailures:
    def test_a_failed_set_up_keeps_the_model_s_evaluators(self):
        model = _built_model()
        solver = pybamm.IDAKLUSolver()
        solver.solve(model, [0, 100])
        rhs_eval = model.rhs_eval
        component = model.get_processed_variable_or_event(_VECTOR_VAR)
        model.variables_and_events["field"] = pybamm.VectorField(component, component)

        with pytest.raises(pybamm.SolverError, match=r"tensor field"):
            pybamm.IDAKLUSolver(output_variables=["field"]).set_up(model, inputs={})

        assert model.rhs_eval is rhs_eval
        solution = solver.solve(model, [0, 100])
        assert solution.termination == "final time"

    def test_a_refused_tolerance_compiles_nothing(self):
        model = _built_model()
        solver = pybamm.IDAKLUSolver()
        solver.solve(model, [0, 100])
        lowering = RustModelLowering.current(model)
        compiled, rhs_eval = lowering.compiled, model.rhs_eval

        with pytest.raises(pybamm.SolverError, match=r"Absolute tolerances have shape"):
            pybamm.IDAKLUSolver(atol=np.ones(3)).set_up(model, inputs={})

        assert lowering.compiled is compiled
        assert model.rhs_eval is rhs_eval
        solution = solver.solve(model, [0, 100])
        assert solution.termination == "final time"

    def test_set_up_without_the_model_s_inputs_is_a_solver_error(self):
        model = _built_model(with_input=True)

        with pytest.raises(
            pybamm.SolverError, match=r"'Current function \[A\]' is not one of"
        ):
            pybamm.IDAKLUSolver().set_up(model, inputs={})


class TestOneGraphPerModel:
    @pytest.mark.parametrize(
        "solver_class",
        [pybamm.IDAKLUSolver, pybamm.DiffsolSolver, pybamm.ScipySolver],
    )
    def test_set_up_compiles_on_the_model_s_graph(self, solver_class):
        model = _built_model()

        compiled = _set_up(model, solver_class())

        assert compiled.graph is RustModelLowering.current(model).graph

    def test_setting_up_again_reuses_the_graph(self):
        model = _built_model()
        _set_up(model)
        lowering = RustModelLowering.current(model)
        nodes = lowering.graph.n_nodes

        _set_up(model)

        assert RustModelLowering.current(model) is lowering
        assert lowering.graph.n_nodes == nodes

    def test_new_initial_conditions_leave_the_graph_alone(self):
        # They compile on a graph of their own, so a sweep cannot grow the model's
        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = "rust"
        sim = pybamm.Simulation(model)
        sim.solve([0, 60], initial_soc=0.5)
        lowering = RustModelLowering.current(sim.built_model)
        nodes = lowering.graph.n_nodes

        for initial_soc in (0.6, 0.7, 0.8):
            sim.solve([0, 60], initial_soc=initial_soc)

        assert RustModelLowering.current(sim.built_model) is lowering
        assert lowering.graph.n_nodes == nodes

    def test_other_input_names_get_a_graph_of_their_own(self):
        model = _built_model(with_input=True)
        lowering = RustModelLowering.of(model, {"Current function [A]": 1.0})

        assert RustModelLowering.of(model, ["Current function [A]"]) is lowering
        assert RustModelLowering.of(model, []) is not lowering

    def test_a_copy_or_pickle_of_the_model_lowers_afresh(self):
        import pickle

        model = _built_model()
        _set_up(model)

        assert RustModelLowering.current(model.new_copy()) is None
        assert RustModelLowering.current(pickle.loads(pickle.dumps(model))) is None

    @pytest.mark.parametrize(
        "make_solver",
        [
            lambda: pybamm.IDAKLUSolver(options={"calc_ic": False}),
            lambda: pybamm.DiffsolSolver(calc_ic=False),
        ],
        ids=["IDAKLUSolver", "DiffsolSolver"],
    )
    def test_the_newton_root_solver_reuses_the_compiled_model(
        self, monkeypatch, make_solver
    ):
        # Without the integrator's own initialisation, the Newton solver finds y0
        model = _built_model(options={"surface form": "algebraic"})
        compiles = []
        compile_model = RustModelLowering.compile_model

        def counting(lowering, **kwargs):
            compiles.append(None)
            return compile_model(lowering, **kwargs)

        monkeypatch.setattr(RustModelLowering, "compile_model", counting)
        make_solver().solve(model, np.linspace(0, 10, 3))

        assert len(compiles) == 1
        assert model.algebraic_root_solver

    def test_casadi_path_lowers_nothing(self):
        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = "casadi"
        sim = pybamm.Simulation(model)
        sim.build()
        built = sim.built_model
        built.convert_to_format = "casadi"

        pybamm.IDAKLUSolver().set_up(built, inputs={})

        assert RustModelLowering.current(built) is None
        assert built.rhs_eval is not None
        assert len(built.terminate_events_eval) == len(_termination_events(built))
