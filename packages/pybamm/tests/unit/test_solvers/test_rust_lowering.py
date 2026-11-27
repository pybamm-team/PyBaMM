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
        model = _built_model()
        lowering = RustModelLowering(model, {})
        lowering.state_residual()

        _, lengths = lowering.outputs(_OUTPUTS)

        assert lengths[0] == 1
        assert lengths[1] > 1, "a spatial variable must contribute every component"
        assert lengths[2] == 1

    def test_tensor_field_output_is_rejected(self):
        model = _built_model()
        lowering = RustModelLowering(model, {})
        lowering.state_residual()
        component = model.get_processed_variable_or_event(_VECTOR_VAR)
        model.variables_and_events["field"] = pybamm.VectorField(component, component)

        with pytest.raises(pybamm.SolverError, match=r"'field' is a tensor field"):
            lowering.outputs(["field"])


class TestInputRegistration:
    def test_graph_input_order_follows_the_inputs_dict(self):
        model = _built_model(with_input=True)
        inputs = {"Current function [A]": 0.5}

        lowering = RustModelLowering(model, inputs)

        assert lowering.input_name_order == list(inputs)

    def test_sensitivity_indices_point_into_the_input_order(self):
        model = _built_model(with_input=True)
        inputs = {"Current function [A]": 0.5}
        model.calculate_sensitivities = ["Current function [A]"]

        lowering = RustModelLowering(model, inputs)
        indices, names = lowering.sensitivity_indices(model.calculate_sensitivities)

        assert indices == [0]
        assert names == ["Current function [A]"]

    def test_sensitivity_names_not_supplied_as_inputs_are_rejected(self):
        model = _built_model(with_input=True)
        inputs = {"Current function [A]": 0.5}

        lowering = RustModelLowering(model, inputs)

        with pytest.raises(
            pybamm.SolverError,
            match=r"Sensitivities were requested for \['Not an input'\]",
        ):
            lowering.sensitivity_indices(["Current function [A]", "Not an input"])

    def test_sensitivity_indices_come_from_the_graph_registry(self):
        model = _built_model(with_input=True)
        inputs = {"Current function [A]": 0.5}

        lowering = RustModelLowering(model, inputs)
        indices, _ = lowering.sensitivity_indices(list(inputs))

        assert indices == [lowering.graph.input_index("Current function [A]")]
        assert lowering.graph.input_index("Not an input") is None


class TestStateResidual:
    def test_dae_residual_spans_every_state(self):
        model = _built_model()
        lowering = RustModelLowering(model, {})
        lowering.state_residual()

        compiled = lowering.compile()

        assert compiled.n_states == model.len_rhs_and_alg

    def test_compile_before_state_residual_is_rejected(self):
        lowering = RustModelLowering(_built_model(), {})

        with pytest.raises(pybamm.SolverError, match=r"state residual"):
            lowering.compile()


class TestTerminationEvents:
    def test_a_vector_valued_event_is_rejected(self):
        model = _built_model()
        surface = model.get_processed_variable_or_event(_VECTOR_VAR)
        model.events = [*model.events, pybamm.Event("Vector event", surface - 1.0)]
        lowering = RustModelLowering(model, {})
        lowering.state_residual()

        with pytest.raises(pybamm.SolverError, match=r"'Vector event' has shape"):
            lowering.termination_events()

    def test_scalar_events_are_all_lowered(self):
        model = _built_model()
        lowering = RustModelLowering(model, {})
        lowering.state_residual()

        assert len(lowering.termination_events()) == len(_termination_events(model))


class TestModelViews:
    def test_the_rhs_is_the_residual_s_differential_rows(self):
        model = _built_model(options={"surface form": "algebraic"})
        assert model.len_alg > 0, "expected a DAE"
        lowering = RustModelLowering(model, {})
        compiled = lowering.compile_model()
        lowering.bind_evaluators()

        y0 = np.asarray(model.concatenated_initial_conditions.evaluate()).reshape(-1)
        residual = np.asarray(compiled.rhs(0.0, y0, np.array([]))).reshape(-1)
        rhs = model.rhs_eval(0.0, y0, np.array([]))

        assert rhs.shape == (model.len_rhs, 1)
        np.testing.assert_array_equal(rhs.ravel(), residual[: model.len_rhs])

    def test_every_evaluator_views_the_compiled_model(self):
        model = _built_model(options={"surface form": "algebraic"})
        lowering = RustModelLowering(model, {})
        compiled = lowering.compile_model()
        lowering.bind_evaluators()

        assert model.rhs_eval._cf is compiled.rhs
        assert model.rhs_algebraic_eval._cf is compiled.rhs
        assert model.jac_rhs_algebraic_eval._jac is compiled.jacobian
        assert model.algebraic_eval._cf is compiled.algebraic_residual
        assert [event._cf for event in model.terminate_events_eval] == compiled.events

    def test_the_algebraic_jacobian_spans_every_state(self):
        model = _built_model(options={"surface form": "algebraic"})
        lowering = RustModelLowering(model, {})
        lowering.compile_model()
        lowering.bind_evaluators()

        y0 = np.asarray(model.concatenated_initial_conditions.evaluate()).reshape(-1)
        jacobian = model.jac_algebraic_eval(0.0, y0, np.array([]))

        assert jacobian.shape == (model.len_alg, model.len_rhs_and_alg)

    def test_bound_events_follow_model_events_order(self):
        model = _built_model()
        lowering = RustModelLowering(model, {})
        lowering.compile_model()
        lowering.bind_evaluators()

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
        [pybamm.IDAKLUSolver, pybamm.ScipySolver],
    )
    def test_every_solver_views_the_compiled_model(self, solver_class):
        """An unbound events slot would silently skip the event-violation check."""
        model = _built_model()
        events = _termination_events(model)
        assert events, "expected events the check could silently skip"

        solver_class().set_up(model, inputs={}, t_eval=np.linspace(0, 100, 3))

        compiled = RustModelLowering.current(model).compiled
        assert model.rhs_eval._cf is compiled.rhs
        assert len(model.terminate_events_eval) == len(events)


class TestOneGraphPerModel:
    @staticmethod
    def _count(monkeypatch, name, call):
        from pybamm.solvers import rust_lowering

        counted = []
        owner = rust_lowering if name == "rust_graph_with_inputs" else RustModelLowering
        original = getattr(owner, name)

        def counting(*args, **kwargs):
            counted.append(None)
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, counting)
        call()
        return len(counted)

    @pytest.mark.parametrize(
        "solver_class",
        [pybamm.IDAKLUSolver, pybamm.ScipySolver],
    )
    def test_set_up_lowers_everything_into_one_graph(self, monkeypatch, solver_class):
        """The initial conditions and the CompiledModel share the model's graph."""
        model = _built_model()
        assert _termination_events(model), "expected events that could be re-lowered"

        def set_up():
            solver_class().set_up(model, inputs={}, t_eval=np.linspace(0, 100, 3))

        assert self._count(monkeypatch, "rust_graph_with_inputs", set_up) == 1

    def test_setting_up_again_reuses_the_graph(self, monkeypatch):
        model = _built_model()
        pybamm.IDAKLUSolver().set_up(model, inputs={})
        lowering = RustModelLowering.current(model)

        def set_up_again():
            pybamm.IDAKLUSolver().set_up(model, inputs={})

        assert self._count(monkeypatch, "rust_graph_with_inputs", set_up_again) == 0
        assert RustModelLowering.current(model) is lowering

    def test_other_input_names_get_a_graph_of_their_own(self):
        model = _built_model(with_input=True)
        lowering = RustModelLowering.of(model, {"Current function [A]": 1.0})

        assert RustModelLowering.of(model, ["Current function [A]"]) is lowering
        assert RustModelLowering.of(model, []) is not lowering

    def test_an_input_registered_since_gets_a_graph_of_its_own(self):
        model = _built_model()
        lowering = RustModelLowering.of(model, [])
        lowering.graph.input_parameter("late")

        assert RustModelLowering.of(model, []) is not lowering

    def test_a_copy_or_pickle_of_the_model_lowers_afresh(self):
        import pickle

        model = _built_model()
        pybamm.IDAKLUSolver().set_up(model, inputs={})
        assert RustModelLowering.current(model) is not None

        assert RustModelLowering.current(model.new_copy()) is None
        assert RustModelLowering.current(pickle.loads(pickle.dumps(model))) is None

    @pytest.mark.parametrize(
        "make_solver",
        [
            lambda: pybamm.IDAKLUSolver(options={"calc_ic": False}),
        ],
        ids=["IDAKLUSolver"],
    )
    def test_the_newton_root_solver_reuses_the_compiled_model(
        self, monkeypatch, make_solver
    ):
        # Without the integrator's own initialisation, the Newton solver finds y0
        model = _built_model(options={"surface form": "algebraic"})
        solver = make_solver()

        def solve():
            solver.solve(model, np.linspace(0, 10, 3))

        assert self._count(monkeypatch, "compile", solve) == 1
        assert model.algebraic_root_solver

    def test_casadi_path_lowers_nothing(self, monkeypatch):
        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = "casadi"
        sim = pybamm.Simulation(model)
        sim.build()
        built = sim.built_model
        built.convert_to_format = "casadi"

        def set_up():
            pybamm.IDAKLUSolver().set_up(built, inputs={})

        assert self._count(monkeypatch, "rust_graph_with_inputs", set_up) == 0
        assert built.rhs_eval is not None
        assert len(built.terminate_events_eval) == len(_termination_events(built))
