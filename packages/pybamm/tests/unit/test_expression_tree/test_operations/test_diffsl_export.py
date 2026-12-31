#
# Tests for DiffSLExport class
#
from datetime import datetime

import numpy as np
import pytest
import scipy.sparse

import pybamm


class TestDiffSLExport:
    # fixture of a model with all the characteristics we want to test
    @pytest.fixture
    def model(self):
        model = pybamm.BaseModel()

        x = pybamm.StateVector(slice(0, 2), domain="negative electrode")
        y = pybamm.StateVector(slice(2, 4), domain="positive electrode")
        z = pybamm.StateVector(slice(4, 5))
        z2 = pybamm.StateVector(slice(5, 7))
        A = pybamm.Matrix(
            scipy.sparse.csr_matrix(([4.12345, 4.12345], [0, 1], [0, 1, 2]))
        )
        B = pybamm.Matrix(np.array([[4, -2], [3, -1]]))
        C = pybamm.Matrix(scipy.sparse.csr_matrix(([1], [0], [0, 1, 1]), shape=(2, 2)))
        b = pybamm.Matrix(scipy.sparse.csr_matrix(([2, 2], [0, 1], [0, 2])))
        c = pybamm.Vector(scipy.sparse.csr_matrix(([1], [0], [0, 1, 1])))
        d = pybamm.Matrix(np.array([2, 3]).reshape((1, 2)))
        u = pybamm.StateVector(slice(0, 4))
        p = pybamm.InputParameter("p")
        dup = pybamm.maximum(x * x, 0)
        dxdt = A @ dup + c + b @ dup + C @ dup + d @ x + A @ pybamm.minimum(x, 0)
        dydt = A @ y + y @ z + pybamm.cos(p**2) + pybamm.t

        x_n = pybamm.SpatialVariable("x_n", domain="negative electrode")
        x_p = pybamm.SpatialVariable("x_p", domain="positive electrode")
        geometry = pybamm.Geometry(
            {
                "negative electrode": {
                    x_n: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}
                },
                "positive electrode": {
                    x_p: {"min": pybamm.Scalar(1), "max": pybamm.Scalar(2)}
                },
            }
        )
        submesh_types = {
            "negative electrode": pybamm.Uniform1DSubMesh,
            "positive electrode": pybamm.Uniform1DSubMesh,
        }
        var_pts = {x_n: 2, x_p: 2}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        dudt = pybamm.DomainConcatenation([dxdt, dydt], mesh)

        model.rhs = {u: u * dudt + u / dudt}
        model.algebraic = {z: z, z2: z2}
        model.initial_conditions = {
            u: pybamm.Vector(np.array([1, 2, 1, 2])),
            z: pybamm.Scalar(0),
            z2: pybamm.Vector(np.array([0, 0])),
        }
        model.variables = {"x": x, "y": y, "z": z}
        model.events = [pybamm.Event("event1", x - B @ x)]
        return model

    def test_model(self, model, snapshot):
        export = pybamm.DiffSLExport(model, float_precision=6).to_diffeq(outputs=["x"])
        assert "u_i" in export
        assert "event" in export
        assert "constant" in export
        assert "varying" in export
        assert "dudt_i" in export
        assert "F_i" in export
        assert "out_i" in export
        assert "stop_i" in export
        assert "in_i" in export
        assert "cos" in export
        assert "max" in export
        assert "min" in export
        snapshot.assert_match(export, "diffsl_export.snapshot")

    def test_float_precision(self, model):
        export = pybamm.DiffSLExport(model, float_precision=6).to_diffeq(outputs=["x"])
        assert "4.12345" in export
        export = pybamm.DiffSLExport(model, float_precision=2).to_diffeq(outputs=["x"])
        assert "4.12345" not in export
        assert "4.1" in export
        with pytest.raises(ValueError):
            model = pybamm.DiffSLExport(model, float_precision=-1)

    def test_inputs(self, model):
        with pytest.raises(TypeError):
            pybamm.DiffSLExport(model).to_diffeq(outputs="not a list")
        with pytest.raises(ValueError):
            pybamm.DiffSLExport(model).to_diffeq(outputs=["not in model"])
        with pytest.raises(ValueError):
            pybamm.DiffSLExport(model).to_diffeq(outputs=[])

    def test_ode(self, snapshot):
        model = pybamm.BaseModel()

        x = pybamm.Variable("x")
        y = pybamm.Variable("y")

        dxdt = 4 * x - 2 * y
        dydt = 3 * x - y

        model.rhs = {x: dxdt, y: dydt}
        model.initial_conditions = {x: pybamm.Scalar(1), y: pybamm.Scalar(2)}
        model.variables = {"x": x, "y": y, "z": x + 4 * y}

        disc = pybamm.Discretisation()
        model = disc.process_model(model)

        model = pybamm.DiffSLExport(model)
        snapshot.assert_match(
            model.to_diffeq(outputs=["x", "y", "z"]), "diffsl_export_ode.snapshot"
        )

    def test_heat_equation(self, snapshot):
        model = pybamm.BaseModel()

        x = pybamm.SpatialVariable("x", domain="rod", coord_sys="cartesian")
        T = pybamm.Variable("Temperature", domain="rod")
        k = pybamm.Parameter("Thermal diffusivity")

        N = -k * pybamm.grad(T)
        dTdt = -pybamm.div(N)
        model.rhs = {T: dTdt}

        model.boundary_conditions = {
            T: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(0), "Dirichlet"),
            }
        }

        model.initial_conditions = {T: x}
        model.variables = {"Temperature": T, "Heat flux": N}
        geometry = {"rod": {x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(10)}}}
        param = pybamm.ParameterValues({"Thermal diffusivity": 1.0})
        param.process_model(model)
        param.process_geometry(geometry)

        submesh_types = {"rod": pybamm.Uniform1DSubMesh}
        var_pts = {x: 10}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        spatial_methods = {"rod": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        disc.process_model(model)

        model = pybamm.DiffSLExport(model)
        snapshot.assert_match(
            model.to_diffeq(outputs=["Heat flux", "Temperature"]),
            "diffsl_export_heat_equation.snapshot",
        )

    def test_reg_power_and_arcsinh2_export(self):
        model = pybamm.BaseModel()

        x = pybamm.Variable("x")
        y = pybamm.Variable("y")
        special = pybamm.reg_power(x, 2, scale=3) + pybamm.arcsinh2(x, y, eps=1e-4)

        model.rhs = {x: special, y: x - y}
        model.initial_conditions = {x: pybamm.Scalar(1), y: pybamm.Scalar(2)}
        model.variables = {"special": special}

        disc = pybamm.Discretisation()
        model = disc.process_model(model)

        export = pybamm.DiffSLExport(model).to_diffeq(outputs=["special"])

        # reg_power branch in diffsl export includes the scale^a factor
        assert "* pow(3, 2)" in export
        # arcsinh2 branch in diffsl export uses regularised denominator form
        assert "copysign(sqrt(pow(" in export

    def test_simulation_auto_build_export_matches_built_model(self):
        model = pybamm.BaseModel()

        x = pybamm.Variable("x")
        y = pybamm.Variable("y")

        model.rhs = {x: 4 * x - 2 * y, y: 3 * x - y}
        model.initial_conditions = {x: pybamm.Scalar(1), y: pybamm.Scalar(2)}
        model.variables = {"x": x, "y": y}

        sim = pybamm.Simulation(model)

        export_from_sim = pybamm.DiffSLExport(sim).to_diffeq(outputs=["x"])

        assert sim.built_model is not None

        export_from_model = pybamm.DiffSLExport(sim.built_model).to_diffeq(
            outputs=["x"]
        )

        assert export_from_sim == export_from_model

    def test_simulation_with_legacy_experiment_errors(self):
        experiment = pybamm.Experiment(
            [
                "Discharge at C/20 for 1 hour",
                "Rest for 10 minutes",
                "Charge at C/20 until 4.1 V",
            ]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.CasadiSolver(),
            experiment_model_mode="legacy",
        )

        with pytest.raises(ValueError, match="experiment_model_mode='unified'"):
            pybamm.DiffSLExport(sim).to_diffeq(outputs=["Voltage [V]"])

    def test_simulation_with_unified_experiment_uses_model_index(self):
        experiment = pybamm.Experiment(
            [
                "Discharge at C/20 for 1 hour",
                "Rest for 10 minutes",
                "Charge at C/20 until 4.1 V",
            ]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.CasadiSolver(),
            experiment_model_mode="unified",
        )
        sim.build_for_experiment()

        output_name = next(iter(sim._built_experiment_model.variables))
        export = pybamm.DiffSLExport(sim).to_diffeq(outputs=[output_name])

        assert sim._built_experiment_model is not None
        assert "experimentstepindex" not in export
        assert "[N]" in export
        assert "steptime0_i" in export
        assert "steptime0" in export.split("u_i {", 1)[1].split("}", 1)[0]
        assert "heaviside" in export
        assert "(event" in export and "_i * varying" in export
        assert "3600 - steptime0_i" in export
        assert "600 - steptime0_i" in export
        assert "4.099" in export

        reset_parts = export.split("reset_i {\n", 1)
        assert len(reset_parts) > 1
        assert "u_i[0:" in reset_parts[1]

    def test_simulation_with_unified_experiment_padding_rests_use_model_index(self):
        experiment = pybamm.Experiment(
            [
                pybamm.step.string(
                    "Discharge at 0.5C for 1 hour",
                    start_time=datetime(2023, 1, 1, 8, 0, 0),
                ),
                pybamm.step.string(
                    "Rest for 30 minutes",
                    start_time=datetime(2023, 1, 1, 10, 0, 0),
                ),
                pybamm.step.string(
                    "Charge at 0.5C for 1 hour",
                    start_time=datetime(2023, 1, 1, 12, 0, 0),
                ),
            ]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.CasadiSolver(),
            experiment_model_mode="unified",
        )
        sim.build_for_experiment()

        assert sim._experiment_includes_padding_rest is True

        output_name = next(iter(sim._built_experiment_model.variables))
        export = pybamm.DiffSLExport(sim).to_diffeq(outputs=[output_name])

        assert sim._built_experiment_model is not None
        assert "experimentstepindex" not in export
        assert "[N]" in export
        assert "steptime0_i" in export
        assert "3600 - steptime0_i" in export
        assert "heaviside" in export

    def test_conditional_scalar_export_uses_branch_vector(self):
        model = pybamm.BaseModel()

        x = pybamm.Variable("x")
        selector = pybamm.InputParameter(pybamm.Simulation._STEP_INDEX_INPUT)
        special = pybamm.Conditional(selector, x + 1, x + 2)

        model.rhs = {x: special}
        model.initial_conditions = {x: pybamm.Scalar(1)}
        model.variables = {"special": special}

        disc = pybamm.Discretisation()
        model = disc.process_model(model)

        export = pybamm.DiffSLExport(model).to_diffeq(outputs=["special"])

        assert "[N]" in export
        assert "(2 + x_i)" in export

    def test_conditional_vector_export_not_implemented(self):
        model = pybamm.BaseModel()

        u = pybamm.StateVector(slice(0, 2))
        selector = pybamm.InputParameter(pybamm.Simulation._STEP_INDEX_INPUT)
        special = pybamm.Conditional(
            selector,
            pybamm.Vector(np.array([1, 2])),
            pybamm.Vector(np.array([3, 4])),
        )

        model.rhs = {u: special}
        model.initial_conditions = {u: pybamm.Vector(np.array([0, 0]))}
        model.variables = {"special": special}

        with pytest.raises(
            NotImplementedError, match="only supports scalar Conditionals"
        ):
            pybamm.DiffSLExport(model).to_diffeq(outputs=["special"])

    def test_init_rejects_invalid_model(self):
        with pytest.raises(
            TypeError, match=r"must be a pybamm\.BaseModel or pybamm\.Simulation"
        ):
            pybamm.DiffSLExport(42)

    def test_output_specific_input_parameter(self):
        model = pybamm.BaseModel()
        x = pybamm.Variable("x")
        extra = pybamm.InputParameter("extra_param")
        model.rhs = {x: x}
        model.initial_conditions = {x: pybamm.Scalar(1)}
        model.variables = {"x": x, "special": x + extra}
        disc = pybamm.Discretisation()
        disc.process_model(model)
        export = pybamm.DiffSLExport(model).to_diffeq(outputs=["special"])
        assert "extra_param" in export

    def test_map_inputs_basic(self, model):
        exporter = pybamm.DiffSLExport(model)
        result = exporter.map_inputs({"p": 3.14})
        assert isinstance(result, np.ndarray)
        assert result.shape == (1,)
        assert result[0] == 3.14

    def test_map_inputs_no_outputs(self, model):
        exporter = pybamm.DiffSLExport(model)
        result = exporter.map_inputs({"p": 1.0}, outputs=None)
        assert result[0] == 1.0

    def test_map_inputs_empty_model(self):
        model = pybamm.BaseModel()
        x = pybamm.Variable("x")
        model.rhs = {x: x}
        model.initial_conditions = {x: pybamm.Scalar(1)}
        model = pybamm.Discretisation().process_model(model)
        exporter = pybamm.DiffSLExport(model)
        result = exporter.map_inputs({})
        assert isinstance(result, np.ndarray)
        assert result.size == 0

    def test_map_inputs_missing_key_raises(self, model):
        exporter = pybamm.DiffSLExport(model)
        with pytest.raises(KeyError, match="not found in inputs dict"):
            exporter.map_inputs({})

    def test_map_inputs_output_specific(self):
        model = pybamm.BaseModel()
        x = pybamm.Variable("x")
        extra = pybamm.InputParameter("extra_param")
        model.rhs = {x: x}
        model.initial_conditions = {x: pybamm.Scalar(1)}
        model.variables = {"x": x, "extra_out": x + extra}
        disc = pybamm.Discretisation()
        disc.process_model(model)
        exporter = pybamm.DiffSLExport(model)
        result = exporter.map_inputs({"extra_param": 2.0}, outputs=["extra_out"])
        assert result[0] == 2.0

    def test_reg_power_with_non_scalar_exponent(self):
        model = pybamm.BaseModel()
        x = pybamm.Variable("x")
        a = pybamm.InputParameter("a")
        rp = pybamm.reg_power(x, a, scale=pybamm.Scalar(2))
        model.rhs = {x: rp}
        model.initial_conditions = {x: pybamm.Scalar(1)}
        model.variables = {"rp": rp}
        disc = pybamm.Discretisation()
        disc.process_model(model)
        export = pybamm.DiffSLExport(model).to_diffeq(outputs=["rp"])
        assert "(a - 1) / 2" in export

    def test_map_inputs_invalid_output_raises(self, model):
        exporter = pybamm.DiffSLExport(model)
        with pytest.raises(ValueError, match="output nonexistent not in model"):
            exporter.map_inputs({}, outputs=["nonexistent"])

    def test_map_inputs_processed_variable_path(self, model):
        exporter = pybamm.DiffSLExport(model)
        result = exporter.map_inputs({"p": 1.0}, outputs=["x"])
        assert result[0] == 1.0

    def test_map_inputs_with_symbol_processor(self):
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            solver=pybamm.CasadiSolver(),
        )
        sim.build()
        exporter = pybamm.DiffSLExport(sim)
        result = exporter.map_inputs({}, outputs=["Terminal voltage [V]"])
        assert len(result) >= 0

    def test_map_inputs_diffsl_transformed_name(self):
        model = pybamm.BaseModel()
        x = pybamm.Variable("x")
        inp = pybamm.InputParameter("Test param")
        model.rhs = {x: inp * x}
        model.initial_conditions = {x: pybamm.Scalar(1)}
        model.variables = {"x": x}
        disc = pybamm.Discretisation()
        disc.process_model(model)
        exporter = pybamm.DiffSLExport(model)
        result = exporter.map_inputs({"testparam": 2.0})
        assert result[0] == 2.0

    def test_unified_experiment_duplicate_steps(self):
        experiment = pybamm.Experiment(
            [
                "Discharge at C/20 for 1 hour",
                "Rest for 10 minutes",
                "Discharge at C/20 for 1 hour",
            ]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.CasadiSolver(),
            experiment_model_mode="unified",
        )
        exporter = pybamm.DiffSLExport(sim)
        output_name = next(iter(exporter.model.variables))
        export = exporter.to_diffeq(outputs=[output_name])

        assert "[N]" in export
        assert "steptime0_i" in export
        assert "3600 - steptime0_i" in export
        assert "600 - steptime0_i" in export
        assert "heaviside" in export

    def test_unified_experiment_padding_duplicate_steps(self):
        experiment = pybamm.Experiment(
            [
                pybamm.step.string(
                    "Discharge at 0.5C for 1 hour",
                    start_time=datetime(2023, 1, 1, 8, 0, 0),
                ),
                pybamm.step.string(
                    "Rest for 30 minutes",
                    start_time=datetime(2023, 1, 1, 10, 0, 0),
                ),
                pybamm.step.string(
                    "Discharge at 0.5C for 1 hour",
                    start_time=datetime(2023, 1, 1, 12, 0, 0),
                ),
            ]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.CasadiSolver(),
            experiment_model_mode="unified",
        )
        exporter = pybamm.DiffSLExport(sim)
        assert sim._experiment_includes_padding_rest is True

        output_name = next(iter(exporter.model.variables))
        export = exporter.to_diffeq(outputs=[output_name])

        assert "[N]" in export
        assert "steptime0_i" in export
        assert "3600 - steptime0_i" in export
        assert "heaviside" in export

    def test_unified_experiment_padding_rest_uses_padding_branch(self):
        experiment = pybamm.Experiment(
            [
                pybamm.step.string(
                    "Discharge at C/20 for 60 seconds",
                    start_time=datetime(2023, 1, 1, 8, 0, 0),
                ),
                pybamm.step.string(
                    "Discharge at C/20 for 60 seconds",
                    start_time=datetime(2023, 1, 1, 8, 2, 0),
                ),
            ]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.CasadiSolver(),
            experiment_model_mode="unified",
        )
        exporter = pybamm.DiffSLExport(sim)
        output_name = next(iter(exporter.model.variables))
        export = exporter.to_diffeq(outputs=[output_name])

        assert export.count("60 - steptime0_i") == 3
        first_step = export.index("_i[N])")
        padding_rest = export.index("currentvariablea_i),", first_step)
        second_step = export.index("_i[N])", padding_rest)

        assert first_step < padding_rest < second_step

    def test_unified_experiment_repeating_cycle(self):
        experiment = pybamm.Experiment(
            [
                "Discharge at C/5 for 10 hours or until 3.3 V",
                "Rest for 1 hour",
                "Charge at 1 A until 4.1 V",
                "Hold at 4.1 V until 10 mA",
                "Rest for 1 hour",
            ]
            * 10
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.CasadiSolver(),
            experiment_model_mode="unified",
        )
        exporter = pybamm.DiffSLExport(sim)
        output_name = next(iter(exporter.model.variables))
        export = exporter.to_diffeq(outputs=[output_name])

        assert len(sim.experiment.steps) == 50
        assert "[N]" in export
        assert "steptime0_i" in export

        assert export.count("heaviside") >= 1
        assert "(event" in export and "_i * varying" in export
        assert "36000 - steptime0_i" in export
        assert export.count("36000 - steptime0_i") == 1
        assert "3.2999" in export
        assert "86400 - steptime0_i" in export
        assert "4.099" in export
        assert "0.010" in export

    def test_unified_experiment_schedule_cycle_preserves_step_durations(self):
        experiment = pybamm.Experiment(
            [
                "Discharge at C/20 for 60 seconds",
                "Rest for 10 seconds",
                "Discharge at C/20 for 120 seconds",
                "Rest for 20 seconds",
            ]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.CasadiSolver(),
            experiment_model_mode="unified",
        )
        exporter = pybamm.DiffSLExport(sim)
        output_name = next(iter(exporter.model.variables))
        export = exporter.to_diffeq(outputs=[output_name])

        assert "60 - steptime0_i" in export
        assert "10 - steptime0_i" in export
        assert "120 - steptime0_i" in export
        assert "20 - steptime0_i" in export

    def test_unified_experiment_schedule_preserves_step_target_values(self):
        experiment = pybamm.Experiment(
            [
                pybamm.step.c_rate(0.5, duration=10),
                pybamm.step.c_rate(1.0, duration=10),
            ]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.CasadiSolver(),
            experiment_model_mode="unified",
        )
        exporter = pybamm.DiffSLExport(sim)
        output_name = next(iter(exporter.model.variables))
        export = exporter.to_diffeq(outputs=[output_name])

        assert export.count("10 - steptime0_i") == 2

    def test_unified_experiment_model_without_ambient_temperature(self):
        model = pybamm.BaseModel()
        temperature = pybamm.Variable("Temperature [K]")
        current = pybamm.FunctionParameter(
            "Current function [A]", {"Time [s]": pybamm.t}
        )
        model.rhs = {temperature: current / 1000}
        model.initial_conditions = {temperature: 300}
        model.variables = {"Temperature [K]": temperature}
        experiment = pybamm.Experiment(
            ["Discharge at 2 A for 10 seconds", "Rest for 20 seconds"]
        )
        sim = pybamm.Simulation(
            model,
            parameter_values=pybamm.ParameterValues({"Current function [A]": 1}),
            experiment=experiment,
            experiment_model_mode="unified",
        )
        export = pybamm.DiffSLExport(sim).to_diffeq(outputs=["Temperature [K]"])

        assert "10 - steptime0_i" in export
        assert "20 - steptime0_i" in export
        assert "ambienttemperature" not in export

    def test_unified_experiment_control_step_value_tensors(self):
        model = pybamm.BaseModel()
        temperature = pybamm.Variable("Temperature [K]")
        heating = pybamm.Parameter("Heating power [W]")
        cooling = pybamm.Parameter("Cooling power [W]")
        model.rhs = {temperature: (heating - cooling) / 1000}
        model.initial_conditions = {temperature: 300}
        model.variables = {"Temperature [K]": temperature}
        experiment = pybamm.Experiment(
            [
                pybamm.step.ControlStep(
                    {"Heating power [W]": 100, "Cooling power [W]": 5}, duration=10
                ),
                pybamm.step.ControlStep(
                    {"Heating power [W]": 0, "Cooling power [W]": 7}, duration=20
                ),
            ]
        )
        sim = pybamm.Simulation(
            model,
            parameter_values=pybamm.ParameterValues(
                {"Heating power [W]": 0, "Cooling power [W]": 0}
            ),
            experiment=experiment,
            experiment_model_mode="unified",
        )
        export = pybamm.DiffSLExport(sim).to_diffeq(outputs=["Temperature [K]"])

        # Each control reads its per-step targets from its own tensor
        assert "constantStepTargetValueheatingpowerw_i {\n  100,\n  0,\n}" in export
        assert "constantStepTargetValuecoolingpowerw_i {\n  5,\n  7,\n}" in export
        assert "constantStepTargetValueheatingpowerw_i[N]" in export
        assert "constantStepTargetValuecoolingpowerw_i[N]" in export
        # The targets are not left as inputs of the exported model
        assert "experimentstepvalue" not in export
        assert "in_i" not in export
        # No step drives a current, so there is no tensor of current targets
        assert "constantStepTargetValue_i" not in export

    def test_unified_experiment_control_names_that_sanitise_alike(self):
        model = pybamm.BaseModel()
        temperature = pybamm.Variable("Temperature [K]")
        heating = pybamm.Parameter("Heat in [W]")
        cooling = pybamm.Parameter("Heat-in [W]")
        model.rhs = {temperature: (heating - cooling) / 1000}
        model.initial_conditions = {temperature: 300}
        model.variables = {"Temperature [K]": temperature}
        experiment = pybamm.Experiment(
            [
                pybamm.step.ControlStep(
                    {"Heat in [W]": 1, "Heat-in [W]": 2}, duration=10
                ),
                pybamm.step.ControlStep(
                    {"Heat in [W]": 3, "Heat-in [W]": 4}, duration=20
                ),
            ]
        )
        sim = pybamm.Simulation(
            model,
            parameter_values=pybamm.ParameterValues(
                {"Heat in [W]": 0, "Heat-in [W]": 0}
            ),
            experiment=experiment,
            experiment_model_mode="unified",
        )
        export = pybamm.DiffSLExport(sim).to_diffeq(outputs=["Temperature [K]"])

        # Both controls sanitise to "heatinw" but keep their own targets
        assert "constantStepTargetValueheatinw_i {\n  1,\n  3,\n}" in export
        assert "constantStepTargetValueheatinw2_i {\n  2,\n  4,\n}" in export
        assert "constantStepTargetValueheatinw_i[N]" in export
        assert "constantStepTargetValueheatinw2_i[N]" in export

    def test_unified_experiment_step_temperatures(self):
        model = pybamm.BaseModel()
        temperature = pybamm.Variable("Temperature [K]")
        ambient_temperature = pybamm.Parameter("Ambient temperature [K]")
        # Reading the current lets a step without a temperature act on the model
        current = pybamm.FunctionParameter(
            "Current function [A]", {"Time [s]": pybamm.t}
        )
        model.rhs = {temperature: (ambient_temperature - temperature) / 10 + current}
        model.initial_conditions = {temperature: 300}
        model.variables = {
            "Temperature [K]": temperature,
            "Ambient temperature [K]": ambient_temperature,
        }
        experiment = pybamm.Experiment(
            [
                pybamm.step.string("Rest for 20 seconds", temperature="30 oC"),
                "Rest for 20 seconds",
                pybamm.step.string("Rest for 20 seconds", temperature="40 oC"),
            ]
        )
        sim = pybamm.Simulation(
            model,
            parameter_values=pybamm.ParameterValues(
                {"Ambient temperature [K]": 290, "Current function [A]": 0}
            ),
            experiment=experiment,
            experiment_model_mode="unified",
        )
        export = pybamm.DiffSLExport(sim, float_precision=6).to_diffeq(
            outputs=["Temperature [K]", "Ambient temperature [K]"]
        )

        # Each step sets its own temperature, or keeps the parameter value
        tensor = "constantStepTargetValueambienttemperaturek_i"
        assert f"{tensor} {{\n  303.15,\n  290,\n  313.15,\n}}" in export
        assert f"{tensor}[N]" in export
        # Neither the equations nor the outputs leave it as an input of the model
        assert "in_i" not in export

    @pytest.mark.parametrize(
        ("name", "variable_name"),
        [
            ("Voltage [V]", "voltagev"),
            ("Relative humidity [%]", "relativehumidity"),
            ("Heat in, out [W]", "heatinoutw"),
            ("Temperature [°C]", "temperaturec"),
        ],
    )
    def test_to_variable_name(self, name, variable_name):
        to_variable_name = pybamm.expression_tree.operations.diffsl.to_variable_name
        assert to_variable_name(name) == variable_name

    def test_unified_experiment_step_value_tensor_values(self):
        experiment = pybamm.Experiment(
            [
                pybamm.step.c_rate(0.5, duration=10),
                pybamm.step.c_rate(1.0, duration=10),
            ]
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=experiment,
            solver=pybamm.CasadiSolver(),
            experiment_model_mode="unified",
        )
        exporter = pybamm.DiffSLExport(sim)
        output_name = next(iter(exporter.model.variables))
        export = exporter.to_diffeq(outputs=[output_name])

        assert len(exporter._schedule_states) == 2
        assert all(s.model_branch_index == 0 for s in exporter._schedule_states)

        sorted_states = sorted(
            exporter._schedule_states, key=lambda s: s.schedule_index
        )
        v0 = sorted_states[0].target_values[exporter.STEP_VALUE_TENSOR_NAME]
        v1 = sorted_states[1].target_values[exporter.STEP_VALUE_TENSOR_NAME]
        assert v0 < v1

        assert "experimentstepvalue" not in export
        assert "_i[N]" in export

        s0 = f"{v0:.{exporter.float_precision}g}"
        s1 = f"{v1:.{exporter.float_precision}g}"
        pos0 = export.index(s0)
        pos1 = export.index(s1)
        assert pos0 < pos1

    def _interpolant_ode(self, x_data, f_data, name):
        # Minimal ODE whose RHS is an Interpolant of the state variable:
        #   dy/dt = -interp(y),  y(0) = 0.5
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        interp = pybamm.Interpolant(x_data, f_data, y, name=name)
        model.rhs = {y: -interp}
        model.initial_conditions = {y: pybamm.Scalar(0.5)}
        model.variables = {"y": y, name: interp}
        pybamm.Discretisation().process_model(model)
        return model

    def test_interpolant_1d_exports_interp1d(self):
        # A 1D Interpolant becomes a DiffSL interp1d call over declared table
        # tensors, with no raw Interpolant node left in the source.
        x = np.linspace(0.0, 1.0, 12)
        model = self._interpolant_ode(x, 2.0 * x + 1.0, "ramp")
        export = pybamm.DiffSLExport(model).to_diffeq(outputs=["y"])
        assert "interpolant" not in export.lower()
        assert "interp1d(" in export

    @pytest.mark.parametrize("interpolator", ["cubic", "pchip"])
    def test_spline_interpolant_not_supported(self, interpolator):
        # interp1d is piecewise linear, so a spline must not be exported as one
        x = np.linspace(0.0, 1.0, 12)
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        interp = pybamm.Interpolant(
            x, x**2, y, name="square", interpolator=interpolator
        )
        model.rhs = {y: -interp}
        model.initial_conditions = {y: pybamm.Scalar(0.5)}
        model.variables = {"y": y}
        pybamm.Discretisation().process_model(model)
        with pytest.raises(NotImplementedError, match=f"{interpolator} Interpolant"):
            pybamm.DiffSLExport(model).to_diffeq(outputs=["y"])

    def test_vector_valued_interpolant_not_supported(self):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        x = np.linspace(0.0, 1.0, 5)
        interp = pybamm.Interpolant(
            x, np.column_stack([x, x**2]), pybamm.t, name="pair"
        )
        model.rhs = {y: pybamm.Scalar(0.0)}
        model.initial_conditions = {y: pybamm.Scalar(0.5)}
        model.variables = {"y": y, "pair": interp}
        pybamm.Discretisation().process_model(model)
        with pytest.raises(NotImplementedError, match="vector-valued Interpolant"):
            pybamm.DiffSLExport(model).to_diffeq(outputs=["pair"])

    def test_continuous_interpolant_exports_no_steps(self):
        # Round-off in the slopes must not turn continuous knots into steps
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        x = np.linspace(0.0, 1.0, 200)
        model.rhs = {y: pybamm.Interpolant(x, np.sin(7 * x), pybamm.t, name="sine")}
        model.initial_conditions = {y: pybamm.Scalar(0.0)}
        model.variables = {"y": y}
        pybamm.Discretisation().process_model(model)
        assert "heaviside" not in pybamm.DiffSLExport(model).to_diffeq(outputs=["y"])

    def test_column_data_interpolant_exports(self):
        # Scalar data stored as an (n, 1) column is not vector-valued
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        x = np.linspace(0.0, 1.0, 5)
        interp = pybamm.Interpolant(x, x[:, np.newaxis], pybamm.t, name="column")
        model.rhs = {y: interp}
        model.initial_conditions = {y: pybamm.Scalar(0.0)}
        model.variables = {"y": y}
        pybamm.Discretisation().process_model(model)
        assert "interp1d(" in pybamm.DiffSLExport(model).to_diffeq(outputs=["y"])

    @staticmethod
    def _eval_diffsl_interp(expr, q_val, x_vals, y_vals, y_tensor_name):
        # Evaluate the emitted DiffSL interp1d/blend expression in Python to verify
        # numerical equivalence against pybamm.Interpolant.evaluate().
        from pybamm.expression_tree.operations.diffsl import _interp_tensor_name

        xs_name = _interp_tensor_name("x", x_vals)
        ns = {
            "min": min,
            "max": max,
            "heaviside": lambda v: 1.0 if v >= 0.0 else 0.0,
            "interp1d": lambda xs, ys, q: float(np.interp(q, xs, ys)),
            "q": float(q_val),
            f"{xs_name}_i": [float(v) for v in x_vals],
            f"{y_tensor_name}_i": [float(v) for v in y_vals],
        }
        return eval(expr, {"__builtins__": {}}, ns)

    def test_interpolant_symbolic_y_input_parameters(self):
        x = np.array([0.0, 0.25, 0.75, 1.0])
        values = [pybamm.InputParameter(f"v{i}") for i in range(4)]
        y_sym = pybamm.numpy_concatenation(*values)
        model = self._interpolant_ode(x, y_sym, "fitted")
        export = pybamm.DiffSLExport(model).to_diffeq(outputs=["y", "fitted"])

        assert "interpolant" not in export.lower()
        assert "interp1d(" in export
        for i in range(4):
            assert f"v{i} = 1," in export

        # Verify numerical equivalence across extrapolation, interior, and knots
        from pybamm.expression_tree.operations.diffsl import (
            _symbolic_interpolant_to_diffeq,
        )

        interp = pybamm.Interpolant(x, y_sym, pybamm.InputParameter("q"), name="fitted")
        expr = _symbolic_interpolant_to_diffeq(interp, "q", "varying0", 20)
        assert "interp1d(" in expr
        y_nums = [1.5, -0.5, 2.0, 4.0]
        inputs = {f"v{i}": y_nums[i] for i in range(4)}
        for q_val in [-0.3, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.4]:
            expected = interp.evaluate(inputs={**inputs, "q": q_val}).item()
            actual = self._eval_diffsl_interp(expr, q_val, x, y_nums, "varying0")
            assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)

    def test_interpolant_symbolic_y_state_expression(self):
        # Symbolic y can also be a general expression over state variables
        x = np.array([0.0, 0.5, 1.0])
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        y_vals = pybamm.numpy_concatenation(y, 2 * y + 1, 3 * y)
        interp = pybamm.Interpolant(x, y_vals, pybamm.t, name="state_table")
        model.rhs = {y: -interp}
        model.initial_conditions = {y: pybamm.Scalar(0.5)}
        model.variables = {"y": y, "state_table": interp}
        pybamm.Discretisation().process_model(model)

        export = pybamm.DiffSLExport(model).to_diffeq(outputs=["y", "state_table"])
        assert "interpolant" not in export.lower()
        assert "interp1d(" in export
        assert "varying1_i" in export

    def test_interpolant_symbolic_y_vector_expression(self):
        # Non-concatenation symbolic y (e.g. scaled Vector) is hoisted too
        x = np.array([0.0, 0.5, 1.0])
        scale = pybamm.InputParameter("scale")
        y_vals = scale * pybamm.Vector([1.0, 2.0, 3.0])
        model = self._interpolant_ode(x, y_vals, "vec_table")

        export = pybamm.DiffSLExport(model).to_diffeq(outputs=["y", "vec_table"])
        assert "interpolant" not in export.lower()
        assert "interp1d(" in export
        assert "scale = 1," in export
        assert "_i[0]" in export
        assert "_i[2]" in export

    @pytest.mark.parametrize(
        "x",
        [
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 0.5, 0.5, 1.0]),
            np.array([0.0, 1.0, 1.0]),
            np.array([0.5, 0.5]),
        ],
    )
    def test_interpolant_symbolic_y_steps_match_evaluate(self, x):
        from pybamm.expression_tree.operations.diffsl import (
            _symbolic_interpolant_to_diffeq,
        )

        values = [pybamm.InputParameter(f"v{i}") for i in range(len(x))]
        y_sym = pybamm.numpy_concatenation(*values)
        interp = pybamm.Interpolant(x, y_sym, pybamm.InputParameter("q"), name="step")
        expr = _symbolic_interpolant_to_diffeq(interp, "q", "varying0", 20)
        assert "interp1d(" not in expr
        y_nums = [float(i + 1) * 1.25 for i in range(len(x))]
        inputs = {f"v{i}": y_nums[i] for i in range(len(x))}

        for q_val in [-0.2, 0.0, 0.25, 0.5, 0.75, 1.0, 1.3]:
            expected = interp.evaluate(inputs={**inputs, "q": q_val}).item()
            actual = self._eval_diffsl_interp(expr, q_val, x, y_nums, "varying0")
            assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)

    def test_interpolant_2d_exports_interp1d(self):
        # 2D Interpolant exports via successive 1D interpolation (interp1d along
        # the inner axis, linear blend along the outer).
        x1 = np.linspace(0.0, 1.0, 5)
        x2 = np.linspace(0.0, 1.0, 5)
        f = np.add.outer(x1, 2.0 * x2)  # shape (5, 5)
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        b = pybamm.Variable("b")
        interp = pybamm.Interpolant([x1, x2], f, (a, b), name="grid")
        model.rhs = {a: -interp, b: pybamm.Scalar(0.0)}
        model.initial_conditions = {a: pybamm.Scalar(0.5), b: pybamm.Scalar(0.5)}
        model.variables = {"a": a, "b": b}
        pybamm.Discretisation().process_model(model)
        export = pybamm.DiffSLExport(model).to_diffeq(outputs=["a"])

        assert "interpolant" not in export.lower()
        assert "interp1d(" in export

    def test_interpolant_3d_not_supported(self):
        # 3D+ Interpolants have no interp2d/interp3d yet, so export raises.
        x = [np.linspace(0.0, 1.0, 3)] * 3
        f = np.zeros((3, 3, 3))
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        b = pybamm.Variable("b")
        c = pybamm.Variable("c")
        interp = pybamm.Interpolant(x, f, (a, b, c), name="grid3d")
        model.rhs = {a: -interp, b: pybamm.Scalar(0.0), c: pybamm.Scalar(0.0)}
        model.initial_conditions = {
            a: pybamm.Scalar(0.5),
            b: pybamm.Scalar(0.5),
            c: pybamm.Scalar(0.5),
        }
        model.variables = {"a": a}
        pybamm.Discretisation().process_model(model)
        with pytest.raises(NotImplementedError, match="3D Interpolant"):
            pybamm.DiffSLExport(model).to_diffeq(outputs=["a"])
