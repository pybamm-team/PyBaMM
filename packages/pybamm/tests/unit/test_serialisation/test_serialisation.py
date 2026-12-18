#
# Tests for the serialisation class
#

import copy
import json
import os
import re
import sys
import tempfile
import types
import warnings
from datetime import datetime
from pathlib import Path
from unittest.mock import mock_open, patch

import numpy as np
import pytest

import pybamm
import pybamm.expression_tree.operations.serialise_kernel as sk
from pybamm.expression_tree.operations.serialise import (
    ExpressionFunctionParameter,
    Serialise,
    convert_function_to_symbolic_expression,
    convert_symbol_from_json,
    convert_symbol_to_json,
)
from pybamm.models.full_battery_models.lithium_ion.basic_dfn import BasicDFN
from pybamm.models.full_battery_models.lithium_ion.basic_spm import BasicSPM


def _make_base_class_unimportable(data, name, mro=None):
    """Set a serialised model's base class to the unimportable ``name``, ahead of
    ``mro`` (default: the recorded MRO)."""
    model = data["model"]
    model["base_class"] = name
    model["base_class_mro"] = [name, *(model["base_class_mro"] if mro is None else mro)]


class _CallOnlyGenerator(pybamm.MeshGenerator):
    """Generator that keeps MeshGenerator.__init__ and only overrides __call__."""

    def __call__(self, lims, npts):
        return super().__call__(lims, npts)


class _ExtraParamsGenerator(pybamm.MeshGenerator):
    """Generator whose submesh params do not come from its constructor."""

    def __init__(self, label):
        super().__init__(pybamm.Uniform1DSubMesh)
        self.label = label

    def generator_params(self):
        return {"label": self.label}


class _CoordSysParamsMixin:
    """Mixin that supplies generator_params for an UnstructuredMeshGenerator."""

    def generator_params(self):
        return {"coord_sys": self.coord_sys, "element_type": self._element_type}


class _MixinParamsGenerator(_CoordSysParamsMixin, pybamm.UnstructuredMeshGenerator):
    """Generator that takes generator_params from a mixin ahead of its base."""


class _BaseInitWithParamsGenerator(pybamm.MeshGenerator):
    """Generator that keeps MeshGenerator.__init__ but returns params."""

    def generator_params(self):
        return {"spacing": 2}


class _NeedsArgumentModel(pybamm.BaseModel):
    """Model that cannot be built without an argument."""

    def __init__(self, required):
        super().__init__()


class TestSerialiseModels:
    def test_user_defined_model_recreaction(self):
        # Start with a base model
        model = pybamm.BaseModel()

        # Define the variables and parameters
        x = pybamm.SpatialVariable("x", domain="rod", coord_sys="cartesian")
        T = pybamm.Variable("Temperature", domain="rod")
        k = pybamm.Parameter("Thermal diffusivity")

        # Write the governing equations
        N = -k * pybamm.grad(T)  # Heat flux
        Q = 1 - pybamm.Function(np.abs, x - 1)  # Source term
        dTdt = -pybamm.div(N) + Q
        model.rhs = {T: dTdt}  # add to model

        # Add the boundary and initial conditions
        model.boundary_conditions = {
            T: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(0), "Dirichlet"),
            }
        }
        model.initial_conditions = {T: 2 * x - x**2}

        # Add desired output variables, geometry, parameters
        model.variables = {"Temperature": T, "Heat flux": N, "Heat source": Q}
        geometry = {"rod": {x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(2)}}}
        param = pybamm.ParameterValues({"Thermal diffusivity": 0.75})

        # Process model and geometry
        param.process_model(model)
        param.process_geometry(geometry)

        # Pick mesh, spatial method, and discretise
        submesh_types = {"rod": pybamm.Uniform1DSubMesh}
        var_pts = {x: 30}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        spatial_methods = {"rod": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        # Solve
        solver = pybamm.ScipySolver()
        t = np.linspace(0, 1, 100)
        solution = solver.solve(model, t)

        model.save_model("heat_equation", mesh=mesh)
        new_model = pybamm.load_model("heat_equation.json")

        new_solver = pybamm.ScipySolver()
        new_solution = new_solver.solve(new_model, t)

        for x, _ in enumerate(solution.all_ys):
            np.testing.assert_allclose(
                solution.all_ys[x], new_solution.all_ys[x], rtol=1e-7, atol=1e-6
            )
        os.remove("heat_equation.json")


class TestSerialise:
    def test_deconstruct_pybamm_dicts(self, mocker):
        """tests serialisation of dictionaries with pybamm classes as keys"""

        x = pybamm.SpatialVariable("x", "negative electrode")

        test_dict = {"rod": {x: {"min": 0.0, "max": 2.0}}}

        # Symbol keys now serialise through the kernel: canonical $type tag, no
        # py/object / py/id / id, and empty children are omitted.
        ser_dict = {
            "rod": {
                "symbol_x": {
                    "$type": "pybamm.expression_tree.independent_variable.SpatialVariable",
                    "name": "x",
                    "domains": {
                        "primary": ["negative electrode"],
                        "secondary": [],
                        "tertiary": [],
                        "quaternary": [],
                    },
                    "coord_sys": None,
                    "direction": None,
                },
                "x": {"min": 0.0, "max": 2.0},
            }
        }

        assert Serialise()._deconstruct_pybamm_dicts(test_dict) == ser_dict

    def test_reconstruct_pybamm_dict(self, mocker):
        x = pybamm.SpatialVariable("x", "negative electrode")

        test_dict = {"rod": {x: {"min": 0.0, "max": 2.0}}}

        ser_dict = {
            "rod": {
                "symbol_x": {
                    "py/object": "pybamm.expression_tree.independent_variable.SpatialVariable",
                    "py/id": mocker.ANY,
                    "name": "x",
                    "id": mocker.ANY,
                    "domains": {
                        "primary": ["negative electrode"],
                        "secondary": [],
                        "tertiary": [],
                        "quaternary": [],
                    },
                    "children": [],
                },
                "x": {"min": 0.0, "max": 2.0},
            }
        }

        new_dict = Serialise()._reconstruct_pybamm_dict(ser_dict)

        assert new_dict == test_dict

        # test recreation if not passed a dict
        test_list = ["left", "right"]
        new_list = Serialise()._reconstruct_pybamm_dict(test_list)

        assert test_list == new_list

    def test_reconstruct_pybamm_dict_strips_prefix_only(self):
        # "y" is made entirely of characters in the set {s,y,m,b,o,l,_}, so a
        # char-set strip of "symbol_y" over-strips to "" instead of "y".
        y = pybamm.SpatialVariable("y", "current collector")

        test_dict = {"cc": {y: {"min": 0.0, "max": 1.0}}}
        ser_dict = Serialise()._deconstruct_pybamm_dicts(test_dict)

        assert Serialise()._reconstruct_pybamm_dict(ser_dict) == test_dict

    def test_convert_options(self):
        options_dict = {
            "current collector": "uniform",
            "particle phases": ["2", "1"],
            "open-circuit potential": [["single", "current sigmoid"], "single"],
        }

        options_result = {
            "current collector": "uniform",
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "current sigmoid"), "single"),
        }

        assert Serialise()._convert_options(options_dict) == options_result

    def test_save_load_model(self, mocker, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        model = pybamm.lithium_ion.SPM(name="test_spm")
        geometry = model.default_geometry
        param = model.default_parameter_values
        param.process_model(model)
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)

        # test error if not discretised
        with pytest.raises(
            NotImplementedError,
            match=r"PyBaMM can only serialise a discretised, ready-to-solve model",
        ):
            Serialise().save_model(model, filename="test_model")

        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)

        # default save
        Serialise().save_model(model, filename="test_model")
        assert os.path.exists("test_model.json")

        # default save where filename isn't provided
        fixed_dt = datetime(2025, 12, 25, 0, 0, 0)
        mocked_dt = mocker.patch("pybamm.expression_tree.operations.serialise.datetime")
        mocked_dt.now.return_value = fixed_dt
        Serialise().save_model(model)
        filename = "test_spm_" + fixed_dt.strftime("%Y_%m_%d-%p%I_%M") + ".json"
        assert os.path.exists(filename)
        os.remove(filename)

        # default load
        new_model = Serialise().load_model("test_model.json")

        # check new model solves
        new_solver = new_model.default_solver
        new_solution = new_solver.solve(new_model, [0, 3600])

        # check an error is raised when plotting the solution
        with pytest.raises(AttributeError):
            new_solution.plot()

        # load when specifying the battery model to use
        newest_model = Serialise().load_model("test_model.json")

        # Test for error if no model type is provided
        with open("test_model.json") as f:
            model_data = json.load(f)
            del model_data["$type"]

        with open("test_model.json", "w") as f:
            json.dump(model_data, f)

        with pytest.raises(TypeError):
            Serialise().load_model("test_model.json")

        os.remove("test_model.json")

        # check new model solves
        newest_solver = newest_model.default_solver
        newest_solver.solve(newest_model, [0, 3600])

    def test_save_model_encoding_failure_keeps_existing_file(self, mocker, tmp_path):
        existing = tmp_path / "model.json"
        existing.write_text("previous contents")
        mocker.patch.object(
            Serialise, "serialise_model", return_value={"value": object()}
        )

        with pytest.raises(TypeError, match=r"not JSON serializable"):
            Serialise().save_model(pybamm.BaseModel(), filename=str(tmp_path / "model"))

        assert existing.read_text() == "previous contents"

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_loaded_model_solves_with_its_saved_inputs(self, convert_to_format):
        model = pybamm.BaseModel()
        model.convert_to_format = convert_to_format
        y = pybamm.Variable("y")
        model.rhs = {y: -pybamm.InputParameter("rate") * y}
        model.initial_conditions = {y: pybamm.InputParameter("initial")}
        model.variables = {"scaled": y * pybamm.InputParameter("scale")}
        pybamm.Discretisation().process_model(model)

        loaded = Serialise().load_model(Serialise().serialise_model(model))
        inputs = {"initial": 2.0, "rate": 1.0}
        with pytest.raises(pybamm.SolverError, match="scale"):
            pybamm.IDAKLUSolver().solve(loaded, [0, 1], inputs=inputs)
        solution = pybamm.IDAKLUSolver().solve(
            loaded, [0, 1], inputs=inputs | {"scale": 3.0}
        )
        np.testing.assert_allclose(
            solution["scaled"](1), 6 * np.exp(-1), rtol=5e-4, atol=1e-6
        )

    def test_loaded_model_preserves_required_and_optional_inputs(self):
        model = pybamm.BaseModel()
        z = pybamm.Variable("z")
        model.algebraic = {z: z - pybamm.InputParameter("target")}
        model.initial_conditions = {z: 1}
        model.events = [pybamm.Event("cutoff", z - pybamm.InputParameter("limit"))]
        model.variables = {"scaled": z * pybamm.InputParameter("scale")}
        model.fixed_input_parameters = {
            pybamm.InputParameter("target"),
            pybamm.InputParameter("optional"),
        }
        pybamm.Discretisation().process_model(model)

        saved = Serialise().serialise_model(model)
        loaded = Serialise().load_model(saved)
        required = {"target", "limit", "scale"}
        for m in (model, loaded):
            assert {p.name for p in m.required_input_parameters} == required
            assert {p.name for p in m.input_parameters} == required | {"optional"}
        del saved["optional_input_parameters"]
        legacy = Serialise().load_model(saved)
        assert {p.name for p in legacy.required_input_parameters} == required

    @pytest.mark.parametrize("convert_to_format", ["python", "jax", "rust"])
    def test_discretised_model_round_trips_convert_to_format(self, convert_to_format):
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        model.rhs = {a: -a}
        model.initial_conditions = {a: 1}
        model.variables = {"a": a}
        pybamm.Discretisation().process_model(model)
        model.convert_to_format = convert_to_format

        data = json.loads(json.dumps(Serialise().serialise_model(model)))
        assert Serialise().load_model(data).convert_to_format == convert_to_format
        loaded = Serialise().load_model(data, battery_model=pybamm.BaseModel)
        assert loaded.convert_to_format == convert_to_format

        # files written before the key existed load with the model's default
        del data["convert_to_format"]
        assert Serialise().load_model(data).convert_to_format == "casadi"

    @pytest.mark.parametrize("convert_to_format", ["python", "jax", "rust"])
    def test_custom_model_round_trips_convert_to_format(self, convert_to_format):
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        model.rhs = {a: -a}
        model.initial_conditions = {a: 1}
        model.variables = {"a": a}
        model.convert_to_format = convert_to_format

        data = json.loads(json.dumps(Serialise.serialise_custom_model(model)))
        loaded = Serialise.load_custom_model(data)
        assert loaded.convert_to_format == convert_to_format

        del data["model"]["convert_to_format"]
        assert Serialise.load_custom_model(data).convert_to_format == "casadi"

    def _discretised_model_json(self):
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        model.rhs = {a: -a}
        model.initial_conditions = {a: 1}
        model.variables = {"a": a}
        pybamm.Discretisation().process_model(model)
        return json.loads(json.dumps(Serialise().serialise_model(model)))

    def _custom_model_json(self):
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        model.rhs = {a: -a}
        model.initial_conditions = {a: 1}
        model.variables = {"a": a}
        return json.loads(json.dumps(Serialise.serialise_custom_model(model)))

    def test_legacy_none_convert_to_format_loads_as_python(self):
        data = self._discretised_model_json()
        data["convert_to_format"] = None
        assert Serialise().load_model(data).convert_to_format == "python"
        loaded = Serialise().load_model(data, battery_model=pybamm.BaseModel)
        assert loaded.convert_to_format == "python"

        data = self._custom_model_json()
        data["model"]["convert_to_format"] = None
        assert Serialise.load_custom_model(data).convert_to_format == "python"

    @pytest.mark.parametrize("convert_to_format", [False, 0, ""])
    def test_invalid_convert_to_format_is_rejected_on_load(self, convert_to_format):
        data = self._discretised_model_json()
        data["convert_to_format"] = convert_to_format
        with pytest.raises(pybamm.OptionError, match="convert_to_format must be"):
            Serialise().load_model(data)

        data = self._custom_model_json()
        data["model"]["convert_to_format"] = convert_to_format
        with pytest.raises(pybamm.OptionError, match="convert_to_format must be"):
            Serialise.load_custom_model(data)

    def test_save_experiment_model_error(self):
        model = pybamm.lithium_ion.SPM()
        experiment = pybamm.Experiment(["Discharge at 1C for 1 hour"])
        sim = pybamm.Simulation(model, experiment=experiment)
        sim.solve()

        with pytest.raises(
            NotImplementedError,
            match=r"Serialising models coupled to experiments is not yet supported\.",
        ):
            sim.save_model("spm_experiment", mesh=False)

    def test_save_model_variables_argument_is_deprecated(self, tmp_path):
        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
        sim.build()
        with pytest.warns(DeprecationWarning, match=r"removed in 27\.2") as record:
            sim.save_model(str(tmp_path / "sim"), variables=True)
        assert record[0].filename == __file__
        loaded = pybamm.load_model(str(tmp_path / "sim.json"))
        assert "Voltage [V]" in loaded.get_processed_variables_dict()

        with pytest.warns(DeprecationWarning, match=r"removed in 27\.2") as record:
            sim.built_model.save_model(str(tmp_path / "model"), variables=True)
        assert record[0].filename == __file__

        # any explicit value warns, as the argument is going away
        with pytest.warns(DeprecationWarning, match=r"removed in 27\.2"):
            sim.save_model(str(tmp_path / "sim_false"), variables=False)

    def test_serialised_model_plotting(self):
        # models without a mesh
        model = pybamm.BaseModel()
        c = pybamm.Variable("c")
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables["c"] = c
        model.variables["2c"] = 2 * c

        # setup and discretise
        _ = pybamm.ScipySolver().solve(model, np.linspace(0, 1))

        assert set(model.get_processed_variables_dict().keys()) == set(
            model.variables.keys()
        )

        Serialise().save_model(
            model,
            filename="test_base_model",
        )

        new_model = Serialise().load_model("test_base_model.json")
        os.remove("test_base_model.json")

        assert set(new_model.get_processed_variables_dict().keys()) == set(
            model.variables.keys()
        )

        new_solution = pybamm.ScipySolver().solve(new_model, np.linspace(0, 1))

        # check dynamic plot loads
        new_solution.plot(["c", "2c"], show_plot=False)

        # models with a mesh ----------------
        model = pybamm.lithium_ion.SPM(name="test_spm_plotting")
        geometry = model.default_geometry
        param = model.default_parameter_values
        param.process_model(model)
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)

        Serialise().save_model(
            model,
            mesh=mesh,
            filename="test_plotting_model",
        )

        new_model = Serialise().load_model("test_plotting_model.json")
        os.remove("test_plotting_model.json")

        new_solver = new_model.default_solver
        new_solution = new_solver.solve(new_model, [0, 3600])

        # check dynamic plot loads
        new_solution.plot(show_plot=False)

    # testing custom models serilaisation and deserialisation

    def test_serialise_scalar(self):
        S = pybamm.Scalar(2.718)
        j = convert_symbol_to_json(S)
        S2 = convert_symbol_from_json(j)
        assert isinstance(S2, pybamm.Scalar)
        assert S2.value == pytest.approx(2.718)

    def test_serialise_time(self):
        t = pybamm.Time()
        j = convert_symbol_to_json(t)
        t2 = convert_symbol_from_json(j)
        assert isinstance(t2, pybamm.Time)

    def test_serialise_input_parameter(self):
        """Test InputParameter serialization and deserialization."""
        ip = pybamm.InputParameter("test_param")
        j = convert_symbol_to_json(ip)
        ip_restored = convert_symbol_from_json(j)
        assert isinstance(ip_restored, pybamm.InputParameter)
        assert ip_restored.name == "test_param"

    def test_convert_symbol_to_json_with_number_and_list(self):
        for val in (0, 3.14, -7, True):
            out = convert_symbol_to_json(val)
            assert out is val or out == val

        # The kernel recurses into containers and returns a new, equal list.
        sample = [1, 2, 3, "foo", 4.5]
        out = convert_symbol_to_json(sample)
        assert out == sample

    def test_convert_symbol_from_json_with_primitives(self):
        assert convert_symbol_from_json(3.14) == 3.14
        assert convert_symbol_from_json(42) == 42
        assert convert_symbol_from_json(True) is True

    def test_convert_symbol_from_json_with_none(self):
        assert convert_symbol_from_json(None) is None

    def test_convert_symbol_from_json_unexpected_string_raises(self):
        # A bare string cannot be a symbol node; fail loudly (as pre-kernel
        # versions did) rather than silently passing it through.
        with pytest.raises(sk.SerialisationError, match="foo"):
            convert_symbol_from_json("foo")

    def test_convert_symbol_from_json_untyped_dict_raises(self):
        # A dict without a '$type'/'type' tag is not decodable into a symbol;
        # fail loudly rather than returning the dict unchanged.
        with pytest.raises(sk.SerialisationError, match="type"):
            convert_symbol_from_json({"foo": "bar"})

    def test_convert_symbol_from_json_list_raises(self):
        with pytest.raises(sk.SerialisationError):
            convert_symbol_from_json([{"type": "Scalar", "value": 1.0}])

    def test_convert_symbol_from_json_decoded_leaf_values_pass(self):
        # Tagged leaf nodes decode to non-Symbol values (tuple/ndarray); these
        # are successful decodes (e.g. ParameterValues data entries), not
        # pass-throughs, and must not be rejected.
        arr = convert_symbol_from_json(
            {"$type": "numpy.ndarray", "data": [1.0, 2.0], "dtype": "float64"}
        )
        np.testing.assert_array_equal(arr, np.array([1.0, 2.0]))

        tup = convert_symbol_from_json(
            {"$type": "builtins.tuple", "items": ["mydata", 1.5]}
        )
        assert tup == ("mydata", 1.5)

    def test_convert_symbol_from_json_legacy_slim_operator(self):
        # Constructor-style legacy node (no name/domains): decodes via cls(*children).
        expr = convert_symbol_from_json(
            {
                "type": "Subtraction",
                "children": [
                    {"type": "Scalar", "value": 1.0},
                    {"type": "Parameter", "name": "porosity"},
                ],
            }
        )
        assert isinstance(expr, pybamm.Subtraction)
        assert expr.name == "-"

    def test_numpy_array_conversion(self):
        arr = np.array([1, 2, 3])
        assert Serialise._json_encoder(arr) == [1, 2, 3]

    def test_numpy_float_conversion(self):
        val1 = np.float32(2.71)
        result1 = Serialise._json_encoder(val1)
        assert result1 == float(val1)
        assert isinstance(result1, float)

        val2 = np.float64(3.14)
        result2 = Serialise._json_encoder(val2)
        assert result2 == float(val2)
        assert isinstance(result2, float)

    def test_numpy_int_conversion(self):
        val1 = np.int32(42)
        result1 = Serialise._json_encoder(val1)
        assert result1 == int(val1)
        assert isinstance(result1, int)

        val2 = np.int64(123)
        result2 = Serialise._json_encoder(val2)
        assert result2 == int(val2)
        assert isinstance(result2, int)

    def test_unsupported_type_raises(self):
        class Dummy:
            pass

        with pytest.raises(TypeError, match=r"is not JSON serializable"):
            Serialise._json_encoder(Dummy())

    def test_create_symbol_key(self):
        var1 = pybamm.Variable("x", bounds=(0, 1))
        var2 = pybamm.Variable("x", bounds=(0, 2))

        json1 = convert_symbol_to_json(var1)
        json2 = convert_symbol_to_json(var2)

        key1 = Serialise._create_symbol_key(json1)
        key2 = Serialise._create_symbol_key(json2)

        assert isinstance(key1, str)
        assert isinstance(key2, str)
        assert key1 != key2

    def test_primary_broadcast_serialisation(self):
        child = pybamm.Scalar(42)
        symbol = pybamm.PrimaryBroadcast(child, "negative electrode")
        json_dict = convert_symbol_to_json(symbol)
        symbol2 = convert_symbol_from_json(json_dict)

        assert isinstance(symbol2, pybamm.PrimaryBroadcast)
        assert symbol2.broadcast_domain == ["negative electrode"]
        assert isinstance(symbol2.orphans[0], pybamm.Scalar)
        assert symbol2.orphans[0].value == 42

    def test_interpolant_serialisation(self):
        x = np.linspace(0, 1, 5)
        y = np.array([0, 1, 4, 9, 16])
        child = pybamm.Variable("z")
        interp = pybamm.Interpolant(
            x, y, child, name="test_interplolant", interpolator="linear"
        )
        json_dict = convert_symbol_to_json(interp)
        interp2 = convert_symbol_from_json(json_dict)

        assert isinstance(interp2, pybamm.Interpolant)
        assert interp2.name == "test_interplolant"
        assert interp2.interpolator == "linear"
        assert isinstance(interp2.x[0], np.ndarray)
        assert isinstance(interp2.y, np.ndarray)
        assert interp2.children[0].name == "z"

    def test_interpolant_symbolic_y_serialisation(self):
        values = [pybamm.InputParameter(f"v{i}") for i in range(3)]
        interp = pybamm.Interpolant(
            np.linspace(0, 1, 3),
            pybamm.numpy_concatenation(*values),
            pybamm.Variable("z"),
            name="fitted",
        )
        interp2 = convert_symbol_from_json(convert_symbol_to_json(interp))

        assert interp2 == interp
        assert interp2.y is None

    def test_variable_serialisation(self):
        var = pybamm.Variable("var", domain="separator")
        json_dict = convert_symbol_to_json(var)
        var2 = convert_symbol_from_json(json_dict)

        assert isinstance(var2, pybamm.Variable)
        assert var2.name == "var"
        assert var2.domains["primary"] == ["separator"]
        assert var2.bounds[0].value == -float("inf")
        assert var2.bounds[1].value == float("inf")

    def test_variable_default_bounds_serialise_as_strict_json(self):
        """Variable with default (+/-inf) bounds serialises to strict-valid JSON.

        The kernel carries the inf bounds as Scalar children whose value is the
        quoted string sentinel "Infinity"/"-Infinity", so the dumped JSON contains
        no bare Infinity/NaN tokens and parses under a strict (RFC 8259) reader.
        """
        var = pybamm.Variable("x", domain="electrode")
        json_dict = convert_symbol_to_json(var)
        json_str = json.dumps(json_dict, default=Serialise._json_encoder)
        # Strict parse rejecting bare Infinity/-Infinity/NaN tokens must succeed.
        json.loads(
            json_str,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
        )
        # And the Variable round-trips with default bounds preserved.
        var2 = convert_symbol_from_json(json_dict)
        assert var2.bounds[0].value == -float("inf")
        assert var2.bounds[1].value == float("inf")

    def test_variable_default_bounds_round_trip(self):
        """Variable with default bounds round-trips; loaded has default bounds."""
        var = pybamm.Variable("x", domain="electrode")
        json_dict = convert_symbol_to_json(var)
        var2 = convert_symbol_from_json(json_dict)
        assert isinstance(var2.bounds[0], pybamm.Scalar)
        assert isinstance(var2.bounds[1], pybamm.Scalar)
        assert var2.bounds[0].value == -float("inf")
        assert var2.bounds[1].value == float("inf")

    def test_variable_explicit_bounds_round_trip(self):
        """Variable with explicit finite bounds serialises and round-trips.

        The kernel carries the bounds as Scalar children rather than a top-level
        "bounds" field, so we assert the round-tripped values, not the wire shape.
        """
        var = pybamm.Variable("x", domain="electrode", bounds=(0, 1))
        json_dict = convert_symbol_to_json(var)
        var2 = convert_symbol_from_json(json_dict)
        assert var2.bounds[0].value == 0
        assert var2.bounds[1].value == 1

    def test_coupled_variable_serialisation(self):
        # Test basic CoupledVariable serialisation
        cv = pybamm.CoupledVariable("Voltage [V]")
        json_dict = convert_symbol_to_json(cv)
        cv2 = convert_symbol_from_json(json_dict)

        assert isinstance(cv2, pybamm.CoupledVariable)
        assert cv2.name == "Voltage [V]"

    def test_coupled_variable_in_expression_serialisation(self):
        # Test CoupledVariable used in an expression
        cv = pybamm.CoupledVariable("Voltage [V]")
        expr = cv * 2
        json_dict = convert_symbol_to_json(expr)
        expr2 = convert_symbol_from_json(json_dict)

        assert isinstance(expr2, pybamm.Multiplication)
        # Find the CoupledVariable in the expression
        coupled_vars = [
            node
            for node in expr2.pre_order()
            if isinstance(node, pybamm.CoupledVariable)
        ]
        assert len(coupled_vars) == 1
        assert coupled_vars[0].name == "Voltage [V]"

    def test_concatenation_variable_serialisation(self):
        var1 = pybamm.Variable("a", domain="negative electrode")
        var2 = pybamm.Variable("a", domain="separator")
        var3 = pybamm.Variable("a", domain="positive electrode")
        concat_var = pybamm.ConcatenationVariable(var1, var2, var3, name="conc_var")
        json_dict = convert_symbol_to_json(concat_var)
        concat_var2 = convert_symbol_from_json(json_dict)

        assert isinstance(concat_var2, pybamm.ConcatenationVariable)
        # The custom name is preserved on round-trip (previously dropped, #5548).
        assert concat_var2.name == "conc_var"
        assert len(concat_var2.children) == 3
        domains = [child.domains["primary"] for child in concat_var2.children]
        assert domains == [
            ["negative electrode"],
            ["separator"],
            ["positive electrode"],
        ]

    def test_full_broadcast_serialisation(self):
        child = pybamm.Scalar(5)
        fb = pybamm.FullBroadcast(
            child,
            "negative electrode",
            {"primary": ["negative electrode"], "secondary": ["current collector"]},
        )
        json_dict = convert_symbol_to_json(fb)
        fb2 = convert_symbol_from_json(json_dict)

        assert isinstance(fb2, pybamm.FullBroadcast)
        assert fb2.broadcast_domain == ["negative electrode"]
        assert fb2.domains["primary"] == ["negative electrode"]
        assert fb2.domains["secondary"] == ["current collector"]
        assert isinstance(fb2.child, pybamm.Scalar)
        assert fb2.child.value == 5

    def test_secondary_broadcast_serialisation(self):
        child = pybamm.Variable("c", domain="negative electrode")
        sb = pybamm.SecondaryBroadcast(child, "current collector")

        json_dict = convert_symbol_to_json(sb)
        sb2 = convert_symbol_from_json(json_dict)

        assert isinstance(sb2, pybamm.SecondaryBroadcast)
        assert sb2.broadcast_domain == ["current collector"]
        assert sb2.child.name == "c"
        assert sb2.child.domain == ["negative electrode"]

    def test_spatial_variable_serialisation(self):
        sv = pybamm.SpatialVariable(
            "x", domain="negative electrode", coord_sys="cartesian"
        )
        json_dict = convert_symbol_to_json(sv)
        sv2 = convert_symbol_from_json(json_dict)

        assert isinstance(sv2, pybamm.SpatialVariable)
        assert sv2.name == "x"
        assert sv2.domains["primary"] == ["negative electrode"]
        assert sv2.coord_sys == "cartesian"

    def test_boundary_value_serialisation(self):
        var = pybamm.SpatialVariable("x", domain="electrode")
        bv = pybamm.BoundaryValue(var, "left")
        json_dict = convert_symbol_to_json(bv)
        bv2 = convert_symbol_from_json(json_dict)

        assert isinstance(bv2, pybamm.BoundaryValue)
        assert bv2.side == "left"
        assert isinstance(bv2.orphans[0], pybamm.SpatialVariable)
        assert bv2.orphans[0].name == "x"

    def test_specific_function_not_supported(self):
        def dummy_func(x):
            return x

        symbol = pybamm.SpecificFunction(dummy_func, pybamm.Scalar(1))
        with pytest.raises(
            NotImplementedError, match=r"SpecificFunction is not supported directly"
        ):
            convert_symbol_to_json(symbol)

    def test_unary_operator_serialisation(self):
        expr = pybamm.Negate(pybamm.Scalar(5))
        json_dict = convert_symbol_to_json(expr)
        expr2 = convert_symbol_from_json(json_dict)

        assert isinstance(expr2, pybamm.Negate)
        assert isinstance(expr2.child, pybamm.Scalar)
        assert expr2.child.value == 5

    def test_binary_operator_serialisation(self):
        expr = pybamm.Addition(pybamm.Scalar(2), pybamm.Scalar(3))
        json_dict = convert_symbol_to_json(expr)
        expr2 = convert_symbol_from_json(json_dict)

        assert isinstance(expr2, pybamm.Addition)
        values = [c.value for c in expr2.children]
        assert values == [2, 3]

    def test_symbol_deserialization_with_domains(self):
        json_data = {
            "type": "Symbol",
            "name": "test symbol",
            "domains": {
                "primary": ["negative electrode", "separator", "positive electrode"],
                "secondary": ["current collector"],
            },
        }

        symbol = convert_symbol_from_json(json_data)

        assert isinstance(symbol, pybamm.Symbol)
        assert symbol.name == "test symbol"
        assert symbol.domains == {
            "primary": ["negative electrode", "separator", "positive electrode"],
            "secondary": ["current collector"],
            "tertiary": [],
            "quaternary": [],
        }

    def test_import_base_class_non_builtin_object(self, tmp_path):
        model = pybamm.BaseModel(name="DummyModel")
        a = pybamm.Variable("a")
        model.rhs = {a: a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"a": a}

        file_path = tmp_path / "model.json"
        Serialise.save_custom_model(model, filename=str(file_path))

        with open(file_path) as f:
            data = json.load(f)
        data["model"]["base_class"] = "nonexistent_module.DummyModel"
        with open(file_path, "w") as f:
            json.dump(data, f)

        with pytest.warns(
            UserWarning,
            match=r"Could not import base class 'nonexistent_module\.DummyModel'",
        ):
            loaded_model = Serialise.load_custom_model(str(file_path))

        assert type(loaded_model) is pybamm.BaseModel
        assert loaded_model.name == "DummyModel"
        assert len(loaded_model.rhs) == 1
        assert next(iter(loaded_model.rhs.keys())).name == "a"

    def test_load_builds_model_with_saved_options_when_defaults_fail(self):
        options = {"cell geometry": "pouch", "dimensionality": 3}
        model = pybamm.lithium_ion.Basic3DThermalSPM(options=options)
        loaded = Serialise.load_custom_model(Serialise.serialise_custom_model(model))
        assert type(loaded) is pybamm.lithium_ion.Basic3DThermalSPM
        assert loaded.options["cell geometry"] == "pouch"
        assert type(loaded.default_submesh_types["cell"]) is (
            pybamm.UnstructuredMeshGenerator
        )

    def test_load_reraises_when_base_class_needs_arguments(self):
        model = pybamm.BaseModel(name="NeedsArgument")
        a = pybamm.Variable("a")
        model.rhs = {a: -a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"a": a}
        data = Serialise.serialise_custom_model(model)
        data["model"]["base_class"] = (
            f"{_NeedsArgumentModel.__module__}.{_NeedsArgumentModel.__qualname__}"
        )
        with pytest.raises(TypeError, match=r"required"):
            Serialise.load_custom_model(data)

    def test_custom_model_roundtrip_preserves_lithium_ion_base(self, tmp_path):
        from pybamm.models.full_battery_models.lithium_ion.base_lithium_ion_model import (
            BaseModel as LiIonBaseModel,
        )

        model = LiIonBaseModel(options={"working electrode": "positive"})
        model.name = "HalfCellGITTLike"
        c = pybamm.Variable(
            "X-averaged positive particle concentration [mol.m-3]",
            domain="positive particle",
            bounds=(0, 1),
        )
        model.rhs = {c: -pybamm.div(-pybamm.grad(c))}
        model.initial_conditions = {c: pybamm.Scalar(0.5)}
        model.boundary_conditions = {
            c: {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(0), "Neumann"),
            }
        }
        model.variables = {c.name: c}

        file_path = tmp_path / "halfcell.json"
        Serialise.save_custom_model(model, filename=str(file_path))
        loaded = Serialise.load_custom_model(str(file_path))

        assert isinstance(loaded, LiIonBaseModel)
        assert loaded.options["working electrode"] == "positive"
        assert "positive particle" in loaded.default_geometry
        assert "positive particle" in loaded.default_spatial_methods

    def test_basic_dfn_half_cell_round_trip(self):
        model = pybamm.lithium_ion.BasicDFNHalfCell()
        payload = Serialise.serialise_custom_model(model)
        loaded = Serialise.load_custom_model(payload)
        assert loaded.options == model.options

    def test_serialise_records_base_class_mro(self, tmp_path):
        from pybamm.models.full_battery_models.lithium_ion.base_lithium_ion_model import (
            BaseModel as LiIonBaseModel,
        )

        model = LiIonBaseModel(options={"working electrode": "positive"})
        a = pybamm.Variable("a", domain="positive particle")
        model.rhs = {a: -a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"a": a}

        payload = Serialise.serialise_custom_model(model)
        mro = payload["model"]["base_class_mro"]

        assert payload["model"]["base_class"] == mro[0]
        assert "pybamm.models.base_model.BaseModel" in mro
        assert (
            "pybamm.models.full_battery_models.lithium_ion."
            "base_lithium_ion_model.BaseModel"
        ) in mro
        assert all(not entry.startswith("builtins.") for entry in mro)

    def test_load_falls_back_to_mro_ancestor_when_base_class_unimportable(
        self, tmp_path
    ):
        from pybamm.models.full_battery_models.lithium_ion.base_lithium_ion_model import (
            BaseModel as LiIonBaseModel,
        )

        model = LiIonBaseModel()
        a = pybamm.Variable("a", domain="positive particle")
        model.rhs = {a: -a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"a": a}

        file_path = tmp_path / "model.json"
        Serialise.save_custom_model(model, filename=str(file_path))

        with open(file_path) as f:
            data = json.load(f)
        _make_base_class_unimportable(data, "user_private_pkg.MyLiIon")
        with open(file_path, "w") as f:
            json.dump(data, f)

        with pytest.warns(
            UserWarning,
            match=(
                r"Could not import base class 'user_private_pkg\.MyLiIon'.*"
                r"Falling back to ancestor '.*base_lithium_ion_model.*'"
            ),
        ):
            loaded = Serialise.load_custom_model(str(file_path))

        assert isinstance(loaded, LiIonBaseModel)
        assert "positive particle" in loaded.default_spatial_methods

    def test_load_falls_back_to_base_model_when_no_mro_entry_importable(self, tmp_path):
        model = pybamm.BaseModel(name="DummyModel")
        a = pybamm.Variable("a")
        model.rhs = {a: a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"a": a}

        file_path = tmp_path / "model.json"
        Serialise.save_custom_model(model, filename=str(file_path))

        with open(file_path) as f:
            data = json.load(f)
        _make_base_class_unimportable(
            data, "nonexistent_module.A", mro=["another_missing_module.B"]
        )
        with open(file_path, "w") as f:
            json.dump(data, f)

        with pytest.warns(
            UserWarning,
            match=(
                r"Could not import base class 'nonexistent_module\.A'.*"
                r"Falling back to pybamm\.BaseModel"
            ),
        ):
            loaded = Serialise.load_custom_model(str(file_path))

        assert type(loaded) is pybamm.BaseModel

    @pytest.mark.parametrize(
        ("version", "loads"),
        [
            ("26.10.1.1", True),
            ("24.5rc0", True),
            (None, True),
            ("26.11.0.0", False),
            ("26.11rc0", False),
        ],
    )
    def test_load_model_options_saved_before_per_electrode_checks(
        self, tmp_path, version, loads
    ):
        model = pybamm.lithium_ion.SPM(
            {"particle mechanics": ("swelling only", "none")}
        )
        sim = pybamm.Simulation(
            model, parameter_values=pybamm.ParameterValues("Ai2020")
        )
        sim.build()
        sim.built_model.save_model(str(tmp_path / "model"))
        data = json.loads((tmp_path / "model.json").read_text())
        # 26.9 stored this default for one-electrode mechanics
        data["options"]["stress-induced diffusion"] = "true"
        del data["options_format"]
        data["pybamm_version"] = version
        if loads:
            loaded = Serialise().load_model(data)
            assert loaded.options.positive["stress-induced diffusion"] == "true"
            assert loaded.options["particle mechanics"] == ("swelling only", "none")
        else:
            with pytest.raises(pybamm.OptionError, match="stress-induced diffusion"):
                Serialise().load_model(data)

    def test_save_model_keeps_legacy_options(self, tmp_path, monkeypatch):
        options = {
            "particle mechanics": ("swelling only", "none"),
            "stress-induced diffusion": "true",
        }
        model = pybamm.lithium_ion.SPM(
            pybamm.models.full_battery_models.battery_model_options.LegacyOptions(
                options
            )
        )
        sim = pybamm.Simulation(
            model, parameter_values=pybamm.ParameterValues("Ai2020")
        )
        sim.build()
        monkeypatch.setattr(pybamm, "__version__", "26.11.0")
        sim.built_model.save_model(str(tmp_path / "model"))
        loaded = Serialise().load_model(str(tmp_path / "model.json"))
        assert loaded.options.legacy
        assert loaded.options.positive["stress-induced diffusion"] == "true"

    def test_load_legacy_payload_without_base_class_mro(self, tmp_path):
        model = pybamm.BaseModel(name="DummyModel")
        a = pybamm.Variable("a")
        model.rhs = {a: a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"a": a}

        file_path = tmp_path / "model.json"
        Serialise.save_custom_model(model, filename=str(file_path))

        with open(file_path) as f:
            data = json.load(f)
        data["model"]["base_class"] = "nonexistent_module.A"
        data["model"].pop("base_class_mro", None)
        with open(file_path, "w") as f:
            json.dump(data, f)

        with pytest.warns(
            UserWarning,
            match=r"Could not import base class 'nonexistent_module\.A'",
        ):
            loaded = Serialise.load_custom_model(str(file_path))

        assert type(loaded) is pybamm.BaseModel

    @staticmethod
    def _serialised_dummy_model():
        model = pybamm.BaseModel(name="DummyModel")
        a = pybamm.Variable("a")
        model.rhs = {a: a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"a": a}
        return Serialise.serialise_custom_model(model)

    @pytest.mark.parametrize("base_class", ["os.getcwd", "pybamm.Scalar"])
    def test_load_rejects_base_class_that_is_not_a_model(self, base_class):
        data = self._serialised_dummy_model()
        data["model"]["base_class"] = base_class
        data["model"]["base_class_mro"] = []
        with pytest.raises(
            pybamm.InvalidModelJSONError,
            match=r"is not a subclass of pybamm\.BaseModel",
        ):
            Serialise.load_custom_model(data)

    def test_load_skips_mro_entry_that_is_not_a_model(self):
        data = self._serialised_dummy_model()
        _make_base_class_unimportable(
            data,
            "nonexistent_module.A",
            mro=["os.getcwd", "pybamm.models.base_model.BaseModel"],
        )
        with pytest.warns(UserWarning, match=r"Falling back to ancestor"):
            loaded = Serialise.load_custom_model(data)
        assert type(loaded) is pybamm.BaseModel

    def test_load_restores_discretisation_after_base_model_fallback(self, tmp_path):
        """A custom model's discretisation recipe (geometry / var_pts / submesh
        types / spatial methods) survives a load that falls back to
        ``pybamm.BaseModel`` because the defining subclass can't be imported."""

        class _DiscModel(pybamm.BaseModel):
            @property
            def default_geometry(self):
                return {
                    "positive particle": {
                        "r_p": {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1e-5)}
                    },
                    "current collector": {"z": {"position": 1}},
                }

            @property
            def default_var_pts(self):
                return {"r_p": 20}

            @property
            def default_submesh_types(self):
                return {
                    "positive particle": pybamm.Uniform1DSubMesh,
                    "current collector": pybamm.SubMesh0D,
                }

            @property
            def default_spatial_methods(self):
                return {
                    "positive particle": pybamm.FiniteVolume(),
                    "current collector": pybamm.ZeroDimensionalSpatialMethod(),
                }

        model = _DiscModel(name="DiscModel")
        a = pybamm.Variable("a")
        model.rhs = {a: a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"a": a}

        file_path = tmp_path / "model.json"
        Serialise.save_custom_model(model, filename=str(file_path))

        # The discretisation recipe is captured at serialise time...
        with open(file_path) as f:
            data = json.load(f)
        assert "discretisation" in data["model"]
        # ...and force the import-failed fallback to a bare pybamm.BaseModel.
        _make_base_class_unimportable(data, "nonexistent_module.DiscModel", mro=[])
        with open(file_path, "w") as f:
            json.dump(data, f)

        with pytest.warns(UserWarning, match=r"Falling back to pybamm\.BaseModel"):
            loaded = Serialise.load_custom_model(str(file_path))

        assert type(loaded) is pybamm.BaseModel
        # The fallback model is still discretisable: defaults are restored.
        assert list(loaded.default_geometry.keys()) == [
            "positive particle",
            "current collector",
        ]
        assert loaded.default_var_pts == {"r_p": 20}
        assert set(loaded.default_submesh_types) == {
            "positive particle",
            "current collector",
        }
        assert set(loaded.default_spatial_methods) == {
            "positive particle",
            "current collector",
        }

    def test_load_restores_overridden_defaults_on_ancestor_fallback(self):
        class _HalfRadiusSPM(pybamm.lithium_ion.SPM):
            @property
            def default_geometry(self):
                geometry = super().default_geometry
                r_n = geometry["negative particle"]["r_n"]
                r_n["max"] = r_n["max"] / 2
                return geometry

            @property
            def default_var_pts(self):
                return {**super().default_var_pts, "r_n": 7}

        model = _HalfRadiusSPM()
        data = Serialise.serialise_custom_model(model)
        _make_base_class_unimportable(data, "user_private_pkg.HalfRadiusSPM")

        with pytest.warns(UserWarning, match=r"Falling back to ancestor"):
            loaded = Serialise.load_custom_model(data)

        assert type(loaded) is pybamm.lithium_ion.SPM
        assert loaded.default_var_pts["r_n"] == 7

        # The restored geometry, not SPM's own, sets the mesh
        sim = pybamm.Simulation(loaded)
        sim.build()
        R_n = loaded.default_parameter_values["Negative particle radius [m]"]
        np.testing.assert_allclose(
            sim.mesh["negative particle"].edges[-1], R_n / 2, rtol=1e-12
        )

    def test_load_restores_default_geometry_as_geometry(self):
        class _LocalLithiumIonModel(pybamm.lithium_ion.BaseModel):
            pass

        model = _LocalLithiumIonModel()
        x = pybamm.Variable("x", domain="positive particle")
        model.rhs = {x: -x}
        model.initial_conditions = {x: pybamm.Scalar(1)}
        model.variables = {"x": x}

        data = json.loads(
            json.dumps(Serialise.serialise_custom_model(model), default=str)
        )
        with pytest.warns(UserWarning, match=r"Falling back"):
            loaded = Serialise.load_custom_model(data)

        assert isinstance(model.default_geometry, pybamm.Geometry)
        assert isinstance(loaded.default_geometry, pybamm.Geometry)
        assert loaded.default_geometry.keys() == model.default_geometry.keys()

    def test_plain_custom_model_has_no_discretisation_section(self, tmp_path):
        """A model with no custom discretisation defaults emits no
        ``discretisation`` section, so existing payloads are unaffected."""
        model = pybamm.BaseModel(name="Plain")
        a = pybamm.Variable("a")
        model.rhs = {a: -a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"a": a}

        payload = Serialise.serialise_custom_model(model)
        assert "discretisation" not in payload["model"]
        # Round-trips without error.
        Serialise.load_custom_model(payload)

    def test_custom_geometry_round_trip_with_nested_tab_symbols(self):
        """Current-collector geometry nests symbols arbitrarily deep
        (``tabs -> negative -> z_centre`` is a Parameter). The geometry must
        JSON-round-trip without leaking raw, non-serialisable Symbol objects."""
        options = {
            "dimensionality": 1,
            "current collector": "potential pair",
            "cell geometry": "pouch",
        }
        model = pybamm.lithium_ion.DFN(dict(options), build=False)
        geometry = pybamm.Geometry(model.default_geometry)

        serialised = Serialise.serialise_custom_geometry(geometry)
        # The whole payload must be JSON-serialisable (no raw Symbols left).
        serialised = json.loads(json.dumps(serialised, default=Serialise._json_encoder))
        loaded = Serialise.load_custom_geometry(serialised)

        z_centre = loaded["current collector"]["tabs"]["negative"]["z_centre"]
        assert isinstance(z_centre, pybamm.Parameter)
        assert z_centre.name == "Negative tab centre z-coordinate [m]"

    def test_function_parameter_with_diff_variable_serialisation(self):
        x = pybamm.Variable("x")
        diff_var = pybamm.Variable("r")
        func_param = pybamm.FunctionParameter("my_func", {"x": x}, diff_var)

        # The kernel carries diff_variable as a trailing child (flagged by
        # has_diff_variable), not a top-level "diff_variable" field; assert the
        # round-trip rather than the wire shape.
        json_dict = convert_symbol_to_json(func_param)
        expr2 = convert_symbol_from_json(json_dict)
        assert isinstance(expr2, pybamm.FunctionParameter)
        assert expr2.diff_variable.name == "r"
        assert expr2.name == "my_func"
        assert list(expr2.input_names) == ["x"]

    def test_function_parameter_post_processor_serialisation(self):
        c = pybamm.Variable("c")
        c_max = pybamm.Parameter("c_max")
        inputs = {"Concentration [mol.m-3]": c, "Maximum concentration": c_max}
        regulariser = pybamm.RegulariseSqrtAndPower(
            {c: c_max, c_max - c: c_max}, inputs=inputs
        )
        func_param = pybamm.FunctionParameter("j0", inputs, post_processor=regulariser)

        loaded = convert_symbol_from_json(convert_symbol_to_json(func_param))

        assert isinstance(loaded.post_processor, pybamm.RegulariseSqrtAndPower)
        assert loaded.post_processor.scales == regulariser.scales
        assert loaded.post_processor.symbol_to_name == regulariser.symbol_to_name

        def process(symbol):
            # a fresh ParameterValues each time: its cache ignores post_processor
            return pybamm.ParameterValues(
                {"j0": lambda c, c_max: c**0.5 * (c_max - c) ** 0.5, "c_max": 2.0}
            ).process_symbol(symbol)

        processed = process(loaded)
        assert processed == process(func_param)
        assert any(isinstance(n, pybamm.RegPower) for n in processed.pre_order())

    def test_function_parameter_numeric_scale_serialisation(self):
        """A regulariser with a plain-number scale round-trips with an equal id.
        JSON saved before numeric scales became Scalars, which holds the bare
        number as a child, still loads to the same id."""
        c = pybamm.Variable("c")
        c_max = pybamm.Parameter("c_max")
        inputs = {"c": c, "c_max": c_max}
        regulariser = pybamm.RegulariseSqrtAndPower(
            {c: 2.0, c_max - c: c_max}, inputs=inputs
        )
        func_param = pybamm.FunctionParameter("j0", inputs, post_processor=regulariser)

        json_dict = convert_symbol_to_json(func_param)
        loaded = convert_symbol_from_json(json_dict)
        assert loaded.id == func_param.id
        assert loaded.post_processor == regulariser

        # the regulariser is the last child; its children are the inputs, then
        # (symbol, scale) pairs, so the first scale follows the first symbol
        old_json = copy.deepcopy(json_dict)
        reg_children = old_json["children"][-1]["children"]
        scale_index = len(inputs) + 1
        assert reg_children[scale_index]["value"] == pytest.approx(2.0)
        reg_children[scale_index] = 2.0
        assert convert_symbol_from_json(old_json).id == func_param.id

    def test_function_parameter_unserialisable_post_processor_raises(self):
        func_param = pybamm.FunctionParameter(
            "f", {"x": pybamm.Variable("x")}, post_processor=lambda symbol: symbol
        )
        with pytest.raises(sk.SerialisationError, match="function"):
            convert_symbol_to_json(func_param)

    def test_custom_model_keeps_exchange_current_regularisation(self, tmp_path):
        model = pybamm.lithium_ion.SPM()
        path = tmp_path / "spm.json"
        Serialise.save_custom_model(model, str(path))
        loaded = Serialise.load_custom_model(str(path))

        name = "X-averaged negative electrode exchange current density [A.m-2]"
        expected = pybamm.ParameterValues("Chen2020").process_symbol(
            model.variables[name]
        )
        processed = pybamm.ParameterValues("Chen2020").process_symbol(
            loaded.variables[name]
        )
        assert processed == expected
        assert any(isinstance(n, pybamm.RegPower) for n in processed.pre_order())

    def test_indefinite_integral_serialisation(self):
        x = pybamm.SpatialVariable("x", domain="negative electrode")
        ind_int = pybamm.IndefiniteIntegral(x, x)

        # Canonical kernel form: dotted "$type" tag and a children list (the
        # integration_variable now travels via children, not a top-level field).
        json_dict = convert_symbol_to_json(ind_int)
        assert json_dict[sk.TAG].endswith("IndefiniteIntegral")
        assert isinstance(json_dict["children"], list)

        expr2 = convert_symbol_from_json(json_dict)
        assert isinstance(expr2, pybamm.IndefiniteIntegral)
        assert expr2.id == ind_int.id
        assert isinstance(expr2.child, pybamm.SpatialVariable)
        assert expr2.child.name == "x"
        assert isinstance(expr2.integration_variable, list)
        assert len(expr2.integration_variable) == 1
        assert isinstance(expr2.integration_variable[0], pybamm.SpatialVariable)
        assert expr2.integration_variable[0].name == "x"

    def test_integral_serialisation(self):
        x = pybamm.SpatialVariable("x", domain="negative electrode")
        integral = pybamm.Integral(x, x)

        json_dict = convert_symbol_to_json(integral)
        assert json_dict[sk.TAG].endswith("Integral")

        expr2 = convert_symbol_from_json(json_dict)
        assert isinstance(expr2, pybamm.Integral)
        assert expr2.id == integral.id
        assert isinstance(expr2.integration_variable[0], pybamm.SpatialVariable)
        assert expr2.integration_variable[0].name == "x"

    def test_invalid_filename(self):
        model = pybamm.lithium_ion.DFN()
        with pytest.raises(
            ValueError, match=r"Filename 'dfn' must end with '.json' extension."
        ):
            Serialise.save_custom_model(model, filename="dfn")

    def test_symbol_fallback_serialisation(self):
        var = pybamm.Variable("v", domain="electrode")
        diff = pybamm.Gradient(var)
        json_dict = convert_symbol_to_json(diff)
        diff2 = convert_symbol_from_json(json_dict)

        assert isinstance(diff2, pybamm.Gradient)
        assert isinstance(diff2.children[0], pybamm.Variable)
        assert diff2.children[0].name == "v"
        assert diff2.children[0].domains["primary"] == ["electrode"]

    def test_unhandled_symbol_type_error(self):
        class NotSymbol:
            def __init__(self):
                self.name = "not_a_symbol"

        dummy = NotSymbol()
        # The kernel is safe-or-loud: a value with no codec raises SerialisationError.
        with pytest.raises(sk.SerialisationError, match=r"Cannot serialise"):
            convert_symbol_to_json(dummy)

    def test_deserialising_unhandled_type(self):
        # A legacy "type" naming an unknown class normalises to a dotted tag the
        # kernel cannot resolve, and it raises (safe-or-loud on decode).
        unhandled_json = {"type": "NotARealSymbol", "foo": "bar"}
        with pytest.raises(sk.SerialisationError, match=r"Cannot resolve"):
            convert_symbol_from_json(unhandled_json)

        # An untagged dict also raises; covered in detail by
        # test_convert_symbol_from_json_untyped_dict_raises.

    def test_file_write_raises_ioerror(self):
        # testing behaviour when file system is read-only to raise exception
        model = pybamm.lithium_ion.SPM()

        with patch("builtins.open", mock_open()) as file:
            file.side_effect = OSError("file system is read-only")

            with pytest.raises(
                ValueError,
                match=r"Failed to save custom model: Failed to write model JSON to file",
            ):
                Serialise.save_custom_model(model, "readonly_test.json")

    def test_symbol_conversion_failure_raises_value_error(self):
        model = pybamm.BaseModel()
        model.name = "TestModel"
        model.rhs = {pybamm.Variable("c"): pybamm.Variable("c")}

        with (
            patch(
                "pybamm.expression_tree.operations.serialise_flat.FlatEncoder.encode",
                side_effect=Exception("conversion failed"),
            ),
            pytest.raises(
                ValueError, match=r"Failed to save custom model: conversion failed"
            ),
        ):
            Serialise.save_custom_model(model, "conversion_fail")

    def test_unsupported_schema_version(self, tmp_path):
        unhandled_schema_json = {
            "schema_version": "9.9",  # Unsupported
            "pybamm_version": pybamm.__version__,
            "name": "BadModel",
            "rhs": [],
            "algebraic": [],
            "initial_conditions": [],
            "boundary_conditions": [],
            "events": [],
            "variables": {},
        }

        file_path = tmp_path / "model.json"

        with open(file_path, "w") as f:
            json.dump(unhandled_schema_json, f)

        with pytest.raises(ValueError, match=r"Unsupported schema version: 9\.9"):
            Serialise.load_custom_model(file_path)

    @pytest.mark.parametrize(
        "compress", [False, True], ids=["uncompressed", "compressed"]
    )
    def test_model_has_correct_schema_version(self, tmp_path, compress):
        model = BasicDFN()
        file_path = tmp_path / "test_schema_version.json"

        Serialise.save_custom_model(model, filename=str(file_path), compress=compress)

        loaded_model = Serialise.load_custom_model(str(file_path))

        assert hasattr(loaded_model, "schema_version")
        assert loaded_model.schema_version == "2.0"

    def test_load_invalid_json(self):
        invalid_json = "{ invalid json"

        with patch("builtins.open", mock_open(read_data=invalid_json)):
            with pytest.raises(pybamm.InvalidModelJSONError) as e:
                Serialise.load_custom_model("invalid_json.json")

            assert "contains invalid JSON" in str(e.value)

    def test_load_custom_model_file_not_found(self):
        with pytest.raises(FileNotFoundError) as e:
            Serialise.load_custom_model("non_existent_file.json")
        assert "Could not find file" in str(e.value)

    def test_invalid_symbol_key_raises_value_error(self, tmp_path):
        # Malformed LHS (invalid symbol type)
        bad_lhs = {"not_a_valid_symbol": 123}
        rhs_expr = {"type": "Scalar", "value": 1.0}

        model_json = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "model": {
                "base_class": "",
                "name": "BadSymbolKeyModel",
                "rhs": [[bad_lhs, rhs_expr]],
                "algebraic": [],
                "initial_conditions": [],
                "boundary_conditions": [],
                "events": [],
                "variables": {},
            },
        }

        file_path = tmp_path / "model.json"
        with open(file_path, "w") as f:
            json.dump(model_json, f)

        with pytest.raises(
            ValueError,
            match=r"Failed to process symbol key for variable {'not_a_valid_symbol': 123}",
        ):
            Serialise.load_custom_model(str(file_path))

    def test_save_raises_for_missing_sections(self):
        class DummyModelMissing:
            # e.g. only has rhs and algebraic
            def __init__(self):
                self.rhs = {}
                self.algebraic = {}
                self.is_processed = False

        m = DummyModelMissing()
        with pytest.raises(AttributeError) as e:
            Serialise.save_custom_model(m, filename="irrelevant")
        msg = str(e.value)
        assert "missing required sections" in msg.lower()
        assert any(
            section in msg for section in ["initial_conditions", "events", "variables"]
        )

    def test_save_raises_for_being_processed(self):
        class DummyModelMissing:
            # e.g. only has rhs and algebraic
            def __init__(self):
                self.is_processed = True

        m = DummyModelMissing()
        with pytest.raises(ValueError, match=r"Cannot serialise a built model."):
            Serialise.save_custom_model(m, filename="irrelevant")

    def test_model_with_missing_json_sections(self, tmp_path):
        model_json = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "model": {
                "name": "BadModel",
                "base_class": "",
                "algebraic": [],
                "initial_conditions": [],
            },
        }

        file_path = tmp_path / "model1.json"

        with open(file_path, "w") as f:
            json.dump(model_json, f)

        with pytest.raises(
            KeyError, match=r"(?i)rhs.*boundary_conditions.*events.*variables"
        ):
            Serialise.load_custom_model(str(file_path))

    def test_invalid_rhs_entry_raises_value_error(self, tmp_path):
        good_lhs = {
            "type": "Variable",
            "name": "x",
            "domains": {},
        }
        bad_rhs = {"this_will_fail": True}

        model_json = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "model": {
                "base_class": "",
                "name": "BadModel",
                "rhs": [[good_lhs, bad_rhs]],
                "algebraic": [],
                "initial_conditions": [],
                "boundary_conditions": [],
                "events": [],
                "variables": {},
            },
        }

        file_path = tmp_path / "model2.json"

        with open(file_path, "w") as f:
            json.dump(model_json, f)

        with pytest.raises(
            ValueError,
            match=r"Failed to convert rhs",
        ):
            Serialise.load_custom_model(str(file_path))

    def test_invalid_algebraic_entry_raises_value_error(self, tmp_path):
        # Build JSON with all required keys, but rhs has a bad entry
        good_lhs = {
            "type": "Variable",
            "name": "x",
            "domains": {},
        }
        bad_rhs = {"this_will_fail": True}

        # 2) Build JSON with all required keys
        model_json = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "model": {
                "base_class": "",
                "name": "BadModel",
                # One valid pair in RHS
                "rhs": [],
                "algebraic": [[good_lhs, bad_rhs]],
                "initial_conditions": [],
                "boundary_conditions": [],
                "events": [],
                "variables": {},
            },
        }
        file_path = tmp_path / "model3.json"

        with open(file_path, "w") as f:
            json.dump(model_json, f)

        with pytest.raises(
            ValueError,
            match=r"Failed to convert algebraic",
        ):
            Serialise.load_custom_model(str(file_path))

    def test_invalid_initial_conditions_entry_raises_value_error(self, tmp_path):
        # Build JSON with all required keys, but rhs has a bad entry
        good_lhs = {
            "type": "Variable",
            "name": "x",
            "domains": {},
        }
        bad_rhs = {"this_will_fail": True}

        # 2) Build JSON with all required keys
        model_json = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "model": {
                "base_class": "",
                "name": "BadModel",
                # One valid pair in RHS
                "rhs": [],
                "algebraic": [],
                "initial_conditions": [[good_lhs, bad_rhs]],
                "boundary_conditions": [],
                "events": [],
                "variables": {},
            },
        }
        file_path = tmp_path / "model4.json"

        with open(file_path, "w") as f:
            json.dump(model_json, f)

        with pytest.raises(
            ValueError,
            match=r"Failed to convert initial condition",
        ):
            Serialise.load_custom_model(str(file_path))

    def test_invalid_boundary_conditions_raise_value_error(self, tmp_path):
        good_variable = {
            "type": "Variable",
            "name": "x",
            "domains": {},
        }

        # Malformed RHS: missing tuple structure
        bad_condition_dict = {
            "left": {
                "this_is_not_valid": True
            },  # Should be (expression_json, boundary_type)
        }

        model_json = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "model": {
                "base_class": "",
                "name": "BadBoundaryModel",
                "rhs": [],
                "algebraic": [],
                "initial_conditions": [],
                "boundary_conditions": [[good_variable, bad_condition_dict]],
                "events": [],
                "variables": {},
                "all_variable_keys": [good_variable],
            },
        }

        file_path = tmp_path / "model5.json"

        with open(file_path, "w") as f:
            json.dump(model_json, f)

        with pytest.raises(
            ValueError,
            match=r"(?i)failed to convert boundary.*not enough values to unpack",
        ):
            Serialise.load_custom_model(str(file_path))

        # Valid variable
        variable_json = {
            "type": "Variable",
            "name": "c",
            "domains": {},
        }

        invalid_expression_json = "not_a_valid_expression"

        condition_dict = {"left": (invalid_expression_json, "Dirichlet")}

        model_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "model": {
                "base_class": "",
                "name": "BadBoundaryExpressionModel",
                "rhs": [],
                "algebraic": [],
                "initial_conditions": [],
                "boundary_conditions": [[variable_json, condition_dict]],
                "events": [],
                "variables": {},
                "all_variable_keys": [variable_json],
            },
        }

        model_file = tmp_path / "bad_boundary_expr.json"
        with open(model_file, "w") as f:
            json.dump(model_data, f)

        with pytest.raises(
            ValueError,
            match=r"(?i)failed to convert boundary expression.*left.*not_a_valid_expression",
        ):
            Serialise.load_custom_model(str(model_file))

    def test_event_conversion_failure(self, tmp_path):
        model_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "model": {
                "base_class": "",
                "name": "BadEventModel",
                "rhs": [],
                "algebraic": [],
                "initial_conditions": [],
                "boundary_conditions": [],
                "variables": {},
                "events": [
                    {
                        "name": "Bad Event",
                        "expression": {"bad": "structure"},  # malformed
                        "event_type": "termination",
                    }
                ],
            },
        }

        file = tmp_path / "bad_event_model.json"
        with open(file, "w") as f:
            json.dump(model_data, f)

        with pytest.raises(
            ValueError,
            match=r"Failed to convert event 'Bad Event'",
        ):
            Serialise.load_custom_model(str(file))

    def test_variable_conversion_failure(self, tmp_path):
        model_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "model": {
                "base_class": "",
                "name": "BadVariableModel",
                "rhs": [],
                "algebraic": [],
                "initial_conditions": [],
                "boundary_conditions": [],
                "events": [],
                "variables": {"Bad Variable": {"bad": "structure"}},
                "fixed_input_parameters": {},
            },
        }

        file = tmp_path / "bad_variable_model.json"
        with open(file, "w") as f:
            json.dump(model_data, f)

        with pytest.raises(
            ValueError,
            match=r"Failed to convert variable 'Bad Variable'",
        ):
            Serialise.load_custom_model(str(file))

    @pytest.mark.parametrize(
        "compress", [False, True], ids=["uncompressed", "compressed"]
    )
    def test_save_and_load_custom_model(self, tmp_path, monkeypatch, compress):
        model = pybamm.BaseModel(name="test_model")
        a = pybamm.Variable("a", domain="electrode")
        b = pybamm.Variable("b", domain="electrode")
        model.rhs = {a: b}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.algebraic = {}
        model.boundary_conditions = {a: {"left": (pybamm.Scalar(0), "Dirichlet")}}
        model.events = [pybamm.Event("terminal", pybamm.Scalar(1) - b, "TERMINATION")]
        model.variables = {"a": a, "b": b}

        # Save model to specified filename
        file_path = tmp_path / "test_model.json"
        Serialise.save_custom_model(model, filename=str(file_path), compress=compress)
        assert file_path.exists()

        # Save using default filename logic
        with monkeypatch.context() as m:
            m.chdir(tmp_path)
            Serialise().save_custom_model(model, compress=compress)
            pattern = r"test_model_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}\.json"
            matched = [f for f in os.listdir(tmp_path) if re.fullmatch(pattern, f)]
            assert matched

        # Load and test model
        loaded_model = Serialise.load_custom_model(str(file_path))
        assert loaded_model.name == "test_model"
        assert isinstance(loaded_model.rhs, dict)
        assert next(iter(loaded_model.rhs.keys())).name == "a"
        assert next(iter(loaded_model.rhs.values())).name == "b"

    @pytest.mark.parametrize(
        "compress", [False, True], ids=["uncompressed", "compressed"]
    )
    @pytest.mark.parametrize(
        "model, filename",
        [
            (BasicSPM(), "basic_spm.json"),
            (BasicDFN(), "basic_dfn.json"),
            (pybamm.lithium_ion.SPM(), "spm.json"),
            (pybamm.lithium_ion.DFN(), "dfn.json"),
        ],
        ids=["basic_spm", "basic_dfn", "spm", "dfn"],
    )
    def test_plotting_serialised_models(self, model, filename, tmp_path, compress):
        path = tmp_path / filename
        Serialise.save_custom_model(model, filename=str(path), compress=compress)
        loaded_model = Serialise.load_custom_model(str(path))
        sim = pybamm.Simulation(loaded_model)
        sim.solve([0, 3600])
        sim.plot(show_plot=False)

    def test_parameter_serialisation(self, tmp_path):
        file_path = tmp_path / "params.json"

        # Load Marquis parameters
        params = pybamm.ParameterValues("Marquis2019")

        # Save to JSON
        Serialise.save_parameters(params, file_path)

        # Load back
        param2 = Serialise.load_parameters(file_path)

        # Build and run
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model, parameter_values=param2)
        sim.solve([0, 3600])
        sim.plot(show_plot=False)

    def test_loaded_parameter_functions_keep_their_classes(self, tmp_path):
        file_path = tmp_path / "params.json"
        Serialise.save_parameters(pybamm.ParameterValues("Marquis2019"), file_path)

        parameter_values = Serialise.load_parameters(file_path)
        model = parameter_values.process_model(pybamm.lithium_ion.SPM(), inplace=False)

        functions = [
            node
            for equation in model.rhs.values()
            for node in equation.pre_order()
            if isinstance(node, pybamm.Function)
        ]
        assert any(isinstance(node, pybamm.Exp) for node in functions)
        assert not any(type(node) is pybamm.Function for node in functions)


class TestConvertFunctionToSymbolicExpression:
    def test_partial_with_bound_kwargs(self):
        """A partial with keyword-bound args (as create_from_bpx produces) must
        only receive symbols for its remaining required args, not the bound ones."""
        import functools

        def diffusivity(sto, T, D_ref, Ea, constant=False):
            return D_ref * pybamm.exp(-Ea * (sto + T))

        func = functools.partial(diffusivity, D_ref=1.5, Ea=2.0, constant=True)
        efp = convert_function_to_symbolic_expression(func, "D")

        assert efp.func_args == ["sto", "T"]
        assert efp.name == "D"
        assert efp.func_name == "diffusivity"

    def test_partial_leaves_unbound_defaulted_arg(self):
        """A defaulted parameter left unbound (e.g. constant diffusivity's
        ``constant`` flag) must not be turned into a symbol, or a positional
        call would collide with the following keyword-bound argument."""
        import functools

        def diffusivity(sto, T, D_ref, Ea, constant=False):
            # constant is a Python control flag, not a symbolic input
            if constant:
                return D_ref * pybamm.exp(-Ea * T)
            return D_ref(sto) * pybamm.exp(-Ea * T)

        func = functools.partial(diffusivity, D_ref=lambda s: s, Ea=2.0)
        efp = convert_function_to_symbolic_expression(func, "D")

        assert efp.func_args == ["sto", "T"]

    def test_partial_returning_interpolant(self):
        """OCP-style partials bind name/x/y and return an Interpolant."""
        import functools

        def interpolant_func(var, name, x, y):
            return pybamm.Interpolant(x, y, var, name=name, interpolator="linear")

        x_data = np.array([0.0, 0.5, 1.0])
        y_data = np.array([1.0, 2.0, 3.0])
        func = functools.partial(interpolant_func, name="U", x=x_data, y=y_data)
        efp = convert_function_to_symbolic_expression(func, "U")

        assert efp.func_args == ["var"]
        src = efp.to_source()
        assert "def interpolant_func(var):" in src
        assert 'name="U"' in src


class TestExpressionFunctionParameter:
    def test_basic_serialisation(self):
        x = pybamm.SpatialVariable("x", domain="negative electrode")
        expr = pybamm.FunctionParameter("b", {"x": x}) + pybamm.Parameter("c")

        efp = ExpressionFunctionParameter("f", expr, "f", ["x"])
        src = efp.to_source()

        # Check flexible matching (order may differ)
        assert "def f(x):" in src
        assert 'Parameter("c")' in src
        assert "b" in src or "FunctionParameter" in src

    def test_multiple_args(self):
        x = pybamm.Variable("x")
        y = pybamm.Variable("y")
        expr = x * y + pybamm.Parameter("d")

        efp = ExpressionFunctionParameter("f", expr, "f", ["x", "y"])
        src = efp.to_source()

        assert "def f(x, y):" in src
        assert "x*y" in src or "x * y" in src
        assert 'Parameter("d")' in src

    def test_nested_expression(self):
        z = pybamm.Variable("z")
        expr = pybamm.Parameter("a") * (z + 2)

        efp = ExpressionFunctionParameter("f", expr, "f", ["z"])
        src = efp.to_source()

        assert "def f(z):" in src
        assert 'Parameter("a")' in src
        assert "(z + 2" in src  # allows 2 or 2.0

    def test_interpolant_1d(self):
        """Test that 1D Interpolant is properly serialized with data arrays."""
        x_data = np.array([0.0, 0.5, 1.0])
        y_data = np.array([1.0, 2.0, 3.0])
        sto = pybamm.Parameter("sto")
        interp = pybamm.Interpolant([x_data], y_data, sto, name="D_interp")
        scale = pybamm.Parameter("scale")
        expr = scale * interp

        efp = ExpressionFunctionParameter("D_func", expr, "D_func", ["sto"])
        src = efp.to_source()

        assert "def D_func(sto):" in src
        assert "pybamm.Interpolant" in src
        assert "np.array([0.0, 0.5, 1.0])" in src
        assert "np.array([1.0, 2.0, 3.0])" in src
        assert 'name="D_interp"' in src
        assert 'interpolator="linear"' in src
        assert 'Parameter("scale")' in src

    def test_differentiated_interpolant_1d(self):
        # The derivative order is part of the constructor call
        x_data = np.array([0.0, 0.5, 1.0])
        sto = pybamm.Parameter("sto")
        interp = pybamm.Interpolant(
            [x_data], x_data**2, sto, name="D_interp", interpolator="cubic"
        )
        efp = ExpressionFunctionParameter("D_func", interp.diff(sto), "D_func", ["sto"])
        assert "_num_derivatives=1" in efp.to_source()
        assert (
            "_num_derivatives"
            not in ExpressionFunctionParameter(
                "D_func", interp, "D_func", ["sto"]
            ).to_source()
        )

    def test_interpolant_symbolic_y_raises(self):
        sto = pybamm.Parameter("sto")
        values = pybamm.numpy_concatenation(
            pybamm.Parameter("a"), pybamm.Parameter("b")
        )
        interp = pybamm.Interpolant(np.array([0.0, 1.0]), values, sto, name="fit")
        efp = ExpressionFunctionParameter("f", interp, "f", ["sto"])
        with pytest.raises(NotImplementedError, match=r"'fit' has symbolic y"):
            efp.to_source()

    def test_interpolant_2d(self):
        """Test that 2D Interpolant is properly serialized with data arrays."""
        x1_data = np.array([0.0, 0.5, 1.0])
        x2_data = np.array([300.0, 310.0])
        y_data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        sto = pybamm.Parameter("sto")
        T = pybamm.Parameter("T")
        interp = pybamm.Interpolant([x1_data, x2_data], y_data, [sto, T], name="D_2d")

        efp = ExpressionFunctionParameter("D_func", interp, "D_func", ["sto", "T"])
        src = efp.to_source()

        assert "def D_func(sto, T):" in src
        assert "pybamm.Interpolant" in src
        assert "np.array([0.0, 0.5, 1.0])" in src
        assert "np.array([300.0, 310.0])" in src
        assert "[sto, T]" in src
        assert 'name="D_2d"' in src

    def test_interpolant_3d(self):
        """Test that 3D Interpolant is properly serialized with data arrays."""
        x1_data = np.array([0.0, 1.0])
        x2_data = np.array([300.0, 310.0])
        x3_data = np.array([0.1, 0.2])
        y_data = np.ones((2, 2, 2))
        sto = pybamm.Parameter("sto")
        T = pybamm.Parameter("T")
        c = pybamm.Parameter("c")
        interp = pybamm.Interpolant(
            [x1_data, x2_data, x3_data], y_data, [sto, T, c], name="D_3d"
        )

        efp = ExpressionFunctionParameter("D_func", interp, "D_func", ["sto", "T", "c"])
        src = efp.to_source()

        assert "def D_func(sto, T, c):" in src
        assert "pybamm.Interpolant" in src
        assert "np.array([0.0, 1.0])" in src
        assert "np.array([300.0, 310.0])" in src
        assert "np.array([0.1, 0.2])" in src
        assert "[sto, T, c]" in src
        assert 'name="D_3d"' in src


class TestGeometrySerialization:
    def test_serialise_and_load_geometry(self):
        """Test saving and loading geometry to/from file."""
        # Create a custom geometry
        geometry = pybamm.battery_geometry()

        # Use temporary directory for test files
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "test_geometry.json"

            # Save geometry
            Serialise.save_custom_geometry(geometry, filename=str(filepath))
            assert filepath.exists()

            # Load geometry
            loaded_geometry = Serialise.load_custom_geometry(str(filepath))

            # Verify domains match
            assert set(loaded_geometry.keys()) == set(geometry.keys())

            # Verify spatial variables and their bounds
            for domain in geometry:
                assert domain in loaded_geometry
                # Compare variable names
                orig_vars = {
                    (var.name if hasattr(var, "name") else var)
                    for var in geometry[domain]
                    if var != "tabs"
                }
                loaded_vars = {
                    (var.name if hasattr(var, "name") else var)
                    for var in loaded_geometry[domain]
                    if var != "tabs"
                }
                assert orig_vars == loaded_vars

    def test_serialise_and_load_geometry_dict(self):
        """Test serializing to dict and loading from dict."""
        # Create a custom geometry
        geometry = pybamm.battery_geometry()

        # Serialize to dict
        geometry_dict = Serialise.serialise_custom_geometry(geometry)

        # Verify structure
        assert "schema_version" in geometry_dict
        assert "pybamm_version" in geometry_dict
        assert "geometry" in geometry_dict

        # Load from dict
        loaded_geometry = Serialise.load_custom_geometry(geometry_dict)

        # Verify domains match
        assert set(loaded_geometry.keys()) == set(geometry.keys())

    def test_geometry_with_default_filename(self, monkeypatch):
        """Test geometry saving with auto-generated filename."""
        geometry = pybamm.battery_geometry()

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            monkeypatch.context() as m,
        ):
            m.chdir(tmpdir)

            # Save with no filename (auto-generate)
            Serialise.save_custom_geometry(geometry)

            # Check a file was created
            json_files = list(Path(tmpdir).glob("geometry_*.json"))
            assert len(json_files) == 1

    def test_geometry_invalid_extension(self):
        """Test that non-.json extension raises error."""
        geometry = pybamm.battery_geometry()

        with pytest.raises(ValueError, match=r"must end with '\.json' extension"):
            Serialise.save_custom_geometry(geometry, filename="test.txt")


class TestSpatialMethodsSerialization:
    @pytest.mark.parametrize(
        "method_info",
        [
            {"class": "OrderedDict", "module": "collections", "options": {}},
            {"$type": "type", "class": "collections.OrderedDict", "options": {}},
        ],
    )
    def test_spatial_method_item_rejects_other_classes(self, method_info):
        with pytest.raises(sk.SerialisationError, match=r"not a pybamm\.SpatialMethod"):
            Serialise.deserialise_spatial_method_item(method_info)

    def test_serialise_and_load_spatial_methods(self):
        """Test saving and loading spatial methods to/from file."""
        # Create spatial methods dict
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
            "current collector": pybamm.ZeroDimensionalSpatialMethod(),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "test_spatial_methods.json"

            # Save spatial methods
            Serialise.save_spatial_methods(spatial_methods, filename=str(filepath))
            assert filepath.exists()

            # Load spatial methods
            loaded_methods = Serialise.load_spatial_methods(str(filepath))

            # Verify domains match
            assert set(loaded_methods.keys()) == set(spatial_methods.keys())

            # Verify class types match
            for domain, method in spatial_methods.items():
                assert isinstance(loaded_methods[domain], type(method))

            # Verify options are preserved
            for domain, method in spatial_methods.items():
                if hasattr(method, "options"):
                    assert loaded_methods[domain].options == method.options

    def test_serialise_and_load_spatial_methods_dict(self):
        """Test serializing to dict and loading from dict."""
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
        }

        # Serialize to dict
        methods_dict = Serialise.serialise_spatial_methods(spatial_methods)

        # Verify structure
        assert "schema_version" in methods_dict
        assert "pybamm_version" in methods_dict
        assert "spatial_methods" in methods_dict

        # Load from dict
        loaded_methods = Serialise.load_spatial_methods(methods_dict)

        # Verify domains match
        assert set(loaded_methods.keys()) == set(spatial_methods.keys())

    def test_spatial_methods_with_options(self):
        """Test that custom options are preserved."""
        # Create spatial method with custom options
        custom_options = {
            "extrapolation": {
                "order": {"gradient": "linear", "value": "quadratic"},
                "use bcs": True,
            },
            "harmonic flux coefficients": True,
        }
        spatial_methods = {"macroscale": pybamm.FiniteVolume(options=custom_options)}

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "test_methods.json"

            # Save and load
            Serialise.save_spatial_methods(spatial_methods, filename=str(filepath))
            loaded_methods = Serialise.load_spatial_methods(str(filepath))

            # Verify options are preserved
            assert loaded_methods["macroscale"].options == custom_options

    def test_spatial_methods_invalid_class(self):
        """Test error handling for invalid spatial method class."""
        # Create invalid spatial methods data
        invalid_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "spatial_methods": {
                "macroscale": {
                    "class": "NonExistentMethod",
                    "module": "pybamm.spatial_methods.finite_volume",
                    "options": {},
                }
            },
        }

        with pytest.raises(ImportError):
            Serialise.load_spatial_methods(invalid_data)


class TestVarPtsSerialization:
    def test_serialise_and_load_var_pts(self):
        """Test saving and loading var_pts to/from file."""
        # Create var_pts with string keys
        var_pts = {
            "x_n": 20,
            "x_s": 25,
            "x_p": 30,
            "r_n": 15,
            "r_p": 15,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "test_var_pts.json"

            # Save var_pts
            Serialise.save_var_pts(var_pts, filename=str(filepath))
            assert filepath.exists()

            # Load var_pts
            loaded_var_pts = Serialise.load_var_pts(str(filepath))

            # Verify all keys and values match
            assert loaded_var_pts == var_pts

    def test_serialise_and_load_var_pts_dict(self):
        """Test serializing to dict and loading from dict."""
        var_pts = {"x_n": 20, "x_s": 25, "x_p": 30}

        # Serialize to dict
        var_pts_dict = Serialise.serialise_var_pts(var_pts)

        # Verify structure
        assert "schema_version" in var_pts_dict
        assert "pybamm_version" in var_pts_dict
        assert "var_pts" in var_pts_dict

        # Load from dict
        loaded_var_pts = Serialise.load_var_pts(var_pts_dict)

        # Verify match
        assert loaded_var_pts == var_pts

    def test_var_pts_with_spatial_variables(self):
        """Test var_pts with SpatialVariable keys."""
        # Create var_pts with SpatialVariable keys
        x_n = pybamm.SpatialVariable("x_n", domain="negative electrode")
        x_s = pybamm.SpatialVariable("x_s", domain="separator")

        var_pts = {
            x_n: 20,
            x_s: 25,
            "r_p": 15,  # Mix with string key
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "test_var_pts.json"

            # Save var_pts
            Serialise.save_var_pts(var_pts, filename=str(filepath))

            # Load var_pts (will have all string keys)
            loaded_var_pts = Serialise.load_var_pts(str(filepath))

            # Verify all keys are converted to strings
            expected = {"x_n": 20, "x_s": 25, "r_p": 15}
            assert loaded_var_pts == expected

    def test_var_pts_mixed_keys(self):
        """Test var_pts with both string and SpatialVariable keys."""
        x_n = pybamm.SpatialVariable("x_n", domain="negative electrode")
        var_pts = {
            x_n: 20,
            "x_s": 25,
            "x_p": 30,
        }

        # Serialize to dict
        var_pts_dict = Serialise.serialise_var_pts(var_pts)

        # All keys should be strings
        assert set(var_pts_dict["var_pts"].keys()) == {"x_n", "x_s", "x_p"}

    def test_var_pts_with_default_filename(self, monkeypatch):
        """Test var_pts saving with auto-generated filename."""
        var_pts = {"x_n": 20}

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            monkeypatch.context() as m,
        ):
            m.chdir(tmpdir)

            # Save with no filename (auto-generate)
            Serialise.save_var_pts(var_pts)

            # Check a file was created
            json_files = list(Path(tmpdir).glob("var_pts_*.json"))
            assert len(json_files) == 1


class TestSubmeshTypesSerialization:
    def test_2plus1d_default_submesh_types_round_trip(self):
        model = pybamm.lithium_ion.SPM(
            {"current collector": "potential pair", "dimensionality": 2}
        )
        data = json.loads(
            json.dumps(Serialise.serialise_submesh_types(model.default_submesh_types))
        )
        loaded = Serialise.load_submesh_types(data)
        geometry = model.default_geometry
        model.default_parameter_values.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, loaded, model.default_var_pts)
        assert isinstance(mesh["current collector"], pybamm.UnstructuredSubMesh)

    def test_serialise_and_load_submesh_types(self):
        """Test saving and loading submesh types to/from file."""
        # Create submesh types dict
        submesh_types = {
            "negative electrode": pybamm.MeshGenerator(pybamm.Uniform1DSubMesh),
            "separator": pybamm.MeshGenerator(pybamm.Uniform1DSubMesh),
            "positive electrode": pybamm.MeshGenerator(pybamm.Uniform1DSubMesh),
            "current collector": pybamm.MeshGenerator(pybamm.SubMesh0D),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "test_submesh_types.json"

            # Save submesh types
            Serialise.save_submesh_types(submesh_types, filename=str(filepath))
            assert filepath.exists()

            # Load submesh types
            loaded_submesh_types = Serialise.load_submesh_types(str(filepath))

            # Verify domains match
            assert set(loaded_submesh_types.keys()) == set(submesh_types.keys())

            # Verify class types match
            for domain, submesh_type in submesh_types.items():
                assert isinstance(loaded_submesh_types[domain], type(submesh_type))

    def test_serialise_and_load_submesh_types_dict(self):
        """Test serializing to dict and loading from dict."""
        submesh_types = {
            "negative electrode": pybamm.MeshGenerator(pybamm.Uniform1DSubMesh),
            "separator": pybamm.MeshGenerator(pybamm.Uniform1DSubMesh),
        }

        # Serialize to dict
        submesh_dict = Serialise.serialise_submesh_types(submesh_types)

        # Verify structure
        assert "schema_version" in submesh_dict
        assert "pybamm_version" in submesh_dict
        assert "submesh_types" in submesh_dict

        # Load from dict
        loaded_submesh_types = Serialise.load_submesh_types(submesh_dict)

        # Verify domains match
        assert set(loaded_submesh_types.keys()) == set(submesh_types.keys())

    def test_submesh_types_with_default_filename(self, monkeypatch):
        """Test submesh types saving with auto-generated filename."""
        submesh_types = {
            "negative electrode": pybamm.MeshGenerator(pybamm.Uniform1DSubMesh),
        }

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            monkeypatch.context() as m,
        ):
            m.chdir(tmpdir)

            # Save with no filename (auto-generate)
            Serialise.save_submesh_types(submesh_types)

            # Check a file was created
            json_files = list(Path(tmpdir).glob("submesh_types_*.json"))
            assert len(json_files) == 1

    def test_submesh_types_invalid_class(self):
        """Test error handling for invalid submesh type class."""
        # Create invalid submesh types data
        invalid_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "submesh_types": {
                "negative electrode": {
                    "class": "NonExistentMesh",
                    "module": "pybamm.meshes.zero_dimensional_submesh",
                }
            },
        }

        with pytest.raises(ImportError):
            Serialise.load_submesh_types(invalid_data)

    def test_submesh_types_invalid_extension(self):
        """Test that non-.json extension raises error."""
        submesh_types = {
            "negative electrode": pybamm.MeshGenerator(pybamm.Uniform1DSubMesh),
        }

        with pytest.raises(ValueError, match=r"must end with '\.json' extension"):
            Serialise.save_submesh_types(submesh_types, filename="test.txt")

    def test_submesh_item_emits_kernel_class_reference(self):
        item = Serialise.serialise_submesh_item(pybamm.Uniform1DSubMesh)
        assert item["$type"] == "type"
        assert (
            item["class"] == "pybamm.meshes.one_dimensional_submeshes.Uniform1DSubMesh"
        )

    def test_submesh_item_reads_both_shapes(self):
        legacy = {
            "class": "Uniform1DSubMesh",
            "module": "pybamm.meshes.one_dimensional_submeshes",
        }
        canonical = {
            "$type": "type",
            "class": "pybamm.meshes.one_dimensional_submeshes.Uniform1DSubMesh",
        }
        for shape in (legacy, canonical):
            cls = Serialise.deserialise_submesh_item(shape, return_class_only=True)
            assert cls is pybamm.Uniform1DSubMesh

    @pytest.mark.parametrize("return_class_only", [True, False])
    def test_submesh_item_rejects_other_classes(self, return_class_only):
        item = {"class": "OrderedDict", "module": "collections"}
        with pytest.raises(sk.SerialisationError, match=r"not a pybamm\.SubMesh"):
            Serialise.deserialise_submesh_item(
                item, return_class_only=return_class_only
            )

    def test_submesh_item_round_trips_meshgenerator_with_params(self):
        gen = pybamm.MeshGenerator(pybamm.Uniform1DSubMesh, {"npts": 7})
        item = Serialise.serialise_submesh_item(gen)
        restored = Serialise.deserialise_submesh_item(item, return_class_only=False)
        assert isinstance(restored, pybamm.MeshGenerator)
        assert restored.submesh_type is pybamm.Uniform1DSubMesh
        assert restored.submesh_params == {"npts": 7}

    @staticmethod
    def _round_trip_generator(generator):
        data = json.loads(
            json.dumps(Serialise.serialise_submesh_types({"cell": generator}))
        )
        return Serialise.load_submesh_types(data)["cell"]

    @pytest.mark.parametrize(("geom_type", "h"), [("pouch", "0.05"), ("cylinder", 0.2)])
    def test_scikit_fem_generator_3d_round_trip(self, geom_type, h):
        generator = pybamm.ScikitFemGenerator3D(geom_type, h=h)
        restored = self._round_trip_generator(generator)
        assert type(restored) is pybamm.ScikitFemGenerator3D
        assert restored.geom_type == geom_type
        assert restored.gen_params == {"h": h}
        assert restored.submesh_type is pybamm.ScikitFemSubMesh3D

    @pytest.mark.parametrize("element_type", [None, "quad", "tetrahedron"])
    def test_unstructured_mesh_generator_round_trip(self, element_type):
        generator = pybamm.UnstructuredMeshGenerator(
            coord_sys="cylindrical polar",
            element_type=None
            if element_type is None
            else pybamm.meshes.unstructured_submesh.ElementType(element_type),
        )
        restored = self._round_trip_generator(generator)
        assert type(restored) is pybamm.UnstructuredMeshGenerator
        assert restored.coord_sys == "cylindrical polar"
        assert restored._element_type == element_type
        assert restored.submesh_type is pybamm.UnstructuredSubMesh

    def test_reloaded_unstructured_generator_builds_mesh(self):
        generator = pybamm.UnstructuredMeshGenerator(element_type="quad")
        restored = self._round_trip_generator(generator)
        x = pybamm.SpatialVariable("x", domain="cell", direction="lr")
        z = pybamm.SpatialVariable("z", domain="cell", direction="tb")
        geometry = {"cell": {x: {"min": 0, "max": 1}, z: {"min": 0, "max": 2}}}
        mesh = pybamm.Mesh(geometry, {"cell": restored}, {x: 3, z: 4})
        submesh = mesh["cell"]
        assert isinstance(submesh, pybamm.UnstructuredSubMesh)
        assert submesh.element_type == "quad"
        assert submesh.npts == 12

    def test_generator_defined_in_function_refuses_to_serialise(self):
        class LocalGenerator(pybamm.MeshGenerator):
            pass

        with pytest.raises(pybamm.SerialisationError, match=r"inside a function"):
            Serialise.serialise_submesh_types(
                {"cell": LocalGenerator(pybamm.Uniform1DSubMesh)}
            )

    def test_mesh_generator_to_config_round_trips_subclass(self):
        generator = pybamm.ScikitFemGenerator3D("pouch", h=0.1)
        restored = pybamm.MeshGenerator.from_config(generator.to_config())
        assert type(restored) is pybamm.ScikitFemGenerator3D
        assert restored.gen_params == {"h": 0.1}

    @pytest.mark.parametrize(
        "generator",
        [
            pybamm.UserSuppliedSubmesh3D("mesh.msh", {"x_min": 1}, {"cell": 2}),
            pybamm.UserSuppliedUnstructuredMesh("mesh.msh"),
            pybamm.TaggedSubMeshGenerator("cell", "mesh.msh"),
        ],
    )
    def test_file_based_generators_refuse_to_serialise(self, generator):
        with pytest.raises(
            pybamm.SerialisationError, match=r"reads its mesh from 'mesh\.msh'"
        ):
            Serialise.serialise_submesh_types({"cell": generator})

    def test_generator_subclass_with_base_constructor_round_trips(self):
        generator = _CallOnlyGenerator(pybamm.Exponential1DSubMesh, {"side": "left"})
        restored = self._round_trip_generator(generator)
        assert type(restored) is _CallOnlyGenerator
        assert restored.submesh_type is pybamm.Exponential1DSubMesh
        assert restored.submesh_params == {"side": "left"}

    def test_generator_submesh_params_outside_constructor_are_restored(self):
        generator = _ExtraParamsGenerator("a")
        generator.submesh_params = {"npts": 4}
        restored = self._round_trip_generator(generator)
        assert type(restored) is _ExtraParamsGenerator
        assert restored.label == "a"
        assert restored.submesh_params == {"npts": 4}

    def test_generator_subclass_without_params_hook_refuses_to_serialise(self):
        class CustomGenerator(pybamm.MeshGenerator):
            def __init__(self, spacing):
                super().__init__(pybamm.Uniform1DSubMesh)
                self.spacing = spacing

        with pytest.raises(
            pybamm.SerialisationError,
            match=r"takes __init__ from .* but generator_params from",
        ):
            Serialise.serialise_submesh_types({"cell": CustomGenerator(2)})
        with pytest.raises(
            pybamm.SerialisationError, match=r"does not define generator_params"
        ):
            CustomGenerator(2).generator_params()

    def test_generator_subclass_inheriting_params_past_new_init_refuses(self):
        class PouchGenerator(pybamm.ScikitFemGenerator3D):
            def __init__(self, h):
                super().__init__("pouch", h=h)

        with pytest.raises(
            pybamm.SerialisationError,
            match=r"takes __init__ from .* but generator_params from",
        ):
            Serialise.serialise_submesh_types({"cell": PouchGenerator(0.2)})

    def test_generator_params_from_mixin_ahead_of_init_round_trips(self):
        restored = self._round_trip_generator(
            _MixinParamsGenerator(element_type="quad")
        )
        assert type(restored) is _MixinParamsGenerator
        assert restored.generator_params() == {
            "coord_sys": "cartesian",
            "element_type": "quad",
        }

    def test_generator_params_unusable_by_base_init_refuse_to_serialise(self):
        with pytest.raises(
            pybamm.SerialisationError, match=r"uses MeshGenerator\.__init__"
        ):
            Serialise.serialise_submesh_types(
                {"cell": _BaseInitWithParamsGenerator(pybamm.Uniform1DSubMesh)}
            )

    def test_load_rejects_generator_class_that_is_not_a_mesh_generator(self):
        item = Serialise.serialise_submesh_item(
            pybamm.ScikitFemGenerator3D("pouch", h=0.1)
        )
        item["generator"]["class"] = "pybamm.meshes.meshes.Mesh"
        with pytest.raises(ImportError, match=r"is not a pybamm\.MeshGenerator"):
            Serialise.load_submesh_types(
                {"schema_version": "1.1", "submesh_types": {"cell": item}}
            )

    def test_load_rejects_generator_entry_that_is_not_a_class_reference(self):
        item = Serialise.serialise_submesh_item(
            pybamm.ScikitFemGenerator3D("pouch", h=0.1)
        )
        item["generator"]["$type"] = "builtins.float"
        with pytest.raises(ImportError, match=r"not a class reference"):
            Serialise.load_submesh_types(
                {"schema_version": "1.1", "submesh_types": {"cell": item}}
            )

    def test_plain_mesh_generator_document_is_unchanged(self):
        item = Serialise.serialise_submesh_item(
            pybamm.MeshGenerator(pybamm.Uniform1DSubMesh, {"npts": 3})
        )
        assert "generator" not in item

    def test_document_without_generator_class_loads_as_mesh_generator(self):
        old_document = {
            "schema_version": "1.1",
            "submesh_types": {
                "cell": {
                    "$type": "type",
                    "class": "pybamm.meshes.scikit_fem_submeshes_3d.ScikitFemSubMesh3D",
                },
                "negative electrode": {
                    "class": "Uniform1DSubMesh",
                    "module": "pybamm.meshes.one_dimensional_submeshes",
                    "submesh_params": {"npts": 4},
                },
            },
        }
        loaded = Serialise.load_submesh_types(old_document)
        assert type(loaded["cell"]) is pybamm.MeshGenerator
        assert loaded["cell"].submesh_type is pybamm.ScikitFemSubMesh3D
        assert type(loaded["negative electrode"]) is pybamm.MeshGenerator
        assert loaded["negative electrode"].submesh_params == {"npts": 4}


class TestSerializationErrorHandling:
    def test_invalid_schema_version_geometry(self):
        """Test that invalid schema version raises error."""
        invalid_data = {
            "schema_version": "99.0",
            "pybamm_version": pybamm.__version__,
            "geometry": {},
        }

        with pytest.raises(ValueError, match=r"Unsupported schema version"):
            Serialise.load_custom_geometry(invalid_data)

    def test_missing_geometry_section(self):
        """Test error when geometry section is missing."""
        invalid_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
        }

        with pytest.raises(KeyError, match=r"Missing 'geometry' section"):
            Serialise.load_custom_geometry(invalid_data)

    def test_missing_spatial_methods_section(self):
        """Test error when spatial_methods section is missing."""
        invalid_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
        }

        with pytest.raises(KeyError, match=r"Missing 'spatial_methods' section"):
            Serialise.load_spatial_methods(invalid_data)

    def test_missing_var_pts_section(self):
        """Test error when var_pts section is missing."""
        invalid_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
        }

        with pytest.raises(KeyError, match=r"Missing 'var_pts' section"):
            Serialise.load_var_pts(invalid_data)

    def test_file_not_found_geometry(self):
        """Test FileNotFoundError for non-existent file."""
        with pytest.raises(FileNotFoundError):
            Serialise.load_custom_geometry("nonexistent_file.json")

    def test_file_not_found_spatial_methods(self):
        """Test FileNotFoundError for non-existent file."""
        with pytest.raises(FileNotFoundError):
            Serialise.load_spatial_methods("nonexistent_file.json")

    def test_file_not_found_var_pts(self):
        """Test FileNotFoundError for non-existent file."""
        with pytest.raises(FileNotFoundError):
            Serialise.load_var_pts("nonexistent_file.json")

    def test_missing_submesh_types_section(self):
        """Test error when submesh_types section is missing."""
        invalid_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
        }

        with pytest.raises(KeyError, match=r"Missing 'submesh_types' section"):
            Serialise.load_submesh_types(invalid_data)

    def test_file_not_found_submesh_types(self):
        """Test FileNotFoundError for non-existent file."""
        with pytest.raises(FileNotFoundError):
            Serialise.load_submesh_types("nonexistent_file.json")


class TestSerializationEdgeCases:
    """Tests for edge cases and uncovered code paths in serialization."""

    def test_geometry_with_symbol_keys(self):
        """Test geometry serialization with Symbol keys (not string keys)."""
        # Create a geometry with SpatialVariable as keys
        x_n = pybamm.SpatialVariable("x_n", domain="negative electrode")
        r_n = pybamm.SpatialVariable("r_n", domain="negative particle")

        # Create a custom geometry with Symbol keys
        geometry = pybamm.Geometry(
            {
                "negative electrode": {
                    x_n: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}
                },
                "negative particle": {
                    r_n: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}
                },
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "geometry_symbol_keys.json"

            # Save and load
            Serialise.save_custom_geometry(geometry, filename=str(filepath))
            loaded_geometry = Serialise.load_custom_geometry(str(filepath))

            # Verify domains exist
            assert "negative electrode" in loaded_geometry
            assert "negative particle" in loaded_geometry

            # Verify Symbol keys are reconstructed
            for domain in loaded_geometry:
                for key in loaded_geometry[domain]:
                    if isinstance(key, pybamm.Symbol):
                        assert hasattr(key, "name")

    def test_geometry_with_non_dict_value(self):
        """Test geometry with non-dict value for string key."""
        # Create a custom geometry with a non-dict value (primitive)
        geometry = pybamm.Geometry(
            {
                "current collector": {
                    "position": 1  # Non-dict value (primitive)
                }
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "geometry_non_dict.json"

            # Save and load
            Serialise.save_custom_geometry(geometry, filename=str(filepath))
            loaded_geometry = Serialise.load_custom_geometry(str(filepath))

            # Verify the geometry was saved and loaded
            assert "current collector" in loaded_geometry
            assert loaded_geometry["current collector"]["position"] == 1

    def test_geometry_file_write_error(self, monkeypatch):
        """Test OSError handling when writing geometry file."""
        geometry = pybamm.battery_geometry()

        # Mock open to raise OSError
        def mock_open_error(*args, **kwargs):
            raise OSError("Permission denied")

        monkeypatch.setattr("builtins.open", mock_open_error)

        with pytest.raises(ValueError, match=r"Failed to save custom geometry"):
            Serialise.save_custom_geometry(geometry, filename="test.json")

    def test_geometry_invalid_json(self):
        """Test JSONDecodeError when loading geometry with invalid JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "invalid.json"

            # Write invalid JSON
            with open(filepath, "w") as f:
                f.write("{invalid json content")

            with pytest.raises(ValueError, match=r"contains invalid JSON"):
                Serialise.load_custom_geometry(str(filepath))

    def test_spatial_methods_invalid_filename_extension(self):
        """Test that non-.json filename raises error for spatial methods."""
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}

        with pytest.raises(ValueError, match=r"must end with '\.json' extension"):
            Serialise.save_spatial_methods(spatial_methods, filename="test.txt")

    def test_spatial_methods_file_write_error(self, monkeypatch):
        """Test OSError handling when writing spatial methods file."""
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}

        # Mock open to raise OSError
        def mock_open_error(*args, **kwargs):
            raise OSError("Disk full")

        monkeypatch.setattr("builtins.open", mock_open_error)

        with pytest.raises(ValueError, match=r"Failed to save spatial methods"):
            Serialise.save_spatial_methods(spatial_methods, filename="test.json")

    def test_spatial_methods_general_error(self, monkeypatch):
        """Test general exception handling in save_spatial_methods."""
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}

        # Mock serialise to raise an exception
        def mock_serialise_error(*args):
            raise RuntimeError("Serialization failed")

        monkeypatch.setattr(
            "pybamm.expression_tree.operations.serialise.Serialise.serialise_spatial_methods",
            mock_serialise_error,
        )

        with pytest.raises(ValueError, match=r"Failed to save spatial methods"):
            Serialise.save_spatial_methods(spatial_methods)

    def test_var_pts_invalid_filename_extension(self):
        """Test that non-.json filename raises error for var_pts."""
        var_pts = {"x_n": 20}

        with pytest.raises(ValueError, match=r"must end with '\.json' extension"):
            Serialise.save_var_pts(var_pts, filename="test.txt")

    def test_var_pts_file_write_error(self, monkeypatch):
        """Test OSError handling when writing var_pts file."""
        var_pts = {"x_n": 20}

        # Mock open to raise OSError
        def mock_open_error(*args, **kwargs):
            raise OSError("Write failed")

        monkeypatch.setattr("builtins.open", mock_open_error)

        with pytest.raises(ValueError, match=r"Failed to save var_pts"):
            Serialise.save_var_pts(var_pts, filename="test.json")

    def test_var_pts_general_error(self, monkeypatch):
        """Test general exception handling in save_var_pts."""
        var_pts = {"x_n": 20}

        # Mock serialise to raise an exception
        def mock_serialise_error(*args):
            raise RuntimeError("Serialization failed")

        monkeypatch.setattr(
            "pybamm.expression_tree.operations.serialise.Serialise.serialise_var_pts",
            mock_serialise_error,
        )

        with pytest.raises(ValueError, match=r"Failed to save var_pts"):
            Serialise.save_var_pts(var_pts)

    def test_submesh_types_file_write_error(self, monkeypatch):
        """Test OSError handling when writing submesh types file."""
        submesh_types = {
            "negative electrode": pybamm.MeshGenerator(pybamm.Uniform1DSubMesh)
        }

        # Mock open to raise OSError
        def mock_open_error(*args, **kwargs):
            raise OSError("Write failed")

        monkeypatch.setattr("builtins.open", mock_open_error)

        with pytest.raises(ValueError, match=r"Failed to save submesh types"):
            Serialise.save_submesh_types(submesh_types, filename="test.json")

    def test_submesh_types_general_error(self, monkeypatch):
        """Test general exception handling in save_submesh_types."""
        submesh_types = {
            "negative electrode": pybamm.MeshGenerator(pybamm.Uniform1DSubMesh)
        }

        # Mock serialise to raise an exception
        def mock_serialise_error(*args):
            raise RuntimeError("Serialization failed")

        monkeypatch.setattr(
            "pybamm.expression_tree.operations.serialise.Serialise.serialise_submesh_types",
            mock_serialise_error,
        )

        with pytest.raises(ValueError, match=r"Failed to save submesh types"):
            Serialise.save_submesh_types(submesh_types)

    def test_geometry_general_error(self, monkeypatch):
        """Test general exception handling in save_custom_geometry."""
        geometry = pybamm.battery_geometry()

        # Mock serialise to raise an exception
        def mock_serialise_error(*args):
            raise RuntimeError("Geometry serialization failed")

        monkeypatch.setattr(
            "pybamm.expression_tree.operations.serialise.Serialise.serialise_custom_geometry",
            mock_serialise_error,
        )

        with pytest.raises(ValueError, match=r"Failed to save custom geometry"):
            Serialise.save_custom_geometry(geometry)

    def test_spatial_methods_default_filename(self, monkeypatch):
        """Test spatial methods with auto-generated filename."""
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            monkeypatch.context() as m,
        ):
            m.chdir(tmpdir)

            # Save with no filename (auto-generate)
            Serialise.save_spatial_methods(spatial_methods)

            # Check a file was created
            json_files = list(Path(tmpdir).glob("spatial_methods_*.json"))
            assert len(json_files) == 1

    def test_geometry_with_non_symbol_values_in_symbol_key(self):
        """Test geometry with non-Symbol values nested in Symbol-keyed dict."""
        x_n = pybamm.SpatialVariable("x_n", domain="negative electrode")

        # Create geometry with Symbol key but non-Symbol value
        geometry = pybamm.Geometry({"negative electrode": {x_n: {"min": 0, "max": 1}}})

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "geometry_mixed.json"

            # Save and load
            Serialise.save_custom_geometry(geometry, filename=str(filepath))
            loaded_geometry = Serialise.load_custom_geometry(str(filepath))

            # Verify the geometry was saved and loaded
            assert "negative electrode" in loaded_geometry

    def test_geometry_reconstruction_non_symbol_value_in_reconstructed(self):
        """Test geometry loading with non-Symbol values that remain non-Symbol."""
        x_n = pybamm.SpatialVariable("x_n", domain="negative electrode")

        # Create a more complex geometry
        geometry = pybamm.Geometry(
            {
                "negative electrode": {
                    x_n: {
                        "min": pybamm.Scalar(0),
                        "max": pybamm.Scalar(1),
                        "tabs": {"negative": {"z_centre": 0.5}},
                    }
                }
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "geometry_tabs.json"

            # Save and load
            Serialise.save_custom_geometry(geometry, filename=str(filepath))
            loaded_geometry = Serialise.load_custom_geometry(str(filepath))

            # Verify the geometry was saved and loaded
            assert "negative electrode" in loaded_geometry

    def test_spatial_methods_invalid_json(self):
        """Test JSONDecodeError when loading spatial methods with invalid JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "invalid_spatial.json"

            # Write invalid JSON
            with open(filepath, "w") as f:
                f.write("{invalid json for spatial methods")

            with pytest.raises(ValueError, match=r"contains invalid JSON"):
                Serialise.load_spatial_methods(str(filepath))

    def test_spatial_methods_unsupported_schema(self):
        """Test unsupported schema version for spatial methods."""
        invalid_data = {
            "schema_version": "999.0",
            "pybamm_version": "1.0.0",
            "spatial_methods": {},
        }

        with pytest.raises(ValueError, match=r"Unsupported schema version"):
            Serialise.load_spatial_methods(invalid_data)

    def test_spatial_methods_import_error(self):
        """Test import error handling in spatial methods loading."""
        invalid_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "spatial_methods": {
                "domain": {
                    "class": "NonExistentClass",
                    "module": "pybamm.spatial_methods.nonexistent",
                    "options": {},
                }
            },
        }

        with pytest.raises(ImportError, match=r"Could not import spatial method"):
            Serialise.load_spatial_methods(invalid_data)

    def test_var_pts_invalid_json(self):
        """Test JSONDecodeError when loading var_pts with invalid JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "invalid_var_pts.json"

            # Write invalid JSON
            with open(filepath, "w") as f:
                f.write("{invalid json for var_pts")

            with pytest.raises(ValueError, match=r"contains invalid JSON"):
                Serialise.load_var_pts(str(filepath))

    def test_var_pts_unsupported_schema(self):
        """Test unsupported schema version for var_pts."""
        invalid_data = {
            "schema_version": "999.0",
            "pybamm_version": "1.0.0",
            "var_pts": {},
        }

        with pytest.raises(ValueError, match=r"Unsupported schema version"):
            Serialise.load_var_pts(invalid_data)

    def test_var_pts_unexpected_key_type(self):
        """Test ValueError for unexpected key type in var_pts."""
        # Create var_pts with an unexpected key type
        var_pts = {123: 20}  # integer key instead of string or SpatialVariable

        with pytest.raises(ValueError, match=r"Unexpected key type in var_pts"):
            Serialise.serialise_var_pts(var_pts)

    def test_submesh_types_without_mesh_generator(self):
        """Test submesh types serialization without MeshGenerator wrapper."""
        # Directly use submesh class without MeshGenerator
        submesh_types = {"negative electrode": pybamm.Uniform1DSubMesh}

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "submesh_no_wrapper.json"

            # This should work - the code handles both cases
            Serialise.save_submesh_types(submesh_types, filename=str(filepath))
            loaded = Serialise.load_submesh_types(str(filepath))

            # Verify it was wrapped in MeshGenerator on load
            assert "negative electrode" in loaded

    def test_submesh_types_invalid_json(self):
        """Test JSONDecodeError when loading submesh types with invalid JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "invalid_submesh.json"

            # Write invalid JSON
            with open(filepath, "w") as f:
                f.write("{invalid json for submesh types")

            with pytest.raises(ValueError, match=r"contains invalid JSON"):
                Serialise.load_submesh_types(str(filepath))

    def test_submesh_types_unsupported_schema(self):
        """Test unsupported schema version for submesh types."""
        invalid_data = {
            "schema_version": "999.0",
            "pybamm_version": "1.0.0",
            "submesh_types": {},
        }

        with pytest.raises(ValueError, match=r"Unsupported schema version"):
            Serialise.load_submesh_types(invalid_data)

    @pytest.mark.parametrize(
        "compress", [False, True], ids=["uncompressed", "compressed"]
    )
    def test_load_custom_model_from_dict(self, compress):
        """Test loading a custom model directly from a dictionary."""
        # Create and save a custom model
        model = pybamm.BaseModel(name="test_dict_model")
        a = pybamm.Variable("a", domain="electrode")
        b = pybamm.Variable("b", domain="electrode")
        model.rhs = {a: b}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.algebraic = {}
        model.boundary_conditions = {a: {"left": (pybamm.Scalar(0), "Dirichlet")}}
        model.events = [pybamm.Event("terminal", pybamm.Scalar(1) - b, "TERMINATION")]
        model.variables = {"a": a, "b": b}

        model_json = Serialise.serialise_custom_model(model, compress=compress)

        # Load from dict directly
        loaded_model = Serialise.load_custom_model(model_json)

        # Verify it loaded correctly
        assert loaded_model.name == "test_dict_model"
        assert isinstance(loaded_model.rhs, dict)

    def test_custom_model_tuple_options_survive_json_round_trip(self):
        """Tuple-valued options must survive a serialise -> JSON -> load round trip.

        JSON has no tuple type, so a tuple option such as
        ``"particle phases": ("2", "1")`` is turned into a list by
        ``json.dumps``/``json.loads``. pybamm's options validation rejects
        lists, so ``load_custom_model`` must convert lists back to tuples
        before assigning ``model.options``.
        """
        model = pybamm.lithium_ion.SPM({"particle phases": ("2", "1")}, build=False)

        serialised = Serialise.serialise_custom_model(model)
        round_tripped = json.loads(json.dumps(serialised))

        loaded = Serialise.load_custom_model(round_tripped)

        assert loaded.options["particle phases"] == ("2", "1")
        assert isinstance(loaded.options["particle phases"], tuple)

    def test_expression_function_parameter_evaluate(self):
        """Test _unary_evaluate method of ExpressionFunctionParameter."""
        x = pybamm.Variable("x")
        expr = x + pybamm.Parameter("c")
        efp = ExpressionFunctionParameter("f", expr, "f", ["x"])

        # Test _unary_evaluate
        result = efp._unary_evaluate(pybamm.Scalar(5))
        assert isinstance(result, pybamm.Scalar)
        assert result.value == 5

    def test_load_model_from_dict(self):
        """Test loading a discretised model from a dictionary instead of a file."""
        model = pybamm.lithium_ion.SPM(name="test_spm_dict")
        geometry = model.default_geometry
        param = model.default_parameter_values
        param.process_model(model)
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)

        # Serialize to dict
        model_dict = Serialise().serialise_model(model)

        # Load from dict
        loaded_model = Serialise().load_model(model_dict)

        # Check that it solves
        solver = loaded_model.default_solver
        solution = solver.solve(loaded_model, [0, 100])
        assert solution.t[-1] == 100

    @staticmethod
    def _serialised_discretised_model():
        model = pybamm.BaseModel(name="tiny")
        a = pybamm.Variable("a")
        model.rhs = {a: -a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"a": a}
        pybamm.Discretisation().process_model(model)
        return Serialise().serialise_model(model)

    def test_load_model_rejects_type_that_is_not_a_model(self, monkeypatch):
        class NotAModel:
            called = False

            @classmethod
            def deserialise(cls, data):
                cls.called = True

        module = types.ModuleType("not_a_pybamm_package")
        module.NotAModel = NotAModel
        monkeypatch.setitem(sys.modules, "not_a_pybamm_package", module)

        model_dict = self._serialised_discretised_model()
        model_dict["$type"] = "not_a_pybamm_package.NotAModel"
        with pytest.raises(
            pybamm.InvalidModelJSONError,
            match=r"is not a subclass of pybamm\.BaseModel",
        ):
            Serialise().load_model(model_dict)
        assert not NotAModel.called

    @pytest.mark.parametrize("tag", ["Scalar", "pybamm.Scalar"])
    def test_load_model_rejects_pybamm_type_that_is_not_a_model(self, tag):
        model_dict = self._serialised_discretised_model()
        model_dict["$type"] = tag
        with pytest.raises(
            pybamm.InvalidModelJSONError,
            match=r"is not a subclass of pybamm\.BaseModel",
        ):
            Serialise().load_model(model_dict)

    def test_load_model_accepts_model_type(self):
        loaded = Serialise().load_model(self._serialised_discretised_model())
        assert type(loaded) is pybamm.BaseModel

    def test_load_model_with_battery_model_param(self):
        """Test loading a model with battery_model parameter specified."""
        model = pybamm.lithium_ion.SPM(name="test_spm_param")
        geometry = model.default_geometry
        param = model.default_parameter_values
        param.process_model(model)
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)

        # Serialize to file
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = (
                Path(tmpdir) / "test_model"
            )  # Don't include .json, save_model adds it
            Serialise().save_model(model, filename=str(filepath))

            # Load with battery_model parameter
            loaded_model = Serialise().load_model(
                str(filepath) + ".json", battery_model=pybamm.lithium_ion.SPM()
            )

            # Check that it solves
            solver = loaded_model.default_solver
            solution = solver.solve(loaded_model, [0, 100])
            assert solution.t[-1] == 100

    def test_load_spatial_methods_general_exception(self):
        """Test general exception handling in load_spatial_methods."""
        invalid_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "spatial_methods": {
                "domain": {
                    "class": "FiniteVolume",
                    "module": "pybamm.spatial_methods.finite_volume",
                    "options": "invalid_options",  # This will cause an exception during instantiation
                }
            },
        }

        # This should raise ImportError because AttributeError is caught and converted
        with pytest.raises(ImportError, match=r"Could not import spatial method"):
            Serialise.load_spatial_methods(invalid_data)

    def test_load_submesh_types_general_exception(self):
        """Test general exception handling in load_submesh_types."""
        invalid_data = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "submesh_types": {
                "domain": {
                    # Missing 'class' key will cause KeyError
                    "module": "pybamm.meshes.one_dimensional_submeshes",
                }
            },
        }

        with pytest.raises(ValueError, match=r"Failed to reconstruct submesh type"):
            Serialise.load_submesh_types(invalid_data)

    def test_load_custom_model_missing_model_section(self, tmp_path):
        """Test that missing 'model' section raises KeyError."""
        model_json = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            # Missing 'model' key
        }

        file_path = tmp_path / "no_model.json"
        with open(file_path, "w") as f:
            json.dump(model_json, f)

        with pytest.raises(KeyError, match=r"Missing 'model' section"):
            Serialise.load_custom_model(str(file_path))

    def test_load_custom_model_empty_base_class(self, tmp_path):
        """Test loading custom model with empty base class (should use pybamm.BaseModel)."""
        model_json = {
            "schema_version": "1.1",
            "pybamm_version": pybamm.__version__,
            "model": {
                "name": "TestModel",
                "base_class": "",  # Empty string should trigger pybamm.BaseModel
                "options": {},
                "rhs": [],
                "algebraic": [],
                "initial_conditions": [],
                "boundary_conditions": [],
                "events": [],
                "variables": {},
            },
        }

        file_path = tmp_path / "empty_base.json"
        with open(file_path, "w") as f:
            json.dump(model_json, f)

        # Should load successfully using pybamm.BaseModel
        loaded_model = Serialise.load_custom_model(str(file_path))
        assert isinstance(loaded_model, pybamm.BaseModel)
        assert loaded_model.name == "TestModel"

    def test_load_parameters_with_string_values(self, tmp_path):
        """Test load_parameters with numeric string values (converted to float)."""
        params = {
            "param1": "3.14",  # Numeric string will be converted to float
            "param2": 42,
        }

        file_path = tmp_path / "params_string.json"
        with open(file_path, "w") as f:
            json.dump(params, f)

        loaded = Serialise.load_parameters(str(file_path))
        assert loaded["param1"] == 3.14  # String was converted to float
        assert loaded["param2"] == 42

    def test_load_parameters_with_dict_values(self, tmp_path):
        """Test load_parameters with dict values (not containing 'type')."""
        params = {
            "param1": {"key1": "value1", "key2": "value2"},
            "param2": 42,
        }

        file_path = tmp_path / "params_dict.json"
        with open(file_path, "w") as f:
            json.dump(params, f)

        loaded = Serialise.load_parameters(str(file_path))
        assert loaded["param1"] == {"key1": "value1", "key2": "value2"}
        assert loaded["param2"] == 42

    def test_load_parameters_unsupported_format(self, tmp_path):
        """Test load_parameters with unsupported parameter format."""
        params = {
            "param1": None,  # None is unsupported
        }

        file_path = tmp_path / "params_unsupported.json"
        with open(file_path, "w") as f:
            json.dump(params, f)

        with pytest.raises(ValueError, match=r"Unsupported parameter format"):
            Serialise.load_parameters(str(file_path))

    def test_load_compressed_model_with_corrupted_data(self, tmp_path):
        """Test that corrupted compressed data raises ValueError."""
        # Create a file with corrupted compressed data
        corrupted_data = {
            "compressed": True,
            "data": "this_is_not_valid_base64_zlib_data!!!",
        }

        file_path = tmp_path / "corrupted_compressed.json"
        with open(file_path, "w") as f:
            json.dump(corrupted_data, f)

        with pytest.raises(ValueError, match=r"Failed to decompress model data"):
            Serialise.load_custom_model(str(file_path))

    def test_compression_reduces_size(self):
        """Test that compression actually reduces the serialized size."""
        model = BasicDFN()

        uncompressed = Serialise.serialise_custom_model(model, compress=False)
        compressed = Serialise.serialise_custom_model(model, compress=True)

        # Convert to JSON strings to compare sizes
        uncompressed_str = json.dumps(uncompressed, default=Serialise._json_encoder)
        compressed_str = json.dumps(compressed)

        # Compressed version should be smaller
        assert len(compressed_str) < len(uncompressed_str)

        # Compressed version should have the marker
        assert compressed.get("compressed") is True
        assert "data" in compressed

    def test_compressed_format_structure(self):
        """Test that compressed output has the expected structure."""
        model = pybamm.BaseModel(name="test")
        a = pybamm.Variable("a")
        model.rhs = {a: pybamm.Scalar(1)}
        model.initial_conditions = {a: pybamm.Scalar(0)}
        model.algebraic = {}
        model.boundary_conditions = {}
        model.events = []
        model.variables = {"a": a}

        compressed = Serialise.serialise_custom_model(model, compress=True)

        # Check structure
        assert set(compressed.keys()) == {"compressed", "data"}
        assert compressed["compressed"] is True
        assert isinstance(compressed["data"], str)

        # Verify the data can be decompressed
        loaded = Serialise.load_custom_model(compressed)
        assert loaded.name == "test"


class TestRegularisationSerialisation:
    """Tests for serialisation of regularisation-related symbols."""

    def test_regpower_serialisation(self):
        """Test round-trip serialisation of RegPower with scale."""
        x = pybamm.Variable("x")
        scale = pybamm.Scalar(10.0)
        rp = pybamm.RegPower(x, 0.5, scale=scale)

        # Convert to JSON and back
        json_dict = convert_symbol_to_json(rp)
        assert json_dict[sk.TAG].endswith("RegPower")
        # Scale is serialized as the third child
        assert len(json_dict["children"]) == 3

        # Reconstruct from JSON
        reconstructed = convert_symbol_from_json(json_dict)
        assert isinstance(reconstructed, pybamm.RegPower)
        # Scale is the third child
        assert reconstructed.children[2] == scale

    def test_regpower_serialisation_no_scale(self):
        """Test round-trip serialisation of RegPower without scale."""
        x = pybamm.Variable("x")
        rp = pybamm.RegPower(x, 0.5)

        json_dict = convert_symbol_to_json(rp)
        assert json_dict[sk.TAG].endswith("RegPower")

        reconstructed = convert_symbol_from_json(json_dict)
        assert isinstance(reconstructed, pybamm.RegPower)
        # scale defaults to Scalar(1)
        assert reconstructed.children[2] == pybamm.Scalar(1)

    def test_hypot_serialisation(self):
        """Test round-trip serialisation of Hypot."""
        a = pybamm.Variable("a")
        b = pybamm.Variable("b")
        h = pybamm.Hypot(a, b)

        json_dict = convert_symbol_to_json(h)
        reconstructed = convert_symbol_from_json(json_dict)

        assert isinstance(reconstructed, pybamm.Hypot)
        assert reconstructed.name == "hypot"

    def test_arcsinh2_serialisation(self):
        """Test round-trip serialisation of Arcsinh2."""
        a = pybamm.Variable("a")
        b = pybamm.Variable("b")
        eps = 1e-10
        f = pybamm.Arcsinh2(a, b, eps=eps)

        json_dict = f.to_json()
        assert json_dict["function"] == "arcsinh2"
        assert json_dict["eps"] == eps

        # Test _from_json
        reconstructed = pybamm.Arcsinh2._from_json({"children": [a, b], "eps": eps})
        assert isinstance(reconstructed, pybamm.Arcsinh2)
        assert reconstructed.eps == eps


def _steps_equal(s1, s2):
    """Helper: check two pybamm steps are equivalent."""
    assert type(s1) is type(s2)
    assert s1.duration == s2.duration
    if hasattr(s1, "value") and not (
        isinstance(s1.value, pybamm.Symbol) or isinstance(s2.value, pybamm.Symbol)
    ):
        assert s1.value == s2.value
    assert len(s1.termination) == len(s2.termination)
    for t1, t2 in zip(s1.termination, s2.termination, strict=True):
        assert type(t1) is type(t2)
        assert t1.value == t2.value
        assert t1.operator == t2.operator


class TestExperimentSerialization:
    """Tests for pybamm.Experiment.to_config() / from_config() round-trips."""

    def test_current_step_round_trip(self):
        term = pybamm.step.VoltageTermination(2.5, operator="<")
        exp = pybamm.Experiment(
            [pybamm.step.current(1.0, duration=3600, termination=[term])]
        )
        config = exp.to_config()
        assert config["cycles"][0][0]["type"] == "current"
        assert config["cycles"][0][0]["value"] == 1.0
        exp2 = pybamm.Experiment.from_config(config)
        _steps_equal(exp.steps[0], exp2.steps[0])

    def test_voltage_step_round_trip(self):
        term = pybamm.step.CurrentTermination(0.1, operator="<")
        exp = pybamm.Experiment(
            [pybamm.step.voltage(4.2, duration=3600, termination=[term])]
        )
        config = exp.to_config()
        assert config["cycles"][0][0]["type"] == "voltage"
        exp2 = pybamm.Experiment.from_config(config)
        _steps_equal(exp.steps[0], exp2.steps[0])

    def test_power_step_round_trip(self):
        term = pybamm.step.VoltageTermination(3.0, operator="<")
        exp = pybamm.Experiment(
            [pybamm.step.power(5.0, duration=7200, termination=[term])]
        )
        config = exp.to_config()
        assert config["cycles"][0][0]["type"] == "power"
        exp2 = pybamm.Experiment.from_config(config)
        _steps_equal(exp.steps[0], exp2.steps[0])

    def test_crate_step_round_trip(self):
        term = pybamm.step.VoltageTermination(2.5, operator="<")
        exp = pybamm.Experiment(
            [pybamm.step.c_rate(1.0, duration=3600, termination=[term])]
        )
        config = exp.to_config()
        assert config["cycles"][0][0]["type"] == "c-rate"
        exp2 = pybamm.Experiment.from_config(config)
        _steps_equal(exp.steps[0], exp2.steps[0])

    def test_rest_step_round_trip(self):
        exp = pybamm.Experiment([pybamm.step.rest(1800)])
        config = exp.to_config()
        assert config["cycles"][0][0]["type"] == "rest"
        assert "value" not in config["cycles"][0][0]
        exp2 = pybamm.Experiment.from_config(config)
        assert isinstance(exp2.steps[0], pybamm.step.Rest)
        assert exp2.steps[0].duration == 1800

    def test_multi_cycle_round_trip(self):
        steps = [
            pybamm.step.current(
                1.0,
                duration=3600,
                termination=[pybamm.step.VoltageTermination(2.5, operator="<")],
            ),
            pybamm.step.rest(600),
        ]
        exp = pybamm.Experiment([(steps[0], steps[1]), (steps[0], steps[1])])
        config = exp.to_config()
        assert len(config["cycles"]) == 2
        assert len(config["cycles"][0]) == 2
        exp2 = pybamm.Experiment.from_config(config)
        assert exp2.cycle_lengths == exp.cycle_lengths
        assert len(exp2.steps) == len(exp.steps)

    def test_input_parameter_value_round_trip(self):
        exp = pybamm.Experiment(
            [pybamm.step.c_rate(pybamm.InputParameter("1C"), duration=3600)]
        )
        config = exp.to_config()
        assert config["cycles"][0][0]["value"] == "1C"
        exp2 = pybamm.Experiment.from_config(config)
        assert isinstance(exp2.steps[0].value, pybamm.InputParameter)

    def test_legacy_steps_format(self):
        """from_config also accepts flat {'steps': [...]} format."""
        config = {
            "steps": [
                {"type": "current", "value": 1.0, "duration": 3600},
                {"type": "rest", "duration": 600},
            ]
        }
        exp = pybamm.Experiment.from_config(config)
        assert len(exp.steps) == 2
        assert exp.steps[0].duration == 3600
        assert exp.steps[1].duration == 600

    def test_c_rate_termination_round_trip(self):
        term = pybamm.step.CRateTermination(0.05, operator="<")
        exp = pybamm.Experiment(
            [pybamm.step.current(1.0, duration=3600, termination=[term])]
        )
        config = exp.to_config()
        assert config["cycles"][0][0]["terminations"][0]["type"] == "c-rate"
        exp2 = pybamm.Experiment.from_config(config)
        loaded = exp2.steps[0].termination[0]
        assert type(loaded) is pybamm.step.CRateTermination
        assert loaded.value == pytest.approx(0.05)
        assert loaded.operator == "<"


class TestSolverSerialization:
    """Tests for pybamm.BaseSolver.to_config() / from_config() round-trips."""

    def test_scipy_solver_round_trip(self):
        solver = pybamm.ScipySolver(rtol=1e-5, atol=1e-7)
        config = solver.to_config()
        assert config["type"] == "ScipySolver"
        assert config["rtol"] == pytest.approx(1e-5)
        assert config["atol"] == pytest.approx(1e-7)
        solver2 = pybamm.BaseSolver.from_config(config)
        assert isinstance(solver2, pybamm.ScipySolver)
        assert solver2.rtol == pytest.approx(1e-5)
        assert solver2.atol == pytest.approx(1e-7)

    def test_casadi_solver_round_trip(self):
        solver = pybamm.CasadiSolver(rtol=1e-4, atol=1e-5, mode="fast")
        config = solver.to_config()
        assert config["type"] == "CasadiSolver"
        assert config["mode"] == "fast"
        assert config["rtol"] == pytest.approx(1e-4)
        solver2 = pybamm.BaseSolver.from_config(config)
        assert isinstance(solver2, pybamm.CasadiSolver)
        assert solver2.rtol == pytest.approx(1e-4)
        assert solver2.mode == "fast"

    def test_composite_solver_round_trip(self):
        sub1 = pybamm.ScipySolver(rtol=1e-5)
        sub2 = pybamm.CasadiSolver(rtol=1e-4, mode="fast")
        cs = pybamm.CompositeSolver([sub1, sub2])
        config = cs.to_config()
        assert config["type"] == "CompositeSolver"
        assert len(config["sub_solvers"]) == 2
        assert config["sub_solvers"][0]["type"] == "ScipySolver"
        assert config["sub_solvers"][1]["type"] == "CasadiSolver"
        cs2 = pybamm.BaseSolver.from_config(config)
        assert isinstance(cs2, pybamm.CompositeSolver)
        assert isinstance(cs2.sub_solvers[0], pybamm.ScipySolver)
        assert isinstance(cs2.sub_solvers[1], pybamm.CasadiSolver)
        assert cs2.sub_solvers[0].rtol == pytest.approx(1e-5)
        assert cs2.sub_solvers[1].mode == "fast"

    def test_unknown_solver_type_raises(self):
        with pytest.raises(ValueError, match="Unknown solver type"):
            pybamm.BaseSolver.from_config({"type": "NonExistentSolver"})

    @pytest.mark.parametrize(
        "root_method,expected_cls",
        [
            ("casadi", pybamm.CasadiAlgebraicSolver),
            ("nonlinear_solver", pybamm.NonlinearSolver),
            ("lm", pybamm.AlgebraicSolver),
            ("hybr", pybamm.AlgebraicSolver),
        ],
    )
    def test_idaklu_root_method_round_trip(self, root_method, expected_cls):
        """Nested ``root_method`` solver survives to_config/from_config."""
        solver = pybamm.IDAKLUSolver(root_method=root_method)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            config = solver.to_config()

        json_str = json.dumps(config)
        restored = pybamm.BaseSolver.from_config(json.loads(json_str))

        assert isinstance(restored, pybamm.IDAKLUSolver)
        assert isinstance(restored.root_method, expected_cls), (
            f"root_method={root_method!r} round-tripped as "
            f"{type(restored.root_method).__name__}, expected "
            f"{expected_cls.__name__}"
        )

    def test_idaklu_root_method_preserves_nested_tolerance(self):
        """Tolerances on the nested root-method solver round-trip too."""
        solver = pybamm.IDAKLUSolver(root_method="casadi", root_tol=1e-9)
        config = json.loads(json.dumps(solver.to_config()))
        restored = pybamm.BaseSolver.from_config(config)
        assert isinstance(restored.root_method, pybamm.CasadiAlgebraicSolver)
        assert restored.root_tol == pytest.approx(1e-9)

    def test_to_json_safe_preserves_bool(self):
        # bool is a subclass of int; the int branch must not match first.
        assert Serialise._to_json_safe(True) is True
        assert Serialise._to_json_safe(False) is False
        assert Serialise._to_json_safe(np.bool_(True)) is True
        assert Serialise._to_json_safe(np.bool_(False)) is False
        # Plain ints are still ints.
        assert Serialise._to_json_safe(1) == 1
        assert isinstance(Serialise._to_json_safe(1), int)
        assert not isinstance(Serialise._to_json_safe(1), bool)

    def test_idaklu_solver_bool_options_round_trip(self):
        solver = pybamm.IDAKLUSolver(
            options={
                "print_stats": True,
                "compile": False,
                "silence_sundials_errors": True,
            }
        )
        config = solver.to_config()
        opts = config["options"]
        for key in ("print_stats", "compile", "silence_sundials_errors"):
            assert isinstance(opts[key], bool), (
                f"option {key!r} serialised as {type(opts[key]).__name__}, "
                f"expected bool"
            )
        assert opts["print_stats"] is True
        assert opts["compile"] is False
        assert opts["silence_sundials_errors"] is True

        solver2 = pybamm.BaseSolver.from_config(config)
        assert isinstance(solver2, pybamm.IDAKLUSolver)
        assert solver2.options["print_stats"] is True
        assert solver2.options["compile"] is False
        assert solver2.options["silence_sundials_errors"] is True

    def test_idaklu_solver_config_json_emits_bool_tokens(self):
        solver = pybamm.IDAKLUSolver(options={"print_stats": True, "compile": False})
        config = solver.to_config()
        json_str = json.dumps(config)
        # Wire format must use JSON bool tokens, not 0/1.
        assert '"print_stats": true' in json_str
        assert '"compile": false' in json_str
        assert '"print_stats": 1' not in json_str
        assert '"compile": 0' not in json_str

    def test_serialise_scalar_inf_round_trip(self):
        """Scalar(inf) and Scalar(-inf) survive round-trip."""
        for val in [np.inf, -np.inf]:
            s = pybamm.Scalar(val)
            json_dict = convert_symbol_to_json(s)
            s2 = convert_symbol_from_json(json_dict)
            assert isinstance(s2, pybamm.Scalar)
            assert s2.value == val

    def test_serialise_scalar_inf_json_safe(self):
        """Scalar(inf)/Scalar(nan) produces strict-valid JSON (no bare tokens)."""
        for val in [np.inf, -np.inf, np.nan]:
            s = pybamm.Scalar(val)
            json_dict = convert_symbol_to_json(s)
            json_str = json.dumps(json_dict, default=Serialise._json_encoder)
            # Strict parse rejecting bare Infinity/-Infinity/NaN tokens must succeed.
            reloaded = json.loads(
                json_str,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
            )
            assert reloaded[sk.TAG].endswith("Scalar")

    def test_serialise_scalar_nan_round_trip(self):
        """Scalar(nan) survives round-trip."""
        s = pybamm.Scalar(np.nan)
        json_dict = convert_symbol_to_json(s)
        s2 = convert_symbol_from_json(json_dict)
        assert isinstance(s2, pybamm.Scalar)
        assert np.isnan(s2.value)

    def test_drive_cycle_step_roundtrip(self):
        """Drive cycle experiment steps survive serialise/deserialise."""
        drive_cycle = np.column_stack(
            [np.linspace(0, 100, 10), np.linspace(1, 0.5, 10)]
        )
        exp = pybamm.Experiment([pybamm.step.current(drive_cycle, duration=100)])
        data = Serialise.serialise_experiment(exp)
        # Verify it's valid JSON
        json_str = json.dumps(data)
        data2 = json.loads(json_str)
        exp2 = Serialise.deserialise_experiment(data2)
        assert len(exp2.steps) == len(exp.steps)
        # The deserialized step should be a drive cycle
        assert exp2.steps[0].is_drive_cycle

    def test_step_temperature_roundtrip(self):
        """Per-step temperature override survives serialise/deserialise."""
        exp = pybamm.Experiment(
            [
                pybamm.step.current(1.0, duration=100, temperature=298.15),
                pybamm.step.rest(duration=60, temperature=313.15),
                pybamm.step.voltage(4.2, duration=200),
            ]
        )
        data = Serialise.serialise_experiment(exp)
        json_str = json.dumps(data)
        exp2 = Serialise.deserialise_experiment(json.loads(json_str))

        assert exp2.steps[0].temperature == pytest.approx(298.15)
        assert exp2.steps[1].temperature == pytest.approx(313.15)
        assert exp2.steps[2].temperature is None

    def test_serialise_solver_raises_on_unserialisable_param(self):
        solver = pybamm.ScipySolver()
        # inject a non-serialisable value on a real guarded __init__ param
        object.__setattr__(
            solver, "method", object()
        )  # `method` is a ScipySolver param
        with pytest.raises(sk.SerialisationError, match="method"):
            Serialise.serialise_solver(solver)

    def test_serialise_solver_round_trips_all_shipped_solvers(self):
        for solver in (
            pybamm.IDAKLUSolver(),
            pybamm.CasadiSolver(),
            pybamm.ScipySolver(),
            pybamm.AlgebraicSolver(),
        ):
            config = Serialise.serialise_solver(solver)  # must NOT raise
            restored = Serialise.deserialise_solver(config)
            assert type(restored) is type(solver)
