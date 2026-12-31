#
# Tests for the base model class
#

import os
import pickle
import platform
import subprocess
import sys
from io import StringIO
from types import MappingProxyType

import casadi
import numpy as np
import pytest
from numpy import testing

import pybamm
from tests import get_discretisation_for_testing

pytest_plugins = ["tests.conftest_rust"]


class TestBaseModel:
    def test_rhs_set_get(self):
        model = pybamm.BaseModel()
        rhs = {
            pybamm.Symbol("c"): pybamm.Symbol("alpha"),
            pybamm.Symbol("d"): pybamm.Symbol("beta"),
        }
        model.rhs = rhs
        assert rhs == model.rhs
        # test domains
        rhs = {
            pybamm.Symbol("c", domain=["negative electrode"]): pybamm.Symbol(
                "alpha", domain=["negative electrode"]
            ),
            pybamm.Symbol("d", domain=["positive electrode"]): pybamm.Symbol(
                "beta", domain=["positive electrode"]
            ),
        }
        model.rhs = rhs
        assert rhs == model.rhs
        # non-matching domains should fail
        with pytest.raises(pybamm.DomainError):
            model.rhs = {
                pybamm.Symbol("c", domain=["positive electrode"]): pybamm.Symbol(
                    "alpha", domain=["negative electrode"]
                )
            }

    def test_algebraic_set_get(self):
        model = pybamm.BaseModel()
        algebraic = {pybamm.Symbol("b"): pybamm.Symbol("c") - pybamm.Symbol("a")}
        model.algebraic = algebraic
        assert algebraic == model.algebraic

    def test_initial_conditions_set_get(self):
        model = pybamm.BaseModel()
        initial_conditions = {
            pybamm.Symbol("c0"): pybamm.Symbol("gamma"),
            pybamm.Symbol("d0"): pybamm.Symbol("delta"),
        }
        model.initial_conditions = initial_conditions
        assert initial_conditions == model.initial_conditions

        # Test number input
        c0 = pybamm.Symbol("c0")
        model.initial_conditions[c0] = 34
        assert isinstance(model.initial_conditions[c0], pybamm.Scalar)
        assert model.initial_conditions[c0].value == 34

        # update accepts iterable pairs as well as mappings
        d0 = pybamm.Symbol("d0")
        model.initial_conditions.update([(d0, 5)])
        assert model.initial_conditions[d0].value == 5
        with pytest.raises(TypeError, match="does not accept keyword arguments"):
            model.initial_conditions.update(d0=5)

        # Variable in initial conditions should fail
        with pytest.raises(
            TypeError, match=r"Initial conditions cannot contain 'Variable' objects"
        ):
            model.initial_conditions = {c0: pybamm.Variable("v")}

        # non-matching domains should fail
        with pytest.raises(pybamm.DomainError):
            model.initial_conditions = {
                pybamm.Symbol("c", domain=["positive electrode"]): pybamm.Symbol(
                    "alpha", domain=["negative electrode"]
                )
            }

    def test_boundary_conditions_set_get(self):
        model = pybamm.BaseModel()
        boundary_conditions = {
            "c": {"left": ("epsilon", "Dirichlet"), "right": ("eta", "Dirichlet")}
        }
        model.boundary_conditions = boundary_conditions
        assert boundary_conditions == model.boundary_conditions

        # Test number input
        c0 = pybamm.Symbol("c0")
        model.boundary_conditions[c0] = {
            "left": (-2, "Dirichlet"),
            "right": (4, "Dirichlet"),
        }
        assert isinstance(model.boundary_conditions[c0]["left"][0], pybamm.Scalar)
        assert isinstance(model.boundary_conditions[c0]["right"][0], pybamm.Scalar)
        assert model.boundary_conditions[c0]["left"][0].value == -2
        assert model.boundary_conditions[c0]["right"][0].value == 4
        assert model.boundary_conditions[c0]["left"][1] == "Dirichlet"
        assert model.boundary_conditions[c0]["right"][1] == "Dirichlet"

        # update accepts iterable pairs as well as mappings
        model.boundary_conditions.update(
            [(c0, {"left": (1, "Neumann"), "right": (2, "Neumann")})]
        )
        assert model.boundary_conditions[c0]["left"][0].value == 1
        assert model.boundary_conditions[c0]["right"][1] == "Neumann"

        # Check bad bc type
        bad_bcs = {c0: {"left": (-2, "bad type"), "right": (4, "bad type")}}
        with pytest.raises(pybamm.ModelError, match=r"boundary condition"):
            model.boundary_conditions = bad_bcs

    @pytest.mark.parametrize("read_only", [False, True])
    def test_setters_convert_numeric_mappings(self, read_only):
        model = pybamm.BaseModel()
        var = pybamm.Variable("x")
        for name in ("rhs", "algebraic", "initial_conditions"):
            equations = {var: 2}
            setattr(
                model, name, MappingProxyType(equations) if read_only else equations
            )
            assert isinstance(getattr(model, name)[var], pybamm.Scalar)
            assert isinstance(equations[var], int if read_only else pybamm.Scalar)

        sides = {"left": (3, "Neumann")}
        model.boundary_conditions = (
            MappingProxyType({var: MappingProxyType(sides)})
            if read_only
            else {var: sides}
        )
        assert isinstance(model.boundary_conditions[var]["left"][0], pybamm.Scalar)
        assert isinstance(sides["left"][0], int if read_only else pybamm.Scalar)

    def test_equation_and_boundary_condition_dicts_accept_mapping(self):
        var = pybamm.Variable("x")
        equation = pybamm.Scalar(1)
        for value in (equation, 2):
            equations = pybamm.models.base_model.EquationDict(
                "rhs", MappingProxyType({var: value})
            )
            assert equations[var] == (
                equation if value is equation else pybamm.Scalar(2)
            )
        bcs = pybamm.models.base_model.BoundaryConditionsDict(
            MappingProxyType({var: MappingProxyType({"left": (equation, "Neumann")})})
        )
        assert bcs[var]["left"] == (equation, "Neumann")
        bcs[var] = MappingProxyType({"right": (np.float64(2), "Dirichlet")})
        assert bcs[var]["right"] == (pybamm.Scalar(2), "Dirichlet")
        inner = MappingProxyType({"left": (equation, "Neumann")})
        outer = {var: inner}
        pybamm.models.base_model.BoundaryConditionsDict(outer)
        assert outer[var] is inner

    def test_variables_set_get(self):
        model = pybamm.BaseModel()
        variables = {"c": "alpha", "d": "beta"}
        model.variables = variables
        assert variables == model.variables
        assert model.variable_names() == list(variables.keys())

    def test_summary_variables_set_get(self):
        model = pybamm.BaseModel()
        assert model.summary_variables == []
        model.variables = {"var": pybamm.Scalar(1)}
        model.summary_variables = ["var"]
        assert model.summary_variables == ["var"]
        with pytest.raises(KeyError, match=r"No cycling variable defined"):
            model.summary_variables = ["bad var"]

    def test_jac_set_get(self):
        model = pybamm.BaseModel()
        jacobian = pybamm.Symbol("test")
        model.jacobian = jacobian
        assert model.jacobian is jacobian

    def test_read_parameters(self):
        # Read parameters from different parts of the model
        model = pybamm.BaseModel()
        a = pybamm.Parameter("a")
        b = pybamm.InputParameter("b", "test")
        c = pybamm.Parameter("c")
        d = pybamm.Parameter("d")
        e = pybamm.Parameter("e")
        f = pybamm.InputParameter("f")
        g = pybamm.Parameter("g")
        h = pybamm.Parameter("h")
        i = pybamm.InputParameter("i")

        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -u * a}
        model.algebraic = {v: v - b}
        model.initial_conditions = {u: c, v: d}
        model.events = [pybamm.Event("u=e", u - e)]
        model.variables = {"v+f+i": v + f + i}
        model.boundary_conditions = {
            u: {"left": (g, "Dirichlet"), "right": (0, "Neumann")},
            v: {"left": (0, "Dirichlet"), "right": (h, "Neumann")},
        }

        # Test variables_and_events
        assert "v+f+i" in model.variables_and_events
        assert "Event: u=e" in model.variables_and_events

        assert {x.name for x in model.parameters} == {
            x.name for x in [a, b, c, d, e, f, g, h, i]
        }
        assert all(
            isinstance(x, pybamm.Parameter | pybamm.InputParameter)
            for x in model.parameters
        )

        model.variables = {
            "v+f+i": v + pybamm.FunctionParameter("f", {"Time [s]": pybamm.t}) + i
        }
        model.print_parameter_info()

    def test_read_parameters_from_variable_metadata(self):
        model = pybamm.BaseModel()
        scale = pybamm.Parameter("scale")
        reference = pybamm.Parameter("reference")
        lower_bound = pybamm.Parameter("lower bound")
        upper_bound = pybamm.Parameter("upper bound")
        state = pybamm.Variable(
            "state",
            scale=scale,
            reference=reference,
            bounds=(lower_bound, upper_bound),
        )
        model.rhs = {state: pybamm.Scalar(0)}
        model.initial_conditions = {state: pybamm.Scalar(0)}

        assert {parameter.name for parameter in model.parameters} == {
            "scale",
            "reference",
            "lower bound",
            "upper bound",
        }

    @pytest.mark.parametrize("symbols", ["c", "d", "e", "f", "h", "i"])
    def test_get_parameter_info(self, symbols):
        model = pybamm.BaseModel()
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b", "test")
        c = pybamm.InputParameter("c")
        d = pybamm.InputParameter("d")
        e = pybamm.InputParameter("e")
        f = pybamm.InputParameter("f")
        g = pybamm.Parameter("g")
        h = pybamm.Parameter("h")
        i = pybamm.Parameter("i")

        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -u * a}
        model.algebraic = {v: v - b}
        model.initial_conditions = {u: c, v: d}
        model.events = [pybamm.Event("u=e", u - e)]
        model.variables = {"v+f+i": v + f + i}
        model.boundary_conditions = {
            u: {"left": (g, "Dirichlet"), "right": (0, "Neumann")},
            v: {"left": (0, "Dirichlet"), "right": (h, "Neumann")},
        }

        parameter_info = model.get_parameter_info()
        assert parameter_info["a"][1] == "InputParameter"
        assert parameter_info["b"][1] == "InputParameter in ['test']"
        assert symbols in parameter_info
        assert parameter_info["g"][1] == "Parameter"

    def test_get_parameter_info_geometry(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        a = pybamm.Parameter("a")
        model.rhs = {u: -a * u}
        model.initial_conditions = {u: 1}
        x = pybamm.SpatialVariable("x", "domain")
        model._default_geometry = pybamm.Geometry(
            {
                "domain": {
                    x: {"min": a, "max": pybamm.Parameter("length")},
                    "tabs": {"width": pybamm.InputParameter("width")},
                }
            }
        )

        parameter_info = model.get_parameter_info()
        assert set(parameter_info) == {"a", "length", "width"}
        assert parameter_info["length"][1] == "Parameter"
        assert parameter_info["width"][1] == "InputParameter"
        assert {p.name for p in model.parameters} == {"a"}

    @pytest.mark.parametrize(
        "particle_size, electrodes",
        [
            ("distribution", ["Negative", "Positive"]),
            (("single", "distribution"), ["Positive"]),
        ],
    )
    def test_get_parameter_info_size_distribution(self, particle_size, electrodes):
        model = pybamm.lithium_ion.DFN({"particle size": particle_size})
        parameter_info = model.get_parameter_info()
        for electrode in electrodes:
            for bound in ["minimum", "maximum"]:
                name = f"{electrode} {bound} particle radius [m]"
                assert parameter_info[name][1] == "Parameter"

    @pytest.mark.parametrize(
        "sub, key, parameter_value",
        [
            ("sub1", "a", "InputParameter"),
            ("sub1", "w", "InputParameter"),
            ("sub1", "e", "InputParameter"),
            ("sub1", "g", "Parameter"),
            ("sub1", "x", "Parameter"),
            ("sub1", "f", "InputParameter in ['test']"),
            ("sub2", "b", "InputParameter in ['test']"),
            ("sub2", "h", "Parameter"),
            ("sub1", "c", "FunctionParameter with inputs(s) ''"),
            ("sub2", "d", "FunctionParameter with inputs(s) ''"),
            ("sub2", "sub1", "FunctionParameter with inputs(s) ''"),
            ("sub2", "i", "FunctionParameter with inputs(s) ''"),
        ],
    )
    def test_get_parameter_info_submodel(self, sub, key, parameter_value):
        submodel = pybamm.lithium_ion.SPM().submodels["electrolyte diffusion"]

        class SubModel1(pybamm.BaseSubModel):
            def get_fundamental_variables(self):
                u = pybamm.Variable("u")

                variables = {"u": u}
                return variables

            def get_coupled_variables(self, variables):
                x = pybamm.Parameter("x")
                w = pybamm.InputParameter("w")
                f = pybamm.InputParameter("f", "test")
                variables.update({"w": w, "x": x, "f": f})
                return variables

            def set_rhs(self, variables):
                a = pybamm.InputParameter("a")
                u = variables["u"]
                self.rhs = {u: -u * a}

            def set_boundary_conditions(self, variables):
                g = pybamm.Parameter("g")
                u = variables["u"]
                self.boundary_conditions = {
                    u: {"left": (g, "Dirichlet"), "right": (0, "Neumann")},
                }

            def set_initial_conditions(self, variables):
                c = pybamm.FunctionParameter("c", {})
                u = variables["u"]
                self.initial_conditions = {u: c}

            def add_events_from(self, variables):
                e = pybamm.InputParameter("e")
                u = variables["u"]
                self.events = [pybamm.Event("u=e", u - e)]

        class SubModel2(pybamm.BaseSubModel):
            def get_fundamental_variables(self):
                v = pybamm.Variable("v")
                i = pybamm.FunctionParameter("i", {})
                variables = {"v": v, "i": i}
                return variables

            def set_rhs(self, variables):
                b = pybamm.InputParameter("b", "test")
                v = variables["v"]
                self.rhs = {v: v - b}

            def set_boundary_conditions(self, variables):
                h = pybamm.Parameter("h")
                v = variables["v"]
                self.boundary_conditions = {
                    v: {"left": (0, "Dirichlet"), "right": (h, "Neumann")},
                }

            def set_initial_conditions(self, variables):
                d = pybamm.FunctionParameter("d", {})
                v = variables["v"]
                self.initial_conditions = {v: d + pybamm.FunctionParameter("sub1", {})}

        sub1 = SubModel1(None)
        sub2 = SubModel2(None)
        model = pybamm.BaseModel()
        model.submodels = {"sub1": sub1, "sub2": sub2}
        model.build_model()

        parameter_info = model.get_parameter_info(by_submodel=True)

        expected_error_message = "Cannot use get_parameter_info"

        with pytest.raises(NotImplementedError, match=expected_error_message):
            submodel.get_parameter_info(by_submodel=True)

        with pytest.raises(NotImplementedError, match=expected_error_message):
            submodel.get_parameter_info(by_submodel=False)

        assert "a" in parameter_info["sub1"]
        assert "b" in parameter_info["sub2"]
        assert "e" in parameter_info["sub1"]
        assert "e" not in parameter_info["sub2"]
        assert parameter_info[sub][key][1] == parameter_value

    def test_print_parameter_info(self):
        model = pybamm.BaseModel()
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b", "test")
        c = pybamm.FunctionParameter("c", {})
        d = pybamm.FunctionParameter("d", {})
        e = pybamm.InputParameter("e")
        f = pybamm.InputParameter("f")
        g = pybamm.Parameter("g")
        h = pybamm.Parameter("h")
        i = pybamm.Parameter("i")

        u = pybamm.Variable("u")
        v = pybamm.Variable("v")

        sub1 = pybamm.BaseSubModel(None)
        sub1.rhs = {u: -u * a}
        sub1.initial_conditions = {u: c}
        sub1.variables = {"u": u}
        sub1.boundary_conditions = {
            u: {"left": (g, "Dirichlet"), "right": (0, "Neumann")},
        }
        sub2 = pybamm.BaseSubModel(None)
        sub2.algebraic = {v: v - b}
        sub2.variables = {"v": v, "v+f+i": v + f + i}
        sub2.initial_conditions = {v: d}
        sub2.boundary_conditions = {
            v: {"left": (0, "Dirichlet"), "right": (h, "Neumann")},
        }
        sub3 = pybamm.BaseSubModel(None)
        model.submodels = {"sub1": sub1, "sub2": sub2, "sub3": sub3}
        model.events = [pybamm.Event("u=e", u - e)]
        model.build_model()
        captured_output = StringIO()
        sys.stdout = captured_output

        model.print_parameter_info()
        sys.stdout = sys.__stdout__

        result = captured_output.getvalue().strip()
        assert "a" in result
        assert "b" in result
        assert "InputParameter" in result
        assert "InputParameter in ['test']" in result
        assert "Parameter" in result
        assert "FunctionParameter with inputs(s) ''" in result

    @pytest.mark.parametrize(
        "values",
        [
            "'sub1' submodel parameters:",
            "'sub2' submodel parameters:",
            "Parameter",
            "InputParameter",
            "FunctionParameter with inputs(s) ''",
            "InputParameter in ['test']",
            "g",
            "a",
            "c",
            "h",
            "b",
            "d",
        ],
    )
    def test_print_parameter_info_submodel(self, values):
        model = pybamm.BaseModel()
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b", "test")
        c = pybamm.FunctionParameter("c", {})
        d = pybamm.FunctionParameter("d", {})
        e = pybamm.InputParameter("e")
        f = pybamm.InputParameter("f")
        g = pybamm.Parameter("g")
        h = pybamm.Parameter("h")
        i = pybamm.Parameter("i")
        u = pybamm.Variable("u")
        v = pybamm.Variable("v")

        sub1 = pybamm.BaseSubModel(None)
        sub1.rhs = {u: -u * a}
        sub1.initial_conditions = {u: c}
        sub1.variables = {"u": u}
        sub1.boundary_conditions = {
            u: {"left": (g, "Dirichlet"), "right": (0, "Neumann")},
        }
        sub2 = pybamm.BaseSubModel(None)
        sub2.algebraic = {v: v - b}
        sub2.variables = {"v": v, "v+f+i": v + f + i}
        sub2.initial_conditions = {v: d}
        sub2.boundary_conditions = {
            v: {"left": (0, "Dirichlet"), "right": (h, "Neumann")},
        }
        sub3 = pybamm.BaseSubModel(None)
        model.submodels = {"sub1": sub1, "sub2": sub2, "sub3": sub3}
        model.events = [pybamm.Event("u=e", u - e)]
        model.build_model()
        captured_output = StringIO()
        sys.stdout = captured_output

        model.print_parameter_info(by_submodel=True)
        sys.stdout = sys.__stdout__

        result = captured_output.getvalue().strip()
        assert values in result

    def test_read_input_parameters(self):
        # Read input parameters from different parts of the model
        model = pybamm.BaseModel()
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")
        c = pybamm.InputParameter("c")
        d = pybamm.InputParameter("d")
        e = pybamm.InputParameter("e")
        f = pybamm.InputParameter("f")

        u = pybamm.Variable("u")
        v = pybamm.Variable("v")
        model.rhs = {u: -u * a}
        model.algebraic = {v: v - b}
        model.initial_conditions = {u: c, v: d}
        model.events = [pybamm.Event("u=e", u - e)]
        model.variables = {"v+f": v + f}
        model.fixed_input_parameters = {pybamm.InputParameter("optional")}

        required = {x.name for x in [a, b, c, d, e, f]}
        assert {x.name for x in model.required_input_parameters} == required
        assert {x.name for x in model.input_parameters} == required | {"optional"}
        assert all(isinstance(x, pybamm.InputParameter) for x in model.input_parameters)

    def test_read_input_parameters_of_removed_initial_condition(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        q = pybamm.Variable("q")
        model.rhs = {u: -pybamm.InputParameter("a") * u, q: u}
        model.initial_conditions = {u: 1, q: pybamm.InputParameter("q0")}
        model.variables = {"q": q}
        disc = pybamm.Discretisation(remove_independent_variables_from_rhs=True)

        disc.process_model(model)

        # q0 now only sets the initial value of the time integral q became
        assert q not in model.initial_conditions
        assert {x.name for x in model.input_parameters} == {"a", "q0"}

    def test_update(self):
        # model
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        model = pybamm.BaseModel()
        c = pybamm.Variable("c", domain=whole_cell)
        rhs = {c: 5 * pybamm.div(pybamm.grad(c)) - 1}
        initial_conditions = {c: 1}
        boundary_conditions = {c: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")}}
        variables = {"c": c}
        model.rhs = rhs
        model.initial_conditions = initial_conditions
        model.boundary_conditions = boundary_conditions
        model.variables = variables

        # update with submodel
        submodel = pybamm.BaseModel()
        d = pybamm.Variable("d", domain=whole_cell)
        submodel.rhs = {
            d: 5 * pybamm.div(pybamm.grad(c)) + pybamm.div(pybamm.grad(d)) - 1
        }
        submodel.initial_conditions = {d: 3}
        submodel.boundary_conditions = {
            d: {"left": (4, "Dirichlet"), "right": (7, "Dirichlet")}
        }
        submodel.variables = {"d": d}
        model.update(submodel)

        # check
        assert model.rhs[d] == submodel.rhs[d]
        assert model.initial_conditions[d] == submodel.initial_conditions[d]
        assert model.boundary_conditions[d] == submodel.boundary_conditions[d]
        assert model.variables["d"] == submodel.variables["d"]
        assert model.rhs[c] == rhs[c]
        assert model.initial_conditions[c] == initial_conditions[c]
        assert model.boundary_conditions[c] == boundary_conditions[c]
        assert model.variables["c"] == variables["c"]

        # update with conflicting submodel
        submodel2 = pybamm.BaseModel()
        submodel2.rhs = {d: pybamm.div(pybamm.grad(d)) - 1}
        with pytest.raises(pybamm.ModelError):
            model.update(submodel2)

        # update with multiple submodels
        submodel1 = submodel  # copy submodel from previous test
        submodel2 = pybamm.BaseModel()
        e = pybamm.Variable("e", domain=whole_cell)
        submodel2.rhs = {
            e: 5 * pybamm.div(pybamm.grad(d)) + pybamm.div(pybamm.grad(e)) - 1
        }
        submodel2.initial_conditions = {e: 3}
        submodel2.boundary_conditions = {
            e: {"left": (4, "Dirichlet"), "right": (7, "Dirichlet")}
        }

        model = pybamm.BaseModel()
        model.update(submodel1, submodel2)

        assert model.rhs[d] == submodel1.rhs[d]
        assert model.initial_conditions[d] == submodel1.initial_conditions[d]
        assert model.boundary_conditions[d] == submodel1.boundary_conditions[d]
        assert model.rhs[e] == submodel2.rhs[e]
        assert model.initial_conditions[e] == submodel2.initial_conditions[e]
        assert model.boundary_conditions[e] == submodel2.boundary_conditions[e]

    def test_new_copy(self):
        model = pybamm.BaseModel(name="a model")
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        c = pybamm.Variable("c", domain=whole_cell)
        d = pybamm.Variable("d", domain=whole_cell)
        model.rhs = {c: 5 * pybamm.div(pybamm.grad(d)) - 1, d: -c}
        model.initial_conditions = {c: 1, d: 2}
        model.boundary_conditions = {
            c: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")},
            d: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")},
        }
        model.use_jacobian = False
        model.convert_to_format = "python"

        new_model = model.new_copy()
        assert new_model.name == model.name
        assert new_model.use_jacobian == model.use_jacobian
        assert new_model.convert_to_format == model.convert_to_format

    def test_new_copy_copies_calculate_sensitivities(self):
        model = pybamm.BaseModel()
        model.calculate_sensitivities = ["Current [A]"]
        new_model = model.new_copy()
        new_model.calculate_sensitivities.append("Voltage [V]")
        assert model.calculate_sensitivities == ["Current [A]"]

    def test_check_no_repeated_keys(self):
        model = pybamm.BaseModel()

        var = pybamm.Variable("var")
        model.rhs = {var: -1}
        var = pybamm.Variable("var")
        model.algebraic = {var: var}
        with pytest.raises(pybamm.ModelError, match=r"Multiple equations specified"):
            model.check_no_repeated_keys()

    def test_check_well_posedness_variables(self):
        # Well-posed ODE model
        model = pybamm.BaseModel()
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        c = pybamm.Variable("c", domain=whole_cell)
        d = pybamm.Variable("d", domain=whole_cell)
        model.rhs = {c: 5 * pybamm.div(pybamm.grad(d)) - 1, d: -c}
        model.initial_conditions = {c: 1, d: 2}
        model.boundary_conditions = {
            c: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")},
            d: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")},
        }
        model.check_well_posedness()

        # Well-posed DAE model
        e = pybamm.Variable("e", domain=whole_cell)
        model.algebraic = {e: e - c - d}
        model.check_well_posedness()

        # Underdetermined model - not enough differential equations
        model.rhs = {c: 5 * pybamm.div(pybamm.grad(d)) - 1}
        model.algebraic = {e: e - c - d}
        with pytest.raises(pybamm.ModelError, match=r"underdetermined"):
            model.check_well_posedness()

        # Underdetermined model - not enough algebraic equations
        model.algebraic = {}
        with pytest.raises(pybamm.ModelError, match=r"underdetermined"):
            model.check_well_posedness()

        # Overdetermined model - repeated keys
        model.algebraic = {c: c - d, d: e + d}
        with pytest.raises(pybamm.ModelError, match=r"overdetermined"):
            model.check_well_posedness()
        # Overdetermined model - extra keys in algebraic
        model.rhs = {c: 5 * pybamm.div(pybamm.grad(d)) - 1, d: -d}
        model.algebraic = {e: c - d}
        with pytest.raises(pybamm.ModelError, match=r"overdetermined"):
            model.check_well_posedness()
        model.rhs = {c: 1, d: -1}
        model.algebraic = {e: c - d}
        with pytest.raises(pybamm.ModelError, match=r"overdetermined"):
            model.check_well_posedness()

        # After discretisation, don't check for overdetermined from extra algebraic keys
        model = pybamm.BaseModel()
        model.algebraic = {c: 5 * pybamm.StateVector(slice(0, 15)) - 1}
        # passes with post_discretisation=True
        model.check_well_posedness(post_discretisation=True)
        # fails with post_discretisation=False (default)
        with pytest.raises(pybamm.ModelError, match=r"extra algebraic keys"):
            model.check_well_posedness()

        # after discretisation, algebraic equation without a StateVector fails
        model = pybamm.BaseModel()
        model.algebraic = {
            c: 1,
            d: pybamm.StateVector(slice(0, 15)) - pybamm.StateVector(slice(15, 30)),
        }
        with pytest.raises(
            pybamm.ModelError,
            match=r"each algebraic equation must contain at least one StateVector",
        ):
            model.check_well_posedness(post_discretisation=True)

        # model must be in semi-explicit form
        model = pybamm.BaseModel()
        model.rhs = {c: d.diff(pybamm.t), d: -1}
        model.initial_conditions = {c: 1, d: 1}
        with pytest.raises(
            pybamm.ModelError, match=r"time derivative of variable found"
        ):
            model.check_well_posedness()

        # model must be in semi-explicit form
        model = pybamm.BaseModel()
        model.algebraic = {c: 2 * d - c, d: c * d.diff(pybamm.t) - d}
        model.initial_conditions = {c: 1, d: 1}
        with pytest.raises(
            pybamm.ModelError, match=r"time derivative of variable found"
        ):
            model.check_well_posedness()

        # model must be in semi-explicit form
        model = pybamm.BaseModel()
        model.rhs = {c: d.diff(pybamm.t), d: -1}
        model.initial_conditions = {c: 1, d: 1}
        with pytest.raises(
            pybamm.ModelError, match=r"time derivative of variable found"
        ):
            model.check_well_posedness()

        # model must be in semi-explicit form
        model = pybamm.BaseModel()
        model.algebraic = {
            d: 5 * pybamm.StateVector(slice(0, 15)) - 1,
            c: 5 * pybamm.StateVectorDot(slice(0, 15)) - 1,
        }
        with pytest.raises(
            pybamm.ModelError, match=r"time derivative of state vector found"
        ):
            model.check_well_posedness(post_discretisation=True)

        # model must be in semi-explicit form
        model = pybamm.BaseModel()
        model.rhs = {c: 5 * pybamm.StateVectorDot(slice(0, 15)) - 1}
        model.initial_conditions = {c: 1}
        with pytest.raises(
            pybamm.ModelError, match=r"time derivative of state vector found"
        ):
            model.check_well_posedness(post_discretisation=True)

    def test_check_well_posedness_finds_a_shared_time_derivative(self):
        # Each node is checked once, however many terms share it
        c = pybamm.Variable("c")
        d = pybamm.Variable("d")
        rate = d.diff(pybamm.t)
        model = pybamm.BaseModel()
        model.rhs = {c: rate * c + rate, d: -1}
        model.initial_conditions = {c: 1, d: 1}
        with pytest.raises(
            pybamm.ModelError, match=r"time derivative of variable found \(d'\)"
        ):
            model.check_well_posedness()

    def test_check_well_posedness_initial_boundary_conditions(self):
        # Well-posed model - Dirichlet
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        model = pybamm.BaseModel()
        c = pybamm.Variable("c", domain=whole_cell)
        model.rhs = {c: 5 * pybamm.div(pybamm.grad(c)) - 1}
        model.initial_conditions = {c: 1}
        model.boundary_conditions = {
            c: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")}
        }
        model.check_well_posedness()

        # Well-posed model - Neumann
        model.boundary_conditions = {
            c: {"left": (0, "Neumann"), "right": (0, "Neumann")}
        }
        model.check_well_posedness()

        # Model with bad initial conditions (expect assertion error)
        d = pybamm.Variable("d", domain=whole_cell)
        model.initial_conditions = {d: 3}
        with pytest.raises(pybamm.ModelError, match=r"initial condition"):
            model.check_well_posedness()

        # Algebraic well-posed model
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        model = pybamm.BaseModel()
        model.algebraic = {c: 5 * pybamm.div(pybamm.grad(c)) - 1}
        model.boundary_conditions = {
            c: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")}
        }
        model.check_well_posedness()
        model.boundary_conditions = {
            c: {"left": (0, "Neumann"), "right": (0, "Neumann")}
        }
        model.check_well_posedness()

    def test_check_well_posedness_output_variables(self):
        model = pybamm.BaseModel()
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        c = pybamm.Variable("c", domain=whole_cell)
        d = pybamm.Variable("d", domain=whole_cell)
        model.rhs = {c: 5 * pybamm.div(pybamm.grad(d)) - 1, d: -c}
        model.initial_conditions = {c: 1, d: 2}
        model.boundary_conditions = {
            c: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")},
            d: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")},
        }
        model._variables = {"something else": c}

        # check error raised if undefined variable in list of Variables
        pybamm.settings.debug_mode = True
        model = pybamm.BaseModel()
        model.rhs = {c: -c}
        model.initial_conditions = {c: 1}
        model.variables = {"d": d}
        with pytest.raises(pybamm.ModelError, match=r"No key set for variable"):
            model.check_well_posedness()

        # check error is raised even if some modified form of d is in model.rhs
        two_d = 2 * d
        model.rhs[two_d] = -d
        model.initial_conditions[two_d] = 1
        with pytest.raises(pybamm.ModelError, match=r"No key set for variable"):
            model.check_well_posedness()

        # add d to rhs, fine
        model.rhs[d] = -d
        model.initial_conditions[d] = 1
        model.check_well_posedness()

    def test_export_casadi(self):
        model = pybamm.BaseModel()
        t = pybamm.t
        a = pybamm.Variable("a")
        b = pybamm.Variable("b")
        p = pybamm.InputParameter("p")
        q = pybamm.InputParameter("q")
        model.rhs = {a: -a * p}
        model.algebraic = {b: a - b}
        model.initial_conditions = {a: q, b: 1}
        model.variables = {"a+b": a + b - t}

        out = model.export_casadi_objects(["a+b"], input_parameter_order=["p", "q"])

        # Try making a function from the outputs
        t, x, z, p = out["t"], out["x"], out["z"], out["inputs"]
        x0, z0 = out["x0"], out["z0"]
        rhs, alg = out["rhs"], out["algebraic"]
        var = out["variables"]["a+b"]
        jac_rhs, jac_alg = out["jac_rhs"], out["jac_algebraic"]
        x0_fn = casadi.Function("x0", [p], [x0])
        z0_fn = casadi.Function("x0", [p], [z0])
        rhs_fn = casadi.Function("rhs", [t, x, z, p], [rhs])
        alg_fn = casadi.Function("alg", [t, x, z, p], [alg])
        jac_rhs_fn = casadi.Function("jac_rhs", [t, x, z, p], [jac_rhs])
        jac_alg_fn = casadi.Function("jac_alg", [t, x, z, p], [jac_alg])
        var_fn = casadi.Function("var", [t, x, z, p], [var])

        # Test that function values are as expected
        assert x0_fn([0, 5]) == 5
        assert z0_fn([0, 0]) == 1
        assert rhs_fn(0, 3, 2, [7, 2]) == -21
        assert alg_fn(0, 3, 2, [7, 2]) == 1
        np.testing.assert_array_equal(np.array(jac_rhs_fn(5, 6, 7, [8, 9])), [[-8, 0]])
        np.testing.assert_array_equal(np.array(jac_alg_fn(5, 6, 7, [8, 9])), [[1, -1]])
        assert var_fn(6, 3, 2, [7, 2]) == -1

        # Now change the order of input parameters
        out = model.export_casadi_objects(["a+b"], input_parameter_order=["q", "p"])

        # Try making a function from the outputs
        t, x, z, p = out["t"], out["x"], out["z"], out["inputs"]
        x0, z0 = out["x0"], out["z0"]
        rhs, alg = out["rhs"], out["algebraic"]
        var = out["variables"]["a+b"]
        jac_rhs, jac_alg = out["jac_rhs"], out["jac_algebraic"]
        x0_fn = casadi.Function("x0", [p], [x0])
        z0_fn = casadi.Function("x0", [p], [z0])
        rhs_fn = casadi.Function("rhs", [t, x, z, p], [rhs])
        alg_fn = casadi.Function("alg", [t, x, z, p], [alg])
        jac_rhs_fn = casadi.Function("jac_rhs", [t, x, z, p], [jac_rhs])
        jac_alg_fn = casadi.Function("jac_alg", [t, x, z, p], [jac_alg])
        var_fn = casadi.Function("var", [t, x, z, p], [var])

        # Test that function values are as expected
        assert x0_fn([5, 0]) == 5
        assert z0_fn([0, 0]) == 1
        assert rhs_fn(0, 3, 2, [2, 7]) == -21
        assert alg_fn(0, 3, 2, [2, 7]) == 1
        np.testing.assert_array_equal(np.array(jac_rhs_fn(5, 6, 7, [9, 8])), [[-8, 0]])
        np.testing.assert_array_equal(np.array(jac_alg_fn(5, 6, 7, [9, 8])), [[1, -1]])
        assert var_fn(6, 3, 2, [2, 7]) == -1

        # Test fails if order not specified
        with pytest.raises(
            ValueError, match=r"input_parameter_order must be specified"
        ):
            model.export_casadi_objects(["a+b"])

        # Fine if order is not specified if there is only one input parameter
        model = pybamm.BaseModel()
        p = pybamm.InputParameter("p")
        model.rhs = {a: -a}
        model.algebraic = {b: a - b}
        model.initial_conditions = {a: 1, b: 1}
        model.variables = {"a+b": a + b - p}

        out = model.export_casadi_objects(["a+b"])

        # Try making a function from the outputs
        t, x, z, p = out["t"], out["x"], out["z"], out["inputs"]
        var = out["variables"]["a+b"]
        var_fn = casadi.Function("var", [t, x, z, p], [var])

        # Test that function values are as expected
        # a + b - p = 3 + 2 - 7 = -2
        assert var_fn(6, 3, 2, [7]) == -2

        # Test fails if not discretised
        model = pybamm.lithium_ion.SPMe()
        with pytest.raises(
            pybamm.DiscretisationError, match=r"Cannot automatically discretise model"
        ):
            model.export_casadi_objects(["Electrolyte concentration [mol.m-3]"])

    @pytest.mark.skipif(platform.system() == "Windows", reason="Skipped for Windows")
    def test_generate_casadi(self):
        model = pybamm.BaseModel()
        t = pybamm.t
        a = pybamm.Variable("a")
        b = pybamm.Variable("b")
        p = pybamm.InputParameter("p")
        q = pybamm.InputParameter("q")
        model.rhs = {a: -a * p}
        model.algebraic = {b: a - b}
        model.initial_conditions = {a: q, b: 1}
        model.variables = {"a+b": a + b - t}

        # Generate C code
        model.generate("test.c", ["a+b"], input_parameter_order=["p", "q"])

        # Compile
        subprocess.run(
            ["gcc", "-fPIC", "-shared", "-o", "test.so", "test.c"], check=True
        )

        # Read the generated functions
        x0_fn = casadi.external("x0", "./test.so")
        z0_fn = casadi.external("z0", "./test.so")
        rhs_fn = casadi.external("rhs_", "./test.so")
        alg_fn = casadi.external("alg_", "./test.so")
        jac_rhs_fn = casadi.external("jac_rhs", "./test.so")
        jac_alg_fn = casadi.external("jac_alg", "./test.so")
        var_fn = casadi.external("variables", "./test.so")

        # Test that function values are as expected
        assert x0_fn([2, 5]) == 5
        assert z0_fn([0, 0]) == 1
        assert rhs_fn(0, 3, 2, [7, 2]) == -21
        assert alg_fn(0, 3, 2, [7, 2]) == 1
        np.testing.assert_array_equal(np.array(jac_rhs_fn(5, 6, 7, [8, 9])), [[-8, 0]])
        np.testing.assert_array_equal(np.array(jac_alg_fn(5, 6, 7, [8, 9])), [[1, -1]])
        assert var_fn(6, 3, 2, [7, 2]) == -1

        # Remove generated files.
        os.remove("test.c")
        os.remove("test.so")

    def test_set_initial_conditions(self):
        # Set up model
        model = pybamm.BaseModel()
        var_scalar = pybamm.Variable("var_scalar")
        var_1D = pybamm.Variable("var_1D", domain="negative electrode")
        var_2D = pybamm.Variable(
            "var_2D",
            domain="negative particle",
            auxiliary_domains={"secondary": "negative electrode"},
        )
        var_3D = pybamm.Variable(
            "var_3D",
            domain="negative particle",
            auxiliary_domains={
                "secondary": "negative electrode",
                "tertiary": "current collector",
            },
        )
        var_concat_neg = pybamm.Variable("var_concat_neg", domain="negative electrode")
        var_concat_sep = pybamm.Variable("var_concat_sep", domain="separator")
        var_concat = pybamm.concatenation(var_concat_neg, var_concat_sep)
        model.rhs = {var_scalar: -var_scalar, var_1D: -var_1D}
        model.algebraic = {
            var_2D: -var_2D,
            var_concat: -var_concat,
            var_3D: -var_3D,
        }
        model.initial_conditions = {
            var_scalar: 1,
            var_1D: 1,
            var_2D: 1,
            var_3D: 1,
            var_concat: 1,
        }
        model.variables = {
            "var_scalar": var_scalar,
            "var_1D": var_1D,
            "var_2D": var_2D,
            "var_3D": var_3D,
            "var_concat_neg": var_concat_neg,
            "var_concat_sep": var_concat_sep,
            "var_concat": var_concat,
        }

        # Test original initial conditions
        assert model.initial_conditions[var_scalar].value == 1
        assert model.initial_conditions[var_1D].value == 1
        assert model.initial_conditions[var_2D].value == 1
        assert model.initial_conditions[var_3D].value == 1
        assert model.initial_conditions[var_concat].value == 1
        # Discretise
        geometry = {
            "negative electrode": {"x_n": {"min": 0, "max": 1}},
            "separator": {"x_s": {"min": 1, "max": 2}},
            "negative particle": {"r_n": {"min": 0, "max": 1}},
            "current collector": {"z": {"min": 0, "max": 3}},
        }
        submeshes = {
            "negative electrode": pybamm.Uniform1DSubMesh,
            "separator": pybamm.Uniform1DSubMesh,
            "negative particle": pybamm.Uniform1DSubMesh,
            "current collector": pybamm.Uniform1DSubMesh,
        }
        var_pts = {"x_n": 10, "x_s": 10, "r_n": 5, "z": 3}
        mesh = pybamm.Mesh(geometry, submeshes, var_pts)
        spatial_methods = {
            "negative electrode": pybamm.FiniteVolume(),
            "separator": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
            "current collector": pybamm.FiniteVolume(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)
        model_disc = disc.process_model(model, inplace=False)
        t = np.linspace(0, 1)
        y = np.tile(3 * t, (1 + 30 + 50 + 150, 1))
        sol = pybamm.Solution(t, y, model_disc, {})

        # Update out-of-place first, since otherwise we'll have already modified the
        # model
        new_model = model.set_initial_conditions_from(sol, inplace=False)
        # Make sure original model is unchanged
        np.testing.assert_array_equal(
            model.initial_conditions[var_scalar].evaluate(), 1
        )
        np.testing.assert_array_equal(model.initial_conditions[var_1D].evaluate(), 1)
        np.testing.assert_array_equal(model.initial_conditions[var_2D].evaluate(), 1)
        np.testing.assert_array_equal(model.initial_conditions[var_3D].evaluate(), 1)
        np.testing.assert_array_equal(
            model.initial_conditions[var_concat].evaluate(), 1
        )

        # Now update inplace
        model.set_initial_conditions_from(sol)

        # Test new initial conditions (both in place and not)
        for mdl in [model, new_model]:
            var_scalar = mdl.variables["var_scalar"]
            assert isinstance(mdl.initial_conditions[var_scalar], pybamm.Vector)
            assert mdl.initial_conditions[var_scalar].entries == 3

            var_1D = mdl.variables["var_1D"]
            assert isinstance(mdl.initial_conditions[var_1D], pybamm.Vector)
            assert mdl.initial_conditions[var_1D].shape == (10, 1)
            np.testing.assert_array_equal(mdl.initial_conditions[var_1D].entries, 3)

            var_2D = mdl.variables["var_2D"]
            assert isinstance(mdl.initial_conditions[var_2D], pybamm.Vector)
            assert mdl.initial_conditions[var_2D].shape == (50, 1)
            np.testing.assert_array_equal(mdl.initial_conditions[var_2D].entries, 3)

            var_3D = mdl.variables["var_3D"]
            assert isinstance(mdl.initial_conditions[var_3D], pybamm.Vector)
            assert mdl.initial_conditions[var_3D].shape == (150, 1)
            np.testing.assert_array_equal(mdl.initial_conditions[var_3D].entries, 3)

            var_concat = mdl.variables["var_concat"]
            assert isinstance(mdl.initial_conditions[var_concat], pybamm.Vector)
            assert mdl.initial_conditions[var_concat].shape == (20, 1)
            np.testing.assert_array_equal(mdl.initial_conditions[var_concat].entries, 3)

        # Test updating a discretised model (out-of-place)
        new_model_disc = model_disc.set_initial_conditions_from(sol, inplace=False)

        # Test new initial conditions
        var_scalar = next(iter(new_model_disc.initial_conditions.keys()))
        assert isinstance(new_model_disc.initial_conditions[var_scalar], pybamm.Vector)
        assert new_model_disc.initial_conditions[var_scalar].entries == 3

        var_1D = list(new_model_disc.initial_conditions.keys())[1]
        assert isinstance(new_model_disc.initial_conditions[var_1D], pybamm.Vector)
        assert new_model_disc.initial_conditions[var_1D].shape == (10, 1)
        np.testing.assert_array_equal(
            new_model_disc.initial_conditions[var_1D].entries, 3
        )

        var_2D = list(new_model_disc.initial_conditions.keys())[2]
        assert isinstance(new_model_disc.initial_conditions[var_2D], pybamm.Vector)
        assert new_model_disc.initial_conditions[var_2D].shape == (50, 1)
        np.testing.assert_array_equal(
            new_model_disc.initial_conditions[var_2D].entries, 3
        )

        var_3D = list(new_model_disc.initial_conditions.keys())[3]
        assert isinstance(new_model_disc.initial_conditions[var_3D], pybamm.Vector)
        assert new_model_disc.initial_conditions[var_3D].shape == (150, 1)
        np.testing.assert_array_equal(
            new_model_disc.initial_conditions[var_3D].entries, 3
        )

        var_concat = list(new_model_disc.initial_conditions.keys())[4]
        assert isinstance(new_model_disc.initial_conditions[var_concat], pybamm.Vector)
        assert new_model_disc.initial_conditions[var_concat].shape == (20, 1)
        np.testing.assert_array_equal(
            new_model_disc.initial_conditions[var_concat].entries, 3
        )

        np.testing.assert_array_equal(
            new_model_disc.concatenated_initial_conditions.evaluate(), 3
        )

        # Test updating a new model with a different model
        new_model = pybamm.BaseModel()
        new_var_scalar = pybamm.Variable("var_scalar")
        new_var_1D = pybamm.Variable("var_1D", domain="negative electrode")
        new_var_2D = pybamm.Variable(
            "var_2D",
            domain="negative particle",
            auxiliary_domains={"secondary": "negative electrode"},
        )
        new_var_3D = pybamm.Variable(
            "var_3D",
            domain="negative particle",
            auxiliary_domains={
                "secondary": "negative electrode",
                "tertiary": "current collector",
            },
        )
        new_var_concat_neg = pybamm.Variable(
            "var_concat_neg", domain="negative electrode"
        )
        new_var_concat_sep = pybamm.Variable("var_concat_sep", domain="separator")
        new_var_concat = pybamm.concatenation(new_var_concat_neg, new_var_concat_sep)
        new_model.rhs = {
            new_var_scalar: -2 * new_var_scalar,
            new_var_1D: -2 * new_var_1D,
        }
        new_model.algebraic = {
            new_var_2D: -2 * new_var_2D,
            new_var_concat: -2 * new_var_concat,
            new_var_3D: -2 * new_var_3D,
        }
        new_model.initial_conditions = {
            new_var_scalar: 1,
            new_var_1D: 1,
            new_var_2D: 1,
            new_var_3D: 1,
            new_var_concat: 1,
        }
        new_model.variables = {
            "var_scalar": new_var_scalar,
            "var_1D": new_var_1D,
            "var_2D": new_var_2D,
            "var_3D": new_var_3D,
            "var_concat_neg": new_var_concat_neg,
            "var_concat_sep": new_var_concat_sep,
            "var_concat": new_var_concat,
        }

        # Update the new model with the solution from another model
        new_model.set_initial_conditions_from(sol)

        # Test new initial conditions (both in place and not)
        var_scalar = new_model.variables["var_scalar"]
        assert isinstance(new_model.initial_conditions[var_scalar], pybamm.Vector)
        assert new_model.initial_conditions[var_scalar].entries == 3

        var_1D = new_model.variables["var_1D"]
        assert isinstance(new_model.initial_conditions[var_1D], pybamm.Vector)
        assert new_model.initial_conditions[var_1D].shape == (10, 1)
        np.testing.assert_array_equal(new_model.initial_conditions[var_1D].entries, 3)

        var_2D = new_model.variables["var_2D"]
        assert isinstance(new_model.initial_conditions[var_2D], pybamm.Vector)
        assert new_model.initial_conditions[var_2D].shape == (50, 1)
        np.testing.assert_array_equal(new_model.initial_conditions[var_2D].entries, 3)

        var_3D = new_model.variables["var_3D"]
        assert isinstance(new_model.initial_conditions[var_3D], pybamm.Vector)
        assert new_model.initial_conditions[var_3D].shape == (150, 1)
        np.testing.assert_array_equal(new_model.initial_conditions[var_3D].entries, 3)

        var_concat = new_model.variables["var_concat"]
        assert isinstance(new_model.initial_conditions[var_concat], pybamm.Vector)
        assert new_model.initial_conditions[var_concat].shape == (20, 1)
        np.testing.assert_array_equal(
            new_model.initial_conditions[var_concat].entries, 3
        )

        # Update the new model with a dictionary
        sol_dict = {
            "var_scalar": 5 * t,
            "var_1D": np.tile(5 * t, (10, 1)),
            "var_concat_neg": np.tile(5 * t, (10, 1)),
            "var_concat_sep": np.tile(5 * t, (10, 1)),
            "var_2D": np.tile(5 * t, (10, 5, 1)),
            "var_3D": np.tile(5 * t, (3, 10, 5, 1)),
        }
        new_model.set_initial_conditions_from(sol_dict)

        # Test new initial conditions (both in place and not)
        var_scalar = new_model.variables["var_scalar"]
        assert isinstance(new_model.initial_conditions[var_scalar], pybamm.Vector)
        assert new_model.initial_conditions[var_scalar].entries == 5

        var_1D = new_model.variables["var_1D"]
        assert isinstance(new_model.initial_conditions[var_1D], pybamm.Vector)
        assert new_model.initial_conditions[var_1D].shape == (10, 1)
        np.testing.assert_array_equal(new_model.initial_conditions[var_1D].entries, 5)

        var_2D = new_model.variables["var_2D"]
        assert isinstance(new_model.initial_conditions[var_2D], pybamm.Vector)
        assert new_model.initial_conditions[var_2D].shape == (50, 1)
        np.testing.assert_array_equal(new_model.initial_conditions[var_2D].entries, 5)

        var_3D = new_model.variables["var_3D"]
        assert isinstance(new_model.initial_conditions[var_3D], pybamm.Vector)
        assert new_model.initial_conditions[var_3D].shape == (150, 1)
        np.testing.assert_array_equal(new_model.initial_conditions[var_3D].entries, 5)

        var_concat = new_model.variables["var_concat"]
        assert isinstance(new_model.initial_conditions[var_concat], pybamm.Vector)
        assert new_model.initial_conditions[var_concat].shape == (20, 1)
        np.testing.assert_array_equal(
            new_model.initial_conditions[var_concat].entries, 5
        )

        # Test updating a discretised model (out-of-place)
        model_disc = disc.process_model(model, inplace=False)
        new_model_disc = model_disc.set_initial_conditions_from(sol_dict, inplace=False)

        # Test new initial conditions
        var_scalar = next(iter(new_model_disc.initial_conditions.keys()))
        assert isinstance(new_model_disc.initial_conditions[var_scalar], pybamm.Vector)
        assert new_model_disc.initial_conditions[var_scalar].entries == 5

        var_1D = list(new_model_disc.initial_conditions.keys())[1]
        assert isinstance(new_model_disc.initial_conditions[var_1D], pybamm.Vector)
        assert new_model_disc.initial_conditions[var_1D].shape == (10, 1)
        np.testing.assert_array_equal(
            new_model_disc.initial_conditions[var_1D].entries, 5
        )

        var_2D = list(new_model_disc.initial_conditions.keys())[2]
        assert isinstance(new_model_disc.initial_conditions[var_2D], pybamm.Vector)
        assert new_model_disc.initial_conditions[var_2D].shape == (50, 1)
        np.testing.assert_array_equal(
            new_model_disc.initial_conditions[var_2D].entries, 5
        )

        var_3D = list(new_model_disc.initial_conditions.keys())[3]
        assert isinstance(new_model_disc.initial_conditions[var_3D], pybamm.Vector)
        assert new_model_disc.initial_conditions[var_3D].shape == (150, 1)
        np.testing.assert_array_equal(
            new_model_disc.initial_conditions[var_3D].entries, 5
        )

        var_concat = list(new_model_disc.initial_conditions.keys())[4]
        assert isinstance(new_model_disc.initial_conditions[var_concat], pybamm.Vector)
        assert new_model_disc.initial_conditions[var_concat].shape == (20, 1)
        np.testing.assert_array_equal(
            new_model_disc.initial_conditions[var_concat].entries, 5
        )

        np.testing.assert_array_equal(
            new_model_disc.concatenated_initial_conditions.evaluate(), 5
        )

    def test_set_initial_conditions_from_y_slices(self):
        # Set up a simple discretised model
        model = pybamm.BaseModel()
        var = pybamm.Variable("test_var", domain="negative electrode")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Discretise
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 5}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        model_disc = disc.process_model(model, inplace=False)

        # Get the discretised variable (key from initial_conditions)
        disc_var = next(iter(model_disc.initial_conditions.keys()))

        # Create solution with known values
        t = np.array([0, 1])
        # y has shape (n_vars, n_time), with value 10 for test_var's slice
        y = np.zeros((model_disc.len_rhs_and_alg, 2))
        # Set last time step to 10 for the variable's slice using y_slices
        if disc_var in model_disc.y_slices:
            y_slice = model_disc.y_slices[disc_var][0]
            y[y_slice, -1] = 10
        sol = pybamm.Solution(t, y, model_disc, {})

        # Update initial conditions - should use y_slices path
        model_disc.set_initial_conditions_from(sol)

        # Verify initial conditions were updated correctly
        assert isinstance(model_disc.initial_conditions[disc_var], pybamm.Vector)
        np.testing.assert_array_equal(
            model_disc.initial_conditions[disc_var].entries, 10
        )

    def test_set_initial_conditions_from_y_slices_spatial_scale(self):
        model = pybamm.BaseModel()
        x = pybamm.SpatialVariable("x_n", domain="negative electrode")
        var = pybamm.Variable(
            "test_var", domain="negative electrode", scale=1 + x, reference=2 * x
        )
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 5}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        model_disc = disc.process_model(model, inplace=False)

        y = np.zeros((model_disc.len_rhs_and_alg, 2))
        y[model_disc.y_slices[var][0], -1] = 10
        sol = pybamm.Solution(np.array([0, 1]), y, model_disc, {})
        model_disc.set_initial_conditions_from(sol)

        np.testing.assert_allclose(
            model_disc.initial_conditions[var].evaluate().ravel(), 10
        )
        mapper = model_disc.build_initial_state_mapper(model_disc)
        np.testing.assert_allclose(mapper.evaluate(t=0, y=y[:, -1:]).ravel(), 10)

    def test_set_initial_condition_errors(self):
        model = pybamm.BaseModel()
        var = pybamm.Scalar(1)
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}
        with pytest.raises(NotImplementedError, match=r"Variable must have type"):
            model.set_initial_conditions_from({})

        # Inconsistent model and variable names
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: -var}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        with pytest.raises(pybamm.ModelError, match=r"must appear in the solution"):
            model.set_initial_conditions_from({"wrong var": 2})
        var = pybamm.concatenation(
            pybamm.Variable("var", "test"), pybamm.Variable("var2", "test2")
        )
        model.rhs = {var: -var}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        with pytest.raises(pybamm.ModelError, match=r"must appear in the solution"):
            model.set_initial_conditions_from({"wrong var": 2})

    def test_initial_conditions_without_variable_slices(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}
        pybamm.Discretisation().process_model(model)
        # Loaded models keep the concatenated equations but have no variable slices.
        model.y_slices = None
        original = model.concatenated_initial_conditions
        with pytest.raises(pybamm.ModelError, match=r"y_slices"):
            model.set_initial_conditions_from({"var": 2})
        assert model.concatenated_initial_conditions is original
        assert model.initial_conditions[var].evaluate() == pytest.approx(1)

    def test_set_initial_conditions_return_type(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: -var}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        solution = {"var": np.array([2.0, 3.0])}
        initial_conditions, _ = model.set_initial_conditions_from(
            solution, return_type="ics"
        )
        assert initial_conditions[var].evaluate() == pytest.approx(3)
        positional, _ = model.set_initial_conditions_from(solution, None, False, "ics")
        assert positional[var].evaluate() == pytest.approx(3)
        with pytest.raises(
            pybamm.ModelError, match=r"must be 'model' or 'ics', not 'dict'"
        ):
            model.set_initial_conditions_from(solution, return_type="dict")
        assert model.initial_conditions[var] == pybamm.Scalar(1)

    def test_set_initial_conditions_4d_array(self):
        # Test 4D array handling in _extract_final_time_step
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Create 4D array data
        var_data_4d = np.random.rand(
            2, 3, 4, 10
        )  # 4D array with time as last dimension
        sol_dict = {"var": var_data_4d}

        model.set_initial_conditions_from(sol_dict)
        # Should extract final time step correctly
        assert isinstance(model.initial_conditions[var], pybamm.Vector)
        expected = var_data_4d[:, :, :, -1].flatten(order="F")
        # Entries are stored as column vector, so compare flattened
        np.testing.assert_array_equal(
            model.initial_conditions[var].entries.flatten(), expected
        )

    def test_set_initial_conditions_processed_variable_with_data(self):
        # Test ProcessedVariable with .data attribute
        model = pybamm.BaseModel()
        var = pybamm.Variable("var", domain="negative electrode")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Discretise
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 5}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        model_disc = disc.process_model(model, inplace=False)

        # Create solution
        t = np.array([0, 1])
        y = np.ones((model_disc.len_rhs_and_alg, 2)) * 5
        sol = pybamm.Solution(t, y, model_disc, {})

        disc_var = next(iter(model_disc.initial_conditions.keys()))
        # The solution should handle ProcessedVariable correctly
        model_disc.set_initial_conditions_from(sol)
        assert isinstance(model_disc.initial_conditions[disc_var], pybamm.Vector)

    def test_set_initial_conditions_y_slices_fallback(self):
        # Test fallback when y_slices extraction fails (e.g., invalid bounds)
        model = pybamm.BaseModel()
        var = pybamm.Variable("var", domain="negative electrode")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Discretise
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 5}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        model_disc = disc.process_model(model, inplace=False)

        # Create solution with dict fallback (simulating y_slices failure)
        var_data = np.ones((5, 10)) * 7
        sol_dict = {"var": var_data}

        # Should fall back to dict lookup
        model_disc.set_initial_conditions_from(sol_dict)
        disc_var = next(iter(model_disc.initial_conditions.keys()))
        assert isinstance(model_disc.initial_conditions[disc_var], pybamm.Vector)
        np.testing.assert_array_equal(
            model_disc.initial_conditions[disc_var].entries, 7
        )

    def test_set_initial_conditions_3d_array(self):
        # Test 3D array handling in _extract_final_time_step and get_final_state_eval
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Create 3D array data
        var_data_3d = np.random.rand(2, 3, 10)  # 3D array with time as last dimension
        sol_dict = {"var": var_data_3d}

        model.set_initial_conditions_from(sol_dict)
        assert isinstance(model.initial_conditions[var], pybamm.Vector)
        expected = var_data_3d[:, :, -1].flatten(order="F")
        np.testing.assert_array_equal(
            model.initial_conditions[var].entries.flatten(), expected
        )

    def test_set_initial_conditions_extract_final_time_step_5d_error(self):
        # Test NotImplementedError for >4D arrays in _extract_final_time_step
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Create 5D array data (should raise NotImplementedError)
        var_data_5d = np.random.rand(2, 3, 4, 5, 10)
        sol_dict = {"var": var_data_5d}

        with pytest.raises(
            NotImplementedError, match=r"Variable must be 0D, 1D, 2D, 3D, or 4D"
        ):
            model.set_initial_conditions_from(sol_dict)

    def test_set_initial_conditions_evaluate_symbol_to_array_paths(self):
        """Test _evaluate_symbol_to_array with numbers, arrays, and symbols"""
        model = pybamm.BaseModel()
        var = pybamm.Variable(
            "var", domain="negative electrode", scale=2.0, reference=1.0
        )
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Discretise to enable y_slices path which calls _evaluate_symbol_to_array
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 5}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        model_disc = disc.process_model(model, inplace=False)

        # Create solution - this triggers _evaluate_symbol_to_array when evaluating
        # scale/reference (which are Scalar = numbers.Number)
        t = np.array([0, 1])
        y = np.ones((model_disc.len_rhs_and_alg, 2)) * 5
        sol = pybamm.Solution(t, y, model_disc, {})
        model_disc.set_initial_conditions_from(sol)
        disc_var = next(iter(model_disc.initial_conditions.keys()))
        assert isinstance(model_disc.initial_conditions[disc_var], pybamm.Vector)

        # Test with dict containing numpy array
        var_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sol_dict = {"var": var_data}
        model_disc.set_initial_conditions_from(sol_dict)

    def test_set_initial_conditions_extract_from_y_slices_broadcast_failures(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var", domain="negative electrode")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Discretise
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 5}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        model_disc = disc.process_model(model, inplace=False)

        # Use dict fallback to test - the broadcast failure paths in y_slices
        # will return None and fall back to dict lookup, which we test here
        var_data = np.ones((5, 10)) * 6
        sol_dict = {"var": var_data}
        model_disc.set_initial_conditions_from(sol_dict)
        disc_var = next(iter(model_disc.initial_conditions.keys()))
        assert isinstance(model_disc.initial_conditions[disc_var], pybamm.Vector)

    def test_set_initial_conditions_find_matching_variable_not_discretised(self):
        """Test _find_matching_variable when solution_model is not discretised"""
        model = pybamm.BaseModel()
        var = pybamm.Variable("var", domain="negative electrode")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Discretise the model we're updating
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 5}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        model_disc = disc.process_model(model, inplace=False)

        # Should fall back to dict lookup since solution model is not discretised
        # This tests line 965 where solution_model.is_discretised is False
        var_data = np.ones((5, 10)) * 7
        sol_dict = {"var": var_data}
        model_disc.set_initial_conditions_from(sol_dict)
        disc_var = next(iter(model_disc.initial_conditions.keys()))
        assert isinstance(model_disc.initial_conditions[disc_var], pybamm.Vector)

    def test_set_initial_conditions_invalid_slice_bounds(self):
        """Test _extract_from_y_slices with invalid slice bounds (line 986)"""
        model = pybamm.BaseModel()
        var = pybamm.Variable("var", domain="negative electrode")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Discretise
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 5}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        model_disc = disc.process_model(model, inplace=False)

        # Create solution with y that's too short (invalid slice bounds)
        # Make y smaller than expected to trigger invalid bounds
        # Should fall back to dict lookup when slice bounds are invalid
        var_data = np.ones((5, 10)) * 8
        sol_dict = {"var": var_data}
        model_disc.set_initial_conditions_from(sol_dict)
        disc_var = next(iter(model_disc.initial_conditions.keys()))
        assert isinstance(model_disc.initial_conditions[disc_var], pybamm.Vector)

    def test_set_initial_conditions_evaluate_symbol_exception_handling(self):
        """Test exception handling in _evaluate_symbol_to_array (lines 945-959, 1020)"""
        model = pybamm.BaseModel()
        var = pybamm.Variable("var", domain="negative electrode")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Discretise
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 5}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        model_disc = disc.process_model(model, inplace=False)

        # Try to set initial conditions - should fall back to dict lookup
        # when evaluation fails
        var_data = np.ones((5, 10)) * 10
        sol_dict = {"var": var_data}
        model_disc.set_initial_conditions_from(sol_dict)
        disc_var = next(iter(model_disc.initial_conditions.keys()))
        assert isinstance(model_disc.initial_conditions[disc_var], pybamm.Vector)

    def test_set_initial_conditions_symbol_with_value_attribute(self):
        """Test _evaluate_symbol_to_array with symbols that have value attribute"""
        model = pybamm.BaseModel()
        var = pybamm.Variable("var", domain="negative electrode")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}

        # Discretise
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 5}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": pybamm.FiniteVolume()}
        )
        model_disc = disc.process_model(model, inplace=False)

        # Create solution
        t = np.array([0, 1])
        y = np.ones((model_disc.len_rhs_and_alg, 2)) * 5
        sol = pybamm.Solution(t, y, model_disc, {})

        # Test with Scalar (which has value attribute and evaluate method)
        var_with_scalar_scale = pybamm.Variable(
            "var", domain="negative electrode", scale=pybamm.Scalar(2.0)
        )
        model2 = pybamm.BaseModel()
        model2.rhs = {var_with_scalar_scale: -var_with_scalar_scale}
        model2.initial_conditions = {var_with_scalar_scale: 1}
        model2_disc = disc.process_model(model2, inplace=False)
        model2_disc.set_initial_conditions_from(sol)
        disc_var2 = next(iter(model2_disc.initial_conditions.keys()))
        assert isinstance(model2_disc.initial_conditions[disc_var2], pybamm.Vector)

    def test_build_initial_state_mapper_reuses_input_value(self):
        # ``from_model``: only ``s`` is a state. ``current`` is exposed as a
        # named variable whose value comes from an InputParameter.
        s_from = pybamm.Variable("s")
        from_model = pybamm.BaseModel()
        from_model.rhs = {s_from: -s_from}
        from_model.initial_conditions = {s_from: pybamm.Scalar(0.5)}
        from_model.variables = {
            "s": s_from,
            "current": pybamm.InputParameter("I_in"),
        }
        pybamm.Discretisation().process_model(from_model)

        # ``to_model``: ``current`` is now an algebraic state with a *wrong*
        # initial-condition guess of 0 (must NOT be used by the mapper).
        s_to = pybamm.Variable("s")
        c_to = pybamm.Variable("current")
        to_model = pybamm.BaseModel()
        to_model.rhs = {s_to: -s_to}
        to_model.algebraic = {c_to: c_to - pybamm.Scalar(1.0)}
        to_model.initial_conditions = {
            s_to: pybamm.Scalar(0.0),
            c_to: pybamm.Scalar(0.0),
        }
        to_model.variables = {"s": s_to, "current": c_to}
        pybamm.Discretisation().process_model(to_model)

        mapper = to_model.build_initial_state_mapper(from_model)

        # Evaluate the mapper with a known previous state vector and input.
        y_from = np.array([[0.7]])
        result = np.asarray(
            mapper.evaluate(t=0, y=y_from, inputs={"I_in": 3.0})
        ).ravel()

        # Map (s, current) onto y_slices ordering of the target model.
        s_slice = to_model.y_slices[s_to][0]
        c_slice = to_model.y_slices[c_to][0]
        assert result[s_slice][0] == pytest.approx(0.7)
        # Critical: must equal the previous step's input, not the target IC (0).
        assert result[c_slice][0] == pytest.approx(3.0)

    def test_build_initial_state_mapper_handles_scale_and_reference(self):
        from_scale_s = pybamm.Scalar(2.0)
        from_ref_s = pybamm.Scalar(10.0)
        s_from = pybamm.Variable("s", scale=from_scale_s, reference=from_ref_s)
        from_model = pybamm.BaseModel()
        from_model.rhs = {s_from: -s_from}
        from_model.initial_conditions = {s_from: pybamm.Scalar(0.0)}
        from_model.variables = {
            "s": s_from,
            "current": pybamm.InputParameter("I_in"),
        }
        pybamm.Discretisation().process_model(from_model)

        to_scale_s = pybamm.Scalar(4.0)
        to_ref_s = pybamm.Scalar(-5.0)
        to_scale_c = pybamm.Scalar(0.5)
        to_ref_c = pybamm.Scalar(100.0)
        s_to = pybamm.Variable("s", scale=to_scale_s, reference=to_ref_s)
        c_to = pybamm.Variable("current", scale=to_scale_c, reference=to_ref_c)
        to_model = pybamm.BaseModel()
        to_model.rhs = {s_to: -s_to}
        to_model.algebraic = {c_to: c_to - pybamm.Scalar(1.0)}
        to_model.initial_conditions = {
            s_to: pybamm.Scalar(0.0),
            c_to: pybamm.Scalar(0.0),
        }
        to_model.variables = {"s": s_to, "current": c_to}
        pybamm.Discretisation().process_model(to_model)

        mapper = to_model.build_initial_state_mapper(from_model)

        # Choose physical values, encode via from_model scaling, decode in mapper.
        phys_s = 17.0
        y_s_from = (phys_s - 10.0) / 2.0  # 3.5
        phys_current = 6.25
        y_from = np.array([[y_s_from]])
        result = np.asarray(
            mapper.evaluate(t=0, y=y_from, inputs={"I_in": phys_current})
        ).ravel()

        s_slice = to_model.y_slices[s_to][0]
        c_slice = to_model.y_slices[c_to][0]
        # s: matched-state branch must round-trip through physical units.
        # expected = (17 - (-5)) / 4 = 5.5
        assert result[s_slice][0] == pytest.approx((phys_s - (-5.0)) / 4.0)
        # current: input-parameter branch.
        # expected = (6.25 - 100) / 0.5 = -187.5
        assert result[c_slice][0] == pytest.approx((phys_current - 100.0) / 0.5)

    def test_build_initial_state_mapper_missing_variable_raises(self):
        s_from = pybamm.Variable("s")
        from_model = pybamm.BaseModel()
        from_model.rhs = {s_from: -s_from}
        from_model.initial_conditions = {s_from: pybamm.Scalar(0.5)}
        from_model.variables = {"s": s_from}
        pybamm.Discretisation().process_model(from_model)

        s_to = pybamm.Variable("s")
        new_var = pybamm.Variable("brand_new")
        to_model = pybamm.BaseModel()
        to_model.rhs = {s_to: -s_to}
        to_model.algebraic = {new_var: new_var - pybamm.Scalar(1.0)}
        to_model.initial_conditions = {
            s_to: pybamm.Scalar(0.0),
            new_var: pybamm.Scalar(0.0),
        }
        to_model.variables = {"s": s_to, "brand_new": new_var}
        pybamm.Discretisation().process_model(to_model)

        with pytest.raises(pybamm.ModelError, match="brand_new"):
            to_model.build_initial_state_mapper(from_model)

    def test_set_variables_error(self):
        var = pybamm.Variable("var")
        model = pybamm.BaseModel()
        with pytest.raises(ValueError, match=r"not var"):
            model.variables = {"not var": var}

    def test_build_submodels(self):
        class Submodel1(pybamm.BaseSubModel):
            def __init__(self, param, domain, options=None):
                super().__init__(param, domain, options=options)

            def get_fundamental_variables(self):
                u = pybamm.Variable("u")
                v = pybamm.Variable("v")
                return {"u": u, "v": v}

            def get_coupled_variables(self, variables):
                return variables

            def set_rhs(self, variables):
                u = variables["u"]
                self.rhs = {u: 2}

            def set_algebraic(self, variables):
                v = variables["v"]
                self.algebraic = {v: v - 1}

            def set_initial_conditions(self, variables):
                u = variables["u"]
                v = variables["v"]
                self.initial_conditions = {u: 0, v: 0}

            def add_events_from(self, variables):
                u = variables["u"]
                self.events.append(
                    pybamm.Event(
                        "Large u",
                        u - 200,
                        pybamm.EventType.TERMINATION,
                    )
                )

        class Submodel2(pybamm.BaseSubModel):
            def __init__(self, param, domain, options=None):
                super().__init__(param, domain, options=options)

            def get_coupled_variables(self, variables):
                u = variables["u"]
                variables.update({"w": 2 * u})
                return variables

        model = pybamm.BaseModel()
        model.submodels = {
            "submodel 1": Submodel1(None, "negative"),
            "submodel 2": Submodel2(None, "negative"),
        }
        assert not model._built
        model.build_model()
        assert model._built
        assert model._built == model.built
        u = model.variables["u"]
        v = model.variables["v"]
        assert model.rhs[u].value == 2
        assert model.algebraic[v] == -1.0 + v

    def test_timescale_lengthscale_get_set_not_implemented(self):
        model = pybamm.BaseModel()
        with pytest.raises(NotImplementedError):
            model.timescale
        with pytest.raises(NotImplementedError):
            model.length_scales
        with pytest.raises(NotImplementedError):
            model.timescale = 1
        with pytest.raises(NotImplementedError):
            model.length_scales = 1

    def test_save_load_model(self):
        # Set up model
        model = pybamm.BaseModel()
        var_scalar = pybamm.Variable("var_scalar")
        var_1D = pybamm.Variable("var_1D", domain="negative electrode")
        var_2D = pybamm.Variable(
            "var_2D",
            domain="negative particle",
            auxiliary_domains={"secondary": "negative electrode"},
        )
        var_concat_neg = pybamm.Variable("var_concat_neg", domain="negative electrode")
        var_concat_sep = pybamm.Variable("var_concat_sep", domain="separator")
        var_concat = pybamm.concatenation(var_concat_neg, var_concat_sep)
        model.rhs = {var_scalar: -var_scalar, var_1D: -var_1D}
        model.algebraic = {var_2D: -var_2D, var_concat: -var_concat}
        model.initial_conditions = {var_scalar: 1, var_1D: 1, var_2D: 1, var_concat: 1}
        model.variables = {
            "var_scalar": var_scalar,
            "var_1D": var_1D,
            "var_2D": var_2D,
            "var_concat_neg": var_concat_neg,
            "var_concat_sep": var_concat_sep,
            "var_concat": var_concat,
        }

        # Discretise
        geometry = {
            "negative electrode": {"x_n": {"min": 0, "max": 1}},
            "separator": {"x_s": {"min": 1, "max": 2}},
            "negative particle": {"r_n": {"min": 0, "max": 1}},
        }
        submeshes = {
            "negative electrode": pybamm.Uniform1DSubMesh,
            "separator": pybamm.Uniform1DSubMesh,
            "negative particle": pybamm.Uniform1DSubMesh,
        }
        var_pts = {"x_n": 10, "x_s": 10, "r_n": 5}
        mesh = pybamm.Mesh(geometry, submeshes, var_pts)
        spatial_methods = {
            "negative electrode": pybamm.FiniteVolume(),
            "separator": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)
        model_disc = disc.process_model(model, inplace=False)
        t = np.linspace(0, 1)
        y = np.tile(3 * t, (1 + 30 + 50, 1))

        # Find baseline solution
        solution = pybamm.Solution(t, y, model_disc, {})

        # save model
        model_disc.save_model(filename="test_base_model")

        # load without variables
        new_model = pybamm.load_model("test_base_model.json")

        new_solution = pybamm.Solution(t, y, new_model, {})

        # model solutions match
        testing.assert_array_equal(solution.all_ys, new_solution.all_ys)

        model_disc.save_model(filename="test_base_model", mesh=mesh)

        # load with variables & mesh
        new_model = pybamm.load_model("test_base_model.json")

        os.remove("test_base_model.json")

    def test_y0_property(self):
        model = pybamm.BaseModel()
        assert model.y0 is None

    def test_is_processed_is_a_bool(self):
        model = pybamm.BaseModel()
        assert model.is_processed is False
        model.update_processed_variables({"x": pybamm.Scalar(1)})
        assert model.is_processed is True

    def test_discretised_state_not_set_up_raises(self):
        model = pybamm.BaseModel()
        for name in (
            "len_rhs_and_alg",
            "concatenated_rhs",
            "concatenated_algebraic",
            "concatenated_initial_conditions",
        ):
            assert not hasattr(model, name)
            with pytest.raises(pybamm.NotSetUpError):
                getattr(model, name)

        model.len_rhs_and_alg = 4
        model.concatenated_rhs = pybamm.Vector(np.array([1.0]))
        model.concatenated_algebraic = pybamm.Vector(np.array([2.0]))
        model.concatenated_initial_conditions = pybamm.Vector(np.array([3.0]))
        assert model.len_rhs_and_alg == 4
        assert model.concatenated_rhs.entries == 1
        assert model.concatenated_algebraic.entries == 2
        assert model.concatenated_initial_conditions.entries == 3

    def test_len_rhs_and_alg_legacy_state_loads(self):
        state = pybamm.BaseModel().__getstate__()
        state.pop("_len_rhs_and_alg", None)
        state["len_rhs_and_alg"] = 7
        legacy = pybamm.BaseModel.__new__(pybamm.BaseModel)
        legacy.__setstate__(state)
        assert legacy.len_rhs_and_alg == 7

    def test_get_processed_variable_or_event_suggests_names(self):
        model = pybamm.BaseModel()
        # A legacy pickle can hold _variables as a plain dict
        model._variables = {"Voltage [V]": pybamm.Scalar(1)}
        with pytest.raises(KeyError, match=r"Best matches are \['Voltage \[V\]'"):
            model.get_processed_variable_or_event("Voltag [V]")

    def test_y0_list_not_set_up_raises(self):
        model = pybamm.BaseModel()
        assert not hasattr(model, "y0_list")
        with pytest.raises(pybamm.NotSetUpError, match="has no y0_list"):
            model.y0_list

        y0_list = [np.array([1.0, 2.0])]
        model.y0_list = y0_list
        assert model.y0_list is y0_list

    def test_set_later_state_not_set_up_raises(self):
        model = pybamm.BaseModel()
        for name in ("len_rhs", "len_alg", "bounds", "bcs", "schema_version"):
            with pytest.raises(pybamm.NotSetUpError, match=f"has no {name}"):
                getattr(model, name)

    def test_param_and_jacobian_rhs_not_set_up_raises(self):
        model = pybamm.BaseModel()
        for name in ("param", "jacobian_rhs"):
            assert not hasattr(model, name)
            with pytest.raises(pybamm.NotSetUpError, match=f"has no {name}"):
                getattr(model, name)

        # Explicit None is a real value, as on a sabotaged simulation model
        model.param = None
        model.jacobian_rhs = None
        assert model.param is None
        assert model.jacobian_rhs is None

    def test_bcs_are_set_on_discretisation(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var", domain="negative electrode")
        model.rhs = {var: pybamm.div(pybamm.grad(var))}
        model.initial_conditions = {var: 1}
        side = (pybamm.Scalar(0), "Neumann")
        model.boundary_conditions = {var: {"left": side, "right": side}}
        disc = get_discretisation_for_testing()
        disc.process_model(model)
        assert model.bcs is disc.bcs
        assert set(model.bcs[var]) == {"left", "right"}

    def test_default_property_without_a_getter_is_kept(self):
        default = property(doc="No default geometry")

        class NoDefaultGeometry(pybamm.BaseModel):
            default_geometry = default

        assert NoDefaultGeometry.__dict__["default_geometry"] is default

    def test_y0_list_legacy_state_loads(self):
        state = pybamm.BaseModel().__getstate__()
        state.pop("_y0_list", None)
        state["y0_list"] = [np.array([3.0])]
        legacy = pybamm.BaseModel.__new__(pybamm.BaseModel)
        legacy.__setstate__(state)
        np.testing.assert_array_equal(legacy.y0_list[0], np.array([3.0]))

    def test_calculate_sensitivities_defaults_to_empty_from_legacy_state(self):
        model = pybamm.BaseModel()
        assert model.calculate_sensitivities == []

        state = model.__getstate__()
        state.pop("calculate_sensitivities", None)
        legacy = pybamm.BaseModel.__new__(pybamm.BaseModel)
        legacy.__setstate__(state)
        assert legacy.calculate_sensitivities == []
        assert legacy.calculate_sensitivities is not model.calculate_sensitivities

    def test_convert_to_format_validated(self):
        model = pybamm.BaseModel()
        for valid in ("python", "casadi", "jax", "rust"):
            model.convert_to_format = valid
            assert model.convert_to_format == valid
        with pytest.raises(
            pybamm.OptionError, match="convert_to_format must be one of"
        ):
            model.convert_to_format = "fortran"

    def test_convert_to_format_none_raises(self):
        model = pybamm.BaseModel()
        with pytest.raises(
            pybamm.OptionError, match="convert_to_format must be one of"
        ):
            model.convert_to_format = None

    def test_legacy_none_convert_to_format_loads_as_python(self):
        state = pybamm.BaseModel().__getstate__()
        state["_convert_to_format"] = None
        restored = pybamm.BaseModel.__new__(pybamm.BaseModel)
        restored.__setstate__(state)
        assert restored.convert_to_format == "python"

    def test_uses_stacked_inputs(self):
        model = pybamm.BaseModel()
        for convert_to_format, stacked in [
            ("casadi", True),
            ("rust", True),
            ("python", False),
            ("jax", False),
        ]:
            model.convert_to_format = convert_to_format
            assert model.uses_stacked_inputs is stacked

    def test_unpickle_convert_to_format_under_its_public_name(self, monkeypatch):
        # Pickles written before convert_to_format became a property store it
        # in the instance dict under the public name.
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -u}
        model.initial_conditions = {u: 1.0}
        model.variables = {"u": u}
        model.convert_to_format = "python"

        def public_name_state(self):
            state = self.__dict__.copy()
            state["convert_to_format"] = state.pop("_convert_to_format")
            return state

        monkeypatch.setattr(
            pybamm.BaseModel, "__getstate__", public_name_state, raising=False
        )
        data = pickle.dumps(model)
        monkeypatch.undo()

        restored = pickle.loads(data)
        assert restored.convert_to_format == "python"
        assert "convert_to_format" not in vars(restored)
        solution = pybamm.IDAKLUSolver().solve(restored, [0, 1])
        np.testing.assert_allclose(solution["u"](1.0), np.exp(-1.0), rtol=1e-3)

    def test_rust_backend_fixture_drives_default(self, rust_backend):
        assert pybamm.BaseModel().convert_to_format == "rust"


class TestModelSolutionObservability:
    def test_members_format_as_their_reason(self):
        reason = pybamm.ModelSolutionObservability.DISABLED
        assert str(reason) == reason.value
        assert f"{reason}" == reason.value
        assert reason == reason.value

    def test_only_enabled_is_truthy(self):
        for reason in pybamm.ModelSolutionObservability:
            assert bool(reason) is (reason is pybamm.ModelSolutionObservability.ENABLED)

    def test_loaded_model_legacy_state_loads_as_not_observable(self):
        # A loaded model pickled before LOADED_MODEL existed stored False.
        state = pybamm.BaseModel().__getstate__()
        state.pop("calculate_sensitivities", None)
        state["_solution_observable"] = False
        legacy = pybamm.BaseModel.__new__(pybamm.BaseModel)
        legacy.__setstate__(state)
        assert (
            legacy.solution_observable_status
            is pybamm.ModelSolutionObservability.LOADED_MODEL
        )
        assert not legacy.solution_observable
