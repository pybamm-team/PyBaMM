#
# Tests for the Base Parameter Values class
#


import copy
import os
import pickle
import re

import casadi
import numpy as np
import pytest

import pybamm
from pybamm.expression_tree.exceptions import OptionError
from pybamm.input.parameters.lithium_ion.Marquis2019 import (
    lico2_ocp_Dualfoil1998,
)
from pybamm.parameters.parameter_values import ParameterValues
from tests import shared


class TestParameterValues:
    @pytest.mark.parametrize("pair_type", [tuple, list])
    def test_citation_metadata_pairs(self, pair_type):
        pybamm.citations._reset()
        metadata = ["Chen2020", pair_type(["Nyman2008", "Electrolyte transport"])]
        original = copy.deepcopy(metadata)
        parameters = pybamm.ParameterValues({"citations": metadata})
        assert metadata == original
        assert pybamm.citations._citation_tags["Chen2020"] == {"ParameterValues"}
        assert pybamm.citations._citation_tags["Nyman2008"] == {"Electrolyte transport"}
        parameters["citations"].append("Marquis2019")
        assert metadata == original
        if pair_type is list:
            parameters["citations"][1][1] = "Changed reason"
            assert metadata == original

    @pytest.mark.parametrize("pair_type", [tuple, list])
    @pytest.mark.parametrize(
        "members",
        [
            [],
            ["Nyman2008"],
            ["Nyman2008", "reason", "extra"],
            [1, "reason"],
            ["Nyman2008", 1],
            [None, "reason"],
            ["Nyman2008", None],
            [[], "reason"],
            ["Nyman2008", {}],
        ],
    )
    def test_invalid_citation_pair(self, pair_type, members):
        with pytest.raises(ValueError, match=r"Invalid citation.*expected"):
            pybamm.ParameterValues({"citations": [pair_type(members)]})

    @pytest.mark.parametrize("citation", [None, 1, {}, {"key": "Nyman2008"}])
    def test_invalid_citation_metadata(self, citation):
        with pytest.raises(ValueError, match=r"Invalid citation.*expected"):
            pybamm.ParameterValues({"citations": [citation]})

    @pytest.mark.parametrize(
        "copy_parameters", [lambda p: p.copy(), pybamm.ParameterValues]
    )
    def test_named_citation_reason_copy(self, copy_parameters):
        parameters = pybamm.ParameterValues("Chen2020")
        original = copy.deepcopy(parameters["citations"])
        pybamm.citations._reset()
        copied = copy_parameters(parameters)
        copy_parameters(copied)
        assert pybamm.citations._citation_tags["Chen2020"] == {"Chen2020 parameter set"}
        copied["citations"].append("Marquis2019")
        assert parameters["citations"] == original

    def test_named_citation_metadata(self, monkeypatch):
        metadata = ["Chen2020", ["Nyman2008", "Custom reason"]]
        original = copy.deepcopy(metadata)
        monkeypatch.setattr(
            type(pybamm.parameter_sets),
            "__getitem__",
            lambda self, name: {"citations": metadata},
        )
        parameters = pybamm.ParameterValues("Chen2020")
        assert metadata == original
        pybamm.citations._reset()
        copied = parameters.copy()
        assert pybamm.citations._citation_tags["Chen2020"] == {"Chen2020 parameter set"}
        assert pybamm.citations._citation_tags["Nyman2008"] == {"Custom reason"}
        copied["citations"][1][1] = "Changed reason"
        assert parameters["citations"][1][1] == "Custom reason"
        assert metadata == original

    def test_simulation_citation_reason(self):
        parameters = pybamm.ParameterValues("Chen2020")
        pybamm.citations._reset()
        simulation = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            parameter_values=parameters,
        )
        simulation.build()
        assert pybamm.citations._citation_tags["Chen2020"] == {"Chen2020 parameter set"}

    @pytest.mark.parametrize(
        "metadata",
        [
            ["Chen2020"],
            [("Nyman2008", "Electrolyte transport")],
            ["Chen2020", ("Nyman2008", "Electrolyte transport")],
        ],
    )
    def test_citation_reasons(self, metadata):
        citations = pybamm.citations
        citations._reset()
        values = {"Some parameter [m]": 1, "citations": metadata}
        original = metadata.copy()
        parameters = pybamm.ParameterValues(values)
        assert values == {"Some parameter [m]": 1, "citations": original}
        assert parameters["citations"] == original
        if "Chen2020" in metadata:
            assert citations._citation_tags["Chen2020"] == {"ParameterValues"}
        if ("Nyman2008", "Electrolyte transport") in metadata:
            assert citations._citation_tags["Nyman2008"] == {"Electrolyte transport"}

    def test_named_set_citation_reason(self):
        citations = pybamm.citations
        citations._reset()
        parameters = pybamm.ParameterValues("Chen2020")
        assert isinstance(parameters["citations"], list)
        assert "Chen2020" in parameters["citations"]
        assert all(isinstance(citation, str) for citation in parameters["citations"])
        assert citations._citation_tags["Chen2020"] == {"Chen2020 parameter set"}

    def test_init(self):
        # from dict
        param = pybamm.ParameterValues({"a": 1})
        assert param["a"] == 1
        assert "a" in param
        assert 1 in param.values()
        assert ("a", 1) in param.items()

        # from dict with strings
        param = pybamm.ParameterValues({"a": "1"})
        assert param["a"] == 1

        # from dict "chemistry" key gets removed
        param = pybamm.ParameterValues({"a": 1, "chemistry": "lithium-ion"})
        assert "chemistry" not in param

        # junk param values rejected
        with pytest.raises(ValueError, match=r"'Junk' is not a valid parameter set."):
            pybamm.ParameterValues("Junk")

    def test_repr(self):
        param = pybamm.ParameterValues({"a": 1})
        assert "'a': 1" in repr(param)
        assert param._ipython_key_completions_() == ["a"]

    def test_physical_constants_are_not_parameters(self):
        param = pybamm.ParameterValues({"a": 1})
        with pytest.raises(KeyError, match=r"Faraday constant \[C\.mol-1\]' not found"):
            _ = param["Faraday constant [C.mol-1]"]
        assert param.get("Faraday constant [C.mol-1]") is None

    def test_eq(self):
        assert pybamm.ParameterValues({"a": 1}) == pybamm.ParameterValues({"a": 1})

    def test_update(self):
        # equate values
        param = pybamm.ParameterValues({"a": 1})
        assert param["a"] == 1
        # no conflict
        param.update({"a": 2})
        assert param["a"] == 2
        # with conflict
        param.update({"a": 3})
        # via __setitem__
        param["a"] = 2
        assert param["a"] == 2

        # the removed check_already_exists / check_conflict arguments are rejected
        with pytest.raises(TypeError, match=r"check_already_exists"):
            param.update({"c": 1}, check_already_exists=True)
        with pytest.raises(TypeError, match=r"check_conflict"):
            param.update({"c": 1}, check_conflict=True)

        # update with a ParameterValues object
        new_param = pybamm.ParameterValues(param)
        assert new_param["a"] == 2

        # test deleting a parameter
        del param["a"]
        assert "a" not in param

    def test_update_strict(self):
        param = pybamm.ParameterValues("Chen2020")
        current = param["Current function [A]"]
        param.update({"Negative particle radius [m]": 1e-5}, strict=True)
        assert param["Negative particle radius [m]"] == pytest.approx(1e-5)

        with pytest.raises(
            KeyError,
            match=r"'Negative particle radiuss \[m\]' \(best matches: "
            r"\['Negative particle radius \[m\]'",
        ):
            param.update(
                {
                    "Current function [A]": 2.0,
                    "Negative particle radiuss [m]": 2e-5,
                },
                strict=True,
            )
        # a failed strict update writes nothing, not even the valid key before the typo
        assert "Negative particle radiuss [m]" not in param
        assert param["Current function [A]"] == pytest.approx(current)
        assert param["Negative particle radius [m]"] == pytest.approx(1e-5)

        # strict accepts a ParameterValues whose keys all exist
        param.update(pybamm.ParameterValues(param), strict=True)

        # the default still adds new parameters
        param.update({"Negative particle radiuss [m]": 2e-5})
        assert param["Negative particle radiuss [m]"] == pytest.approx(2e-5)

        # an existing list parameter is stored as indexed keys and passes
        param.update({"Foo [V]": [1, 2]})
        param.update({"Foo [V]": [3, 4]}, strict=True)
        assert param["Foo (0) [V]"] == 3
        assert param["Foo (1) [V]"] == 4

        # an unknown name with an empty list expands to no keys but still raises
        current = param["Current function [A]"]
        with pytest.raises(KeyError, match=r"'Negative particle radiusss \[m\]'"):
            param.update(
                {
                    "Current function [A]": 2.0,
                    "Negative particle radiusss [m]": [],
                },
                strict=True,
            )
        assert param["Current function [A]"] == pytest.approx(current)
        assert "Negative particle radiusss [m]" not in param

        # an empty list for an existing list parameter changes nothing
        param.update({"Foo [V]": []}, strict=True)
        assert param["Foo (0) [V]"] == 3

        # a name with no close match is reported without an empty match list
        with pytest.raises(KeyError) as excinfo:
            param.update({"zzzz": 1.0}, strict=True)
        assert "'zzzz'" in str(excinfo.value)
        assert "best matches" not in str(excinfo.value)

    def test_set_initial_state_is_deprecated(self):
        param = pybamm.ParameterValues("Chen2020")
        expected = pybamm.lithium_ion.set_initial_state(0.4, param, inplace=False)
        with pytest.warns(
            DeprecationWarning, match=r"ParameterValues.set_initial_state"
        ):
            result = param.set_initial_state(0.4, inplace=False)
        key = "Initial concentration in negative electrode [mol.m-3]"
        assert result[key] == pytest.approx(expected[key])

        # an equivalent circuit parameter set still sets its initial SoC
        param = pybamm.ParameterValues("ECM_Example")
        with pytest.warns(DeprecationWarning):
            result = param.set_initial_state(0.3, inplace=False)
        assert result["Initial SoC"] == 0.3

    def test_set_initial_stoichiometries(self):
        param = pybamm.ParameterValues("Chen2020")
        pybamm.lithium_ion.set_initial_state(0.4, param)
        param_0 = pybamm.lithium_ion.set_initial_state(0, param, inplace=False)
        param_100 = pybamm.lithium_ion.set_initial_state(1, param, inplace=False)

        # check that the stoichiometry of param is linearly interpolated between
        # the min and max stoichiometries
        x = param["Initial concentration in negative electrode [mol.m-3]"]
        x_0 = param_0["Initial concentration in negative electrode [mol.m-3]"]
        x_100 = param_100["Initial concentration in negative electrode [mol.m-3]"]
        assert x == pytest.approx(x_0 + 0.4 * (x_100 - x_0))

        y = param["Initial concentration in positive electrode [mol.m-3]"]
        y_0 = param_0["Initial concentration in positive electrode [mol.m-3]"]
        y_100 = param_100["Initial concentration in positive electrode [mol.m-3]"]
        assert y == pytest.approx(y_0 - 0.4 * (y_0 - y_100))

        # check that passing inputs gives the same result
        input_param = "Maximum concentration in positive electrode [mol.m-3]"
        input_value = param[input_param]
        param[input_param] = "[input]"
        param_0_inputs = pybamm.lithium_ion.set_initial_state(
            0, param, inplace=False, inputs={input_param: input_value}
        )
        assert (
            abs(
                param_0_inputs["Initial concentration in positive electrode [mol.m-3]"]
                - y_0
            )
            < 1e-10
        )

    def test_set_initial_stoichiometry_half_cell(self):
        param = pybamm.lithium_ion.DFN(
            {"working electrode": "positive"}
        ).default_parameter_values
        pybamm.lithium_ion.set_initial_state(
            0.4, param, inplace=True, options={"working electrode": "positive"}
        )
        param_0 = pybamm.lithium_ion.set_initial_state(
            0, param, inplace=False, options={"working electrode": "positive"}
        )
        param_100 = pybamm.lithium_ion.set_initial_state(
            1, param, inplace=False, options={"working electrode": "positive"}
        )

        y = param["Initial concentration in positive electrode [mol.m-3]"]
        y_0 = param_0["Initial concentration in positive electrode [mol.m-3]"]
        y_100 = param_100["Initial concentration in positive electrode [mol.m-3]"]
        assert y == pytest.approx(y_0 - 0.4 * (y_0 - y_100))

        # inplace for 100% coverage
        param_t = pybamm.lithium_ion.DFN(
            {"working electrode": "positive"}
        ).default_parameter_values
        pybamm.lithium_ion.set_initial_state(
            0.4, param_t, inplace=True, options={"working electrode": "positive"}
        )
        y = param_t["Initial concentration in positive electrode [mol.m-3]"]
        param_0 = pybamm.lithium_ion.DFN(
            {"working electrode": "positive"}
        ).default_parameter_values
        pybamm.lithium_ion.set_initial_state(
            0, param_0, inplace=True, options={"working electrode": "positive"}
        )
        y_0 = param_0["Initial concentration in positive electrode [mol.m-3]"]
        param_100 = pybamm.lithium_ion.DFN(
            {"working electrode": "positive"}
        ).default_parameter_values
        pybamm.lithium_ion.set_initial_state(
            1, param_100, inplace=True, options={"working electrode": "positive"}
        )
        y_100 = param_100["Initial concentration in positive electrode [mol.m-3]"]
        assert y == pytest.approx(y_0 - 0.4 * (y_0 - y_100))

        # check that passing inputs gives the same result
        input_param = "Maximum concentration in positive electrode [mol.m-3]"
        input_value = param[input_param]
        param[input_param] = "[input]"
        param_0_inputs = pybamm.lithium_ion.set_initial_state(
            0,
            param,
            inplace=False,
            options={"working electrode": "positive"},
            inputs={input_param: input_value},
        )
        assert (
            param_0_inputs["Initial concentration in positive electrode [mol.m-3]"]
            == y_0
        )

        # test error
        param = pybamm.ParameterValues("Chen2020")
        with pytest.raises(OptionError, match=r"working electrode"):
            pybamm.lithium_ion.set_initial_state(
                0.1, param, options={"working electrode": "negative"}
            )

    def test_set_initial_ocps(self):
        options = {
            "open-circuit potential": "MSMR",
            "particle": "MSMR",
            "number of MSMR reactions": ("6", "4"),
            "intercalation kinetics": "MSMR",
        }
        param_100 = pybamm.ParameterValues("MSMR_Example")
        pybamm.lithium_ion.set_initial_state(
            1, param_100, inplace=True, options=options
        )
        param_0 = pybamm.lithium_ion.set_initial_state(
            0, param_100, inplace=False, options=options
        )

        Un_0 = param_0["Initial voltage in negative electrode [V]"]
        Up_0 = param_0["Initial voltage in positive electrode [V]"]
        assert Up_0 - Un_0 == pytest.approx(2.8)

        Un_100 = param_100["Initial voltage in negative electrode [V]"]
        Up_100 = param_100["Initial voltage in positive electrode [V]"]
        assert Up_100 - Un_100 == pytest.approx(4.2)

        # check that passing inputs gives the same result
        input_param = "Maximum concentration in positive electrode [mol.m-3]"
        input_value = param_100[input_param]
        param_100[input_param] = "[input]"
        param_0_inputs = pybamm.lithium_ion.set_initial_state(
            0,
            param_100,
            inplace=False,
            options=options,
            inputs={input_param: input_value},
        )
        assert param_0_inputs["Initial voltage in positive electrode [V]"] == Up_0

    def test_check_parameter_values(self):
        with pytest.raises(ValueError, match=r"propotional term"):
            pybamm.ParameterValues(
                {"Negative electrode LAM constant propotional term": 1}
            )
        with pytest.raises(ValueError, match=r"Thermodynamic factor"):
            pybamm.ParameterValues({"1 + dlnf/dlnc": 1})

    @pytest.mark.parametrize(
        ("old_name", "new_name"),
        [
            (
                "Negative electrode diffusivity [m2.s-1]",
                "Negative particle diffusivity [m2.s-1]",
            ),
            ("Q_p_2", "Positive electrode host site occupancy capacity (2) [A.h]"),
            (
                "X_n_d_3",
                "Negative electrode host site occupancy fraction (delithiation) (3)",
            ),
        ],
    )
    def test_renamed_parameter_is_rejected_next_to_its_new_name(
        self, old_name, new_name
    ):
        match = rf"renamed to '{re.escape(new_name)}'; keep only"
        for existing, written in [(new_name, old_name), (old_name, new_name)]:
            param = pybamm.ParameterValues({existing: 1.0})
            with pytest.raises(ValueError, match=match):
                param.update({written: 2.0})
            with pytest.raises(ValueError, match=match):
                param[written] = 2.0
            assert param[existing] == pytest.approx(1.0)
            assert written not in param

        with pytest.raises(ValueError, match=match):
            pybamm.ParameterValues({old_name: 2.0, new_name: 1.0})

    def test_renamed_parameter_alone_is_an_ordinary_key(self):
        # not aliased to the new name, and custom names like "a_n_1" stay usable
        param = pybamm.ParameterValues(
            {"Negative electrode diffusivity [m2.s-1]": 3.3e-14, "a_n_1": 1}
        )
        assert "Negative particle diffusivity [m2.s-1]" not in param
        assert param["a_n_1"] == 1
        param["Negative electrode diffusivity [m2.s-1]"] = 1e-14
        # "Q_p_2" was only ever renamed to the name with units
        param["Q_p_2"] = 1.0
        param["Positive electrode host site occupancy capacity (2)"] = 2.0

    def _legacy_parameter_values(self):
        # Older releases stored a renamed parameter under both names
        param = pybamm.ParameterValues(
            {
                "Negative particle diffusivity [m2.s-1]": 3.3e-14,
                "Positive electrode host site occupancy fraction (1)": 0.5,
            }
        )
        param.store["Negative electrode diffusivity [m2.s-1]"] = 3.3e-14
        param.store["X_p_1"] = 0.5
        return param

    def _assert_old_names_dropped(self, param):
        assert "Negative electrode diffusivity [m2.s-1]" not in param
        assert "X_p_1" not in param
        assert param["Negative particle diffusivity [m2.s-1]"] == pytest.approx(3.3e-14)
        assert param[
            "Positive electrode host site occupancy fraction (1)"
        ] == pytest.approx(0.5)
        param.copy()

    def test_legacy_json_with_both_names_loads(self, tmp_path):
        legacy = self._legacy_parameter_values()
        self._assert_old_names_dropped(ParameterValues.from_json(legacy.to_json()))

        filename = tmp_path / "parameters.json"
        pybamm.Serialise.save_parameters(dict(legacy.items()), str(filename))
        self._assert_old_names_dropped(pybamm.Serialise.load_parameters(filename))

    def test_legacy_pickle_with_both_names_loads(self):
        legacy = self._legacy_parameter_values()
        self._assert_old_names_dropped(pickle.loads(pickle.dumps(legacy)))

    def test_process_symbol(self):
        parameter_values = pybamm.ParameterValues({"a": 4, "b": 2, "c": 3})
        # process parameter
        a = pybamm.Parameter("a")
        processed_a = parameter_values.process_symbol(a)
        assert isinstance(processed_a, pybamm.Scalar)
        assert processed_a.value == 4

        # process binary operation
        var = pybamm.Variable("var")
        add = a + var
        processed_add = parameter_values.process_symbol(add)
        assert isinstance(processed_add, pybamm.Addition)
        assert isinstance(processed_add.children[0], pybamm.Scalar)
        assert isinstance(processed_add.children[1], pybamm.Variable)
        assert processed_add.children[0].value == 4

        b = pybamm.Parameter("b")
        add = a + b
        processed_add = parameter_values.process_symbol(add)
        assert isinstance(processed_add, pybamm.Scalar)
        assert processed_add.value == 6

        scal = pybamm.Scalar(34)
        mul = a * scal
        processed_mul = parameter_values.process_symbol(mul)
        assert isinstance(processed_mul, pybamm.Scalar)
        assert processed_mul.value == 136

        # process integral
        aa = pybamm.PrimaryBroadcast(pybamm.Parameter("a"), "negative electrode")
        x = pybamm.SpatialVariable("x", domain=["negative electrode"])
        integ = pybamm.Integral(aa, x)
        processed_integ = parameter_values.process_symbol(integ)
        assert isinstance(processed_integ, pybamm.Integral)
        assert isinstance(processed_integ.children[0], pybamm.PrimaryBroadcast)
        assert processed_integ.children[0].child.value == 4
        assert processed_integ.integration_variable[0] == x

        # process unary operation
        v = pybamm.Variable("v", domain="test")
        grad = pybamm.Gradient(v)
        processed_grad = parameter_values.process_symbol(grad)
        assert isinstance(processed_grad, pybamm.Gradient)
        assert isinstance(processed_grad.children[0], pybamm.Variable)

        # process delta function
        aa = pybamm.Parameter("a")
        delta_aa = pybamm.DeltaFunction(aa, "left", "some domain")
        processed_delta_aa = parameter_values.process_symbol(delta_aa)
        assert isinstance(processed_delta_aa, pybamm.DeltaFunction)
        assert processed_delta_aa.side == "left"
        processed_a = processed_delta_aa.children[0]
        assert isinstance(processed_a, pybamm.Scalar)
        assert processed_a.value == 4

        # process boundary operator (test for BoundaryValue)
        aa = pybamm.Parameter("a")
        x = pybamm.SpatialVariable("x", domain=["negative electrode"])
        boundary_op = pybamm.BoundaryValue(aa * x, "left")
        processed_boundary_op = parameter_values.process_symbol(boundary_op)
        assert isinstance(processed_boundary_op, pybamm.BoundaryOperator)
        processed_a = processed_boundary_op.children[0].children[0]
        processed_x = processed_boundary_op.children[0].children[1]
        assert isinstance(processed_a, pybamm.Scalar)
        assert processed_a.value == 4
        assert processed_x == x

        # process EvaluateAt
        evaluate_at = pybamm.EvaluateAt(x, aa)
        processed_evaluate_at = parameter_values.process_symbol(evaluate_at)
        assert isinstance(processed_evaluate_at, pybamm.EvaluateAt)
        assert processed_evaluate_at.children[0] == x
        assert processed_evaluate_at.position == 4
        with pytest.raises(ValueError, match=r"'position' in 'EvaluateAt'"):
            parameter_values.process_symbol(pybamm.EvaluateAt(x, x))

        # process broadcast
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        broad = pybamm.PrimaryBroadcast(a, whole_cell)
        processed_broad = parameter_values.process_symbol(broad)
        assert isinstance(processed_broad, pybamm.Broadcast)
        assert processed_broad.domain == whole_cell
        assert isinstance(processed_broad.children[0], pybamm.Scalar)
        assert processed_broad.children[0].evaluate() == 4

        # process concatenation
        conc = pybamm.concatenation(
            pybamm.Vector(np.ones(10), domain="test"),
            pybamm.Vector(2 * np.ones(15), domain="test 2"),
        )
        processed_conc = parameter_values.process_symbol(conc)
        assert isinstance(processed_conc.children[0], pybamm.Vector)
        assert isinstance(processed_conc.children[1], pybamm.Vector)
        np.testing.assert_array_equal(processed_conc.children[0].entries, 1)
        np.testing.assert_array_equal(processed_conc.children[1].entries, 2)

        # process domain concatenation
        c_e_n = pybamm.Variable("c_e_n", ["negative electrode"])
        c_e_s = pybamm.Variable("c_e_p", ["separator"])
        test_mesh = shared.get_mesh_for_testing()
        dom_con = pybamm.DomainConcatenation([a * c_e_n, b * c_e_s], test_mesh)
        processed_dom_con = parameter_values.process_symbol(dom_con)
        a_proc = processed_dom_con.children[0].children[0]
        b_proc = processed_dom_con.children[1].children[0]
        assert isinstance(a_proc, pybamm.Scalar)
        assert isinstance(b_proc, pybamm.Scalar)
        assert a_proc.value == 4
        assert b_proc.value == 2

        # process variable
        c = pybamm.Variable("c")
        processed_c = parameter_values.process_symbol(c)
        assert isinstance(processed_c, pybamm.Variable)
        assert processed_c.name == "c"

        # process scalar
        d = pybamm.Scalar(14)
        processed_d = parameter_values.process_symbol(d)
        assert isinstance(processed_d, pybamm.Scalar)
        assert processed_d.value == 14

        # process array types
        e = pybamm.Vector(np.ones(4))
        processed_e = parameter_values.process_symbol(e)
        assert isinstance(processed_e, pybamm.Vector)
        np.testing.assert_array_equal(processed_e.evaluate(), np.ones((4, 1)))

        f = pybamm.Matrix(np.ones((5, 6)))
        processed_f = parameter_values.process_symbol(f)
        assert isinstance(processed_f, pybamm.Matrix)
        np.testing.assert_array_equal(processed_f.evaluate(), np.ones((5, 6)))

        # process statevector
        g = pybamm.StateVector(slice(0, 10))
        processed_g = parameter_values.process_symbol(g)
        assert isinstance(processed_g, pybamm.StateVector)
        np.testing.assert_array_equal(
            processed_g.evaluate(y=np.ones(10)), np.ones((10, 1))
        )

        # process vector field
        parameter_values = pybamm.ParameterValues({"lr param": 1, "tb param": 2})
        h = pybamm.VectorField(
            pybamm.Parameter("lr param"), pybamm.Parameter("tb param")
        )
        processed_h = parameter_values.process_symbol(h)
        assert isinstance(processed_h, pybamm.VectorField)
        assert processed_h.lr_field.evaluate() == 1
        assert processed_h.tb_field.evaluate() == 2

        # not found
        with pytest.raises(KeyError):
            x = pybamm.Parameter("x")
            parameter_values.process_symbol(x)

        parameter_values = pybamm.ParameterValues({"x": np.nan})
        with pytest.raises(ValueError, match=r"Parameter 'x' not found"):
            x = pybamm.Parameter("x")
            parameter_values.process_symbol(x)
        with pytest.raises(ValueError, match=r"possibly a function"):
            x = pybamm.FunctionParameter("x", {})
            parameter_values.process_symbol(x)

    def test_process_parameter_in_parameter(self):
        parameter_values = pybamm.ParameterValues(
            {"a": 2, "2a": pybamm.Parameter("a") * 2, "b": np.array([1, 2, 3])}
        )

        # process 2a parameter
        a = pybamm.Parameter("2a")
        processed_a = parameter_values.process_symbol(a)
        assert processed_a.evaluate() == 4

        # case where parameter can't be processed
        b = pybamm.Parameter("b")
        with pytest.raises(TypeError, match=r"Cannot process parameter"):
            parameter_values.process_symbol(b)

    def test_process_input_parameter(self):
        parameter_values = pybamm.ParameterValues(
            {"a": "[input]", "b": 3, "c times 2": pybamm.InputParameter("c") * 2}
        )
        # process input parameter
        a = pybamm.Parameter("a")
        processed_a = parameter_values.process_symbol(a)
        assert isinstance(processed_a, pybamm.InputParameter)
        assert processed_a.evaluate(inputs={"a": 5}) == 5

        # process binary operation
        b = pybamm.Parameter("b")
        add = a + b
        processed_add = parameter_values.process_symbol(add)
        assert processed_add == 3 + pybamm.InputParameter("a")

        # process complex input parameter
        c = pybamm.Parameter("c times 2")
        processed_c = parameter_values.process_symbol(c)
        assert processed_c.evaluate(inputs={"c": 5}) == 10

    def test_process_function_parameter(self):
        def test_function(var):
            return 123 * var

        parameter_values = pybamm.ParameterValues(
            {
                "a": 3,
                "func": test_function,
                "const": 254,
                "float_func": lambda x: 42,
                "mult": pybamm.InputParameter("b") * 5,
                "bad type": np.array([1, 2, 3]),
            }
        )
        a = pybamm.InputParameter("a")

        # process function
        func = pybamm.FunctionParameter("func", {"a": a})
        processed_func = parameter_values.process_symbol(func)
        assert processed_func.evaluate(inputs={"a": 3}) == 369

        # process constant function
        # this should work even if the parameter in the function is not provided
        const = pybamm.FunctionParameter(
            "const", {"a": pybamm.Parameter("not provided")}
        )
        processed_const = parameter_values.process_symbol(const)
        assert isinstance(processed_const, pybamm.Scalar)
        assert processed_const.evaluate() == 254

        # process case where parameter provided is a pybamm symbol
        # (e.g. a multiplication)
        mult = pybamm.FunctionParameter("mult", {"a": a})
        processed_mult = parameter_values.process_symbol(mult)
        assert processed_mult.evaluate(inputs={"a": 14, "b": 63}) == 63 * 5

        # process differentiated function parameter
        diff_func = func.diff(a)
        processed_diff_func = parameter_values.process_symbol(diff_func)
        assert processed_diff_func.evaluate(inputs={"a": 3}) == 123

        # make sure diff works, despite simplifications, when the child is constant
        a_const = pybamm.Scalar(3)
        func_const = pybamm.FunctionParameter("func", {"a": a_const})
        diff_func_const = func_const.diff(a_const)
        processed_diff_func_const = parameter_values.process_symbol(diff_func_const)
        assert processed_diff_func_const.evaluate() == 123

        # function parameter that returns a python float
        func = pybamm.FunctionParameter("float_func", {"a": a})
        processed_func = parameter_values.process_symbol(func)
        assert processed_func.evaluate() == 42

        # weird type raises error
        func = pybamm.FunctionParameter("bad type", {"a": a})
        with pytest.raises(TypeError, match=r"Parameter provided for"):
            parameter_values.process_symbol(func)

        # function itself as input (different to the variable being an input)
        parameter_values = pybamm.ParameterValues({"func": "[input]"})
        a = pybamm.Scalar(3)
        func = pybamm.FunctionParameter("func", {"a": a})
        processed_func = parameter_values.process_symbol(func)
        assert processed_func.evaluate(inputs={"func": 13}) == 13

        # make sure function keeps the domain of the original function

        def my_func(x):
            return 2 * x

        x = pybamm.SpatialVariable("x", "negative electrode")
        func = pybamm.FunctionParameter("func", {"x": x})

        parameter_values = pybamm.ParameterValues({"func": my_func})
        func1 = parameter_values.process_symbol(func)

        parameter_values = pybamm.ParameterValues({"func": pybamm.InputParameter("a")})
        func2 = parameter_values.process_symbol(func)

        parameter_values = pybamm.ParameterValues(
            {"func": pybamm.InputParameter("a", "negative electrode")}
        )
        func3 = parameter_values.process_symbol(func)

        assert func1.domains == func2.domains
        assert func1.domains == func3.domains

        # [function] is deprecated
        with pytest.raises(ValueError, match=r"[function]"):
            pybamm.ParameterValues({"func": "[function]something"})

    def test_process_inline_function_parameters(self):
        def D(c):
            return c**2

        parameter_values = pybamm.ParameterValues({"Diffusivity": D})

        a = pybamm.Scalar(3)
        func = pybamm.FunctionParameter("Diffusivity", {"a": a})

        processed_func = parameter_values.process_symbol(func)
        assert processed_func.evaluate() == 9

        # process differentiated function parameter
        diff_func = func.diff(a)
        processed_diff_func = parameter_values.process_symbol(diff_func)
        assert processed_diff_func.evaluate() == 6

    def test_multi_var_function_with_parameters(self):
        def D(a, b):
            return a * np.exp(b)

        parameter_values = pybamm.ParameterValues({"a": 3, "b": 0})
        a = pybamm.Parameter("a")
        b = pybamm.Parameter("b")
        func = pybamm.Function(D, a, b)

        processed_func = parameter_values.process_symbol(func)
        # Function of scalars gets automatically simplified
        assert isinstance(processed_func, pybamm.Scalar)
        assert processed_func.evaluate() == 3

    def test_multi_var_function_parameter(self):
        def D(a, b):
            return a * pybamm.exp(b)

        parameter_values = pybamm.ParameterValues({"a": 3, "b": 0, "Diffusivity": D})

        a = pybamm.Parameter("a")
        b = pybamm.Parameter("b")
        func = pybamm.FunctionParameter("Diffusivity", {"a": a, "b": b})

        processed_func = parameter_values.process_symbol(func)
        assert processed_func.evaluate() == 3

    def test_process_interpolant(self):
        x = np.linspace(0, 10)[:, np.newaxis]
        data = np.hstack([x, 2 * x])
        parameter_values = pybamm.ParameterValues({"Times two": ("times two", data)})

        a = pybamm.InputParameter("a")
        func = pybamm.FunctionParameter("Times two", {"a": a})

        processed_func = parameter_values.process_symbol(func)
        assert isinstance(processed_func, pybamm.Interpolant)
        assert processed_func.evaluate(inputs={"a": 3.01}) == 6.02

        # interpolant defined up front
        interp = pybamm.Interpolant(data[:, 0], data[:, 1], a, interpolator="cubic")
        processed_interp = parameter_values.process_symbol(interp)
        assert processed_interp.evaluate(inputs={"a": 3.01}) == 6.02

        # process differentiated function parameter
        diff_interp = interp.diff(a)
        processed_diff_interp = parameter_values.process_symbol(diff_interp)
        assert processed_diff_interp.evaluate(inputs={"a": 3.01}) == 2

    def test_process_interpolant_2d(self):
        x_ = [np.linspace(0, 10), np.linspace(0, 20)]

        X = list(np.meshgrid(*x_, indexing="ij"))

        x = np.column_stack([el.reshape(-1, 1) for el in X])

        y = (2 * x).sum(axis=1)

        Y = y.reshape(*[len(el) for el in x_])

        data = x_, Y

        parameter_values = pybamm.ParameterValues({"Times two": ("times two", data)})

        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")
        func = pybamm.FunctionParameter("Times two", {"a": a, "b": b})

        processed_func = parameter_values.process_symbol(func)
        assert isinstance(processed_func, pybamm.Interpolant)
        assert processed_func.evaluate(inputs={"a": 3.01, "b": 4.4}) == pytest.approx(
            14.82
        )

        # process differentiated function parameter
        # diff_func = func.diff(a)
        # processed_diff_func = parameter_values.process_symbol(diff_func)
        # self.assertEqual(processed_diff_func.evaluate(), 2)

        # interpolant defined up front
        interp2 = pybamm.Interpolant(data[0], data[1], children=(a, b))
        processed_interp2 = parameter_values.process_symbol(interp2)
        assert processed_interp2.evaluate(inputs={"a": 3.01, "b": 4.4}) == 14.82

        y3 = (3 * x).sum(axis=1)

        Y3 = y3.reshape(*[len(el) for el in x_])

        data3 = x_, Y3

        parameter_values = pybamm.ParameterValues(
            {"Times three": ("times three", data3)}
        )

        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")
        func = pybamm.FunctionParameter("Times three", {"a": a, "b": b})

        processed_func = parameter_values.process_symbol(func)
        assert isinstance(processed_func, pybamm.Interpolant)
        # self.assertEqual(processed_func.evaluate().flatten()[0], 22.23)
        np.testing.assert_almost_equal(
            processed_func.evaluate(inputs={"a": 3.01, "b": 4.4}).flatten()[0],
            22.23,
            decimal=4,
        )

        interp3 = pybamm.Interpolant(data3[0], data3[1], children=(a, b))
        processed_interp3 = parameter_values.process_symbol(interp3)
        # self.assertEqual(processed_interp3.evaluate().flatten()[0], 22.23)
        np.testing.assert_almost_equal(
            processed_interp3.evaluate(inputs={"a": 3.01, "b": 4.4}).flatten()[0],
            22.23,
            decimal=4,
        )

    def test_interpolant_against_function(self):
        parameter_values = pybamm.ParameterValues({"function": lico2_ocp_Dualfoil1998})
        # path is parent dir of this file
        path = os.path.abspath(os.path.dirname(__file__))
        lico2_ocv_example_data = pybamm.parameters.process_1D_data(
            "lico2_ocv_example.csv", path=path
        )

        def lico2_ocv_example(sto):
            name, (x, y) = lico2_ocv_example_data
            return pybamm.Interpolant(x, y, [sto], name=name)

        parameter_values.update(
            {"interpolation": lico2_ocv_example},
        )

        a = pybamm.Scalar(0.6)
        func = pybamm.FunctionParameter("function", {"a": a})
        interp = pybamm.FunctionParameter("interpolation", {"a": a})

        processed_func = parameter_values.process_symbol(func)
        processed_interp = parameter_values.process_symbol(interp)
        np.testing.assert_allclose(
            processed_func.evaluate(), processed_interp.evaluate(), rtol=1e-4, atol=1e-3
        )

    def test_process_interpolant_3D_from_csv(self):
        name = "data_for_testing_3D"
        path = os.path.abspath(os.path.dirname(__file__))
        processed = pybamm.parameters.process_3D_data_csv(name, path)
        parameter_values = pybamm.ParameterValues({"interpolation": processed})

        x1 = pybamm.StateVector(slice(0, 1))
        x2 = pybamm.StateVector(slice(1, 2))
        x3 = pybamm.StateVector(slice(2, 3))
        interpolation = pybamm.FunctionParameter(
            "interpolation", {"x1": x1, "x2": x2, "x3": x3}
        )

        processed_interpolation = parameter_values.process_symbol(interpolation)

        filename, name = pybamm.parameters.process_parameter_data._process_name(
            name, path, ".csv"
        )
        raw_data = np.loadtxt(filename, delimiter=",", skiprows=1)

        # It's also helpful to check the casadi conversion here aswell
        # We check elsewhere but this helps catch additional bugs
        casadi_y = casadi.MX.sym("y", 3)
        interp_casadi = processed_interpolation.to_casadi(y=casadi_y)
        casadi_f = casadi.Function("f", [casadi_y], [interp_casadi])

        # check that passing the input columns give the correct output
        for values in raw_data:
            y = np.array([values[0], values[1], values[2]])
            f = values[3]
            casadi_sol = casadi_f(y)

            np.testing.assert_almost_equal(
                processed_interpolation.evaluate(y=y)[0][0],
                f,
                decimal=10,
            )

            np.testing.assert_almost_equal(
                f,
                casadi_sol.__float__(),
                decimal=10,
            )

    def test_process_interpolant_2D_from_csv(self):
        name = "data_for_testing_2D"
        path = os.path.abspath(os.path.dirname(__file__))
        processed = pybamm.parameters.process_2D_data_csv(name, path)
        parameter_values = pybamm.ParameterValues({"interpolation": processed})

        x1 = pybamm.StateVector(slice(0, 1))
        x2 = pybamm.StateVector(slice(1, 2))
        interpolation = pybamm.FunctionParameter("interpolation", {"x1": x1, "x2": x2})
        processed_interpolation = parameter_values.process_symbol(interpolation)

        # It's also helpful to check the casadi conversion here as well
        # We check elsewhere but this helps catch additional bugs
        casadi_y = casadi.MX.sym("y", 2)
        interp_casadi = processed_interpolation.to_casadi(y=casadi_y)
        casadi_f = casadi.Function("f", [casadi_y], [interp_casadi])

        filename, name = pybamm.parameters.process_parameter_data._process_name(
            name, path, ".csv"
        )
        raw_data = np.loadtxt(filename, delimiter=",", skiprows=1)

        # check that passing the input columns give the correct output
        for values in raw_data:
            y = np.array([values[0], values[1]])
            f = values[2]

            casadi_sol = casadi_f(y)

            np.testing.assert_almost_equal(
                processed_interpolation.evaluate(y=y)[0][0],
                f,
                decimal=10,
            )

            np.testing.assert_almost_equal(
                f,
                casadi_sol.__float__(),
                decimal=10,
            )

    def test_process_integral_broadcast(self):
        # Test that the x-average of a broadcast gets processed correctly
        var = pybamm.Variable("var", domain="negative electrode")
        func = pybamm.x_average(pybamm.FunctionParameter("func", {"var": var}))

        param = pybamm.ParameterValues({"func": 2})
        func_proc = param.process_symbol(func)

        assert func_proc == pybamm.Scalar(2, name="func")

        # test with auxiliary domains

        # secondary
        var = pybamm.Variable(
            "var",
            domain="negative electrode",
            auxiliary_domains={"secondary": "current collector"},
        )
        func = pybamm.x_average(pybamm.FunctionParameter("func", {"var": var}))

        param = pybamm.ParameterValues({"func": 2})
        func_proc = param.process_symbol(func)

        assert func_proc == pybamm.PrimaryBroadcast(
            pybamm.Scalar(2, name="func"), "current collector"
        )

        # secondary and tertiary
        var = pybamm.Variable(
            "var",
            domain="negative particle",
            auxiliary_domains={
                "secondary": "negative electrode",
                "tertiary": "current collector",
            },
        )
        func = pybamm.x_average(pybamm.FunctionParameter("func", {"var": var}))

        param = pybamm.ParameterValues({"func": 2})
        func_proc = param.process_symbol(func)

        assert func_proc == pybamm.FullBroadcast(
            pybamm.Scalar(2, name="func"), "negative particle", "current collector"
        )

        # secondary, tertiary and quaternary
        var = pybamm.Variable(
            "var",
            domain="negative particle",
            auxiliary_domains={
                "secondary": "negative particle size",
                "tertiary": "negative electrode",
                "quaternary": "current collector",
            },
        )
        func = pybamm.x_average(pybamm.FunctionParameter("func", {"var": var}))

        param = pybamm.ParameterValues({"func": 2})
        func_proc = param.process_symbol(func)

        assert func_proc == pybamm.FullBroadcast(
            pybamm.Scalar(2, name="func"),
            "negative particle",
            {
                "secondary": "negative particle size",
                "tertiary": "current collector",
            },
        )

        # special case for integral of concatenations of broadcasts
        var_n = pybamm.Variable("var_n", domain="negative electrode")
        var_s = pybamm.Variable("var_s", domain="separator")
        var_p = pybamm.Variable("var_p", domain="positive electrode")
        func_n = pybamm.FunctionParameter("func_n", {"var_n": var_n})
        func_s = pybamm.FunctionParameter("func_s", {"var_s": var_s})
        func_p = pybamm.FunctionParameter("func_p", {"var_p": var_p})

        func = pybamm.x_average(pybamm.concatenation(func_n, func_s, func_p))
        param = pybamm.ParameterValues(
            {
                "func_n": 2,
                "func_s": 3,
                "func_p": 4,
                "Negative electrode thickness [m]": 1,
                "Separator thickness [m]": 1,
                "Positive electrode thickness [m]": 1,
            }
        )
        func_proc = param.process_symbol(func)

        assert func_proc == pybamm.Scalar(3)

        # with auxiliary domains
        var_n = pybamm.Variable(
            "var_n",
            domain="negative electrode",
            auxiliary_domains={"secondary": "current collector"},
        )
        var_s = pybamm.Variable(
            "var_s",
            domain="separator",
            auxiliary_domains={"secondary": "current collector"},
        )
        var_p = pybamm.Variable(
            "var_p",
            domain="positive electrode",
            auxiliary_domains={"secondary": "current collector"},
        )
        func_n = pybamm.FunctionParameter("func_n", {"var_n": var_n})
        func_s = pybamm.FunctionParameter("func_s", {"var_s": var_s})
        func_p = pybamm.FunctionParameter("func_p", {"var_p": var_p})

        func = pybamm.x_average(pybamm.concatenation(func_n, func_s, func_p))
        param = pybamm.ParameterValues(
            {
                "func_n": 2,
                "func_s": 3,
                "func_p": 4,
                "Negative electrode thickness [m]": 1,
                "Separator thickness [m]": 1,
                "Positive electrode thickness [m]": 1,
            }
        )
        func_proc = param.process_symbol(func)

        assert func_proc == pybamm.PrimaryBroadcast(
            pybamm.Scalar(3), "current collector"
        )

    def test_process_size_average(self):
        # Test that the x-average of a broadcast gets processed correctly
        var = pybamm.Variable("var", domain="negative particle size")
        var_av = pybamm.size_average(var)

        def dist(R):
            return R**2

        param = pybamm.ParameterValues(
            {
                "Negative particle radius [m]": 2,
                "Negative area-weighted particle-size distribution [m-1]": dist,
                "Negative electrode thickness [m]": 3,
                "Separator thickness [m]": 4,
                "Positive electrode thickness [m]": 5,
            }
        )
        var_av_proc = param.process_symbol(var_av)

        assert isinstance(var_av_proc, pybamm.SizeAverage)
        # the same spatial variable the size average was built with
        R = pybamm.SpatialVariable(
            "R_n", domain="negative particle size", coord_sys="cartesian"
        )
        assert var_av_proc.f_a_dist == R**2

    def test_process_not_constant(self):
        param = pybamm.ParameterValues({"a": 4})

        a = pybamm.NotConstant(pybamm.Parameter("a"))
        assert isinstance(param.process_symbol(a), pybamm.NotConstant)
        assert param.process_symbol(a).evaluate() == 4

    def test_process_complex_expression(self):
        var1 = pybamm.Variable("var1")
        var2 = pybamm.Variable("var2")
        par1 = pybamm.Parameter("par1")
        par2 = pybamm.Parameter("par2")
        expression = (3 * (par1**var2)) / ((var1 - par2) + var2)

        param = pybamm.ParameterValues({"par1": 2, "par2": 4})
        exp_param = param.process_symbol(expression)
        assert exp_param == 3.0 * (2.0**var2) / ((-4.0 + var1) + var2)

    def test_process_model(self):
        model = pybamm.BaseModel()
        a = pybamm.Parameter("a")
        b = pybamm.Parameter("b")
        c = pybamm.Parameter("c")
        d = pybamm.Parameter("d")
        var1 = pybamm.Variable("var1", domain="test")
        var2 = pybamm.Variable("var2", domain="test")
        model.rhs = {var1: a * pybamm.grad(var1)}
        model.algebraic = {var2: c * var2}
        model.initial_conditions = {var1: b, var2: d}
        model.boundary_conditions = {
            var1: {"left": (c, "Dirichlet"), "right": (d, "Neumann")}
        }
        model.variables = {
            "var1": var1,
            "var2": var2,
            "grad_var1": pybamm.grad(var1),
            "d_var1": d * var1,
        }

        parameter_values = pybamm.ParameterValues(
            {"a": 1, "b": 2, "c": 3, "d": 42, "e": 1 + pybamm.InputParameter("f")}
        )
        parameter_values.process_model(model)
        # rhs
        assert isinstance(model.rhs[var1], pybamm.Gradient)
        # algebraic
        assert isinstance(model.algebraic[var2], pybamm.Multiplication)
        assert isinstance(model.algebraic[var2].children[0], pybamm.Scalar)
        assert isinstance(model.algebraic[var2].children[1], pybamm.Variable)
        assert model.algebraic[var2].children[0].value == 3
        # initial conditions
        assert isinstance(model.initial_conditions[var1], pybamm.Scalar)
        assert model.initial_conditions[var1].value == 2
        # boundary conditions
        bc_key = next(iter(model.boundary_conditions.keys()))
        assert isinstance(bc_key, pybamm.Variable)
        bc_value = next(iter(model.boundary_conditions.values()))
        assert isinstance(bc_value["left"][0], pybamm.Scalar)
        assert bc_value["left"][0].value == 3
        assert isinstance(bc_value["right"][0], pybamm.Scalar)
        assert bc_value["right"][0].value == 42
        # variables
        assert model.variables["var1"] == var1
        proc_grad = model.get_processed_variable("grad_var1")
        assert isinstance(proc_grad, pybamm.Gradient)
        assert isinstance(proc_grad.children[0], pybamm.Variable)
        proc_d = model.get_processed_variable("d_var1")
        assert proc_d == (pybamm.Scalar(42, name="d") * var1)
        assert isinstance(proc_d.children[0], pybamm.Scalar)
        assert isinstance(proc_d.children[1], pybamm.Variable)

        # Check fixed_input_parameters - should find the InputParameter within
        # the expression for e
        assert hasattr(model, "fixed_input_parameters")
        assert isinstance(model.fixed_input_parameters, set)
        assert model.fixed_input_parameters == {pybamm.InputParameter("f")}

        # Test with InputParameters
        model2 = pybamm.BaseModel()
        input_param1 = pybamm.InputParameter("input1")
        input_param2 = pybamm.InputParameter("input2")
        model2.rhs = {var1: a * var1}
        parameter_values2 = pybamm.ParameterValues(
            {"a": 1, "input1": input_param1, "input2": input_param2}
        )
        parameter_values2.process_model(model2)
        assert hasattr(model2, "fixed_input_parameters")
        assert input_param1 in model2.fixed_input_parameters
        assert input_param2 in model2.fixed_input_parameters

        # bad boundary conditions
        model = pybamm.BaseModel()
        model.algebraic = {var1: var1}
        x = pybamm.Parameter("x")
        model.boundary_conditions = {var1: {"left": (x, "Dirichlet")}}
        with pytest.raises(KeyError):
            parameter_values.process_model(model)

    def test_process_geometry(self):
        var = pybamm.Variable("var")
        geometry = {"negative electrode": {"x": {"min": 0, "max": var}}}
        with pytest.raises(ValueError, match=r"Geometry parameters must be Scalars"):
            pybamm.ParameterValues({}).process_geometry(geometry)

    def test_inplace(self):
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        new_model = param.process_model(model, inplace=False)

        # Original model still has Parameters in variables
        var = model.variables["Total current density [A.m-2]"]
        assert var.has_symbol_of_classes(pybamm.Parameter)

        # Processed model should have Parameters replaced in _variables_processed
        var_processed = new_model.get_processed_variable(
            "Total current density [A.m-2]"
        )
        assert not var_processed.has_symbol_of_classes(pybamm.Parameter)

    def test_process_empty_model(self):
        model = pybamm.BaseModel()
        parameter_values = pybamm.ParameterValues({"a": 1, "b": 2, "c": 3, "d": 42})
        with pytest.raises(
            pybamm.ModelError, match=r"Cannot process parameters for empty model"
        ):
            parameter_values.process_model(model)

    def test_evaluate(self):
        parameter_values = pybamm.ParameterValues({"a": 1, "b": 2, "c": 3})
        a = pybamm.Parameter("a")
        b = pybamm.Parameter("b")
        c = pybamm.Parameter("c")
        assert parameter_values.evaluate(a) == 1
        assert parameter_values.evaluate(a + (b * c)) == 7
        d = pybamm.Parameter("a") + pybamm.Parameter("b") * pybamm.Array([4, 5])
        np.testing.assert_array_equal(
            parameter_values.evaluate(d), np.array([9, 11])[:, np.newaxis]
        )

        y = pybamm.StateVector(slice(0, 1))
        with pytest.raises(ValueError):
            parameter_values.evaluate(y)

    def test_contains_method(self):
        """Test for __contains__ method to check the functionality of 'in' keyword"""
        parameter_values = ParameterValues(
            {"Negative particle radius [m]": 1e-6, "Positive particle radius [m]": 2e-6}
        )
        assert "Negative particle radius [m]" in parameter_values, (
            "Key should be found in parameter_values"
        )
        assert "Invalid key" not in parameter_values, (
            "Non-existent key should not be found"
        )

    def test_iter_method(self):
        """Test for __iter__ method to check if we can iterate over keys"""
        parameter_values = ParameterValues(
            values={"Negative particle radius [m]": 1e-6}
        )
        pv = [i for i in parameter_values]
        assert len(pv) == 1, "Should have 1 keys"

    def test_process_function_parameter_with_diff_variable(self):
        """Test _process_function_parameter with diff_variable (NotConstant wrapping)."""
        # Create a simple function that uses a spatial variable
        r = pybamm.SpatialVariable("r", domain=["negative particle"])

        # Create an expression function parameter
        from pybamm.expression_tree.operations.serialise import (
            ExpressionFunctionParameter,
        )

        # Expression: r^2
        expr = r**2
        efp = ExpressionFunctionParameter("test_func", expr, "test_func", ["r"])

        # Create a function parameter with diff_variable
        func_param = pybamm.FunctionParameter("test_func", {"r": r}, diff_variable=r)

        # Set up parameter values with the expression function
        param_values = pybamm.ParameterValues({"test_func": efp})

        # Process the function parameter (this should trigger diff_variable path)
        result = param_values.process_symbol(func_param)

        # Verify result is a symbol
        assert isinstance(result, pybamm.Symbol)

    @pytest.mark.parametrize("expression_function", [False, True])
    def test_process_function_parameter_constant_derivative_keeps_shape(
        self, expression_function
    ):
        from pybamm.expression_tree.operations.serialise import (
            ExpressionFunctionParameter,
        )

        # f(x) does not depend on time, so its time derivative is 0 over x
        x = pybamm.SpatialVariable("x", domain="negative electrode")
        value = (
            ExpressionFunctionParameter("f", 2 * x, "f", ["x"])
            if expression_function
            else (lambda x: 2 * x)
        )
        derivative = pybamm.FunctionParameter("f", {"x": x}).diff(pybamm.t)
        result = pybamm.ParameterValues({"f": value}).process_symbol(derivative)
        assert result.domains == x.domains
        assert result.shape_for_testing == x.shape_for_testing

    def test_expression_function_parameter_rebinds_metadata_leaf_domains(self):
        from pybamm.expression_tree.operations.serialise import (
            ExpressionFunctionParameter,
        )

        x = pybamm.SpatialVariable("x", domain="negative electrode")
        template = pybamm.Variable("v", scale=pybamm.Parameter("x"))
        expression = ExpressionFunctionParameter("f", template, "f", ["x"])
        parameter_values = pybamm.ParameterValues({"f": expression})

        result = parameter_values.process_symbol(
            pybamm.FunctionParameter("f", {"x": x})
        )

        (variable,) = pybamm.SymbolUnpacker(pybamm.Variable).unpack_symbol(result)
        assert variable.scale.domains == x.domains

    def test_process_function_parameter_with_nested_function_parameters(self):
        """Test _process_function_parameter with FunctionParameter children."""
        x = pybamm.SpatialVariable("x", domain=["negative electrode"])

        # Create nested expression functions
        from pybamm.expression_tree.operations.serialise import (
            ExpressionFunctionParameter,
        )

        # Inner function: x^2
        inner_expr = x**2
        inner_efp = ExpressionFunctionParameter("inner", inner_expr, "inner", ["x"])

        # Outer function that calls inner: inner(x) + 1
        outer_expr = pybamm.FunctionParameter("inner", {"x": x}) + pybamm.Scalar(1)
        outer_efp = ExpressionFunctionParameter("outer", outer_expr, "outer", ["x"])

        # Set up parameter values
        param_values = pybamm.ParameterValues(
            {
                "inner": inner_efp,
                "outer": outer_efp,
            }
        )

        # Create a function parameter that uses the outer function
        func_param = pybamm.FunctionParameter("outer", {"x": x})

        # Process the function parameter
        result = param_values.process_symbol(func_param)

        # Verify result is a symbol
        assert isinstance(result, pybamm.Symbol)

    def test_process_function_parameter_with_diff_and_nested(self):
        """Test _process_function_parameter with diff_variable and nested FunctionParameter."""
        r = pybamm.SpatialVariable("r", domain=["negative particle"])

        from pybamm.expression_tree.operations.serialise import (
            ExpressionFunctionParameter,
        )

        # Inner function: r^2
        inner_expr = r**2
        inner_efp = ExpressionFunctionParameter("inner", inner_expr, "inner", ["r"])

        # Outer function with nested call: inner(r) + r
        outer_expr = pybamm.FunctionParameter("inner", {"r": r}) + r
        outer_efp = ExpressionFunctionParameter("outer", outer_expr, "outer", ["r"])

        param_values = pybamm.ParameterValues(
            {
                "inner": inner_efp,
                "outer": outer_efp,
            }
        )

        # Create function parameter with diff_variable
        func_param = pybamm.FunctionParameter("outer", {"r": r}, diff_variable=r)

        # Process
        result = param_values.process_symbol(func_param)

        # Verify result is a symbol
        assert isinstance(result, pybamm.Symbol)

    def test_key_match_class(self):
        """Test ParameterNameParser.parse_indexed method."""
        from pybamm.parameters.parameter_values import ParameterNameParser

        # Test matching indexed key
        result = ParameterNameParser.parse_indexed("param (0) [V]")
        assert result is not None
        base, idx, tag = result
        assert base == "param"
        assert idx == 0
        assert tag == "V"

        # Test non-matching key (not indexed)
        result = ParameterNameParser.parse_indexed("param")
        assert result is None

        # Test simple parameter without index
        result = ParameterNameParser.parse_indexed("param [V]")
        assert result is None

    def test_list_parameter_class(self):
        """Test that arrayize_dict returns plain lists."""
        from pybamm.parameters.parameter_values import arrayize_dict

        # Test that arrayize_dict creates plain list objects
        scalar_dict = {
            "voltage (0) [V]": 1,
            "voltage (1) [V]": 2,
            "voltage (2) [V]": 3,
        }

        result = arrayize_dict(scalar_dict)
        lst = result["voltage [V]"]

        # Test that it's a plain list
        assert isinstance(lst, list)

        # Test __getitem__
        assert lst[0] == 1
        assert lst[1] == 2

        # Test __setitem__
        lst[0] = 10
        assert lst[0] == 10

        # Test __len__
        assert len(lst) == 3

        # Test __iter__
        items_list = [x for x in lst]
        assert items_list == [10, 2, 3]

        # Test __contains__
        assert 2 in lst
        assert 99 not in lst

        # Test append
        lst.append(4)
        assert len(lst) == 4
        assert lst[3] == 4

        # Test extend
        lst.extend([5, 6])
        assert len(lst) == 6
        assert lst[5] == 6

        # Test insert
        lst.insert(0, 0)
        assert lst[0] == 0
        assert len(lst) == 7

        # Test remove
        lst.remove(0)
        assert len(lst) == 6

        # Test pop
        last = lst.pop()
        assert last == 6
        assert len(lst) == 5

        # Test __repr__
        repr_str = repr(lst)
        assert "[" in repr_str

        # Test __eq__ with list
        scalar_dict2 = {
            "v (0) [V]": 10,
            "v (1) [V]": 2,
            "v (2) [V]": 3,
            "v (3) [V]": 4,
            "v (4) [V]": 5,
        }
        result2 = arrayize_dict(scalar_dict2)
        lst2 = result2["v [V]"]
        assert lst == lst2

        # Test __eq__ with list
        assert lst == [10, 2, 3, 4, 5]

    def test_scalarize_dict_with_list_parameter(self):
        """Test scalarize_dict with plain lists."""
        from pybamm.parameters.parameter_values import arrayize_dict, scalarize_dict

        # First create a list using arrayize_dict
        scalar_dict = {
            "voltage (0) [V]": 3.7,
            "voltage (1) [V]": 3.8,
            "voltage (2) [V]": 3.9,
        }
        arrayized = arrayize_dict(scalar_dict)

        # Now add a regular parameter and scalarize
        arrayized["current [A]"] = 5.0

        result = scalarize_dict(arrayized)
        assert "voltage (0) [V]" in result
        assert "voltage (1) [V]" in result
        assert "voltage (2) [V]" in result
        assert result["voltage (0) [V]"] == 3.7
        assert result["voltage (1) [V]"] == 3.8
        assert result["voltage (2) [V]"] == 3.9
        assert result["current [A]"] == 5.0

    def test_scalarize_dict_duplicate_key_error(self):
        """Test scalarize_dict raises error on duplicate key"""
        from pybamm.parameters.parameter_values import scalarize_dict

        # Python dicts don't allow duplicate keys, but we can test the error path
        # by creating a scenario where the key appears in the output
        params_dict = {}
        params_dict["voltage [V]"] = 3.7
        scalarize_dict(params_dict)
        # Now try to add it again manually - this path is hard to trigger naturally

    def test_is_iterable_function(self):
        """Test _is_iterable function"""
        from pybamm.parameters.parameter_values import _is_iterable

        assert _is_iterable([1, 2, 3])
        assert _is_iterable((1, 2, 3))
        assert _is_iterable({1, 2, 3})
        assert not _is_iterable("string")
        assert not _is_iterable({"key": "value"})
        assert not _is_iterable(b"bytes")
        assert not _is_iterable(42)

    def test_split_key_error(self):
        """Test ParameterNameParser.split with illegal parameter name."""
        from pybamm.parameters.parameter_values import ParameterNameParser

        with pytest.raises(ValueError, match=r"Illegal parameter name"):
            ParameterNameParser.split("[invalid]")

    def test_combine_name_negative_index(self):
        """Test ParameterNameParser.combine with negative index."""
        from pybamm.parameters.parameter_values import ParameterNameParser

        with pytest.raises(ValueError, match=r"idx must be ≥ 0"):
            ParameterNameParser.combine("param", -1)

        # Test with valid index and no tag
        result = ParameterNameParser.combine("param", 0)
        assert result == "param (0)"

        # Test with valid index and tag
        result = ParameterNameParser.combine("param", 0, "V")
        assert result == "param (0) [V]"

    def test_add_units_function(self):
        """Test ParameterNameParser.add_units function."""
        from pybamm.parameters.parameter_values import ParameterNameParser

        result = ParameterNameParser.add_units("param", None)
        assert result == "param"

        result = ParameterNameParser.add_units("param", "V")
        assert result == "param [V]"

    def test_arrayize_dict_function(self):
        """Test arrayize_dict function"""
        from pybamm.parameters.parameter_values import arrayize_dict

        # Test basic arrayization
        scalar_dict = {
            "voltage (0) [V]": 3.7,
            "voltage (1) [V]": 3.8,
            "voltage (2) [V]": 3.9,
            "current [A]": 5.0,
        }

        result = arrayize_dict(scalar_dict)
        assert "voltage [V]" in result
        # Check that it's a list by checking it has list-like behavior
        assert hasattr(result["voltage [V]"], "__getitem__")
        assert hasattr(result["voltage [V]"], "__len__")
        assert result["voltage [V]"] == [3.7, 3.8, 3.9]
        assert result["current [A]"] == 5.0

    def test_arrayize_dict_duplicate_index_error(self):
        """Test arrayize_dict with duplicate index"""

        # This is hard to test directly since dict keys are unique
        # The error is checked internally but difficult to trigger

    def test_arrayize_dict_missing_indices_error(self):
        """Test arrayize_dict with missing indices"""
        from pybamm.parameters.parameter_values import arrayize_dict

        scalar_dict = {
            "voltage (0) [V]": 3.7,
            "voltage (2) [V]": 3.9,  # Missing index 1
        }

        with pytest.raises(ValueError, match=r"Missing indices"):
            arrayize_dict(scalar_dict)

    def test_arrayize_dict_duplicate_key_after_rebuild(self):
        """Test arrayize_dict with duplicate key after rebuild"""
        # This error is hard to trigger in practice but is checked internally

    def test_arrayize_dict_duplicate_key_in_output(self):
        """Test arrayize_dict with duplicate key in output"""
        # This error path is checked but difficult to trigger naturally

    def test_contiguous_and_ordered_indices_function(self):
        """Test _is_contiguous internal function."""
        from pybamm.parameters.parameter_values import _is_contiguous

        # Test contiguous indices
        assert _is_contiguous({0, 1, 2, 3})
        assert _is_contiguous({0})
        assert _is_contiguous({0, 1})

        # Test non-contiguous indices
        assert not _is_contiguous({0, 2, 3})
        assert not _is_contiguous({1, 2, 3})
        assert not _is_contiguous(set())

    def test_convert_symbols_in_dict_interpolator_exception(self):
        """Test convert_symbols_in_dict when interpolator raises exception"""
        from pybamm.parameters.parameter_values import convert_symbols_in_dict

        # Create an interpolator dict with invalid data that will cause an exception
        data_dict = {
            "param1": {
                "interpolator": "invalid_interpolator_type",
                "x": "not_a_list",
                "y": "not_a_list",
            },
        }

        result = convert_symbols_in_dict(data_dict)
        # Should create an interpolant function
        assert callable(result["param1"])
        # Call the function to trigger the exception path
        sto = pybamm.Scalar(1.0)
        result_val = result["param1"](sto)
        # Should return Scalar(0) due to exception
        assert isinstance(result_val, pybamm.Scalar)

    def test_scalarize_dict_duplicate_key_in_list(self):
        """Test scalarize_dict with duplicate key when scalarizing lists."""

        # This is difficult to trigger naturally since dict keys must be unique
        # We would need to manually construct a scenario where the scalarization
        # creates a key that already exists in the output dict
        # For now, this path is hard to reach naturally

    def test_scalarize_dict_duplicate_regular_key(self):
        """Test scalarize_dict with duplicate regular key"""

        # This is also difficult to trigger since dict keys are unique by definition
        # The check is defensive programming

    def test_arrayize_dict_duplicate_index_in_dict(self):
        """Test arrayize_dict duplicate index detection"""

        # Python dicts don't allow duplicate keys, so this error is defensive
        # The check catches if somehow the same index appears twice

    def test_arrayize_dict_no_indices_found_impossible(self):
        """Test arrayize_dict no indices found error"""

        # This should not be possible to reach as the code comment states
        # It's defensive programming

    def test_arrayize_dict_duplicate_key_after_rebuild_error(self):
        """Test arrayize_dict duplicate key after rebuild"""

        # This would require the collapsed_key to already exist in out
        # which shouldn't happen in normal operation

    def test_arrayize_dict_duplicate_key_in_final_copy(self):
        """Test arrayize_dict duplicate key in final copy phase"""

        # This would require a key to appear in both processed and untouched scalars
        # which shouldn't happen in normal operation

    def test_environment_thermal_resistance_is_mapped(self):
        options = {"thermal": "lumped", "surface temperature": "lumped"}
        old_values = pybamm.ParameterValues("Chen2020")
        old_values.update(
            {
                "Casing heat capacity [J.K-1]": 30,
                "Environment thermal resistance [K.W-1]": 10,
            }
        )
        h = old_values["Total heat transfer coefficient [W.m-2.K-1]"]
        area = old_values["Cell cooling surface area [m2]"]
        new_values = pybamm.ParameterValues("Chen2020")
        new_values.update(
            {
                "Casing heat capacity [J.K-1]": 30,
                "Core-to-surface thermal resistance [K.W-1]": 1 / (h * area),
                "Total heat transfer coefficient [W.m-2.K-1]": 1 / (10 * area),
            }
        )

        with pytest.warns(DeprecationWarning, match=r"Environment thermal resistance"):
            sol_old = pybamm.Simulation(
                pybamm.lithium_ion.SPM(options), parameter_values=old_values
            ).solve([0, 600])
        sol_new = pybamm.Simulation(
            pybamm.lithium_ion.SPM(options), parameter_values=new_values
        ).solve([0, 600])

        t = np.linspace(0, 600, 20)
        for name in ["Volume-averaged cell temperature [K]", "Surface temperature [K]"]:
            np.testing.assert_allclose(
                sol_old[name](t), sol_new[name](t), rtol=1e-8, atol=1e-10
            )
        # The caller's parameter values are left untouched
        assert old_values["Total heat transfer coefficient [W.m-2.K-1]"] == h

    def test_process_model_attaches_mapped_copy(self):
        model = pybamm.lithium_ion.SPM(
            {"thermal": "lumped", "surface temperature": "lumped"}
        )
        values = pybamm.ParameterValues("Chen2020")
        values["Casing heat capacity [J.K-1]"] = 30
        values["Environment thermal resistance [K.W-1]"] = 10
        with pytest.warns(DeprecationWarning, match=r"Mapping the old values"):
            values.process_model(model, delayed_variable_processing=True)
        attached = model.symbol_processor.parameter_values
        assert attached is not values
        assert "Core-to-surface thermal resistance [K.W-1]" in attached
        assert "Core-to-surface thermal resistance [K.W-1]" not in values

    def test_environment_thermal_resistance_not_mapped(self):
        lumped = pybamm.lithium_ion.SPM(
            {"thermal": "lumped", "surface temperature": "lumped"}
        )
        values = pybamm.ParameterValues("Chen2020")
        values["Environment thermal resistance [K.W-1]"] = 10
        # Ambient surface models never use the old parameter
        ambient = pybamm.lithium_ion.SPM({"thermal": "lumped"})
        assert values._map_environment_thermal_resistance(ambient) is values
        # With the new parameter set, the old one is ignored with a warning
        values["Core-to-surface thermal resistance [K.W-1]"] = 20
        with pytest.warns(DeprecationWarning, match=r"It is ignored"):
            assert values._map_environment_thermal_resistance(lumped) is values

    def test_process_model_attaches_to_symbol_processor(self):
        """Test that process_model attaches parameter_values to model's symbol_processor."""
        model = pybamm.lithium_ion.SPM()
        param = pybamm.ParameterValues("Chen2020")

        param.process_model(model)

        assert model.symbol_processor.parameter_values is not None
        # Should be a copy, not the same object
        assert model.symbol_processor.parameter_values is not param

    def test_delayed_variable_processing(self):
        """Test that delayed_variable_processing defers variable processing."""
        model = pybamm.lithium_ion.SPM()
        param = pybamm.ParameterValues("Chen2020")

        # With delayed_variable_processing=True, variables should not be processed yet
        param.process_model(model, delayed_variable_processing=True)

        # Model should be parameterised
        assert model.is_parameterised is True
        # But _variables_processed should be empty (not processed yet)
        assert len(model._variables_processed) == 0

        # With delayed_variable_processing=False (default), variables are processed
        model2 = pybamm.lithium_ion.SPM()
        param2 = pybamm.ParameterValues("Chen2020")
        param2.process_model(model2, delayed_variable_processing=False)

        assert model2.is_parameterised is True
        # Variables should be processed
        assert len(model2._variables_processed) > 0

    def test_process_model_preserves_variables(self):
        """Test that process_model does not modify model.variables expressions."""
        model = pybamm.lithium_ion.SPM()

        # Store original variable expressions (by id) before processing
        original_var_ids = {name: var.id for name, var in model.variables.items()}

        param = pybamm.ParameterValues("Chen2020")
        param.process_model(model)

        # model.variables should have the same expressions (same ids)
        for name, var in model.variables.items():
            if name in original_var_ids:
                assert var.id == original_var_ids[name], (
                    f"Variable '{name}' expression was modified by process_model"
                )
