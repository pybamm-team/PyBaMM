#
# Tests for the lithium-ion SPMe model
#
import itertools

import numpy as np
import pytest

import pybamm
from tests import BaseUnitTestLithiumIon


class TestSPMe(BaseUnitTestLithiumIon):
    def setup_method(self):
        self.model = pybamm.lithium_ion.SPMe

    def test_electrolyte_options(self):
        options = {"electrolyte conductivity": "full"}
        with pytest.raises(pybamm.OptionError, match=r"electrolyte conductivity"):
            pybamm.lithium_ion.SPMe(options)

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"surface form": "algebraic"},
            {"surface form": "differential"},
            {"working electrode": "positive"},
            {"thermal": "x-full"},
        ],
    )
    def test_electrolyte_potential_definition(self, options):
        # the potential should satisfy the MacInnes equation with the SPMe current,
        # using the local (not x-averaged) electrolyte concentration
        model = pybamm.lithium_ion.SPMe(options)
        param = model.param
        variables = model.variables
        x_edge = {
            "negative": pybamm.standard_spatial_vars.x_n_edge,
            "positive": pybamm.standard_spatial_vars.x_p_edge,
        }
        i_cc = variables["Current collector current density [A.m-2]"]
        i_e_edge = {
            "negative": i_cc * x_edge["negative"] / param.n.L,
            "separator": pybamm.PrimaryBroadcastToEdges(i_cc, "separator"),
            "positive": i_cc * (param.L_x - x_edge["positive"]) / param.p.L,
        }
        domains = [domain.split()[0] for domain in model.options.whole_cell_domains]
        for domain in domains:
            Domain = domain.capitalize()
            c_e = variables[f"{Domain} electrolyte concentration [mol.m-3]"]
            phi_e = variables[f"{Domain} electrolyte potential [V]"]
            tol = pybamm.settings.tolerances["macinnes__c_e"]
            log_c_e = pybamm.log(pybamm.maximum(c_e, tol))
            tor = variables[f"{Domain} electrolyte transport efficiency"]
            T_name = Domain if domain == "separator" else f"{Domain} electrode"
            T = variables[f"{T_name} temperature [K]"]
            model.variables[f"{Domain} MacInnes residual [A.m-2]"] = i_e_edge[
                domain
            ] - param.kappa_e(c_e, T) * tor * (
                param.chi(c_e, T) * (param.R * T / param.F) * pybamm.grad(log_c_e)
                - pybamm.grad(phi_e)
            )
        for left, right in itertools.pairwise(domains):
            model.variables[f"{left}-{right} potential jump [V]"] = (
                pybamm.boundary_value(
                    variables[f"{right.capitalize()} electrolyte potential [V]"],
                    "left",
                )
                - pybamm.boundary_value(
                    variables[f"{left.capitalize()} electrolyte potential [V]"],
                    "right",
                )
            )

        # a concentration-dependent thermodynamic factor and transference number
        parameter_values = model.default_parameter_values
        parameter_values.update(
            {
                "Thermodynamic factor": lambda c_e, T: 1 + c_e / 2000,
                "Cation transference number": lambda c_e, T: 0.2 + c_e / 10000,
            }
        )
        sim = pybamm.Simulation(model, parameter_values=parameter_values, C_rate=2)
        solution = sim.solve([0, 600])

        i_app = solution["Current collector current density [A.m-2]"](600)
        for domain in domains:
            # the edges on the domain boundaries take the boundary conditions
            residual = solution[f"{domain.capitalize()} MacInnes residual [A.m-2]"]
            np.testing.assert_allclose(
                residual.entries[1:-1] / i_app, 0, atol=1e-8, rtol=0
            )
        for left, right in itertools.pairwise(domains):
            jump = solution[f"{left}-{right} potential jump [V]"]
            np.testing.assert_allclose(jump(solution.t), 0, atol=1e-4, rtol=0)

        # the split of the overpotential must add up
        t = solution.t
        np.testing.assert_allclose(
            solution["X-averaged concentration overpotential [V]"](t)
            + solution["X-averaged electrolyte ohmic losses [V]"](t),
            solution["X-averaged electrolyte overpotential [V]"](t),
            rtol=1e-6,
            atol=1e-9,
        )

    @pytest.mark.parametrize(
        ("options", "parameter_set"),
        [
            ({"surface form": "algebraic"}, None),
            ({"surface form": "differential"}, None),
            (
                {
                    "open-circuit potential": "MSMR",
                    "particle": "MSMR",
                    "number of MSMR reactions": ("6", "4"),
                    "intercalation kinetics": "MSMR",
                    "surface form": "algebraic",
                },
                "MSMR_Example",
            ),
        ],
    )
    def test_surface_form_reaction_is_uniform(self, options, parameter_set):
        model = pybamm.lithium_ion.SPMe(options)
        parameter_values = (
            pybamm.ParameterValues(parameter_set)
            if parameter_set
            else model.default_parameter_values
        )
        sim = pybamm.Simulation(model, parameter_values=parameter_values, C_rate=2)
        solution = sim.solve([0, 600])
        t = 600
        x_n = sim.mesh["negative electrode"].nodes

        a_j = solution[
            "Negative electrode volumetric interfacial current density [A.m-3]"
        ](t, x=x_n)
        i_cc = solution["Current collector current density [A.m-2]"](t)
        L_n = parameter_values["Negative electrode thickness [m]"]
        np.testing.assert_allclose(a_j, a_j[0], rtol=1e-12)
        # loose enough for the default solver tolerances and the double layer
        np.testing.assert_allclose(a_j, i_cc / L_n, rtol=1e-3)

    def test_surface_form_c_e_av_is_variable(self):
        for surf in ["algebraic", "differential"]:
            model = pybamm.lithium_ion.SPMe(
                {"particle phases": ("2", "1"), "surface form": surf}
            )
            c_e_av = model.variables["X-averaged electrolyte concentration [mol.m-3]"]
            assert isinstance(c_e_av, pybamm.Variable)

    def test_no_surface_form_c_e_av_is_expression(self):
        model = pybamm.lithium_ion.SPMe()
        c_e_av = model.variables["X-averaged electrolyte concentration [mol.m-3]"]
        assert not isinstance(c_e_av, pybamm.Variable)

    def test_c_e_av_at_rest_equals_initial_concentration(self):
        for surf in ["false", "algebraic", "differential"]:
            model = pybamm.lithium_ion.SPMe({"surface form": surf})
            parameter_values = model.default_parameter_values
            parameter_values["Current function [A]"] = 0
            sim = pybamm.Simulation(model, parameter_values=parameter_values)
            solution = sim.solve([0, 10])
            c_e_av = solution["X-averaged electrolyte concentration [mol.m-3]"]
            np.testing.assert_allclose(
                c_e_av(solution.t),
                parameter_values["Initial concentration in electrolyte [mol.m-3]"],
                rtol=1e-8,
            )

    @pytest.mark.parametrize("surface_form", ["algebraic", "differential"])
    def test_surface_form_initial_conditions_consistent_at_rest(self, surface_form):
        model = pybamm.lithium_ion.SPMe({"surface form": surface_form})
        parameter_values = model.default_parameter_values
        parameter_values["Current function [A]"] = 0
        sim = pybamm.Simulation(model, parameter_values=parameter_values)
        solution = sim.solve([0, 10])
        y_guess = sim.built_model.concatenated_initial_conditions.evaluate(0)
        np.testing.assert_allclose(
            solution.all_ys[0][:, 0], y_guess.ravel(), rtol=1e-6, atol=1e-8
        )

    def test_surface_form_potential_drop_variable(self):
        for surf in ["algebraic", "differential"]:
            model = pybamm.lithium_ion.SPMe(
                {"particle phases": ("2", "1"), "surface form": surf}
            )
            key = "X-averaged negative electrolyte potential drop [V]"
            assert key in model.variables
            assert isinstance(model.variables[key], pybamm.Variable)

    def test_surface_form_phi_e_p_av_is_variable(self):
        for surf in ["algebraic", "differential"]:
            model = pybamm.lithium_ion.SPMe(
                {"particle phases": ("2", "1"), "surface form": surf}
            )
            key = "X-averaged positive electrolyte potential [V]"
            assert key in model.variables
            assert isinstance(model.variables[key], pybamm.Variable)

    def test_no_surface_form_phi_e_p_av_is_expression(self):
        model = pybamm.lithium_ion.SPMe()
        key = "X-averaged positive electrolyte potential [V]"
        assert key in model.variables
        assert not isinstance(model.variables[key], pybamm.Variable)

    def test_surface_form_sparsity_fixes_property(self):
        from pybamm.models.submodels.electrolyte_conductivity.composite_conductivity import (
            Composite,
        )

        param = pybamm.LithiumIonParameters()
        opts_surface = pybamm.BatteryModelOptions({"surface form": "algebraic"})
        opts_no_surface = pybamm.BatteryModelOptions({})

        sub = Composite(param, domain="negative", options=opts_surface)
        assert sub._use_surface_form_sparsity_fixes is True

        sub = Composite(param, domain="positive", options=opts_surface)
        assert sub._use_surface_form_sparsity_fixes is False

        sub = Composite(param, domain="negative", options=opts_no_surface)
        assert sub._use_surface_form_sparsity_fixes is False

        sub = Composite(param, domain=None, options=opts_surface)
        assert sub._use_surface_form_sparsity_fixes is True

    def test_surface_form_jacobian_sparsity(self):
        model = pybamm.lithium_ion.SPMe({"particle phases": ("2", "1")})
        sim = pybamm.Simulation(
            model,
            parameter_values=pybamm.ParameterValues("Chen2020_composite"),
            solver=pybamm.IDAKLUSolver(),
        )
        sim.build()
        sim._solver.set_up(sim._built_model)
        J = sim._solver.get_jacobian_sparsity()
        assert J.nnz < 900, f"Jacobian nnz={J.nnz} should be < 900 (was 3127)"
