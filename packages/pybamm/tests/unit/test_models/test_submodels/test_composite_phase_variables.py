import numpy as np
import pytest

import pybamm

COMPOSITE = {"particle phases": ("2", "1")}
PHASES = ("primary", "secondary")


class TestCompositePhaseVariables:
    """Each phase of a composite electrode reads and writes its own variables."""

    @pytest.mark.parametrize("defer_secondary_kinetics", [False, True])
    def test_sei_growth_uses_phase_current(self, defer_secondary_kinetics):
        parameter_values = pybamm.ParameterValues("Bonkile2024")
        model = pybamm.lithium_ion.SPM(
            {**COMPOSITE, "SEI": "reaction limited"}, build=False
        )
        if defer_secondary_kinetics:
            # Make the electrode total available before the secondary phase current.
            key = "negative secondary interface"
            model.submodels[key] = model.submodels.pop(key)
        model.build_model()
        sol = pybamm.Simulation(model, parameter_values=parameter_values).solve(
            [0, 600]
        )
        param = pybamm.LithiumIonParameters(model.options)
        temperature = parameter_values["Ambient temperature [K]"]
        F_RT = parameter_values.evaluate(param.F / param.R) / temperature
        delta_phi = sol[
            "X-averaged negative electrode surface potential difference [V]"
        ](600)
        for phase in PHASES:
            phase_param = param.n.phase_params[phase]
            j0_sei, U_sei, R_sei = (
                parameter_values.evaluate(symbol)
                for symbol in (phase_param.j0_sei, phase_param.U_sei, phase_param.R_sei)
            )
            j = sol[
                f"X-averaged negative electrode {phase} interfacial current density [A.m-2]"
            ](600)
            L_sei = sol[f"X-averaged negative {phase} SEI thickness [m]"](600)
            j_sei = sol[
                f"X-averaged negative electrode {phase} SEI interfacial current density [A.m-2]"
            ](600)
            eta_sei = delta_phi - U_sei - j * L_sei * R_sei
            np.testing.assert_allclose(
                j_sei, -j0_sei * np.exp(-0.5 * F_RT * eta_sei), rtol=1e-6
            )

    @pytest.mark.parametrize(
        "model_class", [pybamm.lithium_ion.SPM, pybamm.lithium_ion.DFN]
    )
    def test_average_film_resistance_uses_phase_current(self, model_class):
        parameter_values = pybamm.ParameterValues("Bonkile2024")
        model = model_class(
            {**COMPOSITE, "SEI": "constant", "SEI film resistance": "average"}
        )
        sol = pybamm.Simulation(model, parameter_values=parameter_values).solve(
            [0, 600]
        )
        param = pybamm.LithiumIonParameters(model.options)
        for phase in PHASES:
            R_sei = parameter_values.evaluate(param.n.phase_params[phase].R_sei)
            j = sol[
                f"X-averaged negative electrode {phase} interfacial current density [A.m-2]"
            ](600)
            L_sei = sol[f"X-averaged negative {phase} SEI thickness [m]"](600)
            eta_sei = sol[
                f"X-averaged negative electrode {phase} SEI film overpotential [V]"
            ](600)
            np.testing.assert_allclose(eta_sei, -j * L_sei * R_sei, rtol=1e-3)

    @pytest.mark.parametrize(
        "model_class", [pybamm.lithium_ion.SPM, pybamm.lithium_ion.DFN]
    )
    def test_total_current_density_uses_combined_area(self, model_class):
        sol = pybamm.Simulation(
            model_class(COMPOSITE),
            parameter_values=pybamm.ParameterValues("Bonkile2024"),
        ).solve([0, 600])
        area, current = 0, 0
        for phase in PHASES:
            a = sol[
                f"X-averaged negative electrode {phase} surface area to volume ratio [m-1]"
            ](600)
            area += a
            current += a * sol[
                f"X-averaged negative electrode {phase} interfacial current density [A.m-2]"
            ](600)
        j_tot = sol[
            "X-averaged negative electrode total interfacial current density [A.m-2]"
        ](600)
        np.testing.assert_allclose(j_tot, current / area, rtol=1e-5)

    @pytest.mark.parametrize(
        "model_class", [pybamm.lithium_ion.SPM, pybamm.lithium_ion.DFN]
    )
    def test_exchange_current_is_size_averaged(self, model_class):
        model = model_class({**COMPOSITE, "particle size": "distribution"})
        for phase in PHASES:
            name = f"electrode {phase} exchange current density [A.m-2]"
            assert model.variables[f"Negative {name}"].domain == ["negative electrode"]
            assert model.variables[f"X-averaged negative {name}"].domain == [
                "current collector"
            ]

    @pytest.mark.parametrize(
        "template",
        [
            "Negative {}EC surface concentration [mol.m-3]",
            "Negative {}EC concentration on cracks [mol.m-3]",
            "X-averaged negative electrode {}resistance [Ohm.m2]",
            "Negative electrode {}extent of lithiation",
            "X-averaged negative electrode {}extent of lithiation",
        ],
    )
    def test_outputs_are_per_phase(self, template):
        options = {
            "SEI": "ec reaction limited",
            "SEI on cracks": "true",
            "particle mechanics": ("swelling and cracking", "none"),
        }
        composite = pybamm.lithium_ion.SPM({**COMPOSITE, **options}).variables
        primary, secondary = (composite[template.format(f"{p} ")] for p in PHASES)
        assert primary != secondary
        assert template.format("") not in composite
        assert template.format("") in pybamm.lithium_ion.SPM(options).variables

    def test_extent_of_lithiation_distribution_is_per_phase(self):
        model = pybamm.lithium_ion.SPM({**COMPOSITE, "particle size": "distribution"})
        for phase in PHASES:
            name = f"electrode {phase} extent of lithiation"
            assert f"Negative {name}" in model.variables
            assert f"X-averaged negative {name}" in model.variables
        assert "Negative electrode extent of lithiation" not in model.variables
        assert (
            "X-averaged negative electrode extent of lithiation" not in model.variables
        )

    @pytest.mark.parametrize("mechanics", ["swelling only", "none"])
    def test_zero_cracking_rate_is_per_phase(self, mechanics):
        model = pybamm.lithium_ion.SPM(
            {
                **COMPOSITE,
                "particle mechanics": (("swelling and cracking", mechanics), "none"),
            }
        )
        for phase in PHASES:
            name = f"{phase} particle cracking rate [m.s-1]"
            assert f"Negative {name}" in model.variables
            assert f"X-averaged negative {name}" in model.variables
        assert "Negative particle cracking rate [m.s-1]" not in model.variables
