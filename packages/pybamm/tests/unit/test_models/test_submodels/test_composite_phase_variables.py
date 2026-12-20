from __future__ import annotations

import pytest

import pybamm

COMPOSITE = {"particle phases": ("2", "1")}
PHASES = ("primary", "secondary")


class TestCompositePhaseVariables:
    """Each phase of a composite electrode reads and writes its own variables."""

    @pytest.mark.parametrize(
        "model_class", [pybamm.lithium_ion.SPM, pybamm.lithium_ion.DFN]
    )
    def test_average_film_resistance_reads_phase_current(self, model_class):
        model = model_class(
            {**COMPOSITE, "SEI": "constant", "SEI film resistance": "average"}
        )
        for phase in PHASES:
            eta_sei = model.variables[
                f"X-averaged negative electrode {phase} SEI film overpotential [V]"
            ]
            currents = {
                symbol.name
                for symbol in eta_sei.pre_order()
                if isinstance(symbol, pybamm.Variable)
            }
            name = f"Total negative electrode {phase} interfacial current density"
            assert currents == {f"{name} variable [A.m-2]"}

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
            assert model.variables[f"Negative {name}"].domain == ["negative electrode"]
            assert model.variables[f"X-averaged negative {name}"].domain == [
                "current collector"
            ]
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

    def test_msmr_extent_of_lithiation_is_size_averaged(self):
        model = pybamm.lithium_ion.SPM(
            {
                "open-circuit potential": "MSMR",
                "particle": "MSMR",
                "number of MSMR reactions": ("6", "4"),
                "intercalation kinetics": "MSMR",
                "particle size": "distribution",
            }
        )
        local = model.variables["Negative electrode extent of lithiation"]
        averaged = model.variables["X-averaged negative electrode extent of lithiation"]
        assert local.domain == ["negative electrode"]
        assert averaged.domain == ["current collector"]
