import numpy as np
import pytest

import pybamm

# Tortuosity factor of each relation, eps being the volume fraction of the phase
TORTUOSITY_FACTORS = {
    "ordered packing": lambda eps: (3 - eps) / 2,
    "hyperbola of revolution": lambda eps: 2 - eps,
    "overlapping spheres": lambda eps: 1 - np.log(eps) / 2,
    "random overlapping cylinders": lambda eps: 1 - np.log(eps),
    "heterogeneous catalyst": lambda eps: eps / (1 - (1 - eps) ** (1 / 3)),
    "cation-exchange membrane": lambda eps: ((2 - eps) / eps) ** 2,
}
# Transport efficiency of each relation at a volume fraction of 0.25
FIXED_VALUES = {
    "ordered packing": 2 / 11,
    "hyperbola of revolution": 1 / 7,
    "overlapping spheres": 0.147654,
    "random overlapping cylinders": 0.104765,
    "heterogeneous catalyst": 0.0914397,
    "cation-exchange membrane": 1 / 196,
}
# "tortuosity factor" is left out as it takes its factors from the parameter values
POROSITY_OPTIONS = ["Bruggeman", *TORTUOSITY_FACTORS]


def evaluate_transport_efficiencies(option, porosities):
    """Return ``{phase name: (volume fraction, transport efficiency)}``."""
    parameter_values = pybamm.ParameterValues("Marquis2019")
    parameter_values.update(
        {f"{name} porosity": eps for name, eps in porosities.items()}
    )
    model = pybamm.lithium_ion.SPMe({"transport efficiency": option})
    simulation = pybamm.Simulation(model, parameter_values=parameter_values)
    simulation.build()

    volume_fractions = {
        "Negative electrolyte": porosities["Negative electrode"],
        "Separator electrolyte": porosities["Separator"],
        "Positive electrolyte": porosities["Positive electrode"],
        "Negative electrode": 1 - porosities["Negative electrode"],
        "Positive electrode": 1 - porosities["Positive electrode"],
    }
    return {
        phase: (
            eps,
            simulation.built_model.get_processed_variable(
                f"{phase} transport efficiency"
            ).evaluate(),
        )
        for phase, eps in volume_fractions.items()
    }


class TestTransportEfficiency:
    def test_all_options_are_covered(self):
        options = pybamm.BatteryModelOptions({}).possible_options
        assert {*POROSITY_OPTIONS, "tortuosity factor"} == set(
            options["transport efficiency"]
        )

    @pytest.mark.parametrize("option", TORTUOSITY_FACTORS)
    def test_is_volume_fraction_over_tortuosity_factor(self, option):
        porosities = {
            "Negative electrode": 0.25,
            "Separator": 0.47,
            "Positive electrode": 0.335,
        }
        results = evaluate_transport_efficiencies(option, porosities)
        for eps, transport_efficiency in results.values():
            np.testing.assert_allclose(
                transport_efficiency, eps / TORTUOSITY_FACTORS[option](eps), rtol=1e-12
            )

    @pytest.mark.parametrize("option", FIXED_VALUES)
    def test_fixed_values(self, option):
        # Porosities that give a volume fraction of 0.25 in the electrolyte of the
        # negative electrode and separator, and in the solid of the positive electrode
        porosities = {
            "Negative electrode": 0.25,
            "Separator": 0.25,
            "Positive electrode": 0.75,
        }
        results = evaluate_transport_efficiencies(option, porosities)
        for phase in [
            "Negative electrolyte",
            "Separator electrolyte",
            "Positive electrode",
        ]:
            np.testing.assert_allclose(
                results[phase][1], FIXED_VALUES[option], rtol=1e-5
            )

    @pytest.mark.parametrize("option", POROSITY_OPTIONS)
    @pytest.mark.parametrize("eps", [0.1, 0.5, 0.9])
    def test_is_below_hashin_shtrikman_bound(self, option, eps):
        # No isotropic mixture with an insulating phase conducts better than this
        porosities = dict.fromkeys(
            ["Negative electrode", "Separator", "Positive electrode"], eps
        )
        results = evaluate_transport_efficiencies(option, porosities)
        for volume_fraction, transport_efficiency in results.values():
            bound = 2 * volume_fraction / (3 - volume_fraction)
            assert np.all(transport_efficiency > 0)
            assert np.all(transport_efficiency <= bound * (1 + 1e-12))

    @pytest.mark.parametrize("option", POROSITY_OPTIONS)
    def test_unobstructed_separator_conducts_like_bulk_electrolyte(self, option):
        porosities = {
            "Negative electrode": 0.3,
            "Separator": 1.0,
            "Positive electrode": 0.3,
        }
        results = evaluate_transport_efficiencies(option, porosities)
        np.testing.assert_allclose(results["Separator electrolyte"][1], 1, rtol=1e-12)
