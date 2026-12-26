import numpy as np
import pytest

import pybamm
from tests import get_discretisation_for_testing


def transport_efficiency(option, component, porosity):
    """Transport efficiency of the negative electrode for a uniform porosity."""
    model = pybamm.lithium_ion.SPMe({"transport efficiency": option})
    parameter_values = model.default_parameter_values
    parameter_values["Negative electrode porosity"] = porosity
    variable = model.variables[f"Negative {component} transport efficiency"]
    discretisation = get_discretisation_for_testing()
    return discretisation.process_symbol(
        parameter_values.process_symbol(variable)
    ).evaluate()


class TestTransportEfficiency:
    @pytest.mark.parametrize(
        "option, electrolyte, electrode",
        [
            ("Bruggeman", 0.125, 0.649519),
            ("ordered packing", 2 / 11, 2 / 3),
            ("hyperbola of revolution", 1 / 7, 0.6),
            ("overlapping spheres", 0.147654, 0.655685),
            ("random overlapping cylinders", 0.104765, 0.582442),
            ("heterogeneous catalyst", 0.0914397, 0.370039),
            ("cation-exchange membrane", 1 / 196, 0.27),
        ],
    )
    def test_values(self, option, electrolyte, electrode):
        # the volume fractions of electrolyte and electrode are 0.25 and 0.75
        for component, expected in [
            ("electrolyte", electrolyte),
            ("electrode", electrode),
        ]:
            np.testing.assert_allclose(
                transport_efficiency(option, component, 0.25), expected, rtol=1e-5
            )
        # without a second phase, transport is the same as in the bulk
        np.testing.assert_allclose(
            transport_efficiency(option, "electrolyte", 1.0), 1.0, rtol=1e-12
        )
