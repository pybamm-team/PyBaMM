#
# Tests for the lithium-ion DFN model
#
import pytest

import pybamm


class TestYang2017:
    def test_well_posed(self):
        model = pybamm.lithium_ion.Yang2017()
        model.check_well_posedness()

    def test_default_parameter_values(self):
        model = pybamm.lithium_ion.Yang2017()
        sim = pybamm.Simulation(model)
        sol = sim.solve([0, 600])
        assert sol.termination == "final time"

    def test_deprecated(self):
        with pytest.warns(DeprecationWarning, match=r"Yang2017 is deprecated"):
            pybamm.lithium_ion.Yang2017()

    def test_matches_suggested_dfn(self):
        # the replacement in the warning builds the same model
        options = {
            "SEI": ("ec reaction limited", "none"),
            "SEI film resistance": "distributed",
            "SEI porosity change": "true",
            "lithium plating": ("irreversible", "none"),
            "lithium plating porosity change": "true",
        }
        yang = pybamm.lithium_ion.Yang2017()
        dfn = pybamm.lithium_ion.DFN(options)
        assert dict(yang.options) == dict(dfn.options)
        assert set(yang.variables) == set(dfn.variables)
