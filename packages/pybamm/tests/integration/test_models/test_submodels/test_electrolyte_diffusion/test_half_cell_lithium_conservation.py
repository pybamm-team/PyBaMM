from __future__ import annotations

import numpy as np
import pytest

import pybamm


class TestHalfCellLithiumConservation:
    @pytest.mark.parametrize("points", [10, 20])
    @pytest.mark.parametrize(
        "model_class", [pybamm.lithium_ion.SPMe, pybamm.lithium_ion.DFN]
    )
    def test_electrolyte_lithium_is_conserved(self, model_class, points):
        # The electrolyte diffusivity in this set depends on concentration
        parameter_values = pybamm.ParameterValues("OKane2022_graphite_SiOx_halfcell")
        parameter_values["Current function [A]"] = -2.5
        model = model_class({"working electrode": "positive"})
        solution = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            var_pts=dict.fromkeys(model.default_var_pts, points),
            solver=pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-11),
        ).solve([0, 600])
        lithium = solution["Total lithium in electrolyte [mol]"](solution.t)
        np.testing.assert_allclose(lithium, lithium[0], rtol=0, atol=1e-12)

    @pytest.mark.parametrize("order", [2, 3])
    @pytest.mark.parametrize(
        "model_class", [pybamm.lithium_ion.SPMe, pybamm.lithium_ion.DFN]
    )
    def test_spectral_volume(self, model_class, order):
        parameter_values = pybamm.ParameterValues("OKane2022_graphite_SiOx_halfcell")
        parameter_values["Current function [A]"] = -2.5
        model = model_class({"working electrode": "positive"})
        methods, submeshes = model.default_spatial_methods, model.default_submesh_types
        methods["macroscale"] = pybamm.SpectralVolume(order=order)
        for domain in model.options.whole_cell_domains:
            submeshes[domain] = pybamm.MeshGenerator(
                pybamm.SpectralVolume1DSubMesh, {"order": order}
            )
        solution = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            spatial_methods=methods,
            submesh_types=submeshes,
            solver=pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-11),
        ).solve([0, 600])
        lithium = solution["Total lithium in electrolyte [mol]"](solution.t)
        np.testing.assert_allclose(lithium, lithium[0], rtol=0, atol=1e-10)
