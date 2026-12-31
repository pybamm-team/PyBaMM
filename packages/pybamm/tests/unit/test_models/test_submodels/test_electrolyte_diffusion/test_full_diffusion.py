from __future__ import annotations

import numpy as np

import pybamm


class TestFullDiffusion:
    def test_half_cell_boundary_flux_equals_prescribed_flux(self):
        simulation = pybamm.Simulation(
            pybamm.lithium_ion.SPMe({"working electrode": "positive"}),
            parameter_values=pybamm.ParameterValues("OKane2022_graphite_SiOx_halfcell"),
        )
        simulation.build()
        model = simulation.built_model
        eps_c_e = next(
            variable
            for variable in model.rhs
            if variable.name == "Porosity times concentration [mol.m-3]"
        )
        submesh = simulation.mesh[eps_c_e.domain]

        # A non-uniform concentration gives a non-uniform diffusivity
        y = model.concatenated_initial_conditions.evaluate()
        y[model.y_slices[eps_c_e][0], 0] *= 1 + 0.5 * np.cos(np.arange(submesh.npts))

        def evaluate(symbol):
            return symbol.evaluate(t=0, y=y).flatten()

        source = model.get_processed_variable(
            "Sum of electrolyte reaction source terms [A.m-3]"
        )
        current = model.get_processed_variable(
            "Current collector current density [A.m-2]"
        )
        faraday = pybamm.constants.F.value

        # No flux leaves at the current collector, so -div(N_e) sums to the left flux
        minus_div_N_e = evaluate(model.rhs[eps_c_e]) - evaluate(source) / faraday
        left_flux = np.sum(submesh.d_edges * minus_div_N_e)
        np.testing.assert_allclose(left_flux, evaluate(current) / faraday, rtol=1e-10)
