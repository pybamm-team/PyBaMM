#
# Tests for the standard parameters
#
import pytest

import pybamm
from pybamm.parameters.geometric_parameters import ParticleGeometricParameters


class TestGeometricParameters:
    def test_macroscale_parameters(self):
        geo = pybamm.geometric_parameters
        L_n = geo.n.L
        L_s = geo.s.L
        L_p = geo.p.L
        L_x = geo.L_x

        parameter_values = pybamm.ParameterValues(
            values={
                "Negative electrode thickness [m]": 0.05,
                "Separator thickness [m]": 0.02,
                "Positive electrode thickness [m]": 0.21,
            }
        )
        L_n_eval = parameter_values.process_symbol(L_n)
        L_s_eval = parameter_values.process_symbol(L_s)
        L_p_eval = parameter_values.process_symbol(L_p)
        L_x_eval = parameter_values.process_symbol(L_x)

        assert (L_n_eval + L_s_eval + L_p_eval).evaluate() == L_x_eval.evaluate()

    def test_particle_radius_outside_the_electrodes(self):
        geo = pybamm.GeometricParameters()
        particle = ParticleGeometricParameters("separator", "secondary", geo)
        with pytest.raises(
            pybamm.DomainError, match=r"No particles in the 'separator'"
        ):
            _ = particle.R
        with pytest.raises(
            pybamm.DomainError, match=r"No particles in the 'separator'"
        ):
            _ = particle.R_typ
