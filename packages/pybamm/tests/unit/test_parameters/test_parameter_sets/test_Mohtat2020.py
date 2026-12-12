#
# Tests for the Mohtat (2020) parameter set
#
import pytest

import pybamm


class TestMohtat2020:
    def test_positive_entropic_change_uses_set_ocp(self):
        param = pybamm.ParameterValues("Mohtat2020")
        ocp = param["Positive electrode OCP [V]"]
        entropic_change = param["Positive electrode OCP entropic change [V.K-1]"]

        for sto, expected in [(0.4, -5.9505e-4), (0.89, -3.6439e-4)]:
            u_eq = param.evaluate(ocp(pybamm.Scalar(sto)))
            du_dT = (
                -800 + 779 * u_eq - 284 * u_eq**2 + 46 * u_eq**3 - 2.8 * u_eq**4
            ) * 1e-3
            value = param.evaluate(entropic_change(pybamm.Scalar(sto)))
            assert value == pytest.approx(du_dT, rel=1e-12)
            assert value == pytest.approx(expected, rel=1e-4)
