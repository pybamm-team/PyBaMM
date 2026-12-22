#
# Tests for LG M50 parameter set from Madabattula (2026)
#

import numpy as np
import pytest

import pybamm


class TestMadabattula2026:
    @pytest.mark.parametrize("T_amb", [283.15, 298.15, 313.15])
    def test_ec_diffusivity(self, T_amb):
        param = pybamm.ParameterValues("Madabattula2026")
        param["Ambient temperature [K]"] = T_amb
        D_ec = param.evaluate(pybamm.Parameter("EC diffusivity [m2.s-1]"))
        R = pybamm.constants.R.value
        expected = 6e-20 * np.exp(10000 / R * (1 / 298.15 - 1 / T_amb))
        assert D_ec == pytest.approx(expected, rel=1e-10)

    def test_only_table_1_differs_from_OKane2022(self):
        param = pybamm.ParameterValues("Madabattula2026")
        base = pybamm.ParameterValues("OKane2022")
        assert set(param.keys()) == set(base.keys())
        changed = {
            key
            for key in base
            if not callable(base[key])
            and key != "citations"
            and param[key] != base[key]
        }
        assert changed == {
            "Lithium plating kinetic rate constant [m.s-1]",
            "SEI partial molar volume [m3.mol-1]",
            "EC diffusivity [m2.s-1]",
            "SEI kinetic rate constant [m.s-1]",
            "SEI growth activation energy [J.mol-1]",
            "Contact resistance [Ohm]",
            "Negative electrode OCP entropic change [V.K-1]",
            "Negative electrode LAM constant proportional term [s-1]",
            "Negative electrode LAM constant exponential term",
            "Positive electrode OCP entropic change [V.K-1]",
            "Positive electrode LAM constant proportional term [s-1]",
            "Positive electrode LAM constant exponential term",
        }
