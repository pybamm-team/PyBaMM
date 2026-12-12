"""
Tests for the base_parameters.py
"""

import pytest

import pybamm


class TestBaseParameters:
    def test_getattr__(self):
        param = pybamm.LithiumIonParameters()
        # ending in _n / _s / _p
        with pytest.raises(AttributeError, match=r"param.n.L"):
            param.L_n
        with pytest.raises(AttributeError, match=r"param.s.L"):
            param.L_s
        with pytest.raises(AttributeError, match=r"param.p.L"):
            param.L_p
        # _n_ in the name
        with pytest.raises(AttributeError, match=r"param.n.prim.c_max"):
            param.c_n_max

        # _n_ or _p_ not in name
        with pytest.raises(
            AttributeError, match=r"has no attribute 'c_n_not_a_parameter"
        ):
            param.c_n_not_a_parameter

        with pytest.raises(AttributeError, match=r"has no attribute 'c_s_test"):
            pybamm.electrical_parameters.c_s_test

        with pytest.raises(AttributeError, match=r"cap_init"):
            param.n.cap_init

    def test__setattr__(self):
        # domain gets added as a subscript
        param = pybamm.GeometricParameters()
        assert param.n.L.print_name == r"L_{\mathrm{n}}"

    def test_set_parameters_override_runs_last(self):
        class Replaced(pybamm.LithiumIonParameters):
            def _set_parameters(self):
                self.T_init = pybamm.Parameter("My initial temperature [K]")

        param = Replaced()
        assert param.T_init.name == "My initial temperature [K]"
        assert param.n.prim.c_max.name == (
            "Maximum concentration in negative electrode [mol.m-3]"
        )

    def test_set_parameters_override_replacing_thermal_does_not_rebuild(self):
        class Thermal(pybamm.ThermalParameters):
            def __init__(self):
                super().__init__()
                self.T_ref = pybamm.Parameter("My reference temperature [K]")

        class Replaced(pybamm.LithiumIonParameters):
            def _set_parameters(self):
                self.therm = Thermal()
                super()._set_parameters()

        param = Replaced()
        assert param.T_ref.name == "Reference temperature [K]"
