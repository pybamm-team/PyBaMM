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

    def test_domain(self):
        param = pybamm.LithiumIonParameters({"particle phases": ("2", "1")})
        assert param.n.domain_Domain == ("negative", "Negative")
        assert param.s.domain == "separator"
        assert (param.n.prim.phase_name, param.n.prim.phase_prefactor) == (
            "primary ",
            "Primary: ",
        )
        assert (param.p.prim.phase_name, param.p.prim.phase_prefactor) == ("", "")

        # groups without a domain raise, so `hasattr(param, "domain")` is False
        assert not hasattr(param, "domain")
        with pytest.raises(AttributeError, match=r"LithiumIonParameters has no domain"):
            param.domain
