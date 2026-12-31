"""
Tests for the base_parameters.py
"""

import pickle

import pytest

import pybamm
from pybamm.parameters.base_parameters import (
    BaseParameters,
    ConditionalParameter,
    NullParameters,
)
from pybamm.parameters.electrical_parameters import ElectricalParameters
from pybamm.parameters.geometric_parameters import (
    DomainGeometricParameters,
    ElectrodeGeometricParameters,
    SeparatorGeometricParameters,
)
from pybamm.parameters.lead_acid_parameters import (
    DomainLeadAcidParameters,
    ElectrodeLeadAcidParameters,
    SeparatorLeadAcidParameters,
)
from pybamm.parameters.lithium_ion_parameters import (
    DomainLithiumIonParameters,
    ElectrodeLithiumIonParameters,
    ParticleLithiumIonParameters,
    SeparatorLithiumIonParameters,
)
from pybamm.parameters.thermal_parameters import ThermalParameters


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

    def test_domain_groups_are_split_by_geometry(self):
        param = pybamm.LithiumIonParameters({"particle phases": ("2", "1")})
        assert isinstance(param.n, ElectrodeLithiumIonParameters)
        assert isinstance(param.s, SeparatorLithiumIonParameters)
        assert isinstance(param.p, ElectrodeLithiumIonParameters)
        assert isinstance(param.n.prim, ParticleLithiumIonParameters)
        assert isinstance(param.n.sec, ParticleLithiumIonParameters)
        assert isinstance(param.p.sec, NullParameters)
        assert isinstance(param.s.prim, NullParameters)

        # The old class still builds the right one
        assert isinstance(
            DomainLithiumIonParameters("separator", param),
            SeparatorLithiumIonParameters,
        )
        assert isinstance(
            DomainLithiumIonParameters("negative", param),
            ElectrodeLithiumIonParameters,
        )

        geo = pybamm.GeometricParameters()
        assert isinstance(
            DomainGeometricParameters("separator", geo), SeparatorGeometricParameters
        )
        assert isinstance(
            DomainGeometricParameters("positive", geo), ElectrodeGeometricParameters
        )

        lead = pybamm.LeadAcidParameters()
        assert isinstance(
            DomainLeadAcidParameters("separator", lead), SeparatorLeadAcidParameters
        )
        assert isinstance(
            DomainLeadAcidParameters("negative", lead), ElectrodeLeadAcidParameters
        )

    def test_conditional_parameter_can_be_deleted(self):
        particle = pybamm.LithiumIonParameters().n.prim
        assert isinstance(type(particle).c_max, ConditionalParameter)
        del particle.c_max
        assert not hasattr(particle, "c_max")
        with pytest.raises(AttributeError, match=r"no attribute 'c_max'"):
            del particle.c_max

    def test_state_with_options_under_their_old_name(self):
        param = pybamm.LithiumIonParameters({"particle phases": ("2", "1")})
        state = dict(param.__dict__)
        state["options"] = state.pop("_options")
        state.pop("_model_options")
        old_keys = set(state)

        restored = pybamm.LithiumIonParameters.__new__(pybamm.LithiumIonParameters)
        with pytest.raises(AttributeError, match=r"no attribute 'options'"):
            _ = restored.options
        restored.__setstate__(state)
        assert restored.options is param.options
        assert set(state) == old_keys

    def test_custom_options_object_is_kept(self):
        class CustomOptions(dict):
            def __init__(self, base):
                super().__init__(base.items())
                self._base = base

            negative = property(lambda self: self._base.negative)
            positive = property(lambda self: self._base.positive)
            phases = property(lambda self: self._base.phases)
            electrode_types = property(lambda self: self._base.electrode_types)
            whole_cell_domains = property(lambda self: self._base.whole_cell_domains)

        options = CustomOptions(pybamm.BatteryModelOptions({}))
        assert pybamm.LithiumIonParameters(options).options is options

    def test_options_is_checked_when_assigned(self):
        class InvalidOptions(dict):
            pass

        param = pybamm.LithiumIonParameters()
        options = param.options
        assert param.options is options
        with pytest.raises(AttributeError, match="options"):
            param.options = InvalidOptions()

    def test_groups_without_options_keep_custom_mapping(self):
        class CustomMapping(dict):
            pass

        options = CustomMapping({"cell geometry": "pouch"})
        for param in [
            ElectricalParameters(),
            ThermalParameters(),
            pybamm.LeadAcidParameters(),
        ]:
            with pytest.raises(AttributeError, match="options"):
                _ = param.options
            param.options = options
            assert param.options is options

    def test_domain_can_be_set_to_none(self):
        param = BaseParameters()
        param.domain = None
        assert param._domain is None

    def test_domain_override_sets_print_name(self):
        class ClassDomain(BaseParameters):
            domain = "negative"

        class PropDomain(BaseParameters):
            @property
            def domain(self):
                return "positive"

        class_param = ClassDomain()
        class_param.L = pybamm.Scalar(1)
        assert class_param.L.print_name == r"L_{\mathrm{n}}"
        prop_param = PropDomain()
        prop_param.L = pybamm.Scalar(1)
        assert prop_param.L.print_name == r"L_{\mathrm{p}}"

    def test_empty_legacy_null_parameters_pickle(self):
        phase = NullParameters()
        # Earlier versions produced the zeroes dynamically and saved no state.
        vars(phase).clear()
        restored = pickle.loads(pickle.dumps(phase))
        for name in ("epsilon_s", "Q_init", "n_Li_init", "Q_Li_init", "R_typ"):
            assert isinstance(getattr(restored, name), pybamm.Scalar)
            assert getattr(restored, name).value == pytest.approx(0)

    def test_null_parameters_attributes_can_be_assigned(self):
        param = NullParameters()
        param.epsilon_s = pybamm.Scalar(5)
        restored = pickle.loads(pickle.dumps(param))
        assert restored.epsilon_s.value == pytest.approx(5)

    def test_non_phase_groups_have_no_phase_prefix(self):
        param = pybamm.LithiumIonParameters()
        assert not hasattr(param.n, "phase_name")
        assert not hasattr(param.n, "phase_prefactor")
        assert not hasattr(param.geo, "phase_prefactor")
        assert param.n.prim.phase_name == ""
        assert param.n.prim.phase_prefactor == ""
