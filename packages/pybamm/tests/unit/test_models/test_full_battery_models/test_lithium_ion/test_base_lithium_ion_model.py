#
# Tests for the base lead acid model class
#
import contextlib

import numpy as np
import pytest

import pybamm
from pybamm.models.full_battery_models.lithium_ion.util import (
    _initial_state_parameters,
)


class TestBaseLithiumIonModel:
    def test_incompatible_options(self):
        with pytest.raises(pybamm.OptionError, match=r"convection not implemented"):
            pybamm.lithium_ion.BaseModel({"convection": "uniform transverse"})

    def test_default_parameters(self):
        # check parameters are read in ok
        model = pybamm.lithium_ion.BaseModel()
        assert model.default_parameter_values["Reference temperature [K]"] == 298.15

        # change path and try again

        with contextlib.chdir(".."):
            model = pybamm.lithium_ion.BaseModel()
            assert model.default_parameter_values["Reference temperature [K]"] == 298.15

    def test_insert_reference_electrode(self):
        model = pybamm.lithium_ion.SPM()
        model.insert_reference_electrode()
        assert "Negative electrode 3E potential [V]" in model.variables
        assert "Positive electrode 3E potential [V]" in model.variables
        assert "Reference electrode potential [V]" in model.variables

        model = pybamm.lithium_ion.SPM({"working electrode": "positive"})
        model.insert_reference_electrode()
        assert "Negative electrode potential [V]" not in model.variables
        assert "Positive electrode 3E potential [V]" in model.variables
        assert "Reference electrode potential [V]" in model.variables

        model = pybamm.lithium_ion.SPM({"dimensionality": 2})
        with pytest.raises(
            NotImplementedError, match=r"Reference electrode can only be"
        ):
            model.insert_reference_electrode()

    def test_setting_calc_esoh(self):
        model = pybamm.lithium_ion.BaseModel()
        model.calc_esoh = False
        assert model.calc_esoh is False

        with pytest.raises(TypeError, match=r"`calc_esoh` arg needs to be a bool"):
            model.calc_esoh = "Yes"

    @pytest.mark.parametrize(
        "phases, calc_esoh", [(("2", "1"), False), (("1", "1"), True)]
    )
    def test_calc_esoh_per_electrode_phases(self, phases, calc_esoh):
        model = pybamm.lithium_ion.SPM({"particle phases": phases})
        assert model.calc_esoh is calc_esoh

    @pytest.mark.parametrize(
        "options, explicit",
        [
            ({}, True),
            ({"SEI": ("reaction limited", "none")}, False),
            (
                {
                    "intercalation kinetics": (
                        "symmetric Butler-Volmer",
                        "asymmetric Butler-Volmer",
                    )
                },
                True,
            ),
        ],
    )
    def test_half_cell_counter_electrode_reads_its_own_sei(self, options, explicit):
        model = pybamm.lithium_ion.DFN({"working electrode": "positive", **options})
        submodel = model.submodels["negative electrode potential"]
        assert (
            isinstance(submodel, pybamm.electrode.ohm.LithiumMetalExplicit) is explicit
        )

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"particle phases": ("2", "1")},
            {"particle phases": ("1", "2")},
            {"particle phases": ("2", "2")},
            {"working electrode": "positive"},
        ],
    )
    def test_summary_variables_resolve(self, options):
        model = pybamm.lithium_ion.DFN(options=options)
        for v in model.summary_variables:
            assert v in model.variables, f"{v} not in model.variables"

    def test_composite_per_phase_summary_variables(self):
        model = pybamm.lithium_ion.DFN(options={"particle phases": ("2", "1")})
        assert (
            "Loss of active material in primary phase in negative electrode [%]"
            in model.summary_variables
        )
        assert (
            "Loss of active material in secondary phase in negative electrode [%]"
            in model.summary_variables
        )
        assert (
            "Negative electrode primary phase capacity [A.h]" in model.summary_variables
        )

    @pytest.mark.parametrize(
        ("options", "parameter_set"),
        [
            ({}, "Chen2020"),
            ({"working electrode": "positive"}, "Xu2019"),
            ({"particle phases": ("2", "1")}, "Chen2020_composite"),
        ],
    )
    def test_set_initial_state(self, options, parameter_set):
        model = pybamm.lithium_ion.SPM(options)
        parameter_values = pybamm.ParameterValues(parameter_set)
        expected = pybamm.lithium_ion.set_initial_state(
            0.4, parameter_values, options=model.options, inplace=False
        )
        names = _initial_state_parameters(model.param, model.options)
        cache = {}
        for kwargs in [{}, {"cache": cache}, {"cache": cache}]:
            result = model.set_initial_state(
                0.4, parameter_values, inplace=False, **kwargs
            )
            for name in names:
                assert result[name] == pytest.approx(expected[name], rel=1e-6)

        # the cached electrode SOH solver is rebuilt for another OCV branch
        solver = cache["esoh_solver"]
        model.set_initial_state(0.6, parameter_values, inplace=False, cache=cache)
        assert cache["esoh_solver"] is solver
        model.set_initial_state(
            0.6, parameter_values, direction="charge", inplace=False, cache=cache
        )
        assert cache["esoh_solver"] is not solver

    @pytest.mark.parametrize(
        ("options", "parameter_set", "kind", "length"),
        [
            ({}, "Chen2020", "standard", 6),
            ({"working electrode": "positive"}, "Xu2019", "half_cell", 4),
            (
                {"working electrode": "positive", "particle phases": ("1", "2")},
                "Xu2019",
                "half_cell",
                5,
            ),
            ({"particle phases": ("2", "2")}, "Chen2020_composite", "composite", 8),
            (
                {
                    "particle phases": ("2", "1"),
                    "open-circuit potential": (
                        ("single", "one-state hysteresis"),
                        "single",
                    ),
                },
                "Chen2020_composite",
                "composite",
                8,
            ),
        ],
    )
    def test_compute_esoh_fingerprint_is_deprecated(
        self, options, parameter_set, kind, length
    ):
        model = pybamm.lithium_ion.SPM(options)
        parameter_values = pybamm.ParameterValues(parameter_set)
        if options.get("particle phases", ("1", "1"))[1] == "2":
            # Give the positive electrode two identical phases
            positive = {
                k: v
                for k, v in pybamm.ParameterValues("Chen2020").items()
                if "positive" in k.lower()
            }
            parameter_values.update(
                {
                    f"{phase}: {k}": v
                    for k, v in positive.items()
                    for phase in ("Primary", "Secondary")
                }
            )
        if "open-circuit potential" in options:
            parameter_values.update(
                {
                    "Secondary: Negative particle lithiation hysteresis decay rate": 10,
                    "Secondary: Negative particle delithiation hysteresis decay "
                    "rate": 10,
                    "Secondary: Initial hysteresis state in negative electrode": 0.5,
                }
            )
        with pytest.warns(DeprecationWarning, match=r"compute_esoh_fingerprint"):
            fingerprint = pybamm.lithium_ion.compute_esoh_fingerprint(
                parameter_values, model.param, model.options, {}
            )
        assert fingerprint[0] == kind
        assert len(fingerprint) == length

    def test_get_initial_state_input_names(self):
        model = pybamm.lithium_ion.SPM()
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.update(
            {
                "Negative electrode thickness [m]": "[input]",
                "Current function [A]": "[input]",
            }
        )
        names = model.get_initial_state_input_names(0.4, parameter_values)
        assert "Negative electrode thickness [m]" in names
        assert "Current function [A]" not in names

    def test_per_phase_particle_mechanics(self):
        model = pybamm.lithium_ion.DFN(
            options={
                "particle phases": ("2", "1"),
                "particle mechanics": (
                    ("swelling and cracking", "swelling only"),
                    "none",
                ),
            }
        )
        assert isinstance(
            model.submodels["negative primaryparticle mechanics"],
            pybamm.particle_mechanics.CrackPropagation,
        )
        assert isinstance(
            model.submodels["negative secondaryparticle mechanics"],
            pybamm.particle_mechanics.SwellingOnly,
        )
        assert isinstance(
            model.submodels["positive primaryparticle mechanics"],
            pybamm.particle_mechanics.NoMechanics,
        )

    def test_per_phase_sei_on_cracks(self):
        model = pybamm.lithium_ion.DFN(
            options={
                "particle phases": ("2", "1"),
                "particle mechanics": (
                    ("swelling and cracking", "swelling and cracking"),
                    "none",
                ),
                "SEI": (("none", "solvent-diffusion limited"), "none"),
                "SEI on cracks": "true",
                "SEI porosity change": "true",
            }
        )
        assert isinstance(
            model.submodels["negative primary sei on cracks"], pybamm.sei.NoSEI
        )
        assert isinstance(
            model.submodels["negative secondary sei on cracks"], pybamm.sei.SEIGrowth
        )

    def test_composite_total_lithium_plating(self):
        pv = pybamm.ParameterValues("Bonkile2024")
        pv.update(
            {"Ambient temperature [K]": 268.15, "Initial temperature [K]": 268.15}
        )
        model = pybamm.lithium_ion.SPM(
            {"particle phases": ("2", "1"), "lithium plating": "irreversible"}
        )
        assert (
            model.submodels["negative total lithium plating"].options == model.options
        )
        experiment = pybamm.Experiment(
            ["Discharge at 1C for 100 seconds", "Charge at 1C for 100 seconds"]
        )
        sol = pybamm.Simulation(
            model, parameter_values=pv, experiment=experiment
        ).solve()
        t_end = sol.t[-1]
        p1 = sol["Loss of lithium to negative primary lithium plating [mol]"](t_end)
        p2 = sol["Loss of lithium to negative secondary lithium plating [mol]"](t_end)
        total = sol["Loss of lithium to negative lithium plating [mol]"](t_end)
        assert p2 > 0
        np.testing.assert_allclose(total, p1 + p2, rtol=1e-12)

    def test_composite_sei_on_cracks_roughness_factor(self):
        pv = pybamm.ParameterValues("Bonkile2024")
        options = {
            "particle phases": ("2", "1"),
            "SEI": "solvent-diffusion limited",
            "SEI on cracks": "true",
            "particle mechanics": ("swelling and cracking", "swelling only"),
        }
        model = pybamm.lithium_ion.SPM(options)
        experiment = pybamm.Experiment(["Discharge at 1C for 120 seconds"])
        sol = pybamm.Simulation(
            model, parameter_values=pv, experiment=experiment
        ).solve()
        t_end = sol.t[-1]
        for phase in ("primary", "secondary"):
            a = sol[f"Negative electrode {phase} surface area to volume ratio [m-1]"](
                t_end
            )
            j = sol[
                f"Negative electrode {phase} SEI on cracks interfacial current density [A.m-2]"
            ](t_end)
            vol = sol[
                f"Negative electrode {phase} SEI on cracks volumetric interfacial current density [A.m-3]"
            ](t_end)
            roughness = sol[f"Negative {phase} electrode roughness ratio"](t_end)
            assert np.all(roughness > 1.001)
            np.testing.assert_allclose(vol, a * j * (roughness - 1), rtol=1e-12)

    def test_composite_crack_propagation_size_distribution(self):
        model = pybamm.lithium_ion.SPM(
            {
                "particle phases": ("2", "1"),
                "particle size": "distribution",
                "particle mechanics": "swelling and cracking",
            }
        )
        for phase in ("primary", "secondary"):
            var = model.variables[
                f"X-averaged negative {phase} particle crack length distribution [m]"
            ]
            assert var.domain == [f"negative {phase} particle size"]
