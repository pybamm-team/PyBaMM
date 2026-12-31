#
# Tests particle size distribution parameters are loaded into a parameter set
# and give expected values
#
import re

import numpy as np
import pytest

import pybamm


class TestSizeDistributionParameters:
    def test_parameter_values(self):
        values = pybamm.lithium_ion.BaseModel().default_parameter_values
        param = pybamm.LithiumIonParameters()

        # add distribution parameter values for positive electrode
        values = pybamm.get_size_distribution_parameters(
            values,
            working_electrode="positive",
        )

        # check negative parameters aren't there yet
        with pytest.raises(KeyError):
            values["Negative maximum particle radius [m]"]

        # now add distribution parameter values for negative electrode
        values = pybamm.get_size_distribution_parameters(
            values,
            working_electrode="both",
        )

        # check parameters

        # min and max radii
        np.testing.assert_almost_equal(values.evaluate(param.n.prim.R_min), 0.0, 3)
        np.testing.assert_almost_equal(values.evaluate(param.p.prim.R_min), 0.0, 3)
        np.testing.assert_almost_equal(values.evaluate(param.n.prim.R_max), 2.5e-5, 3)
        np.testing.assert_almost_equal(values.evaluate(param.p.prim.R_max), 2.5e-5, 3)

        # check function parameters (size distributions) evaluate
        R_test = pybamm.Scalar(1.0)
        values.evaluate(param.n.prim.f_a_dist(R_test))
        values.evaluate(param.p.prim.f_a_dist(R_test))

        # check that the composite parameters works as well
        params_composite = pybamm.ParameterValues("Chen2020_composite")
        params_composite.update(
            {
                "Primary: Positive particle radius [m]": 1e-6,
                "Secondary: Positive particle radius [m]": 1e-6,
                "Negative particle radius [m]": 1e-6,
            }
        )
        values_composite = pybamm.get_size_distribution_parameters(
            params_composite,
            composite="negative",
        )
        assert "Primary: Negative maximum particle radius [m]" in values_composite
        param = pybamm.LithiumIonParameters({"particle phases": ("2", "1")})
        R_test_n_prim = pybamm.Scalar(1e-6).with_domains(
            {"primary": ["negative primary particle size"]}
        )
        R_test_n_sec = pybamm.Scalar(1e-6).with_domains(
            {"primary": ["negative secondary particle size"]}
        )
        values_composite.evaluate(param.n.prim.f_a_dist(R_test_n_prim))
        values_composite.evaluate(param.n.sec.f_a_dist(R_test_n_sec))
        params_composite = pybamm.ParameterValues("Chen2020_composite")
        params_composite.update(
            {
                "Primary: Positive particle radius [m]": 1e-6,
                "Secondary: Positive particle radius [m]": 1e-6,
                "Negative particle radius [m]": 1e-6,
            }
        )
        values_composite = pybamm.get_size_distribution_parameters(
            params_composite,
            composite="positive",
        )
        assert "Primary: Positive maximum particle radius [m]" in values_composite
        param = pybamm.LithiumIonParameters({"particle phases": ("1", "2")})
        R_test_p_prim = pybamm.Scalar(1e-6).with_domains(
            {"primary": ["positive primary particle size"]}
        )
        R_test_p_sec = pybamm.Scalar(1e-6).with_domains(
            {"primary": ["positive secondary particle size"]}
        )
        values_composite.evaluate(param.p.prim.f_a_dist(R_test_p_prim))
        values_composite.evaluate(param.p.sec.f_a_dist(R_test_p_sec))
        params_composite = pybamm.ParameterValues("Chen2020_composite")
        params_composite.update(
            {
                "Primary: Positive particle radius [m]": 1e-6,
                "Secondary: Positive particle radius [m]": 1e-6,
                "Negative particle radius [m]": 1e-6,
            }
        )
        values_composite = pybamm.get_size_distribution_parameters(
            params_composite,
            composite="both",
        )
        assert "Primary: Negative maximum particle radius [m]" in values_composite
        assert "Primary: Positive maximum particle radius [m]" in values_composite
        params_composite = pybamm.ParameterValues("Chen2020_composite")
        params_composite.update(
            {
                "Primary: Positive particle radius [m]": 1e-6,
                "Secondary: Positive particle radius [m]": 1e-6,
                "Negative particle radius [m]": 1e-6,
            }
        )
        values_composite = pybamm.get_size_distribution_parameters(
            params_composite,
        )
        assert "Primary: Negative maximum particle radius [m]" not in values_composite
        assert "Primary: Positive maximum particle radius [m]" not in values_composite

    @pytest.mark.parametrize("composite", ["neither", "negative"])
    def test_distribution_follows_mean_radius_parameter(self, composite):
        if composite == "neither":
            values = pybamm.lithium_ion.BaseModel().default_parameter_values
            prefix = ""
        else:
            values = pybamm.ParameterValues("Chen2020_composite")
            values.update(
                {
                    "Primary: Positive particle radius [m]": 1e-6,
                    "Secondary: Positive particle radius [m]": 1e-6,
                    "Negative particle radius [m]": 1e-6,
                }
            )
            prefix = "Primary: "
        values = pybamm.get_size_distribution_parameters(values, composite=composite)
        radius = f"{prefix}Negative particle radius [m]"
        r_max = pybamm.Parameter(f"{prefix}Negative maximum particle radius [m]")

        # The support is truncated at 2.5 means, so the mean is ~0.1% low
        def distribution_mean(values):
            radii = np.linspace(1e-12, values.evaluate(r_max), 20001)
            f_a_dist = values.evaluate(
                pybamm.FunctionParameter(
                    f"{prefix}Negative area-weighted particle-size distribution [m-1]",
                    {"R": pybamm.Vector(radii)},
                )
            ).ravel()
            return np.trapezoid(radii * f_a_dist, radii) / np.trapezoid(f_a_dist, radii)

        r_mean = values.evaluate(pybamm.Parameter(radius))
        assert values.evaluate(r_max) == pytest.approx(2.5 * r_mean)
        assert distribution_mean(values) == pytest.approx(r_mean, rel=2e-3)

        # Changing the radius after building the distribution moves it too
        values.update({radius: 3 * r_mean})
        assert values.evaluate(r_max) == pytest.approx(7.5 * r_mean)
        assert distribution_mean(values) == pytest.approx(3 * r_mean, rel=2e-3)

        # An input radius stays symbolic in the processed parameters
        values.update({radius: "[input]"})
        processed = values.process_symbol(r_max)
        assert processed.evaluate(inputs={radius: 2e-6}) == pytest.approx(5e-6)

    def test_missing_mean_radius_raises(self):
        values = pybamm.ParameterValues("Chen2020")
        with pytest.raises(
            KeyError,
            match=re.escape(
                "get_size_distribution_parameters needs 'Primary: Negative particle "
                "radius [m]' in the parameter values."
            ),
        ):
            pybamm.get_size_distribution_parameters(values, composite="negative")

    @pytest.mark.parametrize(
        ("input_as", "power"),
        [("area", 0), ("number", 2), ("volume", -1)],
    )
    def test_input_as_weighting_conversion(self, input_as, power):
        sd = 0.3
        values = pybamm.lithium_ion.BaseModel().default_parameter_values
        values = pybamm.get_size_distribution_parameters(
            values, sd_n=sd, sd_p=sd, input_as=input_as
        )
        r_in = values.evaluate(pybamm.Parameter("Negative particle radius [m]"))
        expected_r_a = r_in * (1 + sd**2) ** power

        r_max = values.evaluate(
            pybamm.Parameter("Negative maximum particle radius [m]")
        )
        assert r_max == pytest.approx(2.5 * expected_r_a)

        # Compare converted area-weighted PDF directly against R**power * f_in(R)
        radii = np.linspace(1e-12, 6 * expected_r_a, 40001)
        f_a = values.evaluate(
            pybamm.FunctionParameter(
                "Negative area-weighted particle-size distribution [m-1]",
                {"R": pybamm.Vector(radii)},
            )
        ).ravel()
        f_in = (
            pybamm.parameters.size_distribution_parameters.lognormal(
                pybamm.Vector(radii), r_in, sd * r_in
            )
            .evaluate()
            .ravel()
        )
        weighted = (radii**power) * f_in
        expected_f_a = weighted / np.trapezoid(weighted, radii)

        np.testing.assert_allclose(f_a, expected_f_a, rtol=1e-4, atol=1e-12)
        mean_a = np.trapezoid(radii * f_a, radii) / np.trapezoid(f_a, radii)
        assert mean_a == pytest.approx(expected_r_a, rel=1e-3)

    @pytest.mark.parametrize("input_as", ["number", "volume"])
    def test_input_as_symbolic_radius_and_composite(self, input_as):
        sd = 0.25
        factor = (1 + sd**2) ** 2 if input_as == "number" else 1 / (1 + sd**2)
        values = pybamm.ParameterValues("Chen2020_composite")
        values.update(
            {
                "Primary: Positive particle radius [m]": 1e-6,
                "Secondary: Positive particle radius [m]": 2e-6,
                "Negative particle radius [m]": 1e-6,
            }
        )
        values = pybamm.get_size_distribution_parameters(
            values,
            sd_n_prim=sd,
            sd_p_prim=sd,
            composite="both",
            input_as=input_as,
        )
        r_max_n = pybamm.Parameter("Primary: Negative maximum particle radius [m]")
        values.update({"Primary: Negative particle radius [m]": "[input]"})
        processed = values.process_symbol(r_max_n)
        assert processed.evaluate(
            inputs={"Primary: Negative particle radius [m]": 2e-6}
        ) == pytest.approx((1 + 5 * sd) * 2e-6 * factor)

    @pytest.mark.parametrize("composite", ["neither", "both"])
    def test_explicit_symbolic_mean_radii(self, composite):
        values = pybamm.ParameterValues("Chen2020_composite")
        values.update(
            {
                "Negative particle radius [m]": 1e-6,
                "Primary: Positive particle radius [m]": 1e-6,
                "Secondary: Positive particle radius [m]": 2e-6,
            }
        )
        radius = pybamm.InputParameter("radius")
        pybamm.get_size_distribution_parameters(
            values,
            R_n_av=radius,
            R_p_av=2 * radius,
            R_n_av_prim=radius,
            R_n_av_sec=3 * radius,
            R_p_av_prim=2 * radius,
            R_p_av_sec=4 * radius,
            composite=composite,
        )
        phases = (
            [("", 1)]
            if composite == "neither"
            else [("Primary: ", 1), ("Secondary: ", 3)]
        )
        for phase, factor in phases:
            for electrode, scale in [("Negative", factor), ("Positive", factor + 1)]:
                name = f"{phase}{electrode} maximum particle radius [m]"
                limit = values.process_symbol(pybamm.Parameter(name))
                assert limit.evaluate(inputs={"radius": 1e-6}) == pytest.approx(
                    2.5e-6 * scale
                )

                distribution = values[
                    f"{phase}{electrode} area-weighted particle-size distribution [m-1]"
                ]
                sample = pybamm.Scalar(2e-6)
                expected = pybamm.parameters.size_distribution_parameters.lognormal(
                    sample, scale * 1e-6, 0.3 * scale * 1e-6
                )
                assert distribution(sample).evaluate(
                    inputs={"radius": 1e-6}
                ) == pytest.approx(expected.evaluate())

    def test_invalid_input_as_raises(self):
        values = pybamm.ParameterValues("Chen2020")
        with pytest.raises(
            ValueError,
            match="input_as must be 'area', 'number', or 'volume'",
        ):
            pybamm.get_size_distribution_parameters(values, input_as="mass")

    @pytest.mark.parametrize("input_as", ["area", "number", "volume"])
    def test_explicit_limits_stay_relative_to_input_mean(self, input_as):
        r_n_av = 5e-6
        r_p_av = 4e-6
        values = pybamm.lithium_ion.BaseModel().default_parameter_values
        values = pybamm.get_size_distribution_parameters(
            values,
            R_n_av=r_n_av,
            R_p_av=r_p_av,
            sd_n=0.3,
            sd_p=0.3,
            R_min_n=0.8,
            R_max_n=1.2,
            R_min_p=0.5,
            R_max_p=1.5,
            input_as=input_as,
        )
        assert values["Negative minimum particle radius [m]"] == pytest.approx(
            0.8 * r_n_av
        )
        assert values["Negative maximum particle radius [m]"] == pytest.approx(
            1.2 * r_n_av
        )
        assert values["Positive minimum particle radius [m]"] == pytest.approx(
            0.5 * r_p_av
        )
        assert values["Positive maximum particle radius [m]"] == pytest.approx(
            1.5 * r_p_av
        )

        # Also check composite branches preserve explicit limits relative to input mean
        comp = pybamm.ParameterValues("Chen2020_composite")
        comp.update(
            {
                "Primary: Positive particle radius [m]": 1e-6,
                "Secondary: Positive particle radius [m]": 2e-6,
                "Negative particle radius [m]": 1e-6,
            }
        )
        comp = pybamm.get_size_distribution_parameters(
            comp,
            R_n_av_prim=5e-6,
            R_n_av_sec=6e-6,
            R_p_av_prim=3e-6,
            R_p_av_sec=4e-6,
            R_min_n_prim=0.8,
            R_max_n_prim=1.2,
            R_min_n_sec=0.7,
            R_max_n_sec=1.3,
            R_min_p_prim=0.6,
            R_max_p_prim=1.4,
            R_min_p_sec=0.5,
            R_max_p_sec=1.5,
            composite="both",
            input_as=input_as,
        )
        assert comp["Primary: Negative minimum particle radius [m]"] == pytest.approx(
            0.8 * 5e-6
        )
        assert comp["Primary: Negative maximum particle radius [m]"] == pytest.approx(
            1.2 * 5e-6
        )
        assert comp["Secondary: Negative minimum particle radius [m]"] == pytest.approx(
            0.7 * 6e-6
        )
        assert comp["Secondary: Negative maximum particle radius [m]"] == pytest.approx(
            1.3 * 6e-6
        )
        assert comp["Primary: Positive minimum particle radius [m]"] == pytest.approx(
            0.6 * 3e-6
        )
        assert comp["Primary: Positive maximum particle radius [m]"] == pytest.approx(
            1.4 * 3e-6
        )
        assert comp["Secondary: Positive minimum particle radius [m]"] == pytest.approx(
            0.5 * 4e-6
        )
        assert comp["Secondary: Positive maximum particle radius [m]"] == pytest.approx(
            1.5 * 4e-6
        )
