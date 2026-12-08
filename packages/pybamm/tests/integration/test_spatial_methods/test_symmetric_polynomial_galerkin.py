#
# Tests for the symmetric polynomial Galerkin spatial method on battery models
#

import numpy as np
import pytest

import pybamm

T_EVAL = [0, 3000]
T_INTERP = np.linspace(0, 3000, 31)


def galerkin_arguments(model):
    particles = [d for d in model.default_spatial_methods if d.endswith("particle")]
    radial = [v for v in model.default_var_pts if v.startswith("r_")]
    return {
        "var_pts": {**model.default_var_pts, **dict.fromkeys(radial, 6)},
        "submesh_types": {
            **model.default_submesh_types,
            **dict.fromkeys(particles, pybamm.SymmetricPolynomialGalerkin1DSubMesh),
        },
        "spatial_methods": {
            **model.default_spatial_methods,
            **{domain: pybamm.SymmetricPolynomialGalerkin() for domain in particles},
        },
    }


def finite_volume_arguments(points):
    def arguments(model):
        particles = [d for d in model.default_spatial_methods if d.endswith("particle")]
        radial = [v for v in model.default_var_pts if v.startswith("r_")]
        return {
            "var_pts": {**model.default_var_pts, **dict.fromkeys(radial, points)},
            "submesh_types": {
                **model.default_submesh_types,
                **dict.fromkeys(particles, pybamm.Uniform1DSubMesh),
            },
            "spatial_methods": {
                **model.default_spatial_methods,
                **{domain: pybamm.FiniteVolume() for domain in particles},
            },
        }

    return arguments


def solve(model, parameter_values, arguments):
    sim = pybamm.Simulation(
        model, parameter_values=parameter_values, **arguments(model)
    )
    return sim.solve(T_EVAL)


class TestSymmetricPolynomialGalerkin:
    @pytest.mark.parametrize(
        "model, parameter_set",
        [
            (pybamm.lithium_ion.SPMe, "Chen2020"),
            (pybamm.lithium_ion.DFN, "Ecker2015"),
        ],
    )
    def test_more_accurate_than_finite_volumes_with_more_states(
        self, model, parameter_set
    ):
        parameter_values = pybamm.ParameterValues(parameter_set)
        voltage = {
            name: solve(model(), parameter_values, arguments)["Voltage [V]"](T_INTERP)
            for name, arguments in (
                ("reference", finite_volume_arguments(100)),
                ("finite volume", finite_volume_arguments(20)),
                ("galerkin", galerkin_arguments),
            )
        }
        galerkin_error = np.abs(voltage["galerkin"] - voltage["reference"]).max()
        finite_volume_error = np.abs(
            voltage["finite volume"] - voltage["reference"]
        ).max()
        assert galerkin_error < finite_volume_error

    def test_heat_of_mixing(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        heat = {}
        for name, arguments in (
            ("reference", finite_volume_arguments(100)),
            ("finite volume", finite_volume_arguments(20)),
            ("galerkin", galerkin_arguments),
        ):
            model = pybamm.lithium_ion.DFN(
                {"thermal": "lumped", "heat of mixing": "true"}
            )
            solution = solve(model, parameter_values, arguments)
            heat[name] = solution["Heat of mixing [W]"](T_INTERP)
        galerkin_error = np.abs(heat["galerkin"] - heat["reference"]).max()
        finite_volume_error = np.abs(heat["finite volume"] - heat["reference"]).max()
        assert galerkin_error < finite_volume_error

    def test_particle_size_distribution(self):
        parameter_values = pybamm.get_size_distribution_parameters(
            pybamm.ParameterValues("Marquis2019")
        )
        model = pybamm.lithium_ion.DFN({"particle size": "distribution"})
        solution = solve(model, parameter_values, galerkin_arguments)
        for name in (
            "Negative particle flux [mol.m-2.s-1]",
            "Positive particle flux [mol.m-2.s-1]",
        ):
            assert np.all(np.isfinite(solution[name](T_INTERP)))
        lithium = solution["Total lithium in particles [mol]"](T_INTERP)
        np.testing.assert_allclose(lithium, lithium[0], rtol=1e-10)
