#
# Tests for the heat-of-mixing OCP boundary conditions
#
import pytest

import pybamm
from pybamm.models.submodels.thermal.base_thermal import BaseThermal

MODELS = [pybamm.lithium_ion.SPM, pybamm.lithium_ion.DFN, pybamm.lithium_ion.MPM]


def build(model_class):
    # the boundary conditions give the finite volume gradient of U_eq its edges
    model = model_class({"thermal": "lumped", "heat of mixing": "true"})
    particles = [d for d in model.default_spatial_methods if d.endswith("particle")]
    pybamm.Simulation(
        model,
        submesh_types={
            **model.default_submesh_types,
            **dict.fromkeys(particles, pybamm.Uniform1DSubMesh),
        },
        spatial_methods={
            **model.default_spatial_methods,
            **{domain: pybamm.FiniteVolume() for domain in particles},
        },
    ).build()


def register_bcs_on(key):
    def integrand(self, N_s, U_eq, U_surf):
        self._heat_of_mixing_bcs[key(U_eq)] = {
            "left": (pybamm.Scalar(0), "Neumann"),
            "right": (U_surf, "Dirichlet"),
        }
        return -pybamm.inner(N_s, pybamm.grad(U_eq))

    return integrand


@pytest.mark.parametrize("model_class", MODELS)
class TestHeatOfMixingOCPBoundaryConditions:
    def test_matching_key_builds(self, model_class):
        build(model_class)

    def test_structurally_equal_key_builds(self, model_class, monkeypatch):
        monkeypatch.setattr(
            BaseThermal,
            "_flux_form_mixing_integrand",
            register_bcs_on(lambda U_eq: U_eq.create_copy()),
        )
        build(model_class)

    def test_mismatched_key_raises(self, model_class, monkeypatch):
        monkeypatch.setattr(
            BaseThermal,
            "_flux_form_mixing_integrand",
            register_bcs_on(lambda U_eq: 2 * U_eq),
        )
        with pytest.raises(pybamm.ShapeError):
            build(model_class)

    def test_missing_bcs_raise(self, model_class, monkeypatch):
        monkeypatch.setattr(
            BaseThermal,
            "_flux_form_mixing_integrand",
            lambda self, N_s, U_eq, U_surf: -pybamm.inner(N_s, pybamm.grad(U_eq)),
        )
        with pytest.raises(pybamm.ShapeError):
            build(model_class)
