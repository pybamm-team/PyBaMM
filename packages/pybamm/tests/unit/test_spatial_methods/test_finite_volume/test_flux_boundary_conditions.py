#
# Test for adding flux boundary conditions in finite volumes class
#

import numpy as np
import pytest

import pybamm
from tests import get_mesh_for_testing


class TestFluxBoundaryConditions:
    @pytest.mark.parametrize(
        "lbc, rbc, expected_lbc, expected_rbc",
        [
            (0, 0, 0, 0),
            (1.5, -3.5, 1.5, -3.5),
            (pybamm.Vector([1]), pybamm.Vector([-3.5]), 1, -3.5),
        ],
    )
    def test_add_flux_boundary_conditions(self, lbc, rbc, expected_lbc, expected_rbc):
        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        # Add flux boundary conditions
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=whole_cell)
        flux = pybamm.Variable("flux", domain=whole_cell)
        disc.set_variable_slices([var])
        discretised_symbol = pybamm.StateVector(*disc.y_slices[var])
        bcs = {
            var: {
                "left": (pybamm.convert_to_symbol(lbc), ("Flux", flux)),
                "right": (pybamm.convert_to_symbol(rbc), ("Flux", flux)),
            }
        }
        # For evaluation
        submesh = mesh[whole_cell]
        y_test = np.linspace(0, 1, submesh.npts)

        sp_meth = pybamm.FiniteVolume()
        sp_meth.build(mesh)

        # Evaluate gradient with flux boundary condtions
        gradient_symbol = sp_meth.gradient(var, discretised_symbol, bcs)

        # Construct gradient from matrix with no extrapolation or boundary conditions
        gradient_matrix = sp_meth.gradient_matrix(var.domain, var.domains)
        gradient_nobc = sp_meth._apply_matrix(gradient_matrix, discretised_symbol)

        # extrapolate at both boundaries at once:
        extrapolated_symbol = sp_meth._extrapolate_gradient_to_boundaries(
            var, gradient_nobc, ["left", "right"], var.domain
        )
        # extrapolate boundaries separately:
        extrapolated_symbol2 = sp_meth._extrapolate_gradient_to_boundaries(
            var, gradient_nobc, ["right"], var.domain
        )
        extrapolated_symbol2 = sp_meth._extrapolate_gradient_to_boundaries(
            var, extrapolated_symbol2, ["left"], var.domain
        )
        np.testing.assert_allclose(
            extrapolated_symbol.evaluate(y=y_test),
            extrapolated_symbol2.evaluate(y=y_test),
        )
        np.testing.assert_allclose(
            extrapolated_symbol.evaluate(y=y_test),
            gradient_symbol.evaluate(y=y_test),
        )

        # No boundary conditions should give the same result since extrapolation is applied for missing bcs
        gradient_symbol2 = sp_meth.gradient(var, discretised_symbol, {})
        np.testing.assert_allclose(
            extrapolated_symbol.evaluate(y=y_test), gradient_symbol2.evaluate(y=y_test)
        )

        # Add flux boundary conditions and check that the values are correct
        flux_bc_symbol = sp_meth.add_flux_values(flux, gradient_symbol, bcs)
        evaluated_flux_bc = flux_bc_symbol.evaluate(y=y_test)
        assert np.isclose(evaluated_flux_bc[0], expected_lbc)
        assert np.isclose(evaluated_flux_bc[-1], expected_rbc)
        np.testing.assert_allclose(
            gradient_nobc.evaluate(y=y_test), evaluated_flux_bc[1:-1], atol=1e-12
        )

    def _setup_model(self, no_simplification):
        model = pybamm.BaseModel()
        # model variables
        u = pybamm.Variable("u", domain="domain")
        D = pybamm.Parameter("D")
        u0 = pybamm.Parameter("u0")

        params = pybamm.ParameterValues({"D": 5, "u0": 0})

        # governing equations
        N = -D * pybamm.grad(u)  # flux
        dudt = -pybamm.div(N, no_simplification=no_simplification)
        model.rhs = {u: dudt}

        model.initial_conditions = {u: u0}

        model.boundary_conditions = {
            u: {
                "left": (pybamm.Scalar(0), ("Flux", N)),
                "right": (pybamm.Scalar(3), ("Flux", N)),
            }
        }
        return model, params

    @pytest.mark.parametrize("no_simplification", [True, False])
    def test_process_model_with_flux_bc(self, no_simplification):
        model, params = self._setup_model(no_simplification)
        params.process_model(model)
        processed_u = next(iter(model.rhs))
        divergence = (
            model.rhs[processed_u].child
            if no_simplification
            else model.rhs[processed_u]
        )
        assert isinstance(divergence, pybamm.Divergence)
        processed_flux = divergence.child

        # Check that the flux in the divergence is the same as the flux in the boundary conditions
        # if and only if no_simplification is True.
        for side in ("left", "right"):
            assert (
                model.boundary_conditions[processed_u][side][1][1] is processed_flux
                if no_simplification
                else model.boundary_conditions[processed_u][side][1][1]
                is not processed_flux
            )

    @pytest.mark.parametrize("delayed", [True, False])
    def test_discretisation_with_nonmatching_flux(self, delayed):
        model, params = self._setup_model(False)
        geometry = pybamm.Geometry(
            {"domain": {"x": {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}}
        )
        params.process_model(model)
        params.process_geometry(geometry)

        submesh_types = {"domain": pybamm.Uniform1DSubMesh}
        var_pts = {"x": 20}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        spatial_methods = {"domain": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        with pytest.raises(
            pybamm.ModelError,
            match="There is no matching flux for the flux boundary condition for",
        ):
            disc.process_model(model, delayed_variable_processing=delayed)

    def test_discretisation_finds_a_shared_flux(self):
        # Each node is checked once, however many terms share it
        model, params = self._setup_model(True)
        geometry = pybamm.Geometry(
            {"domain": {"x": {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}}
        )
        params.process_model(model)
        params.process_geometry(geometry)
        u, dudt = next(iter(model.rhs.items()))
        model.rhs = {u: dudt + 0.5 * dudt}
        divergences = [
            symbol
            for symbol in model.rhs[u].pre_order()
            if isinstance(symbol, pybamm.Divergence)
        ]
        assert len(divergences) == 2
        assert divergences[0] is divergences[1]

        mesh = pybamm.Mesh(geometry, {"domain": pybamm.Uniform1DSubMesh}, {"x": 20})
        disc = pybamm.Discretisation(mesh, {"domain": pybamm.FiniteVolume()})
        disc.process_model(model)
