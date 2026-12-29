#
# Test for the base Spatial Method class
#

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.sparse import coo_matrix, csr_matrix, issparse

import pybamm
from tests import (
    get_1p1d_mesh_for_testing,
    get_discretisation_for_testing,
    get_mesh_for_testing,
    get_size_distribution_mesh_for_testing,
)


class TestSpatialMethod:
    def test_basics(self):
        mesh = get_mesh_for_testing()
        spatial_method = pybamm.SpatialMethod()
        spatial_method.build(mesh)
        assert spatial_method.mesh == mesh
        with pytest.raises(NotImplementedError):
            spatial_method.gradient(None, None, None)
        with pytest.raises(NotImplementedError):
            spatial_method.divergence(None, None, None)
        with pytest.raises(NotImplementedError):
            spatial_method.laplacian(None, None, None)
        with pytest.raises(NotImplementedError):
            spatial_method.gradient_squared(None, None, None)
        with pytest.raises(NotImplementedError):
            spatial_method.integral(None, None, None, None)
        with pytest.raises(NotImplementedError):
            spatial_method.indefinite_integral(None, None, None)
        with pytest.raises(NotImplementedError):
            spatial_method.boundary_integral(None, None, None)
        with pytest.raises(NotImplementedError):
            spatial_method.delta_function(None, None)
        with pytest.raises(NotImplementedError):
            spatial_method.internal_neumann_condition(None, None, None, None)
        with pytest.raises(NotImplementedError):
            spatial_method.evaluate_at(None, None, None)

    @pytest.mark.parametrize(
        ("operator", "n_arguments"),
        [
            ("definite_integral_matrix", 1),
            ("one_dimensional_integral", 5),
            ("node_to_edge", 1),
            ("upwind_or_downwind", 4),
            ("boundary_mass_matrix", 2),
        ],
    )
    def test_operator_that_a_method_lacks(self, operator, n_arguments):
        method = pybamm.SpatialMethod()
        with pytest.raises(
            NotImplementedError, match=f"SpatialMethod does not implement {operator}"
        ):
            getattr(method, operator)(*[None] * n_arguments)

    def test_mesh_before_build(self):
        spatial_method = pybamm.SpatialMethod()
        with pytest.raises(pybamm.NotSetUpError, match="no mesh until it is built"):
            spatial_method.mesh
        assert not hasattr(spatial_method, "mesh")

    def test_get_auxiliary_domain_repeats(self):
        # Test the method to read number of repeats from auxiliary domains
        mesh = get_size_distribution_mesh_for_testing()
        spatial_method = pybamm.SpatialMethod()
        spatial_method.build(mesh)

        # No auxiliary domains
        repeats = spatial_method._get_auxiliary_domain_repeats({})
        assert repeats == 1

        # Just secondary domain
        repeats = spatial_method._get_auxiliary_domain_repeats(
            {"secondary": ["negative electrode"]}
        )
        assert repeats == mesh["negative electrode"].npts

        repeats = spatial_method._get_auxiliary_domain_repeats(
            {"secondary": ["negative electrode", "separator"]}
        )
        assert repeats == mesh["negative electrode"].npts + mesh["separator"].npts

        # With tertiary domain
        repeats = spatial_method._get_auxiliary_domain_repeats(
            {
                "secondary": ["negative electrode", "separator"],
                "tertiary": ["current collector"],
            }
        )
        assert (
            repeats
            == (mesh["negative electrode"].npts + mesh["separator"].npts)
            * mesh["current collector"].npts
        )

        # Just tertiary domain
        repeats = spatial_method._get_auxiliary_domain_repeats(
            {"tertiary": ["current collector"]},
        )
        assert repeats == mesh["current collector"].npts

        # With quaternary domain
        repeats = spatial_method._get_auxiliary_domain_repeats(
            {
                "secondary": ["negative particle size"],
                "tertiary": ["negative electrode", "separator"],
                "quaternary": ["current collector"],
            }
        )
        assert (
            repeats
            == mesh["negative particle size"].npts
            * (mesh["negative electrode"].npts + mesh["separator"].npts)
            * mesh["current collector"].npts
        )

    @pytest.mark.parametrize("block_format", ["dense", "csr", "coo"])
    @pytest.mark.parametrize("repeats", [1, 3])
    def test_block_diagonal(self, block_format, repeats):
        dense_block = np.array([[1.0, -2.0, 0.0], [0.0, 3.0, 4.0]])
        block = {
            "dense": dense_block,
            "csr": csr_matrix(dense_block),
            "coo": coo_matrix(dense_block),
        }[block_format]

        matrix = pybamm.SpatialMethod._block_diagonal(block, repeats)

        assert issparse(matrix)
        assert matrix.format == "csr"
        assert matrix.dtype == np.float64
        np.testing.assert_array_equal(
            matrix.toarray(), block_diag(*[dense_block] * repeats)
        )

    def test_spatial_variable_wrong_submesh_kind(self):
        mesh = get_mesh_for_testing()
        mesh["negative electrode"] = pybamm.SubMesh2D(
            np.array([0.0, 1.0]), np.array([0.0, 1.0]), "cartesian"
        )
        spatial_method = pybamm.SpatialMethod()
        spatial_method.build(mesh)
        symbol = pybamm.SpatialVariable("x", ["negative electrode"])
        with pytest.raises(pybamm.DiscretisationError, match=r"SubMesh1D.*SubMesh2D"):
            spatial_method.spatial_variable(symbol)

    def test_discretise_spatial_variable(self):
        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_method = pybamm.SpatialMethod()
        spatial_method.build(mesh)

        # centre
        x1 = pybamm.SpatialVariable("x", ["negative electrode"])
        x2 = pybamm.SpatialVariable("x", ["negative electrode", "separator"])
        r = pybamm.SpatialVariable("r", ["negative particle"])
        for var in [x1, x2, r]:
            var_disc = spatial_method.spatial_variable(var)
            assert isinstance(var_disc, pybamm.Vector)
            np.testing.assert_array_equal(
                var_disc.evaluate()[:, 0], mesh[var.domain].nodes
            )

        # edges
        x1_edge = pybamm.SpatialVariableEdge("x", ["negative electrode"])
        x2_edge = pybamm.SpatialVariableEdge("x", ["negative electrode", "separator"])
        r_edge = pybamm.SpatialVariableEdge("r", ["negative particle"])
        for var in [x1_edge, x2_edge, r_edge]:
            var_disc = spatial_method.spatial_variable(var)
            assert isinstance(var_disc, pybamm.Vector)
            np.testing.assert_array_equal(
                var_disc.evaluate()[:, 0], mesh[var.domain].edges
            )

    def test_boundary_value_checks(self):
        child = pybamm.Symbol("sym", domain=["negative electrode"])
        symbol = pybamm.BoundaryGradient(child, "left")
        mesh = get_mesh_for_testing()
        spatial_method = pybamm.SpatialMethod()
        spatial_method.build(mesh)
        with pytest.raises(TypeError, match=r"Cannot process BoundaryGradient"):
            spatial_method.boundary_value_or_flux(symbol, child)

        # test also symbol "right"
        symbol = pybamm.BoundaryGradient(child, "right")
        with pytest.raises(TypeError, match=r"Cannot process BoundaryGradient"):
            spatial_method.boundary_value_or_flux(symbol, child)

        mesh = get_1p1d_mesh_for_testing()
        spatial_method = pybamm.SpatialMethod()
        spatial_method.build(mesh)
        child = pybamm.Symbol(
            "sym",
            domain=["negative electrode"],
            auxiliary_domains={"secondary": "current collector"},
        )
        symbol = pybamm.BoundaryGradient(child, "left")
        with pytest.raises(NotImplementedError, match=r"Cannot process 2D symbol"):
            spatial_method.boundary_value_or_flux(symbol, child)

    def test_boundary_value_unknown_side(self):
        mesh = get_mesh_for_testing()
        spatial_method = pybamm.SpatialMethod()
        spatial_method.build(mesh)
        child = pybamm.Variable("var", domain=["current collector"])
        symbol = pybamm.BoundaryValue(child, "negative tab")
        with pytest.raises(pybamm.DiscretisationError, match=r"side 'negative tab'"):
            spatial_method.boundary_value_or_flux(symbol, child)

    def test_broadcast_unknown_type(self):
        mesh = get_mesh_for_testing()
        spatial_method = pybamm.SpatialMethod()
        spatial_method.build(mesh)
        domains = {
            "primary": ["negative electrode"],
            "secondary": [],
            "tertiary": [],
        }
        with pytest.raises(
            pybamm.DiscretisationError, match=r"Unknown broadcast type 'sideways'"
        ):
            spatial_method.broadcast(pybamm.Scalar(1), domains, "sideways")

    @pytest.mark.parametrize("child_type", ["interpolant", "time derivative"])
    def test_broadcast_does_not_mutate_child(self, child_type):
        # Broadcasting onto a one-point current collector can simplify back to the
        # child itself, which is shared via the discretisation cache
        disc = get_discretisation_for_testing()
        if child_type == "interpolant":
            times = np.array([0.0, 1800.0])
            temperatures = np.array([298.15, 318.15])
            child = pybamm.Interpolant(times, temperatures, pybamm.t)
            expected = 308.15
        else:
            variable = pybamm.Variable("variable")
            disc.y_slices = {variable: [slice(0, 1)]}
            child = variable.diff(pybamm.t)
            expected = 3.0
        disc_child = disc.process_symbol(child)
        child_domains = {k: list(v) for k, v in disc_child.domains.items()}
        child_id = disc_child.id

        broadcast = disc.process_symbol(
            pybamm.FullBroadcast(child, "current collector")
        )

        assert broadcast is not disc_child
        assert type(broadcast) is type(disc_child)
        assert disc_child.domains == child_domains
        assert disc_child.id == child_id
        assert broadcast.domain == ["current collector"]
        np.testing.assert_allclose(
            broadcast.evaluate(t=900.0, y=np.array([7.0]), y_dot=np.array([3.0])),
            [[expected]],
            rtol=1e-12,
            atol=1e-12,
        )
