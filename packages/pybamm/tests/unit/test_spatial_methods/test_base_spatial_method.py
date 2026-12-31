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

    @pytest.mark.parametrize("block_format", ["dense", "csr", "coo", "csc", "dia"])
    @pytest.mark.parametrize("repeats", [0, 1, 3])
    def test_block_diagonal(self, block_format, repeats):
        from scipy.sparse import csc_matrix, dia_matrix

        dense_block = np.array([[1.0, -2.0, 0.0], [0.0, 3.0, 4.0]])
        block = {
            "dense": dense_block,
            "csr": csr_matrix(dense_block),
            "coo": coo_matrix(dense_block),
            "csc": csc_matrix(dense_block),
            "dia": dia_matrix(dense_block),
        }[block_format]

        matrix = pybamm.SpatialMethod._block_diagonal(block, repeats)

        assert issparse(matrix)
        assert matrix.format == "csr"
        assert matrix.dtype == np.float64
        assert matrix.has_sorted_indices
        assert matrix.has_canonical_format
        if repeats == 0:
            assert matrix.shape == (0, 0)
        else:
            np.testing.assert_array_equal(
                matrix.toarray(), block_diag(*[dense_block] * repeats)
            )

    def test_block_diagonal_edge_cases(self):
        int_block = np.array([[1, 0], [2, 3]], dtype=np.int32)
        mat = pybamm.SpatialMethod._block_diagonal(int_block, 1)
        assert mat.dtype == np.float64
        np.testing.assert_array_equal(mat.toarray(), int_block.astype(np.float64))

        complex_block = np.array([[1.0 + 2.0j, 0.0], [0.0, 3.0j]])
        mat_complex = pybamm.SpatialMethod._block_diagonal(complex_block, 1)
        assert mat_complex.dtype == np.complex128
        np.testing.assert_array_equal(mat_complex.toarray(), complex_block)

        dup_coo = coo_matrix(([1.0, 2.0, 3.0], ([0, 0, 1], [1, 1, 2])), shape=(2, 3))
        mat_dup = pybamm.SpatialMethod._block_diagonal(dup_coo, 1)
        assert mat_dup.has_canonical_format
        expected_dup = np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 3.0]])
        np.testing.assert_array_equal(mat_dup.toarray(), expected_dup)

        zero_block = np.zeros((2, 3))
        mat_zero = pybamm.SpatialMethod._block_diagonal(zero_block, 1)
        assert mat_zero.shape == (2, 3)
        assert mat_zero.nnz == 0

        src = csr_matrix(np.array([[1.0, 2.0], [0.0, 3.0]]))
        mat_single = pybamm.SpatialMethod._block_diagonal(src, 1)
        mat_single[0, 0] = 99.0
        assert src[0, 0] == 1.0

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
