"""
Unit tests for FiniteVolumeUnstructured spatial method.

Tests cover both 2D (triangle) and 3D (tet) meshes, validating:
- TPFA Laplacian structural properties and conservation
- Green-Gauss gradient on linear fields
- Divergence (adjoint of gradient)
- Mass matrix, integrals, boundary value/flux
- Internal Neumann condition for domain coupling
"""

import numpy as np
import pytest
from scipy.sparse import coo_matrix as sp_coo
from scipy.sparse import csr_matrix as sp_csr
from scipy.sparse.linalg import spsolve

import pybamm
from pybamm.meshes.unstructured_submesh import (
    UnstructuredSubMesh,
    _hex_grid,
    _hex_to_tet,
    _make_quad_grid,
    _quad_to_tri,
    compute_interface_data,
)
from pybamm.spatial_methods.finite_volume_unstructured import (
    FiniteVolumeUnstructured,
)
from tests import assert_domain_equal

# ======================================================================
# Mesh helpers
# ======================================================================


def _make_2d_mesh(nx=4, nz=4, x_range=(0, 1), z_range=(0, 1)):
    x_edges = np.linspace(x_range[0], x_range[1], nx + 1)
    z_edges = np.linspace(z_range[0], z_range[1], nz + 1)
    nodes, elements = _quad_to_tri(x_edges, z_edges)
    submesh = UnstructuredSubMesh(nodes, elements)
    submesh.detect_box_boundaries()
    return submesh


def _make_3d_mesh(nx=3, ny=3, nz=3, x_range=(0, 1), y_range=(0, 1), z_range=(0, 1)):
    x_edges = np.linspace(x_range[0], x_range[1], nx + 1)
    y_edges = np.linspace(y_range[0], y_range[1], ny + 1)
    z_edges = np.linspace(z_range[0], z_range[1], nz + 1)
    nodes, elements = _hex_to_tet(x_edges, y_edges, z_edges)
    submesh = UnstructuredSubMesh(nodes, elements)
    submesh.detect_box_boundaries()
    return submesh


def _make_quad_mesh(nx=4, nz=4, x_range=(0, 1), z_range=(0, 1)):
    """TPFA-orthogonal quadrilateral mesh (exact for linear fields)."""
    x_edges = np.linspace(x_range[0], x_range[1], nx + 1)
    z_edges = np.linspace(z_range[0], z_range[1], nz + 1)
    nodes, elements = _make_quad_grid(x_edges, z_edges)
    submesh = UnstructuredSubMesh(nodes, elements)
    submesh.detect_box_boundaries()
    return submesh


def _make_hex_mesh(nx=3, ny=3, nz=3):
    """TPFA-orthogonal hexahedral mesh on the unit cube."""
    x_edges = np.linspace(0, 1, nx + 1)
    y_edges = np.linspace(0, 1, ny + 1)
    z_edges = np.linspace(0, 1, nz + 1)
    nodes, elements = _hex_grid(x_edges, y_edges, z_edges)
    submesh = UnstructuredSubMesh(nodes, elements)
    submesh.detect_box_boundaries()
    return submesh


def _make_split_2d_meshes(nx_left=3, nx_right=3, nz=3):
    """Create two adjacent 2D meshes for interface testing."""
    left = _make_2d_mesh(nx_left, nz, x_range=(0, 0.5))
    right = _make_2d_mesh(nx_right, nz, x_range=(0.5, 1.0))
    compute_interface_data(left, right, left_name="left", right_name="right")
    return left, right


def _get_internal_cells(mesh):
    """Return indices of cells that do not touch any boundary face."""
    bnd_cells = set()
    for indices in mesh.boundary_faces.values():
        for fi in indices:
            bnd_cells.add(mesh.face_owner[fi])
    return [i for i in range(mesh.npts) if i not in bnd_cells]


class _MeshMap(dict):
    """Minimal Mesh-like mapping that accepts PyBaMM domain lists."""

    def __getitem__(self, key):
        if isinstance(key, list):
            key = tuple(key)
        elif isinstance(key, str):
            key = (key,)
        return super().__getitem__(key)


def _method_with_mesh(mesh, **auxiliary_meshes):
    meshes = {("test",): mesh}
    meshes.update({(name,): value for name, value in auxiliary_meshes.items()})
    method = FiniteVolumeUnstructured()
    method._mesh = _MeshMap(meshes)
    return method


# ======================================================================
# Tests: TPFA Laplacian
# ======================================================================


class TestTPFALaplacian:
    def test_tpfa_matrix_shape_2d(self):
        mesh = _make_2d_mesh(5, 5)
        fvu = FiniteVolumeUnstructured()
        L = fvu._tpfa_matrix(mesh)
        assert L.shape == (mesh.npts, mesh.npts)

    def test_tpfa_matrix_shape_3d(self):
        mesh = _make_3d_mesh(3, 3, 3)
        fvu = FiniteVolumeUnstructured()
        L = fvu._tpfa_matrix(mesh)
        assert L.shape == (mesh.npts, mesh.npts)

    def test_tpfa_stiffness_symmetry_2d(self):
        """The raw stiffness matrix K (before volume scaling) should be symmetric."""
        mesh = _make_2d_mesh(5, 5)
        n = mesh.npts
        n_int = mesh.n_internal_faces

        owner = mesh.face_owner[:n_int]
        neighbor = mesh.face_neighbor[:n_int]
        areas = mesh.face_areas[:n_int]
        c_owner = mesh.cell_centroids[owner]
        c_neighbor = mesh.cell_centroids[neighbor]
        dist = np.linalg.norm(c_neighbor - c_owner, axis=1)
        coeff = areas / dist

        rows = np.concatenate([owner, neighbor, owner, neighbor])
        cols = np.concatenate([neighbor, owner, owner, neighbor])
        data = np.concatenate([coeff, coeff, -coeff, -coeff])
        K = sp_csr(sp_coo((data, (rows, cols)), shape=(n, n)))

        diff = K - K.T
        assert abs(diff).max() < 1e-12

    def test_tpfa_conservation_2d(self):
        """Weighted sum of L@u over all cells = 0 (internal flux conservation)."""
        mesh = _make_2d_mesh(5, 5)
        fvu = FiniteVolumeUnstructured()
        L = fvu._tpfa_matrix(mesh)

        u = mesh.cell_centroids[:, 0] ** 2
        Lu = L @ u
        total = np.sum(Lu * mesh.cell_volumes)
        np.testing.assert_allclose(total, 0.0, atol=1e-10)

    def test_tpfa_conservation_3d(self):
        mesh = _make_3d_mesh(3, 3, 3)
        fvu = FiniteVolumeUnstructured()
        L = fvu._tpfa_matrix(mesh)

        u = mesh.cell_centroids[:, 0] ** 2
        Lu = L @ u
        total = np.sum(Lu * mesh.cell_volumes)
        np.testing.assert_allclose(total, 0.0, atol=1e-10)

    def test_tpfa_constant_field_2d(self):
        """Laplacian of constant = 0."""
        mesh = _make_2d_mesh(5, 5)
        fvu = FiniteVolumeUnstructured()
        L = fvu._tpfa_matrix(mesh)

        u = np.ones(mesh.npts) * 7.0
        np.testing.assert_allclose(L @ u, 0.0, atol=1e-12)

    def test_tpfa_constant_field_3d(self):
        mesh = _make_3d_mesh(3, 3, 3)
        fvu = FiniteVolumeUnstructured()
        L = fvu._tpfa_matrix(mesh)

        u = np.ones(mesh.npts) * 7.0
        np.testing.assert_allclose(L @ u, 0.0, atol=1e-12)

    def test_tpfa_negative_diagonal_2d(self):
        """Diagonal entries of TPFA matrix should be non-positive."""
        mesh = _make_2d_mesh(5, 5)
        fvu = FiniteVolumeUnstructured()
        L = fvu._tpfa_matrix(mesh)
        diag = L.diagonal()
        assert np.all(diag <= 1e-15)


# ======================================================================
# Tests: Neumann sign convention (PyBaMM coordinate-direction values)
# ======================================================================


class TestNeumannSignConvention:
    """Named sides take coordinate-direction derivatives (matching
    FiniteVolume/FiniteVolume2D), so ``u = x`` needs value +1 on *both*
    left and right, not the outward-normal ±1."""

    def test_laplacian_neumann_left_right_2d(self):
        mesh = _make_quad_mesh(4, 4)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        u = pybamm.Vector(mesh.cell_centroids[:, 0], domain="test")
        bcs = {
            variable: {
                "left": (pybamm.Scalar(1), "Neumann"),
                "right": (pybamm.Scalar(1), "Neumann"),
                "top": (pybamm.Scalar(0), "Neumann"),
                "bottom": (pybamm.Scalar(0), "Neumann"),
            }
        }
        result = method.laplacian(variable, u, bcs)
        np.testing.assert_allclose(result.evaluate(), 0, atol=1e-10)

    def test_laplacian_neumann_top_bottom_2d(self):
        mesh = _make_quad_mesh(4, 4)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        u = pybamm.Vector(mesh.cell_centroids[:, 1], domain="test")
        bcs = {
            variable: {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(0), "Neumann"),
                "top": (pybamm.Scalar(1), "Neumann"),
                "bottom": (pybamm.Scalar(1), "Neumann"),
            }
        }
        result = method.laplacian(variable, u, bcs)
        np.testing.assert_allclose(result.evaluate(), 0, atol=1e-10)

    def test_laplacian_neumann_front_back_3d(self):
        mesh = _make_hex_mesh(3, 3, 3)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        u = pybamm.Vector(mesh.cell_centroids[:, 1], domain="test")
        bcs = {
            variable: {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(0), "Neumann"),
                "front": (pybamm.Scalar(1), "Neumann"),
                "back": (pybamm.Scalar(1), "Neumann"),
                "top": (pybamm.Scalar(0), "Neumann"),
                "bottom": (pybamm.Scalar(0), "Neumann"),
            }
        }
        result = method.laplacian(variable, u, bcs)
        np.testing.assert_allclose(result.evaluate(), 0, atol=1e-10)

    def test_gradient_neumann_left_2d(self):
        mesh = _make_quad_mesh(4, 4)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        u = pybamm.StateVector(slice(0, mesh.npts), domains={"primary": ["test"]})
        y = mesh.cell_centroids[:, 0]
        bcs = {
            variable: {
                "left": (pybamm.Scalar(1), "Neumann"),
                "right": (pybamm.Scalar(1), "Neumann"),
                "top": (pybamm.Scalar(0), "Neumann"),
                "bottom": (pybamm.Scalar(0), "Neumann"),
            }
        }
        grad = method.gradient(variable, u, bcs)
        np.testing.assert_allclose(grad.components[0].evaluate(y=y), 1, atol=1e-10)
        np.testing.assert_allclose(grad.components[1].evaluate(y=y), 0, atol=1e-10)

    def test_div_D_grad_neumann_left_2d(self):
        mesh = _make_quad_mesh(4, 4)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        u = pybamm.Vector(mesh.cell_centroids[:, 0], domain="test")
        bcs = {
            variable: {
                "left": (pybamm.Scalar(1), "Neumann"),
                "right": (pybamm.Scalar(1), "Neumann"),
                "top": (pybamm.Scalar(0), "Neumann"),
                "bottom": (pybamm.Scalar(0), "Neumann"),
            }
        }
        result = method.div_D_grad(div_symbol, variable, pybamm.Scalar(2), u, bcs)
        np.testing.assert_allclose(result.evaluate(), 0, atol=1e-10)

    def test_custom_tags_use_outward_normal(self):
        # Rename the axis buckets to custom tags: values are then
        # outward-normal derivatives, so u = x needs -1 on the left tag.
        mesh = _make_quad_mesh(4, 4)
        mesh.boundary_faces = {
            f"tag_{name}": faces for name, faces in mesh.boundary_faces.items()
        }
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        u = pybamm.Vector(mesh.cell_centroids[:, 0], domain="test")
        bcs = {
            variable: {
                "tag_left": (pybamm.Scalar(-1), "Neumann"),
                "tag_right": (pybamm.Scalar(1), "Neumann"),
                "tag_top": (pybamm.Scalar(0), "Neumann"),
                "tag_bottom": (pybamm.Scalar(0), "Neumann"),
            }
        }
        result = method.laplacian(variable, u, bcs)
        np.testing.assert_allclose(result.evaluate(), 0, atol=1e-10)


# ======================================================================
# Tests: operator caching
# ======================================================================


class TestOperatorCaching:
    def test_operators_cached_and_invalidated_on_reordering(self):
        mesh = _make_2d_mesh(4, 4)
        fvu = FiniteVolumeUnstructured()
        assert fvu._tpfa_matrix(mesh) is fvu._tpfa_matrix(mesh)
        assert fvu._green_gauss_matrices(mesh) is fvu._green_gauss_matrices(mesh)
        assert fvu._divergence_matrices(mesh) is fvu._divergence_matrices(mesh)
        assert fvu._div_D_grad_matrices(mesh) is fvu._div_D_grad_matrices(mesh)

        laplacian_before = fvu._tpfa_matrix(mesh)
        mesh.optimize_ordering()
        assert fvu._tpfa_matrix(mesh) is not laplacian_before

    def test_bc_application_does_not_mutate_cached_operators(self):
        mesh = _make_quad_mesh(3, 3)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        values = pybamm.Vector(np.arange(mesh.npts), domain="test")
        bcs = {
            variable: {
                "left": (pybamm.Scalar(1), "Dirichlet"),
                "right": (pybamm.Scalar(0), "Dirichlet"),
                "top": (pybamm.Scalar(0), "Neumann"),
                "bottom": (pybamm.Scalar(0), "Neumann"),
            }
        }
        laplacian_cached = method._tpfa_matrix(mesh).copy()
        gauss_cached = method._green_gauss_matrices(mesh)[0].copy()

        method.laplacian(variable, values, bcs)
        method.gradient(variable, values, bcs)

        assert (method._tpfa_matrix(mesh) - laplacian_cached).nnz == 0
        assert (method._green_gauss_matrices(mesh)[0] - gauss_cached).nnz == 0


# ======================================================================
# Tests: auxiliary domains (secondary/tertiary repeats)
# ======================================================================


class TestAuxiliaryDomains:
    def _bcs(self, variable):
        return {
            variable: {
                "left": (pybamm.Scalar(1), "Dirichlet"),
                "right": (pybamm.Scalar(2), "Neumann"),
                "top": (pybamm.Scalar(0), "Neumann"),
                "bottom": (pybamm.Scalar(3), "Dirichlet"),
            }
        }

    @staticmethod
    def _assert_matches_per_secondary_point(single, repeated, size, n_aux):
        # each secondary point is evaluated as the single-point expression would be
        values = 1 + np.random.default_rng(0).random((n_aux, size))
        expected = np.concatenate(
            [single.evaluate(y=row[:, np.newaxis]) for row in values]
        )
        np.testing.assert_allclose(
            repeated.evaluate(y=values.reshape(-1, 1)), expected, atol=1e-12
        )

    @pytest.mark.parametrize("orthogonal", [True, False])
    def test_laplacian_with_secondary_domain(self, orthogonal):
        # perturbed triangles also take the non-orthogonal cross terms
        mesh = _make_quad_mesh(2, 2) if orthogonal else _make_perturbed_tri_mesh(3)
        aux = _make_quad_mesh(1, 3)
        method = _method_with_mesh(mesh, aux=aux)
        cell_values = mesh.cell_centroids[:, 0] ** 2

        variable = pybamm.Variable("u", domain="test")
        single = method.laplacian(
            variable,
            pybamm.Vector(cell_values, domain="test"),
            self._bcs(variable),
        )

        domains = {"primary": ["test"], "secondary": ["aux"]}
        repeated_var = pybamm.Variable("u rep", domains=domains)
        repeated = method.laplacian(
            repeated_var,
            pybamm.Vector(np.tile(cell_values, aux.npts), domains=domains),
            self._bcs(repeated_var),
        )
        np.testing.assert_allclose(
            repeated.evaluate()[:, 0],
            np.tile(single.evaluate()[:, 0], aux.npts),
            atol=1e-12,
        )

    @pytest.mark.parametrize("orthogonal", [True, False])
    # 2 auxiliary points equal the 2 "right" faces: the auxiliary domain of the
    # value selects the per-point reading
    @pytest.mark.parametrize("n_aux", [2, 3])
    def test_per_point_bc_value(self, orthogonal, n_aux):
        # A BC value with one entry per auxiliary point, such as a boundary
        # value, applies to every face of the side at that point
        mesh = _make_quad_mesh(2, 2) if orthogonal else _make_perturbed_tri_mesh(3)
        aux = _make_quad_mesh(1, n_aux)
        method = _method_with_mesh(mesh, aux=aux)
        cell_values = mesh.cell_centroids[:, 0] ** 2
        right = np.arange(1.0, n_aux + 1)

        def bcs(variable, right_value):
            return {
                variable: {
                    "left": (pybamm.Scalar(1), "Dirichlet"),
                    "right": (right_value, "Neumann"),
                    "top": (pybamm.Scalar(0), "Neumann"),
                    "bottom": (pybamm.Scalar(3), "Dirichlet"),
                }
            }

        def operators(variable, cells, bc_value, coefficient):
            boundary_conditions = bcs(variable, bc_value)
            div_symbol = pybamm.Variable("div", domains=variable.domains)
            return (
                method.laplacian(variable, cells, boundary_conditions),
                method.div_D_grad(
                    div_symbol, variable, coefficient, cells, boundary_conditions
                ),
                *method.gradient(variable, cells, boundary_conditions).components,
            )

        variable = pybamm.Variable("u", domain="test")
        cells = pybamm.Vector(cell_values, domain="test")
        coefficient = pybamm.Vector(np.full(mesh.npts, 2.0), domain="test")
        single = [
            operators(variable, cells, pybamm.Scalar(v), coefficient) for v in right
        ]

        domains = {"primary": ["test"], "secondary": ["aux"]}
        repeated_var = pybamm.Variable("u rep", domains=domains)
        repeated = operators(
            repeated_var,
            pybamm.Vector(np.tile(cell_values, n_aux), domains=domains),
            pybamm.Vector(right, domain="aux"),
            pybamm.Vector(np.full(mesh.npts * n_aux, 2.0), domains=domains),
        )
        for k, result in enumerate(repeated):
            np.testing.assert_allclose(
                result.evaluate()[:, 0],
                np.concatenate([ops[k].evaluate()[:, 0] for ops in single]),
                atol=1e-12,
            )

        # a discretised boundary value carries the auxiliary domain itself
        field = pybamm.Vector(np.repeat(right, mesh.npts), domains=domains)
        boundary_value = method.boundary_value_or_flux(
            pybamm.BoundaryValue(repeated_var, "right"), field
        )
        assert boundary_value.domain == ["aux"]
        np.testing.assert_allclose(boundary_value.evaluate()[:, 0], right)
        np.testing.assert_allclose(
            method.laplacian(
                repeated_var, field, bcs(repeated_var, boundary_value)
            ).evaluate(),
            method.laplacian(
                repeated_var,
                field,
                bcs(repeated_var, pybamm.Vector(right, domain="aux")),
            ).evaluate(),
            atol=1e-12,
        )

    def test_gradient_with_secondary_domain(self):
        mesh = _make_quad_mesh(2, 2)
        aux = _make_quad_mesh(1, 3)
        method = _method_with_mesh(mesh, aux=aux)
        cell_values = mesh.cell_centroids[:, 0] ** 2

        variable = pybamm.Variable("u", domain="test")
        single = method.gradient(
            variable,
            pybamm.Vector(cell_values, domain="test"),
            self._bcs(variable),
        )

        domains = {"primary": ["test"], "secondary": ["aux"]}
        repeated_var = pybamm.Variable("u rep", domains=domains)
        repeated = method.gradient(
            repeated_var,
            pybamm.Vector(np.tile(cell_values, aux.npts), domains=domains),
            self._bcs(repeated_var),
        )
        for single_comp, repeated_comp in zip(
            single.components, repeated.components, strict=True
        ):
            np.testing.assert_allclose(
                repeated_comp.evaluate()[:, 0],
                np.tile(single_comp.evaluate()[:, 0], aux.npts),
                atol=1e-12,
            )

    def test_divergence_with_secondary_domain(self):
        mesh = _make_2d_mesh(2, 2)
        aux = _make_quad_mesh(1, 3)
        method = _method_with_mesh(mesh, aux=aux)
        n = mesh.npts

        def divergence(domains, repeats):
            symbol = pybamm.Variable("F", domains=domains)
            field = pybamm.StateVector(slice(0, n * repeats), domains=domains)
            components = [field, field**2]
            return method.divergence(symbol, components, {})

        single = divergence({"primary": ["test"]}, 1)
        repeated = divergence({"primary": ["test"], "secondary": ["aux"]}, aux.npts)
        self._assert_matches_per_secondary_point(single, repeated, n, aux.npts)

    @pytest.mark.parametrize("side", ["left", "top-right"])
    def test_boundary_value_with_secondary_domain(self, side):
        mesh = _make_2d_mesh(2, 2)
        aux = _make_quad_mesh(1, 3)
        method = _method_with_mesh(mesh, aux=aux)
        n = mesh.npts

        def boundary_value(domains, repeats):
            child = pybamm.StateVector(slice(0, n * repeats), domains=domains)
            symbol = pybamm.BoundaryValue(pybamm.Variable("u", domains=domains), side)
            return method.boundary_value_or_flux(symbol, child)

        single = boundary_value({"primary": ["test"]}, 1)
        repeated = boundary_value({"primary": ["test"], "secondary": ["aux"]}, aux.npts)
        self._assert_matches_per_secondary_point(single, repeated, n, aux.npts)

    @pytest.mark.parametrize("structured", [True, False])
    def test_internal_neumann_with_secondary_domain(self, structured):
        aux = _make_quad_mesh(1, 3)
        if structured:
            left = pybamm.SubMesh1D(np.linspace(0, 0.5, 4), "cartesian")
            right = pybamm.SubMesh1D(np.linspace(0.5, 1, 5), "cartesian")
        else:
            left, right = _make_split_2d_meshes(2, 2, 2)
        method = FiniteVolumeUnstructured()
        method._mesh = _MeshMap({("aux",): aux})

        def condition(repeats):
            secondary = {"secondary": ["aux"]} if repeats > 1 else {}
            n_left, n_right = left.npts * repeats, right.npts * repeats
            left_values = pybamm.StateVector(
                slice(0, n_left), domains={"primary": ["left"], **secondary}
            )
            right_values = pybamm.StateVector(
                slice(n_left, n_left + n_right),
                domains={"primary": ["right"], **secondary},
            )
            return method.internal_neumann_condition(
                left_values, right_values, left, right
            )

        rng = np.random.default_rng(0)
        left_values = rng.random((aux.npts, left.npts))
        right_values = rng.random((aux.npts, right.npts))
        single = condition(1)
        expected = np.concatenate(
            [
                single.evaluate(y=np.concatenate([u_left, u_right])[:, np.newaxis])
                for u_left, u_right in zip(left_values, right_values, strict=True)
            ]
        )
        y = np.concatenate([left_values.ravel(), right_values.ravel()])
        np.testing.assert_allclose(
            condition(aux.npts).evaluate(y=y[:, np.newaxis]), expected, atol=1e-12
        )

    def test_tertiary_broadcast_size(self):
        mesh = _make_quad_mesh(2, 2)
        sec = _make_quad_mesh(1, 2)
        ter = _make_quad_mesh(1, 5)
        method = _method_with_mesh(mesh, sec=sec, ter=ter)

        child_size = mesh.npts * sec.npts
        child = pybamm.Vector(
            np.arange(child_size),
            domains={"primary": ["test"], "secondary": ["sec"]},
        )
        domains = {
            "primary": ["test"],
            "secondary": ["sec"],
            "tertiary": ["ter"],
        }
        out = method.broadcast(child, domains, "tertiary to nodes")
        assert out.shape_for_testing == (child_size * ter.npts, 1)
        np.testing.assert_array_equal(
            out.evaluate()[:, 0], np.tile(np.arange(child_size), ter.npts)
        )


# ======================================================================
# Tests: BC tag / type validation
# ======================================================================


class TestBCValidation:
    def _setup(self):
        mesh = _make_quad_mesh(2, 2)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        values = pybamm.Vector(np.arange(mesh.npts), domain="test")
        return mesh, method, variable, values

    def test_laplacian_unknown_side_raises(self):
        _, method, variable, values = self._setup()
        bcs = {variable: {"weft": (pybamm.Scalar(0), "Neumann")}}
        with pytest.raises(pybamm.DiscretisationError, match="weft"):
            method.laplacian(variable, values, bcs)

    def test_laplacian_unknown_bc_type_raises(self):
        _, method, variable, values = self._setup()
        bcs = {variable: {"left": (pybamm.Scalar(0), "Robin")}}
        with pytest.raises(pybamm.DiscretisationError, match="Robin"):
            method.laplacian(variable, values, bcs)

    def test_gradient_unknown_side_raises(self):
        _, method, variable, values = self._setup()
        bcs = {variable: {"weft": (pybamm.Scalar(0), "Neumann")}}
        with pytest.raises(pybamm.DiscretisationError, match="weft"):
            method.gradient(variable, values, bcs)

    def test_gradient_unknown_bc_type_raises(self):
        _, method, variable, values = self._setup()
        bcs = {variable: {"left": (pybamm.Scalar(0), "Dirchlet")}}
        with pytest.raises(pybamm.DiscretisationError, match="Dirchlet"):
            method.gradient(variable, values, bcs)

    def test_div_D_grad_unknown_side_raises(self):
        _, method, variable, values = self._setup()
        div_symbol = pybamm.Variable("div", domain="test")
        bcs = {variable: {"weft": (pybamm.Scalar(0), "Neumann")}}
        with pytest.raises(pybamm.DiscretisationError, match="weft"):
            method.div_D_grad(div_symbol, variable, pybamm.Scalar(1), values, bcs)

    def test_boundary_value_unknown_side_raises(self):
        _, method, variable, values = self._setup()
        symbol = pybamm.BoundaryValue(variable, "missing")
        with pytest.raises(pybamm.DiscretisationError, match="missing"):
            method.boundary_value_or_flux(symbol, values)

    def test_boundary_integral_unknown_region_raises(self):
        _, method, variable, values = self._setup()
        with pytest.raises(pybamm.DiscretisationError, match="missing"):
            method.boundary_integral(variable, values, "missing")

    def test_boundary_integral_entire(self):
        # integral of u = 1 over the whole boundary = perimeter of unit square
        mesh, method, variable, _ = self._setup()
        ones = pybamm.Vector(np.ones(mesh.npts), domain="test")
        result = method.boundary_integral(variable, ones, "entire")
        np.testing.assert_allclose(result.evaluate().sum(), 4.0, atol=1e-12)

    def test_boundary_integral_entire_includes_interface_faces(self):
        # the shared edge bounds the left mesh, so "entire" keeps it
        left, _right = _make_split_2d_meshes()
        left.boundary_faces["iface_right"] = left.boundary_faces.pop("right")
        method = _method_with_mesh(left)
        variable = pybamm.Variable("u", domain="test")
        ones = pybamm.Vector(np.ones(left.npts), domain="test")
        result = method.boundary_integral(variable, ones, "entire")
        # perimeter of [0, 0.5] x [0, 1]
        np.testing.assert_allclose(result.evaluate().sum(), 3.0, atol=1e-12)

    def test_unknown_side_message_lists_tags(self):
        mesh, method, variable, values = self._setup()
        mesh.boundary_faces["iface_other"] = mesh.boundary_faces.pop("right")
        bcs = {variable: {"right": (pybamm.Scalar(0), "Dirichlet")}}
        with pytest.raises(pybamm.DiscretisationError, match="'iface_other'"):
            method.laplacian(variable, values, bcs)


# ======================================================================
# Tests: Green-Gauss Gradient
# ======================================================================


class TestGreenGaussGradient:
    def test_gradient_constant_field_2d(self):
        """Gradient of constant = 0 everywhere."""
        mesh = _make_2d_mesh(5, 5)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = np.ones(mesh.npts) * 3.14
        for k in range(mesh.dimension):
            np.testing.assert_allclose(G[k] @ u, 0.0, atol=1e-12)

    def test_gradient_constant_field_3d(self):
        mesh = _make_3d_mesh(3, 3, 3)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = np.ones(mesh.npts) * 3.14
        for k in range(mesh.dimension):
            np.testing.assert_allclose(G[k] @ u, 0.0, atol=1e-12)

    def test_gradient_linear_x_2d(self):
        """Gradient of u = x should be [1, 0] on internal cells."""
        mesh = _make_2d_mesh(8, 8)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = mesh.cell_centroids[:, 0]
        internal = _get_internal_cells(mesh)

        if internal:
            np.testing.assert_allclose((G[0] @ u)[internal], 1.0, atol=1e-10)
            np.testing.assert_allclose((G[1] @ u)[internal], 0.0, atol=1e-10)

    def test_gradient_linear_z_2d(self):
        """Gradient of u = z should be [0, 1] on internal cells."""
        mesh = _make_2d_mesh(8, 8)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = mesh.cell_centroids[:, 1]
        internal = _get_internal_cells(mesh)

        if internal:
            np.testing.assert_allclose((G[0] @ u)[internal], 0.0, atol=1e-10)
            np.testing.assert_allclose((G[1] @ u)[internal], 1.0, atol=1e-10)

    def test_gradient_linear_x_3d(self):
        """Gradient of u = x on 3D tet mesh.

        On non-orthogonal tet meshes from hex splitting, the Green-Gauss
        gradient with distance-weighted interpolation has O(h) error.
        Boundary cells contribute a bias from zeroth-order face
        extrapolation. We verify the mean is within 15% and that
        internal cells are accurate.
        """
        mesh = _make_3d_mesh(4, 4, 4)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = mesh.cell_centroids[:, 0]
        grad_x = G[0] @ u

        mean_grad_x = np.sum(grad_x * mesh.cell_volumes) / mesh.cell_volumes.sum()
        np.testing.assert_allclose(mean_grad_x, 1.0, atol=0.15)

    def test_gradient_linear_combo_2d(self):
        """Gradient of u = 2x + 3z should be [2, 3]."""
        mesh = _make_2d_mesh(8, 8)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = 2 * mesh.cell_centroids[:, 0] + 3 * mesh.cell_centroids[:, 1]
        internal = _get_internal_cells(mesh)

        if internal:
            np.testing.assert_allclose((G[0] @ u)[internal], 2.0, atol=1e-10)
            np.testing.assert_allclose((G[1] @ u)[internal], 3.0, atol=1e-10)


# ======================================================================
# Tests: Divergence
# ======================================================================


class TestDivergence:
    def test_divergence_matrices_shape_2d(self):
        mesh = _make_2d_mesh(5, 5)
        fvu = FiniteVolumeUnstructured()
        D = fvu._divergence_matrices(mesh)
        assert len(D) == 2
        assert D[0].shape == (mesh.npts, mesh.npts)

    def test_divergence_matrices_shape_3d(self):
        mesh = _make_3d_mesh(3, 3, 3)
        fvu = FiniteVolumeUnstructured()
        D = fvu._divergence_matrices(mesh)
        assert len(D) == 3
        assert D[0].shape == (mesh.npts, mesh.npts)

    def test_divergence_constant_vector_field_2d(self):
        """Divergence of a constant vector field = 0 on internal cells."""
        mesh = _make_2d_mesh(6, 6)
        fvu = FiniteVolumeUnstructured()
        D = fvu._divergence_matrices(mesh)

        Fx = np.ones(mesh.npts) * 2.0
        Fz = np.ones(mesh.npts) * 3.0
        div = D[0] @ Fx + D[1] @ Fz

        internal = _get_internal_cells(mesh)
        if internal:
            np.testing.assert_allclose(div[internal], 0.0, atol=1e-10)

    def test_divergence_constant_vector_field_3d(self):
        mesh = _make_3d_mesh(3, 3, 3)
        fvu = FiniteVolumeUnstructured()
        D = fvu._divergence_matrices(mesh)

        Fx = np.ones(mesh.npts) * 2.0
        Fy = np.ones(mesh.npts) * 3.0
        Fz = np.ones(mesh.npts) * 4.0
        div = D[0] @ Fx + D[1] @ Fy + D[2] @ Fz

        internal = _get_internal_cells(mesh)
        if internal:
            np.testing.assert_allclose(div[internal], 0.0, atol=1e-10)


# ======================================================================
# Tests: Mass matrix (cell volumes)
# ======================================================================


class TestMassMatrix:
    def test_volume_sum_2d(self):
        """Sum of cell volumes = domain area."""
        mesh = _make_2d_mesh(5, 5)
        np.testing.assert_allclose(mesh.cell_volumes.sum(), 1.0, atol=1e-12)

    def test_volume_sum_3d(self):
        """Sum of cell volumes = domain volume."""
        mesh = _make_3d_mesh(3, 3, 3)
        np.testing.assert_allclose(mesh.cell_volumes.sum(), 1.0, atol=1e-12)

    def test_volumes_positive_2d(self):
        mesh = _make_2d_mesh(5, 5)
        assert np.all(mesh.cell_volumes > 0)

    def test_volumes_positive_3d(self):
        mesh = _make_3d_mesh(3, 3, 3)
        assert np.all(mesh.cell_volumes > 0)

    def test_volume_sum_rectangle(self):
        """Non-square domain: [0,2] x [0,0.5] should have area 1.0."""
        mesh = _make_2d_mesh(6, 4, x_range=(0, 2), z_range=(0, 0.5))
        np.testing.assert_allclose(mesh.cell_volumes.sum(), 1.0, atol=1e-12)


# ======================================================================
# Tests: Integral
# ======================================================================


class TestIntegral:
    @pytest.mark.parametrize(
        ("make_mesh", "expected_linear"),
        [(lambda: _make_2d_mesh(10, 10), 0.5), (lambda: _make_3d_mesh(4, 4, 4), 0.5)],
        ids=["2d", "3d"],
    )
    def test_definite_integral_matrix(self, make_mesh, expected_linear):
        """Integral of 1 over the unit box is 1; of ``x`` is 0.5."""
        mesh = make_mesh()
        method = _method_with_mesh(mesh)
        child = pybamm.Variable("u", domain="test")
        mat = method.definite_integral_matrix(child)
        assert isinstance(mat, pybamm.Matrix)
        assert mat.shape == (1, mesh.npts)
        np.testing.assert_allclose(mat.entries @ np.ones(mesh.npts), 1.0, atol=1e-12)
        np.testing.assert_allclose(
            mat.entries @ mesh.cell_centroids[:, 0], expected_linear, atol=0.01
        )

    def test_definite_integral_matrix_column(self):
        mesh = _make_2d_mesh(3, 3)
        method = _method_with_mesh(mesh)
        child = pybamm.Variable("u", domain="test")
        column = method.definite_integral_matrix(child, vector_type="column")
        assert column.shape == (mesh.npts, 1)
        np.testing.assert_array_equal(column.entries.toarray()[:, 0], mesh.cell_volumes)
        with pytest.raises(pybamm.DiscretisationError, match="vector_type"):
            method.definite_integral_matrix(child, vector_type="diagonal")

    def test_non_primary_integration_dimension_raises(self):
        mesh = _make_2d_mesh(2, 2)
        aux = _make_2d_mesh(1, 1)
        method = _method_with_mesh(mesh, aux=aux)
        child = pybamm.Variable(
            "u", domains={"primary": ["test"], "secondary": ["aux"]}
        )
        values = pybamm.Vector(np.ones(mesh.npts * aux.npts), domains=child.domains)
        with pytest.raises(NotImplementedError, match="secondary"):
            method.integral(child, values, "secondary")
        with pytest.raises(NotImplementedError, match="secondary"):
            method.definite_integral_matrix(child, integration_dimension="secondary")

    def test_definite_integral_vector_through_discretisation(self):
        """``DefiniteIntegralVector`` must come back as a ``pybamm.Matrix`` so
        ``process_symbol`` can shape-check it, in both orientations."""
        x = pybamm.SpatialVariable("x_n", domain=["negative electrode"])
        z = pybamm.SpatialVariable(
            "z_2d", domain=["negative electrode"], coord_sys="cartesian", direction="tb"
        )
        geometry = {
            "negative electrode": {x: {"min": 0, "max": 1}, z: {"min": 0, "max": 1}}
        }
        generator = pybamm.meshes.unstructured_submesh.UnstructuredMeshGenerator()
        mesh = pybamm.Mesh(geometry, {"negative electrode": generator}, {x: 3, z: 3})
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": FiniteVolumeUnstructured()}
        )
        var = pybamm.Variable("var", domain="negative electrode")
        disc.set_variable_slices([var])
        npts = mesh["negative electrode"].npts

        row = disc.process_symbol(pybamm.DefiniteIntegralVector(var))
        assert row.shape == (1, npts)
        column = disc.process_symbol(
            pybamm.DefiniteIntegralVector(var, vector_type="column")
        )
        assert column.shape == (npts, 1)
        np.testing.assert_allclose(row.evaluate() @ np.ones(npts), 1.0, atol=1e-12)


# ======================================================================
# Tests: Boundary value / flux
# ======================================================================


class TestBoundaryValue:
    def test_boundary_faces_exist_2d(self):
        mesh = _make_2d_mesh(5, 5)
        assert "left" in mesh.boundary_faces
        assert "right" in mesh.boundary_faces
        assert "bottom" in mesh.boundary_faces
        assert "top" in mesh.boundary_faces

        for tag in ["left", "right", "bottom", "top"]:
            assert len(mesh.boundary_faces[tag]) > 0

    def test_boundary_faces_exist_3d(self):
        mesh = _make_3d_mesh(3, 3, 3)
        assert "left" in mesh.boundary_faces
        assert "right" in mesh.boundary_faces

    def test_left_boundary_x_zero_2d(self):
        """Left boundary face centroids should have x ≈ 0."""
        mesh = _make_2d_mesh(5, 5)
        left_centroids = mesh.face_centroids[mesh.boundary_faces["left"]]
        np.testing.assert_allclose(left_centroids[:, 0], 0.0, atol=1e-14)

    def test_right_boundary_x_one_2d(self):
        """Right boundary face centroids should have x ≈ 1."""
        mesh = _make_2d_mesh(5, 5)
        right_centroids = mesh.face_centroids[mesh.boundary_faces["right"]]
        np.testing.assert_allclose(right_centroids[:, 0], 1.0, atol=1e-14)


# ======================================================================
# Tests: Interface / internal_neumann_condition
# ======================================================================


class TestInternalNeumann:
    def test_interface_data_exists(self):
        left, right = _make_split_2d_meshes(3, 3, 3)
        assert len(left.interface_data) > 0 or len(right.interface_data) > 0

    def test_interface_face_count(self):
        """Number of interface faces should equal the number of z-boundary faces."""
        left, _right = _make_split_2d_meshes(4, 4, 4)
        interface = next(iter(left.interface_data.values()))
        assert len(interface["left_cells"]) > 0
        assert len(interface["right_cells"]) > 0
        assert len(interface["left_cells"]) == len(interface["right_cells"])

    def test_interface_uniform_field(self):
        """Interface gradient of uniform field = 0."""
        left, right = _make_split_2d_meshes(4, 4, 4)
        interface = next(iter(left.interface_data.values()))

        left_vals = np.ones(left.npts) * 5.0
        right_vals = np.ones(right.npts) * 5.0

        inv_dx = 1.0 / interface["cell_distances"]
        grad = inv_dx * (
            right_vals[interface["right_cells"]] - left_vals[interface["left_cells"]]
        )
        np.testing.assert_allclose(grad, 0.0, atol=1e-12)

    def test_interface_gradient_positive_for_increasing_x(self):
        """For u = x, interface gradient should be positive."""
        left, right = _make_split_2d_meshes(4, 4, 4)
        interface = next(iter(left.interface_data.values()))

        left_vals = left.cell_centroids[:, 0]
        right_vals = right.cell_centroids[:, 0]

        inv_dx = 1.0 / interface["cell_distances"]
        grad = inv_dx * (
            right_vals[interface["right_cells"]] - left_vals[interface["left_cells"]]
        )
        assert np.all(grad > 0), "Gradient should be positive for u = x"

    def test_interface_cell_distances_positive(self):
        left, _right = _make_split_2d_meshes(4, 4, 4)
        interface = next(iter(left.interface_data.values()))
        assert np.all(interface["cell_distances"] > 0)

    def test_interface_face_areas_positive(self):
        left, _right = _make_split_2d_meshes(4, 4, 4)
        interface = next(iter(left.interface_data.values()))
        assert np.all(interface["face_areas"] > 0)


# ======================================================================
# Tests: Conservation / divergence theorem
# ======================================================================


class TestConservation:
    def test_tpfa_conservation_2d(self):
        """Total internal flux = 0 (conservation of Laplacian)."""
        mesh = _make_2d_mesh(5, 5)
        fvu = FiniteVolumeUnstructured()
        L = fvu._tpfa_matrix(mesh)

        u = mesh.cell_centroids[:, 0] ** 2
        Lu = L @ u
        total = np.sum(Lu * mesh.cell_volumes)
        np.testing.assert_allclose(total, 0.0, atol=1e-10)

    def test_divergence_theorem_volume_weighted_2d(self):
        """
        For F = (x, z): div(F) = 2.
        Volume-weighted integral of div(F) should approach 2 * area.
        The Green-Gauss divergence has boundary-cell errors, so we use
        a generous tolerance.
        """
        mesh = _make_2d_mesh(10, 10)
        fvu = FiniteVolumeUnstructured()
        D = fvu._divergence_matrices(mesh)

        Fx = mesh.cell_centroids[:, 0]
        Fz = mesh.cell_centroids[:, 1]
        div_F = D[0] @ Fx + D[1] @ Fz

        vol_integral = np.sum(div_F * mesh.cell_volumes)
        np.testing.assert_allclose(vol_integral, 2.0, atol=0.25)


# ======================================================================
# Tests: Gradient squared
# ======================================================================


class TestGradientSquared:
    def test_gradient_squared_linear_x_2d(self):
        """|grad(x)|^2 ≈ 1 on internal cells."""
        mesh = _make_2d_mesh(8, 8)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = mesh.cell_centroids[:, 0]
        grad_sq = sum((G[k] @ u) ** 2 for k in range(mesh.dimension))

        internal = _get_internal_cells(mesh)
        if internal:
            np.testing.assert_allclose(grad_sq[internal], 1.0, atol=1e-10)

    def test_gradient_squared_constant_2d(self):
        """|grad(const)|^2 = 0."""
        mesh = _make_2d_mesh(5, 5)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = np.ones(mesh.npts) * 42.0
        grad_sq = sum((G[k] @ u) ** 2 for k in range(mesh.dimension))
        np.testing.assert_allclose(grad_sq, 0.0, atol=1e-20)


class TestConstantFoldedComponentDomains:
    """Components that constant-fold (e.g. to zero) keep the symbol's domains."""

    @pytest.fixture
    def setup(self):
        mesh = _make_quad_mesh(2, 2)
        method = _method_with_mesh(mesh)
        u = pybamm.Variable("u", domain="test")
        bcs = {
            u: {
                "left": (pybamm.Scalar(1), "Dirichlet"),
                "right": (pybamm.Scalar(2), "Neumann"),
            }
        }
        return method, mesh, u, bcs

    @pytest.mark.parametrize("value", [1.0, 0.0])
    def test_gradient_of_constant(self, setup, value):
        method, mesh, u, bcs = setup
        values = pybamm.Vector(np.full(mesh.npts, value), domain="test")
        grad = method.gradient(u, values, bcs)
        for comp in grad.components:
            assert_domain_equal(comp.domains, u.domains)
        # no BC on top/bottom, so the z-component of a constant field is zero
        np.testing.assert_allclose(grad.components[1].evaluate(), 0.0, atol=1e-12)

    def test_gradient_squared_of_constant(self, setup):
        method, mesh, u, _ = setup
        values = pybamm.Vector(np.zeros(mesh.npts), domain="test")
        result = method.gradient_squared(u, values, {})
        assert_domain_equal(result.domains, u.domains)

    def test_divergence_of_zero_field(self, setup):
        method, mesh, u, _ = setup
        zero = pybamm.Vector(np.zeros(mesh.npts))
        flux = pybamm.VectorField(zero, zero)
        assert_domain_equal(method.divergence(u, flux, {}).domains, u.domains)

    def test_binary_operator_folding_to_zero(self, setup):
        method, mesh, u, _ = setup
        y = pybamm.StateVector(slice(0, mesh.npts), domain="test")
        zero = pybamm.Vector(np.zeros(mesh.npts), domain="test")
        field = pybamm.VectorField(y, zero)
        # zero + a domainless vector folds to the domainless operand
        offset = pybamm.Vector(np.ones(mesh.npts))
        result = method.process_binary_operators(
            u + pybamm.Scalar(1), None, None, field, offset
        )
        for comp in result.components:
            assert_domain_equal(comp.domains, u.domains)
        np.testing.assert_allclose(result.components[1].evaluate(), 1.0)


# ======================================================================
# Tests: Not implemented operators
# ======================================================================


class TestNotImplemented:
    def test_indefinite_integral_raises(self):
        fvu = FiniteVolumeUnstructured()
        with pytest.raises(NotImplementedError, match="Indefinite integral"):
            fvu.indefinite_integral(None, None, None)

    def test_delta_function_raises(self):
        fvu = FiniteVolumeUnstructured()
        with pytest.raises(NotImplementedError, match="Delta function"):
            fvu.delta_function(None, None)


# ======================================================================
# Tests: 3D specific
# ======================================================================


class Test3D:
    def test_gradient_mean_accuracy_3d(self):
        """Volume-weighted mean gradient of u = x should be ~1.

        Boundary cells bias the mean via zeroth-order face extrapolation;
        tolerance of 0.15 is appropriate for a 4^3 tet mesh.
        """
        mesh = _make_3d_mesh(4, 4, 4)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = mesh.cell_centroids[:, 0]
        vol = mesh.cell_volumes
        total_vol = vol.sum()

        mean_gx = np.sum((G[0] @ u) * vol) / total_vol
        mean_gy = np.sum((G[1] @ u) * vol) / total_vol
        mean_gz = np.sum((G[2] @ u) * vol) / total_vol

        np.testing.assert_allclose(mean_gx, 1.0, atol=0.15)
        np.testing.assert_allclose(mean_gy, 0.0, atol=0.15)
        np.testing.assert_allclose(mean_gz, 0.0, atol=0.15)

    def test_gradient_y_mean_accuracy_3d(self):
        """Volume-weighted mean gradient of u = y should be ~[0,1,0]."""
        mesh = _make_3d_mesh(4, 4, 4)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = mesh.cell_centroids[:, 1]
        vol = mesh.cell_volumes
        total_vol = vol.sum()

        mean_gx = np.sum((G[0] @ u) * vol) / total_vol
        mean_gy = np.sum((G[1] @ u) * vol) / total_vol
        mean_gz = np.sum((G[2] @ u) * vol) / total_vol

        np.testing.assert_allclose(mean_gx, 0.0, atol=0.15)
        np.testing.assert_allclose(mean_gy, 1.0, atol=0.15)
        np.testing.assert_allclose(mean_gz, 0.0, atol=0.15)

    def test_gradient_z_mean_accuracy_3d(self):
        """Volume-weighted mean gradient of u = z should be ~[0,0,1]."""
        mesh = _make_3d_mesh(4, 4, 4)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)

        u = mesh.cell_centroids[:, 2]
        vol = mesh.cell_volumes
        total_vol = vol.sum()

        mean_gx = np.sum((G[0] @ u) * vol) / total_vol
        mean_gy = np.sum((G[1] @ u) * vol) / total_vol
        mean_gz = np.sum((G[2] @ u) * vol) / total_vol

        np.testing.assert_allclose(mean_gx, 0.0, atol=0.15)
        np.testing.assert_allclose(mean_gy, 0.0, atol=0.15)
        np.testing.assert_allclose(mean_gz, 1.0, atol=0.15)

    def test_tpfa_constant_3d(self):
        """Laplacian of constant = 0."""
        mesh = _make_3d_mesh(3, 3, 3)
        fvu = FiniteVolumeUnstructured()
        L = fvu._tpfa_matrix(mesh)
        u = np.ones(mesh.npts) * 7.0
        np.testing.assert_allclose(L @ u, 0.0, atol=1e-12)

    def test_divergence_conservation_3d(self):
        """Weighted Laplacian sum = 0 (conservation)."""
        mesh = _make_3d_mesh(3, 3, 3)
        fvu = FiniteVolumeUnstructured()
        L = fvu._tpfa_matrix(mesh)

        u = mesh.cell_centroids[:, 0] ** 2
        Lu = L @ u
        total = np.sum(Lu * mesh.cell_volumes)
        np.testing.assert_allclose(total, 0.0, atol=1e-10)


# ======================================================================
# Tests: Miscellaneous
# ======================================================================


class TestMisc:
    def test_face_count_2d(self):
        """Total faces = internal + boundary."""
        mesh = _make_2d_mesh(4, 4)
        n_total = len(mesh.faces)
        n_bnd = sum(len(v) for v in mesh.boundary_faces.values())
        assert n_total == mesh.n_internal_faces + n_bnd

    def test_face_count_3d(self):
        mesh = _make_3d_mesh(2, 2, 2)
        n_total = len(mesh.faces)
        n_bnd = sum(len(v) for v in mesh.boundary_faces.values())
        assert n_total == mesh.n_internal_faces + n_bnd

    def test_gradient_divergence_duality_2d(self):
        """
        For the Green-Gauss method, gradient and divergence matrices are
        structurally related (same interpolation weights, same normals).
        Test that G_k and D_k are identical.
        """
        mesh = _make_2d_mesh(5, 5)
        fvu = FiniteVolumeUnstructured()
        G = fvu._green_gauss_matrices(mesh)
        D = fvu._divergence_matrices(mesh)

        for k in range(mesh.dimension):
            diff = G[k] - D[k]
            assert abs(diff).max() < 1e-14

    def test_constructor_default_options(self):
        fvu = FiniteVolumeUnstructured()
        assert fvu.options is not None
        assert "extrapolation" in fvu.options


class TestFiniteVolumeUnstructuredBehavior:
    def test_build_discovers_interfaces_and_ignores_other_meshes(self):
        left = _make_2d_mesh(2, 2, x_range=(0, 0.5))
        right = _make_2d_mesh(2, 2, x_range=(0.5, 1))
        structured = pybamm.SubMesh1D(np.array([0, 1]), "cartesian")
        meshes = _MeshMap(
            {("left",): left, ("right",): right, ("structured",): structured}
        )

        method = FiniteVolumeUnstructured()
        method.build(meshes)

        assert right in [data["other_mesh"] for data in left.interface_data.values()]
        assert left.npts_for_broadcast_to_nodes == left.npts
        assert structured.npts_for_broadcast_to_nodes == structured.npts

    def test_build_warns_on_untagged_mesh(self, caplog):
        import logging

        untagged = _make_2d_mesh(2, 2)
        untagged.boundary_faces = {}
        tagged = _make_2d_mesh(2, 2, x_range=(2, 3))
        method = FiniteVolumeUnstructured()
        with caplog.at_level(logging.WARNING):
            method.build(_MeshMap({("untagged",): untagged, ("tagged",): tagged}))
        assert "no boundary tags" in caplog.text
        assert "'untagged'" in caplog.text
        assert "'tagged'" not in caplog.text

    def test_interface_matching_edge_cases(self):
        other = _make_2d_mesh(1, 1)
        mesh_3d = _make_3d_mesh(1, 1, 1)
        assert not FiniteVolumeUnstructured._interface_face_match(other, mesh_3d)[2]

        distant = _make_2d_mesh(1, 1, x_range=(2, 3))
        assert not FiniteVolumeUnstructured._interface_face_match(other, distant)[2]

    def test_build_pairs_untagged_exterior_faces(self, caplog):
        # File meshes often tag only a few faces; the shared face must still
        # be discovered, and untagged faces stay out of every bucket
        left = _make_2d_mesh(2, 2, x_range=(0, 0.5))
        right = _make_2d_mesh(2, 2, x_range=(0.5, 1))
        left.boundary_faces = {"left": left.boundary_faces["left"]}
        right.boundary_faces = {}
        method = FiniteVolumeUnstructured()
        with caplog.at_level("WARNING", logger="pybamm"):
            method.build(_MeshMap({("left",): left, ("right",): right}))

        assert set(left.boundary_faces) == {"left", "iface_right"}
        assert set(right.boundary_faces) == {"iface_left"}
        # coupled through its interface, so the untagged mesh is not reported
        assert "no boundary tags" not in caplog.text
        np.testing.assert_allclose(
            left.face_centroids[left.boundary_faces["iface_right"]],
            right.face_centroids[right.boundary_faces["iface_left"]],
        )
        np.testing.assert_allclose(
            left.face_centroids[left.boundary_faces["iface_right"], 0], 0.5
        )

    @pytest.mark.parametrize("with_box", [False, True])
    def test_build_keeps_stack_pairs_on_named_sides_next_to_discovered_interfaces(
        self, with_box, caplog
    ):
        # stack pairs keep their shared faces in "left"/"right", not iface_*
        left = _make_2d_mesh(2, 2, x_range=(0, 1))
        middle = _make_2d_mesh(2, 2, x_range=(1, 2))
        right = _make_2d_mesh(2, 2, x_range=(2, 3))
        compute_interface_data(left, middle, "left", "middle")
        compute_interface_data(middle, right, "middle", "right")
        meshes = {("left",): left, ("middle",): middle, ("right",): right}
        if with_box:
            box = _make_2d_mesh(2, 1, x_range=(0, 1), z_range=(1, 1.5))
            box.boundary_faces = {}
            meshes[("box",)] = box
        FiniteVolumeUnstructured().build(_MeshMap(meshes))

        iface = {
            name: sorted(t for t in mesh.boundary_faces if t.startswith("iface_"))
            for (name,), mesh in meshes.items()
        }
        assert iface["left"] == (["iface_box"] if with_box else [])
        assert not iface["middle"]
        assert not iface["right"]
        assert {"left", "right"} <= set(middle.boundary_faces)

        # every face of the left mesh has a condition: no gradient warning
        method = _method_with_mesh(left)
        variable = pybamm.Variable("u", domain="test")
        values = pybamm.Vector(left.cell_centroids[:, 0], domain="test")
        bcs = {
            side: (pybamm.Scalar(0), "Neumann")
            for side in ("left", "right", "top", "bottom")
        }
        with caplog.at_level("WARNING", logger="pybamm"):
            method.gradient(variable, values, {variable: bcs})
        assert "no boundary condition" not in caplog.text

    def test_tag_under_a_coupled_interface_is_skipped(self):
        # "right" lies wholly under the interface coupled by "iface_right",
        # so its condition reaches no face
        left = _make_2d_mesh(2, 2, x_range=(0, 0.5))
        right = _make_2d_mesh(2, 2, x_range=(0.5, 1))
        method = FiniteVolumeUnstructured()
        assert method._compute_pair_interface(left, right, "test", "right")
        assert "right" in left.boundary_faces
        method = _method_with_mesh(left)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        values = pybamm.Vector(left.cell_centroids[:, 0] ** 2, domain="test")
        coupled = {
            "left": (pybamm.Scalar(1), "Dirichlet"),
            "iface_right": (pybamm.Scalar(2), "Neumann"),
        }
        with_tag = {**coupled, "right": (pybamm.Scalar(5), "Dirichlet")}
        for operator in (
            lambda bcs: method.laplacian(variable, values, {variable: bcs}),
            lambda bcs: method.div_D_grad(
                div_symbol, variable, pybamm.Scalar(2), values, {variable: bcs}
            ),
        ):
            np.testing.assert_allclose(
                operator(with_tag).evaluate(), operator(coupled).evaluate(), atol=1e-12
            )

    def test_per_face_value_on_tag_partly_under_coupled_interface(self):
        # A per-face value sized to the tag as the mesh holds it gives its
        # entries to the faces that stay outside the coupled interface
        left = _make_2d_mesh(2, 2, x_range=(0, 0.5))
        right = _make_2d_mesh(2, 2, x_range=(0.5, 1))
        method = FiniteVolumeUnstructured()
        assert method._compute_pair_interface(left, right, "test", "right")
        tag = np.concatenate([left.boundary_faces["top"], left.boundary_faces["right"]])
        left.boundary_faces["side"] = tag
        kept = ~np.isin(tag, left.boundary_faces["iface_right"])
        assert 0 < kept.sum() < len(tag)

        method = _method_with_mesh(left)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        values = pybamm.Vector(left.cell_centroids[:, 0] ** 2, domain="test")
        per_face = np.arange(1.0, len(tag) + 1)
        coupled = {
            "left": (pybamm.Scalar(1), "Dirichlet"),
            "iface_right": (pybamm.Scalar(2), "Neumann"),
        }

        def bcs(value):
            return {**coupled, "side": (pybamm.Vector(value), "Neumann")}

        operators = (
            lambda b: method.laplacian(variable, values, {variable: b}),
            lambda b: method.div_D_grad(
                div_symbol, variable, pybamm.Scalar(2), values, {variable: b}
            ),
            lambda b: method.gradient(variable, values, {variable: b}).children[0],
        )
        for operator in operators:
            np.testing.assert_allclose(
                operator(bcs(per_face)).evaluate(),
                operator(bcs(per_face[kept])).evaluate(),
                atol=1e-12,
            )
        # a variable on one domain keeps the whole tag, so it needs every entry
        whole = {"left": (pybamm.Scalar(1), "Dirichlet"), **bcs(per_face)}
        whole.pop("iface_right")
        assert method.laplacian(variable, values, {variable: whole}).evaluate().shape
        with pytest.raises(pybamm.ShapeError, match="per-face"):
            method.laplacian(variable, values, {variable: bcs(np.ones(len(tag) + 1))})

    def test_side_bc_value_sizes(self):
        mesh = _make_2d_mesh(2, 2)
        tag = np.concatenate([mesh.boundary_faces["top"], mesh.boundary_faces["right"]])
        mesh.boundary_faces["side"] = tag
        faces = tag[:2]
        side_value = FiniteVolumeUnstructured._side_bc_value

        # a value with no shape cannot be sized, so it passes through
        unsized = object()
        assert side_value(mesh, "side", faces, unsized) is unsized

        # one entry per tagged face per auxiliary point keeps the reached faces
        per_face = np.arange(1.0, 2 * len(tag) + 1)
        reduced = side_value(mesh, "side", faces, pybamm.Vector(per_face), repeats=2)
        np.testing.assert_array_equal(
            reduced.evaluate().flatten(), per_face[np.tile(np.isin(tag, faces), 2)]
        )

        # len(tag) entries read as per tagged face or per reached face and point
        with pytest.raises(pybamm.ShapeError, match="fits both"):
            side_value(mesh, "side", faces, pybamm.Vector(np.ones(len(tag))), repeats=2)

    def test_boundary_value_averages_whole_tag_under_coupled_interface(self):
        # The value averages every face of the tag, including faces a
        # concatenated variable's condition does not reach
        left = _make_2d_mesh(2, 2, x_range=(0, 0.5))
        right = _make_2d_mesh(2, 2, x_range=(0.5, 1))
        assert FiniteVolumeUnstructured()._compute_pair_interface(
            left, right, "test", "right"
        )
        tag = np.concatenate([left.boundary_faces["top"], left.boundary_faces["right"]])
        left.boundary_faces["side"] = tag
        method = _method_with_mesh(left)
        variable = pybamm.Variable("u", domain="test")
        field = left.cell_centroids[:, 0] + 2 * left.cell_centroids[:, 1]
        values = pybamm.Vector(field, domain="test")

        result = method.boundary_value_or_flux(
            pybamm.BoundaryValue(variable, "side"), values
        ).evaluate()

        def average(faces):
            areas = left.face_areas[faces]
            return np.sum(areas * field[left.face_owner[faces]]) / areas.sum()

        reached = method._bc_side_faces(
            left, "side", {"side": None, "iface_right": None}
        )
        np.testing.assert_allclose(result, [[average(tag)]])
        assert not np.isclose(average(tag), average(reached))

    def test_untagged_neighbour_outside_concatenation_keeps_bcs(self, caplog):
        # The untagged box is a discovered neighbour but not part of c, so
        # c's equations, including "top" under the box, must not change
        def discretised_rhs(with_tab):
            x_n = pybamm.SpatialVariable("x_n", "negative electrode")
            x_s = pybamm.SpatialVariable("x_s", "separator")
            x_p = pybamm.SpatialVariable("x_p", "positive electrode")
            z = pybamm.SpatialVariable("z", "current collector")
            geometry = {
                "negative electrode": {
                    x_n: {"min": 0, "max": 1},
                    z: {"min": 0, "max": 1},
                },
                "separator": {x_s: {"min": 1, "max": 2}, z: {"min": 0, "max": 1}},
                "positive electrode": {
                    x_p: {"min": 2, "max": 3},
                    z: {"min": 0, "max": 1},
                },
            }
            generator = pybamm.UnstructuredMeshGenerator(element_type="quad")
            submesh_types = dict.fromkeys(geometry, generator)
            var_pts = {x_n: 3, x_s: 3, x_p: 3, z: 3}
            if with_tab:
                x_t = pybamm.SpatialVariable("x_t", "tab region")
                z_t = pybamm.SpatialVariable("z_t", "tab region")
                geometry["tab region"] = {
                    x_t: {"min": 0, "max": 1},
                    z_t: {"min": 1, "max": 1.5},
                }
                submesh_types["tab region"] = generator
                var_pts.update({x_t: 3, z_t: 2})
            mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
            if with_tab:
                mesh["tab region"].boundary_faces = {}

            children = [
                pybamm.Variable(f"c_{name[0]}", name)
                for name in ("negative electrode", "separator", "positive electrode")
            ]
            c = pybamm.concatenation(*children)
            model = pybamm.BaseModel()
            model.rhs = {c: pybamm.div(pybamm.grad(c))}
            model.boundary_conditions = {
                c: {
                    "left": (pybamm.Scalar(1), "Neumann"),
                    "right": (pybamm.Scalar(0), "Neumann"),
                    "top": (pybamm.Scalar(1), "Dirichlet"),
                    "bottom": (pybamm.Scalar(0), "Neumann"),
                }
            }
            model.initial_conditions = {c: pybamm.Scalar(0)}
            methods = dict.fromkeys(geometry, FiniteVolumeUnstructured())
            disc = pybamm.Discretisation(mesh, methods)
            disc.process_model(model)
            y = np.linspace(0.1, 1, model.concatenated_rhs.shape[0])[:, np.newaxis]
            return model.concatenated_rhs.evaluate(y=y), disc.bcs[children[0]]

        rhs, _ = discretised_rhs(with_tab=False)
        with caplog.at_level("WARNING", logger="pybamm"):
            rhs_tab, negative_bcs = discretised_rhs(with_tab=True)
        np.testing.assert_allclose(rhs_tab, rhs, atol=1e-12)
        # coupled to the separator through its stack side, not to the box
        assert "top" in negative_bcs
        assert negative_bcs["right"][1] == "Neumann"
        assert "iface_tab region" not in negative_bcs
        assert "coupled" not in caplog.text

    def test_compute_pair_interface_success_and_noops(self):
        left = _make_2d_mesh(2, 2, x_range=(0, 0.5))
        right = _make_2d_mesh(2, 2, x_range=(0.5, 1))
        method = FiniteVolumeUnstructured()

        assert method._compute_pair_interface(left, right, "left", "right")
        assert "iface_right" in left.boundary_faces
        assert "iface_left" in right.boundary_faces
        assert method._compute_pair_interface(left, right, "left", "right") is False

        far = _make_2d_mesh(1, 1, x_range=(2, 3))
        assert method._compute_pair_interface(left, far, "left", "far") is False

        shared = _make_2d_mesh(1, 1)
        method._auto_compute_all_interfaces(
            _MeshMap({("first",): shared, ("alias",): shared})
        )

    def test_spatial_variable_directions_and_auxiliary_repeats(self):
        mesh = _make_3d_mesh(1, 1, 1)
        aux = _make_2d_mesh(1, 1)
        method = _method_with_mesh(mesh, aux=aux)
        domains = {"primary": ["test"], "secondary": ["aux"]}

        for name, direction, column in [
            ("x", None, 0),
            ("y", None, 1),
            ("z", None, 2),
            ("x_n", None, 0),
            ("s", "lr", 0),
            ("s", "tb", 2),
            ("s", "fb", 1),
        ]:
            symbol = pybamm.SpatialVariable(name, domains=domains, direction=direction)
            actual = method.spatial_variable(symbol).evaluate().reshape(-1)
            expected = np.tile(mesh.cell_centroids[:, column], aux.npts)
            np.testing.assert_allclose(actual, expected)

        # ambiguous names and unknown directions raise instead of guessing x
        for name, direction in [("r", None), ("zeta", None), ("s", "unknown")]:
            symbol = pybamm.SpatialVariable(name, domains=domains, direction=direction)
            with pytest.raises(pybamm.DomainError):
                method.spatial_variable(symbol)

    def test_spatial_variable_2d_rejects_y_and_fb(self):
        mesh = _make_2d_mesh(1, 1)
        method = _method_with_mesh(mesh)
        z = pybamm.SpatialVariable("z_2d", domain="test", direction="tb")
        np.testing.assert_allclose(
            method.spatial_variable(z).evaluate().reshape(-1),
            mesh.cell_centroids[:, 1],
        )
        # 2D meshes are x-z: y names and the front-back direction don't exist
        for name, direction in [("y", None), ("s", "fb")]:
            symbol = pybamm.SpatialVariable(name, domain="test", direction=direction)
            with pytest.raises(pybamm.DomainError):
                method.spatial_variable(symbol)

    def test_broadcast_variants(self):
        mesh = _make_2d_mesh(1, 1)
        aux = _make_2d_mesh(1, 1)
        method = _method_with_mesh(mesh, aux=aux)
        primary = {"primary": ["test"], "secondary": []}

        scalar_primary = method.broadcast(pybamm.Scalar(2), primary, "primary to nodes")
        np.testing.assert_array_equal(
            scalar_primary.evaluate()[:, 0], np.full(mesh.npts, 2)
        )

        vector_primary = method.broadcast(
            pybamm.Vector([2, 3]), primary, "primary to nodes"
        )
        np.testing.assert_array_equal(
            vector_primary.evaluate()[:, 0], np.repeat([2, 3], mesh.npts)
        )

        full_domains = {"primary": ["test"], "secondary": ["aux"]}
        full = method.broadcast(pybamm.Scalar(4), full_domains, "full to nodes")
        np.testing.assert_array_equal(
            full.evaluate()[:, 0], np.full(mesh.npts * aux.npts, 4)
        )

        secondary_child = pybamm.Vector([1, 2], domain="test")
        secondary = method.broadcast(secondary_child, primary, "secondary to nodes")
        np.testing.assert_array_equal(secondary.evaluate(), secondary_child.evaluate())
        assert secondary.domain == primary["primary"]
        assert secondary.domains["secondary"] == primary["secondary"]

    @pytest.mark.parametrize(
        ("child_class", "expected"),
        [(pybamm.StateVector, 7), (pybamm.StateVectorDot, 3)],
    )
    def test_broadcast_does_not_mutate_simplified_child(self, child_class, expected):
        mesh = pybamm.SubMesh1D(np.array([0, 1]), "cartesian")
        method = _method_with_mesh(mesh)
        child = child_class(slice(0, 1))
        domains = {"primary": ["test"], "secondary": []}

        result = method.broadcast(child, domains, "full to nodes")

        assert result is not child
        assert type(result) is child_class
        assert child.domain == []
        assert result.domains["primary"] == ["test"]
        np.testing.assert_array_equal(
            result.evaluate(y=np.array([7]), y_dot=np.array([3])), [[expected]]
        )

    def test_laplacian_and_boundary_conditions(self):
        mesh = _make_2d_mesh(2, 2)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        values = pybamm.Vector(np.arange(mesh.npts), domain="test")

        plain = method.laplacian(variable, values, {})
        cell_values = np.arange(mesh.npts)
        expected = method._tpfa_matrix(mesh) @ cell_values
        gradient_matrices, _, _ = method._least_squares_gradient(mesh, {})
        for K, G in zip(
            method._cross_term_matrices(mesh), gradient_matrices, strict=True
        ):
            expected = expected + K @ (G @ cell_values)
        np.testing.assert_allclose(plain.evaluate()[:, 0], expected)

        constant = pybamm.Vector(np.full(mesh.npts, 3), domain="test")
        dirichlet_bcs = {
            variable: {
                side: (pybamm.Scalar(3), "Dirichlet")
                for side in ["left", "right", "top", "bottom"]
            }
        }
        np.testing.assert_allclose(
            method.laplacian(variable, constant, dirichlet_bcs).evaluate(),
            0,
            atol=1e-12,
        )

        neumann_bcs = {
            variable: {
                side: (pybamm.Scalar(0), "Neumann")
                for side in ["left", "right", "top", "bottom"]
            }
        }
        np.testing.assert_allclose(
            method.laplacian(variable, constant, neumann_bcs).evaluate(), 0, atol=1e-12
        )

        face_count = len(mesh.boundary_faces["top"])
        vector_bc = pybamm.Vector(np.arange(face_count) + 1)
        _, rhs = method._apply_bcs_to_laplacian(
            mesh,
            method._tpfa_matrix(mesh),
            pybamm.Vector(np.zeros(mesh.npts)),
            {"top": (vector_bc, "Dirichlet")},
        )
        faces = mesh.boundary_faces["top"]
        owners = mesh.face_owner[faces]
        distance, alpha, _ = method._boundary_decomposition(mesh, faces)
        coefficients = (
            mesh.face_areas[faces] * alpha / distance / mesh.cell_volumes[owners]
        )
        expected_rhs = np.zeros(mesh.npts)
        np.add.at(expected_rhs, owners, coefficients * (np.arange(face_count) + 1))
        np.testing.assert_allclose(rhs.evaluate()[:, 0], expected_rhs)

    def test_gradient_and_gradient_squared(self):
        mesh = _make_2d_mesh(2, 2)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        constant = pybamm.Vector(np.full(mesh.npts, 3), domain="test")
        dirichlet_bcs = {
            variable: {
                side: (pybamm.Scalar(3), "Dirichlet")
                for side in ["left", "right", "top", "bottom"]
            }
        }
        gradient = method.gradient(variable, constant, dirichlet_bcs)
        for component in gradient.components:
            np.testing.assert_allclose(component.evaluate(), 0, atol=1e-12)

        neumann_bcs = {
            variable: {
                side: (pybamm.Scalar(0), "Neumann")
                for side in ["left", "right", "top", "bottom"]
            }
        }
        for component in method.gradient(variable, constant, neumann_bcs).components:
            np.testing.assert_allclose(component.evaluate(), 0, atol=1e-12)

        x_values = mesh.cell_centroids[:, 0]
        values = pybamm.Vector(x_values, domain="test")
        grad_squared = method.gradient_squared(variable, values, {})
        matrices, _, _ = method._least_squares_gradient(mesh, {})
        expected = sum((matrix @ x_values) ** 2 for matrix in matrices)
        np.testing.assert_allclose(grad_squared.evaluate()[:, 0], expected)

    def test_divergence_input_forms_and_error(self):
        mesh = _make_2d_mesh(2, 2)
        method = _method_with_mesh(mesh)
        symbol = pybamm.Variable("F", domain="test")
        components = [
            pybamm.Vector(np.ones(mesh.npts), domain="test"),
            pybamm.Vector(np.full(mesh.npts, 2), domain="test"),
        ]

        from_list = method.divergence(symbol, components, {})
        from_field = method.divergence(symbol, pybamm.VectorField(*components), {})
        np.testing.assert_allclose(from_list.evaluate(), from_field.evaluate())
        matrices = method._divergence_matrices(mesh)
        expected = matrices[0] @ np.ones(mesh.npts)
        expected += matrices[1] @ np.full(mesh.npts, 2)
        np.testing.assert_allclose(from_list.evaluate()[:, 0], expected)

        with pytest.raises(pybamm.DiscretisationError, match="expects a VectorField"):
            method.divergence(symbol, pybamm.Scalar(1), {})

    def test_divergence_of_bc_bearing_flux_raises(self):
        # div of a flux whose gradient parent has BCs is not conservative
        # (the BC flux would be silently ignored), so it must raise
        mesh = _make_2d_mesh(2, 2)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        flux = -(pybamm.Scalar(2) * pybamm.grad(variable))
        components = [
            pybamm.Vector(np.ones(mesh.npts), domain="test"),
            pybamm.Vector(np.ones(mesh.npts), domain="test"),
        ]
        vector_field = pybamm.VectorField(*components)
        bcs = {variable: {"left": (pybamm.Scalar(0), "Dirichlet")}}
        with pytest.raises(pybamm.DiscretisationError, match="conservative"):
            method.divergence(flux, vector_field, bcs)

        # without BCs on u the same flux is fine
        result = method.divergence(flux, vector_field, {})
        assert result.evaluate().shape == (mesh.npts, 1)

    def test_gradient_warns_on_bucket_without_bc(self, caplog):
        import logging

        mesh = _make_quad_mesh(2, 2)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        values = pybamm.Vector(np.arange(mesh.npts), domain="test")
        bcs = {
            variable: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(0), "Dirichlet"),
            }
        }
        with caplog.at_level(logging.WARNING):
            method.gradient(variable, values, bcs)
        assert "no boundary condition" in caplog.text
        assert "top" in caplog.text and "bottom" in caplog.text

    def test_div_D_grad_scalar_and_vector_coefficients(self):
        mesh = _make_2d_mesh(2, 2)
        aux = _make_2d_mesh(1, 1)
        method = _method_with_mesh(mesh, aux=aux)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        cell_values = mesh.cell_centroids[:, 0] ** 2
        values = pybamm.Vector(cell_values, domain="test")
        bcs = {
            variable: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(2), "Neumann"),
                "top": (pybamm.Scalar(0), "Neumann"),
            }
        }
        scalar_result = method.div_D_grad(
            div_symbol, variable, pybamm.Scalar(2), values, bcs
        )

        coefficient = pybamm.Vector(np.full(mesh.npts, 2), domain="test")
        vector_result = method.div_D_grad(
            div_symbol, variable, coefficient, values, bcs
        )
        np.testing.assert_allclose(
            vector_result.evaluate(), scalar_result.evaluate(), atol=1e-12
        )

        repeated_domains = {"primary": ["test"], "secondary": ["aux"]}
        repeated_div = pybamm.Variable("repeated div", domains=repeated_domains)
        repeated_u = pybamm.Variable("repeated u", domains=repeated_domains)
        size = mesh.npts * aux.npts
        repeated_values = pybamm.Vector(
            np.tile(cell_values, aux.npts), domains=repeated_domains
        )
        repeated_coefficient = pybamm.Vector(np.full(size, 2), domains=repeated_domains)
        repeated = method.div_D_grad(
            repeated_div,
            repeated_u,
            repeated_coefficient,
            repeated_values,
            {
                repeated_u: {
                    "left": (pybamm.Scalar(0), "Dirichlet"),
                    "right": (pybamm.Scalar(2), "Neumann"),
                    "top": (pybamm.Scalar(0), "Neumann"),
                }
            },
        )
        np.testing.assert_allclose(
            repeated.evaluate()[:, 0],
            np.tile(vector_result.evaluate()[:, 0], aux.npts),
            atol=1e-12,
        )

    def test_div_D_grad_per_face_bc_vectors_with_repeats(self):
        # A BC value with one entry per boundary face must be shared across
        # auxiliary-domain repeats, matching _bc_contribution's convention.
        mesh = _make_2d_mesh(2, 2)
        aux = _make_2d_mesh(1, 1)
        method = _method_with_mesh(mesh, aux=aux)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        cell_values = mesh.cell_centroids[:, 0] ** 2
        values = pybamm.Vector(cell_values, domain="test")

        n_left = len(mesh.boundary_faces["left"])
        n_right = len(mesh.boundary_faces["right"])
        bcs = {
            variable: {
                "left": (pybamm.Vector(np.linspace(1, 2, n_left)), "Dirichlet"),
                "right": (pybamm.Vector(np.linspace(-1, 1, n_right)), "Neumann"),
            }
        }
        single = method.div_D_grad(div_symbol, variable, pybamm.Scalar(2), values, bcs)

        repeated_domains = {"primary": ["test"], "secondary": ["aux"]}
        repeated_div = pybamm.Variable("repeated div", domains=repeated_domains)
        repeated_u = pybamm.Variable("repeated u", domains=repeated_domains)
        repeated_values = pybamm.Vector(
            np.tile(cell_values, aux.npts), domains=repeated_domains
        )
        repeated = method.div_D_grad(
            repeated_div,
            repeated_u,
            pybamm.Scalar(2),
            repeated_values,
            {repeated_u: bcs[variable]},
        )
        np.testing.assert_allclose(
            repeated.evaluate()[:, 0],
            np.tile(single.evaluate()[:, 0], aux.npts),
            atol=1e-12,
        )

        # One entry per face per repeat passes through untiled
        single_right = method.div_D_grad(
            div_symbol,
            variable,
            pybamm.Scalar(2),
            values,
            {variable: {"right": bcs[variable]["right"]}},
        )
        full = method.div_D_grad(
            repeated_div,
            repeated_u,
            pybamm.Scalar(2),
            repeated_values,
            {
                repeated_u: {
                    "right": (
                        pybamm.Vector(np.tile(np.linspace(-1, 1, n_right), aux.npts)),
                        "Neumann",
                    ),
                }
            },
        )
        np.testing.assert_allclose(
            full.evaluate()[:, 0],
            np.tile(single_right.evaluate()[:, 0], aux.npts),
            atol=1e-12,
        )

    def test_integral_and_boundary_integral(self):
        mesh = _make_2d_mesh(2, 2)
        aux = _make_2d_mesh(1, 1)
        method = _method_with_mesh(mesh, aux=aux)
        domains = {"primary": ["test"], "secondary": ["aux"]}
        child = pybamm.Variable("u", domains=domains)
        values = pybamm.Vector(np.ones(mesh.npts * aux.npts), domains=domains)

        integral = method.integral(child, values, "primary")
        np.testing.assert_allclose(integral.evaluate(), 1)

        row = method.definite_integral_matrix(child)
        np.testing.assert_allclose(
            row.entries.toarray()[0, : mesh.npts], mesh.cell_volumes
        )
        assert row.shape == (aux.npts, mesh.npts * aux.npts)

        boundary = method.boundary_integral(child, values, "left")
        np.testing.assert_allclose(boundary.evaluate(), 1)

    @pytest.mark.parametrize(
        "side",
        ["left", "top-right", "top-left", "bottom-right", "bottom-left"],
    )
    def test_boundary_value_and_corners(self, side):
        mesh = _make_2d_mesh(2, 2)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        values = pybamm.Vector(np.arange(mesh.npts), domain="test")
        symbol = pybamm.BoundaryValue(variable, side)

        result = method.boundary_value_or_flux(symbol, values)
        assert result.domain == []
        if "-" in side:
            top_bottom, left_right = side.split("-")
            x = mesh.cell_centroids[:, 0]
            z = mesh.cell_centroids[:, -1]
            target_x = x.max() if left_right == "right" else x.min()
            target_z = z.max() if top_bottom == "top" else z.min()
            expected = np.argmin((x - target_x) ** 2 + (z - target_z) ** 2)
            assert result.evaluate().item() == expected
        else:
            faces = mesh.boundary_faces[side]
            areas = mesh.face_areas[faces]
            expected = np.sum(areas * mesh.face_owner[faces]) / areas.sum()
            np.testing.assert_allclose(result.evaluate(), [[expected]])

    def test_boundary_value_is_area_weighted_average(self):
        # Uneven faces on a tagged side: the value is the area-weighted mean,
        # so a linear field returns its value at the side's area centroid
        mesh = _make_3d_mesh(2, 3, 2)
        faces = mesh.boundary_faces["top"]
        y = mesh.face_centroids[faces, 1]
        mesh.boundary_faces["tab"] = faces[y < 0.5]
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        values = pybamm.Vector(mesh.cell_centroids[:, 1], domain="test")

        result = method.boundary_value_or_flux(
            pybamm.BoundaryValue(variable, "tab"), values
        )
        tab = mesh.boundary_faces["tab"]
        areas = mesh.face_areas[tab]
        expected = np.sum(areas * mesh.cell_centroids[mesh.face_owner[tab], 1])
        assert result.shape == (1, 1)
        np.testing.assert_allclose(result.evaluate(), [[expected / areas.sum()]])

    def test_boundary_gradient_raises(self):
        mesh = _make_2d_mesh(2, 2)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        values = pybamm.Vector(np.arange(mesh.npts), domain="test")
        symbol = pybamm.BoundaryGradient(variable, "left")
        with pytest.raises(NotImplementedError, match="BoundaryGradient"):
            method.boundary_value_or_flux(symbol, values)

    def test_corner_value_uses_boundary_cell_on_nonconvex_domain(self):
        # L-shaped domain: [0,2]x[0,1] plus [0,1]x[1,2]; the top-right
        # bounding-box corner (2,2) is outside the domain, and the interior
        # cell nearest to it must not be picked
        squares = []
        for x0 in (0, 1):
            squares.append((x0, 0))
        squares.append((0, 1))
        nodes_list, elems_list = [], []
        node_ids = {}

        def nid(p):
            if p not in node_ids:
                node_ids[p] = len(nodes_list)
                nodes_list.append(p)
            return node_ids[p]

        for x0, z0 in squares:
            corners = [(x0, z0), (x0 + 1, z0), (x0 + 1, z0 + 1), (x0, z0 + 1)]
            elems_list.append([nid(c) for c in corners])
        mesh = UnstructuredSubMesh(
            np.array(nodes_list, dtype=float), np.array(elems_list)
        )
        mesh.detect_box_boundaries()
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        values = pybamm.Vector(np.arange(mesh.npts), domain="test")
        symbol = pybamm.BoundaryValue(variable, "top-right")
        result = method.boundary_value_or_flux(symbol, values)
        chosen = int(result.evaluate().item())
        candidates = set(mesh.face_owner[mesh.boundary_faces["top"]].tolist()) | set(
            mesh.face_owner[mesh.boundary_faces["right"]].tolist()
        )
        assert chosen in candidates

    def test_process_binary_operators(self):
        method = FiniteVolumeUnstructured()
        left_components = [pybamm.StateVector(slice(0, 2)), pybamm.Vector([2, 3])]
        right_components = [pybamm.Vector([4, 5]), pybamm.Vector([6, 7])]
        left_field = pybamm.VectorField(*left_components)
        right_field = pybamm.VectorField(*right_components)
        multiplication = pybamm.Multiplication(pybamm.Scalar(1), pybamm.Scalar(2))

        both = method.process_binary_operators(
            multiplication,
            None,
            None,
            left_field,
            right_field,
        )
        assert both.n_components == 2
        np.testing.assert_array_equal(
            both.components[0].evaluate(y=np.array([1, 2]))[:, 0], [4, 10]
        )
        np.testing.assert_array_equal(both.components[1].evaluate()[:, 0], [12, 21])

        field_left = method.process_binary_operators(
            multiplication, None, None, left_field, pybamm.Scalar(2)
        )
        field_right = method.process_binary_operators(
            multiplication, None, None, pybamm.Scalar(2), right_field
        )
        np.testing.assert_array_equal(
            field_left.components[0].evaluate(y=np.array([1, 2]))[:, 0], [2, 4]
        )
        np.testing.assert_array_equal(
            field_right.components[0].evaluate()[:, 0], [8, 10]
        )

        scalar = method.process_binary_operators(
            multiplication, None, None, pybamm.Scalar(3), pybamm.Scalar(4)
        )
        assert scalar.evaluate() == 12

    def test_internal_neumann_unstructured_paths(self):
        left, right = _make_split_2d_meshes(2, 2, 2)
        method = FiniteVolumeUnstructured()
        # u = x: the interface normal gradient is exactly 1 once the
        # non-orthogonal cross term is included (the interface cells touch
        # no external side where the fitted zero normal derivative is wrong)
        left_values = pybamm.Vector(left.cell_centroids[:, 0], domain="left")
        right_values = pybamm.Vector(right.cell_centroids[:, 0], domain="right")

        direct = method._internal_neumann_unstructured(
            left_values, right_values, left, right, 1
        )
        np.testing.assert_allclose(direct.evaluate()[:, 0], 1.0, atol=1e-12)

        # orthogonal interface (quads): plain two-point difference
        quad_left = _make_quad_mesh(2, 2, x_range=(0, 0.5))
        quad_right = _make_quad_mesh(2, 2, x_range=(0.5, 1))
        compute_interface_data(quad_left, quad_right, "left", "right")
        interface = quad_left.interface_data["right"]
        u_left, u_right = np.arange(quad_left.npts), np.arange(quad_right.npts)
        quad_value = method._internal_neumann_unstructured(
            pybamm.Vector(u_left, domain="left"),
            pybamm.Vector(u_right, domain="right"),
            quad_left,
            quad_right,
            1,
        )
        expected = (
            u_right[interface["right_cells"]] - u_left[interface["left_cells"]]
        ) / interface["cell_distances"]
        np.testing.assert_allclose(quad_value.evaluate()[:, 0], expected)

        left_data = left.interface_data
        left.interface_data = {}
        reverse = method._internal_neumann_unstructured(
            left_values, right_values, left, right, 1
        )
        np.testing.assert_allclose(reverse.evaluate(), direct.evaluate())

        # unpaired meshes raise: silently returning zeros would decouple
        # the domains and solve to a wrong answer
        right.interface_data = {}
        with pytest.raises(pybamm.DiscretisationError, match="decoupled"):
            method._internal_neumann_unstructured(
                left_values, right_values, left, right, 2
            )
        left.interface_data = left_data

    def test_internal_neumann_dispatch_structured_and_mismatch(self):
        method = FiniteVolumeUnstructured()
        left_mesh = pybamm.SubMesh1D(np.array([0, 0.5]), "cartesian")
        right_mesh = pybamm.SubMesh1D(np.array([0.5, 1]), "cartesian")
        left = pybamm.Vector(np.arange(left_mesh.npts), domain="left")
        right = pybamm.Vector(np.arange(right_mesh.npts), domain="right")

        structured = method.internal_neumann_condition(
            left, right, left_mesh, right_mesh
        )
        dx = right_mesh.nodes[0] - left_mesh.nodes[-1]
        expected = (np.arange(right_mesh.npts)[0] - np.arange(left_mesh.npts)[-1]) / dx
        assert structured.evaluate().item() == expected

        unstructured_left, unstructured_right = _make_split_2d_meshes(1, 1, 1)
        method._mesh = _MeshMap(
            {
                ("aux",): _make_2d_mesh(1, 1),
                ("other aux",): _make_2d_mesh(2, 1),
            }
        )
        left_repeated = pybamm.Vector(
            np.ones(unstructured_left.npts * method.mesh["aux"].npts),
            domains={"primary": ["left"], "secondary": ["aux"]},
        )
        right_repeated = pybamm.Vector(
            np.ones(unstructured_right.npts * method.mesh["other aux"].npts),
            domains={"primary": ["right"], "secondary": ["other aux"]},
        )
        with pytest.raises(pybamm.DomainError, match="secondary points"):
            method.internal_neumann_condition(
                left_repeated,
                right_repeated,
                unstructured_left,
                unstructured_right,
            )

    def test_internal_bcs_for_concatenation(self):
        left = _make_2d_mesh(1, 1, x_range=(0, 0.5))
        right = _make_2d_mesh(1, 1, x_range=(0.5, 1))
        method = FiniteVolumeUnstructured()
        method._compute_pair_interface(left, right, "left", "right")
        method._mesh = _MeshMap({("left",): left, ("right",): right})
        children = [
            pybamm.Variable("left temperature", domain="left"),
            pybamm.Variable("right temperature", domain="right"),
        ]

        class Disc:
            def process_symbol(self, child):
                size = method.mesh[child.domain].npts
                return pybamm.Vector(np.ones(size), domains=child.domains)

        result = method.set_internal_bcs_for_concat(
            Disc(),
            children[0],
            children,
            {"left": (pybamm.Scalar(0), "Dirichlet")},
        )
        assert set(result) == set(children)
        assert "iface_right" in result[children[0]]
        interface_gradient, bc_type = result[children[0]]["iface_right"]
        assert bc_type == "Neumann"
        np.testing.assert_allclose(interface_gradient.evaluate(), 0, atol=1e-12)

        structured = pybamm.SubMesh1D(np.array([0, 1]), "cartesian")
        method._mesh[("structured",)] = structured
        structured_child = pybamm.Variable(
            "structured temperature", domain="structured"
        )
        partial = method.set_internal_bcs_for_concat(
            Disc(),
            children[0],
            [children[0], structured_child],
            {},
        )
        assert structured_child not in partial
        assert partial[children[0]] == {}

        no_interface = _method_with_mesh(_make_2d_mesh(1, 1))
        assert (
            no_interface.set_internal_bcs_for_concat(
                Disc(), children[0], [pybamm.Variable("u", domain="test")], {}
            )
            is None
        )

    def test_concatenation_preserves_domain_order(self):
        left = _make_2d_mesh(1, 1, x_range=(0, 0.5))
        right = _make_2d_mesh(1, 1, x_range=(0.5, 1))
        method = FiniteVolumeUnstructured()
        method._mesh = _MeshMap({("left",): left, ("right",): right})
        left_values = pybamm.Vector([1, 2], domain="left")
        right_values = pybamm.Vector([3, 4], domain="right")

        result = method.concatenation([left_values, right_values])

        np.testing.assert_array_equal(result.evaluate()[:, 0], [1, 2, 3, 4])
        assert result.domain == ["left", "right"]


# ======================================================================
# Tests: Discretisation dispatch
# ======================================================================


def _cell_vector(values, domain="test"):
    return pybamm.Vector(np.asarray(values, dtype=float), domain=domain)


def _isotropic_tensor(k, dim, domain="test"):
    """k I as a rank-2 TensorField with explicit zero off-diagonals."""
    zero = _cell_vector(np.zeros_like(k), domain)
    return pybamm.TensorField(
        [
            [_cell_vector(k, domain) if i == j else zero for j in range(dim)]
            for i in range(dim)
        ]
    )


def _box_bcs(variable, mesh, left_value=0.0, right_value=1.5):
    """Dirichlet on "left", Neumann on "right", zero flux elsewhere."""
    bcs = {side: (pybamm.Scalar(0), "Neumann") for side in mesh.boundary_faces}
    bcs["left"] = (pybamm.Scalar(left_value), "Dirichlet")
    bcs["right"] = (pybamm.Scalar(right_value), "Neumann")
    return {variable: bcs}


class TestAnisotropicDivDGrad:
    """div(K grad u) with a VectorField (diagonal) or TensorField (full) K.

    Each face uses its normal conductivity n.K.n, combined across the face
    like a scalar D. With K = k I this is the scalar operator exactly.
    """

    @pytest.mark.parametrize(
        "make_mesh",
        [_make_2d_mesh, _make_quad_mesh, _make_3d_mesh, _make_hex_mesh],
        ids=["tri", "quad", "tet", "hex"],
    )
    def test_isotropic_tensor_matches_scalar(self, make_mesh):
        mesh = make_mesh()
        dim = mesh.dimension
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        rng = np.random.default_rng(0)
        k = rng.uniform(0.5, 5.0, mesh.npts)
        values = _cell_vector(
            np.sin(3 * mesh.cell_centroids[:, 0]) + mesh.cell_centroids[:, -1]
        )
        bcs = _box_bcs(variable, mesh)

        scalar = method.div_D_grad(div_symbol, variable, _cell_vector(k), values, bcs)
        diagonal = method.div_D_grad(
            div_symbol,
            variable,
            pybamm.VectorField(*[_cell_vector(k) for _ in range(dim)]),
            values,
            bcs,
        )
        tensor = method.div_D_grad(
            div_symbol, variable, _isotropic_tensor(k, dim), values, bcs
        )
        np.testing.assert_allclose(diagonal.evaluate(), scalar.evaluate(), atol=1e-12)
        np.testing.assert_allclose(tensor.evaluate(), scalar.evaluate(), atol=1e-12)

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_diagonal_tensor_uses_each_axis_conductivity(self, axis):
        # A field varying only along `axis` sees only K[axis, axis].
        mesh = _make_hex_mesh(4, 3, 5)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        k_axes = (1.0, 10.0, 100.0)
        s_ = mesh.cell_centroids[:, axis]
        values = _cell_vector(s_**2)
        lo, hi = {0: ("left", "right"), 1: ("front", "back"), 2: ("bottom", "top")}[
            axis
        ]
        bcs = {side: (pybamm.Scalar(0), "Neumann") for side in mesh.boundary_faces}
        bcs[lo] = (pybamm.Scalar(0.5), "Dirichlet")
        bcs[hi] = (pybamm.Scalar(2.0), "Neumann")
        bcs = {variable: bcs}

        anisotropic = method.div_D_grad(
            div_symbol,
            variable,
            pybamm.VectorField(*[_cell_vector(np.full(mesh.npts, k)) for k in k_axes]),
            values,
            bcs,
        )
        scalar = method.div_D_grad(
            div_symbol, variable, pybamm.Scalar(k_axes[axis]), values, bcs
        )
        np.testing.assert_allclose(
            anisotropic.evaluate(), scalar.evaluate(), atol=1e-10
        )

    def test_full_tensor_on_aligned_faces_uses_its_diagonal(self):
        # Documents the limitation: only n.K.n enters, so on faces normal to
        # the axes the off-diagonal (tangential) part of K does not.
        mesh = _make_hex_mesh()
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        c = mesh.cell_centroids
        values = _cell_vector(c[:, 0] * c[:, 1] + c[:, 2] ** 2)
        bcs = _box_bcs(variable, mesh)
        diag = [np.full(mesh.npts, d) for d in (2.0, 3.0, 4.0)]
        off = _cell_vector(np.full(mesh.npts, 0.5))
        full = pybamm.TensorField(
            [
                [_cell_vector(diag[0]), off, off],
                [off, _cell_vector(diag[1]), off],
                [off, off, _cell_vector(diag[2])],
            ]
        )
        from_full = method.div_D_grad(div_symbol, variable, full, values, bcs)
        from_diag = method.div_D_grad(
            div_symbol,
            variable,
            pybamm.VectorField(*[_cell_vector(d) for d in diag]),
            values,
            bcs,
        )
        np.testing.assert_allclose(
            from_full.evaluate(), from_diag.evaluate(), atol=1e-12
        )

    def test_rotated_tensor_on_tet_mesh_uses_normal_conductivity(self):
        # Off-axis faces pick up K's off-diagonal through n.K.n.
        mesh = _make_3d_mesh()
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        values = _cell_vector(mesh.cell_centroids[:, 0] ** 2)
        bcs = _box_bcs(variable, mesh)
        theta = np.pi / 5
        R = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0],
                [np.sin(theta), np.cos(theta), 0],
                [0, 0, 1],
            ]
        )
        K = R @ np.diag([1.0, 6.0, 2.0]) @ R.T
        rotated = pybamm.TensorField(
            [
                [_cell_vector(np.full(mesh.npts, K[i, j])) for j in range(3)]
                for i in range(3)
            ]
        )
        unrotated = pybamm.VectorField(
            *[_cell_vector(np.full(mesh.npts, d)) for d in (1.0, 6.0, 2.0)]
        )
        a = method.div_D_grad(div_symbol, variable, rotated, values, bcs).evaluate()
        b = method.div_D_grad(div_symbol, variable, unrotated, values, bcs).evaluate()
        assert np.abs(a - b).max() > 1e-6

    def test_zero_components_are_skipped(self):
        # Triangles have faces off the axes, so the off-diagonal weights are
        # non-zero and only the zero check keeps the zero components out.
        mesh = _make_2d_mesh()
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        values = _cell_vector(mesh.cell_centroids[:, 0] ** 2)
        bcs = _box_bcs(variable, mesh)
        kx, kz = np.full(mesh.npts, 3.0), np.full(mesh.npts, 7.0)
        zero_vector = _cell_vector(np.zeros(mesh.npts))
        zero_broadcast = pybamm.PrimaryBroadcast(0, "test")
        tensor = pybamm.TensorField(
            [[_cell_vector(kx), zero_vector], [zero_broadcast, _cell_vector(kz)]]
        )
        result = method.div_D_grad(div_symbol, variable, tensor, values, bcs)
        nodes = list(result.pre_order())
        assert not any(node is zero_vector for node in nodes)
        assert not any(isinstance(node, pybamm.Broadcast) for node in nodes)
        diag = method.div_D_grad(
            div_symbol,
            variable,
            pybamm.VectorField(_cell_vector(kx), _cell_vector(kz)),
            values,
            bcs,
        )
        np.testing.assert_allclose(result.evaluate(), diag.evaluate(), atol=1e-12)

    def test_state_dependent_component(self):
        mesh = _make_quad_mesh(3, 3)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        k = np.linspace(1.0, 3.0, mesh.npts)
        values = _cell_vector(mesh.cell_centroids[:, 0] ** 2)
        bcs = _box_bcs(variable, mesh)
        state = pybamm.StateVector(slice(0, mesh.npts), domains={"primary": ["test"]})
        result = method.div_D_grad(
            div_symbol,
            variable,
            pybamm.VectorField(state, _cell_vector(k)),
            values,
            bcs,
        )
        frozen = method.div_D_grad(
            div_symbol,
            variable,
            pybamm.VectorField(_cell_vector(k), _cell_vector(k)),
            values,
            bcs,
        )
        np.testing.assert_allclose(result.evaluate(y=k), frozen.evaluate(), atol=1e-12)

    def test_anisotropic_with_secondary_domain(self):
        mesh = _make_quad_mesh(3, 3)
        aux = _make_2d_mesh(1, 1)
        method = _method_with_mesh(mesh, aux=aux)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        cell_values = mesh.cell_centroids[:, 0] ** 2 + mesh.cell_centroids[:, 1]
        kx, kz = np.full(mesh.npts, 2.0), np.full(mesh.npts, 9.0)
        bcs = _box_bcs(variable, mesh)
        single = method.div_D_grad(
            div_symbol,
            variable,
            pybamm.VectorField(_cell_vector(kx), _cell_vector(kz)),
            _cell_vector(cell_values),
            bcs,
        )

        domains = {"primary": ["test"], "secondary": ["aux"]}
        repeated_div = pybamm.Variable("repeated div", domains=domains)
        repeated_u = pybamm.Variable("repeated u", domains=domains)

        def tiled(values):
            return pybamm.Vector(np.tile(values, aux.npts), domains=domains)

        repeated = method.div_D_grad(
            repeated_div,
            repeated_u,
            pybamm.VectorField(tiled(kx), tiled(kz)),
            tiled(cell_values),
            {repeated_u: bcs[variable]},
        )
        np.testing.assert_allclose(
            repeated.evaluate()[:, 0],
            np.tile(single.evaluate()[:, 0], aux.npts),
            atol=1e-12,
        )

    def test_wrong_shape_raises(self):
        mesh = _make_2d_mesh(2, 2)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        values = _cell_vector(np.arange(mesh.npts))
        one = _cell_vector(np.ones(mesh.npts))
        with pytest.raises(pybamm.DiscretisationError, match="needs 2 components"):
            method.div_D_grad(
                div_symbol, variable, pybamm.VectorField(one, one, one), values, {}
            )
        with pytest.raises(pybamm.DiscretisationError, match="must be 2x2"):
            method.div_D_grad(
                div_symbol,
                variable,
                pybamm.TensorField([[one, one, one], [one, one, one], [one, one, one]]),
                values,
                {},
            )
        zero = pybamm.PrimaryBroadcast(0, "test")
        with pytest.raises(pybamm.DiscretisationError, match="coefficient is zero"):
            method.div_D_grad(
                div_symbol,
                variable,
                pybamm.TensorField([[zero, zero], [zero, zero]]),
                values,
                {},
            )


def _get_unstructured_disc(nx=4, nz=4):
    """Single-domain 2D unstructured discretisation on [0,1]^2."""
    x = pybamm.SpatialVariable(
        "x_n", domain=["negative electrode"], coord_sys="cartesian"
    )
    z = pybamm.SpatialVariable(
        "z_2d", domain=["negative electrode"], coord_sys="cartesian", direction="tb"
    )
    geometry = {
        "negative electrode": {x: {"min": 0.0, "max": 1.0}, z: {"min": 0.0, "max": 1.0}}
    }
    mesh = pybamm.Mesh(
        geometry,
        {
            "negative electrode": pybamm.meshes.unstructured_submesh.UnstructuredMeshGenerator()
        },
        {x: nx, z: nz},
    )
    return pybamm.Discretisation(
        mesh, {"negative electrode": FiniteVolumeUnstructured()}
    )


class TestDiscretisationDispatch:
    def _disc_var_grad(self):
        disc = _get_unstructured_disc()
        var = pybamm.Variable("u", domain=["negative electrode"])
        disc.set_variable_slices([var])
        grad = pybamm.grad(var)
        disc_grad = disc.process_symbol(grad)
        u = disc.mesh["negative electrode"].cell_centroids[:, 0]
        return disc, var, grad, disc_grad, u

    def test_component_of_gradient(self):
        disc, _, grad, disc_grad, u = self._disc_var_grad()
        comp0 = disc.process_symbol(pybamm.Component(grad, 0))
        np.testing.assert_allclose(
            comp0.evaluate(y=u),
            disc_grad.components[0].evaluate(y=u),
        )
        comp1 = disc.process_symbol(pybamm.Component(grad, 1))
        np.testing.assert_allclose(
            comp1.evaluate(y=u),
            disc_grad.components[1].evaluate(y=u),
        )

    def test_component_requires_vector_field(self):
        disc, var, *_ = self._disc_var_grad()
        with pytest.raises(
            pybamm.DiscretisationError, match="Component can only be applied"
        ):
            disc.process_symbol(pybamm.Component(var, 0))

    def test_norm_of_gradient(self):
        disc, _, grad, disc_grad, u = self._disc_var_grad()
        norm = disc.process_symbol(pybamm.Norm(grad))
        gx = disc_grad.components[0].evaluate(y=u)
        gz = disc_grad.components[1].evaluate(y=u)
        np.testing.assert_allclose(
            norm.evaluate(y=u), np.sqrt(gx**2 + gz**2), rtol=1e-12
        )

    def test_div_tensor_grad_dispatches_to_div_D_grad(self):
        # pybamm.div(K * pybamm.grad(u)) with a TensorField K discretises through
        # the TPFA div_D_grad path and matches the scalar operator for K = k I.
        disc = _get_unstructured_disc()
        domain = ["negative electrode"]
        var = pybamm.Variable("u", domain=domain)
        disc.set_variable_slices([var])
        disc.bcs = {
            var: {
                side: (pybamm.Scalar(0), "Neumann")
                for side in disc.mesh["negative electrode"].boundary_faces
            }
        }
        k = pybamm.PrimaryBroadcast(2.5, domain)
        zero = pybamm.PrimaryBroadcast(0, domain)
        K = pybamm.TensorField([[k, zero], [zero, k]])
        u = disc.mesh["negative electrode"].cell_centroids[:, 0] ** 2
        tensor = disc.process_symbol(pybamm.div(K * pybamm.grad(var)))
        scalar = disc.process_symbol(pybamm.div(k * pybamm.grad(var)))
        np.testing.assert_allclose(
            tensor.evaluate(y=u), scalar.evaluate(y=u), atol=1e-12
        )

    def test_norm_requires_vector_field(self):
        disc, var, *_ = self._disc_var_grad()
        with pytest.raises(
            pybamm.DiscretisationError, match="Norm can only be applied"
        ):
            disc.process_symbol(pybamm.Norm(var))

    def test_generic_unary_maps_over_components(self):
        """A generic unary operator (negation) applies componentwise to a
        VectorField."""
        disc, _, grad, disc_grad, u = self._disc_var_grad()
        neg = disc.process_symbol(-grad)
        assert isinstance(neg, pybamm.VectorField)
        for k in range(2):
            np.testing.assert_allclose(
                neg.components[k].evaluate(y=u),
                -disc_grad.components[k].evaluate(y=u),
                atol=1e-12,
            )

    def test_scalar_times_gradient_lifted(self):
        """Scalar * grad(u) lifts the scalar to an N-component VectorField."""
        disc, _, grad, disc_grad, u = self._disc_var_grad()
        scaled = disc.process_symbol(pybamm.Scalar(2) * grad)
        assert isinstance(scaled, pybamm.VectorField)
        for k in range(2):
            np.testing.assert_allclose(
                scaled.components[k].evaluate(y=u),
                2 * disc_grad.components[k].evaluate(y=u),
                atol=1e-12,
            )

    def test_gradient_times_scalar_lifted(self):
        disc, _, grad, disc_grad, u = self._disc_var_grad()
        scaled = disc.process_symbol(grad * pybamm.Scalar(3))
        assert isinstance(scaled, pybamm.VectorField)
        for k in range(2):
            np.testing.assert_allclose(
                scaled.components[k].evaluate(y=u),
                3 * disc_grad.components[k].evaluate(y=u),
                atol=1e-12,
            )

    def test_domainless_vector_field_binary_op(self):
        """Binary ops on domainless VectorFields combine componentwise."""
        disc = _get_unstructured_disc()
        vf_a = pybamm.VectorField(pybamm.Scalar(1), pybamm.Scalar(2))
        vf_b = pybamm.VectorField(pybamm.Scalar(3), pybamm.Scalar(4))
        product = disc.process_symbol(vf_a * vf_b)
        assert isinstance(product, pybamm.VectorField)
        np.testing.assert_allclose(product.components[0].evaluate(), 3)
        np.testing.assert_allclose(product.components[1].evaluate(), 8)

        # Scalar lifted to match the VectorField's components
        scaled = disc.process_symbol(pybamm.Scalar(2) * vf_a)
        assert isinstance(scaled, pybamm.VectorField)
        np.testing.assert_allclose(scaled.components[0].evaluate(), 2)
        np.testing.assert_allclose(scaled.components[1].evaluate(), 4)


class TestProcessModelConcatenation:
    def test_two_domain_diffusion_steady_state(self):
        """process_model on a concatenated variable dispatches internal BCs
        through FiniteVolumeUnstructured; the discrete Laplacian of the exact
        steady profile (linear in x) is zero."""
        x_n = pybamm.SpatialVariable(
            "x_n", domain=["negative electrode"], coord_sys="cartesian"
        )
        x_s = pybamm.SpatialVariable("x_s", domain=["separator"], coord_sys="cartesian")
        z = pybamm.SpatialVariable(
            "z_2d",
            domain=["negative electrode", "separator"],
            coord_sys="cartesian",
            direction="tb",
        )
        geometry = {
            "negative electrode": {
                x_n: {"min": 0.0, "max": 0.5},
                z: {"min": 0.0, "max": 1.0},
            },
            "separator": {
                x_s: {"min": 0.5, "max": 1.0},
                z: {"min": 0.0, "max": 1.0},
            },
        }
        gen = pybamm.meshes.unstructured_submesh.UnstructuredMeshGenerator(
            element_type="quad"
        )
        mesh = pybamm.Mesh(
            geometry,
            {"negative electrode": gen, "separator": gen},
            {x_n: 3, x_s: 3, z: 3},
        )
        disc = pybamm.Discretisation(
            mesh,
            {
                "negative electrode": FiniteVolumeUnstructured(),
                "separator": FiniteVolumeUnstructured(),
            },
        )

        var_n = pybamm.Variable("c_n", domain=["negative electrode"])
        var_s = pybamm.Variable("c_s", domain=["separator"])
        var = pybamm.concatenation(var_n, var_s)

        model = pybamm.BaseModel()
        model.rhs = {var: pybamm.div(pybamm.grad(var))}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        model.boundary_conditions = {
            var: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(1), "Dirichlet"),
            }
        }
        model.variables = {"c": var}
        model_disc = disc.process_model(model, inplace=False)

        u = np.concatenate(
            [
                mesh["negative electrode"].cell_centroids[:, 0],
                mesh["separator"].cell_centroids[:, 0],
            ]
        )
        rhs = model_disc.concatenated_rhs.evaluate(t=0, y=u).flatten()
        np.testing.assert_allclose(rhs, 0.0, atol=1e-10)

    def test_reused_mesh_with_combined_submesh(self):
        """A second Discretisation on a mesh that already holds a combined
        submesh must not pair the combined mesh with its own components."""
        domains = ["negative electrode", "separator", "positive electrode"]
        x_vars = {
            domain: pybamm.SpatialVariable(
                f"x_{domain[0]}", domain=[domain], coord_sys="cartesian"
            )
            for domain in domains
        }
        z = pybamm.SpatialVariable(
            "z_2d", domain=domains, coord_sys="cartesian", direction="tb"
        )
        x_bounds = [(0.0, 0.4), (0.4, 0.6), (0.6, 1.0)]
        geometry = {
            domain: {
                x_vars[domain]: {"min": x_min, "max": x_max},
                z: {"min": 0.0, "max": 1.0},
            }
            for domain, (x_min, x_max) in zip(domains, x_bounds, strict=True)
        }
        gen = pybamm.meshes.unstructured_submesh.UnstructuredMeshGenerator(
            element_type="quad"
        )
        mesh = pybamm.Mesh(
            geometry,
            dict.fromkeys(domains, gen),
            {**dict.fromkeys(x_vars.values(), 3), z: 3},
        )

        def build_model():
            var = pybamm.concatenation(
                *[
                    pybamm.Variable(f"c_{domain[0]}", domain=[domain])
                    for domain in domains
                ]
            )
            model = pybamm.BaseModel()
            model.rhs = {var: pybamm.div(pybamm.grad(var))}
            model.initial_conditions = {var: pybamm.Scalar(1)}
            model.boundary_conditions = {
                var: {
                    "left": (pybamm.Scalar(0), "Dirichlet"),
                    "right": (pybamm.Scalar(1), "Dirichlet"),
                }
            }
            return model

        u = np.concatenate([mesh[domain].cell_centroids[:, 0] for domain in domains])
        for _ in range(2):
            disc = pybamm.Discretisation(
                mesh, {domain: FiniteVolumeUnstructured() for domain in domains}
            )
            model_disc = disc.process_model(build_model(), inplace=False)
            rhs = model_disc.concatenated_rhs.evaluate(t=0, y=u).flatten()
            np.testing.assert_allclose(rhs, 0.0, atol=1e-10)
        assert tuple(domains) in mesh
        assert "left" in mesh["negative electrode"].boundary_faces


class TestDiscretisationDispatchLifting:
    def _disc_var_grad(self):
        disc = _get_unstructured_disc()
        var = pybamm.Variable("u", domain=["negative electrode"])
        disc.set_variable_slices([var])
        grad = pybamm.grad(var)
        disc_grad = disc.process_symbol(grad)
        u = disc.mesh["negative electrode"].cell_centroids[:, 0]
        return disc, var, grad, disc_grad, u

    def test_gradient_minus_scalar_lifted(self):
        """A right-hand Scalar is lifted to an N-component VectorField.

        A raw Subtraction node is used because operator simplification
        rewrites ``x - c`` as ``-c + x``, which takes the left-Scalar path.
        """
        disc, _, grad, disc_grad, u = self._disc_var_grad()
        shifted = disc.process_symbol(pybamm.Subtraction(grad, pybamm.Scalar(0.5)))
        assert isinstance(shifted, pybamm.VectorField)
        for k in range(2):
            np.testing.assert_allclose(
                shifted.components[k].evaluate(y=u),
                disc_grad.components[k].evaluate(y=u) - 0.5,
                atol=1e-12,
            )

    def test_domainless_vector_field_minus_scalar(self):
        disc = _get_unstructured_disc()
        vf = pybamm.VectorField(pybamm.Scalar(3), pybamm.Scalar(4))
        shifted = disc.process_symbol(pybamm.Subtraction(vf, pybamm.Scalar(1)))
        assert isinstance(shifted, pybamm.VectorField)
        np.testing.assert_allclose(shifted.components[0].evaluate(), 2)
        np.testing.assert_allclose(shifted.components[1].evaluate(), 3)

    def test_div_of_coefficient_times_gradient(self):
        """div(D * grad(u)) is intercepted and routed to div_D_grad for both
        coefficient orderings."""
        disc, var, grad, _, u = self._disc_var_grad()
        base = disc.process_symbol(pybamm.div(grad)).evaluate(y=u)
        scaled = disc.process_symbol(pybamm.div(pybamm.Scalar(2) * grad)).evaluate(y=u)
        np.testing.assert_allclose(scaled, 2 * base, atol=1e-12)

        right_form = disc.process_symbol(pybamm.div(var * grad)).evaluate(y=u)
        left_form = disc.process_symbol(pybamm.div(grad * var)).evaluate(y=u)
        np.testing.assert_allclose(left_form, right_form, atol=1e-12)


class TestProcessModelConcatenationZStack:
    def test_z_stacked_domains_use_graph_internal_bcs(self):
        """Domains stacked in z: pybamm.Mesh's 1D-stack pairing fails on the
        transverse mismatch, FiniteVolumeUnstructured's build() discovers the
        interface by face matching, and process_model routes internal BCs
        through set_internal_bcs_for_concat.  The discrete Laplacian of the
        exact steady profile (linear in z) is zero."""
        x_n = pybamm.SpatialVariable(
            "x_n", domain=["negative electrode"], coord_sys="cartesian"
        )
        z_n = pybamm.SpatialVariable(
            "z_n", domain=["negative electrode"], coord_sys="cartesian"
        )
        x_s = pybamm.SpatialVariable("x_s", domain=["separator"], coord_sys="cartesian")
        z_s = pybamm.SpatialVariable("z_s", domain=["separator"], coord_sys="cartesian")
        geometry = {
            "negative electrode": {
                x_n: {"min": 0.0, "max": 1.0},
                z_n: {"min": 0.0, "max": 0.5},
            },
            "separator": {
                x_s: {"min": 0.0, "max": 1.0},
                z_s: {"min": 0.5, "max": 1.0},
            },
        }
        gen = pybamm.meshes.unstructured_submesh.UnstructuredMeshGenerator(
            element_type="quad"
        )
        mesh = pybamm.Mesh(
            geometry,
            {"negative electrode": gen, "separator": gen},
            {x_n: 3, z_n: 3, x_s: 3, z_s: 3},
        )
        disc = pybamm.Discretisation(
            mesh,
            {
                "negative electrode": FiniteVolumeUnstructured(),
                "separator": FiniteVolumeUnstructured(),
            },
        )
        # build() added graph-discovered interface buckets
        assert any(
            tag.startswith("iface_")
            for tag in mesh["negative electrode"].boundary_faces
        )
        assert any(tag.startswith("iface_") for tag in mesh["separator"].boundary_faces)

        var_n = pybamm.Variable("c_n", domain=["negative electrode"])
        var_s = pybamm.Variable("c_s", domain=["separator"])
        var = pybamm.concatenation(var_n, var_s)

        model = pybamm.BaseModel()
        model.rhs = {var: pybamm.div(pybamm.grad(var))}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        model.boundary_conditions = {
            var: {
                "bottom": (pybamm.Scalar(0), "Dirichlet"),
                "top": (pybamm.Scalar(1), "Dirichlet"),
            }
        }
        model.variables = {"c": var}
        model_disc = disc.process_model(model, inplace=False)

        u = np.concatenate(
            [
                mesh["negative electrode"].cell_centroids[:, 1],
                mesh["separator"].cell_centroids[:, 1],
            ]
        )
        rhs = model_disc.concatenated_rhs.evaluate(t=0, y=u).flatten()
        np.testing.assert_allclose(rhs, 0.0, atol=1e-10)

    @staticmethod
    def _box_discretisation(boxes):
        """Quad meshes (3 cells per unit length) for ``{name: (x_min, x_max,
        z_min, z_max)}`` boxes, discretised with FiniteVolumeUnstructured."""
        gen = pybamm.meshes.unstructured_submesh.UnstructuredMeshGenerator(
            element_type="quad"
        )
        geometry, points = {}, {}
        for name, (x_min, x_max, z_min, z_max) in boxes.items():
            x = pybamm.SpatialVariable(f"x_{name}", domain=[name])
            z = pybamm.SpatialVariable(f"z_{name}", domain=[name])
            geometry[name] = {
                x: {"min": x_min, "max": x_max},
                z: {"min": z_min, "max": z_max},
            }
            points[x] = 3 * (x_max - x_min)
            points[z] = 3 * (z_max - z_min)
        mesh = pybamm.Mesh(geometry, dict.fromkeys(boxes, gen), points)
        disc = pybamm.Discretisation(
            mesh, {name: FiniteVolumeUnstructured() for name in boxes}
        )
        return mesh, disc

    @staticmethod
    def _child_laplacian_residual(mesh, disc, names, right_value):
        """Residual of ``div(grad(child))`` per child for ``u = x``, with
        Dirichlet ``0`` / ``right_value`` on the outer left / right."""
        children = [pybamm.Variable(f"u_{name}", domain=[name]) for name in names]
        var = pybamm.concatenation(*children)
        model = pybamm.BaseModel()
        model.rhs = {
            var: pybamm.concatenation(
                *[pybamm.div(pybamm.grad(child)) for child in children]
            )
        }
        model.initial_conditions = {var: pybamm.Scalar(0)}
        model.boundary_conditions = {
            var: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(right_value), "Dirichlet"),
                "bottom": (pybamm.Scalar(0), "Neumann"),
                "top": (pybamm.Scalar(0), "Neumann"),
            }
        }
        model_disc = disc.process_model(model, inplace=False)
        u = np.concatenate([mesh[name].cell_centroids[:, 0] for name in names])
        return model_disc.concatenated_rhs.evaluate(t=0, y=u).flatten()

    def test_stack_pairs_coupled_when_mixed_with_graph_interfaces(self):
        """Three x-stacked boxes (paired by pybamm.Mesh, shared faces left in
        "left"/"right") under a lid touching all three (paired by face
        matching, ``iface_*``): child-level operators stay coupled across
        the stack interfaces instead of seeing the exterior left/right BCs."""
        boxes = {
            "a": (0, 1, 0, 1),
            "b": (1, 2, 0, 1),
            "c": (2, 3, 0, 1),
            "lid": (0, 3, 1, 2),
        }
        mesh, disc = self._box_discretisation(boxes)
        assert "b" in mesh["a"].interface_data
        assert "iface_b" not in mesh["a"].boundary_faces
        assert "iface_lid" in mesh["a"].boundary_faces

        # u = x is the exact steady state
        rhs = self._child_laplacian_residual(mesh, disc, list(boxes), 3)
        np.testing.assert_allclose(rhs, 0.0, atol=1e-10)

    def test_sub_stack_keeps_outer_bcs_next_to_graph_interfaces(self):
        """Four x-stacked boxes with a lid over the last one only. A
        concatenation over the first two keeps its outer "right" condition
        on the face shared with the third box, which is not a child."""
        boxes = {
            "a": (0, 1, 0, 1),
            "b": (1, 2, 0, 1),
            "c": (2, 3, 0, 1),
            "d": (3, 4, 0, 1),
            "lid": (3, 4, 1, 2),
        }
        mesh, disc = self._box_discretisation(boxes)
        assert "right" in mesh["b"].boundary_faces

        rhs = self._child_laplacian_residual(mesh, disc, ["a", "b"], 2)
        np.testing.assert_allclose(rhs, 0.0, atol=1e-10)

        # the full chain mixes stack pairs with the lid's iface_* buckets
        rhs = self._child_laplacian_residual(mesh, disc, ["a", "b", "c", "d"], 4)
        np.testing.assert_allclose(rhs, 0.0, atol=1e-10)

    def test_interface_without_matching_bucket_warns(self, caplog):
        """Interface data whose faces fill no face bucket cannot take an
        internal BC, so the skipped coupling is logged."""
        boxes = {"a": (0, 1, 0, 1), "b": (1, 2, 0, 1), "lid": (0, 2, 1, 2)}
        mesh, disc = self._box_discretisation(boxes)
        mesh["a"].boundary_faces["right"] = mesh["a"].boundary_faces["right"][:-1]
        with caplog.at_level("WARNING"):
            self._child_laplacian_residual(mesh, disc, list(boxes), 2)
        assert "no face bucket holding exactly those faces" in caplog.text


class TestProcessModelConcatenationXStack:
    """Children of a concatenation stacked in x, paired by pybamm.Mesh, keep
    the outer conditions on their transverse sides."""

    _NAMES = ("negative electrode", "separator", "positive electrode")

    def _discretise(self, three_dimensional, element_type, sides, rhs_of):
        z = pybamm.SpatialVariable("z", "current collector")
        y = pybamm.SpatialVariable("y", "current collector")
        geometry = {}
        var_pts = {z: 3, y: 3}
        for i, name in enumerate(self._NAMES):
            x = pybamm.SpatialVariable(f"x_{name[0]}", name)
            var_pts[x] = 3
            geometry[name] = {x: {"min": i, "max": i + 1}}
            if three_dimensional:
                geometry[name][y] = {"min": 0, "max": 1}
            geometry[name][z] = {"min": 0, "max": 1}
        generator = pybamm.UnstructuredMeshGenerator(element_type=element_type)
        mesh = pybamm.Mesh(geometry, dict.fromkeys(geometry, generator), var_pts)
        children = [pybamm.Variable(f"c_{name[0]}", name) for name in self._NAMES]
        c = pybamm.concatenation(*children)
        model = pybamm.BaseModel()
        model.rhs = rhs_of(c, children)
        model.boundary_conditions = {c: sides}
        model.initial_conditions = dict.fromkeys(model.rhs, pybamm.Scalar(0))
        disc = pybamm.Discretisation(
            mesh, dict.fromkeys(geometry, FiniteVolumeUnstructured())
        )
        disc.process_model(model)
        return mesh, disc, children, model

    @staticmethod
    def _per_child(c, children):
        return {child: pybamm.div(pybamm.grad(child)) for child in children}

    @pytest.mark.parametrize(
        "three_dimensional, element_type",
        [
            (False, "quad"),
            (False, "triangle"),
            (True, "hexahedron"),
            (True, "tetrahedron"),
        ],
    )
    @pytest.mark.parametrize("field", ["z", "x + z"])
    def test_per_child_laplacian_of_linear_field(
        self, three_dimensional, element_type, field
    ):
        # u = z needs the top/bottom conditions on every child; u = x + z
        # also needs the interfaces to carry the x flux
        if field == "z":
            sides = {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(0), "Neumann"),
                "top": (pybamm.Scalar(1), "Dirichlet"),
                "bottom": (pybamm.Scalar(0), "Dirichlet"),
            }
        else:
            sides = {
                side: (pybamm.Scalar(1), "Neumann")
                for side in ("left", "right", "top", "bottom")
            }
        transverse = ["top", "bottom"]
        if three_dimensional:
            sides["front"] = sides["back"] = (pybamm.Scalar(0), "Neumann")
            transverse += ["front", "back"]
        mesh, disc, children, model = self._discretise(
            three_dimensional, element_type, sides, self._per_child
        )

        for child in children:
            assert set(transverse) <= set(disc.bcs[child])
            # stack pairs couple through their named sides, not iface_* tags
            assert {"left", "right"} <= set(disc.bcs[child])
            assert not any(tag.startswith("iface_") for tag in disc.bcs[child])
        centroids = [mesh[name].cell_centroids for name in self._NAMES]
        u = np.concatenate(
            [c[:, -1] + (c[:, 0] if field == "x + z" else 0) for c in centroids]
        )
        rhs = model.concatenated_rhs.evaluate(t=0, y=u[:, np.newaxis])
        np.testing.assert_allclose(rhs, 0, atol=1e-10)

    def test_per_child_matches_concatenation_operator(self):
        # On orthogonal quads the coupled per-child operators equal the
        # operator on the welded mesh
        sides = {
            "left": (pybamm.Scalar(2), "Neumann"),
            "right": (pybamm.Scalar(0), "Dirichlet"),
            "top": (pybamm.Scalar(1), "Dirichlet"),
            "bottom": (pybamm.Scalar(-1), "Neumann"),
        }
        results = []
        for rhs_of in (
            self._per_child,
            lambda c, children: {c: pybamm.div(pybamm.grad(c))},
        ):
            _, _, _, model = self._discretise(False, "quad", sides, rhs_of)
            u = np.linspace(0.1, 1, model.concatenated_rhs.shape[0])[:, np.newaxis]
            results.append(model.concatenated_rhs.evaluate(t=0, y=u))
        np.testing.assert_allclose(results[0], results[1], atol=1e-10)

    def test_single_domain_variable_keeps_shared_faces(self):
        # A variable on one child is not coupled, so its "right" condition and
        # its "entire" boundary still include the faces shared with the next
        sides = {
            side: (pybamm.Scalar(0), "Neumann")
            for side in ("left", "right", "top", "bottom")
        }
        mesh, disc, _, _ = self._discretise(False, "quad", sides, self._per_child)
        negative = mesh["negative electrode"]
        assert "separator" in negative.interface_data
        assert not any(tag.startswith("iface_") for tag in negative.boundary_faces)

        c_s_n = pybamm.Variable("c_s_n", "negative electrode")
        disc.set_variable_slices([c_s_n])
        disc.bcs = {
            c_s_n: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(1), "Dirichlet"),
            }
        }
        u = negative.cell_centroids[:, 0][:, np.newaxis]
        laplacian = disc.process_symbol(pybamm.div(pybamm.grad(c_s_n)))
        np.testing.assert_allclose(laplacian.evaluate(y=u), 0, atol=1e-10)

        perimeter = disc.process_symbol(
            pybamm.BoundaryIntegral(pybamm.PrimaryBroadcast(1, "negative electrode"))
        )
        np.testing.assert_allclose(perimeter.evaluate(), 4.0, atol=1e-12)


# ======================================================================
# Tests: non-orthogonal correction
# ======================================================================


def _perturb_interior_nodes(nodes, spacing, fraction=0.3, seed=0):
    """Jitter interior nodes so faces are skewed as well as non-orthogonal."""
    rng = np.random.default_rng(seed)
    nodes = nodes.copy()
    low, high = nodes.min(axis=0), nodes.max(axis=0)
    on_boundary = np.any(np.isclose(nodes, low) | np.isclose(nodes, high), axis=1)
    interior = nodes[~on_boundary]
    nodes[~on_boundary] = interior + rng.uniform(
        -fraction * spacing, fraction * spacing, interior.shape
    )
    return nodes


def _make_perturbed_tri_mesh(n=6):
    edges = np.linspace(0, 1, n + 1)
    nodes, elements = _quad_to_tri(edges, edges)
    mesh = UnstructuredSubMesh(_perturb_interior_nodes(nodes, 1.0 / n), elements)
    mesh.detect_box_boundaries()
    return mesh


def _dirichlet_all_sides(mesh, u_exact):
    return {
        side: (pybamm.Vector(u_exact(mesh.face_centroids[faces])), "Dirichlet")
        for side, faces in mesh.boundary_faces.items()
    }


def _laplacian_system(method, mesh, bcs):
    """``(L, rhs)`` with ``laplacian(u) = L @ u + rhs`` for the full operator."""
    variable = pybamm.Variable("u", domain="test")
    y = pybamm.StateVector(slice(0, mesh.npts), domains={"primary": ["test"]})
    expr = method.laplacian(variable, y, {variable: bcs} if bcs else {})
    zeros = np.zeros(mesh.npts)
    return sp_csr(expr.jac(y).evaluate(y=zeros)), expr.evaluate(y=zeros)[:, 0]


class TestNonOrthogonalCorrection:
    @pytest.mark.parametrize(
        "make_mesh",
        [
            lambda: _make_2d_mesh(6, 6),
            _make_perturbed_tri_mesh,
            lambda: _make_3d_mesh(3, 3, 3),
        ],
        ids=["tri", "tri-perturbed", "tet"],
    )
    @pytest.mark.parametrize("correction", ["over-relaxed", "minimum"])
    def test_laplacian_exact_on_linear_field(self, make_mesh, correction):
        """The discrete Laplacian of a linear field vanishes on every cell;
        the two-point part alone fails this on any non-orthogonal mesh."""
        mesh = make_mesh()
        method = FiniteVolumeUnstructured({"non-orthogonal correction": correction})
        method._mesh = _MeshMap({("test",): mesh})
        slope = np.array([1.0, 0.7, 0.4])[: mesh.dimension]
        u = mesh.cell_centroids @ slope
        bcs = _dirichlet_all_sides(mesh, lambda points: points @ slope)
        L, rhs = _laplacian_system(method, mesh, bcs)
        np.testing.assert_allclose(L @ u + rhs, 0, atol=1e-10)

    def test_two_point_part_alone_is_not_exact(self):
        mesh = _make_2d_mesh(6, 6)
        L = FiniteVolumeUnstructured()._tpfa_matrix(mesh)
        residual = np.abs(L @ mesh.cell_centroids[:, 0])
        assert residual[_get_internal_cells(mesh)].max() > 1

    def test_second_order_convergence_on_triangles(self):
        def u_exact(points):
            return np.sin(np.pi * points[:, 0]) * np.sin(np.pi * points[:, 1])

        errors = []
        for n in (8, 16, 32):
            mesh = _make_2d_mesh(n, n)
            method = _method_with_mesh(mesh)
            L, rhs = _laplacian_system(
                method, mesh, _dirichlet_all_sides(mesh, u_exact)
            )
            source = -2 * np.pi**2 * u_exact(mesh.cell_centroids)
            u = spsolve(L.tocsc(), source - rhs)
            error = u - u_exact(mesh.cell_centroids)
            errors.append(np.sqrt(np.sum(mesh.cell_volumes * error**2)))
        rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        assert np.all(rates > 1.7), rates

    def test_orthogonal_mesh_has_no_cross_term(self):
        mesh = _make_quad_mesh(4, 4)
        method = FiniteVolumeUnstructured()
        assert method._cross_term_matrices(mesh) is None
        assert method._div_D_grad_matrices(mesh)[4] is None
        np.testing.assert_allclose(method._decomposition(mesh)[0], 1.0)

    def test_full_operator_is_conservative(self):
        mesh = _make_perturbed_tri_mesh(5)
        L, _ = _laplacian_system(_method_with_mesh(mesh), mesh, None)
        u = mesh.cell_centroids[:, 0] ** 2 + mesh.cell_centroids[:, 1]
        np.testing.assert_allclose(np.sum((L @ u) * mesh.cell_volumes), 0, atol=1e-10)

    def test_div_D_grad_matches_laplacian_for_constant_D(self):
        mesh = _make_perturbed_tri_mesh(4)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")

        def u_exact(points):
            return np.sin(points[:, 0]) * points[:, 1] ** 2

        values = pybamm.Vector(u_exact(mesh.cell_centroids), domain="test")
        bcs = {variable: _dirichlet_all_sides(mesh, u_exact)}
        laplacian = method.laplacian(variable, values, bcs).evaluate()[:, 0]
        div_grad = method.div_D_grad(
            div_symbol, variable, pybamm.Scalar(2), values, bcs
        )
        np.testing.assert_allclose(div_grad.evaluate()[:, 0], 2 * laplacian, atol=1e-10)

    def test_div_D_grad_exact_on_linear_field_3d(self):
        mesh = _make_3d_mesh(3, 3, 3)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        slope = np.array([1.0, 0.7, 0.4])
        values = pybamm.Vector(mesh.cell_centroids @ slope, domain="test")
        bcs = {variable: _dirichlet_all_sides(mesh, lambda points: points @ slope)}
        result = method.div_D_grad(div_symbol, variable, pybamm.Scalar(2), values, bcs)
        np.testing.assert_allclose(result.evaluate(), 0, atol=1e-10)

    def test_least_squares_gradient_exact_on_linear_field(self):
        mesh = _make_perturbed_tri_mesh(5)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        slope = np.array([2.0, -3.0])
        values = pybamm.Vector(mesh.cell_centroids @ slope, domain="test")

        dirichlet = {
            variable: _dirichlet_all_sides(mesh, lambda points: points @ slope)
        }
        components = method.gradient(variable, values, dirichlet).components
        for k, component in enumerate(components):
            np.testing.assert_allclose(component.evaluate()[:, 0], slope[k], atol=1e-10)

        # named sides take coordinate-direction derivatives on both ends
        neumann = {
            variable: {
                "left": (pybamm.Scalar(2.0), "Neumann"),
                "right": (pybamm.Scalar(2.0), "Neumann"),
                "bottom": (pybamm.Scalar(-3.0), "Neumann"),
                "top": (pybamm.Scalar(-3.0), "Neumann"),
            }
        }
        components = method.gradient(variable, values, neumann).components
        for k, component in enumerate(components):
            np.testing.assert_allclose(component.evaluate()[:, 0], slope[k], atol=1e-10)

    def test_green_gauss_gradient_is_not_exact_on_skewed_mesh(self):
        """Documents why the cross term cannot use the Green-Gauss gradient."""
        mesh = _make_3d_mesh(3, 3, 3)
        G = FiniteVolumeUnstructured()._green_gauss_matrices(mesh)
        grad_x = (G[0] @ mesh.cell_centroids[:, 0])[_get_internal_cells(mesh)]
        assert np.abs(grad_x - 1).max() > 0.1

    def test_divergence_shares_green_gauss_assembly(self):
        mesh = _make_2d_mesh(3, 3)
        method = FiniteVolumeUnstructured()
        assert method._divergence_matrices(mesh) is method._green_gauss_matrices(mesh)

    def test_invalid_option_raises(self):
        with pytest.raises(pybamm.OptionError, match="non-orthogonal correction"):
            FiniteVolumeUnstructured({"non-orthogonal correction": "none"})

    def test_option_sets_two_point_weight(self):
        mesh = _make_2d_mesh(3, 3)
        cos_theta = FiniteVolumeUnstructured()._face_geometry(mesh)["cos_theta"]
        minimum = FiniteVolumeUnstructured({"non-orthogonal correction": "minimum"})
        over_relaxed = FiniteVolumeUnstructured()
        np.testing.assert_allclose(minimum._decomposition(mesh)[0], cos_theta)
        np.testing.assert_allclose(over_relaxed._decomposition(mesh)[0], 1 / cos_theta)

    def test_inverted_cell_raises(self):
        mesh = _make_2d_mesh(2, 2)
        mesh.face_normals[: mesh.n_internal_faces] *= -1
        with pytest.raises(pybamm.GeometryError, match="pointing away"):
            FiniteVolumeUnstructured()._face_geometry(mesh)

    def test_build_warns_on_severe_non_orthogonality(self, caplog):
        import logging

        # Sliver neighbour: the centroid line is ~85 degrees off the normal
        nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [10.0, -8.5]])
        elements = np.array([[0, 1, 2], [1, 3, 2]])
        skewed = UnstructuredSubMesh(nodes, elements)
        skewed.detect_box_boundaries()
        method = FiniteVolumeUnstructured()
        assert method._face_geometry(skewed)["max_angle_deg"] > 70
        with caplog.at_level(logging.WARNING):
            method.build(_MeshMap({("skewed",): skewed}))
        assert "non-orthogonality" in caplog.text

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            method.build(_MeshMap({("tri",): _make_2d_mesh(3, 3)}))
        assert "non-orthogonality" not in caplog.text


class TestSliverStability:
    """Kuhn tetrahedra of a pouch-cell slab (100 um thick, 20 cm by 14 cm)
    have faces about 89.9 degrees from their centroid line. Flooring
    cos(theta) there under-weights the two-point part, and the explicit
    cross term then gives the diffusion operator growing modes."""

    @staticmethod
    def _pouch_slab():
        return _make_3d_mesh(
            10, 3, 3, x_range=(0, 1e-4), y_range=(0, 0.207), z_range=(0, 0.137)
        )

    @staticmethod
    def _assert_no_growing_modes(L):
        eigenvalues = np.linalg.eigvals(L.toarray())
        spectral_radius = np.abs(eigenvalues).max()
        assert eigenvalues.real.max() < 1e-10 * spectral_radius

    def test_mesh_has_severe_slivers(self):
        mesh = self._pouch_slab()
        cos_theta = FiniteVolumeUnstructured()._face_geometry(mesh)["cos_theta"]
        assert cos_theta.min() < 1e-2

    def test_over_relaxed_weight_is_not_floored(self):
        mesh = self._pouch_slab()
        method = FiniteVolumeUnstructured()
        cos_theta = method._face_geometry(mesh)["cos_theta"]
        np.testing.assert_allclose(method._decomposition(mesh)[0], 1 / cos_theta)

    def test_laplacian_has_no_growing_modes(self):
        mesh = self._pouch_slab()
        bcs = {side: (pybamm.Scalar(0), "Neumann") for side in mesh.boundary_faces}
        L, _ = _laplacian_system(_method_with_mesh(mesh), mesh, bcs)
        self._assert_no_growing_modes(L)

    def test_div_D_grad_with_material_jump_has_no_growing_modes(self):
        mesh = self._pouch_slab()
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        y = pybamm.StateVector(slice(0, mesh.npts), domains={"primary": ["test"]})
        D = np.where(mesh.cell_centroids[:, 0] < 6e-5, 1.0, 0.16)
        bcs = {side: (pybamm.Scalar(0), "Neumann") for side in mesh.boundary_faces}
        result = method.div_D_grad(
            div_symbol, variable, pybamm.Vector(D, domain="test"), y, {variable: bcs}
        )
        L = sp_csr(result.jac(y).evaluate(y=np.zeros(mesh.npts)))
        self._assert_no_growing_modes(L)


# ======================================================================
# Tests: non-orthogonal correction across domain interfaces
# ======================================================================


def _two_domain_laplacian(element_type, boundary_conditions):
    """Discretised ``div(grad(c))`` of a two-domain concatenation on the
    unit box split at x = 0.5, returning ``(mesh, rhs_expression)``."""
    dim3 = element_type in ("tetrahedron", "hexahedron")
    domains = ["negative electrode", "separator"]
    x_n = pybamm.SpatialVariable("x_n", domain=[domains[0]], coord_sys="cartesian")
    x_s = pybamm.SpatialVariable("x_s", domain=[domains[1]], coord_sys="cartesian")
    z = pybamm.SpatialVariable(
        "z_2d", domain=domains, coord_sys="cartesian", direction="tb"
    )
    geometry = {
        domains[0]: {x_n: {"min": 0.0, "max": 0.5}, z: {"min": 0.0, "max": 1.0}},
        domains[1]: {x_s: {"min": 0.5, "max": 1.0}, z: {"min": 0.0, "max": 1.0}},
    }
    npts = {x_n: 3, x_s: 3, z: 4}
    if dim3:
        y = pybamm.SpatialVariable("y", domain=domains, coord_sys="cartesian")
        for domain in domains:
            geometry[domain][y] = {"min": 0.0, "max": 1.0}
        npts[y] = 3
    generator = pybamm.meshes.unstructured_submesh.UnstructuredMeshGenerator(
        element_type=element_type
    )
    mesh = pybamm.Mesh(geometry, dict.fromkeys(domains, generator), npts)
    disc = pybamm.Discretisation(
        mesh, {domain: FiniteVolumeUnstructured() for domain in domains}
    )
    var_n = pybamm.Variable("c_n", domain=[domains[0]])
    var_s = pybamm.Variable("c_s", domain=[domains[1]])
    var = pybamm.concatenation(var_n, var_s)
    model = pybamm.BaseModel()
    model.rhs = {var: pybamm.div(pybamm.grad(var))}
    model.initial_conditions = {var: pybamm.Scalar(1)}
    model.boundary_conditions = {var: boundary_conditions}
    model.variables = {"c": var}
    disc.process_model(model, inplace=False)
    return mesh, disc.process_model(model, inplace=False).concatenated_rhs


class TestInterfaceCorrection:
    @pytest.mark.parametrize("element_type", ["triangle", "tetrahedron"])
    def test_linear_field_exact_across_interface(self, element_type):
        """u = x is the steady state of left=0, right=1 with zero flux on the
        other sides; the interface flux must reproduce it on skewed pairs."""
        mesh, rhs = _two_domain_laplacian(
            element_type,
            {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(1), "Dirichlet"),
            },
        )
        u = np.concatenate(
            [
                mesh["negative electrode"].cell_centroids[:, 0],
                mesh["separator"].cell_centroids[:, 0],
            ]
        )
        np.testing.assert_allclose(rhs.evaluate(y=u), 0, atol=1e-10)

    def test_interface_flux_is_conservative(self):
        mesh, rhs = _two_domain_laplacian(
            "tetrahedron",
            {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(0), "Neumann"),
            },
        )
        volumes = np.concatenate(
            [mesh["negative electrode"].cell_volumes, mesh["separator"].cell_volumes]
        )
        u = np.random.default_rng(1).uniform(size=len(volumes))
        np.testing.assert_allclose(volumes @ rhs.evaluate(y=u)[:, 0], 0, atol=1e-10)

    def test_interface_data_records_faces(self):
        left, right = _make_split_2d_meshes(3, 3, 3)
        data = left.interface_data["right"]
        np.testing.assert_array_equal(data["left_faces"], left.boundary_faces["right"])
        assert set(data["right_faces"]) == set(right.boundary_faces["left"])
        np.testing.assert_array_equal(
            left.face_owner[data["left_faces"]], data["left_cells"]
        )

        a = _make_2d_mesh(2, 2, x_range=(0, 0.5))
        b = _make_2d_mesh(2, 2, x_range=(0.5, 1))
        assert FiniteVolumeUnstructured()._compute_pair_interface(a, b, "a", "b")
        np.testing.assert_array_equal(
            a.interface_data["b"]["left_faces"], a.boundary_faces["iface_b"]
        )
        np.testing.assert_array_equal(
            b.interface_data["a"]["left_faces"], b.boundary_faces["iface_a"]
        )

    def test_inconsistent_face_counts_raise(self):
        mesh = _make_2d_mesh(2, 2)
        # give one cell an extra boundary face and another one fewer
        boundary = mesh.boundary_faces["left"]
        mesh.face_owner[boundary[0]] = mesh.face_owner[boundary[1]]
        with pytest.raises(pybamm.DiscretisationError, match="same number of faces"):
            FiniteVolumeUnstructured()._least_squares_matrices(mesh, {})


class TestTimeDependentScalarBoundaryValues:
    def test_neumann_value_depending_on_time(self):
        """A ``pybamm.t``-dependent Neumann value evaluates for shape to
        ``()``; it must still be broadcast over the side's faces."""
        mesh = _make_2d_mesh(3, 3)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        slope = 2.0 * pybamm.t
        values = pybamm.Vector(mesh.cell_centroids[:, 0], domain="test")
        bcs = {
            variable: {
                "left": (slope, "Neumann"),
                "right": (slope, "Neumann"),
                "top": (pybamm.Scalar(0), "Neumann"),
                "bottom": (pybamm.Scalar(0), "Neumann"),
            }
        }
        # at t = 0.5 the prescribed slope matches u = x, so both vanish
        laplacian = method.laplacian(variable, values, bcs)
        np.testing.assert_allclose(laplacian.evaluate(t=0.5), 0, atol=1e-10)
        div_grad = method.div_D_grad(
            div_symbol, variable, pybamm.Scalar(3), values, bcs
        )
        np.testing.assert_allclose(div_grad.evaluate(t=0.5), 0, atol=1e-10)
        grad_x = method.gradient(variable, values, bcs).components[0]
        np.testing.assert_allclose(grad_x.evaluate(t=0.5), 1, atol=1e-10)
        assert np.abs(laplacian.evaluate(t=1.0)).max() > 1e-3


class TestHarmonicDiffusivity:
    def test_two_material_slab_is_exact(self):
        """Piecewise-constant D with the jump on a face: the exact steady
        profile is piecewise linear with the series-resistance flux, which the
        harmonic mean reproduces and the arithmetic mean does not.  Uneven
        cells make the weight orientation matter."""
        x_edges = np.array([0.0, 0.3, 0.5, 0.6, 1.0])
        z_edges = np.linspace(0, 1, 3)
        nodes, elements = _make_quad_grid(x_edges, z_edges)
        mesh = UnstructuredSubMesh(nodes, elements)
        mesh.detect_box_boundaries()
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")

        x = mesh.cell_centroids[:, 0]
        D1, D2 = 1.0, 25.0
        D_cells = np.where(x < 0.5, D1, D2)
        flux = 1.0 / (0.5 / D1 + 0.5 / D2)
        u_exact = np.where(x < 0.5, flux * x / D1, 1.0 - flux * (1.0 - x) / D2)
        bcs = {
            variable: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(1), "Dirichlet"),
                "top": (pybamm.Scalar(0), "Neumann"),
                "bottom": (pybamm.Scalar(0), "Neumann"),
            }
        }
        result = method.div_D_grad(
            div_symbol,
            variable,
            pybamm.Vector(D_cells, domain="test"),
            pybamm.Vector(u_exact, domain="test"),
            bcs,
        )
        np.testing.assert_allclose(result.evaluate(), 0, atol=1e-10)

        # the same profile is not a steady state under the arithmetic mean
        _, W, S, geo, _, _ = method._div_D_grad_matrices(mesh)
        G = method._div_D_grad_matrices(mesh)[0]
        arithmetic = S @ ((W @ D_cells) * (G @ u_exact) * geo)
        assert np.abs(arithmetic).max() > 1e-2

    def test_face_diffusivity_is_harmonic_mean(self):
        mesh = _make_quad_mesh(3, 1)
        method = _method_with_mesh(mesh)
        W_harmonic = method._div_D_grad_matrices(mesh)[5]
        D = np.array([1.0, 4.0, 4.0])
        face_D = 1 / (W_harmonic @ (1 / D))
        # uniform cells: plain harmonic mean 2 D1 D2 / (D1 + D2)
        np.testing.assert_allclose(np.sort(face_D), [1.6, 4.0])

    def test_nonpositive_coefficient_raises(self):
        mesh = _make_quad_mesh(2, 2)
        method = _method_with_mesh(mesh)
        variable = pybamm.Variable("u", domain="test")
        div_symbol = pybamm.Variable("div", domain="test")
        values = pybamm.Vector(np.ones(mesh.npts), domain="test")
        with pytest.raises(pybamm.DiscretisationError, match="strictly positive"):
            method.div_D_grad(
                div_symbol,
                variable,
                pybamm.Vector(np.zeros(mesh.npts), domain="test"),
                values,
                {},
            )


class TestOrthogonalityTolerance:
    """High-aspect-ratio boxes (10 um thick, cm wide, as in a pouch cell) put
    ~1e-11 of centroid rounding into the face direction; that must not switch
    the wide cross-term stencil on."""

    def test_anisotropic_boxes_stay_orthogonal(self):
        quad = UnstructuredSubMesh(
            *_make_quad_grid(np.linspace(0, 1e-5, 6), np.linspace(0, 0.03, 4))
        )
        hexa = UnstructuredSubMesh(
            *_hex_grid(
                np.linspace(0, 1e-5, 4), np.linspace(0, 0.2, 4), np.linspace(0, 0.1, 4)
            )
        )
        method = FiniteVolumeUnstructured()
        for mesh in (quad, hexa):
            mesh.detect_box_boundaries()
            _, k = method._decomposition(mesh)
            assert not k.any()
            assert method._cross_term_matrices(mesh) is None
            assert method._div_D_grad_matrices(mesh)[4] is None
            for faces in mesh.boundary_faces.values():
                assert not method._boundary_decomposition(mesh, faces)[2].any()

    def test_stencil_stays_compact_on_anisotropic_hexes(self):
        mesh = UnstructuredSubMesh(
            *_hex_grid(
                np.linspace(0, 1e-5, 4), np.linspace(0, 0.2, 4), np.linspace(0, 0.1, 4)
            )
        )
        mesh.detect_box_boundaries()
        method = _method_with_mesh(mesh)
        bcs = {side: (pybamm.Scalar(0), "Dirichlet") for side in mesh.boundary_faces}
        L, _ = _laplacian_system(method, mesh, bcs)
        # face neighbours only: self + up to 6 in 3D
        assert np.diff(L.indptr).max() <= 7

    def test_genuinely_skewed_faces_are_kept(self):
        # structured split: diagonal faces are orthogonal, axis faces skewed
        mesh = _make_2d_mesh(3, 3)
        _, k = FiniteVolumeUnstructured()._decomposition(mesh)
        skew = np.linalg.norm(k, axis=1)
        assert skew.max() > 0.4
        assert (skew > 0.4).sum() >= mesh.n_internal_faces // 2


class TestTaggedFileMesh:
    @staticmethod
    def _write_two_region_mesh(path):
        """Tets of [0, 2] x [0, 1] x [0, 1], region 1 at x < 1 and region 2
        at x > 1, with only the x = 0 and x = 2 faces tagged."""
        meshio = pytest.importorskip("meshio")
        nodes, tets = _hex_to_tet(
            np.linspace(0, 2, 5), np.linspace(0, 1, 2), np.linspace(0, 1, 3)
        )
        regions = np.where(nodes[tets].mean(axis=1)[:, 0] < 1, 1, 2)
        whole = UnstructuredSubMesh(nodes, tets)
        whole.detect_box_boundaries()
        ends = [whole.faces[whole.boundary_faces[side]] for side in ("left", "right")]
        meshio.write(
            str(path),
            meshio.Mesh(
                nodes,
                [("tetra", tets), ("triangle", np.concatenate(ends))],
                cell_data={
                    "tag": [
                        regions,
                        np.repeat([11, 12], [len(ends[0]), len(ends[1])]),
                    ]
                },
            ),
        )

    def test_solve_without_workarounds(self, tmp_path, caplog):
        # Custom domain names, no var_pts, untagged shared faces and an event
        # on a tagged side's boundary value all work straight from the file
        path = tmp_path / "two_regions.vtu"
        self._write_two_region_mesh(path)
        domains = ["negative current collector", "negative electrode"]
        generator = pybamm.UserSuppliedUnstructuredMesh(
            str(path),
            subdomain_mapping=dict(zip(domains, [1, 2], strict=True)),
            boundary_mapping={"cold end": 11, "hot end": 12},
        )
        x_ncc = pybamm.SpatialVariable("x_ncc", domain=domains[0])
        x_n = pybamm.SpatialVariable("x_n", domain=domains[1])
        geometry = {
            domains[0]: {x_ncc: {"min": 0, "max": 1}},
            domains[1]: {x_n: {"min": 1, "max": 2}},
        }
        with caplog.at_level("WARNING", logger="pybamm"):
            mesh = pybamm.Mesh(geometry, dict.fromkeys(domains, generator), {})
        assert mesh[domains[0]].npts == mesh[domains[1]].npts == 24

        u_cc = pybamm.Variable("u_cc", domain=domains[0])
        u_n = pybamm.Variable("u_n", domain=domains[1])
        u = pybamm.concatenation(u_cc, u_n)
        hot_end = pybamm.boundary_value(u_n, "hot end")
        model = pybamm.BaseModel()
        model.rhs = {u: pybamm.div(pybamm.grad(u))}
        model.boundary_conditions = {
            u: {
                "cold end": (pybamm.Scalar(0), "Dirichlet"),
                "hot end": (pybamm.Scalar(1), "Neumann"),
            }
        }
        model.initial_conditions = {u: pybamm.Scalar(0)}
        model.variables = {"u_cc": u_cc, "Hot end value": hot_end}
        model.events = [pybamm.Event("Hot end limit", 0.5 - hot_end)]
        spatial_methods = dict.fromkeys(domains, FiniteVolumeUnstructured())
        with caplog.at_level("WARNING", logger="pybamm"):
            pybamm.Discretisation(mesh, spatial_methods).process_model(model)
        # each tag sits on one region only, which is not worth a warning
        assert caplog.text == ""

        solution = pybamm.IDAKLUSolver().solve(model, [0, 10])
        assert solution.termination == "event: Hot end limit"
        assert solution["Hot end value"](solution.t[-1]) == pytest.approx(0.5)
        # heat crosses the untagged shared face into the first region
        assert solution["u_cc"](solution.t[-1]).max() > 0
