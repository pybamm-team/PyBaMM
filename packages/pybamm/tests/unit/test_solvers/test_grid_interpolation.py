import warnings

import numpy as np
import pytest
from hypothesis import given
from scipy.interpolate import RegularGridInterpolator

import pybamm
from pybamm.meshes.unstructured_submesh import UnstructuredSubMesh, _make_quad_grid
from pybamm.solvers.grid_interpolation import Basis, RectilinearGrid, UnstructuredGrid
from tests.strategies.grids import grid_interpolation_cases


def interpolate_on_grid(values, coords, queries, fill_value=np.nan):
    return RectilinearGrid(coords).interpolate(values, queries, fill_value)


def _bilinear_grid():
    coords = {"x": np.array([0.0, 1.0, 3.0]), "t": np.array([0.0, 2.0, 4.0, 5.0])}
    x, t = np.meshgrid(coords["x"], coords["t"], indexing="ij")
    return 1.0 + 2.0 * x - 0.5 * t + 0.25 * x * t, coords


def _bilinear(x, t):
    return 1.0 + 2.0 * x - 0.5 * t + 0.25 * x * t


class TestRectilinearGrid:
    def test_1D_matches_np_interp(self):
        rng = np.random.default_rng(0)
        grid = np.sort(rng.uniform(0, 10, 12))
        values = rng.normal(size=12)
        points = np.concatenate([rng.uniform(-2, 12, 40), grid, [np.nan]])
        rng.shuffle(points)

        result = interpolate_on_grid(values, {"t": grid}, {"t": points})
        expected = np.interp(points, grid, values, left=np.nan, right=np.nan)
        np.testing.assert_array_equal(result, expected)

    @given(grid_interpolation_cases())
    def test_matches_scipy_regular_grid_interpolator(self, case):
        values, coords, queries, fill_value = case
        result = interpolate_on_grid(values, coords, queries, fill_value)

        # scipy needs each axis increasing; it extrapolates and fills come after
        grids = []
        for axis, points in enumerate(coords.values()):
            order = np.argsort(points)
            grids.append(points[order])
            values = np.take(values, order, axis=axis)
        interpolator = RegularGridInterpolator(
            grids, values, bounds_error=False, fill_value=None
        )
        # An axis without a query keeps its own order
        axis_points = [
            np.atleast_1d(queries.get(name, coords[name])) for name in coords
        ]
        expected = interpolator(np.stack(np.meshgrid(*axis_points, indexing="ij"), -1))
        for axis, (name, grid) in enumerate(zip(coords, grids, strict=True)):
            if name in queries and not isinstance(fill_value, str):
                points = axis_points[axis]
                index = [slice(None)] * expected.ndim
                index[axis] = (points < grid[0]) | (points > grid[-1])
                expected[tuple(index)] = fill_value
        scalar_axes = tuple(
            axis
            for axis, name in enumerate(coords)
            if name in queries and np.ndim(queries[name]) == 0
        )
        expected = expected.squeeze(axis=scalar_axes)

        assert result.shape == expected.shape
        np.testing.assert_allclose(
            result, expected, rtol=1e-12, atol=1e-12 * np.abs(values).max()
        )

    def test_multilinear_is_exact_and_keeps_axis_order(self):
        values, coords = _bilinear_grid()
        x_points = np.array([0.5, 2.0, 3.0, 0.0])
        t_points = np.array([1.0, 4.5])

        both = interpolate_on_grid(values, coords, {"t": t_points, "x": x_points})
        assert both.shape == (4, 2)
        np.testing.assert_allclose(
            both, _bilinear(x_points[:, np.newaxis], t_points), rtol=1e-14
        )

        only_t = interpolate_on_grid(values, coords, {"t": t_points})
        assert only_t.shape == (3, 2)
        np.testing.assert_allclose(
            only_t, _bilinear(coords["x"][:, np.newaxis], t_points), rtol=1e-14
        )

    @pytest.mark.parametrize(
        ("x_query", "t_query", "shape"),
        [
            (0.5, 1.0, ()),
            (np.array(0.5), [1.0, 3.0], (2,)),
            ([0.5, 2.0, 2.5], 1.0, (3,)),
            ([0.5], [1.0], (1, 1)),
        ],
    )
    def test_scalar_queries_drop_their_axis(self, x_query, t_query, shape):
        values, coords = _bilinear_grid()
        result = interpolate_on_grid(values, coords, {"x": x_query, "t": t_query})
        assert isinstance(result, np.ndarray)
        assert result.shape == shape
        expected = _bilinear(np.reshape(x_query, (-1, 1)), np.reshape(t_query, (1, -1)))
        np.testing.assert_allclose(result, expected.reshape(shape), rtol=1e-14)

    def test_grid_points_return_stored_values(self):
        values, coords = _bilinear_grid()
        result = interpolate_on_grid(values, coords, dict(coords))
        np.testing.assert_array_equal(result, values)

    def test_no_query_returns_a_copy(self):
        values, coords = _bilinear_grid()
        result = interpolate_on_grid(values, coords, {})
        np.testing.assert_array_equal(result, values)
        assert not np.shares_memory(result, values)

    @pytest.mark.parametrize(
        ("fill_value", "expected"),
        [
            (np.nan, [np.nan, 1.5, np.nan]),
            (None, [np.nan, 1.5, np.nan]),
            (-1.0, [-1.0, 1.5, -1.0]),
            ((-1.0, -2.0), [-1.0, 1.5, -2.0]),
            ("extrapolate", [-2.0, 1.5, 5.0]),
            (np.array(-1.0), [-1.0, 1.5, -1.0]),
        ],
    )
    def test_fill_value(self, fill_value, expected):
        grid = np.array([0.0, 1.0, 2.0])
        values = 2.0 * grid - 0.5
        result = interpolate_on_grid(
            values, {"t": grid}, {"t": [-0.75, 1.0, 2.75]}, fill_value
        )
        np.testing.assert_array_equal(result, expected)

    def test_fill_comes_from_the_last_queried_coordinate(self):
        values, coords = _bilinear_grid()
        # x = 5 is above its grid and t = -1 below its grid
        fill = (-1.0, -2.0)
        t_last = interpolate_on_grid(values, coords, {"x": 5.0, "t": -1.0}, fill)
        x_last = interpolate_on_grid(values, coords, {"t": -1.0, "x": 5.0}, fill)
        assert t_last == -1.0
        assert x_last == -2.0

    def test_query_order_does_not_change_values(self):
        values, coords = _bilinear_grid()
        x_points = np.linspace(0.0, 3.0, 50)
        t_points = np.array([2.5])
        x_first = interpolate_on_grid(values, coords, {"x": x_points, "t": t_points})
        t_first = interpolate_on_grid(values, coords, {"t": t_points, "x": x_points})
        np.testing.assert_array_equal(x_first, t_first)
        np.testing.assert_allclose(
            x_first, _bilinear(x_points[:, np.newaxis], t_points), rtol=1e-14
        )

    def test_nan_only_reaches_its_own_intervals(self):
        grid = np.arange(5.0)
        values = np.array([0.0, 1.0, np.nan, 3.0, 4.0])
        result = interpolate_on_grid(
            values, {"t": grid}, {"t": [0.5, 1.0, 1.5, 2.5, 3.0, 3.5]}
        )
        np.testing.assert_array_equal(result, [0.5, 1.0, np.nan, np.nan, 3.0, 3.5])

    def test_nan_beside_a_grid_point_keeps_its_stored_value(self):
        # With a second axis, this takes the N-D route rather than np.interp
        values = np.array([[0.0, 1.0, np.nan, 3.0], [0.0, 1.0, 2.0, np.inf]])
        coords = {"x": np.array([0.0, 1.0]), "t": np.arange(4.0)}
        result = interpolate_on_grid(values, coords, {"t": [1.0, 1.5, 2.0, 3.0]})
        np.testing.assert_array_equal(
            result, [[1.0, np.nan, np.nan, 3.0], [1.0, 1.5, 2.0, np.inf]]
        )

    def test_inf_beside_a_grid_point_does_not_warn(self):
        # With "extrapolate", this takes the N-D route rather than np.interp
        values = np.array([0.0, np.inf, 2.0])
        # The suite ignores RuntimeWarning, so make it an error here
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = interpolate_on_grid(
                values, {"t": np.arange(3.0)}, {"t": [0.0, 1.0, 1.5]}, "extrapolate"
            )
        # Grid points keep their stored values; between inf and 2 is NaN
        np.testing.assert_array_equal(result, [0.0, np.inf, np.nan])

    def test_decreasing_grid(self):
        grid = np.array([3.0, 2.0, 1.0, 0.0])
        result = interpolate_on_grid(np.arange(4.0), {"t": grid}, {"t": [0.5, 2.5]})
        np.testing.assert_array_equal(result, [2.5, 0.5])

    @pytest.mark.parametrize("flipped_axis", [0, 1])
    def test_decreasing_grid_on_several_axes(self, flipped_axis):
        values, coords = _bilinear_grid()
        name = list(coords)[flipped_axis]
        flipped_coords = {**coords, name: coords[name][::-1]}
        flipped_values = np.flip(values, axis=flipped_axis)
        x_points, t_points = np.array([0.5, 2.0, 3.0]), np.array([1.0, 4.5])

        result = interpolate_on_grid(
            flipped_values, flipped_coords, {"x": x_points, "t": t_points}
        )
        np.testing.assert_allclose(
            result, _bilinear(x_points[:, np.newaxis], t_points), rtol=1e-14
        )

    def test_single_point_grid(self):
        result = interpolate_on_grid(
            np.array([[1.0], [2.0]]),
            {"x": np.array([0.0, 1.0]), "t": np.array([3.0])},
            {"t": [2.0, 3.0, 4.0]},
            (-1.0, -2.0),
        )
        np.testing.assert_array_equal(result, [[-1.0, 1.0, -2.0], [-1.0, 2.0, -2.0]])

    def test_errors(self):
        values, coords = _bilinear_grid()
        with pytest.raises(
            pybamm.ShapeError, match=r"shape \(3, 3\) do not match .* \(3, 4\)"
        ):
            interpolate_on_grid(values[:, :3], coords, {"t": 1.0})
        with pytest.raises(ValueError, match=r"Cannot interpolate in \['r'\]"):
            interpolate_on_grid(values, coords, {"r": 1.0})
        with pytest.raises(ValueError, match=r"'t' must be a scalar or 1D, not 2D"):
            interpolate_on_grid(values, coords, {"t": [[1.0], [2.0]]})
        for fill_value in ["nearest", np.array("nearest"), object(), (1.0, 2.0, 3.0)]:
            with pytest.raises(ValueError, match=r"fill_value must be"):
                interpolate_on_grid(values, coords, {"t": 1.0}, fill_value)

        # a repeated grid point only matters along a queried axis
        repeated = {"x": coords["x"], "t": np.array([0.0, 2.0, 2.0, 5.0])}
        with pytest.raises(ValueError, match=r"'t': its grid repeats a point"):
            interpolate_on_grid(values, repeated, {"t": 1.0})
        np.testing.assert_array_equal(
            interpolate_on_grid(values, repeated, {"x": 1.0}), values[1]
        )
        # and the grid's own points need no interpolation
        np.testing.assert_array_equal(
            interpolate_on_grid(values, repeated, {"t": repeated["t"]}), values
        )

    def test_grid_checks_each_axis_once(self):
        values, coords = _bilinear_grid()
        grid = RectilinearGrid(coords)
        first = grid.interpolate(values, {"t": [1.0, 2.5]})
        checked = grid._increasing["t"]
        np.testing.assert_array_equal(
            grid.interpolate(values, {"t": [1.0, 2.5]}), first
        )
        assert grid._increasing["t"] is checked
        assert "x" not in grid._increasing

    def test_basis_axis_is_evaluated_through_its_matrix(self):
        nodes = np.array([0.0, 0.5, 1.0])
        basis = Basis(
            nodes, lambda r: np.vander(r, 3) @ np.linalg.inv(np.vander(nodes)), (0, 1)
        )
        t = np.array([0.0, 1.0])
        values = (nodes**2)[:, None] + t
        grid = RectilinearGrid({"r": basis, "t": t})
        r = np.array([-0.1, 0.0, 0.25, 0.75, 1.0, 1.1])
        np.testing.assert_allclose(
            grid.interpolate(values, {"r": r, "t": 0.5}),
            [np.nan, 0.5, 0.5625, 1.0625, 1.5, np.nan],
        )
        assert grid.interpolate(values, {"r": 0.25, "t": 0.5}).shape == ()
        np.testing.assert_allclose(
            grid.interpolate(values, {"r": r}, "extrapolate")[[0, -1], 0], [0.01, 1.21]
        )


def _y_z_mesh():
    """A 2 x 1 y-z quad mesh, 8 x 4 cells."""
    nodes, elements = _make_quad_grid(np.linspace(0, 2, 9), np.linspace(0, 1, 5))
    mesh = UnstructuredSubMesh(nodes, elements, axis_names=["y", "z"])
    mesh.detect_box_boundaries()
    return mesh


class TestUnstructuredGrid:
    def test_linear_field_is_exact_between_centroids(self):
        mesh = _y_z_mesh()
        y, z = mesh.cell_centroids.T
        # two time columns
        values = np.column_stack([1 + 2 * y - 3 * z, 4 * z])
        y_query = np.array([0.3, 1.0, 1.7])
        z_query = np.array([0.2, 0.75])
        result = UnstructuredGrid(mesh).interpolate(
            values, {"y": y_query, "z": z_query}
        )
        assert result.shape == (3, 2, 2)
        Y, Z = np.meshgrid(y_query, z_query, indexing="ij")
        np.testing.assert_allclose(result[..., 0], 1 + 2 * Y - 3 * Z)
        np.testing.assert_allclose(result[..., 1], 4 * Z)

    def test_unqueried_axis_defaults_to_the_middle(self):
        mesh = _y_z_mesh()
        y, _ = mesh.cell_centroids.T
        result = UnstructuredGrid(mesh).interpolate(y[:, np.newaxis], {"z": [0.5]})
        np.testing.assert_allclose(result, [[[1.0]]])

    def test_no_query_returns_values(self):
        mesh = _y_z_mesh()
        values = np.ones((mesh.npts, 3))
        result = UnstructuredGrid(mesh).interpolate(values, {"y": None})
        np.testing.assert_array_equal(result, values)

    def test_outside_the_domain_takes_fill_value(self):
        mesh = _y_z_mesh()
        values = np.ones((mesh.npts, 1))
        result = UnstructuredGrid(mesh).interpolate(
            values, {"y": [1.0, 3.0], "z": [0.5]}, fill_value=-1.0
        )
        np.testing.assert_array_equal(result[:, 0, 0], [1.0, -1.0])

    def test_primary_axis(self):
        mesh = _y_z_mesh()
        y, z = mesh.cell_centroids.T
        x = np.array([0.0, 1.0, 2.0])
        # (n_primary, n_cells, n_t): bilinear in x and the cell field
        values = (x[:, None] * (1 + y - z)[None, :])[..., np.newaxis]
        grid = UnstructuredGrid(mesh, primary=("x", x))
        assert grid.axis_names == ["x", "y", "z"]
        result = grid.interpolate(values, {"x": [0.5, 1.5], "y": [1.0], "z": [0.25]})
        assert result.shape == (2, 1, 1, 1)
        np.testing.assert_allclose(result[:, 0, 0, 0], [0.5, 1.5] * np.array(1.75))

    def test_with_primary_picks_nodes_or_edges(self):
        mesh = _y_z_mesh()
        primary_mesh = pybamm.Uniform1DSubMesh(
            {"x_n": {"min": 0.0, "max": 1.0}}, {"x_n": 4}
        )
        nodes = UnstructuredGrid.with_primary(mesh, "x", primary_mesh, 4 * mesh.npts)
        np.testing.assert_array_equal(nodes.primary[1], primary_mesh.nodes)
        edges = UnstructuredGrid.with_primary(mesh, "x", primary_mesh, 5 * mesh.npts)
        np.testing.assert_array_equal(edges.primary[1], primary_mesh.edges)
        with pytest.raises(pybamm.ShapeError, match="primary mesh size"):
            UnstructuredGrid.with_primary(mesh, "x", primary_mesh, 7 * mesh.npts)

    def test_primary_axis_extrapolates_to_its_bounds(self):
        mesh = _y_z_mesh()
        primary_mesh = pybamm.Uniform1DSubMesh(
            {"x_n": {"min": 0.0, "max": 1.0}}, {"x_n": 4}
        )
        grid = UnstructuredGrid.with_primary(mesh, "x", primary_mesh, 4 * mesh.npts)
        values = np.repeat(primary_mesh.nodes[:, None, None], mesh.npts, axis=1)
        result = grid.interpolate(
            values, {"x": [0.0, 1.0, 1.5], "y": [1.0], "z": [0.5]}, fill_value=-1.0
        )
        np.testing.assert_allclose(result[:, 0, 0, 0], [0.0, 1.0, -1.0], atol=1e-14)

    def test_one_point_primary_axis_is_constant_across_its_bounds(self):
        mesh = _y_z_mesh()
        y, z = mesh.cell_centroids.T
        values = (1 + y - z)[None, :, None]
        grid = UnstructuredGrid(mesh, primary=("x", [0.5], (0.0, 1.0)))
        result = grid.interpolate(
            values, {"x": [0.0, 0.5, 1.0, 1.5], "y": [1.0], "z": [0.25]}
        )
        np.testing.assert_allclose(result[:, 0, 0, 0], [1.75, 1.75, 1.75, np.nan])

    def test_errors(self):
        grid = UnstructuredGrid(_y_z_mesh())
        values = np.ones((grid.mesh.npts, 1))
        with pytest.raises(ValueError, match="no x coordinate"):
            grid.interpolate(values, {"x": [0.5]})
        with pytest.raises(ValueError, match="no r or R"):
            grid.interpolate(values, {"r": [0.5]})
