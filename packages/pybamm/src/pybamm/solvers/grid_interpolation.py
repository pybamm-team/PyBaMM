"""Linear interpolation of values sampled on rectilinear and unstructured grids."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

import pybamm


class Basis(NamedTuple):
    """
    An axis whose values are those of a function at ``nodes``, such as a polynomial
    through them. ``matrix(points)`` takes the values at the nodes to the values at
    ``points``, which lie within ``bounds``.
    """

    nodes: npt.NDArray[np.float64]
    matrix: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
    bounds: tuple[float, float]


class RectilinearGrid:
    """
    The grid points of each axis of a rectilinear grid, for linear interpolation
    of values sampled on it.

    An axis is checked and sorted the first time it is interpolated along, and the
    result is kept, so repeated interpolation along a long axis stays cheap.

    Parameters
    ----------
    coords : mapping of str to array_like or :class:`Basis`
        The 1D grid points of each axis, by coordinate name, in axis order. An axis
        given as a :class:`Basis` is evaluated through it rather than linearly.
    """

    def __init__(self, coords: Mapping[str, npt.ArrayLike | Basis]):
        self.bases = {n: p for n, p in coords.items() if isinstance(p, Basis)}
        self.coords = {
            name: np.asarray(
                points.nodes if isinstance(points, Basis) else points, dtype=np.float64
            )
            for name, points in coords.items()
        }
        self.shape = tuple(points.size for points in self.coords.values())
        self._increasing: dict[str, tuple[npt.NDArray, npt.NDArray | None]] = {}

    def interpolate(
        self,
        values: npt.ArrayLike,
        queries: Mapping[str, Any],
        fill_value: Any = np.nan,
    ) -> npt.NDArray[np.float64]:
        """
        Linearly interpolate values on the grid, one queried coordinate at a time.

        Parameters
        ----------
        values : array_like
            The values on the grid, whose axes follow the order of the coordinates.
        queries : mapping of str to array_like
            The points to interpolate at, by coordinate name. A scalar removes its
            axis from the result and a 1D array replaces the axis with one of its
            length. Axes without a query are kept as they are.
        fill_value : float, (float, float), "extrapolate" or None, optional
            The value outside the grid: one value for both sides, a
            ``(below, above)`` pair, or ``"extrapolate"`` to extend the end
            intervals. None means NaN. A point outside the grid of several queried
            coordinates takes the fill of the last of them. Default is NaN.

        Returns
        -------
        numpy.ndarray
            The interpolated values, as a new array.

        Raises
        ------
        pybamm.ShapeError
            If the values do not match the grid's shape.
        ValueError
            If a query names an unknown coordinate or is not a scalar or 1D, if a
            queried coordinate repeats a grid point, or if ``fill_value`` is
            invalid.
        """
        result = np.asarray(values, dtype=np.float64)
        if result.shape != self.shape:
            raise pybamm.ShapeError(
                f"Values of shape {result.shape} do not match the grid's shape "
                f"{self.shape}"
            )
        names = list(self.coords)
        unknown = [name for name in queries if name not in self.coords]
        if unknown:
            raise ValueError(
                f"Cannot interpolate in {unknown}; the coordinates are {names}"
            )
        below, above, extrapolate = _parse_fill_value(fill_value)

        axes = []
        scalar_axes = []
        for name, query in queries.items():
            if name in self.bases:
                continue
            points = np.asarray(query, dtype=np.float64)
            if points.ndim > 1:
                raise ValueError(
                    f"Points to interpolate at in {name!r} must be a scalar or 1D, "
                    f"not {points.ndim}D"
                )
            axis = names.index(name)
            if points.ndim == 0:
                scalar_axes.append(axis)
            elif np.array_equal(points, self.coords[name]):
                # The grid's own points need no interpolation
                continue
            grid, order = self._increasing_axis(name)
            axes.append(_AxisQuery(axis, grid, order, np.atleast_1d(points)))

        for name, basis in self.bases.items():
            if name not in queries:
                continue
            axis, points = names.index(name), np.atleast_1d(queries[name])
            matrix = basis.matrix(points)
            result = np.moveaxis(np.tensordot(matrix, result, axes=(1, axis)), 0, axis)
            if not extrapolate:
                result[_along_axis(result.ndim, axis, points < basis.bounds[0])] = below
                result[_along_axis(result.ndim, axis, points > basis.bounds[1])] = above
            if np.ndim(queries[name]) == 0:
                scalar_axes.append(axis)

        if not axes:
            result = result.copy()
        elif result.ndim == 1 and not extrapolate:
            query = axes[0]
            if query.order is not None:
                result = result[query.order]
            result = np.interp(
                query.points, query.grid, result, left=below, right=above
            )
        else:
            # Shrink the data as early as possible, so later axes handle less of it
            for query in sorted(
                axes, key=lambda query: query.points.size / query.grid.size
            ):
                if query.order is not None:
                    result = np.take(result, query.order, axis=query.axis)
                result = _interpolate_axis(result, query.grid, query.points, query.axis)
            if not extrapolate:
                for query in axes:
                    outside_below = query.points < query.grid[0]
                    outside_above = query.points > query.grid[-1]
                    result[_along_axis(result.ndim, query.axis, outside_below)] = below
                    result[_along_axis(result.ndim, query.axis, outside_above)] = above

        if scalar_axes:
            result = result.squeeze(axis=tuple(scalar_axes))
        return result

    def _increasing_axis(self, name: str) -> tuple[npt.NDArray, npt.NDArray | None]:
        """
        Return the grid points of an axis in increasing order, and the order that
        sorts them if they were not.
        """
        if name not in self._increasing:
            grid = self.coords[name]
            order = None
            if not np.all(np.diff(grid) > 0):
                order = np.argsort(grid, kind="stable")
                grid = grid[order]
                if np.any(np.diff(grid) == 0):
                    raise ValueError(
                        f"Cannot interpolate in {name!r}: its grid repeats a point"
                    )
            self._increasing[name] = (grid, order)
        return self._increasing[name]


class UnstructuredGrid:
    """
    The cells of an unstructured mesh, optionally preceded by a 1D primary axis,
    for interpolating cell-centred values to arbitrary points.

    Values are interpolated linearly along the primary axis, extrapolating out to
    its bounds, then linearly over a Delaunay triangulation of the cell and
    boundary-face centroids. Points inside the domain but outside that
    triangulation take the nearest value.

    Parameters
    ----------
    mesh : :class:`pybamm.UnstructuredSubMesh`
        The mesh whose cells hold the values.
    primary : tuple of (str, array_like) or (str, array_like, (float, float)), optional
        The name, points and optionally ``(lower, upper)`` bounds of a 1D axis
        that comes before the mesh cells in the values, e.g.
        ``("x", x_nodes, (0, L))`` for an x-dependent variable on a y-z mesh.
        The bounds default to the extent of the points.
    """

    def __init__(
        self,
        mesh: pybamm.UnstructuredSubMesh,
        primary: tuple[str, npt.ArrayLike]
        | tuple[str, npt.ArrayLike, tuple[float, float]]
        | None = None,
    ):
        self.mesh = mesh
        self.primary = None
        self.axis_names = list(mesh.resolved_axis_names)
        if primary is not None:
            points = np.asarray(primary[1], dtype=np.float64)
            bounds = primary[2] if len(primary) > 2 else (points.min(), points.max())
            self.primary = (primary[0], points, bounds)
            self.axis_names.insert(0, primary[0])
        self._points = None
        self._boundary_owners = None
        self._triangulation = None

    @classmethod
    def with_primary(
        cls,
        mesh: pybamm.UnstructuredSubMesh,
        primary_name: str,
        primary_mesh: pybamm.SubMesh1D,
        size: int,
    ) -> UnstructuredGrid:
        """
        Grid for a variable on a 1D primary mesh whose secondary mesh is
        unstructured, taking the primary nodes or edges to match ``size``.

        Parameters
        ----------
        mesh : :class:`pybamm.UnstructuredSubMesh`
            The secondary mesh.
        primary_name : str
            The coordinate name of the primary mesh, e.g. ``"x"``.
        primary_mesh : :class:`pybamm.SubMesh1D`
            The primary mesh.
        size : int
            The number of entries of the variable.

        Raises
        ------
        pybamm.ShapeError
            If ``size`` is not the primary nodes or edges times the mesh cells.
        """
        n_primary, remainder = divmod(size, mesh.npts)
        for points in (primary_mesh.nodes, primary_mesh.edges):
            if remainder == 0 and n_primary == len(points):
                bounds = (primary_mesh.edges[0], primary_mesh.edges[-1])
                return cls(mesh, primary=(primary_name, points, bounds))
        raise pybamm.ShapeError(
            f"{size} entries is not the primary mesh size times the unstructured "
            f"secondary mesh size ({mesh.npts})"
        )

    def interpolate(
        self,
        values: npt.ArrayLike,
        queries: Mapping[str, Any],
        fill_value: float = np.nan,
    ) -> npt.NDArray[np.float64]:
        """
        Interpolate values at a tensor grid of query points.

        Parameters
        ----------
        values : array_like
            Shape ``(n_cells, n_t)``, or ``(n_primary, n_cells, n_t)`` with a
            primary axis.
        queries : mapping of str to array_like or None
            The points along each coordinate. A coordinate that is not queried
            defaults to the middle of the domain; if none is queried, the values
            are returned unchanged.
        fill_value : float, optional
            The value at points outside the domain. Default is NaN.

        Returns
        -------
        numpy.ndarray
            Shape ``(*query_shape, n_t)``: one axis per coordinate, in the order
            of :attr:`axis_names`.

        Raises
        ------
        ValueError
            If a query names a coordinate the grid does not have.
        """
        queries = {name: q for name, q in queries.items() if q is not None}
        unknown = sorted(set(queries) - set(self.axis_names))
        if {"r", "R"} & set(unknown):
            raise ValueError("An unstructured mesh has no r or R coordinates.")
        if unknown:
            raise ValueError(
                f"This unstructured mesh has no {' or '.join(unknown)} coordinate; "
                f"its coordinates are {self.axis_names}."
            )
        values = np.asarray(values, dtype=np.float64)
        if not queries:
            return values
        n_t = values.shape[-1]

        n_primary_queries = None
        if self.primary is not None:
            from scipy.interpolate import interp1d

            name, points, (lower, upper) = self.primary
            query = self._query_axis(queries.get(name), points)
            if len(points) == 1:
                # one primary cell: the value is constant across it
                values = np.repeat(values, len(query), axis=0)
            else:
                values = interp1d(points, values, axis=0, fill_value="extrapolate")(
                    query
                )
            values[(query < lower) | (query > upper)] = fill_value
            n_primary_queries = len(query)
            values = np.moveaxis(values, 0, 1).reshape(self.mesh.npts, -1)

        vertices = self.mesh.vertices
        axes = [
            self._query_axis(queries.get(name), vertices[:, col])
            for col, name in enumerate(self.mesh.resolved_axis_names)
        ]
        grid = np.meshgrid(*axes, indexing="ij")
        query_points = np.column_stack([g.ravel() for g in grid])
        result = self._interpolate_cells(values, query_points, fill_value)

        if n_primary_queries is None:
            return result.reshape(*grid[0].shape, n_t)
        result = result.reshape(*grid[0].shape, n_primary_queries, n_t)
        return np.moveaxis(result, -2, 0)

    @staticmethod
    def _query_axis(query, points):
        """The 1D query points along one axis, the axis middle if not queried."""
        if query is None:
            return np.array([0.5 * (points.min() + points.max())])
        return np.asarray(query, dtype=np.float64).ravel()

    def _interpolate_cells(self, values, query_points, fill_value):
        """Interpolate ``(n_cells, n_columns)`` values to ``query_points``."""
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        from scipy.spatial import Delaunay

        mesh = self.mesh
        if self._triangulation is None:
            boundary_start = mesh._boundary_face_start
            self._points = np.concatenate(
                [mesh.cell_centroids, mesh.face_centroids[boundary_start:]]
            )
            self._boundary_owners = mesh.face_owner[boundary_start:]
            self._triangulation = Delaunay(self._points)
        values = np.concatenate([values, values[self._boundary_owners]])
        result = LinearNDInterpolator(self._triangulation, values)(query_points)

        # Only all-NaN rows are outside the hull; a NaN input must stay NaN
        # rather than be nearest-filled.
        inside = mesh.contains_points(query_points)
        outside = None if inside is None else ~inside
        refill = np.isnan(result).all(axis=1)
        if outside is not None:
            refill &= ~outside
        if np.any(refill):
            nearest = NearestNDInterpolator(self._points, values)
            result[refill] = nearest(query_points[refill])
        if outside is not None:
            result[outside] = fill_value
        return result


class _AxisQuery(NamedTuple):
    """The points to interpolate at along one axis, and that axis's grid."""

    axis: int
    grid: npt.NDArray[np.float64]
    order: npt.NDArray[np.intp] | None
    points: npt.NDArray[np.float64]


def _parse_fill_value(fill_value: Any) -> tuple[float, float, bool]:
    """Return the values below and above the grid, and whether to extrapolate."""
    if fill_value is None:
        return np.nan, np.nan, False
    if isinstance(fill_value, str):
        if fill_value == "extrapolate":
            return np.nan, np.nan, True
    elif np.ndim(fill_value) == 0:
        try:
            value = float(fill_value)
        except (TypeError, ValueError):
            pass
        else:
            return value, value, False
    elif np.ndim(fill_value) == 1 and len(fill_value) == 2:
        below, above = fill_value
        return float(below), float(above), False
    raise ValueError(
        f"fill_value must be a number, a (below, above) pair, 'extrapolate' or "
        f"None, not {fill_value!r}"
    )


def _along_axis(ndim: int, axis: int, mask: npt.NDArray[np.bool_]) -> tuple:
    """Index the positions along ``axis`` where ``mask`` is True."""
    index: list[Any] = [slice(None)] * ndim
    index[axis] = np.flatnonzero(mask)
    return tuple(index)


def _interpolate_axis(
    values: npt.NDArray[np.float64],
    grid: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
    axis: int,
) -> npt.NDArray[np.float64]:
    """
    Interpolate ``values`` along ``axis``, sampled at the increasing ``grid``,
    extending the end intervals beyond it.
    """
    if len(grid) == 1:
        # One point gives a constant, as np.interp gives it
        result = np.repeat(np.take(values, [0], axis=axis), len(points), axis=axis)
        result[_along_axis(values.ndim, axis, np.isnan(points))] = np.nan
        return result

    # The interval each point falls in, chosen as np.interp chooses it
    lower = np.clip(np.searchsorted(grid, points, side="right") - 1, 0, len(grid) - 2)
    fraction = (points - grid[lower]) / (grid[lower + 1] - grid[lower])
    shape = [1] * values.ndim
    shape[axis] = len(points)
    # In place, so a large result costs two arrays of its size, not several
    values_lower = np.take(values, lower, axis=axis)
    result = np.take(values, lower + 1, axis=axis)
    # An inf gives NaN without warning, as np.interp does
    with np.errstate(invalid="ignore"):
        result -= values_lower
        result *= fraction.reshape(shape)
        result += values_lower

    # A grid point keeps its stored value, as np.interp gives it. That already
    # holds for finite values; a NaN or inf in the next interval would spoil it
    on_lower = (fraction == 0).reshape(shape)
    if on_lower.any():
        np.copyto(result, values_lower, where=on_lower & ~np.isfinite(result))
    on_upper = _along_axis(values.ndim, axis, fraction == 1)
    result[on_upper] = np.take(values, lower[on_upper[axis]] + 1, axis=axis)
    return result
