#
# One-dimensional submeshes
#
from __future__ import annotations

import copy
import functools
import itertools
import warnings
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple, Self, TypeVar

import numpy as np
import numpy.typing as npt

import pybamm
from pybamm.geometry.geometry import numeric_limit, spatial_limits, tab_positions
from pybamm.solvers.grid_interpolation import Basis
from pybamm.type_definitions import (
    DomainGeometry,
    GeometryLimit,
    GeometryLimits,
    Numeric,
)

from .meshes import SubMesh


class SubMesh1D(SubMesh):
    """
    1D submesh class.
    Contains the position of the nodes, the number of mesh points, and
    (optionally) information about the tab locations.

    Parameters
    ----------
    edges : array_like
        An array containing the points corresponding to the edges of the submesh
    coord_sys : string
        The coordinate system of the submesh
    tabs : dict, optional
        A dictionary that contains information about the size and location of
        the tabs
    """

    # The side ("left" or "right") of each tab, for a mesh with tabs
    tabs: dict[str, str] | None = None

    def __init__(
        self,
        edges: npt.NDArray[np.float64],
        coord_sys: str | None,
        tabs: dict[str, GeometryLimits] | dict[str, str] | None = None,
    ) -> None:
        self.edges: npt.NDArray[np.float64] = edges
        self.nodes: npt.NDArray[np.float64] = (self.edges[1:] + self.edges[:-1]) / 2
        self.d_edges: npt.NDArray[np.float64] = np.diff(self.edges)
        self.d_nodes: npt.NDArray[np.float64] = np.diff(self.nodes)
        self.npts: int = self.nodes.size
        self.coord_sys: str | None = coord_sys
        self.internal_boundaries: list[float] = []
        self.dimension: int = 1

        # Add tab locations in terms of "left" and "right"
        if tabs is not None and not isinstance(tabs, Mapping):
            raise pybamm.GeometryError(
                f"The tabs must be a dict of positions, not {tabs!r}"
            )
        if tabs and "negative tab" not in tabs:
            self.tabs = {}
            l_z = self.edges[-1]

            def near(x: Numeric, point: Numeric, tol: float = 3e-16) -> bool:
                return abs(x - point) < tol

            for tab in ["negative", "positive"]:
                raw_position: object = tabs[tab]
                if isinstance(raw_position, str):
                    raise pybamm.GeometryError(
                        f"Tab '{tab}' is the side {raw_position!r}, but must be a dict "
                        "of positions"
                    )
                if not isinstance(raw_position, Mapping):
                    raise pybamm.GeometryError(
                        f"Tab '{tab}' is {raw_position!r}, but must be a dict of "
                        "positions"
                    )
                if "z_centre" not in raw_position:
                    raise pybamm.GeometryError(
                        f"Tab '{tab}' has no 'z_centre' position"
                    )
                tab_location = numeric_limit(
                    f"The position 'z_centre' of tab '{tab}'", raw_position["z_centre"]
                )
                if near(tab_location, 0):
                    self.tabs[tab + " tab"] = "left"
                elif near(tab_location, l_z):
                    self.tabs[tab + " tab"] = "right"
                else:
                    raise pybamm.GeometryError(
                        f"{tab} tab located at {tab_location}, "
                        f"but must be at either 0 or {l_z}"
                    )
        elif tabs:
            # tabs have already been calculated by a serialised model
            self.tabs = _tab_sides(tabs)

    @property
    def n_edges(self) -> int:
        """The number of edges, where fluxes are evaluated."""
        return self.edges.size

    @property
    def basis(self) -> Basis | None:
        """
        How to evaluate values at the nodes anywhere in the submesh, or None to
        interpolate them linearly.
        """
        return None

    @property
    def plot_points(self) -> npt.NDArray[np.float64]:
        """The points to plot values at."""
        return self.edges

    def at_inputs(self, inputs: dict[str, Any]) -> SubMesh1D:
        """
        This submesh in physical coordinates for ``inputs``. Its points are physical
        coordinates already, unless it sets ``length`` without subclassing
        :class:`SymbolicSubMesh1D`, which is deprecated.
        """
        length = vars(self).get("length")
        if length is None:
            return self
        scale = _evaluate_limit(length, inputs)
        offset = _evaluate_limit(vars(self).get("min", 0), inputs)
        submesh = copy.copy(self)
        vars(submesh).pop("length")
        submesh.edges = offset + scale * self.edges
        submesh.nodes = offset + scale * self.nodes
        submesh.d_edges = scale * self.d_edges
        submesh.d_nodes = scale * self.d_nodes
        return submesh

    def read_lims(
        self, lims: DomainGeometry
    ) -> tuple[
        pybamm.SpatialVariable,
        dict[str, GeometryLimit],
        dict[str, GeometryLimits] | None,
    ]:
        # Separate limits and tabs
        # Read and remove tabs. If "tabs" is not a key in "lims", then tabs is set to
        # "None" and nothing is removed from lims
        raw_tabs = lims.pop("tabs", None)

        # check that only one variable passed in
        if len(lims) != 1:
            raise pybamm.GeometryError("lims should only contain a single variable")

        ((spatial_var, spatial_lims),) = lims.items()

        if isinstance(spatial_var, str):
            spatial_var = getattr(pybamm.standard_spatial_vars, spatial_var)

        tabs = None if raw_tabs is None else tab_positions(raw_tabs)
        return spatial_var, spatial_limits(spatial_var, spatial_lims), tabs

    def to_json(self) -> dict[str, Any]:
        json_dict = {
            "edges": self.edges.tolist(),
            "coord_sys": self.coord_sys,
        }

        if self.tabs is not None:
            json_dict["tabs"] = self.tabs

        if "length" in vars(self):
            json_dict["length"] = _limit_to_json(vars(self)["length"])
            json_dict["min"] = _limit_to_json(vars(self)["min"])

        return json_dict

    def create_ghost_cell(self, side: str) -> SubMesh1D:
        return pybamm.SubMesh1D(self._ghost_cell_edges(side), self.coord_sys)

    def _ghost_cell_edges(self, side: str) -> npt.NDArray[np.float64]:
        """The edges of the ghost cell on ``side`` of this submesh."""
        edges = self.edges
        if side == "left":
            return np.array([2 * edges[0] - edges[1], edges[0]])
        elif side == "right":
            return np.array([edges[-1], 2 * edges[-1] - edges[-2]])
        raise NotImplementedError(
            "Only left and right ghost cells are implemented for 1D submeshes"
        )

    @classmethod
    def _symbolic_class(cls) -> type[SymbolicSubMesh1D]:
        """
        The class of a submesh of this kind whose limits are symbolic. A custom class
        is combined with :class:`SymbolicSubMesh1D`.
        """
        return _symbolic_subclass(cls, SymbolicSubMesh1D)

    def __setstate__(
        self,
        state: dict[str, Any] | tuple[dict[str, Any] | None, dict[str, Any] | None],
    ) -> None:
        # Before the symbolic classes, a submesh had symbolic limits if it had a length.
        # Pyrefly types self.__class__ as type[Self], so it is set through object.
        mapping = state[0] if isinstance(state, tuple) else state
        symbolic = mapping is not None and "length" in mapping
        if symbolic and not isinstance(self, SymbolicSubMesh1D):
            object.__setattr__(self, "__class__", self._symbolic_class())
        elif not symbolic and isinstance(self, SymbolicSubMesh1D):
            object.__setattr__(self, "__class__", self.numeric_class())
        super().__setstate__(state)

    def _migrate_old_style_symbolic(self) -> None:
        """Give a deprecated submesh that sets length the symbolic class."""
        if "length" in vars(self) and not isinstance(self, SymbolicSubMesh1D):
            object.__setattr__(self, "__class__", self._symbolic_class())


class SubMeshPart(NamedTuple):
    """One part of a combined symbolic submesh."""

    n_edges: int
    length: GeometryLimit
    min: GeometryLimit


class SymbolicSubMesh1D(SubMesh1D):
    """
    A 1D submesh whose limits may depend on input parameters. Its points are scaled:
    in the submesh of one domain, or a ghost cell, the point ``x`` is at
    ``min + length * x`` in physical coordinates, and the domain runs from 0 to 1. A
    submesh that combines several domains keeps the scaled points of each, with the
    ``min`` of the first and their total ``length``, and records each part's number of
    edges, ``length`` and ``min`` in ``parts``. A custom submesh with symbolic limits
    subclasses this class, and overrides :meth:`numeric_class` if its physical points
    need their own methods.

    Parameters
    ----------
    edges : array_like
        An array containing the points corresponding to the edges of the submesh, in
        scaled coordinates
    coord_sys : string
        The coordinate system of the submesh
    length : :class:`pybamm.Symbol` or float
        The length of the submesh
    min : :class:`pybamm.Symbol` or float
        The position of the first edge of the submesh
    tabs : dict, optional
        A dictionary that contains information about the size and location of
        the tabs
    """

    supports_symbolic_limits = True
    # The parts of a combined submesh, flattened; None for a submesh of one domain
    parts: list[SubMeshPart] | None = None

    def __init__(
        self,
        edges: npt.NDArray[np.float64],
        coord_sys: str | None,
        length: GeometryLimit,
        min: GeometryLimit,
        tabs: dict[str, GeometryLimits] | dict[str, str] | None = None,
    ) -> None:
        super().__init__(edges, coord_sys, tabs=tabs)
        self.length: GeometryLimit = length
        self.min: GeometryLimit = min

    def at_inputs(self, inputs: dict[str, Any]) -> SubMesh1D:
        """
        This submesh in physical coordinates for ``inputs``: its points are scaled by
        the length and shifted by the minimum, evaluated at ``inputs``.
        """
        if self.parts is not None:
            edges: list[npt.NDArray[np.float64]] = []
            internal_boundaries: list[float] = []
            # A combined part starts at the previous part's last edge, so the
            # shared boundary precedes the part's other edges in self.edges
            cursor = 0
            previous_end = 0.0
            for index, part in enumerate(self.parts):
                start = 0 if index == 0 else cursor
                part_edges = self.edges[start : start + part.n_edges]
                physical_edges = (
                    _evaluate_limit(part.min, inputs)
                    + _evaluate_limit(part.length, inputs) * part_edges
                )
                if index == 0:
                    edges.append(physical_edges)
                else:
                    internal_boundaries.append(previous_end)
                    edges.append(physical_edges[1:])
                previous_end = float(physical_edges[-1])
                cursor = start + part.n_edges - 1
            submesh = pybamm.SubMesh1D(np.concatenate(edges), self.coord_sys)
            submesh.internal_boundaries.extend(internal_boundaries)
            return submesh

        scale = _evaluate_limit(self.length, inputs)
        offset = _evaluate_limit(self.min, inputs)
        submesh = object.__new__(self.numeric_class())
        vars(submesh).update(vars(self))
        del vars(submesh)["length"], vars(submesh)["min"]
        submesh.edges = offset + scale * self.edges
        submesh.nodes = offset + scale * self.nodes
        submesh.d_edges = scale * self.d_edges
        submesh.d_nodes = scale * self.d_nodes
        return submesh

    @classmethod
    def _parts_of(cls, submeshes: Iterable[SymbolicSubMesh1D]) -> list[SubMeshPart]:
        """Flatten ``submeshes`` into the parts of a combined submesh."""
        parts: list[SubMeshPart] = []
        for submesh in submeshes:
            if submesh.parts is not None:
                parts.extend(submesh.parts)
            else:
                parts.append(SubMeshPart(submesh.n_edges, submesh.length, submesh.min))
        return parts

    @classmethod
    def numeric_class(cls) -> type[SubMesh1D]:
        """
        The class of this submesh's points in physical coordinates, which
        :meth:`at_inputs` returns. :class:`SubMesh1D` by default. A subclass whose
        physical submesh needs its own methods overrides this to return a
        :class:`SubMesh1D` subclass with those methods.

        Returns
        -------
        type[:class:`SubMesh1D`]
            The numeric submesh class.
        """
        return SubMesh1D

    def to_json(self) -> dict[str, Any]:
        # tabs is a constructor argument, so the serialiser needs it even when None
        json_dict = {
            **super().to_json(),
            "tabs": self.tabs,
            "length": _limit_to_json(self.length),
            "min": _limit_to_json(self.min),
        }
        if self.parts is not None:
            json_dict["parts"] = [
                {
                    "n_edges": part.n_edges,
                    "length": _limit_to_json(part.length),
                    "min": _limit_to_json(part.min),
                }
                for part in self.parts
            ]
        return json_dict

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        instance = object.__new__(cls)
        SymbolicSubMesh1D.__init__(
            instance,
            np.array(snippet["edges"]),
            snippet["coord_sys"],
            _limit_from_json(snippet["length"]),
            _limit_from_json(snippet["min"]),
            tabs=snippet.get("tabs"),
        )
        parts = snippet.get("parts")
        if parts is not None:
            instance.parts = [
                SubMeshPart(
                    part["n_edges"],
                    _limit_from_json(part["length"]),
                    _limit_from_json(part["min"]),
                )
                for part in parts
            ]
        return instance

    def create_ghost_cell(self, side: str) -> SymbolicSubMesh1D:
        return SymbolicSubMesh1D(
            self._ghost_cell_edges(side), self.coord_sys, self.length, self.min
        )


class SymbolicUniform1DSubMesh(SymbolicSubMesh1D):
    """
    A uniform submesh on a 1D domain whose limits may depend on input parameters,
    such as a length that is a :class:`pybamm.InputParameter`.

    Parameters
    ----------
    lims : dict
        A dictionary that contains the limits of the spatial variables
    npts : dict
        A dictionary that contains the number of points to be used on each
        spatial variable. Note: the number of nodes (located at the cell centres)
        is npts, and the number of edges is npts+1.
    tabs : dict, optional
        Not supported by this submesh; tabs in ``lims`` raise an error
    """

    def __init__(
        self,
        lims: DomainGeometry,
        npts: dict[str, int],
        tabs: dict[str, GeometryLimits] | None = None,
    ) -> None:
        spatial_var, spatial_lims, tabs = self.read_lims(lims)
        coord_sys = spatial_var.coord_sys
        x0 = spatial_lims["min"]
        if tabs is not None:
            raise NotImplementedError("Tabs not supported for symbolic uniform submesh")
        if coord_sys != "cartesian" and spatial_lims["min"] != 0:
            raise pybamm.GeometryError(
                "Symbolic uniform submesh with non-cartesian coordinates and non-zero minimum not supported"
            )
        var_npts = npts[spatial_var.name]
        length = spatial_lims["max"] - x0
        super().__init__(np.linspace(0, 1, var_npts + 1), coord_sys, length, x0)


class Uniform1DSubMesh(SubMesh1D):
    """
    A class to generate a uniform submesh on a 1D domain

    Parameters
    ----------
    lims : dict
        A dictionary that contains the limits of the spatial variables
    npts : dict
        A dictionary that contains the number of points to be used on each
        spatial variable. Note: the number of nodes (located at the cell centres)
        is npts, and the number of edges is npts+1.
    """

    def __init__(self, lims: DomainGeometry, npts: dict[str, int]) -> None:
        spatial_var, spatial_lims, tabs = self.read_lims(lims)
        var_npts = npts[spatial_var.name]

        edges = np.linspace(spatial_lims["min"], spatial_lims["max"], var_npts + 1)

        coord_sys = spatial_var.coord_sys

        super().__init__(edges, coord_sys=coord_sys, tabs=tabs)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        instance = cls.__new__(cls)

        tabs = snippet.get("tabs", None)

        super(Uniform1DSubMesh, instance).__init__(
            np.array(snippet["edges"]), snippet["coord_sys"], tabs=tabs
        )

        return instance


class Exponential1DSubMesh(SubMesh1D):
    """
    A class to generate a submesh on a 1D domain in which the points are clustered
    close to one or both of boundaries using an exponential formula on the interval
    [a,b].

    If side is "left", the gridpoints are given by

    .. math::
        x_{k} = (b-a) +
        \\frac{\\mathrm{e}^{\\alpha k / N} - 1}{\\mathrm{e}^{\\alpha} - 1} + a,

    for k = 1, ..., N, where N is the number of nodes.

    Is side is "right", the gridpoints are given by

    .. math::
        x_{k} = (b-a) +
        \\frac{\\mathrm{e}^{-\\alpha k / N} - 1}{\\mathrm{e}^{-\\alpha} - 1} + a,

    for k = 1, ..., N.

    If side is "symmetric", the first half of the interval is meshed using the
    gridpoints

    .. math::
        x_{k} = (b/2-a) +
        \\frac{\\mathrm{e}^{\\alpha k / N} - 1}{\\mathrm{e}^{\\alpha} - 1} + a,

    for k = 1, ..., N. The grid spacing is then reflected to contruct the grid
    on the full interval [a,b].

    In the above, alpha is a stretching factor. As the number of gridpoints tends
    to infinity, the ratio of the largest and smallest grid cells tends to exp(alpha).

    Parameters
    ----------
    lims : dict
        A dictionary that contains the limits of the spatial variables
    npts : dict
        A dictionary that contains the number of points to be used on each
        spatial variable. Note: the number of nodes (located at the cell centres)
        is npts, and the number of edges is npts+1.
    side : str, optional
        Whether the points are clustered near to the left or right boundary,
        or both boundaries. Can be "left", "right" or "symmetric". Default is
        "symmetric"
    stretch : float, optional
        The factor (alpha) which appears in the exponential. If side is "symmetric"
        then the default stretch is 1.15. If side is "left" or "right" then the
        default stretch is 2.3.
    """

    def __init__(
        self,
        lims: DomainGeometry,
        npts: dict[str, int],
        side: str = "symmetric",
        stretch: float | None = None,
    ) -> None:
        spatial_var, spatial_lims, tabs = self.read_lims(lims)
        a = spatial_lims["min"]
        b = spatial_lims["max"]
        var_npts = npts[spatial_var.name]
        coord_sys = spatial_var.coord_sys

        # Set stretch if not provided
        if not stretch:
            stretch = 1.15 if side == "symmetric" else 2.3

        # Create edges according to "side"
        if side == "left":
            ii = np.array(range(var_npts + 1))
            edges = a + (b - a) * (np.exp(stretch * ii / var_npts) - 1) / (
                np.exp(stretch) - 1
            )

        elif side == "right":
            ii = np.array(range(var_npts + 1))
            edges = b - (b - a) * (np.exp(stretch * (var_npts - ii) / var_npts) - 1) / (
                np.exp(stretch) - 1
            )

        elif side == "symmetric":
            # Mesh half-interval [a, (a+b)/2]
            if var_npts % 2 == 0:
                ii = np.array(range(int((var_npts) / 2)))
            else:
                ii = np.array(range(int((var_npts + 1) / 2)))
            midpoint = (a + b) / 2
            x_exp_left = a + (midpoint - a) * (np.exp(stretch * ii / var_npts) - 1) / (
                np.exp(stretch) - 1
            )

            # Reflect mesh
            x_exp_right = b - (x_exp_left[::-1] - a)

            # Combine left and right halves of the mesh, adding a node at the
            # centre if npts is even (odd number of edges)
            if var_npts % 2 == 0:
                edges = np.concatenate((x_exp_left, [midpoint], x_exp_right))
            else:
                edges = np.concatenate((x_exp_left, x_exp_right))
        else:
            raise pybamm.GeometryError(
                f"Invalid side '{side}' for Exponential1DSubMesh (should be 'left', "
                "'right' or 'symmetric')"
            )

        super().__init__(edges, coord_sys=coord_sys, tabs=tabs)


class Chebyshev1DSubMesh(SubMesh1D):
    """
    A class to generate a submesh on a 1D domain using Chebyshev nodes on the
    interval (a, b), given by

    .. math::
        x_{k} = \\frac{1}{2}(a+b) + \\frac{1}{2}(b-a) \\cos(\\frac{2k-1}{2N}\\pi),

    for k = 1, ..., N, where N is the number of nodes. Note: this mesh then
    appends the boundary edges, so that the mesh edges are given by

    .. math::
        a < x_{1} < ... < x_{N} < b.

    Parameters
    ----------
    lims : dict
        A dictionary that contains the limits of the spatial variables
    npts : dict
        A dictionary that contains the number of points to be used on each
        spatial variable. Note: the number of nodes (located at the cell centres)
        is npts, and the number of edges is npts+1.
    tabs : dict, optional
        A dictionary that contains information about the size and location of
        the tabs
    """

    def __init__(
        self,
        lims: DomainGeometry,
        npts: dict[str, int],
        tabs: dict[str, GeometryLimits] | None = None,
    ) -> None:
        spatial_var, spatial_lims, tabs = self.read_lims(lims)
        var_npts = npts[spatial_var.name]

        # Create N Chebyshev nodes in the interval (a,b)
        N = var_npts - 1
        ii = np.array(range(1, N + 1))
        a = spatial_lims["min"]
        b = spatial_lims["max"]
        x_cheb = (a + b) / 2 + (b - a) / 2 * np.cos((2 * ii - 1) * np.pi / 2 / N)

        # Append the boundary nodes. Note: we need to flip the order the Chebyshev
        # nodes as they are created in descending order.
        edges = np.concatenate(([a], np.flip(x_cheb), [b]))
        coord_sys = spatial_var.coord_sys

        super().__init__(edges, coord_sys=coord_sys, tabs=tabs)


class UserSupplied1DSubMesh(SubMesh1D):
    """
    A class to generate a submesh on a 1D domain from a user supplied array of
    edges.

    Parameters
    ----------
    lims : dict
        A dictionary that contains the limits of the spatial variables
    npts : dict
        A dictionary that contains the number of points to be used on each
        spatial variable. Note: the number of nodes (located at the cell centres)
        is npts, and the number of edges is npts+1.
    edges : array_like
        The array of points which correspond to the edges of the mesh.
    """

    def __init__(
        self,
        lims: DomainGeometry,
        npts: dict[str, int],
        edges: npt.NDArray[np.float64] | None = None,
    ) -> None:
        if edges is None:
            raise pybamm.GeometryError("User mesh requires parameter 'edges'")

        spatial_var, spatial_lims, tabs = self.read_lims(lims)
        var_npts = npts[spatial_var.name]

        if (var_npts + 1) != len(edges):
            raise pybamm.GeometryError(
                "User-suppled edges has should have length (npts + 1) but has length "
                f"{len(edges)}.Number of points (npts) for domain {spatial_var.domain} is {var_npts}.".replace(
                    "\n                ", " "
                )
            )

        # check end points of edges agree with spatial_lims
        if edges[0] != spatial_lims["min"]:
            raise pybamm.GeometryError(
                """First entry of edges is {}, but should be equal to {}
                 for domain {}.""".format(
                    edges[0], spatial_lims["min"], spatial_var.domain
                )
            )
        if edges[-1] != spatial_lims["max"]:
            raise pybamm.GeometryError(
                """Last entry of edges is {}, but should be equal to {}
                for domain {}.""".format(
                    edges[-1], spatial_lims["max"], spatial_var.domain
                )
            )

        coord_sys = spatial_var.coord_sys

        super().__init__(edges, coord_sys=coord_sys, tabs=tabs)


class SpectralVolume1DSubMesh(SubMesh1D):
    """
    A class to subdivide any mesh to incorporate Chebyshev collocation
    Control Volumes. Note that the Spectral Volume method is optimized
    to only work with this submesh. The underlying theory could use any
    mesh with the right number of nodes, but in 1D the only sensible
    choice are the Chebyshev collocation points.

    Parameters
    ----------
    lims : dict
        A dictionary that contains the limits of the spatial variables
    npts : dict
        A dictionary that contains the number of points to be used on
        each spatial variable. Note: the number of nodes (located at the
        cell centres) is npts, and the number of edges is npts+1.
    order : int, optional
        The order of the Spectral Volume method that is to be used with
        this submesh. The default is 2, the same as the default for the
        SpectralVolume class. If the orders of the submesh and the
        Spectral Volume method don't match, the method will fail.
    """

    def __init__(
        self,
        lims: DomainGeometry,
        npts: dict[str, int],
        edges: npt.NDArray[np.float64] | None = None,
        order: int = 2,
    ) -> None:
        spatial_var, spatial_lims, tabs = self.read_lims(lims)
        var_npts = npts[spatial_var.name]

        # default: Spectral Volumes of equal size
        if edges is None:
            edges = np.linspace(spatial_lims["min"], spatial_lims["max"], var_npts + 1)
        # check that npts + 1 equals number of user-supplied edges
        elif (var_npts + 1) != len(edges):
            raise pybamm.GeometryError(
                "User-suppled edges should have length (npts + 1) but has len"
                f"gth {len(edges)}. Number of points (npts) for domain {spatial_var.domain} is {var_npts}."
            )

        # check end points of edges agree with spatial_lims
        if edges[0] != spatial_lims["min"]:
            raise pybamm.GeometryError(
                """First entry of edges is {}, but should be equal to {}
                 for domain {}.""".format(
                    edges[0], spatial_lims["min"], spatial_var.domain
                )
            )
        if edges[-1] != spatial_lims["max"]:
            raise pybamm.GeometryError(
                """Last entry of edges is {}, but should be equal to {}
                for domain {}.""".format(
                    edges[-1], spatial_lims["max"], spatial_var.domain
                )
            )

        coord_sys = spatial_var.coord_sys

        array = np.array(
            [
                ((order + 1) - 1 - 2 * i) / (2 * (order + 1) - 2)
                for i in range(order + 1)
            ]
        )
        cv_edges = np.array(
            [edges[0]]
            + [
                x
                for (a, b) in itertools.pairwise(edges)
                for x in np.flip(a + 0.5 * (b - a) * (1 + np.sin(np.pi * array)))[1:]
            ]
        )

        self.sv_edges: npt.NDArray[np.float64] = edges
        self.sv_nodes: npt.NDArray[np.float64] = (edges[:-1] + edges[1:]) / 2
        self.d_sv_edges: npt.NDArray[np.float64] = np.diff(self.sv_edges)
        self.d_sv_nodes: npt.NDArray[np.float64] = np.diff(self.sv_nodes)
        self.order: int = 2
        # The Control Volume edges and nodes are assigned to the
        # "edges" and "nodes" properties. This makes some of the
        # code of FiniteVolume directly applicable.
        super().__init__(cv_edges, coord_sys=coord_sys, tabs=tabs)


class SymmetricPolynomialGalerkin1DSubMesh(SubMesh1D):
    """
    A submesh of a sphere :math:`0 \\le r \\le R` for
    :class:`pybamm.SymmetricPolynomialGalerkin`.

    The first ``npts - 1`` nodes are the points of the Gauss rule given by
    :meth:`gauss_rule`, and the last node is the surface. The edges, where fluxes are
    evaluated, are the points of the rule with ``2 (npts - 1)`` points followed by the
    surface, so there are ``2 npts - 1`` edges rather than ``npts + 1``. A radius
    that depends on input parameters gives a
    :class:`pybamm.SymbolicSymmetricPolynomialGalerkin1DSubMesh`.

    Parameters
    ----------
    lims : dict
        A dictionary that contains the limits of the spatial variables
    npts : dict
        A dictionary that contains the number of points to be used on each
        spatial variable. Here npts is the number of nodes, which is also the number
        of states per particle, and must be at least 2.
    """

    supports_symbolic_limits = True

    def __new__(cls, lims: object = None, *args: object, **kwargs: object) -> Self:
        # A radius that depends on input parameters needs the symbolic class. Pickles
        # and copies call this without limits, and subclasses may take more arguments.
        if _has_symbolic_max(lims) and not issubclass(cls, SymbolicSubMesh1D):
            symbolic_class = cls._symbolic_class()
            if issubclass(symbolic_class, cls):
                if issubclass(symbolic_class, _CustomSymbolicSubMesh1D):
                    warnings.warn(
                        f"{cls.__name__} has a radius that depends on input "
                        "parameters but does not subclass "
                        "pybamm.SymbolicSymmetricPolynomialGalerkin1DSubMesh. This is "
                        "deprecated; subclass "
                        "pybamm.SymbolicSymmetricPolynomialGalerkin1DSubMesh instead.",
                        DeprecationWarning,
                        stacklevel=pybamm.util.user_stacklevel(),
                    )
                return object.__new__(symbolic_class)
        return object.__new__(cls)

    def __init__(
        self,
        lims: DomainGeometry,
        npts: dict[str, int],
    ) -> None:
        if isinstance(self, SymbolicSymmetricPolynomialGalerkin1DSubMesh):
            # A custom subclass may call this initialiser on a symbolic instance
            SymbolicSymmetricPolynomialGalerkin1DSubMesh.__init__(self, lims, npts)
            return
        radius, n_interior, coord_sys, tabs = self._read_sphere(lims, npts)
        if isinstance(radius, pybamm.Symbol):
            raise pybamm.GeometryError(
                f"{type(self).__name__} needs a radius that does not depend on input "
                "parameters. Subclass "
                "pybamm.SymbolicSymmetricPolynomialGalerkin1DSubMesh for one that does."
            )
        flux_points = self.gauss_rule(2 * n_interior)[0]
        self._set_edges(float(radius) * np.append(flux_points, 1.0), coord_sys, tabs)

    def _read_sphere(
        self,
        lims: DomainGeometry,
        npts: dict[str, int],
    ) -> tuple[GeometryLimit, int, str, dict[str, GeometryLimits] | None]:
        """
        The radius, the number of Gauss points, the coordinate system and the tabs
        given by ``lims`` and ``npts``.
        """
        spatial_var, spatial_lims, tabs = self.read_lims(lims)
        if spatial_var.coord_sys != "spherical polar" or spatial_lims["min"] != 0:
            raise pybamm.GeometryError(
                "SymmetricPolynomialGalerkin1DSubMesh needs a sphere starting at r = 0"
            )
        n_interior = npts[spatial_var.name] - 1
        if n_interior < 1:
            raise pybamm.GeometryError(
                "SymmetricPolynomialGalerkin1DSubMesh needs at least 2 points"
            )
        return spatial_lims["max"], n_interior, spatial_var.coord_sys, tabs

    def _set_edges(
        self,
        edges: npt.NDArray[np.float64],
        coord_sys: str | None,
        tabs: dict[str, GeometryLimits] | dict[str, str] | None,
    ) -> None:
        """Set the edges, and the nodes they give."""
        SubMesh1D.__init__(self, edges, coord_sys=coord_sys, tabs=tabs)
        self._set_nodes()

    @classmethod
    def _symbolic_class(cls) -> type[SymbolicSymmetricPolynomialGalerkin1DSubMesh]:
        return _symbolic_subclass(cls, SymbolicSymmetricPolynomialGalerkin1DSubMesh)

    def _set_nodes(self) -> None:
        n_interior = (self.edges.size - 1) // 2
        self.nodes = self.edges[-1] * np.append(self.gauss_rule(n_interior)[0], 1.0)
        self.d_nodes = np.diff(self.nodes)
        self.npts = self.nodes.size

    @staticmethod
    @functools.cache
    def gauss_rule(n: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        The ``n``-point Gauss rule for the volume average over the unit sphere of a
        function of :math:`x^2`. The average of :math:`f(x^2)` is the integral of
        :math:`\\frac{3}{2} x^2 f(x^2)` over :math:`[-1, 1]`, which the Gauss-Legendre
        rule with ``2 n + 1`` points takes exactly for polynomials :math:`f` up to
        degree ``2 n - 1``; its node at zero has no weight and its negative nodes
        mirror the positive ones. The arrays are shared between calls, so they are
        read-only.

        Parameters
        ----------
        n : int
            The number of points

        Returns
        -------
        x : :class:`numpy.ndarray`
            The points, in increasing order in :math:`(0, 1)`
        w : :class:`numpy.ndarray`
            The weights, which sum to 1
        """
        x, w = np.polynomial.legendre.leggauss(2 * n + 1)
        x, w = x[n + 1 :], 3 * w[n + 1 :] * x[n + 1 :] ** 2
        x.setflags(write=False)
        w.setflags(write=False)
        return x, w

    @staticmethod
    @functools.cache
    def lagrange_series(n: int) -> npt.NDArray[np.float64]:
        """
        The Lagrange polynomials on the nodes of the unit sphere with ``n`` Gauss
        points, as columns of Legendre series in :math:`2 x^2 - 1`. The array is shared
        between calls, so it is read-only.
        """
        nodes = np.append(SymmetricPolynomialGalerkin1DSubMesh.gauss_rule(n)[0], 1.0)
        series = np.linalg.inv(np.polynomial.legendre.legvander(2 * nodes**2 - 1, n))
        series.setflags(write=False)
        return series

    @staticmethod
    @functools.cache
    def edge_lagrange_series(n: int) -> npt.NDArray[np.float64]:
        """
        The odd polynomials :math:`x q(x^2)` that are Lagrange polynomials on the edges
        of the unit sphere with ``n`` Gauss points, as columns of Legendre series in
        :math:`2 x^2 - 1` for :math:`q`. The array is shared between calls, so it is
        read-only.
        """
        edges = np.append(
            SymmetricPolynomialGalerkin1DSubMesh.gauss_rule(2 * n)[0], 1.0
        )
        vandermonde = np.polynomial.legendre.legvander(2 * edges**2 - 1, 2 * n)
        series = np.linalg.inv(vandermonde) / edges
        series.setflags(write=False)
        return series

    def interpolation_matrix(self, r: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """
        The matrix taking the values at the nodes to the values at ``r`` of the
        polynomial in :math:`r^2` through them.
        """
        return _symmetric_polynomial_matrix(self.npts - 1, self.nodes[-1], r)

    @property
    def basis(self) -> Basis:
        """The polynomial through the nodal values, for evaluating a solution."""
        matrix = functools.partial(
            _symmetric_polynomial_matrix, self.npts - 1, float(self.nodes[-1])
        )
        return Basis(self.nodes, matrix, (0.0, self.nodes[-1]))

    @property
    def edge_basis(self) -> Basis:
        """
        The odd polynomial :math:`r q(r^2)` through the values at the edges, for
        evaluating a solution. Values at the edges are radial fluxes, which are odd in
        :math:`r`, and the polynomial through them is the flux of the polynomial
        through the nodal values when the diffusivity is constant.
        """
        matrix = functools.partial(
            _symmetric_polynomial_edge_matrix, self.npts - 1, float(self.nodes[-1])
        )
        return Basis(self.edges, matrix, (0.0, self.nodes[-1]))

    @property
    def plot_points(self) -> npt.NDArray[np.float64]:
        """Evenly spaced radii, ten per degree of the polynomial in r, for plotting."""
        return np.linspace(0, self.nodes[-1], 20 * (self.npts - 1) + 1)

    @classmethod
    def _from_json(
        cls, snippet: dict[str, Any]
    ) -> SymmetricPolynomialGalerkin1DSubMesh:
        # Files from before the symbolic class store an input radius as "length"
        if "length" in snippet:
            return cls._symbolic_class()._from_json(snippet)
        instance = object.__new__(cls)
        instance._set_edges(
            np.array(snippet["edges"]), snippet["coord_sys"], snippet.get("tabs")
        )
        return instance


class SymbolicSymmetricPolynomialGalerkin1DSubMesh(
    SymbolicSubMesh1D, SymmetricPolynomialGalerkin1DSubMesh
):
    """
    A :class:`pybamm.SymmetricPolynomialGalerkin1DSubMesh` whose radius may depend
    on input parameters. Its points are those of the unit sphere, and the radius is
    its ``length``. :class:`pybamm.SymmetricPolynomialGalerkin1DSubMesh` gives one
    for a radius that depends on input parameters.

    Parameters
    ----------
    lims : dict
        A dictionary that contains the limits of the spatial variables
    npts : dict
        A dictionary that contains the number of points to be used on each
        spatial variable. Here npts is the number of nodes, which is also the number
        of states per particle, and must be at least 2.
    """

    def __init__(
        self,
        lims: DomainGeometry,
        npts: dict[str, int],
    ) -> None:
        radius, n_interior, coord_sys, tabs = self._read_sphere(lims, npts)
        flux_points = self.gauss_rule(2 * n_interior)[0]
        self._set_edges(np.append(flux_points, 1.0), coord_sys, tabs)
        self.length: GeometryLimit = radius
        self.min: GeometryLimit = 0

    @classmethod
    def numeric_class(cls) -> type[SymmetricPolynomialGalerkin1DSubMesh]:
        return SymmetricPolynomialGalerkin1DSubMesh

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        instance = object.__new__(cls)
        instance._set_edges(
            np.array(snippet["edges"]), snippet["coord_sys"], snippet.get("tabs")
        )
        instance.length = _limit_from_json(snippet["length"])
        instance.min = _limit_from_json(snippet["min"])
        return instance


class _CustomSymbolicSubMesh1D(SymbolicSubMesh1D):
    """
    The base that gives symbolic limits to a custom submesh class that does not
    subclass :class:`SymbolicSubMesh1D`, which is deprecated. Its points in physical
    coordinates, and its pickles, have the custom class.
    """

    # The custom class, set on each class that combines it with this one
    _custom_class: type[SubMesh1D] = SubMesh1D

    @classmethod
    def numeric_class(cls) -> type[SubMesh1D]:
        return cls._custom_class

    def __reduce__(self) -> tuple[object, ...]:
        # Pickles and copies hold the custom class, which __setstate__ combines again
        return (object.__new__, (self._custom_class,), self.__getstate__())

    def to_json(self) -> dict[str, Any]:
        # JSON names the custom class, which reads it back
        custom_class = self._custom_class
        if not hasattr(custom_class, "_from_json"):
            raise pybamm.SerialisationError(
                f"{custom_class.__module__}.{custom_class.__qualname__} is missing "
                "_from_json, so it cannot round-trip."
            )
        return super().to_json()


_SymbolicT = TypeVar("_SymbolicT", bound=SymbolicSubMesh1D)

_symbolic_subclasses: dict[tuple[type, type], type] = {}


def _symbolic_subclass(
    cls: type[SubMesh1D], symbolic: type[_SymbolicT]
) -> type[_SymbolicT]:
    """
    The class of a submesh of class ``cls`` whose limits are symbolic: ``cls`` if it
    is symbolic, ``symbolic`` if that subclasses ``cls``, and otherwise a subclass of
    both, with the name of ``cls``, made once.
    """
    if issubclass(cls, symbolic):
        return cls
    if issubclass(symbolic, cls):
        return symbolic
    combined = _symbolic_subclasses.get((cls, symbolic))
    if combined is None:
        namespace = {
            "__module__": cls.__module__,
            "__qualname__": cls.__qualname__,
            "__doc__": cls.__doc__,
            "_custom_class": cls,
        }
        bases = (cls, _CustomSymbolicSubMesh1D, symbolic)
        combined = type(cls.__name__, bases, namespace)
        _symbolic_subclasses[cls, symbolic] = combined
    return combined


def _has_symbolic_max(lims: object) -> bool:
    """Whether the first spatial variable in ``lims`` has a maximum that is a symbol."""
    if not isinstance(lims, dict):
        return False
    for key, limits in lims.items():
        # Only strings are compared with "tabs", as comparing a symbol is slow
        if not (isinstance(key, str) and key == "tabs"):
            return isinstance(limits, dict) and isinstance(
                limits.get("max"), pybamm.Symbol
            )
    return False


def _symmetric_polynomial_matrix(
    n: int, radius: float, r: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """
    :meth:`SymmetricPolynomialGalerkin1DSubMesh.interpolation_matrix` for the submesh
    with ``n`` Gauss points and radius ``radius``. A function rather than a method,
    so a :class:`Basis` holding it pickles without the submesh.
    """
    u = 2 * (np.asarray(r, dtype=float) / radius) ** 2 - 1
    series = SymmetricPolynomialGalerkin1DSubMesh.lagrange_series(n)
    return np.polynomial.legendre.legvander(u, n) @ series


def _symmetric_polynomial_edge_matrix(
    n: int, radius: float, r: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """
    The matrix taking values at the edges of the submesh with ``n`` Gauss points and
    radius ``radius`` to the values at ``r`` of
    :attr:`SymmetricPolynomialGalerkin1DSubMesh.edge_basis`.
    """
    x = np.asarray(r, dtype=float) / radius
    series = SymmetricPolynomialGalerkin1DSubMesh.edge_lagrange_series(n)
    legendre = np.polynomial.legendre.legvander(2 * x**2 - 1, 2 * n)
    return x[..., None] * legendre @ series


def _evaluate_limit(value: GeometryLimit, inputs: dict[str, Any]) -> float:
    """Evaluate a limit, which may be a symbol, at ``inputs`` as a float."""
    if isinstance(value, pybamm.Symbol):
        evaluated = value.evaluate(inputs=inputs)
    else:
        evaluated = value
    return float(np.squeeze(evaluated))


def _tab_sides(tabs: Mapping[str, GeometryLimits | str]) -> dict[str, str]:
    """
    Return the side ("left" or "right") of each tab.

    Raises
    ------
    :class:`pybamm.GeometryError`
        If a side is not a string.
    """
    sides = {tab: side for tab, side in tabs.items() if isinstance(side, str)}
    if len(sides) < len(tabs):
        names = sorted(tab for tab in tabs if tab not in sides)
        raise pybamm.GeometryError(
            f"The sides of the tabs {names} are not strings such as 'left' or 'right'"
        )
    return sides


def _limit_to_json(limit: GeometryLimit) -> Any:
    from pybamm.expression_tree.operations.serialise import convert_symbol_to_json

    if isinstance(limit, pybamm.Symbol):
        return convert_symbol_to_json(limit)
    return float(limit)


def _limit_from_json(limit: Any) -> pybamm.Symbol | Numeric:
    from pybamm.expression_tree.operations.serialise import convert_symbol_from_json

    if isinstance(limit, dict):
        return convert_symbol_from_json(limit)
    return limit
