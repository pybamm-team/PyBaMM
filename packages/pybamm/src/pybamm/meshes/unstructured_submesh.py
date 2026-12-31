from __future__ import annotations

import hashlib
import itertools
from collections.abc import Hashable, Mapping
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NamedTuple, Self, TypedDict

import numpy as np
import numpy.typing as npt

import pybamm
from pybamm.geometry.geometry import numeric_tabs, spatial_limits
from pybamm.type_definitions import DomainGeometry, GeometryLimit, SubMeshPointCounts

from .meshes import MeshGenerator, SubMesh

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Sequence

    from matplotlib.path import Path

# (query points x boundary triangles) pairs evaluated per chunk in contains_points_3d;
# each pair carries ~10 float64 temporaries, so this keeps a chunk under ~20 MB
_CONTAINS_POINTS_CHUNK_PAIRS = 200_000
# boundary inflation, as a fraction of the mesh span, that puts surface points
# strictly inside: exactly on the surface the solid-angle sign is round-off
_CONTAINS_POINTS_INFLATION = 1e-9
# containment masks remembered per mesh, keyed by the query-point array
_CONTAINS_POINTS_CACHE_SIZE = 8
# hex faces whose diagonals miss each other by more than this fraction of the
# face size are warped; leaves headroom for round-off on micron-scale faces
_HEX_FACE_PLANARITY_TOLERANCE = 1e-6
# quad faces with |diag1 x diag2| below this fraction of the squared face size
# have zero area (collapsed, e.g. repeated nodes)
_HEX_FACE_DEGENERACY_TOLERANCE = 1e-12


class ElementType(StrEnum):
    """Element types supported by :class:`UnstructuredSubMesh`.

    Members are strings, so plain strings (``element_type="quad"``)
    work everywhere an ``ElementType`` is expected.
    """

    TRIANGLE = "triangle"
    QUAD = "quad"
    TETRAHEDRON = "tetrahedron"
    HEXAHEDRON = "hexahedron"

    @property
    def meshio_name(self) -> str:
        """This element type's cell-type name in meshio's vocabulary."""
        return "tetra" if self is ElementType.TETRAHEDRON else self.value


class UnstructuredSubMesh(SubMesh):
    """
    Cell-centered finite volume submesh on polygonal/polyhedral elements.

    Supported element types:

    * **2D**: triangles (3 vertices) or quadrilaterals (4 vertices)
    * **3D**: tetrahedra (4 vertices) or hexahedra (8 vertices)

    Hexahedra must have planar faces: volumes and face fluxes are
    ill-defined on warped (non-planar-faced) hexes, so construction
    raises a :class:`pybamm.GeometryError` for them.

    All operators are dimension-agnostic: the same code path handles
    both 2D and 3D, with dimension inferred from ``vertices.shape[1]``.

    Parameters
    ----------
    vertices : numpy.ndarray
        Vertex coordinates, of shape ``(n_vertices, d)`` (d = 2 or 3).
    elements : numpy.ndarray
        Element vertex indices, of shape ``(n_cells, n_verts_per_cell)``.
        For 2D: 3 (triangles) or 4 (quads).
        For 3D: 4 (tetrahedra) or 8 (hexahedra).
    coord_sys : str or None, optional
        Coordinate system, default ``"cartesian"``.
    boundary_faces : dict[str, numpy.ndarray] or None, optional
        Maps boundary name to face indices.  If ``None``, no boundary
        tags are assigned: tags must come from the mesh source (the
        built-in generator tags its own box output, file generators use
        the mesh file's boundary names), or call
        :meth:`detect_box_boundaries` for a hand-built axis-aligned box.
    axis_names : list of str or None, optional
        Spatial-variable name of each coordinate column, e.g. ``["y", "z"]``.
        Generators take the leading token of each spatial variable's name
        (``x_n`` -> ``"x"``) and ignore its ``direction``. Names are compared
        verbatim, so neighbouring meshes pair only if their names match.
        ``None`` means the mesh's plane is unknown: it is then read as
        ``x``/``z`` in 2D and ``x``/``y``/``z`` in 3D (see
        :attr:`resolved_axis_names`), and may pair with a mesh in any plane.
    """

    # None until contains_points fills it; class-level so meshes unpickled from
    # older versions get it too
    _cached_boundary_loops: list[Path] | None = None
    # Operators FiniteVolumeUnstructured assembles; each key holds its own kind
    _fv_operator_cache: dict[Hashable, Any] | None = None

    def __init__(
        self,
        vertices: npt.NDArray[np.float64],
        elements: npt.NDArray[np.int64],
        coord_sys: str | None = "cartesian",
        boundary_faces: dict[str, npt.NDArray[np.int64]] | None = None,
        axis_names: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.vertices: npt.NDArray[np.float64] = np.asarray(vertices, dtype=float)
        self.elements: npt.NDArray[np.int64] = np.asarray(elements, dtype=int)
        self.dimension: int = self.vertices.shape[1]
        self.coord_sys: str | None = coord_sys

        verts_per_cell = self.elements.shape[1]
        if self.dimension == 2 and verts_per_cell == 4:
            self.element_type: ElementType = ElementType.QUAD
        elif self.dimension == 2 and verts_per_cell == 3:
            self.element_type = ElementType.TRIANGLE
        elif self.dimension == 3 and verts_per_cell == 4:
            self.element_type = ElementType.TETRAHEDRON
        elif self.dimension == 3 and verts_per_cell == 8:
            self.element_type = ElementType.HEXAHEDRON
        else:
            raise pybamm.GeometryError(
                f"Unsupported: {verts_per_cell} vertices per cell in {self.dimension}D"
            )

        self.cell_centroids: npt.NDArray[np.float64]
        self.cell_volumes: npt.NDArray[np.float64]
        self.cell_centroids, self.cell_volumes = self._compute_cell_geometry()
        self.faces: npt.NDArray[np.int64]
        self.face_owner: npt.NDArray[np.int64]
        self.face_neighbor: npt.NDArray[np.int64]
        self.n_internal_faces: int
        (
            self.faces,
            self.face_owner,
            self.face_neighbor,
            self.n_internal_faces,
            self._n_boundary_faces,
        ) = self._build_face_connectivity()
        self._boundary_face_start = self.n_internal_faces
        self.face_centroids: npt.NDArray[np.float64]
        self.face_areas: npt.NDArray[np.float64]
        self.face_normals: npt.NDArray[np.float64]
        self.face_centroids, self.face_areas, self.face_normals = (
            self._compute_face_geometry()
        )

        self.boundary_faces: dict[str, npt.NDArray[np.int64]] = (
            boundary_faces if boundary_faces is not None else {}
        )
        if axis_names is not None:
            if len(axis_names) != self.dimension:
                raise pybamm.GeometryError(
                    f"axis_names {axis_names} do not match the mesh dimension "
                    f"{self.dimension}"
                )
            axis_names = list(axis_names)
        self.axis_names: list[str] | None = axis_names

        self.npts: int = len(self.elements)
        self.npts_lr: int = self.npts
        self.npts_tb: int = 1
        self.internal_boundaries: list[float] = []
        self.interface_data: dict[str, InterfaceData] = {}

    @property
    def resolved_axis_names(self) -> list[str]:
        """:attr:`axis_names`, or ``["x", "z"]`` (2D) / ``["x", "y", "z"]``
        (3D) when they are unknown."""
        if self.axis_names is not None:
            return self.axis_names
        return ["x", "z"] if self.dimension == 2 else ["x", "y", "z"]

    def to_json(self) -> dict[str, Any]:
        """
        Return a JSON-serialisable dict that reconstructs this submesh.

        Boundary faces are stored as the vertex indices of each face rather
        than as face indices, so they survive any change of face numbering.
        Interface data is not stored: it couples two submeshes, and
        :class:`pybamm.Mesh` recomputes it from the boundary faces.

        Returns
        -------
        dict
            The vertices, elements, coordinate system, axis names and boundary
            faces.
        """
        return {
            "vertices": self.vertices.tolist(),
            "elements": self.elements.tolist(),
            "coord_sys": self.coord_sys,
            "axis_names": self.axis_names,
            "boundary_faces": {
                name: self.faces[np.asarray(face_indices, dtype=int)].tolist()
                for name, face_indices in self.boundary_faces.items()
            },
        }

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """
        Reconstruct a submesh from the dict returned by :meth:`to_json`.

        Parameters
        ----------
        snippet : dict
            The serialised submesh.

        Returns
        -------
        UnstructuredSubMesh
            The reconstructed submesh.

        Raises
        ------
        pybamm.GeometryError
            If a stored boundary face is not a face of the reconstructed mesh.
        """
        submesh = cls(
            np.array(snippet["vertices"], dtype=float),
            np.array(snippet["elements"], dtype=int),
            coord_sys=snippet["coord_sys"],
            axis_names=snippet.get("axis_names"),
        )
        face_index = {
            tuple(face): index
            for index, face in enumerate(np.sort(submesh.faces, axis=1).tolist())
        }
        boundary_faces: dict[str, npt.NDArray[np.int64]] = {}
        for name, faces in snippet["boundary_faces"].items():
            keys = [tuple(sorted(face)) for face in faces]
            missing = [key for key in keys if key not in face_index]
            if missing:
                raise pybamm.GeometryError(
                    f"Boundary '{name}' has {len(missing)} face(s) that are not "
                    f"faces of the mesh, e.g. vertices {list(missing[0])}."
                )
            boundary_faces[name] = np.array(
                [face_index[key] for key in keys], dtype=int
            )
        submesh.boundary_faces = boundary_faces
        return submesh

    # ------------------------------------------------------------------
    # Cell geometry
    # ------------------------------------------------------------------

    def _compute_cell_geometry(self):
        """
        Compute each cell's centroid and area (2D) or volume (3D).

        Returns
        -------
        tuple
            ``(cell_centroids, cell_volumes)``, of shapes ``(n_cells, d)`` and
            ``(n_cells,)``.
        """
        # Contiguous (n_cells, d) array per local vertex
        verts = [
            self.vertices[self.elements[:, i]] for i in range(self.elements.shape[1])
        ]
        # Vertex mean is the exact centroid for simplices (triangles, tets);
        # quads and hexes overwrite it with the true area/volume centroid.
        cell_centroids = np.mean(verts, axis=0)

        if self.element_type == ElementType.TRIANGLE:
            v0, v1, v2 = verts
            cross = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (
                v1[:, 1] - v0[:, 1]
            ) * (v2[:, 0] - v0[:, 0])
            cell_volumes = 0.5 * np.abs(cross)
        elif self.element_type == ElementType.QUAD:
            # Shoelace formula for arbitrary simple quadrilaterals
            # Vertices ordered: v0, v1, v2, v3 (counterclockwise or clockwise)
            x = np.column_stack([v[:, 0] for v in verts])  # (n_cells, 4)
            y = np.column_stack([v[:, 1] for v in verts])  # (n_cells, 4)
            # shoelace: sum_i (x_i * y_{i+1} - x_{i+1} * y_i)
            x_next = np.roll(x, -1, axis=1)
            y_next = np.roll(y, -1, axis=1)
            cross = x * y_next - x_next * y
            signed_area = 0.5 * np.sum(cross, axis=1)
            cell_volumes = np.abs(signed_area)
            # Polygon centroid (exact for non-parallelogram quads, where the
            # vertex mean is not)
            cx = np.sum((x + x_next) * cross, axis=1) / (6.0 * signed_area)
            cy = np.sum((y + y_next) * cross, axis=1) / (6.0 * signed_area)
            cell_centroids = np.column_stack([cx, cy])
        elif self.element_type == ElementType.TETRAHEDRON:
            v0, v1, v2, v3 = verts
            d1 = v1 - v0
            d2 = v2 - v0
            d3 = v3 - v0
            det = (
                d1[:, 0] * (d2[:, 1] * d3[:, 2] - d2[:, 2] * d3[:, 1])
                - d1[:, 1] * (d2[:, 0] * d3[:, 2] - d2[:, 2] * d3[:, 0])
                + d1[:, 2] * (d2[:, 0] * d3[:, 1] - d2[:, 1] * d3[:, 0])
            )
            cell_volumes = np.abs(det) / 6.0
        else:
            # Hexahedra: 5-tet split, exact for planar faces; signed sum so an
            # inverted cell cannot cancel into a plausible positive volume
            vol = np.zeros(len(self.elements))
            moment = np.zeros((len(self.elements), 3))
            for tet in self._HEX_TETS:
                p0, p1, p2, p3 = (verts[i] for i in tet)
                tet_vol = _dot(p1 - p0, _cross(p2 - p0, p3 - p0)) / 6.0
                vol += tet_vol
                # Volume-weighted tet centroids: exact for planar-faced hexes
                # such as frusta, where the vertex mean is not
                moment += tet_vol[:, None] * (p0 + p1 + p2 + p3) / 4.0
            cell_volumes = np.abs(vol)
            safe_vol = np.where(vol == 0.0, 1.0, vol)
            nonzero = (vol != 0.0)[:, None]
            cell_centroids = np.where(
                nonzero, moment / safe_vol[:, None], cell_centroids
            )

        return cell_centroids, cell_volumes

    # ------------------------------------------------------------------
    # Face-cell connectivity
    # ------------------------------------------------------------------

    def _build_face_connectivity(self):
        """
        Extract the faces, split them into internal and boundary faces, and return
        each face's owner and neighbour cells.

        Returns
        -------
        tuple
            ``(faces, face_owner, face_neighbor, n_internal_faces,
            n_boundary_faces)``: the face vertex indices, internal faces first; the
            owner cell of every face; the neighbour cell of each internal face; and
            the internal and boundary face counts.
        """
        if self.element_type == ElementType.HEXAHEDRON:
            n_verts_per_face = 4
        else:
            n_verts_per_face = self.dimension

        elems = self.elements

        # Build all faces at once using local face definitions
        if self.element_type == ElementType.QUAD:
            idx = np.arange(4)
            local = np.stack([idx, (idx + 1) % 4], axis=1)  # (4, 2)
        elif self.element_type == ElementType.TRIANGLE:
            local = np.array([[1, 2], [0, 2], [0, 1]])  # skip vertex 0, 1, 2
        elif self.element_type == ElementType.TETRAHEDRON:
            local = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
        else:
            local = np.array(self._HEX_FACES)
        n_fpc = len(local)

        all_faces = elems[:, local].reshape(-1, n_verts_per_face)

        # Canonical keys: sort vertex indices within each face, then group
        # duplicates; shared faces are internal, single faces boundary
        order, counts = _group_rows(np.sort(all_faces, axis=1))

        # A manifold mesh shares each face between at most two cells. A count of
        # three or more means overlapping or non-conforming elements; such faces
        # match neither branch below and would silently vanish, so reject them.
        if (counts > 2).any():
            raise pybamm.GeometryError(
                "Unstructured mesh is non-manifold: at least one face is shared "
                "by more than two cells. Check for overlapping or duplicated "
                "elements in the input mesh."
            )

        # The grouping is stable, so each internal face's two rows are adjacent
        # with the lower-numbered (owner) cell first
        internal_rows = order[counts == 2]
        owner_rows = internal_rows[0::2]
        internal_owner = owner_rows // n_fpc
        internal_neighbor = internal_rows[1::2] // n_fpc
        internal_face_verts = all_faces[owner_rows]

        # Boundary faces keep their original (cell-major) order
        boundary_rows = np.sort(order[counts == 1])
        bnd_face_verts = all_faces[boundary_rows]
        bnd_owners = boundary_rows // n_fpc

        n_internal = len(internal_owner)
        n_boundary = len(bnd_owners)

        faces = np.concatenate([internal_face_verts, bnd_face_verts], axis=0)
        return (
            faces,
            np.concatenate([internal_owner, bnd_owners]),
            internal_neighbor,
            n_internal,
            n_boundary,
        )

    # Standard hex vertex ordering:
    #   0=(i,j,k)   1=(i+1,j,k)   2=(i+1,j+1,k)   3=(i,j+1,k)
    #   4=(i,j,k+1) 5=(i+1,j,k+1) 6=(i+1,j+1,k+1) 7=(i,j+1,k+1)
    _HEX_FACES = [
        (0, 3, 7, 4),  # x- (left)
        (1, 2, 6, 5),  # x+ (right)
        (0, 1, 5, 4),  # y- (front)
        (3, 2, 6, 7),  # y+ (back)
        (0, 1, 2, 3),  # z- (bottom)
        (4, 5, 6, 7),  # z+ (top)
    ]

    # 5-tet split for volume/centroid computation, each tet ordered so its
    # signed volume is positive for a right-handed hex
    _HEX_TETS = np.array(
        [(0, 1, 2, 5), (0, 2, 3, 7), (0, 5, 7, 4), (2, 7, 5, 6), (0, 5, 2, 7)]
    )

    # ------------------------------------------------------------------
    # Face geometry
    # ------------------------------------------------------------------

    def _compute_face_geometry(self):
        """
        Compute each face's centroid, length (2D) or area (3D), and unit normal
        pointing out of its owner cell.

        Returns
        -------
        tuple
            ``(face_centroids, face_areas, face_normals)``, of shapes
            ``(n_faces, d)``, ``(n_faces,)`` and ``(n_faces, d)``.
        """
        # Contiguous (n_faces, d) array per local vertex
        face_verts = [
            self.vertices[self.faces[:, i]] for i in range(self.faces.shape[1])
        ]
        face_centroids = np.mean(face_verts, axis=0)

        if self.dimension == 2:
            v0, v1 = face_verts
            edge = v1 - v0
            face_areas = np.linalg.norm(edge, axis=1)
            normals = np.column_stack([edge[:, 1], -edge[:, 0]])
        elif self.element_type == ElementType.HEXAHEDRON:
            # Face = quad: 4 vertices. Area via cross product of diagonals.
            v0, v1, v2, v3 = face_verts

            # Quad areas, normals, and the 5-tet cell volumes are only
            # well-defined when all four vertices of a face are coplanar,
            # so warped (non-planar) faces are rejected outright.
            warp, degenerate = _quad_face_warp(v0, v1, v2, v3)
            if degenerate.any():
                raise pybamm.GeometryError(
                    f"{int(degenerate.sum())} hexahedral face(s) are "
                    "degenerate (zero area), e.g. from repeated hexahedron "
                    "nodes. Fix the mesh, or use tetrahedra."
                )
            warped = warp > _HEX_FACE_PLANARITY_TOLERANCE
            if warped.any():
                raise pybamm.GeometryError(
                    f"{int(warped.sum())} hexahedral face(s) are non-planar "
                    f"(warped; worst relative deviation {warp.max():.3g}, "
                    f"tolerance {_HEX_FACE_PLANARITY_TOLERANCE:.0e}). Volumes "
                    "and face fluxes are ill-defined on warped hexahedra. Fix "
                    "the mesh, or use tetrahedra."
                )

            diag1 = v2 - v0
            diag2 = v3 - v1
            cross = _cross(diag1, diag2)
            face_areas = 0.5 * np.sqrt(_dot(cross, cross))
            normals = cross

            # Area-weighted centroid over the (0,1,2)/(0,2,3) triangle split:
            # exact for planar non-parallelogram quads (e.g. trapezoids),
            # where the vertex mean is not. Signed areas taken along the face
            # normal keep non-convex planar quads exact too.
            plane_normal = _cross(v1 - v0, v2 - v0)
            plane_norm = np.sqrt(_dot(plane_normal, plane_normal))
            safe_norm = np.where(plane_norm < 1e-30, 1.0, plane_norm)
            n_hat = plane_normal / safe_norm[:, None]
            area1 = 0.5 * _dot(plane_normal, n_hat)
            area2 = 0.5 * _dot(_cross(v2 - v0, v3 - v0), n_hat)
            total = area1 + area2
            safe_total = np.where(np.abs(total) < 1e-30, 1.0, total)
            weighted = (
                area1[:, None] * (v0 + v1 + v2) + area2[:, None] * (v0 + v2 + v3)
            ) / (3.0 * safe_total[:, None])
            nonzero = np.abs(total) >= 1e-30
            face_centroids[nonzero] = weighted[nonzero]
        else:
            # Face = triangle: 3 vertices
            v0, v1, v2 = face_verts
            cross = np.cross(v1 - v0, v2 - v0)
            face_areas = 0.5 * np.linalg.norm(cross, axis=1)
            normals = cross

        # Normalize
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        norms = np.where(norms < 1e-30, 1.0, norms)
        normals = normals / norms

        # Orient outward from owner cell: if the normal points from the
        # owner centroid toward the face centroid, keep it; otherwise flip.
        owner_centroids = self.cell_centroids[self.face_owner]
        to_face = face_centroids - owner_centroids
        dot = np.sum(normals * to_face, axis=1)
        flip = dot < 0
        normals[flip] *= -1

        return face_centroids, face_areas, normals

    # ------------------------------------------------------------------
    # Boundary identification
    # ------------------------------------------------------------------

    def detect_box_boundaries(self) -> None:
        """Tag boundary faces of an axis-aligned box by outward normal.

        Assigns ``left``/``right`` (x), ``front``/``back`` (y, 3D only),
        and ``bottom``/``top`` (z) by each exterior face's dominant normal
        direction, overwriting ``boundary_faces``. Only meaningful for
        axis-aligned box domains (each face genuinely normal to one axis);
        on curved geometry the buckets are not surfaces. The built-in
        generator calls this on its output; meshes from files should carry
        their own boundary names instead.
        """
        bnd_start = self._boundary_face_start
        bnd_centroids = self.face_centroids[bnd_start:]

        if len(bnd_centroids) == 0:
            self.boundary_faces = {}
            return

        # Classify every external face by its outward normal direction so all
        # protrusions (e.g., tabs) get assigned a BC bucket.
        bnd_normals = self.face_normals[bnd_start:]
        n_bnd = len(bnd_normals)

        # A zero-area face has no normal direction and would land in an
        # arbitrary bucket; surface it instead.
        if np.any(self.face_areas[bnd_start:] < 1e-30):
            raise pybamm.GeometryError(
                "Mesh has degenerate (zero-area) boundary faces; boundary "
                "detection cannot classify them."
            )

        axis = np.argmax(np.abs(bnd_normals), axis=1)
        positive = (bnd_normals[np.arange(n_bnd), axis] >= 0).astype(int)
        if self.dimension == 3:
            names = ["left", "right", "front", "back", "bottom", "top"]
            slot = axis * 2 + positive
        else:
            names = ["left", "right", "bottom", "top"]
            slot = np.where(axis == 0, positive, 2 + positive)

        self.boundary_faces = {}
        for k, name in enumerate(names):
            indices = np.nonzero(slot == k)[0] + bnd_start
            if len(indices) > 0:
                self.boundary_faces[name] = indices

    # ------------------------------------------------------------------
    # Combining domains
    # ------------------------------------------------------------------

    @classmethod
    def combine(cls, submeshes: list[Self]) -> Self:
        """
        Weld a list of :class:`UnstructuredSubMesh` objects into one mesh.

        Coincident boundary nodes at domain interfaces are merged so that
        face connectivity spans across domains.

        Parameters
        ----------
        submeshes : list of UnstructuredSubMesh
            The submeshes to combine, in order.

        Returns
        -------
        UnstructuredSubMesh
            A single mesh covering the union of the input domains.
        """
        from scipy.spatial import cKDTree

        element_types = {sm.element_type for sm in submeshes}
        if len(element_types) > 1:
            raise pybamm.GeometryError(
                f"Cannot combine unstructured submeshes of different element "
                f"types: {sorted(t.value for t in element_types)}. All domains "
                f"must use the same element type."
            )
        axis_names = {
            tuple(sm.axis_names) for sm in submeshes if sm.axis_names is not None
        }
        # welding by coincident coordinates would join different places
        if len(axis_names) > 1:
            raise pybamm.GeometryError(
                "Cannot combine unstructured submeshes with different axis "
                f"names: {sorted(axis_names)}."
            )

        # Weld coincident nodes across submeshes regardless of which face tag
        # they belong to, so that interfaces of arbitrary topology (star, tree,
        # graph) become internal faces and TPFA handles cross-region flux
        # without internal Neumann book-keeping.
        tol = _geometric_tolerance(submeshes)
        combined_nodes = np.asarray(submeshes[0].vertices, dtype=float)
        global_maps = [np.arange(len(combined_nodes))]

        for sm in submeshes[1:]:
            d, j = cKDTree(combined_nodes).query(sm.vertices)
            new = d >= tol
            global_maps.append(
                np.where(new, np.cumsum(new) - 1 + len(combined_nodes), j)
            )
            combined_nodes = np.vstack([combined_nodes, sm.vertices[new]])

        combined_elements = np.concatenate(
            [gm[sm.elements] for gm, sm in zip(global_maps, submeshes, strict=True)],
            axis=0,
        )
        combined = cls(
            combined_nodes,
            combined_elements,
            coord_sys=submeshes[0].coord_sys,
            axis_names=list(axis_names.pop()) if axis_names else None,
        )

        # The combined mesh starts with no tags: every tag is propagated from
        # the input submeshes by matching boundary face centroids. Faces that
        # welding turned internal (interface faces) match no combined boundary
        # face and drop out naturally.
        tag_centroids = {}  # tag -> list of centroid arrays
        for sm in submeshes:
            for tag, face_indices in sm.boundary_faces.items():
                tag_centroids.setdefault(tag, []).append(
                    sm.face_centroids[face_indices]
                )

        if tag_centroids:
            bnd_start = combined._boundary_face_start
            bnd_centroids = combined.face_centroids[bnd_start:]
            if len(bnd_centroids) > 0:
                tree = cKDTree(bnd_centroids)
                # Welding may move nodes (and so centroids) by up to the weld
                # tolerance, so tag matching must never be tighter than it
                match_tol = tol
                for tag, centroid_list in tag_centroids.items():
                    all_src = np.concatenate(centroid_list, axis=0)
                    dists, idxs = tree.query(all_src)
                    matched = idxs[dists < match_tol]
                    if len(matched) > 0:
                        combined.boundary_faces[tag] = np.unique(matched) + bnd_start

        # Welding only produces internal faces where interface nodes coincide.
        # If a region shares no interface with the rest (mismatched transverse
        # grids, wrong units, or a non-conforming input mesh) it stays a
        # separate connected component and no flux can cross into it, which
        # otherwise solves silently to a wrong answer. Reuse the integer face
        # connectivity (no distance tolerance) to require a single component.
        if len(submeshes) > 1 and combined.npts > 1:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import connected_components

            n_int = combined._boundary_face_start
            rows = np.concatenate([combined.face_owner[:n_int], combined.face_neighbor])
            cols = np.concatenate([combined.face_neighbor, combined.face_owner[:n_int]])
            adjacency = csr_matrix(
                (np.ones(len(rows)), (rows, cols)),
                shape=(combined.npts, combined.npts),
            )
            n_components, _ = connected_components(adjacency, directed=False)
            if n_components > 1:
                raise pybamm.GeometryError(
                    f"Combined unstructured mesh has {n_components} disconnected "
                    f"regions: welding produced no interface between some domains, "
                    f"so no flux could cross and the solve would be silently wrong. "
                    f"Adjacent domains must share a conforming interface — matching "
                    f"transverse grids and coordinate units, or a fragmented "
                    f"(node-shared) mesh from the mesh generator."
                )

        return combined

    def optimize_ordering(self) -> None:
        """Reorder cells using Reverse Cuthill-McKee to reduce Jacobian bandwidth.

        Permutes all cell-indexed arrays (elements, centroids, volumes,
        face_owner, face_neighbor, interface_data) so that adjacent cells
        have nearby indices, minimising the bandwidth of the FVM
        connectivity matrix.
        """
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import reverse_cuthill_mckee

        n = self.npts
        if n <= 1:
            return

        n_int = self._boundary_face_start
        owners = self.face_owner[:n_int]
        neighbors = self.face_neighbor

        rows = np.concatenate([owners, neighbors])
        cols = np.concatenate([neighbors, owners])
        data = np.ones(len(rows), dtype=np.float64)
        adj = csr_matrix((data, (rows, cols)), shape=(n, n))

        perm = reverse_cuthill_mckee(adj)
        inv_perm = np.empty(n, dtype=int)
        inv_perm[perm] = np.arange(n)

        self.elements = self.elements[perm]
        self.cell_centroids = self.cell_centroids[perm]
        self.cell_volumes = self.cell_volumes[perm]

        self.face_owner = inv_perm[self.face_owner]
        self.face_neighbor = inv_perm[self.face_neighbor]

        # In interface_data, "left_cells" indexes this mesh and "right_cells"
        # indexes the neighbour, so only the former is permuted. The neighbour
        # holds a mirrored view of the same pairing and is updated with it.
        for data_dict in self.interface_data.values():
            permuted = inv_perm[data_dict["left_cells"]]
            data_dict["left_cells"] = permuted
            other = data_dict.get("other_mesh")
            if other is None:
                continue
            for mirror in other.interface_data.values():
                if mirror.get("other_mesh") is self:
                    mirror["right_cells"] = permuted

    def contains_points(
        self, query_pts: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.bool_] | None:
        """Boolean mask of ``query_pts`` lying inside the domain.

        In 2D the boundary loops are cached on the mesh and containment uses
        the even-odd rule, so holes are excluded, disconnected components
        kept, and on-boundary points count as inside.  In 3D this is
        :meth:`contains_points_3d`.  Returns ``None`` for a 2D mesh without
        boundary edges.
        """
        query_pts = np.ascontiguousarray(query_pts, dtype=np.float64)
        # plotting asks about the same display grid every frame: remember the mask
        cache = self.__dict__.setdefault("_contains_points_cache", {})
        cache_key = (
            query_pts.shape,
            hashlib.sha1(query_pts.tobytes(), usedforsecurity=False).digest(),
        )
        if cache_key in cache:
            return cache[cache_key].copy()

        if self.dimension == 3:
            inside = self.contains_points_3d(query_pts)
        else:
            if self._cached_boundary_loops is None:
                self._cached_boundary_loops = self.boundary_loops()
            loops = self._cached_boundary_loops
            if loops is None or len(loops) == 0:
                return None
            radius = 1e-9 * max(
                np.ptp(self.vertices, axis=0).max(), np.finfo(float).tiny
            )
            containment_count = np.zeros(len(query_pts), dtype=int)
            for path in loops:
                containment_count += path.contains_points(
                    query_pts[:, :2], radius=radius
                ).astype(int)
            inside = (containment_count % 2) == 1

        if len(cache) >= _CONTAINS_POINTS_CACHE_SIZE:
            del cache[next(iter(cache))]
        cache[cache_key] = inside.copy()
        return inside

    def boundary_loops(self) -> list[Path] | None:
        """Return boundary loops as a list of ``matplotlib.path.Path`` (2D only).

        Walks boundary edges to extract one or more closed loops.  The first
        path is the outer boundary (largest area); subsequent paths are holes.
        Use this to test containment: a point is in the domain if it is inside
        the outer loop and outside all hole loops.
        """
        if self.dimension != 2:
            return None

        from matplotlib.path import Path

        bnd_start = self._boundary_face_start
        bnd_edges = self.faces[bnd_start:]
        if len(bnd_edges) == 0:
            return None

        adj: dict[int, list[tuple[int, int]]] = {}
        for i, edge in enumerate(bnd_edges):
            v0, v1 = int(edge[0]), int(edge[1])
            adj.setdefault(v0, []).append((i, v1))
            adj.setdefault(v1, []).append((i, v0))

        visited: set[int] = set()
        loops: list[list[int]] = []

        for start_edge_idx in range(len(bnd_edges)):
            if start_edge_idx in visited:
                continue
            start_v = int(bnd_edges[start_edge_idx][0])
            loop = [start_v]
            current = start_v
            while True:
                found = False
                for edge_idx, next_v in adj[current]:
                    if edge_idx not in visited:
                        visited.add(edge_idx)
                        loop.append(next_v)
                        current = next_v
                        found = True
                        break
                if not found:
                    break
            loops.append(loop)

        def signed_area(pts: npt.NDArray[np.float64]) -> np.float64:
            x, y = pts[:, 0], pts[:, 1]
            return 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])

        loop_data = []
        for loop in loops:
            pts = self.vertices[loop]
            sa = signed_area(pts)
            loop_data.append((abs(sa), pts))

        loop_data.sort(key=lambda t: t[0], reverse=True)

        paths = []
        for pts in (ld[1] for ld in loop_data):
            codes = [Path.LINETO] * len(pts)
            codes[0] = Path.MOVETO
            codes[-1] = Path.CLOSEPOLY
            paths.append(Path(pts, codes))
        return paths

    def contains_points_3d(
        self, query_pts: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.bool_]:
        """Test whether 3D points lie inside the mesh domain.

        Uses the generalized winding number (Van Oosterom--Strackee signed
        solid angle sum over all boundary triangles).  Points inside the
        domain or on its surface return ``True``; points outside or inside
        internal cavities return ``False``.  The boundary is inflated by
        ``1e-9`` of the mesh span, so points that close outside it also count
        as inside.
        """
        query_pts = np.asarray(query_pts, dtype=np.float64)
        bnd_start = self._boundary_face_start
        bnd_fv = self.faces[bnd_start:]
        bnd_normals = self.face_normals[bnd_start:]
        n_vpf = bnd_fv.shape[1]

        if n_vpf == 3:
            tri_idx = bnd_fv
            tri_normals = bnd_normals
        elif n_vpf == 4:
            tri_idx = np.concatenate(
                [bnd_fv[:, [0, 1, 2]], bnd_fv[:, [0, 2, 3]]], axis=0
            )
            tri_normals = np.concatenate([bnd_normals, bnd_normals], axis=0)
        else:
            raise pybamm.GeometryError(
                f"contains_points_3d: unsupported face with {n_vpf} vertices"
            )

        vertices = self.vertices
        # Ensure consistent CCW orientation from outside (matching outward normals)
        cross = np.cross(
            vertices[tri_idx[:, 1]] - vertices[tri_idx[:, 0]],
            vertices[tri_idx[:, 2]] - vertices[tri_idx[:, 0]],
        )
        flip = np.sum(cross * tri_normals, axis=1) < 0
        tri_idx = tri_idx.copy()
        tri_idx[flip, 1], tri_idx[flip, 2] = tri_idx[flip, 2], tri_idx[flip, 1]

        # move each boundary vertex outward along its mean face normal; the
        # surface stays closed, so the winding number stays exactly 0 or 4*pi
        unit_normals = tri_normals / np.linalg.norm(tri_normals, axis=1)[:, None]
        vertex_normals = np.zeros_like(vertices)
        np.add.at(vertex_normals, tri_idx.ravel(), np.repeat(unit_normals, 3, axis=0))
        lengths = np.linalg.norm(vertex_normals, axis=1)
        vertex_normals[lengths > 0] /= lengths[lengths > 0, None]
        span = np.ptp(vertices, axis=0).max()
        vertices = vertices + _CONTAINS_POINTS_INFLATION * span * vertex_normals

        v0 = vertices[tri_idx[:, 0]]
        v1_fixed = vertices[tri_idx[:, 1]]
        v2_fixed = vertices[tri_idx[:, 2]]

        n_query = len(query_pts)
        winding = np.zeros(n_query)

        # vectorise over (points x triangles) in chunks so the temporaries stay
        # bounded however many points are asked about
        chunk = max(1, _CONTAINS_POINTS_CHUNK_PAIRS // max(len(v0), 1))
        for start in range(0, n_query, chunk):
            q = query_pts[start : start + chunk, np.newaxis, :]
            a = v0[np.newaxis] - q
            b = v1_fixed[np.newaxis] - q
            c = v2_fixed[np.newaxis] - q

            an = np.linalg.norm(a, axis=2)
            bn = np.linalg.norm(b, axis=2)
            cn = np.linalg.norm(c, axis=2)

            num = np.einsum("ijk,ijk->ij", a, np.cross(b, c))
            den = (
                an * bn * cn
                + np.einsum("ijk,ijk->ij", a, b) * cn
                + np.einsum("ijk,ijk->ij", a, c) * bn
                + np.einsum("ijk,ijk->ij", b, c) * an
            )

            winding[start : start + chunk] = 2.0 * np.arctan2(num, den).sum(axis=1)

        # exterior points sum to 0 and interior ones (surface included) to 4*pi
        return winding > 2.0 * np.pi


# ======================================================================
# Mesh generators
# ======================================================================


class UnstructuredMeshGenerator(MeshGenerator):
    """
    Built-in generator that creates meshes from structured grids.

    * **2D**: rectangular domain meshed as quads, or triangulated by
      splitting each quad into 2 triangles.
    * **3D**: rectangular prism meshed as hexahedra, or split into 6
      tetrahedra per hex (Kuhn decomposition).

    On box domains, hexahedra (the 3D default) are preferred for real
    simulations: same resolution with 6x fewer cells and ideal face
    orthogonality. The simplex element types chiefly exercise the same
    code paths as user-supplied (e.g. gmsh) meshes without needing a
    mesh file, which is useful for testing and validation.

    Parameters
    ----------
    coord_sys : str, optional
        Coordinate system, default ``"cartesian"``.
    element_type : str, optional
        ``"quad"`` or ``"triangle"`` in 2D; ``"hexahedron"`` or
        ``"tetrahedron"`` in 3D. If ``None``, defaults to ``"triangle"``
        in 2D and ``"hexahedron"`` in 3D.
    """

    def __init__(
        self, coord_sys: str = "cartesian", element_type: str | None = None
    ) -> None:
        super().__init__(UnstructuredSubMesh)
        self.coord_sys: str = coord_sys
        self._element_type = element_type

    def __call__(
        self,
        lims: DomainGeometry,
        npts: SubMeshPointCounts,
    ) -> UnstructuredSubMesh:
        spatial_vars, spatial_lims = self._parse_lims(lims)
        if not isinstance(npts, Mapping):
            raise pybamm.GeometryError(
                "UnstructuredMeshGenerator needs a number of cells for each spatial variable"
            )
        counts: dict[str, int] = {}
        for var in spatial_vars:
            count = npts.get(var.name)
            if count is None:
                raise pybamm.GeometryError(
                    f"UnstructuredMeshGenerator needs a number of cells for "
                    f"'{var.name}', got None. 3D pouch models now default to "
                    "finite volumes; to use scikit-fem instead, set "
                    "ScikitFemGenerator3D and ScikitFiniteElement3D() for 'cell'."
                )
            counts[var.name] = count
        raw_tabs = lims.get("tabs")
        tabs = None if raw_tabs is None else numeric_tabs(raw_tabs)
        dim = len(spatial_vars)
        if dim == 2:
            return self._generate_2d(spatial_vars, spatial_lims, counts, tabs)
        elif dim == 3:
            return self._generate_3d(spatial_vars, spatial_lims, counts)
        else:
            raise pybamm.GeometryError(
                f"UnstructuredMeshGenerator supports 2D and 3D, got {dim} spatial variables"
            )

    def __repr__(self) -> str:
        return "Generator for UnstructuredSubMesh"

    def generator_params(self) -> dict[str, Any]:
        """
        Return the constructor arguments that rebuild this generator.

        Returns
        -------
        dict
            The coordinate system and element type.
        """
        return {"coord_sys": self.coord_sys, "element_type": self._element_type}

    # ------------------------------------------------------------------

    @staticmethod
    def _parse_lims(
        lims: DomainGeometry,
    ) -> tuple[list[pybamm.SpatialVariable], list[dict[str, GeometryLimit]]]:
        spatial_vars: list[pybamm.SpatialVariable] = []
        spatial_lims: list[dict[str, GeometryLimit]] = []
        for var, var_lims in lims.items():
            if var == "tabs":
                continue
            if isinstance(var, str):
                var = getattr(pybamm.standard_spatial_vars, var)
            spatial_vars.append(var)
            spatial_lims.append(spatial_limits(var, var_lims))
        return spatial_vars, spatial_lims

    # ------------------------------------------------------------------
    # 2D
    # ------------------------------------------------------------------

    def _generate_2d(
        self,
        spatial_vars: list[pybamm.SpatialVariable],
        spatial_lims: list[dict[str, GeometryLimit]],
        npts: dict[str, int],
        tabs: dict[str, dict[str, float]] | None = None,
    ) -> pybamm.UnstructuredSubMesh:
        var_x, var_z = spatial_vars
        lim_x, lim_z = spatial_lims
        nx = npts[var_x.name]
        nz = npts[var_z.name]

        x_edges = np.linspace(lim_x["min"], lim_x["max"], nx + 1)
        z_edges = np.linspace(lim_z["min"], lim_z["max"], nz + 1)
        located_tabs: list[_LocatedTab] = []
        if tabs:
            # tab ends become cell edges, so the mesh can have more cells than npts
            located_tabs = _locate_tabs(tabs, spatial_vars, [x_edges, z_edges])
            x_edges = _snap_edges(
                x_edges, [t.ends for t in located_tabs if t.along == 0]
            )
            z_edges = _snap_edges(
                z_edges, [t.ends for t in located_tabs if t.along == 1]
            )

        etype = self._element_type or ElementType.TRIANGLE
        if etype == ElementType.QUAD:
            nodes, elements = _make_quad_grid(x_edges, z_edges)
        elif etype == ElementType.TRIANGLE:
            nodes, elements = _quad_to_tri(x_edges, z_edges)
        else:
            raise pybamm.GeometryError(f"Unsupported 2D element_type: {etype!r}")
        submesh = UnstructuredSubMesh(
            nodes,
            elements,
            coord_sys=self.coord_sys,
            axis_names=_axis_names(spatial_vars),
        )
        # The generator's output is an axis-aligned box by construction
        submesh.detect_box_boundaries()
        if located_tabs:
            _tag_tabs(submesh, located_tabs)
        return submesh

    # ------------------------------------------------------------------
    # 3D
    # ------------------------------------------------------------------

    def _generate_3d(
        self,
        spatial_vars: list[pybamm.SpatialVariable],
        spatial_lims: list[dict[str, GeometryLimit]],
        npts: dict[str, int],
    ) -> pybamm.UnstructuredSubMesh:
        var_x, var_y, var_z = spatial_vars
        lim_x, lim_y, lim_z = spatial_lims
        nx = npts[var_x.name]
        ny = npts[var_y.name]
        nz = npts[var_z.name]

        x_edges = np.linspace(lim_x["min"], lim_x["max"], nx + 1)
        y_edges = np.linspace(lim_y["min"], lim_y["max"], ny + 1)
        z_edges = np.linspace(lim_z["min"], lim_z["max"], nz + 1)

        etype = self._element_type or ElementType.HEXAHEDRON
        if etype == ElementType.HEXAHEDRON:
            nodes, elements = _hex_grid(x_edges, y_edges, z_edges)
        elif etype == ElementType.TETRAHEDRON:
            nodes, elements = _hex_to_tet(x_edges, y_edges, z_edges)
        else:
            raise pybamm.GeometryError(f"Unsupported 3D element_type: {etype!r}")
        submesh = UnstructuredSubMesh(
            nodes,
            elements,
            coord_sys=self.coord_sys,
            axis_names=_axis_names(spatial_vars),
        )
        # The generator's output is an axis-aligned box by construction
        submesh.detect_box_boundaries()
        return submesh


class UserSuppliedUnstructuredMesh(MeshGenerator):
    """
    Load an unstructured mesh from an external file via *meshio*.

    Supported cells are tetrahedra or hexahedra (3D, not mixed) and
    triangles or quadrilaterals (2D); hexahedra must have planar faces.
    Adjacent domains must share their interface nodes (in gmsh, fragment the
    parts with ``BooleanFragments``), or combining them raises a
    :class:`pybamm.GeometryError`; warped hexahedra raise it on loading.

    Parameters
    ----------
    filepath : str
        Path to the mesh file (GMSH ``.msh``, VTK ``.vtu``, etc.).
    subdomain_mapping : dict[str, int] or None
        Maps PyBaMM domain name to physical group / cell-data tag.
    boundary_mapping : dict[str, int] or None
        Maps boundary name to physical group / facet tag. Facets are triangles
        for tetrahedral meshes, quadrilaterals for hexahedral meshes and lines
        in 2D.
    coord_sys : str, optional
        Coordinate system, default ``"cartesian"``.
    merge_tolerance : float or None, optional
        Absolute length (in the mesh file's units) below which coincident
        nodes across cell blocks are welded, by quantising coordinates to
        a grid of this spacing. Default ``1e-12``; pass ``None`` or ``0``
        to disable welding.
    """

    def __init__(
        self,
        filepath: str,
        subdomain_mapping: dict[str, int] | None = None,
        boundary_mapping: dict[str, int] | None = None,
        coord_sys: str = "cartesian",
        merge_tolerance: float | None = 1e-12,
    ) -> None:
        super().__init__(UnstructuredSubMesh)
        self.filepath: str = filepath
        self.subdomain_mapping: dict[str, int] = subdomain_mapping or {}
        self.boundary_mapping: dict[str, int] = boundary_mapping or {}
        self.coord_sys: str = coord_sys
        self.merge_tolerance: float | None = merge_tolerance
        # meshio objects are untyped, so the cached mesh is Any
        self._cached_mesh: Any = None
        self._cached_cells: tuple[npt.NDArray[np.int64], ElementType] | None = None
        self._cached_cells_source: Any = None

    def generator_params(self) -> dict[str, Any]:
        """
        Refuse to serialise: the mesh lives in an external file.

        Raises
        ------
        pybamm.SerialisationError
            Always, since a saved file path need not exist where it is loaded.
        """
        raise pybamm.SerialisationError(
            f"{type(self).__name__} reads its mesh from '{self.filepath}', which is not "
            "stored with the serialised model, so it cannot be serialised. Build "
            "each domain's UnstructuredSubMesh and pass it in submesh_types instead."
        )

    def __call__(
        self,
        lims: DomainGeometry,
        npts: SubMeshPointCounts,
    ) -> UnstructuredSubMesh:
        meshio = pybamm.import_optional_dependency("meshio")

        if self._cached_mesh is None:
            self._cached_mesh = meshio.read(self.filepath)

        mesh = self._cached_mesh
        nodes = mesh.points

        # Determine which domain is being requested from the lims keys
        domain_name = self._domain_name_from_lims(lims)

        # Extract (and validate) supported cells once per loaded mesh
        cached_cells = self._cached_cells
        if cached_cells is None or self._cached_cells_source is not mesh:
            cached_cells = self._extract_supported_cells(mesh)
            self._cached_cells = cached_cells
            self._cached_cells_source = mesh
        cells, cell_type = cached_cells

        if domain_name and domain_name in self.subdomain_mapping:
            tag_value = self.subdomain_mapping[domain_name]
            cell_mask = self._get_cell_mask(mesh, cell_type, tag_value)
            elements = cells[cell_mask]
        else:
            elements = cells

        # Weld coincident nodes across cell blocks so touching regions
        # (e.g. body-tab interfaces) are thermally connected.
        welded_index: npt.NDArray[np.int64] | None = None
        if self.merge_tolerance is not None and self.merge_tolerance > 0:
            scale = 1.0 / self.merge_tolerance
            quantized = np.round(nodes * scale).astype(np.int64)
            _, unique_idx, inverse = np.unique(
                quantized, axis=0, return_index=True, return_inverse=True
            )
            # numpy 2.0.0 returns inverse with shape (n, 1); 2.0.1+ (n,)
            welded_index = inverse.reshape(-1)
            nodes = nodes[unique_idx]
            elements = welded_index[elements]

        # Re-index nodes to compact numbering
        unique_nodes = np.unique(elements)
        node_map = np.full(nodes.shape[0], -1, dtype=int)
        node_map[unique_nodes] = np.arange(len(unique_nodes))
        compact_nodes = nodes[unique_nodes]
        compact_elements = node_map[elements]

        # Trim to 2D if all z-coordinates are zero
        if compact_nodes.shape[1] == 3 and np.allclose(compact_nodes[:, 2], 0):
            compact_nodes = compact_nodes[:, :2]

        spatial_vars, _ = UnstructuredMeshGenerator._parse_lims(lims)
        submesh = UnstructuredSubMesh(
            compact_nodes,
            compact_elements,
            coord_sys=self.coord_sys,
            # lims that don't name every column leave the plane unknown
            axis_names=_axis_names(spatial_vars)
            if len(spatial_vars) == compact_nodes.shape[1]
            else None,
        )

        if self.boundary_mapping:
            facet_type = {
                ElementType.TETRAHEDRON: "triangle",
                ElementType.HEXAHEDRON: "quad",
            }.get(cell_type, "line")
            facets, facet_tags = _extract_tagged_facets(mesh, facet_type)
            if facets is None:
                pybamm.logger.warning(
                    f"boundary_mapping given but no tagged '{facet_type}' "
                    f"facets found in {self.filepath}; no boundary tags set"
                )
            else:
                if welded_index is not None:
                    facets = welded_index[facets]
                facets = node_map[facets]
                # Facets of other subdomains reference nodes outside this
                # submesh and cannot match
                in_domain = (facets >= 0).all(axis=1)
                for name, tag in self.boundary_mapping.items():
                    matched = _match_facets_to_boundary_faces(
                        facets[in_domain & (facet_tags == tag)], submesh
                    )
                    if len(matched) > 0:
                        submesh.boundary_faces[name] = matched
                    else:
                        pybamm.logger.warning(
                            f"boundary_mapping entry {name!r} (tag {tag}) "
                            f"matched no boundary faces of this submesh"
                        )

        return submesh

    def __repr__(self) -> str:
        return f"UserSuppliedUnstructuredMesh({self.filepath})"

    @staticmethod
    def _domain_name_from_lims(
        lims: DomainGeometry,
    ) -> str | None:
        for var in lims:
            if var == "tabs":
                continue
            if isinstance(var, str):
                name = var
            else:
                name = var.name
            for prefix in ("x_n", "x_s", "x_p"):
                if name.startswith(prefix):
                    domain_map = {
                        "x_n": "negative electrode",
                        "x_s": "separator",
                        "x_p": "positive electrode",
                    }
                    return domain_map.get(prefix)
        return None

    @staticmethod
    def _extract_supported_cells(
        mesh: Any,
    ) -> tuple[npt.NDArray[np.int64], ElementType]:
        # Any other volume cell (wedge, pyramid, polyhedron, higher-order)
        # would otherwise be dropped silently, leaving holes in the mesh
        volume_types = sorted(
            {block.type for block in mesh.cells if _is_volume_cell_type(block.type)}
        )
        if len(volume_types) > 1:
            raise pybamm.GeometryError(
                f"Mesh file mixes volume cell types {volume_types}; "
                "mixed-element meshes are not supported. Mesh every region "
                "with one element type (first-order tetra or hexahedron)."
            )
        if volume_types and volume_types[0] not in (
            ElementType.TETRAHEDRON.meshio_name,
            ElementType.HEXAHEDRON.meshio_name,
        ):
            raise pybamm.GeometryError(
                f"Unsupported volume cell type {volume_types[0]!r} in mesh "
                "file; only first-order tetra and hexahedron cells are "
                "supported in 3D."
            )
        # Prefer 3D cells when present, otherwise fall back to 2D (in a 3D
        # file, triangles and quads are boundary facets).
        for cell_type in (
            ElementType.TETRAHEDRON,
            ElementType.HEXAHEDRON,
            ElementType.TRIANGLE,
            ElementType.QUAD,
        ):
            blocks = [
                block.data
                for block in mesh.cells
                if block.type == cell_type.meshio_name
            ]
            if blocks:
                cells = np.concatenate(blocks, axis=0)
                if cell_type == ElementType.HEXAHEDRON:
                    _check_hexahedra_planar(mesh.points, cells)
                return cells, cell_type
        raise pybamm.GeometryError(
            "No supported cells found in mesh file (expected "
            "tetra/hexahedron/triangle/quad)"
        )

    @staticmethod
    def _get_cell_mask(
        mesh: Any, cell_type: ElementType, tag_value: int
    ) -> npt.NDArray[np.bool_]:
        for data_list in mesh.cell_data.values():
            matching = [
                data
                for block, data in zip(mesh.cells, data_list, strict=False)
                if block.type == cell_type.meshio_name
            ]
            if matching:
                if len(matching) == 1:
                    return matching[0] == tag_value
                return np.concatenate(matching, axis=0) == tag_value
        raise pybamm.GeometryError(
            f"Could not find cell data tag {tag_value} for cell type '{cell_type}'"
        )


# ======================================================================
# Tagged-region mesh generator
# ======================================================================


class TaggedSubMeshGenerator(MeshGenerator):
    """
    Build an :class:`UnstructuredSubMesh` from cells of a single Gmsh
    physical group in a ``.msh`` file.

    Use one instance per region in a multi-domain pybamm model — the
    region name doubles as the pybamm domain name. Compare to
    :class:`UserSuppliedUnstructuredMesh`, which routes multiple regions
    through one generator by introspecting ``lims``; ``TaggedSubMeshGenerator``
    is simpler when the model already supplies one mesh generator per
    domain.

    Regions that share an interface must be conforming across it (the shared
    surface meshed once, so both regions reference the same interface nodes),
    or combining the domains raises a :class:`pybamm.GeometryError`. Fragment
    the geometry in gmsh (``BooleanFragments`` / ``Coherence``) to guarantee
    this.

    Parameters
    ----------
    region : str
        Gmsh physical-group name (key in ``meshio.read(...).field_data``).
    mesh_path : str or pathlib.Path
        Path to the ``.msh`` file.
    scale : float, optional
        Multiplier applied to mesh node coordinates (e.g. ``1e-3`` to
        convert mm to m). Default ``1.0``.
    coord_sys : str, optional
        Coordinate system label, default ``"cartesian"``.
    boundary_mapping : dict[str, str or int] or None, optional
        Maps boundary name to a gmsh physical *surface* group, given as
        its ``field_data`` name or integer tag. Matching tagged surface
        triangles become the named entries in ``boundary_faces``. Without
        it the submesh carries no boundary tags.
    """

    # meshio meshes are untyped, and a path is keyed as it was passed in
    _mesh_cache: dict[str | pathlib.Path, Any] = {}

    def __init__(
        self,
        region: str,
        mesh_path: str | pathlib.Path,
        scale: float = 1.0,
        coord_sys: str = "cartesian",
        boundary_mapping: dict[str, str | int] | None = None,
    ) -> None:
        super().__init__(UnstructuredSubMesh)
        self._mesh_path = mesh_path
        self._region = region
        self._scale = float(scale)
        self.coord_sys: str = coord_sys
        self.boundary_mapping: dict[str, str | int] = boundary_mapping or {}

    def generator_params(self) -> dict[str, Any]:
        """
        Refuse to serialise: the mesh lives in an external file.

        Raises
        ------
        pybamm.SerialisationError
            Always, since a saved file path need not exist where it is loaded.
        """
        raise pybamm.SerialisationError(
            f"{type(self).__name__} reads its mesh from '{self._mesh_path}', which is not "
            "stored with the serialised model, so it cannot be serialised. Build "
            "each domain's UnstructuredSubMesh and pass it in submesh_types instead."
        )

    @classmethod
    def _read(cls, path: str | pathlib.Path) -> Any:
        if path not in cls._mesh_cache:
            meshio = pybamm.import_optional_dependency("meshio")
            cls._mesh_cache[path] = meshio.read(str(path))
        return cls._mesh_cache[path]

    def __call__(
        self,
        lims: DomainGeometry,
        npts: SubMeshPointCounts,
    ) -> UnstructuredSubMesh:
        m = self._read(self._mesh_path)
        if self._region not in m.field_data:
            raise pybamm.GeometryError(
                f"region {self._region!r} not in mesh field_data; "
                f"available: {list(m.field_data)}"
            )
        tag_id = int(m.field_data[self._region][0])

        tet_blocks = []
        for block, tags in zip(
            m.cells, m.cell_data.get("gmsh:physical", []), strict=False
        ):
            if block.type != ElementType.TETRAHEDRON.meshio_name:
                continue
            mask = np.asarray(tags, dtype=np.int32) == tag_id
            if mask.any():
                tet_blocks.append(block.data[mask])
        if not tet_blocks:
            raise pybamm.GeometryError(f"no tets for region {self._region!r}")

        elements = np.concatenate(tet_blocks, axis=0)
        unique_nodes = np.unique(elements)
        node_map = np.full(m.points.shape[0], -1, dtype=np.int64)
        node_map[unique_nodes] = np.arange(len(unique_nodes))
        nodes = m.points[unique_nodes] * self._scale
        submesh = UnstructuredSubMesh(
            nodes, node_map[elements], coord_sys=self.coord_sys
        )

        if self.boundary_mapping:
            facets, facet_tags = _extract_tagged_facets(m, "triangle")
            if facets is None:
                pybamm.logger.warning(
                    f"boundary_mapping given but no tagged surface triangles "
                    f"found in {self._mesh_path}; no boundary tags set"
                )
            else:
                facets = node_map[facets]
                in_domain = (facets >= 0).all(axis=1)
                for name, group in self.boundary_mapping.items():
                    if isinstance(group, str):
                        if group not in m.field_data:
                            raise pybamm.GeometryError(
                                f"boundary group {group!r} not in mesh "
                                f"field_data; available: {list(m.field_data)}"
                            )
                        group = int(m.field_data[group][0])
                    matched = _match_facets_to_boundary_faces(
                        facets[in_domain & (facet_tags == group)], submesh
                    )
                    if len(matched) > 0:
                        submesh.boundary_faces[name] = matched
                    else:
                        pybamm.logger.warning(
                            f"boundary_mapping entry {name!r} matched no "
                            f"boundary faces of region {self._region!r}"
                        )

        return submesh


# ======================================================================
# Interface data
# ======================================================================


def link_paired_interface(
    a_mesh: UnstructuredSubMesh,
    b_mesh: UnstructuredSubMesh,
    a_faces: npt.NDArray[np.int64],
    b_faces: npt.NDArray[np.int64],
    a_name: str,
    b_name: str,
) -> None:
    """
    Store the interface data for two submeshes from their matched faces.

    Used by graph auto-pairing (``FiniteVolumeUnstructured``) and when a saved
    :class:`pybamm.Mesh` is loaded, which rebuilds the data from the
    ``iface_<other>`` boundary tags that pairing left behind.

    Parameters
    ----------
    a_mesh, b_mesh : :class:`UnstructuredSubMesh`
        The two submeshes.
    a_faces, b_faces : numpy.ndarray
        Matched boundary-face indices, element-wise: ``a_faces[i]`` meets
        ``b_faces[i]``.
    a_name, b_name : str
        The submeshes' domain names.
    """
    a_cells = a_mesh.face_owner[a_faces]
    b_cells = b_mesh.face_owner[b_faces]
    face_areas = a_mesh.face_areas[a_faces]
    cell_distances = np.linalg.norm(
        b_mesh.cell_centroids[b_cells] - a_mesh.cell_centroids[a_cells], axis=1
    )
    for mesh, other, name, own, theirs, own_cells, their_cells in (
        (a_mesh, b_mesh, b_name, a_faces, b_faces, a_cells, b_cells),
        (b_mesh, a_mesh, a_name, b_faces, a_faces, b_cells, a_cells),
    ):
        mesh.interface_data[name] = {
            "left_cells": own_cells,
            "right_cells": their_cells,
            "left_faces": own,
            "right_faces": theirs,
            "face_areas": face_areas,
            "cell_distances": cell_distances,
            "other_mesh": other,
        }


class InterfaceData(TypedDict):
    """Coupling record between two adjacent submeshes at their shared interface."""

    left_cells: npt.NDArray[np.int64]
    right_cells: npt.NDArray[np.int64]
    left_faces: npt.NDArray[np.int64]
    right_faces: npt.NDArray[np.int64]
    face_areas: npt.NDArray[np.float64]
    cell_distances: npt.NDArray[np.float64]
    other_mesh: UnstructuredSubMesh


def compute_interface_data(
    left_mesh: UnstructuredSubMesh,
    right_mesh: UnstructuredSubMesh,
    left_name: str | None = None,
    right_name: str | None = None,
) -> InterfaceData:
    """
    Compute coupling data for the interface between two adjacent
    :class:`UnstructuredSubMesh` objects.

    Finds "right" boundary faces of *left_mesh* and "left" boundary faces
    of *right_mesh*, matches them by face centroid position, and records
    cell indices, face areas, and centroid-to-centroid distances.

    Domains are assumed to be stacked along x: faces are paired by their
    transverse (non-x) centroid coordinates.

    Parameters
    ----------
    left_mesh : UnstructuredSubMesh
    right_mesh : UnstructuredSubMesh
    left_name : str or None
        Domain name of the left mesh (stored as key in ``interface_data``).
    right_name : str or None
        Domain name of the right mesh (stored as key in ``interface_data``).

    Returns
    -------
    InterfaceData
        Keys: ``"left_cells"``, ``"right_cells"``, ``"left_faces"``,
        ``"right_faces"``, ``"face_areas"``, ``"cell_distances"``,
        ``"other_mesh"``.
    """
    left_bnd = left_mesh.boundary_faces.get("right", np.array([], dtype=int))
    right_bnd = right_mesh.boundary_faces.get("left", np.array([], dtype=int))

    if len(left_bnd) == 0 or len(right_bnd) == 0:
        raise pybamm.GeometryError(
            "Cannot compute interface data: one or both meshes have no "
            "matching boundary faces ('right' on left_mesh, 'left' on right_mesh)."
        )

    left_centroids = left_mesh.face_centroids[left_bnd]
    right_centroids = right_mesh.face_centroids[right_bnd]

    # Match faces by transverse coordinates (all coords except x)
    left_transverse = left_centroids[:, 1:]
    right_transverse = right_centroids[:, 1:]

    # Build a mapping by closest transverse match
    from scipy.spatial import cKDTree

    tree = cKDTree(right_transverse)
    dists, right_indices = tree.query(left_transverse)

    tol = _geometric_tolerance([left_mesh, right_mesh])
    if np.any(dists > tol):
        raise pybamm.GeometryError(
            f"Interface faces do not match: max transverse mismatch = {dists.max():.2e}. "
            "Ensure both meshes have the same transverse grid."
        )

    # The nearest-neighbour query is one-directional: without this check a
    # surplus right face silently loses its flux, and a doubly-claimed one
    # double-counts it.
    if len(left_bnd) != len(right_bnd) or len(np.unique(right_indices)) != len(
        right_indices
    ):
        raise pybamm.GeometryError(
            f"Interface face pairing is not one-to-one: {len(left_bnd)} 'right' "
            f"faces on the left mesh vs {len(right_bnd)} 'left' faces on the "
            f"right mesh. Both sides must expose the same interface faces."
        )

    left_cells = left_mesh.face_owner[left_bnd]
    right_cells = right_mesh.face_owner[right_bnd[right_indices]]
    face_areas = left_mesh.face_areas[left_bnd]

    left_cell_centroids = left_mesh.cell_centroids[left_cells]
    right_cell_centroids = right_mesh.cell_centroids[right_cells]
    cell_distances = np.linalg.norm(right_cell_centroids - left_cell_centroids, axis=1)

    right_faces = right_bnd[right_indices]
    result: InterfaceData = {
        "left_cells": left_cells,
        "right_cells": right_cells,
        "left_faces": left_bnd,
        "right_faces": right_faces,
        "face_areas": face_areas,
        "cell_distances": cell_distances,
        "other_mesh": right_mesh,
    }

    if right_name is not None:
        left_mesh.interface_data[right_name] = result
    if left_name is not None:
        right_mesh.interface_data[left_name] = {
            "left_cells": right_cells,
            "right_cells": left_cells,
            "left_faces": right_faces,
            "right_faces": left_bnd,
            "face_areas": face_areas,
            "cell_distances": cell_distances,
            "other_mesh": left_mesh,
        }

    return result


def _axis_names(spatial_vars: list[pybamm.SpatialVariable]) -> list[str]:
    """Axis name of each spatial variable: its leading name token (e.g.
    ``x_n`` -> ``"x"``)."""
    return [var.name.split("_")[0] for var in spatial_vars]


def _share_coordinate_frame(
    a_mesh: UnstructuredSubMesh, b_mesh: UnstructuredSubMesh
) -> bool:
    """Whether two submeshes' vertex columns can describe the same space.

    Meshes of different dimension never can; meshes whose known axis names
    differ (e.g. an x-z and a y-z plane) cannot either.
    """
    if a_mesh.dimension != b_mesh.dimension:
        return False
    a_axes = a_mesh.axis_names
    b_axes = b_mesh.axis_names
    return a_axes is None or b_axes is None or a_axes == b_axes


# ======================================================================
# Geometric tolerance
# ======================================================================


def _is_volume_cell_type(meshio_type: str) -> bool:
    """Whether a meshio cell-type name denotes a 3D (volume) cell.

    Parameters
    ----------
    meshio_type : str
        Cell-type name, e.g. ``"tetra"``, ``"wedge15"`` or
        ``"VTK_LAGRANGE_HEXAHEDRON"``.

    Returns
    -------
    bool
        True for tetrahedra, hexahedra, wedges and pyramids of any order,
        and for VTU polyhedra (``"polyhedron8"`` etc.).
    """
    name = meshio_type.lower().removeprefix("vtk_lagrange_")
    return name.startswith(("tetra", "hexahedron", "wedge", "pyramid", "polyhedron"))


def _quad_face_warp(
    v0: npt.NDArray[np.float64],
    v1: npt.NDArray[np.float64],
    v2: npt.NDArray[np.float64],
    v3: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Relative non-planarity of quadrilateral faces.

    The deviation is measured relative to the longer diagonal, so on a long,
    thin face it bounds the out-of-plane offset by a fraction of the long
    side, not the short one.

    Parameters
    ----------
    v0, v1, v2, v3 : numpy.ndarray
        Face vertex coordinates in order around each face, each of shape
        ``(n_faces, 3)``.

    Returns
    -------
    warp : numpy.ndarray
        Distance between the lines through the two face diagonals, divided
        by the longer diagonal: zero for a planar face.
    degenerate : numpy.ndarray
        True where the face has (numerically) zero area, so it has no
        plane; its ``warp`` is reported as zero.
    """
    diag1 = v2 - v0
    diag2 = v3 - v1
    normal = _cross(diag1, diag2)
    normal_norm = np.sqrt(_dot(normal, normal))
    size = np.sqrt(np.maximum(_dot(diag1, diag1), _dot(diag2, diag2)))
    degenerate = normal_norm <= _HEX_FACE_DEGENERACY_TOLERANCE * size**2
    safe_norm = np.where(degenerate, 1.0, normal_norm)
    offset = np.abs(_dot(v1 - v0, normal)) / safe_norm
    warp = np.where(degenerate, 0.0, offset / np.where(degenerate, 1.0, size))
    return warp, degenerate


def _check_hexahedra_planar(
    points: npt.NDArray[np.float64], hexahedra: npt.NDArray[np.int64]
) -> None:
    """Raise if any hexahedron has a degenerate or warped face.

    Parameters
    ----------
    points : numpy.ndarray
        Mesh node coordinates, shape ``(n_nodes, 3)``.
    hexahedra : numpy.ndarray
        Hexahedron node indices in VTK/gmsh ordering, shape ``(n_cells, 8)``.

    Raises
    ------
    pybamm.GeometryError
        If any face of any hexahedron has zero area or is non-planar.
    """
    faces = hexahedra[:, UnstructuredSubMesh._HEX_FACES].reshape(-1, 4)
    warp, degenerate = _quad_face_warp(*(points[faces[:, i]] for i in range(4)))
    degenerate = degenerate.reshape(-1, 6).any(axis=1)
    if degenerate.any():
        raise pybamm.GeometryError(
            f"{int(degenerate.sum())} of {len(hexahedra)} hexahedral cells in "
            "the mesh file have degenerate (zero-area) faces, e.g. from "
            "repeated nodes. Collapsed hexahedra are not supported: mesh "
            "without them or convert to tetrahedra."
        )
    warp = warp.reshape(-1, 6).max(axis=1)
    warped = warp > _HEX_FACE_PLANARITY_TOLERANCE
    if warped.any():
        raise pybamm.GeometryError(
            f"{int(warped.sum())} of {len(hexahedra)} hexahedral cells in the "
            f"mesh file have non-planar (warped) faces; worst relative "
            f"deviation {warp.max():.3g} (tolerance "
            f"{_HEX_FACE_PLANARITY_TOLERANCE:.0e}, the distance between face "
            "diagonals over the face size). Volumes and face fluxes are "
            "ill-defined on warped hexahedra: mesh with planar faces (e.g. "
            "gmsh transfinite + recombine on flat-sided volumes) or convert "
            "to tetrahedra."
        )


def _geometric_tolerance(
    submeshes: Sequence[UnstructuredSubMesh], rel: float = 1e-3
) -> float:
    """Distance below which two points of these meshes are the same point.

    Scaled to the shortest element edge: distinct nodes (and face
    centroids) are at least one edge length apart, so a small fraction of
    it can never merge genuinely distinct entities, while absorbing the
    interface jitter that reduced-precision mesh files and unit
    conversions produce. An absolute tolerance cannot do both across mesh
    scales — battery meshes in SI units are ~1e-4 m across.
    """
    # Every vertex pair, not one sampled edge: on thin hexahedra one edge can
    # be orders of magnitude longer than the shortest
    min_edge = min(
        float(
            np.linalg.norm(
                sm.vertices[sm.elements[:, j]] - sm.vertices[sm.elements[:, i]],
                axis=-1,
            ).min()
        )
        for sm in submeshes
        for i, j in itertools.combinations(range(sm.elements.shape[1]), 2)
    )
    return rel * min_edge


# ======================================================================
# Boundary facet tagging helpers
# ======================================================================


def _extract_tagged_facets(
    mesh: Any, facet_type: str
) -> tuple[npt.NDArray[np.int64] | None, npt.NDArray[np.int64] | None]:
    """Concatenate a meshio mesh's facet blocks and their integer tags.

    Returns ``(facets, tags)`` arrays, or ``(None, None)`` if the mesh has
    no facet blocks of ``facet_type`` or no cell data to tag them with.
    Prefers the ``gmsh:physical`` cell-data key, falling back to the first
    available key.
    """
    block_ids = [i for i, b in enumerate(mesh.cells) if b.type == facet_type]
    if not block_ids:
        return None, None
    data_lists = mesh.cell_data.get("gmsh:physical")
    if data_lists is None:
        data_lists = next(iter(mesh.cell_data.values()), None)
    if data_lists is None:
        return None, None
    facets = np.concatenate([mesh.cells[i].data for i in block_ids], axis=0)
    tags = np.concatenate([np.asarray(data_lists[i]) for i in block_ids])
    return facets, tags


def _match_facets_to_boundary_faces(
    facets: npt.NDArray[np.int64], submesh: UnstructuredSubMesh
) -> npt.NDArray[np.int64]:
    """Return submesh boundary-face indices whose vertex sets match ``facets``."""
    bnd_start = submesh._boundary_face_start
    lookup = {
        tuple(face): bnd_start + i
        for i, face in enumerate(np.sort(submesh.faces[bnd_start:], axis=1).tolist())
    }
    matched = {
        lookup[key]
        for key in map(tuple, np.sort(facets, axis=1).tolist())
        if key in lookup
    }
    return np.array(sorted(matched), dtype=int)


class _LocatedTab(NamedTuple):
    """A tab as a segment of one side of the box."""

    tag: str
    normal: int
    position: float
    along: int
    ends: npt.NDArray[np.float64]
    tol: float


def _locate_tabs(
    tabs: dict[str, dict[str, float]],
    spatial_vars: list[pybamm.SpatialVariable],
    edges: list[npt.NDArray[np.float64]],
) -> list[_LocatedTab]:
    """Return each tab as its name, the box side it sits on and its end points.

    Each tab is a segment of the box boundary centred on
    ``(<var>_centre, ...)`` with length ``width``.
    """
    lower = np.array([e[0] for e in edges])
    upper = np.array([e[-1] for e in edges])
    tol = 1e-10 * np.max(upper - lower)
    # a centre this close to a side, either side, is taken to be on it
    edge_tol = 1e-6 * np.max(upper - lower)
    located = []
    for name, tab in tabs.items():
        centre = np.array([tab[f"{var.name}_centre"] for var in spatial_vars])
        on_lower = np.isclose(centre, lower, rtol=0, atol=edge_tol)
        on_upper = np.isclose(centre, upper, rtol=0, atol=edge_tol)
        if (on_lower | on_upper).sum() != 1:
            raise pybamm.GeometryError(
                f"{name} tab centre {centre} is not on exactly one edge of the box"
            )
        normal = int(np.argmax(on_lower | on_upper))
        along = 1 - normal
        half_width = tab["width"] / 2
        ends = np.clip(
            [centre[along] - half_width, centre[along] + half_width],
            lower[along],
            upper[along],
        )
        located.append(
            _LocatedTab(
                tag=f"{name} tab",
                normal=normal,
                position=(upper if on_upper[normal] else lower)[normal],
                along=along,
                ends=ends,
                tol=tol,
            )
        )
    return located


def _snap_edges(
    edges: npt.NDArray[np.float64],
    tab_ends: Sequence[npt.NDArray[np.float64]],
) -> npt.NDArray[np.float64]:
    """Make every tab end point a cell edge.

    Moves the nearest interior edge onto each end point, or inserts the end
    point when that edge is a box corner or already holds another end point.
    """
    edges = edges.copy()
    fixed = {0, len(edges) - 1}
    inserted = []
    for point in np.ravel(tab_ends):
        i = int(np.argmin(np.abs(edges - point)))
        if np.isclose(edges[i], point, rtol=0, atol=1e-12 * (edges[-1] - edges[0])):
            fixed.add(i)
        elif i in fixed:
            inserted.append(point)
        else:
            edges[i] = point
            fixed.add(i)
    return np.unique(np.concatenate([edges, inserted]))


def _tag_tabs(submesh: UnstructuredSubMesh, tabs: list[_LocatedTab]) -> None:
    """Move the boundary faces under each tab into a ``"<name> tab"`` bucket."""
    centroids = submesh.face_centroids
    for tab in tabs:
        start, end = tab.ends
        tol = tab.tol
        for side, indices in list(submesh.boundary_faces.items()):
            c = centroids[indices]
            in_tab = (
                (np.abs(c[:, tab.normal] - tab.position) < tol)
                & (c[:, tab.along] > start)
                & (c[:, tab.along] < end)
            )
            if in_tab.any():
                submesh.boundary_faces[tab.tag] = np.concatenate(
                    [submesh.boundary_faces.get(tab.tag, []), indices[in_tab]]
                ).astype(int)
                if in_tab.all():
                    # an empty side would silently drop any BC given on it
                    del submesh.boundary_faces[side]
                else:
                    submesh.boundary_faces[side] = indices[~in_tab]
        if tab.tag not in submesh.boundary_faces:
            raise pybamm.GeometryError(f"no boundary faces under the {tab.tag}")


# ======================================================================
# Grid-to-simplex helpers
# ======================================================================


def _make_quad_grid(
    x_edges: npt.NDArray[np.float64], z_edges: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """
    Build a structured quadrilateral mesh on a rectangle.

    Vertices are ordered counterclockwise so that the shoelace formula
    gives a positive area and consecutive-edge face enumeration is
    consistent.

    Returns
    -------
    nodes : (n_nodes, 2)
    elements : (n_cells, 4)
    """
    nx = len(x_edges) - 1
    nz = len(z_edges) - 1
    xx, zz = np.meshgrid(x_edges, z_edges, indexing="ij")
    nodes = np.column_stack([xx.ravel(), zz.ravel()])

    i, j = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    n0 = (i * (nz + 1) + j).ravel()
    elements = np.column_stack([n0, n0 + (nz + 1), n0 + (nz + 2), n0 + 1])

    return nodes, elements


def _quad_to_tri(
    x_edges: npt.NDArray[np.float64], z_edges: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """
    Triangulate a rectangle defined by ``x_edges`` and ``z_edges``.

    Each quad cell is split into 2 triangles using the lower-left to
    upper-right diagonal (consistent across all cells for interface
    conformity).

    Returns
    -------
    nodes : (n_nodes, 2)
    elements : (n_cells, 3)
    """
    nx = len(x_edges) - 1
    nz = len(z_edges) - 1
    xx, zz = np.meshgrid(x_edges, z_edges, indexing="ij")
    nodes = np.column_stack([xx.ravel(), zz.ravel()])

    i, j = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    n0 = (i * (nz + 1) + j).ravel()
    elements = np.empty((2 * len(n0), 3), dtype=int)
    elements[0::2] = np.column_stack([n0, n0 + (nz + 1), n0 + (nz + 2)])
    elements[1::2] = np.column_stack([n0, n0 + (nz + 2), n0 + 1])

    return nodes, elements


def _hex_grid(
    x_edges: npt.NDArray[np.float64],
    y_edges: npt.NDArray[np.float64],
    z_edges: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """
    Create a hexahedral grid from edge arrays.

    Returns nodes and 8-vertex hex elements suitable for
    :class:`UnstructuredSubMesh` with ``element_type="hexahedron"``.

    Vertex ordering per hex matches :attr:`UnstructuredSubMesh._HEX_FACES`:

    ::

        0=(i,j,k)   1=(i+1,j,k)   2=(i+1,j+1,k)   3=(i,j+1,k)
        4=(i,j,k+1) 5=(i+1,j,k+1) 6=(i+1,j+1,k+1) 7=(i,j+1,k+1)

    Returns
    -------
    nodes : (n_nodes, 3)
    elements : (n_cells, 8)
    """
    nx = len(x_edges) - 1
    ny = len(y_edges) - 1
    nz = len(z_edges) - 1

    xx, yy, zz = np.meshgrid(x_edges, y_edges, z_edges, indexing="ij")
    nodes = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    # Loop order determines cell numbering and hence Jacobian bandwidth.
    # Bandwidth = product of the two fastest-varying dimension sizes.
    # Minimise by putting the largest dimension outermost (slowest).
    dims = sorted([(nx, "x"), (ny, "y"), (nz, "z")], key=lambda d: d[0], reverse=True)
    grids = np.meshgrid(*(np.arange(n) for n, _ in dims), indexing="ij")
    idx = {name: grid.ravel() for (_, name), grid in zip(dims, grids, strict=True)}
    i, j, k = idx["x"], idx["y"], idx["z"]

    n0 = i * (ny + 1) * (nz + 1) + j * (nz + 1) + k
    p = (ny + 1) * (nz + 1)
    q = nz + 1
    elements = np.column_stack(
        [n0, n0 + p, n0 + p + q, n0 + q, n0 + 1, n0 + p + 1, n0 + p + q + 1, n0 + q + 1]
    )

    return nodes, elements


def _hex_to_tet(
    x_edges: npt.NDArray[np.float64],
    y_edges: npt.NDArray[np.float64],
    z_edges: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """
    Tetrahedralise a rectangular prism defined by edge arrays.

    Each hex cell is split into 6 tetrahedra with the Kuhn (Freudenthal)
    decomposition: every tet shares the main diagonal from vertex 0 to
    vertex 6, one tet per monotone vertex path between them. The split
    is identical for every cell and puts the same face-local diagonal on
    opposite faces of each hex, so any two grids that share a boundary
    plane and transverse edges triangulate it identically — including
    across domain boundaries — with no cell-parity bookkeeping.

    Returns
    -------
    nodes : (n_nodes, 3)
    elements : (n_cells, 4)
    """
    nx = len(x_edges) - 1
    ny = len(y_edges) - 1
    nz = len(z_edges) - 1

    xx, yy, zz = np.meshgrid(x_edges, y_edges, z_edges, indexing="ij")
    nodes = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    # Hex vertices numbered:
    #   0 = (i,   j,   k  )   4 = (i,   j,   k+1)
    #   1 = (i+1, j,   k  )   5 = (i+1, j,   k+1)
    #   2 = (i+1, j+1, k  )   6 = (i+1, j+1, k+1)
    #   3 = (i,   j+1, k  )   7 = (i,   j+1, k+1)
    #
    # One tet per monotone path 0 -> 6, stepping +x/+y/+z in each of the
    # 6 possible orders (xyz, xzy, yxz, yzx, zxy, zyx).
    kuhn_tets = np.array(
        [
            (0, 1, 2, 6),
            (0, 1, 5, 6),
            (0, 3, 2, 6),
            (0, 3, 7, 6),
            (0, 4, 5, 6),
            (0, 4, 7, 6),
        ]
    )

    i, j, k = (
        grid.ravel()
        for grid in np.meshgrid(
            np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
        )
    )
    n0 = i * (ny + 1) * (nz + 1) + j * (nz + 1) + k
    p = (ny + 1) * (nz + 1)
    q = nz + 1
    hex_verts = np.column_stack(
        [n0, n0 + p, n0 + p + q, n0 + q, n0 + 1, n0 + p + 1, n0 + p + q + 1, n0 + q + 1]
    )
    elements = hex_verts[:, kuhn_tets].reshape(-1, 4)

    return nodes, elements


def _cross(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Row-wise cross product of two ``(n, 3)`` arrays, faster than ``np.cross``."""
    a0, a1, a2 = a[:, 0], a[:, 1], a[:, 2]
    b0, b1, b2 = b[:, 0], b[:, 1], b[:, 2]
    return np.column_stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def _dot(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Row-wise dot product of two ``(n, d)`` arrays."""
    return np.einsum("ij,ij->i", a, b)


def _group_rows(
    rows: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """
    Stably sort the rows of a 2D array so equal rows are adjacent, and count them.

    Parameters
    ----------
    rows : numpy.ndarray
        2D array whose rows are compared.

    Returns
    -------
    order : numpy.ndarray
        Row indices in lexicographic order, ties kept in input order.
    counts : numpy.ndarray
        Multiplicity of the row at each position of ``order``.
    """
    order = np.lexsort(rows.T[::-1])
    sorted_rows = rows[order]
    starts_group = np.ones(len(rows), dtype=bool)
    starts_group[1:] = (sorted_rows[1:] != sorted_rows[:-1]).any(axis=1)
    group = np.cumsum(starts_group) - 1
    return order, np.bincount(group)[group]
