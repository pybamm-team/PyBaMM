#
# Native PyBaMM Meshes
#
from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Iterable
from typing import Any, Self, TypeVar

import numpy as np

import pybamm
from pybamm.expression_tree.operations.serialise import Serialise
from pybamm.geometry.geometry import spatial_limits, tab_positions
from pybamm.type_definitions import (
    DomainGeometry,
    GeometryLimit,
    MeshKey,
    SubMeshName,
    SubMeshPointCounts,
    SubMeshPts,
    SubmeshTypes,
    VarPts,
)


def compute_var_pts_from_thicknesses(
    electrode_thicknesses: dict[str, float], grid_size: float
) -> dict[str, dict[str, int]]:
    """
    Compute a ``var_pts`` dictionary using electrode thicknesses and a target cell size (dx).

    Added as per maintainer feedback in issue #<your-issue-number> to make mesh generation
    explicit — ``grid_size`` now represents the mesh cell size in metres.

    Parameters
    ----------
    electrode_thicknesses : dict
        Domain thicknesses in metres.
    grid_size : float
        Desired uniform mesh cell size (m).

    Returns
    -------
    dict
        Mapping of each domain to its computed grid points.
    """
    if not isinstance(electrode_thicknesses, dict):
        raise TypeError("electrode_thicknesses must be a dictionary")

    if not isinstance(grid_size, (int | float)) or grid_size <= 0:
        raise ValueError("grid_size must be a positive number")

    var_pts: dict[str, dict[str, int]] = {}
    for domain, thickness in electrode_thicknesses.items():
        npts = max(round(thickness / grid_size), 2)
        var_pts[domain] = {f"x_{domain[0]}": npts}

    return var_pts


SubMeshT = TypeVar("SubMeshT", bound="SubMesh")


class Mesh(dict[MeshKey, "SubMesh"]):
    """
    Mesh contains a list of submeshes on each subdomain.

    Submeshes are read with square brackets, e.g. ``mesh["negative electrode"]``.

    Parameters
    ----------

    geometry : :class: `Geometry`
        contains the geometry of the problem.
    submesh_types: dict
        contains, for each domain, the type of submesh to use (e.g.
        Uniform1DSubMesh), a :class:`MeshGenerator`, or an already built
        :class:`UnstructuredSubMesh`, which is copied as is and takes no
        geometry or points
    submesh_pts: dict
        contains the number of points on each subdomain

    """

    _geometry: dict[str, DomainGeometry]
    submesh_pts: SubMeshPts
    base_domains: list[str]

    def __init__(
        self,
        geometry: dict[str, DomainGeometry],
        submesh_types: SubmeshTypes,
        var_pts: VarPts,
    ) -> None:
        super().__init__()

        # A prebuilt submesh already has its extent, so it takes no geometry
        prebuilt_submeshes: dict[str, pybamm.UnstructuredSubMesh] = {}
        for domain, submesh in submesh_types.items():
            if not isinstance(submesh, pybamm.SubMesh):
                continue
            if not isinstance(submesh, pybamm.UnstructuredSubMesh):
                raise pybamm.GeometryError(
                    f"Domain '{domain}' has a prebuilt {type(submesh).__name__}, "
                    "but only a pybamm.UnstructuredSubMesh can be passed prebuilt. "
                    "Pass the submesh class or a pybamm.MeshGenerator instead."
                )
            if geometry.get(domain):
                raise pybamm.GeometryError(
                    f"Domain '{domain}' has a prebuilt submesh, so it cannot also "
                    "have a geometry. Remove its entry from the geometry."
                )
            prebuilt_submeshes[domain] = submesh

        # Save geometry; prebuilt domains get an empty entry because processed
        # variables read each domain's coordinate names from it
        if prebuilt_submeshes:
            self._geometry = pybamm.Geometry(
                {**geometry, **{domain: {} for domain in prebuilt_submeshes}}
            )
            geometry = {
                domain: domain_geometry
                for domain, domain_geometry in geometry.items()
                if domain not in prebuilt_submeshes
            }
        else:
            self._geometry = geometry

        # A string key that is not a standard spatial variable names a custom one
        var_name_pts: dict[str, int | None] = {}
        for key, pts in var_pts.items():
            if isinstance(key, str):
                standard = getattr(pybamm.standard_spatial_vars, key, None)
                if isinstance(standard, pybamm.SpatialVariable):
                    key = standard
            var_name_pts[key if isinstance(key, str) else key.name] = pts

        for domain, generator in submesh_types.items():
            if isinstance(generator, pybamm.ScikitFemGenerator3D):
                for var in geometry[domain]:
                    if isinstance(var, str):
                        var_name = var
                    else:
                        var_name = var.name
                    provided_pts = var_name_pts.get(var_name)
                    if provided_pts is not None:
                        pybamm.logger.warning(
                            f"For the 3D FEM submesh on domain '{domain}', the value "
                            f"of all 'var_pts' are ignored. "
                            "The mesh is generated to satisfy the 'h' parameter. "
                            "It is recommended to pass 'None' for spatial variables "
                            "on a 3D FEM domain to avoid this warning."
                        )
                        # We only need to warn once per domain.
                        break

        # create submesh_pts from var_pts; the points of a 3D finite-element domain
        # may be None, as its mesh size sets them
        submesh_pts: SubMeshPts = {}
        generators: dict[str, pybamm.MeshGenerator] = {}
        for domain in geometry:
            generator = submesh_types[domain]
            # create mesh generator if just class is passed (will throw an error
            # later if the mesh needed parameters)
            if isinstance(generator, type) and issubclass(generator, pybamm.SubMesh):
                generator = pybamm.MeshGenerator(generator)
                submesh_types[domain] = generator
            elif not isinstance(generator, pybamm.MeshGenerator):
                raise pybamm.GeometryError(
                    f"The submesh type of domain '{domain}', {generator!r}, is neither "
                    "a pybamm.SubMesh class nor a pybamm.MeshGenerator"
                )
            generators[domain] = generator
            # Zero dimensional submesh case (only one point)
            if issubclass(generator.submesh_type, pybamm.SubMesh0D):
                submesh_pts[domain] = 1
            # other cases
            else:
                domain_pts: dict[str, int | None] = {}
                submesh_pts[domain] = domain_pts
                if len(list(geometry[domain].keys())) > 3:
                    raise pybamm.GeometryError("Too many keys provided")
                for var in list(geometry[domain].keys()):
                    if var in ["primary", "secondary"]:
                        raise pybamm.GeometryError(
                            "Geometry should no longer be given keys 'primary' or "
                            "'secondary'. See pybamm.battery_geometry() for example"
                        )
                    # skip over tabs key
                    if var != "tabs":
                        if isinstance(var, str):
                            var = getattr(pybamm.standard_spatial_vars, var)
                        # Raise error if the number of points for a particular
                        # variable haven't been provided, unless that variable
                        # doesn't appear in the geometry
                        if var.name not in var_name_pts and var.domain[0] in geometry:
                            raise KeyError(
                                f"Points not given for variable '{var.name}' in domain '{domain}'"
                            )
                        # Otherwise add to the dictionary of submesh points
                        domain_pts[var.name] = var_name_pts[var.name]
        for domain in prebuilt_submeshes:
            submesh_pts[domain] = {}
        self.submesh_pts = submesh_pts

        # evaluate any expressions in geometry
        input_dependent_domains: dict[str, set[str]] = {}
        for domain in geometry:
            for spatial_variable, entry in geometry[domain].items():
                # process tab information if using 1 or 2D current collectors
                if spatial_variable == "tabs":
                    for tab, position_info in tab_positions(entry).items():
                        for position_size, sym in position_info.items():
                            if isinstance(sym, pybamm.Symbol):
                                try:
                                    sym_eval = sym.evaluate()
                                except KeyError as error:
                                    raise pybamm.GeometryError(
                                        f"Tab {position_size} for '{tab}' in domain "
                                        f"'{domain}' depends on input parameter(s) "
                                        f"{self._input_names(sym)}, which is not "
                                        "supported."
                                    ) from error
                                position_info[position_size] = sym_eval
                else:
                    for lim, sym in spatial_limits(spatial_variable, entry).items():
                        # Other limits, such as numbers, are used as they are
                        if not isinstance(sym, pybamm.Symbol):
                            continue
                        try:
                            sym_eval = sym.evaluate()
                        except KeyError:
                            # Input-dependent limits stay symbolic
                            sym_eval = sym
                            input_dependent_domains.setdefault(domain, set()).update(
                                self._input_names(sym)
                            )
                        except NotImplementedError as error:
                            if sym.has_symbol_of_classes(pybamm.Parameter):
                                raise pybamm.DiscretisationError(
                                    "Parameter values have not yet been set for "
                                    "geometry. Make sure that something like "
                                    "`param.process_geometry(geometry)` has been "
                                    "run."
                                ) from error
                            else:
                                raise
                        entry[lim] = sym_eval

        self._check_symbolic_limits_supported(
            input_dependent_domains, generators, geometry
        )

        # Create submeshes
        self.base_domains = []
        for domain in geometry:
            self[domain] = generators[domain](geometry[domain], submesh_pts[domain])
            self.base_domains.append(domain)
        for domain, submesh in prebuilt_submeshes.items():
            self[domain] = self._copy_prebuilt_submesh(submesh)
            self.base_domains.append(domain)

        # compute interface data for unstructured meshes
        self._compute_unstructured_interfaces()

        # add ghost meshes
        self.add_ghost_meshes()

    @staticmethod
    def _copy_prebuilt_submesh(
        submesh: pybamm.UnstructuredSubMesh,
    ) -> pybamm.UnstructuredSubMesh:
        """
        Return a shallow copy of ``submesh`` with its own interface data and
        boundary faces, which interface pairing writes into.
        """
        copied = copy.copy(submesh)
        copied.interface_data = {}
        copied.boundary_faces = dict(submesh.boundary_faces)
        return copied

    @staticmethod
    def _input_names(symbol: pybamm.Symbol) -> list[str]:
        """Return the sorted names of the input parameters in ``symbol``."""
        return sorted(
            {s.name for s in symbol.pre_order() if isinstance(s, pybamm.InputParameter)}
        )

    @staticmethod
    def _check_symbolic_limits_supported(
        input_dependent_domains: dict[str, set[str]],
        generators: dict[str, MeshGenerator],
        geometry: dict[str, DomainGeometry],
    ) -> None:
        """
        Raise a GeometryError if a submesh needs numerical limits but has inputs. The
        error names the domains whose submeshes must change, including those that meet
        an input-dependent domain, since a symbolic submesh cannot be combined with a
        numerical one.
        """

        def supports_symbolic_limits(domain: str) -> bool:
            return generators[domain].submesh_type.supports_symbolic_limits

        unsupported = [
            f"'{domain}' ({generators[domain].submesh_type.__name__}) depends on "
            f"{sorted(input_names)}"
            for domain, input_names in input_dependent_domains.items()
            if not supports_symbolic_limits(domain)
        ]
        if not unsupported:
            return
        to_change = [
            domain
            for domain in Mesh._meeting_domains(geometry, input_dependent_domains)
            if not supports_symbolic_limits(domain)
        ]
        message = (
            "Geometry limits depend on input parameters, but the submesh types need "
            f"numerical limits: {'; '.join(unsupported)}. Use "
            f"pybamm.SymbolicUniform1DSubMesh for {to_change}, or a custom submesh "
            "that subclasses pybamm.SymbolicSubMesh1D."
        )
        if len(to_change) > len(unsupported):
            message += (
                " This includes the domains that meet them, as a symbolic submesh "
                "cannot be combined with a numerical one."
            )
        raise pybamm.GeometryError(message)

    @staticmethod
    def _meeting_domains(
        geometry: dict[str, DomainGeometry], domains: Iterable[str]
    ) -> list[str]:
        """
        The domains of ``geometry`` that are among ``domains``, or are 1D and meet one
        of them directly or through others: one ends where the other starts, in the
        same coordinate system. The domains are in the order of ``geometry``.
        """
        intervals: dict[str, tuple[str | None, GeometryLimit, GeometryLimit]] = {}
        for domain, domain_geometry in geometry.items():
            limits = [
                (variable, entry)
                for variable, entry in domain_geometry.items()
                if not (isinstance(variable, str) and variable == "tabs")
            ]
            if len(limits) != 1 or not {"min", "max"} <= set(limits[0][1]):
                continue
            variable, entry = limits[0]
            lims = spatial_limits(variable, entry)
            if isinstance(variable, str):
                variable = getattr(pybamm.standard_spatial_vars, variable, None)
            coord_sys = getattr(variable, "coord_sys", None)
            intervals[domain] = (coord_sys, lims["min"], lims["max"])

        def same_limit(first: GeometryLimit, second: GeometryLimit) -> bool:
            # A limit that depends on inputs only equals another symbol
            if isinstance(first, pybamm.Symbol):
                return isinstance(second, pybamm.Symbol) and bool(first == second)
            if isinstance(second, pybamm.Symbol):
                return False
            return bool(np.array_equal(first, second))

        found = set(domains)
        pending = [domain for domain in found if domain in intervals]
        while pending:
            coord_sys, start, end = intervals[pending.pop()]
            for other, (other_coord_sys, other_start, other_end) in intervals.items():
                if (
                    other not in found
                    and other_coord_sys == coord_sys
                    and (same_limit(end, other_start) or same_limit(other_end, start))
                ):
                    found.add(other)
                    pending.append(other)
        return [domain for domain in geometry if domain in found]

    def __getitem__(self, domains: str | Iterable[SubMeshName]) -> pybamm.SubMesh:
        """
        Get the submesh of a domain, or of several adjacent domains combined.

        Parameters
        ----------
        domains : str or iterable of (str or tuple of str)
            The domain or domains; a tuple among them is a group of domains,
            combined first.

        Returns
        -------
        :class:`pybamm.SubMesh`
            The submesh, combined across ``domains`` if there are several.

        Raises
        ------
        KeyError
            If a domain is not in the mesh.
        :class:`pybamm.DomainError`
            If the domains cannot be combined because they are not adjacent.
        """
        if isinstance(domains, str):
            domains = (domains,)
        domains = tuple(domains)
        try:
            return super().__getitem__(domains)
        except KeyError:
            if len(domains) == 1 and isinstance(domains[0], str):
                # Combining a single missing domain would look it up again forever
                names = [
                    key[0] for key in self if len(key) == 1 and isinstance(key[0], str)
                ]
                raise KeyError(
                    f"'{domains[0]}' is not a domain of the mesh. Domains are {names}"
                ) from None
            value = self.combine_submeshes(*domains)
            self[domains] = value
            return value

    def __setitem__(self, domains: str | MeshKey, value: pybamm.SubMesh) -> None:
        """
        Set the submesh of a domain or of several domains.

        Parameters
        ----------
        domains : str or tuple of (str or tuple of str)
            The domain or domains; a tuple among them is a group of domains,
            combined first.
        value : :class:`pybamm.SubMesh`
            The submesh. A 1D submesh that sets ``length`` without being a
            :class:`pybamm.SymbolicSubMesh1D` is deprecated; its class becomes a
            subclass of its own class and :class:`pybamm.SymbolicSubMesh1D`.
        """
        if isinstance(domains, str):
            domains = (domains,)
        # The length check comes first, as most submeshes have none
        if (
            "length" in vars(value)
            and not isinstance(value, pybamm.SymbolicSubMesh1D)
            and isinstance(value, pybamm.SubMesh1D)
        ):
            warnings.warn(
                f"{type(value).__name__} sets length but does not subclass "
                "pybamm.SymbolicSubMesh1D. Setting length on another submesh is "
                "deprecated; subclass pybamm.SymbolicSubMesh1D instead.",
                DeprecationWarning,
                stacklevel=pybamm.util.user_stacklevel(),
            )
            value._migrate_old_style_symbolic()
        super().__setitem__(domains, value)

    def combine_submeshes(self, *submeshnames: SubMeshName) -> pybamm.SubMesh:
        """Combine submeshes into a new submesh, using self.submeshclass
        Raises pybamm.DomainError if submeshes to be combined do not match up (edges are
        not aligned).

        Parameters
        ----------
        submeshnames: str or tuple of str
            The names of the submeshes to be combined; a tuple is a group of
            domains, combined first.

        Returns
        -------
        submesh: :class:`self.submeshclass`
            A new submesh with the class defined by self.submeshclass

        Raises
        ------
        :class:`pybamm.GeometryError`
            If the submeshes are not all 1D, all 2D or all unstructured submeshes of
            one dimension.
        """
        if submeshnames == ():
            raise ValueError("Submesh domains being combined cannot be empty")
        # Check that the final edge of each submesh is the same as the first edge of the
        # next submesh
        # TODO: We need a more robust way to check whether the submeshes are being combined lr or tb
        for i in range(len(submeshnames) - 1):
            left_name, right_name = submeshnames[i], submeshnames[i + 1]
            left, right = self[left_name], self[right_name]
            if left.dimension != right.dimension:
                raise pybamm.GeometryError(
                    "Cannot combine submeshes of different dimensions"
                )
            elif isinstance(left, pybamm.UnstructuredSubMesh) and isinstance(
                right, pybamm.UnstructuredSubMesh
            ):
                pass
            elif isinstance(left, pybamm.SubMesh2D) and isinstance(
                right, pybamm.SubMesh2D
            ):
                if "left" in left_name or "right" in right_name:
                    # Make sure that the lr edges are aligned
                    if left.edges_lr[-1] != right.edges_lr[0]:
                        raise pybamm.DomainError("lr edges are not aligned")
                    elif (left.edges_tb != right.edges_tb).any():
                        raise pybamm.DomainError("tb edges are not aligned")

                elif "top" in left_name or "bottom" in right_name:
                    # Make sure that the tb edges are aligned
                    if left.edges_tb[-1] != right.edges_tb[0]:
                        raise pybamm.DomainError("tb edges are not aligned")
                    elif (left.edges_lr != right.edges_lr).any():
                        raise pybamm.DomainError("lr edges are not aligned")
            elif isinstance(left, pybamm.SubMesh1D) and isinstance(
                right, pybamm.SubMesh1D
            ):
                if left.edges[-1] == right.edges[0]:
                    # submeshes are aligned, all good
                    pass
                elif isinstance(left, pybamm.SymbolicSubMesh1D) or isinstance(
                    right, pybamm.SymbolicSubMesh1D
                ):
                    # we have to give benefit of the doubt if either is symbolic because we won't know length until we have processed parameters.
                    pass
                else:
                    # submeshes are not aligned and neither is symbolic
                    raise pybamm.DomainError("submesh edges are not aligned")
            else:
                raise self._combine_error(submeshnames)

            if left.coord_sys != right.coord_sys:
                raise pybamm.DomainError(
                    "trying to combine two meshes in different coordinate systems"
                )

        symbolic = [
            name
            for name in submeshnames
            if isinstance(self[name], pybamm.SymbolicSubMesh1D)
        ]
        if symbolic and len(symbolic) < len(submeshnames):
            numeric = [name for name in submeshnames if name not in symbolic]
            raise pybamm.GeometryError(
                f"Cannot combine the submeshes of {numeric}, whose limits are numbers, "
                f"with the symbolic submeshes of {symbolic}. Use "
                "pybamm.SymbolicUniform1DSubMesh for all of these domains."
            )

        first = self[submeshnames[0]]
        if isinstance(first, pybamm.UnstructuredSubMesh):
            return pybamm.UnstructuredSubMesh.combine(
                self._submeshes_of_kind(submeshnames, pybamm.UnstructuredSubMesh)
            )
        elif isinstance(first, pybamm.SubMesh1D):
            parts = self._submeshes_of_kind(submeshnames, pybamm.SubMesh1D)
            combined_submesh_edges = np.concatenate(
                [first.edges] + [part.edges[1:] for part in parts[1:]]
            )
            if isinstance(first, pybamm.SymbolicSubMesh1D):
                # Ghost cells take the length of the submesh they extend
                if any("ghost" in submeshname for submeshname in submeshnames):
                    length = first.length
                else:
                    length = sum(
                        part.length
                        for part in self._submeshes_of_kind(
                            submeshnames, pybamm.SymbolicSubMesh1D
                        )
                    )
                combined = pybamm.SymbolicSubMesh1D(
                    combined_submesh_edges, first.coord_sys, length, first.min
                )
                combined.parts = pybamm.SymbolicSubMesh1D._parts_of(
                    self._submeshes_of_kind(submeshnames, pybamm.SymbolicSubMesh1D)
                )
                submesh_1d: pybamm.SubMesh1D = combined
            else:
                submesh_1d = pybamm.SubMesh1D(combined_submesh_edges, first.coord_sys)

            # add in internal boundaries
            for index, part in enumerate(parts):
                if index > 0:
                    offset = (
                        part.min if isinstance(part, pybamm.SymbolicSubMesh1D) else 0
                    )
                    submesh_1d.internal_boundaries.append(part.edges[0] + offset)
                submesh_1d.internal_boundaries.extend(part.internal_boundaries)
            return submesh_1d
        elif isinstance(first, pybamm.SubMesh2D):
            parts_2d = self._submeshes_of_kind(submeshnames, pybamm.SubMesh2D)
            # If it's an lr concatenation, then we only need to concatenate the edges_lr
            if "left" in submeshnames[0] or "right" in submeshnames[-1]:
                combined_submesh_edges_lr = np.concatenate(
                    [first.edges_lr] + [part.edges_lr[1:] for part in parts_2d[1:]]
                )
                combined_submesh_edges_tb = first.edges_tb
            elif "top" in submeshnames[0] or "bottom" in submeshnames[-1]:
                combined_submesh_edges_tb = np.concatenate(
                    [first.edges_tb] + [part.edges_tb[1:] for part in parts_2d[1:]]
                )
                combined_submesh_edges_lr = first.edges_lr
            else:
                warnings.warn(
                    "Could not determine how to combine submeshes. Assuming left-right concatenation.",
                    stacklevel=2,
                )
                combined_submesh_edges_lr = np.concatenate(
                    [first.edges_lr] + [part.edges_lr[1:] for part in parts_2d[1:]]
                )
                combined_submesh_edges_tb = first.edges_tb
            submesh_2d = pybamm.SubMesh2D(
                combined_submesh_edges_lr, combined_submesh_edges_tb, first.coord_sys
            )

            # add in internal boundaries
            for i, (submeshname, part_2d) in enumerate(
                zip(submeshnames[1:], parts_2d[1:], strict=True), start=1
            ):
                if (
                    "left" in submeshname
                    or "left" in submeshnames[i - 1]
                    or "right" in submeshname
                ):
                    submesh_2d.internal_boundaries.append(part_2d.edges_lr[0])
                elif (
                    "top" in submeshname
                    or "top" in submeshnames[i - 1]
                    or "bottom" in submeshname
                ):
                    submesh_2d.internal_boundaries.append(part_2d.edges_tb[0])
                else:
                    warnings.warn(
                        "Could not determine how to combine submeshes. Assuming left-right concatenation.",
                        stacklevel=2,
                    )
                    submesh_2d.internal_boundaries.append(part_2d.edges_lr[0])
            return submesh_2d
        raise self._combine_error(submeshnames)

    def _combine_error(self, submeshnames: MeshKey) -> pybamm.GeometryError:
        """The error for combining submeshes of kinds that do not combine."""
        kinds = sorted({type(self[name]).__name__ for name in submeshnames})
        return pybamm.GeometryError(
            f"Cannot combine submeshes of types {kinds}: they must be all "
            "pybamm.SubMesh1D, all pybamm.SubMesh2D or all pybamm.UnstructuredSubMesh"
        )

    def _submeshes_of_kind(
        self, submeshnames: MeshKey, kind: type[SubMeshT]
    ) -> list[SubMeshT]:
        """
        Return the submeshes ``submeshnames``.

        Raises
        ------
        :class:`pybamm.GeometryError`
            If any of them is not an instance of ``kind``.
        """
        submeshes = [self[name] for name in submeshnames]
        of_kind = [submesh for submesh in submeshes if isinstance(submesh, kind)]
        if len(of_kind) < len(submeshes):
            raise self._combine_error(submeshnames)
        return of_kind

    def _unstructured_submeshes(self) -> dict[str, pybamm.UnstructuredSubMesh]:
        """Return the submeshes of the base domains that are unstructured, by domain."""
        unstructured: dict[str, pybamm.UnstructuredSubMesh] = {}
        for domain in self.base_domains:
            submesh = self[domain]
            if isinstance(submesh, pybamm.UnstructuredSubMesh):
                unstructured[domain] = submesh
        return unstructured

    def _compute_unstructured_interfaces(self) -> None:
        """
        For adjacent domains backed by :class:`UnstructuredSubMesh`, compute
        and store interface coupling data.

        Adjacency is derived from the geometry, not from the order domains
        appear in the geometry dict: two domains abut when the plane of one's
        ``"right"`` boundary faces coincides with the other's ``"left"``.
        """
        from pybamm.meshes.unstructured_submesh import (
            _geometric_tolerance,
            _share_coordinate_frame,
        )

        unstructured = self._unstructured_submeshes()
        for left_name, left_mesh in unstructured.items():
            if "right" not in left_mesh.boundary_faces:
                continue
            right_x = left_mesh.face_centroids[
                left_mesh.boundary_faces["right"], 0
            ].mean()
            for right_name, right_mesh in unstructured.items():
                if right_name == left_name:
                    continue
                if "left" not in right_mesh.boundary_faces:
                    continue
                if not _share_coordinate_frame(left_mesh, right_mesh):
                    continue
                left_x = right_mesh.face_centroids[
                    right_mesh.boundary_faces["left"], 0
                ].mean()
                if abs(right_x - left_x) > _geometric_tolerance(
                    [left_mesh, right_mesh]
                ):
                    continue
                try:
                    pybamm.compute_interface_data(
                        left_mesh,
                        right_mesh,
                        left_name=left_name,
                        right_name=right_name,
                    )
                except pybamm.GeometryError as error:
                    # No exception during Mesh.__init__: the model may never
                    # couple these domains. But a skipped interface carries no
                    # flux, so it must be visible rather than silent.
                    pybamm.logger.warning(
                        f"No interface coupling between {left_name!r} and "
                        f"{right_name!r}: {error}"
                    )

    def add_ghost_meshes(self) -> None:
        """
        Create meshes for potential ghost nodes on either side of each submesh, using
        self.submeshclass
        This will be useful for calculating the gradient with Dirichlet BCs.
        """
        # Get all submeshes relating to space (i.e. exclude time)
        submeshes = [
            (domain, submesh)
            for domain, submesh in self.items()
            if (
                len(domain) == 1
                and not isinstance(
                    submesh,
                    pybamm.SubMesh0D
                    | pybamm.ScikitSubMesh2D
                    | pybamm.ScikitFemSubMesh3D
                    | pybamm.UnstructuredSubMesh,
                )
            )
        ]
        for domain, submesh in submeshes:
            if isinstance(submesh, pybamm.SubMesh1D):
                self[domain[0] + "_left ghost cell"] = submesh.create_ghost_cell("left")
                self[domain[0] + "_right ghost cell"] = submesh.create_ghost_cell(
                    "right"
                )
            elif isinstance(submesh, pybamm.SubMesh2D):
                self[domain[0] + "_left ghost cell"] = submesh.create_ghost_cell("left")
                self[domain[0] + "_right ghost cell"] = submesh.create_ghost_cell(
                    "right"
                )
                self[domain[0] + "_bottom ghost cell"] = submesh.create_ghost_cell(
                    "bottom"
                )
                self[domain[0] + "_top ghost cell"] = submesh.create_ghost_cell("top")
            else:
                raise NotImplementedError(
                    "ghost cells not implemented for submeshes of dimension "
                    + str(submesh.dimension)
                )

    # geometry/submesh_types/var_pts are construction inputs; a Mesh reconstructs
    # from submesh_pts/base_domains/sub-meshes, so the coverage guard waives them.
    _serialise_derived_params = frozenset({"geometry", "submesh_types", "var_pts"})

    @property
    def geometry(self) -> dict[str, DomainGeometry]:
        return self._geometry

    @geometry.setter
    def geometry(self, geometry: dict[str, DomainGeometry]) -> None:
        self._geometry = geometry

    def to_json(self) -> dict[str, Any]:
        # Non-ghost single-domain sub-meshes travel through children (each is a
        # kernel-serialisable SubMesh); their domain keys ride alongside so
        # _from_json can re-key them.
        domains = [k for k in self if len(k) == 1 and "ghost cell" not in k[0]]
        return {
            "submesh_pts": self.submesh_pts,
            "base_domains": self.base_domains,
            "sub_mesh_domains": [k[0] for k in domains],
            "children": [self[k] for k in domains],
        }

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        instance = cls.__new__(cls)
        super(Mesh, instance).__init__()
        instance.submesh_pts = snippet["submesh_pts"]
        instance.base_domains = snippet["base_domains"]
        for domain, submesh in zip(
            snippet["sub_mesh_domains"], snippet["children"], strict=True
        ):
            if isinstance(submesh, pybamm.SubMesh1D):
                submesh._migrate_old_style_symbolic()
            instance[domain] = submesh
        # Interface data links two submeshes, so it is not serialised with either
        instance._compute_unstructured_interfaces()
        instance._relink_paired_interfaces()
        return instance

    def _relink_paired_interfaces(self) -> None:
        """Rebuild interfaces that graph auto-pairing found before the mesh was saved.

        Auto-pairing (``FiniteVolumeUnstructured``) tags matched faces
        ``iface_<other>`` on both submeshes, in matching order, and removes them from
        the ``left``/``right`` tags the 1D-stack recompute reads.
        """
        unstructured = self._unstructured_submeshes()
        for a_name, a_mesh in unstructured.items():
            for tag, a_faces in a_mesh.boundary_faces.items():
                b_name = tag.removeprefix("iface_")
                b_mesh = unstructured.get(b_name)
                if (
                    tag == b_name
                    or b_mesh is None
                    or b_name in a_mesh.interface_data
                    or f"iface_{a_name}" not in b_mesh.boundary_faces
                ):
                    continue
                pybamm.meshes.unstructured_submesh.link_paired_interface(
                    a_mesh,
                    b_mesh,
                    a_faces,
                    b_mesh.boundary_faces[f"iface_{a_name}"],
                    a_name,
                    b_name,
                )


class SubMesh:
    """
    Base submesh class.
    Contains the position of the nodes, the number of mesh points, and
    (optionally) information about the tab locations. Subclasses that accept limits
    depending on input parameters set ``supports_symbolic_limits = True``, as
    :class:`pybamm.SymbolicSubMesh1D` does.
    """

    supports_symbolic_limits = False
    # Set by each subclass
    coord_sys: str | None = None

    # Set by each subclass, through npts and dimension
    _npts: int | None = None
    _dimension: int | None = None
    # Set by each spatial method built with the mesh
    _npts_for_broadcast_to_nodes: int | None = None

    # Construction inputs re-derived from edges/coord_sys on decode, so the coverage
    # guard waives them. Inherited by all SubMesh subclasses. `tabs` is excluded: it
    # is handled by the kernel guard's missing-defaulted grace.
    _serialise_derived_params = frozenset({"lims", "npts", "position"})

    def __init__(self) -> None:
        pass

    @property
    def npts(self) -> int:
        """
        The number of points, where values are stored.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the subclass has not set it.
        """
        if self._npts is None:
            raise pybamm.NotSetUpError(f"{type(self).__name__} has not set npts")
        return self._npts

    @npts.setter
    def npts(self, value: int) -> None:
        self._npts = value

    @property
    def dimension(self) -> int:
        """
        The number of spatial dimensions.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the subclass has not set it.
        """
        if self._dimension is None:
            raise pybamm.NotSetUpError(f"{type(self).__name__} has not set dimension")
        return self._dimension

    @dimension.setter
    def dimension(self, value: int) -> None:
        self._dimension = value

    def __setstate__(
        self,
        state: dict[str, Any] | tuple[dict[str, Any] | None, dict[str, Any] | None],
    ) -> None:
        # Submeshes pickled before these were properties hold them under their own names
        if isinstance(state, tuple):
            dict_state, slot_state = state
            state = {} if dict_state is None else dict(dict_state)
            for name, value in (slot_state or {}).items():
                setattr(self, name, value)
        else:
            state = dict(state)
        for name in ("npts", "dimension", "npts_for_broadcast_to_nodes"):
            if name in state:
                state[f"_{name}"] = state.pop(name)
        vars(self).update(state)

    @property
    def npts_for_broadcast_to_nodes(self) -> int:
        """
        The number of points a variable broadcast to the nodes of this submesh takes.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If no spatial method has been built with the mesh.
        """
        if self._npts_for_broadcast_to_nodes is None:
            raise pybamm.NotSetUpError(
                f"{type(self).__name__} has no npts_for_broadcast_to_nodes until a "
                "spatial method is built with its mesh"
            )
        return self._npts_for_broadcast_to_nodes

    @npts_for_broadcast_to_nodes.setter
    def npts_for_broadcast_to_nodes(self, value: int) -> None:
        self._npts_for_broadcast_to_nodes = value

    @property
    def n_edges(self) -> int:
        """The number of edges, where fluxes are evaluated."""
        return self.npts + 1

    @classmethod
    def to_config(cls) -> dict[str, Any]:
        """Serialise this SubMesh class to a JSON-serialisable dict (for submesh_types)."""
        return Serialise.serialise_submesh_item(cls)

    @classmethod
    def from_config(cls, data: dict[str, Any]) -> type[Self]:
        """Deserialise a SubMesh class from a dict (class only, not instance)."""
        return Serialise.deserialise_submesh_item(data, return_class_only=True)


class MeshGenerator:
    """
    Base class for mesh generator objects that are used to generate submeshes.

    Parameters
    ----------

    submesh_type: :class:`pybamm.SubMesh`
        The type of submesh to use (e.g. Uniform1DSubMesh).
    submesh_params: dict, optional
        Contains any parameters required by the submesh.
    """

    def __init__(
        self,
        submesh_type: type[pybamm.SubMesh],
        submesh_params: dict[str, Any] | None = None,
    ) -> None:
        self.submesh_type: type[pybamm.SubMesh] = submesh_type
        self.submesh_params: dict[str, Any] = submesh_params or {}

    def __call__(
        self,
        lims: DomainGeometry,
        npts: SubMeshPointCounts,
    ) -> pybamm.SubMesh:
        # Submesh classes take different arguments, so the call is checked at run time
        build: Callable[..., pybamm.SubMesh] = self.submesh_type
        return build(lims, npts, **self.submesh_params)

    def __repr__(self) -> str:
        return f"Generator for {self.submesh_type.__name__}"

    def generator_params(self) -> dict[str, Any]:
        """
        Return the constructor arguments that rebuild this generator.

        A subclass with its own constructor must define its own
        ``generator_params`` and, if its constructor does not take these as
        keyword arguments, :meth:`from_generator_params`.

        Returns
        -------
        dict
            Keyword arguments for the generator's constructor. Empty for a
            generator built by ``MeshGenerator.__init__``, whose state is its
            submesh type and params.

        Raises
        ------
        pybamm.SerialisationError
            If the generator has its own constructor but does not define
            ``generator_params``.
        """
        if type(self).__init__ is not MeshGenerator.__init__:
            raise pybamm.SerialisationError(
                f"{type(self).__module__}.{type(self).__qualname__} does not "
                "define generator_params, so its settings cannot be serialised."
            )
        return {}

    @classmethod
    def from_generator_params(cls, params: dict[str, Any]) -> Self:
        """
        Rebuild a generator from the output of :meth:`generator_params`.

        Parameters
        ----------
        params : dict
            Keyword arguments for the generator's constructor.

        Returns
        -------
        MeshGenerator
            The rebuilt generator.
        """
        return cls(**params)

    def to_config(self) -> dict[str, Any]:
        """Serialise this MeshGenerator to a JSON-serialisable dict (for submesh_types)."""
        return Serialise.serialise_submesh_item(self)

    @staticmethod
    def from_config(data: dict[str, Any]) -> MeshGenerator:
        """Deserialise a MeshGenerator from a dict."""
        return Serialise.deserialise_submesh_item(data, return_class_only=False)
