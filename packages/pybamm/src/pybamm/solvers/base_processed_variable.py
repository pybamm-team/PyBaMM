from __future__ import annotations

import abc

import numpy as np

import pybamm


class BaseProcessedVariable(abc.ABC):
    """
    Shared API for both 'on-demand' and 'computed' processed variables.
    """

    @abc.abstractmethod
    def __call__(self, **coords): ...

    @abc.abstractmethod
    def as_computed(self) -> pybamm.ProcessedVariableComputed: ...

    def update(
        self,
        other: BaseProcessedVariable,
        new_sol: pybamm.Solution,
    ) -> pybamm.ProcessedVariableComputed:
        """
        Return a *new* CPV that is `self` followed by `other`.
        Works no matter which concrete types we start with.
        """
        return self.as_computed()._concat(other.as_computed(), new_sol)

    def _check_start_time(self, t):
        """Reject interpolation before the solution starts, in any query order."""
        if np.any(np.asarray(t) < self.t_pts[0]):
            raise ValueError(
                "The interpolation points must be greater than or equal to the initial solution time"
            )

    def _mesh_at_inputs(self, mesh):
        """``mesh`` in physical coordinates for this solution's inputs."""
        at_inputs = getattr(mesh, "at_inputs", None)
        if at_inputs is None:
            return mesh
        meshes = [at_inputs(inputs) for inputs in self.all_inputs]
        if any(not np.array_equal(m.edges, meshes[0].edges) for m in meshes[1:]):
            raise ValueError(
                "The mesh depends on input parameters that differ between the input "
                "sets of this solution, so its variables have no single set of "
                "coordinates. Process the solution of each input set separately."
            )
        return meshes[0]

    def _first_axis_for_interp(self, points, entries):
        """
        The grid points and entries to interpolate on along the first axis. Values at
        the nodes or edges of a mesh with a :attr:`~pybamm.SubMesh1D.basis` are
        evaluated through it or its ``edge_basis``; otherwise each end is extended
        linearly by one point, so that interpolation reaches the boundaries.
        """
        if self.mesh.basis is not None:
            if len(points) == self.mesh.npts:
                return self.mesh.basis, entries
            if len(points) == len(self.mesh.edges):
                return self.mesh.edge_basis, entries
        points = np.concatenate(
            [[2 * points[0] - points[1]], points, [2 * points[-1] - points[-2]]]
        )
        entries = np.concatenate(
            [2 * entries[:1] - entries[1:2], entries, 2 * entries[-1:] - entries[-2:-1]]
        )
        return points, entries
