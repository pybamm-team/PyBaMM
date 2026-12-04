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

    def _first_axis_for_interp(self, points, entries):
        """
        The grid points and entries to interpolate on along the first axis. Values at
        the nodes of a mesh with a :attr:`~pybamm.SubMesh1D.basis` are evaluated
        through it; otherwise each end is extended linearly by one point, so that
        interpolation reaches the boundaries.
        """
        if self.mesh.basis is not None and len(points) == self.mesh.npts:
            return self.mesh.basis, entries
        points = np.concatenate(
            [[2 * points[0] - points[1]], points, [2 * points[-1] - points[-2]]]
        )
        entries = np.concatenate(
            [2 * entries[:1] - entries[1:2], entries, 2 * entries[-1:] - entries[-2:-1]]
        )
        return points, entries
