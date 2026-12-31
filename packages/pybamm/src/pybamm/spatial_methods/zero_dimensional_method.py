#
# Spatial method for zero dimensional meshes
#
from __future__ import annotations

from typing import Any

import numpy as np

import pybamm
from pybamm.type_definitions import (
    BoundaryConditions,
    IntegrationDimension,
    IntegrationDirection,
)


class ZeroDimensionalSpatialMethod(pybamm.SpatialMethod):
    """
    A discretisation class for the zero dimensional mesh

    Parameters
    ----------
    mesh : :class: `pybamm.Mesh`
        Contains all the submeshes for discretisation
    """

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(options)

    def build(self, mesh: pybamm.Mesh) -> None:
        self._mesh = mesh

    def boundary_value_or_flux(
        self,
        symbol: pybamm.BoundaryOperator,
        discretised_child: pybamm.Symbol,
        bcs: BoundaryConditions | None = None,
    ) -> pybamm.Symbol:
        """
        In 0D, the boundary value is the identity operator.
        See :meth:`SpatialMethod.boundary_value_or_flux`
        """
        return discretised_child

    def mass_matrix(
        self, symbol: pybamm.Symbol, boundary_conditions: BoundaryConditions
    ) -> pybamm.Matrix:
        """
        Calculates the mass matrix for a spatial method. Since the spatial method is
        zero dimensional, this is simply the number 1.
        """
        return pybamm.Matrix(np.ones((1, 1)))

    def indefinite_integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        direction: IntegrationDirection,
    ) -> pybamm.Symbol:
        """
        Calculates the zero-dimensional indefinite integral.
        If 'direction' is forward, this is the identity operator.
        If 'direction' is backward, this is the negation operator.
        """
        if direction == "forward":
            return discretised_child
        elif direction == "backward":
            return -discretised_child
        raise pybamm.DiscretisationError(
            f"Cannot take an indefinite integral in direction '{direction}'; "
            "expected 'forward' or 'backward'"
        )

    def integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        integration_dimension: IntegrationDimension,
        integration_variable: list[pybamm.SpatialVariable],
    ) -> pybamm.Symbol:
        """
        Calculates the zero-dimensional integral, i.e. the identity operator
        """
        return discretised_child
