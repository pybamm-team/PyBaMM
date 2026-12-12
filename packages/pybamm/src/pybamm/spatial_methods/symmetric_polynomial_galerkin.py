from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from numpy.polynomial import legendre

import pybamm
from pybamm.type_definitions import (
    BoundaryConditions,
    GeometryLimit,
    IntegrationDimension,
    SymbolDomains,
)


def _is_elementwise(symbol: pybamm.Symbol) -> bool:
    """
    Whether ``symbol`` acts on each entry of its operands, so evaluating it at other
    points means evaluating its operands there. Every operand is then a scalar or the
    size of the result; a matrix product or a concatenation can be too, but mixes
    entries.
    """
    return (
        bool(symbol.children)
        and not isinstance(symbol, (pybamm.MatrixMultiplication, pybamm.Concatenation))
        and all(child.size in (1, symbol.size) for child in symbol.children)
    )


class _Operators(NamedTuple):
    """Operators of a unit sphere; with radius R, gradients and divergences scale by
    1 / R."""

    to_edges: npt.NDArray[np.floating]
    to_nodes: npt.NDArray[np.floating]
    gradient: npt.NDArray[np.floating]
    divergence: npt.NDArray[np.floating]
    node_average: npt.NDArray[np.floating]
    edge_average: npt.NDArray[np.floating]
    center: npt.NDArray[np.floating]


@cache
def _operators(n_interior: int) -> _Operators:
    submesh = pybamm.SymmetricPolynomialGalerkin1DSubMesh
    gauss_rule = submesh.gauss_rule
    series = submesh.lagrange_series(n_interior)
    derivative = legendre.legder(series, scl=2)

    x, w = gauss_rule(2 * n_interior)
    edges = np.append(x, 1.0)
    u = 2 * edges**2 - 1
    to_edges = legendre.legvander(u, n_interior) @ series
    surface = np.eye(n_interior + 1)[-1]
    # the surface is the last node, so drop round-off that would couple every node
    to_edges[-1] = surface
    gradient = 2 * edges[:, None] * legendre.legvander(u, n_interior - 1) @ derivative

    values, slopes = to_edges[:-1], gradient[:-1]
    mass = values.T * w @ values
    divergence = np.linalg.solve(mass, np.column_stack([-slopes.T * w, 3 * surface]))
    # L2 projection onto the polynomials, which keeps the integral
    to_nodes = np.linalg.solve(mass, np.column_stack([values.T * w, 0 * surface]))
    operators = _Operators(
        to_edges=to_edges,
        to_nodes=to_nodes,
        gradient=gradient,
        divergence=divergence,
        node_average=w @ values,
        edge_average=np.append(w, 0.0),
        center=legendre.legvander(-np.ones(1), n_interior)[0] @ series,
    )
    for array in operators:
        array.setflags(write=False)
    return operators


class SymmetricPolynomialGalerkin(pybamm.SpatialMethod):
    """
    Galerkin method for diffusion in a sphere with zero flux at its centre
    :footcite:t:`Thiagarajan2023`. The state is the values at the nodes of a
    :class:`pybamm.SymmetricPolynomialGalerkin1DSubMesh` of a polynomial of degree
    ``npts - 1`` in :math:`r^2`. The weak form conserves mass exactly, and functions
    of the state multiplying a gradient are evaluated at the edges.

    Parameters
    ----------
    options : dict-like, optional
        A dictionary of options to be passed to the spatial method. This method has
        no options of its own.
    """

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(options)
        pybamm.citations.register("Thiagarajan2023")

    def _operators(
        self, domain: Sequence[str] | str
    ) -> tuple[GeometryLimit, _Operators]:
        submesh = self.mesh[domain]
        if not isinstance(submesh, pybamm.SymmetricPolynomialGalerkin1DSubMesh):
            raise pybamm.DiscretisationError(
                "SymmetricPolynomialGalerkin needs a "
                f"SymmetricPolynomialGalerkin1DSubMesh, but '{domain}' has a "
                f"{type(submesh).__name__}"
            )
        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
            radius = submesh.length
        else:
            radius = submesh.edges[-1]
        return radius, _operators(submesh.npts - 1)

    def _stack(self, block: npt.ArrayLike, domains: SymbolDomains) -> pybamm.Matrix:
        """``block`` for every particle in ``domains``, as one sparse matrix."""
        repeats = self._get_auxiliary_domain_repeats(domains)
        matrix = self._block_diagonal(np.atleast_2d(block), repeats)
        matrix.eliminate_zeros()
        return pybamm.Matrix(matrix)

    def _apply(
        self,
        block: npt.ArrayLike,
        domains: SymbolDomains,
        child: pybamm.Symbol,
        scale: GeometryLimit = 1.0,
    ) -> pybamm.Symbol:
        """``block`` times ``scale`` for every particle in ``domains``, on ``child``."""
        if isinstance(scale, pybamm.Symbol):
            return scale * (self._stack(block, domains) @ child)
        return self._stack(scale * np.asarray(block), domains) @ child

    def spatial_variable(self, symbol: pybamm.SpatialVariable) -> pybamm.Symbol:
        """
        The radius at the nodes or the edges. See
        :meth:`pybamm.SpatialMethod.spatial_variable`.
        """
        submesh = self.mesh[symbol.domain]
        if not isinstance(submesh, pybamm.SymbolicSubMesh1D):
            return super().spatial_variable(symbol)
        points = (
            submesh.edges if symbol.evaluates_on_edges("primary") else submesh.nodes
        )
        repeats = self._get_auxiliary_domain_repeats(symbol.domains)
        unit = pybamm.Vector(np.tile(points, repeats), domains=symbol.domains)
        return (submesh.length * unit).with_domains(symbol)

    def _to_edges(
        self, discretised_symbol: pybamm.Symbol, domains: SymbolDomains
    ) -> pybamm.Symbol:
        return self._evaluate_through(
            discretised_symbol,
            self._stack(self._operators(domains["primary"])[1].to_edges, domains),
        )

    def _evaluate_through(
        self, discretised_symbol: pybamm.Symbol, matrix: pybamm.Matrix
    ) -> pybamm.Symbol:
        """
        ``discretised_symbol`` at the points that ``matrix`` maps the nodes to.
        Element-wise operations are rebuilt on their mapped operands, so a function of
        the state is evaluated at the mapped state rather than interpolated.
        """

        def at_points(
            node: pybamm.Symbol, new_leaves: tuple[pybamm.Symbol, ...]
        ) -> pybamm.Symbol:
            if _is_elementwise(node):
                return pybamm.rebuild(node, new_leaves)
            if node.size == 1:
                return node
            if node.size != matrix.shape[1]:
                raise pybamm.DiscretisationError(
                    f"SymmetricPolynomialGalerkin cannot evaluate '{node.name}' at "
                    f"other points: it has {node.size} entries, but the nodes of its "
                    f"domain have {matrix.shape[1]}"
                )
            return matrix @ node

        return pybamm.tree_map(
            at_points, discretised_symbol, is_leaf=lambda s: not _is_elementwise(s)
        )

    def gradient(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """
        Gradient at the edges, from the polynomial through the nodal values. A
        Neumann condition at the surface sets the surface value of the gradient, and a
        Dirichlet condition replaces the surface value of the polynomial. See
        :meth:`pybamm.SpatialMethod.gradient`.
        """
        bcs = boundary_conditions.get(symbol, {})
        left, right = bcs.get("left"), bcs.get("right")
        if left is not None and not (
            left[1] == "Neumann" and left[0].is_constant() and left[0].evaluate() == 0
        ):
            raise pybamm.ModelError(
                "SymmetricPolynomialGalerkin needs zero flux at r = 0, "
                f"but '{symbol.name}' has the left boundary condition {left}"
            )
        domains = symbol.domains
        radius, operators = self._operators(domains["primary"])
        gradient, scale = operators.gradient, 1 / radius
        if right is None:
            return self._apply(gradient, domains, discretised_symbol, scale)
        value, kind = right
        if kind == "Neumann":
            surface, surface_scale = np.eye(gradient.shape[0])[:, -1:], 1.0
            gradient = np.vstack([gradient[:-1], np.zeros(gradient.shape[1])])
        elif kind == "Dirichlet":
            surface, surface_scale = gradient[:, -1:], scale
            gradient = np.column_stack([gradient[:, :-1], np.zeros(gradient.shape[0])])
        else:
            raise pybamm.ModelError(
                f"Boundary condition of type '{kind}' is not supported by "
                "SymmetricPolynomialGalerkin"
            )
        if value.evaluates_to_number():
            repeats = self._get_auxiliary_domain_repeats(domains)
            value = value * pybamm.Vector(np.ones(repeats))
        interior = self._apply(gradient, domains, discretised_symbol, scale)
        boundary = self._apply(surface, domains, value, surface_scale)
        return interior + boundary.with_domains(interior)

    def divergence(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """
        Divergence of a radial flux at the edges, in the weak form. See
        :meth:`pybamm.SpatialMethod.divergence`.
        """
        domains = symbol.domains
        radius, operators = self._operators(domains["primary"])
        return self._apply(
            operators.divergence, domains, discretised_symbol, 1 / radius
        )

    def laplacian(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """
        Laplacian, implemented as div(grad(.)). See
        :meth:`pybamm.SpatialMethod.laplacian`.
        """
        gradient = self.gradient(symbol, discretised_symbol, boundary_conditions)
        return self.divergence(symbol, gradient, boundary_conditions)

    def integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        integration_dimension: IntegrationDimension,
        integration_variable: list[pybamm.IndependentVariable],
    ) -> pybamm.Symbol:
        """
        Integral over the sphere, by the Gauss rule on the edges for edge quantities
        and of the polynomial through the nodal values otherwise. See
        :meth:`pybamm.SpatialMethod.integral`.
        """
        if integration_dimension != "primary":
            raise pybamm.DiscretisationError(
                "SymmetricPolynomialGalerkin only integrates over the particle radius"
            )
        radius, operators = self._operators(child.domains["primary"])
        if child.evaluates_on_edges("primary"):
            weights = operators.edge_average
        else:
            weights = operators.node_average
        return self._apply(
            4 / 3 * np.pi * weights, child.domains, discretised_child, radius**3
        )

    def boundary_value_or_flux(
        self,
        symbol: pybamm.BoundaryOperator,
        discretised_child: pybamm.Symbol,
        bcs: BoundaryConditions | None = None,
    ) -> pybamm.Symbol:
        """
        Value of the polynomial through the nodal values at the centre or the
        surface. See :meth:`pybamm.SpatialMethod.boundary_value_or_flux`.
        """
        child = symbol.child
        if isinstance(symbol, pybamm.BoundaryGradient) or child.evaluates_on_edges(
            "primary"
        ):
            raise pybamm.DiscretisationError(
                "SymmetricPolynomialGalerkin only takes boundary values of quantities "
                "at the nodes"
            )
        operators = self._operators(child.domains["primary"])[1]
        row = {"left": operators.center, "right": operators.to_edges[-1]}[symbol.side]
        out = self._evaluate_through(discretised_child, self._stack(row, child.domains))
        return out.with_domains(symbol)

    def process_binary_operators(
        self,
        bin_op: pybamm.BinaryOperator,
        left: pybamm.Symbol,
        right: pybamm.Symbol,
        disc_left: pybamm.Symbol,
        disc_right: pybamm.Symbol,
    ) -> pybamm.Symbol:
        """
        Discretise binary operators. When one child evaluates on the edges and the
        other on the nodes, the other is evaluated at the edges. An inner product of
        edge quantities is projected onto the nodes. See
        :meth:`pybamm.SpatialMethod.process_binary_operators`.
        """
        left_on_edges = left.evaluates_on_edges("primary")
        right_on_edges = right.evaluates_on_edges("primary")
        if left_on_edges and not right_on_edges:
            disc_right = self._to_edges(disc_right, bin_op.domains)
        elif right_on_edges and not left_on_edges:
            disc_left = self._to_edges(disc_left, bin_op.domains)
        out = pybamm.simplify_if_constant(bin_op.create_copy([disc_left, disc_right]))
        if isinstance(bin_op, pybamm.Inner) and (left_on_edges or right_on_edges):
            # an inner product evaluates on the nodes
            to_nodes = self._operators(bin_op.domains["primary"])[1].to_nodes
            out = self._stack(to_nodes, bin_op.domains) @ out
        return out
