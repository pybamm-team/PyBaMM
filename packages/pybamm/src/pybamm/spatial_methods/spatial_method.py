from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal, TypeVar

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix, csr_matrix, eye, kron, vstack

import pybamm
from pybamm.expression_tree.operations.serialise import Serialise
from pybamm.type_definitions import (
    BoundaryConditions,
    BoundaryConditionsOf,
    IntegrationDimension,
    IntegrationDirection,
    SparseMatrix,
    SubMeshName,
    SymbolDomains,
)

SubMeshT = TypeVar("SubMeshT", bound="pybamm.SubMesh")


class SpatialMethod:
    """
    A general spatial methods class, with default (trivial) behaviour for some spatial
    operations.
    All spatial methods will follow the general form of SpatialMethod in
    that they contain a method for broadcasting variables onto a mesh,
    a gradient operator, and a divergence operator.
    """

    __slots__ = ["_mesh", "options"]

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        # Raw options, before validation: nested dicts, bools and strings
        self.options: dict[str, Any] = {
            "extrapolation": {
                "order": {"gradient": "quadratic", "value": "linear"},
                "use bcs": False,
            }
        }

        # update double-layered dict
        if options:
            for opt, val in options.items():
                if isinstance(val, dict):
                    self.options[opt].update(val)
                else:
                    self.options[opt] = val

        self._mesh: pybamm.Mesh | None = None

    def build(self, mesh: pybamm.Mesh) -> None:
        # add npts_for_broadcast to mesh domains for this particular discretisation
        for dom in mesh:
            mesh[dom].npts_for_broadcast_to_nodes = mesh[dom].npts
        self._mesh = mesh

    def _get_auxiliary_domain_repeats(self, domains: SymbolDomains) -> int:
        """
        Helper method to read the 'domain' meshes
        """
        mesh_pts = 1
        for level, dom in domains.items():
            if level != "primary" and dom:
                mesh_pts *= self.mesh[dom].npts
        return mesh_pts

    @staticmethod
    def _stack_rows(*blocks: SparseMatrix | None) -> SparseMatrix:
        """Stack the rows contributed by the selected boundary conditions."""
        return vstack([block for block in blocks if block is not None])

    @staticmethod
    def _block_diagonal(
        block: SparseMatrix | npt.NDArray[np.float64], repeats: int
    ) -> csr_matrix:
        """
        Place copies of a matrix along the diagonal.

        Parameters
        ----------
        block : array_like or sparse matrix
            The matrix to repeat.
        repeats : int
            The number of copies.

        Returns
        -------
        :class:`scipy.sparse.csr_matrix`
            The block-diagonal matrix, of shape ``(repeats * m, repeats * n)`` for an
            ``(m, n)`` block. It is in CSR format so that its rows can be sliced.
        """
        return csr_matrix(kron(eye(repeats, dtype=np.float64), block))

    @property
    def mesh(self) -> pybamm.Mesh:
        """
        The mesh the method was built with.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the method has not been built.
        """
        if self._mesh is None:
            raise pybamm.NotSetUpError(
                f"{type(self).__name__} has no mesh until it is built"
            )
        return self._mesh

    def _submesh(
        self, domains: str | Iterable[SubMeshName], submesh_class: type[SubMeshT]
    ) -> SubMeshT:
        """
        The submesh of ``domains``, which must be a ``submesh_class``.

        Parameters
        ----------
        domains : str or iterable of (str or tuple of str)
            The domain or domains of the submesh; a tuple among them is a group of
            domains, combined first.
        submesh_class : type
            The class the submesh must be.

        Returns
        -------
        :class:`pybamm.SubMesh`
            The submesh, as a ``submesh_class``.

        Raises
        ------
        :class:`pybamm.DiscretisationError`
            If the submesh is not a ``submesh_class``.
        """
        submesh = self.mesh[domains]
        if not isinstance(submesh, submesh_class):
            raise pybamm.DiscretisationError(
                f"{type(self).__name__} needs the domains {domains!r} to have a "
                f"{submesh_class.__name__}, but found a {type(submesh).__name__}"
            )
        return submesh

    def spatial_variable(self, symbol: pybamm.SpatialVariable) -> pybamm.Symbol:
        """
        Convert a :class:`pybamm.SpatialVariable` node to a linear algebra object that
        can be evaluated (here, a :class:`pybamm.Vector` on either the nodes or the
        edges).

        Parameters
        ----------
        symbol : :class:`pybamm.SpatialVariable`
            The spatial variable to be discretised.

        Returns
        -------
        :class:`pybamm.Vector`
            Contains the discretised spatial variable
        """
        symbol_mesh = self.mesh[symbol.domain]
        # A 0D submesh is the whole domain, so it has nodes and edges too
        if not isinstance(symbol_mesh, (pybamm.SubMesh1D, pybamm.SubMesh0D)):
            raise pybamm.DiscretisationError(
                f"{type(self).__name__} needs the domains {symbol.domain!r} to have "
                "a SubMesh1D or SubMesh0D, but found a "
                f"{type(symbol_mesh).__name__}"
            )
        repeats = self._get_auxiliary_domain_repeats(symbol.domains)
        if symbol.evaluates_on_edges("primary"):
            entries = np.tile(symbol_mesh.edges, repeats)
        else:
            entries = np.tile(symbol_mesh.nodes, repeats)
        return pybamm.Vector(entries, domains=symbol.domains)

    def broadcast(
        self, symbol: pybamm.Symbol, domains: SymbolDomains, broadcast_type: str
    ) -> pybamm.Symbol:
        """
        Broadcast symbol to a specified domain.

        Parameters
        ----------
        symbol : :class:`pybamm.Symbol`
            The symbol to be broadcasted
        domains : dict of strings
            The domains for broadcasting
        broadcast_type : str
            The type of broadcast: 'primary to node', 'primary to edges', 'secondary to
            nodes', 'secondary to edges', 'tertiary to nodes', 'tertiary to edges',
            'full to nodes' or 'full to edges'

        Returns
        -------
        broadcasted_symbol: class: `pybamm.Symbol`
            The discretised symbol of the correct size for the spatial method
        """
        domain = domains["primary"]
        primary_domain_size = self.mesh[domain].npts
        secondary_domain_size = self._get_auxiliary_domain_repeats(
            {"secondary": domains["secondary"]}
        )
        tertiary_domain_size = self._get_auxiliary_domain_repeats(
            {"tertiary": domains["tertiary"]}
        )
        auxiliary_domains_size = self._get_auxiliary_domain_repeats(domains)
        full_domain_size = primary_domain_size * auxiliary_domains_size
        if broadcast_type.endswith("to edges"):
            # the edges of the primary mesh, and one more point in each other domain
            primary_domain_size = self.mesh[domain].n_edges
            full_domain_size = primary_domain_size * auxiliary_domains_size
            secondary_domain_size += 1
            tertiary_domain_size += 1

        if broadcast_type.startswith("primary"):
            # Make copies of the child stacked on top of each other
            sub_vector = np.ones((primary_domain_size, 1))
            if symbol.shape_for_testing == ():
                # Carry `domains` on the broadcast vector itself so binary-op
                # simplifications can preserve the domain across rewrites.
                out = symbol * pybamm.Vector(sub_vector, domains=domains)
            else:
                # Repeat for secondary points
                matrix = self._block_diagonal(sub_vector, symbol.shape_for_testing[0])
                out = pybamm.Matrix(matrix) @ symbol
        elif broadcast_type.startswith("secondary"):
            # Make copies of the child stacked on top of each other
            identity = eye(symbol.shape[0])
            matrix = vstack([identity for _ in range(secondary_domain_size)])
            out = pybamm.Matrix(matrix) @ symbol
        elif broadcast_type.startswith("tertiary"):
            # Make copies of the child stacked on top of each other
            identity = eye(symbol.shape[0])
            matrix = vstack([identity for _ in range(tertiary_domain_size)])
            out = pybamm.Matrix(matrix) @ symbol
        elif broadcast_type.startswith("full"):
            out = symbol * pybamm.Vector(np.ones(full_domain_size), domains=domains)
        else:
            raise pybamm.DiscretisationError(
                f"Unknown broadcast type '{broadcast_type}'; expected one starting "
                "with 'primary', 'secondary', 'tertiary' or 'full'"
            )

        out = out.with_domains(domains)
        return out

    def gradient(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """
        Implements the gradient for a spatial method.

        Parameters
        ----------
        symbol: :class:`pybamm.Symbol`
            The symbol that we will take the gradient of.
        discretised_symbol: :class:`pybamm.Symbol`
            The discretised symbol of the correct size

        boundary_conditions : dict
            The boundary conditions of the model
            ({symbol: {"left": left bc, "right": right bc}})

        Returns
        -------
        :class: `pybamm.Array`
            Contains the result of acting the discretised gradient on
            the child discretised_symbol
        """
        raise NotImplementedError

    def divergence(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """
        Implements the divergence for a spatial method.

        Parameters
        ----------
        symbol: :class:`pybamm.Symbol`
            The symbol that we will take the gradient of.
        discretised_symbol: :class:`pybamm.Symbol`
            The discretised symbol of the correct size
        boundary_conditions : dict
            The boundary conditions of the model
            ({symbol: {"left": left bc, "right": right bc}})

        Returns
        -------
        :class: `pybamm.Array`
            Contains the result of acting the discretised divergence on
            the child discretised_symbol
        """
        raise NotImplementedError

    def laplacian(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """
        Implements the Laplacian for a spatial method.

        Parameters
        ----------
        symbol: :class:`pybamm.Symbol`
            The symbol that we will take the gradient of.
        discretised_symbol: :class:`pybamm.Symbol`
            The discretised symbol of the correct size
        boundary_conditions : dict
            The boundary conditions of the model
            ({symbol: {"left": left bc, "right": right bc}})

        Returns
        -------
        :class: `pybamm.Array`
            Contains the result of acting the discretised Laplacian on
            the child discretised_symbol
        """
        raise NotImplementedError

    def gradient_squared(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """
        Implements the inner product of the gradient with itself for a spatial method.

        Parameters
        ----------
        symbol: :class:`pybamm.Symbol`
            The symbol that we will take the gradient of.
        discretised_symbol: :class:`pybamm.Symbol`
            The discretised symbol of the correct size
        boundary_conditions : dict
            The boundary conditions of the model
            ({symbol: {"left": left bc, "right": right bc}})

        Returns
        -------
        :class: `pybamm.Array`
            Contains the result of taking the inner product of the result of acting
            the discretised gradient on the child discretised_symbol with itself
        """
        raise NotImplementedError

    def integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        integration_dimension: IntegrationDimension,
        integration_variable: list[pybamm.SpatialVariable],
    ) -> pybamm.Symbol:
        """
        Implements the integral for a spatial method.

        Parameters
        ----------
        child: :class:`pybamm.Symbol`
            The symbol to which is being integrated
        discretised_child: :class:`pybamm.Symbol`
            The discretised symbol of the correct size
        integration_dimension : str, optional
            The dimension in which to integrate (default is "primary")
        integration_variable : list of :class:`pybamm.SpatialVariable`
            The variables over which to integrate

        Returns
        -------
        :class: `pybamm.Array`
            Contains the result of acting the discretised integral on
            the child discretised_symbol
        """
        raise NotImplementedError

    def indefinite_integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        direction: IntegrationDirection,
    ) -> pybamm.Symbol:
        """
        Implements the indefinite integral for a spatial method.

        Parameters
        ----------
        child: :class:`pybamm.Symbol`
            The symbol to which is being integrated
        discretised_child: :class:`pybamm.Symbol`
            The discretised symbol of the correct size
        direction : str
            The direction of integration

        Returns
        -------
        :class: `pybamm.Array`
            Contains the result of acting the discretised indefinite integral on
            the child discretised_symbol
        """
        raise NotImplementedError

    def boundary_integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        region: str | None,
    ) -> pybamm.Symbol:
        """
        Implements the boundary integral for a spatial method.

        Parameters
        ----------
        child: :class:`pybamm.Symbol`
            The symbol to which is being integrated
        discretised_child: :class:`pybamm.Symbol`
            The discretised symbol of the correct size
        region: str
            The region of the boundary over which to integrate. If region is None
            (default) the integration is carried out over the entire boundary. If
            region is `negative tab` or `positive tab` then the integration is only
            carried out over the appropriate part of the boundary corresponding to
            the tab.

        Returns
        -------
        :class: `pybamm.Array`
            Contains the result of acting the discretised boundary integral on
            the child discretised_symbol
        """
        raise NotImplementedError

    def delta_function(
        self, symbol: pybamm.DeltaFunction, discretised_symbol: pybamm.Symbol
    ) -> pybamm.Symbol:
        """
        Implements the delta function on the approriate side for a spatial method.

        Parameters
        ----------
        symbol: :class:`pybamm.Symbol`
            The symbol to which is being integrated
        discretised_symbol: :class:`pybamm.Symbol`
            The discretised symbol of the correct size
        """
        raise NotImplementedError

    def internal_neumann_condition(
        self,
        left_symbol_disc: pybamm.Symbol,
        right_symbol_disc: pybamm.Symbol,
        left_mesh: pybamm.SubMesh,
        right_mesh: pybamm.SubMesh,
    ) -> pybamm.Symbol:
        """
        A method to find the internal Neumann conditions between two symbols
        on adjacent subdomains.

        Parameters
        ----------
        left_symbol_disc : :class:`pybamm.Symbol`
            The discretised symbol on the left subdomain
        right_symbol_disc : :class:`pybamm.Symbol`
            The discretised symbol on the right subdomain
        left_mesh : list
            The mesh on the left subdomain
        right_mesh : list
            The mesh on the right subdomain
        """

        raise NotImplementedError

    def set_internal_bcs_for_concat(
        self,
        disc: pybamm.Discretisation,
        var: pybamm.Concatenation,
        children: list[pybamm.Symbol],
        outer_bcs: BoundaryConditionsOf,
    ) -> dict[pybamm.Symbol, BoundaryConditionsOf] | None:
        """
        Hook for spatial methods that own their internal-BC logic for
        concatenated variables (e.g. graph topologies on unstructured
        meshes).

        Parameters
        ----------
        disc : :class:`pybamm.Discretisation`
            The discretisation, for processing child symbols
        var : :class:`pybamm.Concatenation`
            The concatenated variable whose boundary conditions are being set
        children : list of :class:`pybamm.Symbol`
            The orphaned children of ``var``
        outer_bcs : dict
            The user-supplied boundary conditions for ``var``,
            ``{side: (value, type)}``

        Returns
        -------
        dict or None
            ``{child: {side: (value, type)}}`` to replace the default
            1D-stack pairwise routine, or ``None`` to use it.
        """
        return None

    def boundary_value_or_flux(
        self,
        symbol: pybamm.BoundaryOperator,
        discretised_child: pybamm.Symbol,
        bcs: BoundaryConditions | None = None,
    ) -> pybamm.Symbol:
        """
        Returns the boundary value or flux using the appropriate expression for the
        spatial method. To do this, we create a sparse vector 'bv_vector' that extracts
        either the first (for side="left") or last (for side="right") point from
        'discretised_child'.

        Parameters
        ----------
        symbol: :class:`pybamm.Symbol`
            The boundary value or flux symbol
        discretised_child : :class:`pybamm.StateVector`
            The discretised variable from which to calculate the boundary value
        bcs : dict (optional)
            The boundary conditions. If these are supplied and "use bcs" is True in
            the options, then these will be used to improve the accuracy of the
            extrapolation.

        Returns
        -------
        :class:`pybamm.MatrixMultiplication`
            The variable representing the surface value.
        """

        if bcs is None:
            bcs = {}
        if self._get_auxiliary_domain_repeats(discretised_child.domains) > 1:
            raise NotImplementedError("Cannot process 2D symbol in base spatial method")
        if isinstance(symbol, pybamm.BoundaryGradient):
            raise TypeError("Cannot process BoundaryGradient in base spatial method")
        n = sum(self.mesh[dom].npts for dom in discretised_child.domain)
        if symbol.side == "left":
            # coo_matrix takes inputs (data, (row, col)) and puts data[i] at the point
            # (row[i], col[i]) for each index of data. Here we just want a single point
            # with value 1 at (0,0).
            # Convert to a csr_matrix to allow indexing and other functionality
            left_vector = csr_matrix(coo_matrix(([1.0], ([0], [0])), shape=(1, n)))
            bv_vector = pybamm.Matrix(left_vector)
        elif symbol.side == "right":
            # as above, but now we want a single point with value 1 at (0, n-1)
            right_vector = csr_matrix(coo_matrix(([1.0], ([0], [n - 1])), shape=(1, n)))
            bv_vector = pybamm.Matrix(right_vector)
        else:
            raise pybamm.DiscretisationError(
                f"Cannot take the boundary value or flux on side '{symbol.side}'; "
                "expected 'left' or 'right'"
            )

        out = bv_vector @ discretised_child
        # boundary value removes domain
        out = out.without_domains()
        return out

    def evaluate_at(
        self,
        symbol: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        position: pybamm.Scalar,
    ) -> pybamm.Symbol:
        """
        Returns the symbol evaluated at a given position in space.

        Parameters
        ----------
        symbol: :class:`pybamm.Symbol`
            The boundary value or flux symbol
        discretised_child : :class:`pybamm.StateVector`
            The discretised variable from which to calculate the boundary value
        position : :class:`pybamm.Scalar`
            The point in one-dimensional space at which to evaluate the symbol.

        Returns
        -------
        :class:`pybamm.MatrixMultiplication`
            The variable representing the value at the given point.
        """
        raise NotImplementedError

    def definite_integral_matrix(
        self,
        child: pybamm.Symbol,
        vector_type: Literal["row", "column"] = "row",
    ) -> pybamm.Symbol:
        """
        Matrix for the definite integral over the whole domain.

        Parameters
        ----------
        child : :class:`pybamm.Symbol`
            The symbol being integrated.
        vector_type : str, optional
            Whether to return a row or column vector (default is row).

        Returns
        -------
        :class:`pybamm.Symbol`
            The definite integral matrix.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement definite_integral_matrix"
        )

    def one_dimensional_integral(
        self,
        symbol: pybamm.Symbol,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        integration_domain: list[str],
        direction: Literal["lr", "tb"],
    ) -> pybamm.Symbol:
        """
        Integral over the edges of one dimension of a 2D domain.

        Parameters
        ----------
        symbol : :class:`pybamm.Symbol`
            The symbol being integrated.
        child : :class:`pybamm.Symbol`
            The undiscretised child of ``symbol``.
        discretised_child : :class:`pybamm.Symbol`
            The discretised child.
        integration_domain : list of str
            The domain over whose edges to integrate.
        direction : str
            Direction in which to integrate (``"lr"`` or ``"tb"``).

        Returns
        -------
        :class:`pybamm.Symbol`
            The discretised integral.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement one_dimensional_integral"
        )

    def node_to_edge(
        self,
        discretised_symbol: pybamm.Symbol,
        method: Literal["arithmetic", "harmonic"] = "arithmetic",
        direction: Literal["lr", "tb"] = "lr",
    ) -> pybamm.Symbol:
        """
        Convert a discretised symbol evaluated on cell nodes to cell edges.

        Parameters
        ----------
        discretised_symbol : :class:`pybamm.Symbol`
            The discretised symbol evaluated on nodes.
        method : str, optional
            The averaging method (default is ``"arithmetic"``).
        direction : str, optional
            Direction of the edges for a 2D domain (default is ``"lr"``).

        Returns
        -------
        :class:`pybamm.Symbol`
            The discretised symbol evaluated on edges.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement node_to_edge"
        )

    def upwind_or_downwind(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        bcs: BoundaryConditions,
        direction: Literal["upwind", "downwind"] | None,
        tb_direction: Literal["upwind", "downwind"] | None = None,
        /,
    ) -> pybamm.Symbol:
        """
        Discretise an upwinding or downwinding operator.

        Parameters
        ----------
        symbol : :class:`pybamm.Symbol`
            The symbol being upwinded or downwinded.
        discretised_symbol : :class:`pybamm.Symbol`
            The discretised symbol.
        bcs : dict
            The boundary conditions of the model.
        direction : str or None
            Direction in which to apply the operator.
        tb_direction : str or None, optional
            Top-bottom direction for a 2D operator (default is None).

        Returns
        -------
        :class:`pybamm.Symbol`
            The discretised operator.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement upwind_or_downwind"
        )

    def mass_matrix(
        self, symbol: pybamm.Symbol, boundary_conditions: BoundaryConditions
    ) -> pybamm.Matrix:
        """
        Calculates the mass matrix for a spatial method.

        Parameters
        ----------
        symbol: :class:`pybamm.Variable`
            The variable corresponding to the equation for which we are
            calculating the mass matrix.
        boundary_conditions : dict
            The boundary conditions of the model
            ({symbol: {"left": left bc, "right": right bc}})

        Returns
        -------
        :class:`pybamm.Matrix`
            The (sparse) mass matrix for the spatial method.
        """
        # NOTE: for different spatial methods the matrix may need to be adjusted
        # to account for Dirichlet boundary conditions. Here, we just have the default
        # behaviour that the mass matrix is the identity.

        # Get submesh
        submesh = self.mesh[symbol.domain]

        # Get number of points in primary dimension
        n = submesh.npts

        # Create mass matrix for primary dimension
        prim_mass = eye(n, dtype=np.float64)

        # Get number of points in secondary dimension
        second_dim_repeats = self._get_auxiliary_domain_repeats(symbol.domains)

        # CSR, as required by some solvers
        mass = self._block_diagonal(prim_mass, second_dim_repeats)
        return pybamm.Matrix(mass)

    def boundary_mass_matrix(
        self, symbol: pybamm.Symbol, boundary_conditions: BoundaryConditions
    ) -> pybamm.Matrix:
        """
        Calculates the mass matrix assembled over the domain boundary.

        Parameters
        ----------
        symbol : :class:`pybamm.Variable`
            The variable corresponding to the equation.
        boundary_conditions : dict
            The boundary conditions of the model.

        Returns
        -------
        :class:`pybamm.Matrix`
            The boundary mass matrix for the spatial method.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement boundary_mass_matrix"
        )

    def process_binary_operators(
        self,
        bin_op: pybamm.BinaryOperator,
        left: pybamm.Symbol,
        right: pybamm.Symbol,
        disc_left: pybamm.Symbol,
        disc_right: pybamm.Symbol,
    ) -> pybamm.Symbol:
        """Discretise binary operators in model equations. Default behaviour is to
        return a new binary operator with the discretised children.

        Parameters
        ----------
        bin_op : :class:`pybamm.BinaryOperator`
            Binary operator to discretise
        left : :class:`pybamm.Symbol`
            The left child of `bin_op`
        right : :class:`pybamm.Symbol`
            The right child of `bin_op`
        disc_left : :class:`pybamm.Symbol`
            The discretised left child of `bin_op`
        disc_right : :class:`pybamm.Symbol`
            The discretised right child of `bin_op`

        Returns
        -------
        :class:`pybamm.BinaryOperator`
            Discretised binary operator

        """
        # Don't want to copy the domains, so use _binary_new_copy
        return bin_op._binary_new_copy(disc_left, disc_right)

    def concatenation(self, disc_children: list[pybamm.Symbol]) -> pybamm.Symbol:
        """Discrete concatenation object.

        Parameters
        ----------
        disc_children : list
            List of discretised children

        Returns
        -------
        :class:`pybamm.DomainConcatenation`
            Concatenation of the discretised children
        """
        return pybamm.domain_concatenation(disc_children, self.mesh)

    def to_config(self) -> dict[str, Any]:
        """Serialise this spatial method to a JSON-serialisable dict."""
        return Serialise.serialise_spatial_method_item(self)

    @staticmethod
    def from_config(data: dict[str, Any]) -> SpatialMethod:
        """Deserialise a spatial method from a dict."""
        return Serialise.deserialise_spatial_method_item(data)
