#
# Finite Volume discretisation class
#
from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, Never, Self, overload

import numpy as np
from scipy.sparse import (
    block_diag,
    coo_matrix,
    csr_matrix,
    diags,
    eye,
    hstack,
    spdiags,
    vstack,
)

import pybamm
from pybamm.type_definitions import (
    BoundaryConditions,
    BoundaryConditionsOf,
    IntegrationDimension,
    SubMeshName,
    SymbolDomains,
)

if TYPE_CHECKING:
    from pybamm.type_definitions import SparseMatrix


class FiniteVolume2D(pybamm.SpatialMethod):
    """
    A class which implements the steps specific to the finite volume method during
    discretisation.

    .. deprecated:: 26.11
        Use :class:`pybamm.FiniteVolumeUnstructured` instead.

    For broadcast and mass_matrix, we follow the default behaviour from SpatialMethod.

    Parameters
    ----------
    options : dict-like, optional
        A dictionary of options to be passed to the spatial method. The only option
        currently available is "extrapolation", which has options for "order" and "use_bcs".
        It sets the order separately for `pybamm.BoundaryValue` and `pybamm.BoundaryGradient`.
        Default is "linear" for the value and quadratic for the gradient.
    """

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        warnings.warn(
            "FiniteVolume2D is deprecated and will be removed in a future release. "
            "Use pybamm.FiniteVolumeUnstructured instead; see "
            "https://github.com/pybamm-team/PyBaMM/issues/5938.",
            DeprecationWarning,
            stacklevel=pybamm.util.user_stacklevel(),
        )
        super().__init__(options)

    @classmethod
    def _without_warning(cls, options: dict[str, Any] | None = None) -> Self:
        """Construct an instance without emitting the deprecation warning."""
        # A subclass's own constructor must run, so it warns like any other use
        if cls is not FiniteVolume2D:
            return cls(options=options)
        instance = cls.__new__(cls)
        super(FiniteVolume2D, instance).__init__(options)
        return instance

    @staticmethod
    def _edge_direction(symbol: pybamm.Symbol) -> Literal["lr", "tb"]:
        """lr/tb direction for edge-averaging binary-op children."""
        directions = FiniteVolume2D._edge_directions(symbol)
        if len(directions) != 1:
            raise pybamm.DiscretisationError(
                f"Cannot determine a single lr/tb edge direction for {symbol!r}"
            )
        return directions.pop()

    @staticmethod
    def _edge_directions(symbol: pybamm.Symbol) -> set[Literal["lr", "tb"]]:
        """Directions of the edge-valued leaves (Component, Magnitude, NodeToEdge2D)."""
        if not symbol.evaluates_on_edges("primary"):
            return set()
        if isinstance(symbol, pybamm.Component):
            if symbol.index not in (0, 1):
                raise pybamm.DiscretisationError(
                    f"Component index {symbol.index} is not a 2D lr/tb direction"
                )
            return {("lr", "tb")[symbol.index]}
        if isinstance(symbol, pybamm.Magnitude | pybamm.NodeToEdge2D):
            return {symbol.direction}
        return set().union(
            *(FiniteVolume2D._edge_directions(child) for child in symbol.children)
        )

    def build(self, mesh: pybamm.Mesh) -> None:
        super().build(mesh)

        # add npts_for_broadcast to mesh domains for this particular discretisation
        for dom in mesh:
            mesh[dom].npts_for_broadcast_to_nodes = mesh[dom].npts

        # Node-to-edge shifts and boundary extrapolation use two nodes per direction;
        # ghost cells are one node thick by construction
        for dom, submesh in mesh.items():
            if not isinstance(submesh, pybamm.SubMesh2D) or any(
                "ghost cell" in d for d in dom
            ):
                continue
            for direction in ["lr", "tb"]:
                npts = getattr(submesh, f"npts_{direction}")
                if npts < 2:
                    raise pybamm.DiscretisationError(
                        "FiniteVolume2D requires at least 2 nodes in the "
                        f"'{direction}' direction of domain {list(dom)}, but the mesh "
                        f"has {npts}. Increase the number of mesh points, or use "
                        "a one-dimensional model if the problem does not vary in "
                        "this direction."
                    )

    def spatial_variable(self, symbol: pybamm.SpatialVariable) -> pybamm.Symbol:
        """
        Creates a discretised spatial variable compatible with
        the FiniteVolume method.

        Parameters
        ----------
        symbol : :class:`pybamm.SpatialVariable`
            The spatial variable to be discretised.

        Returns
        -------
        :class:`pybamm.Vector`
            Contains the discretised spatial variable
        """
        symbol_mesh = self._submesh(symbol.domain, pybamm.SubMesh2D)
        symbol_direction = symbol.direction
        if symbol_mesh.dimension != 2:
            raise ValueError(f"Spatial variable {symbol} is not in 2D")
        repeats = self._get_auxiliary_domain_repeats(symbol.domains)
        # Vector should be size npts_lr x npts_tb
        # Do LR first, then TB
        if symbol.evaluates_on_edges("primary"):
            if symbol.direction == "lr":
                LR, TB = np.meshgrid(symbol_mesh.edges_lr, symbol_mesh.nodes_tb)
                lr = LR.flatten()
                tb = TB.flatten()
            elif symbol.direction == "tb":
                LR, TB = np.meshgrid(symbol_mesh.nodes_lr, symbol_mesh.edges_tb)
                lr = LR.flatten()
                tb = TB.flatten()
            else:
                raise ValueError(f"Direction {symbol.direction} not supported")
        else:
            LR, TB = np.meshgrid(symbol_mesh.nodes_lr, symbol_mesh.nodes_tb)
            lr = LR.flatten()
            tb = TB.flatten()
        if symbol_direction == "lr":
            entries = np.tile(lr, repeats)
        elif symbol_direction == "tb":
            entries = np.tile(tb, repeats)
        else:
            raise ValueError(f"Direction {symbol_direction} not supported")
        return pybamm.Vector(entries, domains=symbol.domains)

    def _gradient(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
        direction: Literal["lr", "tb"],
    ) -> pybamm.Symbol:
        """
        Gradient with a specific direction (lr or tb)
        """
        domain: Sequence[SubMeshName] = symbol.domain

        # Add Dirichlet boundary conditions, if defined
        if direction == "lr":
            relevant_bcs = ["left", "right"]
        elif direction == "tb":
            relevant_bcs = ["top", "bottom"]
        else:
            raise ValueError(f"Direction {direction} not supported")

        if symbol in boundary_conditions:
            bcs = {
                key: boundary_conditions[symbol][key]
                for key in relevant_bcs
                if key in boundary_conditions[symbol]
            }
            if any(bc[1] == "Dirichlet" for bc in bcs.values()):
                # add ghost nodes and update domain
                discretised_symbol, domain = self.add_ghost_nodes(
                    symbol, discretised_symbol, bcs
                )
        gradient_matrix = self.gradient_matrix(domain, symbol.domains, direction)

        grad = gradient_matrix @ discretised_symbol
        grad = grad.with_domains(symbol)

        # Add Neumann boundary conditions, if defined
        if symbol in boundary_conditions:
            bcs = {
                key: boundary_conditions[symbol][key]
                for key in relevant_bcs
                if key in boundary_conditions[symbol]
            }
            if any(bc[1] == "Neumann" for bc in bcs.values()):
                grad = self.add_neumann_values(symbol, grad, bcs, domain)

        return grad

    def gradient(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """
        Matrix-vector multiplication to implement the gradient operator.
        See :meth:`pybamm.SpatialMethod.gradient`
        """
        # Multiply by gradient matrix
        grad_lr = self._gradient(symbol, discretised_symbol, boundary_conditions, "lr")
        grad_lr = grad_lr._replace(_edges_direction="lr")
        grad_tb = self._gradient(symbol, discretised_symbol, boundary_conditions, "tb")
        grad_tb = grad_tb._replace(_edges_direction="tb")
        grad = pybamm.VectorField(grad_lr, grad_tb)
        return grad

    def gradient_matrix(
        self,
        domain: Sequence[SubMeshName],
        domains: SymbolDomains,
        direction: Literal["lr", "tb"],
    ) -> pybamm.Matrix:
        """
        Gradient matrix for finite volumes in the appropriate domain.
        Equivalent to grad(y) = (y[1:] - y[:-1])/dx

        Parameters
        ----------
        domains : list
            The domain in which to compute the gradient matrix, including ghost nodes

        Returns
        -------
        :class:`pybamm.Matrix`
            The (sparse) finite volume gradient matrix for the domain
        """
        # Create appropriate submesh by combining submeshes in primary domain
        submesh = self._submesh(domain, pybamm.SubMesh2D)

        # Create matrix using submesh
        n_lr = submesh.npts_lr
        n_tb = submesh.npts_tb
        e_lr = 1 / submesh.d_nodes_lr
        e_tb = 1 / submesh.d_nodes_tb
        if direction == "lr":
            sub_matrix = diags([-e_lr, e_lr], [0, 1], shape=((n_lr - 1), n_lr))
            sub_matrix = block_diag((sub_matrix,) * n_tb)
        elif direction == "tb":
            e_tb = np.repeat(e_tb, n_lr)
            sub_matrix = diags(
                [-e_tb, e_tb], [0, n_lr], shape=(n_lr * (n_tb - 1), n_lr * n_tb)
            )

        # number of repeats
        second_dim_repeats = self._get_auxiliary_domain_repeats(domains)

        # generate full matrix from the submatrix
        matrix = self._block_diagonal(sub_matrix, second_dim_repeats)
        return pybamm.Matrix(matrix)

    def divergence(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """Matrix-vector multiplication to implement the divergence operator.
        See :meth:`pybamm.SpatialMethod.divergence`

        For rank-1 tensors (VectorField), returns a scalar.
        For rank-2 tensors (TensorField), applies divergence row-wise to return a vector.
        """
        # Check if it's a rank-2 tensor (returns vector) or rank-1/VectorField (returns scalar)
        if (
            isinstance(discretised_symbol, pybamm.TensorField)
            and discretised_symbol.rank == 2
        ):
            # Tensor divergence: div(T)_i = sum_j d(T_ij)/dx_j
            # For 2D: result_lr = d(T[0,0])/dx + d(T[0,1])/dy
            #         result_tb = d(T[1,0])/dx + d(T[1,1])/dy
            div_row0 = self._divergence_of_tensor_row(
                symbol, discretised_symbol[0, 0], discretised_symbol[0, 1]
            )
            div_row1 = self._divergence_of_tensor_row(
                symbol, discretised_symbol[1, 0], discretised_symbol[1, 1]
            )

            return pybamm.VectorField(div_row0, div_row1)
        elif isinstance(discretised_symbol, pybamm.VectorField):
            return self._divergence_of_vector(symbol, discretised_symbol)
        else:
            raise pybamm.DiscretisationError(
                f"Cannot take the divergence of a "
                f"{type(discretised_symbol).__name__}; expected a VectorField or a "
                "rank-2 TensorField"
            )

    def _divergence_of_vector(
        self, symbol: pybamm.Symbol, discretised_symbol: pybamm.VectorField
    ) -> pybamm.Symbol:
        """Divergence of a vector field (edge-evaluated), returning a scalar."""
        divergence_matrix_lr = self.divergence_matrix(symbol.domains, "lr")
        divergence_matrix_tb = self.divergence_matrix(symbol.domains, "tb")

        grad_lr = discretised_symbol.lr_field
        grad_tb = discretised_symbol.tb_field

        div_lr = divergence_matrix_lr @ grad_lr
        div_tb = divergence_matrix_tb @ grad_tb

        return div_lr + div_tb

    def _divergence_of_tensor_row(
        self,
        symbol: pybamm.Symbol,
        component_lr: pybamm.Symbol,
        component_tb: pybamm.Symbol,
    ) -> pybamm.Symbol:
        """Divergence of a tensor row (node-evaluated components), returning a scalar.

        Computes d(component_lr)/dx + d(component_tb)/dy.
        Components are on nodes, so we convert to edges first, then apply divergence.
        """
        divergence_matrix_lr = self.divergence_matrix(symbol.domains, "lr")
        divergence_matrix_tb = self.divergence_matrix(symbol.domains, "tb")

        # Convert node-evaluated components to edges
        component_lr_edge = self.node_to_edge(
            component_lr, method="arithmetic", direction="lr"
        )
        component_tb_edge = self.node_to_edge(
            component_tb, method="arithmetic", direction="tb"
        )

        # Apply divergence matrices
        div_lr = divergence_matrix_lr @ component_lr_edge
        div_tb = divergence_matrix_tb @ component_tb_edge

        return div_lr + div_tb

    def divergence_matrix(
        self, domains: SymbolDomains, direction: Literal["lr", "tb"]
    ) -> pybamm.Matrix:
        """
        Divergence with a specific direction (lr or tb)
        """
        submesh = self._submesh(domains["primary"], pybamm.SubMesh2D)
        n_lr = submesh.npts_lr
        n_tb = submesh.npts_tb
        e_lr = 1 / submesh.d_edges_lr
        e_tb = 1 / submesh.d_edges_tb
        if direction == "lr":
            sub_matrix = diags([-e_lr, e_lr], [0, 1], shape=(n_lr, n_lr + 1))
            sub_matrix = block_diag((sub_matrix,) * n_tb)
        elif direction == "tb":
            e_tb = np.repeat(e_tb, n_lr + 1)
            sub_matrix = diags(
                [-e_tb, e_tb], [0, n_lr], shape=(n_lr * n_tb, n_lr * (n_tb + 1))
            )
        return pybamm.Matrix(sub_matrix)

    def integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        integration_dimension: IntegrationDimension,
        integration_variable: list[pybamm.SpatialVariable],
    ) -> pybamm.Symbol:
        """matrix-vector product to implement the integral operator."""
        integration_matrix = self.definite_integral_matrix(
            child,
            integration_dimension=integration_dimension,
            integration_variable=integration_variable,
        )
        if len(integration_variable) > 1:
            dir_1 = self._integration_direction(integration_variable[0])
            dir_2 = integration_variable[1].direction
            if dir_1 == dir_2:
                raise ValueError(
                    "Integration variables must be in different directions"
                )
            else:
                one_dimensional_matrix = self.one_dimensional_integral_matrix(
                    child, dir_1
                )
                integration_matrix = one_dimensional_matrix @ integration_matrix
        else:
            pass
        domains = child.domains
        second_dim_repeats = self._get_auxiliary_domain_repeats(domains)
        integration_matrix = self._block_diagonal(
            integration_matrix, second_dim_repeats
        )
        return pybamm.Matrix(integration_matrix) @ discretised_child

    def laplacian(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """
        Laplacian operator, implemented as div(grad(.))
        See :meth:`pybamm.SpatialMethod.laplacian`
        """
        grad = self.gradient(symbol, discretised_symbol, boundary_conditions)
        return self.divergence(grad, grad, boundary_conditions)

    @staticmethod
    def _integration_direction(
        variable: pybamm.SpatialVariable,
    ) -> Literal["lr", "tb"]:
        """
        The direction of ``variable``, which must be ``"lr"`` or ``"tb"``.

        Parameters
        ----------
        variable : :class:`pybamm.SpatialVariable`
            The spatial variable to integrate over.

        Returns
        -------
        str
            The direction, ``"lr"`` or ``"tb"``.

        Raises
        ------
        :class:`pybamm.DiscretisationError`
            If the direction is neither ``"lr"`` nor ``"tb"``.
        """
        direction = variable.direction
        if direction not in ("lr", "tb"):
            raise pybamm.DiscretisationError(
                f"Cannot integrate over a spatial variable in direction "
                f"'{direction}'; expected 'lr' or 'tb'"
            )
        return direction

    # A DefiniteIntegralVector supplies no spatial variable, so it cannot select a 2D axis.
    @overload
    def definite_integral_matrix(
        self,
        child: pybamm.Symbol,
        vector_type: str = "row",
        integration_dimension: IntegrationDimension = "primary",
        integration_variable: None = None,
    ) -> Never: ...

    @overload
    def definite_integral_matrix(
        self,
        child: pybamm.Symbol,
        vector_type: str = "row",
        integration_dimension: IntegrationDimension = "primary",
        *,
        integration_variable: list[pybamm.SpatialVariable],
    ) -> SparseMatrix: ...

    @overload
    def definite_integral_matrix(
        self,
        child: pybamm.Symbol,
        vector_type: str,
        integration_dimension: IntegrationDimension,
        integration_variable: list[pybamm.SpatialVariable],
        /,
    ) -> SparseMatrix: ...

    def definite_integral_matrix(
        self,
        child: pybamm.Symbol,
        vector_type: str = "row",
        integration_dimension: IntegrationDimension = "primary",
        integration_variable: list[pybamm.SpatialVariable] | None = None,
    ) -> SparseMatrix:
        if not integration_variable:
            raise pybamm.DiscretisationError(
                "Integration variable must be provided for 2D integration"
            )

        domains = child.domains
        domain = child.domains[integration_dimension]
        submesh = self._submesh(domain, pybamm.SubMesh2D)
        n_lr = submesh.npts_lr
        n_tb = submesh.npts_tb

        if integration_dimension == "primary":
            integration_direction = self._integration_direction(integration_variable[0])
            # Create appropriate submesh by combining submeshes in domain
            submesh = self._submesh(domains["primary"], pybamm.SubMesh2D)

            # Create vector of ones for primary domain submesh
            if integration_direction == "lr":
                d_edges = submesh.d_edges_lr
                cols_list = []
                rows_list = []
                for n in range(n_tb):
                    cols = np.arange(n * n_lr, (n + 1) * n_lr)
                    rows = np.ones(n_lr) * n
                    cols_list.append(cols)
                    rows_list.append(rows)
                cols = np.concatenate(cols_list)
                rows = np.concatenate(rows_list)
                sub_matrix = csr_matrix(
                    (np.tile(d_edges, n_tb), (rows, cols)), shape=(n_tb, n_lr * n_tb)
                )
            elif integration_direction == "tb":
                d_edges = submesh.d_edges_tb
                cols_list = []
                rows_list = []
                for n in range(n_tb):
                    rows = np.arange(0, n_lr)
                    cols = np.arange(n * n_lr, (n + 1) * n_lr)
                    cols_list.append(cols)
                    rows_list.append(rows)
                cols = np.concatenate(cols_list)
                rows = np.concatenate(rows_list)
                sub_matrix = csr_matrix(
                    (np.tile(d_edges, n_lr), (rows, cols)), shape=(n_lr, n_lr * n_tb)
                )

            # repeat matrix for each node in secondary dimensions
        else:
            raise NotImplementedError(
                "Only primary integration dimension is implemented for 2D integration"
            )

        return sub_matrix

    def one_dimensional_integral_matrix(
        self,
        child: pybamm.Symbol,
        direction: Literal["lr", "tb"],
        domains: list[str] | None = None,
    ) -> SparseMatrix:
        """
        One-dimensional integral matrix for finite volumes in the appropriate domain.
        Equivalent to int(y) = sum(y[i] * dx[i])
        """
        domain = domains or child.domain
        submesh = self._submesh(domain, pybamm.SubMesh2D)
        child_domains = child.domains

        # Create vector of ones for primary domain submesh
        if direction == "lr":
            d_edges = submesh.d_edges_tb
        elif direction == "tb":
            d_edges = submesh.d_edges_lr

        # repeat matrix for each node in secondary dimensions
        second_dim_repeats = self._get_auxiliary_domain_repeats(child_domains)
        # generate full matrix from the submatrix
        matrix = self._block_diagonal(d_edges, second_dim_repeats)

        return matrix

    def one_dimensional_integral(
        self,
        symbol: pybamm.Symbol,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        integration_domain: list[str],
        direction: Literal["lr", "tb"],
    ) -> pybamm.Symbol:
        """
        Edge integral operator, implemented as int(grad(.))
        See :meth:`pybamm.SpatialMethod.edge_integral`
        """
        if direction == "lr":
            direction = "tb"
        elif direction == "tb":
            direction = "lr"
        else:
            raise ValueError(f"Direction {direction} not supported")
        if child.evaluates_on_edges("primary"):
            raise NotImplementedError(
                "One-dimensional integral of a variable on edges is not implemented"
            )
        integral_matrix = self.one_dimensional_integral_matrix(
            child, direction, domains=integration_domain
        )
        second_dim_repeats = self._get_auxiliary_domain_repeats(child.domains)
        integral_matrix = self._block_diagonal(integral_matrix, second_dim_repeats)
        return pybamm.Matrix(integral_matrix) @ discretised_child

    def boundary_integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        region: str | None,
    ) -> pybamm.Symbol:
        """
        Boundary integral operator, implemented as int(grad(.))
        See :meth:`pybamm.SpatialMethod.boundary_integral`
        """
        if region == "left" or region == "right":
            direction = "lr"
        elif region == "top" or region == "bottom":
            direction = "tb"
        else:
            raise ValueError(f"Region {region} not supported")

        if child.evaluates_on_edges("primary"):
            discretised_child = self.edge_to_node(
                discretised_child, direction=direction
            )
        symbol = pybamm.BoundaryValue(child, region)
        boundary_value = self.boundary_value_or_flux(symbol, discretised_child)
        integral_matrix = self.one_dimensional_integral_matrix(child, direction)
        domains = child.domains
        second_dim_repeats = self._get_auxiliary_domain_repeats(domains)
        integral_matrix = self._block_diagonal(integral_matrix, second_dim_repeats)
        return pybamm.Matrix(integral_matrix) @ boundary_value

    def indefinite_integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        direction: Literal["forward", "backward"],
    ) -> pybamm.Symbol:
        raise NotImplementedError

    def indefinite_integral_matrix_edges(
        self, domains: SymbolDomains, direction: Literal["forward", "backward"]
    ) -> pybamm.Symbol:
        raise NotImplementedError

    def indefinite_integral_matrix_nodes(
        self, domains: SymbolDomains, direction: Literal["forward", "backward"]
    ) -> pybamm.Symbol:
        raise NotImplementedError

    def delta_function(
        self, symbol: pybamm.DeltaFunction, discretised_symbol: pybamm.Symbol
    ) -> pybamm.Symbol:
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
        if not isinstance(left_mesh, pybamm.SubMesh2D):
            raise pybamm.DiscretisationError(
                f"{type(self).__name__} needs the left mesh to have a "
                f"SubMesh2D, but found a {type(left_mesh).__name__}"
            )
        if not isinstance(right_mesh, pybamm.SubMesh2D):
            raise pybamm.DiscretisationError(
                f"{type(self).__name__} needs the right mesh to have a "
                f"SubMesh2D, but found a {type(right_mesh).__name__}"
            )

        left_npts = left_mesh.npts
        left_npts_lr = left_mesh.npts_lr
        left_npts_tb = left_mesh.npts_tb
        right_npts = right_mesh.npts
        right_npts_lr = right_mesh.npts_lr
        right_npts_tb = right_mesh.npts_tb

        second_dim_repeats = self._get_auxiliary_domain_repeats(
            left_symbol_disc.domains
        )

        if second_dim_repeats != self._get_auxiliary_domain_repeats(
            right_symbol_disc.domains
        ):
            raise pybamm.DomainError(
                """Number of secondary points in subdomains do not match"""
            )

        # Create matrix to extract rightmost lr values for each tb row in left domain
        left_sub_matrix = np.zeros((left_npts_tb, left_npts))
        for i in range(left_npts_tb):
            # For each tb row, extract the rightmost lr value
            left_sub_matrix[i, i * left_npts_lr + (left_npts_lr - 1)] = 1

        left_matrix = pybamm.Matrix(
            self._block_diagonal(left_sub_matrix, second_dim_repeats)
        )

        # Create matrix to extract leftmost lr values for each tb row in right domain
        right_sub_matrix = np.zeros((right_npts_tb, right_npts))
        for i in range(right_npts_tb):
            # For each tb row, extract the leftmost lr value
            right_sub_matrix[i, i * right_npts_lr] = 1

        right_matrix = pybamm.Matrix(
            self._block_diagonal(right_sub_matrix, second_dim_repeats)
        )

        # Finite volume derivative
        # Remove domains to avoid clash
        right_mesh_x = right_mesh.nodes_lr[0]
        left_mesh_x = left_mesh.nodes_lr[-1]
        dx = right_mesh_x - left_mesh_x
        dy_r = (right_matrix / dx) @ right_symbol_disc
        dy_r = dy_r.without_domains()
        dy_l = (left_matrix / dx) @ left_symbol_disc
        dy_l = dy_l.without_domains()

        return dy_r - dy_l

    def add_ghost_nodes(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        bcs: BoundaryConditionsOf,
        *,
        use_boundary_value: bool = False,
    ) -> tuple[pybamm.Symbol, Sequence[SubMeshName]]:
        """
        Add ghost nodes to a symbol.

        For Dirichlet bcs, for a boundary condition "y = a at the left-hand boundary",
        we concatenate a ghost node to the start of the vector y with value "2*a - y1"
        where y1 is the value of the first node, or with value "a" if
        `use_boundary_value` is True.
        Similarly for the right-hand boundary condition and top and bottom boundaries.

        For Neumann bcs no ghost nodes are added. Instead, the exact value provided
        by the boundary condition is used at the cell edge when calculating the
        gradient (see :meth:`pybamm.FiniteVolume2D.add_neumann_values`).

        Parameters
        ----------
        symbol : :class:`pybamm.SpatialVariable`
            The variable to be discretised
        discretised_symbol : :class:`pybamm.Vector`
            Contains the discretised variable
        bcs : dict of tuples (:class:`pybamm.Scalar`, str)
            Dictionary (with keys "left", "right", "top", "bottom") of boundary conditions. Each
            boundary condition consists of a value and a flag indicating its type
            (e.g. "Dirichlet")
        use_boundary_value : bool, optional
            If True, Dirichlet ghost nodes take the boundary value "a" instead of
            "2*a - y1". Default is False.

        Returns
        -------
        :class:`pybamm.Symbol`
            `Matrix @ discretised_symbol + bcs_vector`. When evaluated, this gives the
            discretised_symbol, with appropriate ghost nodes concatenated at each end.

        """
        domain: Sequence[SubMeshName] = symbol.domain
        submesh = self._submesh(domain, pybamm.SubMesh2D)

        # Prepare sizes and empty bcs_vector
        n_lr = submesh.npts_lr
        n_tb = submesh.npts_tb
        n = submesh.npts
        second_dim_repeats = self._get_auxiliary_domain_repeats(symbol.domains)

        # Catch if no boundary conditions are defined
        if (
            "left" not in bcs
            and "right" not in bcs
            and "top" not in bcs
            and "bottom" not in bcs
        ):
            raise ValueError(f"No boundary conditions have been provided for {symbol}")

        # Allow to only pass one boundary condition (for upwind/downwind)
        lbc = bcs.get("left", (None, None))
        rbc = bcs.get("right", (None, None))
        tbc = bcs.get("top", (None, None))
        bbc = bcs.get("bottom", (None, None))

        # Add ghost node(s) to domain where necessary and count number of
        # Dirichlet boundary conditions
        # [left, top, n, bottom, right]
        n_bcs = 0

        if tbc[1] == "Dirichlet" and bbc[1] != "Dirichlet":
            domain = [(d + "_top ghost cell", d) for d in symbol.domain]
            n_bcs += 1
        elif tbc[1] != "Dirichlet" and bbc[1] == "Dirichlet":
            domain = [(d, d + "_bottom ghost cell") for d in symbol.domain]
            n_bcs += 1
        elif tbc[1] == "Dirichlet" and bbc[1] == "Dirichlet":
            domain = [
                (d + "_top ghost cell", d, d + "_bottom ghost cell")
                for d in symbol.domain
            ]
            n_bcs += 2

        if lbc[1] == "Dirichlet":
            domain = [domain[0] + "_left ghost cell", *domain]
            n_bcs += 1
        if rbc[1] == "Dirichlet":
            domain = [*domain, domain[-1] + "_right ghost cell"]
            n_bcs += 1

        # Ghost node value is bc_factor * a + node_coefficient * y1
        if use_boundary_value:
            bc_factor, node_coefficient = 1, 0.0
        else:
            bc_factor, node_coefficient = 2, -1.0

        # Calculate values for ghost nodes for any Dirichlet boundary conditions
        if lbc[1] == "Dirichlet":
            # Create matrix to extract the leftmost column of values
            lbc_sub_matrix = coo_matrix(([1.0], ([0], [0])), shape=(n_lr + n_bcs, 1))
            lbc_matrix = self._block_diagonal(lbc_sub_matrix, second_dim_repeats)
            lbc_matrix = vstack(
                [
                    lbc_matrix,
                ]
                * n_tb
            )
            if lbc[0].evaluates_to_number():
                left_ghost_constant = (
                    bc_factor * lbc[0] * pybamm.Vector(np.ones(second_dim_repeats))
                )
                lbc_vector = pybamm.Matrix(lbc_matrix) @ left_ghost_constant
            else:
                left_ghost_constant = bc_factor * lbc[0]
                row_indices = np.arange(0, (n_lr + n_bcs) * n_tb, n_lr + n_bcs)
                col_indices = np.arange(0, n_tb)
                new_lbc_sub_matrix = coo_matrix(
                    (np.ones(n_tb), (row_indices, col_indices)),
                    shape=((n_lr + n_bcs) * n_tb, n_tb),
                )
                if left_ghost_constant.shape == (1, 1):
                    left_ghost_constant = left_ghost_constant * pybamm.Vector(
                        np.ones(n_tb)
                    )
                lbc_vector = pybamm.Matrix(new_lbc_sub_matrix) @ left_ghost_constant

        else:
            # Use consistent shape based on whether we have lr or tb Dirichlet BCs
            if lbc[1] == "Dirichlet" or rbc[1] == "Dirichlet":
                lbc_vector = pybamm.Vector(
                    np.zeros((n_lr + n_bcs) * second_dim_repeats * n_tb)
                )
            else:
                lbc_vector = pybamm.Vector(
                    np.zeros((n_tb + n_bcs) * second_dim_repeats * n_lr)
                )

        # Calculate values for ghost nodes for any Dirichlet boundary conditions
        if rbc[1] == "Dirichlet":
            # Create matrix to extract the leftmost column of values
            rbc_sub_matrix = coo_matrix(
                ([1.0], ([n_lr + n_bcs - 1], [0])), shape=(n_lr + n_bcs, 1)
            )
            rbc_matrix = self._block_diagonal(rbc_sub_matrix, second_dim_repeats)
            rbc_matrix = vstack(
                [
                    rbc_matrix,
                ]
                * n_tb
            )
            if rbc[0].evaluates_to_number():
                right_ghost_constant = (
                    bc_factor * rbc[0] * pybamm.Vector(np.ones(second_dim_repeats))
                )
                rbc_vector = pybamm.Matrix(rbc_matrix) @ right_ghost_constant
            else:
                right_ghost_constant = bc_factor * rbc[0]
                row_indices = np.arange(
                    n_lr + n_bcs - 1, (n_lr + n_bcs) * n_tb, n_lr + n_bcs
                )
                col_indices = np.arange(0, n_tb)
                new_rbc_sub_matrix = coo_matrix(
                    (np.ones(n_tb), (row_indices, col_indices)),
                    shape=((n_lr + n_bcs) * n_tb, n_tb),
                )
                if right_ghost_constant.shape == (1, 1):
                    right_ghost_constant = right_ghost_constant * pybamm.Vector(
                        np.ones(n_tb)
                    )
                rbc_vector = pybamm.Matrix(new_rbc_sub_matrix) @ right_ghost_constant

        else:
            # Use consistent shape based on whether we have lr or tb Dirichlet BCs
            if lbc[1] == "Dirichlet" or rbc[1] == "Dirichlet":
                rbc_vector = pybamm.Vector(
                    np.zeros((n_lr + n_bcs) * second_dim_repeats * n_tb)
                )
            else:
                rbc_vector = pybamm.Vector(
                    np.zeros((n_tb + n_bcs) * second_dim_repeats * n_lr)
                )

        # Calculate values for ghost nodes for any Dirichlet boundary conditions
        if bbc[1] == "Dirichlet":
            # Create matrix to extract the leftmost column of values
            row_indices = np.arange(0, n_lr)
            col_indices = np.zeros(len(row_indices))
            vals = np.ones(len(row_indices))
            bbc_sub_matrix = coo_matrix(
                (vals, (row_indices, col_indices)), shape=((n_tb + n_bcs) * n_lr, 1)
            )
            bbc_matrix = self._block_diagonal(bbc_sub_matrix, second_dim_repeats)

            if bbc[0].evaluates_to_number():
                bottom_ghost_constant = (
                    bc_factor * bbc[0] * pybamm.Vector(np.ones(second_dim_repeats))
                )
                bbc_vector = pybamm.Matrix(bbc_matrix) @ bottom_ghost_constant
            else:
                bottom_ghost_constant = bc_factor * bbc[0]
                new_col_indices = np.arange(0, n_lr)
                new_bbc_sub_matrix = coo_matrix(
                    (np.ones(n_lr), (row_indices, new_col_indices)),
                    shape=((n_tb + n_bcs) * n_lr, n_lr),
                )
                if bottom_ghost_constant.shape == (1, 1):
                    bottom_ghost_constant = bottom_ghost_constant * pybamm.Vector(
                        np.ones(n_lr)
                    )
                bbc_vector = pybamm.Matrix(new_bbc_sub_matrix) @ bottom_ghost_constant

        else:
            # Use consistent shape based on whether we have lr or tb Dirichlet BCs
            if lbc[1] == "Dirichlet" or rbc[1] == "Dirichlet":
                bbc_vector = pybamm.Vector(
                    np.zeros((n_lr + n_bcs) * second_dim_repeats * n_tb)
                )
            else:
                bbc_vector = pybamm.Vector(
                    np.zeros((n_tb + n_bcs) * second_dim_repeats * n_lr)
                )

        # Calculate values for ghost nodes for any Dirichlet boundary conditions
        if tbc[1] == "Dirichlet":
            # Create matrix to extract the leftmost column of values
            row_indices = np.arange(
                (n_lr * (n_tb + n_bcs)) - n_lr, n_lr * (n_tb + n_bcs)
            )
            col_indices = np.zeros(len(row_indices))
            vals = np.ones(len(row_indices))
            tbc_sub_matrix = coo_matrix(
                (vals, (row_indices, col_indices)), shape=((n_tb + n_bcs) * n_lr, 1)
            )
            tbc_matrix = self._block_diagonal(tbc_sub_matrix, second_dim_repeats)

            if tbc[0].evaluates_to_number():
                top_ghost_constant = (
                    bc_factor * tbc[0] * pybamm.Vector(np.ones(second_dim_repeats))
                )
                tbc_vector = pybamm.Matrix(tbc_matrix) @ top_ghost_constant
            else:
                top_ghost_constant = bc_factor * tbc[0]
                new_col_indices = np.arange(0, n_lr)
                new_tbc_sub_matrix = coo_matrix(
                    (np.ones(n_lr), (row_indices, new_col_indices)),
                    shape=((n_tb + n_bcs) * n_lr, n_lr),
                )
                if top_ghost_constant.shape == (1, 1):
                    top_ghost_constant = top_ghost_constant * pybamm.Vector(
                        np.ones(n_lr)
                    )
                tbc_vector = pybamm.Matrix(new_tbc_sub_matrix) @ top_ghost_constant

        else:
            # Use consistent shape based on whether we have lr or tb Dirichlet BCs
            if lbc[1] == "Dirichlet" or rbc[1] == "Dirichlet":
                tbc_vector = pybamm.Vector(
                    np.zeros((n_lr + n_bcs) * second_dim_repeats * n_tb)
                )
            else:
                tbc_vector = pybamm.Vector(
                    np.zeros((n_tb + n_bcs) * second_dim_repeats * n_lr)
                )
        bcs_vector = lbc_vector + rbc_vector + tbc_vector + bbc_vector
        # Need to match the domain. E.g. in the case of the boundary condition
        # on the particle, the gradient has domain particle but the bcs_vector
        # has domain electrode, since it is a function of the macroscopic variables
        bcs_vector = bcs_vector.with_domains(discretised_symbol)

        # Make matrix to calculate ghost nodes
        # coo_matrix takes inputs (data, (row, col)) and puts data[i] at the point
        # (row[i], col[i]) for each index of data.
        if lbc[1] == "Dirichlet":
            left_ghost_vector = coo_matrix(
                ([node_coefficient], ([0], [0])), shape=(1, n_lr)
            )
        else:
            left_ghost_vector = None
        if rbc[1] == "Dirichlet":
            right_ghost_vector = coo_matrix(
                ([node_coefficient], ([0], [n_lr - 1])), shape=(1, n_lr)
            )
        else:
            right_ghost_vector = None

        if bbc[1] == "Dirichlet":
            row_indices = np.arange(0, n_lr)
            col_indices = np.arange(0, n_lr)
            bottom_ghost_vector = coo_matrix(
                (node_coefficient * np.ones(n_lr), (row_indices, col_indices)),
                shape=(n_lr, n),
            )
        else:
            bottom_ghost_vector = None
        if tbc[1] == "Dirichlet":
            row_indices = np.arange(0, n_lr)
            col_indices = np.arange(n - n_lr, n)
            top_ghost_vector = coo_matrix(
                (node_coefficient * np.ones(n_lr), (row_indices, col_indices)),
                shape=(n_lr, n),
            )
        else:
            top_ghost_vector = None

        if lbc[1] == "Dirichlet" or rbc[1] == "Dirichlet":
            sub_matrix = self._stack_rows(
                left_ghost_vector, eye(n_lr, dtype=np.float64), right_ghost_vector
            )
            sub_matrix = block_diag((sub_matrix,) * n_tb)
        else:
            sub_matrix = self._stack_rows(
                left_ghost_vector,
                bottom_ghost_vector,
                eye(n, dtype=np.float64),
                top_ghost_vector,
                right_ghost_vector,
            )

        # repeat matrix for secondary dimensions
        matrix = self._block_diagonal(sub_matrix, second_dim_repeats)
        matrix.eliminate_zeros()

        new_symbol = pybamm.Matrix(matrix) @ discretised_symbol + bcs_vector

        return new_symbol, domain

    def add_neumann_values(
        self,
        symbol: pybamm.Symbol,
        discretised_gradient: pybamm.Symbol,
        bcs: BoundaryConditionsOf,
        domain: Sequence[SubMeshName],
    ) -> pybamm.Symbol:
        """
        Add the known values of the gradient from Neumann boundary conditions to
        the discretised gradient.

        Dirichlet bcs are implemented using ghost nodes, see
        :meth:`pybamm.FiniteVolume.add_ghost_nodes`.

        Parameters
        ----------
        symbol : :class:`pybamm.SpatialVariable`
            The variable to be discretised
        discretised_gradient : :class:`pybamm.Vector`
            Contains the discretised gradient of symbol
        bcs : dict of tuples (:class:`pybamm.Scalar`, str)
            Dictionary (with keys "left" and "right") of boundary conditions. Each
            boundary condition consists of a value and a flag indicating its type
            (e.g. "Dirichlet")
        domain : list of strings
            The domain of the gradient of the symbol (may include ghost nodes)

        Returns
        -------
        :class:`pybamm.Symbol`
            `Matrix @ discretised_gradient + bcs_vector`. When evaluated, this gives the
            discretised_gradient, with the values of the Neumann boundary conditions
            concatenated at each end (if given).

        """
        # get relevant grid points
        submesh = self._submesh(domain, pybamm.SubMesh2D)

        # Prepare sizes and empty bcs_vector
        n_lr = submesh.npts_lr
        n_tb = submesh.npts_tb
        second_dim_repeats = self._get_auxiliary_domain_repeats(symbol.domains)

        lbc = bcs.get("left", (None, None))
        rbc = bcs.get("right", (None, None))
        tbc = bcs.get("top", (None, None))
        bbc = bcs.get("bottom", (None, None))

        # Count number of Neumann boundary conditions
        n_bcs = 0
        if lbc[1] == "Neumann":
            n_bcs += 1
        if rbc[1] == "Neumann":
            n_bcs += 1
        if tbc[1] == "Neumann":
            n_bcs += 1
        if bbc[1] == "Neumann":
            n_bcs += 1

        # Add any values from Neumann boundary conditions to the bcs vector
        if lbc[1] == "Neumann" and lbc[0] != 0:
            lbc_sub_matrix = coo_matrix(
                ([1.0], ([0], [0])), shape=(n_lr - 1 + n_bcs, 1)
            )
            lbc_matrix = self._block_diagonal(lbc_sub_matrix, second_dim_repeats)
            lbc_matrix = vstack([lbc_matrix] * n_tb)
            if lbc[0].evaluates_to_number():
                left_bc = lbc[0] * pybamm.Vector(np.ones(second_dim_repeats))
                lbc_vector = pybamm.Matrix(lbc_matrix) @ left_bc
            else:
                left_bc = lbc[0]
                row_indices = np.arange(0, (n_lr - 1 + n_bcs) * n_tb, n_lr + n_bcs - 1)
                col_indices = np.arange(0, n_tb)
                new_lbc_sub_matrix = coo_matrix(
                    (np.ones(n_tb), (row_indices, col_indices)),
                    shape=((n_lr + n_bcs - 1) * n_tb, n_tb),
                )
                if left_bc.shape == (1, 1):
                    left_bc = left_bc * pybamm.Vector(np.ones(n_tb))
                lbc_vector = pybamm.Matrix(new_lbc_sub_matrix) @ left_bc

        elif lbc[1] == "Dirichlet" or (lbc[1] == "Neumann" and lbc[0] == 0):
            lbc_vector = pybamm.Vector(
                np.zeros((n_lr - 1 + n_bcs) * second_dim_repeats * n_tb)
            )
        elif lbc[1] is None and rbc[1] is None:
            lbc_vector = pybamm.Vector(
                np.zeros((n_tb - 1 + n_bcs) * second_dim_repeats * n_lr)
            )
        else:
            raise ValueError(
                f"boundary condition must be Dirichlet or Neumann, not '{rbc[1]}'"
            )

        if rbc[1] == "Neumann" and rbc[0] != 0:
            rbc_sub_matrix = coo_matrix(
                ([1.0], ([n_lr + n_bcs - 2], [0])), shape=(n_lr - 1 + n_bcs, 1)
            )
            rbc_matrix = self._block_diagonal(rbc_sub_matrix, second_dim_repeats)
            rbc_matrix = vstack([rbc_matrix] * n_tb)
            if rbc[0].evaluates_to_number():
                right_bc = rbc[0] * pybamm.Vector(np.ones(second_dim_repeats))
                rbc_vector = pybamm.Matrix(rbc_matrix) @ right_bc
            else:
                right_bc = rbc[0]
                row_indices = np.arange(
                    n_lr + n_bcs - 2, (n_lr + n_bcs - 1) * n_tb, n_lr + n_bcs - 1
                )
                col_indices = np.arange(0, n_tb)
                new_rbc_sub_matrix = coo_matrix(
                    (np.ones(n_tb), (row_indices, col_indices)),
                    shape=((n_lr + n_bcs - 1) * n_tb, n_tb),
                )
                if right_bc.shape == (1, 1):
                    right_bc = right_bc * pybamm.Vector(np.ones(n_tb))
                rbc_vector = pybamm.Matrix(new_rbc_sub_matrix) @ right_bc

        elif rbc[1] == "Dirichlet" or (rbc[1] == "Neumann" and rbc[0] == 0):
            rbc_vector = pybamm.Vector(
                np.zeros((n_lr - 1 + n_bcs) * second_dim_repeats * n_tb)
            )
        elif rbc[1] is None and lbc[1] is None:
            rbc_vector = pybamm.Vector(
                np.zeros((n_tb - 1 + n_bcs) * second_dim_repeats * n_lr)
            )
        else:
            raise ValueError(
                f"boundary condition must be Dirichlet or Neumann, not '{rbc[1]}'"
            )

        # Add any values from Neumann boundary conditions to the bcs vector
        if bbc[1] == "Neumann" and bbc[0] != 0:
            row_indices = np.arange(0, n_lr)
            col_indices = np.zeros(len(row_indices))
            vals = np.ones(len(row_indices))
            bbc_sub_matrix = coo_matrix(
                (vals, (row_indices, col_indices)), shape=((n_tb - 1 + n_bcs) * n_lr, 1)
            )
            bbc_matrix = self._block_diagonal(bbc_sub_matrix, second_dim_repeats)
            if bbc[0].evaluates_to_number():
                bottom_bc = bbc[0] * pybamm.Vector(np.ones(second_dim_repeats))
                bbc_vector = pybamm.Matrix(bbc_matrix) @ bottom_bc
            else:
                bottom_bc = bbc[0]
                new_col_indices = np.arange(0, n_lr)
                new_bbc_sub_matrix = coo_matrix(
                    (np.ones(n_lr), (row_indices, new_col_indices)),
                    shape=((n_tb + n_bcs - 1) * n_lr, n_lr),
                )
                if bottom_bc.shape == (1, 1):
                    bottom_bc = bottom_bc * pybamm.Vector(np.ones(n_lr))
                bbc_vector = pybamm.Matrix(new_bbc_sub_matrix) @ bottom_bc

        elif bbc[1] == "Dirichlet" or (bbc[1] == "Neumann" and bbc[0] == 0):
            bbc_vector = pybamm.Vector(
                np.zeros((n_tb - 1 + n_bcs) * second_dim_repeats * n_lr)
            )
        elif bbc[1] is None and tbc[1] is None:
            bbc_vector = pybamm.Vector(
                np.zeros((n_lr - 1 + n_bcs) * second_dim_repeats * n_tb)
            )
        else:
            raise ValueError(
                f"boundary condition must be Dirichlet or Neumann, not '{tbc[1]}'"
            )

        # Add any values from Neumann boundary conditions to the bcs vector
        if tbc[1] == "Neumann" and tbc[0] != 0:
            row_indices = np.arange(
                (n_lr * (n_tb - 1 + n_bcs)) - n_lr, n_lr * (n_tb - 1 + n_bcs)
            )
            col_indices = np.zeros(len(row_indices))
            vals = np.ones(len(row_indices))
            tbc_sub_matrix = coo_matrix(
                (vals, (row_indices, col_indices)), shape=((n_tb - 1 + n_bcs) * n_lr, 1)
            )
            tbc_matrix = self._block_diagonal(tbc_sub_matrix, second_dim_repeats)
            if tbc[0].evaluates_to_number():
                top_bc = tbc[0] * pybamm.Vector(np.ones(second_dim_repeats))
                tbc_vector = pybamm.Matrix(tbc_matrix) @ top_bc
            else:
                top_bc = tbc[0]
                new_col_indices = np.arange(0, n_lr)
                new_tbc_sub_matrix = coo_matrix(
                    (np.ones(n_lr), (row_indices, new_col_indices)),
                    shape=((n_tb + n_bcs - 1) * n_lr, n_lr),
                )
                if top_bc.shape == (1, 1):
                    top_bc = top_bc * pybamm.Vector(np.ones(n_lr))
                tbc_vector = pybamm.Matrix(new_tbc_sub_matrix) @ top_bc
        elif tbc[1] == "Dirichlet" or (tbc[1] == "Neumann" and tbc[0] == 0):
            tbc_vector = pybamm.Vector(
                np.zeros((n_tb - 1 + n_bcs) * second_dim_repeats * n_lr)
            )
        elif tbc[1] is None and bbc[1] is None:
            tbc_vector = pybamm.Vector(
                np.zeros((n_lr - 1 + n_bcs) * second_dim_repeats * n_tb)
            )
        else:
            raise ValueError(
                f"boundary condition must be Dirichlet or Neumann, not '{bbc[1]}'"
            )

        bcs_vector = lbc_vector + rbc_vector + tbc_vector + bbc_vector
        # Need to match the domain. E.g. in the case of the boundary condition
        # on the particle, the gradient has domain particle but the bcs_vector
        # has domain electrode, since it is a function of the macroscopic variables
        bcs_vector = bcs_vector.with_domains(discretised_gradient)

        # Make matrix which makes "gaps" in the the discretised gradient into
        # which the known Neumann values will be added. E.g. in 1D if the left
        # boundary condition is Dirichlet and the right Neumann, this matrix will
        # act to append a zero to the end of the discretised gradient
        if lbc[1] == "Neumann":
            left_vector = csr_matrix((1, n_lr - 1))
        else:
            left_vector = None
        if rbc[1] == "Neumann":
            right_vector = csr_matrix((1, n_lr - 1))
        else:
            right_vector = None
        if tbc[1] == "Neumann":
            top_vector = csr_matrix((n_lr, (n_tb - 1) * n_lr))
        else:
            top_vector = None
        if bbc[1] == "Neumann":
            bottom_vector = csr_matrix((n_lr, (n_tb - 1) * n_lr))
        else:
            bottom_vector = None

        if lbc[1] == "Neumann" or rbc[1] == "Neumann":
            sub_matrix = self._stack_rows(
                left_vector, eye(n_lr - 1, dtype=np.float64), right_vector
            )
            sub_matrix = block_diag((sub_matrix,) * n_tb)
        elif tbc[1] == "Neumann" or bbc[1] == "Neumann":
            sub_matrix = self._stack_rows(
                bottom_vector, eye((n_tb - 1) * n_lr, dtype=np.float64), top_vector
            )
        else:
            raise pybamm.DiscretisationError(
                "Cannot add Neumann values for boundary condition types "
                f"{(lbc[1], rbc[1], tbc[1], bbc[1])}; expected at least "
                "one Neumann boundary condition"
            )

        # repeat matrix for secondary dimensions
        matrix = self._block_diagonal(sub_matrix, second_dim_repeats)

        new_gradient = pybamm.Matrix(matrix) @ discretised_gradient + bcs_vector

        return new_gradient

    def boundary_value_or_flux(
        self,
        symbol: pybamm.BoundaryOperator,
        discretised_child: pybamm.Symbol,
        bcs: BoundaryConditions | None = None,
    ) -> pybamm.Symbol:
        """
        Uses extrapolation to get the boundary value or flux of a variable in the
        Finite Volume Method.

        See :meth:`pybamm.SpatialMethod.boundary_value`
        """
        # Find the number of submeshes
        submesh = self._submesh(discretised_child.domain, pybamm.SubMesh2D)

        if "-" in symbol.side:
            side_first, side_second = symbol.side.split("-")
            if ("top" in side_first or "bottom" in side_first) and (
                "right" in side_second or "left" in side_second
            ):
                side_first, side_second = side_second, side_first
        else:
            side_first = symbol.side
            side_second = None

        repeats = self._get_auxiliary_domain_repeats(discretised_child.domains)

        if bcs is None:
            bcs = {}

        extrap_order_gradient = (
            getattr(symbol, "order", None)
            or self.options["extrapolation"]["order"]["gradient"]
        )
        extrap_order_value = (
            getattr(symbol, "order", None)
            or self.options["extrapolation"]["order"]["value"]
        )
        use_bcs = self.options["extrapolation"]["use bcs"]

        n_lr = submesh.npts_lr
        n_tb = submesh.npts_tb

        nodes_lr = submesh.nodes_lr
        edges_lr = submesh.edges_lr
        nodes_tb = submesh.nodes_tb
        edges_tb = submesh.edges_tb

        dx0_lr = nodes_lr[0] - edges_lr[0]
        dxN_lr = edges_lr[-1] - nodes_lr[-1]
        dx0_tb = nodes_tb[0] - edges_tb[0]
        dxN_tb = edges_tb[-1] - nodes_tb[-1]

        if isinstance(symbol, pybamm.BoundaryGradient):
            extrap_order = extrap_order_gradient
        else:
            extrap_order = extrap_order_value

        # Node spacings are looked up lazily so that coarse meshes only fail when
        # the requested extrapolation actually needs the missing nodes
        def node_spacing(direction: Literal["lr", "tb"], index: int) -> np.float64:
            d_nodes = getattr(submesh, f"d_nodes_{direction}")
            required_npts = index + 2 if index >= 0 else 1 - index
            if len(d_nodes) + 1 < required_npts:
                raise pybamm.DiscretisationError(
                    f"{extrap_order.capitalize()} extrapolation for "
                    f"'{symbol.name}' requires at least {required_npts} nodes in "
                    f"the '{direction}' direction of domain "
                    f"{discretised_child.domain}, but the mesh has "
                    f"{len(d_nodes) + 1}. Refine the mesh or use a lower "
                    "extrapolation order."
                )
            return d_nodes[index]

        child = symbol.child

        # Create submatrix to compute boundary values or fluxes
        # Derivation of extrapolation formula can be found at:
        # https://github.com/Scottmar93/extrapolation-coefficents/tree/master
        if isinstance(symbol, pybamm.BoundaryMeshSize):
            if symbol.side == "bottom":
                return pybamm.Scalar(2 * nodes_tb[0])
            else:
                raise pybamm.DiscretisationError(
                    f"Cannot take the boundary mesh size on side '{symbol.side}'; "
                    "expected 'bottom'"
                )
        elif isinstance(symbol, pybamm.BoundaryValue):
            skip_side_second = False
            if use_bcs and pybamm.has_bc_of_form(child, side_first, bcs, "Dirichlet"):
                if side_first == "left" or side_first == "right":
                    skip_side_second = True
                    # just use the value from the bc: f(x*)
                    sub_matrix = csr_matrix((n_tb, n_tb * n_lr))
                    additive = bcs[child][side_first][0]
                elif side_first == "top" or side_first == "bottom":
                    sub_matrix = csr_matrix((n_lr, n_lr * n_tb))
                    additive = bcs[child][side_first][0]
                else:
                    raise ValueError(
                        "side_first must be 'left', 'right', 'top', or 'bottom'"
                    )

            elif side_first == "left":
                if extrap_order_value == "linear":
                    # to find value at x* use formula:
                    # f(x*) = f_1 - (dx0 / dx1) (f_2 - f_1)

                    if use_bcs and pybamm.has_bc_of_form(
                        child, side_first, bcs, "Neumann"
                    ):
                        dx0 = dx0_lr
                        row_indices = np.arange(0, n_tb)
                        col_indices_0 = np.arange(0, n_tb * n_lr, n_lr)
                        vals_0 = np.ones(n_tb)
                        sub_matrix = csr_matrix(
                            (
                                vals_0,
                                (
                                    row_indices,
                                    col_indices_0,
                                ),
                            ),
                            shape=(n_tb, n_tb * n_lr),
                        )
                        additive = -dx0 * bcs[child][side_first][0]

                    else:
                        dx0 = dx0_lr
                        dx1 = node_spacing("lr", 0)
                        row_indices = np.arange(0, n_tb)
                        col_indices_0 = np.arange(0, n_tb * n_lr, n_lr)
                        col_indices_1 = col_indices_0 + 1
                        vals_0 = np.ones(n_tb) * (1 + (dx0 / dx1))
                        vals_1 = np.ones(n_tb) * (-(dx0 / dx1))
                        sub_matrix = csr_matrix(
                            (
                                np.hstack([vals_0, vals_1]),
                                (
                                    np.hstack([row_indices, row_indices]),
                                    np.hstack([col_indices_0, col_indices_1]),
                                ),
                            ),
                            shape=(n_tb, n_tb * n_lr),
                        )
                        additive = pybamm.Scalar(0)

                elif extrap_order_value == "constant":
                    # For constant extrapolation, use the first column value
                    row_indices = np.arange(0, n_tb)
                    col_indices_0 = np.arange(0, n_tb * n_lr, n_lr)
                    vals_0 = np.ones(n_tb)
                    sub_matrix = csr_matrix(
                        (
                            vals_0,
                            (
                                row_indices,
                                col_indices_0,
                            ),
                        ),
                        shape=(n_tb, n_tb * n_lr),
                    )
                    additive = pybamm.Scalar(0)

                elif extrap_order_value == "quadratic":
                    if use_bcs and pybamm.has_bc_of_form(
                        child, symbol.side, bcs, "Neumann"
                    ):
                        raise NotImplementedError

                    else:
                        dx0 = dx0_lr
                        dx1 = node_spacing("lr", 0)
                        dx2 = node_spacing("lr", 1)
                        a = (dx0 + dx1) * (dx0 + dx1 + dx2) / (dx1 * (dx1 + dx2))
                        b = -dx0 * (dx0 + dx1 + dx2) / (dx1 * dx2)
                        c = dx0 * (dx0 + dx1) / (dx2 * (dx1 + dx2))
                        row_indices = np.arange(0, n_tb)
                        col_indices_0 = np.arange(0, n_tb * n_lr, n_lr)
                        col_indices_1 = col_indices_0 + 1
                        col_indices_2 = col_indices_0 + 2
                        vals_0 = a * np.ones(n_tb)
                        vals_1 = b * np.ones(n_tb)
                        vals_2 = c * np.ones(n_tb)
                        sub_matrix = csr_matrix(
                            (
                                np.hstack([vals_0, vals_1, vals_2]),
                                (
                                    np.hstack([row_indices, row_indices, row_indices]),
                                    np.hstack(
                                        [col_indices_0, col_indices_1, col_indices_2]
                                    ),
                                ),
                            ),
                            shape=(n_tb, n_tb * n_lr),
                        )
                        additive = pybamm.Scalar(0)

                else:
                    raise NotImplementedError

            elif side_first == "right":
                if extrap_order_value == "linear":
                    if use_bcs and pybamm.has_bc_of_form(
                        child, side_first, bcs, "Neumann"
                    ):
                        dxN = dxN_lr
                        row_indices = np.arange(0, n_tb)
                        col_indices_N = np.arange(n_lr - 1, n_lr * n_tb, n_lr)
                        vals_N = np.ones(n_tb)
                        sub_matrix = csr_matrix(
                            (
                                vals_N,
                                (
                                    row_indices,
                                    col_indices_N,
                                ),
                            ),
                            shape=(n_tb, n_tb * n_lr),
                        )
                        additive = dxN * bcs[child][side_first][0]

                    else:
                        # to find value at x* use formula:
                        # f(x*) = f_N - (dxN / dxNm1) (f_N - f_Nm1)
                        dxN = dxN_lr
                        dxNm1 = node_spacing("lr", -1)
                        row_indices = np.arange(0, n_tb)
                        col_indices_Nm1 = np.arange(n_lr - 2, n_lr * n_tb, n_lr)
                        col_indices_N = col_indices_Nm1 + 1
                        vals_Nm1 = np.ones(n_tb) * (-(dxN / dxNm1))
                        vals_N = np.ones(n_tb) * (1 + (dxN / dxNm1))
                        sub_matrix = csr_matrix(
                            (
                                np.hstack([vals_Nm1, vals_N]),
                                (
                                    np.hstack([row_indices, row_indices]),
                                    np.hstack([col_indices_Nm1, col_indices_N]),
                                ),
                            ),
                            shape=(n_tb, n_tb * n_lr),
                        )
                        additive = pybamm.Scalar(0)

                elif extrap_order_value == "constant":
                    # For constant extrapolation, use the last column value
                    row_indices = np.arange(0, n_tb)
                    col_indices_N = np.arange(n_lr - 1, n_lr * n_tb, n_lr)
                    vals_N = np.ones(n_tb)
                    sub_matrix = csr_matrix(
                        (
                            vals_N,
                            (
                                row_indices,
                                col_indices_N,
                            ),
                        ),
                        shape=(n_tb, n_tb * n_lr),
                    )
                    additive = pybamm.Scalar(0)

                elif extrap_order_value == "quadratic":
                    if use_bcs and pybamm.has_bc_of_form(
                        child, symbol.side, bcs, "Neumann"
                    ):
                        raise NotImplementedError
                    else:
                        dxN = dxN_lr
                        dxNm1 = node_spacing("lr", -1)
                        dxNm2 = node_spacing("lr", -2)
                        a = (
                            (dxN + dxNm1)
                            * (dxN + dxNm1 + dxNm2)
                            / (dxNm1 * (dxNm1 + dxNm2))
                        )
                        b = -dxN * (dxN + dxNm1 + dxNm2) / (dxNm1 * dxNm2)
                        c = dxN * (dxN + dxNm1) / (dxNm2 * (dxNm1 + dxNm2))

                        row_indices = np.arange(0, n_tb)
                        col_indices_Nm1 = np.arange(n_lr - 2, n_lr * n_tb, n_lr)
                        col_indices_N = col_indices_Nm1 + 1
                        col_indices_Nm2 = col_indices_Nm1 - 1

                        vals_Nm2 = c * np.ones(n_tb)
                        vals_Nm1 = b * np.ones(n_tb)
                        vals_N = a * np.ones(n_tb)

                        sub_matrix = csr_matrix(
                            (
                                np.hstack([vals_Nm2, vals_Nm1, vals_N]),
                                (
                                    np.hstack([row_indices, row_indices, row_indices]),
                                    np.hstack(
                                        [
                                            col_indices_Nm2,
                                            col_indices_Nm1,
                                            col_indices_N,
                                        ]
                                    ),
                                ),
                            ),
                            shape=(n_tb, n_tb * n_lr),
                        )
                        additive = pybamm.Scalar(0)
                else:
                    raise NotImplementedError

            elif side_first == "bottom":
                if extrap_order_value == "constant":
                    first_val = np.ones(n_lr)
                    rows_first = np.arange(0, n_lr)
                    cols_first = np.arange(0, n_lr)
                    sub_matrix = csr_matrix(
                        (first_val, (rows_first, cols_first)),
                        shape=(n_lr, n_lr * n_tb),
                    )
                    additive = pybamm.Scalar(0)
                elif extrap_order_value == "linear":
                    if use_bcs and pybamm.has_bc_of_form(
                        child, side_first, bcs, "Neumann"
                    ):
                        dx0 = dx0_tb
                        first_val = np.ones(n_lr, dtype=np.float64)
                        sub_matrix = spdiags(
                            first_val,
                            [
                                0,
                            ],
                            n_lr,
                            n_lr * n_tb,
                        )
                        additive = -dx0 * bcs[child][side_first][0]
                    else:
                        dx0 = dx0_tb
                        dx1 = node_spacing("tb", 0)
                        first_val = (1 + (dx0 / dx1)) * np.ones(n_lr)
                        second_val = -(dx0 / dx1) * np.ones(n_lr)
                        rows_first = np.arange(0, n_lr)
                        rows_second = rows_first
                        cols_first = np.arange(0, n_lr)
                        cols_second = np.arange(n_lr, 2 * n_lr)
                        rows = np.concatenate([rows_first, rows_second])
                        cols = np.concatenate([cols_first, cols_second])
                        vals = np.concatenate([first_val, second_val])
                        sub_matrix = csr_matrix(
                            (vals, (rows, cols)),
                            shape=(n_lr, n_lr * n_tb),
                        )
                        additive = pybamm.Scalar(0)

                elif extrap_order_value == "quadratic":
                    if use_bcs and pybamm.has_bc_of_form(
                        child, symbol.side, bcs, "Neumann"
                    ):
                        raise NotImplementedError
                    else:
                        dx0 = dx0_tb
                        dx1 = node_spacing("tb", 0)
                        dx2 = node_spacing("tb", 1)
                        a = (dx0 + dx1) * (dx0 + dx1 + dx2) / (dx1 * (dx1 + dx2))
                        b = -dx0 * (dx0 + dx1 + dx2) / (dx1 * dx2)
                        c = dx0 * (dx0 + dx1) / (dx2 * (dx1 + dx2))
                        row_indices = np.arange(0, n_lr)
                        col_indices_0 = np.arange(0, n_lr)
                        col_indices_1 = np.arange(n_lr, 2 * n_lr)
                        col_indices_2 = np.arange(2 * n_lr, 3 * n_lr)
                        vals_0 = a * np.ones(n_lr)
                        vals_1 = b * np.ones(n_lr)
                        vals_2 = c * np.ones(n_lr)
                        sub_matrix = csr_matrix(
                            (
                                np.hstack([vals_0, vals_1, vals_2]),
                                (
                                    np.hstack([row_indices, row_indices, row_indices]),
                                    np.hstack(
                                        [col_indices_0, col_indices_1, col_indices_2]
                                    ),
                                ),
                            ),
                            shape=(n_lr, n_lr * n_tb),
                        )
                        additive = pybamm.Scalar(0)
                else:
                    raise NotImplementedError

            elif side_first == "top":
                if extrap_order_value == "constant":
                    first_val = np.ones(n_lr)
                    rows_first = np.arange(0, n_lr)
                    cols_first = np.arange((n_tb - 1) * n_lr, n_tb * n_lr)
                    sub_matrix = csr_matrix(
                        (first_val, (rows_first, cols_first)),
                        shape=(n_lr, n_lr * n_tb),
                    )
                    additive = pybamm.Scalar(0)
                elif extrap_order_value == "linear":
                    if use_bcs and pybamm.has_bc_of_form(
                        child, side_first, bcs, "Neumann"
                    ):
                        dxNm1 = node_spacing("tb", -1)
                        dxN = dxN_tb
                        val_N = np.ones(n_lr)
                        rows = np.arange(0, n_lr)
                        cols = np.arange((n_tb - 1) * n_lr, n_tb * n_lr)
                        sub_matrix = csr_matrix(
                            (val_N, (rows, cols)),
                            shape=(n_lr, n_lr * n_tb),
                        )
                        additive = dxN * bcs[child][side_first][0]
                    else:
                        dx0 = dxN_tb
                        dx1 = node_spacing("tb", -1)
                        first_val = -(dx0 / dx1) * np.ones(n_lr)
                        second_val = (1 + (dx0 / dx1)) * np.ones(n_lr)
                        rows_first = np.arange(0, n_lr)
                        rows_second = np.arange(0, n_lr)
                        cols_first = np.arange((n_tb - 2) * n_lr, (n_tb - 1) * n_lr)
                        cols_second = np.arange((n_tb - 1) * n_lr, n_tb * n_lr)
                        rows = np.concatenate([rows_first, rows_second])
                        cols = np.concatenate([cols_first, cols_second])
                        vals = np.concatenate([first_val, second_val])
                        sub_matrix = csr_matrix(
                            (vals, (rows, cols)),
                            shape=(n_lr, n_lr * n_tb),
                        )
                        additive = pybamm.Scalar(0)

                elif extrap_order_value == "quadratic":
                    if use_bcs and pybamm.has_bc_of_form(
                        child, symbol.side, bcs, "Neumann"
                    ):
                        raise NotImplementedError
                    else:
                        dxN = dxN_tb
                        dxNm1 = node_spacing("tb", -1)
                        dxNm2 = node_spacing("tb", -2)
                        a = (
                            (dxN + dxNm1)
                            * (dxN + dxNm1 + dxNm2)
                            / (dxNm1 * (dxNm1 + dxNm2))
                        )
                        b = -dxN * (dxN + dxNm1 + dxNm2) / (dxNm1 * dxNm2)
                        c = dxN * (dxN + dxNm1) / (dxNm2 * (dxNm1 + dxNm2))

                        rows = np.arange(0, n_lr)

                        cols_Nm2 = np.arange((n_tb - 3) * n_lr, (n_tb - 2) * n_lr)
                        cols_Nm1 = np.arange((n_tb - 2) * n_lr, (n_tb - 1) * n_lr)
                        cols_N = np.arange((n_tb - 1) * n_lr, n_tb * n_lr)
                        rows = np.concatenate([rows, rows, rows])
                        cols = np.concatenate([cols_Nm2, cols_Nm1, cols_N])
                        vals_Nm2 = c * np.ones(n_lr)
                        vals_Nm1 = b * np.ones(n_lr)
                        vals_N = a * np.ones(n_lr)
                        vals = np.concatenate([vals_Nm2, vals_Nm1, vals_N])
                        sub_matrix = csr_matrix(
                            (vals, (rows, cols)),
                            shape=(n_lr, n_lr * n_tb),
                        )
                        additive = pybamm.Scalar(0)
                else:
                    raise NotImplementedError

            else:
                raise pybamm.DiscretisationError(
                    f"Cannot take the boundary value on side '{side_first}'; "
                    "expected 'left', 'right', 'top' or 'bottom'"
                )

            if skip_side_second:
                pass
            elif side_second == "bottom":
                if use_bcs and pybamm.has_bc_of_form(
                    child, side_second, bcs, "Neumann"
                ):
                    dx0 = dx0_tb
                    additive = -dx0 * bcs[child][side_second][0]
                    sub_matrix_second = csr_matrix(
                        (
                            [
                                1,
                            ],
                            (
                                [
                                    0,
                                ],
                                [
                                    0,
                                ],
                            ),
                        ),
                        shape=(1, n_tb),
                    )
                    sub_matrix = sub_matrix_second @ sub_matrix

                elif extrap_order_value == "constant":
                    # For constant extrapolation, use the bottom row value
                    # Select bottom row elements: 0, n_tb, 2*n_tb, ..., (n_lr-1)*n_tb
                    row_indices = [0]
                    col_indices = [0]
                    vals = [1.0]
                    sub_matrix_second = csr_matrix(
                        (
                            vals,
                            (
                                row_indices,
                                col_indices,
                            ),
                        ),
                        shape=(1, n_tb),
                    )
                    additive = pybamm.Scalar(0)
                    sub_matrix = sub_matrix_second @ sub_matrix

                else:
                    dx0 = dx0_tb
                    dx1 = node_spacing("tb", 0)
                    row_indices = [0, 0]
                    col_indices = [0, 1]
                    vals = [1.0 + (dx0 / dx1), -(dx0 / dx1)]
                    sub_matrix_second = csr_matrix(
                        (vals, (row_indices, col_indices)), shape=(1, n_tb)
                    )
                    sub_matrix = sub_matrix_second @ sub_matrix
            elif side_second == "top":
                if use_bcs and pybamm.has_bc_of_form(
                    child, side_second, bcs, "Neumann"
                ):
                    dxN = dxN_tb
                    additive = dxN * bcs[child][side_second][0]
                    sub_matrix_second = csr_matrix(
                        (
                            [
                                1,
                            ],
                            (
                                [
                                    0,
                                ],
                                [
                                    n_tb - 1,
                                ],
                            ),
                        ),
                        shape=(1, n_tb),
                    )
                    sub_matrix = sub_matrix_second @ sub_matrix

                elif extrap_order_value == "constant":
                    # For constant extrapolation, use the top row value
                    # Select top row elements: n_tb-1, 2*n_tb-1, 3*n_tb-1, ..., n_lr*n_tb-1
                    row_indices = [0]
                    col_indices = [n_tb - 1]
                    vals = [1]
                    sub_matrix_second = csr_matrix(
                        (
                            vals,
                            (
                                row_indices,
                                col_indices,
                            ),
                        ),
                        shape=(1, n_tb),
                    )
                    additive = pybamm.Scalar(0)
                    sub_matrix = sub_matrix_second @ sub_matrix

                else:
                    dxN = dxN_tb
                    dxNm1 = node_spacing("tb", -1)
                    row_indices = [0, 0]
                    col_indices = [n_tb - 2, n_tb - 1]
                    vals = [-(dxN / dxNm1), 1.0 + (dxN / dxNm1)]
                    sub_matrix_second = csr_matrix(
                        (vals, (row_indices, col_indices)), shape=(1, n_tb)
                    )
                    sub_matrix = sub_matrix_second @ sub_matrix
            elif side_second is None:
                pass
            else:
                raise ValueError("side_second must be 'top' or 'bottom'")

        elif isinstance(symbol, pybamm.BoundaryGradient):
            if use_bcs and pybamm.has_bc_of_form(child, side_first, bcs, "Neumann"):
                if side_first == "left" or side_first == "right":
                    # just use the value from the bc: f(x*)
                    sub_matrix = csr_matrix((n_tb, n_tb * n_lr))
                    additive = bcs[child][side_first][0]
                elif side_first == "top" or side_first == "bottom":
                    sub_matrix = csr_matrix((n_lr, n_lr * n_tb))
                    additive = bcs[child][side_first][0]
                else:
                    raise ValueError(
                        "side_first must be 'left', 'right', 'top', or 'bottom'"
                    )

            elif side_first == "left":
                if extrap_order_gradient == "linear":
                    # f'(x*) = (f_2 - f_1) / dx1
                    dx1 = node_spacing("lr", 0)
                    row_indices = np.arange(0, n_tb)
                    col_indices_0 = np.arange(0, n_tb * n_lr, n_lr)
                    col_indices_1 = col_indices_0 + 1
                    vals_0 = np.ones(n_tb) * (-1 / dx1)
                    vals_1 = np.ones(n_tb) * (1 / dx1)
                    sub_matrix = csr_matrix(
                        (
                            np.hstack([vals_0, vals_1]),
                            (
                                np.hstack([row_indices, row_indices]),
                                np.hstack([col_indices_0, col_indices_1]),
                            ),
                        ),
                        shape=(n_tb, n_tb * n_lr),
                    )
                    additive = pybamm.Scalar(0)

                elif extrap_order_gradient == "quadratic":
                    dx0 = dx0_lr
                    dx1 = node_spacing("lr", 0)
                    dx2 = node_spacing("lr", 1)
                    a = -(2 * dx0 + 2 * dx1 + dx2) / (dx1**2 + dx1 * dx2)
                    b = (2 * dx0 + dx1 + dx2) / (dx1 * dx2)
                    c = -(2 * dx0 + dx1) / (dx1 * dx2 + dx2**2)
                    row_indices = np.arange(0, n_tb)
                    col_indices_0 = np.arange(0, n_tb * n_lr, n_lr)
                    col_indices_1 = col_indices_0 + 1
                    col_indices_2 = col_indices_0 + 2
                    vals_0 = a * np.ones(n_tb)
                    vals_1 = b * np.ones(n_tb)
                    vals_2 = c * np.ones(n_tb)
                    sub_matrix = csr_matrix(
                        (
                            np.hstack([vals_0, vals_1, vals_2]),
                            (
                                np.hstack([row_indices, row_indices, row_indices]),
                                np.hstack(
                                    [col_indices_0, col_indices_1, col_indices_2]
                                ),
                            ),
                        ),
                        shape=(n_tb, n_tb * n_lr),
                    )
                    additive = pybamm.Scalar(0)

                else:
                    raise NotImplementedError

            elif side_first == "right":
                if extrap_order_gradient == "linear":
                    # use formula:
                    # f'(x*) = (f_N - f_Nm1) / dxNm1
                    dxN = node_spacing("lr", -1)
                    dxNm1 = node_spacing("lr", -1)
                    row_indices = np.arange(0, n_tb)
                    col_indices_Nm1 = np.arange(n_lr - 2, n_lr * n_tb, n_lr)
                    col_indices_N = col_indices_Nm1 + 1
                    vals_Nm1 = np.ones(n_tb) * (-1 / dxNm1)
                    vals_N = np.ones(n_tb) * (1 / dxNm1)
                    sub_matrix = csr_matrix(
                        (
                            np.hstack([vals_Nm1, vals_N]),
                            (
                                np.hstack([row_indices, row_indices]),
                                np.hstack([col_indices_Nm1, col_indices_N]),
                            ),
                        ),
                        shape=(n_tb, n_tb * n_lr),
                    )
                    additive = pybamm.Scalar(0)

                elif extrap_order_gradient == "quadratic":
                    dxN = dxN_lr
                    dxNm1 = node_spacing("lr", -1)
                    dxNm2 = node_spacing("lr", -2)
                    a = (2 * dxN + 2 * dxNm1 + dxNm2) / (dxNm1**2 + dxNm1 * dxNm2)
                    b = -(2 * dxN + dxNm1 + dxNm2) / (dxNm1 * dxNm2)
                    c = (2 * dxN + dxNm1) / (dxNm1 * dxNm2 + dxNm2**2)
                    vals_a = a * np.ones(n_tb)
                    vals_b = b * np.ones(n_tb)
                    vals_c = c * np.ones(n_tb)
                    row_indices = np.arange(0, n_tb)
                    col_indices_Nm1 = np.arange(n_lr - 2, n_lr * n_tb, n_lr)
                    col_indices_N = col_indices_Nm1 + 1
                    col_indices_Nm2 = col_indices_Nm1 - 1

                    sub_matrix = csr_matrix(
                        (
                            np.hstack([vals_c, vals_b, vals_a]),
                            (
                                np.hstack([row_indices, row_indices, row_indices]),
                                np.hstack(
                                    [col_indices_Nm2, col_indices_Nm1, col_indices_N]
                                ),
                            ),
                        ),
                        shape=(n_tb, n_tb * n_lr),
                    )
                    additive = pybamm.Scalar(0)
                else:
                    raise NotImplementedError

            elif side_first == "bottom":
                if extrap_order_gradient == "linear":
                    dx1 = node_spacing("tb", 0)
                    row_indices = np.arange(0, n_lr)
                    col_indices_0 = np.arange(0, n_lr)
                    col_indices_1 = np.arange(n_lr, 2 * n_lr)
                    first_val = (-1 / dx1) * np.ones(n_lr)
                    second_val = (1 / dx1) * np.ones(n_lr)
                    sub_matrix = csr_matrix(
                        (
                            np.hstack([first_val, second_val]),
                            (
                                np.hstack([row_indices, row_indices]),
                                np.hstack([col_indices_0, col_indices_1]),
                            ),
                        ),
                        shape=(n_lr, n_tb * n_lr),
                    )
                    additive = pybamm.Scalar(0)
                elif extrap_order_gradient == "quadratic":
                    dx0 = dx0_tb
                    dx1 = node_spacing("tb", 0)
                    dx2 = node_spacing("tb", 1)
                    a = -(2 * dx0 + 2 * dx1 + dx2) / (dx1**2 + dx1 * dx2)
                    b = (2 * dx0 + dx1 + dx2) / (dx1 * dx2)
                    c = -(2 * dx0 + dx1) / (dx1 * dx2 + dx2**2)
                    row_indices = np.arange(0, n_lr)
                    col_indices_0 = np.arange(0, n_lr)
                    col_indices_1 = np.arange(n_lr, 2 * n_lr)
                    col_indices_2 = np.arange(2 * n_lr, 3 * n_lr)
                    vals_0 = a * np.ones(n_lr)
                    vals_1 = b * np.ones(n_lr)
                    vals_2 = c * np.ones(n_lr)
                    sub_matrix = csr_matrix(
                        (
                            np.hstack([vals_0, vals_1, vals_2]),
                            (
                                np.hstack([row_indices, row_indices, row_indices]),
                                np.hstack(
                                    [col_indices_0, col_indices_1, col_indices_2]
                                ),
                            ),
                        ),
                        shape=(n_lr, n_tb * n_lr),
                    )
                    additive = pybamm.Scalar(0)
                else:
                    raise pybamm.DiscretisationError(
                        "Cannot take the boundary gradient with extrapolation "
                        f"order '{extrap_order_gradient}'; expected 'linear' or "
                        "'quadratic'"
                    )
            elif side_first == "top":
                if extrap_order_gradient == "linear":
                    dxNm1 = node_spacing("tb", -1)
                    row_indices = np.arange(0, n_lr)
                    col_indices_0 = np.arange((n_tb - 2) * n_lr, (n_tb - 1) * n_lr)
                    col_indices_1 = np.arange((n_tb - 1) * n_lr, n_tb * n_lr)
                    first_val = (-1 / dxNm1) * np.ones(n_lr)
                    second_val = (1 / dxNm1) * np.ones(n_lr)
                    sub_matrix = csr_matrix(
                        (
                            np.hstack([first_val, second_val]),
                            (
                                np.hstack([row_indices, row_indices]),
                                np.hstack([col_indices_0, col_indices_1]),
                            ),
                        ),
                        shape=(n_lr, n_tb * n_lr),
                    )
                    additive = pybamm.Scalar(0)
                elif extrap_order_gradient == "quadratic":
                    dxN = dxN_tb
                    dxNm1 = node_spacing("tb", -1)
                    dxNm2 = node_spacing("tb", -2)
                    a = (2 * dxN + 2 * dxNm1 + dxNm2) / (dxNm1**2 + dxNm1 * dxNm2)
                    b = -(2 * dxN + dxNm1 + dxNm2) / (dxNm1 * dxNm2)
                    c = (2 * dxN + dxNm1) / (dxNm1 * dxNm2 + dxNm2**2)
                    row_indices = np.arange(0, n_lr)
                    col_indices_m2 = np.arange((n_tb - 3) * n_lr, (n_tb - 2) * n_lr)
                    col_indices_m1 = np.arange((n_tb - 2) * n_lr, (n_tb - 1) * n_lr)
                    col_indices_0 = np.arange((n_tb - 1) * n_lr, n_tb * n_lr)
                    vals_m2 = c * np.ones(n_lr)
                    vals_m1 = b * np.ones(n_lr)
                    vals_0 = a * np.ones(n_lr)
                    sub_matrix = csr_matrix(
                        (
                            np.hstack([vals_m2, vals_m1, vals_0]),
                            (
                                np.hstack([row_indices, row_indices, row_indices]),
                                np.hstack(
                                    [col_indices_m2, col_indices_m1, col_indices_0]
                                ),
                            ),
                        )
                    )
                    additive = pybamm.Scalar(0)
                else:
                    raise pybamm.DiscretisationError(
                        "Cannot take the boundary gradient with extrapolation "
                        f"order '{extrap_order_gradient}'; expected 'linear' or "
                        "'quadratic'"
                    )
            else:
                raise pybamm.DiscretisationError(
                    f"Cannot take the boundary gradient on side '{side_first}'; "
                    "expected 'left', 'right', 'top' or 'bottom'"
                )

            if side_second is not None:
                raise ValueError(
                    "BoundaryGradient only supports one side, such as `top`, `bottom`, `left`, or `right` in FiniteVolume2D"
                )
        else:
            raise pybamm.DiscretisationError(
                "Cannot take the boundary value or flux of boundary operator "
                f"'{type(symbol).__name__}'; expected BoundaryValue, "
                "BoundaryGradient or BoundaryMeshSize"
            )
        # Generate full matrix from the submatrix
        matrix = self._block_diagonal(sub_matrix, repeats)

        # Return boundary value with domain given by symbol
        matrix = pybamm.Matrix(matrix)
        boundary_value = matrix @ discretised_child
        boundary_value = boundary_value.with_domains(symbol)

        additive = additive.with_domains(symbol)
        boundary_value += additive

        return boundary_value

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

    def _inner(
        self,
        left: pybamm.Symbol,
        right: pybamm.Symbol,
        disc_left: pybamm.Symbol,
        disc_right: pybamm.Symbol,
    ) -> pybamm.Symbol:
        # 1) Ensure both operands are vector fields; if not, treat scalar as same in both directions
        if not isinstance(disc_left, pybamm.VectorField):
            disc_left = pybamm.VectorField(disc_left, disc_left)
        if not isinstance(disc_right, pybamm.VectorField):
            disc_right = pybamm.VectorField(disc_right, disc_right)

        # 2) Broadcast components back to nodes (convert edge-evaluated to node-evaluated)
        # Left-right components
        left_lr = disc_left.lr_field
        right_lr = disc_right.lr_field
        left_tb = disc_left.tb_field
        right_tb = disc_right.tb_field
        if left.evaluates_on_edges("primary"):
            left_lr = self.edge_to_node(left_lr, method="arithmetic", direction="lr")
            left_tb = self.edge_to_node(left_tb, method="arithmetic", direction="tb")
        if right.evaluates_on_edges("primary"):
            right_lr = self.edge_to_node(right_lr, method="arithmetic", direction="lr")
            right_tb = self.edge_to_node(right_tb, method="arithmetic", direction="tb")
        # 3) Multiply corresponding components and sum
        out = pybamm.simplify_if_constant(left_lr * right_lr + left_tb * right_tb)
        return out

    def _tensor_product(
        self,
        left: pybamm.Symbol,
        right: pybamm.Symbol,
        disc_left: pybamm.Symbol,
        disc_right: pybamm.Symbol,
    ) -> pybamm.Symbol:
        """Compute tensor (outer) product of two vector fields.

        Returns a rank-2 TensorField where T[i,j] = left[i] * right[j].
        If either operand evaluates on edges, convert to nodes first.
        """
        from pybamm.expression_tree.tensor_field import TensorField

        # 1) Ensure both operands are vector fields; if not, treat scalar as same in both directions
        if not isinstance(disc_left, pybamm.VectorField):
            disc_left = pybamm.VectorField(disc_left, disc_left)
        if not isinstance(disc_right, pybamm.VectorField):
            disc_right = pybamm.VectorField(disc_right, disc_right)

        # 2) Convert edge-evaluated components to nodes
        left_lr = disc_left.lr_field
        left_tb = disc_left.tb_field
        right_lr = disc_right.lr_field
        right_tb = disc_right.tb_field

        if left.evaluates_on_edges("primary"):
            left_lr = self.edge_to_node(left_lr, method="arithmetic", direction="lr")
            left_tb = self.edge_to_node(left_tb, method="arithmetic", direction="tb")
        if right.evaluates_on_edges("primary"):
            right_lr = self.edge_to_node(right_lr, method="arithmetic", direction="lr")
            right_tb = self.edge_to_node(right_tb, method="arithmetic", direction="tb")

        # 3) Compute outer product components: T[i,j] = left[i] * right[j]
        # For 2D vectors [lr, tb], this gives a 2x2 matrix:
        # [[lr*lr, lr*tb],
        #  [tb*lr, tb*tb]]
        t00 = pybamm.simplify_if_constant(left_lr * right_lr)
        t01 = pybamm.simplify_if_constant(left_lr * right_tb)
        t10 = pybamm.simplify_if_constant(left_tb * right_lr)
        t11 = pybamm.simplify_if_constant(left_tb * right_tb)

        # 4) Return as rank-2 TensorField
        return TensorField([[t00, t01], [t10, t11]], domain=disc_left.domain)

    def process_binary_operators(
        self,
        bin_op: pybamm.BinaryOperator,
        left: pybamm.Symbol,
        right: pybamm.Symbol,
        disc_left: pybamm.Symbol,
        disc_right: pybamm.Symbol,
    ) -> pybamm.Symbol:
        """Discretise binary operators in model equations.  Performs appropriate
        averaging of diffusivities if one of the children is a gradient operator, so
        that discretised sizes match up. For this averaging we use the harmonic
        mean [1].

        [1] Recktenwald, Gerald. "The control-volume finite-difference approximation to
        the diffusion equation." (2012).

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
        """Discretise binary operators in model equations.  Performs appropriate
        averaging of diffusivities if one of the children is a gradient operator, so
        that discretised sizes match up. For this averaging we use the harmonic
        mean [1].

        [1] Recktenwald, Gerald. "The control-volume finite-difference approximation to
        the diffusion equation." (2012).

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
        # Post-processing to make sure discretised dimensions match
        left_evaluates_on_edges = left.evaluates_on_edges("primary")
        right_evaluates_on_edges = right.evaluates_on_edges("primary")

        # inner product takes fluxes from edges to nodes
        if isinstance(bin_op, pybamm.Inner):
            return self._inner(left, right, disc_left, disc_right)

        # Tensor product: vector x vector -> rank-2 tensor
        if isinstance(bin_op, pybamm.TensorProduct):
            return self._tensor_product(left, right, disc_left, disc_right)

        # This could be cleaned up a bit, but it works for now.
        if isinstance(disc_left, pybamm.VectorField) and isinstance(
            disc_right, pybamm.VectorField
        ):
            if right_evaluates_on_edges and not left_evaluates_on_edges:
                if isinstance(right, pybamm.Gradient):
                    method = "harmonic"
                    disc_left_lr = self.node_to_edge(
                        disc_left.lr_field, method=method, direction="lr"
                    )
                    disc_left_tb = self.node_to_edge(
                        disc_left.tb_field, method=method, direction="tb"
                    )
                    disc_left = pybamm.VectorField(disc_left_lr, disc_left_tb)
                else:
                    method = "arithmetic"
                    disc_left_lr = self.node_to_edge(
                        disc_left.lr_field, method=method, direction="lr"
                    )
                    disc_left_tb = self.node_to_edge(
                        disc_left.tb_field, method=method, direction="tb"
                    )
                    disc_left = pybamm.VectorField(disc_left_lr, disc_left_tb)
            elif left_evaluates_on_edges and not right_evaluates_on_edges:
                if isinstance(left, pybamm.Gradient):
                    method = "harmonic"
                    disc_right_lr = self.node_to_edge(
                        disc_right.lr_field, method=method, direction="lr"
                    )
                    disc_right_tb = self.node_to_edge(
                        disc_right.tb_field, method=method, direction="tb"
                    )
                    disc_right = pybamm.VectorField(disc_right_lr, disc_right_tb)
                else:
                    method = "arithmetic"
                    disc_right_lr = self.node_to_edge(
                        disc_right.lr_field, method=method, direction="lr"
                    )
                    disc_right_tb = self.node_to_edge(
                        disc_right.tb_field, method=method, direction="tb"
                    )
                    disc_right = pybamm.VectorField(disc_right_lr, disc_right_tb)
            # both are vector fields, so we need make a new vector field.
            lr_field = pybamm.simplify_if_constant(
                bin_op.create_copy([disc_left.lr_field, disc_right.lr_field])
            )
            tb_field = pybamm.simplify_if_constant(
                bin_op.create_copy([disc_left.tb_field, disc_right.tb_field])
            )
            return pybamm.VectorField(lr_field, tb_field)
        elif isinstance(disc_left, pybamm.VectorField) and not isinstance(
            disc_right, pybamm.VectorField
        ):
            # one is a vector field, so we need to make a new vector field.
            if left_evaluates_on_edges and not right_evaluates_on_edges:
                if isinstance(left, pybamm.Gradient):
                    method = "harmonic"
                    disc_right_lr = self.node_to_edge(
                        disc_right, method=method, direction="lr"
                    )
                    disc_right_tb = self.node_to_edge(
                        disc_right, method=method, direction="tb"
                    )
                    disc_right = pybamm.VectorField(disc_right_lr, disc_right_tb)
                else:
                    method = "arithmetic"
                    disc_right_lr = self.node_to_edge(
                        disc_right, method=method, direction="lr"
                    )
                    disc_right_tb = self.node_to_edge(
                        disc_right, method=method, direction="tb"
                    )
                    disc_right = pybamm.VectorField(disc_right_lr, disc_right_tb)
            if not isinstance(disc_right, pybamm.VectorField):
                raise pybamm.DiscretisationError(
                    f"Cannot apply '{bin_op.name}' to a vector field and a "
                    f"{type(disc_right).__name__}; expected both operands to be a "
                    "VectorField, or the non-vector operand to evaluate on edges"
                )
            lr_field = pybamm.simplify_if_constant(
                bin_op.create_copy([disc_left.lr_field, disc_right.lr_field])
            )
            tb_field = pybamm.simplify_if_constant(
                bin_op.create_copy([disc_left.tb_field, disc_right.tb_field])
            )
            return pybamm.VectorField(lr_field, tb_field)
        elif not isinstance(disc_left, pybamm.VectorField) and isinstance(
            disc_right, pybamm.VectorField
        ):
            # one is a vector field, so we need to make a new vector field.
            if right_evaluates_on_edges and not left_evaluates_on_edges:
                if isinstance(right, pybamm.Gradient):
                    method = "harmonic"
                    disc_left_lr = self.node_to_edge(
                        disc_left, method=method, direction="lr"
                    )
                    disc_left_tb = self.node_to_edge(
                        disc_left, method=method, direction="tb"
                    )
                    disc_left = pybamm.VectorField(disc_left_lr, disc_left_tb)
                else:
                    method = "arithmetic"
                    disc_left_lr = self.node_to_edge(
                        disc_left, method=method, direction="lr"
                    )
                    disc_left_tb = self.node_to_edge(
                        disc_left, method=method, direction="tb"
                    )
                    disc_left = pybamm.VectorField(disc_left_lr, disc_left_tb)
            if not isinstance(disc_left, pybamm.VectorField):
                raise pybamm.DiscretisationError(
                    f"Cannot apply '{bin_op.name}' to a "
                    f"{type(disc_left).__name__} and a vector field; expected "
                    "both operands to be a VectorField, or the non-vector "
                    "operand to evaluate on edges"
                )
            lr_field = pybamm.simplify_if_constant(
                bin_op.create_copy([disc_left.lr_field, disc_right.lr_field])
            )
            tb_field = pybamm.simplify_if_constant(
                bin_op.create_copy([disc_left.tb_field, disc_right.tb_field])
            )
            return pybamm.VectorField(lr_field, tb_field)
        else:
            pass

        # If neither child evaluates on edges, or both children have gradients,
        # no need to do any averaging
        if left_evaluates_on_edges == right_evaluates_on_edges:
            pass
        # If only left child evaluates on edges, map right child onto edges
        # using the harmonic mean if the left child is a gradient (i.e. this
        # binary operator represents a flux)
        elif left_evaluates_on_edges and not right_evaluates_on_edges:
            method = "arithmetic"
            direction = self._edge_direction(left)
            disc_right = self.node_to_edge(
                disc_right, method=method, direction=direction
            )

        # If only right child evaluates on edges, map left child onto edges
        # using the harmonic mean if the right child is a gradient (i.e. this
        # binary operator represents a flux)
        elif right_evaluates_on_edges and not left_evaluates_on_edges:
            method = "arithmetic"
            direction = self._edge_direction(right)
            disc_left = self.node_to_edge(disc_left, method=method, direction=direction)

        # Return new binary operator with appropriate class
        out = pybamm.simplify_if_constant(bin_op.create_copy([disc_left, disc_right]))

        return out

    def concatenation(self, disc_children: list[pybamm.Symbol]) -> pybamm.Symbol:
        """Discrete concatenation, taking `edge_to_node` for children that evaluate on
        edges.
        See :meth:`pybamm.SpatialMethod.concatenation`
        """
        for child in disc_children:
            submesh = self._submesh(child.domain, pybamm.SubMesh2D)
            repeats = self._get_auxiliary_domain_repeats(child.domains)
            n_nodes = len(submesh.nodes_lr) * len(submesh.nodes_tb) * repeats
            child_size = child.size
            if child_size != n_nodes:
                # This is not implemented. One possiblity for doing this would be to switch evaluates_on_edges
                # to a double return (evaluates_on_edges_lr and evaluates_on_edges_tb). There are a few different
                # places that this would help anyway, but it doesn't seem necessary for now.
                raise NotImplementedError(
                    "Concatenation on edges in 2D is not implemented"
                )
        # EXPERIMENTAL: Need to reorder things for 2D
        if not all(isinstance(child, pybamm.StateVector) for child in disc_children):
            # All will have the same number of points in the tb direction, so we just need to get the lr points
            lr_mesh_points = [
                self._submesh(child.domain, pybamm.SubMesh2D).npts_lr
                for child in disc_children
            ]
            tb_mesh_points = self._submesh(
                disc_children[0].domain, pybamm.SubMesh2D
            ).npts_tb
            num_children = len(disc_children)
            rows = np.arange(0, tb_mesh_points * sum(lr_mesh_points))
            cols = []
            for j in range(tb_mesh_points):
                for i in range(num_children):
                    row_start = (
                        sum(lr_mesh_points[:i]) * tb_mesh_points + j * lr_mesh_points[i]
                    )
                    row_end = row_start + lr_mesh_points[i]
                    cols.append(np.arange(row_start, row_end))
            cols = np.hstack(cols)
            block_mat = csr_matrix(
                (np.ones(len(rows)), (rows, cols)),
                shape=(
                    tb_mesh_points * sum(lr_mesh_points),
                    tb_mesh_points * sum(lr_mesh_points),
                ),
            )
            repeats = self._get_auxiliary_domain_repeats(disc_children[-1].domains)
            block_mat = self._block_diagonal(block_mat, repeats)
            matrix = pybamm.Matrix(block_mat)
            return matrix @ pybamm.domain_concatenation(disc_children, self.mesh)
        else:
            return pybamm.domain_concatenation(disc_children, self.mesh)

    def edge_to_node(
        self,
        discretised_symbol: pybamm.Symbol,
        method: Literal["arithmetic", "harmonic"] = "arithmetic",
        direction: Literal["lr", "tb"] = "lr",
    ) -> pybamm.Symbol:
        """
        Convert a discretised symbol evaluated on the cell edges to a discretised symbol
        evaluated on the cell nodes.
        See :meth:`pybamm.FiniteVolume.shift`
        """
        return self.shift(discretised_symbol, "edge to node", method, direction)

    def node_to_edge(
        self,
        discretised_symbol: pybamm.Symbol,
        method: Literal["arithmetic", "harmonic"] = "arithmetic",
        direction: Literal["lr", "tb"] = "lr",
    ) -> pybamm.Symbol:
        """
        Convert a discretised symbol evaluated on the cell nodes to a discretised symbol
        evaluated on the cell edges.
        See :meth:`pybamm.FiniteVolume.shift`
        """
        new_symbol = self.shift(discretised_symbol, "node to edge", method, direction)
        if direction in ("lr", "tb"):
            new_symbol = new_symbol._replace(_edges_direction=direction)
        return new_symbol

    def shift(
        self,
        discretised_symbol: pybamm.Symbol,
        shift_key: Literal["edge to node", "node to edge"],
        method: Literal["arithmetic", "harmonic"],
        direction: Literal["lr", "tb"] = "lr",
    ) -> pybamm.Symbol:
        """
        Convert a discretised symbol evaluated at edges/nodes, to a discretised symbol
        evaluated at nodes/edges. Can be the arithmetic mean or the harmonic mean.

        Note: when computing fluxes at cell edges it is better to take the
        harmonic mean based on [1].

        [1] Recktenwald, Gerald. "The control-volume finite-difference approximation to
        the diffusion equation." (2012).

        Parameters
        ----------
        discretised_symbol : :class:`pybamm.Symbol`
            Symbol to be averaged. When evaluated, this symbol returns either a scalar
            or an array of shape (n,) or (n+1,), where n is the number of points in the
            mesh for the symbol's domain (n = self.mesh[symbol.domain].npts)
        shift_key : str
            Whether to shift from nodes to edges ("node to edge"), or from edges to
            nodes ("edge to node")
        method : str
            Whether to use the "arithmetic" or "harmonic" mean

        Returns
        -------
        :class:`pybamm.Symbol`
            Averaged symbol. When evaluated, this returns either a scalar or an array of
            shape (n+1,) (if `shift_key = "node to edge"`) or (n,) (if
            `shift_key = "edge to node"`)
        """

        def arithmetic_mean(
            array: pybamm.Symbol, direction: Literal["lr", "tb"]
        ) -> pybamm.Symbol:
            """Calculate the arithmetic mean of an array using matrix multiplication"""
            # Create appropriate submesh by combining submeshes in domain
            submesh = self._submesh(array.domain, pybamm.SubMesh2D)

            # Create 1D matrix using submesh
            n_lr = submesh.npts_lr
            n_tb = submesh.npts_tb

            if shift_key == "node to edge":
                if direction == "lr":
                    sub_matrix_left = csr_matrix(
                        ([1.5, -0.5], ([0, 0], [0, 1])), shape=(1, n_lr)
                    )
                    sub_matrix_center = diags(
                        [0.5, 0.5], [0, 1], shape=(n_lr - 1, n_lr), dtype=None
                    )
                    sub_matrix_right = csr_matrix(
                        ([-0.5, 1.5], ([0, 0], [n_lr - 2, n_lr - 1])), shape=(1, n_lr)
                    )
                    sub_matrix = vstack(
                        [sub_matrix_left, sub_matrix_center, sub_matrix_right]
                    )
                    sub_matrix = block_diag((sub_matrix,) * n_tb)
                elif direction == "tb":
                    # Matrix to compute values at the exterior edges
                    one_fives_top = np.ones(n_lr) * 1.5
                    neg_zero_fives_top = np.ones(n_lr) * -0.5
                    rows = np.arange(0, n_lr)
                    cols_first = np.arange(0, n_lr)
                    cols_second = np.arange(n_lr, 2 * n_lr)
                    data = np.hstack([one_fives_top, neg_zero_fives_top])
                    cols = np.hstack([cols_first, cols_second])
                    rows = np.hstack([rows, rows])
                    sub_matrix_top = csr_matrix(
                        (data, (rows, cols)), shape=(n_lr, n_lr * n_tb)
                    )
                    cols_first = np.arange((n_tb - 2) * (n_lr), (n_tb - 1) * (n_lr))
                    cols_second = np.arange((n_tb - 1) * (n_lr), (n_tb) * (n_lr))
                    data = np.hstack([neg_zero_fives_top, one_fives_top])
                    cols = np.hstack([cols_first, cols_second])
                    sub_matrix_bottom = csr_matrix(
                        (data, (rows, cols)), shape=(n_lr, n_lr * n_tb)
                    )
                    data = np.ones((n_tb - 1) * n_lr) * 0.5
                    data = np.hstack([data, data])
                    rows = np.arange(0, (n_tb - 1) * n_lr)
                    rows = np.hstack([rows, rows])
                    cols_first = np.arange(0, (n_tb - 1) * n_lr)
                    cols_second = np.arange(n_lr, n_lr * n_tb)
                    cols = np.hstack([cols_first, cols_second])
                    sub_matrix_center = csr_matrix(
                        (data, (rows, cols)), shape=(n_lr * (n_tb - 1), n_lr * n_tb)
                    )
                    sub_matrix = vstack(
                        [
                            sub_matrix_top,
                            sub_matrix_center,
                            sub_matrix_bottom,
                        ]
                    )

            elif shift_key == "edge to node":
                if direction == "lr":
                    block = diags(
                        [0.5, 0.5], [0, 1], shape=(n_lr, n_lr + 1), dtype=None
                    )
                    sub_matrix = block_diag((block,) * n_tb)
                elif direction == "tb":
                    rows = np.arange(0, n_lr * n_tb)
                    cols_first = np.arange(0, n_lr * n_tb)
                    cols_second = np.arange(n_lr, n_lr * (n_tb + 1))
                    data = np.ones(n_lr * n_tb) * 0.5
                    data = np.hstack([data, data])
                    rows = np.hstack([rows, rows])
                    cols = np.hstack([cols_first, cols_second])
                    sub_matrix = csr_matrix(
                        (data, (rows, cols)), shape=(n_lr * n_tb, n_lr * (n_tb + 1))
                    )

            else:
                raise ValueError(f"shift key '{shift_key}' not recognised")
            # Second dimension length
            second_dim_repeats = self._get_auxiliary_domain_repeats(
                discretised_symbol.domains
            )

            # Generate full matrix from the submatrix
            matrix = self._block_diagonal(sub_matrix, second_dim_repeats)
            return pybamm.Matrix(matrix) @ array

        def harmonic_mean(
            array: pybamm.Symbol, direction: Literal["lr", "tb"]
        ) -> pybamm.Symbol:
            """
            Calculate the harmonic mean of an array using matrix multiplication.
            The harmonic mean is computed as

            .. math::
                D_{eff} = \\frac{D_1  D_2}{\\beta D_2 + (1 - \\beta) D_1},

            where

            .. math::
                \\beta = \\frac{\\Delta x_1}{\\Delta x_2 + \\Delta x_1}

            accounts for the difference in the control volume widths. This is the
            definiton from [1], which is the same as that in [2] but with slightly
            different notation.

            [1] Torchio, M et al. "LIONSIMBA: A Matlab Framework Based on a Finite
            Volume Model Suitable for Li-Ion Battery Design, Simulation, and Control."
            (2016).
            [2] Recktenwald, Gerald. "The control-volume finite-difference
            approximation to the diffusion equation." (2012).
            """
            # Create appropriate submesh by combining submeshes in domain
            submesh = self._submesh(array.domain, pybamm.SubMesh2D)

            # Get second dimension length for use later
            second_dim_repeats = self._get_auxiliary_domain_repeats(
                discretised_symbol.domains
            )

            # Create 1D matrix using submesh
            # n = submesh.npts
            n_lr = submesh.npts_lr
            n_tb = submesh.npts_tb

            if shift_key == "node to edge":
                if direction == "lr":
                    # Matrix to compute values at the exterior edges
                    edges_sub_matrix_left = csr_matrix(
                        ([1.5, -0.5], ([0, 0], [0, 1])), shape=(1, n_lr)
                    )
                    edges_sub_matrix_center = csr_matrix((n_lr - 1, n_lr))
                    edges_sub_matrix_right = csr_matrix(
                        ([-0.5, 1.5], ([0, 0], [n_lr - 2, n_lr - 1])), shape=(1, n_lr)
                    )
                    edges_sub_matrix = vstack(
                        [
                            edges_sub_matrix_left,
                            edges_sub_matrix_center,
                            edges_sub_matrix_right,
                        ]
                    )
                    edges_sub_matrix = block_diag((edges_sub_matrix,) * n_tb)

                    # Generate full matrix from the submatrix
                    edges_matrix = self._block_diagonal(
                        edges_sub_matrix, second_dim_repeats
                    )

                    # Matrix to extract the node values running from the first node
                    # to the penultimate node in the primary dimension (D_1 in the
                    # definiton of the harmonic mean)
                    sub_matrix_D1 = hstack(
                        [eye(n_lr - 1, dtype=np.float64), csr_matrix((n_lr - 1, 1))]
                    )
                    sub_matrix_D1 = block_diag((sub_matrix_D1,) * n_tb)
                    matrix_D1 = self._block_diagonal(sub_matrix_D1, second_dim_repeats)
                    D1 = pybamm.Matrix(matrix_D1) @ array

                    # Matrix to extract the node values running from the second node
                    # to the final node in the primary dimension  (D_2 in the
                    # definiton of the harmonic mean)
                    sub_matrix_D2 = hstack(
                        [csr_matrix((n_lr - 1, 1)), eye(n_lr - 1, dtype=np.float64)]
                    )
                    sub_matrix_D2 = block_diag((sub_matrix_D2,) * n_tb)
                    matrix_D2 = self._block_diagonal(sub_matrix_D2, second_dim_repeats)
                    D2 = pybamm.Matrix(matrix_D2) @ array

                    # Compute weight beta
                    dx = submesh.d_edges_lr
                    sub_beta = dx[:-1] / (dx[1:] + dx[:-1])
                    sub_beta = np.tile(sub_beta, n_tb)[:, np.newaxis]
                    beta = pybamm.Array(
                        np.kron(np.ones((second_dim_repeats, 1)), sub_beta)
                    )

                    # dx_real = dx * length, therefore, beta is unchanged
                    # Compute harmonic mean on internal edges
                    D_eff = D1 * D2 / (D2 * beta + D1 * (1 - beta))

                    # Matrix to pad zeros at the beginning and end of the array where
                    # the exterior edge values will be added
                    sub_matrix = vstack(
                        [
                            csr_matrix((1, n_lr - 1)),
                            eye(n_lr - 1, dtype=np.float64),
                            csr_matrix((1, n_lr - 1)),
                        ]
                    )
                    sub_matrix = block_diag((sub_matrix,) * n_tb)

                    # Generate full matrix from the submatrix
                    matrix = self._block_diagonal(sub_matrix, second_dim_repeats)

                    return (
                        pybamm.Matrix(edges_matrix) @ array
                        + pybamm.Matrix(matrix) @ D_eff
                    )
                else:
                    # Matrix to compute values at the exterior edges
                    # Matrix to compute values at the exterior edges
                    one_fives_top = np.ones(n_lr) * 1.5
                    neg_zero_fives_top = np.ones(n_lr) * -0.5
                    rows = np.arange(0, n_lr)
                    cols_first = np.arange(0, n_lr)
                    cols_second = np.arange(n_lr, 2 * n_lr)
                    data = np.hstack([one_fives_top, neg_zero_fives_top])
                    cols = np.hstack([cols_first, cols_second])
                    rows = np.hstack([rows, rows])
                    edges_sub_matrix_top = csr_matrix(
                        (data, (rows, cols)), shape=(n_lr, n_lr * n_tb)
                    )
                    cols_first = np.arange((n_tb - 2) * (n_lr), (n_tb - 1) * (n_lr))
                    cols_second = np.arange((n_tb - 1) * (n_lr), (n_tb) * (n_lr))
                    data = np.hstack([neg_zero_fives_top, one_fives_top])
                    cols = np.hstack([cols_first, cols_second])
                    edges_sub_matrix_bottom = csr_matrix(
                        (data, (rows, cols)), shape=(n_lr, n_lr * n_tb)
                    )
                    edges_sub_matrix_center = csr_matrix(
                        ((n_tb - 1) * n_lr, n_tb * n_lr)
                    )
                    edges_sub_matrix = vstack(
                        [
                            edges_sub_matrix_top,
                            edges_sub_matrix_center,
                            edges_sub_matrix_bottom,
                        ]
                    )

                    # Generate full matrix from the submatrix
                    edges_matrix = self._block_diagonal(
                        edges_sub_matrix, second_dim_repeats
                    )

                    # Matrix to extract the node values running from the first node
                    # to the penultimate node in the primary dimension (D_1 in the
                    # definiton of the harmonic mean)
                    sub_matrix_D1 = hstack(
                        [eye(n_lr * (n_tb - 1)), csr_matrix((n_lr * (n_tb - 1), n_lr))]
                    )
                    matrix_D1 = self._block_diagonal(sub_matrix_D1, second_dim_repeats)
                    D1 = pybamm.Matrix(matrix_D1) @ array

                    # Matrix to extract the node values running from the second node
                    # to the final node in the primary dimension  (D_2 in the
                    # definiton of the harmonic mean)
                    sub_matrix_D2 = hstack(
                        [csr_matrix((n_lr * (n_tb - 1), n_lr)), eye(n_lr * (n_tb - 1))]
                    )
                    matrix_D2 = self._block_diagonal(sub_matrix_D2, second_dim_repeats)
                    D2 = pybamm.Matrix(matrix_D2) @ array

                    # Compute weight beta
                    dx = submesh.d_edges_tb
                    sub_beta = (dx[:-1] / (dx[1:] + dx[:-1]))[:, np.newaxis]
                    sub_beta = np.repeat(sub_beta, n_lr, axis=0)
                    beta = pybamm.Array(
                        np.kron(np.ones((second_dim_repeats, 1)), sub_beta)
                    )

                    # dx_real = dx * length, therefore, beta is unchanged
                    # Compute harmonic mean on internal edges
                    # Note: add small number to denominator to regularise D_eff
                    D_eff = D1 * D2 / (D2 * beta + D1 * (1 - beta))

                    # Matrix to pad zeros at the beginning and end of the array where
                    # the exterior edge values will be added
                    sub_matrix = vstack(
                        [
                            csr_matrix((n_lr, n_lr * (n_tb - 1))),
                            eye(n_lr * (n_tb - 1)),
                            csr_matrix((n_lr, n_lr * (n_tb - 1))),
                        ]
                    )

                    # Generate full matrix from the submatrix
                    matrix = self._block_diagonal(sub_matrix, second_dim_repeats)

                    return (
                        pybamm.Matrix(edges_matrix) @ array
                        + pybamm.Matrix(matrix) @ D_eff
                    )

            elif shift_key == "edge to node":
                # Matrix to extract the edge values running from the first edge
                # to the penultimate edge in the primary dimension (D_1 in the
                # definiton of the harmonic mean)
                raise NotImplementedError

            else:
                raise ValueError(f"shift key '{shift_key}' not recognised")

        # If discretised_symbol evaluates to number there is no need to average
        if discretised_symbol.size == 1:
            out = discretised_symbol
        elif method == "arithmetic":
            out = arithmetic_mean(discretised_symbol, direction)
        elif method == "harmonic":
            out = harmonic_mean(discretised_symbol, direction)
        else:
            raise ValueError(f"method '{method}' not recognised")
        return out

    def upwind_or_downwind(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        bcs: BoundaryConditions,
        lr_direction: Literal["upwind", "downwind"] | None,
        tb_direction: Literal["upwind", "downwind"] | None = None,
    ) -> pybamm.Symbol:
        """
        Implement an upwinding operator. Currently, this requires the symbol to have
        a Dirichlet boundary condition on the left side or bottom side (for upwinding) or
        right side or top side (for downwinding).

        Parameters
        ----------
        symbol : :class:`pybamm.SpatialVariable`
            The variable to be discretised
        discretised_gradient : :class:`pybamm.Vector`
            Contains the discretised gradient of symbol
        bcs : dict of tuples (:class:`pybamm.Scalar`, str)
            Dictionary (with keys "left" and "right") of boundary conditions. Each
            boundary condition consists of a value and a flag indicating its type
            (e.g. "Dirichlet")
        lr_direction : str
            Direction in which to apply the operator (upwind or downwind) in the lr direction
        tb_direction : str
            Direction in which to apply the operator (upwind or downwind) in the tb direction
        """
        if symbol not in bcs:
            raise pybamm.ModelError(
                f"Boundary conditions must be provided for {lr_direction}ing '{symbol}' and {tb_direction}ing '{symbol}'"
            )

        if lr_direction == "upwind":
            lr_bc_side = "left"
        elif lr_direction == "downwind":
            lr_bc_side = "right"
        elif lr_direction is None:
            lr_bc_side = None
        else:
            raise ValueError(f"direction '{lr_direction}' not recognised")

        if tb_direction == "upwind":
            tb_bc_side = "bottom"
        elif tb_direction == "downwind":
            tb_bc_side = "top"
        elif tb_direction is None:
            tb_bc_side = None
        else:
            raise ValueError(f"direction '{tb_direction}' not recognised")

        if (
            lr_bc_side is not None
            and lr_bc_side in bcs[symbol]
            and bcs[symbol][lr_bc_side][1] != "Dirichlet"
        ):
            raise pybamm.ModelError(
                "Dirichlet boundary conditions must be provided for "
                f"{lr_direction}ing '{symbol}' and {tb_direction}ing '{symbol}'"
            )
        elif lr_bc_side is None:
            symbol_out_lr = self.node_to_edge(discretised_symbol, direction="lr")
        else:
            # Extract only the relevant boundary condition as the model might have
            # both. The inflow face takes the boundary value, not the averaging ghost
            bc_subset = {lr_bc_side: bcs[symbol][lr_bc_side]}
            symbol_out_lr, _ = self.add_ghost_nodes(
                symbol, discretised_symbol, bc_subset, use_boundary_value=True
            )

        if (
            tb_bc_side is not None
            and tb_bc_side in bcs[symbol]
            and bcs[symbol][tb_bc_side][1] != "Dirichlet"
        ):
            raise pybamm.ModelError(
                "Dirichlet boundary conditions must be provided for "
                f"{lr_direction}ing '{symbol}' and {tb_direction}ing '{symbol}'"
            )
        elif tb_bc_side is None:
            symbol_out_tb = self.node_to_edge(discretised_symbol, direction="tb")
        else:
            # Extract only the relevant boundary condition as the model might have
            # both. The inflow face takes the boundary value, not the averaging ghost
            bc_subset = {tb_bc_side: bcs[symbol][tb_bc_side]}
            symbol_out_tb, _ = self.add_ghost_nodes(
                symbol, discretised_symbol, bc_subset, use_boundary_value=True
            )

        return pybamm.VectorField(symbol_out_lr, symbol_out_tb)
