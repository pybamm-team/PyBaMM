#
# Finite Volume discretisation class
#
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from scipy.sparse import (
    coo_matrix,
    csr_matrix,
    diags,
    eye,
    hstack,
    kron,
    lil_matrix,
    spdiags,
    vstack,
)

import pybamm
from pybamm.type_definitions import (
    BoundaryConditions,
    BoundaryConditionsOf,
    GeometryLimit,
    IntegrationDimension,
    IntegrationDirection,
    SymbolDomains,
)
from pybamm.util import _is_flux_boundary_condition


class FiniteVolume(pybamm.SpatialMethod):
    """
    A class which implements the steps specific to the finite volume method during
    discretisation.

    For broadcast and mass_matrix, we follow the default behaviour from SpatialMethod.

    Parameters
    ----------
    options : dict-like, optional
        A dictionary of options to be passed to the spatial method:

        - "extrapolation", which has options for "order" and "use_bcs". It sets the
          order separately for `pybamm.BoundaryValue` and `pybamm.BoundaryGradient`.
          Default is "linear" for the value and quadratic for the gradient.
        - "harmonic flux coefficients" (bool, default False). If True, a coefficient
          multiplying a signed sum of gradient terms, such as the electrolyte
          conductivity in ``kappa * (chi * grad(c_e) - grad(phi_e))``, is averaged
          onto faces with the harmonic mean, which is second order across a jump in
          the coefficient. A coefficient of a single gradient always takes the
          harmonic mean.
    """

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(options)
        self.options.setdefault("harmonic flux coefficients", False)
        if not isinstance(self.options["harmonic flux coefficients"], bool):
            raise pybamm.OptionError(
                "'harmonic flux coefficients' must be a bool, not "
                f"{self.options['harmonic flux coefficients']!r}"
            )

    def build(self, mesh: pybamm.Mesh) -> None:
        super().build(mesh)

        # add npts_for_broadcast to mesh domains for this particular discretisation
        for dom in mesh:
            mesh[dom].npts_for_broadcast_to_nodes = mesh[dom].npts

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
        symbol_mesh = self._submesh(symbol.domain, pybamm.SubMesh1D)
        repeats = self._get_auxiliary_domain_repeats(symbol.domains)
        if symbol.evaluates_on_edges("primary"):
            if isinstance(symbol_mesh, pybamm.SymbolicSubMesh1D):
                edges = self._get_edges_symbolic_mesh(symbol.domains["primary"])
                entries = self._repeat_vector(edges, repeats)
                entries = entries.with_domains(symbol)
            else:
                entries = pybamm.Vector(
                    np.tile(symbol_mesh.edges, repeats), domains=symbol.domains
                )
        else:
            if isinstance(symbol_mesh, pybamm.SymbolicSubMesh1D):
                nodes = self._get_nodes_symbolic_mesh(symbol.domains["primary"])
                entries = self._repeat_vector(nodes, repeats)
                entries = entries.with_domains(symbol)
            else:
                entries = pybamm.Vector(
                    np.tile(symbol_mesh.nodes, repeats), domains=symbol.domains
                )

        return entries

    @staticmethod
    def _repeat_vector(vector: pybamm.Symbol, repeats: int) -> pybamm.Symbol:
        """
        Stack copies of a column vector end to end.

        Parameters
        ----------
        vector : :class:`pybamm.Symbol`
            The column vector to repeat.
        repeats : int
            The number of copies.

        Returns
        -------
        :class:`pybamm.Symbol`
            The stacked copies, of size ``repeats * vector.size``.
        """
        if repeats == 1:
            return vector
        # Not a Kronecker product with ``vector``: pybamm's Jacobian and the Python
        # and JAX evaluators cannot take one with a non-constant factor
        tile = csr_matrix(kron(np.ones((repeats, 1)), eye(vector.size)))
        return pybamm.Matrix(tile) @ vector

    @staticmethod
    def _scaled_matrix(stencil: pybamm.Matrix, scale: pybamm.Symbol) -> pybamm.Symbol:
        """
        A constant matrix with its rows or its columns scaled.

        Parameters
        ----------
        stencil : :class:`pybamm.Matrix`
            The constant matrix.
        scale : :class:`pybamm.Symbol`
            A column vector that scales the rows of ``stencil``, or a row vector that
            scales its columns.

        Returns
        -------
        :class:`pybamm.Symbol`
            A :class:`pybamm.Matrix` when ``scale`` is constant, and otherwise the
            product ``stencil * scale``.
        """
        return pybamm.simplify_if_constant(pybamm.Multiplication(stencil, scale))

    @staticmethod
    def _apply_matrix(matrix: pybamm.Symbol, vector: pybamm.Symbol) -> pybamm.Symbol:
        """
        Multiply a vector by a matrix, keeping the left of the product constant.

        A matrix ``stencil * scale``, a constant ``stencil`` with its rows or columns
        scaled by a non-constant vector ``scale``, gives ``scale * (stencil @ vector)``
        for rows and ``stencil @ (scale.T * vector)`` for columns. Any other matrix
        gives ``matrix @ vector``.

        Parameters
        ----------
        matrix : :class:`pybamm.Symbol`
            The matrix.
        vector : :class:`pybamm.Symbol`
            The vector to multiply.

        Returns
        -------
        :class:`pybamm.Symbol`
            The product of ``matrix`` and ``vector``.
        """
        if (
            isinstance(matrix, pybamm.Multiplication)
            and matrix.left.is_constant()
            and not matrix.right.is_constant()
        ):
            stencil, scale = matrix.orphans
            shape = scale.shape
            if len(shape) < 2 or shape[1] == 1:
                return scale * (stencil @ vector)
            if shape[0] == 1:
                if isinstance(scale, pybamm.Transpose):
                    column = scale.orphans[0]
                else:
                    column = pybamm.Transpose(scale)
                return stencil @ (column * vector)
        return matrix @ vector

    def gradient(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """Matrix-vector multiplication to implement the gradient operator.
        See :meth:`pybamm.SpatialMethod.gradient`
        """
        # Discretise symbol
        domain = symbol.domain

        # Validate boundary conditions once
        bcs = boundary_conditions.get(symbol, {})
        for bc in bcs.values():
            if bc[1] not in [
                "Dirichlet",
                "Neumann",
            ] and not _is_flux_boundary_condition(bc[1]):
                raise pybamm.ModelError(
                    f"boundary condition must be Dirichlet, Neumann or ('Flux', pybamm.Symbol), not '{bc[1]}'"
                )

        dirichlet_type_bc = [side for side, bc in bcs.items() if bc[1] == "Dirichlet"]
        neumann_type_bc = [side for side, bc in bcs.items() if bc[1] == "Neumann"]
        flux_type_bc = [
            side for side, bc in bcs.items() if _is_flux_boundary_condition(bc[1])
        ]

        # Add Dirichlet boundary conditions, if defined
        if dirichlet_type_bc:
            # add ghost nodes and update domain
            discretised_symbol, domain = self.add_ghost_nodes(
                symbol, discretised_symbol, bcs
            )

        # note in 1D cartesian, cylindrical and spherical grad are the same
        gradient_matrix = self.gradient_matrix(domain, symbol.domains)

        # Multiply by gradient matrix
        out = self._apply_matrix(gradient_matrix, discretised_symbol)

        # Add Neumann boundary conditions, if defined
        if neumann_type_bc:
            out = self.add_neumann_values(symbol, out, bcs, domain)

        # Extrapolate to the boundary edges to ensure gradient has the expected length
        if flux_type_bc:
            out = self._extrapolate_gradient_to_boundaries(
                symbol, out, flux_type_bc, domain
            )

        return out

    def _get_edges_symbolic_mesh(self, domains: Sequence[str]) -> pybamm.Symbol:
        submeshes = [self._submesh(domain, pybamm.SubMesh1D) for domain in domains]
        edges_list = []
        for i, submesh_ in enumerate(submeshes):
            if i == 0:
                edges_ = pybamm.Vector(submesh_.edges)
            else:
                edges_ = pybamm.Vector(submesh_.edges[1:])
            # edges_ = submesh_.edges
            if isinstance(submesh_, pybamm.SymbolicSubMesh1D):
                edges_ = edges_ * submesh_.length + submesh_.min
            edges_list.append(edges_)
        edges = pybamm.numpy_concatenation(*edges_list)
        return edges

    def _get_nodes_symbolic_mesh(self, domains: Sequence[str]) -> pybamm.Symbol:
        submeshes = [self._submesh(domain_, pybamm.SubMesh1D) for domain_ in domains]
        nodes_list = []
        for submesh_ in submeshes:
            nodes_ = pybamm.Vector(submesh_.nodes)
            if isinstance(submesh_, pybamm.SymbolicSubMesh1D):
                nodes_ = nodes_ * submesh_.length + submesh_.min
            nodes_list.append(nodes_)
        nodes = pybamm.numpy_concatenation(*nodes_list)
        return nodes

    def _get_d_nodes_symbolic_mesh(self, domains: Sequence[str]) -> pybamm.Symbol:
        nodes = self._get_nodes_symbolic_mesh(domains)
        diff_matrix = diags(
            [-1.0, 1.0], [0, 1], shape=(nodes.size - 1, nodes.size), dtype=None
        )
        d_nodes = pybamm.Matrix(diff_matrix) @ nodes
        return d_nodes

    def _get_d_edges_symbolic_mesh(self, domains: Sequence[str]) -> pybamm.Symbol:
        edges = self._get_edges_symbolic_mesh(domains)
        diff_matrix = diags(
            [-1.0, 1.0], [0, 1], shape=(edges.size - 1, edges.size), dtype=None
        )
        d_edges = pybamm.Matrix(diff_matrix) @ edges
        return d_edges

    def _get_first_node(self, domains: Sequence[str]) -> pybamm.Symbol:
        submesh = self._submesh(domains[0], pybamm.SubMesh1D)
        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
            first_node = pybamm.Scalar(submesh.nodes[0]) * submesh.length + submesh.min
        else:
            first_node = pybamm.Scalar(submesh.nodes[0])
        return first_node

    def _get_last_node(self, domains: Sequence[str]) -> pybamm.Symbol:
        submesh = self._submesh(domains[-1], pybamm.SubMesh1D)
        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
            last_node = pybamm.Scalar(submesh.nodes[-1]) * submesh.length + submesh.min
        else:
            last_node = pybamm.Scalar(submesh.nodes[-1])
        return last_node

    def _get_edges_left_right_symbolic_mesh(
        self, domains: Sequence[str]
    ) -> tuple[pybamm.Symbol, pybamm.Symbol]:
        submeshes = [self._submesh(domain, pybamm.SubMesh1D) for domain in domains]
        edges_left_list = []
        edges_right_list = []
        for i, submesh_ in enumerate(submeshes):
            if i == 0:
                edges_left = submesh_.edges
                edges_right = submesh_.edges[1:]
            else:
                edges_left = submesh_.edges[1:]
                edges_right = submesh_.edges[1:]
            if i == len(submeshes) - 1:
                edges_left = edges_left[:-1]
            edges_left = pybamm.Vector(edges_left)
            edges_right = pybamm.Vector(edges_right)
            if isinstance(submesh_, pybamm.SymbolicSubMesh1D):
                edges_left = edges_left * submesh_.length + submesh_.min
                edges_right = edges_right * submesh_.length + submesh_.min
            edges_left_list.append(edges_left)
            edges_right_list.append(edges_right)
        edges_left = pybamm.numpy_concatenation(*edges_left_list)
        edges_right = pybamm.numpy_concatenation(*edges_right_list)
        return edges_left, edges_right

    def gradient_matrix(
        self, domain: Sequence[str], domains: SymbolDomains
    ) -> pybamm.Symbol:
        """
        Gradient matrix for finite volumes in the appropriate domain.
        Equivalent to grad(y) = (y[1:] - y[:-1])/dx

        Parameters
        ----------
        domain : list
            The domain in which to compute the gradient matrix, including ghost nodes
        domains : dict
            The domain and auxiliary domains of the symbol being differentiated

        Returns
        -------
        :class:`pybamm.Symbol`
            The (sparse) finite volume gradient matrix for the domain. On a mesh with
            a symbolic length it is a constant matrix with symbolically scaled rows.
        """
        # Create appropriate submesh by combining submeshes in primary domain
        submesh = self._submesh(domain, pybamm.SubMesh1D)
        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
            e = 1 / self._get_d_nodes_symbolic_mesh(domain)
        else:
            e = pybamm.Vector(1 / submesh.d_nodes)

        # Create 1D matrix using submesh
        n = submesh.npts
        sub_matrix = diags([-1.0, 1.0], [0, 1], shape=(n - 1, n), dtype=None)

        # number of repeats
        second_dim_repeats = self._get_auxiliary_domain_repeats(domains)

        stencil = pybamm.Matrix(self._block_diagonal(sub_matrix, second_dim_repeats))
        return self._scaled_matrix(stencil, self._repeat_vector(e, second_dim_repeats))

    def divergence(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """Matrix-vector multiplication to implement the divergence operator.
        See :meth:`pybamm.SpatialMethod.divergence`
        """
        discretised_symbol = self.add_flux_values(
            symbol, discretised_symbol, boundary_conditions
        )

        submesh = self._submesh(symbol.domain, pybamm.SubMesh1D)

        divergence_matrix = self.divergence_matrix(symbol.domains)

        # check coordinate system
        if submesh.coord_sys in ["cylindrical polar", "spherical polar"]:
            second_dim_repeats = self._get_auxiliary_domain_repeats(symbol.domains)
            # create np.array of repeated submesh.edges
            if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                edges = self._get_edges_symbolic_mesh(symbol.domains["primary"])
            else:
                edges = pybamm.Vector(submesh.edges)

            r_edges = self._repeat_vector(edges, second_dim_repeats)
            if submesh.coord_sys == "spherical polar":
                flux = (r_edges**2) * discretised_symbol
            elif submesh.coord_sys == "cylindrical polar":
                flux = r_edges * discretised_symbol
        else:
            flux = discretised_symbol

        return self._apply_matrix(divergence_matrix, flux)

    def divergence_matrix(self, domains: SymbolDomains) -> pybamm.Symbol:
        """
        Divergence matrix for finite volumes in the appropriate domain.
        Equivalent to div(N) = (N[1:] - N[:-1])/dx

        Parameters
        ----------
        domains : dict
            The domain(s) and auxiliary domain in which to compute the divergence matrix

        Returns
        -------
        :class:`pybamm.Symbol`
            The (sparse) finite volume divergence matrix for the domain. On a mesh
            with a symbolic length it is a constant matrix with symbolically scaled
            rows.
        """
        # Create appropriate submesh by combining submeshes in domain
        submesh = self._submesh(domains["primary"], pybamm.SubMesh1D)
        symbolic = isinstance(submesh, pybamm.SymbolicSubMesh1D)
        if symbolic:
            d_edges = self._get_d_edges_symbolic_mesh(domains["primary"])
        else:
            d_edges = pybamm.Vector(submesh.d_edges)

        # check coordinate system
        if submesh.coord_sys in ["cylindrical polar", "spherical polar"]:
            if symbolic:
                r_edges_left, r_edges_right = self._get_edges_left_right_symbolic_mesh(
                    domains["primary"]
                )
            else:
                r_edges_left = pybamm.Vector(submesh.edges[:-1])
                r_edges_right = pybamm.Vector(submesh.edges[1:])
            if submesh.coord_sys == "spherical polar":
                d_edges = (r_edges_right**3 - r_edges_left**3) / 3
            elif submesh.coord_sys == "cylindrical polar":
                d_edges = (r_edges_right**2 - r_edges_left**2) / 2
        e = 1 / d_edges

        # Create matrix using submesh
        n = submesh.npts + 1
        sub_matrix = diags([-1.0, 1.0], [0, 1], shape=(n - 1, n), dtype=None)

        # repeat matrix for each node in secondary dimensions
        second_dim_repeats = self._get_auxiliary_domain_repeats(domains)
        stencil = pybamm.Matrix(self._block_diagonal(sub_matrix, second_dim_repeats))
        return self._scaled_matrix(stencil, self._repeat_vector(e, second_dim_repeats))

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

    def integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        integration_dimension: IntegrationDimension,
        integration_variable: list[pybamm.SpatialVariable],
    ) -> pybamm.Symbol:
        """Vector-vector dot product to implement the integral operator."""
        integration_vector = self.definite_integral_matrix(
            child, integration_dimension=integration_dimension
        )
        return self._apply_matrix(integration_vector, discretised_child)

    def definite_integral_matrix(
        self,
        child: pybamm.Symbol,
        vector_type: str = "row",
        integration_dimension: IntegrationDimension = "primary",
    ) -> pybamm.Symbol:
        """
        Matrix for finite-volume implementation of the definite integral in the
        primary dimension

        .. math::
            I = \\int_{a}^{b}\\!f(s)\\,ds

        for where :math:`a` and :math:`b` are the left-hand and right-hand boundaries of
        the domain respectively

        Parameters
        ----------
        child : :class:`pybamm.Symbol`
            The symbol being integrated
        vector_type : str, optional
            Whether to return a row or column vector in the primary dimension
            (default is row)
        integration_dimension : str, optional
            The dimension in which to integrate (default is "primary")

        Returns
        -------
        :class:`pybamm.Symbol`
            The finite volume integral matrix for the domain. On a mesh with a
            symbolic length it is a constant matrix with symbolic scaling.
        """
        domains = child.domains
        if vector_type != "row" and integration_dimension != "primary":
            raise NotImplementedError(
                f"Integral in {integration_dimension} vector only implemented in 'row' form"
            )

        domain = child.domains[integration_dimension]
        submesh = self._submesh(domain, pybamm.SubMesh1D)
        symbolic = isinstance(submesh, pybamm.SymbolicSubMesh1D)

        # check coordinate system
        if submesh.coord_sys in ["cylindrical polar", "spherical polar"]:
            if symbolic:
                r_edges_left, r_edges_right = self._get_edges_left_right_symbolic_mesh(
                    domain
                )
            else:
                r_edges_left = pybamm.Vector(submesh.edges[:-1])
                r_edges_right = pybamm.Vector(submesh.edges[1:])
            if submesh.coord_sys == "spherical polar":
                d_edges = 4 * np.pi * (r_edges_right**3 - r_edges_left**3) / 3
            elif submesh.coord_sys == "cylindrical polar":
                d_edges = 2 * np.pi * (r_edges_right**2 - r_edges_left**2) / 2
        elif symbolic:
            d_edges = self._get_d_edges_symbolic_mesh(domain)
        else:
            d_edges = pybamm.Vector(submesh.d_edges)
        n = submesh.npts
        possible_dimensions = ["primary", "secondary", "tertiary", "quaternary"]
        if integration_dimension == "primary":
            # repeat matrix for each node in secondary dimensions
            second_dim_repeats = self._get_auxiliary_domain_repeats(domains)
            weights = self._repeat_vector(d_edges, second_dim_repeats)
            if vector_type == "row":
                sub_matrix = np.ones((1, n))
                weights = pybamm.Transpose(weights)
            else:
                sub_matrix = np.ones((n, 1))
            stencil = self._block_diagonal(sub_matrix, second_dim_repeats)
        elif integration_dimension in ("secondary", "tertiary", "quaternary"):
            this_dimension_index = possible_dimensions.index(integration_dimension)
            # get lower dimensions and the corresponding domains, i.e. if integration_dimension is "secondary",
            # lower_dimensions is ["primary"] and lower_domains is [child.domains["primary"]]
            lower_dimensions = possible_dimensions[:this_dimension_index]
            lower_domains = [child.domains[dimension] for dimension in lower_dimensions]
            # get higher dimensions, i.e. if integration_dimension is "secondary",
            # higher_dimensions is ["tertiary", "quaternary"]
            higher_dimensions = possible_dimensions[this_dimension_index + 1 :]
            n_lower_pts = 1
            #  Lower dimensions should be repeated, so add them to the eye matrix
            for lower_domain, lower_dimension in zip(
                lower_domains, lower_dimensions, strict=False
            ):
                lower_submesh = self._submesh(lower_domain, pybamm.SubMesh1D)
                if child.evaluates_on_edges(lower_dimension):
                    n_lower_pts *= lower_submesh.edges.size
                else:
                    n_lower_pts *= lower_submesh.npts
            int_matrix = kron(np.ones((1, n)), eye(n_lower_pts))

            # Higher dimensions should be tiled, so repeat the matrix for each higher dimension.
            higher_repeats = self._get_auxiliary_domain_repeats(
                {k: v for k, v in domains.items() if (k in higher_dimensions)}
            )
            stencil = self._block_diagonal(int_matrix, higher_repeats)
            # the weight of each column is that of its point in the integration domain
            spread = kron(
                np.ones((higher_repeats, 1)),
                self._block_diagonal(np.ones((n_lower_pts, 1)), n),
            )
            weights = pybamm.Transpose(pybamm.Matrix(csr_matrix(spread)) @ d_edges)
        return self._scaled_matrix(pybamm.Matrix(stencil), weights)

    def indefinite_integral(
        self,
        child: pybamm.Symbol,
        discretised_child: pybamm.Symbol,
        direction: IntegrationDirection,
    ) -> pybamm.Symbol:
        """Implementation of the indefinite integral operator."""

        # Different integral matrix depending on whether the integrand evaluates on
        # edges or nodes
        if child.evaluates_on_edges("primary"):
            integration_matrix = self.indefinite_integral_matrix_edges(
                child.domains, direction
            )
        else:
            # Check coordinate system is not cylindrical or spherical polar for
            # the case where child evaluates on edges
            # If it becomes necessary to implement this, will need to think about what
            # the cylindrical/spherical polar indefinite integral should be
            submesh = self._submesh(child.domain, pybamm.SubMesh1D)
            if submesh.coord_sys in ["cylindrical polar", "spherical polar"]:
                raise NotImplementedError(
                    f"Indefinite integral on a {submesh.coord_sys} domain is not "
                    "implemented"
                )
            integration_matrix = self.indefinite_integral_matrix_nodes(
                child.domains, direction
            )

        # Don't need to check for cylindrical/spherical domains as we have ruled
        # these out in the case that involves integrating a divergence
        # (child evaluates on nodes)
        out = self._apply_matrix(integration_matrix, discretised_child)

        out = out.with_domains(child)

        return out

    def indefinite_integral_matrix_edges(
        self, domains: SymbolDomains, direction: IntegrationDirection
    ) -> pybamm.Symbol:
        """
        Matrix for finite-volume implementation of the indefinite integral where the
        integrand is evaluated on mesh edges (shape (n+1, 1)).
        The integral will then be evaluated on mesh nodes (shape (n, 1)).

        Parameters
        ----------
        domains : dict
            The domain(s) and auxiliary domains of integration
        direction : str
            The direction of integration (forward or backward). See notes.

        Returns
        -------
        :class:`pybamm.Matrix`
            The finite volume integral matrix for the domain

        Notes
        -----

        **Forward integral**

        .. math::
            F(x) = \\int_0^x\\!f(u)\\,du

        The indefinite integral must satisfy the following conditions:

        - :math:`F(0) = 0`
        - :math:`f(x) = \\frac{dF}{dx}`

        or, in discrete form,

        - `BoundaryValue(F, "left") = 0`, i.e. :math:`3*F_0 - F_1 = 0`
        - :math:`f_{i+1/2} = (F_{i+1} - F_i) / dx_{i+1/2}`

        Hence we must have

        - :math:`F_0 = du_{1/2} * f_{1/2} / 2`
        - :math:`F_{i+1} = F_i + du_{i+1/2} * f_{i+1/2}`

        Note that :math:`f_{-1/2}` and :math:`f_{end+1/2}` are included in the discrete
        integrand vector `f`, so we add a column of zeros at each end of the
        indefinite integral matrix to ignore these.

        **Backward integral**

        .. math::
            F(x) = \\int_x^{end}\\!f(u)\\,du

        The indefinite integral must satisfy the following conditions:

        - :math:`F(end) = 0`
        - :math:`f(x) = -\\frac{dF}{dx}`

        or, in discrete form,

        - `BoundaryValue(F, "right") = 0`, i.e. :math:`3*F_{end} - F_{end-1} = 0`
        - :math:`f_{i+1/2} = -(F_{i+1} - F_i) / dx_{i+1/2}`

        Hence we must have

        - :math:`F_{end} = du_{end+1/2} * f_{end-1/2} / 2`
        - :math:`F_{i-1} = F_i + du_{i-1/2} * f_{i-1/2}`

        Note that :math:`f_{-1/2}` and :math:`f_{end+1/2}` are included in the discrete
        integrand vector `f`, so we add a column of zeros at each end of the
        indefinite integral matrix to ignore these.
        """

        # Create appropriate submesh by combining submeshes in domain
        submesh = self._submesh(domains["primary"], pybamm.SubMesh1D)
        n = submesh.npts
        second_dim_repeats = self._get_auxiliary_domain_repeats(domains)
        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
            d_nodes = self._get_d_nodes_symbolic_mesh(domains["primary"])
        else:
            d_nodes = pybamm.Vector(submesh.d_nodes)
        if direction == "forward":
            offset = -np.arange(1, n, 1, dtype=np.float64)
            bc_column = 0
        elif direction == "backward":
            offset = np.arange(n, -1, -1, dtype=np.float64)
            bc_column = -1
        main_integral_matrix = spdiags(np.ones((offset.size, n - 1)), offset, n, n - 1)
        bc_offset_matrix = lil_matrix((n, n - 1))
        bc_offset_matrix[:, bc_column] = 1.0
        sub_matrix = main_integral_matrix + bc_offset_matrix / 2
        # add a column of zeros at each end
        zero_col = csr_matrix((n, 1))
        sub_matrix = hstack([zero_col, sub_matrix, zero_col])
        stencil = pybamm.Matrix(self._block_diagonal(sub_matrix, second_dim_repeats))
        # each interior edge is weighted by its width; the zero end columns take none
        pad = vstack([csr_matrix((1, n - 1)), eye(n - 1), csr_matrix((1, n - 1))])
        weights = self._repeat_vector(
            pybamm.Matrix(csr_matrix(pad)) @ d_nodes, second_dim_repeats
        )
        return self._scaled_matrix(stencil, pybamm.Transpose(weights))

    def indefinite_integral_matrix_nodes(
        self, domains: SymbolDomains, direction: IntegrationDirection
    ) -> pybamm.Symbol:
        """
        Matrix for finite-volume implementation of the (backward) indefinite integral
        where the integrand is evaluated on mesh nodes (shape (n, 1)).
        The integral will then be evaluated on mesh edges (shape (n+1, 1)).
        This is just a straightforward (backward) cumulative sum of the integrand

        Parameters
        ----------
        domains : dict
            The domain(s) and auxiliary domains of integration
        direction : str
            The direction of integration (forward or backward)

        Returns
        -------
        :class:`pybamm.Symbol`
            The finite volume integral matrix for the domain. On a mesh with a
            symbolic length it is a constant matrix with symbolically scaled columns.
        """

        # Create appropriate submesh by combining submeshes in domain
        submesh = self._submesh(domains["primary"], pybamm.SubMesh1D)
        n = submesh.npts
        second_dim_repeats = self._get_auxiliary_domain_repeats(domains)
        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
            d_edges = self._get_d_edges_symbolic_mesh(domains["primary"])
        else:
            d_edges = pybamm.Vector(submesh.d_edges)
        du_entries = [np.ones(n, dtype=np.float64)] * n
        if direction == "forward":
            offset = -np.arange(1, n + 1, 1, dtype=np.float64)  # from -1 down to -n
        elif direction == "backward":
            offset = np.arange(n - 1, -1, -1, dtype=np.float64)  # from n-1 down to 0
        sub_matrix = spdiags(du_entries, offset, n + 1, n)
        stencil = pybamm.Matrix(self._block_diagonal(sub_matrix, second_dim_repeats))
        weights = self._repeat_vector(d_edges, second_dim_repeats)
        return self._scaled_matrix(stencil, pybamm.Transpose(weights))

    def delta_function(
        self, symbol: pybamm.DeltaFunction, discretised_symbol: pybamm.Symbol
    ) -> pybamm.Symbol:
        """
        Delta function. Implemented as a vector whose only non-zero element is the
        first (if symbol.side = "left") or last (if symbol.side = "right"), with
        appropriate value so that the integral of the delta function across the whole
        domain is the same as the integral of the discretised symbol across the whole
        domain.

        See :meth:`pybamm.SpatialMethod.delta_function`
        """
        # Find the number of submeshes
        submesh = self._submesh(symbol.domain, pybamm.SubMesh1D)

        prim_pts = submesh.npts
        second_dim_repeats = self._get_auxiliary_domain_repeats(symbol.domains)

        # Create submatrix to compute delta function as a flux
        symbolic = isinstance(submesh, pybamm.SymbolicSubMesh1D)
        if submesh.coord_sys in ["cylindrical polar", "spherical polar"]:
            # Same measure as `definite_integral_matrix`; constant factors cancel
            if symbolic:
                r_left, r_right = self._get_edges_left_right_symbolic_mesh(
                    symbol.domain
                )
            else:
                r_left = pybamm.Vector(submesh.edges[:-1])
                r_right = pybamm.Vector(submesh.edges[1:])
            power = 3 if submesh.coord_sys == "spherical polar" else 2
            d_edges = r_right**power - r_left**power
        elif symbolic:
            d_edges = self._get_d_edges_symbolic_mesh(symbol.domain)
        else:
            d_edges = pybamm.Vector(submesh.d_edges)

        if symbol.side == "left":
            dx_sub_matrix = pybamm.Vector(
                csr_matrix(([1.0], ([0], [0])), shape=(d_edges.size, 1)).toarray()
            )
            sub_matrix = csr_matrix(([1.0], ([0], [0])), shape=(prim_pts, 1))
        elif symbol.side == "right":
            dx_sub_matrix = pybamm.Vector(
                csr_matrix(
                    ([1.0], ([d_edges.size - 1], [0])), shape=(d_edges.size, 1)
                ).toarray()
            )
            sub_matrix = csr_matrix(([1.0], ([prim_pts - 1], [0])), shape=(prim_pts, 1))
        else:
            raise pybamm.DiscretisationError(
                f"Cannot apply a delta function on side '{symbol.side}'; "
                "expected 'left' or 'right'"
            )

        dx = pybamm.Matrix(dx_sub_matrix.entries.T) @ d_edges
        # Calculate domain width using the same measure as the cell widths
        domain_width = pybamm.Matrix(np.ones((1, prim_pts))) @ d_edges
        # Generate full matrix from the submatrix, dense so that its elementwise
        # product with the child is dense
        matrix = pybamm.Matrix(
            self._block_diagonal(sub_matrix, second_dim_repeats).toarray()
        )

        # Return delta function, keep domains
        delta_fn = domain_width / dx * matrix * discretised_symbol
        delta_fn = delta_fn.with_domains(symbol)

        return delta_fn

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

        left_npts = left_mesh.npts
        right_npts = right_mesh.npts

        second_dim_repeats = self._get_auxiliary_domain_repeats(
            left_symbol_disc.domains
        )

        if second_dim_repeats != self._get_auxiliary_domain_repeats(
            right_symbol_disc.domains
        ):
            raise pybamm.DomainError(
                """Number of secondary points in subdomains do not match"""
            )

        left_sub_matrix = np.zeros((1, left_npts))
        left_sub_matrix[0][left_npts - 1] = 1
        left_matrix = pybamm.Matrix(
            self._block_diagonal(left_sub_matrix, second_dim_repeats)
        )

        right_sub_matrix = np.zeros((1, right_npts))
        right_sub_matrix[0][0] = 1
        right_matrix = pybamm.Matrix(
            self._block_diagonal(right_sub_matrix, second_dim_repeats)
        )

        # Finite volume derivative
        # Remove domains to avoid clash
        right_mesh_x = self._get_first_node(right_symbol_disc.domain)
        left_mesh_x = self._get_last_node(left_symbol_disc.domain)
        dx = right_mesh_x - left_mesh_x
        # divide after the product, as ``dx`` is symbolic on a symbolic mesh
        dy_r = (right_matrix @ right_symbol_disc) / dx
        dy_r = dy_r.without_domains()
        dy_l = (left_matrix @ left_symbol_disc) / dx
        dy_l = dy_l.without_domains()

        return dy_r - dy_l

    def add_ghost_nodes(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        bcs: BoundaryConditionsOf,
        *,
        use_boundary_value: bool = False,
    ) -> tuple[pybamm.Symbol, Sequence[str]]:
        """
        Add ghost nodes to a symbol.

        For Dirichlet bcs, for a boundary condition "y = a at the left-hand boundary",
        we concatenate a ghost node to the start of the vector y with value "2*a - y1"
        where y1 is the value of the first node, or with value "a" if
        `use_boundary_value` is True.
        Similarly for the right-hand boundary condition.

        For Neumann bcs no ghost nodes are added. Instead, the exact value provided
        by the boundary condition is used at the cell edge when calculating the
        gradient (see :meth:`pybamm.FiniteVolume.add_neumann_values`).

        Parameters
        ----------
        symbol : :class:`pybamm.SpatialVariable`
            The variable to be discretised
        discretised_symbol : :class:`pybamm.Vector`
            Contains the discretised variable
        bcs : dict of tuples (:class:`pybamm.Scalar`, str)
            Dictionary (with keys "left" and "right") of boundary conditions. Each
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
        # get relevant grid points
        domain = symbol.domain
        submesh = self.mesh[domain]

        # Prepare sizes and empty bcs_vector
        n = submesh.npts
        second_dim_repeats = self._get_auxiliary_domain_repeats(symbol.domains)

        # Catch if no boundary conditions are defined
        if "left" not in bcs and "right" not in bcs:
            raise ValueError(f"No boundary conditions have been provided for {symbol}")

        # Allow to only pass one boundary condition (for upwind/downwind)
        left = bcs.get("left", (None, None))
        right = bcs.get("right", (None, None))

        # Add ghost node(s) to domain where necessary and count number of
        # Dirichlet boundary conditions
        n_bcs = 0
        if left[1] == "Dirichlet":
            domain = [domain[0] + "_left ghost cell", *domain]
            n_bcs += 1
        if right[1] == "Dirichlet":
            domain = [*domain, domain[-1] + "_right ghost cell"]
            n_bcs += 1

        # Ghost node value is bc_factor * a + node_coefficient * y1
        if use_boundary_value:
            bc_factor, node_coefficient = 1, 0.0
        else:
            bc_factor, node_coefficient = 2, -1.0

        # Calculate values for ghost nodes for any Dirichlet boundary conditions
        if left[1] == "Dirichlet":
            lbc_sub_matrix = coo_matrix(([1.0], ([0], [0])), shape=(n + n_bcs, 1))
            lbc_matrix = self._block_diagonal(lbc_sub_matrix, second_dim_repeats)
            if left[0].evaluates_to_number():
                left_ghost_constant = (
                    bc_factor * left[0] * pybamm.Vector(np.ones(second_dim_repeats))
                )
            else:
                left_ghost_constant = bc_factor * left[0]
            lbc_vector = pybamm.Matrix(lbc_matrix) @ left_ghost_constant
        else:
            lbc_vector = pybamm.Vector(np.zeros((n + n_bcs) * second_dim_repeats))

        if right[1] == "Dirichlet":
            rbc_sub_matrix = coo_matrix(
                ([1.0], ([n + n_bcs - 1], [0])), shape=(n + n_bcs, 1)
            )
            rbc_matrix = self._block_diagonal(rbc_sub_matrix, second_dim_repeats)
            if right[0].evaluates_to_number():
                right_ghost_constant = (
                    bc_factor * right[0] * pybamm.Vector(np.ones(second_dim_repeats))
                )
            else:
                right_ghost_constant = bc_factor * right[0]
            rbc_vector = pybamm.Matrix(rbc_matrix) @ right_ghost_constant
        else:
            rbc_vector = pybamm.Vector(np.zeros((n + n_bcs) * second_dim_repeats))

        bcs_vector = lbc_vector + rbc_vector
        # Need to match the domain. E.g. in the case of the boundary condition
        # on the particle, the gradient has domain particle but the bcs_vector
        # has domain electrode, since it is a function of the macroscopic variables
        bcs_vector = bcs_vector.with_domains(discretised_symbol)

        # Make matrix to calculate ghost nodes
        # coo_matrix takes inputs (data, (row, col)) and puts data[i] at the point
        # (row[i], col[i]) for each index of data.
        if left[1] == "Dirichlet":
            left_ghost_vector = coo_matrix(
                ([node_coefficient], ([0], [0])), shape=(1, n)
            )
        else:
            left_ghost_vector = None
        if right[1] == "Dirichlet":
            right_ghost_vector = coo_matrix(
                ([node_coefficient], ([0], [n - 1])), shape=(1, n)
            )
        else:
            right_ghost_vector = None
        sub_matrix = vstack(
            [left_ghost_vector, eye(n, dtype=np.float64), right_ghost_vector]  # pyrefly: ignore[bad-argument-type] scipy skips None blocks; scipy-stubs does not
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
        domain: Sequence[str],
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
        submesh = self.mesh[domain]

        # Prepare sizes and empty bcs_vector
        n = submesh.npts - 1
        second_dim_repeats = self._get_auxiliary_domain_repeats(symbol.domains)

        left = bcs.get("left", (None, None))
        right = bcs.get("right", (None, None))

        # Count number of Neumann boundary conditions
        n_bcs = 0
        if left[1] == "Neumann":
            n_bcs += 1
        if right[1] == "Neumann":
            n_bcs += 1

        # Add any values from Neumann boundary conditions to the bcs vector
        if left[1] == "Neumann" and left[0] != 0:
            lbc_sub_matrix = coo_matrix(([1.0], ([0], [0])), shape=(n + n_bcs, 1))
            lbc_matrix = self._block_diagonal(lbc_sub_matrix, second_dim_repeats)
            if left[0].evaluates_to_number():
                left_bc = left[0] * pybamm.Vector(np.ones(second_dim_repeats))
            else:
                left_bc = left[0]
            lbc_vector = pybamm.Matrix(lbc_matrix) @ left_bc
        else:
            lbc_vector = pybamm.Vector(np.zeros((n + n_bcs) * second_dim_repeats))
        if right[1] == "Neumann" and right[0] != 0:
            rbc_sub_matrix = coo_matrix(
                ([1.0], ([n + n_bcs - 1], [0])), shape=(n + n_bcs, 1)
            )
            rbc_matrix = self._block_diagonal(rbc_sub_matrix, second_dim_repeats)
            if right[0].evaluates_to_number():
                right_bc = right[0] * pybamm.Vector(np.ones(second_dim_repeats))
            else:
                right_bc = right[0]
            rbc_vector = pybamm.Matrix(rbc_matrix) @ right_bc
        else:
            rbc_vector = pybamm.Vector(np.zeros((n + n_bcs) * second_dim_repeats))

        bcs_vector = lbc_vector + rbc_vector
        # Need to match the domain. E.g. in the case of the boundary condition
        # on the particle, the gradient has domain particle but the bcs_vector
        # has domain electrode, since it is a function of the macroscopic variables
        bcs_vector = bcs_vector.with_domains(discretised_gradient)

        # Make matrix which makes "gaps" in the the discretised gradient into
        # which the known Neumann values will be added. E.g. in 1D if the left
        # boundary condition is Dirichlet and the right Neumann, this matrix will
        # act to append a zero to the end of the discretised gradient
        if left[1] == "Neumann":
            left_vector = csr_matrix((1, n))
        else:
            left_vector = None
        if right[1] == "Neumann":
            right_vector = csr_matrix((1, n))
        else:
            right_vector = None
        sub_matrix = vstack(
            [left_vector, eye(n, dtype=np.float64), right_vector]  # pyrefly: ignore[bad-argument-type] scipy skips None blocks; scipy-stubs does not
        )

        # repeat matrix for secondary dimensions
        matrix = self._block_diagonal(sub_matrix, second_dim_repeats)

        new_gradient = pybamm.Matrix(matrix) @ discretised_gradient + bcs_vector

        return new_gradient

    def _extrapolate_gradient_to_boundaries(
        self,
        symbol: pybamm.Symbol,
        discretised_gradient: pybamm.Symbol,
        boundaries: list[str],
        domain: Sequence[str],
    ) -> pybamm.Symbol:
        """
        Extrapolate the discretised gradient to the boundary edges.
        This enables more accurate plotting before flux boundary conditions are applied.

        Parameters
        ----------
        symbol : :class:`pybamm.SpatialVariable`
            The variable to be discretised
        discretised_gradient : :class:`pybamm.Vector`
            Contains the discretised gradient of symbol
        boundaries : list of strings
            The sides on which the discretised gradient should be extrapolated to the boundary edges
        domain : list of strings
            The domain of the gradient of the symbol (may include ghost nodes)

        Returns
        -------
        :class:`pybamm.Symbol`
            `Matrix @ discretised_gradient`. When evaluated, this gives the
            discretised_gradient with the extrapolated values concatenated at each end.

        """
        # get relevant grid points
        submesh = self._submesh(domain, pybamm.SubMesh1D)

        # Prepare sizes
        second_dim_repeats = self._get_auxiliary_domain_repeats(symbol.domains)
        n = discretised_gradient.shape[0] // second_dim_repeats

        # Make matrix which appends extrapolated values of the discretised gradient.
        if "left" in boundaries:
            # Linear extrapolation of discretised gradient to boundary edge
            dx0_dx1 = submesh.d_edges[0] / submesh.d_edges[1]
            left_vector = csr_matrix(
                ([1 + dx0_dx1, -dx0_dx1], ([0, 0], [0, 1])),
                shape=(1, n),
            )
        else:
            left_vector = None
        if "right" in boundaries:
            # Linear extrapolation of discretised gradient to boundary edge
            dxN_dxNm1 = submesh.d_edges[-1] / submesh.d_edges[-2]
            right_vector = csr_matrix(
                ([-dxN_dxNm1, 1 + dxN_dxNm1], ([0, 0], [n - 2, n - 1])),
                shape=(1, n),
            )
        else:
            right_vector = None
        sub_matrix = vstack(
            [left_vector, eye(n, dtype=np.float64), right_vector]  # pyrefly: ignore[bad-argument-type] scipy skips None blocks; scipy-stubs does not
        )

        # repeat matrix for secondary dimensions
        matrix = self._block_diagonal(sub_matrix, second_dim_repeats)

        return pybamm.Matrix(matrix) @ discretised_gradient

    def add_flux_values(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        boundary_conditions: BoundaryConditions,
    ) -> pybamm.Symbol:
        """Add Flux boundary conditions, if defined."""
        if boundary_conditions:
            # Search all boundary conditions to see if this symbol appears as a flux
            for key_id in boundary_conditions:
                for bc in boundary_conditions[key_id].values():
                    if _is_flux_boundary_condition(bc[1]) and bc[1][1] == symbol:
                        discretised_symbol = self._add_flux_values(
                            symbol, discretised_symbol, boundary_conditions[key_id]
                        )
                        break
        return discretised_symbol

    def _add_flux_values(
        self,
        symbol: pybamm.Symbol,
        processed_symbol: pybamm.Symbol,
        bcs: BoundaryConditionsOf,
    ) -> pybamm.Symbol:
        """
        Add the known values of the flux boundary conditions to
        the discretised symbol.

        Flux boundary are a variation of Neumann boundary conditions that
        instead of being directly implemented for the gradient,
        are given terms of an expression(gradient).

        Parameters
        ----------
        symbol : :class:`pybamm.Symbol`
        processed_symbol : :class:`pybamm.Symbol`
            Contains the discretised symbol without boundary conditions
        bcs : dict of tuples (:class:`pybamm.Scalar`, str)
            Dictionary (with keys "left" and "right") of boundary conditions. Each
            boundary condition consists of a value and a flag indicating its type
            (e.g. "Dirichlet")

        Returns
        -------
        :class:`pybamm.Symbol`
            `processed_symbol + bcs_vector`.

        """
        # get relevant grid points
        domain = symbol.domain
        submesh = self.mesh[domain]

        left = bcs.get("left", (None, None))
        right = bcs.get("right", (None, None))

        # Prepare sizes
        n = submesh.npts + 1
        second_dim_repeats = self._get_auxiliary_domain_repeats(symbol.domains)

        # Add any values from flux boundary conditions to the bcs vector
        if (
            left[1] is not None
            and _is_flux_boundary_condition(left[1])
            and left[0] != 0
        ):
            lbc_sub_matrix = coo_matrix(([1.0], ([0], [0])), shape=(n, 1))
            lbc_matrix = self._block_diagonal(lbc_sub_matrix, second_dim_repeats)
            if left[0].evaluates_to_number():
                left_bc = left[0] * pybamm.Vector(np.ones(second_dim_repeats))
            else:
                left_bc = left[0]
            lbc_vector = pybamm.Matrix(lbc_matrix) @ left_bc
        else:
            lbc_vector = pybamm.Vector(np.zeros(n * second_dim_repeats))
        if (
            right[1] is not None
            and _is_flux_boundary_condition(right[1])
            and right[0] != 0
        ):
            rbc_sub_matrix = coo_matrix(([1.0], ([n - 1], [0])), shape=(n, 1))
            rbc_matrix = self._block_diagonal(rbc_sub_matrix, second_dim_repeats)
            if right[0].evaluates_to_number():
                right_bc = right[0] * pybamm.Vector(np.ones(second_dim_repeats))
            else:
                right_bc = right[0]
            rbc_vector = pybamm.Matrix(rbc_matrix) @ right_bc
        else:
            rbc_vector = pybamm.Vector(np.zeros(n * second_dim_repeats))

        bcs_vector = lbc_vector + rbc_vector

        # As for neumann boundary conditions, need to match the domain.
        bcs_vector = bcs_vector.with_domains(processed_symbol)

        # Make matrix which makes "gaps" in the discretised symbol into which
        # the known flux values will be added
        diag_entries = np.ones(n, dtype=np.float64)
        if _is_flux_boundary_condition(left[1]):
            diag_entries[0] = 0
        if _is_flux_boundary_condition(right[1]):
            diag_entries[n - 1] = 0
        sub_matrix = diags(diag_entries, shape=(n, n), dtype=np.float64)

        # repeat matrix for secondary dimensions
        matrix = self._block_diagonal(sub_matrix, second_dim_repeats)

        new_processed_symbol = pybamm.Matrix(matrix) @ processed_symbol + bcs_vector

        return new_processed_symbol

    def _get_boundary_submesh_length(
        self, side: Literal["left", "right"], domains: Sequence[str]
    ) -> GeometryLimit:
        if side == "left":
            return self._submesh(domains[0], pybamm.SymbolicSubMesh1D).length
        elif side == "right":
            return self._submesh(domains[-1], pybamm.SymbolicSubMesh1D).length

    def _boundary_mesh_size(self, child: pybamm.Symbol, side: str) -> pybamm.Symbol:
        """
        Get the mesh size at the boundary of a variable's domain.
        """
        submesh = self._submesh(child.domain, pybamm.SubMesh1D)
        if side == "left":
            d_node = submesh.d_nodes[0]
        elif side == "right":
            d_node = submesh.d_nodes[-1]
        else:
            raise ValueError(f"Invalid side: {side}")
        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
            # Each part of a symbolic submesh is normalised by its own length
            length = self._get_boundary_submesh_length(side, child.domain)
        else:
            length = 1
        return length * pybamm.Scalar(d_node)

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
        submesh = self._submesh(discretised_child.domain, pybamm.SubMesh1D)

        prim_pts = submesh.npts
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

        nodes = submesh.nodes
        edges = submesh.edges

        dx0 = nodes[0] - edges[0]
        dx1 = submesh.d_nodes[0]
        dx2 = submesh.d_nodes[1]

        dxN = edges[-1] - nodes[-1]
        dxNm1 = submesh.d_nodes[-1]
        dxNm2 = submesh.d_nodes[-2]

        child = symbol.child

        # Create submatrix to compute boundary values or fluxes
        # Derivation of extrapolation formula can be found at:
        # https://github.com/Scottmar93/extrapolation-coefficents/tree/master
        if isinstance(symbol, pybamm.BoundaryMeshSize):
            return self._boundary_mesh_size(child, symbol.side)
        elif isinstance(symbol, pybamm.BoundaryValue):
            if use_bcs and pybamm.has_bc_of_form(child, symbol.side, bcs, "Dirichlet"):
                # just use the value from the bc: f(x*)
                sub_matrix = csr_matrix((1, prim_pts))
                additive = bcs[child][symbol.side][0]
                additive_multiplicative = pybamm.Scalar(1)
                multiplicative = pybamm.Scalar(1)

            elif symbol.side == "left":
                if extrap_order_value == "linear":
                    # to find value at x* use formula:
                    # f(x*) = f_1 - (dx0 / dx1) (f_2 - f_1)

                    if use_bcs and pybamm.has_bc_of_form(
                        child, symbol.side, bcs, "Neumann"
                    ):
                        sub_matrix = csr_matrix(
                            ([1.0], ([0], [0])), shape=(1, prim_pts)
                        )

                        additive = -dx0 * bcs[child][symbol.side][0]
                        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                            additive_multiplicative = self._get_boundary_submesh_length(
                                "left", child.domain
                            )
                        else:
                            additive_multiplicative = pybamm.Scalar(1)
                        multiplicative = pybamm.Scalar(1)

                    else:
                        sub_matrix = csr_matrix(
                            ([1 + (dx0 / dx1), -(dx0 / dx1)], ([0, 0], [0, 1])),
                            shape=(1, prim_pts),
                        )
                        additive = pybamm.Scalar(0)
                        additive_multiplicative = pybamm.Scalar(1)
                        multiplicative = pybamm.Scalar(1)

                elif extrap_order_value == "quadratic":
                    if use_bcs and pybamm.has_bc_of_form(
                        child, symbol.side, bcs, "Neumann"
                    ):
                        a = (dx0 + dx1) ** 2 / (dx1 * (2 * dx0 + dx1))
                        b = -(dx0**2) / (2 * dx0 * dx1 + dx1**2)
                        alpha = -(dx0 * (dx0 + dx1)) / (2 * dx0 + dx1)

                        sub_matrix = csr_matrix(
                            ([a, b], ([0, 0], [0, 1])), shape=(1, prim_pts)
                        )
                        additive = alpha * bcs[child][symbol.side][0]
                        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                            additive_multiplicative = self._get_boundary_submesh_length(
                                "left", child.domain
                            )
                        else:
                            additive_multiplicative = pybamm.Scalar(1)
                        multiplicative = pybamm.Scalar(1)

                    else:
                        a = (dx0 + dx1) * (dx0 + dx1 + dx2) / (dx1 * (dx1 + dx2))
                        b = -dx0 * (dx0 + dx1 + dx2) / (dx1 * dx2)
                        c = dx0 * (dx0 + dx1) / (dx2 * (dx1 + dx2))

                        sub_matrix = csr_matrix(
                            ([a, b, c], ([0, 0, 0], [0, 1, 2])), shape=(1, prim_pts)
                        )

                        additive = pybamm.Scalar(0)
                        additive_multiplicative = pybamm.Scalar(1)
                        multiplicative = pybamm.Scalar(1)

                elif extrap_order_value == "constant":
                    sub_matrix = csr_matrix(
                        ([1], ([0], [0])),
                        shape=(1, prim_pts),
                    )
                    additive = pybamm.Scalar(0)
                    additive_multiplicative = pybamm.Scalar(1)
                    multiplicative = pybamm.Scalar(1)
                else:
                    raise NotImplementedError

            elif symbol.side == "right":
                if extrap_order_value == "linear":
                    if use_bcs and pybamm.has_bc_of_form(
                        child, symbol.side, bcs, "Neumann"
                    ):
                        # use formula:
                        # f(x*) = fN + dxN * f'(x*)
                        sub_matrix = csr_matrix(
                            ([1], ([0], [prim_pts - 1])), shape=(1, prim_pts)
                        )
                        additive = dxN * bcs[child][symbol.side][0]
                        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                            multiplicative = self._get_boundary_submesh_length(
                                "right", child.domain
                            )
                            additive_multiplicative = self._get_boundary_submesh_length(
                                "right", child.domain
                            )
                        else:
                            multiplicative = pybamm.Scalar(1)
                            additive_multiplicative = pybamm.Scalar(1)
                    else:
                        # to find value at x* use formula:
                        # f(x*) = f_N - (dxN / dxNm1) (f_N - f_Nm1)
                        sub_matrix = csr_matrix(
                            (
                                [-(dxN / dxNm1), 1 + (dxN / dxNm1)],
                                ([0, 0], [prim_pts - 2, prim_pts - 1]),
                            ),
                            shape=(1, prim_pts),
                        )
                        additive = pybamm.Scalar(0)
                        additive_multiplicative = pybamm.Scalar(1)
                        multiplicative = pybamm.Scalar(1)
                elif extrap_order_value == "quadratic":
                    if use_bcs and pybamm.has_bc_of_form(
                        child, symbol.side, bcs, "Neumann"
                    ):
                        a = (dxN + dxNm1) ** 2 / (dxNm1 * (2 * dxN + dxNm1))
                        b = -(dxN**2) / (2 * dxN * dxNm1 + dxNm1**2)
                        alpha = dxN * (dxN + dxNm1) / (2 * dxN + dxNm1)
                        sub_matrix = csr_matrix(
                            ([b, a], ([0, 0], [prim_pts - 2, prim_pts - 1])),
                            shape=(1, prim_pts),
                        )

                        additive = alpha * bcs[child][symbol.side][0]
                        if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                            additive_multiplicative = self._get_boundary_submesh_length(
                                "right", child.domain
                            )
                        else:
                            additive_multiplicative = pybamm.Scalar(1)
                        multiplicative = pybamm.Scalar(1)
                    else:
                        a = (
                            (dxN + dxNm1)
                            * (dxN + dxNm1 + dxNm2)
                            / (dxNm1 * (dxNm1 + dxNm2))
                        )
                        b = -dxN * (dxN + dxNm1 + dxNm2) / (dxNm1 * dxNm2)
                        c = dxN * (dxN + dxNm1) / (dxNm2 * (dxNm1 + dxNm2))

                        sub_matrix = csr_matrix(
                            (
                                [c, b, a],
                                ([0, 0, 0], [prim_pts - 3, prim_pts - 2, prim_pts - 1]),
                            ),
                            shape=(1, prim_pts),
                        )
                        additive = pybamm.Scalar(0)
                        additive_multiplicative = pybamm.Scalar(1)
                        multiplicative = pybamm.Scalar(1)
                elif extrap_order_value == "constant":
                    sub_matrix = csr_matrix(
                        ([1], ([0], [prim_pts - 1])),
                        shape=(1, prim_pts),
                    )
                    additive = pybamm.Scalar(0)
                    additive_multiplicative = pybamm.Scalar(1)
                    multiplicative = pybamm.Scalar(1)
                else:
                    raise NotImplementedError
            else:
                raise pybamm.DiscretisationError(
                    f"Cannot take the boundary value on side '{symbol.side}'; "
                    "expected 'left' or 'right'"
                )

        elif isinstance(symbol, pybamm.BoundaryGradient):
            if use_bcs and pybamm.has_bc_of_form(child, symbol.side, bcs, "Neumann"):
                # just use the value from the bc: f'(x*)
                sub_matrix = csr_matrix((1, prim_pts))
                additive = bcs[child][symbol.side][0]
                additive_multiplicative = pybamm.Scalar(1)
                multiplicative = pybamm.Scalar(1)

            elif symbol.side == "left":
                if extrap_order_gradient == "linear":
                    # f'(x*) = (f_2 - f_1) / dx1
                    sub_matrix = (1 / dx1) * csr_matrix(
                        ([-1, 1], ([0, 0], [0, 1])), shape=(1, prim_pts)
                    )
                    additive = pybamm.Scalar(0)
                    additive_multiplicative = pybamm.Scalar(1)
                    if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                        multiplicative = 1 / self._get_boundary_submesh_length(
                            "left", child.domain
                        )
                    else:
                        multiplicative = pybamm.Scalar(1)

                elif extrap_order_gradient == "quadratic":
                    a = -(2 * dx0 + 2 * dx1 + dx2) / (dx1**2 + dx1 * dx2)
                    b = (2 * dx0 + dx1 + dx2) / (dx1 * dx2)
                    c = -(2 * dx0 + dx1) / (dx1 * dx2 + dx2**2)

                    sub_matrix = csr_matrix(
                        ([a, b, c], ([0, 0, 0], [0, 1, 2])), shape=(1, prim_pts)
                    )
                    additive = pybamm.Scalar(0)
                    additive_multiplicative = pybamm.Scalar(1)
                    if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                        multiplicative = 1 / self._get_boundary_submesh_length(
                            "left", child.domain
                        )
                    else:
                        multiplicative = pybamm.Scalar(1)

                else:
                    raise NotImplementedError

            elif symbol.side == "right":
                if extrap_order_gradient == "linear":
                    # use formula:
                    # f'(x*) = (f_N - f_Nm1) / dxNm1
                    sub_matrix = (1 / dxNm1) * csr_matrix(
                        ([-1, 1], ([0, 0], [prim_pts - 2, prim_pts - 1])),
                        shape=(1, prim_pts),
                    )
                    additive = pybamm.Scalar(0)
                    additive_multiplicative = pybamm.Scalar(1)
                    if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                        multiplicative = 1 / self._get_boundary_submesh_length(
                            "right", child.domain
                        )
                    else:
                        multiplicative = pybamm.Scalar(1)

                elif extrap_order_gradient == "quadratic":
                    a = (2 * dxN + 2 * dxNm1 + dxNm2) / (dxNm1**2 + dxNm1 * dxNm2)
                    b = -(2 * dxN + dxNm1 + dxNm2) / (dxNm1 * dxNm2)
                    c = (2 * dxN + dxNm1) / (dxNm1 * dxNm2 + dxNm2**2)

                    sub_matrix = csr_matrix(
                        (
                            [c, b, a],
                            ([0, 0, 0], [prim_pts - 3, prim_pts - 2, prim_pts - 1]),
                        ),
                        shape=(1, prim_pts),
                    )
                    additive = pybamm.Scalar(0)
                    additive_multiplicative = pybamm.Scalar(1)
                    if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                        multiplicative = 1 / self._get_boundary_submesh_length(
                            "right", child.domain
                        )
                    else:
                        multiplicative = pybamm.Scalar(1)
                else:
                    raise NotImplementedError
            else:
                raise pybamm.DiscretisationError(
                    f"Cannot take the boundary gradient on side '{symbol.side}'; "
                    "expected 'left' or 'right'"
                )
        else:
            raise pybamm.DiscretisationError(
                f"Cannot take the boundary value or flux of boundary operator "
                f"'{type(symbol).__name__}'; expected BoundaryValue, "
                "BoundaryGradient or BoundaryMeshSize"
            )

        # Generate full matrix from the submatrix
        matrix = self._block_diagonal(sub_matrix, repeats)

        # Return boundary value with domain given by symbol, scaling the result as
        # ``multiplicative`` is symbolic on a symbolic mesh
        boundary_value = multiplicative * (pybamm.Matrix(matrix) @ discretised_child)
        boundary_value = boundary_value.with_domains(symbol)

        additive = additive.with_domains(symbol)
        boundary_value += additive * additive_multiplicative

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
        # Get mesh nodes
        domain = discretised_child.domain
        mesh = self._submesh(domain, pybamm.SubMesh1D)
        if symbol.children[0].evaluates_on_edges("primary"):
            nodes = mesh.edges
        else:
            nodes = mesh.nodes
        if isinstance(mesh, pybamm.SymbolicSubMesh1D):
            domain = discretised_child.domain
            raise NotImplementedError(
                f"The symbolic submesh does not support `EvaluateAt` because we are unable to find the position of the node in the symbolic submesh. Please use one of the other submeshes for domain {domain}"
            )
        repeats = self._get_auxiliary_domain_repeats(discretised_child.domains)

        # Find the index of the node closest to the value
        index = np.argmin(np.abs(nodes - position.value))

        # Create a sparse matrix with a 1 at the index
        sub_matrix = csr_matrix(([1.0], ([0], [index])), shape=(1, len(nodes)))
        # repeat across auxiliary domains
        matrix = self._block_diagonal(sub_matrix, repeats)

        # Index into the discretised child
        out = pybamm.Matrix(matrix) @ discretised_child

        # `EvaluateAt` removes domain
        out = out.without_domains()

        return out

    def process_binary_operators(
        self,
        bin_op: pybamm.BinaryOperator,
        left: pybamm.Symbol,
        right: pybamm.Symbol,
        disc_left: pybamm.Symbol,
        disc_right: pybamm.Symbol,
    ) -> pybamm.Symbol:
        """Discretise binary operators in model equations.  Averages a child that
        evaluates on nodes onto the edges when the other child evaluates on edges, so
        that discretised sizes match up. A coefficient multiplying a bare gradient
        takes the harmonic mean [1], as does a coefficient multiplying a signed sum of
        gradient terms when the "harmonic flux coefficients" option is True. A divisor
        of such a gradient takes the series mean, the reciprocal of the harmonic mean
        of its reciprocal; anything else takes the arithmetic mean.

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
            if left_evaluates_on_edges:
                disc_left = self.edge_to_node(disc_left)
            if right_evaluates_on_edges:
                disc_right = self.edge_to_node(disc_right)

        # If neither child evaluates on edges, or both children have gradients,
        # no need to do any averaging
        elif left_evaluates_on_edges == right_evaluates_on_edges:
            pass
        # If only left child evaluates on edges, map right child onto edges
        elif left_evaluates_on_edges and not right_evaluates_on_edges:
            method = self._face_coefficient_method(
                bin_op, left, self.options["harmonic flux coefficients"]
            )
            disc_right = self.node_to_edge(disc_right, method=method)
        # If only right child evaluates on edges, map left child onto edges
        elif right_evaluates_on_edges and not left_evaluates_on_edges:
            method = self._face_coefficient_method(
                bin_op, right, self.options["harmonic flux coefficients"]
            )
            disc_left = self.node_to_edge(disc_left, method=method)
        # Return new binary operator with appropriate class
        out = pybamm.simplify_if_constant(bin_op.create_copy([disc_left, disc_right]))

        return out

    @staticmethod
    def _face_coefficient_method(
        bin_op: pybamm.BinaryOperator,
        edge_child: pybamm.Symbol,
        gradient_combinations: bool = True,
    ) -> str:
        """
        Choose how to average a node-valued factor onto the edges it shares with
        ``edge_child``. A coefficient multiplying a bare gradient takes the harmonic
        mean, as does, if ``gradient_combinations`` is True, a coefficient multiplying a
        signed sum of gradient terms, such as ``K`` in
        ``K * (grad(u) - a * grad(v))``. A divisor of the same gradients takes the
        series mean, so ``grad(u) / w`` matches ``grad(u) * (1 / w)``; anything else
        takes the arithmetic mean.

        Parameters
        ----------
        bin_op : :class:`pybamm.BinaryOperator`
            Binary operator combining the node-valued factor and ``edge_child``
        edge_child : :class:`pybamm.Symbol`
            The child of ``bin_op`` that evaluates on edges
        gradient_combinations : bool, optional
            Whether a coefficient or divisor of a sum of gradient terms takes the
            harmonic or series mean. Default is True.

        Returns
        -------
        str
            ``"harmonic"``, ``"series"`` or ``"arithmetic"``
        """
        is_flux = isinstance(edge_child, pybamm.Gradient) or (
            gradient_combinations and FiniteVolume._is_gradient_combination(edge_child)
        )
        # a coefficient of a flux is a conductance in series between two cells,
        # and a divisor of one is a resistance in series
        if is_flux and isinstance(bin_op, pybamm.Multiplication):
            return "harmonic"
        if (
            is_flux
            and isinstance(bin_op, pybamm.Division)
            and not bin_op.right.evaluates_on_edges("primary")
        ):
            return "series"
        return "arithmetic"

    @staticmethod
    def _is_gradient_combination(symbol: pybamm.Symbol) -> bool:
        """
        Whether ``symbol`` is a gradient or a signed sum of gradient terms (see
        :meth:`_is_gradient_term`), up to factors and divisors without a domain.
        A node-valued factor applied to a single term or to a whole sum, as in
        ``t * (K * grad(u))`` or ``t * (K * (grad(u) - grad(v)))``, scales a
        flux that is already formed, so it does not qualify.

        Parameters
        ----------
        symbol : :class:`pybamm.Symbol`
            Symbol to check

        Returns
        -------
        bool
        """
        if isinstance(symbol, pybamm.Gradient):
            return True
        if isinstance(symbol, pybamm.Negate):
            return FiniteVolume._is_gradient_combination(symbol.child)
        # a factor without a domain is the same in every cell
        if isinstance(symbol, pybamm.Multiplication):
            left, right = symbol.children
            return (
                left.domain == [] and FiniteVolume._is_gradient_combination(right)
            ) or (right.domain == [] and FiniteVolume._is_gradient_combination(left))
        if isinstance(symbol, pybamm.Division):
            numerator, denominator = symbol.children
            return denominator.domain == [] and (
                FiniteVolume._is_gradient_combination(numerator)
            )
        if isinstance(symbol, pybamm.Addition | pybamm.Subtraction):
            return all(
                FiniteVolume._is_gradient_combination(child)
                or FiniteVolume._is_gradient_term(child)
                for child in symbol.children
            )
        return False

    @staticmethod
    def _is_gradient_term(symbol: pybamm.Symbol) -> bool:
        """
        Whether ``symbol`` is a gradient, times or divided by any number of
        factors that evaluate on nodes, such as ``a * (b * grad(u))`` or
        ``(a * grad(u)) / b``.

        Parameters
        ----------
        symbol : :class:`pybamm.Symbol`
            Symbol to check

        Returns
        -------
        bool
        """
        if isinstance(symbol, pybamm.Gradient):
            return True
        if isinstance(symbol, pybamm.Multiplication):
            left, right = symbol.children
            return (
                FiniteVolume._is_gradient_term(left)
                and not right.evaluates_on_edges("primary")
            ) or (
                FiniteVolume._is_gradient_term(right)
                and not left.evaluates_on_edges("primary")
            )
        if isinstance(symbol, pybamm.Division):
            numerator, denominator = symbol.children
            return FiniteVolume._is_gradient_term(numerator) and not (
                denominator.evaluates_on_edges("primary")
            )
        return False

    def concatenation(self, disc_children: list[pybamm.Symbol]) -> pybamm.Symbol:
        """Discrete concatenation, taking `edge_to_node` for children that evaluate on
        edges.
        See :meth:`pybamm.SpatialMethod.concatenation`
        """
        for idx, child in enumerate(disc_children):
            submesh = self._submesh(child.domain, pybamm.SubMesh1D)
            repeats = self._get_auxiliary_domain_repeats(child.domains)
            n_nodes = len(submesh.nodes) * repeats
            n_edges = len(submesh.edges) * repeats
            child_size = child.size
            if child_size != n_nodes:
                # Average any children that evaluate on the edges (size n_edges) to
                # evaluate on nodes instead, so that concatenation works properly
                if child_size == n_edges:
                    disc_children[idx] = self.edge_to_node(child)
                else:
                    raise pybamm.ShapeError(
                        "child must have size n_nodes (number of nodes in the mesh) "
                        "or n_edges (number of edges in the mesh)"
                    )
        return pybamm.domain_concatenation(disc_children, self.mesh)

    def edge_to_node(
        self, discretised_symbol: pybamm.Symbol, method: str = "arithmetic"
    ) -> pybamm.Symbol:
        """
        Convert a discretised symbol evaluated on the cell edges to a discretised symbol
        evaluated on the cell nodes.
        See :meth:`pybamm.FiniteVolume.shift`
        """
        return self.shift(discretised_symbol, "edge to node", method)

    def node_to_edge(
        self,
        discretised_symbol: pybamm.Symbol,
        method: str = "arithmetic",
        direction: Literal["lr", "tb"] = "lr",
    ) -> pybamm.Symbol:
        """
        Convert a discretised symbol evaluated on the cell nodes to a discretised symbol
        evaluated on the cell edges.
        See :meth:`pybamm.FiniteVolume.shift`
        """
        if direction != "lr":
            raise NotImplementedError(
                f"Edge direction {direction!r} is not implemented for 1D finite volumes"
            )
        return self.shift(discretised_symbol, "node to edge", method)

    def shift(
        self, discretised_symbol: pybamm.Symbol, shift_key: str, method: str
    ) -> pybamm.Symbol:
        """
        Convert a discretised symbol evaluated at edges/nodes, to a discretised symbol
        evaluated at nodes/edges. Can be the arithmetic mean or the harmonic mean, or,
        from nodes to edges, the series mean.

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
            Whether to use the "arithmetic", "harmonic" or "series" mean. On an edge
            between cells of widths :math:`\\Delta x_1` and :math:`\\Delta x_2`, with
            :math:`\\beta = \\Delta x_1 / (\\Delta x_1 + \\Delta x_2)`, the arithmetic
            mean interpolates, :math:`(1 - \\beta) D_1 + \\beta D_2`, while the series
            mean weights each cell by its width, :math:`\\beta D_1 + (1 - \\beta) D_2`,
            as for resistances in series.

        Returns
        -------
        :class:`pybamm.Symbol`
            Averaged symbol. When evaluated, this returns either a scalar or an array of
            shape (n+1,) (if `shift_key = "node to edge"`) or (n,) (if
            `shift_key = "edge to node"`)
        """

        def exterior_edge_rows(
            submesh: pybamm.SubMesh1D,
        ) -> tuple[csr_matrix, csr_matrix]:
            """Linear extrapolation from the two nearest nodes onto the exterior edges.

            Uses the true node positions, so the result agrees with
            :meth:`boundary_value_or_flux`. On a uniform mesh it reduces to the
            usual ``[1.5, -0.5]``; on a non-uniform one it must not, or a flux
            imposed as a gradient divided by a surface value is inconsistent
            with the flux the gradient actually produces.
            """
            n = submesh.npts
            left = 0.5 * submesh.d_edges[0] / submesh.d_nodes[0]
            right = 0.5 * submesh.d_edges[-1] / submesh.d_nodes[-1]
            return (
                csr_matrix(([1 + left, -left], ([0, 0], [0, 1])), shape=(1, n)),
                csr_matrix(
                    ([-right, 1 + right], ([0, 0], [n - 2, n - 1])), shape=(1, n)
                ),
            )

        def face_widths(
            d_edges: pybamm.Symbol,
        ) -> tuple[pybamm.Symbol, pybamm.Symbol]:
            """The widths of the cells on the left and right of each interior face."""
            n_faces = d_edges.size - 1
            left_index_matrix = diags(
                [1.0], [0], shape=(n_faces, d_edges.size), dtype=None
            )
            right_index_matrix = diags(
                [1.0], [1], shape=(n_faces, d_edges.size), dtype=None
            )
            return (
                pybamm.Matrix(left_index_matrix) @ d_edges,
                pybamm.Matrix(right_index_matrix) @ d_edges,
            )

        def interior_node_values(
            array: pybamm.Symbol, n: int, second_dim_repeats: int
        ) -> tuple[pybamm.Symbol, pybamm.Symbol]:
            """The node values on the left and right of each interior face."""
            sub_matrix_left = hstack(
                [eye(n - 1, dtype=np.float64), csr_matrix((n - 1, 1))]
            )
            sub_matrix_right = hstack(
                [csr_matrix((n - 1, 1)), eye(n - 1, dtype=np.float64)]
            )
            return (
                pybamm.Matrix(self._block_diagonal(sub_matrix_left, second_dim_repeats))
                @ array,
                pybamm.Matrix(
                    self._block_diagonal(sub_matrix_right, second_dim_repeats)
                )
                @ array,
            )

        def interior_pad_matrix(n: int) -> csr_matrix:
            """Pad a length-``n - 1`` interior vector with exterior zeros."""
            return csr_matrix(
                vstack([csr_matrix((1, n - 1)), eye(n - 1), csr_matrix((1, n - 1))])
            )

        def arithmetic_mean(
            array: pybamm.Symbol, series: bool = False
        ) -> pybamm.Symbol:
            """Calculate the arithmetic mean of an array using matrix multiplication,
            weighted by cell width if ``series`` is True"""
            # Create appropriate submesh by combining submeshes in domain
            submesh = self._submesh(array.domain, pybamm.SubMesh1D)

            # Create 1D matrix using submesh
            n = submesh.npts
            # Second dimension length
            second_dim_repeats = self._get_auxiliary_domain_repeats(
                discretised_symbol.domains
            )

            if (
                shift_key == "node to edge"
                and isinstance(submesh, pybamm.SymbolicSubMesh1D)
                and submesh.parts is not None
            ):
                # A combined symbolic submesh's d_edges are normalised per part, so
                # weight by the physical widths
                d_edges = self._get_d_edges_symbolic_mesh(
                    discretised_symbol.domains["primary"]
                )
                left_dx, right_dx = face_widths(d_edges)
                weight = left_dx / (left_dx + right_dx)
                if series:
                    weight = 1 - weight
                weight = self._repeat_vector(weight, second_dim_repeats)
                left_values, right_values = interior_node_values(
                    array, n, second_dim_repeats
                )
                interior = weight * right_values + (1 - weight) * left_values
                sub_matrix_left, sub_matrix_right = exterior_edge_rows(submesh)
                sub_matrix = vstack(
                    [sub_matrix_left, csr_matrix((n - 1, n)), sub_matrix_right]
                )
                exterior = (
                    pybamm.Matrix(self._block_diagonal(sub_matrix, second_dim_repeats))
                    @ array
                )
                pad = pybamm.Matrix(
                    self._block_diagonal(interior_pad_matrix(n), second_dim_repeats)
                )
                return exterior + pad @ interior
            elif shift_key == "node to edge":
                # Interior edges sit between unevenly spaced nodes on a
                # non-uniform mesh, so weight by the true distances.
                d_edges = submesh.d_edges
                weight = d_edges[:-1] / (d_edges[:-1] + d_edges[1:])
                if series:
                    weight = 1 - weight
                sub_matrix_center = diags(
                    [1 - weight, weight], [0, 1], shape=(n - 1, n), dtype=None
                )
                sub_matrix_left, sub_matrix_right = exterior_edge_rows(submesh)
                sub_matrix = vstack(
                    [sub_matrix_left, sub_matrix_center, sub_matrix_right]
                )
            elif shift_key == "edge to node":
                sub_matrix = diags([0.5, 0.5], [0, 1], shape=(n, n + 1), dtype=None)
            else:
                raise ValueError(f"shift key '{shift_key}' not recognised")

            # Generate full matrix from the submatrix
            matrix = self._block_diagonal(sub_matrix, second_dim_repeats)

            return pybamm.Matrix(matrix) @ array

        def harmonic_mean(array: pybamm.Symbol) -> pybamm.Symbol:
            """
            Calculate the harmonic mean of an array using matrix multiplication.
            The harmonic mean is computed as

            .. math::
                D_{eff} = \\frac{1}{\\frac{\\beta}{D_1} + \\frac{1 - \\beta}{D_2}},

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
            submesh = self._submesh(array.domain, pybamm.SubMesh1D)

            # Get second dimension length for use later
            second_dim_repeats = self._get_auxiliary_domain_repeats(
                discretised_symbol.domains
            )

            # Create 1D matrix using submesh
            n = submesh.npts

            if shift_key == "node to edge":
                # Matrix to compute values at the exterior edges
                edges_sub_matrix_left, edges_sub_matrix_right = exterior_edge_rows(
                    submesh
                )
                edges_sub_matrix_center = csr_matrix((n - 1, n))
                edges_sub_matrix = vstack(
                    [
                        edges_sub_matrix_left,
                        edges_sub_matrix_center,
                        edges_sub_matrix_right,
                    ]
                )

                # Generate full matrix from the submatrix
                edges_matrix = self._block_diagonal(
                    edges_sub_matrix, second_dim_repeats
                )

                # D_1 and D_2 of the harmonic mean: the node values from the first to
                # the penultimate node, and from the second to the last
                D1, D2 = interior_node_values(array, n, second_dim_repeats)
                # Compute weight beta
                if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                    left_dx, right_dx = face_widths(
                        self._get_d_edges_symbolic_mesh(
                            discretised_symbol.domains["primary"]
                        )
                    )
                else:
                    dx = submesh.d_edges
                    left_dx = pybamm.Vector(dx[:-1])
                    right_dx = pybamm.Vector(dx[1:])
                sub_beta = left_dx / (left_dx + right_dx)
                beta = self._repeat_vector(sub_beta, second_dim_repeats)

                # dx_real = dx * length, therefore, beta is unchanged
                # Compute harmonic mean on internal edges
                D_eff = 1 / (beta / D1 + (1 - beta) / D2)

                # Matrix to pad zeros at the beginning and end of the array where
                # the exterior edge values will be added
                matrix = self._block_diagonal(
                    interior_pad_matrix(n), second_dim_repeats
                )

                return (
                    pybamm.Matrix(edges_matrix) @ array + pybamm.Matrix(matrix) @ D_eff
                )

            elif shift_key == "edge to node":
                # Matrix to extract the edge values running from the first edge
                # to the penultimate edge in the primary dimension (D_1 in the
                # definiton of the harmonic mean)
                sub_matrix_D1 = hstack([eye(n, dtype=np.float64), csr_matrix((n, 1))])
                matrix_D1 = self._block_diagonal(sub_matrix_D1, second_dim_repeats)
                D1 = pybamm.Matrix(matrix_D1) @ array

                # Matrix to extract the edge values running from the second edge
                # to the final edge in the primary dimension  (D_2 in the
                # definiton of the harmonic mean)
                sub_matrix_D2 = hstack([csr_matrix((n, 1)), eye(n, dtype=np.float64)])
                matrix_D2 = self._block_diagonal(sub_matrix_D2, second_dim_repeats)
                D2 = pybamm.Matrix(matrix_D2) @ array

                # Compute weight beta
                dx0 = pybamm.Scalar(
                    submesh.nodes[0] - submesh.edges[0]
                )  # first edge to node
                if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                    dx0 = dx0 * self._get_boundary_submesh_length(
                        "left", discretised_symbol.domain
                    )
                dxN = pybamm.Scalar(
                    submesh.edges[-1] - submesh.nodes[-1]
                )  # last node to edge
                if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                    dxN = dxN * self._get_boundary_submesh_length(
                        "right", discretised_symbol.domain
                    )
                if isinstance(submesh, pybamm.SymbolicSubMesh1D):
                    d_nodes = self._get_d_nodes_symbolic_mesh(discretised_symbol.domain)
                else:
                    d_nodes = pybamm.Vector(submesh.d_nodes)
                dx = pybamm.numpy_concatenation(dx0, d_nodes, dxN)
                left_dx_matrix = diags(
                    [1.0], [0], shape=(dx.size - 1, dx.size), dtype=None
                )
                right_dx_matrix = diags(
                    [1.0], [1], shape=(dx.size - 1, dx.size), dtype=None
                )
                left_dx = pybamm.Matrix(left_dx_matrix) @ dx
                right_dx = pybamm.Matrix(right_dx_matrix) @ dx
                sub_beta = left_dx / (left_dx + right_dx)
                beta = self._repeat_vector(sub_beta, second_dim_repeats)

                # Compute harmonic mean on nodes
                D_eff = 1 / (beta / D1 + (1 - beta) / D2)

                return D_eff

            else:
                raise ValueError(f"shift key '{shift_key}' not recognised")

        # If discretised_symbol evaluates to number there is no need to average
        if discretised_symbol.size == 1:
            out = discretised_symbol
        elif method == "arithmetic":
            out = arithmetic_mean(discretised_symbol)
        elif method == "harmonic":
            out = harmonic_mean(discretised_symbol)
        elif method == "series":
            if shift_key != "node to edge":
                raise ValueError("the series mean only maps nodes to edges")
            out = arithmetic_mean(discretised_symbol, series=True)
        else:
            raise ValueError(f"method '{method}' not recognised")
        return out

    def upwind_or_downwind(
        self,
        symbol: pybamm.Symbol,
        discretised_symbol: pybamm.Symbol,
        bcs: BoundaryConditions,
        direction: Literal["upwind", "downwind"] | None,
        tb_direction: Literal["upwind", "downwind"] | None = None,
    ) -> pybamm.Symbol:
        """
        Implement an upwinding operator. Currently, this requires the symbol to have
        a Dirichlet boundary condition on the left side (for upwinding) or right side
        (for downwinding).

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
        direction : str
            Direction in which to apply the operator (upwind or downwind)
        tb_direction : str, optional
            Top-bottom direction for a 2D operator; unsupported for 1D finite volumes
        """
        if tb_direction is not None:
            raise NotImplementedError(
                "Top-bottom upwinding is not implemented for 1D finite volumes"
            )
        if symbol not in bcs:
            raise pybamm.ModelError(
                f"Boundary conditions must be provided for {direction}ing '{symbol}'"
            )

        if direction == "upwind":
            bc_side = "left"
        elif direction == "downwind":
            bc_side = "right"
        else:
            raise ValueError(f"Direction {direction!r} not supported")

        if bcs[symbol][bc_side][1] != "Dirichlet":
            raise pybamm.ModelError(
                "Dirichlet boundary conditions must be provided for "
                f"{direction}ing '{symbol}'"
            )

        # Extract only the relevant boundary condition as the model might have both.
        # The inflow face takes the boundary value itself, not the averaging ghost node
        bc_subset = {bc_side: bcs[symbol][bc_side]}
        symbol_out, _ = self.add_ghost_nodes(
            symbol, discretised_symbol, bc_subset, use_boundary_value=True
        )
        return symbol_out
