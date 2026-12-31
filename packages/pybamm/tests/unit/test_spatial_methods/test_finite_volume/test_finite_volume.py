#
# Tests for the Finite Volume Method
#

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.sparse import eye, kron

import pybamm
from tests import (
    assert_constant_matrix_factors,
    assert_symbolic_mesh_matches_numeric,
    get_1p1d_mesh_for_testing,
    get_mesh_for_testing,
    get_mesh_for_testing_symbolic,
    get_p2d_mesh_for_testing,
)


class TestFiniteVolume:
    def test_node_to_edge_to_node(self):
        # Create discretisation
        mesh = get_mesh_for_testing()
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)
        n = mesh["negative electrode"].npts

        # node to edge
        c = pybamm.StateVector(slice(0, n), domain=["negative electrode"])
        y_test = np.ones(n)
        diffusivity_c_ari = fin_vol.node_to_edge(c, method="arithmetic")
        np.testing.assert_array_equal(
            diffusivity_c_ari.evaluate(None, y_test), np.ones((n + 1, 1))
        )
        diffusivity_c_har = fin_vol.node_to_edge(c, method="harmonic")
        np.testing.assert_array_equal(
            diffusivity_c_har.evaluate(None, y_test), np.ones((n + 1, 1))
        )

        # edge to node
        d = pybamm.StateVector(slice(0, n + 1), domain=["negative electrode"])
        y_test = np.ones(n + 1)
        diffusivity_d_ari = fin_vol.edge_to_node(d, method="arithmetic")
        np.testing.assert_array_equal(
            diffusivity_d_ari.evaluate(None, y_test), np.ones((n, 1))
        )
        diffusivity_d_har = fin_vol.edge_to_node(d, method="harmonic")
        np.testing.assert_array_equal(
            diffusivity_d_har.evaluate(None, y_test), np.ones((n, 1))
        )

        # bad shift key
        with pytest.raises(ValueError, match=r"shift key"):
            fin_vol.shift(c, "bad shift key", "arithmetic")

        with pytest.raises(ValueError, match=r"shift key"):
            fin_vol.shift(c, "bad shift key", "harmonic")

        # bad method
        with pytest.raises(ValueError, match=r"method"):
            fin_vol.shift(c, "shift key", "bad method")

    def test_node_to_edge_series_is_reciprocal_harmonic_of_reciprocal(self):
        # on a non-uniform mesh, so the series and arithmetic weights differ
        r = pybamm.SpatialVariable("r", domain=["negative particle"])
        geometry = {
            "negative particle": {r: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}
        }
        submesh_types = {
            "negative particle": pybamm.MeshGenerator(
                pybamm.Exponential1DSubMesh, submesh_params={"side": "right"}
            )
        }
        n = 16
        mesh = pybamm.Mesh(geometry, submesh_types, {r: n})
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)
        w = pybamm.StateVector(slice(0, n), domain=["negative particle"])
        y_test = 1 + np.arange(n) ** 2

        series = fin_vol.node_to_edge(w, method="series").evaluate(None, y_test)
        harmonic = fin_vol.node_to_edge(1 / w, method="harmonic").evaluate(None, y_test)
        arithmetic = fin_vol.node_to_edge(w, method="arithmetic").evaluate(None, y_test)
        np.testing.assert_allclose(series[1:-1], 1 / harmonic[1:-1], rtol=1e-12)
        assert np.abs(series[1:-1] - arithmetic[1:-1]).max() > 1

        with pytest.raises(ValueError, match=r"series mean only maps nodes to edges"):
            fin_vol.edge_to_node(
                pybamm.StateVector(slice(0, n + 1), domain=["negative particle"]),
                method="series",
            )

    @pytest.mark.parametrize("method", ["arithmetic", "harmonic", "series"])
    def test_node_to_edge_exterior_matches_boundary_value(self, method):
        # On a non-uniform mesh the exterior edge values must agree with
        # boundary_value. A flux written as `D * grad(c)` takes D to the edges
        # through node_to_edge, while a Neumann condition written as
        # `-j / surf(D)` uses boundary_value; if the two disagree the imposed
        # flux is wrong and mass is not conserved.
        r = pybamm.SpatialVariable(
            "r", domain=["negative particle"], coord_sys="spherical polar"
        )
        geometry = {
            "negative particle": {r: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}
        }
        submesh_types = {
            "negative particle": pybamm.MeshGenerator(
                pybamm.Exponential1DSubMesh, submesh_params={"side": "right"}
            )
        }
        n = 16
        mesh = pybamm.Mesh(geometry, submesh_types, {r: n})
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)

        submesh = mesh["negative particle"]
        c = pybamm.StateVector(slice(0, n), domain=["negative particle"])
        # Linear field, so the exact edge values are known
        y_test = 1 + 2 * submesh.nodes

        edges = np.ravel(fin_vol.node_to_edge(c, method=method).evaluate(None, y_test))
        for side, index in [("left", 0), ("right", -1)]:
            boundary = np.ravel(
                fin_vol.boundary_value_or_flux(
                    pybamm.BoundaryValue(c, side), c
                ).evaluate(None, y_test)
            )
            np.testing.assert_allclose(edges[index], boundary, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                edges[index], 1 + 2 * submesh.edges[index], rtol=1e-12, atol=1e-12
            )

        if method == "arithmetic":
            # Linear interpolation of a linear field is exact everywhere, which
            # 0.5/0.5 interior weights are not on a non-uniform mesh
            np.testing.assert_allclose(
                edges, 1 + 2 * submesh.edges, rtol=1e-12, atol=1e-12
            )

    @pytest.mark.parametrize("method", ["arithmetic", "harmonic"])
    @pytest.mark.parametrize("shift_key", ["node to edge", "edge to node"])
    def test_shift_secondary_domain(self, shift_key, method):
        mesh = get_p2d_mesh_for_testing()
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)
        n_x = mesh["negative electrode"].npts
        size = mesh["negative particle"].npts + (shift_key == "edge to node")
        particle = {"primary": ["negative particle"]}
        single = pybamm.StateVector(slice(0, size), domains=particle)
        repeated = pybamm.StateVector(
            slice(0, n_x * size),
            domains={**particle, "secondary": ["negative electrode"]},
        )
        # positive, as the harmonic mean divides by the values
        values = 1 + np.random.default_rng(0).random((n_x, size))

        # each electrode point is shifted as a single particle would be
        expected = np.concatenate(
            [
                fin_vol.shift(single, shift_key, method).evaluate(y=row[:, None])
                for row in values
            ]
        )
        np.testing.assert_allclose(
            fin_vol.shift(repeated, shift_key, method).evaluate(
                y=values.reshape(-1, 1)
            ),
            expected,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_node_to_edge_to_node_symbolic(self):
        # Create discretisation
        mesh = get_mesh_for_testing_symbolic()
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)
        n = mesh["domain"].npts

        # node to edge
        c = pybamm.StateVector(slice(0, n), domain=["domain"])
        y_test = np.ones(n)
        diffusivity_c_ari = fin_vol.node_to_edge(c, method="arithmetic")
        np.testing.assert_array_equal(
            diffusivity_c_ari.evaluate(None, y_test), np.ones((n + 1, 1))
        )
        diffusivity_c_har = fin_vol.node_to_edge(c, method="harmonic")
        np.testing.assert_array_equal(
            diffusivity_c_har.evaluate(None, y_test), np.ones((n + 1, 1))
        )

        # edge to node
        d = pybamm.StateVector(slice(0, n + 1), domain=["domain"])
        y_test = np.ones(n + 1)
        diffusivity_d_ari = fin_vol.edge_to_node(d, method="arithmetic")
        np.testing.assert_array_equal(
            diffusivity_d_ari.evaluate(None, y_test), np.ones((n, 1))
        )
        diffusivity_d_har = fin_vol.edge_to_node(d, method="harmonic")
        np.testing.assert_array_equal(
            diffusivity_d_har.evaluate(None, y_test), np.ones((n, 1))
        )

    @pytest.mark.parametrize("method", ["arithmetic", "series"])
    def test_node_to_edge_combined_symbolic_submesh(self, method):
        # Each part's edges are normalised by its own length, so the faces beside
        # the join need the physical widths
        def node_to_edge(length, submesh):
            x_left = pybamm.SpatialVariable("x_left", ["left"], coord_sys="cartesian")
            x_right = pybamm.SpatialVariable(
                "x_right", ["right"], coord_sys="cartesian"
            )
            geometry = {
                "left": {x_left: {"min": pybamm.Scalar(0), "max": length}},
                "right": {x_right: {"min": length, "max": 2 * length}},
            }
            mesh = pybamm.Mesh(
                geometry, {"left": submesh, "right": submesh}, {x_left: 5, x_right: 5}
            )
            spatial_methods = {
                "left": pybamm.FiniteVolume(),
                "right": pybamm.FiniteVolume(),
            }
            disc = pybamm.Discretisation(mesh, spatial_methods)
            variable = pybamm.concatenation(
                pybamm.Variable("a", "left"), pybamm.Variable("b", "right")
            )
            disc.set_variable_slices([variable])
            return spatial_methods["left"].node_to_edge(
                disc.process_symbol(variable), method=method
            )

        symbolic = node_to_edge(
            pybamm.InputParameter("L"), pybamm.SymbolicUniform1DSubMesh
        )
        numeric = node_to_edge(pybamm.Scalar(2), pybamm.Uniform1DSubMesh)
        y = np.linspace(0, 1, 10)[:, np.newaxis] ** 2
        # A scalar InputParameter's Jacobian does not broadcast yet, so compare values
        assert_symbolic_mesh_matches_numeric(
            symbolic, numeric, y, {"L": 2}, check_jacobian=False
        )

    @pytest.mark.parametrize("method", ["arithmetic", "series"])
    def test_node_to_edge_symbolic_submesh_keeps_constant_matrix(self, method):
        # One domain's own d_edges give the right weights, so it keeps the constant
        # matrix form and its Jacobian
        mesh = get_mesh_for_testing_symbolic()
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)
        n = mesh["domain"].npts
        c = pybamm.StateVector(slice(0, n), domain=["domain"])

        shifted = fin_vol.node_to_edge(c, method=method)
        assert_constant_matrix_factors(shifted)
        assert isinstance(shifted, pybamm.MatrixMultiplication)
        np.testing.assert_array_equal(
            shifted.evaluate(None, np.ones(n)), np.ones((n + 1, 1))
        )

    def test_concatenation(self):
        mesh = get_mesh_for_testing()
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)

        whole_cell = ["negative electrode", "separator", "positive electrode"]
        edges = [pybamm.Vector(mesh[dom].edges, domain=dom) for dom in whole_cell]
        # Concatenation of edges should get averaged to nodes first, using edge_to_node
        v_disc = fin_vol.concatenation(edges)
        np.testing.assert_array_equal(v_disc.evaluate()[:, 0], mesh[whole_cell].nodes)

        # test for bad shape
        edges = [
            pybamm.Vector(np.ones(mesh[dom].npts + 2), domain=dom) for dom in whole_cell
        ]
        with pytest.raises(pybamm.ShapeError, match=r"child must have size n_nodes"):
            fin_vol.concatenation(edges)

    def test_discretise_diffusivity_times_spatial_operator(self):
        # Setup mesh and discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        submesh = mesh[whole_cell]

        # Discretise some equations where averaging is needed
        var = pybamm.Variable("var", domain=whole_cell)
        disc.set_variable_slices([var])
        y_test = np.ones_like(submesh.nodes[:, np.newaxis])
        for eqn in [
            var * pybamm.grad(var),
            var**2 * pybamm.grad(var),
            var * pybamm.grad(var) ** 2,
            var * (pybamm.grad(var) + 2),
            (pybamm.grad(var) + 2) * (-var),
            (pybamm.grad(var) + 2) * (2 * var),
            pybamm.grad(var) * pybamm.grad(var),
            (pybamm.grad(var) + 2) * pybamm.grad(var) ** 2,
            pybamm.div(pybamm.grad(var)),
            pybamm.div(pybamm.grad(var)) + 2,
            pybamm.div(pybamm.grad(var)) + var,
            pybamm.div(2 * pybamm.grad(var)),
            pybamm.div(2 * pybamm.grad(var)) + 3 * var,
            -2 * pybamm.div(var * pybamm.grad(var) + 2 * pybamm.grad(var)),
            pybamm.laplacian(var),
        ]:
            # Check that the equation can be evaluated for different combinations
            # of boundary conditions
            # Dirichlet
            disc.bcs = {
                var: {
                    "left": (pybamm.Scalar(0), "Dirichlet"),
                    "right": (pybamm.Scalar(1), "Dirichlet"),
                }
            }
            eqn_disc = disc.process_symbol(eqn)
            eqn_disc.evaluate(None, y_test)
            # Neumann
            disc.bcs = {
                var: {
                    "left": (pybamm.Scalar(0), "Neumann"),
                    "right": (pybamm.Scalar(1), "Neumann"),
                }
            }
            eqn_disc = disc.process_symbol(eqn)
            eqn_disc.evaluate(None, y_test)
            # One of each
            disc.bcs = {
                var: {
                    "left": (pybamm.Scalar(0), "Dirichlet"),
                    "right": (pybamm.Scalar(1), "Neumann"),
                }
            }
            eqn_disc = disc.process_symbol(eqn)
            eqn_disc.evaluate(None, y_test)
            disc.bcs = {
                var: {
                    "left": (pybamm.Scalar(0), "Neumann"),
                    "right": (pybamm.Scalar(1), "Dirichlet"),
                }
            }
            eqn_disc = disc.process_symbol(eqn)
            eqn_disc.evaluate(None, y_test)

    def test_discretise_spatial_variable(self):
        # Create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
            "positive particle": pybamm.FiniteVolume(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)

        # macroscale
        x1 = pybamm.SpatialVariable("x", ["negative electrode"])
        x1_disc = disc.process_symbol(x1)
        assert isinstance(x1_disc, pybamm.Vector)
        np.testing.assert_array_equal(
            x1_disc.evaluate(), disc.mesh["negative electrode"].nodes[:, np.newaxis]
        )
        # macroscale with concatenation
        x2 = pybamm.SpatialVariable("x", ["negative electrode", "separator"])
        x2_disc = disc.process_symbol(x2)
        assert isinstance(x2_disc, pybamm.Vector)
        np.testing.assert_array_equal(
            x2_disc.evaluate(),
            disc.mesh[("negative electrode", "separator")].nodes[:, np.newaxis],
        )
        # microscale
        r = 3 * pybamm.SpatialVariable("r", ["negative particle"])
        r_disc = disc.process_symbol(r)
        assert isinstance(r_disc, pybamm.Vector)
        np.testing.assert_array_equal(
            r_disc.evaluate(), 3 * disc.mesh["negative particle"].nodes[:, np.newaxis]
        )

    def test_spatial_variable_symbolic(self):
        mesh = get_mesh_for_testing_symbolic()
        spatial_methods = {"domain": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        x = pybamm.SpatialVariable("x", ["domain"])
        x_disc = disc.process_symbol(x)
        assert isinstance(x_disc, pybamm.Vector)
        np.testing.assert_array_equal(
            x_disc.evaluate(),
            mesh["domain"].nodes[:, np.newaxis] * mesh["domain"].length,
        )

        # test spatial variable on edges
        x = pybamm.SpatialVariable("x", ["domain"])
        disc = pybamm.Discretisation(mesh, spatial_methods)
        x._saved_evaluates_on_edges = dict.fromkeys(
            pybamm.expression_tree.symbol.DOMAIN_LEVELS, True
        )
        x_edges_disc = disc.process_symbol(x)
        assert isinstance(x_edges_disc, pybamm.Vector)
        np.testing.assert_array_equal(
            x_edges_disc.evaluate(),
            mesh["domain"].edges[:, np.newaxis] * mesh["domain"].length,
        )

    def test_internal_neumann_condition_symbolic_length(self):
        x_left = pybamm.SpatialVariable("x_left", ["left"], coord_sys="cartesian")
        x_right = pybamm.SpatialVariable("x_right", ["right"], coord_sys="cartesian")
        a = pybamm.Variable("a", "left")
        b = pybamm.Variable("b", "right")

        def condition(middle, end, submesh):
            geometry = {
                "left": {x_left: {"min": pybamm.Scalar(0), "max": middle}},
                "right": {x_right: {"min": middle, "max": end}},
            }
            mesh = pybamm.Mesh(
                geometry, {"left": submesh, "right": submesh}, {x_left: 5, x_right: 5}
            )
            spatial_methods = {
                "left": pybamm.FiniteVolume(),
                "right": pybamm.FiniteVolume(),
            }
            disc = pybamm.Discretisation(mesh, spatial_methods)
            disc.set_variable_slices([a, b])
            return spatial_methods["left"].internal_neumann_condition(
                disc.process_symbol(a),
                disc.process_symbol(b),
                mesh["left"],
                mesh["right"],
            )

        length = pybamm.InputParameter("L")
        symbolic = condition(length, 2 * length, pybamm.SymbolicUniform1DSubMesh)
        numeric = condition(pybamm.Scalar(2), pybamm.Scalar(4), pybamm.Uniform1DSubMesh)
        y = np.linspace(0, 1, 10)[:, np.newaxis] ** 2
        assert_symbolic_mesh_matches_numeric(symbolic, numeric, y, {"L": 2})

    def test_internal_neumann_condition_secondary_domain(self):
        mesh = get_1p1d_mesh_for_testing(zpts=4)
        fin_vol = pybamm.FiniteVolume()
        disc = pybamm.Discretisation(
            mesh, {"macroscale": fin_vol, "current collector": pybamm.FiniteVolume()}
        )
        secondary = {"secondary": "current collector"}
        a = pybamm.Variable("a", "negative electrode", auxiliary_domains=secondary)
        b = pybamm.Variable("b", "separator", auxiliary_domains=secondary)
        disc.set_variable_slices([a, b])
        left, right = mesh["negative electrode"], mesh["separator"]
        condition = fin_vol.internal_neumann_condition(
            disc.process_symbol(a), disc.process_symbol(b), left, right
        )

        n_z = mesh["current collector"].npts
        a_values = np.linspace(0, 1, n_z * left.npts).reshape(n_z, left.npts) ** 2
        b_values = np.linspace(2, 3, n_z * right.npts).reshape(n_z, right.npts) ** 2
        y = np.concatenate([a_values.ravel(), b_values.ravel()])[:, np.newaxis]
        # one gradient across the interface for every current collector point
        expected = (b_values[:, 0] - a_values[:, -1]) / (
            right.nodes[0] - left.nodes[-1]
        )
        np.testing.assert_allclose(
            condition.evaluate(y=y).ravel(), expected, rtol=1e-12, atol=1e-12
        )

    def test_mass_matrix_shape(self):
        # Create model
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        c = pybamm.Variable("c", domain=whole_cell)
        N = pybamm.grad(c)
        model = pybamm.BaseModel()
        model.rhs = {c: pybamm.div(N)}
        model.initial_conditions = {c: pybamm.Scalar(0)}
        model.boundary_conditions = {
            c: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")}
        }
        model.variables = {"c": c, "N": N}

        # Create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        submesh = mesh[whole_cell]
        disc.process_model(model)

        # Mass matrix
        mass = np.eye(submesh.npts)
        np.testing.assert_array_equal(mass, model.mass_matrix.entries.toarray())

    def test_p2d_mass_matrix_shape(self):
        # Create model
        c = pybamm.Variable(
            "c",
            domain=["negative particle"],
            auxiliary_domains={"secondary": "negative electrode"},
        )
        N = pybamm.grad(c)
        model = pybamm.BaseModel()
        model.rhs = {c: pybamm.div(N)}
        model.initial_conditions = {c: pybamm.Scalar(0)}
        model.boundary_conditions = {
            c: {"left": (0, "Neumann"), "right": (0, "Dirichlet")}
        }
        model.variables = {"c": c, "N": N}

        # Create discretisation
        mesh = get_p2d_mesh_for_testing()
        spatial_methods = {"negative particle": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        # Mass matrix
        prim_pts = mesh["negative particle"].npts
        sec_pts = mesh["negative electrode"].npts
        mass_local = eye(prim_pts)
        mass = kron(eye(sec_pts), mass_local)
        np.testing.assert_array_equal(
            mass.toarray(), model.mass_matrix.entries.toarray()
        )

    @pytest.mark.parametrize(
        "operator",
        [
            "gradient",
            "divergence",
            "definite integral row",
            "definite integral column",
            "indefinite integral edges forward",
            "indefinite integral edges backward",
            "indefinite integral nodes forward",
            "indefinite integral nodes backward",
        ],
    )
    def test_operator_matrix_repeats_per_secondary_point(self, operator):
        mesh = get_p2d_mesh_for_testing()
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)

        def operator_matrix(domains):
            if operator == "gradient":
                matrix = fin_vol.gradient_matrix(domains["primary"], domains)
            elif operator == "divergence":
                matrix = fin_vol.divergence_matrix(domains)
            elif operator.startswith("definite integral"):
                child = pybamm.Variable("c", domains=domains)
                matrix = fin_vol.definite_integral_matrix(
                    child, vector_type=operator.split()[-1]
                )
            else:
                _, _, location, direction = operator.split()
                build = getattr(fin_vol, f"indefinite_integral_matrix_{location}")
                matrix = build(domains, direction)
            return matrix.evaluate().toarray()

        particle = {"primary": ["negative particle"]}
        single = operator_matrix(particle)
        repeated = operator_matrix({**particle, "secondary": ["negative electrode"]})
        np.testing.assert_allclose(
            repeated,
            block_diag(*[single] * mesh["negative electrode"].npts),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_jacobian(self):
        # Create discretisation
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        submesh = mesh[whole_cell]
        spatial_method = pybamm.FiniteVolume()
        spatial_method.build(mesh)

        # Setup variable
        var = pybamm.Variable("var", domain=whole_cell)
        disc.set_variable_slices([var])
        y = pybamm.StateVector(slice(0, submesh.npts))
        y_test = np.ones_like(submesh.nodes[:, np.newaxis])

        # grad
        eqn = pybamm.grad(var)
        disc.bcs = {
            var: {
                "left": (pybamm.Scalar(1), "Dirichlet"),
                "right": (pybamm.Scalar(2), "Dirichlet"),
            }
        }
        eqn_disc = disc.process_symbol(eqn)
        eqn_jac = eqn_disc.jac(y)
        jacobian = eqn_jac.evaluate(y=y_test)
        grad_matrix = spatial_method.gradient_matrix(
            whole_cell, {"primary": whole_cell}
        ).evaluate()
        np.testing.assert_allclose(jacobian.toarray()[1:-1], grad_matrix.toarray())
        np.testing.assert_allclose(
            jacobian.toarray()[0, 0], grad_matrix.toarray()[0][0] * -2
        )
        np.testing.assert_allclose(
            jacobian.toarray()[-1, -1], grad_matrix.toarray()[-1][-1] * -2
        )

        # grad with averaging
        eqn = var * pybamm.grad(var)
        eqn_disc = disc.process_symbol(eqn)
        eqn_jac = eqn_disc.jac(y)
        eqn_jac.evaluate(y=y_test)

        # div(grad)
        flux = pybamm.grad(var)
        eqn = pybamm.div(flux)
        disc.bcs = {
            var: {
                "left": (pybamm.Scalar(1), "Neumann"),
                "right": (pybamm.Scalar(2), "Neumann"),
            }
        }
        eqn_disc = disc.process_symbol(eqn)
        eqn_jac = eqn_disc.jac(y)
        eqn_jac.evaluate(y=y_test)

        # div(grad) with averaging
        flux = var * pybamm.grad(var)
        eqn = pybamm.div(flux)
        disc.bcs = {
            var: {
                "left": (pybamm.Scalar(1), "Neumann"),
                "right": (pybamm.Scalar(2), "Neumann"),
            }
        }
        eqn_disc = disc.process_symbol(eqn)
        eqn_jac = eqn_disc.jac(y)
        eqn_jac.evaluate(y=y_test)

    def test_divergence_matrix_wrong_submesh_kind(self):
        mesh = get_mesh_for_testing()
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)
        with pytest.raises(pybamm.DiscretisationError, match=r"SubMesh1D.*SubMesh0D"):
            fin_vol.divergence_matrix({"primary": ["current collector"]})

    def test_boundary_value_domain(self):
        mesh = get_p2d_mesh_for_testing()
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
            "positive particle": pybamm.FiniteVolume(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)

        c_s_n = pybamm.Variable(
            "c_s_n",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )
        c_s_p = pybamm.Variable(
            "c_s_p",
            domain=["positive particle"],
            auxiliary_domains={"secondary": ["positive electrode"]},
        )

        disc.set_variable_slices([c_s_n, c_s_p])

        # surface values
        c_s_n_surf = pybamm.surf(c_s_n)
        c_s_p_surf = pybamm.surf(c_s_p)
        c_s_n_surf_disc = disc.process_symbol(c_s_n_surf)
        c_s_p_surf_disc = disc.process_symbol(c_s_p_surf)
        assert c_s_n_surf_disc.domain == ["negative electrode"]
        assert c_s_p_surf_disc.domain == ["positive electrode"]

    @pytest.mark.parametrize(
        "operator", [pybamm.BoundaryValue, pybamm.BoundaryGradient]
    )
    def test_boundary_value_or_flux_unknown_side(self, operator):
        mesh = get_mesh_for_testing()
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)
        child = pybamm.Variable("var", domain=["negative electrode"])
        symbol = operator(child, "middle")
        with pytest.raises(
            pybamm.DiscretisationError,
            match=r"boundary (value|gradient) on side 'middle'",
        ):
            fin_vol.boundary_value_or_flux(symbol, child)

    def test_boundary_value_or_flux_unknown_operator(self):
        mesh = get_mesh_for_testing()
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)
        child = pybamm.Variable("var", domain=["negative electrode"])
        symbol = pybamm.BoundaryOperator("boundary value", child, "left")
        with pytest.raises(
            pybamm.DiscretisationError, match=r"boundary operator 'BoundaryOperator'"
        ):
            fin_vol.boundary_value_or_flux(symbol, child)

    def test_delta_function(self):
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        var = pybamm.Variable("var")
        delta_fn_left = pybamm.DeltaFunction(var, "left", "negative electrode")
        delta_fn_right = pybamm.DeltaFunction(var, "right", "negative electrode")
        disc.set_variable_slices([var])
        delta_fn_left_disc = disc.process_symbol(delta_fn_left)
        delta_fn_right_disc = disc.process_symbol(delta_fn_right)

        # Basic shape and type tests
        y = np.ones_like(mesh["negative electrode"].nodes[:, np.newaxis])
        # Left
        assert delta_fn_left_disc.domains == delta_fn_left.domains
        assert isinstance(delta_fn_left_disc, pybamm.Multiplication)
        assert isinstance(delta_fn_left_disc.left, pybamm.Symbol)
        np.testing.assert_allclose(delta_fn_left_disc.left.evaluate()[:, 1:], 0)
        assert delta_fn_left_disc.shape == y.shape
        # Right
        assert delta_fn_right_disc.domains == delta_fn_right.domains
        assert isinstance(delta_fn_right_disc, pybamm.Multiplication)
        assert isinstance(delta_fn_right_disc.left, pybamm.Symbol)
        np.testing.assert_array_equal(delta_fn_right_disc.left.evaluate()[:, :-1], 0)
        assert delta_fn_right_disc.shape == y.shape

        # Value tests
        # Delta function should integrate to the same thing as variable
        var_disc = disc.process_symbol(var)
        x = pybamm.standard_spatial_vars.x_n
        delta_fn_int_disc = disc.process_symbol(pybamm.Integral(delta_fn_left, x))
        np.testing.assert_allclose(
            var_disc.evaluate(y=y) * mesh["negative electrode"].edges[-1],
            np.sum(delta_fn_int_disc.evaluate(y=y)),
        )

    @pytest.mark.parametrize(
        "submesh_class",
        [
            pybamm.Uniform1DSubMesh,
            pybamm.Chebyshev1DSubMesh,
            pybamm.SymbolicUniform1DSubMesh,
        ],
    )
    @pytest.mark.parametrize(
        "coord_sys", ["cartesian", "cylindrical polar", "spherical polar"]
    )
    @pytest.mark.parametrize("side", ["left", "right"])
    def test_delta_function_integral(self, submesh_class, coord_sys, side):
        """A delta function integrates to the same value as its child."""
        domain = "negative particle"
        r = pybamm.SpatialVariable("r", domain=[domain], coord_sys=coord_sys)
        geometry = {domain: {r: {"min": 0, "max": 0.8}}}
        submesh_types = {domain: pybamm.MeshGenerator(submesh_class)}
        mesh = pybamm.Mesh(geometry, submesh_types, {r: 20})
        disc = pybamm.Discretisation(mesh, {domain: pybamm.FiniteVolume()})

        child = pybamm.Scalar(3)
        delta = pybamm.DeltaFunction(child, side, domain)
        broadcast = pybamm.PrimaryBroadcast(child, domain)
        np.testing.assert_allclose(
            disc.process_symbol(pybamm.Integral(delta, r)).evaluate(),
            disc.process_symbol(pybamm.Integral(broadcast, r)).evaluate(),
        )

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    @pytest.mark.parametrize(
        "coord_sys", ["cartesian", "cylindrical polar", "spherical polar"]
    )
    @pytest.mark.parametrize("side", ["left", "right"])
    def test_delta_function_input_length(self, convert_to_format, coord_sys, side):
        """A delta function source solves on a mesh whose length is an input."""
        domain = "negative particle"
        r = pybamm.SpatialVariable("r", domain=[domain], coord_sys=coord_sys)
        c = pybamm.Variable("c", domain=domain)
        source = pybamm.Variable("source")
        model = pybamm.BaseModel()
        model.convert_to_format = convert_to_format
        model.rhs = {
            c: pybamm.div(pybamm.grad(c)) + pybamm.DeltaFunction(source, side, domain),
            source: pybamm.Scalar(0),
        }
        model.initial_conditions = {c: pybamm.Scalar(1), source: pybamm.Scalar(3)}
        no_flux = (pybamm.Scalar(0), "Neumann")
        model.boundary_conditions = {c: {"left": no_flux, "right": no_flux}}
        volume = pybamm.Integral(pybamm.PrimaryBroadcast(1, domain), r)
        model.variables = {"Average": pybamm.Integral(c, r) / volume}

        geometry = {domain: {r: {"min": 0, "max": pybamm.InputParameter("L")}}}
        submesh_types = {domain: pybamm.MeshGenerator(pybamm.SymbolicUniform1DSubMesh)}
        mesh = pybamm.Mesh(geometry, submesh_types, {r: 20})
        disc = pybamm.Discretisation(mesh, {domain: pybamm.FiniteVolume()})
        disc.process_model(model)

        solution = pybamm.IDAKLUSolver().solve(model, [0, 0.1], inputs={"L": 0.8})
        np.testing.assert_allclose(solution["Average"](0.1), 1 + 3 * 0.1, rtol=1e-4)

    def test_delta_function_invalid_side(self):
        mesh = get_mesh_for_testing()
        disc = pybamm.Discretisation(mesh, {"macroscale": pybamm.FiniteVolume()})
        delta = pybamm.DeltaFunction(pybamm.Scalar(1), "top", "negative electrode")
        with pytest.raises(
            pybamm.DiscretisationError, match=r"delta function on side 'top'"
        ):
            disc.process_symbol(delta)

    def test_delta_function_unknown_side(self):
        mesh = get_mesh_for_testing()
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(mesh)
        var = pybamm.Variable("var")
        delta_fn = pybamm.DeltaFunction(var, "middle", "negative electrode")
        with pytest.raises(
            pybamm.DiscretisationError, match=r"delta function on side 'middle'"
        ):
            fin_vol.delta_function(delta_fn, var)

    def test_delta_function_symbolic(self):
        mesh = get_mesh_for_testing_symbolic()
        spatial_methods = {"domain": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        var = pybamm.Variable("var")
        delta_fn_left = pybamm.DeltaFunction(var, "left", "domain")
        delta_fn_right = pybamm.DeltaFunction(var, "right", "domain")
        disc.set_variable_slices([var])
        delta_fn_left_disc = disc.process_symbol(delta_fn_left)
        delta_fn_right_disc = disc.process_symbol(delta_fn_right)

        # Basic shape and type tests
        y = np.ones_like(mesh["domain"].nodes[:, np.newaxis])
        # Left
        assert delta_fn_left_disc.domains == delta_fn_left.domains
        assert isinstance(delta_fn_left_disc, pybamm.Multiplication)
        assert isinstance(delta_fn_left_disc.left, pybamm.Symbol)
        np.testing.assert_allclose(delta_fn_left_disc.left.evaluate()[:, 1:], 0)
        assert delta_fn_left_disc.shape == y.shape
        # Right
        assert delta_fn_right_disc.domains == delta_fn_right.domains
        assert isinstance(delta_fn_right_disc, pybamm.Multiplication)
        assert isinstance(delta_fn_right_disc.left, pybamm.Symbol)
        np.testing.assert_array_equal(delta_fn_right_disc.left.evaluate()[:, :-1], 0)
        assert delta_fn_right_disc.shape == y.shape

        # Value tests
        # Delta function should integrate to the same thing as variable
        var_disc = disc.process_symbol(var)
        x = pybamm.SpatialVariable("x", ["domain"])
        delta_fn_int_disc = disc.process_symbol(pybamm.Integral(delta_fn_left, x))
        np.testing.assert_allclose(
            var_disc.evaluate(y=y) * mesh["domain"].edges[-1] * mesh["domain"].length
            + mesh["domain"].min,
            np.sum(delta_fn_int_disc.evaluate(y=y)),
        )

    def test_heaviside(self):
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        var = pybamm.Variable("var", domain="negative electrode")
        heav = var > 1

        disc.set_variable_slices([var])
        # process_binary_operators should work with heaviside
        disc_heav = disc.process_symbol(heav * var)
        nodes = mesh["negative electrode"].nodes
        assert disc_heav.size == nodes.size
        np.testing.assert_array_equal(disc_heav.evaluate(y=2 * np.ones_like(nodes)), 2)
        np.testing.assert_array_equal(disc_heav.evaluate(y=-2 * np.ones_like(nodes)), 0)

    def test_upwind_downwind(self):
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        n = mesh["negative electrode"].npts
        var = pybamm.StateVector(slice(0, n), domain="negative electrode")
        upwind = pybamm.upwind(var)
        downwind = pybamm.downwind(var)

        disc.bcs = {
            var: {
                "left": (pybamm.Scalar(5), "Dirichlet"),
                "right": (pybamm.Scalar(3), "Dirichlet"),
            }
        }

        disc_upwind = disc.process_symbol(upwind)
        disc_downwind = disc.process_symbol(downwind)

        nodes = mesh["negative electrode"].nodes
        n = mesh["negative electrode"].npts
        assert disc_upwind.size == nodes.size + 1
        assert disc_downwind.size == nodes.size + 1

        # The inflow face takes the Dirichlet value itself
        y_test = nodes**2
        np.testing.assert_array_equal(
            disc_upwind.evaluate(y=y_test), np.concatenate([[5], y_test])[:, np.newaxis]
        )
        np.testing.assert_array_equal(
            disc_downwind.evaluate(y=y_test),
            np.concatenate([y_test, [3]])[:, np.newaxis],
        )

        # Remove boundary conditions and check error is raised
        disc.bcs = {}
        disc._discretised_symbols = {}
        with pytest.raises(pybamm.ModelError, match=r"Boundary conditions"):
            disc.process_symbol(upwind)

        # Set wrong boundary conditions and check error is raised
        disc.bcs = {
            var: {
                "left": (pybamm.Scalar(5), "Neumann"),
                "right": (pybamm.Scalar(3), "Neumann"),
            }
        }
        with pytest.raises(pybamm.ModelError, match=r"Dirichlet boundary conditions"):
            disc.process_symbol(upwind)
        with pytest.raises(pybamm.ModelError, match=r"Dirichlet boundary conditions"):
            disc.process_symbol(downwind)

    def test_upwind_downwind_unknown_direction(self):
        mesh = get_mesh_for_testing()
        disc = pybamm.Discretisation(mesh, {"macroscale": pybamm.FiniteVolume()})
        n = mesh["negative electrode"].npts
        var = pybamm.StateVector(slice(0, n), domain="negative electrode")
        disc.bcs = {
            var: {
                "left": (pybamm.Scalar(5), "Dirichlet"),
                "right": (pybamm.Scalar(3), "Dirichlet"),
            }
        }
        with pytest.raises(pybamm.DiscretisationError, match=r"'sideways'"):
            disc.process_symbol(pybamm.UpwindDownwind("sideways", var))

    def test_directions_a_1d_method_lacks(self):
        fin_vol = pybamm.FiniteVolume()
        fin_vol.build(get_mesh_for_testing())
        var = pybamm.Variable("var", domain="negative electrode")
        with pytest.raises(NotImplementedError, match=r"Edge direction 'tb'"):
            fin_vol.node_to_edge(var, direction="tb")
        with pytest.raises(NotImplementedError, match=r"Top-bottom upwinding"):
            fin_vol.upwind_or_downwind(var, var, {}, "upwind", "upwind")
        with pytest.raises(
            pybamm.DiscretisationError, match=r"Direction 'sideways' not supported"
        ):
            fin_vol.upwind_or_downwind(var, var, {var: {}}, "sideways")

    def test_upwind_downwind_auxiliary_domains(self):
        mesh = get_p2d_mesh_for_testing()
        sp_meth = pybamm.FiniteVolume()
        sp_meth.build(mesh)
        disc = pybamm.Discretisation(
            mesh,
            {"macroscale": pybamm.FiniteVolume(), "negative particle": sp_meth},
        )

        var = pybamm.Variable(
            "var",
            domain=["negative particle"],
            auxiliary_domains={"secondary": "negative electrode"},
        )
        bc_var = pybamm.Variable("bc_var", domain=["negative electrode"])
        disc.set_variable_slices([var, bc_var])
        disc_var = pybamm.StateVector(*disc.y_slices[var])
        disc_bc_var = pybamm.StateVector(*disc.y_slices[bc_var])

        n_prim = mesh["negative particle"].npts
        n_sec = mesh["negative electrode"].npts
        y_var = np.arange(1, n_prim * n_sec + 1, dtype=float)
        y_bc = -np.arange(1, n_sec + 1, dtype=float)
        y_test = np.concatenate([y_var, y_bc])
        y_var = y_var.reshape(n_sec, n_prim)

        # Symbolic boundary value, one per secondary point, and a constant one
        for value, expected in [(disc_bc_var, y_bc), (pybamm.Scalar(7), 7)]:
            bcs = {var: {"left": (value, "Dirichlet"), "right": (value, "Dirichlet")}}
            for direction in ["upwind", "downwind"]:
                faces = sp_meth.upwind_or_downwind(var, disc_var, bcs, direction)
                faces = faces.evaluate(None, y_test).reshape(n_sec, n_prim + 1)
                if direction == "upwind":
                    inflow, interior = faces[:, 0], faces[:, 1:]
                else:
                    inflow, interior = faces[:, -1], faces[:, :-1]
                np.testing.assert_array_equal(inflow, expected)
                np.testing.assert_array_equal(interior, y_var)

    def test_grad_div_with_bcs_on_tab(self):
        # Create discretisation
        mesh = get_1p1d_mesh_for_testing()
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
            "positive particle": pybamm.FiniteVolume(),
            "current collector": pybamm.FiniteVolume(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)

        # var
        y_test = np.ones(mesh["current collector"].npts)
        var = pybamm.Variable("var", domain="current collector")
        disc.set_variable_slices([var])
        # grad
        grad_eqn = pybamm.grad(var)
        # div
        N = pybamm.grad(var)
        div_eqn = pybamm.div(N)

        # bcs (on each tab)
        boundary_conditions = {
            var: {
                "negative tab": (pybamm.Scalar(1), "Dirichlet"),
                "positive tab": (pybamm.Scalar(0), "Neumann"),
            }
        }
        disc.bcs = boundary_conditions
        grad_eqn_disc = disc.process_symbol(grad_eqn)
        grad_eqn_disc.evaluate(None, y_test)
        div_eqn_disc = disc.process_symbol(div_eqn)
        div_eqn_disc.evaluate(None, y_test)

        # bcs (one pos, one not tab)
        boundary_conditions = {
            var: {
                "no tab": (pybamm.Scalar(1), "Dirichlet"),
                "positive tab": (pybamm.Scalar(0), "Dirichlet"),
            }
        }
        disc.bcs = boundary_conditions
        grad_eqn_disc = disc.process_symbol(grad_eqn)
        grad_eqn_disc.evaluate(None, y_test)
        div_eqn_disc = disc.process_symbol(div_eqn)
        div_eqn_disc.evaluate(None, y_test)

        # bcs (one neg, one not tab)
        boundary_conditions = {
            var: {
                "negative tab": (pybamm.Scalar(1), "Neumann"),
                "no tab": (pybamm.Scalar(0), "Neumann"),
            }
        }
        disc.bcs = boundary_conditions
        grad_eqn_disc = disc.process_symbol(grad_eqn)
        grad_eqn_disc.evaluate(None, y_test)
        div_eqn_disc = disc.process_symbol(div_eqn)
        div_eqn_disc.evaluate(None, y_test)

    def test_neg_pos_bcs(self):
        # Create discretisation
        mesh = get_1p1d_mesh_for_testing()
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
            "positive particle": pybamm.FiniteVolume(),
            "current collector": pybamm.FiniteVolume(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)

        # var
        var = pybamm.Variable("var", domain="current collector")
        disc.set_variable_slices([var])
        # grad
        grad_eqn = pybamm.grad(var)

        # bcs (on each tab)
        boundary_conditions = {
            var: {
                "negative tab": (pybamm.Scalar(1), "Dirichlet"),
                "positive tab": (pybamm.Scalar(0), "Neumann"),
                "no tab": (pybamm.Scalar(8), "Dirichlet"),
            }
        }
        disc.bcs = boundary_conditions

        # check after disc that negative tab goes to left and positive tab goes
        # to right
        disc.process_symbol(grad_eqn)
        assert disc.bcs[var]["left"][0] == pybamm.Scalar(1)
        assert disc.bcs[var]["left"][1] == "Dirichlet"
        assert disc.bcs[var]["right"][0] == pybamm.Scalar(0)
        assert disc.bcs[var]["right"][1] == "Neumann"

    def test_full_broadcast_domains(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable(
            "var", domain=["negative electrode", "separator"], scale=100
        )
        model.rhs = {var: 0}
        a = pybamm.InputParameter("a")
        ic = pybamm.concatenation(
            pybamm.FullBroadcast(a * 100, "negative electrode"),
            pybamm.FullBroadcast(100, "separator"),
        )
        model.initial_conditions = {var: ic}

        mesh = get_mesh_for_testing()
        spatial_methods = {
            "negative electrode": pybamm.FiniteVolume(),
            "separator": pybamm.FiniteVolume(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

    def test_evaluate_at(self):
        mesh = get_p2d_mesh_for_testing()
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
            "positive particle": pybamm.FiniteVolume(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)

        n = mesh["negative electrode"].npts
        var = pybamm.StateVector(slice(0, n), domain="negative electrode")

        idx = 3
        position = pybamm.Scalar(mesh["negative electrode"].nodes[idx])
        evaluate_at = pybamm.EvaluateAt(var, position)
        evaluate_at_disc = disc.process_symbol(evaluate_at)

        assert isinstance(evaluate_at_disc, pybamm.MatrixMultiplication)
        assert isinstance(evaluate_at_disc.left, pybamm.Matrix)
        assert isinstance(evaluate_at_disc.right, pybamm.StateVector)

        y = np.arange(n)[:, np.newaxis]
        assert evaluate_at_disc.evaluate(y=y) == y[idx]

        disc.bcs = {
            var: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(n - 1), "Dirichlet"),
            }
        }
        position = pybamm.Scalar(mesh["negative electrode"].edges[-1])
        downwind_var = pybamm.downwind(var)
        evaluate_at = pybamm.EvaluateAt(downwind_var, position)

        assert evaluate_at.evaluates_on_edges("primary") is False

        evaluate_at_disc = disc.process_symbol(evaluate_at)

        assert evaluate_at_disc.evaluate(y=y) == n - 1

        mesh = get_mesh_for_testing_symbolic()
        spatial_methods = {"domain": pybamm.FiniteVolume()}
        var = pybamm.Variable("var", domain="domain")
        disc = pybamm.Discretisation(mesh, spatial_methods)
        evaluate_at = pybamm.EvaluateAt(var, position)
        with pytest.raises(pybamm.ModelError):
            disc.process_symbol(evaluate_at)

    def test_evaluate_at_needs_a_number(self):
        mesh = get_mesh_for_testing()
        disc = pybamm.Discretisation(mesh, {"macroscale": pybamm.FiniteVolume()})
        n = mesh["negative electrode"].npts
        var = pybamm.StateVector(slice(0, n), domain="negative electrode")
        evaluate_at = pybamm.EvaluateAt(var, pybamm.InputParameter("x0"))
        with pytest.raises(pybamm.DiscretisationError, match=r"needs a number"):
            disc.process_symbol(evaluate_at)

    def test_evaluate_at_secondary_domain(self):
        mesh = get_p2d_mesh_for_testing()
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)
        var = pybamm.Variable(
            "c",
            domain="negative particle",
            auxiliary_domains={"secondary": "negative electrode"},
        )
        disc.set_variable_slices([var])

        idx = 2
        position = pybamm.Scalar(mesh["negative particle"].nodes[idx])
        evaluate_at_disc = disc.process_symbol(pybamm.EvaluateAt(var, position))

        n_r = mesh["negative particle"].npts
        n_x = mesh["negative electrode"].npts
        y = np.arange(n_r * n_x, dtype=np.float64)[:, np.newaxis]
        # the particle value at ``position`` for every electrode point
        np.testing.assert_array_equal(
            evaluate_at_disc.evaluate(y=y).ravel(), y.reshape(n_x, n_r)[:, idx]
        )

    def test_inner(self):
        # standard
        mesh = get_mesh_for_testing()
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
        }

        var = pybamm.Variable("var", domain="negative particle")
        grad_var = pybamm.grad(var)
        inner = pybamm.inner(grad_var, grad_var)

        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.set_variable_slices([var])
        boundary_conditions = {
            var: {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(0), "Neumann"),
            }
        }
        disc.bcs = boundary_conditions
        inner_disc = disc.process_symbol(inner)

        assert isinstance(inner_disc, pybamm.Inner)
        assert isinstance(inner_disc.left, pybamm.MatrixMultiplication)
        assert isinstance(inner_disc.right, pybamm.MatrixMultiplication)

        n = mesh["negative particle"].npts
        y = np.ones(n)[:, np.newaxis]
        np.testing.assert_array_equal(inner_disc.evaluate(y=y), np.zeros((n, 1)))
        mesh = get_mesh_for_testing()

        # with secondary broadcast
        grad_var = pybamm.grad(pybamm.SecondaryBroadcast(var, "negative electrode"))
        inner = pybamm.inner(grad_var, grad_var)

        inner_disc = disc.process_symbol(inner)

        assert isinstance(inner_disc, pybamm.Inner)
        assert isinstance(inner_disc.left, pybamm.MatrixMultiplication)
        assert isinstance(inner_disc.right, pybamm.MatrixMultiplication)

        m = mesh["negative electrode"].npts
        np.testing.assert_array_equal(inner_disc.evaluate(y=y), np.zeros((n * m, 1)))


def _face_method_cases():
    domain = ["negative electrode"]
    u = pybamm.Variable("u", domain=domain)
    w = pybamm.Variable("w", domain=domain)
    grad_u, grad_w = pybamm.grad(u), pybamm.grad(w)
    harmonic = {
        "w * grad(u)": grad_u,
        "w * (grad(u) - grad(w))": pybamm.Subtraction(grad_u, grad_w),
        "w * (2 * grad(u))": pybamm.Multiplication(pybamm.Scalar(2), grad_u),
        "w * (2 * (grad(u) - grad(w)))": pybamm.Multiplication(
            pybamm.Scalar(2), pybamm.Subtraction(grad_u, grad_w)
        ),
        "w * ((grad(u) - grad(w)) / 2)": pybamm.Division(
            pybamm.Subtraction(grad_u, grad_w), pybamm.Scalar(2)
        ),
        "w * ((w * grad(u)) / w - grad(w))": pybamm.Subtraction(
            pybamm.Division(pybamm.Multiplication(w, grad_u), w), grad_w
        ),
        "w * (grad(u) / w - grad(w))": pybamm.Subtraction(
            pybamm.Division(grad_u, w), grad_w
        ),
        "w * -(w * grad(u) + grad(w) * w)": pybamm.Negate(
            pybamm.Addition(
                pybamm.Multiplication(w, grad_u), pybamm.Multiplication(grad_w, w)
            )
        ),
    }
    arithmetic = {
        "w * (grad(u) + w)": pybamm.Addition(grad_u, w),
        "w * (grad(u) * grad(w))": pybamm.Multiplication(grad_u, grad_w),
        "w * ((grad(u) - grad(w)) / w)": pybamm.Division(
            pybamm.Subtraction(grad_u, grad_w), w
        ),
        # a factor of an already formed flux, such as t_plus * i_e
        "w * (w * grad(u))": pybamm.Multiplication(w, grad_u),
        "w * (grad(u) / w)": pybamm.Division(grad_u, w),
        "w * (w * (w * grad(u)))": pybamm.Multiplication(
            w, pybamm.Multiplication(w, grad_u)
        ),
        "w * (w * (grad(u) - grad(w)))": pybamm.Multiplication(
            w, pybamm.Subtraction(grad_u, grad_w)
        ),
        "w * upwind(u)": pybamm.upwind(u),
    }
    return [
        pytest.param(pybamm.Multiplication(w, edge), edge, method, id=name)
        for method, cases in [("harmonic", harmonic), ("arithmetic", arithmetic)]
        for name, edge in cases.items()
    ] + [
        pytest.param(
            pybamm.Addition(w, pybamm.Subtraction(grad_u, grad_w)),
            pybamm.Subtraction(grad_u, grad_w),
            "arithmetic",
            id="w + (grad(u) - grad(w))",
        ),
        pytest.param(
            pybamm.Division(pybamm.Subtraction(grad_u, grad_w), w),
            pybamm.Subtraction(grad_u, grad_w),
            "series",
            id="(grad(u) - grad(w)) / w",
        ),
        pytest.param(
            pybamm.Multiplication(grad_u, w), grad_u, "harmonic", id="grad(u) * w"
        ),
        # a divisor of a gradient is a resistance, and a sum has no coefficient
        pytest.param(pybamm.Division(grad_u, w), grad_u, "series", id="grad(u) / w"),
        pytest.param(
            pybamm.Division(w, grad_u), grad_u, "arithmetic", id="w / grad(u)"
        ),
        pytest.param(
            pybamm.Division(pybamm.Multiplication(w, grad_u), w),
            pybamm.Multiplication(w, grad_u),
            "arithmetic",
            id="(w * grad(u)) / w",
        ),
        pytest.param(
            pybamm.Addition(w, grad_u), grad_u, "arithmetic", id="w + grad(u)"
        ),
        pytest.param(
            pybamm.Subtraction(grad_u, w), grad_u, "arithmetic", id="grad(u) - w"
        ),
    ]


class TestFaceCoefficientAveraging:
    @staticmethod
    def _two_material_slab(flux, harmonic_flux_coefficients=True, uneven=False):
        """Residual of div(flux(D, t, u, v)) at the exact steady profile of a slab
        whose diffusivity D jumps on the electrode/separator face. ``t`` is a
        node-valued factor that alternates between 1 and -1, and v = 0. If
        ``uneven``, the cells on either side of the face differ in width."""
        if uneven:
            x_n, x_s = (
                pybamm.standard_spatial_vars.x_n,
                pybamm.standard_spatial_vars.x_s,
            )
            geometry = {
                "negative electrode": {x_n: {"min": 0, "max": 0.3}},
                "separator": {x_s: {"min": 0.3, "max": 1.0}},
            }
            submesh = pybamm.Uniform1DSubMesh
            mesh = pybamm.Mesh(
                pybamm.Geometry(geometry),
                {"negative electrode": submesh, "separator": submesh},
                {x_n: 3, x_s: 11},
            )
        else:
            mesh = get_mesh_for_testing(xpts=7)
        method = pybamm.FiniteVolume(
            {"harmonic flux coefficients": harmonic_flux_coefficients}
        )
        disc = pybamm.Discretisation(
            mesh, {"negative electrode": method, "separator": method}
        )
        domain = ["negative electrode", "separator"]
        u = pybamm.Variable("u", domain=domain)
        v = pybamm.Variable("v", domain=domain)
        t = pybamm.Variable("t", domain=domain)
        disc.set_variable_slices([u, v, t])
        bcs = {"left": (pybamm.Scalar(0), "Dirichlet")}
        disc.bcs = {
            u: {**bcs, "right": (pybamm.Scalar(1), "Dirichlet")},
            v: {**bcs, "right": (pybamm.Scalar(0), "Dirichlet")},
        }
        D1, D2 = 1.0, 25.0
        # an input scale keeps simplification from distributing D over a sum
        D = pybamm.InputParameter("scale") * pybamm.concatenation(
            pybamm.PrimaryBroadcast(pybamm.Scalar(D1), "negative electrode"),
            pybamm.PrimaryBroadcast(pybamm.Scalar(D2), "separator"),
        )

        # piecewise linear, with the series-resistance flux through the face
        x = mesh[domain].nodes
        interface, length = mesh["negative electrode"].edges[-1], mesh[domain].edges[-1]
        q = 1 / (interface / D1 + (length - interface) / D2)
        u_exact = np.where(x < interface, q * x / D1, 1 - q * (length - x) / D2)
        t_values = (-1.0) ** np.arange(len(x))
        y = np.concatenate([u_exact, np.zeros_like(x), t_values])[:, np.newaxis]
        return disc.process_symbol(pybamm.div(flux(D, t, u, v))).evaluate(
            y=y, inputs={"scale": 1}
        )

    @pytest.mark.parametrize(
        "flux",
        [
            pytest.param(lambda D, t, u, v: D * pybamm.grad(u), id="D * grad(u)"),
            pytest.param(
                lambda D, t, u, v: D * (pybamm.grad(u) - pybamm.grad(v)),
                id="D * (grad(u) - grad(v))",
            ),
            pytest.param(
                lambda D, t, u, v: (2 * pybamm.grad(v) - pybamm.grad(u)) * (-D),
                id="(2 grad(v) - grad(u)) * (-D)",
            ),
            pytest.param(
                lambda D, t, u, v: D * (pybamm.grad(u) + 3 * pybamm.grad(v) / 2),
                id="D * (grad(u) + 3 grad(v) / 2)",
            ),
            pytest.param(
                lambda D, t, u, v: D * (pybamm.grad(u) / (t * t) - pybamm.grad(v)),
                id="D * (grad(u) / t**2 - grad(v))",
            ),
            pytest.param(
                lambda D, t, u, v: D * (t**2 * pybamm.grad(u) / t**4 - pybamm.grad(v)),
                id="D * (t**2 * grad(u) / t**4 - grad(v))",
            ),
            pytest.param(
                lambda D, t, u, v: D * (2 * (pybamm.grad(u) - pybamm.grad(v))),
                id="D * (2 (grad(u) - grad(v)))",
            ),
            pytest.param(
                lambda D, t, u, v: D * ((pybamm.grad(u) - pybamm.grad(v)) / 2),
                id="D * ((grad(u) - grad(v)) / 2)",
            ),
        ],
    )
    @pytest.mark.parametrize("uneven", [False, True])
    def test_two_material_slab_is_exact(self, flux, uneven):
        np.testing.assert_allclose(
            self._two_material_slab(flux, uneven=uneven), 0, rtol=1e-10, atol=1e-10
        )

    def test_harmonic_flux_coefficients_is_off_by_default(self):
        assert pybamm.FiniteVolume().options["harmonic flux coefficients"] is False
        # a single gradient's coefficient is harmonic either way
        single = self._two_material_slab(
            lambda D, t, u, v: D * pybamm.grad(u), harmonic_flux_coefficients=False
        )
        np.testing.assert_allclose(single, 0, rtol=1e-10, atol=1e-10)
        combination = self._two_material_slab(
            lambda D, t, u, v: D * (pybamm.grad(u) - pybamm.grad(v)),
            harmonic_flux_coefficients=False,
        )
        assert np.abs(combination).max() > 1

    @pytest.mark.parametrize("uneven", [False, True])
    @pytest.mark.parametrize(
        ("flux", "harmonic_flux_coefficients"),
        [
            pytest.param(
                lambda D, t, u, v: pybamm.grad(u) / (1 / D),
                False,
                id="grad(u) / (1 / D)",
            ),
            pytest.param(
                lambda D, t, u, v: pybamm.grad(u) / (1 / D),
                True,
                id="grad(u) / (1 / D), harmonic flux coefficients",
            ),
            # a divisor of a gradient sum takes the series mean only with the option
            pytest.param(
                lambda D, t, u, v: (pybamm.grad(u) - pybamm.grad(v)) / (1 / D),
                True,
                id="(grad(u) - grad(v)) / (1 / D), harmonic flux coefficients",
            ),
        ],
    )
    def test_two_material_slab_divided_by_resistivity_is_exact(
        self, flux, harmonic_flux_coefficients, uneven
    ):
        # 1 / D is a resistivity, so a face sees the cells' resistances in series
        residual = self._two_material_slab(
            flux,
            harmonic_flux_coefficients=harmonic_flux_coefficients,
            uneven=uneven,
        )
        np.testing.assert_allclose(residual, 0, rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize("value", ["true", 1, None])
    def test_harmonic_flux_coefficients_must_be_a_bool(self, value):
        with pytest.raises(pybamm.OptionError, match="harmonic flux coefficients"):
            pybamm.FiniteVolume({"harmonic flux coefficients": value})

    def test_two_material_slab_arithmetic_mean_is_not_exact(self):
        # a node-valued term (zero here) makes D an arithmetic-mean factor
        residual = self._two_material_slab(
            lambda D, t, u, v: D * (pybamm.grad(u) - pybamm.grad(v) + v)
        )
        assert np.abs(residual).max() > 1

    @pytest.mark.parametrize(
        "flux",
        [
            pytest.param(
                lambda D, t, u, v: t * (D * (pybamm.grad(u) - pybamm.grad(v))),
                id="t * (D * (grad(u) - grad(v)))",
            ),
            pytest.param(
                lambda D, t, u, v: t * (D * pybamm.grad(u)), id="t * (D * grad(u))"
            ),
        ],
    )
    def test_sign_changing_factor_of_a_flux_is_finite(self, flux):
        # the harmonic mean of t = 1, -1 divides by zero where the cells on
        # both sides of a face are equal, as they are within each domain here
        residual = self._two_material_slab(flux)
        assert np.all(np.isfinite(residual))

    @pytest.mark.parametrize(("bin_op", "edge_child", "expected"), _face_method_cases())
    def test_face_coefficient_method(self, bin_op, edge_child, expected):
        assert (
            pybamm.FiniteVolume._face_coefficient_method(bin_op, edge_child) == expected
        )
        # with the option off only a coefficient or divisor of a bare gradient
        # is harmonic or series
        expected_off = (
            expected if isinstance(edge_child, pybamm.Gradient) else "arithmetic"
        )
        assert (
            pybamm.FiniteVolume._face_coefficient_method(
                bin_op, edge_child, gradient_combinations=False
            )
            == expected_off
        )
