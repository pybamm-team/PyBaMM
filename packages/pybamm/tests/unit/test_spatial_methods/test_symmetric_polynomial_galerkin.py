#
# Tests for the symmetric polynomial Galerkin spatial method
#

import numpy as np
import pytest

import pybamm

RADIUS = 2.0
ELECTRODE_POINTS = 3


def get_discretisation(npts=6):
    r = pybamm.SpatialVariable(
        "r_n",
        domain=["negative particle"],
        auxiliary_domains={"secondary": "negative electrode"},
        coord_sys="spherical polar",
    )
    x = pybamm.SpatialVariable("x_n", domain=["negative electrode"])
    geometry = {
        "negative particle": {r: {"min": 0, "max": RADIUS}},
        "negative electrode": {x: {"min": 0, "max": 1}},
    }
    submesh_types = {
        "negative particle": pybamm.SymmetricPolynomialGalerkin1DSubMesh,
        "negative electrode": pybamm.Uniform1DSubMesh,
    }
    mesh = pybamm.Mesh(geometry, submesh_types, {r: npts, x: ELECTRODE_POINTS})
    spatial_methods = {
        "negative particle": pybamm.SymmetricPolynomialGalerkin(),
        "negative electrode": pybamm.FiniteVolume(),
    }
    return pybamm.Discretisation(mesh, spatial_methods), mesh


def get_variable():
    return pybamm.Variable(
        "c",
        domain=["negative particle"],
        auxiliary_domains={"secondary": "negative electrode"},
    )


def evaluate(disc, symbol, c, y):
    disc.set_variable_slices([c])
    return disc.process_symbol(symbol).evaluate(None, y).flatten()


class TestSymmetricPolynomialGalerkin:
    def test_citation(self):
        pybamm.citations._reset()
        pybamm.SymmetricPolynomialGalerkin()
        assert "Thiagarajan2023" in pybamm.citations._papers_to_cite

    @pytest.mark.parametrize("npts", [2, 4, 6])
    def test_polynomials_are_exact(self, npts):
        disc, mesh = get_discretisation(npts)
        submesh = mesh["negative particle"]
        c = get_variable()
        for k in range(1, npts):
            y = np.tile(submesh.nodes ** (2 * k), ELECTRODE_POINTS)
            surface_slope = 2 * k * RADIUS ** (2 * k - 1)
            disc.bcs = {
                c: {
                    "left": (pybamm.Scalar(0), "Neumann"),
                    "right": (pybamm.Scalar(surface_slope), "Neumann"),
                }
            }
            laplacian = 2 * k * (2 * k + 1) * submesh.nodes ** (2 * k - 2)
            np.testing.assert_allclose(
                evaluate(disc, pybamm.div(pybamm.grad(c)), c, y),
                np.tile(laplacian, ELECTRODE_POINTS),
                rtol=1e-9,
                atol=1e-9 * laplacian.max(),
            )
            np.testing.assert_allclose(
                evaluate(disc, pybamm.laplacian(c), c, y),
                np.tile(laplacian, ELECTRODE_POINTS),
                rtol=1e-9,
                atol=1e-9 * laplacian.max(),
            )
            r = pybamm.SpatialVariable("r_n", domains=c.domains)
            volume_integral = 4 * np.pi * RADIUS ** (2 * k + 3) / (2 * k + 3)
            np.testing.assert_allclose(
                evaluate(disc, pybamm.Integral(c, r), c, y), volume_integral, rtol=1e-12
            )
            np.testing.assert_allclose(
                evaluate(disc, pybamm.surf(c), c, y), RADIUS ** (2 * k), rtol=1e-12
            )
            np.testing.assert_allclose(
                evaluate(disc, pybamm.boundary_value(c, "left"), c, y),
                0,
                # rounding scales with the polynomial's largest value, at the surface
                atol=1e-12 * RADIUS ** (2 * k),
            )

    def test_surface_value_reads_only_the_surface_node(self):
        disc, mesh = get_discretisation()
        c = get_variable()
        npts = mesh["negative particle"].npts
        disc.set_variable_slices([c])
        surface = disc.process_symbol(pybamm.surf(c))
        jacobian = surface.evaluate(y=np.eye(npts * ELECTRODE_POINTS))
        np.testing.assert_array_equal(
            jacobian, np.kron(np.eye(ELECTRODE_POINTS), np.eye(npts)[-1])
        )

    def test_mass_is_conserved(self):
        disc, mesh = get_discretisation()
        c = get_variable()
        surface_flux = 0.3
        disc.bcs = {
            c: {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(surface_flux), "Neumann"),
            }
        }
        r = pybamm.SpatialVariable("r_n", domains=c.domains)
        flux_in = pybamm.Integral(pybamm.div(pybamm.exp(c) * pybamm.grad(c)), r)
        y = np.random.default_rng(0).uniform(size=mesh["negative particle"].npts * 3)
        np.testing.assert_allclose(
            evaluate(disc, flux_in, c, y),
            4 * np.pi * RADIUS**2 * surface_flux * np.exp(y.reshape(3, -1)[:, -1]),
            rtol=1e-12,
        )

    @pytest.mark.parametrize(
        "surface_flux",
        [
            pybamm.Scalar(0),
            pybamm.Scalar(0.3),
            pybamm.Vector([0.3, 0, -0.2], domain="negative electrode"),
        ],
    )
    def test_flux_condition(self, surface_flux):
        disc, mesh = get_discretisation()
        c = get_variable()
        flux = -pybamm.exp(c) * pybamm.grad(c)
        divergence = pybamm.div(flux, no_simplification=True)
        r = pybamm.SpatialVariable("r_n", domains=c.domains)
        y = np.random.default_rng(0).uniform(size=mesh["negative particle"].npts * 3)
        zero = pybamm.Scalar(0)

        disc.bcs = {
            c: {"left": (zero, "Neumann"), "right": (surface_flux, ("Flux", flux))}
        }
        np.testing.assert_allclose(
            evaluate(disc, pybamm.Integral(divergence, r), c, y),
            4 * np.pi * RADIUS**2 * np.ravel(surface_flux.evaluate() * np.ones((3, 1))),
            rtol=1e-12,
            atol=1e-11,
        )
        with_flux = evaluate(disc, divergence, c, y)

        # the same condition written for the gradient
        c_surf = pybamm.StateVector(
            *[slice(i, i + 1) for i in range(5, 18, 6)], domain="negative electrode"
        )
        gradient = -surface_flux / pybamm.exp(c_surf)
        disc = get_discretisation()[0]
        disc.bcs = {c: {"left": (zero, "Neumann"), "right": (gradient, "Neumann")}}
        np.testing.assert_allclose(
            with_flux, evaluate(disc, divergence, c, y), rtol=1e-10, atol=1e-10
        )

    def test_flux_condition_only_changes_its_own_flux(self):
        disc, mesh = get_discretisation()
        c = get_variable()
        flux = -pybamm.exp(c) * pybamm.grad(c)
        other = pybamm.div(-pybamm.grad(c), no_simplification=True)
        y = np.random.default_rng(0).uniform(size=mesh["negative particle"].npts * 3)
        without_condition = evaluate(disc, other, c, y)
        disc = get_discretisation()[0]
        disc.bcs = {c: {"right": (pybamm.Scalar(5), ("Flux", flux))}}
        np.testing.assert_array_equal(evaluate(disc, other, c, y), without_condition)

    def test_model_with_flux_conditions(self):
        # models can use the same conditions as with FiniteVolume
        c = pybamm.Variable("c", domain="negative particle")
        r = pybamm.SpatialVariable(
            "r_n", domain="negative particle", coord_sys="spherical polar"
        )
        flux = -(1 + c**2) * pybamm.grad(c)
        surface_flux = pybamm.InputParameter("J")
        model = pybamm.BaseModel()
        model.rhs = {c: -pybamm.div(flux, no_simplification=True)}
        model.boundary_conditions = {
            c: {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (surface_flux, ("Flux", flux)),
            }
        }
        model.initial_conditions = {c: pybamm.Scalar(1)}
        model.variables = {
            "Amount": pybamm.Integral(c, r),
            "Surface value": pybamm.surf(c),
        }
        t = np.linspace(0, 1, 5)
        solutions = []
        for method, submesh, npts in [
            (
                pybamm.SymmetricPolynomialGalerkin(),
                pybamm.SymmetricPolynomialGalerkin1DSubMesh,
                6,
            ),
            (pybamm.FiniteVolume(), pybamm.Uniform1DSubMesh, 200),
        ]:
            mesh = pybamm.Mesh(
                {"negative particle": {r: {"min": 0, "max": 1}}},
                {"negative particle": submesh},
                {r: npts},
            )
            disc = pybamm.Discretisation(mesh, {"negative particle": method})
            solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-8)
            discretised = disc.process_model(model, inplace=False)
            solutions.append(solver.solve(discretised, t, inputs={"J": 0.02}))
        galerkin, finite_volume = solutions
        amount = galerkin["Amount"](t)
        np.testing.assert_allclose(amount, 4 / 3 * np.pi - 4 * np.pi * 0.02 * t)
        np.testing.assert_allclose(
            galerkin["Surface value"](t), finite_volume["Surface value"](t), rtol=1e-5
        )

    def test_functions_of_the_state_are_evaluated_at_the_edges(self):
        disc, mesh = get_discretisation()
        submesh = mesh["negative particle"]
        c = get_variable()
        disc.bcs = {
            c: {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(2 * RADIUS), "Neumann"),
            }
        }
        y = np.tile(submesh.nodes**2, ELECTRODE_POINTS)
        flux = pybamm.exp(-c) * pybamm.grad(c)
        edges = submesh.edges
        np.testing.assert_allclose(
            evaluate(disc, flux, c, y),
            np.tile(np.exp(-(edges**2)) * 2 * edges, ELECTRODE_POINTS),
            rtol=1e-12,
        )

    def test_dirichlet_and_missing_surface_conditions(self):
        disc, mesh = get_discretisation()
        submesh = mesh["negative particle"]
        c = get_variable()
        y = np.tile(submesh.nodes**2, ELECTRODE_POINTS)
        expected = np.tile(2 * submesh.edges, ELECTRODE_POINTS)

        np.testing.assert_allclose(evaluate(disc, pybamm.grad(c), c, y), expected)

        # a Dirichlet value replaces the surface value of the polynomial
        y_wrong_surface = y.copy()
        y_wrong_surface[submesh.npts - 1 :: submesh.npts] = 7
        disc.bcs = {c: {"right": (pybamm.Scalar(RADIUS**2), "Dirichlet")}}
        np.testing.assert_allclose(
            evaluate(disc, pybamm.grad(c), c, y_wrong_surface), expected
        )

    def test_inner_product_of_edge_quantities(self):
        disc, mesh = get_discretisation()
        submesh = mesh["negative particle"]
        c = get_variable()
        disc.bcs = {
            c: {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(2 * RADIUS), "Neumann"),
            }
        }
        y = np.tile(submesh.nodes**2, ELECTRODE_POINTS)
        r = pybamm.SpatialVariable("r_n", domains=c.domains)
        squared = pybamm.inner(pybamm.grad(c), pybamm.grad(c))
        # |grad r^2|^2 = 4 r^2 is in the polynomial space, so the projection is exact
        np.testing.assert_allclose(
            evaluate(disc, squared, c, y),
            np.tile(4 * submesh.nodes**2, ELECTRODE_POINTS),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            evaluate(disc, pybamm.Integral(squared, r), c, y),
            16 * np.pi * RADIUS**5 / 5,
            rtol=1e-12,
        )

    def test_integral_of_edge_quantity(self):
        disc, mesh = get_discretisation()
        submesh = mesh["negative particle"]
        c = get_variable()
        disc.bcs = {
            c: {
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(2 * RADIUS), "Neumann"),
            }
        }
        y = np.tile(submesh.nodes**2, ELECTRODE_POINTS)
        r = pybamm.SpatialVariable("r_n", domains=c.domains)
        # the rule on the edges is exact for polynomials in r^2
        np.testing.assert_allclose(
            evaluate(disc, pybamm.Integral(pybamm.grad(c) ** 2, r), c, y),
            16 * np.pi * RADIUS**5 / 5,
            rtol=1e-12,
        )

    def test_broadcast_to_edges(self):
        disc, mesh = get_discretisation()
        n_edges = mesh["negative particle"].edges.size
        broadcast = pybamm.PrimaryBroadcastToEdges(
            pybamm.Scalar(2), "negative particle"
        )
        assert disc.process_symbol(broadcast).shape == (n_edges, 1)
        broadcast = pybamm.FullBroadcastToEdges(
            pybamm.Scalar(2),
            ["negative particle"],
            {"secondary": "negative electrode"},
        )
        assert disc.process_symbol(broadcast).shape == (
            n_edges * ELECTRODE_POINTS,
            1,
        )

    def test_exceptions(self):
        disc, _ = get_discretisation()
        c = get_variable()
        disc.set_variable_slices([c])
        r = pybamm.SpatialVariable("r_n", domains=c.domains)

        disc.bcs = {c: {"left": (pybamm.Scalar(1), "Neumann")}}
        with pytest.raises(pybamm.ModelError, match="zero flux at r = 0"):
            disc.process_symbol(pybamm.grad(c))
        disc.bcs = {c: {"left": (pybamm.Scalar(0), "Dirichlet")}}
        with pytest.raises(pybamm.ModelError, match="zero flux at r = 0"):
            disc.process_symbol(pybamm.grad(c))
        flux = ("Flux", -pybamm.grad(c))
        disc.bcs = {c: {"left": (pybamm.Scalar(1), flux)}}
        with pytest.raises(pybamm.ModelError, match="zero flux at r = 0"):
            disc.process_symbol(pybamm.grad(c))
        disc.bcs = {c: {"right": (pybamm.Scalar(0), "Robin")}}
        with pytest.raises(pybamm.ModelError, match="Robin"):
            disc.process_symbol(pybamm.grad(c))

        disc.bcs = {}
        with pytest.raises(pybamm.DiscretisationError, match="boundary values"):
            disc.process_symbol(pybamm.BoundaryGradient(c, "right"))
        method = disc.spatial_methods["negative particle"]
        with pytest.raises(pybamm.DiscretisationError, match="particle radius"):
            method.integral(c, c, "secondary", [r])

        mesh = get_discretisation()[1]
        method = pybamm.SymmetricPolynomialGalerkin()
        method.build(mesh)
        with pytest.raises(pybamm.DiscretisationError, match="Uniform1DSubMesh"):
            method._operators("negative electrode")

        spatial_methods = {
            "negative particle": pybamm.FiniteVolume(),
            "negative electrode": pybamm.FiniteVolume(),
        }
        with pytest.raises(pybamm.DiscretisationError, match="Set submesh_types"):
            pybamm.Discretisation(mesh, spatial_methods)

    def test_operators_are_cached(self):
        disc, _ = get_discretisation()
        method = disc.spatial_methods["negative particle"]
        first = method._operators("negative particle")[1]
        assert (
            get_discretisation()[0]
            .spatial_methods["negative particle"]
            ._operators("negative particle")[1]
            is first
        )
        assert not first.divergence.flags.writeable

    def test_stock_model(self):
        model = pybamm.lithium_ion.SPM()
        particles = ["negative particle", "positive particle"]
        sim = pybamm.Simulation(
            model,
            var_pts={**model.default_var_pts, "r_n": 6, "r_p": 6},
            submesh_types={
                **model.default_submesh_types,
                **dict.fromkeys(particles, pybamm.SymmetricPolynomialGalerkin1DSubMesh),
            },
            spatial_methods={
                **model.default_spatial_methods,
                **{d: pybamm.SymmetricPolynomialGalerkin() for d in particles},
            },
        )
        t = np.linspace(0, 3600, 13)
        solution = sim.solve([0, 3600])
        lithium = solution["Total lithium in particles [mol]"](t)
        np.testing.assert_allclose(lithium, lithium[0], rtol=1e-10)
        flux = solution["X-averaged negative particle flux [mol.m-2.s-1]"]
        assert flux(t).shape[0] == sim.mesh["negative particle"].edges.size

    def test_solution_is_the_polynomial_in_r(self):
        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
        solution = sim.solve([0, 3600])
        submesh = sim.mesh["positive particle"]
        radius = submesh.nodes[-1]
        r = np.linspace(0, radius, 11)
        u = 2 * (r / radius) ** 2 - 1
        variable = solution["X-averaged positive particle concentration [mol.m-3]"]
        nodal = variable.entries[:, 10]
        coefficients = submesh.lagrange_series(submesh.npts - 1) @ nodal
        expected = np.polynomial.legendre.legval(u, coefficients)
        t = solution.t[10]
        np.testing.assert_allclose(variable(t=t, r=r), expected, rtol=1e-12)
        assert variable(t=t, r=radius / 2).shape == ()
        assert np.isnan(variable(t=t, r=1.1 * radius))
        np.testing.assert_array_equal(variable.first_dim_pts, submesh.plot_points)
        assert variable.first_dim_pts[[0, -1]].tolist() == [0, radius]

        name = "Positive particle concentration [mol.m-3]"
        concentration = solution[name]
        x = sim.mesh["positive electrode"].nodes
        values = concentration(t=t, r=r, x=x)
        assert values.shape == (r.size, x.size)
        np.testing.assert_allclose(values[:, 0], expected, rtol=1e-9)
        pybamm.QuickPlot(solution, [name]).plot(t)

    def test_spatial_variable_with_input_radius(self):
        domains = {"primary": "negative particle", "secondary": "negative electrode"}
        r = pybamm.SpatialVariable("r_n", domains=domains, coord_sys="spherical polar")
        x = pybamm.SpatialVariable("x_n", domain=["negative electrode"])
        geometry = {
            "negative particle": {r: {"min": 0, "max": pybamm.InputParameter("R")}},
            "negative electrode": {x: {"min": 0, "max": 1}},
        }
        submesh_types = {
            "negative particle": pybamm.SymmetricPolynomialGalerkin1DSubMesh,
            "negative electrode": pybamm.Uniform1DSubMesh,
        }
        mesh = pybamm.Mesh(geometry, submesh_types, {r: 6, x: ELECTRODE_POINTS})
        disc = pybamm.Discretisation(
            mesh,
            {
                "negative particle": pybamm.SymmetricPolynomialGalerkin(),
                "negative electrode": pybamm.FiniteVolume(),
            },
        )
        submesh = mesh["negative particle"]
        edge = pybamm.SpatialVariableEdge(
            "r_n", domains=domains, coord_sys="spherical polar"
        )
        for symbol, points in [(r, submesh.nodes), (edge, submesh.edges)]:
            values = disc.process_symbol(symbol).evaluate(inputs={"R": RADIUS})
            np.testing.assert_allclose(
                values.flatten(), np.tile(RADIUS * points, ELECTRODE_POINTS)
            )

    def test_input_particle_radius(self):
        name = "Negative particle radius [m]"
        t = np.linspace(0, 3600, 13)
        flux = "X-averaged negative particle flux [mol.m-2.s-1]"
        concentration = "X-averaged negative particle concentration [mol.m-3]"
        results = []
        for symbolic in [True, False]:
            parameter_values = pybamm.ParameterValues("Chen2020")
            radius = parameter_values[name]
            if symbolic:
                parameter_values.update({name: "[input]"})
            sim = pybamm.Simulation(
                pybamm.lithium_ion.SPMe(), parameter_values=parameter_values
            )
            solution = sim.solve([0, 3600], inputs={name: radius} if symbolic else {})
            r = np.array([0, radius / 2, radius])
            results.append(
                [
                    solution["Voltage [V]"](t),
                    solution[flux](t=1500, r=r),
                    solution[concentration](t=1500, r=r),
                    solution[concentration].first_dim_pts,
                ]
            )
            assert solution[flux](t=1500, r=0) == 0
        for symbolic, numeric in zip(*results, strict=True):
            np.testing.assert_allclose(symbolic, numeric, rtol=1e-10)

    @staticmethod
    def input_radius_submesh():
        r = pybamm.SpatialVariable(
            "r_n", domain=["negative particle"], coord_sys="spherical polar"
        )
        lims = {r: {"min": 0, "max": pybamm.InputParameter("R")}}
        return pybamm.SymmetricPolynomialGalerkin1DSubMesh(lims, {"r_n": 6})

    def test_edge_basis_is_the_flux_of_the_node_polynomial(self):
        submesh = self.input_radius_submesh().at_inputs({"R": RADIUS})
        r = np.linspace(0, RADIUS, 9)
        # the gradient of a polynomial in r^2 of the nodes' degree
        degree = submesh.npts - 1

        def gradient(points):
            return 2 * degree * points ** (2 * degree - 1) + 2 * points

        matrix = submesh.edge_basis.matrix(r)
        on_edges = gradient(submesh.edges)
        # the rounding of a sum weighted by a row of the matrix
        rounding = np.finfo(float).eps * np.abs(matrix).sum(1).max()
        np.testing.assert_allclose(
            matrix @ on_edges,
            gradient(r),
            rtol=0,
            atol=rounding * np.abs(on_edges).max(),
        )

    def test_basis_pickles_without_submesh(self):
        import pickle

        submesh = self.input_radius_submesh().at_inputs({"R": RADIUS})
        r = np.linspace(0, RADIUS, 5)
        for basis in [submesh.basis, submesh.edge_basis]:
            data = pickle.dumps(basis)
            assert b"SubMesh\n" not in data and b"d_edges" not in data
            np.testing.assert_array_equal(pickle.loads(data).matrix(r), basis.matrix(r))

    def test_input_radius_json_round_trip(self):
        submesh = self.input_radius_submesh()
        loaded = pybamm.SymmetricPolynomialGalerkin1DSubMesh._from_json(
            submesh.to_json()
        )
        assert loaded.length == submesh.length
        for name in ["edges", "nodes", "d_edges", "d_nodes"]:
            np.testing.assert_array_equal(
                getattr(loaded.at_inputs({"R": RADIUS}), name),
                getattr(submesh.at_inputs({"R": RADIUS}), name),
            )

    def test_radius_differing_between_input_sets(self):
        from types import SimpleNamespace

        from pybamm.solvers.base_processed_variable import BaseProcessedVariable

        submesh = self.input_radius_submesh()
        same = SimpleNamespace(all_inputs=[{"R": RADIUS}, {"R": RADIUS}])
        mesh = BaseProcessedVariable._mesh_at_inputs(same, submesh)
        np.testing.assert_array_equal(
            mesh.edges, submesh.at_inputs({"R": RADIUS}).edges
        )
        differing = SimpleNamespace(all_inputs=[{"R": RADIUS}, {"R": 2 * RADIUS}])
        with pytest.raises(ValueError, match="differ between the input sets"):
            BaseProcessedVariable._mesh_at_inputs(differing, submesh)

    def test_evaluate_through_checks_size(self):
        disc, _ = get_discretisation()
        method = disc.spatial_methods["negative particle"]
        matrix = pybamm.Matrix(np.ones((3, 4)))
        with pytest.raises(pybamm.DiscretisationError, match="has 5 entries"):
            method._evaluate_through(pybamm.Vector(np.ones(5)), matrix)
