#
# Test for the operator class
#
import numpy as np
import pytest

import pybamm
from tests import (
    assert_constant_matrix_factors,
    get_cylindrical_mesh_for_testing,
    get_mesh_for_testing,
    get_p2d_mesh_for_testing,
)


class TestFiniteVolumeConvergence:
    def test_grad_div_broadcast(self):
        # create mesh and discretisation
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        mesh = get_mesh_for_testing()
        disc = pybamm.Discretisation(mesh, spatial_methods)

        a = pybamm.PrimaryBroadcast(1, "negative electrode")
        grad_a = disc.process_symbol(pybamm.grad(a))
        np.testing.assert_array_equal(grad_a.evaluate(), 0)

        a_edge = pybamm.PrimaryBroadcastToEdges(1, "negative electrode")
        div_a = disc.process_symbol(pybamm.div(a_edge))
        np.testing.assert_array_equal(div_a.evaluate(), 0)

        div_grad_a = disc.process_symbol(pybamm.div(pybamm.grad(a)))
        np.testing.assert_array_equal(div_grad_a.evaluate(), 0)

    def test_cartesian_spherical_grad_convergence(self):
        # note that grad function is the same for cartesian and spherical
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        whole_cell = ["negative electrode", "separator", "positive electrode"]

        # Define variable
        var = pybamm.Variable("var", domain=whole_cell)
        grad_eqn = pybamm.grad(var)
        boundary_conditions = {
            var: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(np.sin(1) ** 2), "Dirichlet"),
            }
        }

        # Function for convergence testing
        def get_error(n):
            # create mesh and discretisation
            mesh = get_mesh_for_testing(n)
            disc = pybamm.Discretisation(mesh, spatial_methods)
            disc.bcs = boundary_conditions
            disc.set_variable_slices([var])

            # Define exact solutions
            submesh = mesh[whole_cell]
            x = submesh.nodes
            y = np.sin(x) ** 2
            # var = sin(x)**2 --> dvardx = 2*sin(x)*cos(x)
            x_edge = submesh.edges
            grad_exact = 2 * np.sin(x_edge) * np.cos(x_edge)

            # Discretise and evaluate
            grad_eqn_disc = disc.process_symbol(grad_eqn)
            grad_approx = grad_eqn_disc.evaluate(y=y)

            # Return difference between approx and exact
            return grad_approx[:, 0] - grad_exact

        # Get errors
        ns = 100 * 2 ** np.arange(6)
        errs = {n: get_error(int(n)) for n in ns}
        # expect quadratic convergence at internal points
        errs_internal = np.array([np.linalg.norm(errs[n][1:-1], np.inf) for n in ns])
        rates = np.log2(errs_internal[:-1] / errs_internal[1:])
        np.testing.assert_array_less(1.99 * np.ones_like(rates), rates)
        # expect linear convergence at the boundaries
        for idx in [0, -1]:
            err_boundary = np.array([errs[n][idx] for n in ns])
            rates = np.log2(err_boundary[:-1] / err_boundary[1:])
            np.testing.assert_array_less(0.98 * np.ones_like(rates), rates)

    def test_cartesian_div_convergence(self):
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}

        # Function for convergence testing
        def get_error(n):
            # create mesh and discretisation
            mesh = get_mesh_for_testing(n)
            disc = pybamm.Discretisation(mesh, spatial_methods)
            submesh = mesh[whole_cell]
            x = submesh.nodes
            x_edge = pybamm.standard_spatial_vars.x_edge

            # Define flux and eqn
            N = x_edge**2 * pybamm.cos(x_edge)
            div_eqn = pybamm.div(N)
            # Define exact solutions
            # N = x**2 * cos(x) --> dNdx = x*(2cos(x) - xsin(x))
            div_exact = x * (2 * np.cos(x) - x * np.sin(x))

            # Discretise and evaluate
            div_eqn_disc = disc.process_symbol(div_eqn)
            div_approx = div_eqn_disc.evaluate()

            # Return difference between approx and exact
            return div_approx[:, 0] - div_exact

        # Get errors
        ns = 10 * 2 ** np.arange(1, 6)
        errs = {n: get_error(int(n)) for n in ns}
        # expect quadratic convergence everywhere
        err_norm = np.array([np.linalg.norm(errs[n], np.inf) for n in ns])
        rates = np.log2(err_norm[:-1] / err_norm[1:])
        np.testing.assert_array_less(1.99 * np.ones_like(rates), rates)

    def test_cylindrical_div_convergence_quadratic(self):
        # N = sin(r) --> div(N) = sin(r)/r + cos(r)
        spatial_methods = {"current collector": pybamm.FiniteVolume()}

        # Function for convergence testing
        def get_error(n):
            # create mesh and discretisation (single particle)
            mesh = get_cylindrical_mesh_for_testing(rcellpts=n)
            disc = pybamm.Discretisation(mesh, spatial_methods)
            submesh = mesh["current collector"]
            r = submesh.nodes
            r_edge = pybamm.SpatialVariableEdge("r", domain=["current collector"])

            # Define flux and eqn
            N = pybamm.sin(r_edge)
            div_eqn = pybamm.div(N)
            # Define exact solutions
            div_exact = np.sin(r) / r + np.cos(r)

            # Discretise and evaluate
            div_eqn_disc = disc.process_symbol(div_eqn)
            div_approx = div_eqn_disc.evaluate()

            # Return difference between approx and exact
            return div_approx[:, 0] - div_exact

        # Get errors
        ns = 10 * 2 ** np.arange(1, 7)
        errs = {n: get_error(int(n)) for n in ns}
        # expect quadratic convergence everywhere
        err_norm = np.array([np.linalg.norm(errs[n], np.inf) for n in ns])
        rates = np.log2(err_norm[:-1] / err_norm[1:])
        np.testing.assert_array_less(1.99 * np.ones_like(rates), rates)

    def test_spherical_div_convergence_quadratic(self):
        # N = sin(r) --> div(N) = 2*sin(r)/r + cos(r)
        spatial_methods = {"negative particle": pybamm.FiniteVolume()}

        # Function for convergence testing
        def get_error(n):
            # create mesh and discretisation (single particle)
            mesh = get_mesh_for_testing(rpts=n)
            disc = pybamm.Discretisation(mesh, spatial_methods)
            submesh = mesh["negative particle"]
            r = submesh.nodes
            r_edge = pybamm.SpatialVariableEdge("r_n", domain=["negative particle"])

            # Define flux and eqn
            N = pybamm.sin(r_edge)
            div_eqn = pybamm.div(N)
            # Define exact solutions
            div_exact = 2 / r * np.sin(r) + np.cos(r)

            # Discretise and evaluate
            div_eqn_disc = disc.process_symbol(div_eqn)
            div_approx = div_eqn_disc.evaluate()

            # Return difference between approx and exact
            return div_approx[:, 0] - div_exact

        # Get errors
        ns = 10 * 2 ** np.arange(1, 7)
        errs = {n: get_error(int(n)) for n in ns}
        # expect quadratic convergence everywhere
        err_norm = np.array([np.linalg.norm(errs[n], np.inf) for n in ns])
        rates = np.log2(err_norm[:-1] / err_norm[1:])
        np.testing.assert_array_less(1.99 * np.ones_like(rates), rates)

    def test_spherical_div_convergence_linear(self):
        # N = r*sin(r) --> div(N) = 3*sin(r) + r*cos(r)
        spatial_methods = {"negative particle": pybamm.FiniteVolume()}

        # Function for convergence testing
        def get_error(n):
            # create mesh and discretisation (single particle)
            mesh = get_mesh_for_testing(rpts=n)
            disc = pybamm.Discretisation(mesh, spatial_methods)
            submesh = mesh["negative particle"]
            r = submesh.nodes
            r_edge = pybamm.SpatialVariableEdge("r_n", domain=["negative particle"])

            # Define flux and eqn
            N = r_edge * pybamm.sin(r_edge)
            div_eqn = pybamm.div(N)
            # Define exact solutions
            div_exact = 3 * np.sin(r) + r * np.cos(r)

            # Discretise and evaluate
            div_eqn_disc = disc.process_symbol(div_eqn)
            div_approx = div_eqn_disc.evaluate()

            # Return difference between approx and exact
            return div_approx[:, 0] - div_exact

        # Get errors
        ns = 10 * 2 ** np.arange(6)
        errs = {n: get_error(int(n)) for n in ns}
        # expect linear convergence everywhere
        err_norm = np.array([np.linalg.norm(errs[n], np.inf) for n in ns])
        rates = np.log2(err_norm[:-1] / err_norm[1:])
        np.testing.assert_array_less(0.99 * np.ones_like(rates), rates)

    def test_p2d_spherical_convergence_quadratic(self):
        # test div( r**2 * sin(r) ) == 2/r*sin(r) + cos(r)
        spatial_methods = {"negative particle": pybamm.FiniteVolume()}

        # Function for convergence testing
        def get_error(m):
            # create mesh and discretisation p2d, uniform in x
            mesh = get_p2d_mesh_for_testing(3, m)
            disc = pybamm.Discretisation(mesh, spatial_methods)
            submesh = mesh["negative particle"]
            r = submesh.nodes
            r_edge = pybamm.standard_spatial_vars.r_n_edge

            # Define flux and eqn
            N = pybamm.sin(r_edge)
            div_eqn = pybamm.div(N)
            # Define exact solutions
            # N = sin(r) --> div(N) = 1/r2 * d/dr(r2*N) = 2/r*sin(r) + cos(r)
            div_exact = 2 / r * np.sin(r) + np.cos(r)
            div_exact = np.kron(np.ones(mesh["negative electrode"].npts), div_exact)

            # Discretise and evaluate
            div_eqn_disc = disc.process_symbol(div_eqn)
            div_approx = div_eqn_disc.evaluate()

            return div_approx[:, 0] - div_exact

        # Get errors
        ns = 10 * 2 ** np.arange(1, 7)
        errs = {n: get_error(int(n)) for n in ns}
        # expect quadratic convergence everywhere
        err_norm = np.array([np.linalg.norm(errs[n], np.inf) for n in ns])
        rates = np.log2(err_norm[:-1] / err_norm[1:])
        np.testing.assert_array_less(1.99 * np.ones_like(rates), rates)

    def test_p2d_with_x_dep_bcs_spherical_convergence(self):
        # test div_r( (r**2 * sin(r)) * x ) == (2*sin(r)/r + cos(r)) * x
        spatial_methods = {
            "negative particle": pybamm.FiniteVolume(),
            "negative electrode": pybamm.FiniteVolume(),
        }

        # Function for convergence testing
        def get_error(m):
            # create mesh and discretisation p2d, x-dependent
            mesh = get_p2d_mesh_for_testing(6, m)
            disc = pybamm.Discretisation(mesh, spatial_methods)
            submesh_r = mesh["negative particle"]
            r = submesh_r.nodes
            r_edge = pybamm.standard_spatial_vars.r_n_edge
            x = pybamm.standard_spatial_vars.x_n

            # Define flux and eqn
            N = pybamm.PrimaryBroadcast(x, "negative particle") * pybamm.sin(r_edge)
            div_eqn = pybamm.div(N)
            # Define exact solutions
            # N = r**2*sin(r) --> div(N) = 2*sin(r)/r + cos(r)
            div_exact = 2 / r * np.sin(r) + np.cos(r)
            div_exact = np.kron(mesh["negative electrode"].nodes, div_exact)

            # Discretise and evaluate
            div_eqn_disc = disc.process_symbol(div_eqn)
            div_approx = div_eqn_disc.evaluate()

            return div_approx[:, 0] - div_exact

        # Get errors
        ns = 10 * 2 ** np.arange(1, 7)
        errs = {n: get_error(int(n)) for n in ns}
        # expect quadratic convergence everywhere
        err_norm = np.array([np.linalg.norm(errs[n], np.inf) for n in ns])
        rates = np.log2(err_norm[:-1] / err_norm[1:])
        np.testing.assert_array_less(1.99 * np.ones_like(rates), rates)


def solve_laplace_equation(coord_sys="cartesian"):
    model = pybamm.BaseModel()
    r = pybamm.SpatialVariable("r", domain="domain", coord_sys=coord_sys)
    u = pybamm.Variable("u", domain="domain")
    del_u = pybamm.div(pybamm.grad(u))
    model.boundary_conditions = {
        u: {
            "left": (pybamm.Scalar(0), "Dirichlet"),
            "right": (pybamm.Scalar(1), "Dirichlet"),
        }
    }
    model.algebraic = {u: del_u}
    model.initial_conditions = {u: pybamm.Scalar(0)}
    model.variables = {"u": u, "r": r}
    geometry = {"domain": {r: {"min": pybamm.Scalar(1), "max": pybamm.Scalar(2)}}}
    submesh_types = {"domain": pybamm.Uniform1DSubMesh}
    var_pts = {r: 500}
    mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
    spatial_methods = {"domain": pybamm.FiniteVolume()}
    disc = pybamm.Discretisation(mesh, spatial_methods)
    disc.process_model(model)
    solver = pybamm.NonlinearSolver()
    return solver.solve(model)


class TestFiniteVolumeLaplacian:
    def test_laplacian_cartesian(self):
        solution = solve_laplace_equation(coord_sys="cartesian")
        np.testing.assert_allclose(
            solution["u"].entries,
            solution["r"].entries - 1,
            rtol=1e-11,
            atol=1e-10,
        )

    def test_laplacian_cylindrical(self):
        solution = solve_laplace_equation(coord_sys="cylindrical polar")
        np.testing.assert_allclose(
            solution["u"].entries,
            np.log(solution["r"].entries) / np.log(2),
            rtol=1e-6,
            atol=1e-5,
        )

    def test_laplacian_spherical(self):
        solution = solve_laplace_equation(coord_sys="spherical polar")
        np.testing.assert_allclose(
            solution["u"].entries,
            2 - 2 / solution["r"].entries,
            rtol=1e-6,
            atol=1e-5,
        )


def solve_advection_equation(
    direction="upwind", source=1, bc=0, n_points=1000, t_end=1
):
    model = pybamm.BaseModel()
    x = pybamm.SpatialVariable("x", domain="domain", coord_sys="cartesian")
    u = pybamm.Variable("u", domain="domain")
    if direction == "upwind":
        bc_side = "left"
        y = x
        v = pybamm.PrimaryBroadcastToEdges(1, ["domain"])
        rhs = -pybamm.div(pybamm.upwind(u) * v) + source
    elif direction == "downwind":
        bc_side = "right"
        y = 1 - x
        v = pybamm.PrimaryBroadcastToEdges(-1, ["domain"])
        rhs = -pybamm.div(pybamm.downwind(u) * v) + source

    u_an = (bc + source * y) - (bc + source * (y - pybamm.t)) * ((y - pybamm.t) > 0)
    model.boundary_conditions = {
        u: {
            bc_side: (pybamm.Scalar(bc), "Dirichlet"),
        }
    }
    model.rhs = {u: rhs}
    model.initial_conditions = {u: pybamm.Scalar(0)}
    model.variables = {"u": u, "x": x, "analytical": u_an}
    geometry = {"domain": {x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}}
    submesh_types = {"domain": pybamm.Uniform1DSubMesh}
    var_pts = {x: n_points}
    mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
    spatial_methods = {"domain": pybamm.FiniteVolume()}
    disc = pybamm.Discretisation(mesh, spatial_methods)
    disc.process_model(model)
    solver = pybamm.IDAKLUSolver()
    t_eval = [0, t_end]
    t_interp = t_eval
    return solver.solve(model, t_eval, t_interp=t_interp)


class TestUpwindDownwind:
    def test_upwind(self):
        solution = solve_advection_equation("upwind")
        np.testing.assert_allclose(
            solution["u"].entries,
            solution["analytical"].entries,
            rtol=1e-3,
            atol=1e-1,
        )

    def test_downwind(self):
        solution = solve_advection_equation("downwind")
        np.testing.assert_allclose(
            solution["u"].entries,
            solution["analytical"].entries,
            rtol=1e-3,
            atol=1e-1,
        )

    @pytest.mark.parametrize("direction", ["upwind", "downwind"])
    def test_steady_state_is_exact(self, direction):
        # With the inflow face at the Dirichlet value, each steady cell value equals
        # the exact solution at that cell's downstream face, on any mesh
        n_points, source, bc = 10, 1, 2
        solution = solve_advection_equation(
            direction, source=source, bc=bc, n_points=n_points, t_end=50
        )
        nodes = (np.arange(n_points) + 0.5) / n_points
        if direction == "upwind":
            faces = nodes + 0.5 / n_points
        else:
            faces = 1 - nodes + 0.5 / n_points
        np.testing.assert_allclose(
            solution["u"](t=50, x=nodes), bc + source * faces, rtol=1e-6, atol=1e-6
        )


class TestFiniteVolumeSymbolicMesh:
    @pytest.mark.parametrize(
        "model_class", [pybamm.lithium_ion.SPM, pybamm.lithium_ion.DFN]
    )
    def test_input_particle_radius(self, model_class):
        radii = {
            "Negative particle radius [m]": 5.86e-6,
            "Positive particle radius [m]": 5.22e-6,
        }

        def build(symbolic):
            model = model_class()
            parameter_values = pybamm.ParameterValues("Chen2020")
            particles = ["negative particle", "positive particle"]
            submesh_types = {
                **model.default_submesh_types,
                **dict.fromkeys(particles, pybamm.Uniform1DSubMesh),
            }
            spatial_methods = {
                **model.default_spatial_methods,
                **{domain: pybamm.FiniteVolume() for domain in particles},
            }
            if symbolic:
                parameter_values.update({name: "[input]" for name in radii})
                for domain in particles:
                    submesh_types[domain] = pybamm.SymbolicUniform1DSubMesh
            else:
                parameter_values.update(radii)
            simulation = pybamm.Simulation(
                model,
                parameter_values=parameter_values,
                submesh_types=submesh_types,
                spatial_methods=spatial_methods,
            )
            simulation.build()
            return simulation

        model = build(symbolic=True).built_model
        for expression in [
            *model.rhs.values(),
            *model.algebraic.values(),
            *model.initial_conditions.values(),
            *(model.get_processed_variable(name) for name in model.variable_names()),
        ]:
            assert_constant_matrix_factors(expression)

        # the Python evaluator and pybamm's Jacobian serve the "python" format
        evaluations = []
        for symbolic, inputs in [(True, radii), (False, {})]:
            model = build(symbolic).built_model
            model.convert_to_format = "python"
            pybamm.BaseSolver().set_up(model, inputs)
            y0 = model.y0
            evaluations.append(
                (
                    model.rhs_algebraic_eval(0, y0, inputs),
                    model.jac_rhs_algebraic_eval(0, y0, inputs).toarray(),
                )
            )
        for symbolic_value, numeric_value in zip(*evaluations, strict=True):
            np.testing.assert_allclose(
                symbolic_value, numeric_value, rtol=1e-10, atol=1e-10
            )

        t = np.linspace(0, 1800, 20)
        solution = build(symbolic=True).solve([0, 1800], inputs=radii)
        reference = build(symbolic=False).solve([0, 1800])
        for name in [
            "Voltage [V]",
            "Negative electrode volume-averaged concentration [mol.m-3]",
            "Positive electrode volume-averaged concentration [mol.m-3]",
        ]:
            np.testing.assert_allclose(
                solution[name](t), reference[name](t), rtol=1e-8, atol=0
            )


class TestFluxBoundaryConditions:
    @pytest.fixture
    def geometry(self):
        # define geometry
        return pybamm.Geometry(
            {"domain": {"x": {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}}
        )

    @pytest.fixture
    def simple_model(self):
        # parameter values (not physically based, for example only!)
        param = pybamm.ParameterValues(
            {
                "Diffusion coefficient": lambda t, x: (
                    1 + 0.001 * x + np.sin(4 * np.pi * t / 3600)
                ),
                "Initial value": 0.5,
                "Right boundary condition": lambda t: (
                    -(0.5 + 0.5 * np.sin(2 * np.pi * t / 600))
                ),
            }
        )

        model = pybamm.BaseModel()

        # model variables
        x = pybamm.SpatialVariable("x", domain=["domain"], coord_sys="cartesian")
        u = pybamm.Variable("u", domain="domain")

        # model parameters
        u0 = pybamm.Parameter("Initial value")
        # diffusion coefficient dependent on time and space
        d = pybamm.FunctionParameter(
            "Diffusion coefficient", {"Time [s]": pybamm.t, "x [m]": x}
        )
        # time dependent boundary flux
        rbc = pybamm.FunctionParameter(
            "Right boundary condition", {"Time [s]": pybamm.t}
        )

        # governing equations
        N = -d * pybamm.grad(u)  # flux
        dudt = -pybamm.div(N, no_simplification=True)
        model.rhs = {u: dudt}

        model.initial_conditions = {u: u0}

        d_surf = pybamm.surf(d)
        model.variables = {
            "u": u,
            "Flux": N,
            "Surface diffusion": d_surf,
        }

        # flux boundary conditions
        lbc = pybamm.Scalar(0)
        rbc = pybamm.FunctionParameter(
            "Right boundary condition", {"Time [s]": pybamm.t}
        )
        flux_bc = {
            u: {
                "left": (lbc, "Neumann"),
                "right": (rbc, ("Flux", N)),
            }
        }

        neumann_bc = {
            u: {
                "left": (lbc, "Neumann"),
                "right": (-rbc / d_surf, "Neumann"),
            }
        }

        return model, neumann_bc, flux_bc, param

    @pytest.fixture
    def coupled_model(self):
        # parameter values (not physically based, for example only!)
        param = pybamm.ParameterValues(
            {
                "Initial value u": 0.3,
                "Initial value v": 0.7,
                "u-v exchange rate [s-1]": 1e-3,
                "Diffusion coefficient 1": lambda t, x: (
                    0.01 * (1 + 0.001 * x + 0.5 * np.sin(4 * np.pi * t / 3600))
                ),
                "Diffusion coefficient 2": lambda t, x: (
                    0.01 * (1 - 0.001 * x + 0.5 * np.sin(4 * np.pi * t / 3600))
                ),
                "Right boundary condition": lambda t: (
                    -(0.02 + 0.02 * np.sin(2 * np.pi * t / 600))
                ),
            }
        )
        model = pybamm.BaseModel()

        # model variables
        x = pybamm.SpatialVariable("x", domain=["domain"], coord_sys="cartesian")
        u = pybamm.Variable("u", domain="domain")
        v = pybamm.Variable("v", domain="domain")

        # model parameters
        u0 = pybamm.Parameter("Initial value u")
        v0 = pybamm.Parameter("Initial value v")
        exchange_rate = pybamm.Parameter("u-v exchange rate [s-1]")
        # diffusion coefficient dependent on time and space
        d1 = pybamm.FunctionParameter(
            "Diffusion coefficient 1", {"Time [s]": pybamm.t, "x [m]": x}
        )
        # time dependent boundary flux
        rbc = pybamm.FunctionParameter(
            "Right boundary condition", {"Time [s]": pybamm.t}
        )
        d2 = pybamm.FunctionParameter(
            "Diffusion coefficient 2", {"Time [s]": pybamm.t, "x [m]": x}
        )

        # governing equations
        N1 = -d1 * pybamm.grad(u)  # flux
        N2 = -d2 * pybamm.grad(v)  # flux
        dudt = (
            -pybamm.div(N1, no_simplification=True)
            - exchange_rate * u
            + exchange_rate * v
        )
        dvdt = (
            -pybamm.div(N2, no_simplification=True)
            - exchange_rate * v
            + exchange_rate * u
        )
        model.rhs = {u: dudt, v: dvdt}

        model.initial_conditions = {u: u0, v: v0}

        d_surf1 = pybamm.surf(d1)
        d_surf2 = pybamm.surf(d2)
        model.variables = {
            "u": u,
            "v": v,
            "Flux 1": N1,
            "Flux 2": N2,
            "Surface diffusion 1": d_surf1,
            "Surface diffusion 2": d_surf2,
        }

        # flux boundary conditions
        lbc = pybamm.Scalar(0)
        rbc = pybamm.FunctionParameter(
            "Right boundary condition", {"Time [s]": pybamm.t}
        )
        flux_bc = {
            u: {
                "left": (lbc, "Neumann"),
                "right": (rbc, ("Flux", N1)),
            },
            v: {
                "left": (lbc, "Neumann"),
                "right": (0.2 * rbc, ("Flux", N2)),
            },
        }

        neumann_bc = {
            u: {
                "left": (lbc, "Neumann"),
                "right": (-rbc / d_surf1, "Neumann"),
            },
            v: {
                "left": (lbc, "Neumann"),
                "right": (-0.2 * rbc / d_surf2, "Neumann"),
            },
        }

        return model, neumann_bc, flux_bc, param

    def test_flux_boundary_conditions(self, geometry, simple_model, coupled_model):
        # solve the same problem with flux and neumann boundary conditions
        # and check that the solutions are the same
        from copy import deepcopy

        # Apply both neumann and flux boundary conditions to the simple model
        model, neumann_bc, flux_bc, param = simple_model
        models = [model, deepcopy(model)]
        models[0].boundary_conditions = neumann_bc
        models[1].boundary_conditions = flux_bc
        params = [param, param]

        # Apply both neumann and flux boundary conditions to the coupled model
        model, neumann_bc, flux_bc, param = coupled_model
        models += [model, deepcopy(model)]
        models[2].boundary_conditions = neumann_bc
        models[3].boundary_conditions = flux_bc
        params += [param, param]

        u_sols = []
        sols = []
        for model, param in zip(models, params, strict=True):
            # process and discretise the model
            param.process_model(model)
            param.process_geometry(geometry)

            submesh_types = {"domain": pybamm.Uniform1DSubMesh}
            var_pts = {"x": 20}
            mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

            spatial_methods = {"domain": pybamm.FiniteVolume()}
            disc = pybamm.Discretisation(mesh, spatial_methods)
            disc.process_model(model)

            solver = pybamm.ScipySolver()
            t = np.linspace(0, 3600, 600)
            solution = solver.solve(model, t)
            sols.append(solution)

        u_sols = [sol["u"] for sol in sols]
        assert np.allclose(u_sols[0](sols[0].t), u_sols[1](sols[1].t), atol=1e-14)

        v_sols = [sol["v"] for sol in sols[2:]]
        assert np.allclose(v_sols[0](sols[2].t), v_sols[1](sols[3].t), atol=1e-14)
