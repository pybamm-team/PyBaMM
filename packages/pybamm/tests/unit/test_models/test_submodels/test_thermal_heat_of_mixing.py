#
# Tests for the heat-of-mixing OCP boundary conditions and discrete energy balance
#
import numpy as np
import pytest

import pybamm
from pybamm.models.submodels.thermal.base_thermal import BaseThermal

MODELS = [pybamm.lithium_ion.SPM, pybamm.lithium_ion.DFN, pybamm.lithium_ion.MPM]


def build(model_class):
    # the boundary conditions give the finite volume gradient of U_eq its edges
    model = model_class({"thermal": "lumped", "heat of mixing": "true"})
    particles = [d for d in model.default_spatial_methods if d.endswith("particle")]
    pybamm.Simulation(
        model,
        submesh_types={
            **model.default_submesh_types,
            **dict.fromkeys(particles, pybamm.Uniform1DSubMesh),
        },
        spatial_methods={
            **model.default_spatial_methods,
            **{domain: pybamm.FiniteVolume() for domain in particles},
        },
    ).build()


def register_bcs_on(key):
    def integrand(self, N_s, U_eq, U_surf):
        self._heat_of_mixing_bcs[key(U_eq)] = {
            "left": (pybamm.Scalar(0), "Neumann"),
            "right": (U_surf, "Dirichlet"),
        }
        return -N_s * pybamm.grad(U_eq)

    return integrand


@pytest.mark.parametrize("model_class", MODELS)
class TestHeatOfMixingOCPBoundaryConditions:
    def test_matching_key_builds(self, model_class):
        build(model_class)

    def test_structurally_equal_key_builds(self, model_class, monkeypatch):
        monkeypatch.setattr(
            BaseThermal,
            "_flux_form_mixing_integrand",
            register_bcs_on(lambda U_eq: U_eq.create_copy()),
        )
        build(model_class)

    def test_mismatched_key_raises(self, model_class, monkeypatch):
        monkeypatch.setattr(
            BaseThermal,
            "_flux_form_mixing_integrand",
            register_bcs_on(lambda U_eq: 2 * U_eq),
        )
        with pytest.raises(pybamm.ShapeError):
            build(model_class)

    def test_missing_bcs_raise(self, model_class, monkeypatch):
        monkeypatch.setattr(
            BaseThermal,
            "_flux_form_mixing_integrand",
            lambda self, N_s, U_eq, U_surf: -N_s * pybamm.grad(U_eq),
        )
        with pytest.raises(pybamm.ShapeError):
            build(model_class)


class TestHeatOfMixingDiscreteEnergyBalance:
    @pytest.mark.parametrize(
        "c_init, submesh_type, j_surf, expected_q0",
        [
            ([0.6, 0.5, 0.5], pybamm.Uniform1DSubMesh, 0.0, 1.0 / 300.0),
            ([0.6, 0.5, 0.4], pybamm.Uniform1DSubMesh, 0.2, None),
            (
                [0.7, 0.65, 0.55, 0.45, 0.3],
                pybamm.MeshGenerator(pybamm.Chebyshev1DSubMesh),
                -0.15,
                None,
            ),
            (
                [0.7, 0.65, 0.55, 0.45, 0.3],
                pybamm.MeshGenerator(pybamm.Exponential1DSubMesh, {"side": "right"}),
                0.1,
                None,
            ),
        ],
        ids=["3cell-closed", "3cell-driven", "chebyshev", "exponential"],
    )
    def test_particle_free_energy_balance(
        self, c_init, submesh_type, j_surf, expected_q0
    ):
        model = pybamm.BaseModel()
        r = pybamm.SpatialVariable("r", ["particle"], coord_sys="spherical polar")
        c = pybamm.Variable("c", domain=["particle"])
        N_s, U_eq, U_surf = -pybamm.grad(c), 1 - c, 1 - pybamm.surf(c)
        thermal = object.__new__(BaseThermal)
        thermal._heat_of_mixing_bcs = {}
        integrand = thermal._flux_form_mixing_integrand(N_s, U_eq, U_surf)
        q_mix = -pybamm.Integral(integrand, r) / (4 * np.pi)
        rhs = -pybamm.div(N_s)
        model.rhs = {c: rhs}
        model.initial_conditions = {c: pybamm.Vector(c_init, domain=["particle"])}
        bcs_c = {
            "left": (pybamm.Scalar(0), "Neumann"),
            "right": (pybamm.Scalar(-j_surf), "Neumann"),
        }
        model.boundary_conditions = {c: bcs_c, **thermal._heat_of_mixing_bcs}
        model.variables = {"c": c, "q_mix": q_mix, "U_surf": U_surf}
        lims = {"particle": {r: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}}
        mesh = pybamm.Mesh(lims, {"particle": submesh_type}, {r: len(c_init)})
        disc = pybamm.Discretisation(mesh, {"particle": pybamm.FiniteVolume()})
        disc.process_model(model)

        edges = mesh["particle"].edges
        v = (edges[1:] ** 3 - edges[:-1] ** 3) / 3.0
        y0 = model.concatenated_initial_conditions.evaluate()
        q_disc = disc.process_symbol(q_mix)
        q_val = float(q_disc.evaluate(0, y0).squeeze())
        rhs0 = disc.process_symbol(rhs).evaluate(0, y0).ravel()
        u_s0 = float(disc.process_symbol(U_surf).evaluate(0, y0).squeeze())
        q_bal = float(np.sum(v * (1.0 - y0.ravel()) * rhs0) + j_surf * u_s0)
        np.testing.assert_allclose(q_val, q_bal, rtol=1e-13, atol=1e-15)
        if expected_q0 is not None:
            np.testing.assert_allclose(q_val, expected_q0, rtol=1e-14, atol=1e-16)
            assert float(q_disc.evaluate(0, np.full_like(y0, 0.5)).squeeze()) == 0.0

        t_eval = np.linspace(0, 0.25, 1001)
        sol = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12).solve(model, t_eval)
        c_t = sol["c"].entries
        free_e = -np.sum(v[:, None] * (c_t - 0.5 * c_t**2), axis=0)
        surf_work = float(np.trapezoid(-j_surf * sol["U_surf"].entries, sol.t))
        q_int = float(np.trapezoid(sol["q_mix"].entries, sol.t))
        np.testing.assert_allclose(
            q_int, float(free_e[0] - free_e[-1]) - surf_work, rtol=1e-5
        )

    @pytest.mark.parametrize(
        "submesh_type",
        [
            pybamm.Uniform1DSubMesh,
            pybamm.MeshGenerator(pybamm.Exponential1DSubMesh, {"side": "right"}),
        ],
        ids=["uniform", "exponential"],
    )
    def test_coarse_finite_volume_spm_energy_balance(self, submesh_type):
        param = pybamm.ParameterValues("Chen2020")
        param.update(
            {
                "Negative electrode OCP [V]": lambda sto: 0.7 - 0.5 * sto,
                "Positive electrode OCP [V]": lambda sto: 4.2 - 0.8 * sto,
                "Negative electrode OCP entropic change [V.K-1]": 0,
                "Positive electrode OCP entropic change [V.K-1]": 0,
                "Negative particle diffusivity [m2.s-1]": 1e-15,
                "Positive particle diffusivity [m2.s-1]": 1e-15,
            }
        )
        opts = {
            "thermal": "isothermal",
            "calculate heat source for isothermal models": "true",
            "heat of mixing": "true",
        }
        model = pybamm.lithium_ion.SPM(opts)
        parts = ["negative particle", "positive particle"]
        submeshes = {
            **model.default_submesh_types,
            **dict.fromkeys(parts, submesh_type),
        }
        methods = {
            **model.default_spatial_methods,
            **{d: pybamm.FiniteVolume() for d in parts},
        }
        sim = pybamm.Simulation(
            model,
            parameter_values=param,
            submesh_types=submeshes,
            spatial_methods=methods,
            var_pts={"x_n": 10, "x_s": 10, "x_p": 10, "r_n": 5, "r_p": 5},
            solver=pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12),
        )
        sol = sim.solve([0, 1200])
        t = np.linspace(0, sol.t[-1], 2001)
        F = pybamm.constants.F.value
        area = param["Electrode width [m]"] * param["Electrode height [m]"]
        stored = 0.0
        for dom, a0, a1 in [("negative", 0.7, -0.5), ("positive", 4.2, -0.8)]:
            Dom = dom.capitalize()
            c_max = param[f"Maximum concentration in {dom} electrode [mol.m-3]"]
            sto = sol[f"X-averaged {dom} particle concentration [mol.m-3]"](t=t) / c_max
            edges = sim.mesh[f"{dom} particle"].edges
            w = (edges[1:] ** 3 - edges[:-1] ** 3) / (edges[-1] ** 3)
            eps = param[f"{Dom} electrode active material volume fraction"]
            vol = eps * param[f"{Dom} electrode thickness [m]"] * area
            stored += vol * (w @ (-F * c_max * (a0 * sto + 0.5 * a1 * sto**2)))
        work = np.trapezoid(sol["Current [A]"](t) * sol["Voltage [V]"](t), t)
        heat = np.trapezoid(sol["Total heating [W]"](t), t)
        np.testing.assert_allclose(
            stored[0] - stored[-1], work + heat, rtol=0, atol=1e-6 * heat
        )
