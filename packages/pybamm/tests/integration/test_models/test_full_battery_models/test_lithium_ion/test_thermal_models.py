#
# Tests for the thermal lithium-ion models produce consistent
# thermal response
#
import numpy as np
import pytest

import pybamm


def particle_volume_weights(sim, domain):
    """Weights that give the discretised r-average of node values in ``domain``."""
    c = pybamm.Variable("c", domain=domain)
    disc = pybamm.Discretisation(sim.mesh, sim.spatial_methods)
    disc.set_variable_slices([c])
    identity = np.eye(sim.mesh[domain].npts)
    return disc.process_symbol(pybamm.r_average(c)).evaluate(y=identity).ravel()


class TestThermal:
    def test_consistent_cooling(self):
        "Test the cooling is consistent between the 1D, 1+1D and 2+1D SPMe models"

        # Load models
        options = {"thermal": "lumped"}
        spme_1D = pybamm.lithium_ion.SPMe(options=options)
        options = {
            "thermal": "x-lumped",
            "current collector": "potential pair",
            "dimensionality": 1,
        }
        spme_1p1D = pybamm.lithium_ion.SPMe(options=options)
        options = {
            "thermal": "x-lumped",
            "current collector": "potential pair",
            "dimensionality": 2,
        }
        spme_2p1D = pybamm.lithium_ion.SPMe(options=options)
        options = {
            "thermal": "lumped",
            "current collector": "potential pair",
            "dimensionality": 1,
        }
        spme_1p1D_lumped = pybamm.lithium_ion.SPMe(options=options)
        options = {
            "thermal": "lumped",
            "current collector": "potential pair",
            "dimensionality": 2,
        }
        spme_2p1D_lumped = pybamm.lithium_ion.SPMe(options=options)
        models = {
            "SPMe 1D": spme_1D,
            "SPMe 1+1D": spme_1p1D,
            "SPMe 2+1D": spme_2p1D,
            "SPMe 1+1D lumped": spme_1p1D_lumped,
            "SPMe 2+1D lumped": spme_2p1D_lumped,
        }

        # Set up parameter values
        parameter_values = pybamm.ParameterValues("NCA_Kim2011")
        C_rate = 5
        h_cn = 10
        h_cp = 5
        h_tab_n = 250
        h_tab_p = 250
        h_edge = 100
        # for the lumped model, the total heat transfer coefficient is the area-weighted
        # average of the heat transfer coefficients
        param = spme_1D.param
        L = param.L
        L_y = param.L_y
        L_z = param.L_z
        L_tab_n = param.n.L_tab
        L_tab_p = param.p.L_tab
        L_cn = param.n.L_cc
        L_cp = param.p.L_cc

        h_total = (
            h_cn * L_y * L_z
            + h_cp * L_y * L_z
            + h_tab_n * L_tab_n * L_cn
            + h_tab_p * L_tab_p * L_cp
            + h_edge * (2 * L_y * L + 2 * L_z * L - L_tab_n * L_cn - L_tab_p * L_cp)
        ) / (2 * L_y * L_z + 2 * L_y * L + 2 * L_z * L)

        parameter_values.update(
            {
                "Negative current collector"
                + " surface heat transfer coefficient [W.m-2.K-1]": h_cn,
                "Positive current collector"
                + " surface heat transfer coefficient [W.m-2.K-1]": h_cp,
                "Negative tab heat transfer coefficient [W.m-2.K-1]": h_tab_n,
                "Positive tab heat transfer coefficient [W.m-2.K-1]": h_tab_p,
                "Edge heat transfer coefficient [W.m-2.K-1]": h_edge,
                "Total heat transfer coefficient [W.m-2.K-1]": h_total,
                # Set high thermal and electrical conductivity in current collectors
                "Negative current collector"
                + " thermal conductivity [W.m-1.K-1]": 267.467 * 100000,
                "Positive current collector"
                + " thermal conductivity [W.m-1.K-1]": 158.079 * 100000,
                "Negative current collector conductivity [S.m-1]": 1e10,
                "Positive current collector conductivity [S.m-1]": 1e10,
            }
        )

        # Solve models
        solutions = {}
        var_pts = {"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 3, "r_p": 3, "y": 5, "z": 5}
        t_eval = [0, 3500 / 6]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 100)
        for model_name, model in models.items():
            solver = pybamm.IDAKLUSolver()
            sim = pybamm.Simulation(
                model,
                var_pts=var_pts,
                solver=solver,
                parameter_values=parameter_values,
                C_rate=C_rate,
            )
            sim.solve(t_eval)

            solutions[model_name] = sim.solution[
                "Volume-averaged cell temperature [K]"
            ](t_interp)

        # check volume-averaged cell temperature is within
        # 1e-5 relative error

        def err(a, b):
            return np.max(np.abs(a - b)) / np.max(np.abs(a))

        assert 1e-5 > err(solutions["SPMe 1+1D"], solutions["SPMe 2+1D"])
        assert 1e-5 > err(solutions["SPMe 1+1D"], solutions["SPMe 1+1D lumped"])
        assert 1e-5 > err(solutions["SPMe 2+1D"], solutions["SPMe 2+1D lumped"])

    def test_surface_temperature_models(self):
        models = {
            option: pybamm.lithium_ion.SPM(
                {"thermal": "lumped", "surface temperature": option}
            )
            for option in ["lumped", "ambient"]
        }

        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.update(
            {
                "Casing heat capacity [J.K-1]": 30,
                "Core-to-surface thermal resistance [K.W-1]": 20,
            }
        )

        sols = {}
        t_eval = [0, 3600]
        t_interp = np.linspace(0, 3600, 100)
        for name, model in models.items():
            sim = pybamm.Simulation(model, parameter_values=parameter_values)
            sol = sim.solve(t_eval=t_eval, t_interp=t_interp)
            sols[name] = sol

        for var in ["Volume-averaged cell temperature [K]", "Surface temperature [K]"]:
            # ignore first entry as it is the initial condition
            T_ambient_model = sols["ambient"][var].entries[1:]
            T_lumped_model = sols["lumped"][var].entries[1:]
            np.testing.assert_array_less(T_ambient_model, T_lumped_model)

        # Heat flows are positive in the direction they name while the cell heats
        for sol in sols.values():
            core_surface = sol["Core to surface heat flux [W]"].entries[1:]
            surface_env = sol["Surface to environment heat flux [W]"].entries[1:]
            assert np.all(core_surface > 0)
            assert np.all(surface_env > 0)
        # With an ambient surface, heat reaching the surface leaves the cell
        np.testing.assert_allclose(
            sols["ambient"]["Surface to environment heat flux [W]"].entries,
            sols["ambient"]["Core to surface heat flux [W]"].entries,
            rtol=1e-12,
            atol=0,
        )

    def test_lumped_contact_resistance(self):
        # Test that the heating with contact resistance is greater than without

        # load models
        model_no_contact_resistance = pybamm.lithium_ion.SPMe(
            {
                "cell geometry": "arbitrary",
                "thermal": "lumped",
                "contact resistance": "false",
            }
        )
        model_contact_resistance = pybamm.lithium_ion.SPMe(
            {
                "cell geometry": "arbitrary",
                "thermal": "lumped",
                "contact resistance": "true",
            }
        )
        models = [model_no_contact_resistance, model_contact_resistance]

        # parameters
        parameter_values = pybamm.ParameterValues("Marquis2019")
        lumped_params = parameter_values.copy()
        lumped_params_contact_resistance = parameter_values.copy()

        lumped_params_contact_resistance.update(
            {
                "Contact resistance [Ohm]": 0.05,
            }
        )

        # solve the models
        params = [lumped_params, lumped_params_contact_resistance]
        sols = []
        for model, param in zip(models, params, strict=False):
            sim = pybamm.Simulation(model, parameter_values=param)
            sim.solve([0, 3600])
            sols.append(sim.solution)

        # get the average temperature from each model
        avg_cell_temp = sols[0]["X-averaged cell temperature [K]"].entries
        avg_cell_temp_cr = sols[1]["X-averaged cell temperature [K]"].entries

        # check that the cell temperature of the lumped thermal model
        # with contact resistance is higher than without contact resistance
        # skip the first entry because they are the same due to initial conditions
        np.testing.assert_array_less(avg_cell_temp[1:], avg_cell_temp_cr[1:])

    @pytest.mark.parametrize("thermal", ["isothermal", "lumped", "x-full"])
    def test_temperature_dependent_contact_resistance(self, thermal):
        # A temperature-dependent "Contact resistance [Ohm]" should work for all
        # thermal options and match the constant value at the reference temperature.

        R_ref = 0.05

        def R_contact(T):
            # equal to R_ref at T_ref = 298.15 K, increasing with temperature
            return R_ref * (1 + 0.01 * (T - 298.15))

        parameter_values = pybamm.ParameterValues("Marquis2019")
        options = {"thermal": thermal, "contact resistance": "true"}

        # constant value
        const_params = parameter_values.copy()
        const_params.update({"Contact resistance [Ohm]": R_ref})
        sim_const = pybamm.Simulation(
            pybamm.lithium_ion.SPMe(options), parameter_values=const_params
        )
        sol_const = sim_const.solve([0, 3600])

        # temperature-dependent value
        fn_params = parameter_values.copy()
        fn_params.update({"Contact resistance [Ohm]": R_contact})
        sim_fn = pybamm.Simulation(
            pybamm.lithium_ion.SPMe(options), parameter_values=fn_params
        )
        sol_fn = sim_fn.solve([0, 3600])

        # Compare on a common time grid: the two solves take different steps
        t = np.linspace(0, 3600, 100)
        dphi_const = sol_const["Contact overpotential [V]"](t)
        dphi_fn = sol_fn["Contact overpotential [V]"](t)

        if thermal == "isothermal":
            # temperature is fixed at the reference, so the two agree
            np.testing.assert_allclose(dphi_const, dphi_fn, rtol=1e-6)
        else:
            # cell heats up above the reference, so R (and hence the contact
            # overpotential magnitude) is larger than the constant case
            np.testing.assert_array_less(np.abs(dphi_const[1:]), np.abs(dphi_fn[1:]))

    @pytest.mark.parametrize(
        ("interpolator", "rtol"), [("linear", 1e-2), ("pchip", 1e-3), ("cubic", 1e-4)]
    )
    @pytest.mark.parametrize("particle", ["quadratic profile", "quartic profile"])
    @pytest.mark.parametrize("model", [pybamm.lithium_ion.SPM, pybamm.lithium_ion.DFN])
    def test_heat_of_mixing_tabulated_ocp(self, model, particle, interpolator, rtol):
        # Polynomial profiles take dU/dr in closed form, so a tabulated OCP must give
        # a derivative the solver can use, converging to the analytic OCP's
        from pybamm.input.parameters.lithium_ion.Chen2020 import (
            graphite_LGM50_ocp_Chen2020,
        )

        options = {"thermal": "lumped", "heat of mixing": "true", "particle": particle}
        t_eval = [0, 3000]
        t_interp = np.linspace(0, 3000, 61)
        name = "Volume-averaged heat of mixing [W.m-3]"

        parameter_values = pybamm.ParameterValues("Chen2020")
        analytic = pybamm.Simulation(
            model(options), parameter_values=parameter_values
        ).solve(t_eval=t_eval, t_interp=t_interp)[name](t_interp)

        sto = np.linspace(0, 1, 201)
        ocp = graphite_LGM50_ocp_Chen2020(sto)
        parameter_values["Negative electrode OCP [V]"] = lambda x: pybamm.Interpolant(
            sto, ocp, x, interpolator=interpolator
        )
        tabulated = pybamm.Simulation(
            model(options), parameter_values=parameter_values
        ).solve(t_eval=t_eval, t_interp=t_interp)[name](t_interp)

        np.testing.assert_allclose(
            tabulated, analytic, rtol=0, atol=rtol * np.max(np.abs(analytic))
        )

    @pytest.mark.parametrize(
        "model, options, parameter_set, current",
        [
            (
                pybamm.lithium_ion.SPMe,
                {"SEI film resistance": "distributed"},
                "OKane2022",
                5,
            ),
            (
                pybamm.lithium_ion.SPMe,
                {"SEI film resistance": "average"},
                "OKane2022",
                5,
            ),
            (
                pybamm.lithium_ion.DFN,
                {"SEI film resistance": "distributed"},
                "OKane2022",
                5,
            ),
            (
                pybamm.lithium_ion.MPM,
                {"SEI film resistance": "distributed"},
                "OKane2022",
                5,
            ),
            (
                pybamm.lithium_ion.SPMe,
                {"working electrode": "positive", "SEI film resistance": "distributed"},
                "Xu2019",
                2.4e-3,
            ),
        ],
    )
    def test_sei_film_heating(self, model, options, parameter_set, current):
        # With the temperature held at ambient, the extra heat generated when the SEI
        # film resistance is switched on must match the extra electrical energy lost
        parameter_values = pybamm.ParameterValues(parameter_set)
        # Xu2019 has no current collector or thermal parameters, so take them from
        # Chen2020
        chen2020 = pybamm.ParameterValues("Chen2020")
        parameter_values.update(
            {k: chen2020[k] for k in chen2020 if k not in parameter_values},
        )
        if model is pybamm.lithium_ion.MPM:
            parameter_values = pybamm.get_size_distribution_parameters(parameter_values)
        parameter_values.update(
            {
                "Current function [A]": current,
                "Initial SEI thickness [m]": 5e-8,
                "Total heat transfer coefficient [W.m-2.K-1]": 1e6,
            }
        )
        t = np.linspace(0, 600, 61)

        voltage, heating = {}, {}
        for film in ["none", options["SEI film resistance"]]:
            sim = pybamm.Simulation(
                model(
                    {
                        **options,
                        "SEI": "constant",
                        "SEI film resistance": film,
                        "thermal": "lumped",
                    }
                ),
                parameter_values=parameter_values,
            )
            sol = sim.solve([0, 600])
            voltage[film] = sol["Voltage [V]"](t)
            heating[film] = sol["Total heating [W]"](t)

        film = options["SEI film resistance"]
        electrical_loss = np.trapezoid(current * (voltage["none"] - voltage[film]), t)
        extra_heat = np.trapezoid(heating[film] - heating["none"], t)
        assert electrical_loss > 0
        np.testing.assert_allclose(extra_heat, electrical_loss, rtol=1e-2)

    @pytest.mark.parametrize("composite", [False, True], ids=["one-phase", "composite"])
    def test_heat_of_mixing_energy_balance(self, composite):
        """
        Electrical work plus heat must equal the fall in stored chemical energy,
        -F * sum over the particles of int_0^c U_eq dc, where U_eq is the OCP the
        hysteresis heat is referenced to. The SPM keeps the electrolyte uniform and
        the isothermal model with zero entropic change keeps the stored energy
        independent of temperature, so the particles are the only energy store
        """
        options = {
            "thermal": "isothermal",
            "calculate heat source for isothermal models": "true",
            "heat of mixing": "true",
        }
        parameter_values = pybamm.ParameterValues("Chen2020")
        if composite:
            # Tilted hysteresis branches and a direction-dependent diffusivity make
            # the second phase's equilibrium OCP and flux differ from the first's
            options["particle phases"] = ("1", "2")
            options["open-circuit potential"] = (
                "single",
                ("single", "current sigmoid"),
            )
            options["diffusivity"] = ("single", ("single", "current sigmoid"))
            for name in [
                "Positive electrode OCP [V]",
                "Positive electrode OCP entropic change [V.K-1]",
                "Maximum concentration in positive electrode [mol.m-3]",
                "Initial concentration in positive electrode [mol.m-3]",
                "Positive particle radius [m]",
                "Positive particle diffusivity [m2.s-1]",
                "Positive electrode exchange-current density [A.m-2]",
                "Positive electrode active material volume fraction",
            ]:
                value = parameter_values[name]
                if name.endswith("volume fraction"):
                    value = value / 2
                parameter_values.update(
                    {f"Primary: {name}": value, f"Secondary: {name}": value}
                )
                del parameter_values[name]
            mean_ocp = parameter_values["Secondary: Positive electrode OCP [V]"]
            diffusivity = parameter_values[
                "Secondary: Positive particle diffusivity [m2.s-1]"
            ]
            parameter_values.update(
                {
                    "Secondary: Positive electrode lithiation OCP [V]": lambda sto: (
                        mean_ocp(sto) - 0.005 - 0.1 * sto
                    ),
                    "Secondary: Positive electrode delithiation OCP [V]": lambda sto: (
                        mean_ocp(sto) + 0.005 + 0.1 * sto
                    ),
                    "Secondary: Positive particle lithiation diffusivity [m2.s-1]": (
                        diffusivity / 2
                    ),
                    "Secondary: Positive particle delithiation diffusivity [m2.s-1]": (
                        diffusivity * 2
                    ),
                },
            )
            particles = [
                ("negative", ""),
                ("positive", "primary "),
                ("positive", "secondary "),
            ]
        else:
            particles = [("negative", ""), ("positive", "")]

        model = pybamm.lithium_ion.SPM(options)
        sim = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            solver=pybamm.IDAKLUSolver(rtol=1e-9, atol=1e-11),
        )
        solution = sim.solve([0, 3000])
        t = np.linspace(0, solution.t[-1], 2001)

        F = pybamm.constants.F.value
        area = (
            parameter_values["Electrode width [m]"]
            * parameter_values["Electrode height [m]"]
        )
        stored_energy = 0
        for domain, phase in particles:
            Domain = domain.capitalize()
            prefix = phase.strip().capitalize() + ": " if phase else ""
            c_max = parameter_values[
                f"{prefix}Maximum concentration in {domain} electrode [mol.m-3]"
            ]
            # int_0^sto U_eq, avoiding the OCP asymptotes at the ends
            sto_table = np.linspace(1e-4, 1 - 1e-4, 4001)
            ocp = parameter_values[f"{prefix}{Domain} electrode OCP [V]"]
            ocp_table = np.ravel(ocp(pybamm.Vector(sto_table)).evaluate())
            integral_table = np.concatenate(
                [
                    [0],
                    np.cumsum(
                        (ocp_table[1:] + ocp_table[:-1]) / 2 * np.diff(sto_table)
                    ),
                ]
            )
            c = solution[
                f"X-averaged {domain} {phase}particle concentration [mol.m-3]"
            ](t=t)
            energy_density = (
                -F * c_max * np.interp(c / c_max, sto_table, integral_table)
            )
            volume_fraction = particle_volume_weights(sim, f"{domain} {phase}particle")
            solid_volume = (
                parameter_values[
                    f"{prefix}{Domain} electrode active material volume fraction"
                ]
                * parameter_values[f"{Domain} electrode thickness [m]"]
                * area
            )
            stored_energy += solid_volume * (volume_fraction @ energy_density)

        released = stored_energy[0] - stored_energy[-1]
        work = np.trapezoid(solution["Current [A]"](t) * solution["Voltage [V]"](t), t)
        heat = np.trapezoid(solution["Total heating [W]"](t), t)
        heat_of_mixing = np.trapezoid(solution["Heat of mixing [W]"](t), t)
        np.testing.assert_allclose(released, work + heat, rtol=0, atol=5e-3 * heat)
        # without the heat of mixing the balance fails, so the check has teeth
        assert abs(released - (work + heat - heat_of_mixing)) > 0.2 * heat

    @pytest.mark.parametrize(
        "model_class", [pybamm.lithium_ion.SPM, pybamm.lithium_ion.DFN]
    )
    @pytest.mark.parametrize(
        "particle, rtol", [("quadratic profile", 0.15), ("quartic profile", 0.05)]
    )
    def test_heat_of_mixing_polynomial_profile(self, model_class, particle, rtol):
        # The polynomial profiles approximate Fickian diffusion, so once the initial
        # transient has passed their heat of mixing should be close to it
        t = np.linspace(600, 3000, 25)
        heat_of_mixing = {}
        for option in ["Fickian diffusion", particle]:
            model = model_class(
                {"particle": option, "thermal": "lumped", "heat of mixing": "true"}
            )
            solution = pybamm.Simulation(
                model, parameter_values=pybamm.ParameterValues("Chen2020")
            ).solve([0, 3000])
            heat_of_mixing[option] = solution["Heat of mixing [W]"](t)

        assert np.all(heat_of_mixing[particle] > 0)
        np.testing.assert_allclose(
            np.mean(heat_of_mixing[particle]),
            np.mean(heat_of_mixing["Fickian diffusion"]),
            rtol=rtol,
        )

    @pytest.mark.parametrize(
        "thermal, extra_options",
        [
            ("lumped", {}),
            ("x-full", {}),
            (
                "x-lumped",
                {"current collector": "potential pair", "dimensionality": 1},
            ),
            (
                "x-lumped",
                {"current collector": "potential pair", "dimensionality": 2},
            ),
        ],
    )
    def test_contact_resistance_energy_balance(self, thermal, extra_options):
        # At ambient temperature, the extra heat must equal the I^2 R_c dissipation
        R_c = 0.05
        t_end = 600
        t = np.linspace(0, t_end, 61)

        parameter_values = pybamm.ParameterValues("NCA_Kim2011")
        parameter_values.update(
            {
                "Current function [A]": 1,
                # Hold the temperature at ambient for every thermal option
                "Total heat transfer coefficient [W.m-2.K-1]": 1e6,
                "Negative current collector surface heat transfer coefficient [W.m-2.K-1]": 1e6,
                "Positive current collector surface heat transfer coefficient [W.m-2.K-1]": 1e6,
                "Negative tab heat transfer coefficient [W.m-2.K-1]": 1e6,
                "Positive tab heat transfer coefficient [W.m-2.K-1]": 1e6,
                "Edge heat transfer coefficient [W.m-2.K-1]": 1e6,
            }
        )

        heating, current = {}, {}
        for R in [0, R_c]:
            params = parameter_values.copy()
            params.update({"Contact resistance [Ohm]": R})
            sim = pybamm.Simulation(
                pybamm.lithium_ion.SPMe(
                    {
                        "thermal": thermal,
                        "contact resistance": "true",
                        **extra_options,
                    }
                ),
                parameter_values=params,
            )
            sol = sim.solve([0, t_end])
            heating[R] = sol["Total heating [W]"](t)
            current[R] = sol["Current [A]"](t)
            np.testing.assert_allclose(
                sol["Contact resistance heating [W]"](t), current[R] ** 2 * R
            )

        extra_heat = np.trapezoid(heating[R_c] - heating[0], t)
        expected = np.trapezoid(current[R_c] ** 2 * R_c, t)
        assert extra_heat > 0
        np.testing.assert_allclose(extra_heat, expected, rtol=1e-2)

    def test_heat_of_mixing_energy_balance_size_distribution(self):
        """
        As test_heat_of_mixing_energy_balance, for a particle-size distribution. The
        stored energy weights each size by the volume-weighted distribution, and the
        balance only closes if the reaction heat integrates the size-dependent
        current and OCP over the distribution
        """
        options = {
            "thermal": "isothermal",
            "calculate heat source for isothermal models": "true",
            "heat of mixing": "true",
        }
        parameter_values = pybamm.get_size_distribution_parameters(
            pybamm.ParameterValues("Chen2020")
        )
        parameter_values.update(
            {
                "Negative electrode OCP entropic change [V.K-1]": 0,
                "Positive electrode OCP entropic change [V.K-1]": 0,
            }
        )
        model = pybamm.lithium_ion.MPM(options)
        sim = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            solver=pybamm.IDAKLUSolver(rtol=1e-9, atol=1e-11),
        )
        solution = sim.solve([0, 3000])
        t = solution.t

        F = pybamm.constants.F.value
        area = (
            parameter_values["Electrode width [m]"]
            * parameter_values["Electrode height [m]"]
        )
        stored_energy = 0
        for domain in ["negative", "positive"]:
            Domain = domain.capitalize()
            c_max = parameter_values[
                f"Maximum concentration in {domain} electrode [mol.m-3]"
            ]
            sto_table = np.linspace(1e-4, 1 - 1e-4, 4001)
            ocp = parameter_values[f"{Domain} electrode OCP [V]"]
            ocp_table = np.ravel(ocp(pybamm.Vector(sto_table)).evaluate())
            integral_table = np.concatenate(
                [
                    [0],
                    np.cumsum(
                        (ocp_table[1:] + ocp_table[:-1]) / 2 * np.diff(sto_table)
                    ),
                ]
            )
            # (radius, size, time)
            c = solution[
                f"X-averaged {domain} particle concentration distribution [mol.m-3]"
            ].entries
            energy_density = (
                -F * c_max * np.interp(c / c_max, sto_table, integral_table)
            )
            volume_fraction = particle_volume_weights(sim, f"{domain} particle")
            size_width = np.diff(sim.mesh[f"{domain} particle size"].edges)
            f_v = solution[
                f"X-averaged {domain} volume-weighted particle-size distribution [m-1]"
            ].entries[:, 0]
            solid_volume = (
                parameter_values[f"{Domain} electrode active material volume fraction"]
                * parameter_values[f"{Domain} electrode thickness [m]"]
                * area
            )
            stored_energy += solid_volume * np.einsum(
                "R,R,r,rRt->t", f_v, size_width, volume_fraction, energy_density
            )

        released = stored_energy[0] - stored_energy[-1]
        work = np.trapezoid(
            solution["Current [A]"].entries * solution["Voltage [V]"].entries, t
        )
        heat = np.trapezoid(solution["Total heating [W]"].entries, t)
        heat_of_mixing = np.trapezoid(solution["Heat of mixing [W]"].entries, t)
        np.testing.assert_allclose(released, work + heat, rtol=0, atol=5e-3 * heat)
        # without the heat of mixing the balance fails, so the check has teeth
        assert abs(released - (work + heat - heat_of_mixing)) > 0.2 * heat

    def test_heat_of_mixing_energy_balance_varying_radius(self):
        """
        As test_heat_of_mixing_energy_balance, for a DFN whose negative particle
        radius varies through the electrode. Every particle shares one mesh on
        [0, R_typ], so the balance only closes if each particle's heat of mixing is
        scaled by R(x) / R_typ. Fast electrolyte diffusion keeps the electrolyte
        uniform, so the particles are the only energy store
        """
        options = {
            "thermal": "isothermal",
            "calculate heat source for isothermal models": "true",
            "heat of mixing": "true",
        }
        parameter_values = pybamm.ParameterValues("Chen2020")
        L_n = parameter_values["Negative electrode thickness [m]"]
        R_mid = parameter_values["Negative particle radius [m]"]
        parameter_values.update(
            {
                # R_typ is the radius mid-electrode; this runs from 0.4 to 2.8 R_typ
                "Negative particle radius [m]": lambda x: (
                    R_mid * (0.4 + 2.4 * (x / L_n) ** 2)
                ),
                "Negative electrode OCP entropic change [V.K-1]": 0,
                "Positive electrode OCP entropic change [V.K-1]": 0,
                "Electrolyte diffusivity [m2.s-1]": 1e-6,
            }
        )
        model = pybamm.lithium_ion.DFN(options)
        sim = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            solver=pybamm.IDAKLUSolver(rtol=1e-9, atol=1e-11),
        )
        solution = sim.solve([0, 3000])
        t = solution.t

        F = pybamm.constants.F.value
        area = (
            parameter_values["Electrode width [m]"]
            * parameter_values["Electrode height [m]"]
        )
        stored_energy = 0
        for domain in ["negative", "positive"]:
            Domain = domain.capitalize()
            c_max = parameter_values[
                f"Maximum concentration in {domain} electrode [mol.m-3]"
            ]
            sto_table = np.linspace(1e-4, 1 - 1e-4, 4001)
            ocp = parameter_values[f"{Domain} electrode OCP [V]"]
            ocp_table = np.ravel(ocp(pybamm.Vector(sto_table)).evaluate())
            integral_table = np.concatenate(
                [
                    [0],
                    np.cumsum(
                        (ocp_table[1:] + ocp_table[:-1]) / 2 * np.diff(sto_table)
                    ),
                ]
            )
            # (radius, x, time)
            c = solution[f"{Domain} particle concentration [mol.m-3]"].entries
            energy_density = (
                -F * c_max * np.interp(c / c_max, sto_table, integral_table)
            )
            # the weights are the same for every radius, as each particle is the
            # mesh scaled
            volume_fraction = particle_volume_weights(sim, f"{domain} particle")
            dx = np.diff(sim.mesh[f"{domain} electrode"].edges)
            eps_s = parameter_values[
                f"{Domain} electrode active material volume fraction"
            ]
            stored_energy += (
                eps_s
                * area
                * np.einsum("r,x,rxt->t", volume_fraction, dx, energy_density)
            )

        released = stored_energy[0] - stored_energy[-1]
        work = np.trapezoid(
            solution["Current [A]"].entries * solution["Voltage [V]"].entries, t
        )
        heat = np.trapezoid(solution["Total heating [W]"].entries, t)
        np.testing.assert_allclose(released, work + heat, rtol=0, atol=5e-3 * heat)

    def test_heat_of_mixing_mesh_convergence_steep_diffusivity(self):
        """
        ORegan2022's graphite diffusivity varies several-fold across a particle cell,
        so the diffusivity extrapolated to the surface passes through zero. The heat
        of mixing must not divide by it: on the default mesh it stays close to a
        refined one
        """
        parameter_values = pybamm.ParameterValues("ORegan2022")
        experiment = pybamm.Experiment(["Discharge at 1C for 30 minutes"])
        heat = []
        for n in [20, 80]:
            model = pybamm.lithium_ion.SPM(
                {"thermal": "lumped", "heat of mixing": "true"}
            )
            var_pts = model.default_var_pts
            var_pts.update({"r_n": n, "r_p": n})
            solution = pybamm.Simulation(
                model,
                parameter_values=parameter_values,
                var_pts=var_pts,
                experiment=experiment,
            ).solve()
            heat.append(
                np.trapezoid(solution["Heat of mixing [W]"].entries, solution.t)
            )
        np.testing.assert_allclose(heat[0], heat[1], rtol=0.3)
