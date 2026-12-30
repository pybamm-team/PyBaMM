import os
import warnings

import numpy as np
import pytest
from scipy.integrate import trapezoid

import pybamm
from pybamm.solvers.base_solver import BaseSolver
from tests import concatenated_states, no_internet_connection


class TestSimulation:
    def test_simple_model(self):
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        model.rhs = {v: -v}
        model.initial_conditions = {v: 1}
        sim = pybamm.Simulation(model)
        sol = sim.solve([0, 1])
        np.testing.assert_allclose(
            sol.all_ys[0][0], np.exp(-sol.t), rtol=1e-4, atol=1e-4
        )

    # TODO(27.2): remove with _warn_particle_points
    def test_particle_points_warn(self):
        model = pybamm.lithium_ion.SPM()
        with pytest.warns(UserWarning, match="var_pts sets r_n=20. Drop these"):
            pybamm.Simulation(model, var_pts={"r_n": 20})
        submesh_types = {
            **model.default_submesh_types,
            "negative particle": pybamm.Uniform1DSubMesh,
        }
        spatial_methods = {
            **model.default_spatial_methods,
            "negative particle": pybamm.FiniteVolume(),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pybamm.Simulation(model, var_pts=model.default_var_pts)
            pybamm.Simulation(model, var_pts={"r_n": 3})
            # the polynomial chosen explicitly
            pybamm.Simulation(
                model,
                var_pts={"r_n": 20},
                submesh_types=model.default_submesh_types,
            )
            # a particle on another submesh
            pybamm.Simulation(
                model,
                var_pts={"r_n": 20},
                submesh_types=submesh_types,
                spatial_methods=spatial_methods,
            )

    def test_solve(self):
        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
        sim.solve([0, 600])
        assert sim._solution is not None
        for val in list(sim.built_model.rhs.values()):
            assert not val.has_symbol_of_classes(pybamm.Parameter)
            # skip test for scalar variables (e.g. discharge capacity)
            if val.size > 1:
                assert val.has_symbol_of_classes(pybamm.Matrix)

        # test solve without check
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), discretisation_kwargs={"check_model": False}
        )
        sol = sim.solve(t_eval=[0, 600])
        for val in list(sim.built_model.rhs.values()):
            assert not val.has_symbol_of_classes(pybamm.Parameter)
            # skip test for scalar variables (e.g. discharge capacity)
            if val.size > 1:
                assert val.has_symbol_of_classes(pybamm.Matrix)

        # Test options that are only available when simulating an experiment
        with pytest.raises(ValueError, match=r"save_at_cycles"):
            sim.solve(save_at_cycles=2)
        with pytest.raises(ValueError, match=r"starting_solution"):
            sim.solve(starting_solution=sol)

    def test_solve_remove_independent_variables_from_rhs(self):
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            discretisation_kwargs={"remove_independent_variables_from_rhs": True},
        )
        sol = sim.solve([0, 600])
        t = sol["Time [s]"].data
        I = sol["Current [A]"].data
        q = sol["Discharge capacity [A.h]"].data
        np.testing.assert_allclose(q, trapezoid(I, t) / 3600, rtol=1e-7, atol=1e-6)

    def test_solve_non_battery_model(self):
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        model.rhs = {v: -v}
        model.initial_conditions = {v: 1}
        model.variables = {"v": v}
        sim = pybamm.Simulation(
            model, solver=pybamm.ScipySolver(rtol=1e-10, atol=1e-10)
        )

        sim.solve(np.linspace(0, 1, 100))
        np.testing.assert_array_equal(sim.solution.t, np.linspace(0, 1, 100))
        np.testing.assert_allclose(
            sim.solution["v"].entries,
            np.exp(-np.linspace(0, 1, 100)),
            rtol=1e-7,
            atol=1e-6,
        )

    def test_solve_already_partially_processed_model(self):
        model = pybamm.lithium_ion.SPM()

        # Process model manually
        geometry = model.default_geometry
        param = model.default_parameter_values
        param.process_model(model)
        param.process_geometry(geometry)
        # Let simulation take over
        sim = pybamm.Simulation(model)
        sim.solve([0, 600])

        # Discretised manually
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)
        # Let simulation take over
        sim = pybamm.Simulation(model)
        sim.solve([0, 600])

        # The model is still observable because it has not yet been processed by
        # the parameter_values or discretisation
        assert sim.solution.observable is True
        assert all(model.solution_observable for model in sim.solution.all_models)

    def test_reuse_commands(self):
        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())

        sim._set_parameters()
        sim._set_parameters()

        sim.build()
        sim.build()

        sim.solve([0, 600])
        sim.solve([0, 600])

        sim.build()
        sim.solve([0, 600])
        sim._set_parameters()

    def test_setstate_restores_unified_experiment_defaults(self):
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            experiment=pybamm.Experiment(["Discharge at 1C for 10 seconds"]),
        )
        state = sim.__dict__.copy()
        for key in [
            "model_state_mappers",
            "_compiled_model_state_mappers",
            "_built_experiment_model",
            "_built_experiment_solver",
            "experiment_unique_steps_to_model",
            "_experiment_uses_unified_model",
            "_experiment_unified_model_key",
            "_experiment_step_indices",
            "_experiment_padding_rest_index",
            "_experiment_includes_padding_rest",
            "_COMBINED_TERMINATION_EVENT",
            "_experiment_model_mode",
        ]:
            state.pop(key, None)

        restored = pybamm.Simulation.__new__(pybamm.Simulation)
        restored.__setstate__(state)

        assert callable(restored.get_esoh_solver)
        assert restored.model_state_mappers == {}
        assert restored._compiled_model_state_mappers == {}
        assert restored._built_experiment_model is None
        assert restored._built_experiment_solver is None
        assert restored.experiment_unique_steps_to_model is None
        assert restored._experiment_uses_unified_model is False
        assert restored._experiment_unified_model_key == "Unified experiment"
        assert restored._STEP_INDEX_INPUT == "Experiment step index"
        assert restored._experiment_step_indices == []
        assert restored._experiment_padding_rest_index is None
        assert restored._experiment_includes_padding_rest is False
        assert (
            restored._COMBINED_TERMINATION_EVENT == "Combined termination [experiment]"
        )
        assert restored._experiment_model_mode == "legacy"

    def test_set_crate(self):
        model = pybamm.lithium_ion.SPM()
        current_1C = model.default_parameter_values["Current function [A]"]
        sim = pybamm.Simulation(model, C_rate=2)
        assert sim.parameter_values["Current function [A]"] == 2 * current_1C
        assert sim.C_rate == 2

    def test_step(self):
        dt = 0.001
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model)

        sim.step(dt)  # 1 step stores first 12 points
        assert sim.solution.all_ys[0][0, :].size == 12
        np.testing.assert_allclose(
            [sim.solution.t[0], sim.solution.t[-1]],
            np.array([0, dt]),
            rtol=1e-7,
            atol=1e-6,
        )
        saved_sol = sim.solution

        sim.step(dt)  # automatically append the next step
        assert concatenated_states(sim.solution.all_ys)[0, :].size == 24
        np.testing.assert_allclose(
            [sim.solution.t[0], sim.solution.t[-1]],
            np.array([0, 2 * dt]),
            rtol=1e-7,
            atol=1e-6,
        )

        sim.step(dt, save=False)  # now only store the two end step points
        assert sim.solution.all_ys[0][0, :].size == 12
        np.testing.assert_allclose(
            [sim.solution.t[0], sim.solution.t[-1]],
            np.array([2 * dt + 1e-9, 3 * dt]),
            rtol=1e-7,
            atol=1e-6,
        )
        # Start from saved solution
        sim.step(dt, starting_solution=saved_sol)
        assert concatenated_states(sim.solution.all_ys)[0, :].size == 24
        np.testing.assert_allclose(
            [sim.solution.t[0], sim.solution.t[-1]],
            np.array([0, 2 * dt]),
            rtol=1e-7,
            atol=1e-6,
        )

    @pytest.mark.skipif(
        no_internet_connection(),
        reason="Network not available to download files from registry",
    )
    def test_solve_with_initial_soc(self):
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.solve(t_eval=[0, 600], initial_soc=1)
        assert sim._built_initial_soc == 1
        sim.solve(t_eval=[0, 600], initial_soc=0.5)
        assert sim._built_initial_soc == 0.5
        exp = pybamm.Experiment(
            [pybamm.step.string("Discharge at 1C until 3.6V", period="1 minute")]
        )
        sim = pybamm.Simulation(model, parameter_values=param, experiment=exp)
        sim.solve(initial_soc=0.8)
        assert sim._built_initial_soc == 0.8

        # test with drive cycle
        data_loader = pybamm.DataLoader()
        drive_cycle = np.loadtxt(data_loader.get_data("US06.csv"), delimiter=",")
        current_interpolant = pybamm.Interpolant(
            drive_cycle[:, 0], drive_cycle[:, 1], pybamm.t
        )
        param["Current function [A]"] = current_interpolant
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.solve(initial_soc=0.8)
        assert sim._built_initial_soc == 0.8

        # Test that build works with initial_soc
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.build(initial_soc=0.5)
        assert sim._built_initial_soc == 0.5

        # Test that initial soc works with a relevant input parameter
        model = pybamm.lithium_ion.DFN()
        param = model.default_parameter_values
        og_eps_p = param["Positive electrode active material volume fraction"]
        param["Positive electrode active material volume fraction"] = (
            pybamm.InputParameter("eps_p")
        )
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.solve(t_eval=[0, 1], initial_soc=0.8, inputs={"eps_p": og_eps_p})
        assert sim._built_initial_soc == 0.8

        # test having an input parameter in the ocv function
        model = pybamm.lithium_ion.SPM()
        parameter_values = model.default_parameter_values
        a = pybamm.Parameter("a")

        def ocv_with_parameter(sto):
            u_eq = (4.2 - 2.5) * (1 - sto) + 2.5
            return a * u_eq

        parameter_values.update(
            {
                "Positive electrode OCP [V]": ocv_with_parameter,
            }
        )
        parameter_values.update({"a": "[input]"})
        experiment = pybamm.Experiment(["Discharge at 1C until 2.5 V"])
        sim = pybamm.Simulation(
            model, parameter_values=parameter_values, experiment=experiment
        )
        sim.solve([0, 3600], inputs={"a": 1})

        # Test whether initial_soc works with half cell (solve)
        options = {"working electrode": "positive"}
        model = pybamm.lithium_ion.DFN(options)
        sim = pybamm.Simulation(model)
        sim.solve([0, 1], initial_soc=0.9)
        assert sim._built_initial_soc == 0.9

        # Test whether initial_soc works with half cell (build)
        options = {"working electrode": "positive"}
        model = pybamm.lithium_ion.DFN(options)
        sim = pybamm.Simulation(model)
        sim.build(initial_soc=0.9)
        assert sim._built_initial_soc == 0.9

        # Guard: initial_soc with drive cycle for half-cell (PR #3467)
        model = pybamm.lithium_ion.SPM({"working electrode": "positive"})
        param = pybamm.ParameterValues("Xu2019")
        t_data = np.linspace(0, 3600, 100)
        I_data = np.sin(t_data / 600) * 0.5 + 0.5
        param.update(
            {"Current function [A]": pybamm.Interpolant(t_data, I_data, pybamm.t)}
        )
        sim = pybamm.Simulation(model, parameter_values=param)
        sol = sim.solve([0, 600], initial_soc=0.8)
        assert len(sol.t) > 0
        assert sim._built_initial_soc == 0.8

        # Test whether initial_soc works with half cell when it is a voltage
        model = pybamm.lithium_ion.SPM({"working electrode": "positive"})
        parameter_values = model.default_parameter_values
        ucv = parameter_values["Open-circuit voltage at 100% SOC [V]"]
        parameter_values["Open-circuit voltage at 100% SOC [V]"] = ucv + 1e-12
        parameter_values["Upper voltage cut-off [V]"] = ucv + 1e-12
        options = {"working electrode": "positive"}
        parameter_values["Current function [A]"] = 0.0
        sim = pybamm.Simulation(model, parameter_values=parameter_values)
        sol = sim.solve([0, 1], initial_soc="4.1 V")
        voltage = sol["Terminal voltage [V]"].entries
        assert voltage[0] == pytest.approx(4.1, abs=1e-05)

        # test with MSMR
        model = pybamm.lithium_ion.MSMR({"number of MSMR reactions": ("6", "4")})
        param = pybamm.ParameterValues("MSMR_Example")
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.build(initial_soc=0.5)
        assert sim._built_initial_soc == 0.5

        # Test whether initial_soc works with half cell composite positive electrode
        # Use actual negative electrode parameters from Chen2020_composite
        options = {"working electrode": "positive", "particle phases": ("1", "2")}
        model = pybamm.lithium_ion.SPM(options)
        param = pybamm.ParameterValues("Chen2020_composite")

        # Map Chen2020_composite negative electrode parameters to positive electrode
        # Primary phase: Graphite (from Chen2020_composite negative primary)
        # Secondary phase: Silicon (from Chen2020_composite negative secondary)

        param.update(
            {
                # Primary phase (Graphite-like from Chen2020_composite negative)
                "Primary: Maximum concentration in positive electrode [mol.m-3]": (
                    param[
                        "Primary: Maximum concentration in negative electrode [mol.m-3]"
                    ]
                ),
                "Primary: Initial concentration in positive electrode [mol.m-3]": (
                    param[
                        "Primary: Initial concentration in negative electrode [mol.m-3]"
                    ]
                ),
                "Primary: Positive particle diffusivity [m2.s-1]": (
                    param["Primary: Negative particle diffusivity [m2.s-1]"]
                ),
                "Primary: Positive electrode OCP [V]": (
                    param["Primary: Negative electrode OCP [V]"]
                ),
                "Primary: Positive electrode active material volume fraction": (
                    param["Primary: Negative electrode active material volume fraction"]
                ),
                "Primary: Positive particle radius [m]": (
                    param["Primary: Negative particle radius [m]"]
                ),
                "Primary: Positive electrode exchange-current density [A.m-2]": (
                    param[
                        "Primary: Negative electrode exchange-current density [A.m-2]"
                    ]
                ),
                "Primary: Positive electrode OCP entropic change [V.K-1]": (
                    param["Primary: Negative electrode OCP entropic change [V.K-1]"]
                ),
                # Secondary phase (Silicon-like from Chen2020_composite negative)
                "Secondary: Maximum concentration in positive electrode [mol.m-3]": (
                    param[
                        "Secondary: Maximum concentration in negative electrode [mol.m-3]"
                    ]
                ),
                "Secondary: Initial concentration in positive electrode [mol.m-3]": (
                    param[
                        "Secondary: Initial concentration in negative electrode [mol.m-3]"
                    ]
                ),
                "Secondary: Positive particle diffusivity [m2.s-1]": (
                    param["Secondary: Negative particle diffusivity [m2.s-1]"]
                ),
                "Secondary: Positive electrode lithiation OCP [V]": (
                    param["Secondary: Negative electrode lithiation OCP [V]"]
                ),
                "Secondary: Positive electrode delithiation OCP [V]": (
                    param["Secondary: Negative electrode delithiation OCP [V]"]
                ),
                "Secondary: Positive electrode OCP [V]": (
                    param["Primary: Negative electrode OCP [V]"]
                ),
                "Secondary: Positive electrode active material volume fraction": (
                    param[
                        "Secondary: Negative electrode active material volume fraction"
                    ]
                ),
                "Secondary: Positive particle radius [m]": (
                    param["Secondary: Negative particle radius [m]"]
                ),
                "Secondary: Positive electrode exchange-current density [A.m-2]": (
                    param[
                        "Secondary: Negative electrode exchange-current density [A.m-2]"
                    ]
                ),
                "Secondary: Positive electrode OCP entropic change [V.K-1]": (
                    param["Secondary: Negative electrode OCP entropic change [V.K-1]"]
                ),
            }
        )

        # Set voltage cutoffs to match the graphite/silicon OCP range
        param["Lower voltage cut-off [V]"] = (
            0.1  # Very small number < 1e-2 as requested
        )
        param["Upper voltage cut-off [V]"] = 1.0  # Matches silicon OCP range
        param["Open-circuit voltage at 0% SOC [V]"] = 0.1
        param["Open-circuit voltage at 100% SOC [V]"] = 1.0

        # Keep other positive electrode parameters the same
        param["Positive electrode conductivity [S.m-1]"] = param[
            "Positive electrode conductivity [S.m-1]"
        ]
        param["Positive electrode porosity"] = param["Positive electrode porosity"]
        param["Positive electrode Bruggeman coefficient (electrolyte)"] = param[
            "Positive electrode Bruggeman coefficient (electrolyte)"
        ]
        param["Positive electrode Bruggeman coefficient (electrode)"] = param[
            "Positive electrode Bruggeman coefficient (electrode)"
        ]
        param["Positive electrode charge transfer coefficient"] = param[
            "Positive electrode charge transfer coefficient"
        ]
        param["Positive electrode double-layer capacity [F.m-2]"] = param[
            "Positive electrode double-layer capacity [F.m-2]"
        ]
        param["Positive electrode specific heat capacity [J.kg-1.K-1]"] = param[
            "Positive electrode specific heat capacity [J.kg-1.K-1]"
        ]
        param["Positive electrode thermal conductivity [W.m-1.K-1]"] = param[
            "Positive electrode thermal conductivity [W.m-1.K-1]"
        ]

        # Add lithium metal electrode parameters required for half-cell
        # Import the lithium metal exchange current density function
        def li_metal_electrolyte_exchange_current_density_Xu2019(c_e, c_Li, T):
            """
            Exchange-current density for Butler-Volmer reactions between li metal and LiPF6 in
            EC:DMC.
            """
            import pybamm

            m_ref = (
                3.5e-8 * pybamm.constants.F
            )  # (A/m2)(mol/m3) - includes ref concentrations
            return m_ref * c_Li**0.7 * c_e**0.3

        param.update(
            {
                "Exchange-current density for lithium metal electrode [A.m-2]": li_metal_electrolyte_exchange_current_density_Xu2019,
                "Lithium metal partial molar volume [m3.mol-1]": 1.3e-05,  # From Xu2019 parameter set
                "Lithium metal interface surface potential difference [V]": 0.0,
                "Current function [A]": 0.0,
            }
        )

        sim = pybamm.Simulation(model, parameter_values=param)
        sim.solve([0, 1], initial_soc=0.8)
        assert sim._built_initial_soc == 0.8

        # Test with initial voltage for composite half-cell
        sim = pybamm.Simulation(model, parameter_values=param)
        sol = sim.solve(
            [0, 1], initial_soc="0.15 V"
        )  # Test with voltage initialization within composite OCP range
        voltage = sol["Terminal voltage [V]"].entries
        assert voltage[0] == pytest.approx(
            0.15, abs=1e-5
        )  # More relaxed tolerance for composite electrode initialization

    def test_solve_with_initial_soc_with_input_param_in_ocv(self):
        # test having an input parameter in the ocv function
        model = pybamm.lithium_ion.SPM()
        parameter_values = model.default_parameter_values
        a = pybamm.Parameter("a")

        def ocv_with_parameter(sto):
            u_eq = (4.2 - 2.5) * (1 - sto) + 2.5
            return a * u_eq

        parameter_values.update(
            {
                "Positive electrode OCP [V]": ocv_with_parameter,
            }
        )
        parameter_values.update({"a": "[input]"})
        experiment = pybamm.Experiment(["Discharge at 1C until 2.5 V"])
        sim = pybamm.Simulation(
            model, parameter_values=parameter_values, experiment=experiment
        )
        sim.solve([0, 3600], inputs={"a": 1}, initial_soc=0.8)
        assert sim._built_initial_soc == 0.8

    def test_restricted_input_params(self):
        model = pybamm.lithium_ion.SPM()
        parameter_values = model.default_parameter_values
        parameter_values.update({"Initial temperature [K]": "[input]"})
        experiment = pybamm.Experiment(["Discharge at 1C until 2.5 V"])
        sim = pybamm.Simulation(
            model, parameter_values=parameter_values, experiment=experiment
        )
        with pytest.raises(pybamm.ModelError, match=r"Initial temperature"):
            sim.solve([0, 3600])

    def test_esoh_with_input_param(self):
        # Test that initial soc works with a relevant input parameter
        model = pybamm.lithium_ion.DFN({"working electrode": "positive"})
        param = model.default_parameter_values
        original_eps_p = param["Positive electrode active material volume fraction"]
        param["Positive electrode active material volume fraction"] = (
            pybamm.InputParameter("eps_p")
        )
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.solve(t_eval=[0, 1], initial_soc=0.8, inputs={"eps_p": original_eps_p})
        assert sim._built_initial_soc == 0.8

    def test_starting_solution(self):
        # Guard: starting_solution and last_state must work (PR #2822)
        model = pybamm.lithium_ion.SPM()
        param = pybamm.ParameterValues("Chen2020")

        exp1 = pybamm.Experiment(["Discharge at C/2 for 20 minutes"])
        sim1 = pybamm.Simulation(model, parameter_values=param, experiment=exp1)
        sol1 = sim1.solve(calc_esoh=False)

        assert sol1.last_state is not None
        assert sol1.last_state.t[-1] == pytest.approx(1200, rel=1e-3)

        exp2 = pybamm.Experiment(["Discharge at C/2 for 10 minutes"])
        sim2 = pybamm.Simulation(model, parameter_values=param, experiment=exp2)
        sol2 = sim2.solve(calc_esoh=False, starting_solution=sol1)

        assert sol2["Time [s]"].entries[-1] == pytest.approx(1800, rel=1e-3)

        Q_end_sol1 = sol1["Discharge capacity [A.h]"].data[-1]
        Q_end_sol2 = sol2["Discharge capacity [A.h]"].data[-1]
        assert Q_end_sol2 > Q_end_sol1

        # Test starting_solution with multi-step experiment
        exp3 = pybamm.Experiment(
            ["Rest for 10 minutes", "Discharge at 0.5C for 30 minutes"]
        )
        sim3 = pybamm.Simulation(model, parameter_values=param, experiment=exp3)
        sol3 = sim3.solve(starting_solution=sol1)
        assert len(sol3.t) > 0

    def test_inputs_propagate_to_initial_conditions(self):
        # Guard: inputs must propagate to IC scale evaluation (PR #5285)
        model = pybamm.lithium_ion.SPM()
        param = pybamm.ParameterValues("Chen2020")

        c_n_max = param["Maximum concentration in negative electrode [mol.m-3]"]
        param.update(
            {"Maximum concentration in negative electrode [mol.m-3]": "[input]"}
        )

        sim = pybamm.Simulation(model, parameter_values=param)
        sol1 = sim.solve(
            [0, 300],
            inputs={"Maximum concentration in negative electrode [mol.m-3]": c_n_max},
            initial_soc=0.8,
        )

        model2 = pybamm.lithium_ion.SPM()
        sim2 = pybamm.Simulation(model2, parameter_values=param)
        sim2.build()

        sim2.built_model.set_initial_conditions_from(
            sol1,
            inputs={"Maximum concentration in negative electrode [mol.m-3]": c_n_max},
        )

        sol2 = sim2.solve(
            [0, 300],
            inputs={"Maximum concentration in negative electrode [mol.m-3]": c_n_max},
        )

        assert len(sol2.t) > 0
        c_n_sol1 = sol1["X-averaged negative particle concentration [mol.m-3]"].data
        c_n = sol2["X-averaged negative particle concentration [mol.m-3]"].data
        np.testing.assert_allclose(c_n[..., 0], c_n_sol1[..., -1], rtol=1e-8, atol=1e-8)
        assert np.all(c_n > 0)
        assert np.all(c_n < c_n_max)

    def test_solve_with_inputs(self):
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        param.update({"Current function [A]": "[input]"})
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.solve(t_eval=[0, 600], inputs={"Current function [A]": 1})
        np.testing.assert_array_equal(
            sim.solution.all_inputs[0]["Current function [A]"], 1
        )

    def test_solve_with_sensitivities(self):
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        param.update({"Current function [A]": "[input]"})
        sim = pybamm.Simulation(model, parameter_values=param)
        h = 1e-6
        tmax = 600
        t_interp = np.linspace(0, tmax, 100)
        sol1 = sim.solve(
            t_eval=[0, tmax],
            t_interp=t_interp,
            inputs={"Current function [A]": 1},
            calculate_sensitivities=True,
        )

        # check that the sensitivities are stored
        assert "Current function [A]" in sol1.sensitivities

        sol2 = sim.solve(
            t_eval=[0, tmax], t_interp=t_interp, inputs={"Current function [A]": 1 + h}
        )

        # check that the sensitivities are not stored
        assert "Current function [A]" not in sol2.sensitivities

        # check that the sensitivities are roughly correct
        np.testing.assert_allclose(
            sol1["Terminal voltage [V]"].entries
            + h
            * sol1["Terminal voltage [V]"]
            .sensitivities["Current function [A]"]
            .flatten(),
            sol2["Terminal voltage [V]"].entries,
            rtol=5e-6,
            atol=2e-5,
        )

    def test_step_with_inputs(self):
        dt = 0.001
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        param.update({"Current function [A]": "[input]"})
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.step(
            dt, inputs={"Current function [A]": 1}
        )  # 1 step stores first 12 points
        assert sim.solution.t.size == 12
        assert sim.solution.all_ys[0][0, :].size == 12
        assert sim.solution.t[0] == 0
        assert sim.solution.t[-1] == dt
        np.testing.assert_array_equal(
            sim.solution.all_inputs[0]["Current function [A]"], 1
        )
        sim.step(
            dt, inputs={"Current function [A]": 2}
        )  # automatically append the next step
        assert concatenated_states(sim.solution.all_ys)[0, :].size == 24
        np.testing.assert_allclose(
            [sim.solution.t[0], sim.solution.t[-1]],
            np.array([0, 2 * dt]),
            rtol=1e-7,
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            sim.solution.all_inputs[1]["Current function [A]"], 2
        )

    def test_time_varying_input_function(self):
        tf = 20.0

        def oscillating(t):
            return 3.6 + 0.1 * np.sin(2 * np.pi * t / tf)

        model = pybamm.lithium_ion.SPM()

        operating_modes = {
            "Current [A]": pybamm.step.current,
            "C-rate": pybamm.step.c_rate,
            "Voltage [V]": pybamm.step.voltage,
            "Power [W]": pybamm.step.power,
        }
        for name, operating_mode in operating_modes.items():
            step = operating_mode(oscillating, duration=tf / 2)
            experiment = pybamm.Experiment([step, step], period=f"{tf / 100} seconds")

            solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-8)
            sim = pybamm.Simulation(model, experiment=experiment, solver=solver)
            sim.solve()
            for sol in sim.solution.sub_solutions:
                t0 = sol.t[0]
                np.testing.assert_allclose(
                    sol[name].entries,
                    np.array(oscillating(sol.t - t0)),
                    rtol=1e-7,
                    atol=1e-6,
                )

            # check improper inputs
            for x in (np.nan, np.inf):

                def f(t, x=x):
                    return x + t

                with pytest.raises(ValueError):
                    operating_mode(f)

            def g(t, y):
                return t

            with pytest.raises(TypeError):
                operating_mode(g)

    def test_save_load(self, tmp_path):
        test_name = tmp_path / "tests.pickle"

        model = pybamm.lead_acid.LOQS()
        model.use_jacobian = True
        sim = pybamm.Simulation(model)

        sim.save(test_name)
        sim_load = pybamm.load_sim(test_name)
        assert sim.model.name == sim_load.model.name

        # Save after solving
        sim.solve([0, 600])
        sim.save(test_name)
        sim_load = pybamm.load_sim(test_name)
        assert sim.model.name == sim_load.model.name

        # with python format
        model.convert_to_format = "python"
        sim = pybamm.Simulation(model)
        sim.solve([0, 600])
        with pytest.raises(
            NotImplementedError,
            match=r"Cannot save simulation if model format is python",
        ):
            sim.save(test_name)

    def test_load_param(self, tmp_path):
        filename = str(tmp_path / "test.pkl")
        model = pybamm.lithium_ion.SPM()
        params = pybamm.ParameterValues("Chen2020")
        sim = pybamm.Simulation(model, parameter_values=params)
        sim.solve([0, 3600])
        sim.save(filename)
        pkl_obj = pybamm.load_sim(filename)
        assert (
            "graphite_LGM50_electrolyte_exchange_current_density_Chen2020"
            == pkl_obj.parameter_values[
                "Negative electrode exchange-current density [A.m-2]"
            ].__name__
        )

    def test_save_load_dae(self, tmp_path):
        test_name = tmp_path / "test.pickle"

        model = pybamm.lead_acid.LOQS({"surface form": "algebraic"})
        model.use_jacobian = True
        sim = pybamm.Simulation(model)

        # save after solving
        sim.solve([0, 600])
        sim.save(test_name)
        sim_load = pybamm.load_sim(test_name)
        assert sim.model.name == sim_load.model.name

        # with Casadi format & experiment
        model.convert_to_format = "casadi"
        sim = pybamm.Simulation(
            model,
            experiment="Discharge at 1C for 20 minutes",
        )
        sim.solve([0, 600])
        sim.save(test_name)
        sim_load = pybamm.load_sim(test_name)
        assert sim.model.name == sim_load.model.name

    def test_save_load_model(self):
        model = pybamm.lead_acid.LOQS({"surface form": "algebraic"})
        model.use_jacobian = True
        sim = pybamm.Simulation(model)

        # test exception if not discretised
        with pytest.raises(NotImplementedError):
            sim.save_model("sim_save")

        # save after solving
        sim.solve([0, 600])
        sim.save_model("sim_save")

        # load model
        saved_model = pybamm.load_model("sim_save.json")

        assert model.options == saved_model.options

        os.remove("sim_save.json")

    def test_save_load_outvars(self, tmp_path):
        filename = str(tmp_path / "test.pkl")
        model = pybamm.lithium_ion.SPM()
        solver = pybamm.IDAKLUSolver(output_variables=["Voltage [V]"])
        sim = pybamm.Simulation(model, solver=solver)
        sim.solve([0, 600])
        sim.save(filename)
        pkl_obj = pybamm.load_sim(filename)
        assert list(pkl_obj.solver.output_variables) == ["Voltage [V]"]

    def test_plot(self):
        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())

        # test exception if not solved
        with pytest.raises(ValueError):
            sim.plot()

        # now solve and plot
        t_eval = np.linspace(0, 100, 5)
        sim.solve(t_eval=t_eval)
        sim.plot(show_plot=False)

    def test_create_gif(self, tmp_path):
        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
        with pytest.raises(
            ValueError, match=r"The simulation has not been solved yet."
        ):
            sim.create_gif()
        sim.solve(t_eval=[0, 10])

        # Create a temporary file name
        test_file = tmp_path / "test_sim.gif"

        # create a GIF without calling the plot method
        sim.create_gif(number_of_images=3, duration=1, output_filename=test_file)

        # call the plot method before creating the GIF
        sim.plot(show_plot=False)
        sim.create_gif(number_of_images=3, duration=1, output_filename=test_file)

    @pytest.mark.skipif(
        no_internet_connection(),
        reason="Network not available to download files from registry",
    )
    def test_drive_cycle_interpolant(self):
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        # Import drive cycle from file
        data_loader = pybamm.DataLoader()
        drive_cycle = np.loadtxt(
            pybamm.get_parameters_filepath(data_loader.get_data("US06.csv")),
            delimiter=",",
        )

        current_interpolant = pybamm.Interpolant(
            drive_cycle[:, 0], drive_cycle[:, 1], pybamm.t
        )

        param["Current function [A]"] = current_interpolant

        time_data = drive_cycle[:, 0]

        sim = pybamm.Simulation(model, parameter_values=param)

        # check solution is returned at the times in the data
        sim.solve()
        i = 0
        for t in time_data:
            while abs(sim.solution.t[i] - t) < 1e-6:
                i += 1
                assert i < len(sim.solution.t)

    def test_esoh_model_ignores_drive_cycle_whatever_its_name(self):
        options = {"working electrode": "positive"}
        model = pybamm.lithium_ion.SPM(options)
        parameter_values = model.default_parameter_values
        parameter_values["Current function [A]"] = pybamm.Interpolant(
            np.array([0.0, 10.0, 20.0]), np.array([0.0, 1.0, 0.0]), pybamm.t
        )
        inputs = {"Q_w": parameter_values.evaluate(model.param.p.prim.Q_init)}
        x_100 = []
        for name in ["ElectrodeSOH model", "Half-cell balance"]:
            esoh_model = pybamm.lithium_ion.ElectrodeSOHHalfCell(name, options=options)
            sim = pybamm.Simulation(esoh_model, parameter_values=parameter_values)
            assert sim.operating_mode == sim.MODE_DRIVE_CYCLE
            # A drive-cycle t_eval check would raise a SolverWarning here
            x_100.append(sim.solve([0], inputs=inputs)["x_100"].data[0])
        np.testing.assert_allclose(x_100[0], x_100[1])

    def test_drive_cycle_t_eval_warnings_for_missing_points_and_resolution(self):
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        drive_cycle = np.array([[0.0, 0.0], [1.0, 0.5], [2.0, -0.5]])
        param["Current function [A]"] = pybamm.Interpolant(
            drive_cycle[:, 0], drive_cycle[:, 1], pybamm.t
        )
        sim = pybamm.Simulation(
            model, parameter_values=param, solver=pybamm.CasadiSolver()
        )

        with pytest.warns(pybamm.SolverWarning) as warnings_record:
            sim.solve(t_eval=np.array([0.0, 2.0]))

        warning_messages = [str(warning.message) for warning in warnings_record]
        assert any(
            "t_eval does not contain all of the time points in the data" in message
            for message in warning_messages
        )
        assert any(
            "largest timestep in t_eval" in message for message in warning_messages
        )

    # Test with an ODE and DAE model
    @pytest.mark.parametrize(
        "model", [pybamm.lithium_ion.SPM(), pybamm.lithium_ion.DFN()]
    )
    def test_heaviside_current(self, model):
        def car_current(t):
            current = (
                1 * (t <= 1000)
                - 0.5 * (1000 < t) * (t < 1500)
                + 0.5 * (2000 < t)
                + 5 * (t >= 3601)
            )
            return current

        def prevfloat(t):
            return np.nextafter(np.float64(t), -np.inf)

        def nextfloat(t):
            return np.nextafter(np.float64(t), np.inf)

        t_eval = [0.0, 3600.0]

        t_nodes = np.array(
            [
                0.0,  # t_eval[0]
                1000.0,  # t <= 1000
                nextfloat(1000.0),  # t <= 1000
                prevfloat(1500.0),  # t < 1500
                1500.0,  # t < 1500
                2000.0,  # 2000 < t
                nextfloat(2000.0),  # 2000 < t
                3600.0,  # t_eval[-1]
            ]
        )

        param = model.default_parameter_values
        param["Current function [A]"] = car_current

        sim = pybamm.Simulation(model, parameter_values=param)

        # Set t_interp to t_eval to only return the breakpoints
        sol = sim.solve(t_eval, t_interp=t_eval)

        np.testing.assert_array_equal(sol.t, t_nodes)
        # Make sure t_eval is not modified
        assert t_eval == [0.0, 3600.0]

        current = sim.solution["Current [A]"]

        for t_node in t_nodes:
            assert current(t_node) == pytest.approx(car_current(t_node))

    # Test with an ODE and DAE model
    @pytest.mark.parametrize(
        "model", [pybamm.lithium_ion.SPM(), pybamm.lithium_ion.DFN()]
    )
    def test_modulo_current(self, model):
        dt = 1.0

        def sawtooth_current(t):
            return t % dt

        def prevfloat(t):
            return np.nextafter(np.float64(t), -np.inf)

        t_eval = [0.0, 10.5]

        t_nodes = np.arange(0.0, 10.5 + dt, dt)
        t_nodes = np.concatenate(
            [
                t_nodes,
                prevfloat(t_nodes),
                t_eval,
            ]
        )

        # Filter out all points not within t_eval
        t_nodes = t_nodes[(t_nodes >= t_eval[0]) & (t_nodes <= t_eval[1])]

        t_nodes = np.sort(np.unique(t_nodes))

        param = model.default_parameter_values
        param["Current function [A]"] = sawtooth_current

        sim = pybamm.Simulation(model, parameter_values=param)

        # Set t_interp to t_eval to only return the breakpoints
        sol = sim.solve(t_eval, t_interp=t_eval)

        np.testing.assert_array_equal(sol.t, t_nodes)
        # Make sure t_eval is not modified
        assert t_eval == [0.0, 10.5]

        current = sim.solution["Current [A]"]

        for t_node in t_nodes:
            assert current(t_node) == pytest.approx(sawtooth_current(t_node))

    def test_filter_discontinuities_simple(self):
        t_eval = [0.0, 3.0, 10.0]
        t_discon = [-5.0, 0.0, 1.0, 3.0, 3.0, 5.0, 10.0, 12.0]

        result = BaseSolver.filter_discontinuities(t_discon, t_eval)
        expected = np.array([1.0, 3.0, 5.0])

        # Exclusive of endpoints
        t_eval_endpoints = [t_eval[0], t_eval[-1]]
        assert all(t not in result for t in t_eval_endpoints)

        np.testing.assert_array_equal(result, expected)

    def test_t_eval(self):
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model)

        # test no t_eval
        with pytest.raises(pybamm.SolverError, match=r"'t_eval' must be provided"):
            sim.solve()

        # test t_eval list of length != 2
        with pytest.raises(pybamm.SolverError, match=r"'t_eval' can be provided"):
            sim.solve(t_eval=[0, 1, 2])

    def test_battery_model_with_input_height(self):
        parameter_values = pybamm.ParameterValues("Marquis2019")
        model = pybamm.lithium_ion.SPM()
        parameter_values.update({"Electrode height [m]": "[input]"})
        # solve model for 1 minute
        t_eval = np.linspace(0, 60, 11)
        inputs = {"Electrode height [m]": 0.2}
        sim = pybamm.Simulation(model=model, parameter_values=parameter_values)
        sim.solve(t_eval=t_eval, inputs=inputs)

    def test_geometry_input_sensitivities_need_symbolic_submesh(self):
        name = "Negative electrode thickness [m]"
        value = pybamm.ParameterValues("Chen2020")[name]
        t_interp = np.linspace(0, 600, 11)

        def solve(submesh_types, thickness, calculate_sensitivities):
            parameter_values = pybamm.ParameterValues("Chen2020")
            parameter_values.update({name: "[input]"})
            sim = pybamm.Simulation(
                pybamm.lithium_ion.SPM(),
                parameter_values=parameter_values,
                submesh_types=submesh_types,
                solver=pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12),
            )
            return sim.solve(
                [0, 600],
                inputs={name: thickness},
                calculate_sensitivities=calculate_sensitivities,
                t_interp=t_interp,
            )

        submesh_types = pybamm.lithium_ion.SPM().default_submesh_types
        with pytest.raises(
            pybamm.GeometryError,
            match=r"'negative electrode' \(Uniform1DSubMesh\) depends on "
            r"\['Negative electrode thickness \[m\]'\].*SymbolicUniform1DSubMesh",
        ):
            solve(submesh_types, value, True)

        for domain in ["negative electrode", "separator", "positive electrode"]:
            submesh_types[domain] = pybamm.SymbolicUniform1DSubMesh
        sensitivity = solve(submesh_types, value, True)["Voltage [V]"].sensitivities
        h = 1e-4 * value
        voltage_plus = solve(submesh_types, value + h, False)["Voltage [V]"]
        voltage_minus = solve(submesh_types, value - h, False)["Voltage [V]"]
        np.testing.assert_allclose(
            sensitivity[name].ravel(),
            (voltage_plus(t_interp) - voltage_minus(t_interp)) / (2 * h),
            rtol=1e-5,
            atol=1e-3,
        )

    def test_simulation_cannot_force_calc_esoh(self):
        model = pybamm.BaseModel()
        v = pybamm.Variable("v")
        model.rhs = {v: -v}
        model.initial_conditions = {v: 1}
        sim = pybamm.Simulation(model)

        with pytest.warns(
            UserWarning, match=r"Model is not suitable for calculating eSOH"
        ):
            sim.solve([0, 1], calc_esoh=True)

    def test_error_solve_with_multiple_inputs_and_experiment(self):
        experiment = pybamm.Experiment([("Charge at 1C for 1 hour")])
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model, experiment=experiment)
        parameter_loop = [
            {"Current function [A]": 2},
            {"Current function [A]": 4},
        ]
        with pytest.raises(
            pybamm.SolverError,
            match="list of input sets is not supported with experiments",
        ):
            sim.solve(inputs=parameter_loop)

    def test_cache_esoh_half_cell(self):
        options = {"working electrode": "positive"}
        model = pybamm.lithium_ion.SPM(options)
        param = model.default_parameter_values
        param["Current function [A]"] = "[input]"
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=True)

        sim.solve([0, 1], initial_soc=0.8, inputs={"Current function [A]": 0.01})
        fp1 = sim._esoh_fingerprint
        sim.solve([0, 1], initial_soc=0.8, inputs={"Current function [A]": 0.02})
        fp2 = sim._esoh_fingerprint
        # Current doesn't affect half-cell eSOH, fingerprint shouldn't change
        assert fp1 is fp2

    def test_cache_esoh_msmr(self):
        options = {
            "open-circuit potential": "MSMR",
            "particle": "MSMR",
            "number of MSMR reactions": ("6", "4"),
            "intercalation kinetics": "MSMR",
        }
        model = pybamm.lithium_ion.SPM(options)
        param = pybamm.ParameterValues("MSMR_Example")
        param["Current function [A]"] = "[input]"
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=True)

        sim.solve([0, 1], initial_soc=0.5, inputs={"Current function [A]": 1.0})
        fp1 = sim._esoh_fingerprint
        sim.solve([0, 1], initial_soc=0.5, inputs={"Current function [A]": 2.0})
        fp2 = sim._esoh_fingerprint
        assert fp1 is fp2

    def test_cache_esoh_composite(self):
        options = {"particle phases": ("2", "1")}
        model = pybamm.lithium_ion.SPM(options=options)
        param = pybamm.ParameterValues("Chen2020_composite")
        param.update(
            {
                "Secondary: Initial concentration in negative electrode "
                "[mol.m-3]": 2.3512e05
            }
        )
        param["Current function [A]"] = "[input]"
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=True)

        sim.solve([0, 1], initial_soc=0.8, inputs={"Current function [A]": 1.0})
        fp1 = sim._esoh_fingerprint
        sim.solve([0, 1], initial_soc=0.8, inputs={"Current function [A]": 2.0})
        fp2 = sim._esoh_fingerprint
        assert fp1 is fp2

    def test_cache_esoh_with_hysteresis(self):
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "current sigmoid"), "single"),
        }
        model = pybamm.lithium_ion.SPM(options=options)
        param = pybamm.ParameterValues("Chen2020_composite")
        param.update(
            {
                "Secondary: Initial concentration in negative electrode "
                "[mol.m-3]": 2.3512e05
            }
        )
        param["Current function [A]"] = "[input]"
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=True)

        sim.solve(
            [0, 1],
            initial_soc=0.8,
            direction="discharge",
            inputs={"Current function [A]": 1.0},
        )
        fp1 = sim._esoh_fingerprint
        sim.solve(
            [0, 1],
            initial_soc=0.8,
            direction="discharge",
            inputs={"Current function [A]": 2.0},
        )
        fp2 = sim._esoh_fingerprint
        assert fp1 is fp2

        # Changing direction should invalidate the cache
        sim.solve(
            [0, 1],
            initial_soc=0.8,
            direction="charge",
            inputs={"Current function [A]": 2.0},
        )
        fp3 = sim._esoh_fingerprint
        assert fp2 != fp3

    @pytest.mark.parametrize("cache_esoh", [True, False])
    @pytest.mark.parametrize("h0", [-1, -0.5, 0, 1])
    def test_initial_voltage_keeps_initial_hysteresis_state_composite(
        self, h0, cache_esoh
    ):
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "one-state hysteresis"), "single"),
        }
        model = pybamm.lithium_ion.SPM(options=options)
        param = pybamm.ParameterValues("Chen2020_composite")
        param.update(
            {
                "Secondary: Negative particle lithiation hysteresis decay rate": 10,
                "Secondary: Negative particle delithiation hysteresis decay rate": 10,
                "Secondary: Initial hysteresis state in negative electrode": h0,
                "Current function [A]": 0,
            },
        )
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=cache_esoh)

        sol = sim.solve([0, 1], initial_soc="3.9 V")

        h = sol["X-averaged negative electrode secondary hysteresis state"]
        assert h(0) == pytest.approx(h0)
        assert sol["Voltage [V]"](0) == pytest.approx(3.9, abs=1e-4)

    @pytest.mark.parametrize("h0", [-1, 1])
    def test_initial_soc_starts_composite_at_rest(self, h0):
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "one-state hysteresis"), "single"),
        }
        model = pybamm.lithium_ion.SPM(options=options)
        param = pybamm.ParameterValues("Chen2020_composite")
        param.update(
            {
                "Secondary: Negative particle lithiation hysteresis decay rate": 10,
                "Secondary: Negative particle delithiation hysteresis decay rate": 10,
                "Secondary: Initial hysteresis state in negative electrode": h0,
                "Current function [A]": 0,
            },
        )
        sim = pybamm.Simulation(model, parameter_values=param)

        sol = sim.solve([0, 3600], initial_soc=0.5)

        # The phases start in equilibrium, so no current flows between them at rest
        V = sol["Voltage [V]"]
        assert V(3600) == pytest.approx(V(0), abs=1e-5)

    @pytest.mark.parametrize("cache_esoh", [True, False])
    def test_initial_soc_composite_hysteresis_state_unset(self, cache_esoh):
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "one-state hysteresis"), "single"),
        }
        model = pybamm.lithium_ion.SPM(options=options)
        param = pybamm.ParameterValues("Chen2020_composite")
        param.update(
            {
                "Secondary: Negative particle lithiation hysteresis decay rate": 10,
                "Secondary: Negative particle delithiation hysteresis decay rate": 10,
            },
        )
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=cache_esoh)

        sol = sim.solve([0, 1], initial_soc=0.5)

        h = sol["X-averaged negative electrode secondary hysteresis state"]
        assert h(0) == pytest.approx(0)

    def test_cache_esoh_composite_initial_hysteresis_state_change(self):
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "one-state hysteresis"), "single"),
        }
        model = pybamm.lithium_ion.SPM(options=options)
        param = pybamm.ParameterValues("Chen2020_composite")
        name = "Secondary: Initial hysteresis state in negative electrode"
        param.update(
            {
                "Secondary: Negative particle lithiation hysteresis decay rate": 10,
                "Secondary: Negative particle delithiation hysteresis decay rate": 10,
                name: -1,
                "Current function [A]": 0,
            },
        )
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.solve([0, 1], initial_soc=0.5)

        param.update({name: 1})
        sol = sim.solve([0, 3600], initial_soc=0.5)

        # The split is solved again on the new initial hysteresis state
        V = sol["Voltage [V]"]
        assert V(3600) == pytest.approx(V(0), abs=1e-5)

    def test_cache_esoh_parameter_change_in_place(self):
        model = pybamm.lithium_ion.SPM()
        param = pybamm.ParameterValues("Chen2020")
        sim = pybamm.Simulation(model, parameter_values=param)
        sim.solve([0, 1], initial_soc=0.5)

        name = "Initial concentration in positive electrode [mol.m-3]"
        param.update({name: 0.9 * param[name]})
        sol = sim.solve([0, 1], initial_soc=0.5)

        fresh = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), parameter_values=param.copy()
        ).solve([0, 1], initial_soc=0.5)
        assert sol["Voltage [V]"](0) == pytest.approx(fresh["Voltage [V]"](0))

    @pytest.mark.parametrize("cache_esoh", [True, False])
    @pytest.mark.parametrize("h0", [-1, 0.5])
    def test_initial_voltage_keeps_initial_hysteresis_state(self, h0, cache_esoh):
        options = {"open-circuit potential": ("one-state hysteresis", "single")}
        model = pybamm.lithium_ion.SPM(options=options)
        param = pybamm.ParameterValues("Chen2020")
        U = param["Negative electrode OCP [V]"]
        param.update(
            {
                "Negative electrode lithiation OCP [V]": lambda sto: U(sto) - 0.05,
                "Negative electrode delithiation OCP [V]": lambda sto: U(sto) + 0.05,
                "Negative particle lithiation hysteresis decay rate": 10,
                "Negative particle delithiation hysteresis decay rate": 10,
                "Initial hysteresis state in negative electrode": h0,
                "Current function [A]": 0,
            },
        )
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=cache_esoh)

        sol = sim.solve([0, 1], initial_soc="3.9 V")

        h = sol["X-averaged negative electrode hysteresis state"]
        assert h(0) == pytest.approx(h0)
        assert sol["Voltage [V]"](0) == pytest.approx(3.9, abs=1e-4)

    def test_cache_esoh_initial_hysteresis_state_change(self):
        options = {"open-circuit potential": ("one-state hysteresis", "single")}
        model = pybamm.lithium_ion.SPM(options=options)
        param = pybamm.ParameterValues("Chen2020")
        U = param["Negative electrode OCP [V]"]
        param.update(
            {
                "Negative electrode lithiation OCP [V]": lambda sto: U(sto) - 0.05,
                "Negative electrode delithiation OCP [V]": lambda sto: U(sto) + 0.05,
                "Negative particle lithiation hysteresis decay rate": 10,
                "Negative particle delithiation hysteresis decay rate": 10,
                "Initial hysteresis state in negative electrode": "[input]",
                "Current function [A]": 0,
            },
        )
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=True)

        for h0 in [-1, 1]:
            sol = sim.solve(
                [0, 1],
                initial_soc="3.9 V",
                inputs={"Initial hysteresis state in negative electrode": h0},
            )
            h = sol["X-averaged negative electrode hysteresis state"]
            assert h(0) == pytest.approx(h0)
            assert sol["Voltage [V]"](0) == pytest.approx(3.9, abs=1e-4)

    def test_initial_hysteresis_state_from_direction_is_not_kept(self):
        options = {"open-circuit potential": ("one-state hysteresis", "single")}
        param = pybamm.ParameterValues("Chen2020")
        U = param["Negative electrode OCP [V]"]
        param.update(
            {
                "Negative electrode lithiation OCP [V]": lambda sto: U(sto) - 0.05,
                "Negative electrode delithiation OCP [V]": lambda sto: U(sto) + 0.05,
            }
        )
        name = "Initial hysteresis state in negative electrode"

        # A state written by a call with a direction is reset by a call without one,
        # including on a copy
        param.set_initial_state(0.5, direction="charge", options=options)
        assert param[name] == -1
        param_copy = param.copy()
        param_copy.set_initial_state("3.9 V", options=options)
        assert param_copy[name] == 0
        param.set_initial_state("3.9 V", options=options)
        assert param[name] == 0

        # A state the user sets after a call with a direction is kept
        param.set_initial_state(0.5, direction="charge", options=options)
        param.update({name: -1})
        param.set_initial_state("3.9 V", options=options)
        assert param[name] == -1

    def test_cache_esoh_fallback_path(self):
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        param["Current function [A]"] = "[input]"
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=True)

        # Sabotage model.param to force the fingerprint function to raise
        original_param = sim._model.param
        sim._model.param = None

        # Should not raise -- falls back to raw inputs
        sim.solve([0, 1], initial_soc=0.8, inputs={"Current function [A]": 1.0})
        fp1 = sim._esoh_fingerprint
        assert fp1 is not None

        # With different input, fallback fingerprint should differ
        sim.solve([0, 1], initial_soc=0.8, inputs={"Current function [A]": 2.0})
        fp2 = sim._esoh_fingerprint
        assert fp1 != fp2

        sim._model.param = original_param

    def test_cache_esoh_numpy_array_inputs(self):
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        param["Current function [A]"] = "[input]"
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=True)

        # numpy array values should not crash the fingerprint comparison
        sim.solve(
            [0, 1],
            initial_soc=0.8,
            inputs={"Current function [A]": np.array([1.0])},
        )
        fp1 = sim._esoh_fingerprint
        sim.solve(
            [0, 1],
            initial_soc=0.8,
            inputs={"Current function [A]": np.array([1.0])},
        )
        fp2 = sim._esoh_fingerprint
        # Should not crash and fingerprints should match
        assert fp1 is fp2

    def test_cache_esoh_numpy_array_fallback(self):
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        param["Current function [A]"] = "[input]"
        sim = pybamm.Simulation(model, parameter_values=param, cache_esoh=True)

        # Sabotage to force fallback with numpy arrays
        original_param = sim._model.param
        sim._model.param = None

        sim.solve(
            [0, 1],
            initial_soc=0.8,
            inputs={"Current function [A]": np.array([1.0])},
        )
        fp1 = sim._esoh_fingerprint

        sim.solve(
            [0, 1],
            initial_soc=0.8,
            inputs={"Current function [A]": np.array([1.0])},
        )
        fp2 = sim._esoh_fingerprint
        # Must not crash (the original numpy bug) and fingerprints should match
        assert fp1 is fp2

        sim._model.param = original_param

    @pytest.mark.parametrize("cache_esoh", [True, False])
    @pytest.mark.parametrize("experiment", [None, ["Rest for 1 minute"]])
    @pytest.mark.parametrize("initial_soc", [0.4, "3.6 V"])
    def test_initial_soc_equivalent_circuit(self, initial_soc, experiment, cache_esoh):
        model = pybamm.equivalent_circuit.Thevenin()
        parameter_values = model.default_parameter_values
        expected = pybamm.equivalent_circuit.set_initial_state(
            initial_soc, parameter_values, inplace=False
        )["Initial SoC"]
        # parameter values built from a dict are not tagged as an ECM set, so the
        # model decides how the initial state is set
        for values in [
            parameter_values,
            pybamm.ParameterValues(dict(parameter_values)),
        ]:
            sim = pybamm.Simulation(
                model,
                parameter_values=values,
                experiment=experiment,
                cache_esoh=cache_esoh,
            )
            t_eval = None if experiment else [0, 60]
            solution = sim.solve(t_eval, initial_soc=initial_soc)
            np.testing.assert_allclose(solution["SoC"](0), expected)

    def test_initial_soc_equivalent_circuit_resolve(self):
        model = pybamm.equivalent_circuit.Thevenin()
        parameter_values = model.default_parameter_values
        ocv = parameter_values["Open-circuit voltage [V]"]
        parameter_values["Open-circuit voltage [V]"] = lambda soc: (
            ocv(soc) + pybamm.InputParameter("OCV shift [V]")
        )
        sim = pybamm.Simulation(model, parameter_values=parameter_values)
        # the initial state follows changes to initial_soc and to the inputs of the
        # open-circuit voltage
        for initial_soc, shift in [
            (0.4, 0),
            ("3.6 V", 0),
            ("3.6 V", 0.05),
            (0.4, 0.05),
        ]:
            inputs = {"OCV shift [V]": shift}
            expected = pybamm.equivalent_circuit.set_initial_state(
                initial_soc, parameter_values, inplace=False, inputs=inputs
            )["Initial SoC"]
            solution = sim.solve([0, 60], initial_soc=initial_soc, inputs=inputs)
            np.testing.assert_allclose(solution["SoC"](0), expected)

    def test_initial_soc_regular_model(self):
        model = pybamm.lithium_ion.SPM()
        param = model.default_parameter_values
        param["Current function [A]"] = 0.0

        sim = pybamm.Simulation(model, parameter_values=param)
        sol = sim.solve([0, 1], initial_soc=0.5)
        assert sim._built_initial_soc == 0.5

        sim = pybamm.Simulation(model, parameter_values=param)
        sol = sim.solve([0, 1], initial_soc="4.0 V")
        voltage = sol["Terminal voltage [V]"].entries
        assert voltage[0] == pytest.approx(4.0, abs=1e-3)

    def test_initial_soc_composite_model(self):
        options = {"particle phases": ("2", "1")}
        model = pybamm.lithium_ion.SPM(options=options)
        param = pybamm.ParameterValues("Chen2020_composite")
        param.update(
            {
                "Secondary: Initial concentration in negative electrode "
                "[mol.m-3]": 2.3512e05
            }
        )
        param["Current function [A]"] = 0.0

        sim = pybamm.Simulation(model, parameter_values=param)
        sol = sim.solve([0, 1], initial_soc=0.5)
        assert sim._built_initial_soc == 0.5

        sim = pybamm.Simulation(model, parameter_values=param)
        sol = sim.solve([0, 1], initial_soc="3.8 V")
        voltage = sol["Terminal voltage [V]"].entries
        assert voltage[0] == pytest.approx(3.8, abs=1e-3)

    def test_initial_soc_half_cell_model(self):
        options = {"working electrode": "positive"}
        model = pybamm.lithium_ion.SPM(options)
        param = model.default_parameter_values
        param["Current function [A]"] = 0.0

        sim = pybamm.Simulation(model, parameter_values=param)
        sol = sim.solve([0, 1], initial_soc=0.5)
        assert sim._built_initial_soc == 0.5

        sim = pybamm.Simulation(model, parameter_values=param)
        sol = sim.solve([0, 1], initial_soc="4.0 V")
        voltage = sol["Terminal voltage [V]"].entries
        assert voltage[0] == pytest.approx(4.0, abs=1e-3)

    def test_initial_conditions_update_with_changed_inputs(self):
        model = pybamm.lithium_ion.SPM()
        param = pybamm.ParameterValues("Chen2020")
        param["Negative electrode active material volume fraction"] = (
            pybamm.InputParameter("eps_s_n")
        )
        experiment = pybamm.Experiment(["Rest for 1 hour"])
        sim = pybamm.Simulation(model, parameter_values=param, experiment=experiment)

        sol1 = sim.solve(inputs={"eps_s_n": 0.6}, initial_soc=0.5)
        ic1 = sol1["X-averaged negative particle surface concentration"].data[0]

        sol2 = sim.solve(inputs={"eps_s_n": 0.9}, initial_soc=0.5)
        ic2 = sol2["X-averaged negative particle surface concentration"].data[0]

        # ICs must differ when inputs differ, even at the same SOC
        assert ic1 != ic2

        # Verify against reference: override parameter directly
        param_ref = pybamm.ParameterValues("Chen2020")
        param_ref["Negative electrode active material volume fraction"] = 0.6
        sim_ref = pybamm.Simulation(
            model, parameter_values=param_ref, experiment=experiment
        )
        sol_ref = sim_ref.solve(initial_soc=0.5)
        ic_ref = sol_ref["X-averaged negative particle surface concentration"].data[0]
        np.testing.assert_allclose(ic1, ic_ref, rtol=1e-10)

    def test_initial_conditions_update_same_soc_same_inputs(self):
        model = pybamm.lithium_ion.SPM()
        param = pybamm.ParameterValues("Chen2020")
        param["Negative electrode active material volume fraction"] = (
            pybamm.InputParameter("eps_s_n")
        )
        experiment = pybamm.Experiment(["Rest for 1 hour"])
        sim = pybamm.Simulation(model, parameter_values=param, experiment=experiment)

        sim.solve(inputs={"eps_s_n": 0.6}, initial_soc=0.5)
        # After first solve, IC rebuild flag should be cleared
        assert sim._needs_ic_rebuild is False

        # Solving again with same inputs+SOC should not trigger rebuild
        sim.solve(inputs={"eps_s_n": 0.6}, initial_soc=0.5)
        assert sim._needs_ic_rebuild is False

    def test_should_save_cycle_first_and_last(self):
        # First and last cycle always saved
        assert pybamm.Simulation._should_save_cycle(1, 10, 0, 5) is True
        assert pybamm.Simulation._should_save_cycle(10, 10, 0, 5) is True

    def test_should_save_cycle_none_saves_all(self):
        assert pybamm.Simulation._should_save_cycle(5, 10, 0, None) is True

    def test_should_save_cycle_list(self):
        assert pybamm.Simulation._should_save_cycle(3, 10, 0, [3, 6, 9]) is True
        assert pybamm.Simulation._should_save_cycle(4, 10, 0, [3, 6, 9]) is False

    def test_should_save_cycle_list_with_offset(self):
        # cycle_num=2, offset=1 -> effective cycle 3
        assert pybamm.Simulation._should_save_cycle(2, 10, 1, [3, 6]) is True
        assert pybamm.Simulation._should_save_cycle(2, 10, 0, [3, 6]) is False

    def test_should_save_cycle_int_modulo(self):
        assert pybamm.Simulation._should_save_cycle(4, 10, 0, 2) is True  # 4%2==0
        assert pybamm.Simulation._should_save_cycle(3, 10, 0, 2) is False  # 3%2==1

    def test_should_save_cycle_int_with_offset(self):
        # cycle_num=3, offset=1 -> effective 4, 4%2==0
        assert pybamm.Simulation._should_save_cycle(3, 10, 1, 2) is True

    def test_normalise_experiment_model_mode_invalid(self):
        with pytest.raises(ValueError, match="experiment_model_mode"):
            pybamm.Simulation._normalise_experiment_model_mode("invalid")

    def test_normalise_experiment_model_mode_valid(self):
        assert pybamm.Simulation._normalise_experiment_model_mode("legacy") == "legacy"
        assert (
            pybamm.Simulation._normalise_experiment_model_mode("unified") == "unified"
        )

    def test_experiment_can_use_unified_model_ode_solver(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        # ScipySolver is an ODE solver, which blocks unified model
        sim = pybamm.Simulation(model, experiment=exp, solver=pybamm.ScipySolver())
        blockers = sim._get_unified_experiment_model_blockers()
        assert any("DAE-capable" in b for b in blockers)

    def test_get_built_experiment_model_unified(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        # Manually set up unified mode state
        sentinel = object()
        sim._experiment_uses_unified_model = True
        sim._built_experiment_model = sentinel
        assert sim._get_built_experiment_model("any_key") is sentinel

    def test_get_built_experiment_solver_unified(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        sentinel = object()
        sim._experiment_uses_unified_model = True
        sim._built_experiment_solver = sentinel
        assert sim._get_built_experiment_solver("any_key") is sentinel

    def test_get_state_mapper_for_empty_solution(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        empty = pybamm.EmptySolution()
        result = sim._get_state_mapper_for_solution(empty, model)
        assert result is None

    def test_get_state_mapper_no_compiled_mappers(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        sim._compiled_model_state_mappers = {}
        sol = pybamm.EmptySolution()
        result = sim._get_state_mapper_for_solution(sol, model)
        assert result is None

    def test_build_experiment_step_inputs_legacy(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        sim._experiment_uses_unified_model = False
        step = exp.steps[0]
        inputs = sim._build_experiment_step_inputs(
            {"user_key": 1.0}, step, 0.0, active_step_index=None
        )
        assert "start time" in inputs
        assert "user_key" in inputs
        assert "Ambient temperature [K]" in inputs

    def test_build_experiment_step_inputs_unified(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        sim._experiment_uses_unified_model = True
        step = exp.steps[0]
        inputs = sim._build_experiment_step_inputs(
            {"user_key": 1.0}, step, 0.0, active_step_index=1
        )
        assert inputs[sim._STEP_INDEX_INPUT] == 1
        assert "Ambient temperature [K]" in inputs
        assert "start time" in inputs
        assert "user_key" in inputs

    def test_check_infeasible_steps_single_skip_ok(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(
            ["Discharge at 1C for 10 seconds"],
        )
        sim = pybamm.Simulation(model, experiment=exp)
        sim._solution = pybamm.EmptySolution()

        step = exp.steps[0]
        step.skip_ok = True
        empty = pybamm.EmptySolution("Event exceeded")
        result = sim._check_infeasible_steps([empty], step, str(step), 1)
        assert result is True

    def test_check_infeasible_steps_single_no_skip_raises(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)

        step = exp.steps[0]
        step.skip_ok = False
        empty = pybamm.EmptySolution("Event exceeded")
        with pytest.raises(pybamm.SolverError, match="infeasible"):
            sim._check_infeasible_steps([empty], step, str(step), 1)

    def test_experiment_model_mode_invalid_raises(self):
        model = pybamm.lithium_ion.SPM()
        with pytest.raises(ValueError, match="experiment_model_mode"):
            pybamm.Simulation(model, experiment_model_mode="bad")

    def test_simulation_experiment_string_coercion(self):
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model, experiment="Discharge at 1C for 10 seconds")
        assert sim.operating_mode == pybamm.Simulation.MODE_WITH_EXPERIMENT
        assert isinstance(sim.experiment, pybamm.Experiment)

    def test_simulation_experiment_list_coercion(self):
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(
            model,
            experiment=["Discharge at 1C for 10 seconds", "Rest for 5 seconds"],
        )
        assert sim.operating_mode == pybamm.Simulation.MODE_WITH_EXPERIMENT
        assert len(sim.experiment.steps) == 2

    def test_simulation_experiment_invalid_type_raises(self):
        model = pybamm.lithium_ion.SPM()
        with pytest.raises(TypeError, match="experiment must be"):
            pybamm.Simulation(model, experiment=42)

    def test_simulation_solve_with_list_inputs_raises(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        with pytest.raises(pybamm.SolverError, match="list of input"):
            sim.solve(inputs=[{"a": 1}, {"a": 2}])

    def test_get_built_models_with_experiment(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        # Before build, should return empty
        assert sim._get_built_models() == []
        # After build
        sim.build_for_experiment()
        models = sim._get_built_models()
        assert len(models) > 0

    def test_build_experiment_state_mappers_no_built_models(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        sim.steps_to_built_models = None
        sim._build_experiment_state_mappers({})
        assert sim.model_state_mappers == {}

    def test_build_experiment_state_mappers_unified_noop(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        sim._experiment_uses_unified_model = True
        sim.steps_to_built_models = {"key": object()}
        sim._build_experiment_state_mappers({})
        assert sim.model_state_mappers == {}

    def test_save_model_with_experiment_raises(self):
        model = pybamm.lithium_ion.SPM()
        exp = pybamm.Experiment(["Discharge at 1C for 10 seconds"])
        sim = pybamm.Simulation(model, experiment=exp)
        sim.solve()
        with pytest.raises(NotImplementedError, match="experiment"):
            sim.save_model("test.json")


EPS_P = "Positive electrode active material volume fraction"
C_N_MAX = "Maximum concentration in negative electrode [mol.m-3]"
D_N = "Negative particle diffusivity [m2.s-1]"
SURFACE_CONCENTRATION = "X-averaged negative particle surface concentration [mol.m-3]"


def _initial_soc_simulation(names, model=None, **kwargs):
    parameter_values = pybamm.ParameterValues("Chen2020")
    parameter_values.update({name: "[input]" for name in names})
    parameter_values["Current function [A]"] = 5.0
    return pybamm.Simulation(
        model or pybamm.lithium_ion.SPM(),
        parameter_values=parameter_values,
        var_pts={"x_n": 5, "x_s": 5, "x_p": 5, "r_n": 8, "r_p": 8},
        # finite differences divide the solver error by the step, so solve tightly
        solver=pybamm.IDAKLUSolver(
            rtol=1e-12, atol=1e-14, options={"sensitivity_error_control": True}
        ),
        **kwargs,
    )


class TestSimulationInitialSocSensitivities:
    """Sensitivities include how the initial state set from initial_soc depends
    on the inputs."""

    @pytest.mark.parametrize("initial_soc", [0.5, "3.9 V"])
    def test_matches_finite_differences(self, initial_soc):
        inputs = {EPS_P: 0.665, C_N_MAX: 33133.0, D_N: 3.3e-14}
        t = np.linspace(0, 600, 11)
        sim = _initial_soc_simulation(inputs)
        solution = sim.solve(
            [0, 600],
            t_interp=t,
            inputs=inputs,
            initial_soc=initial_soc,
            calculate_sensitivities=True,
        )
        variables = ["Voltage [V]", SURFACE_CONCENTRATION]
        sensitivities = {
            (var, name): solution[var].sensitivities[name].ravel()
            for var in variables
            for name in inputs
        }

        step = 1e-4
        # the difference carries the solver error divided by the relative step
        rtol = 100 * sim.solver.rtol / step
        for name, value in inputs.items():
            h = step * value
            # fresh simulations: a reused one warm-starts the initial state solve
            plus, minus = (
                _initial_soc_simulation(inputs).solve(
                    [0, 600],
                    t_interp=t,
                    inputs={**inputs, name: value + sign * h},
                    initial_soc=initial_soc,
                )
                for sign in [1, -1]
            )
            for var in variables:
                finite_difference = (plus[var](t) - minus[var](t)) / (2 * h)
                np.testing.assert_allclose(
                    sensitivities[var, name],
                    finite_difference,
                    rtol=rtol,
                    atol=rtol * np.max(np.abs(finite_difference)),
                )

    def test_multiple_input_sets(self):
        input_sets = [
            {EPS_P: 0.665, D_N: 3.3e-14},
            {EPS_P: 0.6, D_N: 3.3e-14},
            {EPS_P: 0.6, D_N: 2e-14},
        ]
        t = np.linspace(0, 600, 11)
        kwargs = {"t_interp": t, "initial_soc": 0.5, "calculate_sensitivities": True}
        # the last two sets share an initial state, so are solved together
        for sets in [input_sets, input_sets[1:]]:
            solutions = _initial_soc_simulation(input_sets[0]).solve(
                [0, 600], inputs=sets, **kwargs
            )
            assert len(solutions) == len(sets)
            for inputs, solution in zip(sets, solutions, strict=True):
                reference = _initial_soc_simulation(inputs).solve(
                    [0, 600], inputs=inputs, **kwargs
                )
                np.testing.assert_allclose(
                    solution["Voltage [V]"](t), reference["Voltage [V]"](t), rtol=1e-9
                )
                for name in inputs:
                    np.testing.assert_allclose(
                        solution["Voltage [V]"].sensitivities[name],
                        reference["Voltage [V]"].sensitivities[name],
                        rtol=1e-7,
                        atol=1e-12,
                    )

    def test_input_sets_are_grouped_by_initial_state(self, mocker):
        # The first and third sets, and the second and fourth, share a state
        input_sets = [
            {EPS_P: 0.665, D_N: 3.3e-14},
            {EPS_P: 0.6, D_N: 3.3e-14},
            {EPS_P: 0.665, D_N: 2e-14},
            {EPS_P: 0.6, D_N: 2e-14},
        ]
        t = np.linspace(0, 600, 11)
        kwargs = {"t_interp": t, "initial_soc": 0.5, "calculate_sensitivities": True}
        sim = _initial_soc_simulation(input_sets[0])
        spy = mocker.spy(sim.solver, "solve")
        solutions = sim.solve([0, 600], inputs=input_sets, **kwargs)
        assert [call.kwargs["inputs"] for call in spy.call_args_list] == [
            [input_sets[0], input_sets[2]],
            [input_sets[1], input_sets[3]],
        ]
        for inputs, solution in zip(input_sets, solutions, strict=True):
            reference = _initial_soc_simulation(inputs).solve(
                [0, 600], inputs=inputs, **kwargs
            )
            np.testing.assert_allclose(
                solution["Voltage [V]"](t), reference["Voltage [V]"](t), rtol=1e-9
            )
            np.testing.assert_allclose(
                solution["Voltage [V]"].sensitivities[EPS_P],
                reference["Voltage [V]"].sensitivities[EPS_P],
                rtol=1e-7,
            )

    @pytest.mark.parametrize("calculate_sensitivities", [True, [C_N_MAX]])
    def test_size_one_array_inputs(self, calculate_sensitivities):
        inputs = {EPS_P: 0.665, C_N_MAX: 33133.0}
        names = inputs if calculate_sensitivities is True else calculate_sensitivities
        t = np.linspace(0, 600, 11)
        kwargs = {
            "t_interp": t,
            "initial_soc": 0.5,
            "calculate_sensitivities": calculate_sensitivities,
        }
        expected, solution = (
            _initial_soc_simulation(inputs).solve([0, 600], inputs=values, **kwargs)
            for values in [inputs, {**inputs, EPS_P: np.array([0.665])}]
        )
        for name in names:
            np.testing.assert_allclose(
                solution["Voltage [V]"].sensitivities[name],
                expected["Voltage [V]"].sensitivities[name],
                rtol=1e-9,
            )

    def test_half_cell_input_maximum_concentration(self):
        # The bounds of the particle concentration depend on it
        name = "Maximum concentration in positive electrode [mol.m-3]"
        parameter_values = pybamm.ParameterValues("Xu2019")
        parameter_values.update({name: "[input]"})
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM({"working electrode": "positive"}),
            parameter_values=parameter_values,
            solver=pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12),
        )
        t = np.linspace(0, 600, 11)
        value = 48390.0
        solution = sim.solve(
            [0, 600],
            t_interp=t,
            inputs={name: value},
            initial_soc=0.5,
            calculate_sensitivities=True,
        )
        h = 1e-5 * value
        plus, minus = (
            sim.solve([0, 600], t_interp=t, inputs={name: v}, initial_soc=0.5)[
                "Voltage [V]"
            ](t)
            for v in [value + h, value - h]
        )
        finite_difference = (plus - minus) / (2 * h)
        np.testing.assert_allclose(
            solution["Voltage [V]"].sensitivities[name].ravel(),
            finite_difference,
            rtol=1e-5,
            atol=1e-6 * np.max(np.abs(finite_difference)),
        )

    def test_unknown_dependencies_are_not_rejected(self):
        # Lead-acid initial states have no known dependence on the inputs
        sim = pybamm.Simulation(pybamm.lead_acid.LOQS())
        names = sim._get_initial_state_input_names(0.6, None)
        assert names is None
        inputs = {"Current function [A]": 1.0}
        assert sim._initial_state_sensitivity_inputs(names, inputs, True) == ()

    def test_set_initial_state_input_sets_must_share_state(self):
        sim = _initial_soc_simulation([EPS_P, D_N])
        sim.set_initial_state(
            0.5, inputs=[{EPS_P: 0.6, D_N: 3e-14}, {EPS_P: 0.6, D_N: 2e-14}]
        )
        with pytest.raises(pybamm.SolverError, match=r"different initial states"):
            sim.set_initial_state(
                0.5, inputs=[{EPS_P: 0.6, D_N: 3e-14}, {EPS_P: 0.7, D_N: 3e-14}]
            )

    def test_initial_state_is_numeric_unless_needed(self):
        inputs = {EPS_P: 0.665, D_N: 3.3e-14}
        key = "Initial concentration in negative electrode [mol.m-3]"
        sim = _initial_soc_simulation(inputs)
        for calculate_sensitivities in [False, [D_N]]:
            sim.solve(
                [0, 600],
                inputs=inputs,
                initial_soc=0.5,
                calculate_sensitivities=calculate_sensitivities,
            )
            assert isinstance(sim.parameter_values[key], float)
        sim.solve(
            [0, 600], inputs=inputs, initial_soc=0.5, calculate_sensitivities=[EPS_P]
        )
        assert isinstance(sim.parameter_values[key], pybamm.Symbol)

    def test_experiment_matches_finite_differences(self):
        inputs = {EPS_P: 0.665}
        experiment = pybamm.Experiment(
            ["Discharge at 1C for 2 minutes", "Rest for 1 minute"]
        )

        def solve(inputs, **kwargs):
            sim = _initial_soc_simulation(inputs, experiment=experiment)
            return sim, sim.solve(inputs=inputs, initial_soc="3.9 V", **kwargs)

        sim, solution = solve(inputs, calculate_sensitivities=True)
        step = 1e-5
        # the difference carries the solver error divided by the relative step
        rtol = 100 * sim.solver.rtol / step
        h = step * inputs[EPS_P]
        (_, plus), (_, minus) = (
            solve({EPS_P: inputs[EPS_P] + sign * h}) for sign in [1, -1]
        )
        for cycle in range(2):
            first_step = solution.cycles[cycle].steps[0]
            t = first_step.t[1:-1]
            finite_difference = (
                plus.cycles[cycle].steps[0]["Voltage [V]"](t)
                - minus.cycles[cycle].steps[0]["Voltage [V]"](t)
            ) / (2 * h)
            np.testing.assert_allclose(
                first_step["Voltage [V]"].sensitivities[EPS_P].ravel()[1:-1],
                finite_difference,
                rtol=rtol,
                atol=rtol * np.max(np.abs(finite_difference)),
            )

    def test_esoh_cache_tracks_inputs_in_ocp(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        ocp = parameter_values["Negative electrode OCP [V]"]
        parameter_values["Negative electrode OCP [V]"] = lambda sto: (
            ocp(sto) + pybamm.InputParameter("OCP shift [V]")
        )
        model = pybamm.lithium_ion.SPM()
        sim = pybamm.Simulation(model, parameter_values=parameter_values)
        sim.solve([0, 10], inputs={"OCP shift [V]": 0.0}, initial_soc=0.5)
        inputs = {"OCP shift [V]": 0.02}
        reused = sim.solve([0, 10], inputs=inputs, initial_soc=0.5)
        fresh = pybamm.Simulation(model, parameter_values=parameter_values).solve(
            [0, 10], inputs=inputs, initial_soc=0.5
        )
        np.testing.assert_allclose(
            reused[SURFACE_CONCENTRATION](0), fresh[SURFACE_CONCENTRATION](0), rtol=1e-9
        )

    def test_unsupported_model_raises(self):
        model = pybamm.equivalent_circuit.Thevenin()
        parameter_values = model.default_parameter_values
        ocv = parameter_values["Open-circuit voltage [V]"]
        parameter_values["Open-circuit voltage [V]"] = lambda soc: (
            ocv(soc) + pybamm.InputParameter("OCV shift [V]")
        )
        sim = pybamm.Simulation(
            model, parameter_values=parameter_values, cache_esoh=False
        )
        inputs = {"OCV shift [V]": 0.01}
        with pytest.raises(
            pybamm.ModelError, match=r"initial state set by initial_soc"
        ):
            sim.solve(
                [0, 10],
                inputs=inputs,
                initial_soc="3.6 V",
                calculate_sensitivities=True,
            )
        # an initial SoC does not depend on the open-circuit voltage
        solution = sim.solve(
            [0, 10], inputs=inputs, initial_soc=0.5, calculate_sensitivities=True
        )
        np.testing.assert_allclose(solution["SoC"].sensitivities["OCV shift [V]"], 0)


class TestStepCapacityAndEnergy:
    def test_single_solve_matches_discharge_capacity_and_energy(self):
        model_with_energy = pybamm.lithium_ion.SPM(
            {"calculate discharge energy": "true"}
        )
        sol = pybamm.Simulation(model_with_energy).solve([0, 600])
        np.testing.assert_allclose(
            sol["Step capacity [A.h]"].entries,
            sol["Discharge capacity [A.h]"].entries,
        )
        np.testing.assert_allclose(
            sol["Step energy [W.h]"].entries,
            sol["Discharge energy [W.h]"].entries,
        )

        model_no_energy = pybamm.lithium_ion.SPM()
        sol_no_energy = pybamm.Simulation(model_no_energy).solve([0, 600])
        np.testing.assert_allclose(
            sol_no_energy["Step capacity [A.h]"].entries,
            sol_no_energy["Discharge capacity [A.h]"].entries,
        )
        np.testing.assert_allclose(sol_no_energy["Step energy [W.h]"].entries, 0.0)

    @pytest.mark.parametrize("mode", ["legacy", "unified"])
    def test_experiment_resets_each_step(self, mode):
        model = pybamm.lithium_ion.SPM({"calculate discharge energy": "true"})
        exp = pybamm.Experiment(
            [
                (
                    "Discharge at 1C for 10 minutes",
                    "Rest for 5 minutes",
                    "Charge at 1C for 5 minutes",
                )
            ]
            * 2
        )
        sim = pybamm.Simulation(model, experiment=exp, experiment_model_mode=mode)
        sol = sim.solve()

        for cycle in sol.cycles:
            for step_sol in cycle.steps:
                q_cum = step_sol["Discharge capacity [A.h]"].entries
                e_cum = step_sol["Discharge energy [W.h]"].entries
                q_step = step_sol["Step capacity [A.h]"].entries
                e_step = step_sol["Step energy [W.h]"].entries

                np.testing.assert_allclose(q_step[0], 0.0, atol=1e-12)
                np.testing.assert_allclose(e_step[0], 0.0, atol=1e-12)
                np.testing.assert_allclose(q_step, q_cum - q_cum[0], atol=1e-10)
                np.testing.assert_allclose(e_step, e_cum - e_cum[0], atol=1e-10)

        # Rest step stays at zero
        rest_step = sol.cycles[0].steps[1]
        np.testing.assert_allclose(
            rest_step["Step capacity [A.h]"].entries, 0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            rest_step["Step energy [W.h]"].entries, 0.0, atol=1e-12
        )

        # Full concatenated solution also resets at each step
        assert sol["Step capacity [A.h]"].entries.shape == sol.t.shape
        assert sol["Step energy [W.h]"].entries.shape == sol.t.shape

    @pytest.mark.parametrize("mode", ["legacy", "unified"])
    def test_custom_termination_on_step_capacity_and_energy(self, mode):
        model = pybamm.lithium_ion.SPM({"calculate discharge energy": "true"})
        cap_term = pybamm.step.CustomTermination(
            "0.1 Ah charged", lambda v: 0.1 + v["Step capacity [A.h]"]
        )
        energy_term = pybamm.step.CustomTermination(
            "0.2 Wh discharged", lambda v: 0.2 - v["Step energy [W.h]"]
        )
        exp = pybamm.Experiment(
            [
                (
                    "Discharge at 1C for 15 minutes",
                    pybamm.step.c_rate(-1, duration="30 minutes", termination=cap_term),
                    pybamm.step.c_rate(
                        1, duration="30 minutes", termination=energy_term
                    ),
                )
            ]
        )
        sim = pybamm.Simulation(model, experiment=exp, experiment_model_mode=mode)
        sol = sim.solve()

        charge_step = sol.cycles[0].steps[1]
        assert charge_step.termination == "event: 0.1 Ah charged [experiment]"
        np.testing.assert_allclose(
            charge_step["Step capacity [A.h]"].entries[-1], -0.1, atol=1e-5
        )

        discharge_step = sol.cycles[0].steps[2]
        assert discharge_step.termination == "event: 0.2 Wh discharged [experiment]"
        np.testing.assert_allclose(
            discharge_step["Step energy [W.h]"].entries[-1], 0.2, atol=1e-5
        )

    def test_starting_solution_resets_step_capacity(self):
        model = pybamm.lithium_ion.SPM({"calculate discharge energy": "true"})
        sim1 = pybamm.Simulation(
            model, experiment=pybamm.Experiment(["Discharge at 1C for 10 minutes"])
        )
        sol1 = sim1.solve()

        sim2 = pybamm.Simulation(
            model, experiment=pybamm.Experiment(["Charge at 1C for 5 minutes"])
        )
        sol2 = sim2.solve(starting_solution=sol1)
        new_step = sol2.cycles[-1].steps[0]
        np.testing.assert_allclose(
            new_step["Step capacity [A.h]"].entries[0], 0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            new_step["Step energy [W.h]"].entries[0], 0.0, atol=1e-12
        )

    def test_output_variables_experiment_step_capacity(self):
        exp = pybamm.Experiment(
            [
                (
                    "Discharge at 1C for 10 minutes",
                    "Rest for 5 minutes",
                    "Discharge at 1C for 10 minutes",
                )
            ]
        )
        solver_v = pybamm.IDAKLUSolver(output_variables=["Voltage [V]"])
        sol_v = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), experiment=exp, solver=solver_v
        ).solve(calc_esoh=False)
        assert len(sol_v.cycles[0].steps) == 3

        solver_q = pybamm.IDAKLUSolver(output_variables=["Step capacity [A.h]"])
        sol_q = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), experiment=exp, solver=solver_q
        ).solve(calc_esoh=False)
        sol_full = pybamm.Simulation(pybamm.lithium_ion.SPM(), experiment=exp).solve(
            calc_esoh=False
        )
        for s_out, s_full in zip(
            sol_q.cycles[0].steps, sol_full.cycles[0].steps, strict=True
        ):
            np.testing.assert_allclose(
                s_out["Step capacity [A.h]"].entries[-1],
                s_full["Step capacity [A.h]"].entries[-1],
                rtol=1e-5,
            )
