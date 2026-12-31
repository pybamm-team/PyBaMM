#
# Tests for the lithium-ion electrode-specific SOH model
#

import contextlib

import numpy as np
import pytest

import pybamm
from pybamm.models.full_battery_models.lithium_ion import electrode_soh


# Fixture for TestElectrodeSOHMSMR, TestCalculateTheoreticalEnergy and TestGetInitialOCPMSMR class.
@pytest.fixture()
def options():
    options = {
        "open-circuit potential": "MSMR",
        "particle": "MSMR",
        "number of MSMR reactions": ("6", "4"),
        "intercalation kinetics": "MSMR",
    }
    return options


@pytest.fixture
def infeasible_esoh_parameters():
    parameters = pybamm.ParameterValues("Ai2020")
    # Ai2020 cannot reach 6 V without x_100 > 1
    parameters.update(
        {
            "Lower voltage cut-off [V]": 0,
            "Upper voltage cut-off [V]": 6,
            "Open-circuit voltage at 0% SOC [V]": 0,
            "Open-circuit voltage at 100% SOC [V]": 6,
        }
    )
    return parameters


class TestElectrodeSOH:
    def test_known_solution(self):
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Mohtat2020")

        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        )

        Vmin = 2.8
        Vmax = 4.2
        Q_n = parameter_values.evaluate(param.n.Q_init)
        Q_p = parameter_values.evaluate(param.p.Q_init)
        Q_Li = parameter_values.evaluate(param.Q_Li_particles_init)

        inputs = {"Q_Li": Q_Li, "Q_n": Q_n, "Q_p": Q_p}

        # Solve the model and check outputs
        sol = esoh_solver.solve(inputs)

        assert sol["Up(y_100) - Un(x_100)"] == pytest.approx(Vmax, abs=1e-05)
        assert sol["Up(y_0) - Un(x_0)"] == pytest.approx(Vmin, abs=1e-05)
        assert sol["Q_Li"] == pytest.approx(Q_Li, abs=1e-05)

        # Solve with split esoh and check outputs
        ics = esoh_solver._set_up_solve(inputs, None)
        sol_split = esoh_solver._solve_split(inputs, ics, None)
        for key in sol:
            if key != "Maximum theoretical energy [W.h]":
                assert sol[key] == pytest.approx(sol_split[key], abs=1e-05)
            else:
                # theoretical_energy is not present in sol_split
                inputs = {
                    k: sol_split[k] for k in ["x_0", "y_0", "x_100", "y_100", "Q_p"]
                }
                energy = esoh_solver.theoretical_energy_integral(inputs)
                assert sol[key] == pytest.approx(energy, abs=1e-05)

    def test_variable_names_match_solve(self):
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Mohtat2020")
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        )
        inputs = {
            "Q_Li": parameter_values.evaluate(param.Q_Li_particles_init),
            "Q_n": parameter_values.evaluate(param.n.Q_init),
            "Q_p": parameter_values.evaluate(param.p.Q_init),
        }
        assert set(esoh_solver.variable_names) == set(esoh_solver.solve(inputs))

    def test_cell_capacity_rejects_unphysical_solution(self):
        param = pybamm.LithiumIonParameters()
        values = pybamm.ParameterValues("Chen2020")
        values.update({"Open-circuit voltage at 100% SOC [V]": 6})
        solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            values, param=param, known_value="cell capacity"
        )
        Q_n = values.evaluate(param.n.Q_init)
        Q_p = values.evaluate(param.p.Q_init)
        with pytest.raises(pybamm.SolverError, match=r"outside \[0, 1\]: y_100"):
            solver.solve({"Q": 0.95 * Q_n, "Q_n": Q_n, "Q_p": Q_p})

    def test_known_solution_cell_capacity(self):
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Mohtat2020")

        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param, known_value="cell capacity"
        )

        Vmin = 2.8
        Vmax = 4.2
        Q_n = parameter_values.evaluate(param.n.Q_init)
        Q_p = parameter_values.evaluate(param.p.Q_init)
        Q = parameter_values.evaluate(param.Q)

        inputs = {"Q": Q, "Q_n": Q_n, "Q_p": Q_p}

        # Solve the model and check outputs
        sol = esoh_solver.solve(inputs)

        assert sol["Up(y_100) - Un(x_100)"] == pytest.approx(Vmax, abs=1e-05)
        assert sol["Up(y_0) - Un(x_0)"] == pytest.approx(Vmin, abs=1e-05)
        assert sol["Q"] == pytest.approx(Q, abs=1e-05)

    def test_difficult_solver_conditions(self):
        # Wide voltage windows, the first of which is difficult but feasible
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Ai2020")

        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        )

        Q_n = parameter_values.evaluate(param.n.Q_init)
        Q_p = parameter_values.evaluate(param.p.Q_init)
        Q_Li = parameter_values.evaluate(param.Q_Li_particles_init)
        parameter_values.update(
            {
                "Open-circuit voltage at 0% SOC [V]": 0,
                "Open-circuit voltage at 100% SOC [V]": 5,
            }
            # need to update both the target voltages at 0 and 100% SOC
        )
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        )
        inputs = {"Q_n": Q_n, "Q_p": Q_p, "Q_Li": Q_Li}
        # large voltage limits. difficult but not impossible to satisfy
        sol0 = esoh_solver.solve(inputs)
        esoh_solver._check_esoh_feasible(sol0)

        # upper voltage limit
        parameter_values.update(
            {
                "Lower voltage cut-off [V]": 0,
                "Upper voltage cut-off [V]": 6,
                "Open-circuit voltage at 0% SOC [V]": 0,
                "Open-circuit voltage at 100% SOC [V]": 6,
            }
        )
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        )
        inputs = {"Q_n": Q_n, "Q_p": Q_p, "Q_Li": Q_Li}
        with pytest.raises(ValueError, match=r"upper bound of the voltage, 5\.5914V"):
            esoh_solver.solve(inputs)

        # lower voltage limit
        parameter_values.update(
            {
                "Lower voltage cut-off [V]": -10,
                "Upper voltage cut-off [V]": 5,
                "Open-circuit voltage at 0% SOC [V]": -10,
                "Open-circuit voltage at 100% SOC [V]": 5,
            }
        )
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        )
        inputs = {"Q_n": Q_n, "Q_p": Q_p, "Q_Li": Q_Li}
        with pytest.raises(ValueError, match=r"lower bound of the voltage, -0\.8223V"):
            esoh_solver.solve(inputs)

        # extreme lower voltage limit
        parameter_values.update(
            {
                "Lower voltage cut-off [V]": -1000,
                "Upper voltage cut-off [V]": 5,
                "Open-circuit voltage at 0% SOC [V]": -1000,
                "Open-circuit voltage at 100% SOC [V]": 5,
            }
        )
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        )
        inputs = {"Q_n": Q_n, "Q_p": Q_p, "Q_Li": Q_Li}
        with pytest.raises(ValueError, match=r"lower bound of the voltage, -0\.8223V"):
            esoh_solver.solve(inputs)

    @pytest.mark.parametrize("as_input", [float, lambda value: np.array([value])])
    @pytest.mark.parametrize("voltages", [(6, 4.2), (4.2, 6)])
    def test_infeasible_voltage_input(self, voltages, as_input):
        # Each solve is checked against its own voltage limit, not the first one
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Ai2020")
        inputs = {
            "Q_n": as_input(parameter_values.evaluate(param.n.Q_init)),
            "Q_p": as_input(parameter_values.evaluate(param.p.Q_init)),
            "Q_Li": as_input(parameter_values.evaluate(param.Q_Li_particles_init)),
        }
        energy = "Maximum theoretical energy [W.h]"
        expected = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        ).solve({**inputs})
        name = "Open-circuit voltage at 100% SOC [V]"
        parameter_values.update({name: "[input]"})
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        )
        for voltage in voltages:
            # Reusing the inputs must not carry values over from a failed solve
            inputs[name] = as_input(voltage)
            if voltage == 6:
                with pytest.raises(
                    ValueError, match=r"target maximum voltage, 6.0000V"
                ):
                    esoh_solver.solve(inputs)
            else:
                solution = esoh_solver.solve(inputs)
                assert solution["x_100"] == pytest.approx(0.84790, abs=1e-5)
                assert solution[energy] == pytest.approx(expected[energy], rel=1e-6)
                esoh_solver._check_esoh_feasible(inputs)
            assert set(inputs) == {"Q_n", "Q_p", "Q_Li", name}

    def test_solution_outside_ocp_data(self):
        # The 0% SOC stoichiometry is just outside the OCP data but still physical
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Chen2020")
        name = "Negative electrode OCP [V]"
        sto = np.linspace(0.03, 0.95, 200)
        ocp = parameter_values.evaluate(
            parameter_values[name](pybamm.Vector(sto))
        ).flatten()
        parameter_values.update({name: ("ocp", ([sto], ocp))})
        x_0 = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        ).get_min_max_stoichiometries()[0]
        assert 0.025 < x_0 < 0.03

    def test_error(self):
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Ai2020")

        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        )

        Q_n = parameter_values.evaluate(param.n.Q_init)
        Q_p = parameter_values.evaluate(param.p.Q_init)
        Q_Li = 2 * (Q_n + Q_p)

        inputs = {"Q_Li": Q_Li, "Q_n": Q_n, "Q_p": Q_p}

        # Solve the model and check outputs
        with pytest.raises(ValueError, match=r"outside the range"):
            esoh_solver.solve(inputs)

        # errors for cell capacity based solver
        parameter_values.update(
            {
                "Lower voltage cut-off [V]": 3,
                "Upper voltage cut-off [V]": 4.2,
                "Open-circuit voltage at 0% SOC [V]": 3,
                "Open-circuit voltage at 100% SOC [V]": 4.2,
            }
        )
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param, known_value="cell capacity"
        )
        with pytest.raises(ValueError, match=r"solve_for must be "):
            esoh_solver._get_electrode_soh_sims_split(None)

        inputs = {"Q_n": Q_n, "Q_p": Q_p, "Q": 2 * Q_p}
        with pytest.raises(
            ValueError, match=r"larger than the maximum possible capacity"
        ):
            esoh_solver.solve(inputs)

    @pytest.mark.parametrize(
        "area_scale",
        [pytest.param(1, id="normal-cell"), pytest.param(1000, id="large-cell")],
    )
    def test_large_cell_least_squares_residuals(self, area_scale, monkeypatch):
        parameters = pybamm.ParameterValues("Mohtat2020")
        # Scale capacities without changing the voltage curves or stoichiometries.
        parameters.update(
            {"Electrode width [m]": parameters["Electrode width [m]"] * area_scale}
        )
        param = pybamm.LithiumIonParameters()
        negative_capacity = parameters.evaluate(param.n.Q_init)
        positive_capacity = parameters.evaluate(param.p.Q_init)
        lithium_capacity = parameters.evaluate(param.Q_Li_particles_init)
        tolerance = 1e-6
        monkeypatch.setattr(
            electrode_soh,
            "get_esoh_default_solver",
            lambda: pybamm.AlgebraicSolver("lsq", tol=tolerance),
        )

        result = pybamm.lithium_ion.ElectrodeSOHSolver(parameters).solve(
            {
                "Q_n": negative_capacity,
                "Q_p": positive_capacity,
                "Q_Li": lithium_capacity,
            }
        )

        x_0, x_100 = result["x_0"], result["x_100"]
        y_0, y_100 = result["y_0"], result["y_100"]
        voltage_0 = parameters.evaluate(
            param.p.prim.U(y_0, param.T_ref) - param.n.prim.U(x_0, param.T_ref)
        )
        voltage_100 = parameters.evaluate(
            param.p.prim.U(y_100, param.T_ref) - param.n.prim.U(x_100, param.T_ref)
        )
        residuals = np.array(
            [
                float(np.asarray(voltage_0).item())
                - parameters["Open-circuit voltage at 0% SOC [V]"],
                float(np.asarray(voltage_100).item())
                - parameters["Open-circuit voltage at 100% SOC [V]"],
                negative_capacity * x_100
                + positive_capacity * y_100
                - lithium_capacity,
                negative_capacity * (x_100 - x_0) - positive_capacity * (y_0 - y_100),
            ]
        )
        assert np.isfinite(residuals).all()
        np.testing.assert_array_less(np.abs(residuals), tolerance)


class TestElectrodeSOHHysteresis:
    """The eSOH model must equilibrate 100% SOC on the charge branch and 0% SOC on
    the discharge branch, which requires the model options to reach `_ElectrodeSOH`."""

    options = pybamm.BatteryModelOptions(
        {"open-circuit potential": ("current sigmoid", "current sigmoid")}
    )

    @staticmethod
    def _hysteresis_parameter_values():
        """Chen2020 with OCP branches offset by +/- 50 mV from equilibrium."""
        parameter_values = pybamm.ParameterValues("Chen2020")
        updates = {}
        for electrode in ["Negative", "Positive"]:
            U_eq = parameter_values[f"{electrode} electrode OCP [V]"]
            updates[f"{electrode} electrode lithiation OCP [V]"] = (
                lambda sto, U_eq=U_eq: U_eq(sto) - 0.05
            )
            updates[f"{electrode} electrode delithiation OCP [V]"] = (
                lambda sto, U_eq=U_eq: U_eq(sto) + 0.05
            )
        parameter_values.update(updates)
        return parameter_values

    def test_ocp_branches_in_model(self):
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            self._hysteresis_parameter_values(), options=self.options
        )
        model = esoh_solver._get_electrode_soh_sims_full(None).model
        branches = {
            var.name: sorted(
                {node.name for node in eqn.pre_order() if node.name.endswith("OCP [V]")}
            )
            for var, eqn in model.algebraic.items()
        }
        assert branches == {
            "x_100": [
                "Negative electrode lithiation OCP [V]",
                "Positive electrode delithiation OCP [V]",
            ],
            "x_0": [
                "Negative electrode delithiation OCP [V]",
                "Positive electrode lithiation OCP [V]",
            ],
        }

    def test_solution_lies_on_hysteresis_branches(self):
        parameter_values = self._hysteresis_parameter_values()
        param = pybamm.LithiumIonParameters(self.options)
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param, options=self.options
        )
        sol = esoh_solver.solve(
            {
                "Q_n": parameter_values.evaluate(param.n.Q_init),
                "Q_p": parameter_values.evaluate(param.p.Q_init),
                "Q_Li": parameter_values.evaluate(param.Q_Li_particles_init),
            }
        )

        T_ref = parameter_values["Reference temperature [K]"]

        def ocv(x, y, negative_branch, positive_branch):
            return parameter_values.evaluate(
                param.p.prim.U(y, T_ref, positive_branch)
                - param.n.prim.U(x, T_ref, negative_branch)
            )

        V_max = parameter_values["Open-circuit voltage at 100% SOC [V]"]
        V_min = parameter_values["Open-circuit voltage at 0% SOC [V]"]
        x_100, y_100, x_0, y_0 = sol["x_100"], sol["y_100"], sol["x_0"], sol["y_0"]

        assert ocv(x_100, y_100, "lithiation", "delithiation") == pytest.approx(
            V_max, abs=1e-6
        )
        assert ocv(x_0, y_0, "delithiation", "lithiation") == pytest.approx(
            V_min, abs=1e-6
        )
        # the equilibrium branch is 100 mV away, so it cannot also satisfy the limits
        assert ocv(x_100, y_100, None, None) == pytest.approx(V_max - 0.1, abs=1e-6)
        assert ocv(x_0, y_0, None, None) == pytest.approx(V_min + 0.1, abs=1e-6)

    def test_solver_error_reraised_after_feasibility_check(self, monkeypatch):
        parameter_values = self._hysteresis_parameter_values()
        # reachable on the hysteresis branches but not on the equilibrium OCPs
        parameter_values.update(
            {
                "Open-circuit voltage at 0% SOC [V]": 0.16,
                "Open-circuit voltage at 100% SOC [V]": 5.41,
            }
        )
        param = pybamm.LithiumIonParameters(self.options)
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param, options=self.options
        )

        def fail(*args):
            raise pybamm.SolverError("forced failure")

        monkeypatch.setattr(esoh_solver, "_solve_full", fail)
        monkeypatch.setattr(esoh_solver, "_solve_split", fail)
        inputs = {
            "Q_n": parameter_values.evaluate(param.n.Q_init),
            "Q_p": parameter_values.evaluate(param.p.Q_init),
            "Q_Li": parameter_values.evaluate(param.Q_Li_particles_init),
        }
        # the check passes only if it uses the branch each limit is solved on
        with pytest.raises(pybamm.SolverError, match=r"forced failure"):
            esoh_solver.solve(inputs)

    def test_stoichiometry_limits_from_hysteresis_branches(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        sto_ranges = {
            "Negative electrode lithiation OCP [V]": (0.02, 0.90),
            "Negative electrode delithiation OCP [V]": (0.05, 0.95),
            "Positive electrode lithiation OCP [V]": (0.10, 0.98),
            "Positive electrode delithiation OCP [V]": (0.20, 0.92),
            # the equilibrium OCP is not used by the eSOH model with hysteresis
            "Negative electrode OCP [V]": (0.0, 1.0),
            "Positive electrode OCP [V]": (0.0, 1.0),
        }
        parameter_values.update(
            {
                name: (name, ([np.linspace(*sto_range, 10)], np.linspace(4, 3, 10)))
                for name, sto_range in sto_ranges.items()
            }
        )
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, options=self.options
        )
        # each limit lies on the branch its SOC end is solved on
        np.testing.assert_allclose(
            esoh_solver.lims_ocp,
            (0.05 + 1e-6, 0.90 - 1e-6, 0.20 + 1e-6, 0.98 - 1e-6),
            rtol=0,
            atol=1e-12,
        )


class TestElectrodeSOHComposite:
    @staticmethod
    def _check_phases_equal(results, xy, soc):
        assert results[f"{xy}_{soc}_1"] == pytest.approx(
            results[f"{xy}_{soc}_2"], abs=1e-05
        )

    @staticmethod
    def _get_params_and_options(composite_electrode):
        params = pybamm.ParameterValues("Chen2020")
        if composite_electrode == "negative" or composite_electrode == "both":
            phases = ("2", "1")
            params.update(
                {
                    "Primary: Negative electrode OCP [V]": params[
                        "Negative electrode OCP [V]"
                    ],
                    "Secondary: Negative electrode OCP [V]": params[
                        "Negative electrode OCP [V]"
                    ],
                    "Primary: Negative electrode OCP entropic change [V.K-1]": params[
                        "Negative electrode OCP entropic change [V.K-1]"
                    ],
                    "Secondary: Negative electrode OCP entropic change [V.K-1]": params[
                        "Negative electrode OCP entropic change [V.K-1]"
                    ],
                    "Primary: Negative electrode active material volume fraction": 0.5,
                    "Secondary: Negative electrode active material volume fraction": 0.5,
                    "Primary: Maximum concentration in negative electrode [mol.m-3]": params[
                        "Maximum concentration in negative electrode [mol.m-3]"
                    ],
                    "Secondary: Maximum concentration in negative electrode [mol.m-3]": params[
                        "Maximum concentration in negative electrode [mol.m-3]"
                    ],
                    "Primary: Initial concentration in negative electrode [mol.m-3]": params[
                        "Initial concentration in negative electrode [mol.m-3]"
                    ],
                    "Secondary: Initial concentration in negative electrode [mol.m-3]": params[
                        "Initial concentration in negative electrode [mol.m-3]"
                    ],
                }
            )
        if composite_electrode == "positive" or composite_electrode == "both":
            phases = ("1", "2")
            params.update(
                {
                    "Primary: Positive electrode OCP [V]": params[
                        "Positive electrode OCP [V]"
                    ],
                    "Secondary: Positive electrode OCP [V]": params[
                        "Positive electrode OCP [V]"
                    ],
                    "Primary: Positive electrode OCP entropic change [V.K-1]": params[
                        "Positive electrode OCP entropic change [V.K-1]"
                    ],
                    "Secondary: Positive electrode OCP entropic change [V.K-1]": params[
                        "Positive electrode OCP entropic change [V.K-1]"
                    ],
                    "Primary: Positive electrode active material volume fraction": 0.5,
                    "Secondary: Positive electrode active material volume fraction": 0.5,
                    "Primary: Maximum concentration in positive electrode [mol.m-3]": params[
                        "Maximum concentration in positive electrode [mol.m-3]"
                    ],
                    "Secondary: Maximum concentration in positive electrode [mol.m-3]": params[
                        "Maximum concentration in positive electrode [mol.m-3]"
                    ],
                    "Primary: Initial concentration in positive electrode [mol.m-3]": params[
                        "Initial concentration in positive electrode [mol.m-3]"
                    ],
                    "Secondary: Initial concentration in positive electrode [mol.m-3]": params[
                        "Initial concentration in positive electrode [mol.m-3]"
                    ],
                }
            )
        if composite_electrode == "both":
            phases = ("2", "2")
        options = {"particle phases": phases}
        return params, options

    @pytest.mark.parametrize("initial_value", ["2.7V", "4.0 V", 0.1, 0.5, 0.9])
    @pytest.mark.parametrize(
        "composite_electrode",
        [
            "both",  # both electrodes composite
            "negative",  # negative-only composite
            "positive",  # positive-only composite
        ],
    )
    def test_half_cell_with_same_ocp_curves(self, composite_electrode, initial_value):
        pvals, options = self._get_params_and_options(composite_electrode)
        # Use composite ESOH helper to compute initial stoichiometries at a voltage
        param = pybamm.LithiumIonParameters(options=options)
        results = pybamm.lithium_ion.ElectrodeSOHComposite.solve(
            "4.0 V", pvals, direction=None, param=param, options=options
        )
        # Ensure keys exist and values are equal for both phases (this is not how the equation is set, but should be true)
        if composite_electrode == "positive" or composite_electrode == "both":
            assert pybamm.lithium_ion.check_if_composite(options, "positive")
            self._check_phases_equal(results, "y", "init")
            self._check_phases_equal(results, "y", "100")
            self._check_phases_equal(results, "y", "0")
        if composite_electrode == "negative" or composite_electrode == "both":
            assert pybamm.lithium_ion.check_if_composite(options, "negative")
            self._check_phases_equal(results, "x", "init")
            self._check_phases_equal(results, "x", "100")
            self._check_phases_equal(results, "x", "0")

        pvals_set = pybamm.lithium_ion.set_initial_state(
            initial_value, pvals, param=param, options=options
        )
        if initial_value == "4.0 V":
            assert pvals_set.evaluate(
                param.p.prim.U(results["y_init_1"], param.T_ref)
                - param.n.prim.U(results["x_init_1"], param.T_ref)
            ) == pytest.approx(4.0, abs=1e-05)

    @pytest.mark.parametrize("initial_value", ["2.7V", "4.0 V", 0.1, 0.5, 0.9])
    def test_chen2020_composite_defaults(self, initial_value):
        pvals = pybamm.ParameterValues("Chen2020_composite")
        options = {"particle phases": ("2", "1")}
        param = pybamm.LithiumIonParameters(options=options)
        # Solving ESOH with the original Chen2020_composite parameters gives a 0% SOC
        # voltage of 2.53V not 2.5V. We fix this by reducing the secondary initial
        # concentration, which adjusts Q_Li to make the system consistent.
        pvals.update(
            {
                "Secondary: Initial concentration in negative electrode [mol.m-3]": 2.3512e05
            }
        )
        results = pybamm.lithium_ion.get_initial_stoichiometries_composite(
            initial_value, pvals, param=param, options=options, tol=1e-6, direction=None
        )
        # Basic sanity: solution includes expected variables and bounded stoichiometries
        for key, val in results.items():
            if key.startswith(("x_", "y_")):
                assert 0 <= val <= 1
        pvals_set = pybamm.lithium_ion.set_initial_state(
            initial_value, pvals, param=param, options=options, tol=1e-6
        )
        if isinstance(initial_value, str):
            V_target = float(initial_value[:-1])
            assert pvals_set.evaluate(
                param.p.prim.U(results["y_init_1"], param.T_ref)
                - param.n.prim.U(results["x_init_1"], param.T_ref)
            ) == pytest.approx(V_target, abs=1e-05)

    def test_chen2020_composite_default_solve(self):
        pvals = pybamm.ParameterValues("Chen2020_composite")
        options = {"particle phases": ("2", "1")}
        param = pybamm.LithiumIonParameters(options=options)
        pvals.update(
            {
                "Secondary: Initial concentration in negative electrode [mol.m-3]": 2.3512e05
            }
        )

        # Test default solve with split fallback enabled
        results_with_fallback = (
            pybamm.lithium_ion.get_initial_stoichiometries_composite(
                "4.0 V",
                pvals,
                param=param,
                options=options,
                tol=1e-6,
                direction=None,
                try_split_solve=True,
            )
        )

        # Test without fallback (should also work for this case)
        results_no_fallback = pybamm.lithium_ion.get_initial_stoichiometries_composite(
            "4.0 V",
            pvals,
            param=param,
            options=options,
            tol=1e-6,
            direction=None,
            try_split_solve=False,
        )

        # Both should give similar results for this well-behaved case
        for key in results_with_fallback:
            if key.startswith(("x_", "y_")):
                assert results_with_fallback[key] == pytest.approx(
                    results_no_fallback[key], abs=1e-5
                ), (
                    f"Mismatch for {key}: "
                    f"with_fallback={results_with_fallback[key]}, "
                    f"no_fallback={results_no_fallback[key]}"
                )

    def test_solve_retries_from_split_solve(self, monkeypatch):
        composite = pybamm.lithium_ion.ElectrodeSOHComposite
        pvals = pybamm.ParameterValues("Chen2020_composite")
        options = {"particle phases": ("2", "1")}
        solve_full = composite._solve_full
        expected = solve_full(("SOC", 0.5), pvals, options=options)
        esoh_sim = object()
        calls = []

        def fail_without_guess(*args, initial_conditions=None, esoh_sim=None, **kwargs):
            calls.append((initial_conditions, esoh_sim))
            if initial_conditions is None:
                raise pybamm.SolverError("no guess")
            return solve_full(*args, initial_conditions=initial_conditions, **kwargs)

        monkeypatch.setattr(composite, "_solve_full", staticmethod(fail_without_guess))
        results = composite.solve(0.5, pvals, options=options, esoh_sim=esoh_sim)

        # The retry builds its own simulation, so the guess stays out of esoh_sim
        assert calls[0] == (None, esoh_sim)
        guess, retry_sim = calls[1]
        assert retry_sim is None
        assert guess == pytest.approx(
            composite._solve_split(("SOC", 0.5), pvals, options=options)
        )
        for key, value in expected.items():
            assert results[key] == pytest.approx(value, abs=1e-6)

        with pytest.raises(
            ValueError, match=r"solve composite electrode SOH: no guess"
        ):
            composite.solve(0.5, pvals, options=options, try_split_solve=False)

    def test_solve_errors_name_the_failed_step(self, monkeypatch):
        composite = pybamm.lithium_ion.ElectrodeSOHComposite
        pvals = pybamm.ParameterValues("Chen2020_composite")
        options = {"particle phases": ("2", "1")}

        def fail(*args, **kwargs):
            raise pybamm.SolverError("stalled")

        monkeypatch.setattr(composite, "_solve_full", staticmethod(fail))
        with pytest.raises(ValueError, match=r"Retry with split solve") as error:
            composite.solve(0.5, pvals, options=options)
        assert "Split solve error" not in str(error.value)

        monkeypatch.setattr(composite, "_solve_split", staticmethod(fail))
        with pytest.raises(ValueError, match=r"Split solve error: stalled"):
            composite.solve(0.5, pvals, options=options)

    @pytest.mark.parametrize("method", ["solve_full", "solve_split"])
    def test_deprecated_solve_methods(self, method):
        composite = pybamm.lithium_ion.ElectrodeSOHComposite
        pvals = pybamm.ParameterValues("Chen2020_composite")
        options = {"particle phases": ("2", "1")}
        expected = getattr(composite, f"_{method}")(
            ("SOC", 0.5), pvals, options=options
        )
        with pytest.warns(DeprecationWarning, match=rf"{method} is deprecated"):
            results = getattr(composite, method)(0.5, pvals, options=options)
        assert results == pytest.approx(expected)

    @pytest.mark.parametrize(
        "solve",
        [
            pybamm.lithium_ion.ElectrodeSOHComposite.solve,
            pybamm.lithium_ion.get_initial_stoichiometries_composite,
        ],
    )
    def test_solve_warns_once_at_the_caller(self, monkeypatch, solve):
        composite = pybamm.lithium_ion.ElectrodeSOHComposite
        pvals = pybamm.ParameterValues("Chen2020_composite")
        options = {"particle phases": ("2", "1")}
        solve_full = composite._solve_full

        def fail_without_guess(*args, initial_conditions=None, **kwargs):
            if initial_conditions is None:
                raise pybamm.SolverError("no guess")
            return solve_full(*args, initial_conditions=initial_conditions, **kwargs)

        # The retry runs every solve step, and still the warning fires once
        monkeypatch.setattr(composite, "_solve_full", staticmethod(fail_without_guess))
        with pytest.warns(UserWarning, match=r"is greater than 1") as record:
            solve(1.001, pvals, options=options)
        assert len(record) == 1
        assert record[0].filename == __file__

    @pytest.mark.parametrize("initial_value", ["4.0", "nanV", "infV", float("nan")])
    def test_solve_rejects_invalid_initial_value_before_solving(
        self, monkeypatch, initial_value
    ):
        composite = pybamm.lithium_ion.ElectrodeSOHComposite

        def unexpected_solve(*args, **kwargs):
            raise AssertionError("solved an invalid initial value")

        monkeypatch.setattr(composite, "_solve_full", staticmethod(unexpected_solve))
        monkeypatch.setattr(composite, "_solve_split", staticmethod(unexpected_solve))
        with pytest.raises(ValueError, match=r"^Invalid initial value"):
            composite.solve(
                initial_value,
                pybamm.ParameterValues("Chen2020_composite"),
                options={"particle phases": ("2", "1")},
            )

    @pytest.mark.parametrize(
        ("update", "message"),
        [
            (
                {
                    "Upper voltage cut-off [V]": 6,
                    "Open-circuit voltage at 100% SOC [V]": 6,
                },
                (
                    r"upper bound of the voltage, 5.3328V, is less than the target "
                    r"maximum voltage, 6.0000V"
                ),
            ),
            (
                {
                    "Lower voltage cut-off [V]": -1,
                    "Open-circuit voltage at 0% SOC [V]": -1,
                },
                (
                    r"lower bound of the voltage, -0.9559V, is greater than the target "
                    r"minimum voltage, -1.0000V"
                ),
            ),
            (
                {
                    "Initial concentration in positive electrode [mol.m-3]": 70000,
                    "Primary: Initial concentration in negative electrode [mol.m-3]": (
                        33000
                    ),
                },
                (
                    r"Q_Li=16.3478 Ah is outside the range of possible values "
                    r"\[0.0000, 14.6572\]"
                ),
            ),
        ],
    )
    def test_solve_explains_infeasible_cells(self, monkeypatch, update, message):
        composite = pybamm.lithium_ion.ElectrodeSOHComposite
        pvals = pybamm.ParameterValues("Chen2020_composite")
        pvals.update(update)

        def fail(*args, **kwargs):
            raise pybamm.SolverError("stalled")

        monkeypatch.setattr(composite, "_solve_full", staticmethod(fail))
        monkeypatch.setattr(composite, "_solve_split", staticmethod(fail))
        with pytest.raises(ValueError, match=message):
            composite.solve(0.5, pvals, options={"particle phases": ("2", "1")})

    @pytest.mark.parametrize(
        ("voltage", "value", "message"),
        [
            ("100", 6, r"upper bound of the voltage, 5.3328V"),
            ("0", -1, r"lower bound of the voltage, -0.9559V"),
        ],
    )
    def test_solve_rejects_infeasible_voltage(self, voltage, value, message):
        pvals = pybamm.ParameterValues("Chen2020_composite")
        pvals.update({f"Open-circuit voltage at {voltage}% SOC [V]": value})
        with pytest.raises(ValueError, match=message):
            pybamm.lithium_ion.ElectrodeSOHComposite.solve(
                0.5, pvals, options={"particle phases": ("2", "1")}
            )

    # At 5.329 V, 100% SOC is reachable but x_100_1 is within 1e-6 of 1
    @pytest.mark.parametrize("ocv_100", [4.2, 5.329])
    def test_solve_rejects_unphysical_initial_stoichiometry(self, ocv_100):
        values = pybamm.ParameterValues("Chen2020_composite")
        values.update({"Open-circuit voltage at 100% SOC [V]": ocv_100})
        with pytest.raises(ValueError, match=r"outside \[0, 1\]: x_init_1"):
            pybamm.lithium_ion.ElectrodeSOHComposite.solve(
                "6V", values, options={"particle phases": ("2", "1")}
            )

    def test_split_solve_rejects_unphysical_secondary_phase(self):
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "current sigmoid"), "single"),
        }
        with pytest.raises(pybamm.SolverError, match=r"outside \[0, 1\]: x_init_2"):
            pybamm.lithium_ion.ElectrodeSOHComposite._solve_split(
                ("SOC", -0.001),
                pybamm.ParameterValues("Chen2020_composite"),
                options=options,
                direction="discharge",
            )

    def test_solve_rejects_unphysical_stoichiometries(self, monkeypatch):
        # An extrapolated root is a failed solve, so it is retried
        class ExtrapolatedSimulation:
            def solve(self, t_eval, inputs):
                return self

            all_models = [type("Model", (), {"variables": {"x_100_2": None}})]

            def __getitem__(self, name):
                return type("Variable", (), {"entries": np.array([1.01])})

        kwargs = {
            "options": {"particle phases": ("2", "1")},
            "esoh_sim": ExtrapolatedSimulation(),
        }
        pvals = pybamm.ParameterValues("Chen2020_composite")
        composite = pybamm.lithium_ion.ElectrodeSOHComposite
        with pytest.raises(ValueError, match=r"outside \[0, 1\]: x_100_2=1.01000"):
            composite.solve(0.5, pvals, try_split_solve=False, **kwargs)
        result = composite.solve(0.5, pvals, **kwargs)
        assert 0 < result["x_100_2"] < 1

    def test_feasibility_check_matches_single_phase_solver(self):
        pvals = pybamm.ParameterValues("Chen2020")
        pvals.update(
            {"Upper voltage cut-off [V]": 6, "Open-circuit voltage at 100% SOC [V]": 6}
        )
        param = pybamm.LithiumIonParameters()
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(pvals, param=param)
        inputs = {
            "Q_n": pvals.evaluate(param.n.Q_init),
            "Q_p": pvals.evaluate(param.p.Q_init),
            "Q_Li": pvals.evaluate(param.Q_Li_particles_init),
        }
        with pytest.raises(ValueError, match=r"upper bound of the voltage, 5.3616V"):
            esoh_solver._check_esoh_feasible(inputs)
        # Slightly wider, as the stoichiometries can reach 0 and 1
        with pytest.raises(ValueError, match=r"upper bound of the voltage, 5.3684V"):
            pybamm.lithium_ion.ElectrodeSOHComposite._check_esoh_feasible(
                pvals, param, None, None
            )

    def test_chen2020_composite_defaults_hysteresis(self):
        pvals = pybamm.ParameterValues("Chen2020_composite")
        # Solving ESOH with the original Chen2020_composite parameters gives a 0% SOC
        # voltage of 2.53V not 2.5V. We fix this by reducing the secondary initial
        # concentration, which adjusts Q_Li to make the system consistent.
        pvals.update(
            {
                "Secondary: Initial concentration in negative electrode [mol.m-3]": 2.3512e05
            }
        )
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "current sigmoid"), "single"),
        }
        param = pybamm.LithiumIonParameters(options=options)
        tol = 1e-12
        results_discharge = pybamm.lithium_ion.get_initial_stoichiometries_composite(
            "4.0 V",
            pvals,
            param=param,
            options=options,
            tol=tol,
            direction="discharge",
        )
        results_charge = pybamm.lithium_ion.get_initial_stoichiometries_composite(
            "4.0 V",
            pvals,
            param=param,
            options=options,
            tol=tol,
            direction="charge",
        )
        # Basic sanity: solution includes expected variables and bounded stoichiometries
        for key in results_discharge:
            if key.startswith(("x_", "y_")):
                val_discharge = results_discharge[key]
                val_charge = results_charge[key]
                # Check both values are bounded
                assert 0 <= val_discharge <= 1
                assert 0 <= val_charge <= 1
                # Check values are approximately equal if not 'init' in key (same
                # voltage may be different stoichiometries due to hysteresis)
                if "init" not in key:
                    assert val_discharge == pytest.approx(val_charge, rel=tol * 100)

    def test_chen2020_composite_solve_with_hysteresis(self):
        pvals = pybamm.ParameterValues("Chen2020_composite")
        pvals.update(
            {
                "Secondary: Initial concentration in negative electrode [mol.m-3]": 2.3512e05
            }
        )
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "current sigmoid"), "single"),
        }
        param = pybamm.LithiumIonParameters(options=options)

        # Test that solver works with hysteresis in both directions
        for direction in ["charge", "discharge"]:
            results = pybamm.lithium_ion.get_initial_stoichiometries_composite(
                "4.0 V",
                pvals,
                param=param,
                options=options,
                tol=1e-6,
                direction=direction,
            )

            # Verify all stoichiometries are within bounds
            for key in results:
                if key.startswith(("x_", "y_")):
                    assert 0 <= results[key] <= 1, (
                        f"Stoichiometry {key} out of bounds: {results[key]}"
                    )

    @staticmethod
    def _composite_soc_hysteresis(initial_value, h0):
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "one-state hysteresis"), "single"),
        }
        parameter_values = pybamm.ParameterValues("Chen2020_composite")
        parameter_values.update(
            {"Secondary: Initial hysteresis state in negative electrode": h0}
        )
        results = pybamm.lithium_ion.get_initial_stoichiometries_composite(
            initial_value, parameter_values, options=options
        )
        return results, parameter_values, pybamm.LithiumIonParameters(options)

    def test_composite_soc_split_on_initial_hysteresis_state(self):
        totals = []
        for h0 in [-1, 0, 1]:
            results, parameter_values, param = self._composite_soc_hysteresis(0.5, h0)
            x_1, x_2 = results["x_init_1"], results["x_init_2"]
            # The phases start in equilibrium on the OCP at h0
            U_1 = param.n.prim.U(x_1, param.T_ref)
            U_2 = (1 + h0) / 2 * param.n.sec.U(x_2, param.T_ref, "delithiation") + (
                1 - h0
            ) / 2 * param.n.sec.U(x_2, param.T_ref, "lithiation")
            assert parameter_values.evaluate(U_1 - U_2) == pytest.approx(0, abs=1e-6)
            # The SOC sets the total lithium, whatever h0 is
            Q_1 = parameter_values.evaluate(param.n.prim.Q_init)
            Q_2 = parameter_values.evaluate(param.n.sec.Q_init)
            totals.append((Q_1 * x_1 + Q_2 * x_2, results["y_init_1"], x_2))
        for total, y, _ in totals[1:]:
            assert total == pytest.approx(totals[0][0])
            assert y == pytest.approx(totals[0][1])
        # ... but not how it is split between the phases
        assert totals[0][2] < totals[1][2] < totals[2][2]

    @pytest.mark.parametrize("h0", [-1, 1])
    def test_composite_soc_start_matches_voltage_start(self, h0):
        soc_results, parameter_values, param = self._composite_soc_hysteresis(0.5, h0)
        V = parameter_values.evaluate(
            param.p.prim.U(soc_results["y_init_1"], param.T_init)
            - param.n.prim.U(soc_results["x_init_1"], param.T_init)
        ).item()
        voltage_results, _, _ = self._composite_soc_hysteresis(f"{V} V", h0)
        for key in ["x_init_1", "x_init_2", "y_init_1"]:
            assert voltage_results[key] == pytest.approx(soc_results[key], abs=1e-6)

    def test_composite_soc_limit_on_initial_hysteresis_state(self):
        # 100% SOC is reached by charging (h = -1)
        results, _, _ = self._composite_soc_hysteresis(1.0, -1)
        for phase in ["1", "2"]:
            assert results[f"x_init_{phase}"] == pytest.approx(
                results[f"x_100_{phase}"], abs=1e-6
            )

    @pytest.mark.parametrize("initial_value", [0.5, "3.7 V"])
    def test_composite_initial_hysteresis_state_defaults_to_zero(self, initial_value):
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "one-state hysteresis"), "single"),
        }
        parameter_values = pybamm.ParameterValues("Chen2020_composite")
        results = pybamm.lithium_ion.get_initial_stoichiometries_composite(
            initial_value, parameter_values, options=options
        )
        expected, _, _ = self._composite_soc_hysteresis(initial_value, 0)
        for key in ["x_init_1", "x_init_2", "y_init_1"]:
            assert results[key] == pytest.approx(expected[key])
        # The caller's parameter values are left as they were
        name = "Secondary: Initial hysteresis state in negative electrode"
        assert name not in parameter_values

    @pytest.mark.parametrize(
        "area_scale",
        [pytest.param(1, id="normal-cell"), pytest.param(1000, id="large-cell")],
    )
    def test_large_composite_cell_capacity_residuals(self, area_scale):
        parameters = pybamm.ParameterValues("Chen2020_composite")
        options = pybamm.BatteryModelOptions(
            {
                "particle phases": ("2", "1"),
                "open-circuit potential": (("single", "current sigmoid"), "single"),
            }
        )
        initial_stoichiometries = pybamm.lithium_ion.ElectrodeSOHComposite._solve_full(
            ("SOC", 0.5), parameters, direction="discharge", options=options
        )
        parameters.update(
            {"Electrode width [m]": parameters["Electrode width [m]"] * area_scale}
        )
        model = pybamm.lithium_ion.ElectrodeSOHComposite(
            options, "discharge", initialization_method="SOC"
        )
        tolerance = 1e-6
        simulation = pybamm.Simulation(
            model,
            parameter_values=parameters,
            solver=pybamm.AlgebraicSolver("lsq", tol=tolerance),
        )

        # Area scaling preserves stoichiometries; reuse the physical root to
        # isolate residual accuracy from the optimizer's basin of attraction.
        pybamm.lithium_ion.ElectrodeSOHComposite._solve_full(
            ("SOC", 0.5),
            parameters,
            direction="discharge",
            options=options,
            initial_conditions=initial_stoichiometries,
            esoh_sim=simulation,
        )

        solution = simulation.solution
        residuals = np.asarray(
            simulation.built_model.concatenated_algebraic.evaluate(
                t=0, y=solution.all_ys[-1], inputs=solution.all_inputs[-1]
            )
        )
        assert np.isfinite(residuals).all()
        np.testing.assert_array_less(np.abs(residuals), tolerance)


class TestElectrodeSOHMSMR:
    def test_known_solution(self, options):
        param = pybamm.LithiumIonParameters(options=options)
        parameter_values = pybamm.ParameterValues("MSMR_Example")
        direction = None
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param, options=options
        )

        Vmin = 2.8
        Vmax = 4.2
        Q_n = parameter_values.evaluate(param.n.Q_init)
        Q_p = parameter_values.evaluate(param.p.Q_init)
        Q_Li = parameter_values.evaluate(param.Q_Li_particles_init)

        inputs = {"Q_Li": Q_Li, "Q_n": Q_n, "Q_p": Q_p}

        # Solve the model and check outputs
        sol = esoh_solver.solve(inputs)

        assert sol["Up(y_100) - Un(x_100)"] == pytest.approx(Vmax, abs=1e-05)
        assert sol["Up(y_0) - Un(x_0)"] == pytest.approx(Vmin, abs=1e-05)
        assert sol["Q_Li"] == pytest.approx(Q_Li, abs=1e-05)
        assert set(esoh_solver.variable_names) == set(sol)

        # Solve with split esoh and check outputs
        ics = esoh_solver._set_up_solve(inputs, direction)
        sol_split = esoh_solver._solve_split(inputs, ics, direction)
        for key in sol:
            if key != "Maximum theoretical energy [W.h]":
                assert sol[key] == pytest.approx(sol_split[key], abs=1e-05)

        # Check feasibility checks can be performed successfully
        esoh_solver._check_esoh_feasible(inputs)

    def test_known_solution_cell_capacity(self, options):
        param = pybamm.LithiumIonParameters(options)
        parameter_values = pybamm.ParameterValues("MSMR_Example")

        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values,
            param=param,
            known_value="cell capacity",
            options=options,
        )

        Vmin = 2.8
        Vmax = 4.2
        Q_n = parameter_values.evaluate(param.n.Q_init)
        Q_p = parameter_values.evaluate(param.p.Q_init)
        Q = parameter_values.evaluate(param.Q)

        inputs = {"Q": Q, "Q_n": Q_n, "Q_p": Q_p}

        # Solve the model and check outputs
        sol = esoh_solver.solve(inputs)

        assert sol["Up(y_100) - Un(x_100)"] == pytest.approx(Vmax, abs=1e-05)
        assert sol["Up(y_0) - Un(x_0)"] == pytest.approx(Vmin, abs=1e-05)
        assert sol["Q"] == pytest.approx(Q, abs=1e-05)

    def test_error(self, options):
        param = pybamm.LithiumIonParameters(options)
        parameter_values = pybamm.ParameterValues("MSMR_Example")

        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values,
            param=param,
            known_value="cell capacity",
            options=options,
        )
        with pytest.raises(ValueError, match=r"solve_for must be "):
            esoh_solver._get_electrode_soh_sims_split(None)


class TestElectrodeSOHHalfCell:
    def test_known_solution(self):
        model = pybamm.lithium_ion.ElectrodeSOHHalfCell()
        param = pybamm.LithiumIonParameters({"working electrode": "positive"})
        parameter_values = pybamm.ParameterValues("Xu2019")
        Q_w = parameter_values.evaluate(param.p.Q_init)
        sim = pybamm.Simulation(model, parameter_values=parameter_values)
        V_min = 3.5
        V_max = 4.2
        # Solve the model and check outputs
        sol = sim.solve([0], inputs={"Q_w": Q_w})
        assert sol["Uw(x_100)"].data[0] == pytest.approx(V_max, abs=1e-05)
        assert sol["Uw(x_0)"].data[0] == pytest.approx(V_min, abs=1e-05)

    @staticmethod
    def _get_params_and_options_composite_half_cell():
        """Set up parameters for composite positive electrode using Chen2020_composite negative parameters"""
        # Start with Chen2020_composite parameters
        params = pybamm.ParameterValues("Chen2020_composite")

        # Convert essential negative electrode parameters to positive electrode parameters
        # Remove unnecessary parameters: particle diffusivity, radius, exchange current density
        # Primary phase (Graphite-like) -> Primary positive
        params.update(
            {
                "Primary: Maximum concentration in positive electrode [mol.m-3]": params[
                    "Primary: Maximum concentration in negative electrode [mol.m-3]"
                ],
                "Primary: Initial concentration in positive electrode [mol.m-3]": params[
                    "Primary: Initial concentration in negative electrode [mol.m-3]"
                ],
                "Primary: Positive electrode OCP [V]": params[
                    "Primary: Negative electrode OCP [V]"
                ],
                "Primary: Positive electrode active material volume fraction": params[
                    "Primary: Negative electrode active material volume fraction"
                ],
                "Primary: Positive electrode OCP entropic change [V.K-1]": params[
                    "Primary: Negative electrode OCP entropic change [V.K-1]"
                ],
            }
        )

        # Secondary phase (Silicon-like) -> Secondary positive
        params.update(
            {
                "Secondary: Maximum concentration in positive electrode [mol.m-3]": params[
                    "Secondary: Maximum concentration in negative electrode [mol.m-3]"
                ],
                "Secondary: Initial concentration in positive electrode [mol.m-3]": params[
                    "Secondary: Initial concentration in negative electrode [mol.m-3]"
                ],
                "Secondary: Positive electrode lithiation OCP [V]": params[
                    "Secondary: Negative electrode lithiation OCP [V]"
                ],
                "Secondary: Positive electrode delithiation OCP [V]": params[
                    "Secondary: Negative electrode delithiation OCP [V]"
                ],
                "Secondary: Positive electrode OCP [V]": params[
                    "Secondary: Negative electrode OCP [V]"
                ],
                "Secondary: Positive electrode active material volume fraction": params[
                    "Secondary: Negative electrode active material volume fraction"
                ],
                "Secondary: Positive electrode OCP entropic change [V.K-1]": params[
                    "Secondary: Negative electrode OCP entropic change [V.K-1]"
                ],
            }
        )

        # Adjust voltage cutoffs and OCP values to be more achievable with the parameter mapping
        params.update(
            {
                "Lower voltage cut-off [V]": 0.02,
                "Upper voltage cut-off [V]": 2.5,
                "Open-circuit voltage at 0% SOC [V]": 0.02,
                "Open-circuit voltage at 100% SOC [V]": 2.5,
            }
        )

        # Set up composite electrode options
        # For composite positive electrode: negative=1 phase, positive=2 phases
        options = {
            "working electrode": "positive",
            "particle phases": ("1", "2"),  # (negative phases, positive phases)
            "open-circuit potential": "single",  # Required for ElectrodeSOHSolver
        }

        return params, options

    @pytest.mark.parametrize("initial_value", ["2.0 V", 0.5])
    def test_composite_positive_half_cell(self, initial_value):
        """Test electrode_soh_half_cell with composite positive electrode using Chen2020_composite negative parameters"""
        params, options = self._get_params_and_options_composite_half_cell()

        # Test that the model can be created with composite options
        model = pybamm.lithium_ion.ElectrodeSOHHalfCell(options=options)
        param = pybamm.LithiumIonParameters(options)

        # Verify it's detected as composite
        assert pybamm.lithium_ion.check_if_composite(options, "positive")

        # Get the required inputs for the simulation
        Q_w_1 = params.evaluate(param.p.prim.Q_init)
        Q_w_2 = params.evaluate(param.p.sec.Q_init)
        inputs = {"Q_w": Q_w_1, "Q_w_2": Q_w_2}

        # Create and run simulation
        sim = pybamm.Simulation(model, parameter_values=params)
        sol = sim.solve([0], inputs=inputs)

        # Verify that solution contains expected variables
        expected_vars = [
            "x_100",
            "x_0",
            "x_100_2",
            "x_0_2",
            "Q",
            "Uw(x_100)",
            "Uw(x_0)",
            "Uw(x_100_2)",
            "Uw(x_0_2)",
        ]
        for var in expected_vars:
            assert var in sol.all_models[0].variables
            assert len(sol[var].data) == 1  # Should have one data point

        # Verify stoichiometries are within bounds
        assert 0 <= sol["x_100"].data[0] <= 1
        assert 0 <= sol["x_0"].data[0] <= 1
        assert 0 <= sol["x_100_2"].data[0] <= 1
        assert 0 <= sol["x_0_2"].data[0] <= 1

        # Test voltage initialization
        if isinstance(initial_value, str) and initial_value.endswith("V"):
            V_target = float(initial_value[:-1])
            # Test that we can compute initial stoichiometries for this voltage
            result = pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                initial_value, params, param=param, options=options
            )
            assert "x" in result
            assert "x_2" in result

            # Verify the voltage matches (approximately)
            x_init_1 = result["x"]
            x_init_2 = result["x_2"]
            V_calc_1 = params.evaluate(param.p.prim.U(x_init_1, param.T_ref))
            V_calc_2 = params.evaluate(param.p.sec.U(x_init_2, param.T_ref))
            # For composite, we expect approximately the same voltage from both phases
            assert V_calc_1 == pytest.approx(
                V_target, abs=1e-5
            )  # Allow 1e-5V tolerance
            assert V_calc_2 == pytest.approx(V_target, abs=1e-5)

        # Test SOC initialization
        elif isinstance(initial_value, float):
            # Test that we can compute initial stoichiometries for this SOC
            result = pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                initial_value, params, param=param, options=options
            )
            assert "x" in result
            assert "x_2" in result

            # Verify stoichiometries are within reasonable bounds
            assert 0 <= result["x"] <= 1
            assert 0 <= result["x_2"] <= 1

    def test_composite_half_cell_min_max_stoichiometries(self):
        """Test that get_min_max_stoichiometries works with composite half-cell"""
        params, options = self._get_params_and_options_composite_half_cell()

        # For half-cell models, we use the ElectrodeSOHHalfCell directly
        # instead of the full-cell ElectrodeSOHSolver
        model = pybamm.lithium_ion.ElectrodeSOHHalfCell(options=options)
        param = pybamm.LithiumIonParameters(options)

        # Get the required inputs for the simulation
        Q_w_1 = params.evaluate(param.p.prim.Q_init)
        Q_w_2 = params.evaluate(param.p.sec.Q_init)
        inputs = {"Q_w": Q_w_1, "Q_w_2": Q_w_2}

        # Create and run simulation
        sim = pybamm.Simulation(model, parameter_values=params)
        sol = sim.solve([0], inputs=inputs)

        # Extract stoichiometries from the solution
        result = {
            "x_0": sol["x_0"].data[0],
            "x_100": sol["x_100"].data[0],
            "x_0_2": sol["x_0_2"].data[0],
            "x_100_2": sol["x_100_2"].data[0],
        }

        # Should return a dictionary with expected keys
        expected_keys = ["x_0", "x_100", "x_0_2", "x_100_2"]
        for key in expected_keys:
            assert key in result
            assert 0 <= result[key] <= 1

        # Test that the voltage limits are reasonable
        # Use the OCP values at 0% and 100% SOC that the SOH model targets
        V_max = params.evaluate(param.ocp_soc_100)
        V_min = params.evaluate(param.ocp_soc_0)

        # Calculate voltages at the min/max stoichiometries
        V_calc_max_1 = params.evaluate(param.p.prim.U(result["x_100"], param.T_ref))
        V_calc_max_2 = params.evaluate(param.p.sec.U(result["x_100_2"], param.T_ref))
        V_calc_min_1 = params.evaluate(param.p.prim.U(result["x_0"], param.T_ref))
        V_calc_min_2 = params.evaluate(param.p.sec.U(result["x_0_2"], param.T_ref))

        # The calculated voltages should be very close to the target limits
        # Using tight tolerance for voltage limit verification
        assert V_calc_max_1 == pytest.approx(V_max, abs=1e-5)  # Within 1e-5V of target
        assert V_calc_max_2 == pytest.approx(V_max, abs=1e-5)  # Within 1e-5V of target
        assert V_calc_min_1 == pytest.approx(V_min, abs=1e-5)  # Within 1e-5V of target
        assert V_calc_min_2 == pytest.approx(V_min, abs=1e-5)  # Within 1e-5V of target

    def test_composite_half_cell_error_warning_handling(self):
        """Test error handling for composite half-cell"""
        params, options = self._get_params_and_options_composite_half_cell()
        param = pybamm.LithiumIonParameters(options)

        # Test invalid SOC
        # the extreme initial value likely trips the solver after the warning fires
        with (
            pytest.warns(UserWarning, match=r"is greater than 1"),
            contextlib.suppress(pybamm.SolverError),
        ):
            pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                1.5, params, param=param, options=options
            )
        with (
            pytest.warns(UserWarning, match=r"is less than 0"),
            contextlib.suppress(pybamm.SolverError),
        ):
            pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                -0.1, params, param=param, options=options
            )

        # Test invalid voltage (too low)
        with (
            pytest.warns(UserWarning, match=r"outside the voltage limits"),
            contextlib.suppress(pybamm.SolverError),
        ):
            pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                "0.000001 V", params, param=param, options=options
            )

        # Test invalid voltage (too high)
        with pytest.warns(UserWarning, match=r"outside the voltage limits"):
            pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                "5.0 V", params, param=param, options=options
            )

        # Test invalid voltage format
        with pytest.raises(ValueError, match=r"Invalid initial value"):
            pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                "invalid", params, param=param, options=options
            )

    @pytest.mark.parametrize("h0", [-1, 0.5])
    def test_initial_voltage_hysteresis_state(self, h0):
        options = {
            "working electrode": "positive",
            "open-circuit potential": "one-state hysteresis",
        }
        parameter_values = pybamm.ParameterValues("Xu2019")
        U = parameter_values["Positive electrode OCP [V]"]
        parameter_values.update(
            {
                "Positive electrode lithiation OCP [V]": lambda sto: U(sto) - 0.05,
                "Positive electrode delithiation OCP [V]": lambda sto: U(sto) + 0.05,
                "Initial hysteresis state in positive electrode": h0,
            }
        )

        result = pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
            "3.9 V", parameter_values, options=options
        )

        # The OCP at h0 is U + 0.05 * h0
        U_init = parameter_values.evaluate(U(pybamm.Scalar(result["x"])))
        assert U_init + 0.05 * h0 == pytest.approx(3.9)

    # None leaves the initial hysteresis state unset, so it starts at 0
    @pytest.mark.parametrize("h0", [-1, None, 1])
    def test_composite_soc_split_on_initial_hysteresis_state(self, h0):
        params, options = self._get_params_and_options_composite_half_cell()
        options["open-circuit potential"] = (
            "single",
            ("single", "one-state hysteresis"),
        )
        U = params["Secondary: Positive electrode OCP [V]"]
        params.update(
            {
                "Secondary: Positive electrode lithiation OCP [V]": lambda sto: (
                    U(sto) - 0.05
                ),
                "Secondary: Positive electrode delithiation OCP [V]": lambda sto: (
                    U(sto) + 0.05
                ),
            },
        )
        if h0 is None:
            h0 = 0
        else:
            params["Secondary: Initial hysteresis state in positive electrode"] = h0
        param = pybamm.LithiumIonParameters(options)

        result = pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
            0.5, params, options=options
        )

        # The phases start in equilibrium on the OCP at h0, which is U + 0.05 * h0
        U_1 = params.evaluate(param.p.prim.U(pybamm.Scalar(result["x"]), param.T_ref))
        U_2 = params.evaluate(U(pybamm.Scalar(result["x_2"])))
        assert U_1 == pytest.approx(U_2 + 0.05 * h0, abs=1e-6)


class TestESOHAcceptance:
    def test_feasible_capacity_termination_keeps_both_cycles(self):
        # The unmodified voltage window gives a true capacity above the stop limit.
        parameters = pybamm.ParameterValues("Ai2020")
        experiment = pybamm.Experiment(
            [("Rest for 10 seconds",)] * 2, termination="2.3Ah capacity"
        )
        simulation = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), parameter_values=parameters, experiment=experiment
        )

        solution = simulation.solve()

        assert len(solution.cycles) == 2
        capacities = np.asarray(solution.summary_variables["Capacity [A.h]"])
        assert np.isfinite(capacities).all()
        assert (capacities > 2.3).all()


class TestInfeasibleESOHExperiments:
    def test_capacity_termination_rejects_infeasible_esoh(
        self, infeasible_esoh_parameters
    ):
        experiment = pybamm.Experiment(
            [("Rest for 10 seconds",)] * 2, termination="2.3Ah capacity"
        )
        simulation = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            parameter_values=infeasible_esoh_parameters,
            experiment=experiment,
        )

        with pytest.raises(
            ValueError, match=r"upper bound of the voltage.*less than.*6\.0000V"
        ):
            simulation.solve()

    def test_infeasible_esoh_does_not_block_ordinary_results(
        self, infeasible_esoh_parameters
    ):
        experiment = pybamm.Experiment([("Rest for 10 seconds",)] * 2)
        simulation = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            parameter_values=infeasible_esoh_parameters,
            experiment=experiment,
        )

        solution = simulation.solve()

        assert len(solution.cycles) == 2
        assert np.isfinite(solution["Voltage [V]"](solution.t)).all()
        np.testing.assert_array_equal(
            solution.summary_variables["Cycle number"], [1, 2]
        )
        # ESOH is evaluated lazily; its failure must not discard ordinary results.
        with pytest.raises(
            ValueError, match=r"upper bound of the voltage.*less than.*6\.0000V"
        ):
            solution.summary_variables["Capacity [A.h]"]


class TestCalculateTheoreticalEnergy:
    def test_efficiency(self, options):
        model = pybamm.lithium_ion.DFN(options={"calculate discharge energy": "true"})
        parameter_values = pybamm.ParameterValues("Chen2020")
        sim = pybamm.Simulation(model, parameter_values=parameter_values)
        sol = sim.solve([0, 3600], initial_soc=1.0)
        discharge_energy = sol["Discharge energy [W.h]"].entries[-1]
        theoretical_energy = (
            pybamm.lithium_ion.electrode_soh.calculate_theoretical_energy(
                parameter_values
            )
        )
        # Real energy should be less than discharge energy,
        # and both should be greater than 0
        assert discharge_energy < theoretical_energy
        assert 0 < discharge_energy
        assert 0 < theoretical_energy

    def test_integral_matches_calculate_theoretical_energy(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        param = pybamm.LithiumIonParameters()
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(parameter_values)
        x_100, y_100 = esoh_solver.get_initial_stoichiometries(1, "discharge")
        x_0, y_0 = esoh_solver.get_initial_stoichiometries(0, "discharge")
        Q_p = parameter_values.evaluate(param.p.prim.Q_init)
        inputs = {"x_100": x_100, "x_0": x_0, "y_100": y_100, "y_0": y_0, "Q_p": Q_p}

        electrode_soh = pybamm.lithium_ion.electrode_soh
        integral = electrode_soh.theoretical_energy_integral(
            parameter_values, param, inputs
        )
        energy = electrode_soh.calculate_theoretical_energy(parameter_values)
        assert integral == pytest.approx(energy, rel=1e-12)

    def test_repeated_solves_do_not_grow_parameter_cache(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        param = pybamm.LithiumIonParameters()
        inputs = {
            "Q_n": parameter_values.evaluate(param.n.Q_init),
            "Q_p": parameter_values.evaluate(param.p.Q_init),
            "V_min": 2.5,
            "V_max": 4.2,
        }
        Q_Li = parameter_values.evaluate(param.Q_Li_particles_init)
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(parameter_values)

        cache_sizes = []
        for i in range(3):
            esoh_solver.solve({**inputs, "Q_Li": Q_Li * (1 - 1e-6 * i)})
            cache_sizes.append(len(parameter_values._processor.cache))
        assert cache_sizes[1] == cache_sizes[2]


class TestGetInitialSOC:
    def test_initial_soc(self):
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Mohtat2020")
        T = parameter_values.evaluate(param.T_ref)

        x100, y100 = pybamm.lithium_ion.get_initial_stoichiometries(
            1, parameter_values, param=param, direction=None
        )
        V = parameter_values.evaluate(param.p.prim.U(y100, T) - param.n.prim.U(x100, T))
        assert V == pytest.approx(4.2)

        x0, y0 = pybamm.lithium_ion.get_initial_stoichiometries(
            0, parameter_values, param=param, direction=None
        )
        V = parameter_values.evaluate(param.p.prim.U(y0, T) - param.n.prim.U(x0, T))
        assert V == pytest.approx(2.8)

        x, y = pybamm.lithium_ion.get_initial_stoichiometries(
            0.4, parameter_values, param=param, direction=None
        )
        assert x == x0 + 0.4 * (x100 - x0)
        assert y == y0 - 0.4 * (y0 - y100)

        x, y = pybamm.lithium_ion.get_initial_stoichiometries(
            "4 V", parameter_values, param=param, direction=None
        )
        T = parameter_values.evaluate(param.T_ref)
        V = parameter_values.evaluate(param.p.prim.U(y, T) - param.n.prim.U(x, T))
        assert V == pytest.approx(4)

    @pytest.mark.parametrize("msmr", [False, True])
    def test_repeated_voltage_solves_do_not_grow_parameter_cache(self, msmr, options):
        if msmr:
            parameter_values = pybamm.ParameterValues("MSMR_Example")
        else:
            parameter_values = pybamm.ParameterValues("Chen2020")
            options = None
        name = "Negative electrode active material volume fraction"
        eps_n = parameter_values[name]
        parameter_values[name] = pybamm.InputParameter("eps_n")
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values,
            param=pybamm.LithiumIonParameters(options),
            options=options,
        )

        cache_sizes = []
        for scale in [1, 0.95, 0.9]:
            Un, Up = esoh_solver.get_initial_ocps(
                "3.9 V", inputs={"eps_n": eps_n * scale}
            )
            assert Up - Un == pytest.approx(3.9, abs=1e-5)
            cache_sizes.append(len(parameter_values._processor.cache))
        assert cache_sizes[1] == cache_sizes[2]

    def test_min_max_stoich(self):
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Mohtat2020")
        T = parameter_values.evaluate(param.T_ref)

        x0, x100, y100, y0 = pybamm.lithium_ion.get_min_max_stoichiometries(
            parameter_values, param=param, direction=None
        )
        V = parameter_values.evaluate(param.p.prim.U(y100, T) - param.n.prim.U(x100, T))
        assert V == pytest.approx(4.2)
        V = parameter_values.evaluate(param.p.prim.U(y0, T) - param.n.prim.U(x0, T))
        assert V == pytest.approx(2.8)

        x0, x100, y100, y0 = pybamm.lithium_ion.get_min_max_stoichiometries(
            parameter_values,
            param=param,
            known_value="cell capacity",
            direction=None,
        )
        V = parameter_values.evaluate(param.p.prim.U(y100, T) - param.n.prim.U(x100, T))
        assert V == pytest.approx(4.2)
        V = parameter_values.evaluate(param.p.prim.U(y0, T) - param.n.prim.U(x0, T))
        assert V == pytest.approx(2.8)

    def test_initial_soc_cell_capacity(self):
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Mohtat2020")
        T = parameter_values.evaluate(param.T_ref)

        x100, y100 = pybamm.lithium_ion.get_initial_stoichiometries(
            1,
            parameter_values,
            param=param,
            known_value="cell capacity",
            direction=None,
        )
        V = parameter_values.evaluate(param.p.prim.U(y100, T) - param.n.prim.U(x100, T))
        assert V == pytest.approx(4.2)

    def test_error_warning(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values_half_cell = pybamm.lithium_ion.DFN(
            {"working electrode": "positive"}
        ).default_parameter_values
        parameter_values_composite = pybamm.ParameterValues("Chen2020_composite")
        options_composite = {"particle phases": ("2", "1")}

        with pytest.warns(UserWarning, match=r"is greater than 1"):
            pybamm.lithium_ion.get_initial_stoichiometries(
                1.5, parameter_values, direction=None
            )

        with pytest.warns(UserWarning, match=r"is less than 0"):
            pybamm.lithium_ion.get_initial_stoichiometries(
                -0.1, parameter_values, direction=None
            )

        with pytest.warns(UserWarning, match=r"outside the voltage limits"):
            pybamm.lithium_ion.get_initial_stoichiometries(
                "1 V", parameter_values, direction=None
            )

        with pytest.raises(ValueError, match=r"Invalid initial value."):
            pybamm.lithium_ion.get_initial_stoichiometries(
                "5 A", parameter_values, direction=None
            )

        with pytest.warns(UserWarning, match=r"outside the voltage limits"):
            pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                "1 V", parameter_values_half_cell
            )

        with pytest.raises(ValueError, match=r"Invalid initial value."):
            pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                "5 A", parameter_values_half_cell
            )

        with pytest.warns(UserWarning, match=r"is greater than 1"):
            pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                1.5, parameter_values_half_cell
            )

        with pytest.warns(UserWarning, match=r"is less than 0"):
            pybamm.lithium_ion.get_initial_stoichiometry_half_cell(
                -0.1, parameter_values_half_cell
            )

        with pytest.raises(ValueError, match=r"Invalid initial value."):
            pybamm.lithium_ion.get_initial_stoichiometries_composite(
                "5 A", parameter_values_composite, options=options_composite
            )

        with pytest.warns(UserWarning, match=r"is greater than 1"):
            pybamm.lithium_ion.get_initial_stoichiometries_composite(
                1.001, parameter_values_composite, options=options_composite
            )

        with pytest.warns(UserWarning, match=r"is less than 0"):
            pybamm.lithium_ion.get_initial_stoichiometries_composite(
                -0.001, parameter_values_composite, options=options_composite
            )
        # Split results are starting guesses; the public initializer retries full.
        with (
            pytest.warns(DeprecationWarning, match=r"solve_split is deprecated"),
            pytest.warns(UserWarning, match=r"is greater than 1"),
        ):
            pybamm.lithium_ion.ElectrodeSOHComposite.solve_split(
                1.001, parameter_values_composite, options=options_composite
            )

        with (
            pytest.warns(DeprecationWarning, match=r"solve_split is deprecated"),
            pytest.warns(UserWarning, match=r"is less than 0"),
        ):
            pybamm.lithium_ion.ElectrodeSOHComposite.solve_split(
                -0.001, parameter_values_composite, options=options_composite
            )

        with pytest.raises(
            ValueError,
            match=r"Known value must be cell capacity or cyclable lithium capacity",
        ):
            pybamm.lithium_ion.ElectrodeSOHSolver(
                parameter_values, known_value="something else"
            )

        with pytest.raises(
            ValueError,
            match=r"Known value must be cell capacity or cyclable lithium capacity",
        ):
            param_MSMR = pybamm.lithium_ion.MSMR(
                {"number of MSMR reactions": "3"}
            ).param
            pybamm.models.full_battery_models.lithium_ion.electrode_soh._ElectrodeSOHMSMR(
                None, param=param_MSMR, known_value="something else"
            )

        with pytest.raises(
            ValueError,
            match=r"Known value must be cell capacity or cyclable lithium capacity",
        ):
            pybamm.models.full_battery_models.lithium_ion.electrode_soh._ElectrodeSOH(
                None, known_value="something else"
            )

    @pytest.mark.parametrize(
        "initial_soc, warning",
        [
            pytest.param(1.001, "is greater than 1", id="above-full"),
            pytest.param(-0.001, "is less than 0", id="below-empty"),
        ],
    )
    def test_out_of_range_composite_soc_does_not_accept_a_nonroot(
        self, initial_soc, warning, monkeypatch
    ):
        parameters = pybamm.ParameterValues("Chen2020_composite")
        options = {"particle phases": ("2", "1")}
        full_solutions = []
        original_solve = pybamm.Simulation.solve

        def record_solve(simulation, *args, **kwargs):
            solution = original_solve(simulation, *args, **kwargs)
            if isinstance(simulation.model, pybamm.lithium_ion.ElectrodeSOHComposite):
                full_solutions.append(solution)
            return solution

        # Recovery creates a new simulation, so retain the actual full retry too.
        monkeypatch.setattr(pybamm.Simulation, "solve", record_solve)
        with pytest.warns(UserWarning, match=warning):
            pybamm.lithium_ion.get_initial_stoichiometries_composite(
                initial_soc, parameters, options=options
            )

        # SOC is relative to voltage endpoints; both cases still have valid roots.
        solution = full_solutions[-1]
        residuals = solution.all_models[-1].concatenated_algebraic.evaluate(
            t=0, y=solution.all_ys[-1], inputs=solution.all_inputs[-1]
        )
        assert np.isfinite(residuals).all()
        np.testing.assert_array_less(np.abs(residuals), 1e-6)


class TestGetInitialOCP:
    def test_get_initial_ocp(self):
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Mohtat2020")
        Un, Up = pybamm.lithium_ion.get_initial_ocps(
            1, parameter_values, param=param, direction=None
        )
        assert Up - Un == pytest.approx(4.2)
        Un, Up = pybamm.lithium_ion.get_initial_ocps(
            0, parameter_values, param=param, direction=None
        )
        assert Up - Un == pytest.approx(2.8)
        Un, Up = pybamm.lithium_ion.get_initial_ocps(
            "4 V", parameter_values, param=param, direction=None
        )
        assert Up - Un == pytest.approx(4)

    @pytest.mark.parametrize("h0", [-1, 0.5])
    def test_get_initial_ocp_hysteresis_state(self, h0):
        options = {"open-circuit potential": ("one-state hysteresis", "single")}
        parameter_values = pybamm.ParameterValues("Chen2020")
        U = parameter_values["Negative electrode OCP [V]"]
        parameter_values.update(
            {
                "Negative electrode lithiation OCP [V]": lambda sto: U(sto) - 0.05,
                "Negative electrode delithiation OCP [V]": lambda sto: U(sto) + 0.05,
                "Initial hysteresis state in negative electrode": h0,
            }
        )

        x, _ = pybamm.lithium_ion.get_initial_stoichiometries(
            "3.9 V", parameter_values, options=options
        )
        Un, Up = pybamm.lithium_ion.get_initial_ocps(
            "3.9 V", parameter_values, options=options
        )

        # The OCP at h0 is U + 0.05 * h0
        U_init = parameter_values.evaluate(U(pybamm.Scalar(x)))
        assert Un == pytest.approx(U_init + 0.05 * h0)
        assert Up - Un == pytest.approx(3.9)

    def test_min_max_ocp(self):
        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Mohtat2020")

        Un_0, Un_100, Up_100, Up_0 = pybamm.lithium_ion.get_min_max_ocps(
            parameter_values, param=param, direction=None
        )
        assert Up_100 - Un_100 == pytest.approx(4.2)
        assert Up_0 - Un_0 == pytest.approx(2.8)


class TestGetInitialOCPMSMR:
    def test_get_initial_ocp(self, options):
        param = pybamm.LithiumIonParameters(options)
        parameter_values = pybamm.ParameterValues("MSMR_Example")
        Un, Up = pybamm.lithium_ion.get_initial_ocps(
            1, parameter_values, param=param, options=options
        )
        assert Up - Un == pytest.approx(4.2, abs=1e-05)
        Un, Up = pybamm.lithium_ion.get_initial_ocps(
            0, parameter_values, param=param, options=options, direction=None
        )
        assert Up - Un == pytest.approx(2.8, abs=1e-05)
        Un, Up = pybamm.lithium_ion.get_initial_ocps(
            "4 V", parameter_values, param=param, options=options
        )
        assert Up - Un == pytest.approx(4)

    def test_min_max_ocp(self, options):
        param = pybamm.LithiumIonParameters(options)
        parameter_values = pybamm.ParameterValues("MSMR_Example")

        Un_0, Un_100, Up_100, Up_0 = pybamm.lithium_ion.get_min_max_ocps(
            parameter_values, param=param, direction=None, options=options
        )
        assert Up_100 - Un_100 == pytest.approx(4.2)
        assert Up_0 - Un_0 == pytest.approx(2.8)

        Un_0, Un_100, Up_100, Up_0 = pybamm.lithium_ion.get_min_max_ocps(
            parameter_values, param=param, known_value="cell capacity", options=options
        )
        assert Up_100 - Un_100 == pytest.approx(4.2)
        assert Up_0 - Un_0 == pytest.approx(2.8)


class TestElectrodeSOHBatchedEvaluation:
    def test_evaluate_all_variables_fallbacks(self):
        import pickle

        param = pybamm.LithiumIonParameters()
        parameter_values = pybamm.ParameterValues("Mohtat2020")
        esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            parameter_values, param=param
        )
        inputs = {
            "Q_n": parameter_values.evaluate(param.n.Q_init),
            "Q_p": parameter_values.evaluate(param.p.Q_init),
            "Q_Li": parameter_values.evaluate(param.Q_Li_particles_init),
        }
        expected = esoh_solver.solve(inputs)
        sim = esoh_solver._get_electrode_soh_sims_full(None)
        base_sol = sim.solution

        # Multi-point solution triggers per-variable fallback
        multi_pt_sol = pybamm.Solution(
            [np.array([0.0, 1.0])],
            [np.hstack([base_sol.all_ys[0], base_sol.all_ys[0]])],
            base_sol.all_models,
            base_sol.all_inputs,
        )
        multi_pt_dict = esoh_solver._evaluate_all_variables(multi_pt_sol)
        for key in base_sol.all_models[0].variables:
            assert multi_pt_dict[key] == pytest.approx(expected[key])

        # Multi-segment solution triggers per-variable fallback
        multi_seg_sol = pybamm.Solution(
            [np.array([0.0]), np.array([1.0])],
            [base_sol.all_ys[0], base_sol.all_ys[0]],
            [base_sol.all_models[0], base_sol.all_models[0]],
            [base_sol.all_inputs[0], base_sol.all_inputs[0]],
        )
        multi_seg_dict = esoh_solver._evaluate_all_variables(multi_seg_sol)
        for key in base_sol.all_models[0].variables:
            assert multi_seg_dict[key] == pytest.approx(expected[key])

        # Model with a non-scalar spatial variable triggers per-variable fallback
        spm_sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
        spm_sol = spm_sim.solve([0, 1])
        one_pt_spm = pybamm.Solution(
            [spm_sol.all_ts[0][:1]],
            [spm_sol.all_ys[0][:, :1]],
            spm_sol.all_models,
            spm_sol.all_inputs,
        )
        spm_dict = esoh_solver._evaluate_all_variables(one_pt_spm)
        assert spm_dict["Voltage [V]"] == pytest.approx(
            one_pt_spm["Voltage [V]"].data[0]
        )

        # Fallback to sim.solution when _last_ics is cleared (standard and MSMR)
        esoh_solver._last_ics.clear()
        fallback_ics = esoh_solver._set_up_solve(inputs, None)
        assert set(fallback_ics) == {"x_100", "x_0", "y_100", "y_0"}

        msmr_options = {
            "open-circuit potential": "MSMR",
            "particle": "MSMR",
            "number of MSMR reactions": ("6", "4"),
            "intercalation kinetics": "MSMR",
        }
        msmr_param = pybamm.LithiumIonParameters(options=msmr_options)
        msmr_pvals = pybamm.ParameterValues("MSMR_Example")
        msmr_solver = pybamm.lithium_ion.ElectrodeSOHSolver(
            msmr_pvals, param=msmr_param, options=msmr_options
        )
        msmr_inputs = {
            "Q_n": msmr_pvals.evaluate(msmr_param.n.Q_init),
            "Q_p": msmr_pvals.evaluate(msmr_param.p.Q_init),
            "Q_Li": msmr_pvals.evaluate(msmr_param.Q_Li_particles_init),
        }
        msmr_solver.solve(msmr_inputs)
        msmr_solver._last_ics.clear()
        msmr_ics = msmr_solver._set_up_solve(msmr_inputs, None)
        assert set(msmr_ics) == {"Un(x_100)", "Un(x_0)", "Up(y_100)", "Up(y_0)"}

        # Pickling/unpickling resets evaluator caches cleanly
        restored = pickle.loads(pickle.dumps(esoh_solver))  # nosec B301
        assert restored._var_evaluators == {}
        assert restored._last_ics == {}
        restored_dict = restored.solve(inputs)
        assert restored_dict["x_100"] == pytest.approx(expected["x_100"])
