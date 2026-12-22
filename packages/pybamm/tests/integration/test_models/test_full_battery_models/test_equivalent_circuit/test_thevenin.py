import numpy as np
import pytest

import pybamm
import tests


class TestThevenin:
    def test_basic_processing(self):
        model = pybamm.equivalent_circuit.Thevenin()
        modeltest = tests.StandardModelTest(model)
        modeltest.test_all()

    def test_ocv(self):
        model = pybamm.equivalent_circuit.Thevenin(
            options={"open-circuit voltage": "single"}
        )
        modeltest = tests.StandardModelTest(model)
        modeltest.test_all()

    def test_ocv_hysteresis(self):
        model = pybamm.equivalent_circuit.Thevenin(
            options={"open-circuit voltage": "one-state hysteresis"}
        )
        parameter_values = model.default_parameter_values

        ocv_function = parameter_values["Open-circuit voltage [V]"]
        ocv_expression = ocv_function(
            pybamm.Variable("Cell temperature [degC]"), pybamm.Variable("SoC")
        )
        soc_points = ocv_expression.x[0]
        ocv_values = ocv_expression.y

        def ocv_dch_function(T_cell, soc):
            return pybamm.Interpolant(soc_points, ocv_values - 0.15, soc, "OCV dch.")

        parameter_values.update(
            {
                "Initial hysteresis state": 1,
                "Hysteresis decay rate charge": 10,
                "Hysteresis decay rate discharge": 10,
                "Open-circuit voltage charge [V]": ocv_function,
                "Open-circuit voltage discharge [V]": ocv_dch_function,
            },
        )
        modeltest = tests.StandardModelTest(model, parameter_values=parameter_values)
        modeltest.test_all()

    def test_ocv_hysteresis_unequal_decay_rates(self):
        # h must decay at the charge rate on charge and at the discharge rate on
        # discharge: h(t) = s + (h0 - s) * exp(-gamma * |I| * t / (3600 * Q))
        model = pybamm.equivalent_circuit.Thevenin(
            options={"open-circuit voltage": "one-state hysteresis"}
        )
        parameter_values = model.default_parameter_values
        ocv_function = parameter_values["Open-circuit voltage [V]"]
        parameter_values.update(
            {
                "Hysteresis decay rate charge": 50,
                "Hysteresis decay rate discharge": 2,
                "Open-circuit voltage charge [V]": ocv_function,
                "Open-circuit voltage discharge [V]": ocv_function,
                "Initial hysteresis state": 0,
                "Initial SoC": 0.5,
            },
        )
        capacity = parameter_values["Cell capacity [A.h]"]
        t_eval = np.linspace(0, 600, 61)
        for current, gamma in [(20, 2), (-20, 50)]:
            parameter_values["Current function [A]"] = current
            sim = pybamm.Simulation(model, parameter_values=parameter_values)
            h = sim.solve(t_eval)["Hysteresis state"](t_eval)
            s = np.sign(-current)
            h_expected = s - s * np.exp(
                -gamma * abs(current) * t_eval / (3600 * capacity)
            )
            np.testing.assert_allclose(h, h_expected, rtol=1e-4, atol=1e-4)

    def test_ocv_hysteresis_initial_voltage(self):
        # A simulation started from a voltage must start at that OCV
        model = pybamm.equivalent_circuit.Thevenin(
            options={"open-circuit voltage": "one-state hysteresis"}
        )
        parameter_values = model.default_parameter_values
        ocv_function = parameter_values["Open-circuit voltage [V]"]
        parameter_values.update(
            {
                "Hysteresis decay rate charge": 10,
                "Hysteresis decay rate discharge": 10,
                "Open-circuit voltage charge [V]": ocv_function,
                "Open-circuit voltage discharge [V]": lambda T_cell, soc: (
                    ocv_function(T_cell, soc) - 0.15
                ),
                "Initial hysteresis state": 0,
            },
        )
        sim = pybamm.Simulation(model, parameter_values=parameter_values)
        solution = sim.solve([0, 1], initial_soc="3.6 V")
        assert solution["Open-circuit voltage [V]"](0) == pytest.approx(3.6, abs=1e-5)

    def test_diffusion(self):
        model = pybamm.equivalent_circuit.Thevenin(
            options={"diffusion element": "true"}
        )
        parameter_values = model.default_parameter_values

        parameter_values.update({"Diffusion time constant [s]": 580})
        modeltest = tests.StandardModelTest(model, parameter_values=parameter_values)
        modeltest.test_all()

    def test_diffusion_with_ocv_hysteresis(self):
        model = pybamm.equivalent_circuit.Thevenin(
            options={
                "open-circuit voltage": "one-state hysteresis",
                "diffusion element": "true",
            }
        )
        parameter_values = model.default_parameter_values
        ocv_function = parameter_values["Open-circuit voltage [V]"]
        parameter_values.update(
            {
                "Diffusion time constant [s]": 580,
                "Hysteresis decay rate charge": 10,
                "Hysteresis decay rate discharge": 10,
                "Open-circuit voltage charge [V]": ocv_function,
                "Open-circuit voltage discharge [V]": lambda T_cell, soc: (
                    ocv_function(T_cell, soc) - 0.3 * (1 - soc)
                ),
                "Initial hysteresis state": 0,
            },
        )
        modeltest = tests.StandardModelTest(model, parameter_values=parameter_values)
        modeltest.test_all()

    def test_diffusion_overpotential_is_a_loss(self):
        model = pybamm.equivalent_circuit.Thevenin(
            options={"diffusion element": "true"}
        )
        parameter_values = model.default_parameter_values
        parameter_values.update({"Diffusion time constant [s]": 580})
        experiment = pybamm.Experiment(
            ["Discharge at 20 A for 30 minutes", "Charge at 20 A for 30 minutes"]
        )
        sim = pybamm.Simulation(
            model, parameter_values=parameter_values, experiment=experiment
        )
        solution = sim.solve()

        # Discharging from rest depletes the surface, which must lower the voltage
        discharge = solution.cycles[0]
        eta = discharge["Diffusion overpotential [V]"](discharge.t)
        assert np.all(eta <= 0)
        assert eta[-1] < 0

        for cycle in solution.cycles:
            t = cycle.t
            current = cycle["Current [A]"](t)
            ocv = cycle["Open-circuit voltage [V]"](t)
            voltage = cycle["Voltage [V]"](t)
            np.testing.assert_allclose(
                cycle["Irreversible heat generation [W]"](t),
                current * (ocv - voltage),
                rtol=1e-10,
                atol=1e-12,
            )
