"""Integration tests: SPM solved via the Rust diffsol BDF solver."""

import numpy as np
import pytest

import pybamm


class TestDiffsolSPM:
    def test_spm_matches_idaklu(self):
        t_eval = np.linspace(0, 3600, 100)
        diffsol, idaklu = (
            pybamm.Simulation(
                pybamm.lithium_ion.SPM(), solver=solver_class(rtol=1e-8, atol=1e-8)
            ).solve(t_eval)
            for solver_class in (pybamm.DiffsolSolver, pybamm.IDAKLUSolver)
        )
        assert diffsol.termination == "final time"
        np.testing.assert_allclose(
            diffsol["Voltage [V]"](t_eval),
            idaklu["Voltage [V]"](t_eval),
            rtol=1e-6,
            atol=1e-7,
        )

    def test_dfn_matches_idaklu(self):
        t_eval = np.linspace(0, 100, 10)
        diffsol, idaklu = (
            pybamm.Simulation(
                pybamm.lithium_ion.DFN(), solver=solver_class(rtol=1e-6, atol=1e-6)
            ).solve(t_eval)
            for solver_class in (pybamm.DiffsolSolver, pybamm.IDAKLUSolver)
        )
        assert diffsol.termination == "final time"
        np.testing.assert_allclose(
            diffsol["Voltage [V]"](t_eval), idaklu["Voltage [V]"](t_eval), rtol=1e-5
        )

    def test_diffsol_output_variables(self):
        model = pybamm.lithium_ion.SPM()
        solver = pybamm.DiffsolSolver(output_variables=["Voltage [V]"])
        sim = pybamm.Simulation(model, solver=solver)

        sol = sim.solve([0, 3600])

        voltage = sol["Voltage [V]"].data
        assert len(voltage) > 0
        assert voltage[0] > 3.0
        assert voltage[0] < 5.0

    def test_diffsol_output_variables_with_event(self):
        model = pybamm.lithium_ion.SPM()
        model.events.append(
            pybamm.Event(
                "Voltage cutoff",
                model.variables["Voltage [V]"] - 3.2,
                pybamm.EventType.TERMINATION,
            )
        )

        solver = pybamm.DiffsolSolver(output_variables=["Voltage [V]"])
        sim = pybamm.Simulation(model, solver=solver)

        sol = sim.solve([0, 7200])

        assert sol.termination.startswith("event")
        assert sol.t[-1] < 7200
        voltage_end = sol["Voltage [V]"].data[-1]
        assert abs(voltage_end - 3.2) < 0.01


class TestDiffsolCubicOCP:
    @staticmethod
    def _cubic_ocp_parameter_values():
        pv = pybamm.ParameterValues("Chen2020")
        sto = np.linspace(0.0, 1.0, 200)
        un_cb = pv["Negative electrode OCP [V]"]
        up_cb = pv["Positive electrode OCP [V]"]
        un_data = np.array([float(un_cb(pybamm.Scalar(s)).evaluate()) for s in sto])
        up_data = np.array([float(up_cb(pybamm.Scalar(s)).evaluate()) for s in sto])

        def make_cubic_ocp(x_data, y_data, name):
            def ocp(stoich):
                return pybamm.Interpolant(
                    x_data, y_data, stoich, name=name, interpolator="cubic"
                )

            return ocp

        pv["Negative electrode OCP [V]"] = make_cubic_ocp(sto, un_data, "Un")
        pv["Positive electrode OCP [V]"] = make_cubic_ocp(sto, up_data, "Up")
        return pv

    def test_cubic_ocp_diffsol_vs_casadi(self):
        model = pybamm.lithium_ion.SPM()
        model.events = []
        pv = self._cubic_ocp_parameter_values()
        t_eval = np.linspace(0, 1800, 50)

        # Pass t_interp so both solvers output exactly on t_eval.
        ref_model = model.new_copy()
        ref_model.convert_to_format = "casadi"
        sol_casadi = pybamm.Simulation(
            ref_model,
            parameter_values=pv,
            solver=pybamm.IDAKLUSolver(),
        ).solve(t_eval, t_interp=t_eval)

        sol_diffsol = pybamm.Simulation(
            model.new_copy(),
            parameter_values=pv,
            solver=pybamm.DiffsolSolver(),
        ).solve(t_eval, t_interp=t_eval)

        np.testing.assert_allclose(
            sol_diffsol["Voltage [V]"].data,
            sol_casadi["Voltage [V]"].data,
            rtol=1e-4,
            atol=1e-6,
            err_msg="Diffsol cubic-OCP voltage differs from CasADi",
        )


class TestDiffsolECMNDInterpolants:
    def test_ecm_diffsol_vs_casadi(self):
        model = pybamm.equivalent_circuit.Thevenin()
        model.events = []
        pv = pybamm.ParameterValues("ECM_Example")
        t_eval = np.linspace(0, 600, 50)

        # Pass t_interp so both solvers output exactly on t_eval.
        ref_model = model.new_copy()
        ref_model.convert_to_format = "casadi"
        sol_casadi = pybamm.Simulation(
            ref_model,
            parameter_values=pv,
            solver=pybamm.IDAKLUSolver(),
        ).solve(t_eval, t_interp=t_eval)

        sol_diffsol = pybamm.Simulation(
            model.new_copy(),
            parameter_values=pv,
            solver=pybamm.DiffsolSolver(),
        ).solve(t_eval, t_interp=t_eval)

        np.testing.assert_allclose(
            sol_diffsol["Voltage [V]"].data,
            sol_casadi["Voltage [V]"].data,
            rtol=1e-4,
            atol=1e-6,
            err_msg="Diffsol ECM ND-interpolant voltage differs from CasADi",
        )


class TestDiffsolExperiment:
    def test_two_step_experiment_matches_idaklu(self):
        experiment = pybamm.Experiment(
            [
                "Discharge at 1C for 5 minutes",
                "Rest for 5 minutes",
            ]
        )

        def run(solver):
            sim = pybamm.Simulation(
                pybamm.lithium_ion.SPM(), experiment=experiment, solver=solver
            )
            return sim.solve()

        sol_diffsol = run(pybamm.DiffsolSolver(rtol=1e-8, atol=1e-8))
        sol_idaklu = run(pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-8))

        # A flat instruction list makes one cycle per instruction.
        assert len(sol_diffsol.cycles) == 2
        assert sol_diffsol.t[-1] == pytest.approx(600.0)
        # Off diffsol's grid this would measure interpolation error, not solver error.
        t_common = sol_diffsol.t
        np.testing.assert_allclose(
            sol_diffsol["Voltage [V]"](t_common),
            sol_idaklu["Voltage [V]"](t_common),
            rtol=1e-5,
            atol=1e-6,
        )


class TestDiffsolCurrentSteps:
    def test_a_pulsed_dfn_matches_idaklu(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values["Current function [A]"] = lambda t: (
            5.0 * ((t < 60) + (t >= 120) * (t < 180))
        )
        # Odd seconds stay off the corners, where the solvers' knots may differ.
        t_interp = np.arange(1.0, 240.0, 2.0)

        def run(solver):
            sim = pybamm.Simulation(
                pybamm.lithium_ion.DFN(),
                parameter_values=parameter_values,
                solver=solver,
            )
            return sim.solve([0, 240], t_interp=t_interp)

        sol_diffsol = run(pybamm.DiffsolSolver())
        sol_idaklu = run(pybamm.IDAKLUSolver())

        assert sol_diffsol.termination == "final time"
        np.testing.assert_allclose(
            sol_diffsol["Voltage [V]"](t_interp),
            sol_idaklu["Voltage [V]"](t_interp),
            atol=1e-4,
        )
