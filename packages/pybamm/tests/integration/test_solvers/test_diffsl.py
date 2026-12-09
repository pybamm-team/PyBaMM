#
# Tests for DiffSLExport class
#

import csv
import difflib
import importlib.util
import itertools
import logging
import time
from pathlib import Path

import numpy as np
import pytest

import pybamm

has_pydiffsol = importlib.util.find_spec("pydiffsol") is not None
logging.getLogger("diffsl").setLevel(logging.WARNING)

OUTPUT_DIFFSL = False
OUTPUT_PLOTS = False
OUTPUT_TIMING = False


@pytest.fixture(scope="session")
def timing_results():
    results = []
    yield results
    if not OUTPUT_TIMING:
        return
    csv_path = Path("diffsl_timing_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "test-name",
                "diffsl compilation time",
                "pybamm solve time",
                "diffsl solve time",
            ],
        )
        writer.writeheader()
        writer.writerows(results)
    logging.getLogger().info(f"Timing results written to {csv_path.resolve()}")


class TestDiffSLExport:
    @staticmethod
    def _simple_experiment():
        return pybamm.Experiment(
            [
                "Discharge at C/20 for 10 minutes",
                "Rest for 10 minutes",
                "Charge at C/20 for 10 minutes",
            ]
        )

    @staticmethod
    def _assert_same_program(simulation_code, model_code):
        # pytest would print the whole program on a mismatch; show where it differs
        diff = difflib.unified_diff(
            model_code.splitlines(),
            simulation_code.splitlines(),
            "model export",
            "simulation export",
            n=1,
            lineterm="",
        )
        first_lines = [line[:200] for line in itertools.islice(diff, 30)]
        if first_lines:
            pytest.fail("Exported DiffSL code differs:\n" + "\n".join(first_lines))

    @staticmethod
    def _plot_voltages(name, t, voltage_pybamm, voltage_diffsol):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot(t, voltage_pybamm, label="PyBaMM")
        ax.plot(t, voltage_diffsol, label="DiffSL")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Voltage [V]")
        ax.legend()
        fig.tight_layout()
        fig.savefig(Path(f"{name}.png"), dpi=150)
        plt.close(fig)

    @pytest.mark.skipif(not has_pydiffsol, reason="pydiffsol is not installed")
    # Slowest first, so xdist does not finish on a lone DFN compile
    @pytest.mark.parametrize(
        "model",
        [
            pybamm.lithium_ion.DFN(),
            pybamm.lithium_ion.SPMe(),
            pybamm.lithium_ion.SPM(),
        ],
        ids=["DFN", "SPMe", "SPM"],
    )
    @pytest.mark.parametrize(
        "inputs",
        [[], ["Lower voltage cut-off [V]"], ["Upper voltage cut-off [V]"]],
        ids=["no_inputs", "with_lower_cutoff", "with_upper_cutoff"],
    )
    def test_models(self, model, inputs, request, timing_results):
        import pydiffsol as ds

        pv = model.default_parameter_values.copy()
        pv_inputs = {}
        for input_name in inputs:
            input_value = (
                1.1 * pv[input_name]
                if "Upper voltage" in input_name
                else 0.9 * pv[input_name]
            )
            pv_inputs[input_name] = input_value
            pv[input_name] = "[input]"
        output_variable = "Voltage [V]"

        t0 = time.perf_counter()
        geometry = model.default_geometry
        model_param = pv.process_model(model, inplace=False)
        pv.process_geometry(geometry)
        spatial_methods = model.default_spatial_methods
        var_pts = model.default_var_pts
        submesh_types = model.default_submesh_types
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        disc = pybamm.Discretisation(mesh, spatial_methods)
        model_disc = disc.process_model(model_param, inplace=True)
        logger = logging.getLogger()
        logger.info(
            f"Pybamm simulation creation time: {time.perf_counter() - t0:.5f} seconds"
        )

        t0 = time.perf_counter()
        exporter = pybamm.DiffSLExport(model_disc)
        diffsl_code = exporter.to_diffeq(outputs=[output_variable])
        ds_inputs = exporter.map_inputs(pv_inputs, outputs=[output_variable])
        logger.info(f"DiffSL export time: {time.perf_counter() - t0:.5f} seconds")

        t0 = time.perf_counter()
        ode = ds.Ode(
            diffsl_code,
            matrix_type=ds.faer_sparse,
            scalar_type=ds.f64,
            linear_solver=ds.lu,
            ode_solver=ds.bdf,
        )
        compilation_time = time.perf_counter() - t0
        logger.info(f"DiffSL Ode compilation time: {compilation_time:.5f} seconds")
        ode.rtol = 1e-4
        ode.atol = 1e-6
        if isinstance(model, pybamm.lithium_ion.DFN):
            ode.ic_options.armijo_constant = 1e-1
            ode.options.max_nonlinear_solver_iterations = 100

        t_eval = [0, 3600]
        t_interp = np.linspace(t_eval[0], t_eval[1], 100)

        solver = pybamm.IDAKLUSolver(output_variables=[output_variable])
        solver.solve(model_disc, t_eval, t_interp=t_interp, inputs=pv_inputs)

        t0 = time.perf_counter()
        voltage_pybamm = solver.solve(
            model_disc, t_eval, t_interp=t_interp, inputs=pv_inputs
        )[output_variable].data
        pybamm_solve_time = time.perf_counter() - t0
        logger.info(f"Pybamm solve time: {pybamm_solve_time:.5f} seconds")

        _diffsol_solution = ode.solve_dense(ds_inputs, t_interp)
        t0 = time.perf_counter()
        diffsol_solution = ode.solve_dense(ds_inputs, t_interp)
        voltage_diffsol = diffsol_solution.ys
        diffsl_solve_time = time.perf_counter() - t0
        logger.info(f"DiffSL solve time: {diffsl_solve_time:.5f} seconds")
        if voltage_diffsol.shape[0] == 1:
            voltage_diffsol = voltage_diffsol.flatten()

        if OUTPUT_TIMING:
            timing_results.append(
                {
                    "test-name": request.node.name,
                    "diffsl compilation time": f"{compilation_time:.5f}",
                    "pybamm solve time": f"{pybamm_solve_time:.5f}",
                    "diffsl solve time": f"{diffsl_solve_time:.5f}",
                }
            )

        if OUTPUT_PLOTS:
            self._plot_voltages(
                request.node.name, t_interp, voltage_pybamm, voltage_diffsol
            )

        np.testing.assert_allclose(voltage_pybamm, voltage_diffsol, rtol=2e-3)

    # Slowest first, matching the compile tests
    @pytest.mark.parametrize(
        "model",
        [
            pybamm.lithium_ion.DFN(),
            pybamm.lithium_ion.SPMe(),
            pybamm.lithium_ion.SPM(),
        ],
        ids=["DFN", "SPMe", "SPM"],
    )
    @pytest.mark.parametrize(
        "inputs",
        [[], ["Lower voltage cut-off [V]"], ["Upper voltage cut-off [V]"]],
        ids=["no_inputs", "with_lower_cutoff", "with_upper_cutoff"],
    )
    def test_simulation_export_matches_model(self, model, inputs, request):
        """Without an experiment, a Simulation exports the same DiffSL program and
        inputs as its discretised model, so test_models' diffsol check covers it."""
        pv = model.default_parameter_values.copy()
        pv_inputs = {}
        for input_name in inputs:
            input_value = (
                1.1 * pv[input_name]
                if "Upper voltage" in input_name
                else 0.9 * pv[input_name]
            )
            pv_inputs[input_name] = input_value
            pv[input_name] = "[input]"
        # Copied before any processing, so the Simulation shares no cached state
        pv_simulation = pv.copy()
        output_variable = "Voltage [V]"

        geometry = model.default_geometry
        model_param = pv.process_model(model, inplace=False)
        pv.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        model_disc = disc.process_model(model_param, inplace=True)
        model_exporter = pybamm.DiffSLExport(model_disc)

        sim = pybamm.Simulation(
            model,
            parameter_values=pv_simulation,
            experiment_model_mode="unified",
            solver=pybamm.IDAKLUSolver(output_variables=[output_variable]),
        )
        sim_exporter = pybamm.DiffSLExport(sim)
        assert sim.built_model is not None
        diffsl_code = sim_exporter.to_diffeq(outputs=[output_variable])
        if OUTPUT_DIFFSL:
            Path(f"{request.node.name}.txt").write_text(diffsl_code)
        self._assert_same_program(
            diffsl_code, model_exporter.to_diffeq(outputs=[output_variable])
        )
        np.testing.assert_array_equal(
            sim_exporter.map_inputs(pv_inputs, outputs=[output_variable]),
            model_exporter.map_inputs(pv_inputs, outputs=[output_variable]),
        )

        t_eval = [0, 3600]
        t_interp = np.linspace(t_eval[0], t_eval[1], 100)
        voltage_model = pybamm.IDAKLUSolver(output_variables=[output_variable]).solve(
            model_disc, t_eval, t_interp=t_interp, inputs=pv_inputs
        )[output_variable](t_interp)
        # The second solve re-solves the already-built Simulation
        for _ in range(2):
            voltage_simulation = sim.solve(t_eval, t_interp=t_interp, inputs=pv_inputs)[
                output_variable
            ](t_interp)
            np.testing.assert_allclose(voltage_simulation, voltage_model, rtol=1e-10)

    @pytest.mark.skipif(not has_pydiffsol, reason="pydiffsol is not installed")
    # Slowest first, so xdist does not finish on a lone DFN compile
    @pytest.mark.parametrize(
        "model",
        [
            pybamm.lithium_ion.DFN(),
            pybamm.lithium_ion.SPMe(),
            pybamm.lithium_ion.SPM(),
        ],
        ids=["DFN", "SPMe", "SPM"],
    )
    @pytest.mark.parametrize(
        "inputs",
        [[], ["Lower voltage cut-off [V]"], ["Upper voltage cut-off [V]"]],
        ids=["no_inputs", "with_lower_cutoff", "with_upper_cutoff"],
    )
    def test_simulations_with_experiment(self, model, inputs, request, timing_results):
        import pydiffsol as ds

        pv = model.default_parameter_values.copy()
        pv_inputs = {}
        for input_name in inputs:
            input_value = (
                1.1 * pv[input_name]
                if "Upper voltage" in input_name
                else 0.9 * pv[input_name]
            )
            pv_inputs[input_name] = input_value
            pv[input_name] = "[input]"
        output_variable = "Voltage [V]"
        experiment = self._simple_experiment()
        solver = pybamm.IDAKLUSolver(output_variables=[output_variable])

        sim = pybamm.Simulation(
            model,
            parameter_values=pv,
            experiment=experiment,
            experiment_model_mode="unified",
            solver=solver,
        )

        t0 = time.perf_counter()
        exporter = pybamm.DiffSLExport(sim)
        diffsl_code = exporter.to_diffeq(outputs=[output_variable])
        ds_inputs = exporter.map_inputs(pv_inputs, outputs=[output_variable])
        logger = logging.getLogger()
        logger.info(f"DiffSL export time: {time.perf_counter() - t0:.5f} seconds")

        assert sim._built_experiment_model is not None
        if OUTPUT_DIFFSL:
            code_path = Path(f"{request.node.name}.txt")
            with open(code_path, "w") as f:
                f.write(diffsl_code)

        t0 = time.perf_counter()
        ode = ds.Ode(
            diffsl_code,
            matrix_type=ds.faer_sparse,
            scalar_type=ds.f64,
            linear_solver=ds.lu,
            ode_solver=ds.bdf,
        )
        compilation_time = time.perf_counter() - t0
        logger.info(f"DiffSL Ode compilation time: {compilation_time:.5f} seconds")
        ode.rtol = 1e-4
        ode.atol = 1e-6
        if isinstance(model, pybamm.lithium_ion.DFN):
            ode.ic_options.armijo_constant = 1e-1
            ode.options.max_nonlinear_solver_iterations = 100

        for _i in range(2):
            t0 = time.perf_counter()
            solution = sim.solve(inputs=pv_inputs)
        t_interp = solution.t

        voltage_pybamm = solution[output_variable].data
        pybamm_solve_time = time.perf_counter() - t0
        logger.info(f"Pybamm solve time: {pybamm_solve_time:.5f} seconds")

        _diffsol_solution = ode.solve_dense(ds_inputs, t_interp)
        t0 = time.perf_counter()
        diffsol_solution = ode.solve_dense(ds_inputs, t_interp)
        voltage_diffsol = diffsol_solution.ys
        diffsl_solve_time = time.perf_counter() - t0
        logger.info(f"DiffSL solve time: {diffsl_solve_time:.5f} seconds")
        if voltage_diffsol.shape[0] == 1:
            voltage_diffsol = voltage_diffsol.flatten()

        voltage_pybamm = np.interp(diffsol_solution.ts, solution.t, voltage_pybamm)

        if OUTPUT_TIMING:
            timing_results.append(
                {
                    "test-name": request.node.name,
                    "diffsl compilation time": f"{compilation_time:.5f}",
                    "pybamm solve time": f"{pybamm_solve_time:.5f}",
                    "diffsl solve time": f"{diffsl_solve_time:.5f}",
                }
            )

        if OUTPUT_PLOTS:
            self._plot_voltages(
                request.node.name, diffsol_solution.ts, voltage_pybamm, voltage_diffsol
            )

        # Note this tolerance is quite loose, for SPM and SPMe (not DFN) with experiment
        # there are often 1-2 points with higher error just after events,
        # unsure why the discrepancy occurs, maybe interpolation near events.
        # Error away from events is below solver tolerances.
        np.testing.assert_allclose(voltage_pybamm, voltage_diffsol, rtol=2e-3)

    @pytest.mark.skipif(not has_pydiffsol, reason="pydiffsol is not installed")
    def test_experiment_with_control_steps(self):
        import pydiffsol as ds

        model = pybamm.BaseModel()
        temperature = pybamm.Variable("Temperature [K]")
        heating = pybamm.Parameter("Heating power [W]")
        cooling = pybamm.Parameter("Cooling power [W]")
        model.rhs = {temperature: (heating - cooling) / 1000}
        model.initial_conditions = {temperature: 300}
        model.variables = {"Temperature [K]": temperature}
        experiment = pybamm.Experiment(
            [
                pybamm.step.ControlStep(
                    {"Heating power [W]": 100, "Cooling power [W]": 5}, duration=10
                ),
                pybamm.step.ControlStep(
                    {"Heating power [W]": 0, "Cooling power [W]": 7}, duration=20
                ),
            ]
        )
        sim = pybamm.Simulation(
            model,
            parameter_values=pybamm.ParameterValues(
                {"Heating power [W]": 0, "Cooling power [W]": 0}
            ),
            experiment=experiment,
            experiment_model_mode="unified",
        )

        output_variable = "Temperature [K]"
        exporter = pybamm.DiffSLExport(sim)
        diffsl_code = exporter.to_diffeq(outputs=[output_variable])
        ds_inputs = exporter.map_inputs({}, outputs=[output_variable])
        ode = ds.Ode(
            diffsl_code,
            matrix_type=ds.faer_sparse,
            scalar_type=ds.f64,
            linear_solver=ds.lu,
            ode_solver=ds.bdf,
        )
        ode.rtol = 1e-8
        ode.atol = 1e-10

        t_interp = np.linspace(0, 30, 31)
        diffsol_solution = ode.solve_dense(ds_inputs, t_interp)
        temperature_diffsol = diffsol_solution.ys.flatten()

        # 95 W for 10 s, then -7 W for 20 s, into a heat capacity of 1000 J/K
        ts = diffsol_solution.ts
        temperature_exact = 300 + np.where(
            ts <= 10, 0.095 * ts, 0.95 - 0.007 * (ts - 10)
        )
        np.testing.assert_allclose(temperature_diffsol, temperature_exact, rtol=1e-6)
        temperature_pybamm = sim.solve()[output_variable](ts)
        np.testing.assert_allclose(temperature_diffsol, temperature_pybamm, rtol=1e-6)

    @pytest.mark.skipif(not has_pydiffsol, reason="pydiffsol is not installed")
    def test_experiment_with_step_temperatures(self):
        import pydiffsol as ds

        model = pybamm.BaseModel()
        temperature = pybamm.Variable("Temperature [K]")
        ambient_temperature = pybamm.Parameter("Ambient temperature [K]")
        # Reading the current lets a step without a temperature act on the model
        current = pybamm.FunctionParameter(
            "Current function [A]", {"Time [s]": pybamm.t}
        )
        model.rhs = {temperature: (ambient_temperature - temperature) / 10 + current}
        model.initial_conditions = {temperature: 300}
        model.variables = {"Temperature [K]": temperature}
        experiment = pybamm.Experiment(
            [
                pybamm.step.string("Rest for 20 seconds", temperature="30 oC"),
                "Rest for 20 seconds",
                pybamm.step.string("Rest for 20 seconds", temperature="40 oC"),
            ]
        )
        sim = pybamm.Simulation(
            model,
            parameter_values=pybamm.ParameterValues(
                {"Ambient temperature [K]": 290, "Current function [A]": 0}
            ),
            experiment=experiment,
            experiment_model_mode="unified",
        )

        output_variable = "Temperature [K]"
        exporter = pybamm.DiffSLExport(sim)
        diffsl_code = exporter.to_diffeq(outputs=[output_variable])
        ds_inputs = exporter.map_inputs({}, outputs=[output_variable])
        ode = ds.Ode(
            diffsl_code,
            matrix_type=ds.faer_sparse,
            scalar_type=ds.f64,
            linear_solver=ds.lu,
            ode_solver=ds.bdf,
        )
        ode.rtol = 1e-8
        ode.atol = 1e-10

        diffsol_solution = ode.solve_dense(ds_inputs, np.linspace(0, 60, 61))
        temperature_diffsol = diffsol_solution.ys.flatten()

        # Relax towards 30 oC, then the parameter value, then 40 oC
        ts = diffsol_solution.ts
        temperature_exact = np.empty_like(ts)
        start = 300
        for index, ambient in enumerate([303.15, 290, 313.15]):
            in_step = (ts >= 20 * index) & (ts <= 20 * (index + 1))
            relaxation = np.exp(-(ts[in_step] - 20 * index) / 10)
            temperature_exact[in_step] = ambient + (start - ambient) * relaxation
            start = ambient + (start - ambient) * np.exp(-2)
        np.testing.assert_allclose(temperature_diffsol, temperature_exact, rtol=1e-6)
        temperature_pybamm = sim.solve()[output_variable](ts)
        # PyBaMM solves to its default tolerances, which are looser than the export's
        np.testing.assert_allclose(temperature_diffsol, temperature_pybamm, rtol=1e-3)

    @pytest.mark.skipif(not has_pydiffsol, reason="pydiffsol is not installed")
    def test_interpolant_solve_matches_pybamm(self):
        import pydiffsol as ds

        x_data = np.linspace(0.0, 1.0, 60)
        f_data = np.sin(3.0 * x_data) + 2.0

        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        interp = pybamm.Interpolant(x_data, f_data, y, name="table")
        # Drift slowly downward through the table so we sample many segments.
        model.rhs = {y: -0.05 * interp}
        model.initial_conditions = {y: pybamm.Scalar(0.9)}
        model.variables = {"y": y}
        pybamm.Discretisation().process_model(model)

        diffsl_code = pybamm.DiffSLExport(model).to_diffeq(outputs=["y"])
        ode = ds.Ode(
            diffsl_code,
            matrix_type=ds.faer_sparse,
            scalar_type=ds.f64,
            linear_solver=ds.lu,
            ode_solver=ds.bdf,
        )
        ode.rtol = 1e-8
        ode.atol = 1e-10
        t_interp = np.linspace(0.0, 5.0, 50)
        y_diffsol = ode.solve_dense(
            np.array([], dtype=np.float64), t_interp
        ).ys.flatten()

        assert np.all(np.isfinite(y_diffsol))
        # RHS is strictly negative over the table range -> monotone decrease.
        assert y_diffsol[-1] < y_diffsol[0]

        y_pybamm = (
            pybamm.CasadiSolver(rtol=1e-8, atol=1e-10).solve(model, t_interp)["y"].data
        )
        np.testing.assert_allclose(y_diffsol, y_pybamm, rtol=1e-5, atol=1e-5)

    @staticmethod
    def _solve_interpolant_of_time(interp, t):
        import pydiffsol as ds

        model = pybamm.BaseModel()
        z = pybamm.Variable("z")
        model.rhs = {z: pybamm.Scalar(0.0) * z}
        model.initial_conditions = {z: pybamm.Scalar(1.0)}
        model.variables = {"f": interp}
        pybamm.Discretisation().process_model(model)
        ode = ds.Ode(
            pybamm.DiffSLExport(model).to_diffeq(outputs=["f"]),
            matrix_type=ds.faer_sparse,
            scalar_type=ds.f64,
            linear_solver=ds.lu,
            ode_solver=ds.bdf,
        )
        return ode.solve_dense(np.array([], dtype=np.float64), t).ys.ravel()

    @pytest.mark.skipif(not has_pydiffsol, reason="pydiffsol is not installed")
    def test_linear_interpolant_with_steps_matches_evaluate(self):
        # Steps (including at the ends and repeated), the derivative (a step at
        # every knot), a single x, and both sides outside the data match evaluate
        x = np.array([1.0, 1.0, 2.0, 4.0, 4.0, 4.0, 7.0, 9.0, 9.0])
        y = np.array([9.0, 0.0, 2.0, 1.0, 5.0, 8.0, 4.0, 6.0, -3.0])
        knots = np.unique(x)
        t = np.unique(
            np.concatenate([np.linspace(0.0, 11.0, 221), knots, knots - 1e-9])
        )
        interp = pybamm.Interpolant(x, y, pybamm.t, name="steps")
        constant = pybamm.Interpolant(
            np.array([3.0, 3.0]), np.array([1.0, 2.0]), pybamm.t, name="constant"
        )
        for symbol in (
            interp,
            interp.diff(pybamm.t),
            constant,
            constant.diff(pybamm.t),
        ):
            expected = np.array([symbol.evaluate(t=time).item() for time in t])
            np.testing.assert_allclose(
                self._solve_interpolant_of_time(symbol, t),
                expected,
                rtol=1e-9,
                atol=1e-9,
            )

    @pytest.mark.skipif(not has_pydiffsol, reason="pydiffsol is not installed")
    def test_2d_linear_interpolant_matches_evaluate_outside_the_data(self):
        x0 = np.array([0.0, 1.5, 2.0, 4.0, 6.0])
        x1 = np.array([0.0, 0.7, 1.0, 2.5])
        data = np.random.default_rng(3).normal(size=(5, 4))
        # The path crosses both axes' ranges in both directions
        children = (pybamm.t - 1, 3.0 - 0.5 * pybamm.t)
        interp = pybamm.Interpolant([x0, x1], data, children, name="grid")
        t = np.linspace(0.0, 9.0, 181)
        expected = np.array([interp.evaluate(t=time).item() for time in t])
        np.testing.assert_allclose(
            self._solve_interpolant_of_time(interp, t), expected, rtol=1e-9, atol=1e-9
        )
