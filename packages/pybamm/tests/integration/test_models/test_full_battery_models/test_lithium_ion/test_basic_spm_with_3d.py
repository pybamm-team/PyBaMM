import numpy as np

import pybamm
from pybamm.meshes.unstructured_submesh import UnstructuredMeshGenerator

# The model names its faces by axis extreme; the unstructured box mesh names
# them by side.
_BOX_FACE_NAMES = {
    "left": "x_min",
    "right": "x_max",
    "front": "y_min",
    "back": "y_max",
    "bottom": "z_min",
    "top": "z_max",
}


class _AxisNamedBoxMesh(UnstructuredMeshGenerator):
    def __call__(self, lims, npts):
        submesh = super().__call__(lims, npts)
        submesh.boundary_faces = {
            _BOX_FACE_NAMES.get(tag, tag): faces
            for tag, faces in submesh.boundary_faces.items()
        }
        return submesh


class TestBasicSPMWith3DThermal:
    def _solve_pouch(self, parameter_values, finite_volume):
        model = pybamm.lithium_ion.Basic3DThermalSPM(
            options={"cell geometry": "pouch", "dimensionality": 3}
        )
        var_pts = dict(model.default_var_pts)
        kwargs = {}
        if finite_volume:
            var_pts.update({"x": 4, "y": 6, "z": 6})
            submesh_types = dict(model.default_submesh_types)
            submesh_types["cell"] = _AxisNamedBoxMesh()
            spatial_methods = dict(model.default_spatial_methods)
            spatial_methods["cell"] = pybamm.FiniteVolumeUnstructured()
            kwargs = {
                "submesh_types": submesh_types,
                "spatial_methods": spatial_methods,
            }
        else:
            var_pts.update({"x": None, "y": None, "z": None})
        sim = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            var_pts=var_pts,
            experiment=pybamm.Experiment(
                ["Discharge at 1C for 30 minutes", "Rest for 10 minutes"]
            ),
            **kwargs,
        )
        return sim.solve()

    def test_spm_3d_pouch_finite_volume(self):
        parameter_values = pybamm.ParameterValues("Marquis2019")
        parameter_values.update(
            {
                f"{face} face heat transfer coefficient [W.m-2.K-1]": 10
                for face in ("Left", "Right", "Front", "Back", "Bottom", "Top")
            },
            check_already_exists=False,
        )

        fv_solution = self._solve_pouch(parameter_values, finite_volume=True)
        fem_solution = self._solve_pouch(parameter_values, finite_volume=False)
        t = np.linspace(0, fv_solution.t[-1], 20)
        np.testing.assert_allclose(
            fv_solution["Voltage [V]"](t), fem_solution["Voltage [V]"](t), rtol=1e-4
        )
        # The temperature rise is ~0.1 K, so compare it absolutely
        name = "Volume-averaged cell temperature [K]"
        np.testing.assert_allclose(
            fv_solution[name](t), fem_solution[name](t), rtol=0, atol=5e-3
        )

        # A spatially varying ambient temperature drives a matching gradient
        L_y = parameter_values["Electrode width [m]"]
        L_z = parameter_values["Electrode height [m]"]

        def ambient_temperature(y, z, t):
            return 298.15 + 15 * y / L_y + 10 * z / L_z

        parameter_values["Ambient temperature [K]"] = ambient_temperature
        solution = self._solve_pouch(parameter_values, finite_volume=True)
        T = solution["Cell temperature [K]"].entries[:, -1]
        assert T.min() >= 298.15
        assert T.max() <= 298.15 + 25
        assert T.max() - T.min() > 10

    def test_spm_3d_vs_lumped_pouch(self):
        models = {
            "Lumped": pybamm.lithium_ion.SPM(options={"thermal": "lumped"}),
            "3D": pybamm.lithium_ion.Basic3DThermalSPM(
                options={"cell geometry": "pouch", "dimensionality": 3}
            ),
        }

        parameter_values = pybamm.ParameterValues("Marquis2019")
        h_values = [0.1, 1, 10, 100]

        experiment = pybamm.Experiment(
            [
                ("Discharge at 3C until 2.8V", "Rest for 10 minutes"),
            ]
        )

        var_pts = {
            "x_n": 20,
            "x_s": 20,
            "x_p": 20,
            "r_n": 30,
            "r_p": 30,
            "x": None,
            "y": None,
            "z": None,
        }

        all_solutions = {}

        for h in h_values:
            h_params = parameter_values.copy()
            h_params.update(
                {
                    "Total heat transfer coefficient [W.m-2.K-1]": h,
                    "Left face heat transfer coefficient [W.m-2.K-1]": h,
                    "Right face heat transfer coefficient [W.m-2.K-1]": h,
                    "Front face heat transfer coefficient [W.m-2.K-1]": h,
                    "Back face heat transfer coefficient [W.m-2.K-1]": h,
                    "Bottom face heat transfer coefficient [W.m-2.K-1]": h,
                    "Top face heat transfer coefficient [W.m-2.K-1]": h,
                }
            )

            solutions = {}
            for model_name, model in models.items():
                sim = pybamm.Simulation(
                    model,
                    parameter_values=h_params,
                    var_pts=var_pts,
                    experiment=experiment,
                )
                solutions[model_name] = sim.solve()

            all_solutions[h] = solutions

        for solutions in all_solutions.values():
            lumped_sol = solutions["Lumped"]
            three_d_sol = solutions["3D"]

            np.testing.assert_allclose(lumped_sol.t[-1], three_d_sol.t[-1], rtol=0.01)

            lumped_temp_final = lumped_sol[
                "Volume-averaged cell temperature [K]"
            ].entries[-1]
            three_d_temp_final = three_d_sol[
                "Volume-averaged cell temperature [K]"
            ].entries[-1]
            np.testing.assert_allclose(lumped_temp_final, three_d_temp_final, rtol=0.02)

            lumped_final_voltage = lumped_sol["Voltage [V]"].entries[-1]
            three_d_final_voltage = three_d_sol["Voltage [V]"].entries[-1]
            np.testing.assert_allclose(
                lumped_final_voltage, three_d_final_voltage, rtol=0.01
            )

    def test_spm_3d_vs_lumped_cylinder(self):
        models = {
            "Lumped": pybamm.lithium_ion.SPM(options={"thermal": "lumped"}),
            "3D": pybamm.lithium_ion.Basic3DThermalSPM(
                options={"cell geometry": "cylindrical", "dimensionality": 3}
            ),
        }

        parameter_values = pybamm.ParameterValues("NCA_Kim2011")
        h_values = [0.1, 1, 10, 100]

        experiment = pybamm.Experiment(
            [
                ("Discharge at 3C until 2.8V", "Rest for 10 minutes"),
            ]
        )

        var_pts = {
            "x_n": 20,
            "x_s": 20,
            "x_p": 20,
            "r_n": 30,
            "r_p": 30,
            "r_macro": None,
            "y": None,
            "z": None,
        }

        all_solutions = {}

        for h in h_values:
            h_params = parameter_values.copy()
            h_params.update(
                {
                    "Inner cell radius [m]": 0.005,
                    "Outer cell radius [m]": 0.018,
                    "Total heat transfer coefficient [W.m-2.K-1]": h,
                    "Outer radius heat transfer coefficient [W.m-2.K-1]": h,
                    "Inner radius heat transfer coefficient [W.m-2.K-1]": h,
                    "Bottom face heat transfer coefficient [W.m-2.K-1]": h,
                    "Top face heat transfer coefficient [W.m-2.K-1]": h,
                }
            )

            solutions = {}
            for model_name, model in models.items():
                sim = pybamm.Simulation(
                    model,
                    parameter_values=h_params,
                    var_pts=var_pts,
                    experiment=experiment,
                )
                solutions[model_name] = sim.solve()

            all_solutions[h] = solutions

        for solutions in all_solutions.values():
            lumped_sol = solutions["Lumped"]
            three_d_sol = solutions["3D"]

            np.testing.assert_allclose(lumped_sol.t[-1], three_d_sol.t[-1], rtol=0.01)
            lumped_temp_final = lumped_sol[
                "Volume-averaged cell temperature [K]"
            ].entries[-1]
            three_d_temp_final = three_d_sol[
                "Volume-averaged cell temperature [K]"
            ].entries[-1]
            np.testing.assert_allclose(lumped_temp_final, three_d_temp_final, rtol=0.02)

            lumped_final_voltage = lumped_sol["Voltage [V]"].entries[-1]
            three_d_final_voltage = three_d_sol["Voltage [V]"].entries[-1]
            np.testing.assert_allclose(
                lumped_final_voltage, three_d_final_voltage, rtol=0.01
            )
