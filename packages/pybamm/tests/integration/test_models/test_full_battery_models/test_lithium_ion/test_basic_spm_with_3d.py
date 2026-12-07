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
    def test_spm_3d_finite_volume_spatially_varying_ambient_pouch(self):
        model = pybamm.lithium_ion.Basic3DThermalSPM(
            options={"cell geometry": "pouch", "dimensionality": 3}
        )
        parameter_values = pybamm.ParameterValues("Marquis2019")
        L_y = parameter_values["Electrode width [m]"]
        L_z = parameter_values["Electrode height [m]"]

        def ambient_temperature(y, z, t):
            return 298.15 + 15 * y / L_y + 10 * z / L_z

        parameter_values.update(
            {
                "Ambient temperature [K]": ambient_temperature,
                **{
                    f"{face} face heat transfer coefficient [W.m-2.K-1]": 10
                    for face in ("Left", "Right", "Front", "Back", "Bottom", "Top")
                },
            }
        )
        submesh_types = dict(model.default_submesh_types)
        submesh_types["cell"] = _AxisNamedBoxMesh()
        spatial_methods = dict(model.default_spatial_methods)
        spatial_methods["cell"] = pybamm.FiniteVolumeUnstructured()
        var_pts = dict(model.default_var_pts)
        var_pts.update({"x": 4, "y": 6, "z": 6})
        sim = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            experiment=pybamm.Experiment(
                ["Discharge at 1C for 30 minutes", "Rest for 10 minutes"]
            ),
            submesh_types=submesh_types,
            spatial_methods=spatial_methods,
            var_pts=var_pts,
        )
        solution = sim.solve()

        # Probe the outermost cell centroids along y and z through the middle
        centroids = sim.mesh["cell"].cell_centroids
        low, high = centroids.min(axis=0), centroids.max(axis=0)
        middle = (low + high) / 2
        temperature = solution["Cell temperature [K]"]
        t_end = solution.t[-1]

        def rise_along(axis):
            ends = []
            for end in (low, high):
                x, y, z = np.where(np.arange(3) == axis, end, middle)
                ends.append(float(np.squeeze(temperature(t_end, x=x, y=y, z=z))))
            return ends[1] - ends[0]

        # The cell follows the ambient gradient, damped by in-plane conduction
        for axis, ambient_rise in (
            (1, 15 * (high[1] - low[1]) / L_y),
            (2, 10 * (high[2] - low[2]) / L_z),
        ):
            assert 0.5 * ambient_rise < rise_along(axis) < ambient_rise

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

    def test_spm_3d_finite_volume_unstructured_vs_scikit_fem_pouch(self, monkeypatch):
        from pybamm.meshes.unstructured_submesh import UnstructuredMeshGenerator

        options = {"cell geometry": "pouch", "dimensionality": 3}
        # The cooling BC's spatially varying T_amb does not discretise on this
        # mesh yet; use a time-only T_amb (Marquis2019's is uniform anyway).
        with monkeypatch.context() as patch:
            patch.setattr(
                pybamm.ThermalParameters,
                "T_amb",
                lambda self, y, z, t: pybamm.FunctionParameter(
                    "Ambient temperature [K]", {"Time [s]": t}
                ),
            )
            finite_volume = pybamm.lithium_ion.Basic3DThermalSPM(options=options)
        finite_element = pybamm.lithium_ion.Basic3DThermalSPM(options=options)

        # Cool only y_min ("Back") and z_max ("Top"), so a face placed on the
        # wrong axis or end changes the temperature field.
        parameter_values = pybamm.ParameterValues("Marquis2019")
        parameter_values.update(
            {
                f"{face} face heat transfer coefficient [W.m-2.K-1]": 0
                for face in ("Left", "Right", "Front", "Bottom")
            }
            | {
                "Back face heat transfer coefficient [W.m-2.K-1]": 1000,
                "Top face heat transfer coefficient [W.m-2.K-1]": 1000,
            }
        )
        experiment = pybamm.Experiment(["Discharge at 3C until 2.8V"])

        submesh_types = dict(finite_volume.default_submesh_types)
        submesh_types["cell"] = UnstructuredMeshGenerator()
        spatial_methods = dict(finite_volume.default_spatial_methods)
        spatial_methods["cell"] = pybamm.FiniteVolumeUnstructured()
        var_pts = dict(finite_volume.default_var_pts)
        var_pts.update({"x": 4, "y": 6, "z": 6})

        finite_volume_sim = pybamm.Simulation(
            finite_volume,
            parameter_values=parameter_values,
            experiment=experiment,
            submesh_types=submesh_types,
            spatial_methods=spatial_methods,
            var_pts=var_pts,
        )
        finite_volume_sim.solve()
        finite_element_sim = pybamm.Simulation(
            finite_element,
            parameter_values=parameter_values,
            experiment=experiment,
            var_pts=var_pts | {"x": None, "y": None, "z": None},
        )
        finite_element_sim.solve()

        # Probe both fields at the outermost finite-volume cell centroids
        centroids = finite_volume_sim.mesh["cell"].cell_centroids
        low, high = centroids.min(axis=0), centroids.max(axis=0)
        middle = (low + high) / 2
        ambient = parameter_values["Ambient temperature [K]"]

        def summary(sim):
            solution = sim.solution
            t_end = solution.t[-1]
            temperature = solution["Cell temperature [K]"]

            def at(axis, end):
                point = middle.copy()
                point[axis] = end[axis]
                x, y, z = point
                return float(np.squeeze(temperature(t_end, x=x, y=y, z=z)))

            rise = solution["Volume-averaged cell temperature [K]"](t_end) - ambient
            # far end minus cooled end along y and z
            return t_end, rise, at(1, high) - at(1, low), at(2, low) - at(2, high)

        fv_t_end, fv_rise, fv_dy, fv_dz = summary(finite_volume_sim)
        fe_t_end, fe_rise, fe_dy, fe_dz = summary(finite_element_sim)

        np.testing.assert_allclose(fv_t_end, fe_t_end, rtol=0.01)
        np.testing.assert_allclose(fv_rise, fe_rise, rtol=0.15)
        assert fv_dy > 0 and fv_dz > 0
        np.testing.assert_allclose([fv_dy, fv_dz], [fe_dy, fe_dz], rtol=0.2)
