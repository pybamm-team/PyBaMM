import numpy as np
import pytest

import pybamm


def _final_rise_along(solution, centroids, axis):
    """
    Final cell temperature at the outermost centroid along ``axis`` (through the
    middle of the other axes), high end minus low end.
    """
    low, high = centroids.min(axis=0), centroids.max(axis=0)
    middle = (low + high) / 2
    temperature = solution["Cell temperature [K]"]
    t_end = solution.t[-1]
    ends = []
    for end in (low, high):
        x, y, z = np.where(np.arange(3) == axis, end, middle)
        ends.append(float(np.squeeze(temperature(t_end, x=x, y=y, z=z))))
    return ends[1] - ends[0]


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
        submesh_types["cell"] = pybamm.UnstructuredMeshGenerator()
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

        centroids = sim.mesh["cell"].cell_centroids
        low, high = centroids.min(axis=0), centroids.max(axis=0)

        # The cell follows the ambient gradient, damped by in-plane conduction
        for axis, ambient_rise in (
            (1, 15 * (high[1] - low[1]) / L_y),
            (2, 10 * (high[2] - low[2]) / L_z),
        ):
            rise = _final_rise_along(solution, centroids, axis)
            assert 0.5 * ambient_rise < rise < ambient_rise

    @staticmethod
    def _cylinder_parameters(heat_transfer_coefficients):
        parameter_values = pybamm.ParameterValues("NCA_Kim2011")
        parameter_values.update(
            {"Inner cell radius [m]": 0.005, "Outer cell radius [m]": 0.018}
            | {
                f"{face} heat transfer coefficient [W.m-2.K-1]": value
                for face, value in heat_transfer_coefficients.items()
            }
        )
        return parameter_values

    def test_spm_3d_finite_volume_spatially_varying_ambient_cylinder(self):
        model = pybamm.lithium_ion.Basic3DThermalSPM(
            options={"cell geometry": "cylindrical", "dimensionality": 3}
        )
        parameter_values = self._cylinder_parameters(
            dict.fromkeys(
                ("Inner radius", "Outer radius", "Bottom face", "Top face"), 1000
            )
        )
        r_inner, r_outer = 0.005, 0.018

        def ambient_temperature(r, z, t):
            return 298.15 + 20 * (r - r_inner) / (r_outer - r_inner)

        parameter_values.update({"Ambient temperature [K]": ambient_temperature})
        sim = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            experiment=pybamm.Experiment(["Rest for 30 minutes"]),
        )
        solution = sim.solve()
        assert isinstance(sim.mesh["cell"], pybamm.UnstructuredSubMesh)

        # The ambient depends on radius only, so the field is axisymmetric and
        # the outer wall ends warmer than the inner one
        temperature = solution["Cell temperature [K]"]
        t_end = solution.t[-1]
        height = parameter_values["Electrode height [m]"]

        def at(radius, angle):
            x, y = radius * np.cos(angle), radius * np.sin(angle)
            return float(np.squeeze(temperature(t_end, x=x, y=y, z=height / 2)))

        for radius in (0.007, 0.016):
            values = [at(radius, angle) for angle in (0.3, 2.0, 4.1)]
            np.testing.assert_allclose(values, values[0], atol=0.05)
        assert at(0.016, 0.3) - at(0.007, 0.3) > 1

    @pytest.mark.parametrize(
        ("cooled_wall", "face"), [("Outer radius", "r_max"), ("Inner radius", "r_min")]
    )
    def test_spm_3d_cylinder_wall_sees_its_own_ambient(self, cooled_wall, face):
        model = pybamm.lithium_ion.Basic3DThermalSPM(
            options={"cell geometry": "cylindrical", "dimensionality": 3}
        )
        parameter_values = self._cylinder_parameters(
            dict.fromkeys(
                ("Inner radius", "Outer radius", "Bottom face", "Top face"), 0
            )
            | {cooled_wall: 1000}
        )
        r_inner, r_outer = 0.005, 0.018

        def ambient_temperature(r, z, t):
            return 298.15 + 20 * (r - r_inner) / (r_outer - r_inner)

        parameter_values.update({"Ambient temperature [K]": ambient_temperature})
        sim = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            experiment=pybamm.Experiment(["Rest for 30 minutes"]),
        )
        solution = sim.solve()

        # The mesh's flat walls sit slightly off the nominal radius
        mesh = sim.mesh["cell"]
        wall_centroids = mesh.face_centroids[mesh.boundary_faces[face]]
        wall_radius = np.hypot(wall_centroids[:, 0], wall_centroids[:, 1])
        np.testing.assert_allclose(wall_radius, wall_radius[0])
        wall_ambient = ambient_temperature(wall_radius[0], 0, 0)
        # With one wall cooled and no heating, the cell settles at that wall's ambient
        np.testing.assert_allclose(
            solution["Cell temperature [K]"](solution.t[-1]), wall_ambient, atol=1e-3
        )

    @pytest.mark.parametrize("geometry", ["pouch", "cylindrical"])
    def test_spm_3d_interpolant_ambient(self, geometry):
        model = pybamm.lithium_ion.Basic3DThermalSPM(
            options={"cell geometry": geometry, "dimensionality": 3}
        )
        if geometry == "pouch":
            parameter_values = pybamm.ParameterValues("Marquis2019")
            parameter_values.update(
                {
                    f"{face} face heat transfer coefficient [W.m-2.K-1]": 1000
                    for face in ("Left", "Right", "Front", "Back", "Bottom", "Top")
                }
            )
        else:
            parameter_values = self._cylinder_parameters(
                dict.fromkeys(
                    ("Inner radius", "Outer radius", "Bottom face", "Top face"), 1000
                )
            )
        grid = (np.linspace(0, 0.3, 4), np.linspace(0, 0.3, 5))

        def ambient_temperature(first, second, t):
            return pybamm.Interpolant(grid, np.full((4, 5), 310.0), (first, second))

        parameter_values.update({"Ambient temperature [K]": ambient_temperature})
        sim = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            experiment=pybamm.Experiment(["Rest for 30 minutes"]),
        )
        solution = sim.solve()
        T_final = solution["Volume-averaged cell temperature [K]"](solution.t[-1])
        assert 298.15 < T_final <= 310.0 + 1e-6

    def test_spm_3d_finite_volume_unstructured_vs_scikit_fem_cylinder(self):
        options = {"cell geometry": "cylindrical", "dimensionality": 3}
        finite_volume = pybamm.lithium_ion.Basic3DThermalSPM(options=options)
        finite_element = pybamm.lithium_ion.Basic3DThermalSPM(options=options)

        # Cool only the outer wall and the top
        parameter_values = self._cylinder_parameters(
            {"Inner radius": 0, "Bottom face": 0, "Outer radius": 100, "Top face": 100}
        )
        experiment = pybamm.Experiment(["Discharge at 3C until 2.8V"])

        finite_volume_sim = pybamm.Simulation(
            finite_volume, parameter_values=parameter_values, experiment=experiment
        )
        finite_volume_sim.solve()
        assert isinstance(finite_volume_sim.mesh["cell"], pybamm.UnstructuredSubMesh)
        finite_element_sim = pybamm.Simulation(
            finite_element,
            parameter_values=parameter_values,
            experiment=experiment,
            submesh_types=finite_element.default_submesh_types
            | {"cell": pybamm.ScikitFemGenerator3D("cylinder", h=0.01)},
            spatial_methods=finite_element.default_spatial_methods
            | {"cell": pybamm.ScikitFiniteElement3D()},
            var_pts=finite_element.default_var_pts | {"r_macro": None, "z": None},
        )
        finite_element_sim.solve()

        ambient = parameter_values["Ambient temperature [K]"]
        summaries = []
        for sim in (finite_volume_sim, finite_element_sim):
            solution = sim.solution
            t_end = solution.t[-1]
            temperature = solution["Volume-averaged cell temperature [K]"]
            summaries.append((t_end, temperature(t_end) - ambient))
        (fv_t_end, fv_rise), (fe_t_end, fe_rise) = summaries

        np.testing.assert_allclose(fv_t_end, fe_t_end, rtol=0.01)
        # Both are mesh-converged to within 1%; they differ by ~5% between methods
        np.testing.assert_allclose(fv_rise, fe_rise, rtol=0.08)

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
            "x": 3,
            "y": 10,
            "z": 10,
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
            "r_macro": 3,
            "z": 5,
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

    def test_spm_3d_finite_volume_unstructured_vs_scikit_fem_pouch(self):
        options = {"cell geometry": "pouch", "dimensionality": 3}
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

        # The default is finite volumes; opt back in to scikit-fem explicitly
        var_pts = finite_volume.default_var_pts | {"x": 4, "y": 6, "z": 6}
        finite_volume_sim = pybamm.Simulation(
            finite_volume,
            parameter_values=parameter_values,
            experiment=experiment,
            var_pts=var_pts,
        )
        finite_volume_sim.solve()
        assert isinstance(finite_volume_sim.mesh["cell"], pybamm.UnstructuredSubMesh)
        finite_element_sim = pybamm.Simulation(
            finite_element,
            parameter_values=parameter_values,
            experiment=experiment,
            submesh_types=finite_element.default_submesh_types
            | {"cell": pybamm.ScikitFemGenerator3D("pouch", h="0.1")},
            spatial_methods=finite_element.default_spatial_methods
            | {"cell": pybamm.ScikitFiniteElement3D()},
            var_pts=var_pts | {"x": None, "y": None, "z": None},
        )
        finite_element_sim.solve()

        # Probe both fields at the outermost finite-volume cell centroids
        centroids = finite_volume_sim.mesh["cell"].cell_centroids
        ambient = parameter_values["Ambient temperature [K]"]

        def summary(sim):
            solution = sim.solution
            t_end = solution.t[-1]
            rise = solution["Volume-averaged cell temperature [K]"](t_end) - ambient
            # far end minus cooled end along y and z
            return (
                t_end,
                rise,
                _final_rise_along(solution, centroids, 1),
                -_final_rise_along(solution, centroids, 2),
            )

        fv_t_end, fv_rise, fv_dy, fv_dz = summary(finite_volume_sim)
        fe_t_end, fe_rise, fe_dy, fe_dz = summary(finite_element_sim)

        np.testing.assert_allclose(fv_t_end, fe_t_end, rtol=0.01)
        np.testing.assert_allclose(fv_rise, fe_rise, rtol=0.15)
        assert fv_dy > 0 and fv_dz > 0
        np.testing.assert_allclose([fv_dy, fv_dz], [fe_dy, fe_dz], rtol=0.2)
