import numpy as np
import pytest

import pybamm
from pybamm.expression_tree.operations.serialise import Serialise


class TestBasic3DThermalSPMRoundTrip:
    @pytest.mark.parametrize(
        ("cell_geometry", "generator", "cell_var_pts"),
        [
            ("pouch", pybamm.UnstructuredMeshGenerator, {"x": 2, "y": 3, "z": 3}),
            (
                "cylindrical",
                pybamm.UnstructuredCylinderMeshGenerator,
                {"r_macro": 2, "z": 3},
            ),
        ],
    )
    def test_basic_3d_thermal_spm_save_load_solve(
        self, cell_geometry, generator, cell_var_pts, tmp_path
    ):
        model = pybamm.lithium_ion.Basic3DThermalSPM(
            options={"cell geometry": cell_geometry, "dimensionality": 3}
        )
        file_path = tmp_path / "model.json"
        Serialise.save_custom_model(model, filename=str(file_path))
        loaded = Serialise.load_custom_model(str(file_path))
        assert type(loaded.default_submesh_types["cell"]) is generator

        parameter_values = pybamm.ParameterValues("NCA_Kim2011")
        parameter_values.update(
            {
                "Current function [A]": 1.0,
                "Inner cell radius [m]": 0.005,
                "Outer cell radius [m]": 0.018,
                **{
                    f"{face} heat transfer coefficient [W.m-2.K-1]": 10
                    for face in (
                        "Inner radius",
                        "Outer radius",
                        "Left face",
                        "Right face",
                        "Front face",
                        "Back face",
                        "Bottom face",
                        "Top face",
                    )
                },
            },
        )
        var_pts = {
            "x_n": 5,
            "x_s": 5,
            "x_p": 5,
            "r_n": 5,
            "r_p": 5,
            **cell_var_pts,
        }
        solutions = [
            pybamm.Simulation(
                m, parameter_values=parameter_values, var_pts=var_pts
            ).solve([0, 100])
            for m in (model, loaded)
        ]
        t = np.linspace(0, 100, 11)
        for name in ("Voltage [V]", "Volume-averaged cell temperature [K]"):
            np.testing.assert_allclose(
                solutions[1][name](t), solutions[0][name](t), rtol=1e-6
            )
