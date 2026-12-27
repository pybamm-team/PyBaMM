#
# Tests for the Effective Current Collector Resistance models
#
import numpy as np
import pytest

import pybamm


class TestEffectiveResistance:
    def test_well_posed(self):
        model = pybamm.current_collector.EffectiveResistance({"dimensionality": 1})
        model.check_well_posedness()

        model = pybamm.current_collector.EffectiveResistance({"dimensionality": 2})
        model.check_well_posedness()

    def test_default_parameters(self):
        model = pybamm.current_collector.EffectiveResistance({"dimensionality": 1})
        assert model.default_parameter_values == pybamm.ParameterValues("Marquis2019")

    def test_default_geometry(self):
        model = pybamm.current_collector.EffectiveResistance({"dimensionality": 1})
        assert "current collector" in model.default_geometry
        assert "negative electrode" not in model.default_geometry

        model = pybamm.current_collector.EffectiveResistance({"dimensionality": 2})
        assert "current collector" in model.default_geometry
        assert "negative electrode" not in model.default_geometry

    def test_default_var_pts(self):
        model = pybamm.current_collector.EffectiveResistance({"dimensionality": 1})
        assert model.default_var_pts == {"y": 32, "z": 32}

    def test_default_solver(self):
        model = pybamm.current_collector.EffectiveResistance({"dimensionality": 1})
        assert isinstance(model.default_solver, pybamm.NonlinearSolver)

        model = pybamm.current_collector.EffectiveResistance({"dimensionality": 2})
        assert isinstance(model.default_solver, pybamm.NonlinearSolver)

    def test_bad_option(self):
        with pytest.raises(pybamm.OptionError, match=r"Dimension of"):
            pybamm.current_collector.EffectiveResistance({"dimensionality": 10})

    @staticmethod
    def _resistance(n, submesh_type, spatial_method):
        model = pybamm.current_collector.EffectiveResistance({"dimensionality": 2})
        param = model.default_parameter_values
        geometry = model.default_geometry
        param.process_model(model)
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(
            geometry, {"current collector": submesh_type}, {"y": n, "z": n}
        )
        pybamm.Discretisation(
            mesh, {"current collector": spatial_method}
        ).process_model(model)
        solution = model.default_solver.solve(model)
        return solution["Effective current collector resistance [Ohm]"].entries.item()

    def test_finite_volume_matches_finite_element(self):
        # Both converge at first order (the tab edges are singular), from
        # opposite sides, so the gap shrinks with the mesh
        gaps = []
        for n in [32, 64]:
            fem = self._resistance(
                n,
                pybamm.MeshGenerator(pybamm.ScikitUniform2DSubMesh),
                pybamm.ScikitFiniteElement(),
            )
            fvm = self._resistance(
                n,
                pybamm.UnstructuredMeshGenerator(element_type="quad"),
                pybamm.FiniteVolumeUnstructured(),
            )
            assert fvm > fem
            gaps.append((fvm - fem) / fem)
        assert gaps[1] < gaps[0] / 2
        assert gaps[1] < 0.04


class TestEffectiveResistancePostProcess:
    def test_get_processed_variables(self):
        # solve cheap SPM to test post-processing (think of an alternative test?)
        models = [
            pybamm.lithium_ion.SPM(),
            pybamm.current_collector.EffectiveResistance({"dimensionality": 1}),
            pybamm.current_collector.EffectiveResistance({"dimensionality": 2}),
            pybamm.current_collector.AlternativeEffectiveResistance2D(),
        ]
        var_pts = {"x_n": 5, "x_s": 5, "x_p": 5, "r_n": 5, "r_p": 5, "y": 5, "z": 5}
        param = models[0].default_parameter_values
        meshes = [None] * len(models)
        for i, model in enumerate(models):
            param.process_model(model)
            geometry = model.default_geometry
            param.process_geometry(geometry)
            meshes[i] = pybamm.Mesh(geometry, model.default_submesh_types, var_pts)
            disc = pybamm.Discretisation(meshes[i], model.default_spatial_methods)
            disc.process_model(model)
        t_eval = np.linspace(0, 100, 10)
        solution_1D = models[0].default_solver.solve(models[0], t_eval)
        # Process SPM V and I
        V = solution_1D["Voltage [V]"]
        I = solution_1D["Total current density [A.m-2]"]

        # Test potentials can be constructed and evaluated, and are finite away from
        # the time the current collector problem was solved at
        for model in models[1:]:
            solution = model.default_solver.solve(model)
            variables = model.post_process(solution, param, V, I)
            pts = np.array([0.1, 0.5, 0.9]) * min(
                param.evaluate(model.param.L_y), param.evaluate(model.param.L_z)
            )
            for var, processed_var in variables.items():
                if "Voltage [V]" in var:
                    value = processed_var(t=solution_1D.t[5])
                else:
                    if model.options["dimensionality"] == 1:
                        value = processed_var(t=solution_1D.t[5], z=pts)
                    else:
                        value = processed_var(t=solution_1D.t[5], y=pts, z=pts)
                assert np.all(np.isfinite(value))
