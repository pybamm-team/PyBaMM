"""
Tests for the latexify.py
"""

import shutil

import pytest

import pybamm


class TestLatexify:
    @pytest.fixture
    def ode_model(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: 0}
        model.initial_conditions = {var: 0}
        return model

    def test_latexify(self):
        model_dfn = pybamm.lithium_ion.DFN()
        func_dfn = str(model_dfn.latexify())

        model_spme = pybamm.lithium_ion.SPMe()
        func_spme = str(model_spme.latexify())

        # Test model name
        assert "Single Particle Model with electrolyte Equations" in func_spme

        # Test newline=False
        assert r"\\" in str(model_spme.latexify(newline=False))

        # Test voltage equation name
        assert "Voltage [V]" in func_spme

        # Test derivative in boundary conditions
        assert r"\nabla" in func_spme

        # Test boundary conditions range
        assert "r =" in func_spme

        # Test derivative in equations
        assert "frac{d}{d t}" in func_spme

        # Test rhs geometry ranges
        assert "0 < r < " in func_spme

        # Test initial conditions
        assert "; t=0" in func_spme

        # Test DFN algebraic lhs
        assert "0 =" in func_dfn

        # Test concatenation cases
        try:
            assert "begin{cases}" in func_spme
            assert "end{cases}" in func_spme

        except AssertionError:
            for eqn in model_spme.rhs.values():
                concat_displays = model_spme._get_concat_displays(eqn)
                if concat_displays:
                    assert "begin{cases}" in str(concat_displays)
                    assert "end{cases}" in str(concat_displays)
                    break

        # Test parameters and variables
        assert "Parameters and Variables" in func_spme
        assert "coefficient" in func_spme
        assert "diffusivity" in func_spme

    def test_latexify_without_print_name(self):
        # A variable without a print name is written with its name, also in its
        # boundary conditions
        model = pybamm.lithium_ion.SPM()
        var = next(var for var in model.rhs if var in model.boundary_conditions)
        var.print_name = None
        latex = str(model.latexify())
        assert f"\\nabla {var.name} = " in latex

    def test_latexify_other_variables(self, ode_model):
        model_spme = pybamm.lithium_ion.SPMe()
        func_spme = str(
            model_spme.latexify(
                output_variables=["Electrolyte concentration [mol.m-3]"]
            )
        )
        assert "Electrolyte concentration [mol.m-3]" in func_spme

        # Default behavior when voltage is not in the model variables
        func = str(ode_model.latexify())
        assert "Voltage [V]" not in func

    @pytest.mark.parametrize(
        ("filename", "expected_kwargs"),
        [
            ("eqn.tex", {"outputTexFile": "eqn.tex"}),
            (
                "eqn.pdf",
                {
                    "output": "pdf",
                    "viewer": "file",
                    "filename": "eqn.pdf",
                    "euler": False,
                },
            ),
            (
                "eqn.png",
                {
                    "viewer": "file",
                    "filename": "eqn.png",
                    "dvioptions": ["-D", "900"],
                    "euler": False,
                },
            ),
            (
                "eqn.jpg",
                {
                    "viewer": "file",
                    "filename": "eqn.jpg",
                    "dvioptions": ["-D", "900"],
                    "euler": False,
                },
            ),
        ],
    )
    def test_sympy_preview(self, mocker, ode_model, filename, expected_kwargs):
        preview = mocker.patch("sympy.preview")
        ode_model.latexify(filename)
        preview.assert_called_once()
        assert preview.call_args.kwargs == expected_kwargs

    def test_sympy_preview_resolution_fallback(self, mocker, ode_model):
        preview = mocker.patch("sympy.preview", side_effect=[RuntimeError, None])
        with pytest.warns(UserWarning, match="rendering at the default resolution"):
            ode_model.latexify("eqn.png")
        assert preview.call_count == 2
        assert "dvioptions" not in preview.call_args.kwargs

    @pytest.mark.parametrize(
        ("ext", "converters"),
        [
            ("png", ["dvipng"]),
            ("jpg", ["dvipng"]),
            ("pdf", ["dvipdfmx", "dvipdfm", "dvipdf"]),
        ],
    )
    def test_sympy_preview_renders(self, tmp_path, ext, converters):
        if shutil.which("latex") is None or not any(map(shutil.which, converters)):
            pytest.skip(f"Rendering .{ext} needs LaTeX with one of {converters}")
        model_spme = pybamm.lithium_ion.SPMe()
        filename = tmp_path / f"equations.{ext}"
        model_spme.latexify(str(filename))
        assert filename.stat().st_size > 0

    def test_latexify_pouch_cell_tab_areas(self):
        model = pybamm.lithium_ion.SPM(
            {"thermal": "x-lumped", "cell geometry": "pouch", "dimensionality": 1}
        )
        assert r"\begin{cases}" in str(model.latexify())

    def test_latexify_with_lithium_plating(self):
        model = pybamm.lithium_ion.SPM(options={"lithium plating": "irreversible"})
        # Should not raise KeyError
        model.latexify()

    def test_latexify_geometry_ignores_non_symbol_print_name(self):
        class Bound:
            print_name = "ignored"

            def __str__(self):
                return "0"

        class Model(pybamm.BaseModel):
            @property
            def default_geometry(self):
                return {
                    "current collector": {
                        pybamm.standard_spatial_vars.z: {"min": Bound(), "max": 1}
                    }
                }

        model = Model()
        var = pybamm.Variable("u", domain="current collector")
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}
        equations = str(model.latexify())
        assert "ignored" not in equations
        assert "0 < z < 1" in equations

    def test_latexify_without_initial_condition(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("u")
        model.rhs = {var: -var}
        with pytest.raises(pybamm.ModelError, match=r"'u' has an rhs equation but no"):
            model.latexify()

    @pytest.mark.parametrize(
        ("z_range", "derivative", "geometry_range"),
        [
            ({"position": 1}, r"\frac{d}{d t} u", None),
            ({"min": 0, "max": 1}, r"\frac{\partial}{\partial t} u", "0 < z < 1"),
        ],
        ids=["point domain", "domain spanning a range"],
    )
    def test_latexify_time_derivative(self, z_range, derivative, geometry_range):
        class Model(pybamm.BaseModel):
            @property
            def default_geometry(self):
                # The tabs have no range, so they must not name the spatial variable
                return {
                    "current collector": {
                        pybamm.standard_spatial_vars.z: z_range,
                        "tabs": {"negative": {"z_centre": 1}},
                    }
                }

        model = Model()
        var = pybamm.Variable("u", domain="current collector")
        var.print_name = "u"
        model.rhs = {var: -var}
        model.initial_conditions = {var: 1}
        equations = str(model.latexify())

        assert derivative in equations
        if geometry_range is None:
            assert "< z <" not in equations
        else:
            assert geometry_range in equations
