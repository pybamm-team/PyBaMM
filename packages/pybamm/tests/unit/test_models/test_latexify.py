"""
Tests for the deprecated BaseModel.latexify
"""

import shutil

import pytest
import sympy

import pybamm
from pybamm.equations.render import display_lines


def deprecated():
    return pytest.warns(DeprecationWarning, match=r"model\.equations")


class TestLatexify:
    @pytest.fixture
    def ode_model(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: 0}
        model.initial_conditions = {var: 0}
        return model

    def test_returns_the_new_output(self):
        model = pybamm.lithium_ion.DFN()
        lines = display_lines(model.equations().page)
        with deprecated():
            listed = model.latexify(newline=False)
        with deprecated():
            joined = model.latexify()
        assert [str(line) for line in listed] == lines
        assert isinstance(joined, sympy.Symbol)
        assert all(line in str(joined) for line in lines)

    def test_output_variables(self, ode_model):
        model = pybamm.lithium_ion.SPMe()
        name = "Electrolyte concentration [mol.m-3]"
        with deprecated():
            assert r"\text{Voltage}" not in str(model.latexify(output_variables=[name]))
        with deprecated():
            assert "Voltage" not in str(ode_model.latexify())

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
        with deprecated():
            ode_model.latexify(filename)
        preview.assert_called_once()
        assert preview.call_args.kwargs == expected_kwargs

    def test_sympy_preview_resolution_fallback(self, mocker, ode_model):
        preview = mocker.patch("sympy.preview", side_effect=[RuntimeError, None])
        with (
            deprecated(),
            pytest.warns(UserWarning, match="rendering at the default resolution"),
        ):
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
        with deprecated():
            model_spme.latexify(str(filename))
        assert filename.stat().st_size > 0

    def test_without_initial_condition(self):
        model = pybamm.BaseModel()
        var = pybamm.Variable("u")
        model.rhs = {var: -var}
        with (
            deprecated(),
            pytest.raises(pybamm.ModelError, match=r"'u' has an rhs equation but no"),
        ):
            model.latexify()
