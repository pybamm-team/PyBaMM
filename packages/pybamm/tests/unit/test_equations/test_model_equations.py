"""Tests for displaying and saving a model's equations."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import pybamm
from pybamm.equations.render import display_lines
from pybamm.expression_tree.operations.serialise import Serialise


@pytest.fixture(scope="module")
def dfn():
    return pybamm.lithium_ion.DFN()


@pytest.fixture(scope="module")
def equations(dfn):
    return dfn.equations()


def awkward_model():
    model = pybamm.BaseModel("Model_1 & <co> 100%")
    u = pybamm.Variable("a_b|c [m]")
    model.rhs = {u: -pybamm.AbsoluteValue(u) * pybamm.Parameter("k_1 <b> [s-1]")}
    model.initial_conditions = {u: pybamm.Scalar(1)}
    return model


class TestModelEquations:
    def test_section_order(self, equations):
        headings = re.findall(r"^#+ (.*)$", equations._repr_markdown_(), re.MULTILINE)
        assert headings[0] == "Doyle-Fuller-Newman model"
        sections = [
            "Shared definitions",
            "Output variables",
            "Numerical notes",
            "Variables",
            "Parameters used here",
            "Other parameters",
        ]
        assert [heading for heading in headings if heading in sections] == sections
        assert headings.index("Shared definitions") > headings.index(
            "Electrolyte diffusion"
        )

    def test_empty_sections_are_left_out(self):
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        model.rhs = {a: -a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        markdown = model.equations()._repr_markdown_()
        for section in ["Shared", "Output", "Numerical", "Parameters", "Options"]:
            assert section not in markdown

    def test_options_are_shown(self):
        model = pybamm.lithium_ion.SPM({"thermal": "lumped"})
        assert "thermal: lumped" in model.equations()._repr_markdown_()

    def test_markdown_maths_is_delimited(self, equations):
        markdown = equations._repr_markdown_()
        assert markdown.count("$$") % 2 == 0
        assert markdown.count("$$") > 0

    def test_markdown_table_cells_are_escaped(self):
        markdown = awkward_model().equations()._repr_markdown_()
        rows = [line for line in markdown.splitlines() if line.startswith("|")]
        for row in rows:
            assert len(re.findall(r"(?<!\\)\|", row)) in (4, 5)
        assert r"a\_b\|c [m]" in markdown

    def test_html_is_escaped(self, tmp_path):
        path = tmp_path / "page.html"
        awkward_model().equations().save(path)
        text = path.read_text(encoding="utf-8")
        assert "&lt;co&gt;" in text
        assert "<co>" not in text and "<b>" not in text

    @pytest.mark.parametrize(
        ("suffix", "start"), [(".tex", r"\documentclass"), (".html", "<!DOCTYPE html>")]
    )
    def test_save(self, equations, tmp_path, suffix, start):
        path = tmp_path / f"dfn{suffix}"
        equations.save(str(path))
        text = path.read_text(encoding="utf-8")
        assert text.startswith(start)
        assert "Doyle-Fuller-Newman model" in text

    @pytest.mark.skipif(shutil.which("pdflatex") is None, reason="needs pdflatex")
    @pytest.mark.parametrize("awkward", [True, False])
    def test_save_pdf(self, equations, tmp_path, awkward):
        path = tmp_path / "page.pdf"
        (awkward_model().equations() if awkward else equations).save(path)
        assert path.read_bytes().startswith(b"%PDF")

    def test_repr(self, equations):
        assert repr(equations) == "<ModelEquations of 'Doyle-Fuller-Newman model'>"

    @pytest.mark.parametrize("succeeds", [True, False])
    def test_save_pdf_runs_pdflatex(self, equations, mocker, tmp_path, succeeds):
        def run(command, cwd, **kwargs):
            assert (Path(cwd) / command[-1]).read_text("utf-8").startswith(r"\document")
            if succeeds:
                (Path(cwd) / "equations.pdf").write_bytes(b"%PDF")
            return subprocess.CompletedProcess(command, not succeeds, "! Bad maths")

        mocker.patch("shutil.which", return_value="pdflatex")
        mocker.patch("subprocess.run", side_effect=run)
        path = tmp_path / "dfn.pdf"
        if succeeds:
            equations.save(path)
            assert path.read_bytes() == b"%PDF"
        else:
            with pytest.raises(pybamm.ModelError, match="! Bad maths"):
                equations.save(path)
            assert not path.exists()

    def test_save_pdf_without_latex(self, equations, mocker, tmp_path):
        mocker.patch("shutil.which", return_value=None)
        with pytest.raises(FileNotFoundError, match="pdflatex"):
            equations.save(tmp_path / "dfn.pdf")

    def test_save_unknown_suffix(self, equations, tmp_path):
        with pytest.raises(pybamm.ModelError, match=r"\.tex, \.pdf or \.html"):
            equations.save(tmp_path / "dfn.png")

    def test_user_symbols(self, dfn):
        name = "Negative particle concentration [mol.m-3]"
        latex = str(dfn.equations(symbols={name: "c_n"}))
        assert r"\frac{\partial c_n}{\partial t}" in latex

    def test_unknown_user_symbol_raises(self, dfn):
        with pytest.raises(pybamm.ModelError, match="'Nonsense'"):
            dfn.equations(symbols={"Nonsense": "x"})

    def test_model_is_unchanged(self):
        model = pybamm.lithium_ion.DFN()

        def state():
            groups = [
                model.rhs,
                model.algebraic,
                model.initial_conditions,
                dict(model.variables),
            ]
            symbols = [node for g in groups for s in g.values() for node in [s]]
            symbols += [n for s in model.rhs.values() for n in s.pre_order()]
            return [list(g) for g in groups], [(s.id, s.print_name) for s in symbols]

        before = state()
        first, second = str(model.equations()), str(model.equations())
        assert first == second
        assert state() == before

    def test_works_after_simulation_is_built(self):
        model = pybamm.lithium_ion.SPM()
        before = str(model.equations())
        pybamm.Simulation(model).build()
        assert str(model.equations()) == before

    def test_display_lines(self, equations):
        lines = display_lines(equations.page)
        assert lines[0] == r"\textbf{Doyle-Fuller-Newman model}"
        assert any(
            line.startswith(r"\frac{\mathrm{d} Q_{\mathrm{dis}}}{\mathrm{d} t} =")
            for line in lines
        )
        assert any(r"\text{Faraday constant}" in line for line in lines)
        assert not any("$" in line for line in lines)


class TestWideEquations:
    @pytest.mark.parametrize(("length", "is_split"), [(5, False), (120, True)])
    def test_region_of_a_wide_equation_is_on_its_own_line(self, length, is_split):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u", domain="rod")
        model.rhs = {u: pybamm.Parameter("Long " + "a" * length) * u}
        model.initial_conditions = {u: 0}
        latex = str(model.equations())
        assert (r"\begin{gathered}" in latex) == is_split
        assert r"\text{in rod}" in latex


DEGRADATION = {
    "SEI": "solvent-diffusion limited",
    "particle mechanics": "swelling and cracking",
    "loss of active material": "stress-driven",
}


def block_names(model):
    blocks = model.equations().page.blocks
    return [(block.title, block.submodel) for block in blocks]


class TestBlockNames:
    def test_particle_mechanics(self):
        names = block_names(pybamm.lithium_ion.SPM(DEGRADATION))
        assert ("Negative primary particle mechanics", "CrackPropagation") in names

    def test_sei_is_an_acronym(self):
        titles = [
            title for title, _ in block_names(pybamm.lithium_ion.SPM(DEGRADATION))
        ]
        assert [title for title in titles if "SEI" in title]
        assert not [title for title in titles if "sei" in title.split()]

    @pytest.mark.parametrize(
        "build",
        [
            lambda: pybamm.lithium_ion.DFN(DEGRADATION),
            lambda: pybamm.lithium_ion.DFN({"working electrode": "positive"}),
            lambda: pybamm.lead_acid.LOQS({"surface form": "differential"}),
            lambda: pybamm.equivalent_circuit.Thevenin({"diffusion element": "true"}),
            pybamm.lithium_ion.SplitOCVR,
        ],
    )
    def test_reloaded_model_has_the_same_blocks(self, build):
        model = build()
        saved = Serialise.serialise_custom_model(model)
        assert block_names(Serialise.load_custom_model(saved)) == block_names(model)

    def test_model_that_rejects_its_options_is_built_without_them(self):
        class PickyModel(pybamm.BaseModel):
            def __init__(self, options=None):
                if options:
                    raise pybamm.OptionError("No options, please")
                super().__init__()

        model = Serialise._build_base_model(PickyModel, {"thermal": "lumped"})
        assert type(model) is PickyModel


class TestToDict:
    @pytest.fixture(scope="class")
    def contents(self):
        contents = pybamm.lithium_ion.DFN({"thermal": "lumped"}).equations().to_dict()
        # It holds only what JSON can
        assert json.loads(json.dumps(contents)) == contents
        return contents

    def test_sections(self, contents):
        assert list(contents) == [
            "title",
            "options",
            "blocks",
            "shared_definitions",
            "outputs",
            "output_definitions",
            "numerical_notes",
            "variables",
            "parameters",
        ]
        assert contents["title"] == "Doyle-Fuller-Newman model"
        assert contents["options"]["thermal"] == "lumped"

    def test_equation(self, contents):
        blocks = {block["title"]: block for block in contents["blocks"]}
        block = blocks["Electrolyte diffusion"]
        assert block["submodel"] == "Full"
        assert set(block) == {"title", "submodel", "equations", "definitions"}
        (equation,) = block["equations"]
        assert set(equation) == {"latex", "region", "conditions"}
        assert " = " in equation["latex"]
        kinds = {condition["kind"] for condition in equation["conditions"]}
        assert kinds == {"boundary", "initial"}
        assert set(equation["conditions"][0]) == {"latex", "location", "kind"}

    def test_definition(self, contents):
        (voltage,) = contents["outputs"]
        assert set(voltage) == {"symbol", "name", "latex", "conditions"}
        assert voltage["name"] == "Voltage [V]"
        assert voltage["latex"].startswith(voltage["symbol"] + " = ")

    def test_notes_are_grouped(self, contents):
        groups = {group["title"]: group for group in contents["numerical_notes"]}
        notes = groups["Limits"]["notes"]
        assert set(notes[0]) == {"shown", "solved", "used_in"}
        differences = [(note["shown"], note["solved"]) for note in notes]
        assert len(set(differences)) == len(differences)

    def test_scaling_note_is_an_equation(self, contents):
        groups = {group["title"]: group for group in contents["numerical_notes"]}
        for note in groups["Scaling"]["notes"]:
            assert note["shown"].startswith("0 = ")
            assert note["solved"].startswith("0 = ")

    def test_parameters(self, contents):
        rows = {row["name"]: row for row in contents["parameters"]}
        constant = rows["Faraday constant"]
        assert set(constant) == {
            "symbol",
            "name",
            "units",
            "kind",
            "value",
            "dependencies",
            "used_on_page",
        }
        assert constant["value"] == pytest.approx(96485, rel=1e-4)
        (use,) = rows["Electrolyte diffusivity [m2.s-1]"]["dependencies"]
        assert use
        assert all(set(item) == {"symbol", "name"} for item in use)
        assert set(contents["variables"][0]) == {"symbol", "name", "units"}
