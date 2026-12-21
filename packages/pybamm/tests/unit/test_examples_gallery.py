import importlib.util
import io
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("nbsphinx")
from sphinx.application import Sphinx
from sphinx.util.console import strip_escape_sequences
from sphinx.util.docutils import docutils_namespace

SPHINXEXT = Path(__file__).parents[4] / "docs" / "sphinxext"
HOSTED = "https://docs.example.org/en/stable/"
spec = importlib.util.spec_from_file_location(
    "examples_gallery", SPHINXEXT / "examples_gallery.py"
)
examples_gallery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(examples_gallery)


def notebook(*markdown):
    cells = [{"cell_type": "markdown", "metadata": {}, "source": m} for m in markdown]
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": "x = 1\ny = 2",
        }
    )
    return json.dumps(
        {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 4}
    )


@pytest.fixture
def project(tmp_path):
    files = {
        "conf.py": (
            f"import sys\nsys.path.insert(0, {str(SPHINXEXT)!r})\n"
            'project = "Gallery"\n'
            'extensions = ["nbsphinx", "examples_gallery"]\n'
            'nbsphinx_execute = "never"\n'
            f"examples_gallery_hosted_url = {HOSTED!r}\n"
        ),
        "index.rst": "Home\n====\n\n.. toctree::\n\n   guide\n   examples/index\n",
        "guide.rst": (
            "Guide\n=====\n\n"
            ".. examples-gallery:: examples/gallery.toml\n   :sections: start\n\n"
            "Read :doc:`examples/notebooks/first`, or all :doc:`the examples "
            "<examples/index>`.\n"
        ),
        "examples/index.rst": (
            ".. _examples:\n\nExamples\n========\n\n.. examples-gallery:: gallery.toml\n"
        ),
        "examples/gallery.toml": (
            '[[section]]\nid = "start"\ntitle = "Start"\nsummary = "First steps."\n\n'
            '[[section.notebook]]\npath = "notebooks/first.ipynb"\n'
            'summary = "Run a model."\n'
        ),
        "examples/notebooks/first.ipynb": notebook("# First steps\n\nSome text."),
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def build(project, builder, **overrides):
    warnings = io.StringIO()
    # Each build registers its nodes and directives with docutils afresh
    with docutils_namespace():
        app = Sphinx(
            project,
            project,
            project / "_build" / builder,
            project / "_build" / "doctrees",
            builder,
            confoverrides=overrides,
            status=io.StringIO(),
            warning=warnings,
            freshenv=True,
        )
        app.build()
    return app, strip_escape_sequences(warnings.getvalue())


class TestExamplesGallery:
    def test_notebooks_have_one_place_in_the_navigation(self, project):
        app, warnings = build(project, "html")

        assert warnings == ""
        parents = [
            parent
            for parent, children in app.env.toctree_includes.items()
            if "examples/notebooks/first" in children
        ]
        assert parents == ["examples/index"]
        guide = (project / "_build" / "html" / "guide.html").read_text()
        assert 'href="examples/notebooks/first.html"' in guide

    def test_pdf_links_left_out_pages_to_the_hosted_docs(self, project):
        _, warnings = build(project, "latex", exclude_patterns=["_build", "examples/*"])

        assert re.findall(r"\[([\w.]+)\]$", warnings, re.MULTILINE) == ["toc.excluded"]
        latex = (project / "_build" / "latex" / "gallery.tex").read_text()
        assert (
            f"\\sphinxhref{{{HOSTED}examples/notebooks/first.html}}"
            "{\\DUrole{xref}{\\DUrole{std}{\\DUrole{std-doc}{First steps}}}}" in latex
        )
        assert "\\DUrole{std-doc}{the examples}" in latex
        assert "Run a model." not in latex

    @pytest.mark.parametrize(
        ("name", "text", "title"),
        [
            ("page.ipynb", notebook("Intro", "# The title\n\nText."), "The title"),
            ("page.md", "(label)=\n# The title\n\n## A section\n", "The title"),
            ("page.rst", ".. _label:\n\nThe title\n=========\n\nText\n", "The title"),
            ("page.rst", "=========\nThe title\n=========\n", "The title"),
            ("page.md", "Text with no heading.\n", None),
        ],
    )
    def test_page_title(self, tmp_path, name, text, title):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")

        assert examples_gallery.page_title(path) == title
