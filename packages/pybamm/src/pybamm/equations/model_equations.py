"""The object that displays and saves a model's equations."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pybamm
from pybamm.equations import render
from pybamm.equations.collect import Page


class ModelEquations:
    """
    The equations of a model, with their conditions, variables and parameters.

    A notebook displays the object as formatted equations, and ``str`` gives its LaTeX.

    Parameters
    ----------
    page : Page
        The contents to display.
    """

    def __init__(self, page: Page) -> None:
        self.page = page

    def __str__(self) -> str:
        return render.latex_body(self.page)

    def __repr__(self) -> str:
        return f"<ModelEquations of {self.page.name!r}>"

    def _repr_markdown_(self) -> str:
        return render.markdown(self.page)

    def to_dict(self) -> dict[str, Any]:
        """
        Return the equations as a dictionary that can be saved as JSON.

        Returns
        -------
        dict
            The title, options, equations, definitions, numerical notes, variables
            and parameters. Symbols, equations and locations are LaTeX.
        """
        return render.to_dict(self.page)

    def save(self, filename: str | os.PathLike[str]) -> None:
        """
        Save the equations to a file.

        Parameters
        ----------
        filename : str or path-like
            The file to write. Its suffix, which can be ``.tex``, ``.pdf`` or
            ``.html``, sets the format.

        Raises
        ------
        pybamm.ModelError
            If the suffix is not supported.
        FileNotFoundError
            If the format is ``.pdf`` and ``pdflatex`` is not installed.
        """
        path = Path(filename)
        if path.suffix == ".tex":
            path.write_text(render.latex_document(self.page), encoding="utf-8")
        elif path.suffix == ".html":
            path.write_text(render.html(self.page), encoding="utf-8")
        elif path.suffix == ".pdf":
            self._save_pdf(path)
        else:
            raise pybamm.ModelError(
                f"Cannot save equations to '{path.name}'. Use a file name that ends in "
                ".tex, .pdf or .html"
            )

    def _save_pdf(self, path: Path) -> None:
        pdflatex = shutil.which("pdflatex")
        if pdflatex is None:
            raise FileNotFoundError(
                "Saving equations as a PDF needs pdflatex, which was not found. Install "
                "LaTeX, or save to a .html file instead"
            )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "equations.tex"
            source.write_text(render.latex_document(self.page), encoding="utf-8")
            command = [pdflatex, "-interaction=nonstopmode", "-halt-on-error"]
            result = subprocess.run(
                [*command, source.name],
                cwd=directory,
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
            if result.returncode != 0:
                raise pybamm.ModelError(
                    f"pdflatex could not write the equations:\n{result.stdout[-2000:]}"
                )
            shutil.copyfile(source.with_suffix(".pdf"), path)
