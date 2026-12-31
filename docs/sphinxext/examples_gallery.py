"""
Render the example notebooks as a gallery, from a TOML file of sections.

A ``[[section]]`` has an ``id``, ``title``, ``summary``, a ``layout`` of ``cards`` (the
default) or ``list``, and a ``[[section.notebook]]`` for each notebook: its
``path``, ``summary``, and optionally the ``figure``, ``image`` or ``code_cell`` its card
shows, counting from 1.

The full gallery puts the notebooks in the docs' navigation. With the ``sections`` option
it shows only those sections, and links to their notebooks without adding them to the
navigation again, so each notebook has one place there.
"""

from __future__ import annotations

import base64
import io
import itertools
import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from PIL import Image
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.directives.other import TocTree
from sphinx.transforms.post_transforms import SphinxPostTransform
from sphinx.util import docname_join
from sphinx.util.docutils import SphinxDirective

LAYOUTS = ("cards", "list")
SECTION_KEYS = {"id", "title", "summary", "layout", "notebook"}
NOTEBOOK_KEYS = {"path", "summary", "figure", "image", "code_cell"}
# Twice the width of a card on a wide screen, in a 16:10 box
THUMBNAIL_SIZE = (720, 450)
PREVIEW_LINES = 8
# Lines that say little about what a notebook does
SETUP_LINE = re.compile(r"\s*(%|!|#|import |from \S+ import |os\.chdir\()")
RST_UNDERLINES = set("=-~^\"'`#*+:._")


class ExamplesGallery(SphinxDirective):
    """The ``examples-gallery`` directive."""

    required_arguments = 1
    option_spec = {"sections": directives.unchanged_required}

    def run(self) -> list[nodes.Node]:
        """
        Read the TOML file and render its sections.

        Returns
        -------
        list[docutils.nodes.Node]
            The gallery, or nothing in a build that leaves the notebooks out.
        """
        manifest = Path(self.env.relfn2path(self.arguments[0], self.env.docname)[1])
        self.env.note_dependency(str(manifest))
        try:
            sections = tomllib.loads(manifest.read_text(encoding="utf-8"))["section"]
        except (OSError, tomllib.TOMLDecodeError, KeyError) as error:
            raise self.error(
                f"Cannot read the sections in {manifest}: {error}"
            ) from error
        self.check(sections, manifest)
        folder = manifest.parent
        # A build that leaves the notebooks out, such as the PDF, leaves the gallery out too
        if not all(
            self.env.path2doc(str(folder / notebook["path"])) in self.env.found_docs
            for section in sections
            for notebook in section["notebook"]
        ):
            return []

        if "sections" not in self.options:
            result: list[nodes.Node] = [
                html_only(nodes.container(classes=["gallery-filter-slot"]))
            ]
            return result + [self.section(s, folder, True) for s in sections]
        by_id = {section["id"]: section for section in sections}
        wanted = self.options["sections"].split()
        unknown = [name for name in wanted if name not in by_id]
        if unknown:
            raise self.error(f"No section {', '.join(unknown)} in {manifest}")
        return [self.section(by_id[name], folder, False) for name in wanted]

    def check(self, sections: list[dict[str, Any]], manifest: Path) -> None:
        """
        Check the sections, and that each notebook beside the TOML file is in one.

        Parameters
        ----------
        sections : list[dict[str, Any]]
            The ``[[section]]`` tables of the TOML file.
        manifest : pathlib.Path
            The TOML file.

        Raises
        ------
        docutils.utils.SystemMessagePropagation
            For a malformed section, a missing notebook, or one not listed once.
        """
        folder = manifest.parent
        listed = []
        for section in sections:
            name = f"section {section.get('id', section.get('title', '?'))!r}"
            self.check_keys(
                section, SECTION_KEYS, {"id", "title", "summary", "notebook"}, name
            )
            if section.get("layout", "cards") not in LAYOUTS:
                raise self.error(
                    f"The layout of {name} must be one of {', '.join(LAYOUTS)}"
                )
            for notebook in section["notebook"]:
                path = notebook.get("path", "?")
                self.check_keys(notebook, NOTEBOOK_KEYS, {"path", "summary"}, path)
                if not (folder / path).is_file():
                    raise self.error(f"No notebook {path} in {folder}")
                listed.append(Path(path).as_posix())

        repeated = sorted({path for path in listed if listed.count(path) > 1})
        missing = sorted(
            path.relative_to(folder).as_posix()
            for path in folder.rglob("*.ipynb")
            if ".ipynb_checkpoints" not in path.parts
            and path.relative_to(folder).as_posix() not in listed
        )
        if repeated or missing:
            problems = [f"listed twice: {', '.join(repeated)}"] if repeated else []
            problems += [f"not listed: {', '.join(missing)}"] if missing else []
            raise self.error(
                f"Each notebook must be in one section of "
                f"{os.path.relpath(manifest, self.env.srcdir)}; {'; '.join(problems)}"
            )

    def check_keys(
        self, table: dict[str, Any], allowed: set[str], required: set[str], name: str
    ) -> None:
        """
        Check the keys of a section or notebook table.

        Parameters
        ----------
        table : dict[str, Any]
            The table.
        allowed : set[str]
            The keys it may have.
        required : set[str]
            The keys it must have.
        name : str
            What to call the table in an error.

        Raises
        ------
        docutils.utils.SystemMessagePropagation
            If the table lacks a required key or has an unknown one.
        """
        if absent := sorted(required - table.keys()):
            raise self.error(f"{name} needs {', '.join(absent)}")
        if unknown := sorted(table.keys() - allowed):
            raise self.error(f"{name} has unknown keys {', '.join(unknown)}")

    def section(
        self, section: dict[str, Any], folder: Path, navigation: bool
    ) -> nodes.section:
        """
        Render one section.

        Parameters
        ----------
        section : dict[str, Any]
            The section's table.
        folder : pathlib.Path
            The folder of the TOML file, which notebook paths are relative to.
        navigation : bool
            Whether to put the section's notebooks in the docs' navigation.

        Returns
        -------
        docutils.nodes.section
            The heading, summary, cards and, for the navigation, a hidden toctree.
        """
        node = nodes.section(ids=[section["id"]], classes=["gallery-section"])
        self.state.document.set_id(node)
        node += nodes.title(text=section["title"])
        node += nodes.paragraph(
            text=section["summary"], classes=["gallery-section-summary"]
        )

        docnames = [self.docname(folder / n["path"]) for n in section["notebook"]]
        if navigation:
            node += self.toctree(section["title"], docnames)

        layout = section.get("layout", "cards")
        grid = nodes.container(classes=["gallery-grid", f"gallery-grid--{layout}"])
        for notebook, docname in zip(section["notebook"], docnames, strict=True):
            grid += self.card(notebook, folder / notebook["path"], docname, layout)
        node += html_only(grid)
        return node

    def docname(self, path: Path) -> str:
        """
        Return the document name of a notebook, and rebuild this page when it changes.

        Parameters
        ----------
        path : pathlib.Path
            The notebook's file.

        Returns
        -------
        str
            Its document name.

        Raises
        ------
        docutils.utils.SystemMessagePropagation
            If the file is not a document of these docs.
        """
        docname = self.env.path2doc(str(path))
        if docname is None:
            raise self.error(f"{path} is not a document of these docs")
        self.env.note_dependency(str(path))
        return docname

    def toctree(self, caption: str, docnames: list[str]) -> list[nodes.Node]:
        """
        Return a hidden toctree, which puts the notebooks in the docs' navigation.

        Parameters
        ----------
        caption : str
            The toctree's caption.
        docnames : list[str]
            The notebooks' document names.

        Returns
        -------
        list[docutils.nodes.Node]
            The toctree's nodes.
        """
        toctree = TocTree(
            "toctree",
            [],
            {"caption": caption, "hidden": None, "maxdepth": 1},
            StringList(["/" + docname for docname in docnames]),
            self.lineno,
            self.content_offset,
            "",
            self.state,
            self.state_machine,
        )
        return toctree.run()

    def card(
        self, notebook: dict[str, Any], path: Path, docname: str, layout: str
    ) -> nodes.container:
        """
        Return the card of one notebook.

        Parameters
        ----------
        notebook : dict[str, Any]
            The notebook's table.
        path : pathlib.Path
            The notebook's file.
        docname : str
            Its document name.
        layout : str
            The section's layout: ``cards`` adds a figure to the card.

        Returns
        -------
        docutils.nodes.container
            The figure, title, summary and Colab link.
        """
        card = nodes.container(classes=["gallery-card"])
        if layout == "cards":
            card += self.figure(notebook, path, docname)

        title = nodes.paragraph(classes=["gallery-title"])
        # Resolved to the notebook's own title, as in the navigation
        link = addnodes.pending_xref(
            "",
            refdomain="std",
            reftype="doc",
            reftarget="/" + docname,
            refdoc=self.env.docname,
            refexplicit=False,
            refwarn=True,
        )
        link += nodes.inline(text=docname)
        title += link
        card += title
        card += nodes.paragraph(text=notebook["summary"], classes=["gallery-summary"])

        colab = self.config.html_context.get("colab_notebooks_url")
        if colab:
            links = nodes.paragraph(classes=["gallery-links"])
            links += nodes.reference(
                text="Run in Colab", refuri=f"{colab}/{docname}.ipynb"
            )
            card += links
        return card

    def figure(
        self, notebook: dict[str, Any], path: Path, docname: str
    ) -> nodes.container:
        """
        Return a card's thumbnail of a figure, or a preview of the notebook's code.

        Parameters
        ----------
        notebook : dict[str, Any]
            The notebook's table.
        path : pathlib.Path
            The notebook's file.
        docname : str
            Its document name, which names the thumbnail.

        Returns
        -------
        docutils.nodes.container
            The thumbnail or the code.
        """
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = [cell for cell in cells if cell["cell_type"] == "code"]
        image = self.image(notebook, path, code)
        if image is None:
            box = nodes.container(classes=["gallery-figure", "gallery-figure--code"])
            preview = self.preview(notebook, path, code)
            box += nodes.literal_block(preview, preview, language="python")
            return box

        # Sphinx copies the thumbnail into the output, as it does nbsphinx's figures
        thumbnail = Path(
            self.env.doctreedir, "examples-gallery", docname.replace("/", "-")
        )
        write_thumbnail(image, thumbnail.with_suffix(".webp"))
        here = Path(self.env.srcdir, self.env.docname).parent
        uri = Path(os.path.relpath(thumbnail.with_suffix(".webp"), here)).as_posix()
        box = nodes.container(classes=["gallery-figure"])
        box += nodes.image(uri=uri, alt="", loading="lazy")
        return box

    def image(
        self, notebook: dict[str, Any], path: Path, code: list[dict[str, Any]]
    ) -> bytes | None:
        """
        Return the image a card shows: the ``image`` file, or the ``figure``-th output.

        Parameters
        ----------
        notebook : dict[str, Any]
            The notebook's table.
        path : pathlib.Path
            The notebook's file.
        code : list[dict[str, Any]]
            The notebook's code cells.

        Returns
        -------
        bytes or None
            The image, or ``None`` if the notebook has no figure and names none.

        Raises
        ------
        docutils.utils.SystemMessagePropagation
            If the named image or figure does not exist.
        """
        if "image" in notebook:
            file = path.parent / notebook["image"]
            if not file.is_file():
                raise self.error(f"No image {notebook['image']} beside {path.name}")
            self.env.note_dependency(str(file))
            return file.read_bytes()

        figures = [
            output["data"]["image/png"]
            for cell in code
            for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})
        ]
        index = notebook.get("figure", 1)
        if not figures and "figure" not in notebook:
            return None
        if not 1 <= index <= len(figures):
            raise self.error(f"{path.name} has {len(figures)} figures, not {index}")
        figure = figures[index - 1]
        return base64.b64decode("".join(figure) if isinstance(figure, list) else figure)

    def preview(
        self, notebook: dict[str, Any], path: Path, code: list[dict[str, Any]]
    ) -> str:
        """
        Return the lines of code a card shows for a notebook without figures.

        Parameters
        ----------
        notebook : dict[str, Any]
            The notebook's table, which may name its ``code_cell``.
        path : pathlib.Path
            The notebook's file.
        code : list[dict[str, Any]]
            The notebook's code cells.

        Returns
        -------
        str
            Up to ``PREVIEW_LINES`` lines, without setup lines.

        Raises
        ------
        docutils.utils.SystemMessagePropagation
            If the named code cell does not exist.
        """
        cells = [
            [
                line
                for line in "".join(cell["source"]).splitlines()
                if line.strip() and not SETUP_LINE.match(line)
            ]
            for cell in code
        ]
        if "code_cell" in notebook:
            index = notebook["code_cell"]
            if not 1 <= index <= len(cells):
                raise self.error(
                    f"{path.name} has {len(cells)} code cells, not {index}"
                )
            lines = cells[index - 1]
        else:
            # The first cell that does more than one thing, or failing that any
            lines = next((c for c in cells if len(c) > 1), None) or next(
                (c for c in cells if c), ["import pybamm"]
            )
        return "\n".join(lines[:PREVIEW_LINES])


class LinkLeftOutPages(SphinxPostTransform):
    """Link the PDF's references to the pages it leaves out, such as the notebooks, to
    the hosted docs at ``examples_gallery_hosted_url``."""

    # Before MyST's resolver (9) and Sphinx's (10) report the pages as missing
    default_priority = 5
    # An HTML build leaves no page out, so a missing page there is a broken link
    formats = ("latex",)

    def run(self, **kwargs: Any) -> None:
        """Replace each reference to a left-out page with a link to the hosted page."""
        hosted = self.config.examples_gallery_hosted_url.rstrip("/")
        for node in list(self.document.findall(addnodes.pending_xref)):
            docname = referenced_page(node)
            if not hosted or docname is None or docname in self.env.found_docs:
                continue
            source = next(
                (
                    path
                    for path in (
                        Path(self.env.srcdir, docname + suffix)
                        for suffix in self.config.source_suffix
                    )
                    if path.is_file()
                ),
                None,
            )
            if source is None:
                continue
            url = f"{hosted}/{docname}.html"
            if node.get("reftargetid"):
                url += f"#{node['reftargetid']}"
            # The link keeps its text's node and classes, and a title if it had none
            text = node[0].deepcopy() if node.children else nodes.inline()
            if not text.astext() or not (
                node.get("refexplicit") or node["reftype"] == "myst"
            ):
                text.children = [nodes.Text(page_title(source) or docname)]
            reference = nodes.reference("", "", text, internal=False, refuri=url)
            node.replace_self(reference)


def referenced_page(node: addnodes.pending_xref) -> str | None:
    """
    Return the page a ``doc`` role or a Markdown link refers to.

    Parameters
    ----------
    node : sphinx.addnodes.pending_xref
        The unresolved reference.

    Returns
    -------
    str or None
        The page's document name, or ``None`` for a reference to something else.
    """
    if node["reftype"] == "myst" and node.get("refdomain") == "doc":
        return node["reftarget"]
    if node["reftype"] == "doc":
        return docname_join(node.get("refdoc", ""), node["reftarget"])
    return None


def page_title(path: Path) -> str | None:
    """
    Return the title of a page the build did not read, from its source file.

    Parameters
    ----------
    path : pathlib.Path
        The page's file: a notebook, Markdown or reStructuredText.

    Returns
    -------
    str or None
        The first top-level heading, or ``None`` if the file has none.
    """
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".ipynb":
        cells = json.loads(text)["cells"]
        text = "\n".join(
            "".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown"
        )
    lines = text.splitlines()
    if path.suffix == ".rst":
        # A title is a line underlined by one punctuation character repeated
        for line, underline in itertools.pairwise(lines):
            mark = underline.strip()[:1]
            if (
                line.strip()
                and not line.startswith("..")
                and mark in RST_UNDERLINES
                and underline.strip() == mark * len(underline.strip())
                and len(underline.strip()) >= len(line.strip())
            ):
                return line.strip()
        return None
    return next(
        (line.removeprefix("# ").strip() for line in lines if line.startswith("# ")),
        None,
    )


def html_only(node: nodes.Element) -> addnodes.only:
    """
    Return a node that only HTML builds render.

    Parameters
    ----------
    node : docutils.nodes.Element
        The node.

    Returns
    -------
    sphinx.addnodes.only
        The node, in an ``only`` node for HTML.
    """
    only = addnodes.only(expr="html")
    only += node
    return only


def write_thumbnail(image: bytes, target: Path) -> None:
    """
    Write a small WebP copy of an image, unless the same one is there already.

    Parameters
    ----------
    image : bytes
        The image, in any format Pillow reads.
    target : pathlib.Path
        The file to write.
    """
    with Image.open(io.BytesIO(image)) as source:
        source.thumbnail(THUMBNAIL_SIZE)
        picture = source.convert("RGBA")
    # Figures with transparent backgrounds go on white, as they are drawn for
    flat = Image.new("RGB", picture.size, "white")
    flat.paste(picture, mask=picture.getchannel("A"))
    buffer = io.BytesIO()
    flat.save(buffer, "WEBP", quality=90, method=6)
    content = buffer.getvalue()
    if target.is_file() and target.read_bytes() == content:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    partial.write_bytes(content)
    partial.replace(target)


def add_assets(
    app: Sphinx,
    pagename: str,
    templatename: str,
    context: dict[str, Any],
    doctree: nodes.document | None,
) -> None:
    """
    Load the gallery's style on pages with one, and its filter where that is.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The Sphinx application.
    pagename : str
        The page being written.
    templatename : str
        Its template.
    context : dict[str, Any]
        Its template context, whose ``body`` is the rendered page.
    doctree : docutils.nodes.document or None
        Its doctree.
    """
    body = context.get("body", "")
    if "gallery-grid" in body:
        app.add_css_file("examples-gallery.css")
    if "gallery-filter-slot" in body:
        app.add_js_file("examples-gallery.js", loading_method="defer")


def setup(app: Sphinx) -> dict[str, Any]:
    """
    Register the directive, its link transform, and its config value.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The Sphinx application.

    Returns
    -------
    dict[str, Any]
        The extension's metadata.
    """
    app.add_config_value("examples_gallery_hosted_url", "", "env", types=[str])
    app.add_directive("examples-gallery", ExamplesGallery)
    app.add_post_transform(LinkLeftOutPages)
    app.connect("html-page-context", add_assets)
    return {
        "version": "0.1.0",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
