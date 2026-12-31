"""Write the page that shows a model's equations as Markdown, LaTeX or HTML."""

from __future__ import annotations

import html as html_escaping
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import Any, TypeAlias

from pybamm.equations.collect import Condition, Definition, Equation, Page, ParameterRow
from pybamm.equations.fold import Note
from pybamm.equations.names import escape_latex, maths_text
from pybamm.equations.typeset import MAX_WIDTH, equation_latex, to_latex, width

NOTE_KINDS = {
    "limit": (
        "Limits",
        (
            "These quantities are limited before they are used, which keeps them in "
            "the range where the functions are valid."
        ),
    ),
    "smoothing": ("Smoothed functions", "These functions are smoothed near zero."),
    "asymptote": (
        "Asymptotes",
        "These terms keep an open-circuit potential finite at the ends of its range.",
    ),
    "mass matrix": (
        "Finite-element terms",
        "These source terms are multiplied by a finite-element mass matrix.",
    ),
    "scaling": (
        "Scaling",
        "These equations are multiplied by a constant before they are solved.",
    ),
}
MARKDOWN_SPECIAL_CHARACTERS = re.compile(r"([\\`*_|<>$#])")
LATEX_PREAMBLE = r"""\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath,amssymb,longtable}
\setlength{\parindent}{0pt}
\allowdisplaybreaks
\begin{document}
"""
HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<style>
body {{ font-family: sans-serif; line-height: 1.5; max-width: 60rem;
  margin: 2rem auto; padding: 0 1rem; }}
.maths, .table {{ overflow-x: auto; }}
table {{ border-collapse: collapse; }}
th, td {{ border-bottom: 1px solid #ccc; padding: 0.3rem 0.8rem; text-align: left; }}
</style>
</head>
<body>
"""


@dataclass(frozen=True)
class Maths:
    """LaTeX to show within a sentence or a table cell."""

    latex: str


# A sentence or a table cell
Text: TypeAlias = tuple[str | Maths, ...]


@dataclass(frozen=True)
class Heading:
    """A heading. Level 1 is the title of the page."""

    level: int
    text: str


@dataclass(frozen=True)
class Paragraph:
    """A sentence."""

    text: Text


@dataclass(frozen=True)
class Display:
    """LaTeX to show on its own line."""

    latex: str


@dataclass(frozen=True)
class Table:
    """A table. The width of each column is a fraction of the page."""

    header: tuple[str, ...]
    widths: tuple[float, ...]
    rows: tuple[tuple[Text, ...], ...]


Element: TypeAlias = Heading | Paragraph | Display | Table


def _condition(condition: Condition) -> Display:
    latex = equation_latex(condition.lhs, condition.rhs)
    where = rf"\quad \text{{at }} {condition.location}"
    if condition.kind == "initial guess":
        where += r" \text{ (initial guess)}"
    return Display(latex + where)


def _equation(equation: Equation) -> Iterator[Element]:
    latex = equation_latex(equation.lhs, equation.rhs)
    if equation.region:
        one_line = f"{latex}, \\quad {equation.region}"
        is_wide = r"\begin{aligned}" not in latex and width(one_line) > MAX_WIDTH
        two_lines = (
            rf"\begin{{gathered}} {latex}, \\ {equation.region} \end{{gathered}}"
        )
        latex = two_lines if is_wide else one_line
    yield Display(latex)
    yield from map(_condition, equation.conditions)


def _definitions(definitions: Sequence[Definition]) -> Iterator[Element]:
    for definition in definitions:
        yield Display(equation_latex(definition.symbol, definition.rhs))
        yield from map(_condition, definition.conditions)


def _notes(notes: Sequence[Note]) -> Iterator[Element]:
    for kind, (title, explanation) in NOTE_KINDS.items():
        chosen = [note for note in notes if note.kind == kind]
        if not chosen:
            continue
        yield Heading(3, title)
        yield Paragraph((explanation,))
        if kind == "limit":
            yield _limits(chosen)
            continue
        for note in chosen:
            if kind == "scaling":
                if note.within:
                    yield Paragraph(("The equation for ", Maths(note.within), ":"))
                yield Display(equation_latex("0", note.exact))
            elif kind == "asymptote":
                yield Display(equation_latex(to_latex(note.shown), note.exact))
            else:
                yield Paragraph((Maths(to_latex(note.shown)), " is solved as"))
                yield Display(to_latex(note.exact))


def _places(notes: Sequence[Note]) -> dict[tuple[str, str], list[str]]:
    """Where each difference applies, keyed by what is shown and what is solved."""
    used_in: dict[tuple[str, str], list[str]] = {}
    for note in notes:
        places = used_in.setdefault((to_latex(note.shown), to_latex(note.exact)), [])
        if note.within and note.within not in places:
            places.append(note.within)
    return used_in


def _limits(notes: Sequence[Note]) -> Table:
    rows = tuple(
        ((Maths(shown),), (Maths(exact),), _join([(Maths(p),) for p in places]))
        for (shown, exact), places in _places(notes).items()
    )
    return Table(("Quantity", "Solved as", "Used in"), (0.25, 0.45, 0.2), rows)


def _join(texts: Sequence[Text], separator: str = ", ") -> Text:
    joined: list[str | Maths] = []
    for text in texts:
        if joined:
            joined.append(separator)
        joined.extend(text)
    return tuple(joined)


def _dependencies(row: ParameterRow) -> Text:
    if row.kind == "fixed":
        return (f"fixed: {row.value:.7g}",)
    if row.kind != "function":
        return (row.kind,)
    calls = [
        _join(
            [(Maths(latex), f" ({name})") if latex else (name,) for latex, name in call]
        )
        for call in row.dependencies
    ]
    return _join(calls, "; or ")


def _parameters(rows: Sequence[ParameterRow]) -> Table:
    return Table(
        ("Symbol", "Name", "Units", "Depends on"),
        (0.15, 0.35, 0.1, 0.3),
        tuple(
            ((Maths(row.symbol),), (row.name,), (row.units,), _dependencies(row))
            for row in rows
        ),
    )


def elements(page: Page) -> Iterator[Element]:
    """The contents of a page, in the order in which they are displayed."""
    yield Heading(1, page.name)
    if page.options:
        options = ", ".join(f"{name}: {value}" for name, value in page.options.items())
        yield Paragraph((f"Options: {options}",))
    for block in page.blocks:
        yield Heading(2, block.title)
        if block.submodel:
            yield Paragraph((f"Submodel: {block.submodel}",))
        for equation in block.equations:
            yield from _equation(equation)
        if block.definitions:
            yield Paragraph(("where",))
            yield from _definitions(block.definitions)
    if page.shared:
        yield Heading(2, "Shared definitions")
        yield from _definitions(page.shared)
    if page.outputs:
        yield Heading(2, "Output variables")
        yield from _definitions(page.outputs)
        if page.output_definitions:
            yield Paragraph(("where",))
            yield from _definitions(page.output_definitions)
    if page.notes:
        yield Heading(2, "Numerical notes")
        yield from _notes(page.notes)
    if page.variables:
        yield Heading(2, "Variables")
        yield Table(
            ("Symbol", "Name", "Units"),
            (0.3, 0.5, 0.1),
            tuple(
                ((Maths(row.symbol),), (row.name,), (row.units,))
                for row in page.variables
            ),
        )
    for title, used in (("Parameters used here", True), ("Other parameters", False)):
        rows = [row for row in page.parameters if row.used_on_page == used]
        if rows:
            yield Heading(2, title)
            yield _parameters(rows)


def display_lines(page: Page) -> list[str]:
    """The LaTeX of each line on a page, all of it in maths mode."""

    def line(text: Text) -> str:
        return "".join(
            part.latex if isinstance(part, Maths) else maths_text(part)
            for part in text
            if part
        )

    lines: list[str] = []
    for element in elements(page):
        if isinstance(element, Heading):
            lines.append(rf"\textbf{{{escape_latex(element.text)}}}")
        elif isinstance(element, Paragraph):
            lines.append(line(element.text))
        elif isinstance(element, Display):
            lines.append(element.latex)
        else:
            lines += [r" \quad ".join(map(line, cells)) for cells in element.rows]
    return lines


def _markdown_text(text: Text) -> str:
    parts = []
    for part in text:
        if isinstance(part, Maths):
            # A bar would end a table cell, and `<` could start an HTML tag
            latex = part.latex.replace("|", r"\vert ").replace("<", r"\lt ")
            parts.append(f"${latex}$")
        else:
            parts.append(MARKDOWN_SPECIAL_CHARACTERS.sub(r"\\\1", part))
    return "".join(parts)


def markdown(page: Page) -> str:
    """Write a page as Markdown."""

    def row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    parts = []
    for element in elements(page):
        if isinstance(element, Heading):
            text = _markdown_text((element.text,))
            parts.append(f"{'#' * element.level} {text}")
        elif isinstance(element, Paragraph):
            parts.append(_markdown_text(element.text))
        elif isinstance(element, Display):
            latex = element.latex.replace("<", r"\lt ")
            parts.append(f"$$\n{latex}\n$$")
        else:
            lines = [row(element.header), row(["---"] * len(element.header))]
            lines += [row([_markdown_text(c) for c in cells]) for cells in element.rows]
            parts.append("\n".join(lines))
    return "\n\n".join(parts) + "\n"


def _latex_text(text: Text) -> str:
    return "".join(
        f"${part.latex}$" if isinstance(part, Maths) else escape_latex(part)
        for part in text
    )


def latex_body(page: Page) -> str:
    """Write a page as LaTeX, without a preamble."""
    commands = {1: "section*", 2: "subsection*", 3: "subsubsection*"}
    parts = []
    for element in elements(page):
        if isinstance(element, Heading):
            parts.append(rf"\{commands[element.level]}{{{escape_latex(element.text)}}}")
        elif isinstance(element, Paragraph):
            parts.append(_latex_text(element.text) + r"\par")
        elif isinstance(element, Display):
            parts.append(f"\\[\n{element.latex}\n\\]")
        else:
            columns = "".join(rf"p{{{width}\textwidth}}" for width in element.widths)
            rows = [element.header, *element.rows]
            cells = [
                " & ".join(
                    _latex_text((c,) if isinstance(c, str) else c) for c in cells
                )
                for cells in rows
            ]
            body = " \\\\\n".join(cells)
            parts.append(
                f"\\begin{{longtable}}{{{columns}}}\n{body}\n\\end{{longtable}}"
            )
    return "\n".join(parts) + "\n"


def latex_document(page: Page) -> str:
    """Write a page as a LaTeX document."""
    return LATEX_PREAMBLE + latex_body(page) + "\\end{document}\n"


def _html_text(text: Text) -> str:
    return "".join(
        html_escaping.escape(rf"\({part.latex}\)" if isinstance(part, Maths) else part)
        for part in text
    )


def html(page: Page) -> str:
    """Write a page as an HTML document, which loads MathJax to show the maths."""

    def row(cells: Sequence[str], tag: str) -> str:
        return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"

    parts = [HTML_HEAD.format(title=html_escaping.escape(page.name))]
    for element in elements(page):
        if isinstance(element, Heading):
            text = html_escaping.escape(element.text)
            parts.append(f"<h{element.level}>{text}</h{element.level}>")
        elif isinstance(element, Paragraph):
            parts.append(f"<p>{_html_text(element.text)}</p>")
        elif isinstance(element, Display):
            latex = html_escaping.escape(element.latex)
            parts.append(f'<div class="maths">\\[{latex}\\]</div>')
        else:
            lines = [row(element.header, "th")]
            lines += [row([_html_text(c) for c in r], "td") for r in element.rows]
            table = "\n".join(lines)
            parts.append(f'<div class="table"><table>\n{table}\n</table></div>')
    return "\n".join([*parts, "</body>", "</html>"]) + "\n"


def _conditions_dict(conditions: Sequence[Condition]) -> list[dict[str, Any]]:
    return [
        {
            "latex": equation_latex(condition.lhs, condition.rhs),
            "location": condition.location,
            "kind": condition.kind,
        }
        for condition in conditions
    ]


def _definitions_dict(definitions: Sequence[Definition]) -> list[dict[str, Any]]:
    return [
        {
            "symbol": definition.symbol,
            "name": definition.name,
            "latex": equation_latex(definition.symbol, definition.rhs),
            "conditions": _conditions_dict(definition.conditions),
        }
        for definition in definitions
    ]


def _notes_dict(notes: Sequence[Note]) -> list[dict[str, Any]]:
    groups = []
    for kind, (title, explanation) in NOTE_KINDS.items():
        chosen = [note for note in notes if note.kind == kind]
        if not chosen:
            continue
        # A scaling note holds one side of an equation, not a quantity
        start = "0 = " if kind == "scaling" else ""
        differences = [
            {"shown": start + shown, "solved": start + solved, "used_in": places}
            for (shown, solved), places in _places(chosen).items()
        ]
        groups.append(
            {"title": title, "explanation": explanation, "notes": differences}
        )
    return groups


def to_dict(page: Page) -> dict[str, Any]:
    """Write a page as a dictionary that can be saved as JSON."""
    return {
        "title": page.name,
        "options": {name: str(value) for name, value in page.options.items()},
        "blocks": [
            {
                "title": block.title,
                "submodel": block.submodel,
                "equations": [
                    {
                        "latex": equation_latex(equation.lhs, equation.rhs),
                        "region": equation.region,
                        "conditions": _conditions_dict(equation.conditions),
                    }
                    for equation in block.equations
                ],
                "definitions": _definitions_dict(block.definitions),
            }
            for block in page.blocks
        ],
        "shared_definitions": _definitions_dict(page.shared),
        "outputs": _definitions_dict(page.outputs),
        "output_definitions": _definitions_dict(page.output_definitions),
        "numerical_notes": _notes_dict(page.notes),
        "variables": [asdict(row) for row in page.variables],
        "parameters": [
            {
                **asdict(row),
                "dependencies": [
                    [{"symbol": symbol, "name": name} for symbol, name in use]
                    for use in row.dependencies
                ],
            }
            for row in page.parameters
        ],
    }
