"""Choose a unique LaTeX symbol for each quantity in a model."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping

import pybamm
from pybamm.equations.battery_symbols import battery_symbol
from pybamm.expression_tree.printing.print_name import (
    GREEK_LETTERS,
    prettify_print_name,
)

UNITS = re.compile(r"^(?P<name>.*?)\s*\[(?P<units>[^\[\]]*)\]$")
# A letter or a Greek letter, with any subscripts, such as c, c_n or phi_s_n
SHORT_NAME = re.compile(rf"^([A-Za-z]|{'|'.join(GREEK_LETTERS)})(_[A-Za-z0-9]+)*$")
MATHS_CHARACTERS = {
    "\\": r"\backslash ",
    "~": r"\sim ",
    "^": r"\wedge ",
    "|": r"\vert ",
    "<": "<",
    ">": ">",
}
# A symbol, with subscripts in the style of a Python name, of LaTeX, or of both
PRINT_NAME = re.compile(
    r"^(?P<base>[A-Za-z]+)(?P<plain>(?:_[A-Za-z0-9]+)*)_?"
    r"(?:_\{\\mathrm\{(?P<maths>[^{}]*)\}\})?(?P<superscript>\^\{\\mathrm\{[^{}]*\}\})?$"
)
# Print names can also be code locations, such as "<module>", which are not symbols
SINGLE_WORD = re.compile(r"^[^\s<>%&#$~]+$")
SPECIAL_CHARACTERS = {
    "\\": r"\textbackslash{}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    **{character: "\\" + character for character in "_%&#${}"},
}


def strip_broadcasts(symbol: pybamm.Symbol) -> pybamm.Symbol:
    """Remove the broadcasts around a symbol."""
    while isinstance(symbol, pybamm.Broadcast):
        symbol = symbol.child
    return symbol


def split_units(name: str) -> tuple[str, str]:
    """Split a name such as ``"Voltage [V]"`` into the quantity and its units."""
    match = UNITS.match(name)
    return (match["name"], match["units"]) if match else (name, "")


def escape_latex(text: str) -> str:
    """Escape the characters that LaTeX treats specially in text."""
    return "".join(SPECIAL_CHARACTERS.get(character, character) for character in text)


def _symbol_from(print_name: str) -> str | None:
    """
    Make a print name into a valid symbol, or return None if it is not one.

    Print names often come from the names of attributes, so they can have several
    subscripts, as in ``D_ec_{\\mathrm{n}}``, or be words, as in ``get_variables``.
    """
    match = PRINT_NAME.match(print_name)
    if match is None:
        # LaTeX that is already complete, unless it is a sentence or a sum
        is_symbol = " + " not in print_name and ("\\" in print_name)
        return print_name if is_symbol or SINGLE_WORD.match(print_name) else None
    base = match["base"]
    if base.lower() in GREEK_LETTERS:
        base = "\\" + base
    elif len(base) > 2 and base != "dUdT":
        return None
    subscripts = [part for part in match["plain"].split("_") if part]
    if match["maths"]:
        subscripts.append(match["maths"])
    latex = base
    if subscripts in (["x"], ["y"], ["z"]):
        latex += f"_{{{subscripts[0]}}}"
    elif subscripts:
        latex += rf"_{{\mathrm{{{','.join(subscripts)}}}}}"
    return latex + (match["superscript"] or "")


def maths_text(text: str) -> str:
    """
    Write text in maths mode. Special characters go outside the text commands,
    because the maths renderers of notebooks disagree on how to write them inside.
    """
    parts = re.split(r"([\\~^_%&#${}<>|])", text)
    if len(parts) == 1:
        return rf"\text{{{text}}}"
    latex = [
        MATHS_CHARACTERS.get(part, "\\" + part) if index % 2 else rf"\text{{{part}}}"
        for index, part in enumerate(parts)
        if part
    ]
    return "{" + "".join(latex) + "}"


class SymbolNames:
    """
    The LaTeX symbols of a model's quantities. No two quantities share one.

    Parameters
    ----------
    overrides : Mapping[str, str]
        Symbols chosen by the user, keyed by the name of the quantity.
    table : Mapping[str, str]
        The model's own symbols, keyed by the name of the quantity.
    """

    def __init__(self, overrides: Mapping[str, str], table: Mapping[str, str]) -> None:
        self._overrides = overrides
        self._table = table
        self._chosen: dict[pybamm.Symbol | tuple[type, str], str] = {}
        self._used: set[str] = set()
        self._number_generated = 0
        self._interpolants: dict[tuple[str, str, str, int], str] = {}

    def reserve(self, latex: str) -> None:
        """Keep a symbol, such as that of time, from being given to a quantity."""
        self._used.add(latex)

    def has_symbol(self, name: str) -> bool:
        """Whether there is a symbol for a name, apart from the name itself."""
        return (
            name in self._overrides
            or name in self._table
            or battery_symbol(name) is not None
        )

    @staticmethod
    def is_named(symbol: pybamm.Symbol) -> bool:
        """Whether an expression has a print name that can be used as a symbol."""
        name = symbol.print_name
        return name is not None and _symbol_from(name) is not None

    def latex(self, symbol: pybamm.Symbol, name: str | None = None) -> str:
        """
        The LaTeX symbol of a quantity, which is the same each time it is asked for.

        Parameters
        ----------
        symbol : pybamm.Symbol
            The quantity.
        name : str, optional
            The name of the quantity, if it is not the name of the symbol.

        Returns
        -------
        str
            The LaTeX symbol.
        """
        symbol = strip_broadcasts(symbol)
        is_function = isinstance(symbol, pybamm.FunctionParameter)
        key: pybamm.Symbol | tuple[type, str] = symbol
        # A parameter has one value, whatever its arguments and domain
        if is_function or isinstance(symbol, pybamm.Parameter | pybamm.InputParameter):
            key = (type(symbol), symbol.name)
        if key in self._chosen:
            return self._chosen[key]

        if name is None and (not symbol.children or is_function or _is_state(symbol)):
            name = symbol.name
        override = None if name is None else self._overrides.get(name)
        if override is not None:
            if override in self._used:
                raise pybamm.ModelError(
                    f"'{name}' cannot be shown as '{override}', because another "
                    "quantity already has the same symbol"
                )
            return self._choose(key, override)
        for candidate in self._candidates(symbol, name):
            if candidate not in self._used:
                return self._choose(key, candidate)
        return self._choose(key, self.generated())

    def interpolant(self, symbol: pybamm.Interpolant) -> str:
        """The LaTeX symbol of an interpolant, which is the same for the same data."""
        key = (
            symbol.name,
            symbol._entries_string,
            symbol.interpolator,
            symbol._num_derivatives,
        )
        if key not in self._interpolants:
            is_unnamed = symbol.name.startswith("interpolating_function")
            name = r"\text{interpolant}" if is_unnamed else maths_text(symbol.name)
            latex, number = name, 0
            while latex in self._used or (is_unnamed and number == 0):
                number += 1
                latex = f"{name}_{{{number}}}"
            self._interpolants[key] = latex
            self._used.add(latex)
        return self._interpolants[key]

    def generated(self) -> str:
        """A new symbol for a quantity without a name."""
        self._number_generated += 1
        return f"q_{{{self._number_generated}}}"

    def _choose(self, key: pybamm.Symbol | tuple[type, str], latex: str) -> str:
        self._chosen[key] = latex
        self._used.add(latex)
        return latex

    def _candidates(self, symbol: pybamm.Symbol, name: str | None) -> Iterator[str]:
        if name is not None and name in self._table:
            yield self._table[name]
        known = None if name is None else battery_symbol(name)
        if known is not None:
            yield known
        # A variable's print name defaults to its name, which is not a symbol
        if symbol.print_name is not None and symbol._raw_print_name != symbol.name:
            print_name = symbol.print_name
            if getattr(symbol, "diff_variable", None) is not None:
                # The derivative of a function shares the symbol of the function
                print_name = print_name.removesuffix("'")
            latex = _symbol_from(print_name)
            if latex is not None:
                yield latex
        # A parameter with the name of a variable is its initial value
        if known is not None and "^" not in known and _is_constant(symbol):
            yield known + r"^{\mathrm{init}}"
        if name is not None:
            if SHORT_NAME.match(name):
                yield _symbol_from(prettify_print_name(name) or name) or name
            yield maths_text(split_units(name)[0])
            yield maths_text(name)


def _is_parameter(symbol: pybamm.Symbol) -> bool:
    return isinstance(symbol, pybamm.Parameter | pybamm.FunctionParameter)


def _is_constant(symbol: pybamm.Symbol) -> bool:
    """Whether a symbol is a parameter that can only depend on position."""
    return _is_parameter(symbol) and all(
        node.children or isinstance(node, pybamm.SpatialVariable | pybamm.Scalar)
        for child in symbol.children
        for node in child.pre_order()
    )


def _is_state(symbol: pybamm.Symbol) -> bool:
    return isinstance(symbol, pybamm.ConcatenationVariable)
