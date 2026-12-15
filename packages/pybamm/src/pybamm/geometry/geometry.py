#
# Geometry class for storing the geometry of the model
#
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import pybamm
from pybamm.type_definitions import DomainGeometry

if TYPE_CHECKING:
    from pybamm.type_definitions import GeometryLimit, GeometryLimits


def spatial_limits(
    variable: str | pybamm.SpatialVariable,
    limits: dict[str, GeometryLimit | GeometryLimits],
) -> dict[str, GeometryLimit]:
    """
    Return the limits of a spatial variable, such as its ``"min"`` and ``"max"``.

    Raises
    ------
    :class:`pybamm.GeometryError`
        If a limit is a dict, not a number, an array or a symbol.
    """
    checked = {
        key: value for key, value in limits.items() if not isinstance(value, dict)
    }
    if len(checked) < len(limits):
        name = variable if isinstance(variable, str) else variable.name
        nested = sorted(key for key in limits if key not in checked)
        raise pybamm.GeometryError(
            f"The limits {nested} of '{name}' are dicts, but a limit is a number, an "
            "array or a symbol"
        )
    return checked


def numeric_limit(description: str, value: GeometryLimit) -> float:
    """
    Return a limit or tab position as a float.

    Raises
    ------
    :class:`pybamm.GeometryError`
        If the value is a symbol: :class:`pybamm.Mesh` evaluates them first.
    """
    if isinstance(value, pybamm.Symbol):
        raise pybamm.GeometryError(
            f"{description} is the symbol {value.name!r}, but must be a number here. "
            "pybamm.Mesh evaluates the symbols in a geometry before building submeshes."
        )
    return float(value)


def numeric_tabs(
    tabs: dict[str, GeometryLimit | GeometryLimits],
) -> dict[str, dict[str, float]]:
    """
    Return the positions of each tab as floats.

    Raises
    ------
    :class:`pybamm.GeometryError`
        If a tab is not a dict of positions, or a position is a symbol.
    """
    return {
        tab: {
            name: numeric_limit(f"The position '{name}' of tab '{tab}'", value)
            for name, value in positions.items()
        }
        for tab, positions in tab_positions(tabs).items()
    }


def tab_positions(
    tabs: dict[str, GeometryLimit | GeometryLimits],
) -> dict[str, GeometryLimits]:
    """
    Return the positions of each tab, such as its ``"z_centre"`` and ``"width"``.

    Raises
    ------
    :class:`pybamm.GeometryError`
        If the tabs are not a dict, or a tab is not a dict of positions.
    """
    if not isinstance(tabs, Mapping):
        raise pybamm.GeometryError(
            f"The tabs must be a dict of positions, not {tabs!r}"
        )
    checked = {
        tab: position for tab, position in tabs.items() if isinstance(position, Mapping)
    }
    if len(checked) < len(tabs):
        flat = sorted(tab for tab in tabs if tab not in checked)
        raise pybamm.GeometryError(
            f"The tabs {flat} are not dicts, but each tab is a dict of positions"
        )
    return checked


class Geometry(dict[str, DomainGeometry]):
    """
    A geometry class to store the details features of the cell geometry.

    The values assigned to each domain are dictionaries containing the spatial variables
    in that domain, along with expression trees giving their min and maximum extents.
    For example, the following dictionary structure would represent a Geometry with a
    single domain "negative electrode", defined using the variable `x_n` which has a
    range from 0 to the pre-defined parameter `l_n`.

    .. code-block:: python

       {"negative electrode": {x_n: {"min": pybamm.Scalar(0), "max": l_n}}}

    Parameters
    ----------

    geometries: dict
        The dictionary to create the geometry with

    """

    def __init__(self, geometry: dict[str, DomainGeometry]) -> None:
        super().__init__(**geometry)
        self._parameters: list[pybamm.Symbol] | None = None

    def print_parameter_info(self) -> None:
        "Prints all the parameters' information"
        for param in self.parameters:
            print(param.name + " (Parameter)")

    @property
    def parameters(self) -> list[pybamm.Symbol]:
        """Returns all the parameters in the geometry"""
        if self._parameters is None:
            self._parameters = self._find_parameters()
        return self._parameters

    def _find_parameters(self) -> list[pybamm.Symbol]:
        """Find all the parameters in the model"""
        unpacker = pybamm.SymbolUnpacker((pybamm.Parameter, pybamm.InputParameter))
        symbols: list[pybamm.Symbol] = []
        for domain_geometry in self.values():
            for entry in domain_geometry.values():
                for value in entry.values():
                    # A tab holds its positions; numbers hold no parameters
                    values = value.values() if isinstance(value, dict) else [value]
                    symbols.extend(v for v in values if isinstance(v, pybamm.Symbol))
        return list(unpacker.unpack_list_of_symbols(symbols))
