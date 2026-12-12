#
# Geometry class for storing the geometry of the model
#
from __future__ import annotations

import numbers
from typing import TYPE_CHECKING

import pybamm
from pybamm.type_definitions import GeometryValue

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping


class Geometry(dict[str, dict[str, GeometryValue]]):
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

    def __init__(self, geometry: dict[str, dict[str, GeometryValue]]) -> None:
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

        def NestedDictValues(
            d: Mapping[str, GeometryValue],
        ) -> Generator[pybamm.Symbol, None, None]:
            """Get all the values from a nested dict"""
            for v in d.values():
                if isinstance(v, dict):
                    yield from NestedDictValues(v)
                else:
                    if isinstance(v, numbers.Number):
                        yield pybamm.Scalar(v)
                    else:
                        yield v

        all_parameters = unpacker.unpack_list_of_symbols(list(NestedDictValues(self)))
        return list(all_parameters)
