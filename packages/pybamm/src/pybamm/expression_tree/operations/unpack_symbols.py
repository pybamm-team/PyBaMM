#
# Helper function to unpack a symbol
#
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Generic, TypeVar

import pybamm

_SymbolT = TypeVar("_SymbolT", bound="pybamm.Symbol")


class SymbolUnpacker(Generic[_SymbolT]):
    """
    Helper class to unpack a (set of) symbol(s) to find all instances of a class.
    Uses caching to speed up the process.

    Parameters
    ----------
    classes_to_find : class or tuple of classes
        Classes to identify in the equations
    unpacked_symbols : dict, optional
        cached unpacked equations
    """

    __slots__ = ("_unpacked_symbols", "classes_to_find")

    classes_to_find: type[_SymbolT] | tuple[type[_SymbolT], ...]

    def __init__(
        self,
        classes_to_find: type[_SymbolT] | tuple[type[_SymbolT], ...],
        unpacked_symbols: dict[pybamm.Symbol, set[_SymbolT]] | None = None,
    ) -> None:
        self.classes_to_find = classes_to_find
        self._unpacked_symbols: dict[pybamm.Symbol, set[_SymbolT]] = (
            unpacked_symbols or {}
        )

    def unpack_list_of_symbols(
        self,
        list_of_symbols: Iterable[pybamm.Symbol],
    ) -> set[_SymbolT]:
        """
        Unpack a list of symbols. See :meth:`SymbolUnpacker.unpack_symbol()`

        Parameters
        ----------
        list_of_symbols : list of :class:`pybamm.Symbol`
            List of symbols to unpack

        Returns
        -------
        set of :class:`pybamm.Symbol`
            Set of unpacked symbols with class in `self.classes_to_find`
        """
        # Walk once, stepping into each equal subtree once: unpack_symbol's set per
        # node would total the square of a running sum's length
        all_instances: set[_SymbolT] = set()
        visited: set[pybamm.Symbol] = set()
        stack = list(list_of_symbols)
        while stack:
            symbol = stack.pop()
            if symbol in visited:
                continue
            visited.add(symbol)
            unpacked = self._unpacked_symbols.get(symbol)
            if unpacked is not None:
                all_instances.update(unpacked)
            elif isinstance(symbol, self.classes_to_find):
                all_instances.add(symbol)
            else:
                stack.extend(symbol.leaves)
        return all_instances

    def unpack_parameter_values(
        self,
        parameter_values: pybamm.ParameterValues
        | pybamm.parameters.ParameterStore
        | dict[str, Any],
    ) -> set[_SymbolT]:
        """
        Unpack a parameter values object.
        """
        return self.unpack_list_of_symbols(
            v for v in parameter_values.values() if isinstance(v, pybamm.Symbol)
        )

    def unpack_symbol(self, symbol: pybamm.Symbol) -> set[_SymbolT]:
        """
        This function recurses down the tree, unpacking the symbols and saving the ones
        that have a class in `self.classes_to_find`.

        Parameters
        ----------
        symbol : :class:`pybamm.Symbol`
            The symbol to unpack

        Returns
        -------
        set of :class:`pybamm.Symbol`
            Set of unpacked symbols with class in `self.classes_to_find`
        """

        value = self._unpacked_symbols.get(symbol)
        if value is not None:
            return value

        unpacked = self._unpack(symbol)
        self._unpacked_symbols[symbol] = unpacked
        return unpacked

    def _unpack(self, symbol: pybamm.Symbol) -> set[_SymbolT]:
        """See :meth:`SymbolUnpacker.unpack()`."""
        # found a symbol of the right class -> return it
        if isinstance(symbol, self.classes_to_find):
            return {symbol}

        # flatten the per-dependent sets into one set
        return {found for leaf in symbol.leaves for found in self.unpack_symbol(leaf)}
