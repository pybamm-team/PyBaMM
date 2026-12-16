#
# Unary operator classes and methods
#
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np
from scipy.sparse import csr_matrix

import pybamm
from pybamm.expression_tree.symbol import _domain_list
from pybamm.type_definitions import (
    AuxiliaryDomainType,
    DomainsType,
    DomainType,
    Numeric,
    SympyExpression,
)

if TYPE_CHECKING:  # pragma: no cover
    from pybamm.type_definitions import ChildValue


class Broadcast(pybamm.SpatialOperator):
    """
    A node in the expression tree representing a broadcasting operator.
    Broadcasts a child to a specified domain. After discretisation, this will evaluate
    to an array of the right shape for the specified domain.

    For an example of broadcasts in action, see
    `this example notebook
    <https://github.com/pybamm-team/PyBaMM/blob/main/docs/source/examples/notebooks/expression_tree/broadcasts.ipynb>`_

    Parameters
    ----------
    child : :class:`Symbol`
        child node
    domains : iterable of str
        Domain(s) of the symbol after broadcasting
    name : str
        name of the node
    broadcast_domain : iterable of str
        Domain(s) the child is broadcast to
    broadcast_type : str
        How the child is broadcast, e.g. ``"primary to nodes"``
    """

    __slots__ = ("broadcast_domain", "broadcast_type")
    broadcast_domain: list[str]
    broadcast_type: str

    def __init__(
        self,
        child: pybamm.Symbol,
        domains: DomainsType,
        name: str | None = None,
        *,
        broadcast_domain: Sequence[str] | str,
        broadcast_type: str,
    ) -> None:
        if name is None:
            name = "broadcast"
        self.broadcast_domain = _domain_list(broadcast_domain)
        self.broadcast_type = broadcast_type
        super().__init__(name, child, domains=domains)

    @property
    def broadcasts_to_nodes(self) -> bool:
        return bool(self.broadcast_type.endswith("nodes"))

    def _sympy_operator(self, child: SympyExpression) -> SympyExpression:
        """Override :meth:`pybamm.UnaryOperator._sympy_operator`"""
        return child

    def _diff(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol._diff()`."""
        # Differentiate the child and broadcast the result in the same way
        return self._unary_new_copy(self.child.diff(variable))

    def reduce_one_dimension(self) -> pybamm.Symbol:  # pragma: no cover
        """Reduce the broadcast by one dimension."""
        raise NotImplementedError

    def to_json(self) -> dict[str, Any]:
        raise NotImplementedError(
            "pybamm.Broadcast: Serialisation is only implemented for discretised models"
        )

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        raise NotImplementedError(
            "pybamm.Broadcast: Please use a discretised model when reading in from JSON"
        )

    def _unary_new_copy(
        self, child: pybamm.Symbol, perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.UnaryOperator._unary_new_copy()`."""
        if type(self) is Broadcast:
            return Broadcast(
                child,
                self.domains,
                name=self.name,
                broadcast_domain=self.broadcast_domain,
                broadcast_type=self.broadcast_type,
            )
        # Concrete subclasses take (child, broadcast_domain), not the base's arguments
        # pyrefly: ignore[bad-argument-type, missing-argument]
        return self.__class__(child, self.broadcast_domain)


class PrimaryBroadcast(Broadcast):
    """
    A node in the expression tree representing a primary broadcasting operator.
    Broadcasts in a `primary` dimension only. That is, makes explicit copies of the
    symbol in the domain specified by `broadcast_domain`. This should be used for
    broadcasting from a "larger" scale to a "smaller" scale, for example broadcasting
    temperature T(x) from the electrode to the particles, or broadcasting current
    collector current i(y, z) from the current collector to the electrodes.

    Parameters
    ----------
    child : :class:`Symbol`, numeric
        child node
    broadcast_domain : iterable of str
        Primary domain for broadcast. This will become the domain of the symbol
    name : str
        name of the node
    """

    __slots__ = ()
    _broadcast_type: ClassVar[str] = "primary to nodes"

    def __init__(
        self,
        child: Numeric | pybamm.Symbol,
        broadcast_domain: Sequence[str] | str,
        name: str | None = None,
    ) -> None:
        # Convert child to scalar if it is a number
        if isinstance(child, float | int | np.number):
            child = pybamm.Scalar(child)

        # Convert domain to list if it's a string
        broadcast_domain = _domain_list(broadcast_domain)
        # perform some basic checks and set attributes
        domains = self.check_and_set_domains(child, broadcast_domain)
        super().__init__(
            child,
            domains,
            name=name,
            broadcast_domain=broadcast_domain,
            broadcast_type=self._broadcast_type,
        )

    def check_and_set_domains(
        self, child: pybamm.Symbol, broadcast_domain: list[str]
    ) -> dict[str, Sequence[str]]:
        """See :meth:`Broadcast.check_and_set_domains`"""
        # Can only do primary broadcast from current collector to electrode,
        # particle-size or particle or from electrode to particle-size or particle.
        # Note e.g. current collector to particle *is* allowed
        if broadcast_domain == []:
            raise pybamm.DomainError("Cannot Broadcast an object into empty domain.")
        if child._domains["primary"] == []:
            pass
        elif child._domains["primary"] == ["current collector"] and not (
            broadcast_domain[0]
            in [
                "negative electrode",
                "separator",
                "positive electrode",
            ]
            or "particle" in broadcast_domain[0]
        ):
            raise pybamm.DomainError(
                """Primary broadcast from current collector domain must be to electrode
                or separator or particle or particle size domains"""
            )
        elif (
            child._domains["primary"][0]
            in [
                "negative electrode",
                "separator",
                "positive electrode",
            ]
            and "particle" not in broadcast_domain[0]
        ):
            raise pybamm.DomainError(
                """Primary broadcast from electrode or separator must be to particle
                or particle size domains"""
            )
        elif child._domains["primary"][0] in [
            "negative particle size",
            "positive particle size",
        ] and broadcast_domain[0] not in ["negative particle", "positive particle"]:
            raise pybamm.DomainError(
                """Primary broadcast from particle size domain must be to particle
                domain"""
            )
        elif child._domains["primary"][0] in ["negative particle", "positive particle"]:
            raise pybamm.DomainError("Cannot do primary broadcast from particle domain")

        domains: dict[str, Sequence[str]] = {
            "primary": broadcast_domain,
            "secondary": child._domains["primary"],
            "tertiary": child._domains["secondary"],
            "quaternary": child._domains["tertiary"],
        }

        return domains

    def _evaluate_for_shape(self) -> ChildValue:
        """
        Returns a vector of NaNs to represent the shape of a Broadcast.
        See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`
        """
        child_eval = self._children[0].evaluate_for_shape()
        vec = pybamm.evaluate_for_shape_using_domain(self._domains["primary"])
        return np.outer(child_eval, vec).reshape(-1, 1)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domains": self.domains,
            "broadcast_domain": self.broadcast_domain,
        }

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        # Legacy compact JSON omitted "name"; fall back to the __init__ default.
        return cls(
            snippet["children"][0],
            snippet["broadcast_domain"],
            name=snippet.get("name"),
        )

    def reduce_one_dimension(self) -> pybamm.Symbol:
        """Reduce the broadcast by one dimension."""
        return self.orphans[0]


class PrimaryBroadcastToEdges(PrimaryBroadcast):
    """A primary broadcast onto the edges of the domain."""

    __slots__ = ()
    _broadcast_type: ClassVar[str] = "primary to edges"

    def __init__(
        self,
        child: Numeric | pybamm.Symbol,
        broadcast_domain: Sequence[str] | str,
        name: str | None = None,
    ) -> None:
        name = name or "broadcast to edges"
        super().__init__(child, broadcast_domain, name)

    def _evaluates_on_edges(self, dimension: str) -> bool:
        return True


class SecondaryBroadcast(Broadcast):
    """
    A node in the expression tree representing a secondary broadcasting operator.
    Broadcasts in a `secondary` dimension only. That is, makes explicit copies of the
    symbol in the domain specified by `broadcast_domain`. This should be used for
    broadcasting from a "smaller" scale to a "larger" scale, for example broadcasting
    SPM particle concentrations c_s(r) from the particles to the electrodes. Note that
    this wouldn't be used to broadcast particle concentrations in the DFN, since these
    already depend on both x and r.

    Parameters
    ----------
    child : :class:`Symbol`
        child node
    broadcast_domain : iterable of str
        Secondary domain for broadcast. This will become the secondary domain of the
        symbol, shifting the child's `secondary` and `tertiary` (if present) over by
        one position.
    name : str
        name of the node
    """

    __slots__ = ()
    _broadcast_type: ClassVar[str] = "secondary to nodes"

    def __init__(
        self,
        child: pybamm.Symbol,
        broadcast_domain: Sequence[str] | str,
        name: str | None = None,
    ) -> None:
        # Convert domain to list if it's a string
        broadcast_domain = _domain_list(broadcast_domain)
        # perform some basic checks and set attributes
        domains = self.check_and_set_domains(child, broadcast_domain)
        super().__init__(
            child,
            domains,
            name=name,
            broadcast_domain=broadcast_domain,
            broadcast_type=self._broadcast_type,
        )

    def check_and_set_domains(
        self, child: pybamm.Symbol, broadcast_domain: list[str]
    ) -> dict[str, Sequence[str]]:
        """See :meth:`Broadcast.check_and_set_domains`"""
        if child._domains["primary"] == []:
            raise TypeError(
                "Cannot take SecondaryBroadcast of an object with empty domain. "
                "Use PrimaryBroadcast instead."
            )
        # Can only do secondary broadcast from particle to electrode or current
        # collector or from electrode to current collector
        if child._domains["primary"][0] in [
            "negative particle",
            "positive particle",
        ] and broadcast_domain[0] not in [
            "negative particle size",
            "positive particle size",
            "negative electrode",
            "separator",
            "positive electrode",
            "current collector",
        ]:
            raise pybamm.DomainError(
                """Secondary broadcast from particle domain must be to particle-size,
                electrode, separator, or current collector domains"""
            )
        if child._domains["primary"][0] in [
            "negative particle size",
            "positive particle size",
        ] and broadcast_domain[0] not in [
            "negative electrode",
            "separator",
            "positive electrode",
            "current collector",
        ]:
            raise pybamm.DomainError(
                """Secondary broadcast from particle size domain must be to
                electrode or separator or current collector domains"""
            )
        elif child._domains["primary"][0] in [
            "negative electrode",
            "separator",
            "positive electrode",
        ] and broadcast_domain != ["current collector"]:
            raise pybamm.DomainError(
                """Secondary broadcast from electrode or separator must be to
                current collector domains"""
            )
        elif child._domains["primary"] == ["current collector"]:
            raise pybamm.DomainError(
                "Cannot do secondary broadcast from current collector domain"
            )
        # Domain stays the same as child domain and broadcast domain is secondary
        # domain
        # Child's secondary domain becomes tertiary domain, tertiary becomes quaternary
        domains: dict[str, Sequence[str]] = {
            "primary": child._domains["primary"],
            "secondary": broadcast_domain,
            "tertiary": child._domains["secondary"],
            "quaternary": child._domains["tertiary"],
        }

        return domains

    def _evaluate_for_shape(self) -> ChildValue:
        """
        Returns a vector of NaNs to represent the shape of a Broadcast.
        See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`
        """
        child_eval = self._children[0].evaluate_for_shape()
        vec = pybamm.evaluate_for_shape_using_domain(self._domains["secondary"])
        return np.outer(vec, child_eval).reshape(-1, 1)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domains": self.domains,
            "broadcast_domain": self.broadcast_domain,
        }

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        # Legacy compact JSON omitted "name"; fall back to the __init__ default.
        return cls(
            snippet["children"][0],
            snippet["broadcast_domain"],
            name=snippet.get("name"),
        )

    def reduce_one_dimension(self) -> pybamm.Symbol:
        """Reduce the broadcast by one dimension."""
        return self.orphans[0]


class SecondaryBroadcastToEdges(SecondaryBroadcast):
    """A secondary broadcast onto the edges of a domain."""

    __slots__ = ()
    _broadcast_type: ClassVar[str] = "secondary to edges"

    def __init__(
        self,
        child: pybamm.Symbol,
        broadcast_domain: Sequence[str] | str,
        name: str | None = None,
    ) -> None:
        name = name or "broadcast to edges"
        super().__init__(child, broadcast_domain, name)

    def _evaluates_on_edges(self, dimension: str) -> bool:
        return True


class TertiaryBroadcast(Broadcast):
    """
    A node in the expression tree representing a tertiary broadcasting operator.
    Broadcasts in a `tertiary` dimension only. That is, makes explicit copies of the
    symbol in the domain specified by `broadcast_domain`. This is used, e.g., for
    broadcasting particle concentrations c_s(r,R) in the MPM, which have a `primary`
    and `secondary` domain, to the electrode x, which is added as a `tertiary`
    domain. Note: the symbol for broadcast must already have a non-empty `secondary`
    domain.

    Parameters
    ----------
    child : :class:`Symbol`
        child node
    broadcast_domain : iterable of str
        The domain for broadcast. This will become the tertiary domain of the symbol.
        The `tertiary` domain of the child, if present, is shifted by one to the
        `quaternary` domain of the symbol.
    name : str
        name of the node
    """

    __slots__ = ()
    _broadcast_type: ClassVar[str] = "tertiary to nodes"

    def __init__(
        self,
        child: pybamm.Symbol,
        broadcast_domain: Sequence[str] | str,
        name: str | None = None,
    ) -> None:
        # Convert domain to list if it's a string
        broadcast_domain = _domain_list(broadcast_domain)
        # perform some basic checks and set attributes
        domains = self.check_and_set_domains(child, broadcast_domain)
        super().__init__(
            child,
            domains,
            name=name,
            broadcast_domain=broadcast_domain,
            broadcast_type=self._broadcast_type,
        )

    def check_and_set_domains(
        self, child: pybamm.Symbol, broadcast_domain: Sequence[str] | str
    ) -> dict[str, Sequence[str]]:
        """See :meth:`Broadcast.check_and_set_domains`"""
        if child._domains["secondary"] == []:
            raise TypeError(
                """Cannot take TertiaryBroadcast of an object without a secondary
                domain. Use SecondaryBroadcast instead."""
            )
        # Can only do tertiary broadcast to a "higher dimension" than the
        # secondary domain of child
        if child._domains["secondary"][0] in [
            "negative particle size",
            "positive particle size",
        ] and broadcast_domain[0] not in [
            "negative electrode",
            "separator",
            "positive electrode",
            "current collector",
        ]:
            raise pybamm.DomainError(
                """Tertiary broadcast from a symbol with particle size secondary
                domain must be to electrode, separator or current collector"""
            )
        if child._domains["secondary"][0] in [
            "negative electrode",
            "separator",
            "positive electrode",
        ] and broadcast_domain != ["current collector"]:
            raise pybamm.DomainError(
                """Tertiary broadcast from a symbol with an electrode or
                separator secondary domain must be to current collector"""
            )
        if child._domains["secondary"] == ["current collector"]:
            raise pybamm.DomainError(
                """Cannot do tertiary broadcast for symbol with a current collector
                secondary domain"""
            )
        # Primary and secondary domains stay the same as child's,
        # and broadcast domain is tertiary
        domains: dict[str, Sequence[str]] = {
            "primary": child._domains["primary"],
            "secondary": child._domains["secondary"],
            "tertiary": broadcast_domain,
            "quaternary": child._domains["tertiary"],
        }

        return domains

    def _evaluate_for_shape(self) -> ChildValue:
        """
        Returns a vector of NaNs to represent the shape of a Broadcast.
        See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`
        """
        child_eval = self._children[0].evaluate_for_shape()
        vec = pybamm.evaluate_for_shape_using_domain(self._domains["tertiary"])
        return np.outer(vec, child_eval).reshape(-1, 1)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domains": self.domains,
            "broadcast_domain": self.broadcast_domain,
        }

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        # Legacy compact JSON omitted "name"; fall back to the __init__ default.
        return cls(
            snippet["children"][0],
            snippet["broadcast_domain"],
            name=snippet.get("name"),
        )

    def reduce_one_dimension(self) -> pybamm.Symbol:
        """Reduce the broadcast by one dimension."""
        raise NotImplementedError


class TertiaryBroadcastToEdges(TertiaryBroadcast):
    """A tertiary broadcast onto the edges of a domain."""

    __slots__ = ()
    _broadcast_type: ClassVar[str] = "tertiary to edges"

    def __init__(
        self,
        child: pybamm.Symbol,
        broadcast_domain: Sequence[str] | str,
        name: str | None = None,
    ) -> None:
        name = name or "broadcast to edges"
        super().__init__(child, broadcast_domain, name)

    def _evaluates_on_edges(self, dimension: str) -> bool:
        return True


class FullBroadcast(Broadcast):
    """A class for full broadcasts."""

    __slots__ = ()
    _broadcast_type: ClassVar[str] = "full to nodes"

    # broadcast_domain and broadcast_domains are reconstructed from the stored
    # full domains dict; opt them out of the coverage guard.
    _serialise_derived_params = frozenset({"broadcast_domain", "broadcast_domains"})

    def __init__(
        self,
        child_input: Numeric | pybamm.Symbol,
        broadcast_domain: DomainType = None,
        auxiliary_domains: AuxiliaryDomainType | str = None,
        broadcast_domains: DomainsType = None,
        name: str | None = None,
    ) -> None:
        # Convert child to scalar if it is a number
        child: pybamm.Symbol
        if isinstance(child_input, float | int | np.number):
            child = pybamm.Scalar(child_input)
        else:
            child = child_input

        if isinstance(auxiliary_domains, str):
            auxiliary_domains = {"secondary": auxiliary_domains}
        domain_lists = {
            level: _domain_list(names)
            for level, names in self._read_domain_or_domains(
                broadcast_domain, auxiliary_domains, broadcast_domains
            ).items()
        }
        # perform some basic checks and set attributes
        domains = self.check_and_set_domains(child, domain_lists)
        super().__init__(
            child,
            domains,
            name=name,
            broadcast_domain=domain_lists["primary"],
            broadcast_type=self._broadcast_type,
        )

    def check_and_set_domains(
        self, child: pybamm.Symbol, broadcast_domains: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        """See :meth:`Broadcast.check_and_set_domains`"""
        if broadcast_domains["primary"] == []:
            raise pybamm.DomainError(
                """Cannot do full broadcast to an empty primary domain"""
            )
        # Variables on the current collector can only be broadcast to 'primary'
        if child._domains["primary"] == ["current collector"]:
            raise pybamm.DomainError(
                "Cannot do full broadcast from current collector domain"
            )

        return broadcast_domains

    def _unary_new_copy(
        self, child: pybamm.Symbol, perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.UnaryOperator._unary_new_copy()`."""
        return self.__class__(child, broadcast_domains=self._domains)

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "domains": self.domains}

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        # Legacy compact JSON omitted "name"; fall back to the __init__ default.
        return cls(
            snippet["children"][0],
            broadcast_domains=snippet["domains"],
            name=snippet.get("name"),
        )

    def _evaluate_for_shape(self) -> ChildValue:
        """
        Returns a vector of NaNs to represent the shape of a Broadcast.
        See :meth:`pybamm.Symbol.evaluate_for_shape_using_domain()`
        """
        child_eval = self._children[0].evaluate_for_shape()
        vec = pybamm.evaluate_for_shape_using_domain(self._domains)

        return child_eval * vec

    def reduce_one_dimension(self) -> pybamm.Symbol:
        """Reduce the broadcast by one dimension."""
        if self._domains["secondary"] == []:
            return self.orphans[0]
        elif self._domains["tertiary"] == []:
            return PrimaryBroadcast(self.orphans[0], self._domains["secondary"])
        else:
            domains = {
                "primary": self._domains["secondary"],
                "secondary": self._domains["tertiary"],
                "tertiary": self._domains["quaternary"],
            }
            return FullBroadcast(self.orphans[0], broadcast_domains=domains)


class FullBroadcastToEdges(FullBroadcast):
    """
    A full broadcast onto the edges of a domain (edges of primary dimension, nodes of
    other dimensions)
    """

    __slots__ = ()
    _broadcast_type: ClassVar[str] = "full to edges"

    def __init__(
        self,
        child: Numeric | pybamm.Symbol,
        broadcast_domain: DomainType = None,
        auxiliary_domains: AuxiliaryDomainType | str = None,
        broadcast_domains: DomainsType = None,
        name: str | None = None,
    ) -> None:
        name = name or "broadcast to edges"
        super().__init__(
            child, broadcast_domain, auxiliary_domains, broadcast_domains, name
        )

    def _evaluates_on_edges(self, dimension: str) -> bool:
        return True

    def reduce_one_dimension(self) -> pybamm.Symbol:
        """Reduce the broadcast by one dimension."""
        if self._domains["secondary"] == []:
            return self.orphans[0]
        elif self._domains["tertiary"] == []:
            return PrimaryBroadcastToEdges(self.orphans[0], self._domains["secondary"])
        else:
            return FullBroadcastToEdges(
                self.orphans[0],
                broadcast_domains={
                    "primary": self._domains["secondary"],
                    "secondary": self._domains["tertiary"],
                },
            )


def full_like(symbols: tuple[pybamm.Symbol, ...], fill_value: float) -> pybamm.Symbol:
    """
    Returns an array with the same shape and domains as the sum of the
    input symbols, with a constant value given by `fill_value`.

    Parameters
    ----------
    symbols : :class:`Symbol`
        Symbols whose shape to copy
    fill_value : number
        Value to assign
    """
    # Make a symbol that combines all the children, to get the right domain
    # that takes all the child symbols into account
    sum_symbol = symbols[0]
    for sym in symbols[1:]:
        sum_symbol += sym

    # Just return scalar if symbol shape is scalar
    if sum_symbol.evaluates_to_number():
        return pybamm.Scalar(fill_value)
    try:
        shape = sum_symbol.shape

        # return dense array, except for a matrix of zeros
        if shape[1] != 1 and fill_value == 0:
            entries = csr_matrix(shape)
        else:
            entries = fill_value * np.ones(shape)

        # use vector or matrix
        if shape[1] == 1:
            return pybamm.Vector(entries, domains=sum_symbol._domains)
        else:
            return pybamm.Matrix(entries, domains=sum_symbol._domains)

    except NotImplementedError:
        if (
            sum_symbol.shape_for_testing == (1, 1)
            or sum_symbol.shape_for_testing == (1,)
            or sum_symbol._domains["primary"] == []
        ):
            return pybamm.Scalar(fill_value)
        if sum_symbol.evaluates_on_edges("primary"):
            return FullBroadcastToEdges(
                fill_value, broadcast_domains=sum_symbol._domains
            )
        else:
            return FullBroadcast(fill_value, broadcast_domains=sum_symbol._domains)


def zeros_like(*symbols: pybamm.Symbol) -> pybamm.Symbol:
    """
    Returns an array with the same shape and domains as the sum of the
    input symbols, with each entry equal to zero.

    Parameters
    ----------
    symbols : :class:`Symbol`
        Symbols whose shape to copy
    """
    return full_like(symbols, 0)


def ones_like(*symbols: pybamm.Symbol) -> pybamm.Symbol:
    """
    Returns an array with the same shape and domains as the sum of the
    input symbols, with each entry equal to one.

    Parameters
    ----------
    symbols : :class:`Symbol`
        Symbols whose shape to copy
    """
    return full_like(symbols, 1)
