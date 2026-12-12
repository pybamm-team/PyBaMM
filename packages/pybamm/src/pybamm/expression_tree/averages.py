#
# Classes and methods for averaging
#
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Self, cast

import pybamm


def _varying_domains(node: pybamm.Symbol) -> Sequence[str]:
    """Domains over which ``node`` itself introduces variation, beyond any
    variation inherited from its children.
    """
    if not node.children:
        return [dom for doms in node._domains.values() for dom in doms]
    if isinstance(node, pybamm.Concatenation):
        return node._domains["primary"]
    if isinstance(node, pybamm.BaseIndefiniteIntegral):
        return [dom for var in node.integration_variable for dom in var.domain]
    return []


def _is_independent_of(
    symbol: pybamm.Symbol, domain_matches: Callable[[str], bool]
) -> bool:
    """True if no node of ``symbol`` introduces variation over a domain that
    ``domain_matches`` matches. A broadcast of an independent child is itself
    independent.
    """
    return not any(
        domain_matches(dom)
        for node in symbol.pre_order()
        for dom in _varying_domains(node)
    )


class _BaseAverage(pybamm.Integral):
    """
    Base class for a symbol representing an average

    Parameters
    -----------
    child : :class:`pybamm.Symbol`
        The child node
    """

    __slots__ = ()

    def to_json(self) -> dict[str, Any]:
        # the integration variable is derived from the child, so only it is stored
        return pybamm.Symbol.to_json(self)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        # Every concrete average takes the child alone, not this base's three arguments
        # pyrefly: ignore[missing-argument]
        return cls(snippet["children"][0])

    def __init__(
        self,
        child: pybamm.Symbol,
        name: str,
        integration_variable: (list[pybamm.SpatialVariable] | pybamm.SpatialVariable),
    ) -> None:
        super().__init__(child, integration_variable, name=name)

    @classmethod
    def domain_matches(cls, d: str) -> bool:
        """Return True if domain string ``d`` is relevant for this average type."""
        raise NotImplementedError  # pragma: no cover

    @classmethod
    def symbol_is_constant(cls, symbol: pybamm.Symbol) -> bool:
        """Return True if ``symbol`` is independent of this average's domain."""
        return _is_independent_of(symbol, cls.domain_matches)

    @classmethod
    def _try_separable(
        cls,
        symbol: pybamm.Symbol,
        average_fn: Callable[[pybamm.Symbol], pybamm.Symbol],
    ) -> pybamm.Symbol | None:
        """Rewrite ``avg(symbol)`` using linearity and constant-factor pull-out.

        * ``Addition`` / ``Subtraction`` always split: ``avg(a±b) = avg(a) ± avg(b)``.
        * ``Multiplication`` splits when at least one operand is constant under
          this average.
        * ``Division`` splits only when the denominator is constant.

        Returns ``None`` when no rule applies.
        """
        if isinstance(symbol, pybamm.Addition | pybamm.Subtraction):
            left, right = symbol.orphans
            return type(symbol)(average_fn(left), average_fn(right))
        if isinstance(symbol, pybamm.Multiplication | pybamm.Division):
            left, right = symbol.orphans
            if cls.symbol_is_constant(right) or (
                isinstance(symbol, pybamm.Multiplication)
                and cls.symbol_is_constant(left)
            ):
                return type(symbol)(average_fn(left), average_fn(right))
        return None

    @classmethod
    def from_symbol(cls, symbol: pybamm.Symbol) -> pybamm.Symbol:
        """Create average from symbol with simplifications."""
        raise NotImplementedError  # pragma: no cover


class XAverage(_BaseAverage):
    __slots__ = ()
    DOMAINS: ClassVar[tuple[str, ...]] = (
        "negative electrode",
        "separator",
        "positive electrode",
    )

    def __init__(self, child: pybamm.Symbol) -> None:
        if all(n in child._domains["primary"][0] for n in ["negative", "particle"]):
            x = pybamm.standard_spatial_vars.x_n
        elif all(n in child._domains["primary"][0] for n in ["positive", "particle"]):
            x = pybamm.standard_spatial_vars.x_p
        else:
            x = pybamm.SpatialVariable("x", domain=child._domains["primary"])
        super().__init__(child, "x-average", x)

    def _unary_new_copy(
        self, child: pybamm.Symbol, perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        if perform_simplifications:
            return self.from_symbol(child)
        return XAverage(child)

    @classmethod
    def domain_matches(cls, d: str) -> bool:
        return d in cls.DOMAINS

    @classmethod
    def from_symbol(cls, symbol: pybamm.Symbol) -> pybamm.Symbol:
        """Create x-average with simplifications."""
        # Can't take average if symbol evaluates on edges (unless broadcasted)
        if symbol.evaluates_on_edges("primary") and not isinstance(
            symbol, pybamm.Broadcast
        ):
            raise ValueError(
                "Can't take the x-average of a symbol that evaluates on edges"
            )

        # If symbol doesn't have an electrode domain, return unchanged
        if not any(
            any(dom in cls.DOMAINS for dom in domain)
            for domain in symbol._domains.values()
        ):
            return symbol

        # If symbol is a broadcast, reduce by one dimension
        if isinstance(
            symbol,
            pybamm.PrimaryBroadcast | pybamm.SecondaryBroadcast | pybamm.FullBroadcast,
        ):
            if all(dom in cls.DOMAINS for dom in symbol.broadcast_domain):
                return symbol.reduce_one_dimension()
            elif isinstance(symbol, pybamm.PrimaryBroadcast):
                return pybamm.PrimaryBroadcast(
                    cls.from_symbol(symbol.orphans[0]), symbol.broadcast_domain
                )
            elif isinstance(symbol, pybamm.FullBroadcast) and all(
                dom in cls.DOMAINS for dom in symbol._domains["secondary"]
            ):
                domains = {
                    "primary": symbol._domains["primary"],
                    "secondary": symbol._domains["tertiary"],
                    "tertiary": symbol._domains["quaternary"],
                }
                return pybamm.FullBroadcast(
                    symbol.orphans[0], broadcast_domains=domains
                )
            elif isinstance(symbol, pybamm.FullBroadcast) and all(
                dom in cls.DOMAINS for dom in symbol._domains["tertiary"]
            ):
                domains = {
                    "primary": symbol._domains["primary"],
                    "secondary": symbol._domains["secondary"],
                    "tertiary": symbol._domains["quaternary"],
                }
                return pybamm.FullBroadcast(
                    symbol.orphans[0], broadcast_domains=domains
                )
            else:  # pragma: no cover
                raise NotImplementedError

        # Concatenation: thickness-weighted average of children
        if isinstance(symbol, pybamm.Concatenation) and not isinstance(
            symbol, pybamm.ConcatenationVariable
        ):
            geo = pybamm.geometric_parameters
            ls = {
                ("negative electrode",): geo.n.L,
                ("separator",): geo.s.L,
                ("positive electrode",): geo.p.L,
                ("separator", "positive electrode"): geo.s.L + geo.p.L,
            }
            out = sum(
                ls[tuple(orp._domains["primary"])] * cls.from_symbol(orp)
                for orp in symbol.orphans
            ) / sum(ls[tuple(orp._domains["primary"])] for orp in symbol.orphans)
            # A concatenation has children, so neither sum falls back to 0
            return cast("pybamm.Symbol", out)

        # Linearity + constant-factor pull-out
        simplified = cls._try_separable(symbol, cls.from_symbol)
        if simplified is not None:
            return simplified

        return cls(symbol)


class ZAverage(_BaseAverage):
    __slots__ = ()
    DOMAINS: ClassVar[tuple[str, ...]] = ("current collector",)

    def __init__(self, child: pybamm.Symbol) -> None:
        integration_variable: list[pybamm.SpatialVariable] = [
            pybamm.standard_spatial_vars.z
        ]
        super().__init__(child, "z-average", integration_variable)

    def _unary_new_copy(
        self, child: pybamm.Symbol, perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        if perform_simplifications:
            return self.from_symbol(child)
        return ZAverage(child)

    @classmethod
    def domain_matches(cls, d: str) -> bool:
        return d in cls.DOMAINS

    @classmethod
    def from_symbol(cls, symbol: pybamm.Symbol) -> pybamm.Symbol:
        """Create z-average with simplifications."""
        if symbol.evaluates_on_edges("primary"):
            raise ValueError(
                "Can't take the z-average of a symbol that evaluates on edges"
            )

        if symbol._domains["primary"] not in [[], ["current collector"]]:
            raise pybamm.DomainError(
                "z-average only implemented in the 'current collector' domain, "
                f"but symbol has domains {symbol._domains['primary']}"
            )

        if symbol._domains["primary"] == []:
            return symbol

        if isinstance(symbol, pybamm.Broadcast):
            return symbol.reduce_one_dimension()

        simplified = cls._try_separable(symbol, cls.from_symbol)
        if simplified is not None:
            return simplified

        return cls(symbol)


class YZAverage(_BaseAverage):
    __slots__ = ()
    DOMAINS: ClassVar[tuple[str, ...]] = ("current collector",)

    def __init__(self, child: pybamm.Symbol) -> None:
        y = pybamm.standard_spatial_vars.y
        z = pybamm.standard_spatial_vars.z
        integration_variable: list[pybamm.SpatialVariable] = [y, z]
        super().__init__(child, "yz-average", integration_variable)

    def _unary_new_copy(
        self, child: pybamm.Symbol, perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        if perform_simplifications:
            return self.from_symbol(child)
        return YZAverage(child)

    @classmethod
    def domain_matches(cls, d: str) -> bool:
        return d in cls.DOMAINS

    @classmethod
    def from_symbol(cls, symbol: pybamm.Symbol) -> pybamm.Symbol:
        """Create yz-average with simplifications."""
        if symbol._domains["primary"] not in [[], ["current collector"]]:
            raise pybamm.DomainError(
                "y-z-average only implemented in the 'current collector' domain, "
                f"but symbol has domains {symbol._domains['primary']}"
            )

        if symbol._domains["primary"] == []:
            return symbol

        if isinstance(symbol, pybamm.Broadcast):
            return symbol.reduce_one_dimension()

        simplified = cls._try_separable(symbol, cls.from_symbol)
        if simplified is not None:
            return simplified

        return cls(symbol)


class RAverage(_BaseAverage):
    __slots__ = ()

    def __init__(self, child: pybamm.Symbol) -> None:
        integration_variable: list[pybamm.SpatialVariable] = [
            pybamm.SpatialVariable("r", child._domains["primary"])
        ]
        super().__init__(child, "r-average", integration_variable)

    def _unary_new_copy(
        self, child: pybamm.Symbol, perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        if perform_simplifications:
            return self.from_symbol(child)
        return RAverage(child)

    @classmethod
    def domain_matches(cls, d: str) -> bool:
        return d.endswith("particle") and not d.endswith("particle size")

    @classmethod
    def from_symbol(cls, symbol: pybamm.Symbol) -> pybamm.Symbol:
        """Create r-average with simplifications."""
        has_particle_domain = symbol._domains["primary"] != [] and symbol._domains[
            "primary"
        ][0].endswith("particle")

        if symbol.evaluates_on_edges("primary"):
            raise ValueError(
                "Can't take the r-average of a symbol that evaluates on edges"
            )

        if not has_particle_domain:
            return symbol

        # SecondaryBroadcast onto electrode: r-average child then broadcast back
        if isinstance(symbol, pybamm.SecondaryBroadcast) and symbol._domains[
            "secondary"
        ] in [["positive electrode"], ["negative electrode"]]:
            child = symbol.orphans[0]
            child_av = cls.from_symbol(child)
            return pybamm.PrimaryBroadcast(child_av, symbol._domains["secondary"])

        # PrimaryBroadcast/FullBroadcast onto particle domain: reduce
        if (
            isinstance(symbol, pybamm.PrimaryBroadcast | pybamm.FullBroadcast)
            and has_particle_domain
        ):
            return symbol.reduce_one_dimension()

        simplified = cls._try_separable(symbol, cls.from_symbol)
        if simplified is not None:
            return simplified

        return cls(symbol)


class SizeAverage(_BaseAverage):
    """Size average uses weighted distribution. Does NOT support separable rewrite
    because the weight (f_a_dist) depends on the symbol's domain and cannot be
    meaningfully reassigned to sub-expressions.
    """

    __slots__ = ("f_a_dist",)
    _leaf_fields = ("f_a_dist",)
    f_a_dist: pybamm.Symbol

    DOMAINS: ClassVar[tuple[list[str], ...]] = (
        ["negative particle size"],
        ["positive particle size"],
        ["negative primary particle size"],
        ["positive primary particle size"],
        ["negative secondary particle size"],
        ["positive secondary particle size"],
    )

    def __init__(self, child: pybamm.Symbol, f_a_dist: pybamm.Symbol) -> None:
        R = pybamm.SpatialVariable("R", domains=child._domains, coord_sys="cartesian")
        integration_variable: list[pybamm.SpatialVariable] = [R]
        super().__init__(child, "size-average", integration_variable)
        self.f_a_dist = f_a_dist

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domains": self.domains,
            "children": [self._children[0], self.f_a_dist],
        }

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        return cls(snippet["children"][0], snippet["children"][1])

    def _unary_new_copy(
        self, child: pybamm.Symbol, perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        if perform_simplifications:
            return self.from_symbol(child, f_a_dist=self.f_a_dist)
        return SizeAverage(child, f_a_dist=self.f_a_dist)

    @classmethod
    def domain_matches(cls, d: str) -> bool:
        return d.endswith("particle size")

    @classmethod
    def _has_size_domain(cls, symbol: pybamm.Symbol) -> bool:
        """Check if symbol has any particle size domain."""
        return any(list(domain) in cls.DOMAINS for domain in symbol._domains.values())

    @classmethod
    def _get_f_a_dist(cls, symbol: pybamm.Symbol) -> pybamm.Symbol:
        """Compute area-weighted distribution for the symbol's domain."""
        geo = pybamm.geometric_parameters
        name = "R"
        if "negative" in symbol._domains["primary"][0]:
            name += "_n"
        elif "positive" in symbol._domains["primary"][0]:
            name += "_p"
        if "primary" in symbol._domains["primary"][0]:
            name += "_prim"
        elif "secondary" in symbol._domains["primary"][0]:
            name += "_sec"

        R = pybamm.SpatialVariable(name, domains=symbol._domains, coord_sys="cartesian")

        domains = symbol._domains
        if ["negative particle size"] in domains.values() or [
            "negative primary particle size"
        ] in domains.values():
            return geo.n.prim.f_a_dist(R)
        if ["negative secondary particle size"] in domains.values():
            return geo.n.sec.f_a_dist(R)
        if ["positive particle size"] in domains.values() or [
            "positive primary particle size"
        ] in domains.values():
            return geo.p.prim.f_a_dist(R)
        if ["positive secondary particle size"] in domains.values():
            return geo.p.sec.f_a_dist(R)
        raise pybamm.DomainError(  # pragma: no cover
            f"'{symbol}' has no particle-size domain to average over"
        )

    @classmethod
    def from_symbol(
        cls, symbol: pybamm.Symbol, f_a_dist: pybamm.Symbol | None = None
    ) -> pybamm.Symbol:
        """Create size-average with simplifications.

        Note: Does NOT use separable rewrite because the weighted average
        with distribution-dependent weight cannot be naively split without
        breaking conservation.
        """
        if symbol.evaluates_on_edges("primary"):
            raise ValueError(
                "Can't take the size-average of a symbol that evaluates on edges"
            )

        # If no size domain, return unchanged
        if symbol._domains["primary"] == [] or not cls._has_size_domain(symbol):
            return symbol

        # PrimaryBroadcast to particle size: return orphan
        if isinstance(symbol, pybamm.PrimaryBroadcast) and symbol._domains[
            "primary"
        ] in [
            ["negative particle size"],
            ["positive particle size"],
        ]:
            return symbol.orphans[0]

        # SecondaryBroadcast to particle size: return orphan
        if isinstance(symbol, pybamm.SecondaryBroadcast) and symbol._domains[
            "secondary"
        ] in [["negative particle size"], ["positive particle size"]]:
            return symbol.orphans[0]

        # Compute f_a_dist if not provided
        if f_a_dist is None:
            f_a_dist = cls._get_f_a_dist(symbol)

        return cls(symbol, f_a_dist)


# Convenience functions (thin wrappers)
def x_average(symbol: pybamm.Symbol) -> pybamm.Symbol:
    """
    Convenience function for creating an average in the x-direction.

    Parameters
    ----------
    symbol : :class:`pybamm.Symbol`
        The function to be averaged

    Returns
    -------
    :class:`Symbol`
        the new averaged symbol
    """
    return XAverage.from_symbol(symbol)


def z_average(symbol: pybamm.Symbol) -> pybamm.Symbol:
    """
    Convenience function for creating an average in the z-direction.

    Parameters
    ----------
    symbol : :class:`pybamm.Symbol`
        The function to be averaged

    Returns
    -------
    :class:`Symbol`
        the new averaged symbol
    """
    return ZAverage.from_symbol(symbol)


def yz_average(symbol: pybamm.Symbol) -> pybamm.Symbol:
    """
    Convenience function for creating an average in the y-z-direction.

    Parameters
    ----------
    symbol : :class:`pybamm.Symbol`
        The function to be averaged

    Returns
    -------
    :class:`Symbol`
        the new averaged symbol
    """
    return YZAverage.from_symbol(symbol)


def xyz_average(symbol: pybamm.Symbol) -> pybamm.Symbol:
    return YZAverage.from_symbol(XAverage.from_symbol(symbol))


def r_average(symbol: pybamm.Symbol) -> pybamm.Symbol:
    """
    Convenience function for creating an average in the r-direction.

    Parameters
    ----------
    symbol : :class:`pybamm.Symbol`
        The function to be averaged

    Returns
    -------
    :class:`Symbol`
        the new averaged symbol
    """
    return RAverage.from_symbol(symbol)


def size_average(
    symbol: pybamm.Symbol, f_a_dist: pybamm.Symbol | None = None
) -> pybamm.Symbol:
    """Convenience function for averaging over particle size R using the area-weighted
    particle-size distribution.

    Parameters
    ----------
    symbol : :class:`pybamm.Symbol`
        The function to be averaged
    Returns
    -------
    :class:`Symbol`
        the new averaged symbol
    """
    return SizeAverage.from_symbol(symbol, f_a_dist)


def xyzs_average(symbol: pybamm.Symbol) -> pybamm.Symbol:
    return xyz_average(size_average(symbol))
