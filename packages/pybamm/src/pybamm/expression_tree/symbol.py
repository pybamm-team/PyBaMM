#
# Base Symbol Class for the expression tree
#
from __future__ import annotations

import numbers
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

import pybamm
from pybamm.expression_tree.printing.print_name import prettify_print_name
from pybamm.util import import_optional_dependency, is_sparse

if TYPE_CHECKING:  # pragma: no cover
    from typing import Literal

    import casadi

    from pybamm.type_definitions import (
        AuxiliaryDomainType,
        ChildSymbol,
        ChildValue,
        DomainsType,
        DomainType,
        RustSymbols,
        SympyExpression,
    )

DOMAIN_LEVELS = ["primary", "secondary", "tertiary", "quaternary"]


def _immutable(self: object, *args: Any, **kwargs: Any) -> None:
    raise TypeError(
        "Symbol domains are immutable; build a new symbol with `with_domains`"
    )


class _ImmutableSequence(tuple[Any, ...]):
    """
    A tuple that compares equal to, concatenates with and prints like a list.
    Being a tuple, no method (including those of ``list``) can edit it in place;
    the list mutators raise ``TypeError``. Subclasses set ``_immutable_message``
    to say how to build a new value.
    """

    __slots__ = ()
    _immutable_message = "This sequence is immutable"

    def _immutable(self: Self, *args: Any, **kwargs: Any) -> None:
        raise TypeError(self._immutable_message)

    __setitem__ = __delitem__ = __iadd__ = __imul__ = _immutable
    append = extend = insert = pop = remove = clear = sort = reverse = _immutable

    def __eq__(self, other: object) -> bool:
        if isinstance(other, list):
            other = tuple(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        if isinstance(other, list):
            other = tuple(other)
        return tuple.__ne__(self, other)

    __hash__ = tuple.__hash__

    # Returns a list, as adding to Symbol.children did when it was a list
    # pyrefly: ignore[bad-override]
    def __add__(self, other: list[Any] | tuple[Any, ...]) -> list[Any]:
        if isinstance(other, (list, tuple)):
            return [*self, *other]
        return NotImplemented

    def __radd__(self, other: list[Any]) -> list[Any]:
        if isinstance(other, list):
            return [*other, *self]
        return NotImplemented

    # Returns a list, as multiplying Symbol.children did when it was a list
    # pyrefly: ignore[bad-override]
    def __mul__(self, count: int) -> list[Any]:
        return list(self) * count

    # Returns a list, as right-multiplying children did when it was a list
    # pyrefly: ignore[bad-override]
    __rmul__ = __mul__

    def __repr__(self) -> str:
        return repr(list(self))

    def copy(self) -> list[Any]:
        """A mutable plain-list copy."""
        return list(self)

    def __reduce__(self) -> tuple[type[Self], tuple[tuple[Any, ...]]]:
        return (type(self), (tuple(self),))


class DomainNames(_ImmutableSequence):
    """An immutable list of domain names (compares equal to plain lists)."""

    __slots__ = ()
    _immutable_message = (
        "Symbol domains are immutable; build a new symbol with `with_domains`"
    )


class SymbolChildren(_ImmutableSequence):
    """An immutable list of a symbol's children (compares equal to plain lists)."""

    __slots__ = ()
    _immutable_message = (
        "Symbol children are immutable; build a new symbol with "
        "`create_copy(new_children=...)` or `pybamm.replace`"
    )


class Domains(dict[str, "DomainNames"]):
    """
    The domains of a symbol: an immutable, pre-hashed mapping from domain level to
    an immutable list of domain names. Instances are interned, so every symbol
    with the same domains shares one object and identity hashes it in O(1).
    """

    __slots__ = ("_hash", "_interned")

    def __init__(self, mapping: dict[str, Sequence[str]]) -> None:
        super().__init__(
            (level, DomainNames(names))
            for level, names in _canonical_domain_items(mapping)
        )
        self._hash = hash(tuple((level, tuple(names)) for level, names in self.items()))
        self._interned = False

    def __hash__(self) -> int:
        return self._hash

    # Editing is unsupported; the mismatched signature is deliberate
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = _immutable  # pyrefly: ignore[bad-override]
    update = __ior__ = _immutable  # pyrefly: ignore[bad-override]

    def copy(self) -> dict[str, DomainNames]:
        """A mutable plain-dict copy."""
        return dict(self)

    def __reduce__(self) -> tuple[Any, tuple[dict[str, DomainNames]]]:
        return (_intern_domains, (dict(self),))


class ReadOnlyDomains(dict[str, "DomainNames"]):
    """
    A read-only copy of a symbol's domains, as returned by
    :attr:`Symbol.domains`. Editing it raises ``TypeError``; it never shares
    storage with the symbol, so not even ``dict`` methods can change the symbol.
    """

    __slots__ = ()
    # Editing is unsupported; the mismatched signature is deliberate
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = _immutable  # pyrefly: ignore[bad-override]
    update = __ior__ = _immutable  # pyrefly: ignore[bad-override]

    def copy(self) -> dict[str, DomainNames]:
        """A mutable plain-dict copy."""
        return dict(self)

    def __reduce__(self) -> tuple[Any, tuple[dict[str, DomainNames]]]:
        return (ReadOnlyDomains, (dict(self),))


_INTERNED_DOMAINS: dict[tuple[Any, ...], Domains] = {}


def _canonical_domain_items(
    domains: dict[str, Sequence[str]],
) -> list[tuple[str, Sequence[str]]]:
    """Return domain items in the canonical level order."""
    order = {level: index for index, level in enumerate(DOMAIN_LEVELS)}
    return sorted(
        domains.items(), key=lambda item: (order.get(item[0], len(order)), str(item[0]))
    )


def _intern_domains(domains: dict[str, Sequence[str]]) -> Domains:
    """Return the shared :class:`Domains` instance equal to ``domains``, which must
    already be in canonical form (every level present, list values)."""
    if type(domains) is Domains:
        return domains
    key = tuple(
        (level, tuple(names)) for level, names in _canonical_domain_items(domains)
    )
    interned = _INTERNED_DOMAINS.get(key)
    if interned is None:
        interned = _INTERNED_DOMAINS.setdefault(
            key, Domains({level: list(names) for level, names in key})
        )
        interned._interned = True
    return interned


_EMPTY_DOMAINS: Domains = _intern_domains({k: [] for k in DOMAIN_LEVELS})
EMPTY_DOMAINS: ReadOnlyDomains = ReadOnlyDomains(_EMPTY_DOMAINS)

# raw domains input (as given to a constructor) -> validated, interned domains
_VALIDATED_DOMAINS: dict[tuple[Any, ...], Domains] = {}


def _domain_list(domain: str | Sequence[str]) -> list[str]:
    """A domain as a plain list of names, whichever sequence it was given as."""
    return [domain] if isinstance(domain, str) else list(domain)


def domain_size(domain: Sequence[str] | str) -> int:
    """
    Get the domain size.

    Empty domain has size 1.
    If the domain falls within the list of standard battery domains, the size is read
    from a dictionary of standard domain sizes. Otherwise, the hash of the domain string
    is used to generate a `random` domain size.
    """
    fixed_domain_sizes = {
        "current collector": 3,
        "negative particle": 5,
        "positive particle": 7,
        "negative electrode": 11,
        "separator": 13,
        "positive electrode": 17,
        "negative particle size": 19,
        "positive particle size": 23,
    }
    if not domain:
        size = 1
    elif all(dom in fixed_domain_sizes for dom in domain):
        size = sum(fixed_domain_sizes[dom] for dom in domain)
    else:
        # Add 2 per domain to ensure size is always >= 2 and is additive
        size = sum(2 + hash(dom) % 100 for dom in domain)
    return size


def create_object_of_size(
    size: int, typ: Literal["vector", "matrix"] = "vector"
) -> npt.NDArray[np.float64]:
    """Return object, consisting of NaNs, of the right shape."""
    if typ == "vector":
        return np.nan * np.ones((size, 1))
    elif typ == "matrix":
        return np.nan * np.ones((size, size))
    raise pybamm.ShapeError(f"Expected 'vector' or 'matrix', got {typ!r}")


def evaluate_for_shape_using_domain(
    domains: Mapping[str, Sequence[str]] | Sequence[str] | str,
    typ: Literal["vector", "matrix"] = "vector",
) -> npt.NDArray[np.float64]:
    """
    Return a vector of the appropriate shape, based on the domains.
    Domain 'sizes' can clash, but are unlikely to, and won't cause failures if they do.
    """
    if isinstance(domains, Mapping):
        _domain_sizes = int(np.prod([domain_size(dom) for dom in domains.values()]))
    else:
        _domain_sizes = domain_size(domains)
    return create_object_of_size(_domain_sizes, typ)


def is_constant(symbol: Symbol) -> bool:
    if isinstance(symbol, Symbol):
        return symbol.is_constant()
    return isinstance(symbol, numbers.Number)


def is_scalar_x(expr: Symbol, x: int) -> bool:
    """
    Utility function to test if an expression evaluates to a constant scalar value
    """
    if is_constant(expr):
        result = expr.evaluate_ignoring_errors(t=None)
        return isinstance(result, numbers.Number) and result == x
    else:
        return False


def is_scalar_zero(expr: Symbol) -> bool:
    """
    Utility function to test if an expression evaluates to a constant scalar zero
    """
    return is_scalar_x(expr, 0)


def is_scalar_one(expr: Symbol) -> bool:
    """
    Utility function to test if an expression evaluates to a constant scalar one
    """
    return is_scalar_x(expr, 1)


def is_scalar_minus_one(expr: Symbol) -> bool:
    """
    Utility function to test if an expression evaluates to a constant scalar minus one
    """
    return is_scalar_x(expr, -1)


def is_matrix_x(expr: Symbol, x: int) -> bool:
    """
    Utility function to test if an expression evaluates to a constant matrix value
    """
    if isinstance(expr, pybamm.Broadcast):
        return is_scalar_x(expr.child, x) or is_matrix_x(expr.child, x)

    if is_constant(expr):
        result = expr.evaluate_ignoring_errors(t=None)
        return bool(
            (
                is_sparse(result)
                and (
                    (x == 0 and np.prod(len(result.__dict__["data"])) == 0)
                    or (
                        len(result.__dict__["data"]) == np.prod(result.shape)
                        and np.all(result.__dict__["data"] == x)
                    )
                )
            )
            or (isinstance(result, np.ndarray) and np.all(result == x))
        )
    else:
        return False


def is_matrix_zero(expr: Symbol) -> bool:
    """
    Utility function to test if an expression evaluates to a constant matrix zero
    """
    return is_matrix_x(expr, 0)


def is_matrix_one(expr: Symbol) -> bool:
    """
    Utility function to test if an expression evaluates to a constant matrix one
    """
    return is_matrix_x(expr, 1)


def is_matrix_minus_one(expr: Symbol) -> bool:
    """
    Utility function to test if an expression evaluates to a constant matrix minus one
    """
    return is_matrix_x(expr, -1)


def simplify_if_constant(symbol: pybamm.Symbol) -> pybamm.Symbol:
    """
    Utility function to simplify an expression tree if it evaluates to a constant
    scalar, vector or matrix. Also handles TensorField by simplifying each component.
    """
    # Handle TensorField by simplifying each component
    if isinstance(symbol, pybamm.TensorField):
        simplified_children = [
            simplify_if_constant(child) for child in symbol._children
        ]
        # Check if any simplification occurred
        if any(
            s is not c
            for s, c in zip(simplified_children, symbol._children, strict=True)
        ):
            return symbol.create_copy(new_children=simplified_children)
        return symbol

    if symbol.is_constant():
        result = symbol.evaluate_ignoring_errors()
        if result is not None:
            if (
                isinstance(result, numbers.Number)
                or (isinstance(result, np.ndarray) and result.ndim == 0)
                or isinstance(result, np.bool_)
            ):
                # type-narrow for Scalar
                new_result = cast(float, result)
                return pybamm.Scalar(new_result)
            elif isinstance(result, np.ndarray) or is_sparse(result):
                if result.ndim == 1 or result.shape[1] == 1:
                    return pybamm.Vector(result, domains=symbol._domains)
                else:
                    # Turn matrix of zeros into sparse matrix
                    if isinstance(result, np.ndarray) and np.all(result == 0):
                        result = csr_matrix(result)
                    return pybamm.Matrix(result, domains=symbol._domains)

    return symbol


# attributes stored under a different slot name before symbols were slotted
_RENAMED_PICKLED_FIELDS = {
    "mesh": "_mesh",
    "secondary_mesh": "_secondary_mesh",
    "tertiary_mesh": "_tertiary_mesh",
    "bounds": "_bounds",
}


def _upgrade_pickled_state(cls: type, state: dict[str, Any]) -> dict[str, Any]:
    """Convert the ``__dict__`` of a symbol pickled before symbols were slotted
    into the current slot state of ``cls``."""
    leaf_fields, state_fields, _ = pybamm.expression_tree.tree_util.layout(cls)
    slots = {*leaf_fields, *state_fields}
    state = {
        _RENAMED_PICKLED_FIELDS.get(key, key): value for key, value in state.items()
    }
    upgraded = dict.fromkeys(slots)
    upgraded.update((key, value) for key, value in state.items() if key in slots)
    upgraded["_domains"] = Symbol._normalise_domains(state["_domains"])
    if upgraded.get("_raw_print_name") is None:
        upgraded["_raw_print_name"] = state.get("_print_name")
    return upgraded


class Symbol:
    """
    Base node class for the expression tree.

    Every equation is a tree of symbols. The leaves hold values or unknowns, such
    as :class:`pybamm.Scalar`, :class:`pybamm.Parameter`, :class:`pybamm.Variable`
    and :class:`pybamm.StateVector`, and every other node is an operator or a
    function acting on its :attr:`children`. A tree is symbolic: it is only turned
    into numbers by :meth:`evaluate`.

    Trees are built by combining symbols with Python operators, each of which
    returns a new symbol:

    - ``+``, ``-``, ``*``, ``/``, ``**``, ``%``, ``@`` (matrix multiplication),
      unary ``-`` and ``abs`` give the matching arithmetic node. Numbers on either
      side are converted to :class:`pybamm.Scalar`, except for ``%``, which needs
      the symbol on the left.
    - ``<``, ``<=``, ``>`` and ``>=`` give a Heaviside step function, which is 1
      where the comparison holds and 0 elsewhere.
    - Comparisons and ``abs`` are exact by default. If
      ``pybamm.settings.heaviside_smoothing`` or ``pybamm.settings.abs_smoothing``
      is set to a number, they return a smooth approximation instead.
    - ``==`` is not symbolic: it returns True if the two trees are the same.

    A symbol has no truth value, so it cannot be used in ``if``, ``and``, ``or``,
    ``max`` or ``min``. Use :func:`pybamm.maximum` and :func:`pybamm.minimum`
    instead.

    The `expression tree notebook
    <https://github.com/pybamm-team/PyBaMM/blob/main/docs/source/examples/notebooks/expression_tree/expression-tree.ipynb>`_
    gives a longer introduction.

    Parameters
    ----------

    name : str
        name for the node
    children : iterable :class:`Symbol`, optional
        children to attach to this node, default to an empty list
    domain : iterable of str, or str
        list of domains over which the node is valid (empty list indicates the symbol
        is valid over all domains)
    auxiliary_domains : dict of str
        dictionary of auxiliary domains over which the node is valid (empty dictionary
        indicates no auxiliary domains). Keys can be "secondary", "tertiary" or
        "quaternary". The symbol is broadcast over its auxiliary domains.
        For example, a symbol might have domain "negative particle", secondary domain
        "separator" and tertiary domain "current collector" (`domain="negative
        particle", auxiliary_domains={"secondary": "separator", "tertiary": "current
        collector"}`).
    domains : dict
        A dictionary equivalent to {'primary': domain, auxiliary_domains}. Either
        'domain' and 'auxiliary_domains', or just 'domains', should be provided
        (not both). In future, the 'domain' and 'auxiliary_domains' arguments may be
        deprecated.

    Examples
    --------
    >>> y = pybamm.StateVector(slice(0, 1))
    >>> expression = 4 * y + 1
    >>> print(expression)
    1.0 + 4.0 * y[0:1]
    >>> type(expression).__name__
    'Addition'
    >>> [type(child).__name__ for child in expression.children]
    ['Scalar', 'Multiplication']
    >>> expression.evaluate(y=np.array([2.0]))
    array([[9.]])
    >>> expression == 4 * y + 1
    True
    """

    __slots__ = (
        "_cached_is_constant",
        "_cached_shape",
        "_cached_size",
        "_children",
        "_domains",
        "_edges_direction",
        "_id",
        "_mesh",
        "_name",
        "_print_name",
        "_raw_print_name",
        "_saved_evaluate_for_shape",
        "_saved_evaluates_on_edges",
        "_secondary_mesh",
        "_tertiary_mesh",
    )

    def __init__(
        self,
        name: str,
        children: Sequence[Symbol] | None = None,
        domain: DomainType = None,
        auxiliary_domains: AuxiliaryDomainType = None,
        domains: DomainsType = None,
    ) -> None:
        super().__init__()
        # The id is computed lazily, once, on first use
        self._id: int | None = None
        self._cached_shape: tuple[int, ...] | None = None
        self._cached_size: int | None = None
        self._saved_evaluate_for_shape: ChildValue | None = None
        self._cached_is_constant: bool | None = None
        self._saved_evaluates_on_edges: dict[str, bool | str] | None = None
        # pinned by 2D finite volumes for single-direction edge evaluations
        self._edges_direction: bool | str | None = None
        self._print_name: str | None = None
        self._raw_print_name: str | None = None
        # meshes are attached by the discretisation for the processed variables
        self._mesh: pybamm.SubMesh | None = None
        self._secondary_mesh: pybamm.SubMesh | None = None
        self._tertiary_mesh: pybamm.SubMesh | None = None

        if not isinstance(name, str):
            raise TypeError(f"{name} must be of type str")
        self._name: str = name

        if children is None:
            children = []

        self._children: SymbolChildren = (
            children if type(children) is SymbolChildren else SymbolChildren(children)
        )

        self._domains: Domains = self._normalise_domains(
            self._read_domain_or_domains(domain, auxiliary_domains, domains)
        )

        # Test shape on everything but nodes that contain the base Symbol class or
        # the base BinaryOperator class
        if pybamm.settings.debug_mode is True and not any(
            isinstance(x, (Symbol | pybamm.BinaryOperator)) for x in self.pre_order()
        ):
            self.test_shape()

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """
        Reconstructs a Symbol instance during deserialisation of a JSON file.

        Parameters
        ----------
        snippet: dict
            Contains the information needed to reconstruct a specific instance.
            At minimum, should contain "name", "children" and "domains".
        """

        return cls(
            snippet["name"], children=snippet["children"], domains=snippet["domains"]
        )

    @property
    def children(self) -> SymbolChildren:
        """The children of this node, as an immutable list."""
        return self._children

    # Slots (besides ``_children``) holding symbols this node depends on: a symbol,
    # ``None``, or a list/tuple of symbols. Subclasses extend this.
    _leaf_fields: tuple[str, ...] = ()
    # Static slots that are stored but do not define identity (e.g. callables,
    # raw arrays whose string form is hashed instead). Subclasses extend this.
    _id_excluded_fields: tuple[str, ...] = ()
    # The fix every Rust conversion error suggests
    _RUST_FALLBACK_HINT: str = (
        "Use a CasADi-backed model (set `model.convert_to_format = 'casadi'`) instead."
    )

    @property
    def leaves(self) -> Sequence[Symbol]:
        """The symbols this node directly depends on: children first, then the
        other symbol-valued fields (e.g. a variable's scale and bounds)."""
        return pybamm.expression_tree.tree_util.leaves_of(self)

    @property
    def name(self) -> str:
        """name of the node."""
        return self._name

    @property
    def domains(self) -> ReadOnlyDomains:
        """A read-only copy of the domains of this node."""
        return ReadOnlyDomains(self._domains)

    @staticmethod
    def _normalise_domains(domains: Mapping[str, Any]) -> Domains:
        """Validate a domains dict, fill in the missing levels and intern it. Each
        distinct input is validated once."""
        if type(domains) is Domains:
            if domains._interned:
                return domains
            domains = dict(domains)
        try:
            raw_key = tuple(
                (level, (names,) if isinstance(names, str) else tuple(names))
                for level, names in domains.items()
            )
        except TypeError:
            raw_key = None  # not hashable input; validate without caching
        if raw_key is not None:
            cached = _VALIDATED_DOMAINS.get(raw_key)
            if cached is not None:
                return cached
        validated = Symbol._validate_domains(domains)
        if raw_key is not None:
            _VALIDATED_DOMAINS[raw_key] = validated
        return validated

    @staticmethod
    def _validate_domains(domains: Mapping[str, Any]) -> Domains:
        # Turn dictionary into appropriate form
        if domains == {"primary": []}:
            return _EMPTY_DOMAINS

        # Set default domains
        domains = {**_EMPTY_DOMAINS, **domains}

        # Check domains don't clash
        for level, dom in domains.items():
            if level not in DOMAIN_LEVELS:
                raise pybamm.DomainError(
                    f"Domain keys must be one of '{DOMAIN_LEVELS}'"
                )
            # tuples (e.g. slices of a symbol's domain) compare unequal to lists
            domains[level] = _domain_list(dom)

        values = [tuple(val) for val in domains.values() if val != []]
        if len(set(values)) != len(values):
            raise pybamm.DomainError("All domains must be different")

        for i, level in enumerate(DOMAIN_LEVELS[:-1]):
            if domains[level] == []:
                if domains[DOMAIN_LEVELS[i + 1]] != []:
                    raise pybamm.DomainError("Domain levels must be filled in order")
                # don't test further if we have already found a missing domain
                break

        return _intern_domains(domains)

    @property
    def domain(self) -> DomainNames:
        """
        list of applicable domains.

        Returns
        -------
            iterable of str
        """
        return self._domains["primary"]

    @domain.setter
    def domain(self, domain: DomainType) -> None:
        raise NotImplementedError(
            "Cannot set domain directly, use domains={'primary': domain} instead"
        )

    @property
    def secondary_domain(self) -> DomainNames:
        """Helper function to get the secondary domain of a symbol."""
        return self._domains["secondary"]

    @property
    def tertiary_domain(self) -> DomainNames:
        """Helper function to get the tertiary domain of a symbol."""
        return self._domains["tertiary"]

    @property
    def quaternary_domain(self) -> DomainNames:
        """Helper function to get the quaternary domain of a symbol."""
        return self._domains["quaternary"]

    @property
    def mesh(self) -> pybamm.SubMesh | None:
        """Mesh of the primary domain, attached by the discretisation (else None)."""
        return self._mesh

    @property
    def secondary_mesh(self) -> pybamm.SubMesh | None:
        """Mesh of the secondary domain, attached by the discretisation."""
        return self._secondary_mesh

    @property
    def tertiary_mesh(self) -> pybamm.SubMesh | None:
        """Mesh of the tertiary domain, attached by the discretisation."""
        return self._tertiary_mesh

    def _replace(self, **changes: Any) -> Self:
        """
        Build a new symbol of the same class from this symbol's state with some
        fields changed, via the same state protocol pickling uses. The result has
        no id yet; ``self`` is untouched.
        """
        tree_util = pybamm.expression_tree.tree_util
        leaves, treedef = tree_util.tree_flatten(self)
        treedef.state.update(changes)
        return cast(Self, tree_util.tree_unflatten(treedef, leaves))

    def with_domains(
        self, domains: Symbol | Mapping[str, Sequence[str] | str] | Domains
    ) -> Self:
        """
        Return a copy of this symbol carrying the validated domains.

        Parameters
        ----------
        domains : :class:`pybamm.Symbol` or dict
            A symbol whose domains to copy, or a full domains dictionary.

        Returns
        -------
        :class:`pybamm.Symbol`
            ``self`` if the domains already match, otherwise a shallow copy sharing
            this symbol's children.
        """
        if isinstance(domains, Symbol):
            domains = domains._domains
        else:
            domains = self._normalise_domains(domains)
        if self._domains is domains:
            return self
        return self._replace(_domains=domains)

    def without_domains(self) -> Self:
        """Return a copy of this symbol with all domains cleared."""
        return self.with_domains(_EMPTY_DOMAINS)

    def with_mesh(
        self,
        mesh: pybamm.SubMesh | None,
        secondary_mesh: pybamm.SubMesh | None = None,
        tertiary_mesh: pybamm.SubMesh | None = None,
    ) -> Self:
        """
        Return a copy carrying the given submeshes, readable as ``mesh``,
        ``secondary_mesh`` and ``tertiary_mesh``.
        """
        return self._replace(
            _mesh=mesh, _secondary_mesh=secondary_mesh, _tertiary_mesh=tertiary_mesh
        )

    def with_meshes(
        self,
        mesh: pybamm.Mesh,
        domains: Mapping[str, Sequence[str]] | Domains | None = None,
    ) -> Self:
        """
        Return a copy carrying the meshes of ``domains`` (default: own domains),
        readable as ``mesh``, ``secondary_mesh`` and ``tertiary_mesh``.
        ``self`` is returned unchanged if there is nothing to attach.
        """
        domains = self._domains if domains is None else domains
        meshes = {
            attr: mesh[domain]
            for attr, domain in (
                ("_mesh", domains["primary"]),
                ("_secondary_mesh", domains["secondary"]),
                ("_tertiary_mesh", domains["tertiary"]),
            )
            if domain
        }
        if not meshes:
            return self
        return self._replace(**meshes)

    def get_children_domains(self, children: Sequence[Symbol]) -> dict[str, Any]:
        """Combine domains from children, at all levels."""
        domains = self._combine_children_domains(children)
        return ReadOnlyDomains(domains) if type(domains) is Domains else domains

    def _combine_children_domains(
        self, children: Sequence[Symbol]
    ) -> Domains | dict[str, Any]:
        """:meth:`get_children_domains`, returning the interned domains as-is."""
        # fast path: every child with a domain shares the same (interned) domains
        shared = None
        for child in children:
            child_domains = child._domains
            if child_domains is _EMPTY_DOMAINS:
                continue
            if shared is None:
                shared = child_domains
            elif child_domains is not shared:
                shared = False
                break
        if shared is None:
            return _EMPTY_DOMAINS
        if shared is not False:
            return shared
        domains: dict[str, Any] = {}
        for child in children:
            for level in child._domains:
                if child._domains[level] == []:
                    pass
                elif (
                    level not in domains
                    or domains[level] == []
                    or child._domains[level] == domains[level]
                ):
                    domains[level] = child._domains[level]
                else:
                    raise pybamm.DomainError(
                        "children must have same or empty domains, "
                        f"not {domains[level]} and {child._domains[level]}"
                    )

        return domains

    def read_domain_or_domains(
        self,
        domain: DomainType,
        auxiliary_domains: AuxiliaryDomainType,
        domains: DomainsType,
    ) -> Mapping[str, Any]:
        """Combine ``domain`` and ``auxiliary_domains``, or check ``domains``."""
        result = self._read_domain_or_domains(domain, auxiliary_domains, domains)
        return ReadOnlyDomains(result) if type(result) is Domains else result

    def _read_domain_or_domains(
        self,
        domain: DomainType,
        auxiliary_domains: AuxiliaryDomainType,
        domains: DomainsType,
    ) -> Mapping[str, Any]:
        """:meth:`read_domain_or_domains`, returning the interned domains as-is."""
        if domains is None:
            if domain is None and not auxiliary_domains:
                return _EMPTY_DOMAINS
            if isinstance(domain, str):
                domain = [domain]
            elif domain is None:
                domain = []
            auxiliary_domains = auxiliary_domains or {}

            domains = {"primary": domain, **auxiliary_domains}
        else:
            if domain is not None:
                raise ValueError("Only one of 'domain' or 'domains' should be provided")
            if auxiliary_domains is not None:
                raise ValueError(
                    "Only one of 'auxiliary_domains' or 'domains' should be provided"
                )
        return domains

    @property
    def id(self) -> int:
        """
        The identity of the symbol (e.g. for identifying y_slices).

        Computed lazily from the class, static fields and leaves. Deprecated
        in-place updates invalidate cached identities, including ancestor IDs.
        """
        symbol_id = self._id
        if symbol_id is None:
            symbol_id = self._id = self._compute_id()
        return symbol_id

    def _compute_id(self) -> int:
        """The hash of :func:`pybamm.expression_tree.tree_util.identity_key`: class,
        identity-bearing static fields and leaf ids. Not overridable."""
        tree_util = pybamm.expression_tree.tree_util
        leaves = tree_util.leaves_of(self)
        stack: list[tuple[Symbol, Sequence[Symbol], Iterator[Symbol]]] = [
            (self, leaves, iter(leaves))
        ]
        while stack:
            node, leaves, remaining = stack[-1]
            for leaf in remaining:
                if leaf._id is None:
                    child_leaves = tree_util.leaves_of(leaf)
                    stack.append((leaf, child_leaves, iter(child_leaves)))
                    break
            else:
                node._id = hash(
                    tree_util.identity_key(node, [leaf.id for leaf in leaves])
                )
                stack.pop()
        # self is the stack's last node, so the loop has just set its id
        return cast(int, self._id)

    @property
    def scale(self) -> Symbol:
        """The scale of the symbol; only variables store one."""
        # Custom subclasses may store this slot without overriding the property
        try:
            return self.__getattribute__("_scale")
        except AttributeError:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute 'scale'"
            ) from None

    @property
    def reference(self) -> Symbol:
        """The reference value of the symbol; only variables store one."""
        # Custom subclasses may store this slot without overriding the property
        try:
            return self.__getattribute__("_reference")
        except AttributeError:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute 'reference'"
            ) from None

    def __eq__(self, other: object) -> bool:
        return isinstance(other, self.__class__) and self.id == other.id

    __hash__ = id.fget

    def __getstate__(self) -> dict[str, Any]:
        leaf_fields, state_fields, _ = pybamm.expression_tree.tree_util.layout(
            type(self)
        )
        state: dict[str, Any] = {}
        for slot in (*leaf_fields, *state_fields):
            try:
                state[slot] = getattr(self, slot)
            except AttributeError:
                pass
        instance_dict = getattr(self, "__dict__", None)
        if instance_dict:
            state.update(instance_dict)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        if "_orphans" in state:  # pickled before symbols were slotted
            state = _upgrade_pickled_state(type(self), state)
        # string hashes are randomised per process, so a pickled id is stale here
        for key, value in state.items():
            object.__setattr__(self, key, value)
        for slot in pybamm.expression_tree.tree_util._TRANSIENT_SLOTS:
            object.__setattr__(self, slot, None)
        children = state.get("_children")
        if children is not None and type(children) is not SymbolChildren:
            # pickled when children were stored as plain lists
            object.__setattr__(self, "_children", SymbolChildren(children))

    orphans = children

    def render(self) -> None:  # pragma: no cover
        """
        Print out a visual representation of the tree (this node and its children)
        """
        anytree = import_optional_dependency("anytree")
        for pre, _, node in anytree.RenderTree(self):
            if isinstance(node, pybamm.Scalar) and node.name != str(node.value):
                print(f"{pre}{node.name} = {node.value}")
            else:
                print(f"{pre}{node.name}")

    def visualise(self, filename: str) -> None:
        """
        Produces a .png file of the tree (this node and its children) with the
        name filename

        Parameters
        ----------

        filename : str
            filename to output, must end in ".png"
        """

        DotExporter = import_optional_dependency("anytree.exporter", "DotExporter")
        # check that filename ends in .png.
        if filename[-4:] != ".png":
            raise ValueError("filename should end in .png")

        new_node, _counter = self.relabel_tree(self, 0)

        def node_label(node: Any) -> str:
            return f'label="{node.label}"'

        try:
            DotExporter(new_node, nodeattrfunc=node_label).to_picture(filename)
        except FileNotFoundError:  # pragma: no cover
            # raise error but only through logger so that test passes
            pybamm.logger.error("Please install graphviz>=2.42.2 to use dot exporter")

    def relabel_tree(self, symbol: Symbol, counter: int) -> tuple[Any, int]:
        """
        Finds all children of a symbol and assigns them a new id so that they can be
        visualised properly using the graphviz output
        """
        anytree = import_optional_dependency("anytree")
        name = symbol.name
        if name == "div":
            name = "&nabla;&sdot;"
        elif name == "grad":
            name = "&nabla;"
        elif name == "/":
            name = "&divide;"
        elif name == "*":
            name = "&times;"
        elif name == "-":
            name = "&minus;"
        elif name == "+":
            name = "&#43;"
        elif name == "**":
            name = "^"

        new_node = anytree.Node(str(counter), label=name)
        counter += 1

        new_children = []
        for child in symbol._children:
            new_child, counter = self.relabel_tree(child, counter)
            new_children.append(new_child)
        new_node.children = new_children

        return new_node, counter

    def pre_order(self, unique: bool = False) -> Iterator[Symbol]:
        """
        returns an iterable that steps through the tree in pre-order fashion.

        Parameters
        ----------
        unique : bool, optional
            Whether to yield each node object once, skipping its repeat occurrences
            and their subtrees (default False). Nodes come in the order of their
            first occurrence.

        Examples
        --------

        >>> a = pybamm.Symbol('a')
        >>> b = pybamm.Symbol('b')
        >>> for node in (a*b).pre_order():
        ...     print(node.name)
        *
        a
        b
        """
        stack = [self]
        seen: set[int] = set()
        while stack:
            node = stack.pop()
            if unique:
                # By identity: a repeated object's subtree has already been yielded
                if id(node) in seen:
                    continue
                seen.add(id(node))
            yield node
            stack.extend(reversed(node._children))

    def post_order(
        self, filter: Callable[[Symbol], bool] | None = None
    ) -> Iterator[Symbol]:
        """
        returns an iterable that steps through the tree in post-order fashion.
        """
        anytree = import_optional_dependency("anytree")
        return anytree.PostOrderIter(self, filter_=filter)

    def __str__(self) -> str:
        """return a string representation of the node and its children."""
        return self._name

    def __repr__(self) -> str:
        """returns the string `__class__(id, name, children, domain)`"""
        return f"{self.__class__.__name__!s}({hex(self.id)}, {self._name!s}, children={[str(child) for child in self._children]!s}, domains={ ({k: v for k, v in self._domains.items() if v})!s})"

    def __add__(self, other: ChildSymbol) -> Symbol:
        """return an :class:`Addition` object."""
        return pybamm.add(self, other)

    def __radd__(self, other: ChildSymbol) -> Symbol:
        """return an :class:`Addition` object."""
        return pybamm.add(other, self)

    def __sub__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`Subtraction` object."""
        return pybamm.subtract(self, other)

    def __rsub__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`Subtraction` object."""
        return pybamm.subtract(other, self)

    def __mul__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`Multiplication` object."""
        return pybamm.multiply(self, other)

    def __rmul__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`Multiplication` object."""
        return pybamm.multiply(other, self)

    def __matmul__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`MatrixMultiplication` object."""
        return pybamm.matmul(self, other)

    def __rmatmul__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`MatrixMultiplication` object."""
        return pybamm.matmul(other, self)

    def __truediv__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`Division` object."""
        return pybamm.divide(self, other)

    def __rtruediv__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`Division` object."""
        return pybamm.divide(other, self)

    def __pow__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`Power` object."""
        return pybamm.simplified_power(self, other)

    def __rpow__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`Power` object."""
        return pybamm.simplified_power(other, self)

    def __lt__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`NotEqualHeaviside` object, or a smooth approximation."""
        return pybamm.expression_tree.binary_operators._heaviside(self, other, False)

    def __le__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`EqualHeaviside` object, or a smooth approximation."""
        return pybamm.expression_tree.binary_operators._heaviside(self, other, True)

    def __gt__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`NotEqualHeaviside` object, or a smooth approximation."""
        return pybamm.expression_tree.binary_operators._heaviside(other, self, False)

    def __ge__(self, other: ChildSymbol) -> Symbol:
        """return a :class:`EqualHeaviside` object, or a smooth approximation."""
        return pybamm.expression_tree.binary_operators._heaviside(other, self, True)

    def __neg__(self) -> Symbol:
        """return a :class:`Negate` object."""
        if isinstance(self, pybamm.Negate):
            # Double negative is a positive
            return self.orphans[0]
        elif isinstance(self, pybamm.Broadcast):
            # Move negation inside the broadcast
            # Apply recursively
            return self.create_copy([-self.orphans[0]])
        elif isinstance(self, pybamm.Subtraction):
            # negation flips the subtraction
            return self.right - self.left
        elif isinstance(self, pybamm.Concatenation) and all(
            child.is_constant() for child in self._children
        ):
            return pybamm.concatenation(*[-child for child in self.orphans])
        else:
            return pybamm.simplify_if_constant(pybamm.Negate(self))

    def __abs__(self) -> Symbol:
        """return an :class:`AbsoluteValue` object, or a smooth approximation."""
        if isinstance(self, pybamm.AbsoluteValue):
            # No need to apply abs a second time
            return self
        elif isinstance(self, pybamm.Broadcast):
            # Move absolute value inside the broadcast
            # Apply recursively
            abs_self_not_broad = abs(self.orphans[0])
            return self.create_copy([abs_self_not_broad])
        else:
            k = pybamm.settings.abs_smoothing
            # Return exact approximation if that is the setting or the outcome is a
            # constant (i.e. no need for smoothing)
            if k == "exact" or is_constant(self):
                out = pybamm.AbsoluteValue(self)
            else:
                out = pybamm.smooth_absolute_value(self, k)
            return pybamm.simplify_if_constant(out)

    def __mod__(self, other: ChildSymbol) -> Symbol:
        """return an :class:`Modulo` object, truncating toward zero like C's ``fmod``."""
        return pybamm.simplify_if_constant(pybamm.Modulo(self, other))

    def __bool__(self) -> bool:
        raise NotImplementedError(
            "Boolean operator not defined for Symbols. You might be seeing this message because you are trying to "
            "specify an if statement based on the value of a symbol, e.g."
            "\nif x < 0:\n"
            "\ty = 1\n"
            "else:\n"
            "\ty = 2\n"
            "In this case, use heaviside functions instead:"
            "\ny = 1 * (x < 0) + 2 * (x >= 0)"
        )

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> Symbol | bool:
        """
        If a numpy ufunc is applied to a symbol, call the corresponding pybamm function
        instead.
        """
        # NumPy wraps a scalar on the left of == or != in a zero-dimensional array.
        if method == "__call__" and not kwargs and ufunc in (np.equal, np.not_equal):
            left, right = inputs
            other = right if left is self else left
            if isinstance(other, np.ndarray) and other.ndim == 0:
                other = other.item()
            if isinstance(other, numbers.Number):
                return self == other if ufunc is np.equal else self != other
        return getattr(pybamm, ufunc.__name__)(*inputs, **kwargs)

    def diff(self, variable: Symbol) -> Symbol:
        """
        Differentiate a symbol with respect to a variable. For any symbol that can be
        differentiated, return `1` if differentiating with respect to yourself,
        `self._diff(variable)` if `variable` is in the expression tree of the symbol,
        and zero otherwise.

        Parameters
        ----------
        variable : :class:`pybamm.Symbol`
            The variable with respect to which to differentiate
        """
        if variable == self:
            return pybamm.Scalar(1)
        elif any(variable == x for x in self.pre_order()) or (
            variable == pybamm.t
            and self.has_symbol_of_classes(
                (pybamm.VariableBase, pybamm.StateVectorBase, pybamm.CoupledVariable)
            )
        ):
            return self._diff(variable)
        else:
            return pybamm.Scalar(0)

    def _diff(self, variable: Symbol) -> Symbol:
        """
        Default behaviour for differentiation, overriden by Binary and Unary Operators
        """
        raise NotImplementedError

    def jac(
        self,
        variable: pybamm.Symbol,
        known_jacs: dict[pybamm.Symbol, pybamm.Symbol] | None = None,
        clear_domain: bool = True,
    ) -> Symbol:
        """
        Differentiate a symbol with respect to a (slice of) a StateVector
        or StateVectorDot.
        See :class:`pybamm.Jacobian`.
        """
        jac = pybamm.Jacobian(known_jacs, clear_domain=clear_domain)
        if not isinstance(variable, pybamm.StateVector | pybamm.StateVectorDot):
            raise TypeError(
                "Jacobian can only be taken with respect to a 'StateVector' "
                f"or 'StateVectorDot', but {variable} is a {type(variable)}"
            )
        return jac.jac(self, variable)

    def _jac(self, variable: Symbol) -> Symbol:
        """
        Default behaviour for jacobian, will raise a ``NotImplementedError``
        if this member function has not been defined for the node.
        """
        raise NotImplementedError

    def _base_evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict[str, Any] | str | None = None,
    ) -> ChildValue:
        """
        evaluate expression tree.

        will raise a ``NotImplementedError`` if this member function has not
        been defined for the node. For example, :class:`Scalar` returns its
        scalar value, but :class:`Variable` will raise ``NotImplementedError``

        Parameters
        ----------

        t : float or numeric type, optional
            time at which to evaluate (default None)

        y : numpy.array, optional
            array with state values to evaluate when solving (default None)

        y_dot : numpy.array, optional
            array with time derivatives of state values to evaluate when solving
            (default None)
        """
        raise NotImplementedError(
            "method self.evaluate() not implemented for symbol "
            f"{self!s} of type {type(self)}"
        )

    def evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict[str, Any] | str | None = None,
    ) -> ChildValue:
        """Evaluate expression tree (wrapper to allow using dict of known values).

        Parameters
        ----------
        t : float or numeric type, optional
            time at which to evaluate (default None)
        y : numpy.array, optional
            array with state values to evaluate when solving (default None)
        y_dot : numpy.array, optional
            array with time derivatives of state values to evaluate when solving
            (default None)
        inputs : dict, optional
            dictionary of inputs to use when solving (default None)

        Returns
        -------
        number or array
            the node evaluated at (t,y)
        """
        return self._base_evaluate(t, y, y_dot, inputs)

    def evaluate_for_shape(self) -> ChildValue:
        """
        Evaluate expression tree to find its shape.

        For symbols that cannot be evaluated directly (e.g. `Variable` or `Parameter`),
        a vector of the appropriate shape is returned instead, using the symbol's
        domain. See :meth:`pybamm.Symbol.evaluate()`
        """
        if self._saved_evaluate_for_shape is None:
            self._saved_evaluate_for_shape = self._evaluate_for_shape()
        return self._saved_evaluate_for_shape

    def _evaluate_for_shape(self) -> ChildValue:
        """See :meth:`Symbol.evaluate_for_shape`"""
        return self.evaluate()

    def is_constant(self) -> bool:
        """
        returns true if evaluating the expression is not dependent on `t` or `y`
        or `inputs`

        See Also
        --------
        evaluate : evaluate the expression
        """
        # Default behaviour is False
        return False

    def evaluate_ignoring_errors(self, t: float | None = 0) -> ChildValue | None:
        """
        Evaluates the expression. If a node exists in the tree that cannot be evaluated
        as a scalar or vector (e.g. Time, Parameter, Variable, StateVector), then None
        is returned. If there is an InputParameter in the tree then a 1 is returned.
        Otherwise the result of the evaluation is given.

        See Also
        --------
        evaluate : evaluate the expression
        """
        try:
            result = self.evaluate(t=t, inputs="shape test")
        except NotImplementedError:
            # return None if NotImplementedError is raised
            # (there is a e.g. Parameter, Variable, ... in the tree)
            return None
        except TypeError as error:
            # return None if specific TypeError is raised
            # (there is a e.g. StateVector in the tree)
            if error.args[0] in [
                "StateVector cannot evaluate input 'y=None'",
                "StateVectorDot cannot evaluate input 'y_dot=None'",
            ]:
                return None
            else:  # pragma: no cover
                raise
        except ValueError as error:
            # return None if specific ValueError is raised
            # (there is a e.g. Time in the tree)
            if error.args[0] == "t must be provided":
                return None
            raise pybamm.ShapeError(
                f"Cannot find shape (original error: {error})"
            ) from error  # pragma: no cover
        return result

    def evaluates_to_number(self) -> bool:
        """
        Returns True if evaluating the expression returns a number.
        Returns False otherwise, including if NotImplementedError or TyperError
        is raised.
        !Not to be confused with isinstance(self, pybamm.Scalar)!

        See Also
        --------
        evaluate : evaluate the expression
        """
        return self.shape_for_testing == ()

    def evaluates_to_constant_number(self) -> bool:
        return self.evaluates_to_number() and self.is_constant()

    def evaluates_on_edges(self, dimension: str) -> bool | str:
        """
        Returns True if a symbol evaluates on an edge, i.e. symbol contains a gradient
        operator, but not a divergence operator, and is not an IndefiniteIntegral.
        Caches the solution for faster results. If the symbol is a component of a
        vector field, returns a string indicating the direction that it evaluates on
        edges.

        Parameters
        ----------
        dimension : str
            The dimension (primary, secondary, etc) in which to query evaluation on
            edges

        Returns
        -------
        bool
            Whether the symbol evaluates on edges (in the finite volume discretisation
            sense)
        """
        if dimension == "primary" and self._edges_direction is not None:
            return self._edges_direction
        memo: dict[str, bool | str] | None = self._saved_evaluates_on_edges
        if memo is None:
            memo = {}
            self._saved_evaluates_on_edges = memo
        if dimension not in memo:
            memo[dimension] = self._evaluates_on_edges(dimension)
        return memo[dimension]

    def _evaluates_on_edges(self, dimension: str) -> bool | str:
        # Default behaviour: return False
        return False

    def has_symbol_of_classes(
        self, symbol_classes: tuple[type[Symbol], ...] | type[Symbol]
    ) -> bool:
        """
        Returns True if equation has a term of the class(es) `symbol_class`.

        Parameters
        ----------
        symbol_classes : pybamm class or iterable of classes
            The classes to test the symbol against
        """
        return any(
            isinstance(node, symbol_classes) for node in self.pre_order(unique=True)
        )

    def to_casadi(
        self,
        t: casadi.MX | float | None = None,
        y: casadi.MX | None = None,
        y_dot: casadi.MX | None = None,
        inputs: dict[str, Any] | None = None,
        casadi_symbols: dict[Symbol, casadi.MX] | None = None,
    ) -> casadi.MX:
        """
        Convert the expression tree to a CasADi expression tree.

        Parameters
        ----------
        t : :class:`casadi.MX`, optional
            A casadi symbol representing time
        y : :class:`casadi.MX`, optional
            A casadi symbol representing state vectors
        y_dot : :class:`casadi.MX`, optional
            A casadi symbol representing time derivatives of state vectors
        inputs : dict, optional
            A dictionary of casadi symbols representing parameters
        casadi_symbols : dict, optional
            An optional shared cache mapping Symbol objects to their already-converted
            casadi expressions. When converting multiple related expressions over the
            same (t, y, y_dot, inputs), pass a single ``{}`` created by the caller so
            that shared subgraph nodes are only converted once. The cache is never
            stored on the symbol itself — its lifetime is controlled by the caller.

        Returns
        -------
        :class:`casadi.MX`
        """
        if casadi_symbols is None:
            pybamm.citations.register("Andersson2019")
            casadi_symbols = {}
        elif not isinstance(casadi_symbols, dict):
            raise TypeError(
                f"casadi_symbols must be a dict, got {type(casadi_symbols)}"
            )

        if inputs is None:
            inputs = {}
        elif not isinstance(inputs, dict):
            raise TypeError(f"inputs must be a dict, got {type(inputs)}")

        return self._to_casadi_inner(t, y, y_dot, inputs, casadi_symbols)

    def _to_casadi_inner(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[Symbol, casadi.MX],
    ) -> casadi.MX:
        """
        Wrapper around _to_casadi with fixed types for inputs and casadi_symbols.
        """
        _value = casadi_symbols.get(self, None)
        if _value is not None:
            return _value
        result = self._to_casadi(t, y, y_dot, inputs, casadi_symbols)
        casadi_symbols[self] = result
        return result

    def _to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[Symbol, casadi.MX],
    ) -> casadi.MX:
        """
        Internal conversion hook. Override in subclasses to implement CasADi
        conversion. Called by :meth:`to_casadi` after cache lookup.
        """
        raise TypeError(
            f"Cannot convert symbol of type '{type(self)}' to CasADi. Symbols must all be "
            "'linear algebra' at this stage."
        )

    def _children_to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[Symbol, casadi.MX],
    ) -> list[casadi.MX]:
        """
        Convert all children to CasADi by calling :meth:`to_casadi` on each,
        threading the shared ``casadi_symbols`` cache through every recursive call.

        Subclasses can call ``super()._children_to_casadi(...)`` to obtain the
        list of converted children before applying additional logic.
        """
        return [
            child._to_casadi_inner(t, y, y_dot, inputs, casadi_symbols)
            for child in self._children
        ]

    def to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols | None = None
    ) -> pybamm.rust.Expr:
        """
        Allocate this expression into a Rust expression graph.

        Parameters
        ----------
        graph : :class:`pybamm.rust.ExprGraph`
            The graph to allocate nodes into.
        rust_symbols : dict, optional
            Id-to-handle cache; share one across calls on a graph to reuse subgraphs.

        Returns
        -------
        :class:`pybamm.rust.Expr`
            Handle to the root node.
        """
        if rust_symbols is None:
            rust_symbols = {}
        return self._to_rust_inner(graph, rust_symbols)

    def _to_rust_inner(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        cached = rust_symbols.get(self.id, None)
        if cached is not None:
            return cached
        result = self._to_rust(graph, rust_symbols)
        rust_symbols[self.id] = result
        return result

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        raise NotImplementedError(
            f"Cannot convert symbol of type '{type(self).__name__}' to the Rust "
            f"backend. {self._RUST_FALLBACK_HINT}"
        )

    def _to_rust_matmul_left(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        """
        Allocate this expression as the left operand of a matrix product.

        By default the operand is allocated as a value. :class:`pybamm.Array`
        overrides this to allocate a sparse matrix node when its entries are sparse.
        """
        return self._to_rust_inner(graph, rust_symbols)

    def _children_to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> list[pybamm.rust.Expr]:
        return [child._to_rust_inner(graph, rust_symbols) for child in self.children]

    def _children_for_copying(
        self, children: list[Symbol] | None = None
    ) -> list[Symbol]:
        """
        Gets existing children for a symbol being copied if they aren't provided.
        """
        if children is None:
            children = [child.create_copy() for child in self._children]
        return children

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> Symbol:
        """
        Make a new copy of a symbol, to avoid Tree corruption errors while bypassing
        copy.deepcopy(), which is slow.

        If new_children are provided, they are used instead of the existing children.

        If `perform_simplifications` = True, some classes (e.g. `BinaryOperator`,
        `UnaryOperator`, `Concatenation`) will perform simplifications and error checks
        based on the new children before copying the symbol. This may result in a
        different symbol being returned than the one copied.

        Turning off this behaviour to ensure the symbol remains unchanged is
        discouraged.
        """
        children = self._children_for_copying(new_children)
        return self.__class__(self.name, children, domains=self._domains)

    @property
    def size(self) -> int:
        """
        Size of an object, found by evaluating it with appropriate t and y
        """
        if self._cached_size is None:
            self._cached_size = int(np.prod(self.shape))
        return self._cached_size

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Shape of an object, found by evaluating it with appropriate t and y.
        """
        if self._cached_shape is None:
            self._cached_shape = self._compute_shape()
        return self._cached_shape

    def _compute_shape(self) -> tuple[int, ...]:
        # Default behaviour is to try to evaluate the object directly
        # Try with some large y, to avoid having to unpack (slow)
        try:
            y = np.nan * np.ones((1000, 1))
            evaluated_self = self.evaluate(0, y, y, inputs="shape test")
        # If that fails, fall back to calculating how big y should really be
        except ValueError:
            unpacker = pybamm.SymbolUnpacker(pybamm.StateVector)
            state_vectors_in_node = unpacker.unpack_symbol(self)
            min_y_size = max(
                max(
                    x.last_point
                    for x in state_vectors_in_node
                    if isinstance(x, pybamm.StateVector)
                ),
                1,
            )
            # Pick a y that won't cause RuntimeWarnings
            y = np.nan * np.ones((min_y_size, 1))
            evaluated_self = self.evaluate(0, y, y, inputs="shape test")

        # Return shape of evaluated object; float is a Number, listed for the checker
        if isinstance(evaluated_self, float | numbers.Number):
            return ()
        else:
            return evaluated_self.shape

    @property
    def size_for_testing(self) -> int | np.number:
        """Size of an object, based on shape for testing."""
        return np.prod(self.shape_for_testing)

    @property
    def shape_for_testing(self) -> tuple[int, ...]:
        """
        Shape of an object for cases where it cannot be evaluated directly. If a symbol
        cannot be evaluated directly (e.g. it is a `Variable` or `Parameter`), it is
        instead given an arbitrary domain-dependent shape.
        """
        evaluated_self = self.evaluate_for_shape()
        if isinstance(evaluated_self, float | numbers.Number):
            return ()
        else:
            return evaluated_self.shape

    @property
    def ndim_for_testing(self) -> int:
        """
        Number of dimensions of an object,
        found by evaluating it with appropriate t and y
        """
        return len(self.shape_for_testing)

    def test_shape(self) -> None:
        """
        Check that the discretised self has a pybamm `shape`, i.e. can be evaluated.

        Raises
        ------
        pybamm.ShapeError
            If the shape of the object cannot be found
        """
        try:
            self.shape_for_testing
        except ValueError as e:
            raise pybamm.ShapeError(f"Cannot find shape (original error: {e})") from e

    @property
    def print_name(self) -> str | None:
        return self._print_name

    @print_name.setter
    def print_name(self, name: str | None) -> None:
        self._raw_print_name = name
        self._print_name = prettify_print_name(name)

    def to_equation(self) -> SympyExpression:
        import sympy

        return sympy.Symbol(str(self.name))

    def _sympy_operand(self) -> SympyExpression:
        """Return the SymPy value used in arithmetic expressions."""
        return self.to_equation()

    def to_json(self) -> dict[str, Any]:
        """
        Method to serialise a Symbol object into JSON.
        """

        json_dict: dict[str, Any] = {
            "name": self.name,
            "domains": self.domains,
        }

        return json_dict


def convert_to_symbol(value: ChildSymbol) -> Symbol:
    """
    Convert a value to a pybamm.Symbol.

    Parameters
    ----------
    value : any
        The value to convert to a pybamm.Symbol.

    Returns
    -------
    pybamm.Symbol : The converted symbol.
    """

    if isinstance(value, Symbol):
        return value

    try:
        # Try to convert the input to a pybamm.Symbol
        return value * pybamm.Scalar(1)
    except (NotImplementedError, TypeError, ValueError):
        raise ValueError("Input cannot be converted to a `pybamm.Symbol`") from None
