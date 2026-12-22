"""Unified safe-or-loud serialisation kernel.

One encode/decode engine for pybamm serialisable objects. Dispatches by type to
per-class ``to_json``/``_from_json`` hooks or an introspection default, and
raises :class:`SerialisationError` rather than silently dropping any value.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
from collections.abc import Callable
from typing import Any, Protocol, TypeAlias, runtime_checkable

import numpy as np

import pybamm  # safe at module top: kernel is imported lazily by serialise.py

TAG = "$type"  # canonical key holding a dotted "module.ClassName" path

# JSON nodes are dynamic by design: a codec writes arbitrary fields, and values keep
# their wire shape until a codec or the leaf decoder validates them.
Encode: TypeAlias = "Callable[[object], Any]"


@runtime_checkable
class _HasToJson(Protocol):
    def to_json(self) -> dict[str, Any]: ...


class SerialisationError(Exception):
    """Raised when a value cannot be serialised or reconstructed safely."""


def _class_path(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _resolve_class(path: str) -> type:
    module_name, _, qualname = path.rpartition(".")
    try:
        obj: object = importlib.import_module(module_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError, ValueError) as err:
        raise SerialisationError(f"Cannot resolve class '{path}'") from err
    if not isinstance(obj, type):
        raise SerialisationError(f"'{path}' did not resolve to a class")
    return obj


_FLOAT_SENTINELS: dict[float, str] = {
    float("inf"): "Infinity",
    float("-inf"): "-Infinity",
}
_FLOAT_SENTINELS_INV: dict[str, float] = {
    "Infinity": float("inf"),
    "-Infinity": float("-inf"),
    "NaN": float("nan"),
}


def _encode_float(value: float) -> float | dict[str, str]:
    if np.isnan(value):
        return {TAG: "builtins.float", "value": "NaN"}
    if value in _FLOAT_SENTINELS:
        return {TAG: "builtins.float", "value": _FLOAT_SENTINELS[value]}
    return value


def _encode_ndarray(value: np.ndarray) -> dict[str, Any]:
    return {TAG: "numpy.ndarray", "data": value.tolist(), "dtype": str(value.dtype)}


def _encode_slice(value: slice) -> dict[str, Any]:
    return {
        TAG: "builtins.slice",
        "start": value.start,
        "stop": value.stop,
        "step": value.step,
    }


def _decode_leaf(node: Any) -> Any:
    """Decode a leaf node previously produced by an _encode_* helper.

    Accepts already-native floats unchanged.
    """
    if not isinstance(node, dict):
        return node
    tag = node.get(TAG)
    if tag == "builtins.float":
        value = node["value"]
        if value not in _FLOAT_SENTINELS_INV:
            raise SerialisationError(f"Unknown float sentinel: {value!r}")
        return _FLOAT_SENTINELS_INV[value]
    if tag == "numpy.ndarray":
        return np.array(node["data"], dtype=node["dtype"])
    if tag == "builtins.slice":
        return slice(node["start"], node["stop"], node["step"])
    if tag == "builtins.tuple":
        return tuple(decode(x) for x in node["items"])
    raise SerialisationError(f"Not a leaf node: {tag!r}")


_LEAF_TAGS: frozenset[str] = frozenset(
    {"builtins.float", "numpy.ndarray", "builtins.slice", "builtins.tuple"}
)


def _encode_class_ref(cls: type) -> dict[str, str]:
    return {TAG: "type", "class": _class_path(cls)}


def encode(obj: object) -> Any:
    """Encode any serialisable object into a JSON-compatible structure.

    Raises SerialisationError for objects with no codec (safe-or-loud).
    """
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return _encode_float(obj)
    if isinstance(obj, np.ndarray):
        return _encode_ndarray(obj)
    if isinstance(obj, slice):
        return _encode_slice(obj)
    if isinstance(obj, type):
        return _encode_class_ref(obj)

    # Codec dispatch precedes containers: registered types (e.g. Mesh) may subclass
    # dict/list and must not be walked as a plain container.
    codec = _lookup_codec(type(obj))
    if codec is not None:
        node = codec.to_json(obj, encode)
        node[TAG] = _class_path(type(obj))
        return node

    if isinstance(obj, tuple):
        return {TAG: "builtins.tuple", "items": [encode(x) for x in obj]}
    if isinstance(obj, list):
        return [encode(x) for x in obj]
    if isinstance(obj, dict):
        return {k: encode(v) for k, v in obj.items()}

    raise SerialisationError(
        f"Cannot serialise {type(obj).__module__}.{type(obj).__qualname__}: "
        f"no codec registered. Register the class or add a to_json/_from_json hook."
    )


def decode(node: object) -> Any:
    """Inverse of :func:`encode`."""
    if node is None or isinstance(node, (bool, int, str, float)):
        return node
    if isinstance(node, list):
        return [decode(x) for x in node]
    if isinstance(node, dict):
        legacy = TAG not in node
        node = normalise_legacy(node)
        tag = node.get(TAG)
        if tag in _LEAF_TAGS:
            try:
                return _decode_leaf(node)
            except KeyError as err:
                raise _missing_key_error(tag, err) from err
        if tag == "type":
            return _resolve_class(node["class"])
        if tag is None:
            return {k: decode(v) for k, v in node.items()}
        cls = _resolve_class(tag)
        codec = _lookup_codec(cls)
        if codec is None:
            raise SerialisationError(f"No codec to decode '{tag}'")
        try:
            return codec.from_json(node, decode, cls)
        except KeyError as err:
            # Pre-kernel reader semantics: constructor-style legacy nodes
            # (type + children) decode via cls(*children). Canonical misses stay loud.
            if legacy and node.get("children"):
                with contextlib.suppress(Exception):
                    return cls(*[decode(c) for c in node["children"]])
            raise _missing_key_error(tag, err) from err
    raise SerialisationError(f"Cannot decode value of type {type(node)}")


def _missing_key_error(tag: str, err: KeyError) -> SerialisationError:
    """SerialisationError for a node missing a key its codec requires."""
    return SerialisationError(
        f"Cannot decode '{tag}': node is missing key {err.args[0]!r}"
    )


def normalise_legacy(node: dict[str, Any]) -> dict[str, Any]:
    """Map the three pre-kernel wire shapes onto the canonical tag.

    Read-only compatibility layer. Canonical nodes pass through untouched.
    """
    if TAG in node:
        return node
    if "py/object" in node:
        out = {k: v for k, v in node.items() if k != "py/id"}
        out[TAG] = out.pop("py/object")
        return out
    if "class" in node and "module" in node:
        out = dict(node)
        out[TAG] = "type"
        out["class"] = f"{out.pop('module')}.{out.pop('class')}"
        return out
    if "type" in node:
        out = dict(node)
        type_val = out.pop("type")
        out[TAG] = type_val if "." in type_val else f"pybamm.{type_val}"
        return out
    return node


_CHILD_PARAMS: frozenset[str] = frozenset(
    {"child", "children", "child_input", "left", "right"}
)
_SKIP_PARAMS: frozenset[str] = frozenset(
    {"self", "domain", "domains", "auxiliary_domains"}
)
_MISSING: object = object()


def _read_attr(obj: object, name: str) -> object:
    for candidate in (name, f"_{name}"):
        if hasattr(obj, candidate):
            return getattr(obj, candidate)
    return _MISSING


class DefaultCodec:
    """Introspection-based codec: derive fields from ``__init__``.

    Captures every resolvable non-child parameter (including defaulted ones);
    raises if a *required* parameter cannot be read from the instance.
    """

    def to_json(self, obj: object, encode: Encode) -> dict[str, Any]:
        if not isinstance(obj, pybamm.Symbol):
            raise SerialisationError(
                f"DefaultCodec cannot serialise {type(obj).__qualname__}: "
                "only Symbols use the introspection codec"
            )
        node: dict[str, Any] = {}
        node["domains"] = obj.domains
        sig = inspect.signature(type(obj).__init__)
        # Validate and collect non-child params first so that missing-required-param
        # errors surface before any encoding attempt (fail-fast, predictable order).
        extra: dict[str, object] = {}
        for name, param in sig.parameters.items():
            if name in _SKIP_PARAMS or name in _CHILD_PARAMS:
                continue
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                raise SerialisationError(
                    f"{type(obj).__name__}.__init__ uses *args/**kwargs ({name}); "
                    f"add a to_json/_from_json hook."
                )
            value = _read_attr(obj, name)
            if value is _MISSING:
                if param.default is inspect.Parameter.empty:
                    raise SerialisationError(
                        f"{type(obj).__name__}.__init__ requires {name!r}; no "
                        f"attribute {name}/_{name} found -- add a to_json/_from_json "
                        f"hook or register a codec."
                    )
                continue
            extra[name] = value
        # Encode children and collected params only after validation succeeds.
        if obj.children:
            node["children"] = [encode(c) for c in obj.children]
        for name, value in extra.items():
            node[name] = encode(value)
        return node

    def from_json(
        self, node: dict[str, Any], decode: Callable[[Any], Any], cls: type
    ) -> object:
        children = [decode(c) for c in node.get("children", [])]
        param_names = set(inspect.signature(cls.__init__).parameters)
        # Forward only real __init__ params; ignore bookkeeping/legacy extras
        # (e.g. the legacy format's always-present "name") rather than as kwargs.
        # "domains" is excluded here and handled separately below.
        kwargs = {
            key: decode(raw)
            for key, raw in node.items()
            if key not in (TAG, "children", "domains") and key in param_names
        }
        # to_json always writes node["domains"]; map it onto whichever param the
        # signature accepts -- `domains` (full dict), `domain` (primary list), or
        # neither (class infers domain from children). Prevents the silent
        # domain-drop for `domain`-param classes like CoupledVariable.
        domains = node.get("domains")
        if domains:
            if "domains" in param_names:
                kwargs.setdefault("domains", domains)
            elif "domain" in param_names:
                kwargs.setdefault("domain", domains.get("primary") or None)
        return cls(*children, **kwargs)


_default_codec = DefaultCodec()


@functools.cache
def _guarded_params(cls: type) -> tuple[tuple[str, bool], ...]:
    """(name, has_default) for each non-child, non-domain __init__ param the
    HookCodec guard checks. Cached per class -- encode walks this per hooked node.
    """
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return ()
    return tuple(
        (name, p.default is not inspect.Parameter.empty)
        for name, p in params.items()
        if name not in _SKIP_PARAMS
        and name not in _CHILD_PARAMS
        and name != "name"  # always emitted by to_json / handled by Symbol base
        and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    )


def _is_structural(value: object) -> bool:
    """True if value is (or contains, at any nesting depth) a Symbol, so it
    travels through children and the hook need not emit it as a scalar field."""
    if isinstance(value, pybamm.Symbol):
        return True
    if isinstance(value, (list, tuple)):
        return any(_is_structural(v) for v in value)
    if isinstance(value, dict):
        return any(_is_structural(v) for v in value.values())
    return False


def _assert_hook_covers_params(
    obj: object, node: dict[str, Any], raw_children: list[object]
) -> None:
    """Safe-or-loud guard for HookCodec -- closes the inherited-hook leak.

    Every non-child __init__ param of type(obj) must be emitted as a field,
    carried in children (by identity or as a Symbol/collection of Symbols), or
    declared in _serialise_derived_params -- else it is a silent field drop and
    raises. Keys on coverage, not value, so it fails identically for default and
    non-default values (the prevention is structural).
    """
    cls = type(obj)
    derived = getattr(cls, "_serialise_derived_params", frozenset())
    child_ids = {id(c) for c in raw_children}
    for name, has_default in _guarded_params(cls):
        if name in node or name in derived:
            continue
        value = _read_attr(obj, name)
        if value is _MISSING:
            # Defaulted and never stored: the constructor recreates it on decode
            # (parity with DefaultCodec). A missing required param falls through.
            if has_default:
                continue
        elif id(value) in child_ids or _is_structural(value):
            continue
        raise SerialisationError(
            f"{cls.__module__}.{cls.__qualname__}.to_json drops the __init__ "
            f"parameter {name!r}: not emitted as a field, not carried in children, "
            f"and not in _serialise_derived_params. Emit it in the hook, or -- if it "
            f"is re-derived on construction or a non-serialisable transient -- list it "
            f"in _serialise_derived_params (a reviewed, in-diff decision)."
        )


class HookCodec:
    """Codec backed by a class's own to_json/_from_json.

    to_json returns the node's own fields; the kernel attaches children, so this
    codec adds them and decodes them back into the snippet before calling
    _from_json. After building the node it runs the coverage guard, extending
    safe-or-loud to the hook surface.

    Contract: only ``children`` are encoded/decoded by the kernel. Every other
    field a hook emits must already be JSON-native (scalars, or lists/dicts of
    them) -- it reaches ``_from_json`` undecoded. Route any Symbol-, ndarray-,
    slice- or tuple-valued argument through ``children``, or have the hook
    (de)serialise it itself in ``to_json``/``_from_json``.
    """

    def to_json(self, obj: object, encode: Encode) -> dict[str, Any]:
        if not isinstance(obj, _HasToJson):
            raise SerialisationError(
                f"{type(obj).__qualname__} has no to_json hook to encode it"
            )
        node = dict(obj.to_json())
        node.pop("id", None)  # identity is not part of the round-trip contract
        raw_children: list[object] = []
        if "children" in node:  # hook supplied its own children
            raw_children = list(node["children"])
        elif getattr(obj, "children", None):  # else attach the node's children
            raw_children = list(obj.children)
        else:
            raw_children = []
        if raw_children:
            node["children"] = [encode(c) for c in raw_children]
        # guard against raw_children (pre-encode), so a non-Symbol routed through a
        # hook-supplied children list is covered by identity.
        _assert_hook_covers_params(obj, node, raw_children)
        return node

    def from_json(
        self, node: dict[str, Any], decode: Callable[[Any], Any], cls: type
    ) -> object:
        snippet = dict(node)
        snippet.pop(TAG, None)
        snippet["children"] = [decode(c) for c in node.get("children", [])]
        return cls._from_json(snippet)


_hook_codec = HookCodec()


# Bases whose concrete subclasses are serialisable through the kernel. Symbol is
# the introspection-default home; Event/Mesh define hooks on the base; SubMesh has
# none at the base -- its concrete subclasses do, and the no-hook guard in
# _lookup_codec raises loudly if a subclass missing a hook is ever encoded.
_KNOWN_BASES = (
    pybamm.Symbol,
    pybamm.Event,
    pybamm.Mesh,
    pybamm.SubMesh,
    pybamm.RegulariseSqrtAndPower,
    pybamm.preconditioners.BlockSolver,
)


def _overrides_hooks(cls: type) -> bool:
    # Asymmetric on purpose: to_json is a regular method, so `cls.to_json` is a
    # plain function comparable by identity; _from_json is a classmethod, so
    # `cls._from_json` is bound and we compare the underlying `.__func__`. Do not
    # "simplify" either branch to match the other.
    # Non-Symbol bases may have no hooks at all; treat absence as "not overriding".
    if not hasattr(cls, "to_json") or not hasattr(cls, "_from_json"):
        return False
    if issubclass(cls, pybamm.Symbol):
        return (
            cls.to_json is not pybamm.Symbol.to_json
            or cls._from_json.__func__ is not pybamm.Symbol._from_json.__func__
        )
    # Non-Symbol: any hook present means overriding (no Symbol baseline to compare).
    return True


def _lookup_codec(cls: type) -> DefaultCodec | HookCodec | None:
    if not issubclass(cls, _KNOWN_BASES):
        return None
    if _overrides_hooks(cls):
        return _hook_codec
    # DefaultCodec requires a Symbol-shaped __init__ (children/domains); a non-Symbol
    # known base missing a hook cannot round-trip, surfaced loudly rather than
    # mis-introspected.
    if not issubclass(cls, pybamm.Symbol):
        missing = " and ".join(
            h for h in ("to_json", "_from_json") if not hasattr(cls, h)
        )
        raise SerialisationError(
            f"{cls.__module__}.{cls.__qualname__} is registered as serialisable "
            f"but is missing {missing}, so it cannot round-trip."
        )
    return _default_codec
