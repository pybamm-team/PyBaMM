"""Colours and categories the inspection views and their renderers share."""

from __future__ import annotations

INK = "#191919"
SECONDARY_INK = "#666666"
# Three hues that stay distinct all-pairs under colour-vision deficiency; the
# kind label on every node carries identity too, so colour is never alone.
CATEGORY_STYLES: dict[str, tuple[str, str]] = {
    # category: (border, fill)
    "state": ("#257de0", "#dbeafc"),
    "input": ("#f47230", "#fde3d6"),
    "function": ("#00b894", "#d1f3eb"),
    "operator": ("#8c8c8c", "#ffffff"),
    "constant": ("#c2c2c2", "#f4f4f4"),
}

_STATE = frozenset({"StateVector", "StateVectorDot", "TangentStateVector"})
_INPUT = frozenset({"InputParameter", "Time", "TangentParameter"})
_CONSTANT = frozenset({"Scalar", "Array", "ZeroVector", "SparseMatrix"})
# Every interpolant, and its derivatives, is a function too; see `category`.
_FUNCTION = frozenset(
    {
        "Pow",
        "Sqrt",
        "Exp",
        "Log",
        "Sin",
        "Cos",
        "Tanh",
        "Sinh",
        "Cosh",
        "Arcsinh",
        "Arctan",
        "Erf",
        "Sign",
        "Floor",
        "Ceiling",
        "Abs",
        "Minimum",
        "Maximum",
        "Modulo",
        "Hypot",
        "EqualHeaviside",
        "NotEqualHeaviside",
        "Equality",
        "MaxReduce",
        "MinReduce",
        "ReduceArgSelect",
        "Conditional",
    }
)
# Tape operations named apart from the node kind they lower.
_OP_KINDS = {
    "LoadStateVector": "StateVector",
    "LoadStateVectorDot": "StateVectorDot",
    "LoadTangentState": "TangentStateVector",
    "LoadInputParameter": "InputParameter",
    "LoadTime": "Time",
    "LoadTangentParameter": "TangentParameter",
    "LoadScalar": "Scalar",
    "LoadArray": "Array",
    "FillZero": "ZeroVector",
    "Dispatch": "Conditional",
}


def category(name: str) -> str:
    """Colour category of a node kind or tape operation.

    Parameters
    ----------
    name : str
        A node kind, e.g. ``"Exp"``, or a tape operation, e.g. ``"LoadStateVector"``.

    Returns
    -------
    str
        ``"state"``, ``"input"``, ``"function"``, ``"constant"`` or ``"operator"``.
    """
    kind = _OP_KINDS.get(name, name)
    if kind in _STATE:
        return "state"
    if kind in _INPUT:
        return "input"
    if kind in _CONSTANT:
        return "constant"
    if kind in _FUNCTION or "Interp" in kind:
        return "function"
    return "operator"


def format_number(value: float) -> str:
    """``value`` to four significant figures."""
    return f"{value:.4g}"
