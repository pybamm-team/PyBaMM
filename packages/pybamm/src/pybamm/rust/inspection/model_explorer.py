"""Write graph and tape views as Google Model Explorer files, and open them."""

from __future__ import annotations

import atexit
import json
import math
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pybamm
from pybamm.rust.inspection._style import CATEGORY_STYLES, format_number
from pybamm.rust.inspection.graph import GraphNode, GraphView
from pybamm.rust.inspection.tape import TapeInstruction, TapeView, window_text

if TYPE_CHECKING:
    from model_explorer.config import ModelExplorerConfig

# Sequential blue, light to dark, for magnitudes; critical red for non-finite values.
_SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
_GRADIENT = {
    "gradient": [
        {"stop": i / (len(_SEQUENTIAL) - 1), "bgColor": colour}
        for i, colour in enumerate(_SEQUENTIAL)
    ]
}
_NON_FINITE = {
    "thresholds": [
        {"value": 0, "bgColor": "#ffffff"},
        {"value": 1e300, "bgColor": "#dc3c3d"},
    ]
}
# Each metric's styling, in file order: Model Explorer colours by the last file loaded.
_METRICS = {
    "width": _GRADIENT,
    "buffer offset": _GRADIENT,
    "instruction index": _GRADIENT,
    "non-finite entries": _NON_FINITE,
    "log10 max |value|": _GRADIENT,
}


def write_model_explorer(
    views: Mapping[str, GraphView | TapeView],
    directory: str | Path,
    name: str = "graph",
) -> tuple[Path, list[Path]]:
    """Write views as one Model Explorer graph collection, plus a file per node metric.

    Graphs are numbered in the order given. Export works without Model Explorer installed.

    Parameters
    ----------
    views : mapping of str to :class:`GraphView` or :class:`TapeView`
        The views, keyed by the graph name to show.
    directory : str or path
        Directory to write into; created if missing.
    name : str, optional
        Name of the collection, used for its file names.

    Returns
    -------
    tuple
        The graph file, and one node data file per metric.

    Raises
    ------
    pybamm.ModelError
        If no views are supplied.
    """
    if not views:
        raise pybamm.ModelError("Model Explorer needs at least one view")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = _file_stem(name)
    graph_ids = _graph_ids(views)
    collection = {
        "label": name,
        "graphSorting": "name_asc",
        "graphs": [
            {"id": graph_ids[key], "nodes": _nodes(view)} for key, view in views.items()
        ],
    }
    graph_path = directory / f"{stem}.json"
    graph_path.write_text(json.dumps(collection))

    by_metric: dict[str, dict[str, dict]] = {}
    for key, view in views.items():
        for metric, results in _metrics(view).items():
            if results:
                by_metric.setdefault(metric, {})[graph_ids[key]] = {
                    "name": metric,
                    "results": {node: {"value": v} for node, v in results.items()},
                } | _METRICS[metric]
    data_paths = []
    for metric in _METRICS:
        if metric in by_metric:
            path = directory / f"{stem}.{_file_stem(metric)}.data.json"
            path.write_text(json.dumps(by_metric[metric]))
            data_paths.append(path)
    return graph_path, data_paths


def show_model_explorer(
    views: Mapping[str, GraphView | TapeView],
    directory: str | Path | None = None,
    port: int = 8080,
    name: str = "graph",
    open_browser: bool = True,
) -> None:
    """Open the first two views side by side in Model Explorer.

    A single view fills the window. Additional views are available in the graph picker.
    The call blocks while the server runs, except in Colab.

    Parameters
    ----------
    views : mapping of str to :class:`GraphView` or :class:`TapeView`
        The views, keyed by the graph name to show.
    directory : str or path, optional
        Where to keep the files. By default they are removed when Python exits.
    port : int, optional
        Port of the local Model Explorer server.
    name : str, optional
        Name of the collection.
    open_browser : bool, optional
        Whether to open the page. The server prints its address either way.

    Raises
    ------
    ImportError
        If Model Explorer 0.2.0 or later is unavailable.
    pybamm.ModelError
        If no views are supplied.
    """
    install = 'pip install "ai-edge-model-explorer>=0.2.0"'
    try:
        model_explorer = pybamm.import_optional_dependency("model_explorer")
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"Install Google's Model Explorer with `{install}` to show a graph."
        ) from error
    config = model_explorer.config()
    if not hasattr(config, "set_ui_state"):
        raise ImportError(f"Upgrade Model Explorer with `{install}`.")
    if directory is None:
        # Colab's background server still reads these files after the call returns.
        temporary = tempfile.TemporaryDirectory(prefix="pybamm-graph-")
        atexit.register(temporary.cleanup)
        directory = temporary.name
    _configure_model_explorer(config, views, directory, name)
    model_explorer.visualize_from_config(
        config, port=port, no_open_in_browser=not open_browser
    )


def _configure_model_explorer(
    config: ModelExplorerConfig,
    views: Mapping[str, GraphView | TapeView],
    directory: str | Path,
    name: str,
) -> None:
    """Attach the collection and its metrics, and select the initial panes."""
    graph_path, data_paths = write_model_explorer(views, directory, name)
    config.add_model_from_path(str(graph_path))
    for path in data_paths:
        config.add_node_data_from_path(str(path))
    graph_ids = list(_graph_ids(views).values())[:2]
    panes = [
        {
            "selectedGraphId": graph_id,
            "selectedCollectionLabel": name,
            "selectedNodeId": "",
            "deepestExpandedGroupNodeIds": [],
            "widthFraction": 1 / len(graph_ids),
        }
        for graph_id in graph_ids
    ]
    config.set_ui_state({"paneStates": panes})


def _graph_ids(views: Mapping[str, object]) -> dict[str, str]:
    """Each view's Model Explorer graph id: its key, numbered in the order given."""
    digits = len(str(len(views)))
    return {
        key: f"{position:0{digits}d} {key}"
        for position, key in enumerate(views, start=1)
    }


def _nodes(view: GraphView | TapeView) -> list[dict]:
    """``view`` as Model Explorer nodes."""
    if isinstance(view, TapeView):
        return [_tape_node(view, instruction) for instruction in view.instructions]
    folded = view.folded_constants()
    return [_graph_node(view, node, folded) for node in view.drawn_nodes()]


def _graph_node(view: GraphView, node: GraphNode, folded: Mapping[int, str]) -> dict:
    """One graph node, its folded constant operands as attributes."""
    attrs = {"id": str(node.id), "kind": node.kind, "width": str(node.width)}
    if node.detail:
        attrs["detail"] = node.detail
    if node.names:
        attrs["names"] = "\n".join(node.names)
    constants, others = node.split_operands(folded)
    for position, text in constants.items():
        attrs[f"operand {position}"] = text
    attrs |= _value_attrs(node)
    return _node(
        node.id,
        view.label(node),
        view.namespaces[node.id],
        attrs,
        others,
        node.category,
    )


def _tape_node(tape: TapeView, instruction: TapeInstruction) -> dict:
    """One tape instruction, its edges from the instructions it reads."""
    attrs = {"index": str(instruction.index), "op": instruction.op}
    if instruction.detail:
        attrs["detail"] = instruction.detail
    if instruction.writes is not None:
        attrs["writes"] = window_text(instruction.writes)
    if instruction.reads:
        attrs["reads"] = " ".join(window_text(read) for read in instruction.reads)
    tangent = tape.tangent_start is not None and instruction.index >= tape.tangent_start
    attrs["section"] = "tangent" if tangent else "primal"
    node = tape.node(instruction)
    if node is not None:
        attrs["node"] = f"{node.id} ({node.kind})"
        if node.names:
            attrs["names"] = "\n".join(node.names)
        attrs |= _value_attrs(node)
    positions = (i for i, (_, width) in enumerate(instruction.reads) if width)
    return _node(
        instruction.index,
        instruction.op,
        tape.namespace(instruction),
        attrs,
        list(zip(positions, instruction.deps, strict=True)),
        instruction.category,
    )


def _node(
    node_id: int,
    label: str,
    namespace: tuple[str, ...],
    attrs: Mapping[str, str],
    sources: list[tuple[int, int]],
    category: str,
) -> dict:
    """A Model Explorer node, fed by each ``(input position, source)`` of ``sources``."""
    border, fill = CATEGORY_STYLES[category]
    return {
        "id": str(node_id),
        "label": label,
        "namespace": "/".join(namespace),
        "attrs": [{"key": key, "value": value} for key, value in attrs.items()],
        "incomingEdges": [
            {
                "sourceNodeId": str(source),
                "sourceNodeOutputId": "0",
                "targetNodeInputId": str(position),
            }
            for position, source in sources
        ],
        "style": {"backgroundColor": fill, "borderColor": border},
    }


def _value_attrs(node: GraphNode) -> dict[str, str]:
    """A node's value summary, and its values when there are few, as attributes."""
    attrs = {
        f"value {key}": format_number(value)
        for key, value in node.value_summary.items()
    }
    if node.values is not None and 0 < node.values.size <= 8:
        attrs["values"] = ", ".join(format_number(v) for v in node.values)
    return attrs


def _metrics(view: GraphView | TapeView) -> dict[str, dict[str, float]]:
    """Per-node values for Model Explorer to colour by, keyed by metric and node id."""
    metrics: dict[str, dict[str, float]] = {metric: {} for metric in _METRICS}
    if isinstance(view, TapeView):
        entries = [
            (str(instruction.index), view.node(instruction))
            for instruction in view.instructions
        ]
        for instruction in view.instructions:
            key = str(instruction.index)
            metrics["instruction index"][key] = instruction.index
            if instruction.writes is not None:
                metrics["buffer offset"][key] = instruction.writes[0]
                metrics["width"][key] = instruction.writes[1]
    else:
        entries = [(str(node.id), node) for node in view.drawn_nodes()]
        for key, node in entries:
            metrics["width"][key] = node.width
    for key, node in entries:
        summary = {} if node is None else node.value_summary
        if "non-finite" in summary:
            metrics["non-finite entries"][key] = summary["non-finite"]
        if summary.get("max |value|", 0.0) > 0:
            metrics["log10 max |value|"][key] = round(
                math.log10(summary["max |value|"]), 3
            )
    return metrics


def _file_stem(text: str) -> str:
    """``text`` reduced to a safe file name stem."""
    stem = "".join(c if c.isalnum() else "-" for c in text.lower())
    return "-".join(filter(None, stem.split("-"))) or "graph"
