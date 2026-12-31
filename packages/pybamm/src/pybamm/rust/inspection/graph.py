"""The Rust expression DAG a discretised model compiles to, at each compilation stage."""

from __future__ import annotations

import html
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias, TypedDict, Unpack

import numpy as np
import numpy.typing as npt

import pybamm
from pybamm.rust.inspection._style import (
    CATEGORY_STYLES,
    INK,
    SECONDARY_INK,
    category,
    format_number,
)

if TYPE_CHECKING:
    from pybamm.rust import DagView, Expr, ExprGraph
    from pybamm.rust.inspection.tape import TapeView
    from pybamm.solvers.rust_lowering import RustModelLowering

Stage: TypeAlias = Literal["built", "simplified", "jvp_y", "jvp_p"]
# Node kinds whose operands commute, so a drawing need not number them.
_COMMUTATIVE = frozenset({"Add", "Mul", "Minimum", "Maximum", "Hypot", "Equality"})
# Time, state, state derivative and packed inputs.
EvalPoint: TypeAlias = tuple[
    float,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]


class _DotOptions(TypedDict, total=False):
    collapse_depth: int | None
    fold_constants: bool
    show_values: bool
    font: str


@dataclass(frozen=True, eq=False)
class GraphNode:
    """One node of a lowered expression DAG.

    Parameters
    ----------
    id : int
        The node's id in its graph view.
    kind : str
        The Rust node variant, e.g. ``"Mul"`` or ``"StateVector"``.
    detail : str
        The node's own payload in brief, e.g. ``"y[0:20]"``.
    width : int
        Number of values the node evaluates to.
    children : tuple of int
        Ids of the node's operands, in order.
    names : tuple of str
        Model variables, states or interpolants this node computes.
    values : numpy.ndarray, optional
        The node's value at the inspected point; ``None`` for a constant matrix.
    """

    id: int
    kind: str
    detail: str
    width: int
    children: tuple[int, ...]
    names: tuple[str, ...] = ()
    values: npt.NDArray[np.float64] | None = None

    @property
    def category(self) -> str:
        """Colour category: state, input, function, constant or operator."""
        return category(self.kind)

    @property
    def name(self) -> str | None:
        """The first of :attr:`names`, or ``None``."""
        return self.names[0] if self.names else None

    def split_operands(
        self, folded: Mapping[int, str]
    ) -> tuple[dict[int, str], list[tuple[int, int]]]:
        """The node's operands by position, its folded constants apart from the rest.

        Parameters
        ----------
        folded : mapping of int to str
            The text of each folded constant, by node id.

        Returns
        -------
        tuple
            The text of each folded operand by position, and ``(position, child)`` of
            every other operand, in order.
        """
        constants: dict[int, str] = {}
        others: list[tuple[int, int]] = []
        for position, child in enumerate(self.children):
            if child in folded:
                constants[position] = folded[child]
            else:
                others.append((position, child))
        return constants, others

    @cached_property
    def value_summary(self) -> dict[str, float]:
        """Minimum, maximum, mean, largest magnitude and non-finite count of the values."""
        if self.values is None or self.values.size == 0:
            return {}
        finite = self.values[np.isfinite(self.values)]
        summary = {"non-finite": float(self.values.size - finite.size)}
        if finite.size:
            summary |= {
                "min": float(finite.min()),
                "max": float(finite.max()),
                "mean": float(finite.mean()),
                "max |value|": float(np.abs(finite).max()),
            }
        return summary


def model_views(
    model: pybamm.BaseModel,
    inputs: Mapping[str, npt.ArrayLike] | None = None,
    t: float = 0.0,
    y: npt.ArrayLike | None = None,
    *,
    stages: Iterable[Stage] = ("built", "simplified", "jvp_y"),
    name_variables: bool = True,
    vy: npt.ArrayLike | None = None,
    vp: npt.ArrayLike | None = None,
) -> dict[Stage, GraphView]:
    """Lower a discretised model's equations once and view them at each stage.

    Parameters
    ----------
    model : :class:`pybamm.BaseModel`
        A discretised model, e.g. ``Simulation.built_model``.
    inputs : mapping of str to array-like, optional
        A value for each input parameter of the model.
    t : float, optional
        Time at which the values are read.
    y : array-like, optional
        State at which the values are read; the initial conditions by default.
    stages : iterable of str, optional
        Stages to view, of ``"built"``, ``"simplified"``, ``"jvp_y"`` and ``"jvp_p"``.
        A ``"jvp_y"`` or ``"jvp_p"`` stage is the full residual JVP.
    name_variables : bool, optional
        Whether to name the nodes that compute model variables, which processes every
        variable of the model.
    vy, vp : array-like, optional
        Seeds for ``"jvp_y"`` and ``"jvp_p"``, defaulting to ones. Supply one entry of
        ``vy`` per state and one of ``vp`` per input name in alphabetical order.
        All components of a vector input share its seed.

    Returns
    -------
    dict
        A :class:`GraphView` per stage, each with one root per equation, or the residual
        alone for a loaded model, which keeps no equation or state of its own.

    Raises
    ------
    :class:`pybamm.ModelError`
        If the model is not discretised.
    :class:`pybamm.SolverError`
        If the inputs do not match the model's input parameters.
    """
    from pybamm.solvers.base_solver import flatten_inputs
    from pybamm.solvers.rust_lowering import RustModelLowering, residual_symbol

    if not model.is_discretised:
        raise pybamm.ModelError(
            "Viewing a model's graph needs a discretised model, e.g. a Simulation's "
            "built_model"
        )
    ordered = _ordered_inputs(model, inputs or {})
    # A Rust model is inspected on its own graph; any other on a throwaway one
    if model.convert_to_format == "rust":
        lowering = RustModelLowering.of(model, ordered)
    else:
        lowering = RustModelLowering(model, ordered)
    residual = lowering.lower(residual_symbol(model))
    equations, states = _equations_and_states(model)
    roots: dict[str, Expr] = {
        label: lowering.lower(equation) for label, equation in equations.items()
    }
    if residual.id not in {expr.id for expr in roots.values()}:
        roots = {"residual": residual} | roots
    named = _named_nodes(model, lowering, states, name_variables)

    if y is None:
        state = np.asarray(
            model.concatenated_initial_conditions.evaluate(t, inputs=ordered),
            dtype=np.float64,
        ).ravel()
    else:
        state = np.asarray(y, dtype=np.float64).ravel()
    point: EvalPoint = (t, state, np.zeros_like(state), flatten_inputs(ordered))
    seeds = {
        "vy": np.ones_like(state) if vy is None else np.asarray(vy, np.float64),
        "vp": np.ones(len(ordered)) if vp is None else np.asarray(vp, np.float64),
    }
    return {
        stage: GraphView.from_graph(
            lowering.graph,
            roots,
            stage=stage,
            names=named,
            point=point,
            name=model.name,
            **seeds,
        )
        for stage in stages
    }


class GraphView:
    """A lowered expression DAG, grouped by the equations and variables it computes.

    Each node sits in a namespace: the named nodes (equation roots, model variables)
    that dominate it, outermost first. A node shared between equations is dominated
    by none of them, so it sits outside them all.

    Parameters
    ----------
    nodes : iterable of :class:`GraphNode`
        The nodes, children before parents.
    roots : mapping of str to int
        Label and node id of each root, e.g. one per model equation.
    name : str, optional
        Name of the graph, used for titles and file names.
    stage : str, optional
        The compilation stage the graph is at.
    dag_view : :class:`pybamm.rust.DagView`, optional
        The view the nodes came from, which compiles the graph's tape.
    """

    def __init__(
        self,
        nodes: Iterable[GraphNode],
        roots: Mapping[str, int],
        name: str = "graph",
        stage: Stage = "built",
        dag_view: DagView | None = None,
    ):
        self.nodes: dict[int, GraphNode] = {node.id: node for node in nodes}
        self.roots: dict[str, int] = dict(roots)
        self.name: str = name
        self.stage: Stage = stage
        self.dag_view: DagView | None = dag_view
        self.namespaces: dict[int, tuple[str, ...]] = self._namespaces()

    @classmethod
    def from_graph(
        cls,
        graph: ExprGraph,
        roots: Mapping[str, Expr],
        *,
        stage: Stage = "built",
        names: Iterable[tuple[Expr, Iterable[str]]] = (),
        point: EvalPoint | None = None,
        vy: npt.NDArray[np.float64] | None = None,
        vp: npt.NDArray[np.float64] | None = None,
        name: str = "graph",
    ) -> GraphView:
        """View the nodes ``roots`` reach in an :class:`pybamm.rust.ExprGraph`.

        Parameters
        ----------
        graph : :class:`pybamm.rust.ExprGraph`
            The graph holding the roots.
        roots : mapping of str to :class:`pybamm.rust.Expr`
            Label and expression of each root.
        stage : str, optional
            The compilation stage to view.
        names : iterable of tuple, optional
            ``(expression, names)`` pairs, carried through the stage's rewrites.
        point : tuple, optional
            ``(t, y, y_dot, inputs)`` at which to read each node's value.
        vy, vp : numpy.ndarray, optional
            Seeds for a tangent stage's values.
        name : str, optional
            Name of the graph.

        Returns
        -------
        :class:`GraphView`
        """
        named = [(expr, tuple(node_names)) for expr, node_names in names]
        view = graph.view(list(roots.values()), stage, [expr for expr, _ in named])
        labels: dict[int, list[str]] = {}
        for node_id, (_, node_names) in zip(view.tracked, named, strict=True):
            labels.setdefault(node_id, []).extend(node_names)
        if view.tracked_tangents:
            for node_id, (_, node_names) in zip(
                view.tracked_tangents, named, strict=True
            ):
                labels.setdefault(node_id, []).extend(
                    f"∂ {node_name}" for node_name in node_names
                )
        rows = view.nodes()
        values = (
            [None] * len(rows)
            if point is None
            else view.node_values(*point, vy=vy, vp=vp)
        )
        nodes = [
            GraphNode(
                node_id,
                kind,
                detail,
                width,
                tuple(children),
                tuple(dict.fromkeys(labels.get(node_id, ()))),
                node_values,
            )
            for (node_id, kind, detail, width, children), node_values in zip(
                rows, values, strict=True
            )
        ]
        return cls(nodes, dict(zip(roots, view.roots, strict=True)), name, stage, view)

    def tape(self) -> TapeView:
        """The tape this graph's first root compiles to.

        Raises
        ------
        :class:`pybamm.ModelError`
            If the view was built without a :class:`pybamm.rust.DagView`, as a
            :meth:`subgraph` is.
        """
        from pybamm.rust.inspection.tape import TapeInstruction, TapeView

        if self.dag_view is None:
            raise pybamm.ModelError(
                "Only a GraphView built from a DagView, e.g. by model_views, has a tape"
            )
        tape = self.dag_view.tape()
        instructions = [
            TapeInstruction(i, op, detail, writes, tuple(reads), tuple(deps), node)
            for i, (op, detail, writes, reads, deps, node) in enumerate(
                tape["instructions"]
            )
        ]
        return TapeView(
            instructions,
            tape["buffer_size"],
            tape["output"],
            tape["tangent_start"],
            self,
        )

    def kind_counts(self) -> dict[str, int]:
        """Number of nodes of each kind, most common first."""
        return dict(Counter(node.kind for node in self.nodes.values()).most_common())

    def subgraph(self, roots: Iterable[str]) -> GraphView:
        """The nodes the named roots reach, grouped afresh among themselves.

        Raises
        ------
        KeyError
            If a label is not one of :attr:`roots`.
        """
        roots = list(roots)
        unknown = [label for label in roots if label not in self.roots]
        if unknown:
            raise KeyError(f"Unknown roots {unknown}; choose from {list(self.roots)}")
        reached: set[int] = set()
        stack = [self.roots[label] for label in roots]
        while stack:
            node_id = stack.pop()
            if node_id not in reached:
                reached.add(node_id)
                stack.extend(self.nodes[node_id].children)
        return GraphView(
            (node for node in self.nodes.values() if node.id in reached),
            {label: self.roots[label] for label in roots},
            self.name,
            self.stage,
        )

    def _namespaces(self) -> dict[int, tuple[str, ...]]:
        """Namespace of each node, from the named nodes dominating it."""
        # Equations whose right-hand sides lower to one node share its label.
        shared: dict[int, list[str]] = {}
        for label, node_id in self.roots.items():
            shared.setdefault(node_id, []).append(label)
        root_labels = {
            node_id: " & ".join(labels) for node_id, labels in shared.items()
        }
        parents: dict[int, list[int]] = {node_id: [] for node_id in self.nodes}
        for node in self.nodes.values():
            for child in node.children:
                parents[child].append(node.id)
        # A virtual root above every root keeps the dominator tree connected.
        virtual = -1
        idom = {virtual: virtual}
        depth = {virtual: 0}

        def common(a: int, b: int) -> int:
            while a != b:
                if depth[a] < depth[b]:
                    a, b = b, a
                a = idom[a]
            return a

        for node_id in reversed(list(self.nodes)):
            sources = [p for p in parents[node_id] if p in idom]
            if node_id in root_labels or not sources:
                sources.append(virtual)
            dominator = sources[0]
            for source in sources[1:]:
                dominator = common(dominator, source)
            idom[node_id] = dominator
            depth[node_id] = depth[dominator] + 1

        namespaces: dict[int, tuple[str, ...]] = {virtual: ()}
        # A name given to two nodes under one namespace still makes two groups.
        claimed: dict[tuple[str, ...], int] = {}
        for node_id in reversed(list(self.nodes)):
            outer = namespaces[idom[node_id]]
            label = root_labels.get(node_id) or self.nodes[node_id].name
            is_group = node_id in root_labels or (
                label is not None
                and self.nodes[node_id].category in {"function", "operator"}
            )
            if not (is_group and label):
                namespaces[node_id] = outer
                continue
            path = (*outer, _segment(label))
            if claimed.setdefault(path, node_id) != node_id:
                path = (*outer, _segment(f"{label} #{node_id}"))
            namespaces[node_id] = path
        del namespaces[virtual]
        return namespaces

    def label(self, node: GraphNode) -> str:
        """A short display label: the name of a leaf, else the node kind."""
        if not node.children and node.name:
            return node.name
        if node.kind == "InputParameter":
            return node.detail
        return node.kind

    def folded_constants(self) -> dict[int, str]:
        """Every constant node, which folds into its parents' labels, with its text."""
        return {
            node.id: _constant_text(node)
            for node in self.nodes.values()
            if node.category == "constant"
        }

    def drawn_nodes(self) -> list[GraphNode]:
        """The nodes a renderer draws: all but the folded constants, roots excepted."""
        roots = set(self.roots.values())
        return [
            node
            for node in self.nodes.values()
            if node.category != "constant" or node.id in roots
        ]

    def to_dot(
        self,
        *,
        collapse_depth: int | None = None,
        fold_constants: bool = True,
        show_values: bool = False,
        font: str = "Helvetica",
    ) -> str:
        """Graphviz DOT source for the graph, data flowing top to bottom.

        A node whose operand order matters numbers its operands from 0: a folded constant
        in its label, an incoming edge at its head.

        Parameters
        ----------
        collapse_depth : int, optional
            Draw namespaces nested deeper than this as one box each; ``0`` gives one box
            per equation. Everything is drawn by default.
        fold_constants : bool, optional
            Whether to fold constant leaves into their parents' labels.
        show_values : bool, optional
            Whether to print each node's largest magnitude under its label.
        font : str, optional
            Font for every label.

        Returns
        -------
        str
        """
        folded = self.folded_constants() if fold_constants else {}
        visible = self.drawn_nodes() if fold_constants else list(self.nodes.values())

        def representative(node_id: int) -> str:
            namespace = self.namespaces[node_id]
            if collapse_depth is not None and len(namespace) > collapse_depth:
                return _dot_id("group", *namespace[: collapse_depth + 1])
            return _dot_id("node", str(node_id))

        groups: Counter[tuple[str, ...]] = Counter()
        members: dict[tuple[str, ...], list[str]] = {}
        statements: list[str] = []
        for node in visible:
            namespace = self.namespaces[node.id]
            if collapse_depth is not None and len(namespace) > collapse_depth:
                key = namespace[: collapse_depth + 1]
                if not groups[key]:
                    members.setdefault(key[:-1], []).append(representative(node.id))
                groups[key] += 1
                continue
            members.setdefault(namespace, []).append(representative(node.id))
            statements.append(
                f"{representative(node.id)} "
                f"[{self._dot_node_style(node, folded, show_values)}];"
            )
        for key, count in groups.items():
            label = (
                f"<<B>{html.escape(key[-1], quote=False)}</B><BR/>"
                f'<FONT POINT-SIZE="9" COLOR="{SECONDARY_INK}">{count} nodes</FONT>>'
            )
            statements.append(
                f"{_dot_id('group', *key)} [label={label}, shape=box, "
                f'style="rounded,filled", fillcolor="#f9f9f9", '
                f'color="{SECONDARY_INK}", penwidth=1.2];'
            )

        # The operand positions each edge feeds, where its target numbers them.
        edges: dict[tuple[str, str], list[int]] = {}
        for node in visible:
            target = representative(node.id)
            drawn_alone = target == _dot_id("node", str(node.id))
            numbered = drawn_alone and _numbers_operands(node)
            for position, child in node.split_operands(folded)[1]:
                source = representative(child)
                if source == target:
                    continue
                positions = edges.setdefault((source, target), [])
                if numbered:
                    positions.append(position)
        lines = [
            "digraph G {",
            (
                f'  graph [rankdir=TB, fontname="{font}", nodesep=0.2, '
                'ranksep=0.3, bgcolor="white", compound=true];'
            ),
            (
                f'  node [fontname="{font}", fontsize=11, fontcolor="{INK}", '
                'margin="0.08,0.04", height=0.3];'
            ),
            (
                f'  edge [color="{SECONDARY_INK}", arrowsize=0.5, penwidth=0.8, '
                f'labelfontname="{font}", labelfontsize=8, '
                f'labelfontcolor="{SECONDARY_INK}"];'
            ),
            *(f"  {statement}" for statement in statements),
            *_dot_clusters(members),
            *(f"  {_dot_edge(*edge, positions)}" for edge, positions in edges.items()),
            "}",
        ]
        return "\n".join(lines)

    def _dot_node_style(
        self, node: GraphNode, folded: Mapping[int, str], show_values: bool
    ) -> str:
        """DOT attributes for one node."""
        title = self.label(node)
        lines = [f"<B>{html.escape(title, quote=False)}</B>"]
        detail = node.detail if title != node.detail else ""
        numbered = _numbers_operands(node)
        operands = [
            f"{position}: {text}" if numbered else text
            for position, text in node.split_operands(folded)[0].items()
        ]
        extra = ", ".join(filter(None, [detail, *operands]))
        if node.kind == "StateVector" and node.name:
            extra = node.detail
        if extra:
            lines.append(_small(extra))
        largest = node.value_summary.get("max |value|")
        if show_values and largest is not None:
            lines.append(_small(f"‖v‖∞ = {format_number(largest)}"))
        border, fill = CATEGORY_STYLES[node.category]
        shape = "ellipse" if node.category == "operator" else "box"
        style = '"filled"' if shape == "ellipse" else '"rounded,filled"'
        return (
            f"label=<{'<BR/>'.join(lines)}>, shape={shape}, style={style}, "
            f'color="{border}", fillcolor="{fill}"'
        )

    def render(self, path: str | Path, **dot_options: Unpack[_DotOptions]) -> Path:
        """Render :meth:`to_dot` with Graphviz to ``path``, in the format its suffix names.

        Parameters
        ----------
        path : str or path
            Output file, e.g. ``"dfn.svg"`` or ``"dfn.pdf"``.
        **dot_options
            Passed to :meth:`to_dot`.

        Returns
        -------
        pathlib.Path
            The written file.

        Raises
        ------
        FileNotFoundError
            If Graphviz's ``dot`` executable is not on the path.
        """
        dot = shutil.which("dot")
        if dot is None:
            raise FileNotFoundError("Rendering needs Graphviz's `dot` executable")
        path = Path(path)
        subprocess.run(
            [dot, f"-T{path.suffix.lstrip('.') or 'svg'}", "-o", str(path)],
            input=self.to_dot(**dot_options).encode(),
            check=True,
        )
        return path


def _ordered_inputs(
    model: pybamm.BaseModel, inputs: Mapping[str, npt.ArrayLike]
) -> dict[str, npt.ArrayLike]:
    """``inputs`` in the order a solve stacks them, sorted by name.

    Raises
    ------
    :class:`pybamm.SolverError`
        If an input is missing, unknown to the model, or of the wrong size.
    """
    from pybamm.solvers.base_solver import validate_rust_input_widths
    from pybamm.solvers.rust_lowering import rust_input_parameter_widths

    names = sorted(rust_input_parameter_widths(model))
    unknown = sorted(set(inputs) - set(names))
    if unknown:
        raise pybamm.SolverError(f"The model has no input parameters {unknown}")
    missing = [name for name in names if inputs.get(name) is None]
    if missing:
        raise pybamm.SolverError(f"No value for input parameters {missing}")
    # Initial conditions evaluate with scalar numbers or 1D arrays before packing.
    ordered: dict[str, npt.ArrayLike] = {}
    for name in names:
        try:
            value = np.asarray(inputs[name])
        except (TypeError, ValueError) as error:
            raise pybamm.SolverError(
                f"Input '{name}' must be a regular array of real numbers"
            ) from error
        if value.dtype.kind not in "biuf":
            raise pybamm.SolverError(f"Input '{name}' must contain real numbers")
        values = value.astype(np.float64, copy=False).ravel()
        ordered[name] = values.item() if values.size == 1 else values
    validate_rust_input_widths(model, ordered)
    return ordered


def _equations_and_states(
    model: pybamm.BaseModel,
) -> tuple[dict[str, pybamm.Symbol], dict[tuple[int, int], str]]:
    """The model's discretised equations by label, and its state names by slice of ``y``.

    Both are empty for a loaded model, which keeps only its concatenated equations.
    """
    if model.y_slices is None:
        return {}, {}
    equations = {}
    names = {}
    blocks = (("rhs", model.rhs), ("algebraic", model.algebraic))
    counts = Counter(variable.name for _, mapping in blocks for variable in mapping)
    suffixes: Counter[str] = Counter()
    for block, mapping in blocks:
        for variable, equation in mapping.items():
            name = variable.name
            if counts[name] > 1:
                # Reserve existing names such as "x (1)" before numbering duplicates.
                while name in counts:
                    suffixes[variable.name] += 1
                    name = f"{variable.name} ({suffixes[variable.name]})"
            names[variable] = name
            equations[f"{block}: {name}"] = equation
    states = {
        (s.start, s.stop): names.get(variable, variable.name)
        for variable, slices in model.y_slices.items()
        for s in slices
    }
    return equations, states


def _named_nodes(
    model: pybamm.BaseModel,
    lowering: RustModelLowering,
    states: Mapping[tuple[int, int], str],
    name_variables: bool,
) -> list[tuple[Expr, list[str]]]:
    """The lowered nodes the model names: states, interpolants and, optionally, variables.

    Every node holding a name another node shares, e.g. an interpolant called twice, is
    numbered by the order the residual reaches them, which every stage shares: ``OCP (1)``,
    ``OCP (2)``.
    """
    from pybamm.solvers.rust_lowering import residual_symbol

    named: dict[int, tuple[Expr, list[str]]] = {}
    owners: dict[str, list[int]] = {}

    def add(expr: Expr | None, name: str) -> None:
        if expr is None:
            return
        holders = owners.setdefault(name, [])
        if expr.id not in holders:
            holders.append(expr.id)
        names = named.setdefault(expr.id, (expr, []))[1]
        if name not in names:
            names.append(name)

    for symbol in residual_symbol(model).pre_order(unique=True):
        if isinstance(symbol, pybamm.StateVector):
            found = [states.get((s.start, s.stop)) for s in symbol.y_slices]
            if all(found):
                add(lowering.lowered(symbol), " + ".join(found))
        elif isinstance(symbol, pybamm.Interpolant):
            add(lowering.lowered(symbol), symbol.name)
    if name_variables:
        # A loaded model keeps only the variables it was saved with, already processed
        names = dict.fromkeys([*model.variables, *model.get_processed_variables_dict()])
        for name in names:
            symbol = model.get_processed_variable_or_event(name)
            # A constant is a node any expression may share, so it names no variable
            if not symbol.is_constant():
                add(lowering.lowered(symbol), name)

    def label(expr: Expr, name: str) -> str:
        holders = owners[name]
        return name if len(holders) == 1 else f"{name} ({holders.index(expr.id) + 1})"

    # Numbered only now, once every holder of each name is known
    return [
        (expr, [label(expr, name) for name in names]) for expr, names in named.values()
    ]


def _numbers_operands(node: GraphNode) -> bool:
    """Whether a drawing of ``node`` numbers its operands, whose order matters."""
    return len(node.children) > 1 and node.kind not in _COMMUTATIVE


def _constant_text(node: GraphNode) -> str:
    """How a folded constant reads in its parent's label."""
    if node.kind == "Scalar":
        return node.detail
    if node.kind == "SparseMatrix":
        return f"sparse {node.detail}"
    if node.kind == "ZeroVector":
        return f"zeros[{node.detail}]"
    return f"array[{node.detail}]"


def _dot_clusters(members: Mapping[tuple[str, ...], list[str]]) -> list[str]:
    """Nested DOT clusters, one per namespace, holding their members."""
    children: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    for namespace in members:
        for depth in range(1, len(namespace) + 1):
            children.setdefault(namespace[: depth - 1], set()).add(namespace[:depth])

    def emit(namespace: tuple[str, ...], indent: str) -> list[str]:
        body = [f"{indent}{member};" for member in members.get(namespace, [])]
        for child in sorted(children.get(namespace, ())):
            body.extend(emit(child, indent + "  "))
        if not namespace:
            return body
        return [
            f"{indent[:-2]}subgraph {_dot_id('cluster', *namespace)} {{",
            (
                f"{indent}label=<{html.escape(namespace[-1], quote=False)}>; "
                f'labeljust="l"; fontsize=10; fontcolor="{SECONDARY_INK}";'
            ),
            f'{indent}style="rounded,filled"; color="#c2c2c2"; fillcolor="#f9f9f9";',
            *body,
            f"{indent[:-2]}}}",
        ]

    return emit((), "  ") if children else []


def _dot_edge(source: str, target: str, positions: list[int]) -> str:
    """A DOT edge, its head labelled with the operand positions it feeds, if any."""
    if not positions:
        return f"{source} -> {target};"
    return f'{source} -> {target} [headlabel="{",".join(map(str, positions))}"];'


def _segment(label: str) -> str:
    """``label`` as one namespace segment, with no separator in it."""
    return label.replace("/", "|")


def _dot_id(prefix: str, *parts: str) -> str:
    """A quoted DOT identifier built from ``parts``."""
    text = "/".join((prefix, *parts)).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def _small(text: str) -> str:
    """``text`` as a secondary line of a Graphviz HTML-like label."""
    escaped = html.escape(text, quote=False)
    return f'<FONT POINT-SIZE="9" COLOR="{SECONDARY_INK}">{escaped}</FONT>'
