"""The instruction tape a Rust expression graph compiles to."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

import pybamm
from pybamm.rust.inspection._style import CATEGORY_STYLES, SECONDARY_INK, category

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from pybamm.rust.inspection.graph import GraphNode, GraphView

# A buffer window, `(offset, length)`.
Window: TypeAlias = tuple[int, int]


@dataclass(frozen=True)
class TapeInstruction:
    """One instruction of a compiled tape.

    Parameters
    ----------
    index : int
        Position in the tape.
    op : str
        The operation, e.g. ``"Mul"`` or ``"LoadStateVector"``.
    detail : str
        Its operands in brief, e.g. ``"y[0:20]"``.
    writes : tuple of int, optional
        ``(offset, length)`` of the buffer window it writes; ``None`` for a ``Dispatch``.
    reads : tuple of tuple of int
        ``(offset, length)`` of each buffer window it reads.
    deps : tuple of int
        Writer of each non-empty read, in operand order, including repeated writers.
    node : int, optional
        The graph node it lowers, when known.
    """

    index: int
    op: str
    detail: str
    writes: Window | None
    reads: tuple[Window, ...]
    deps: tuple[int, ...]
    node: int | None

    @property
    def category(self) -> str:
        """Colour category: state, input, function, constant or operator."""
        return category(self.op)


class TapeView:
    """A compiled instruction tape, linked back to the graph it lowers.

    The tape runs in order from instruction 0. Each instruction reads buffer windows that
    earlier ones wrote and writes one window, so values flow from the loads of states,
    inputs and constants at the start to the result in ``output`` at the end. A split
    tape runs its primal section once, then its tangent section once per seed.

    Parameters
    ----------
    instructions : list of :class:`TapeInstruction`
        The instructions, in evaluation order.
    buffer_size : int
        Elements in the evaluation buffer.
    output : tuple of int
        ``(offset, length)`` of the window holding the result.
    tangent_start : int, optional
        Where the tangent section of a split tape starts.
    graph : :class:`GraphView`, optional
        The graph the tape lowers, which names and groups its instructions.
    """

    def __init__(
        self,
        instructions: list[TapeInstruction],
        buffer_size: int,
        output: Window,
        tangent_start: int | None = None,
        graph: GraphView | None = None,
    ):
        self.instructions: list[TapeInstruction] = instructions
        self.buffer_size: int = buffer_size
        self.output: Window = output
        self.tangent_start: int | None = tangent_start
        self.graph: GraphView | None = graph

    def node(self, instruction: TapeInstruction) -> GraphNode | None:
        """The graph node ``instruction`` lowers, when known."""
        if self.graph is None or instruction.node is None:
            return None
        return self.graph.nodes.get(instruction.node)

    def namespace(self, instruction: TapeInstruction) -> tuple[str, ...]:
        """The namespace of the node ``instruction`` lowers, or none."""
        if self.graph is None or instruction.node is None:
            return ()
        return self.graph.namespaces.get(instruction.node, ())

    def live_until(self) -> list[int]:
        """For each instruction, the last instruction that reads what it wrote."""
        last = [instruction.index for instruction in self.instructions]
        for instruction in self.instructions:
            for dep in instruction.deps:
                last[dep] = max(last[dep], instruction.index)
        # The result stays live past the end, for the caller to read.
        for instruction in reversed(self.instructions):
            if instruction.writes == self.output:
                last[instruction.index] = len(self.instructions)
                break
        return last

    def op_counts(self) -> dict[str, int]:
        """Number of instructions of each operation, most common first."""
        return dict(Counter(i.op for i in self.instructions).most_common())

    def summary(self) -> str:
        """Instruction count, buffer size and sections, in one line."""
        parts = [
            f"{len(self.instructions)} instructions",
            f"buffer of {self.buffer_size} values",
        ]
        if self.tangent_start is not None:
            parts.append(
                f"{self.tangent_start} primal, "
                f"{len(self.instructions) - self.tangent_start} tangent"
            )
        return ", ".join(parts)

    def to_text(self) -> str:
        """The tape as an aligned listing, one instruction per line, top to bottom."""
        rows = [("#", "op", "writes", "reads", "detail", "namespace")]
        for instruction in self.instructions:
            if instruction.index == self.tangent_start:
                rows.append(("", "-- tangent section --", "", "", "", ""))
            reads = [window_text(read) for read in instruction.reads]
            if len(reads) > 3:
                reads = [*reads[:3], f"+{len(reads) - 3} more"]
            rows.append(
                (
                    str(instruction.index),
                    instruction.op,
                    window_text(instruction.writes),
                    " ".join(reads),
                    instruction.detail,
                    " / ".join(self.namespace(instruction)),
                )
            )
        widths = [max(len(row[column]) for row in rows) for column in range(5)]
        return "\n".join(
            "  ".join(
                [cell.ljust(width) for cell, width in zip(row, widths, strict=False)]
                + [row[5]]
            ).rstrip()
            for row in rows
        )

    def plot_buffer(self, ax: Axes | None = None) -> Axes:
        """Draw each write's buffer window over the instructions it stays live for.

        Time runs left to right, in execution order, and the buffer bottom to top. Each
        bar starts at the instruction that writes a window and ends at its last read, so
        bars sharing a height show the buffer reused.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; a new figure by default.

        Returns
        -------
        matplotlib.axes.Axes
        """
        plt = pybamm.import_optional_dependency("matplotlib.pyplot")
        collections = pybamm.import_optional_dependency("matplotlib.collections")
        patches = pybamm.import_optional_dependency("matplotlib.patches")
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4.5))
        live_until = self.live_until()
        rectangles: dict[str, list] = {name: [] for name in CATEGORY_STYLES}
        for instruction in self.instructions:
            if instruction.writes is None or instruction.writes[1] == 0:
                continue
            offset, length = instruction.writes
            span = live_until[instruction.index] - instruction.index + 1
            rectangles[instruction.category].append(
                patches.Rectangle((instruction.index, offset), span, length)
            )
        handles = []
        for name, patch_list in rectangles.items():
            if not patch_list:
                continue
            colour = CATEGORY_STYLES[name][0]
            # A thin surface-coloured edge keeps neighbouring windows apart.
            ax.add_collection(
                collections.PatchCollection(
                    patch_list, facecolor=colour, edgecolor="white", linewidth=0.4
                )
            )
            handles.append(patches.Patch(facecolor=colour, label=name))
        ax.set_xlim(0, len(self.instructions) + 1)
        ax.set_ylim(0, max(self.buffer_size, 1))
        ax.set_xlabel("Instruction, in execution order →")
        ax.set_ylabel("Buffer offset")
        if self.tangent_start is not None:
            ax.axvline(self.tangent_start, color=SECONDARY_INK, ls="--", lw=1)
            ax.annotate(
                "tangent section",
                (self.tangent_start, max(self.buffer_size, 1)),
                xytext=(4, -12),
                textcoords="offset points",
                color=SECONDARY_INK,
                fontsize=9,
            )
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=9)
        return ax


def window_text(window: Window | None) -> str:
    """``window`` as a ``[start:end]`` slice, or empty for none."""
    return "" if window is None else f"[{window[0]}:{window[0] + window[1]}]"
