from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

import pybamm

if TYPE_CHECKING:
    from pybamm.rust import BlockAnalysis


@dataclass(frozen=True)
class Stage:
    """
    A stage of a preconditioner, with settings for how it is solved.

    Parameters
    ----------
    index : int, optional
        Position of the stage. Stages are eliminated by Schur complement in
        increasing order, and the last stage is solved on the remaining Schur
        complement. ``None`` (the default) is the last stage.
    composition : str, optional
        How the blocks of the stage are combined: ``"additive"`` (block Jacobi,
        the default) or ``"multiplicative"`` (block Gauss-Seidel, in the order
        their variables are listed in the preconditioner).
    schur_complement : str, optional
        How eliminating this stage forms the Schur complement of the later
        stages: ``"exact"`` (the default, using the stage's block solvers),
        ``"diagonal"`` (using the diagonal of the stage's block) or ``"none"``
        (keeping only the later stages' own block).
    """

    index: int | None = None
    composition: str = "additive"
    schur_complement: str = "exact"

    def __post_init__(self):
        if self.index is not None and type(self.index) is not int:
            raise pybamm.OptionError(
                f"A preconditioner stage must be an integer, not {self.index!r}."
            )
        for name, choices in (
            ("composition", ("additive", "multiplicative")),
            ("schur_complement", ("exact", "diagonal", "none")),
        ):
            if getattr(self, name) not in choices:
                raise pybamm.OptionError(
                    f"Unknown stage {name} '{getattr(self, name)}'. "
                    f"Use one of {', '.join(map(repr, choices))}."
                )


@dataclass(frozen=True)
class BlockSolver(ABC):
    """
    Base class for the solver applied to one block of a preconditioner.

    A preconditioner maps state variable names to block solvers (see
    :attr:`pybamm.BaseModel.default_preconditioner`), one block for each variable.

    Parameters
    ----------
    stage : int or :class:`Stage`, optional
        The stage of the variable. An integer is the stage with that index, and
        ``None`` (the default) the last one, with the settings its other variables
        give it.
    """

    stage: int | Stage | None = None

    def __post_init__(self):
        if not isinstance(self.stage, Stage):
            Stage(self.stage)

    @abstractmethod
    def specification(self) -> dict[str, Any]:
        """
        What the Rust core makes the solver from.

        Returns
        -------
        dict
            The ``"solver"``: a built-in one's name, with its settings, or the
            ``ExternalBlockSolver`` of another Rust extension.
        """

    def to_json(self) -> dict[str, Any]:
        """The solver's fields, for serialisation."""
        return dataclasses.asdict(self)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> BlockSolver:
        del snippet["children"]
        if isinstance(snippet["stage"], dict):
            snippet["stage"] = Stage(**snippet["stage"])
        return cls(**snippet)


@dataclass(frozen=True)
class LU(BlockSolver):
    """Sparse direct LU factorisation of the block, with partial pivoting."""

    def specification(self) -> dict[str, Any]:
        return {"solver": "lu"}


@dataclass(frozen=True)
class ILU(BlockSolver):
    """
    Incomplete LU factorisation of the block.

    Parameters
    ----------
    fill : int, optional
        Level of fill, k in ILU(k). Default is 0.
    stage : int or :class:`Stage`, optional
        See :class:`BlockSolver`.
    """

    fill: int = 0

    def __post_init__(self):
        super().__post_init__()
        if type(self.fill) is not int or self.fill < 0:
            raise pybamm.OptionError(
                f"The ILU fill level must be a non-negative integer, not {self.fill!r}."
            )

    def specification(self) -> dict[str, Any]:
        return {"solver": "ilu", "fill": self.fill}


@dataclass(frozen=True)
class Jacobi(BlockSolver):
    """Inverse of the diagonal of the block."""

    def specification(self) -> dict[str, Any]:
        return {"solver": "ilu", "bandwidth": 0}


@dataclass(frozen=True)
class Tridiagonal(BlockSolver):
    """
    Inverse of the tridiagonal part of the block, in the order of its states.
    """

    def specification(self) -> dict[str, Any]:
        return {"solver": "ilu", "bandwidth": 1}


def compile_stages(
    model: pybamm.BaseModel, preconditioner: dict[str, BlockSolver]
) -> list[dict[str, Any]]:
    """
    The stages of a discretised model's preconditioner, in the order they are eliminated.

    Each is a dict of its settings and its ``"blocks"``, which have a ``"solver"`` and the
    ``[start, stop)`` runs of their ``"states"``.
    """
    states: dict[str, list[list[int]]] = {}
    for variable in [*model.rhs, *model.algebraic]:
        states.setdefault(variable.name, []).extend(
            [run.start, run.stop] for run in model.y_slices[variable]
        )
    blocks: list[dict[str, Any]] = []
    for name, solver in preconditioner.items():
        if name not in states:
            close = pybamm.FuzzyDict(states).get_best_matches(name)
            raise pybamm.ModelError(
                f"'{name}' has a preconditioner but is not a state variable of the "
                f"model. Close matches: {close}."
            )
        if not isinstance(solver, BlockSolver):
            raise pybamm.OptionError(
                f"The preconditioner of '{name}' must be a block solver, such as "
                f"pybamm.preconditioners.LU(), not {solver!r}."
            )
        blocks.append({"solver": solver, "states": states.pop(name)})
    if states:
        others = [run for runs in states.values() for run in runs]
        blocks.append({"solver": LU(), "states": others})

    settings: dict[int | None, Stage] = {}
    stages: dict[int | None, list[dict[str, Any]]] = {}
    for block in blocks:
        index = block["solver"].stage
        if isinstance(index, Stage):
            stage, index = index, index.index
            if settings.setdefault(index, stage) != stage:
                raise pybamm.ModelError(
                    f"Preconditioner stage {index} has conflicting settings: "
                    f"{settings[index]} and {stage}."
                )
        stages.setdefault(index, []).append(block)
    return [
        dataclasses.asdict(settings.get(index, Stage(index)))
        | {"blocks": stages[index]}
        for index in sorted(stages, key=lambda index: (index is None, index))
    ]


def analyse(
    stages: list[dict[str, Any]] | None,
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int64],
) -> BlockAnalysis:
    """Analyse compiled stages against the iteration matrix's sorted CSC pattern."""
    from pybamm import rust

    if stages is None:  # the model was saved by an older version
        block = {"solver": LU(), "states": [[0, len(indptr) - 1]]}
        stages = [dataclasses.asdict(Stage()) | {"blocks": [block]}]
    specifications = [
        {
            **stage,
            "blocks": [
                block | block["solver"].specification() for block in stage["blocks"]
            ],
        }
        for stage in stages
    ]
    # A solver from another Rust extension works only with that extension's analysis
    solvers = [block["solver"] for stage in specifications for block in stage["blocks"]]
    external = next((s for s in solvers if not isinstance(s, str)), rust)
    return external.BlockAnalysis(specifications, indptr, indices)
