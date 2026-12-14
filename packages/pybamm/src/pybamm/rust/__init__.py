"""Access point for the compiled Rust extension; import from here, not ``_core``."""

from __future__ import annotations

from pybamm.rust._core import (
    BlockAnalysis,
    BlockPreconditioner,
    CompiledFunction,
    CompiledJacobian,
    CompiledModel,
    DagView,
    Expr,
    ExprGraph,
    IntegrationError,
    InvalidInputError,
    PreparedSolver,
    SolveOutcome,
    SolverStatistics,
    UnsupportedExpressionError,
    default_solver_options,
    example_block_solver,
)

__all__ = [
    "BlockAnalysis",
    "BlockPreconditioner",
    "CompiledFunction",
    "CompiledJacobian",
    "CompiledModel",
    "DagView",
    "Expr",
    "ExprGraph",
    "IntegrationError",
    "InvalidInputError",
    "PreparedSolver",
    "SolveOutcome",
    "SolverStatistics",
    "UnsupportedExpressionError",
    "default_solver_options",
    "example_block_solver",
]
