"""Hand-maintained stubs for ``pybamm.rust._core``, checked by ``mypy.stubtest``."""

from collections.abc import Callable, Mapping, Sequence
from os import PathLike
from typing import Literal, Protocol, SupportsIndex, TypeAlias, TypedDict, final

import numpy as np
import numpy.typing as npt
from scipy.sparse import csc_matrix
from typing_extensions import CapsuleType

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
    "_pool_ids",
    "default_solver_options",
    "example_block_solver",
]

_FloatArray: TypeAlias = npt.NDArray[np.float64]
_RealArray: TypeAlias = npt.NDArray[np.bool_ | np.integer | np.floating]
_IntegerArray: TypeAlias = npt.NDArray[np.integer]

class _SupportsRealArray(Protocol):
    def __array__(self) -> _RealArray: ...

class _SupportsIntegerArray(Protocol):
    def __array__(self) -> _IntegerArray: ...

# One input's value: a real number, or a real array or sequence of any shape.
_RealScalar: TypeAlias = float | np.bool_ | np.integer | np.floating
_ArrayBuffer: TypeAlias = _RealArray | _SupportsRealArray | memoryview
_InputSequence: TypeAlias = Sequence[_RealScalar | _ArrayBuffer | _InputSequence]
_InputValue: TypeAlias = _RealScalar | _InputSequence | _ArrayBuffer
# Array arguments take any real array-like, read in place when it is contiguous float64.
_RealVector: TypeAlias = Sequence[_RealScalar] | _ArrayBuffer
_RealMatrix: TypeAlias = Sequence[_RealVector] | _ArrayBuffer
_IndexVector: TypeAlias = (
    Sequence[SupportsIndex] | _IntegerArray | _SupportsIntegerArray | memoryview
)
_IndexArray: TypeAlias = npt.NDArray[np.int64]
# The packed parameter vector, or a {name: value} mapping packed on entry.
_Params: TypeAlias = Mapping[str, _InputValue] | _RealVector

class InvalidInputError(ValueError):
    """An argument the Rust backend refuses: a wrong length, shape, dtype or index, an
    invalid tolerance or option, or a malformed expression graph."""

class UnsupportedExpressionError(NotImplementedError):
    """An expression the Rust backend cannot lower; a CasADi-backed model can still run it."""

class IntegrationError(RuntimeError):
    """A solve that could not finish: an integration failure, an integrator that panicked, or
    a worker pool that could not start."""

class _SolverOptions(TypedDict):
    """Integrator tuning dict; every key is required (see ``default_solver_options``)."""

    max_nonlinear_solver_iterations: int
    max_number_timesteps: int
    max_error_test_failures: int
    max_nonlinear_solver_failures: int
    nonlinear_solver_tolerance: float
    min_timestep: float
    max_timestep_growth: float | None
    min_timestep_growth: float | None
    max_timestep_shrink: float | None
    min_timestep_shrink: float | None
    update_jacobian_after_steps: int
    update_rhs_jacobian_after_steps: int
    threshold_to_update_jacobian: float
    threshold_to_update_rhs_jacobian: float
    pi_control_proportional: float
    pi_control_integral: float

class _JacobianStats(TypedDict):
    """Assembly stats returned by :meth:`CompiledModel.jacobian_stats`."""

    n_colors: int
    nnz: int
    n_dense_rows: int
    n_dense_row_candidates: int
    n_constant_entries: int
    n_swept_columns: int
    jac_lane_width: int
    dense_row_entries: int
    dense_row_tape_instructions: int
    split_eval_primal_instructions: int
    split_eval_total_instructions: int
    split_eval_raw_instructions: int
    split_eval_dispatch_count: int
    branch_block_lens: tuple[int, ...]

# `(id, kind, detail, width, children)` of one node.
_NodeRow: TypeAlias = tuple[int, str, str, int, list[int]]
# A buffer window, `(offset, length)`.
_Window: TypeAlias = tuple[int, int]
# `(op, detail, writes, reads, deps, node)` of one instruction.
_InstructionRow: TypeAlias = tuple[
    str, str, _Window | None, list[_Window], list[int], int | None
]

class _Tape(TypedDict):
    """The tape returned by :meth:`DagView.tape`, instructions in evaluation order."""

    instructions: list[_InstructionRow]
    buffer_size: int
    output: _Window
    tangent_start: int | None

_Stage: TypeAlias = Literal["built", "simplified", "jvp_y", "jvp_p"]

@final
class DagView:
    """An expression graph at one compilation stage, holding only what its roots reach."""

    @property
    def stage(self) -> _Stage:
        """The stage: ``"built"``, ``"simplified"``, ``"jvp_y"`` or ``"jvp_p"``."""

    @property
    def roots(self) -> list[int]:
        """Each root's node in this view, in the order the roots were given."""

    @property
    def tracked(self) -> list[int]:
        """Each tracked node's node in this view, in the order they were given."""

    @property
    def tracked_tangents(self) -> list[int]:
        """At a tangent stage, each tracked node's tangent in this view; otherwise empty."""

    def nodes(self) -> list[_NodeRow]:
        """``(id, kind, detail, width, children)`` of each node the roots reach, children
        first."""

    def node_values(
        self,
        t: float,
        y: _RealVector,
        y_dot: _RealVector,
        inputs: _RealVector,
        vy: _RealVector | None = None,
        vp: _RealVector | None = None,
    ) -> list[_FloatArray | None]:
        """The value of each node the roots reach at one point, in :meth:`nodes` order;
        ``None`` for a constant matrix.

        A tangent stage also reads ``vy`` (states) or ``vp`` (one value per parameter registered
        when the view was built, shared by all components of a vector parameter).
        """

    def tape(self) -> _Tape:
        """The tape the first root compiles to; a tangent stage's is the full JVP, split
        into primal and tangent sections.

        Each instruction is ``(op, detail, writes, reads, deps, node)``: windows are
        ``(offset, length)``, ``writes`` is ``None`` for a ``Dispatch``, ``deps`` gives the writer
        of each non-empty read in order, and ``node`` the node it lowers, when known.
        """

@final
class ExprGraph:
    """Arena of expression nodes; the build surface for every compiled artifact."""

    def __new__(cls) -> ExprGraph: ...
    @property
    def n_nodes(self) -> int:
        """Number of nodes in the expression arena."""

    def n_inputs(self) -> int:
        """Total packed width of every registered input (sum of widths, not names)."""

    def scalar(self, value: float) -> Expr: ...
    def time(self) -> Expr: ...
    def state_vector(self, start: int, end: int) -> Expr: ...
    def state_vector_dot(self, start: int, end: int) -> Expr: ...
    def input_parameter(self, name: str, width: int = 1) -> Expr:
        """Register a named input, or look up its node; a lookup must repeat the width."""

    def input_index(self, name: str) -> int | None:
        """Registration index of a registered input, or ``None`` for an unknown name."""

    def array(self, data: _RealVector) -> Expr: ...
    def dense_matrix(self, data: _RealVector, rows: int, cols: int) -> Expr:
        """Dense matrix constant from flat row-major ``data``."""

    def sparse_matrix(
        self,
        indptr: _IndexVector,
        indices: _IndexVector,
        data: _RealVector,
        rows: int,
        cols: int,
    ) -> Expr:
        """CSR matrix constant."""

    def add(self, a: Expr, b: Expr) -> Expr: ...
    def sub(self, a: Expr, b: Expr) -> Expr: ...
    def mul(self, a: Expr, b: Expr) -> Expr: ...
    def div(self, a: Expr, b: Expr) -> Expr: ...
    def neg(self, a: Expr) -> Expr: ...
    def abs(self, a: Expr) -> Expr: ...
    def pow(self, a: Expr, b: Expr) -> Expr: ...
    def sqrt(self, a: Expr) -> Expr: ...
    def exp(self, a: Expr) -> Expr: ...
    def log(self, a: Expr) -> Expr: ...
    def sin(self, a: Expr) -> Expr: ...
    def cos(self, a: Expr) -> Expr: ...
    def tanh(self, a: Expr) -> Expr: ...
    def sinh(self, a: Expr) -> Expr: ...
    def cosh(self, a: Expr) -> Expr: ...
    def arcsinh(self, a: Expr) -> Expr: ...
    def arctan(self, a: Expr) -> Expr: ...
    def erf(self, a: Expr) -> Expr: ...
    def sign(self, a: Expr) -> Expr: ...
    def floor(self, a: Expr) -> Expr: ...
    def ceiling(self, a: Expr) -> Expr: ...
    def max_reduce(self, a: Expr) -> Expr: ...
    def min_reduce(self, a: Expr) -> Expr: ...
    def matmul(self, a: Expr, b: Expr) -> Expr: ...
    def minimum(self, a: Expr, b: Expr) -> Expr: ...
    def maximum(self, a: Expr, b: Expr) -> Expr: ...
    def modulo(self, a: Expr, b: Expr) -> Expr: ...
    def hypot(self, a: Expr, b: Expr) -> Expr: ...
    def equal_heaviside(self, a: Expr, b: Expr) -> Expr: ...
    def not_equal_heaviside(self, a: Expr, b: Expr) -> Expr: ...
    def equality(self, a: Expr, b: Expr) -> Expr: ...
    def index(self, child: Expr, start: int, end: int) -> Expr: ...
    def concat(self, children: Sequence[Expr]) -> Expr: ...
    def conditional(self, selector: Expr, branches: Sequence[Expr]) -> Expr:
        """Branch ``i`` is active when ``i - 0.5 < selector < i + 0.5`` (1-based).

        With no branch active (a selector out of range, exactly ``i + 0.5``, or NaN),
        the result is zero.
        """

    def interpolant_1d_linear(
        self,
        x_data: _RealVector,
        y_data: Expr | _RealVector,
        child: Expr,
    ) -> Expr:
        """``y_data`` is numbers, or one ``Expr`` with an element per knot."""

    def interpolant_1d_cubic(
        self, breakpoints: _RealVector, coeffs: _RealVector, child: Expr
    ) -> Expr:
        """``coeffs`` is flat row-major ``[c0..c3]`` groups, one per segment."""

    def interpolant_nd(
        self,
        breakpoints: Sequence[_RealVector] | _RealArray,
        coeffs: _RealVector,
        order: int,
        children: Sequence[Expr],
    ) -> Expr:
        """Tensor-product interpolant over 2 or 3 axes; one child per axis."""

    def eval_to_float(
        self,
        expr: Expr,
        t: float,
        y: _RealVector,
        y_dot: _RealVector,
        inputs: _RealVector,
    ) -> float:
        """Evaluate a one-value ``expr`` as built, without simplifying it first.

        A test/debug helper; the buffers may be longer than ``expr`` reads, not shorter.
        """

    def eval_to_array(
        self,
        expr: Expr,
        t: float,
        y: _RealVector,
        y_dot: _RealVector,
        inputs: _RealVector,
    ) -> _FloatArray:
        """Evaluate ``expr`` as built, without simplifying it first.

        A test/debug helper; the buffers may be longer than ``expr`` reads, not shorter.
        """

    def view(
        self,
        roots: Sequence[Expr],
        stage: _Stage = "built",
        track: Sequence[Expr] | None = None,
    ) -> DagView:
        """The graph ``roots`` reach at a compilation ``stage``, carrying ``track`` along.

        Tracked nodes survive every rewrite, so a caller can find them again; a tangent
        stage also tracks their tangents.
        """

    def compile(
        self, expr: Expr, name: str | None = None, n_states: int | None = None
    ) -> CompiledFunction:
        """Compile ``expr`` into an immutable, shareable :class:`CompiledFunction`."""

    def compile_outputs(
        self,
        outputs: dict[str, Expr],
        name: str | None = None,
        n_states: int | None = None,
    ) -> CompiledFunction:
        """Compile named outputs into one shared tape with cross-output CSE."""

    def dump_dag(
        self,
        expr: Expr,
        path: str | PathLike[str],
        model_name: str,
        n_states: int | None = None,
    ) -> None:
        """Write the graph ``expr`` reaches to ``path`` as a core ``DagSnapshot``.

        ``n_states`` overrides the scanned state extent; the packed input width is the
        graph's.
        """

    def __getstate__(self) -> bytes: ...
    def __setstate__(self, state: bytes) -> None: ...

@final
class Expr:
    """Handle to one node in an :class:`ExprGraph`; only combines within its graph."""

    @property
    def id(self) -> int:
        """Raw node id within the owning graph."""

    def __add__(self, other: Expr, /) -> Expr: ...
    def __sub__(self, other: Expr, /) -> Expr: ...
    def __mul__(self, other: Expr, /) -> Expr: ...
    def __truediv__(self, other: Expr, /) -> Expr: ...
    def __pow__(self, other: Expr, modulo: None = None, /) -> Expr: ...
    def __radd__(self, other: Expr, /) -> Expr: ...
    def __rsub__(self, other: Expr, /) -> Expr: ...
    def __rmul__(self, other: Expr, /) -> Expr: ...
    def __rtruediv__(self, other: Expr, /) -> Expr: ...
    def __rpow__(self, other: Expr, modulo: None = None, /) -> Expr: ...
    def __neg__(self) -> Expr: ...

@final
class CompiledFunction:
    """Prepared evaluation artifact for one expression: eval, JVP and jacobians."""

    def __call__(
        self,
        t: float,
        y: _RealVector,
        p: _Params,
        y_dot: _RealVector | None = None,
    ) -> _FloatArray: ...
    def eval(
        self,
        t: float,
        y: _RealVector,
        p: _Params,
        y_dot: _RealVector | None = None,
    ) -> _FloatArray:
        """Alias for :meth:`__call__`."""

    def eval_into(
        self,
        t: float,
        y: _RealVector,
        p: _Params,
        out: _FloatArray,
        y_dot: _RealVector | None = None,
    ) -> None:
        """Evaluate into ``out``, a contiguous, writeable array of ``output_len`` values."""

    def pack(self, mapping: Mapping[str, _InputValue]) -> _FloatArray:
        """Pack a ``{name: value}`` mapping into the stacked input layout."""

    def jvp(
        self,
        t: float,
        y: _RealVector,
        p: _Params,
        vy: _RealVector,
        vp: _RealVector | None = None,
    ) -> _FloatArray:
        """Forward-mode JVP: ``df/dy @ vy`` (+ ``df/dp @ vp`` when given)."""

    def jacobian(self, wrt: Literal["y", "p"] = "y") -> CompiledJacobian:
        """Lazy, cached-per-``wrt`` prepared jacobian."""

    def eval_trajectory(
        self, ts: _RealVector, y_traj: _RealMatrix, p: _Params
    ) -> _FloatArray:
        """Evaluate per time column; returns ``(output_len, n_t)`` F-contiguous."""

    def jvp_trajectory(
        self,
        ts: _RealVector,
        y_traj: _RealMatrix,
        p: _Params,
        vy_traj: _RealMatrix,
        vp: _RealVector | None = None,
    ) -> _FloatArray:
        """Per-column JVP along a trajectory; returns ``(output_len, n_t)``."""

    def eval_trajectory_hermite(
        self,
        t_query: _RealVector,
        ts: _RealVector,
        ys: _RealMatrix,
        yps: _RealMatrix,
        p: _Params,
    ) -> _FloatArray:
        """Cubic-Hermite reconstruct the state at ``t_query``, then evaluate.

        ``ts`` must be finite and strictly increasing.
        """

    @property
    def input_names(self) -> tuple[str, ...]: ...
    @property
    def vp_len(self) -> int:
        """Length of a ``vp`` direction: one entry per input index, not the packed width."""

    @property
    def n_states(self) -> int: ...
    @property
    def output_len(self) -> int: ...
    @property
    def output_names(self) -> tuple[str, ...] | None:
        """Declared output names, or ``None`` if not built from named outputs."""

    @property
    def output_lens(self) -> tuple[int, ...] | None:
        """Rows each declared output owns, ordered as ``output_names``."""

    def split(self, values: _FloatArray) -> list[_FloatArray]:
        """One leading-axis view per declared output, in ``output_names`` order."""

    @property
    def uses_y_dot(self) -> bool: ...
    @property
    def name(self) -> str | None: ...
    @property
    def n_instructions(self) -> int:
        """Tape length excluding conditional branch blocks (one dispatch each)."""

    @property
    def n_instructions_total(self) -> int:
        """Raw tape length, branch blocks included."""

    @property
    def n_dispatches(self) -> int: ...
    @property
    def branch_block_lens(self) -> tuple[int, ...]: ...
    @staticmethod
    def _rebuild(
        graph: ExprGraph,
        root: int,
        name: str | None,
        n_states: int | None,
        vp_len: int,
        output_names: list[str] | None = None,
        output_lens: list[int] | None = None,
    ) -> CompiledFunction: ...
    def __reduce__(
        self,
    ) -> tuple[
        Callable[..., CompiledFunction],
        tuple[
            ExprGraph,
            int,
            str | None,
            int | None,
            int,
            list[str] | None,
            list[int] | None,
        ],
    ]: ...

@final
class CompiledJacobian:
    """Prepared sparse jacobian: colored JVP sweeps assembled into scipy CSC."""

    def __call__(self, t: float, y: _RealVector, p: _Params) -> csc_matrix:
        """Assemble a ``scipy.sparse.csc_matrix`` that owns all of its arrays."""

    def sparsity(self) -> tuple[_IndexArray, _IndexArray]:
        """CSC pattern as ``(indptr, indices)``, in new int64 arrays."""

    @property
    def nnz(self) -> int: ...
    @property
    def shape(self) -> tuple[int, int]: ...
    @property
    def n_colors(self) -> int: ...
    @property
    def n_dense_rows(self) -> int: ...
    @property
    def wrt(self) -> Literal["y", "p"]: ...

@final
class CompiledModel:
    """Compiled DAE bundle: residual/jacobian FFI surface plus shareable views."""

    @staticmethod
    def from_expr(
        graph: ExprGraph,
        expr: Expr,
        mass_data: _RealVector,
        mass_indptr: _IndexVector,
        mass_indices: _IndexVector,
        sens_param_indices: _IndexVector = ...,
        output_exprs: Sequence[Expr] = ...,
        algebraic_expr: Expr | None = None,
        algebraic_variable_indices: _IndexVector = ...,
        event_exprs: Sequence[Expr] = ...,
        upsampling_expr: Expr | None = None,
    ) -> CompiledModel:
        """Build from an rhs expression and a CSR mass matrix."""

    @staticmethod
    def _rebuild(
        graph: ExprGraph,
        rhs_root: int,
        output_roots: Sequence[int],
        event_roots: Sequence[int],
        upsampling_root: int | None,
        algebraic_root: int | None,
        algebraic_variable_indices: _IndexVector,
        mass: tuple[_RealVector, _IndexVector, _IndexVector],
        n_nodes: int,
        sens_param_indices: _IndexVector,
    ) -> CompiledModel:
        """Rebuild from the first ``n_nodes`` nodes of ``graph``, the graph as compiled.

        ``mass`` is the mass matrix's CSR ``(data, indptr, indices)``.
        """

    def __reduce__(
        self,
    ) -> tuple[
        Callable[..., CompiledModel],
        tuple[
            ExprGraph,
            int,
            list[int],
            list[int],
            int | None,
            int | None,
            npt.NDArray[np.unsignedinteger],
            tuple[
                _FloatArray,
                npt.NDArray[np.unsignedinteger],
                npt.NDArray[np.unsignedinteger],
            ],
            int,
            list[int],
        ],
    ]: ...
    @property
    def rhs(self) -> CompiledFunction:
        """Primal ``f(t, y, p)`` as a shareable view."""

    @property
    def graph(self) -> ExprGraph:
        """The retained derivation arena (observation lowers new roots into it)."""

    @property
    def jacobian(self) -> CompiledJacobian:
        """Pure ``df/dy`` (``cj = 0``, no mass), composed over the bundle's tapes."""

    @property
    def outputs(self) -> list[CompiledFunction]: ...
    @property
    def events(self) -> list[CompiledFunction]: ...
    @property
    def upsampling(self) -> CompiledFunction | None:
        """The upsampling output as a shareable view, or ``None`` without one."""

    @property
    def algebraic_residual(self) -> CompiledFunction | None:
        """``g(t, y, p)`` as a shareable view, or ``None`` for ODEs."""

    @property
    def algebraic_jacobian(self) -> CompiledJacobian | None:
        """``dg/dy_alg`` (``n_algebraic`` square), or ``None`` for ODEs."""

    def eval_residual(
        self,
        t: float,
        y: _RealVector,
        yp: _RealVector,
        inputs: _RealVector,
    ) -> _FloatArray:
        """DAE residual ``r = M @ yp - f(t, y)`` as a new array (packed inputs only)."""

    def eval_residual_into(
        self,
        t: float,
        y: _RealVector,
        yp: _RealVector,
        inputs: _RealVector,
        output: _FloatArray,
    ) -> None:
        """DAE residual into pre-allocated ``output`` (length at least ``n_states``)."""

    def assemble_jacobian_csc_into(
        self,
        t: float,
        y: _RealVector,
        cj: float,
        inputs: _RealVector,
        jac_data: _FloatArray,
    ) -> None:
        """Assemble ``df/dy - cj * M`` into pre-allocated ``jac_data`` (length at least ``nnz``)."""

    def algebraic_ids(self) -> _FloatArray:
        """IDA-convention ids: ``1.0`` differential, ``0.0`` algebraic, per state."""

    def sparsity_pattern(
        self,
    ) -> tuple[_IndexArray, _IndexArray]:
        """CSR ``(indptr, indices)`` of ``df/dy`` merged with the mass pattern."""

    def csc_sparsity_pattern(
        self,
    ) -> tuple[_IndexArray, _IndexArray]:
        """CSC ``(colptr, rowind)`` for KLU compatibility."""

    def jacobian_stats(self) -> _JacobianStats: ...
    def evaluator(self) -> CapsuleType:
        """A new evaluator for one solver, in a capsule the solver claims and then owns."""

    @property
    def n_states(self) -> int: ...
    @property
    def n_inputs(self) -> int:
        """Packed input width."""

    @property
    def n_algebraic(self) -> int: ...
    @property
    def n_sens_params(self) -> int: ...
    @property
    def n_outputs(self) -> int: ...
    @property
    def n_events(self) -> int: ...
    @property
    def events_read_y_dot(self) -> list[bool]:
        """Whether each event reads ``y_dot``, in event order."""

    @property
    def upsampling_len(self) -> int: ...
    @property
    def output_len(self) -> int: ...
    @property
    def n_colors(self) -> int: ...
    @property
    def nnz(self) -> int: ...

@final
class SolverStatistics:
    """BDF solver statistics for one solve."""

    @property
    def number_of_steps(self) -> int: ...
    @property
    def number_of_linear_solver_setups(self) -> int: ...
    @property
    def number_of_nonlinear_solver_iterations(self) -> int: ...
    @property
    def number_of_nonlinear_solver_fails(self) -> int: ...
    @property
    def number_of_error_test_failures(self) -> int: ...
    @property
    def number_of_linear_solver_setups_from_checkpoint(self) -> int: ...
    @property
    def number_of_linear_solver_setups_from_first_convergence_fail(self) -> int: ...
    @property
    def number_of_linear_solver_setups_from_second_convergence_fail(self) -> int: ...
    @property
    def number_of_linear_solver_setups_from_error_test_fail(self) -> int: ...
    @property
    def number_of_linear_solver_setups_from_step_success(self) -> int: ...
    @property
    def problem_setup_time_secs(self) -> float: ...
    @property
    def ic_time_secs(self) -> float: ...
    @property
    def solver_setup_time_secs(self) -> float: ...
    @property
    def integration_time_secs(self) -> float: ...

@final
class SolveOutcome:
    """What one diffsol solve returns, whichever payloads it was asked for.

    Each array owns the solver's buffer, uncopied, and every read returns the same object.
    """

    @property
    def flag(self) -> int:
        """0 = success, 1 = root found."""

    @property
    def t_event(self) -> float | None: ...
    @property
    def event_index(self) -> int | None:
        """Index of the termination event that ended the solve, in registration order."""

    @property
    def statistics(self) -> SolverStatistics: ...
    @property
    def t(self) -> _FloatArray: ...
    @property
    def y(self) -> _FloatArray:
        """Trajectory ``(n_rows, n_times)`` of states, or of outputs when requested."""

    @property
    def yp(self) -> _FloatArray | None:
        """Row derivatives ``(n_rows, n_times)``, or ``None`` without ``store_yp`` or for outputs."""

    @property
    def yS(self) -> tuple[_FloatArray, ...] | None:
        """Per-parameter sensitivities in the flat layout of ``y``, or ``None``."""

    @property
    def y_event(self) -> _FloatArray | None:
        """The full state at a root, or the end of an outputs solve, else ``None``."""

    @property
    def y_start(self) -> _FloatArray:
        """The full state after the initial-condition solve, never an outputs row."""

    @property
    def yS_start(self) -> tuple[_FloatArray, ...] | None:
        """Per-parameter state sensitivities at ``y_start``, or ``None``."""

    @property
    def yS_event(self) -> tuple[_FloatArray, ...] | None:
        """Per-parameter state sensitivities at ``y_event``, or ``None``."""

@final
class PreparedSolver:
    """Prepare-once/execute-many diffsol solver for repeated integrations."""

    def __new__(
        cls,
        model: CompiledModel,
        rtol: float = 1e-4,
        atol: _RealScalar | _RealVector = ...,
        sens_atol_factor: float = 1.0,
        options: _SolverOptions | None = None,
        store_yp: bool = False,
        *,
        sensitivity_error_control: bool = False,
    ) -> PreparedSolver: ...
    def solve(
        self,
        t_eval: _RealVector,
        t_stop: _RealVector,
        y0: _RealVector,
        inputs: _RealVector,
        *,
        outputs: bool = False,
        sensitivities: bool = False,
        y0_sens: _RealVector | None = None,
    ) -> SolveOutcome:
        """Integrate over ``t_eval``, restarting at each ``t_stop`` also in it."""

    def solve_batch(
        self,
        t_eval: _RealVector,
        t_stop: _RealVector,
        y0: _RealMatrix,
        inputs: _RealMatrix,
        num_threads: int,
        *,
        outputs: bool = False,
        sensitivities: bool = False,
        y0_sens: _RealMatrix | None = None,
    ) -> list[SolveOutcome | Exception]:
        """Solve one row per set; a failed set yields its exception, unraised."""

@final
class BlockAnalysis:
    """A preconditioner tree analysed against the iteration matrix's CSC pattern."""

    def __new__(
        cls,
        tree: dict[str, object],
        indptr: npt.NDArray[np.int64],
        indices: npt.NDArray[np.int64],
    ) -> BlockAnalysis: ...
    @property
    def exact(self) -> bool: ...
    @property
    def size(self) -> int: ...
    @property
    def read_entries(self) -> _IndexArray: ...
    def preconditioner(self) -> BlockPreconditioner:
        """A new preconditioner applying this analysis."""

    def capsule(self) -> CapsuleType:
        """The analysis in a ``pybamm.rust.block_analysis`` capsule, which a solver
        claims and then owns."""

@final
class BlockPreconditioner:
    """A block preconditioner, for applying an analysis from Python."""

    def setup(self, matrix_data: _FloatArray) -> int:
        """Set up from the iteration matrix's CSC data; 0 on success, 1 if a block is
        singular."""

    def solve(self, r: _FloatArray) -> _FloatArray:
        """Apply the preconditioner: ``z = P^-1 r``."""

def example_block_solver() -> CapsuleType:
    """A capsule of an example block solver plugin (Jacobi), for tests."""

def default_solver_options() -> _SolverOptions:
    """diffsol's integrator defaults, with IDAKLU's step budget for diffsol's 5000."""

def _pool_ids() -> dict[int, int]:
    """Cached rayon pools as ``{thread_count: pool identity}`` (test introspection)."""
