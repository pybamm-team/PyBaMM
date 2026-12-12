# AGENTS.md

This file provides guidance to coding agents (Claude Code, Codex, Gemini CLI, Qwen, Copilot,
Cursor) when working with code in this repository. It is the canonical instructions file;
`CLAUDE.md`, `GEMINI.md`, `QWEN.md`, `.cursorrules`, and `.github/copilot-instructions.md` are
symlinks to it.

PyBaMM (Python Battery Mathematical Modelling) is a battery simulation package. It is a custom
computer algebra system for writing systems of (partial) differential equations, plus a library
of battery models, parameters, solvers, and post-processing tools.

## Repository layout

This repository is a [`uv` workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) (a
monorepo) with two members under `packages/`:

- **`packages/pybamm/`** — the `pybamm` package: source in `packages/pybamm/src/pybamm/`, tests in
  `packages/pybamm/tests/`. Almost all work happens here.
- **`packages/pybammsolvers/`** — the `pybammsolvers` C++/pybind11 IDAKLU solver, with its own
  `pyproject.toml`, `ruff.toml`, and `scikit-build-core` build. `pybamm` depends on it via a
  workspace source, so a workspace sync installs it editable automatically.

Both packages release independently to PyPI. The repo root holds shared config — the workspace
`pyproject.toml` (which also carries the repo-wide Ruff and repo-review config), `noxfile.py`,
`uv.lock` — plus `docs/`. Unqualified module paths in the **Architecture** section below are
relative to `packages/pybamm/src/pybamm/`.

## Environment and commands

The project is managed with `uv`. Run all Python and tooling through `uv run` (never bare
`python -m`).

```bash
uv sync --extra all --group dev        # create/refresh the dev environment
```

Testing uses `pytest`; `unit`/`integration`/`memory` markers are assigned automatically from a
test's path (see `packages/pybamm/conftest.py`), so select suites by marker. Default `addopts` run in parallel
(`-nauto`) and treat warnings as errors.

```bash
uv run --group dev pytest -m unit packages/pybamm/tests        # full unit suite
uv run --group dev pytest -m integration packages/pybamm/tests # integration suite
uv run --group dev pytest packages/pybamm/tests/unit/test_solvers/test_solution.py   # one file
uv run --group dev pytest "packages/pybamm/tests/unit/test_plotting/test_quick_plot.py::TestQuickPlot::test_simple_ode_model"  # one test
nox -s unit | nox -s tests | nox -s integration | nox -s doctests   # sessions used in CI
nox -s type-check   # Pyrefly type check of packages/pybamm/src, and per-package type coverage floors
```

Lint/format is Ruff via pre-commit; this is the source of truth for style.

```bash
uv run pre-commit run --all-files
```

## Architecture

PyBaMM solves models with the **Method of Lines**: a model is defined symbolically, discretised
in space, then handed to a time-stepping solver. The end-to-end pipeline (orchestrated by
`simulation.py`) is:

```
Model (symbolic) -> ParameterValues -> Geometry -> Mesh -> Discretisation -> Solver -> Solution
```

- **Expression tree** (`expression_tree/`) — the computer algebra core. Every equation is a tree
  of `Symbol` nodes (`Scalar`, `Variable`, `StateVector`, binary/unary operators, `Broadcast`,
  `Concatenation`, ...). `expression_tree/operations/` holds tree passes: conversion to
  evaluable backends (CasADi etc.), Jacobians, simplification, discretisation.
- **Models** (`models/`) — `base_model.py` defines a model as dicts: `rhs` (ODEs), `algebraic`,
  `boundary_conditions`, `initial_conditions`, `variables`, `events`. Full battery models
  (`full_battery_models/`, e.g. `lithium_ion.DFN`) are assembled by composing `submodels/`
  (particle, electrolyte, thermal, interface, ...); each submodel contributes equations for its
  physics. Presence of `rhs`/`algebraic` determines whether the system is an ODE, DAE, or
  algebraic system.
- **Parameters** (`parameters/`) — symbolic `Parameter`/`FunctionParameter` nodes; concrete
  values come from `ParameterValues`, which substitutes them into the tree. Parameter sets and
  named models are also discoverable via entry points (`dispatch/`, see `packages/pybamm/pyproject.toml`).
- **Geometry / Meshes / Spatial methods** — `discretisations/discretisation.py` walks the tree
  and replaces spatial operators with matrices and `Variable`s with `StateVector`s, using the
  `spatial_methods/` for each domain (finite volume is the default; spectral volume and
  scikit-fem elements also exist).
- **Solvers** (`solvers/`) — wrap third-party integrators (`idaklu_solver`, `casadi_solver`,
  `scipy_solver`, `jax_*`). They consume the discretised model and return a `Solution`;
  `processed_variable*.py` turns raw solver output into the named, interpolatable variables.
  **Always use `pybamm.IDAKLUSolver`** (the default for every model): it is the fastest,
  safest, most reliable, most featureful, and only actively developed solver. `CasadiSolver`,
  `ScipySolver`, and
  `CasadiAlgebraicSolver` are deprecated — never reach for them in new code, examples, or docs.
  **Don't pass `solver=` to `pybamm.Simulation` without a concrete reason — leave it bare** so
  the model's default `IDAKLUSolver` is used; only override when a specific option or behaviour
  genuinely requires it.
  **Read solution values through the interpolating call interface — `solution["Voltage [V]"](t)`
  for a value at time(s) `t` — not the raw `.data` / `.entries` arrays**, which bypass
  interpolation and are tied to the solver's internal time points.
  **Split solves meet exactly: a part that ends at `t` is followed by one that starts at
  `np.nextafter(t, np.inf)`** (switches, modulo resets, steps, experiment steps). Fix any other
  gap where the solve is split, and compare times exactly — a time tolerance (`np.isclose`, ulp
  counts) only hides the gap. `assert_sub_solutions_meet` in
  `packages/pybamm/tests/shared.py` checks it. The one exception is a part that would start
  at a jump in an algebraic state on a solver that cannot restart inside a part
  (`CasadiSolver`): it starts one float later.
- **Experiment / Simulation** (`experiment/`, `simulation.py`) — `Experiment` parses
  English-like step instructions; `Simulation` runs the pipeline, drives multi-step experiments,
  and computes summary variables.

## Writing model and expression-tree code

Equations are symbolic trees, not numbers. These idioms are the ones generated code most often
gets wrong:

- **Symbols are not Python values.** Never use `if`, `and`, `or`, `max`, `min`, or `==`-for-control
  on a `Symbol`. Use `pybamm.maximum`/`pybamm.minimum`, and `pybamm.sigmoid`/`pybamm.smooth_min`
  for differentiable switches.
- **State variables need domains.** `pybamm.Variable(name, domain=...,
  auxiliary_domains={"secondary": "current collector"})`; omitting them breaks discretisation.
  Distinguish `Variable` (unknown state) from `Parameter`/`FunctionParameter` (substituted by
  `ParameterValues`) and `Scalar` (literal).
- **Spatial operators act on the primary domain**: `pybamm.grad`, `pybamm.div`, `pybamm.surf`,
  `pybamm.boundary_value(sym, "left"|"right")`, `pybamm.x_average`. Lift lower-dimensional symbols
  with `PrimaryBroadcast`/`SecondaryBroadcast`/`FullBroadcast`.
- **Variable dict keys are the public API.** Use `"Capitalized description [unit]"` (e.g.
  `"Terminal voltage [V]"`); a typo silently breaks `solution[...]`. Units are documentation only —
  there is no unit checking, so keep the algebra dimensionally consistent yourself.
- **Submodels** subclass `BaseSubModel` and override only what they need:
  `get_fundamental_variables` → `get_coupled_variables(variables)` →
  `set_rhs`/`set_algebraic`/`set_boundary_conditions`/`set_initial_conditions`/`set_events`. The
  setters mutate dicts, e.g. `self.rhs = {var: expr}`; boundary conditions use
  `{var: {"left": (expr, "Neumann"), "right": (expr, "Dirichlet")}}`.
- **Reach parameters** via `self.param.X` (global), `self.domain_param.X` (per electrode, keyed by
  the first word, e.g. `"negative"`), and `self.phase_param.X` (per phase).
- **Register a citation** for new physics: `pybamm.citations.register("Author2021")`,
  conventionally in `__init__`.

## Code style

- Standard scientific-Python style (PEP 8, NumPy/SciPy idioms). Ruff lint+format is authoritative;
  do not hand-fight it or manually wrap lines to dodge warnings.
- **Inline comments must be concise — never more than two lines**, repo-wide
  (Python, CMake, YAML/CI workflows, Dockerfiles, and any other source). Comment
  the non-obvious *why*, not the *what*.
- **Docstrings are concise and follow the NumPy convention** (`Parameters`/`Returns`/`Raises`
  sections). Document only the object itself; do not describe callers, related code, or
  surrounding behaviour.
- Naming is descriptive: prefer full words over abbreviations (`mean`, not `mu`); avoid
  abbreviating class/argument names.
- Imports are absolute (relative imports are linted out), ruff-sorted (don't reorder by hand), and
  use Python 3.11+ syntax and stdlib (`X | Y`, `dict[...]`, `typing.Self`, `tomllib`). No bare `assert` in `packages/pybamm/src/`; validate and raise.
- **Raise PyBaMM's own exceptions for framework errors** — `OptionError`, `ModelError`,
  `DomainError`, `SolverError`, `GeometryError`, `DiscretisationError`, `ShapeError`
  (`expression_tree/exceptions.py`) — not bare `ValueError`/`RuntimeError`. Log through
  `pybamm.logger`, never `print`.
- **Import optional dependencies inside the function that uses them, never at module level** — via
  `pybamm.import_optional_dependency(...)` or guarded by `pybamm.has_jax()`. A top-level
  `import matplotlib` breaks `import pybamm` for minimal installs.
- Public, user-facing objects are re-exported through `packages/pybamm/src/pybamm/__init__.py` (users write
  `pybamm.X`) and get a `docs/source/api/*.rst` entry.
- **The Rust bindings ship hand-written stubs.** Any change to the Python-visible API in
  `packages/pybamm-rust/pybamm-python/src` must update `packages/pybamm/src/pybamm/rust/_core.pyi`
  in the same commit. `mypy.stubtest` (run by `packages/pybamm/tests/unit/test_rust_stubs.py`)
  machine-checks names, arities and defaults against the built extension; the types are
  review-enforced, so keep them as precise as the bindings' own coercions (e.g. the `p`
  mapping-or-array union).
- Every feature or fix adds a changelog fragment, `changelog.d/<PR number>.<type>.md`, with
  `<type>` one of `breaking`, `deprecated`, `feature`, `bugfix`, `optimization` (see
  `changelog.d/README.md`). It holds the entry text only: no leading `- `, no PR link. Never edit
  `CHANGELOG.md` directly. Get the number from `uv run --no-project scripts/next_pr_number.py`, or
  open the PR first; CI fails if a fragment the PR adds is named after another number.

### Typing

- `nox -s type-check` runs Pyrefly and the per-package coverage floors; CONTRIBUTING.md ("Type
  checking") holds the policy on ignores and floors. After annotating, record the gain with
  `nox -s type-check -- --update-coverage`.
- Type-hint public functions; start new modules with `from __future__ import annotations`, type
  arrays as `npt.NDArray[np.float64]`, and reuse the aliases in `type_definitions.py`.
- **Locked packages** have a `strict` sub-config in `packages/pybamm/pyproject.toml`: annotate
  every function, method and attribute you add there.
- **Late-set state**, filled in by a later step such as discretisation or a solve, is a property
  that raises `pybamm.NotSetUpError` and is typed with the value it returns (`SubMesh.npts`).
  `X | None` is for values that can be absent, where every reader handles `None`.
- **Kinds of object** are subclasses that callers check with `isinstance`
  (`pybamm.SymbolicSubMesh1D`).
- **Pickles** from earlier releases keep loading: give a new or renamed attribute a class-level
  default or a `__setstate__` migration.
- **Runtime `typing` imports** must exist in Python 3.11: import newer names, such as `TypeIs`,
  under `if TYPE_CHECKING:`.

### Tests

- Write idiomatic, well-tested code: every feature or fix ships with tests, matching the structure
  of the nearest existing test. Tests under `packages/pybamm/tests/unit/` mirror the `packages/pybamm/src/pybamm/` layout.
- Tests are class-based (`class TestX:` with `test_*` methods). Mirroring the path assigns the
  `unit`/`integration`/`memory` marker automatically — never add `@pytest.mark.unit` by hand.
- Compare numbers with `np.testing.assert_allclose(a, b, rtol=, atol=)` (floats),
  `np.testing.assert_array_equal` (exact), or `pytest.approx` (scalars) — never `==` on floats.
  Assert on errors with `pytest.raises(pybamm.SomeError, match=r"...")`.
- Skip optional-backend tests with `@pytest.mark.skipif(not pybamm.has_jax(), reason=...)`.
- The suite is strict: warnings are errors, `xfail_strict` is on, and it runs in parallel
  (`-nauto`). Suppress expected warnings explicitly, and drop the marker from an `xfail` that
  starts passing.
- Reuse builders in `packages/pybamm/tests/shared.py` (`get_discretisation_for_testing`, `assert_domain_equal`, …);
  property-based tests use Hypothesis strategies in `packages/pybamm/tests/strategies/`.
