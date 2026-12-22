# PyBaMM Rust Core

Expression compiler and evaluator for PyBaMM models, filling the role CasADi plays on
PyBaMM's other backends. Python hands over a discretised model as an expression DAG;
this workspace turns it into flat instruction tapes it can evaluate, differentiate and
solve.

Models opt in with `model.convert_to_format = "rust"`.

## Layout

Two crates:

- **`pybamm-core`** — the compiler and interpreter. No Python dependency, so it can be
  tested and benchmarked on its own.
- **`pybamm-python`** — PyO3 bindings, built as the `_core` extension and re-exported
  through `pybamm.rust`. The bindings check Python-side shapes and ownership; core
  validates what it is handed and returns `CoreError`.

## How a model becomes executable

A model passes through five stages, each a module in `pybamm-core`: build, rewrite,
differentiate, lower and evaluate. The crate-level doc walks through them, links each
module, and explains how the Jacobian is assembled (see
[Finding your way around](#finding-your-way-around)).

## Who consumes it

The compiler supports three integration paths:

- **diffsol**, in-process. The `solver` module implements one operator trait per
  callback diffsol needs and runs the integration entirely in Rust.
- **IDAKLU**, through the C ABI in `ffi.rs`. `pybammsolvers` cannot link against this
  crate, because PyBaMM depends on `pybammsolvers` and not the reverse. So each
  evaluator or block preconditioner reaches IDAKLU in a Python capsule that also carries
  the function table of the build that made it, and IDAKLU calls only through that
  table. Nothing is resolved by symbol name, so IDAKLU loads standalone. The table leads
  with an ABI version, which IDAKLU must match, and its size: within a version entries
  are only appended, so a newer core still works with an older IDAKLU. Bumping the Rust
  version means bumping the C++ one in the same change.

- **Native Python extensions** can link `pybamm-python` as an `rlib`. Disable default
  features to omit the built-in module. The optional `parallel` feature provides
  cancellation and worker pools independently of `diffsol`. Rename the dependency
  for imports such as `use pybamm_bindings::bindings::ExprGraph`.

```toml
[dependencies]
pybamm-bindings = { package = "pybamm-python", path = "path/to/pybamm-python", default-features = false, features = ["parallel"] }
```

The [example extension](pybamm-python/examples/lowering_example.rs) uses the
crate's default name `_core`. Its [Python test](../pybamm/tests/unit/test_solvers/check_native_extension.py)
passes the extension's graph class to the experimental `RustModelLowering`.
The graph builds the model and `compiled_model()` shares it within the extension.
Import `bindings::pybamm_core` to use the same core types as the bindings.
The example also adds a block solver for `pybamm.preconditioners`.
Each separately linked extension has its own Rayon pool cache. Size the pools
for the total number of solves that can run concurrently.

Bump `ExprGraph.LOWERING_API_VERSION` when Python lowering starts using a new
graph method or attribute, even if all existing methods still work. Also bump it for
incompatible changes to graph construction, method signatures or semantics.
Extensions with a different version must be rebuilt.

Classes from separate extensions have distinct identities even when both display
as `pybamm.rust.ExprGraph`. Catch `graph.InvalidInputError` for that graph's input
errors. Mixing objects from different extensions or pickling an extension's model
can fail. Exchange the discretised model and numerical inputs instead.

## Evaluating independent inputs

`TrajectoryTape::eval_lanes` takes one time, state and input vector per
point. States, inputs and the caller's output buffer store the same
component for consecutive points contiguously. The evaluator checks the
required widths, walks at most `tape.lanes()` points at once and uses
the scalar evaluator's power rules. Scratch space for the walk stays
bounded as the number of points grows.

Only primal evaluation accepts independent inputs. Hermite interpolation,
Jacobian-vector products and sensitivities still use shared inputs.

## Experimental compiled model views

The optional `unstable-codegen` feature exposes compiler views under
`pybamm_core::unstable`. Pin an exact revision and rebuild with each upgrade.
The default build omits this interface.

`jacobian_plan(model)` borrows the model's tapes, colouring and slot maps.
Copy `template()`, then iterate over `colors()`. For each colour, set its
`columns()` to one in a zeroed seed buffer, evaluate the tangent, copy the
entries listed by `scatter()` and clear those columns for the next sweep.

Start with a zeroed gradient buffer. For each block in `dense()`, call
`block.tape.eval_forward` once, then `assemble_row` once per local row and
scatter its gradient. After the last row, call
`block.tape.clear_state_reads(grad)` before reusing the buffer for another
block. Use `mass_slots(model)` to subtract the mass term in merged CSC order.
The tests in `pybamm-core/src/unstable/tests.rs` show both steps.

Dense blocks expose CPU evaluation only. The reverse tape's instructions
and the tables for multidimensional interpolants are private, so external
code generators need a fallback for these operations.

## Building

Build through the workspace, not `cargo` or `maturin` directly:

```bash
uv sync --extra all --group dev
```

The pybamm package declares `cache-keys` over both crates' sources and manifests, so
`uv sync --extra all --group dev` and `uv run` rebuild the extension whenever Rust code
changes. Reaching for maturin by hand produces a wheel the Python side will not pick up.

The extension's maturin settings (features, profile, `locked`) live in this directory's
`pyproject.toml`, which pybamm's build hook uses for its wheel. For pybamm's sdist, the
hook runs `maturin sdist`, which lists each crate's files with `cargo package`: a crate's
`exclude` decides what ships, so never exclude a file the library build reads. If
building the sdist fails with cargo's `No such file or directory (os error 2)`, run
`git submodule update --init --recursive` first: `cargo package` has failed that way in
git worktrees whose submodules were not fully checked out.

For work that stays inside Rust, the usual cargo commands apply from this directory:

```bash
cargo build --release
cargo test
cargo clippy --all-targets --all-features -- -D warnings
```

## Testing

```bash
cargo test                                                # rust unit + integration
cargo test --all-features                                 # includes feature-gated tests
uv run --group dev pytest -m unit packages/pybamm/tests    # python side, from repo root
```

Rust and Python tests cover different things. The Rust suite owns the compiler and
interpreter, including property tests that check AD against finite differences and the
split primal/tangent tape against a monolithic one. The Python suite owns parity: the
same model solved through Rust and through CasADi must agree.

## Benchmarking

```bash
cargo bench -p pybamm-core --all-features
```

Pass `--all-features`, or cargo silently skips the benches whose `required-features` are
unmet rather than telling you they did not run.

The cargo benches measure the compiler and interpreter in isolation. Quote numbers from a
run on the machine in question, not from documentation.

## Finding your way around

Every module carries a doc comment explaining what it owns and why it exists:

```bash
cargo doc --no-deps --open
```

Start at the crate root for the pipeline overview, then read the module you need. The
doc comments are the reference; this README only orients you.

## Conventions

- **Lints are strict.** The workspace turns on clippy's pedantic and nursery groups and
  denies correctness. Fix warnings at the source; reach for a scoped `allow` only for a
  confirmed false positive, with a comment saying why.
- **MSRV** lives in the workspace `Cargo.toml`. The Rust floor is declared there rather
  than implied by the edition, so check it before assuming a newer language feature is
  available.
- **Dependency versions** live in each crate's `Cargo.toml`, except those both crates
  use, which the workspace's `[workspace.dependencies]` pins once.
- **Feature flags**: `diffsol` (on by default) pulls in the integrator and its matrix
  backend; `serialize` enables snapshot support that some tests and benches require. A
  `required-features` error means the target needs one of these.
