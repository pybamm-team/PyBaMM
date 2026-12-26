"""Regenerate the model graphs that the pybamm-core benchmarks and tests load.

Usage::

    uv run python scripts/snapshot_model_dags.py [OUTPUT_DIR]

Writes ``spm.bin``, ``spme.bin`` and ``dfn.bin`` to ``OUTPUT_DIR``, by default
``packages/pybamm-rust/pybamm-core/benches/fixtures``, and the solvable models the
solve benchmarks load to its ``solve/`` subdirectory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import pybamm
from pybamm.rust import ExprGraph

FIXTURES = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "pybamm-rust"
    / "pybamm-core"
    / "benches"
    / "fixtures"
)
MODELS = {
    "spm": pybamm.lithium_ion.SPM,
    "spme": pybamm.lithium_ion.SPMe,
    "dfn": pybamm.lithium_ion.DFN,
}

CURRENT = "Current function [A]"
CURRENT_VALUE = 5.0
# Times of the stepped current's jumps, in seconds
STEP_TIMES = (900.0, 1500.0, 2100.0)
# Name, model and whether the current steps, for the solve fixtures
SOLVE_MODELS = (
    ("spm", pybamm.lithium_ion.SPM, False),
    ("spme", pybamm.lithium_ion.SPMe, False),
    ("dfn", pybamm.lithium_ion.DFN, False),
    ("dfn_stepped", pybamm.lithium_ion.DFN, True),
)


def discretise(
    model: pybamm.BaseModel, parameter_values: pybamm.ParameterValues | None = None
) -> pybamm.BaseModel:
    """Parameterise ``model`` (Chen2020 by default) and discretise it in place, without events."""
    model.events = []
    if parameter_values is None:
        parameter_values = pybamm.ParameterValues("Chen2020")
    geometry = model.default_geometry
    parameter_values.process_model(model)
    parameter_values.process_geometry(geometry)
    mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
    pybamm.Discretisation(mesh, model.default_spatial_methods).process_model(model)
    return model


def snapshot(model: pybamm.BaseModel, name: str, path: Path) -> None:
    """Write the residual of the discretised ``model`` to ``path``."""
    residual = model.concatenated_rhs
    if model.len_alg > 0:
        residual = pybamm.numpy_concatenation(residual, model.concatenated_algebraic)
    graph = ExprGraph()
    graph.dump_dag(residual.to_rust(graph), path, name, n_states=model.len_rhs_and_alg)


def solvable(model_class: type[pybamm.BaseModel], stepped: bool) -> pybamm.BaseModel:
    """A Chen2020 ``model_class`` driven by the input ``CURRENT``, stepped at ``STEP_TIMES``."""
    parameter_values = pybamm.ParameterValues("Chen2020")
    current = pybamm.InputParameter(CURRENT)
    if stepped:
        scale = 1 + 0.5 * (pybamm.t > STEP_TIMES[0])
        scale = scale - 0.9 * (pybamm.t > STEP_TIMES[1])
        scale = scale + 0.6 * (pybamm.t > STEP_TIMES[2])
        current = current * scale
    parameter_values.update({CURRENT: current})
    return discretise(model_class(), parameter_values)


def write_solve_metadata(model: pybamm.BaseModel, stepped: bool, path: Path) -> None:
    """Write the inputs, initial state, mass matrix and jump times a solve needs."""
    inputs = {CURRENT: CURRENT_VALUE}
    y0 = model.concatenated_initial_conditions.evaluate(0, inputs=inputs).flatten()
    mass = model.mass_matrix.entries.tocsr()
    rows = {
        "inputs": [CURRENT_VALUE],
        "y0": y0,
        "mass_indptr": mass.indptr,
        "mass_indices": mass.indices,
        "mass_data": mass.data,
        "discontinuities": STEP_TIMES if stepped else (),
    }
    with open(path, "w") as file:
        for key, values in rows.items():
            # repr round-trips each float exactly
            file.write(" ".join([key, *(repr(v.item()) for v in np.asarray(values))]))
            file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", nargs="?", type=Path, default=FIXTURES)
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    pybamm.set_logging_level("INFO")
    for name, model_class in MODELS.items():
        path = output_dir / f"{name}.bin"
        snapshot(discretise(model_class()), name, path)
        pybamm.logger.info(f"{name}: {path.stat().st_size / 1024:.1f} KB -> {path}")
    solve_dir = output_dir / "solve"
    solve_dir.mkdir(exist_ok=True)
    for name, model_class, stepped in SOLVE_MODELS:
        model = solvable(model_class, stepped)
        path = solve_dir / f"{name}.bin"
        snapshot(model, name, path)
        write_solve_metadata(model, stepped, solve_dir / f"{name}.meta")
        pybamm.logger.info(f"{name}: {path.stat().st_size / 1024:.1f} KB -> {path}")


if __name__ == "__main__":
    main()
