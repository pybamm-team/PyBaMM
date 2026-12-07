#
# Compare different discretisations in the particle
#
import argparse

import matplotlib.pyplot as plt
import numpy as np

import pybamm

parser = argparse.ArgumentParser()
parser.add_argument(
    "--debug", action="store_true", help="Set logging level to 'DEBUG'."
)
args = parser.parse_args()
if args.debug:
    pybamm.set_logging_level("DEBUG")
else:
    pybamm.set_logging_level("INFO")

# The default particle discretisation (6 states per particle), and finite volumes
# on three meshes with their former default of 20 points per particle
particle_discretisations = {
    "Symmetric polynomial Galerkin (default)": (None, None),
    "Finite volumes, uniform mesh": (pybamm.Uniform1DSubMesh, pybamm.FiniteVolume()),
    "Finite volumes, Chebyshev mesh": (
        pybamm.Chebyshev1DSubMesh,
        pybamm.FiniteVolume(),
    ),
    "Finite volumes, exponential mesh": (
        pybamm.MeshGenerator(
            pybamm.Exponential1DSubMesh, submesh_params={"side": "right"}
        ),
        pybamm.FiniteVolume(),
    ),
}

param = pybamm.lithium_ion.SPM().default_parameter_values
solutions = {}
meshes = {}
for name, (submesh, spatial_method) in particle_discretisations.items():
    model = pybamm.lithium_ion.SPM(name=name)
    submesh_types = model.default_submesh_types
    spatial_methods = model.default_spatial_methods
    var_pts = model.default_var_pts
    if submesh is not None:
        var_pts.update({"r_n": 20, "r_p": 20})
        for domain in ["negative particle", "positive particle"]:
            submesh_types[domain] = submesh
            spatial_methods[domain] = spatial_method
    sim = pybamm.Simulation(
        model,
        parameter_values=param,
        submesh_types=submesh_types,
        spatial_methods=spatial_methods,
        var_pts=var_pts,
    )
    solutions[name] = sim.solve(np.linspace(0, 3600, 100))
    meshes[name] = sim.mesh

# Evaluate every solution on the same radii, from the centre to the surface, and
# mark each discretisation's own nodes
radii = {
    "negative": np.linspace(0, param["Negative particle radius [m]"], 101),
    "positive": np.linspace(0, param["Positive particle radius [m]"], 101),
}


def plot(t):
    _, axes = plt.subplots(1, 2, figsize=(15, 8))
    for (name, solution), marker in zip(solutions.items(), "osD^", strict=True):
        # The default's few nodes are drawn larger and on top of the others
        default = particle_discretisations[name] == (None, None)
        for ax, (electrode, r) in zip(axes, radii.items(), strict=True):
            c = solution[f"X-averaged {electrode} particle concentration [mol.m-3]"]
            nodes = meshes[name][f"{electrode} particle"].nodes
            r_and_nodes = np.union1d(r, nodes)
            ax.plot(
                r_and_nodes,
                c(t=t, r=r_and_nodes),
                marker=marker,
                markevery=list(np.searchsorted(r_and_nodes, nodes)),
                markersize=9 if default else 5,
                zorder=3 if default else 2,
                label=name,
            )
    ax_n, ax_p = axes
    ax_n.set_xlabel(r"$r_n$ [m]")
    ax_n.set_ylabel("Negative particle concentration [mol.m-3]")
    ax_p.set_xlabel(r"$r_p$ [m]")
    ax_p.set_ylabel("Positive particle concentration [mol.m-3]")
    ax_n.legend(title="Markers are each discretisation's nodes")
    plt.show()


plot(600)
