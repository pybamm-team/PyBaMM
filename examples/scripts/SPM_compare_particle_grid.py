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

# Evaluate every solution on the same radii, from the centre to the surface
r_n = np.linspace(0, param["Negative particle radius [m]"], 101)
r_p = np.linspace(0, param["Positive particle radius [m]"], 101)


def plot(t):
    _, (ax_n, ax_p) = plt.subplots(1, 2, figsize=(15, 8))
    for name, solution in solutions.items():
        c_n = solution["X-averaged negative particle concentration [mol.m-3]"]
        c_p = solution["X-averaged positive particle concentration [mol.m-3]"]
        ax_n.plot(r_n, c_n(t=t, r=r_n), label=name)
        ax_p.plot(r_p, c_p(t=t, r=r_p), label=name)
    ax_n.set_xlabel(r"$r_n$ [m]")
    ax_n.set_ylabel("Negative particle concentration [mol.m-3]")
    ax_p.set_xlabel(r"$r_p$ [m]")
    ax_p.set_ylabel("Positive particle concentration [mol.m-3]")
    ax_p.legend()
    plt.show()


plot(600)
