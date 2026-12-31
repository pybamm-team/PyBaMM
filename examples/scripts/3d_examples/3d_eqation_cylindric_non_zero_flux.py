import matplotlib.pyplot as plt
import numpy as np
from matplotlib import tri
from scipy.interpolate import griddata

import pybamm
from pybamm import (
    BaseModel,
    Discretisation,
    FiniteVolumeUnstructured,
    Scalar,
)


def interpolate(nodes, values, points):
    """Linear interpolation, falling back to the nearest cell near the walls."""
    result = griddata(nodes, values, points, method="linear")
    missing = np.isnan(result)
    result[missing] = griddata(nodes, values, points[missing], method="nearest")
    return result


def annular_cylinder_mesh(r_inner, r_outer, height, n_r, n_theta, n_z):
    """Hexahedral mesh of a hollow cylinder, with tagged boundary faces."""
    # Radial cells grow geometrically, refining where the profile is steepest
    r = np.geomspace(r_inner, r_outer, n_r + 1)
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    z = np.linspace(0, height, n_z + 1)
    R, Theta, Z = np.meshgrid(r, theta, z, indexing="ij")
    vertices = np.column_stack(
        [(R * np.cos(Theta)).ravel(), (R * np.sin(Theta)).ravel(), Z.ravel()]
    )

    def vertex(i, j, k):
        return (i * n_theta + j % n_theta) * (n_z + 1) + k

    i, j, k = (g.ravel() for g in np.mgrid[0:n_r, 0:n_theta, 0:n_z])
    elements = np.column_stack(
        [
            vertex(i, j, k),
            vertex(i + 1, j, k),
            vertex(i + 1, j + 1, k),
            vertex(i, j + 1, k),
            vertex(i, j, k + 1),
            vertex(i + 1, j, k + 1),
            vertex(i + 1, j + 1, k + 1),
            vertex(i, j + 1, k + 1),
        ]
    )
    submesh = pybamm.UnstructuredSubMesh(vertices, elements)

    # Tag the exterior faces by position: flat ends first, then inner/outer wall
    faces = np.arange(submesh.n_internal_faces, len(submesh.face_owner))
    centroids = submesh.face_centroids[faces]
    radius = np.hypot(centroids[:, 0], centroids[:, 1])
    is_end = np.abs(submesh.face_normals[faces, 2]) > 0.5
    is_bottom = is_end & (centroids[:, 2] < height / 2)
    is_top = is_end & ~is_bottom
    is_inner = ~is_end & (radius < (r_inner + r_outer) / 2)
    is_outer = ~is_end & ~is_inner
    submesh.boundary_faces = {
        "r_min": faces[is_inner],
        "r_max": faces[is_outer],
        "z_min": faces[is_bottom],
        "z_max": faces[is_top],
    }
    return submesh


R_outer = 0.6
R_inner = 0.1
H = 1.0
alpha = 0.1

heat_generation = 1000.0
heat_flux_top = 500.0
heat_flux_bottom = -300.0

model = BaseModel()

T = pybamm.Variable("T", domain="current collector")

source_term = pybamm.source(heat_generation, T)

model.algebraic = {T: alpha * pybamm.laplacian(T) + source_term}
model.initial_conditions = {T: Scalar(25)}

model.boundary_conditions = {
    T: {
        "r_min": (Scalar(100), "Dirichlet"),
        "r_max": (Scalar(20), "Dirichlet"),
        "z_min": (Scalar(heat_flux_bottom), "Neumann"),
        "z_max": (Scalar(heat_flux_top), "Neumann"),
    }
}


# The built-in generator only meshes boxes, so build the hollow cylinder here
# and pass the prebuilt submesh in place of a generator (and its geometry)
submesh_types = {
    "current collector": annular_cylinder_mesh(
        R_inner, R_outer, H, n_r=8, n_theta=48, n_z=10
    )
}
mesh = pybamm.Mesh({}, submesh_types, {})
spatial_methods = {"current collector": FiniteVolumeUnstructured()}
disc = Discretisation(mesh, spatial_methods)
disc.process_model(model)

solver = pybamm.AlgebraicSolver()
solution = solver.solve(model)

# Finite volume unknowns live at the cell centroids
nodes = mesh["current collector"].cell_centroids
T_solution = solution.all_ys[0].flatten()

print(f"Number of cells: {nodes.shape[0]}")
print(f"Temperature range: [{T_solution.min():.2f}, {T_solution.max():.2f}]°C")

Nr_vis, Ntheta_vis, Nz_vis = 30, 40, 25
# Plot over the span of the cell centres, where the solution is defined
r_nodes = np.hypot(nodes[:, 0], nodes[:, 1])
r_grid = np.linspace(r_nodes.min(), r_nodes.max(), Nr_vis)
theta_grid = np.linspace(0, 2 * np.pi, Ntheta_vis)
z_grid = np.linspace(nodes[:, 2].min(), nodes[:, 2].max(), Nz_vis)
R_grid, Theta_grid, Z_grid = np.meshgrid(r_grid, theta_grid, z_grid, indexing="ij")

X_grid = R_grid * np.cos(Theta_grid)
Y_grid = R_grid * np.sin(Theta_grid)
grid_points = np.column_stack([X_grid.ravel(), Y_grid.ravel(), Z_grid.ravel()])

T_interpolated = interpolate(nodes, T_solution, grid_points).reshape(
    (Nr_vis, Ntheta_vis, Nz_vis)
)

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle("Heat Distribution with Source Term and Neumann BCs", fontsize=16)

mid_k = Nz_vis // 2
R_plane = R_grid[:, :, mid_k]
Theta_plane = Theta_grid[:, :, mid_k]
T_plane = T_interpolated[:, :, mid_k]
ax1.remove()
ax1 = fig.add_subplot(2, 2, 1, projection="polar")
pcm1 = ax1.contourf(Theta_plane, R_plane, T_plane, levels=20, cmap="plasma")
ax1.set_title(f"T(r,θ) at z={H / 2:.1f}m")
ax1.set_ylim(R_inner, R_outer)
fig.colorbar(pcm1, ax=ax1)

mid_j = 0
R_axial = R_grid[:, mid_j, :]
Z_axial = Z_grid[:, mid_j, :]
T_axial = T_interpolated[:, mid_j, :]
pcm2 = ax2.contourf(R_axial, Z_axial, T_axial, levels=20, cmap="plasma")
ax2.set_xlabel("r [m]")
ax2.set_ylabel("z [m]")
ax2.set_title("T(r,z) - Shows effect of Neumann BCs")
ax2.set_aspect("equal")
fig.colorbar(pcm2, ax=ax2)

# Cell centroids lie on layers in z; take the layer closest to mid-height
mid_plane_z = nodes[np.argmin(np.abs(nodes[:, 2] - H / 2)), 2]

z_mid_indices = np.isclose(nodes[:, 2], mid_plane_z)
z_mid_nodes = nodes[z_mid_indices]
T_mid = T_solution[z_mid_indices]

triang = tri.Triangulation(z_mid_nodes[:, 0], z_mid_nodes[:, 1])
# Hide the triangles that span the hollow core
triang.set_mask(
    np.hypot(
        z_mid_nodes[triang.triangles, 0].mean(axis=1),
        z_mid_nodes[triang.triangles, 1].mean(axis=1),
    )
    < R_inner
)
pcm3 = ax3.tricontourf(triang, T_mid, levels=20, cmap="plasma")
ax3.plot(
    R_outer * np.cos(np.linspace(0, 2 * np.pi, 100)),
    R_outer * np.sin(np.linspace(0, 2 * np.pi, 100)),
    "k-",
    linewidth=2,
)
ax3.plot(
    R_inner * np.cos(np.linspace(0, 2 * np.pi, 100)),
    R_inner * np.sin(np.linspace(0, 2 * np.pi, 100)),
    "w-",
    linewidth=2,
)
ax3.set_xlabel("x [m]")
ax3.set_ylabel("y [m]")
ax3.set_title(f"Cell Values at z={mid_plane_z:.3f}m")
ax3.set_aspect("equal")
fig.colorbar(pcm3, ax=ax3, label="Temperature [°C]")

z_line = np.linspace(0, H, 100)
mid_radius = (R_inner + R_outer) / 2
axial_points = np.column_stack(
    [np.full_like(z_line, mid_radius), np.zeros_like(z_line), z_line]
)
T_axial_profile = griddata(nodes, T_solution, axial_points, method="linear")
ax4.plot(z_line, T_axial_profile, "b-", linewidth=3, label="Finite volume solution")
ax4.axhline(100, color="r", linestyle="--", alpha=0.7, label="Inner BC (100°C)")
ax4.axhline(20, color="g", linestyle="--", alpha=0.7, label="Outer BC (20°C)")
ax4.set_xlabel("z [m]")
ax4.set_ylabel("Temperature [°C]")
ax4.set_title("Axial Temperature Profile\n(shows Neumann BC effects)")
ax4.legend()
ax4.grid(True, alpha=0.3)

# The profile stops half a cell from each end, so label its last values
T_axial_ends = T_axial_profile[np.isfinite(T_axial_profile)]
ax4.text(
    0.05,
    T_axial_ends[0],
    f"q = {heat_flux_bottom} W/m²\n(cooling)",
    bbox={"boxstyle": "round,pad=0.3", "facecolor": "lightblue"},
)
ax4.text(
    0.85,
    T_axial_ends[-1],
    f"q = {heat_flux_top} W/m²\n(heating)",
    bbox={"boxstyle": "round,pad=0.3", "facecolor": "lightcoral"},
)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()


def find_closest_node(target_point, nodes):
    distances = np.linalg.norm(nodes - target_point, axis=1)
    return np.argmin(distances)


inner_point = np.array([R_inner, 0, H / 2])
outer_point = np.array([R_outer, 0, H / 2])
mid_point = np.array([(R_inner + R_outer) / 2, 0, H / 2])
bottom_point = np.array([(R_inner + R_outer) / 2, 0, 0])
top_point = np.array([(R_inner + R_outer) / 2, 0, H])

inner_idx = find_closest_node(inner_point, nodes)
outer_idx = find_closest_node(outer_point, nodes)
# Cell centres are not on the probe points, so interpolate between them
T_mid_radius = interpolate(nodes, T_solution, mid_point[np.newaxis])[0]
bottom_idx = find_closest_node(bottom_point, nodes)
top_idx = find_closest_node(top_point, nodes)

print("\n" + "=" * 60)
print("HEAT DISTRIBUTION WITH SOURCE TERM AND NEUMANN BCs")
print("=" * 60)
print("Boundary Conditions:")
print(f"  Inner radius (r={R_inner}m): T = 100°C (Dirichlet)")
print(f"  Outer radius (r={R_outer}m): T = 20°C (Dirichlet)")
print(f"  Bottom surface (z=0): q = {heat_flux_bottom} W/m² (Neumann - cooling)")
print(f"  Top surface (z={H}m): q = {heat_flux_top} W/m² (Neumann - heating)")
print(f"  Volumetric heat source: Q = {heat_generation} W/m³")
print("\nTemperature Results:")
print(f"  Inner wall cell: {T_solution[inner_idx]:.1f}°C")
print(f"  Outer wall cell: {T_solution[outer_idx]:.1f}°C")
print(f"  Mid-radius center: {T_mid_radius:.1f}°C")
print(f"  Bottom cell (mid-radius): {T_solution[bottom_idx]:.1f}°C")
print(f"  Top cell (mid-radius): {T_solution[top_idx]:.1f}°C")
print(f"  Overall range: [{T_solution.min():.1f}, {T_solution.max():.1f}]°C")

temp_rise_axial = T_solution[top_idx] - T_solution[bottom_idx]
print(f"\nAxial temperature rise due to Neumann BCs: {temp_rise_axial:.1f}°C")
print("This demonstrates how:")
print("  1. Positive Neumann flux (top) heats the surface")
print("  2. Negative Neumann flux (bottom) cools the surface")
print("  3. Source term raises overall temperature level")
