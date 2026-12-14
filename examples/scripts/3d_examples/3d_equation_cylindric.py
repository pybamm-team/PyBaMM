import matplotlib.pyplot as plt
import numpy as np
from matplotlib import tri
from matplotlib.collections import PolyCollection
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

model = BaseModel()

T = pybamm.Variable("T", domain="current collector")

model.algebraic = {T: alpha * pybamm.laplacian(T)}
model.initial_conditions = {T: Scalar(25)}
model.boundary_conditions = {
    T: {
        "r_min": (Scalar(100), "Dirichlet"),
        "r_max": (Scalar(0), "Dirichlet"),
        "z_min": (Scalar(0), "Neumann"),
        "z_max": (Scalar(0), "Neumann"),
    }
}


# The built-in generator only meshes boxes, so build the hollow cylinder here
# and pass the prebuilt submesh in place of a generator (and its geometry)
submesh_types = {
    "current collector": annular_cylinder_mesh(
        R_inner, R_outer, H, n_r=8, n_theta=64, n_z=6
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

# Create a regular grid for visualization purposes.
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

# Interpolate the cell-centred solution onto the regular visualization grid.
# This can sometimes make the plot look "lumpy" if the mesh is coarse.
T_interpolated = interpolate(nodes, T_solution, grid_points).reshape(
    (Nr_vis, Ntheta_vis, Nz_vis)
)

# Create the 4-panel plot
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle("Steady-State Heat Distribution Analysis", fontsize=16)

# Plot 1: Polar plot (r-theta plane) at mid-height
mid_k = Nz_vis // 2
R_plane = R_grid[:, :, mid_k]
Theta_plane = Theta_grid[:, :, mid_k]
T_plane = T_interpolated[:, :, mid_k]
ax1.remove()
ax1 = fig.add_subplot(2, 2, 1, projection="polar")
pcm1 = ax1.contourf(Theta_plane, R_plane, T_plane, levels=20, cmap="viridis")
ax1.set_title(f"T(r,θ) at z={H / 2:.1f}m (Interpolated)")
ax1.set_ylim(R_inner, R_outer)
fig.colorbar(pcm1, ax=ax1)

# Plot 2: Cross-section (r-z plane) at theta=0
mid_j = 0
R_axial = R_grid[:, mid_j, :]
Z_axial = Z_grid[:, mid_j, :]
T_axial = T_interpolated[:, mid_j, :]
pcm2 = ax2.contourf(R_axial, Z_axial, T_axial, levels=20, cmap="viridis")
ax2.set_xlabel("r [m]")
ax2.set_ylabel("z [m]")
ax2.set_title("T(r,z) at θ=0 (Interpolated)")
ax2.set_aspect("equal")
fig.colorbar(pcm2, ax=ax2)

# Plot 3: Cell values on the layer closest to mid-height (no interpolation)
# Cell centroids lie on layers in z; take the layer closest to mid-height
mid_plane_z = nodes[np.argmin(np.abs(nodes[:, 2] - H / 2)), 2]
print(
    f"\nPlotting cell values on the mesh layer closest to mid-height (z={mid_plane_z:.3f}m)."
)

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
pcm3 = ax3.tricontourf(triang, T_mid, levels=20, cmap="viridis")
ax3.plot(
    R_outer * np.cos(np.linspace(0, 2 * np.pi, 100)),
    R_outer * np.sin(np.linspace(0, 2 * np.pi, 100)),
    "k-",
)
ax3.plot(
    R_inner * np.cos(np.linspace(0, 2 * np.pi, 100)),
    R_inner * np.sin(np.linspace(0, 2 * np.pi, 100)),
    "r-",
)
ax3.set_xlabel("x [m]")
ax3.set_ylabel("y [m]")
ax3.set_title(f"Cell Values at z={mid_plane_z:.3f}m (Direct)")
ax3.set_aspect("equal")
fig.colorbar(pcm3, ax=ax3, label="Temperature [°C]")

# Plot 4: Radial temperature profile vs. analytical solution
# Sample between the innermost and outermost cell centres, not across the core
r_centres = np.hypot(nodes[:, 0], nodes[:, 1])
r_cells = np.linspace(r_centres.min(), r_centres.max(), 100)
radial_points = np.column_stack(
    [r_cells, np.zeros_like(r_cells), np.full_like(r_cells, H / 2)]
)
T_radial = interpolate(nodes, T_solution, radial_points)
ax4.plot(r_cells, T_radial, "b-", linewidth=3, label="Finite volume solution")
r_line = np.linspace(R_inner, R_outer, 100)
A = -100 / np.log(R_outer / R_inner)
B = 100 - A * np.log(R_inner)
T_analytical = A * np.log(r_line) + B
ax4.plot(r_line, T_analytical, "r--", linewidth=2, label="Analytical solution")
ax4.set_xlabel("r [m]")
ax4.set_ylabel("Temperature [°C]")
ax4.set_title("Radial Temperature Profile")
ax4.legend()
ax4.grid(True, alpha=0.5)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# Mesh Visualisation
print("\nGenerating mesh visualization...")
fig_mesh, ax_mesh = plt.subplots(figsize=(8, 8))
# Outline each cell of the mid-height layer by its bottom face
cell_vertices = mesh["current collector"].vertices
mid_cells = mesh["current collector"].elements[z_mid_indices][:, :4]
ax_mesh.add_collection(
    PolyCollection(
        cell_vertices[mid_cells][:, :, :2], facecolor="none", edgecolor="k", lw=0.5
    )
)
ax_mesh.plot(z_mid_nodes[:, 0], z_mid_nodes[:, 1], "o", markersize=2, color="blue")
ax_mesh.set_title(f"Mesh Visualization (Cell layer at z={mid_plane_z:.3f}m)")
ax_mesh.set_xlabel("x [m]")
ax_mesh.set_ylabel("y [m]")
ax_mesh.set_aspect("equal")
plt.show()


def find_closest_node(target_point, nodes):
    distances = np.linalg.norm(nodes - target_point, axis=1)
    return np.argmin(distances)


inner_point = np.array([R_inner, 0, H / 2])
outer_point = np.array([R_outer, 0, H / 2])
mid_point = np.array([(R_inner + R_outer) / 2, 0, H / 2])
inner_idx = find_closest_node(inner_point, nodes)
outer_idx = find_closest_node(outer_point, nodes)
# Cell centres are not on the probe points, so interpolate between them
T_mid_radius = interpolate(nodes, T_solution, mid_point[np.newaxis])[0]

print("\n" + "=" * 50)
print("STEADY-STATE HEAT DISTRIBUTION ANALYSIS")
print("=" * 50)
print(f"Inner wall cell temperature: {T_solution[inner_idx]:.2f}°C")
print(f"Outer wall cell temperature: {T_solution[outer_idx]:.2f}°C")
print(f"Mid-radius temperature: {T_mid_radius:.2f}°C")
T_mid_analytical = A * np.log((R_inner + R_outer) / 2) + B
print(f"Analytical mid-radius temperature: {T_mid_analytical:.2f}°C")
error = abs(T_mid_radius - T_mid_analytical)
print(f"Error at mid-radius: {error:.3f}°C")
