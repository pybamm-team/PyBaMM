import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

import pybamm
from pybamm import (
    BaseModel,
    Discretisation,
    FiniteVolumeUnstructured,
    Scalar,
    SpatialVariable,
)


def interpolate(nodes, values, points):
    """Linear interpolation, falling back to the nearest cell near the walls."""
    result = griddata(nodes, values, points, method="linear")
    missing = np.isnan(result)
    result[missing] = griddata(nodes, values, points[missing], method="nearest")
    return result


Lx, Ly, Lz = 1.0, 0.8, 0.6
alpha = 0.1
t_max = 0.2

model = BaseModel()

x = SpatialVariable("x", ["current collector"], coord_sys="cartesian")
y = SpatialVariable("y", ["current collector"], coord_sys="cartesian")
z = SpatialVariable("z", ["current collector"], coord_sys="cartesian")

T = pybamm.Variable("T", domain="current collector")
model.variables = {"T": T}

model.algebraic = {T: alpha * pybamm.laplacian(T) - pybamm.source(0, T)}

model.initial_conditions = {T: Scalar(0)}

model.boundary_conditions = {
    T: {
        "x_min": (Scalar(100), "Dirichlet"),
        "x_max": (Scalar(0), "Dirichlet"),
        "y_min": (Scalar(0), "Neumann"),
        "y_max": (Scalar(0), "Neumann"),
        "z_min": (Scalar(0), "Neumann"),
        "z_max": (Scalar(0), "Neumann"),
    }
}

geometry = {
    "current collector": {
        x: {"min": Scalar(0), "max": Scalar(Lx)},
        y: {"min": Scalar(0), "max": Scalar(Ly)},
        z: {"min": Scalar(0), "max": Scalar(Lz)},
    }
}

# A box is meshed with hexahedra by the built-in unstructured generator
submesh_types = {"current collector": pybamm.UnstructuredMeshGenerator()}
var_pts = {x: 10, y: 8, z: 6}
mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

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

Nx_vis, Ny_vis, Nz_vis = 25, 20, 15
# Plot over the span of the cell centres, where the solution is defined
x_grid, y_grid, z_grid = (
    np.linspace(nodes[:, i].min(), nodes[:, i].max(), n)
    for i, n in enumerate((Nx_vis, Ny_vis, Nz_vis))
)
X, Y, Z = np.meshgrid(x_grid, y_grid, z_grid, indexing="ij")
grid_points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
T_interp_3d = interpolate(nodes, T_solution, grid_points).reshape(
    (Nx_vis, Ny_vis, Nz_vis)
)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
# Shared levels, so the uniform x = Lx/2 slice does not contour round-off
levels = np.linspace(0, 100, 26)
mid_y = Ny_vis // 2
mid_z = Nz_vis // 2
mid_x = Nx_vis // 2

im0 = axes[0].contourf(
    X[:, mid_y, :],
    Z[:, mid_y, :],
    T_interp_3d[:, mid_y, :],
    levels=levels,
    cmap="inferno",
)
axes[0].set_xlabel("x [m]")
axes[0].set_ylabel("z [m]")
axes[0].set_title(f"T(x,z) at y={y_grid[mid_y]:.2f}")
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].contourf(
    X[:, :, mid_z],
    Y[:, :, mid_z],
    T_interp_3d[:, :, mid_z],
    levels=levels,
    cmap="inferno",
)
axes[1].set_xlabel("x [m]")
axes[1].set_ylabel("y [m]")
axes[1].set_title(f"T(x,y) at z={z_grid[mid_z]:.2f}")
plt.colorbar(im1, ax=axes[1])

im2 = axes[2].contourf(
    Y[mid_x, :, :],
    Z[mid_x, :, :],
    T_interp_3d[mid_x, :, :],
    levels=levels,
    cmap="inferno",
)
axes[2].set_xlabel("y [m]")
axes[2].set_ylabel("z [m]")
axes[2].set_title(f"T(y,z) at x={x_grid[mid_x]:.2f}")
plt.colorbar(im2, ax=axes[2])

plt.tight_layout()
plt.show()

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(
    X[:, mid_y, :],
    Z[:, mid_y, :],
    T_interp_3d[:, mid_y, :],
    cmap="inferno",
    edgecolor="none",
    alpha=0.9,
)
ax.set_xlabel("x [m]")
ax.set_ylabel("z [m]")
ax.set_zlabel("T [°C]")
ax.set_title(f"T(x,z) at y={y_grid[mid_y]:.2f} (3D Surface)")
fig.colorbar(surf, ax=ax, shrink=0.5, label="Temperature [°C]")
plt.tight_layout()
plt.show()

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")
scatter = ax.scatter(
    nodes[:, 0], nodes[:, 1], nodes[:, 2], c=T_solution, cmap="inferno", s=15, alpha=0.6
)
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_zlabel("z [m]")
ax.set_title("3D Temperature Distribution (cell centroids)")
fig.colorbar(scatter, ax=ax, shrink=0.5, label="Temperature [°C]")
plt.tight_layout()
plt.show()


center_point = np.array([Lx / 2, Ly / 2, Lz / 2])
left_edge = np.array([0.1, Ly / 2, Lz / 2])
right_edge = np.array([Lx - 0.1, Ly / 2, Lz / 2])

T_center, T_left, T_right = interpolate(
    nodes, T_solution, np.array([center_point, left_edge, right_edge])
)

x_line_points = np.column_stack(
    [np.linspace(0, Lx, 50), np.full(50, Ly / 2), np.full(50, Lz / 2)]
)
T_line = griddata(nodes, T_solution, x_line_points, method="linear")

plt.figure(figsize=(8, 5))
plt.plot(x_line_points[:, 0], T_line, "b-", linewidth=2, label="Finite volume solution")
plt.axhline(100, color="r", linestyle="--", alpha=0.7, label="Left BC (100°C)")
plt.axhline(0, color="g", linestyle="--", alpha=0.7, label="Right BC (0°C)")
plt.xlabel("x [m]")
plt.ylabel("Temperature [°C]")
plt.title("Temperature Profile Along x-axis (centerline)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print("\nSTEADY-STATE HEAT DISTRIBUTION")
print(f"Center temperature: {T_center:.1f}°C")
print(f"Near left (hot): {T_left:.1f}°C")
print(f"Near right (cold): {T_right:.1f}°C")
print("Heat flows from left (100°C) to right (0°C)")
