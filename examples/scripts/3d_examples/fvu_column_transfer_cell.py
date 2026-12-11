"""A 3D DFN layer coupled to a pouch cell's thermal mesh by column transfers.

The layer (negative electrode | separator | positive electrode) is meshed
micro-scale through its thickness and full-scale across the 100 x 200 mm face.
The cell is a separate 8 mm thermal box with 3 control volumes through its
thickness. Temperature reaches the layer as ``pybamm.column_average`` of the
cell temperature; the layer's heat reaches the cell through
``pybamm.ColumnIntegral``, scaled by the number of layers per metre of cell.
"""

from __future__ import annotations

import time

import numpy as np

import pybamm
from pybamm.meshes.unstructured_submesh import _hex_grid

WIDTH, HEIGHT = 0.10, 0.20  # [m] y, z
# [m] thermal control volumes, placed clear of the layer: separate meshes with
# coincident faces would be paired by interface discovery
CELL_X_EDGES = (10e-3, 12e-3, 16e-3, 18e-3)
PTS_MICRO = {"negative electrode": 6, "separator": 3, "positive electrode": 6}
PTS_R = 8
ELECTRODES = list(PTS_MICRO)


def hex_box(x_edges, y_cells, z_cells):
    submesh = pybamm.UnstructuredSubMesh(
        *_hex_grid(
            np.asarray(x_edges),
            np.linspace(0, WIDTH, y_cells + 1),
            np.linspace(0, HEIGHT, z_cells + 1),
        )
    )
    submesh.detect_box_boundaries()
    return submesh


def build_model(cooled=True):
    model = pybamm.lithium_ion.BaseModel(name="DFN layer + thermal cell")
    param = model.param
    F, R = param.F, param.R
    i_cell = param.current_density_with_time
    T_amb = pybamm.Parameter("Ambient temperature [K]")
    h = pybamm.Parameter("Bottom heat transfer coefficient [W.m-2.K-1]")
    k_in = pybamm.Parameter("Cell in-plane thermal conductivity [W.m-1.K-1]")
    k_through = pybamm.Parameter("Cell through-plane thermal conductivity [W.m-1.K-1]")
    rho_cp = pybamm.Parameter("Cell volumetric heat capacity [J.m-3.K-1]")
    L_layer = param.n.L + param.s.L + param.p.L
    # stack repeat thickness: the foils are not meshed here but take up half
    # their thickness in each layer
    L_repeat = L_layer + (param.n.L_cc + param.p.L_cc) / 2
    H_cell = CELL_X_EDGES[-1] - CELL_X_EDGES[0]

    T = pybamm.Variable("Cell temperature [K]", "cell")
    T_n, T_s, T_p = (pybamm.column_average(T, d) for d in ELECTRODES)
    T_e = pybamm.concatenation(T_n, T_s, T_p)

    def var(name, domain, aux=None):
        return pybamm.Variable(name, domain, aux)

    c_e_n, c_e_s, c_e_p = (
        var(f"{d.split()[0].capitalize()} electrolyte concentration [mol.m-3]", d)
        for d in ELECTRODES
    )
    phi_e_n, phi_e_s, phi_e_p = (
        var(f"{d.split()[0].capitalize()} electrolyte potential [V]", d)
        for d in ELECTRODES
    )
    c_e = pybamm.concatenation(c_e_n, c_e_s, c_e_p)
    phi_e = pybamm.concatenation(phi_e_n, phi_e_s, phi_e_p)
    phi_s_n = var("Negative electrode potential [V]", "negative electrode")
    phi_s_p = var("Positive electrode potential [V]", "positive electrode")
    c_s_n = var(
        "Negative particle concentration [mol.m-3]",
        "negative particle",
        {"secondary": "negative electrode"},
    )
    c_s_p = var(
        "Positive particle concentration [mol.m-3]",
        "positive particle",
        {"secondary": "positive electrode"},
    )

    eps_n, eps_s, eps_p = (
        pybamm.Parameter(f"{name} porosity")
        for name in ["Negative electrode", "Separator", "Positive electrode"]
    )
    eps_s_n, eps_s_p = (
        pybamm.Parameter(f"{name} electrode active material volume fraction")
        for name in ["Negative", "Positive"]
    )

    def across(n, s, p):
        return pybamm.concatenation(
            *(
                pybamm.PrimaryBroadcast(v, d)
                for v, d in zip((n, s, p), ELECTRODES, strict=True)
            )
        )

    eps = across(eps_n, eps_s, eps_p)
    tor = across(eps_n**param.n.b_e, eps_s**param.s.b_e, eps_p**param.p.b_e)
    a_n = 3 * eps_s_n / param.n.prim.R_typ
    a_p = 3 * eps_s_p / param.p.prim.R_typ

    c_surf_n, c_surf_p = pybamm.surf(c_s_n), pybamm.surf(c_s_p)
    sto_n = c_surf_n / param.n.prim.c_max
    sto_p = c_surf_p / param.p.prim.c_max
    U_n, U_p = param.n.prim.U(sto_n, T_n), param.p.prim.U(sto_p, T_p)
    j_n = (
        2
        * param.n.prim.j0(c_e_n, c_surf_n, T_n)
        * pybamm.sinh(param.n.prim.ne / 2 * F * (phi_s_n - phi_e_n - U_n) / (R * T_n))
    )
    j_p = (
        2
        * param.p.prim.j0(c_e_p, c_surf_p, T_p)
        * pybamm.sinh(param.p.prim.ne / 2 * F * (phi_s_p - phi_e_p - U_p) / (R * T_p))
    )
    a_j_n, a_j_p = a_n * j_n, a_p * j_p
    a_j = pybamm.concatenation(a_j_n, pybamm.PrimaryBroadcast(0, "separator"), a_j_p)

    for c_s, j, prim, particle, T_layer, c0 in [
        (c_s_n, j_n, param.n.prim, "negative particle", T_n, "negative"),
        (c_s_p, j_p, param.p.prim, "positive particle", T_p, "positive"),
    ]:
        D = prim.D(c_s, pybamm.PrimaryBroadcast(T_layer, particle))
        model.rhs[c_s] = pybamm.div(D * pybamm.grad(c_s))
        model.boundary_conditions[c_s] = {
            "left": (pybamm.Scalar(0), "Neumann"),
            "right": (-j / (F * pybamm.surf(D)), "Neumann"),
        }
        model.initial_conditions[c_s] = pybamm.Parameter(
            f"Initial concentration in {c0} electrode [mol.m-3]"
        )

    # Scale the potential equations by each meshed length squared, as
    # pybamm.lithium_ion.BasicDFNUnstructured does, for conditioning
    L_scale = param.L_x**2 * WIDTH**2 * HEIGHT**2
    sides = ["left", "right", "front", "back", "bottom", "top"]
    zero_flux = {side: (pybamm.Scalar(0), "Neumann") for side in sides}
    sigma_n = param.n.sigma(sto_n, T_n) * eps_s_n**param.n.b_s
    sigma_p = param.p.sigma(sto_p, T_p) * eps_s_p**param.p.b_s
    model.algebraic[phi_s_n] = L_scale * (
        pybamm.div(-sigma_n * pybamm.grad(phi_s_n)) + a_j_n
    )
    model.algebraic[phi_s_p] = L_scale * (
        pybamm.div(-sigma_p * pybamm.grad(phi_s_p)) + a_j_p
    )
    model.boundary_conditions[phi_s_n] = {
        **zero_flux,
        "left": (pybamm.Scalar(0), "Dirichlet"),
    }
    model.boundary_conditions[phi_s_p] = {
        **zero_flux,
        "right": (i_cell / pybamm.boundary_value(-sigma_p, "right"), "Neumann"),
    }
    model.initial_conditions[phi_s_n] = pybamm.Scalar(0)
    model.initial_conditions[phi_s_p] = param.ocv_init

    kappa = param.kappa_e(c_e, T_e) * tor
    kappa_D = kappa * param.chiRT_over_Fc(c_e, T_e)
    model.algebraic[phi_e] = L_scale * (
        pybamm.div(kappa_D * pybamm.grad(c_e))
        - pybamm.div(kappa * pybamm.grad(phi_e))
        - a_j
    )
    model.boundary_conditions[phi_e] = dict(zero_flux)
    model.initial_conditions[phi_e] = -param.n.prim.U_init

    D_e = tor * param.D_e(c_e, T_e)
    t_plus = param.t_plus(c_e, T_e)
    model.rhs[c_e] = (1 / eps) * (
        pybamm.div(D_e * pybamm.grad(c_e))
        - pybamm.div((t_plus * kappa_D / F) * pybamm.grad(c_e))
        + pybamm.div((t_plus * kappa / F) * pybamm.grad(phi_e))
        + a_j / F
    )
    model.boundary_conditions[c_e] = dict(zero_flux)
    model.initial_conditions[c_e] = param.c_e_init_av

    face = pybamm.BoundaryIntegral(
        pybamm.PrimaryBroadcast(1, "positive electrode"), "right"
    )
    voltage = pybamm.BoundaryIntegral(phi_s_p, "right") / face

    # Heat referenced to the collector potentials (0 V and V): over the layer
    # it integrates to I (OCV - V) - I T dOCV/dT, kinetic and ohmic losses included
    q = pybamm.concatenation(
        a_j_n * (-U_n + T_n * param.n.prim.dUdT(sto_n)),
        pybamm.PrimaryBroadcast(0, "separator"),
        a_j_p * (voltage - U_p + T_p * param.p.prim.dUdT(sto_p)),
    )
    Q = pybamm.ColumnIntegral(q, "cell") / L_repeat

    conductivity = pybamm.VectorField(
        *(pybamm.PrimaryBroadcast(k, "cell") for k in (k_through, k_in, k_in))
    )
    model.rhs[T] = (pybamm.div(conductivity * pybamm.grad(T)) + Q) / rho_cp
    model.initial_conditions[T] = pybamm.PrimaryBroadcast(T_amb, "cell")
    insulated = {side: (pybamm.Scalar(0), "Neumann") for side in sides}
    if cooled:
        # bottom face: outward normal is -z, so dT/dz = +h (T - T_amb) / k
        T_b = pybamm.boundary_value(T, "bottom")
        insulated["bottom"] = (h * (T_b - T_amb) / k_in, "Neumann")
    model.boundary_conditions[T] = insulated

    # Energy book-keeping: heat into the cell, and the heat of H / L_repeat layers
    xyz = [pybamm.SpatialVariable(f"{a}_cell", "cell") for a in "xyz"]
    layer_xyz = [pybamm.SpatialVariable(f"{a}_layer", ELECTRODES) for a in "xyz"]
    E_cell = pybamm.Variable("Heat into cell [J]")
    E_layers = pybamm.Variable("Heat of H/L layers [J]")
    model.rhs[E_cell] = pybamm.Integral(Q, xyz)
    model.rhs[E_layers] = H_cell / L_repeat * pybamm.Integral(q, layer_xyz)
    model.initial_conditions[E_cell] = pybamm.Scalar(0)
    model.initial_conditions[E_layers] = pybamm.Scalar(0)

    stored = pybamm.Integral(rho_cp * (T - T_amb), xyz)
    model.variables = {
        "Time [s]": pybamm.t,
        "Voltage [V]": voltage,
        "Cell temperature [K]": T,
        "Layer temperature [K]": T_e,
        "Layer heat source [W.m-3]": q,
        "Cell heat source [W.m-3]": Q,
        "Heat into cell [J]": E_cell,
        "Heat of H/L layers [J]": E_layers,
        "Heat stored in cell [J]": stored,
        "Maximum cell temperature [K]": pybamm.max(T),
        "Minimum cell temperature [K]": pybamm.min(T),
    }
    model.events = [
        pybamm.Event("Minimum voltage [V]", voltage - param.voltage_low_cut)
    ]
    return model


def build_mesh_inputs(thermal_yz, layer_yz, param_values):
    L_n = param_values["Negative electrode thickness [m]"]
    L_s = param_values["Separator thickness [m]"]
    L_p = param_values["Positive electrode thickness [m]"]
    x0 = {"negative electrode": 0, "separator": L_n, "positive electrode": L_n + L_s}
    lengths = {"negative electrode": L_n, "separator": L_s, "positive electrode": L_p}
    submesh_types = {"cell": hex_box(CELL_X_EDGES, *thermal_yz)}
    for d in ELECTRODES:
        x_edges = x0[d] + np.linspace(0, lengths[d], PTS_MICRO[d] + 1)
        submesh_types[d] = hex_box(x_edges, *layer_yz)
    geometry, var_pts = {}, {}
    for electrode in ("negative", "positive"):
        r = pybamm.SpatialVariable(
            f"r_{electrode[0]}", f"{electrode} particle", coord_sys="spherical polar"
        )
        R_typ = param_values[f"{electrode.capitalize()} particle radius [m]"]
        geometry[f"{electrode} particle"] = {r: {"min": 0, "max": R_typ}}
        var_pts[r] = PTS_R
        submesh_types[f"{electrode} particle"] = pybamm.Uniform1DSubMesh
    spatial_methods = {
        **{d: pybamm.FiniteVolumeUnstructured() for d in [*ELECTRODES, "cell"]},
        "negative particle": pybamm.FiniteVolume(),
        "positive particle": pybamm.FiniteVolume(),
    }
    return geometry, var_pts, submesh_types, spatial_methods


def run(thermal_yz=(5, 8), layer_yz=(5, 8), c_rate=2.0, cooled=True):
    param_values = pybamm.ParameterValues("Chen2020")
    # One layer of the face: its capacity sets the current
    area = WIDTH * HEIGHT
    capacity = (
        param_values["Nominal cell capacity [A.h]"]
        * area
        / (param_values["Electrode width [m]"] * param_values["Electrode height [m]"])
    )
    param_values.update(
        {
            "Electrode width [m]": WIDTH,
            "Electrode height [m]": HEIGHT,
            "Nominal cell capacity [A.h]": capacity,
            "Current function [A]": c_rate * capacity,
            "Ambient temperature [K]": 298.15,
            "Bottom heat transfer coefficient [W.m-2.K-1]": 1000.0,
            "Cell in-plane thermal conductivity [W.m-1.K-1]": 30.0,
            "Cell through-plane thermal conductivity [W.m-1.K-1]": 1.0,
            "Cell volumetric heat capacity [J.m-3.K-1]": 2.3e6,
        }
    )
    geometry, var_pts, submesh_types, spatial_methods = build_mesh_inputs(
        thermal_yz, layer_yz, param_values
    )
    sim = pybamm.Simulation(
        build_model(cooled),
        parameter_values=param_values,
        geometry=geometry,
        var_pts=var_pts,
        submesh_types=submesh_types,
        spatial_methods=spatial_methods,
    )
    tic = time.perf_counter()
    solution = sim.solve([0, 3600 / c_rate])
    toc = time.perf_counter() - tic
    return sim, solution, toc


def report(label, sim, solution, toc):
    t_end = solution.t[-1]
    gen = solution["Heat into cell [J]"](t_end)
    layers = solution["Heat of H/L layers [J]"](t_end)
    stored = solution["Heat stored in cell [J]"](t_end)
    print(
        f"{label}: {sim.built_model.len_rhs_and_alg} states, solved in {toc:.1f} s, "
        f"ended at {t_end / 60:.1f} min, V = {solution['Voltage [V]'](t_end):.3f} V\n"
        f"  heat into cell {gen:.6g} J, heat of H/L layers {layers:.6g} J "
        f"(relative difference {abs(gen - layers) / layers:.1e})\n"
        f"  heat stored {stored:.6g} J, "
        f"T range {solution['Minimum cell temperature [K]'](t_end) - 273.15:.2f}"
        f"-{solution['Maximum cell temperature [K]'](t_end) - 273.15:.2f} degC"
    )


def footprint_map(ax, submesh, values, x_range, norm, cmap):
    """Draw the (y, z) footprints of the cells whose x lies in ``x_range``."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    corners = submesh.vertices[submesh.elements]
    lo, hi = corners.min(axis=1), corners.max(axis=1)
    x_mid = submesh.cell_centroids[:, 0]
    keep = np.flatnonzero((x_mid > x_range[0]) & (x_mid < x_range[1]))
    patches = [
        Rectangle((lo[k, 1] * 1e3, lo[k, 2] * 1e3), *((hi[k, 1:] - lo[k, 1:]) * 1e3))
        for k in keep
    ]
    collection = PatchCollection(patches, cmap=cmap, norm=norm, edgecolor="k", lw=0.4)
    collection.set_array(values[keep])
    ax.add_collection(collection)
    ax.set(xlim=(0, WIDTH * 1e3), ylim=(0, HEIGHT * 1e3), aspect="equal")
    ax.set_xlabel("y [mm]")
    return plt.colorbar(collection, ax=ax)


def plot(results, filename=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    fig, axes = plt.subplots(len(results), 3, figsize=(10, 4.2 * len(results)))
    axes = np.atleast_2d(axes)
    fields = {}
    for label, (_, solution, _) in results.items():
        t_end = solution.t[-1]
        fields[label] = {
            name: solution[name](t_end)
            for name in [
                "Cell temperature [K]",
                "Layer temperature [K]",
                "Cell heat source [W.m-3]",
            ]
        }
    T_all = (
        np.concatenate([f[k] for f in fields.values() for k in list(f)[:2]]) - 273.15
    )
    T_norm = Normalize(T_all.min(), T_all.max())
    Q_all = np.concatenate([f["Cell heat source [W.m-3]"] for f in fields.values()])
    Q_norm = Normalize(Q_all.min() / 1e3, Q_all.max() / 1e3)
    middle_cv = (CELL_X_EDGES[1], CELL_X_EDGES[2])
    for row, (label, (sim, _, _)) in zip(axes, results.items(), strict=True):
        f = fields[label]
        layer = pybamm.UnstructuredSubMesh.combine([sim.mesh[d] for d in ELECTRODES])
        separator_x = (layer.cell_centroids[:, 0].min(), np.inf)
        bar = footprint_map(
            row[0],
            sim.mesh["cell"],
            f["Cell temperature [K]"] - 273.15,
            middle_cv,
            T_norm,
            "inferno",
        )
        bar.set_label("degC")
        bar = footprint_map(
            row[1],
            layer,
            f["Layer temperature [K]"] - 273.15,
            separator_x,
            T_norm,
            "inferno",
        )
        bar.set_label("degC")
        bar = footprint_map(
            row[2],
            sim.mesh["cell"],
            f["Cell heat source [W.m-3]"] / 1e3,
            middle_cv,
            Q_norm,
            "viridis",
        )
        bar.set_label("kW/m3")
        row[0].set_ylabel(f"{label}\nz [mm]")
    for ax, title in zip(
        axes[0],
        [
            "Cell temperature (middle CV)",
            "Layer temperature = column_average(T)",
            "Cell heat source = ColumnIntegral(q)/L",
        ],
        strict=True,
    ):
        ax.set_title(title, fontsize=10)
    fig.suptitle("End of a 2C discharge, bottom face cooled")
    fig.tight_layout()
    if filename:
        fig.savefig(filename, dpi=130)
    return fig


if __name__ == "__main__":
    report("adiabatic, matching grids", *run((5, 8), (5, 8), cooled=False))
    results = {
        "matching grids": run((5, 8), (5, 8)),
        "non-matching grids": run((3, 5), (5, 8)),
    }
    for label, result in results.items():
        report(f"cooled, {label}", *result)
    plot(results)
    import matplotlib.pyplot as plt

    plt.show()
