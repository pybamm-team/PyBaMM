"""Simulate one long-duration discharge and recharge of an alkaline iron–air cell."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import pybamm

FARADAY = 96485.33212  # C/mol of electrons
FE_MOLAR_MASS = 55.845  # g/mol

# Illustrative cell effective parameters. Areas are geometric, not catalyst surface areas.
PARAMETERS = {
    "Active iron inventory [g]": 100.0,
    "Iron electrode area [cm2]": 100.0,
    "Pt/C electrode area [cm2]": 100.0,
    "IrO2 electrode area [cm2]": 100.0,
    "Charge target reduced iron fraction": 0.85,
    "Discharge minimum reduced iron fraction": 0.25,
    "Fully reduced iron electrode porosity": 0.45,
    "Minimum operating porosity": 0.12,
    "Effective solid expansion coefficient": 0.65,
    "Reference porosity": 0.45,
    "Porosity transport exponent": 1.5,
    "Reference pore resistance [Ohm]": 0.050,
    "Other cell resistance [Ohm]": 0.10,
    "Effective reversible voltage [V]": 1.28,
    "Iron activation scale [V]": 0.050,
    "Iron characteristic current density [A/cm2]": 0.0030,
    "Pt/C ORR activation scale [V]": 0.065,
    "Pt/C ORR characteristic current density [A/cm2]": 0.0010,
    "Pt/C oxygen limiting current density [A/cm2]": 0.025,
    "Oxygen transport loss scale [V]": 0.050,
    "IrO2 OER activation scale [V]": 0.090,
    "IrO2 OER characteristic current density [A/cm2]": 0.0007,
    "Iron recharge current efficiency": 0.85,
    "Minimum discharge voltage [V]": 0.60,
    "Maximum recharge voltage [V]": 2.00,
}


def build_model(charging):
    """Build the appropriate iron and positive-electrode reactions for one phase."""
    phase = "charge" if charging else "discharge"
    model = pybamm.BaseModel(name=f"Alkaline Fe-air {phase}")
    p = pybamm.Parameter
    current = pybamm.InputParameter("Current magnitude [A]")
    initial_fraction = pybamm.InputParameter("Initial reduced iron fraction")
    reduced = pybamm.Variable("Reduced iron fraction")
    energy = pybamm.Variable("Phase energy [Wh]")
    n_fe = p("Active iron inventory [g]") / FE_MOLAR_MASS
    porosity_reduced = p("Fully reduced iron electrode porosity")
    porosity_ref = p("Reference porosity")
    porosity = porosity_reduced - (
        p("Effective solid expansion coefficient")
        * (1 - porosity_reduced)
        * (1 - reduced)
    )

    # Bruggeman-type transport scaling with a thickness correction at fixed iron loading.
    thickness_ratio = (1 - porosity_ref) / (1 - porosity_reduced)
    pore_resistance = (
        p("Reference pore resistance [Ohm]")
        * thickness_ratio
        * (porosity_ref / porosity) ** p("Porosity transport exponent")
    )
    pore_loss = current * pore_resistance
    ohmic_loss = current * p("Other cell resistance [Ohm]")
    iron_loss = p("Iron activation scale [V]") * pybamm.arcsinh(
        current
        / (
            p("Iron electrode area [cm2]")
            * p("Iron characteristic current density [A/cm2]")
        )
    )
    gas_oxygen = 1000 * current * pybamm.t / (4 * FARADAY)
    zero = pybamm.Scalar(0)

    if charging:
        iron_current = current * p("Iron recharge current efficiency")
        reduced_iron_rate = iron_current / (2 * FARADAY)
        hydrogen = 1000 * (current - iron_current) * pybamm.t / (2 * FARADAY)
        orr_oxygen, oer_oxygen = zero, gas_oxygen
        positive_loss = p("IrO2 OER activation scale [V]") * pybamm.arcsinh(
            current
            / (
                p("IrO2 electrode area [cm2]")
                * p("IrO2 OER characteristic current density [A/cm2]")
            )
        )
        oxygen_loss = zero
        voltage = (
            p("Effective reversible voltage [V]")
            + iron_loss
            + positive_loss
            + ohmic_loss
            + pore_loss
        )
        events = [
            pybamm.Event(
                "Recharge target reached",
                p("Charge target reduced iron fraction") - reduced,
            ),
            pybamm.Event(
                "Maximum recharge voltage", p("Maximum recharge voltage [V]") - voltage
            ),
        ]
    else:
        reduced_iron_rate = -current / (2 * FARADAY)
        hydrogen = zero
        orr_oxygen, oer_oxygen = gas_oxygen, zero
        cathode_j = current / p("Pt/C electrode area [cm2]")
        positive_loss = p("Pt/C ORR activation scale [V]") * pybamm.arcsinh(
            cathode_j / p("Pt/C ORR characteristic current density [A/cm2]")
        )
        oxygen_loss = -p("Oxygen transport loss scale [V]") * pybamm.log(
            1 - cathode_j / p("Pt/C oxygen limiting current density [A/cm2]")
        )
        voltage = (
            p("Effective reversible voltage [V]")
            - iron_loss
            - positive_loss
            - ohmic_loss
            - pore_loss
            - oxygen_loss
        )
        events = [
            pybamm.Event(
                "Discharge iron reserve reached",
                reduced - p("Discharge minimum reduced iron fraction"),
            ),
            pybamm.Event(
                "Minimum operating porosity", porosity - p("Minimum operating porosity")
            ),
            pybamm.Event(
                "Minimum discharge voltage",
                voltage - p("Minimum discharge voltage [V]"),
            ),
        ]

    model.rhs = {reduced: reduced_iron_rate / n_fe, energy: current * voltage / 3600}
    model.initial_conditions = {reduced: initial_fraction, energy: zero}
    model.variables = {
        "Reduced iron fraction": reduced,
        "Metallic iron [g]": p("Active iron inventory [g]") * reduced,
        "Oxidized iron equivalent [g]": p("Active iron inventory [g]") * (1 - reduced),
        "Iron electrode porosity": porosity,
        "Pore resistance [Ohm]": pore_resistance,
        "Cell voltage [V]": voltage,
        "Current magnitude [A]": current,
        "Power magnitude [W]": current * voltage,
        "Phase charge throughput [Ah]": current * pybamm.t / 3600,
        "Phase energy [Wh]": energy,
        "Oxygen consumed [mmol]": orr_oxygen,
        "Oxygen evolved [mmol]": oer_oxygen,
        "Hydrogen evolved [mmol]": hydrogen,
        "Iron activation loss [V]": iron_loss,
        "Positive electrode activation loss [V]": positive_loss,
        "Pore loss [V]": pore_loss,
        "Other ohmic loss [V]": ohmic_loss,
        "Oxygen transport loss [V]": oxygen_loss,
    }
    model.events = events
    return model


def simulate_phase(charging, current, initial_fraction, hours, parameters):
    model = build_model(charging)
    sim = pybamm.Simulation(model, parameter_values=pybamm.ParameterValues(parameters))
    solution = sim.solve(
        [0, hours * 3600],
        inputs={
            "Current magnitude [A]": current,
            "Initial reduced iron fraction": initial_fraction,
        },
    )
    times = np.linspace(0, solution.t[-1], 301)
    results = {"Phase time [h]": times / 3600}
    for name in model.variables:
        results[name] = np.broadcast_to(np.asarray(solution[name](times)), times.shape)
    return results, solution.termination


def simulate_cycle(discharge_current, charge_current, hours, parameters):
    for value, description in (
        (discharge_current, "Discharge current"),
        (charge_current, "Recharge current"),
        (hours, "Maximum phase duration"),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{description} must be positive and finite.")
    if not math.isfinite(hours * 3600):
        raise ValueError("Maximum phase duration is too large.")
    porosity_reduced = parameters["Fully reduced iron electrode porosity"]
    if not 0 < porosity_reduced < 1:
        raise ValueError(
            "Fully reduced iron electrode porosity must be between 0 and 1."
        )
    limit = (
        parameters["Pt/C oxygen limiting current density [A/cm2]"]
        * parameters["Pt/C electrode area [cm2]"]
    )
    if discharge_current >= limit or math.isclose(discharge_current, limit):
        raise ValueError(
            f"Discharge current must be below the Pt/C oxygen limit of {limit:g} A."
        )
    target = parameters["Charge target reduced iron fraction"]
    reserve = parameters["Discharge minimum reduced iron fraction"]
    if not 0 <= reserve < target <= 1:
        raise ValueError(
            "The reduced iron fractions must satisfy 0 ≤ reserve < target ≤ 1."
        )
    if not 0 < parameters["Iron recharge current efficiency"] <= 1:
        raise ValueError(
            "Iron recharge efficiency must be greater than 0 and at most 1."
        )
    expansion = parameters["Effective solid expansion coefficient"]
    minimum_porosity = parameters["Minimum operating porosity"]
    initial_porosity = porosity_reduced - expansion * (1 - porosity_reduced) * (
        1 - target
    )
    if not (
        math.isfinite(expansion)
        and expansion >= 0
        and 0 < minimum_porosity < initial_porosity
    ):
        raise ValueError(
            "Initial operating porosity must exceed a positive minimum and expansion must be finite and nonnegative."
        )
    discharge, discharge_stop = simulate_phase(
        False, discharge_current, target, hours, parameters
    )
    charge, charge_stop = simulate_phase(
        True,
        charge_current,
        float(discharge["Reduced iron fraction"][-1]),
        hours,
        parameters,
    )
    return discharge, discharge_stop, charge, charge_stop


def plot_results(discharge, charge, output_file, minimum_porosity):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    fig.suptitle(
        "Rechargeable iron–air cell with a Pt/C discharge electrode", weight="bold"
    )
    for result, offset, label, color in (
        (discharge, 0, "Discharge · Pt/C", "#176b73"),
        (charge, discharge["Phase time [h]"][-1], "Recharge · IrO₂", "#9b4a2d"),
    ):
        time = result["Phase time [h]"] + offset
        axes[0, 0].plot(time, result["Cell voltage [V]"], color=color, label=label)
        axes[0, 1].plot(time, 100 * result["Iron electrode porosity"], color=color)
        axes[1, 0].plot(time, 100 * result["Reduced iron fraction"], color=color)
        axes[1, 1].plot(time, result["Phase energy [Wh]"], color=color, label=label)
    axes[0, 1].axhline(
        100 * minimum_porosity,
        color="#555555",
        linestyle="--",
        label="Minimum porosity",
    )
    for axis, ylabel in zip(
        axes.flat,
        (
            "Cell voltage [V]",
            "Iron electrode porosity [%]",
            "Reduced iron [%]",
            "Phase energy [Wh]",
        ),
        strict=True,
    ):
        axis.set(xlabel="Elapsed cycle time [h]", ylabel=ylabel)
        axis.grid(alpha=0.25)
    for axis in (axes[0, 0], axes[0, 1], axes[1, 1]):
        axis.legend(frameon=False)
    fig.savefig(output_file, dpi=180)
    plt.close(fig)


def phase_summary(results, reason):
    return {
        "termination": reason,
        "initial": {name: float(values[0]) for name, values in results.items()},
        "final": {name: float(values[-1]) for name, values in results.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discharge-a", type=float, default=0.5759)
    parser.add_argument("--charge-a", type=float, default=0.60)
    parser.add_argument(
        "--hours", type=float, default=200, help="Maximum time per phase."
    )
    parser.add_argument(
        "--porosity",
        type=float,
        default=PARAMETERS["Fully reduced iron electrode porosity"],
        help="Fully reduced iron electrode porosity as a fraction.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("fe_air_results"))
    args = parser.parse_args()
    parameters = {**PARAMETERS, "Fully reduced iron electrode porosity": args.porosity}
    try:
        discharge, discharge_stop, charge, charge_stop = simulate_cycle(
            args.discharge_a, args.charge_a, args.hours, parameters
        )
    except (ValueError, pybamm.SolverError) as error:
        parser.error(str(error))

    restored = (
        abs(charge["Reduced iron fraction"][-1] - discharge["Reduced iron fraction"][0])
        < 1e-6
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "cycle.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["Phase", "Cycle time [h]", *discharge])
        offset = 0.0
        for phase, results in (("discharge", discharge), ("recharge", charge)):
            for row in zip(*results.values(), strict=True):
                writer.writerow([phase, offset + row[0], *row])
            offset += results["Phase time [h]"][-1]

    summary = {
        "model": "Lumped alkaline Fe-air with separate Pt/C ORR and IrO2/Ti OER electrodes",
        "pybamm_version": pybamm.__version__,
        "parameter_status": "Illustrative and uncalibrated",
        "maximum_hours_per_phase": args.hours,
        "parameters": parameters,
        "discharge": phase_summary(discharge, discharge_stop),
        "recharge": phase_summary(charge, charge_stop),
        "restored_initial_iron_fraction": bool(restored),
        "dc_round_trip_energy_efficiency": (
            float(discharge["Phase energy [Wh]"][-1] / charge["Phase energy [Wh]"][-1])
            if restored
            else None
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(
        discharge,
        charge,
        args.output_dir / "cycle.png",
        parameters["Minimum operating porosity"],
    )
    print(f"Discharge: {discharge_stop} after {discharge['Phase time [h]'][-1]:.2f} h")
    print(f"Recharge: {charge_stop} after {charge['Phase time [h]'][-1]:.2f} h")
    print(f"Saved cycle.csv, summary.json and cycle.png in {args.output_dir}")


if __name__ == "__main__":
    main()
