"""Simulate constant-current discharge of an alkaline Al–air cell with a MnO₂/C cathode."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import pybamm

FARADAY = 96485.33212  # C/mol of electrons
AL_MOLAR_MASS = 26.9815385  # g/mol

# Illustrative parameters for a fixed alkaline electrolyte and cathode configuration.
# Calibrate the effective voltage and rate parameters to a measured cell.
PARAMETERS = {
    "Initial aluminum mass [g]": 0.50,
    "Aluminum anode area [cm2]": 10.0,
    "MnO2 air cathode area [cm2]": 10.0,
    "Effective reference voltage [V]": 1.65,
    "Anode activation scale [V]": 0.050,
    "Anode characteristic current density [A/cm2]": 0.004,
    "MnO2 cathode activation scale [V]": 0.075,
    "MnO2 cathode characteristic current density [A/cm2]": 0.003,
    "Air cathode limiting current density [A/cm2]": 0.035,
    "Oxygen transport loss scale [V]": 0.040,
    "Bulk cell resistance [Ohm]": 0.50,
    "Initial passive film thickness [nm]": 50.0,
    "Passive film formation coefficient [nm cm2/mol]": 4.0e6,
    "Passive film dissolution rate constant [1/s]": 2.0e-5,
    "Effective passive film conductivity [S/m]": 3.0e-4,
    "Bare aluminum corrosion current density [A/cm2]": 0.0015,
    "Corrosion attenuation thickness [nm]": 200.0,
    "Discharge voltage cutoff [V]": 0.90,
}


def build_model():
    """Define the cell balances, voltage losses and discharge events."""
    model = pybamm.BaseModel(name="Al-air with a MnO2/C cathode")
    p = pybamm.Parameter
    current = pybamm.InputParameter("Applied current [A]")
    anode_area = p("Aluminum anode area [cm2]")
    cathode_area = p("MnO2 air cathode area [cm2]")
    mass = pybamm.Variable("Aluminum remaining [g]")
    film = pybamm.Variable("Aluminum passive film thickness [nm]")
    hydrogen = pybamm.Variable("Hydrogen evolved [mmol]")
    energy = pybamm.Variable("Energy delivered [Wh]")

    # Internal corrosion is separate from the current delivered to the load.
    corrosion = (
        anode_area
        * p("Bare aluminum corrosion current density [A/cm2]")
        * (pybamm.exp(-film / p("Corrosion attenuation thickness [nm]")))
    )
    al_rate = (current + corrosion) / (3 * FARADAY)
    j_anode = current / anode_area
    j_cathode = current / cathode_area
    j_limit = p("Air cathode limiting current density [A/cm2]")
    oxygen_fraction = 1 - j_cathode / j_limit
    anode_loss = p("Anode activation scale [V]") * pybamm.arcsinh(
        j_anode / p("Anode characteristic current density [A/cm2]")
    )
    cathode_loss = p("MnO2 cathode activation scale [V]") * pybamm.arcsinh(
        j_cathode / p("MnO2 cathode characteristic current density [A/cm2]")
    )
    oxygen_loss = -p("Oxygen transport loss scale [V]") * pybamm.log(oxygen_fraction)
    ohmic_loss = current * p("Bulk cell resistance [Ohm]")
    film_resistance = (film * 1e-9) / (
        p("Effective passive film conductivity [S/m]") * anode_area * 1e-4
    )
    film_loss = current * film_resistance
    voltage = (
        p("Effective reference voltage [V]")
        - anode_loss
        - cathode_loss
        - oxygen_loss
        - ohmic_loss
        - film_loss
    )
    power = current * voltage

    model.rhs = {
        mass: -AL_MOLAR_MASS * al_rate,
        film: (
            p("Passive film formation coefficient [nm cm2/mol]") * al_rate / anode_area
            - p("Passive film dissolution rate constant [1/s]") * film
        ),
        hydrogen: 1000 * corrosion / (2 * FARADAY),
        energy: power / 3600,
    }
    initial_mass = p("Initial aluminum mass [g]")
    model.initial_conditions = {
        mass: initial_mass,
        film: p("Initial passive film thickness [nm]"),
        hydrogen: pybamm.Scalar(0),
        energy: pybamm.Scalar(0),
    }
    model.variables = {
        "Voltage [V]": voltage,
        "Current [A]": current,
        "Cathode current density [mA/cm2]": 1000 * j_cathode,
        "Power [W]": power,
        "Discharge capacity [Ah]": current * pybamm.t / 3600,
        "Energy delivered [Wh]": energy,
        "Aluminum remaining [g]": mass,
        "Useful aluminum consumed [g]": AL_MOLAR_MASS
        * current
        * pybamm.t
        / (3 * FARADAY),
        "Corrosion aluminum consumed [g]": AL_MOLAR_MASS * hydrogen * 2 / (3 * 1000),
        "Corrosion current [A]": corrosion,
        "Hydrogen evolved [mmol]": hydrogen,
        "Oxygen consumed [mmol]": 1000 * current * pybamm.t / (4 * FARADAY),
        "Cathode surface oxygen fraction": oxygen_fraction,
        "Aluminum passive film thickness [nm]": film,
        "Anode activation loss [V]": anode_loss,
        "Cathode activation loss [V]": cathode_loss,
        "Oxygen transport loss [V]": oxygen_loss,
        "Bulk ohmic loss [V]": ohmic_loss,
        "Passive film loss [V]": film_loss,
    }
    model.events = [
        pybamm.Event("Aluminum depleted", mass),
        pybamm.Event(
            "Discharge voltage cutoff", voltage - p("Discharge voltage cutoff [V]")
        ),
    ]
    return model


def simulate(current, hours, parameters):
    """Solve and sample at regular times through the actual endpoint."""
    if not math.isfinite(hours) or hours <= 0 or not math.isfinite(hours * 3600):
        raise ValueError("Duration must be a positive, finite number of hours.")
    limit = (
        parameters["Air cathode limiting current density [A/cm2]"]
        * parameters["MnO2 air cathode area [cm2]"]
    )
    if not 0 <= current < limit or math.isclose(current, limit, rel_tol=1e-12):
        raise ValueError(
            f"Current must be at least 0 A and below the {limit:g} A oxygen limit."
        )

    model = build_model()
    simulation = pybamm.Simulation(
        model, parameter_values=pybamm.ParameterValues(parameters)
    )
    solution = simulation.solve(
        [0, hours * 3600], inputs={"Applied current [A]": current}
    )
    times = np.linspace(0, solution.t[-1], 301)
    results = {"Time [s]": times}
    for name in model.variables:
        values = np.asarray(solution[name](times))
        results[name] = np.broadcast_to(values, times.shape)
    return results, solution.termination


def plot_results(results, output_file, cutoff):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    hours = results["Time [s]"] / 3600
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    fig.suptitle("Aluminum–air discharge with an MnO₂/C cathode", weight="bold")
    voltage, aluminum, film, gas = axes.flat
    voltage.plot(hours, results["Voltage [V]"], color="#176b73", label="Cell voltage")
    voltage.axhline(cutoff, color="#9b4a2d", linestyle="--", label="Voltage cutoff")
    voltage.set_ylabel("Voltage [V]")
    aluminum.plot(
        hours, results["Aluminum remaining [g]"], color="#176b73", label="Remaining"
    )
    aluminum.plot(
        hours, results["Useful aluminum consumed [g]"], label="Consumed by load"
    )
    aluminum.plot(
        hours, results["Corrosion aluminum consumed [g]"], label="Lost to corrosion"
    )
    aluminum.set_ylabel("Aluminum [g]")
    film.plot(hours, results["Aluminum passive film thickness [nm]"], color="#176b73")
    film.set_ylabel("Passive film thickness [nm]")
    gas.plot(
        hours, results["Hydrogen evolved [mmol]"], color="#9b4a2d", label="H₂ evolved"
    )
    gas.plot(
        hours, results["Oxygen consumed [mmol]"], color="#176b73", label="O₂ consumed"
    )
    gas.set_ylabel("Gas amount [mmol]")
    for axis in axes.flat:
        axis.set_xlabel("Time [h]")
        axis.grid(alpha=0.25)
    for axis in (voltage, aluminum, gas):
        axis.legend(frameon=False)
    fig.savefig(output_file, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-a", type=float, default=0.10)
    parser.add_argument(
        "--hours", type=float, default=24.0, help="Maximum simulation time."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("al_air_results"))
    args = parser.parse_args()
    try:
        results, termination = simulate(args.current_a, args.hours, PARAMETERS)
    except (ValueError, pybamm.SolverError) as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "discharge.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(results)
        writer.writerows(zip(*results.values(), strict=True))
    summary = {
        "model": "Lumped alkaline Al-air with MnO2/carbon oxygen-reduction cathode",
        "pybamm_version": pybamm.__version__,
        "electrolyte_assumption": "Aqueous alkaline, motivated by a published 4 M NaOH cell",
        "parameter_status": "Illustrative and uncalibrated",
        "current_A": args.current_a,
        "maximum_hours": args.hours,
        "termination": termination,
        "initial_voltage_V": float(results["Voltage [V]"][0]),
        "final": {name: float(values[-1]) for name, values in results.items()},
        "parameters": PARAMETERS,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(
        results,
        args.output_dir / "discharge.png",
        PARAMETERS["Discharge voltage cutoff [V]"],
    )
    print(f"{termination} after {results['Time [s]'][-1] / 3600:.3f} h")
    print(f"Saved discharge.csv, summary.json and discharge.png in {args.output_dir}")


if __name__ == "__main__":
    main()
