# Getting started

## Install

```bash
pip install "pybamm[plot,cite]"
```

PyBaMM runs on Linux, macOS and Windows with Python 3.11 to 3.15. The `plot` and `cite`
extras add plotting and citation formatting; see [Installation](installation/index.rst) for
uv, conda and the other extras. To try PyBaMM without installing it, open
[Tutorial 1 in Google Colab](https://colab.research.google.com/github/pybamm-team/PyBaMM/blob/main/docs/source/examples/notebooks/getting_started/tutorial-1-how-to-run-a-model.ipynb).

## Run a simulation

```python
import pybamm

model = pybamm.lithium_ion.DFN()  # Doyle-Fuller-Newman model
sim = pybamm.Simulation(model)
solution = sim.solve([0, 3600])  # solve for 1 hour
sim.plot()
```

This discharges a cell at 1C with the model's default parameters, then plots the main
variables. Read any variable at the times you choose:

```python
solution["Voltage [V]"]([0, 600, 1200])  # voltage at 0, 10 and 20 minutes
```

## Change the parameters

```python
parameter_values = pybamm.ParameterValues("Chen2020")
parameter_values["Current function [A]"] = 2.5
sim = pybamm.Simulation(model, parameter_values=parameter_values)
sim.solve([0, 3600])
```

See the {ref}`parameter sets <parameter_sets>` that come with PyBaMM.

## Run an experiment

```python
experiment = pybamm.Experiment(
    [
        (
            "Discharge at C/10 for 10 hours or until 3.3 V",
            "Rest for 1 hour",
            "Charge at 1 A until 4.1 V",
            "Hold at 4.1 V until 50 mA",
            "Rest for 1 hour",
        )
    ]
    * 3,
)
sim = pybamm.Simulation(model, experiment=experiment)
sim.solve()
sim.plot()
```

## Next steps

- **[Tutorials](../examples/index.rst)**: ten short notebooks, from a first simulation to
  changing the mesh. Each runs in Google Colab.
- **[Common tasks](fundamentals/public_api.rst)**: the call for each everyday task.
- **[Battery models](fundamentals/battery_models.md)**: which model to use, and the options
  that add physics.
- **[Fundamentals](fundamentals/index.md)**: how PyBaMM turns a model into a solution.
- **[API reference](api_docs)**: every class and function.

(getting-help)=

## Getting help

If you have a question about how to use PyBaMM:

- Check the [example notebooks](../examples/index.rst) first. They cover most common tasks,
  from running and comparing models to setting parameters, running experiments and writing
  your own models.
- Ask on [GitHub Q&A](https://github.com/pybamm-team/PyBaMM/discussions/categories/q-a). Search for an
  existing answer first and, when posting, include a minimal script that reproduces the
  problem and the version of PyBaMM you are using.

If you have found a bug, please report it on the
[issue tracker](https://github.com/pybamm-team/PyBaMM/issues).

## Licence and commercial use

PyBaMM is released under the [BSD 3-Clause licence](https://github.com/pybamm-team/PyBaMM/blob/main/LICENSE.txt), a permissive open-source licence.
You may use, modify and redistribute PyBaMM, including in commercial and closed-source products, provided that:

- redistributions keep the copyright notice, the list of conditions and the disclaimer from `LICENSE.txt`, in the source code or in the documentation shipped with binaries;
- the name of PyBaMM or its contributors is not used to endorse or promote derived products without prior written permission.

PyBaMM is provided "as is", without warranty of any kind.
See [`LICENSE.txt`](https://github.com/pybamm-team/PyBaMM/blob/main/LICENSE.txt) for the full terms.
