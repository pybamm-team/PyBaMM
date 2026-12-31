# Fundamentals

PyBaMM (Python Battery Mathematical Modelling) solves physics-based battery models. It
has three parts:

1. a framework for writing and solving systems of differential equations,
2. a library of battery models and parameters, and
3. tools for simulating battery experiments and plotting the results.

## From a model to a solution

PyBaMM solves models by the method of lines: it discretises the equations in space, then
integrates them in time. A {class}`~pybamm.Simulation` runs each stage for you:

1. **Model**: the equations, written symbolically as expression trees.
2. **Parameter values**: the numbers and functions that replace the model's parameters.
3. **Geometry and mesh**: the domains of the cell, and the points on them.
4. **Discretisation**: spatial operators become matrices, by the finite volume method
   unless you choose another, which leaves a system of equations in time.
5. **Solver**: integrates that system in time, with {class}`~pybamm.IDAKLUSolver`
   unless you choose another.
6. **Solution**: the outputs, which you can read at any time.

[A step-by-step look at the Simulation class](../../examples/notebooks/simulations_and_experiments/simulation-class.ipynb)
runs each stage by hand.

A model with only `model.rhs` gives a system of ordinary differential equations (ODEs).
With `model.algebraic` too, it gives differential-algebraic equations (DAEs), and with
only `model.algebraic`, algebraic equations.

## Models and options

PyBaMM's models range from the fast single particle model (SPM) to the Doyle-Fuller-Newman
model (DFN), mostly for lithium-ion cells. Options add physics to a model, such as a
thermal model or SEI growth. See [Battery models](battery_models.md) for which model to
use, and {class}`~pybamm.BatteryModelOptions` for every option.

## Parameters

A {class}`~pybamm.ParameterValues` holds the value of every parameter and behaves like a
dictionary. PyBaMM comes with [parameter sets](parameter_sets) for the common lithium-ion
chemistries, and other packages can add their own. A value can be a number, a function,
such as a diffusivity that depends on concentration and temperature, or `"[input]"`, which
you set each time you solve.

```python
parameter_values = pybamm.ParameterValues("Chen2020")
parameter_values["Current function [A]"] = 2.5
```

## Experiments

An {class}`~pybamm.Experiment` describes a protocol in plain-English steps:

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
sim = pybamm.Simulation(pybamm.lithium_ion.DFN(), experiment=experiment)
solution = sim.solve()
```

This runs the discharge, rest and charge cycle three times. Steps can also be built with
the {doc}`step functions </source/api/experiment/experiment_steps>`, for example to follow
a drive cycle. For each cycle, the solution keeps summary variables, such as capacity.

## Outputs and plotting

Read a variable at any times by calling it:

```python
voltage = solution["Voltage [V]"](t)
```

This interpolates between the times the solver stepped to. A variable's `entries` are its
values at those steps only, so prefer the call. To plot:

- `sim.plot()` and {class}`~pybamm.QuickPlot` plot variables in a grid, and compare
  several solutions;
- {func}`~pybamm.plot_voltage_components` breaks a voltage curve into its overpotentials;
- {func}`~pybamm.plot_summary_variables` plots summary variables against cycle number.

## Writing your own model

Models are built from PyBaMM's expression trees, so your own model is solved the same way
as the built-in ones. Start with
[Expression trees in PyBaMM](../../examples/notebooks/expression_tree/expression-tree.ipynb),
then the "Creating models" series of the {doc}`examples </source/examples/index>`, from a
pair of ODEs to a submodel.
