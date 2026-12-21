(user_guide)=

# User guide

Install PyBaMM, run your first simulation, and learn how models, parameters, experiments
and solvers fit together.

```{toctree}
:caption: Getting started
:maxdepth: 1
:hidden:

installation/index
getting_started
```

```{toctree}
:caption: Using PyBaMM
:maxdepth: 1
:hidden:

fundamentals/public_api
fundamentals/battery_models
fundamentals/index
```

````{grid} 1 2 2 2
:gutter: 3

```{grid-item-card} Installation
:link: installation/index
:link-type: doc
:class-card: pybamm-card
:shadow: none

pip, uv or conda, the optional extras, and installing from source.
```

```{grid-item-card} Getting started
:link: getting_started
:link-type: doc
:class-card: pybamm-card
:shadow: none

Run a simulation, change its parameters and run an experiment, in a few lines each.
```

```{grid-item-card} Common tasks
:link: fundamentals/public_api
:link-type: doc
:class-card: pybamm-card
:shadow: none

The call for each everyday task, from changing a parameter to saving the results.
```

```{grid-item-card} Battery models
:link: fundamentals/battery_models
:link-type: doc
:class-card: pybamm-card
:shadow: none

Which model to use, and the options that add thermal effects, degradation and more.
```

```{grid-item-card} Fundamentals
:link: fundamentals/index
:link-type: doc
:class-card: pybamm-card
:shadow: none

How PyBaMM turns a model into a solution, and where each stage lives.
```

```{grid-item-card} API reference
:link: api_docs
:link-type: ref
:class-card: pybamm-card
:shadow: none

Every class and function in PyBaMM.
```
````

```{only} latex
The notebooks are not included in PDF formats of the documentation. You may access them on PyBaMM's hosted
documentation available at https://docs.pybamm.org/en/latest/source/examples/index.html
```

```{examples-gallery} ../examples/gallery.toml
:sections: getting-started
```

## Telemetry

PyBaMM optionally collects anonymous usage data to help improve the library. This telemetry is opt-in and can be easily disabled. Here's what you need to know:

- **What is collected**: Basic usage information like PyBaMM version, Python version, and which functions are run.
- **Why**: To understand how PyBaMM is used and prioritize development efforts.
- **Opt-out**: To disable telemetry, set the environment variable `PYBAMM_DISABLE_TELEMETRY=true` (or any value other than `false`) or use `pybamm.telemetry.disable()` in your code.
- **Privacy**: No personal information (name, email, etc) or sensitive information (parameter values, simulation results, etc) is ever collected.
