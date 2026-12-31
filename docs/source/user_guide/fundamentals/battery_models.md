# Battery models

PyBaMM's models differ in how much of a cell's physics they resolve, and so in how long
they take to solve. Each model's API page gives the paper it comes from, and
`pybamm.print_citations()` lists the papers behind your own simulation.

The options you choose change the equations. `model.equations()` shows the ones your model
solves, as in
[Showing the equations of a model](../../examples/notebooks/models/model-equations.ipynb).

## Lithium-ion

| Model | What it resolves | Use it for |
| --- | --- | --- |
| {class}`~pybamm.lithium_ion.SPM` | One particle for each electrode, with no electrolyte | Low C-rates, where the electrolyte matters little |
| {class}`~pybamm.lithium_ion.SPMe` | The SPM, plus the electrolyte's concentration and potential | Moderate C-rates, at a fraction of the DFN's cost |
| {class}`~pybamm.lithium_ion.DFN` | Particles throughout each electrode, and the electrolyte across the cell | High C-rates, and as the reference for the reduced models |
| {class}`~pybamm.lithium_ion.MPM` | The SPM with a distribution of particle sizes in each electrode | Electrodes whose particles vary in size |
| {class}`~pybamm.lithium_ion.MSMR` | The DFN with the multi-species, multi-reaction model of each electrode | Electrodes described by MSMR parameters |
| {class}`~pybamm.lithium_ion.NewmanTobias` | A uniform electrolyte concentration, with Butler-Volmer kinetics | Cells where the electrolyte concentration barely varies |
| {class}`~pybamm.lithium_ion.Yang2017` | The DFN with SEI growth and lithium plating in the negative electrode | Ageing, as in Yang et al. (2017) |

The {doc}`battery models examples </source/examples/index>` solve and compare them.

## Other chemistries and models

| Model | What it resolves |
| --- | --- |
| {class}`~pybamm.lead_acid.LOQS` | Lead-acid: the leading-order quasi-static model |
| {class}`~pybamm.lead_acid.Full` | Lead-acid: the full porous-electrode model |
| {class}`~pybamm.equivalent_circuit.Thevenin` | An equivalent circuit: open-circuit voltage, a resistor and RC pairs, with a lumped thermal model |
| `pybamm.sodium_ion.BasicDFN` | Sodium-ion: the DFN in one fixed form, without model options |

[DFN model for sodium-ion batteries](../../examples/notebooks/models/sodium-ion.ipynb)
runs `pybamm.sodium_ion.BasicDFN` with a sodium-ion parameter set.
More models, contributed by the community, are in the [model zoo](../../model_zoo/index.md).

## Adding physics

Every lithium-ion model takes options that add physics: a thermal model, SEI growth,
lithium plating, particle cracking, loss of active material, composite electrodes and
more. {class}`~pybamm.BatteryModelOptions` lists every option and the values it takes,
and a model raises an error for an option it does not support.

```python
model = pybamm.lithium_ion.DFN({"SEI": "solvent-diffusion limited"})
```

[Tutorial 7](../../examples/notebooks/getting_started/tutorial-7-model-options.ipynb)
introduces the options; the thermal and degradation sections of the
{doc}`examples </source/examples/index>` cover them in depth.

## Further reading

- [Review of physics-based lithium-ion battery models](https://doi.org/10.1088/2516-1083/ac7d31)
- [Review of parameterisation and a novel database for Li-ion battery models](https://doi.org/10.1088/2516-1083/ac692c)
