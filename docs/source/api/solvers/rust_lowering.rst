Rust model lowering
===================

.. autoclass:: pybamm.RustModelLowering
  :members: compile_model, function, lower, n_states, outputs_function

Native extensions
-----------------

Extensions that link the Rust bindings can compile a discretised model in their
own module. Supply the module that exports both ``ExprGraph`` and ``CompiledModel``.
Each instance owns its graph, memo of lowered symbols and compiled functions.
The model's usual solver can keep its cached graph.

.. code-block:: python

    lowering = pybamm.RustModelLowering(model, bindings=extension)
    compiled = lowering.compile_model(output_variables=["Voltage [V]"])
    initial = lowering.function(model.concatenated_initial_conditions, "ic")

Use ``lowering.input_widths`` to pack the inputs of both functions in the same
order. Pass the discretised model and numerical inputs between modules. Compiled
objects must stay in the module that created them.
