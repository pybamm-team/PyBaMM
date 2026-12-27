Experimental Rust model lowering
================================

.. autoclass:: pybamm.solvers.rust_lowering.RustModelLowering
  :members: compile_model, function, lower, n_states, outputs_function

Native extensions
-----------------

Supply the extension's graph class and the input dictionary keys in the order
used to pack the inputs. Each instance owns its graph and compiled functions.
The graph compiles the model, so its native types stay together.

.. code-block:: python

    from pybamm.solvers.rust_lowering import RustModelLowering

    lowering = RustModelLowering(model, inputs.keys(), graph_type=extension.ExprGraph)
    compiled = lowering.compile_model(output_variables=["Voltage [V]"])
    initial = lowering.function(model.concatenated_initial_conditions, "ic")

Use ``lowering.input_widths`` to pack inputs in graph order. A graph with a
missing or incompatible ``LOWERING_API_VERSION`` is rejected before lowering.
This extension interface is experimental and may change between releases.
