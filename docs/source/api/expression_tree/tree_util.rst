Tree utilities
==============

Tree rewriting accepts a single ``pybamm.Symbol`` root. To rewrite several
expressions with the same mapping, iterate explicitly and share a cache::

    cache = {}
    equations = {
        variable: pybamm.replace(equation, mapping, cache=cache)
        for variable, equation in model.rhs.items()
    }

The cache belongs to this mapping; use a fresh cache for a different mapping.
Model parameter processing remains available through
``parameter_values.process_model(model)``.

.. autoclass:: pybamm.TreeDef
  :members:

.. autofunction:: pybamm.tree_flatten

.. autofunction:: pybamm.tree_unflatten

.. autofunction:: pybamm.rebuild

.. autofunction:: pybamm.tree_map

.. autofunction:: pybamm.replace

Updating symbols
----------------

Update symbols out of place. ``children``, ``domain`` and ``input_names``
return immutable tuples that compare equal to lists, and ``domains`` returns a
read-only copy: editing them raises ``TypeError``. Assigning to ``name``,
``domains``, ``mesh``, ``secondary_mesh``, ``tertiary_mesh``, ``scale``,
``reference``, ``bounds``, ``Scalar.value``, ``FunctionParameter.input_names``,
``entries_string``, ``BinaryOperator.left`` or ``right``,
``UnaryOperator.child`` or ``VectorField.disc_state_vector`` raises
``AttributeError``, and assigning to ``domain`` raises ``NotImplementedError``.
Other attributes are not guarded, but changing them is unsupported; only
``print_name``, a display label, is meant to be set. Construct replacements
instead::

    updated = variable.create_copy(scale=2, reference=0, bounds=(0, 1))
    expression = pybamm.replace(expression, {variable: updated})
    symbol = symbol.with_domains({"primary": ["negative electrode"]})
    symbol = symbol.without_domains()
    symbol = symbol.with_mesh(mesh)

For names, scalar values and function inputs, construct a new symbol of the
appropriate class; IDs are computed automatically. A symbol's private slots,
such as ``symbol._name``, are not part of the API and writing them is
unsupported: rather than intercept every attribute write at runtime, the test
suite checks PyBaMM's own code, tests, examples and documentation for such
writes statically.
