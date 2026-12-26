.. module:: pybamm

.. _api_docs:

#############
API reference
#############

Every class and function in PyBaMM. For how they fit together, read the
:doc:`fundamentals </source/user_guide/fundamentals/index>`; for worked examples, see the
:doc:`examples </source/examples/index>`.

Most used
=========

.. list-table::
   :widths: 35 65
   :class: pybamm-api-table

   * - :class:`~pybamm.Simulation`
     - Set up a model and solve it, with or without an experiment.
   * - :doc:`Models <models/index>`
     - The lithium-ion, lead-acid and equivalent-circuit models, such as
       :class:`~pybamm.lithium_ion.DFN` and :class:`~pybamm.lithium_ion.SPM`.
   * - :class:`~pybamm.BatteryModelOptions`
     - Every model option, the physics it adds and the values it takes.
   * - :class:`~pybamm.ParameterValues`
     - Load a parameter set, change values and look parameters up.
   * - :ref:`Parameter sets <parameter_sets>`
     - The parameter sets that come with PyBaMM, and how to add your own.
   * - :class:`~pybamm.Experiment`
     - Cycling protocols, written as text such as ``"Discharge at 1C until 3 V"``
       or with the :doc:`step functions <experiment/experiment_steps>`.
   * - :class:`~pybamm.IDAKLUSolver`
     - The default solver of every model, and its options.
   * - :class:`~pybamm.Solution`
     - The result of a solve: read a variable with ``solution["Voltage [V]"](t)``.
   * - :class:`~pybamm.QuickPlot`
     - Plot variables against time, and compare solutions.

.. toctree::
   :caption: Simulating batteries
   :maxdepth: 2

   simulation/index
   models/index
   parameters/index
   experiment/index
   solvers/index
   plotting/index
   callbacks
   batch_study
   pybamm_data
   citations

.. toctree::
   :caption: Writing models
   :maxdepth: 2

   expression_tree/index
   geometry/index
   meshes/index
   spatial_methods/index

.. toctree::
   :caption: Compiled code and utilities
   :maxdepth: 2

   rust
   codegen/index
   util
