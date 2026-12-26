.. module:: pybamm
    :noindex:

Common tasks
============

The call for each everyday task, with the notebook that shows it. Every class is
documented in the :doc:`API reference </source/api/index>`.

Models and parameters
---------------------

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Task
     - Call
     - Shown in
   * - Choose a model
     - ``pybamm.lithium_ion.DFN()``, ``SPMe()`` or ``SPM()``; see :doc:`battery_models`
     - :doc:`/source/examples/notebooks/getting_started/tutorial-2-compare-models`
   * - Add physics, such as SEI growth
     - ``pybamm.lithium_ion.DFN({"SEI": "solvent-diffusion limited"})``; every option
       is in :class:`BatteryModelOptions`
     - :doc:`/source/examples/notebooks/getting_started/tutorial-7-model-options`
   * - Use a parameter set
     - ``pybamm.ParameterValues("Chen2020")``; see the :ref:`parameter sets <parameter_sets>`
     - :doc:`/source/examples/notebooks/getting_started/tutorial-4-setting-parameter-values`
   * - Change a parameter
     - ``parameter_values["Current function [A]"] = 2.5``, or
       :meth:`~ParameterValues.update` for several
     - :doc:`/source/examples/notebooks/getting_started/tutorial-4-setting-parameter-values`
   * - Find a parameter, and what it means
     - ``parameter_values.search("diffusivity")``, then ``parameter_values.get_info(name)``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-4b-parameter-introspection`
   * - Solve again with a new value, without rebuilding
     - Set the parameter to ``"[input]"``, then
       ``sim.solve([0, 3600], inputs={"Current function [A]": 2})``
     - :doc:`/source/examples/notebooks/performance/02-input-parameters`

Simulations and experiments
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Task
     - Call
     - Shown in
   * - Run a simulation
     - ``sim = pybamm.Simulation(model, parameter_values=parameter_values)``, then
       ``sim.solve([0, 3600])``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-1-how-to-run-a-model`
   * - Run a cycling protocol
     - ``pybamm.Experiment(["Discharge at 1C until 3 V", "Rest for 1 hour"])``, passed
       to the simulation as ``experiment=``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-5-run-experiments`
   * - Run a drive cycle
     - ``pybamm.step.current(data)``, where ``data`` has a column of times and one of
       currents
     - :doc:`/source/examples/notebooks/getting_started/tutorial-5-run-experiments`
   * - Start from a state of charge
     - ``sim.solve([0, 3600], initial_soc=0.5)``
     - :doc:`/source/examples/notebooks/simulations_and_experiments/custom-experiments`
   * - Simulate hundreds of cycles
     - An experiment repeated with ``* 500``; read ``solution.summary_variables``
     - :doc:`/source/examples/notebooks/simulations_and_experiments/simulating-long-experiments`
   * - Run many simulations at once
     - :class:`BatchStudy`
     - :doc:`/source/examples/notebooks/batch_study`

Outputs
-------

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Task
     - Call
     - Shown in
   * - Read a variable at given times
     - ``solution["Voltage [V]"](t)``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-6-managing-simulation-outputs`
   * - Find a variable by name
     - ``model.variables.search("voltage")``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-3-basic-plotting`
   * - Plot the results
     - ``sim.plot()``, or ``sim.plot(["Voltage [V]", "Current [A]"])``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-3-basic-plotting`
   * - Compare solutions
     - ``pybamm.dynamic_plot([solution_1, solution_2])``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-2-compare-models`
   * - Save variables to a file
     - ``solution.save_data("out.csv", ["Time [s]", "Voltage [V]"], to_format="csv")``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-6-managing-simulation-outputs`
   * - List the papers to cite
     - ``pybamm.print_citations()``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-1-how-to-run-a-model`

Accuracy and speed
------------------

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Task
     - Call
     - Shown in
   * - Change the number of mesh points
     - ``var_pts = {**model.default_var_pts, "x_n": 40}``, then
       ``pybamm.Simulation(model, var_pts=var_pts)``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-9-changing-the-mesh`
   * - Change the solver tolerances
     - ``pybamm.Simulation(model, solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8))``
     - :doc:`/source/examples/notebooks/getting_started/tutorial-8-solver-options`
   * - Make simulations faster
     - Input parameters, fewer output points and only the variables you need
     - :doc:`/source/examples/notebooks/performance/01-simulation-pipeline`
   * - See what the solver is doing
     - ``pybamm.set_logging_level("INFO")``
     - :doc:`/source/examples/notebooks/simulations_and_experiments/callbacks`
