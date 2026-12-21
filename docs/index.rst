.. Root of all pybamm docs

.. Remove the right side-bar for the home page

:html_theme.sidebar_secondary.remove:

####################
PyBaMM documentation
####################

.. This TOC defines what goes in the top navbar
.. toctree::
   :maxdepth: 1
   :hidden:

   User Guide <source/user_guide/index>
   source/api/index
   source/examples/index
   Model Zoo <source/model_zoo/index>
   Contributing <source/user_guide/contributing>

PyBaMM solves physics-based battery models, from the single particle model to the
Doyle-Fuller-Newman model, with parameter sets, experiments and solvers built in.

.. grid:: 1 1 2 2
   :gutter: 4
   :class-container: pybamm-home-start

   .. grid-item::

      **Install**

      .. code-block:: bash

         pip install "pybamm[plot,cite]"

      **Run a simulation**

      .. code-block:: python

         import pybamm

         model = pybamm.lithium_ion.DFN()
         sim = pybamm.Simulation(model)
         sim.solve([0, 3600])
         sim.plot()

      :doc:`Getting started <source/user_guide/getting_started>` goes on from here.

   .. grid-item::

      **Go straight to**

      - :doc:`Common tasks <source/user_guide/fundamentals/public_api>`: the call for each
        everyday task
      - :class:`Model options <pybamm.BatteryModelOptions>`: every option and its values
      - :ref:`Parameter sets <parameter_sets>`: the sets that come with PyBaMM
      - :class:`Experiments <pybamm.Experiment>`: cycling protocols in plain English
      - :class:`Solutions <pybamm.Solution>`: reading variables from a solve
      - :class:`Solver options <pybamm.IDAKLUSolver>`: tolerances and outputs
      - :ref:`Getting help <getting-help>`: GitHub Q&A and the issue tracker
      - `Cite PyBaMM <https://pybamm.org/publications/>`__: the papers to cite


.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: Get started
      :link: source/user_guide/getting_started
      :link-type: doc
      :class-card: pybamm-card
      :shadow: none

      Run a 1C discharge with the DFN model, then change the model, parameters and experiment.

   .. grid-item-card:: User guide
      :link: source/user_guide/index
      :link-type: doc
      :class-card: pybamm-card
      :shadow: none

      Installation, the main concepts and how models, parameters and solvers fit together.

   .. grid-item-card:: Examples
      :link: source/examples/index
      :link-type: doc
      :class-card: pybamm-card
      :shadow: none

      Notebooks on models, parameters, experiments and solvers, each one runnable in Google Colab.

   .. grid-item-card:: API reference
      :link: source/api/index
      :link-type: doc
      :class-card: pybamm-card
      :shadow: none

      The classes, functions and modules in PyBaMM, and what each one does.

   .. grid-item-card:: Model Zoo
      :link: source/model_zoo/index
      :link-type: doc
      :class-card: pybamm-card
      :shadow: none

      Models contributed by the community and partners, installed separately from PyBaMM.

   .. grid-item-card:: Contributing
      :link: source/user_guide/contributing
      :link-type: doc
      :class-card: pybamm-card
      :shadow: none

      Set up a development environment, run the tests and open a pull request.
