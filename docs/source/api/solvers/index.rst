Solvers
=======

:class:`pybamm.IDAKLUSolver` is the default solver of every model, and the one to use
unless you have a reason not to. Solving a model returns a :class:`pybamm.Solution`.

.. toctree::
  :caption: Solvers and solutions

  idaklu_solver
  preconditioners
  solution
  processed_variable
  summary_variables
  idaklu_jax
  jax_solver
  diffsol_solver
  rust_lowering
  algebraic_solvers
  base_solver
  dummy_solver

.. toctree::
  :caption: Deprecated, to be removed

  casadi_solver
  casadi_algebraic_solver
  scipy_solver
