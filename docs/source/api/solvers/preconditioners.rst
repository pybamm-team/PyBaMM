Preconditioners
===============

A model's default preconditioner is a dictionary of block solvers keyed by state
variable name, :attr:`pybamm.BaseModel.default_preconditioner`, which
:class:`pybamm.Simulation` replaces with its ``preconditioner`` argument, as with
``var_pts``. :class:`pybamm.Discretisation` compiles it against the model's
states into ``model.preconditioner``. A state variable without an entry is solved by
:class:`pybamm.preconditioners.LU` in the last stage, together with the others like
it. The default preconditioner is therefore a single exact sparse LU factorisation,
and a preconditioner only lists the variables that need another block solver.

Stages are nested Schur eliminations: the variables of the lowest stage are
eliminated first, and each later stage acts on the Schur complement of the ones
before it. Within a stage, each listed variable is a block. A
:class:`pybamm.preconditioners.Stage` sets how a stage's blocks are combined
and how its Schur complement is formed.

:class:`pybamm.IDAKLUSolver` applies the preconditioner with
``options={"preconditioner": "block"}`` and an iterative linear solver, or as a
direct linear solver with ``options={"linear_solver": "block"}`` when it is
exact. An approximate one may need more iterations than the default
``"linsol_max_iterations"`` of 5. The preconditioner is implemented in PyBaMM's Rust
core (:class:`pybamm.rust.BlockAnalysis`) and applies to CasADi and Rust models
alike.

.. code-block:: python

    P = pybamm.preconditioners
    sim = pybamm.Simulation(
        pybamm.lithium_ion.DFN(),
        solver=pybamm.IDAKLUSolver(options={"linear_solver": "block"}),
        preconditioner={
            "Negative particle concentration [mol.m-3]": P.LU(stage=0),
            "Positive particle concentration [mol.m-3]": P.LU(stage=0),
        },
    )

Block solvers
-------------

.. autoclass:: pybamm.preconditioners.BlockSolver
  :members: specification

.. autoclass:: pybamm.preconditioners.Stage

.. autoclass:: pybamm.preconditioners.LU

.. autoclass:: pybamm.preconditioners.ILU

.. autoclass:: pybamm.preconditioners.Jacobi

.. autoclass:: pybamm.preconditioners.Tridiagonal

External block solvers
----------------------

A Rust extension that links PyBaMM's bindings can add a block solver. It implements
the ``BlockSolver`` and ``BlockSolverFactory`` traits, as the `example extension
<https://github.com/pybamm-team/PyBaMM/blob/main/packages/pybamm-rust/pybamm-python/examples/lowering_example.rs>`_
does, and gives Python an ``ExternalBlockSolver``, which a
:class:`pybamm.preconditioners.BlockSolver` subclass returns from
:meth:`~pybamm.preconditioners.BlockSolver.specification`. The external block solvers
of one preconditioner must come from the same extension.
