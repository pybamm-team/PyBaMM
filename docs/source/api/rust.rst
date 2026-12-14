Rust compute core
=================

``pybamm.rust`` exposes the Rust compute core that ships compiled inside the
``pybamm`` wheel. An :class:`~pybamm.rust.ExprGraph` holds expression nodes, and
compiling one of them gives a :class:`~pybamm.rust.CompiledFunction` that evaluates
the expression and its Jacobian-vector products, and a
:class:`~pybamm.rust.CompiledJacobian` that assembles its sparse Jacobian.

.. autoclass:: pybamm.rust.ExprGraph
  :members:

.. autoclass:: pybamm.rust.Expr
  :members:

.. autoclass:: pybamm.rust.CompiledFunction
  :members:

.. autoclass:: pybamm.rust.CompiledJacobian
  :members:

Array arguments
---------------

Array arguments take any array-like of real values: lists, integer, boolean or
``float32`` arrays, and strided or Fortran-ordered arrays. A contiguous ``float64``
vector is read in place, as is a trajectory matrix stored column by column (Fortran
order); anything else is converted or gathered once. Index arguments take any
integer array-like.

An array a method writes into, such as ``out`` of
:meth:`~pybamm.rust.CompiledFunction.eval_into`, is the exception: it must be a
contiguous, writeable ``float64`` array with memory disjoint from the other
arguments, including views of the same buffer.

Threads
-------

Each class is safe to share between threads. Threads building into one
:class:`~pybamm.rust.ExprGraph` take turns, and compiled artifacts evaluate
concurrently. The extension declares this to free-threaded Python, which keeps the
GIL disabled when it loads one built for it. PyBaMM as a whole does not run
free-threaded yet: its wheels target the stable ABI, and CasADi publishes none for
free-threaded Python.

A call reads its array arguments in place, and a long one releases the GIL while it
does. The extension's borrow checks guard arrays only against other calls into it,
not against Python code, so a thread that writes to an array while a call reads it
races that read, as it would with any NumPy function. Pass a copy of an array that
another thread may write to.

Short evaluations keep the GIL, which costs less than releasing and re-acquiring it.
Evaluations large enough to repay that release it, whether of one point or of a
trajectory, as do solves and compilation. The estimate counts the scalar elements
processed by the tape's instructions, including repeated use of the same scratch
space.

Solver results
--------------

A :class:`~pybamm.rust.SolveOutcome` returns the same NumPy array on every read of
an array property. Copy an array before editing it if the original values are
still needed. The sensitivity properties ``yS``, ``yS_start`` and ``yS_event``
return tuples of arrays when available.

Exceptions
----------

The bindings raise :class:`~pybamm.rust.InvalidInputError` (a ``ValueError``) for
invalid array arguments. If ``numpy.asarray`` raises ``ValueError`` or
``TypeError``, the bindings raise ``InvalidInputError``. For a directly passed
array argument, the original exception is attached as the cause. Other exceptions
from ``numpy.asarray`` propagate.

.. autoexception:: pybamm.rust.InvalidInputError

.. autoexception:: pybamm.rust.UnsupportedExpressionError

.. autoexception:: pybamm.rust.IntegrationError
