Experiment step functions
=========================

The following functions can be used to define steps in an experiment. Note that the drive cycle must start at t=0

To schedule a step at a specific time, pass a ``datetime.datetime`` object as
``start_time``.

.. code-block:: python

    from datetime import datetime

    import pybamm

    step = pybamm.step.rest("10 seconds", start_time=datetime(2026, 1, 1, 8))

.. autofunction:: pybamm.step.string

.. autofunction:: pybamm.step.current

.. autofunction:: pybamm.step.voltage

.. autofunction:: pybamm.step.power

.. autofunction:: pybamm.step.resistance

These functions return the following step class, which is not intended to be used
directly:

.. autoclass:: pybamm.step.BaseStep
    :members:

Custom steps
------------

Custom steps can be defined using either explicit or implicit control:

.. autoclass:: pybamm.step.CustomStepExplicit
    :members:

.. autoclass:: pybamm.step.CustomStepImplicit
    :members:

Control steps
-------------

Battery steps drive the current, through ``"Current function [A]"``. Control steps can
drive any of a model's parameters so that experiments can run on models that are not
battery models:

.. autofunction:: pybamm.step.control

.. autoclass:: pybamm.step.ControlStep
    :members:

Step terminations
-----------------

Standard step termination events are implemented by the following classes, which are
called when the termination is specified by a specific string. These classes can be
either be called directly or via the string format specified in the class docstring

.. autoclass:: pybamm.step.CRateTermination
    :members:

.. autoclass:: pybamm.step.CurrentTermination
    :members:

.. autoclass:: pybamm.step.VoltageTermination
    :members:

The following classes can be used to define custom terminations for an experiment
step:

.. autoclass:: pybamm.step.BaseTermination
    :members:

.. autoclass:: pybamm.step.CustomTermination
    :members:
