from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import numpy as np

import pybamm
from pybamm.logger import LOG_FORMATTER

if TYPE_CHECKING:
    from pybamm.logger import PyBaMMLogger

# The progress log dictionaries assembled by the simulation
Logs: TypeAlias = dict[str, Any]


def setup_callbacks(
    callbacks: Callback | list[Callback] | None,
) -> CallbackList:
    callback_list = callbacks or []
    if not isinstance(callback_list, list):
        callback_list = [callback_list]

    # Check if there is a logging callback already, if not add the default one
    has_logging_callback = any(isinstance(cb, LoggingCallback) for cb in callback_list)
    if not has_logging_callback:
        callback_list.append(LoggingCallback())

    return CallbackList(callback_list)


class Callback:
    """
    Base class for callbacks, for documenting callback methods.

    Callbacks are used to perform actions (e.g. logging, saving) at certain points in
    the simulation. Each callback method is named `on_<event>`, where `<event>`
    describes the point at which the callback is called. For example, the callback
    `on_experiment_start` is called at the start of an experiment simulation. In
    general, callbacks take a single argument, `logs`, which is a dictionary of
    information about the simulation. Each callback method should return `None`
    (the output of the method is ignored).

    **EXPERIMENTAL** - this class is experimental and the callback interface may
    change in future releases.
    """

    def on_experiment_start(self, logs: Logs) -> None:  # pragma: no cover
        """
        Called at the start of an experiment simulation.
        """

    def on_cycle_start(self, logs: Logs) -> None:  # pragma: no cover
        """
        Called at the start of each cycle in an experiment simulation.
        """

    def on_step_start(self, logs: Logs) -> None:  # pragma: no cover
        """
        Called at the start of each step in an experiment simulation.
        """

    def on_step_end(self, logs: Logs) -> None:  # pragma: no cover
        """
        Called at the end of each step in an experiment simulation.
        """

    def on_cycle_end(self, logs: Logs) -> None:  # pragma: no cover
        """
        Called at the end of each cycle in an experiment simulation.
        """

    def on_experiment_end(self, logs: Logs) -> None:  # pragma: no cover
        """
        Called at the end of an experiment simulation.
        """

    def on_experiment_error(self, logs: Logs) -> None:  # pragma: no cover
        """
        Called when a SolverError occurs during an experiment simulation.

        For example, this could be used to send an error alert with a bug report when
        running batch simulations in the cloud.
        """

    def on_experiment_infeasible_time(self, logs: Logs) -> None:  # pragma: no cover
        """
        Called when an experiment simulation is infeasible due to reaching maximum time.
        """

    def on_experiment_infeasible_event(self, logs: Logs) -> None:  # pragma: no cover
        """
        Called when an experiment simulation is infeasible due to an event.
        """


########################################################################################
class CallbackList(Callback):
    """
    Container abstracting a list of callbacks, so that they can be called in a
    single step e.g. `callbacks.on_simulation_end(...)`.

    This is done without having to redefine the method each time by using the
    `callback_loop_decorator` decorator, which is applied to every method that starts
    with `on_`, using the `inspect` module.

    If better control over how the callbacks are called is required, it might be better
    to be more explicit with the for loop.
    """

    def __init__(self, callbacks: list[Callback]) -> None:
        self.callbacks: list[Callback] = callbacks

    def __len__(self) -> int:
        return len(self.callbacks)

    def __getitem__(self, index: int) -> Callback:
        return self.callbacks[index]


def callback_loop_decorator(
    func: Callable[..., object],
) -> Callable[..., None]:
    """
    A decorator to call the function on every callback in `self.callbacks`
    """

    def wrapper(self: CallbackList, *args: object, **kwargs: object) -> None:
        for callback in self.callbacks:
            # call the function on the callback
            getattr(callback, func.__name__)(*args, **kwargs)

    return wrapper


def _loop_callback_methods() -> None:
    """Make each ``on_*`` method of CallbackList call it on every callback."""
    for name, func in inspect.getmembers(CallbackList, inspect.isfunction):
        if name.startswith("on_"):
            setattr(CallbackList, name, callback_loop_decorator(func))


_loop_callback_methods()

########################################################################################


class _ClosingFileHandler(logging.FileHandler):
    """File handler that holds the file open only while writing a record."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.close()


class LoggingCallback(Callback):
    """
    Logging callback, implements methods to log progress of the simulation.

    Parameters
    ----------
    logfile : str, optional
        Where to send the log output. If None, uses pybamm's logger.
    """

    def __init__(self, logfile: str | os.PathLike[str] | None = None) -> None:
        self.logfile: str | os.PathLike[str] | None = logfile
        self.logger: PyBaMMLogger
        if logfile is None:
            # Use pybamm's logger, which prints to command line
            self.logger = pybamm.logger
        else:
            # One logger per file, so callbacks never share or duplicate handlers
            path = os.path.abspath(logfile)
            self.logger = cast(
                "PyBaMMLogger",
                logging.getLogger(f"{__name__}.LoggingCallback[{path}]"),
            )
            if not self.logger.handlers:
                handler = _ClosingFileHandler(path, delay=True)
                handler.setFormatter(LOG_FORMATTER)
                self.logger.addHandler(handler)
            # Users can override this level, which starts at the pybamm logger's
            self.logger.setLevel(pybamm.logger.level)

    def on_experiment_start(self, logs: Logs) -> None:
        if self.logfile is not None:
            with open(self.logfile, "w") as f:
                f.write("")
        self.logger.info("Start running experiment")

    def on_cycle_start(self, logs: Logs) -> None:
        cycle_num, num_cycles = logs["cycle number"]
        total_time = logs["elapsed time"]
        self.logger.notice(
            f"Cycle {cycle_num}/{num_cycles} ({total_time} elapsed) " + "-" * 20
        )

    def on_step_start(self, logs: Logs) -> None:
        cycle_num, num_cycles = logs["cycle number"]
        step_num, cycle_length = logs["step number"]
        operating_conditions = logs["step operating conditions"]
        self.logger.notice(
            f"Cycle {cycle_num}/{num_cycles}, step {step_num}/{cycle_length}: "
            f"{operating_conditions}"
        )

    def on_step_end(self, logs: Logs) -> None:
        time_stop = logs["stopping conditions"]["time"]
        if time_stop is not None:
            time_now = logs["experiment time"]
            if time_now < time_stop:
                self.logger.notice(
                    f"Time is now {time_now:.3f} s, will stop at {time_stop:.3f} s."
                )
            else:
                self.logger.notice(
                    f"Stopping experiment since time ({time_now:.3f} s) "
                    f"has reached stopping time ({time_stop:.3f} s)."
                )

    def on_cycle_end(self, logs: Logs) -> None:
        cap_stop = logs["stopping conditions"].get("capacity")
        if cap_stop is not None:
            cap_now = logs["summary variables"]["Capacity [A.h]"]
            cap_start = logs["start capacity"]
            if np.isnan(cap_now) or cap_now > cap_stop:
                self.logger.notice(
                    f"Capacity is now {cap_now:.3f} Ah (originally {cap_start:.3f} Ah, "
                    f"will stop at {cap_stop:.3f} Ah)"
                )
            else:
                self.logger.notice(
                    f"Stopping experiment since capacity ({cap_now:.3f} Ah) "
                    f"is below stopping capacity ({cap_stop:.3f} Ah)."
                )

        voltage_stop = logs["stopping conditions"]["voltage"]
        if voltage_stop is not None:
            min_voltage = logs["Minimum voltage [V]"]
            if min_voltage > voltage_stop[0]:
                self.logger.notice(
                    f"Minimum voltage is now {min_voltage:.3f} V "
                    f"(will stop at {voltage_stop[0]:.3f} V)"
                )
            else:
                self.logger.notice(
                    f"Stopping experiment since minimum voltage ({min_voltage:.3f} V) "
                    f"is below stopping voltage ({voltage_stop[0]:.3f} V)."
                )

    def on_experiment_end(self, logs: Logs) -> None:
        elapsed_time = logs["elapsed time"]
        self.logger.notice(f"Finish experiment simulation, took {elapsed_time}")

    def on_experiment_error(self, logs: Logs) -> None:
        error = logs["error"]
        pybamm.logger.error(f"Simulation error: {error}")

    def on_experiment_infeasible_time(self, logs: Logs) -> None:
        duration = logs["step duration"]
        cycle_num = logs["cycle number"][0]
        step_num = logs["step number"][0]
        operating_conditions = logs["step operating conditions"]
        self.logger.warning(
            f"Experiment is infeasible: default duration ({duration} seconds) "
            f"was reached during '{operating_conditions}'. The returned solution only "
            f"contains up to step {step_num} of cycle {cycle_num}. "
            "Please specify a duration in the step instructions."
        )

    def on_experiment_infeasible_event(self, logs: Logs) -> None:
        termination = logs["termination"]
        cycle_num = logs["cycle number"][0]
        step_num = logs["step number"][0]
        operating_conditions = logs["step operating conditions"]
        self.logger.warning(
            f"Experiment is infeasible: '{termination}' was "
            f"triggered during '{operating_conditions}'. The returned solution only "
            f"contains up to step {step_num} of cycle {cycle_num}."
        )
