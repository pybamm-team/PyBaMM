#
# Solver class using Scipy's adaptive time stepper
#
import warnings

import casadi
import numpy as np

import pybamm
from pybamm.solvers.base_solver import stack_inputs


class ScipySolver(pybamm.BaseSolver):
    """Solve a discretised model, using :func:`scipy.integrate.solve_ivp`.

    .. note::
        This solver is deprecated and will be removed in a future release. Use
        :class:`pybamm.IDAKLUSolver` instead.

    Parameters
    ----------
    method : str, optional
        The method to use in :func:`scipy.integrate.solve_ivp` (default is "BDF")
    rtol : float, optional
        The relative tolerance for the solver (default is 1e-6).
    atol : float, optional
        The absolute tolerance for the solver (default is 1e-6).
    extrap_tol : float, optional
        The tolerance for extrapolation, i.e. evaluating an interpolant outside the
        range of its data. Extrapolation is reported when an input is more than
        ``-extrap_tol`` beyond the range, so 0 reports any extrapolation and a
        positive value also reports inputs within ``extrap_tol`` of the edge of the
        range. Default is None, which uses -1e-10.
    on_extrapolation : str, optional
        What to do if the solver is extrapolating. Options are "warn", "error", or "ignore".
        Default is "warn".
    extra_options : dict, optional
        Any options to pass to the solver.
        Please consult `SciPy documentation
        <https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html>`_
        for details.
    """

    def __init__(
        self,
        method="BDF",
        rtol=1e-6,
        atol=1e-6,
        extrap_tol=None,
        on_extrapolation=None,
        extra_options=None,
        store_first_last=False,
    ):
        warnings.warn(
            "pybamm.ScipySolver is deprecated and will be removed in a future "
            "release. Use pybamm.IDAKLUSolver instead.",
            DeprecationWarning,
            stacklevel=pybamm.util.user_stacklevel(),
        )
        super().__init__(
            method=method,
            rtol=rtol,
            atol=atol,
            extrap_tol=extrap_tol,
            on_extrapolation=on_extrapolation,
            store_first_last=store_first_last,
        )
        self._ode_solver = True
        self.extra_options = extra_options or {}
        self.name = f"Scipy solver ({method})"
        pybamm.citations.register("Virtanen2020")

    def _integrate_single(self, model, t_eval, inputs_dict, y0):
        """
        Solve a model defined by dydt with initial conditions y0.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            The model whose solution to calculate.
        t_eval : :class:`numpy.array`, size (k,)
            The times at which to compute the solution
        inputs_dict : dict, optional
            Any input parameters to pass to the model when solving
        y0 : array-like
            The initial conditions for the model

        Returns
        -------
        :class:`pybamm.Solution`
            A Solution object containing the times and values of the solution,
            as well as various diagnostic messages.

        """
        import scipy.integrate as it

        # scipy solver does not support sensitivity analysis
        if model.calculate_sensitivities:
            raise NotImplementedError(
                "Sensitivity analysis is not implemented for the Scipy solver."
            )

        # Save inputs dictionary, and if necessary convert inputs to a stacked vector
        inputs_dict = inputs_dict or {}
        if model.uses_stacked_inputs:
            inputs = stack_inputs(inputs_dict, model.convert_to_format)
        else:
            inputs = inputs_dict

        extra_options = {**self.extra_options, "rtol": self.rtol, "atol": self.atol}

        # Initial conditions
        if isinstance(y0, casadi.DM):
            y0 = y0.full()
        y0 = y0.flatten()

        # check for user-supplied Jacobian
        implicit_methods = ["Radau", "BDF", "LSODA"]
        if np.any([self.method in implicit_methods]) and model.jac_rhs_eval:

            def jacobian(t, y):
                return model.jac_rhs_eval(t, y, inputs)

            extra_options.update({"jac": jacobian})

        # rhs equation
        if model.convert_to_format == "casadi":

            def rhs(t, y):
                return model.rhs_eval(t, y, inputs).full().reshape(-1)

        else:

            def rhs(t, y):
                return model.rhs_eval(t, y, inputs).reshape(-1)

        # make events terminal so that the solver stops when they are reached
        if model.terminate_events_eval:

            def event_wrapper(event):
                def event_fn(t, y):
                    return np.asarray(event(t, y, inputs)).item()

                event_fn.terminal = True
                return event_fn

            events = [event_wrapper(event) for event in model.terminate_events_eval]
            extra_options.update({"events": events})

        timer = pybamm.Timer()
        sol = it.solve_ivp(
            rhs,
            t_span=(t_eval[0], t_eval[-1]),
            y0=y0,
            t_eval=t_eval,
            method=self.method,
            dense_output=True,
            **extra_options,
        )
        integration_time = timer.time()

        if sol.success:
            # Set the reason for termination
            if sol.message == "A termination event occurred.":
                termination = "event"
                t_event = []
                for time in sol.t_events:
                    if time.size > 0:
                        t_event = np.append(t_event, np.max(time))
                t_event = np.array([np.max(t_event)])
                y_event = sol.sol(t_event)
            elif sol.message.startswith("The solver successfully reached the end"):
                termination = "final time"
                t_event = None
                y_event = np.array(None)
            sol = pybamm.Solution(
                sol.t,
                sol.y,
                model,
                inputs_dict,
                t_event,
                y_event,
                termination,
            )
            sol.integration_time = integration_time
            return sol
        else:
            raise pybamm.SolverError(sol.message)
