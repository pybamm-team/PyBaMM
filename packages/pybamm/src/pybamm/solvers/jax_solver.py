import numpy as onp

import pybamm

if pybamm.has_jax():
    import jax
    import jax.extend
    import jax.numpy as jnp
    from jax.experimental.ode import odeint


class JaxSolver(pybamm.BaseSolver):
    """
    Solve a discretised model using a JAX compiled solver.

    **Note**: this solver will not work with models that have
              termination events or are not converted to jax format

    Raises
    ------

    RuntimeError
        if model has any termination events

    RuntimeError
        if ``model.convert_to_format != 'jax'``

    Parameters
    ----------
    method : str, optional
        The method to use for integration:

        * "BDF" (default) uses :func:`pybamm.jax_bdf_integrate`, a variable-order
          implicit backward differentiation formula integrator
        * "RK45" uses ``jax.experimental.ode.odeint``, an explicit adaptive
          Runge-Kutta integrator
    root_method : str, optional
        Method to use to calculate consistent initial conditions. By default, this uses
        the newton chord method internal to the jax bdf solver, otherwise choose from
        the set of default options defined in :class:`pybamm.BaseSolver`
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
        Please consult `JAX documentation
        <https://github.com/jax-ml/jax/blob/master/jax/experimental/ode.py>`_
        for details.
    """

    uses_rhs_jacobian = False

    def __init__(
        self,
        method="BDF",
        root_method=None,
        rtol=1e-6,
        atol=1e-6,
        extrap_tol=None,
        on_extrapolation=None,
        extra_options=None,
        store_first_last=False,
    ):
        if not pybamm.has_jax():
            pybamm.raise_jax_not_found()

        # note: bdf solver itself calculates consistent initial conditions so can set
        # root_method to none, allow user to override this behavior
        super().__init__(
            method=method,
            rtol=rtol,
            atol=atol,
            root_method=root_method,
            extrap_tol=extrap_tol,
            on_extrapolation=on_extrapolation,
            store_first_last=store_first_last,
        )
        method_options = ["RK45", "BDF"]
        if method not in method_options:
            raise ValueError(f"method must be one of {method_options}")
        self._ode_solver = method == "RK45"
        self.extra_options = extra_options or {}
        self.name = f"JAX solver ({method})"
        self._cached_solves = {}
        pybamm.citations.register("jax2018")

    def get_solve(self, model, t_eval):
        """
        Return a compiled JAX function that solves an ode model with input arguments.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            The model whose solution to calculate.
        t_eval : :class:`numpy.array`, size (k,)
            The times at which to compute the solution

        Returns
        -------
        function
            A function with signature `f(inputs, y0)`, where inputs are a dict containing
            any input parameters to pass to the model when solving, and y0 is the initial state vector
            (i.e. one entry from model.y0_list)

        """
        if model not in self._cached_solves:
            if model not in self._model_set_up:
                raise RuntimeError(
                    "Model is not set up for solving, run`solver.solve(model)` first"
                )

            self._cached_solves[model] = self._compile_solve(model)

        solve = self._cached_solves[model]
        # solve() also takes integer times and [t0, tf] lists
        t_eval = jnp.asarray(t_eval, dtype=float)
        return lambda y0, inputs: solve(y0, inputs, t_eval)

    def create_solve(self, model, t_eval):
        """
        Return a compiled JAX function that solves an ode model with input arguments.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            The model whose solution to calculate.
        t_eval : :class:`numpy.array`, size (k,)
            The times at which to compute the solution

        Returns
        -------
        function
            A function with signature `f(inputs, y0)`, where inputs are a dict containing
            any input parameters to pass to the model when solving, and y0 is the initial state vector
            (i.e. one entry from model.y0_list)

        """
        solve = self._compile_solve(model)
        return lambda y0, inputs: solve(y0, inputs, t_eval)

    def _compile_solve(self, model):
        """Compile the solve of `model` as `f(y0, inputs, t_eval)`."""
        if model.convert_to_format != "jax":
            raise RuntimeError(
                "Model must be converted to JAX to use this solver"
                " (i.e. `model.convert_to_format = 'jax')"
            )

        if model.terminate_events_eval:
            raise RuntimeError(
                "Terminate events not supported for this solver."
                " Model has the following events:"
                f" {model.events}.\nYou can remove events using `model.events = []`."
                " It might be useful to first solve the model using a"
                " different solver to obtain the time of the event, then"
                " re-solve using no events and a fixed"
                " end-time"
            )

        mass = None
        if self.method == "BDF":
            mass = model.mass_matrix.entries.toarray()

        def rhs_ode(y, t, inputs):
            return (model.rhs_eval(t, y, inputs),)

        def rhs_dae(y, t, inputs):
            return jnp.concatenate(
                [model.rhs_eval(t, y, inputs), model.algebraic_eval(t, y, inputs)]
            )

        def solve_model_rk45(y0, inputs: dict | list[dict], t_eval):
            # Initial conditions, make sure they are an 0D array
            y0 = jnp.array(y0).reshape(-1)
            y = odeint(
                rhs_ode,
                y0,
                t_eval,
                inputs,
                rtol=self.rtol,
                atol=self.atol,
                **self.extra_options,
            )
            return jnp.transpose(y)

        def solve_model_bdf(y0, inputs: dict | list[dict], t_eval):
            # Initial conditions, make sure they are an 0D array
            y0 = jnp.array(y0).reshape(-1)
            y = pybamm.jax_bdf_integrate(
                rhs_dae,
                y0,
                t_eval,
                inputs,
                rtol=self.rtol,
                atol=self.atol,
                mass=mass,
                **self.extra_options,
            )
            return jnp.transpose(y)

        if self.method == "RK45":
            return jax.jit(solve_model_rk45)
        else:
            return jax.jit(solve_model_bdf)

    def _integrate(
        self,
        model,
        t_eval,
        inputs_list: list[dict] | None = None,
        t_interp=None,
        nproc=None,
    ):
        """
        Solve a model defined by dydt with initial conditions y0.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            The model whose solution to calculate.
        t_eval : :class:`numpy.array`, size (k,)
            The times at which to compute the solution
        inputs_list : list[dict], optional
            Any input parameters to pass to the model when solving

        Returns
        -------
        list of `pybamm.Solution`
            An object containing the times and values of the solution, as well as
            various diagnostic messages.

        """
        import asyncio

        inputs = inputs_list or [{}]

        y0_list = model.y0_list

        timer = pybamm.Timer()
        if model not in self._cached_solves:
            self._cached_solves[model] = self._compile_solve(model)

        platform = jax.extend.backend.get_backend().platform.casefold()
        if len(inputs) == 1:
            y = [self._cached_solves[model](y0_list[0], inputs[0], t_eval)]
        elif platform.startswith("cpu"):
            # cpu execution runs faster when multithreaded
            async def solve_model_for_inputs():
                async def solve_model_async(y0, inputs_v):
                    return self._cached_solves[model](y0, inputs_v, t_eval)

                coro = []
                for y0, inputs_v in zip(y0_list, inputs, strict=True):
                    coro.append(asyncio.create_task(solve_model_async(y0, inputs_v)))
                return await asyncio.gather(*coro)

            y = asyncio.run(solve_model_for_inputs())
        elif platform.startswith(("gpu", "tpu", "metal")):  # pragma: no cover
            # gpu execution runs faster when parallelised with vmap
            # (see also comment below regarding single-program multiple-data
            #  execution (SPMD) using pmap on multiple XLAs)

            # convert inputs (array of dict) to a dict of arrays for vmap
            y = []
            inputs_v = {
                key: jnp.array([dic[key] for dic in inputs]) for key in inputs[0]
            }
            y0 = onp.vstack([model.y0_list[i].flatten() for i in range(len(inputs))])
            y.extend(
                jax.vmap(self._cached_solves[model], in_axes=(0, 0, None))(
                    y0, inputs_v, t_eval
                )
            )
        else:  # pragma: no cover
            # Unknown platform, use serial execution as fallback
            print(
                f'Unknown platform requested: "{platform}", '
                "falling back to serial execution"
            )
            y = []
            for inputs_v, y0 in zip(inputs, y0_list, strict=True):
                y.append(self._cached_solves[model](y0, inputs_v, t_eval))

        # This code block implements single-program multiple-data execution
        # using pmap across multiple XLAs. It is currently commented out
        # because it produces bus errors for even moderate-sized models.
        # It is suspected that this is due to either a bug in JAX, insufficient
        # sparse matrix support in JAX resulting in high memory usage, or a bug
        # in the BDF solver.
        #
        # This issue on GitHub appears related:
        # https://github.com/jax-ml/jax/discussions/13930
        #
        #     # Split input list based on the number of available xla devices
        #     device_count = jax.local_device_count()
        #     inputs_listoflists = [inputs[x:x + device_count]
        #                           for x in range(0, len(inputs), device_count)]
        #     if len(inputs_listoflists) > 1:
        #         print(f"{len(inputs)} parameter sets were provided, "
        #               f"but only {device_count} XLA devices are available")
        #         print(f"Parameter sets split into {len(inputs_listoflists)} "
        #               "lists for parallel processing")
        #     y = []
        #     for k, inputs_list in enumerate(inputs_listoflists):
        #         if len(inputs_listoflists) > 1:
        #             print(f" Solving list {k+1} of {len(inputs_listoflists)} "
        #                   f"({len(inputs_list)} parameter sets)")
        #         # convert inputs to a dict of arrays for pmap
        #         inputs_v = {key: jnp.array([dic[key] for dic in inputs_list])
        #                     for key in inputs_list[0]}
        #         y.extend(jax.pmap(self._cached_solves[model])(inputs_v))

        integration_time = timer.time()

        # convert to a normal numpy array
        y = onp.array(y)

        termination = "final time"
        t_event = None
        y_event = onp.array(None)

        # Extract solutions from y with their associated input dicts
        solutions = []
        for k, inputs_dict in enumerate(inputs):
            sol = pybamm.Solution(
                t_eval,
                jnp.reshape(y[k,], y.shape[1:]),
                model,
                inputs_dict,
                t_event,
                y_event,
                termination,
            )
            sol.integration_time = integration_time
            solutions.append(sol)

        return solutions
