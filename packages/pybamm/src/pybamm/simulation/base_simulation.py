from __future__ import annotations

import pickle
import warnings
from copy import copy
from functools import lru_cache

import numpy as np

import pybamm
import pybamm.telemetry
from pybamm.models.base_model import ModelSolutionObservability


def _warn_particle_points(model, var_pts, submesh_types, geometry):
    """
    Warn scripts written for the old default particle discretisation, finite volumes
    with 20 points, that set more points than the polynomial default of 6 needs.
    Passing ``submesh_types`` chooses the discretisation, so it never warns.

    To be removed in 27.2, with its call in ``BaseSimulation.__init__`` and
    ``test_particle_points_warn``.
    """
    if not var_pts or submesh_types is not None:
        return
    points = {
        key if isinstance(key, str) else key.name: pts for key, pts in var_pts.items()
    }
    defaults = model.default_var_pts
    raised = {}
    for domain, submesh_type in model.default_submesh_types.items():
        submesh_type = getattr(submesh_type, "submesh_type", submesh_type)
        if submesh_type is not pybamm.SymmetricPolynomialGalerkin1DSubMesh:
            continue
        for variable in geometry.get(domain, {}):
            name = variable if isinstance(variable, str) else variable.name
            pts, default = points.get(name), defaults.get(name)
            if pts is not None and default is not None and pts > default:
                raised[name] = pts
    if raised:
        settings = ", ".join(f"{name}={pts}" for name, pts in raised.items())
        warnings.warn(
            "The default particle discretisation has changed, and its new default of "
            "6 points is more accurate than the old default of 20. "
            f"var_pts sets {settings}. Drop these from var_pts to use the default, or "
            "pass submesh_types to choose the discretisation.",
            UserWarning,
            stacklevel=pybamm.util.user_stacklevel(),
        )


def is_notebook():
    try:
        shell = get_ipython().__class__.__name__
        if shell == "ZMQInteractiveShell":  # pragma: no cover
            # Jupyter notebook or qtconsole
            cfg = get_ipython().config
            nb = len(cfg["InteractiveShell"].keys()) == 0
            return nb
        else:  # pragma: no cover
            # "Shell" is Google Colab; anything else (incl. TerminalInteractiveShell)
            # is not a notebook
            return shell == "Shell"
    except NameError:
        return False  # Probably standard Python interpreter


class BaseSimulation:
    """A Simulation class for easy building and running of PyBaMM simulations.

    Parameters
    ----------
    model : :class:`pybamm.BaseModel`
        The model to be simulated
    geometry: :class:`pybamm.Geometry` (optional)
        The geometry upon which to solve the model
    parameter_values: :class:`pybamm.ParameterValues` (optional)
        Parameters and their corresponding numerical values.
    submesh_types: dict (optional)
        A dictionary of the types of submesh to use on each subdomain
        (a prebuilt :class:`pybamm.UnstructuredSubMesh` is used as is)
    var_pts: dict (optional)
        A dictionary of the number of points used by each spatial variable
    spatial_methods: dict (optional)
        A dictionary of the types of spatial method to use on each
        domain (e.g. pybamm.FiniteVolume)
    solver: :class:`pybamm.BaseSolver` (optional)
        The solver to use to solve the model.
    output_variables: list (optional)
        A list of variables to plot automatically
    C_rate: float (optional)
        The C-rate at which you would like to run a constant current (dis)charge.
    discretisation_kwargs: dict (optional)
        Any keyword arguments to pass to the Discretisation class.
        See :class:`pybamm.Discretisation` for details.
    """

    MODE_WITHOUT_EXPERIMENT = "without experiment"
    MODE_DRIVE_CYCLE = "drive cycle"
    MODE_WITH_EXPERIMENT = "with experiment"

    def __init__(
        self,
        model,
        geometry=None,
        parameter_values=None,
        submesh_types=None,
        var_pts=None,
        spatial_methods=None,
        solver=None,
        output_variables=None,
        C_rate=None,
        discretisation_kwargs=None,
        cache_esoh=True,
    ):
        self._parameter_values = parameter_values or model.default_parameter_values
        self._unprocessed_parameter_values = self._parameter_values

        current = self._parameter_values.get("Current function [A]")
        if isinstance(current, pybamm.Interpolant):
            self.operating_mode = self.MODE_DRIVE_CYCLE
        else:
            self.operating_mode = self.MODE_WITHOUT_EXPERIMENT
            if C_rate:
                self.C_rate = C_rate
                self._parameter_values.update(
                    {
                        "Current function [A]": self.C_rate
                        * self._parameter_values["Nominal cell capacity [A.h]"]
                    }
                )

        model = model.new_copy()
        self._unprocessed_model = model
        self._model = model

        self._submesh_types = submesh_types or self._model.default_submesh_types
        self._geometry = geometry or self._default_geometry(self._submesh_types)
        self._var_pts = var_pts or self._model.default_var_pts
        # TODO(27.2): remove with _warn_particle_points
        _warn_particle_points(self._model, var_pts, submesh_types, self._geometry)
        self._spatial_methods = spatial_methods or self._model.default_spatial_methods
        self._solver = solver or self._model.default_solver
        self._output_variables = output_variables
        self._discretisation_kwargs = discretisation_kwargs or {}

        if bool(getattr(self._solver, "output_variables", [])):
            model.disable_solution_observability(
                ModelSolutionObservability.SOLVER_OUTPUT_VARIABLES
            )

        # Initialize empty built states
        self._model_with_set_params = None
        self._built_model = None
        self._built_initial_soc = None
        self._built_nominal_capacity = None
        self._cache_esoh = cache_esoh
        self._esoh_fingerprint = None
        self._initial_state_input_names = None
        self._initial_soc_solver = None
        self._initial_soc_solver_key = None
        self._mesh = None
        self._disc = None
        self._solution = None
        self.quick_plot = None
        self._needs_ic_rebuild = False

        self.get_esoh_solver = lru_cache()(self._get_esoh_solver)

    def _default_geometry(self, submesh_types):
        """
        Return the model's default geometry without the domains that have a
        prebuilt submesh in ``submesh_types``.
        """
        geometry = self._model.default_geometry
        prebuilt_domains = {
            domain
            for domain, submesh_type in submesh_types.items()
            if isinstance(submesh_type, pybamm.SubMesh)
        }
        if not prebuilt_domains:
            return geometry
        return pybamm.Geometry(
            {
                domain: domain_geometry
                for domain, domain_geometry in geometry.items()
                if domain not in prebuilt_domains
            }
        )

    def __getstate__(self):
        """
        Return dictionary of picklable items
        """
        result = self.__dict__.copy()
        result["get_esoh_solver"] = None  # Exclude LRU cache
        return result

    def __setstate__(self, state):
        """
        Unpickle, restoring unpicklable relationships
        """
        self.__dict__ = state
        self.get_esoh_solver = lru_cache()(self._get_esoh_solver)

    def _set_parameters(self):
        """
        A method to set the parameters in the model and the associated geometry.
        """
        if self._model_with_set_params:
            return

        self._model_with_set_params = self._parameter_values.process_model(
            self._unprocessed_model,
            inplace=False,
            delayed_variable_processing=True,
        )
        self._parameter_values.process_geometry(self._geometry)
        self._model = self._model_with_set_params

    @staticmethod
    def _pv_fingerprint(pv):
        """Hash all parameter values to detect any in-place modifications."""
        parts = []
        for k in sorted(pv.keys()):
            v = pv[k]
            if isinstance(v, int | float):
                parts.append((k, v))
            else:
                parts.append((k, id(v)))
        return tuple(parts)

    @staticmethod
    def _normalize_inputs(inputs):
        """Convert input values to hashable, comparison-safe types."""
        items = []
        for k in sorted(inputs.keys()):
            v = inputs[k]
            if isinstance(v, np.ndarray):
                items.append((k, v.tobytes()))
            elif isinstance(v, int | float):
                items.append((k, float(v)))
            else:
                items.append((k, id(v)))
        return tuple(items)

    def _compute_esoh_fingerprint(
        self, initial_soc, direction, inputs, sensitivity_inputs=(), pv_fp=None
    ):
        """Compute a fingerprint of all eSOH-relevant state to detect changes.

        Delegates to the model-specific fingerprint function in
        ``pybamm.lithium_ion.compute_esoh_fingerprint``, which evaluates the
        exact quantities that determine the eSOH result for this model type,
        and adds the values of every input the initial state depends on.
        Falls back to raw inputs if the model-specific evaluation fails.
        """
        pv = self._unprocessed_parameter_values
        # Hash the full parameter store as a safety net: the model-specific
        # fingerprint only evaluates a handful of scalar quantities, so it
        # cannot detect changes to non-numeric parameters such as OCP
        # functions that also affect the eSOH result.
        if pv_fp is None:
            pv_fp = self._pv_fingerprint(pv)

        if not isinstance(self._model.param, pybamm.LithiumIonParameters):
            # No eSOH: the inputs the initial state depends on are added below
            evals = ()
        else:
            try:
                evals = pybamm.lithium_ion.compute_esoh_fingerprint(
                    pv, self._model.param, self._model.options, inputs
                )
            except (
                KeyError,
                AttributeError,
                TypeError,
                ValueError,
                pybamm.ModelError,
            ):
                evals = self._normalize_inputs(inputs) if inputs else ()

        names = self._get_initial_state_input_names(initial_soc, direction, pv_fp)
        dependencies = (
            self._initial_state_input_values(names, inputs),
            sensitivity_inputs,
        )
        return (initial_soc, direction, pv_fp, (evals, dependencies))

    def _get_initial_state_input_names(self, initial_soc, direction, pv_fp=None):
        """Names of the inputs the initial state depends on, or None if unknown."""
        pv = self._unprocessed_parameter_values
        if pv_fp is None:
            pv_fp = self._pv_fingerprint(pv)
        is_voltage = isinstance(initial_soc, str)
        key = (pv_fp, is_voltage, direction)
        cached = getattr(self, "_initial_state_input_names", None)
        if cached is None or cached[0] != key:
            param = self._model.param
            try:
                if isinstance(param, pybamm.LithiumIonParameters):
                    names = pybamm.lithium_ion.get_initial_state_input_names(
                        initial_soc,
                        pv,
                        param,
                        self._model.options,
                        direction=direction,
                    )
                elif isinstance(param, pybamm.EcmParameters):
                    # The initial SoC only depends on inputs through the OCV
                    names = set()
                    if is_voltage:
                        soc = pybamm.InputParameter("Initial SoC")
                        ocv = pv.process_symbol(param.ocv(soc))
                        names = {
                            node.name
                            for node in ocv.pre_order()
                            if isinstance(node, pybamm.InputParameter)
                        } - {soc.name}
                else:
                    names = None
            except (
                KeyError,
                AttributeError,
                TypeError,
                ValueError,
                pybamm.ModelError,
                pybamm.OptionError,
            ):
                names = None
            self._initial_state_input_names = (key, names)
        return self._initial_state_input_names[1]

    def _initial_state_input_values(self, names, inputs):
        """Hashable values of the inputs the initial state depends on."""
        inputs = inputs or {}
        if names is not None:
            inputs = {name: value for name, value in inputs.items() if name in names}
        return self._normalize_inputs(inputs)

    def _initial_state_sensitivity_inputs(self, names, inputs, calculate_sensitivities):
        """
        The inputs, sorted, that sensitivities are requested for and the initial
        state depends on.

        Raises
        ------
        :class:`pybamm.ModelError`
            If there are any, but the initial state of this model cannot carry its
            derivatives with respect to inputs.
        """
        if calculate_sensitivities is True:
            requested = set(inputs or {})
        elif calculate_sensitivities:
            requested = set(calculate_sensitivities)
        else:
            return ()
        lithium_ion = isinstance(self._model.param, pybamm.LithiumIonParameters)
        if names is None:
            # Only a lithium-ion initial state can be linearised, so other models
            # with unknown dependencies, such as lead-acid, are left as they are
            return tuple(sorted(requested)) if lithium_ion else ()
        overlap = tuple(sorted(requested & names))
        if overlap and not lithium_ion:
            raise pybamm.ModelError(
                "Sensitivities cannot include the dependence of the initial state "
                f"set by initial_soc on the inputs {list(overlap)} for "
                f"'{self._model.name}'. Set the initial state in the parameter "
                "values instead."
            )
        return overlap

    def _create_esoh_solver(self, direction, initial_soc, pv):
        """Create the appropriate eSOH solver/sim for this model type."""
        options = self._model.options
        param = self._model.param

        if options.get("open-circuit potential") == "MSMR" or (
            options.get("working electrode") != "positive"
            and not pybamm.lithium_ion.check_if_composite(options, "positive")
            and not pybamm.lithium_ion.check_if_composite(options, "negative")
        ):
            return pybamm.lithium_ion.ElectrodeSOHSolver(
                pv,
                param=param,
                options=options,
            )
        elif options.get("working electrode") == "positive":
            model = pybamm.lithium_ion.ElectrodeSOHHalfCell(
                "ElectrodeSOH",
                direction=direction,
                options=options,
            )
            return pybamm.Simulation(model, parameter_values=pv)
        else:
            if isinstance(initial_soc, str) and initial_soc.strip().endswith("V"):
                initialization_method = "voltage"
            else:
                initialization_method = "SOC"
            model = pybamm.lithium_ion.ElectrodeSOHComposite(
                options,
                direction,
                initialization_method=initialization_method,
            )
            from pybamm.models.full_battery_models.lithium_ion.electrode_soh import (
                get_esoh_default_solver,
            )

            return pybamm.Simulation(
                model,
                parameter_values=pv,
                solver=get_esoh_default_solver(),
            )

    def _group_by_initial_state(self, names, inputs_list):
        """Indices of the input sets, grouped by the initial state they give."""
        groups = {}
        for i, inputs in enumerate(inputs_list):
            key = self._initial_state_input_values(names, inputs)
            groups.setdefault(key, []).append(i)
        return list(groups.values())

    def set_initial_state(
        self,
        initial_soc,
        direction=None,
        inputs=None,
        calculate_sensitivities: bool | list[str] = False,
    ):
        """
        Set the initial state of the model from an initial SOC or voltage.

        Parameters
        ----------
        initial_soc : float or str
            Initial SOC, or voltage as a string ending in "V".
        direction : str, optional
            The OCV branch to use. Can be "charge" or "discharge".
        inputs : dict or list of dict, optional
            Input parameters. A list is accepted if every set gives the same
            initial state.
        calculate_sensitivities : bool or list of str, optional
            The inputs that sensitivities will be calculated for. The initial state
            is then expressed in terms of these inputs, so that its derivatives are
            included. Default is False.

        Raises
        ------
        :class:`pybamm.SolverError`
            If ``inputs`` is a list of input sets that give different initial
            states.
        :class:`pybamm.ModelError`
            If sensitivities are requested for an input that the initial state
            depends on and this model's initial state cannot carry derivatives, as
            for an equivalent circuit model, or cannot be differentiated.
        """
        pv_fp = self._pv_fingerprint(self._unprocessed_parameter_values)
        names = self._get_initial_state_input_names(initial_soc, direction, pv_fp)
        if isinstance(inputs, list):
            if len(self._group_by_initial_state(names, inputs)) > 1:
                raise pybamm.SolverError(
                    "The input sets give different initial states for "
                    f"initial_soc={initial_soc!r}; set the initial state for each "
                    "input set separately."
                )
            inputs = inputs[0] if inputs else {}

        sensitivity_inputs = self._initial_state_sensitivity_inputs(
            names, inputs, calculate_sensitivities
        )
        if self._cache_esoh:
            fingerprint = self._compute_esoh_fingerprint(
                initial_soc, direction, inputs, sensitivity_inputs, pv_fp
            )
        else:
            normalized = self._normalize_inputs(inputs) if inputs else ()
            fingerprint = (initial_soc, direction, normalized, sensitivity_inputs)
        if fingerprint == self._esoh_fingerprint:
            return
        differentiable = list(sensitivity_inputs) or False

        self._needs_ic_rebuild = True

        param = self._model.param
        options = self._model.options

        if isinstance(param, pybamm.EcmParameters):
            # Dispatch on the model, not the parameter values, which lose their
            # ECM tag when rebuilt from a dict
            self._parameter_values = pybamm.equivalent_circuit.set_initial_state(
                initial_soc,
                self._unprocessed_parameter_values,
                direction=direction,
                param=param,
                inplace=False,
                options=options,
                inputs=inputs,
            )
        elif self._cache_esoh and isinstance(param, pybamm.LithiumIonParameters):
            # The solver holds a copy of the parameter values, so rebuild it when
            # they or the initial hysteresis states change
            from pybamm.models.full_battery_models.lithium_ion.initial_state import (
                _set_hysteresis_branches,
            )

            esoh_pv = self._unprocessed_parameter_values.copy()
            _set_hysteresis_branches(esoh_pv, direction, options)
            key = (
                pv_fp,
                direction,
                isinstance(initial_soc, str) and initial_soc.strip().endswith("V"),
                tuple(
                    (name, esoh_pv[name])
                    for name in esoh_pv
                    if "Initial hysteresis state" in name
                ),
            )
            if self._initial_soc_solver is None or key != self._initial_soc_solver_key:
                self._initial_soc_solver = self._create_esoh_solver(
                    direction, initial_soc, esoh_pv
                )
                self._initial_soc_solver_key = key
            self._parameter_values = pybamm.lithium_ion.set_initial_state(
                initial_soc,
                self._unprocessed_parameter_values,
                direction=direction,
                param=param,
                inplace=False,
                options=options,
                inputs=inputs,
                esoh_solver=self._initial_soc_solver,
                differentiable=differentiable,
            )
        else:
            self._parameter_values = (
                self._unprocessed_parameter_values.set_initial_state(
                    initial_soc,
                    direction=direction,
                    param=param,
                    inplace=False,
                    options=options,
                    inputs=inputs,
                    differentiable=differentiable,
                )
            )

        # Save solved initial SOC in case we need to re-build the model
        self._built_initial_soc = initial_soc
        self._esoh_fingerprint = fingerprint

    def _prepare_solve(
        self, t_eval, solver, calc_esoh, callbacks, inputs, warn_stacklevel=3
    ):
        """Common setup for solve methods. Returns resolved values."""
        pybamm.telemetry.capture("simulation-solved")
        t_eval = copy(t_eval)
        if solver is None:
            solver = self._solver
        if calc_esoh is None:
            calc_esoh = self._model.calc_esoh
        else:
            if calc_esoh and not self._model.calc_esoh:
                calc_esoh = False
                warnings.warn(
                    "Model is not suitable for calculating eSOH, "
                    "setting `calc_esoh` to False",
                    UserWarning,
                    stacklevel=warn_stacklevel,
                )
        callbacks = pybamm.callbacks.setup_callbacks(callbacks)
        inputs = inputs or {}
        return t_eval, solver, calc_esoh, callbacks, inputs


    def _warn_unused_solve_inputs(self, supplied_inputs):
        """Warn about ``inputs`` keys that no built model will use.

        Dropping unknown keys is deliberate (experiments share one inputs dict
        across step models). Warn so a forgotten ``"[input]"`` declaration is
        visible. Keys declared as ``"[input]"`` in the parameter values, and
        experiment-internal keys, never warn.
        """
        if not supplied_inputs:
            return
        if isinstance(supplied_inputs, list):
            keys: set[str] = set()
            for item in supplied_inputs:
                if item:
                    keys.update(item)
        else:
            keys = set(supplied_inputs)
        if not keys:
            return

        known: set[str] = set(
            getattr(type(self), "_INTERNAL_EXPERIMENT_INPUTS", frozenset())
        )
        for model in self._get_built_models():
            known.update(ip.name for ip in model.input_parameters)
        pv = self._unprocessed_parameter_values
        if pv is not None:
            for name, value in pv.items():
                if value == "[input]":
                    known.add(name)

        unused = sorted(keys - known)
        if unused:
            pybamm.logger.warning(
                f"Inputs {unused} are not input parameters of the simulation "
                "models, so they are dropped. Set a parameter to "
                "'[input]' in the parameter values for its key in inputs to "
                "have an effect."
            )

    def _get_built_models(self):
        """Return list of built models that need IC recomputation."""
        models = []
        if self._built_model is not None:
            models.append(self._built_model)
        return models

    def _recompute_initial_conditions(self):
        """Recompute initial conditions on built model(s) without full rebuild."""
        unprocessed_by_name = {
            var.name: expr
            for var, expr in self._unprocessed_model.initial_conditions.items()
        }

        models = self._get_built_models()

        for built_model in models:
            new_param_ics = {}
            for var, existing in built_model.initial_conditions.items():
                if var.name in unprocessed_by_name:
                    new_param_ics[var] = self._parameter_values.process_symbol(
                        unprocessed_by_name[var.name]
                    )
                else:
                    new_param_ics[var] = existing

            processed_ics = self._disc.process_dict(new_param_ics, ics=True)
            slices = [built_model.y_slices[var][0] for var in processed_ics]
            sorted_eqs = [
                eq for _, eq in sorted(zip(slices, processed_ics.values(), strict=True))
            ]
            concat_ics = pybamm.numpy_concatenation(*sorted_eqs)

            built_model.initial_conditions = processed_ics
            built_model.concatenated_initial_conditions = concat_ics

        self._needs_ic_rebuild = False

    def build(
        self,
        initial_soc=None,
        direction=None,
        inputs=None,
        calculate_sensitivities: bool | list[str] = False,
    ):
        """
        A method to build the model into a system of matrices and vectors suitable for
        performing numerical computations. If the model has already been built or
        solved then this function will have no effect.
        This method will automatically set the parameters
        if they have not already been set.

        Parameters
        ----------
        initial_soc : float, optional
            Initial State of Charge (SOC) for the simulation. Must be between 0 and 1.
            If given, overwrites the initial concentrations provided in the parameter
            set.
        inputs : dict, optional
            A dictionary of input parameters to pass to the model when solving.
        calculate_sensitivities : bool or list of str, optional
            The inputs that sensitivities will be calculated for, so that the
            initial state set from ``initial_soc`` carries its derivatives with
            respect to them. Default is False.
        """
        if initial_soc is not None:
            self.set_initial_state(
                initial_soc,
                direction=direction,
                inputs=inputs,
                calculate_sensitivities=calculate_sensitivities,
            )

        if self._built_model:
            if self._needs_ic_rebuild:
                self._recompute_initial_conditions()
            return
        if self._model.is_discretised:
            self._model_with_set_params = self._model
            self._built_model = self._model
        else:
            self._set_parameters()
            self._mesh = pybamm.Mesh(self._geometry, self._submesh_types, self._var_pts)
            self._disc = pybamm.Discretisation(
                self._mesh, self._spatial_methods, **self._discretisation_kwargs
            )
            self._built_model = self._disc.process_model(
                self._model_with_set_params,
                inplace=False,
                delayed_variable_processing=True,
            )
            self._solver._model_set_up = {}
        self._needs_ic_rebuild = False

    def solve(
        self,
        t_eval=None,
        solver=None,
        calc_esoh=None,
        initial_soc=None,
        direction=None,
        callbacks=None,
        inputs=None,
        t_interp=None,
        **kwargs,
    ):
        """
        A method to solve the model. This method will automatically build
        and set the model parameters if not already done so.

        Parameters
        ----------
        t_eval : numeric type, optional
            The times at which to stop the integration due to a discontinuity in time.
            Can be provided as an array of times at which to return the solution, or as
            a list `[t0, tf]` where `t0` is the initial time and `tf` is the final
            time. If the solver does not support intra-solve interpolation, providing
            `t_eval` as a list returns the solution at 100 points within the interval
            `[t0, tf]`. Otherwise, the solution is returned at the times specified in
            `t_interp` or as a result of the adaptive time-stepping solution. See the
            `t_interp` argument for more details.

            If not using an experiment or running a drive cycle simulation (current
            provided as data) `t_eval` *must* be provided.

            If None and the parameter "Current function [A]" is read from data
            (i.e. drive cycle simulation) the model will be solved at the times
            provided in the data.
        solver : :class:`pybamm.BaseSolver`, optional
            The solver to use to solve the model. If None, Simulation.solver is used
        calc_esoh : bool, optional
            Whether to include eSOH variables in the summary variables. If `False`
            then only summary variables that do not require the eSOH calculation
            are calculated.
            If given, overwrites the default provided by the model.
        initial_soc : float, optional
            Initial State of Charge (SOC) for the simulation. Must be between 0 and 1.
            If given, overwrites the initial concentrations provided in the parameter
            set.
        callbacks : list of callbacks, optional
            A list of callbacks to be called at each time step. Each callback must
            implement all the methods defined in :class:`pybamm.callbacks.BaseCallback`.
        inputs : dict or list of dict, optional
            Input parameters. With ``initial_soc``, input sets are solved together
            in groups that give the same initial state. A parameter must be set to
            ``"[input]"`` in the parameter values for its key in ``inputs`` to have
            an effect; other keys are dropped with a warning.
        t_interp : None, list or ndarray, optional
            The times (in seconds) at which to interpolate the solution. Defaults to None.
            Only valid for solvers that support intra-solve interpolation (`IDAKLUSolver`).
        **kwargs
            Additional key-word arguments passed to `solver.solve`.
            See :meth:`pybamm.BaseSolver.solve`.
        """
        if initial_soc is not None and isinstance(inputs, list):
            names = self._get_initial_state_input_names(initial_soc, direction)
            groups = self._group_by_initial_state(names, inputs)
            if len(groups) > 1:
                solutions = [None] * len(inputs)
                for indices in groups:
                    group_solutions = BaseSimulation.solve(
                        self,
                        t_eval=t_eval,
                        solver=solver,
                        calc_esoh=calc_esoh,
                        initial_soc=initial_soc,
                        direction=direction,
                        callbacks=callbacks,
                        inputs=[inputs[i] for i in indices],
                        t_interp=t_interp,
                        **kwargs,
                    )
                    # The solver returns a single solution for a single input set
                    if not isinstance(group_solutions, list):
                        group_solutions = [group_solutions]
                    for i, solution in zip(indices, group_solutions, strict=True):
                        solutions[i] = solution
                self._solution = solutions
                return solutions

        t_eval, solver, calc_esoh, callbacks, inputs = self._prepare_solve(
            t_eval, solver, calc_esoh, callbacks, inputs
        )

        self.build(
            initial_soc=initial_soc,
            direction=direction,
            inputs=inputs,
            calculate_sensitivities=kwargs.get("calculate_sensitivities", False),
        )
        self._warn_unused_solve_inputs(inputs)

        # eSOH models ignore the applied current, so a drive cycle sets no t_eval.
        # The name check keeps custom models named "ElectrodeSOH ..." working.
        is_esoh_model = "ElectrodeSOH" in self._model.name or isinstance(
            self._model,
            (
                pybamm.lithium_ion.electrode_soh._BaseElectrodeSOH,
                pybamm.lithium_ion.ElectrodeSOHHalfCell,
                pybamm.lithium_ion.ElectrodeSOHComposite,
            ),
        )
        if self.operating_mode == self.MODE_WITHOUT_EXPERIMENT or is_esoh_model:
            if t_eval is None:
                raise pybamm.SolverError(
                    "'t_eval' must be provided if not using an experiment or "
                    "simulating a drive cycle. 't_eval' can be provided as an "
                    "array of times at which to return the solution, or as a "
                    "list [t0, tf] where t0 is the initial time and tf is the "
                    "final time. "
                    "For a constant current (dis)charge the suggested 't_eval'  "
                    "is [0, 3700/C] where C is the C-rate. "
                    "For example, run\n\n"
                    "\tsim.solve([0, 3700])\n\n"
                    "for a 1C discharge."
                )

        elif self.operating_mode == self.MODE_DRIVE_CYCLE:
            time_data = self._parameter_values["Current function [A]"].x[0]
            if t_eval is None:
                pybamm.logger.info("Setting t_eval as specified by the data")
                t_eval = time_data
            elif not solver.supports_t_eval_discontinuities and not set(
                np.round(time_data, 12)
            ).issubset(set(np.round(t_eval, 12))):
                # Warn if t_eval misses data points or has coarser resolution
                warnings.warn(
                    "t_eval does not contain all of the time points in the data "
                    "set. Note: passing t_eval = None automatically sets t_eval "
                    "to be the points in the data.",
                    pybamm.SolverWarning,
                    stacklevel=2,
                )
                dt_data_min = np.min(np.diff(time_data))
                dt_eval_max = np.max(np.diff(t_eval))
                if dt_eval_max > np.nextafter(dt_data_min, np.inf):
                    warnings.warn(
                        f"The largest timestep in t_eval ({dt_eval_max}) is larger "
                        f"than the smallest timestep in the data ({dt_data_min}). "
                        "The returned solution may not have the correct resolution "
                        "to accurately capture the input. Try refining t_eval or "
                        "passing t_eval = None.",
                        pybamm.SolverWarning,
                        stacklevel=2,
                    )
        # Drop the prior solution before allocating the new one.
        self._solution = None
        self._solution = solver.solve(
            self._built_model,
            t_eval,
            inputs=inputs,
            t_interp=t_interp,
            **kwargs,
        )

        return self._solution

    def step(
        self,
        dt,
        solver=None,
        t_eval=None,
        save=True,
        starting_solution=None,
        inputs=None,
        **kwargs,
    ):
        """
        A method to step the model forward one timestep. This method will
        automatically build and set the model parameters if not already done so.

        Parameters
        ----------
        dt : numeric type
            The timestep over which to step the solution
        solver : :class:`pybamm.BaseSolver`
            The solver to use to solve the model.
        t_eval : list or numpy.ndarray, optional
            An array of times at which to return the solution during the step
            (Note: t_eval is the time measured from the start of the step, so should start at 0 and end at dt).
            By default, the solution is returned at t0 and t0 + dt.
        save : bool
            Turn on to store the solution of all previous timesteps
        starting_solution : :class:`pybamm.Solution`
            The solution to start stepping from. If None (default), then self._solution
            is used
        **kwargs
            Additional key-word arguments passed to `solver.solve`.
            See :meth:`pybamm.BaseSolver.step`.
        """
        # Copy t_eval to avoid modifying the original
        t_eval = copy(t_eval)

        if self.operating_mode in (self.MODE_WITHOUT_EXPERIMENT, self.MODE_DRIVE_CYCLE):
            self.build()

        if solver is None:
            solver = self._solver

        if starting_solution is None:
            starting_solution = self._solution

        self._solution = solver.step(
            starting_solution,
            self._built_model,
            dt,
            t_eval=t_eval,
            save=save,
            inputs=inputs,
            **kwargs,
        )

        return self._solution

    def _get_esoh_solver(self, calc_esoh, direction):
        if calc_esoh is False:
            return None

        return pybamm.lithium_ion.ElectrodeSOHSolver(
            self._parameter_values,
            param=self._model.param,
            options=self._model.options,
        )

    def plot(self, output_variables=None, **kwargs):
        """
        A method to quickly plot the outputs of the simulation. Creates a
        :class:`pybamm.QuickPlot` object (with keyword arguments 'kwargs') and
        then calls :meth:`pybamm.QuickPlot.dynamic_plot`.

        Parameters
        ----------
        output_variables: list, optional
            A list of the variables to plot.
        **kwargs
            Additional keyword arguments passed to
            :meth:`pybamm.QuickPlot.dynamic_plot`.
            For a list of all possible keyword arguments see :class:`pybamm.QuickPlot`.
        """

        if self._solution is None:
            raise ValueError(
                "Model has not been solved, please solve the model before plotting."
            )

        if output_variables is None:
            output_variables = self._output_variables

        self.quick_plot = pybamm.dynamic_plot(
            self._solution, output_variables=output_variables, **kwargs
        )

        return self.quick_plot

    def create_gif(self, number_of_images=80, duration=0.1, output_filename="plot.gif"):
        """
        Generates x plots over a time span of t_eval and compiles them to create
        a GIF. For more information see :meth:`pybamm.QuickPlot.create_gif`

        Parameters
        ----------
        number_of_images : int (optional)
            Number of images/plots to be compiled for a GIF.
        duration : float (optional)
            Duration of visibility of a single image/plot in the created GIF.
        output_filename : str (optional)
            Name of the generated GIF file.

        """
        if self._solution is None:
            raise ValueError("The simulation has not been solved yet.")
        if self.quick_plot is None:
            self.quick_plot = pybamm.QuickPlot(self._solution)

        self.quick_plot.create_gif(
            number_of_images=number_of_images,
            duration=duration,
            output_filename=output_filename,
        )

    @property
    def model(self):
        return self._model

    @property
    def model_with_set_params(self):
        return self._model_with_set_params

    @property
    def built_model(self):
        return self._built_model

    @property
    def geometry(self):
        return self._geometry

    @property
    def parameter_values(self):
        return self._parameter_values

    @property
    def submesh_types(self):
        return self._submesh_types

    @property
    def mesh(self):
        return self._mesh

    @property
    def var_pts(self):
        return self._var_pts

    @property
    def spatial_methods(self):
        return self._spatial_methods

    @property
    def solver(self):
        return self._solver

    @property
    def output_variables(self):
        return self._output_variables

    @property
    def solution(self):
        return self._solution

    def save(self, filename):
        """Save simulation using pickle module.

        Parameters
        ----------
        filename : str
            The file extension can be arbitrary, but it is common to use ".pkl" or ".pickle"
        """
        if self._model.convert_to_format == "python":
            # We currently cannot save models in the 'python' format
            raise NotImplementedError(
                """
                Cannot save simulation if model format is python.
                Set model.convert_to_format = 'casadi' instead.
                """
            )
        # Clear solver problem (not pickle-able, will automatically be recomputed)
        if (
            isinstance(self._solver, pybamm.CasadiSolver)
            and self._solver.integrator_specs != {}
        ):
            self._solver.integrator_specs = {}

        with open(filename, "wb") as f:
            pickle.dump(self, f, pickle.HIGHEST_PROTOCOL)

    def save_model(
        self,
        filename: str | None = None,
        mesh: bool = False,
        variables: bool | None = None,
    ):
        """
        Write out a discretised model to a JSON file

        Parameters
        ----------
        mesh: bool
            The mesh used to discretise the model. If false, plotting tools will not
            be available when the model is read back in and solved.
        variables: bool, optional
            Deprecated: processed variables are always saved. ``True`` also saves
            the mesh, as ``mesh=True`` does.
        filename: str, optional
            The desired name of the JSON file. If no name is provided, one will be
            created based on the model name, and the current datetime.
        """
        if variables is not None:
            pybamm.expression_tree.operations.serialise.warn_save_model_variables()
        mesh_to_save = self._mesh if (mesh or variables) else None

        if self._built_model:
            from pybamm.expression_tree.operations.serialise import Serialise

            Serialise().save_model(
                self._built_model, filename=filename, mesh=mesh_to_save
            )
        else:
            raise NotImplementedError(
                """
                PyBaMM can only serialise a discretised model.
                Ensure the model has been built (e.g. run `build()`) before saving.
                """
            )

    def plot_voltage_components(
        self,
        ax=None,
        show_legend=True,
        split_by_electrode=False,
        electrode_phases=("primary", "primary"),
        show_plot=True,
        **kwargs_fill,
    ):
        """
        Generate a plot showing the component overpotentials that make up the voltage

        Parameters
        ----------
        ax : matplotlib Axis, optional
            The axis on which to put the plot. If None, a new figure and axis is created.
        show_legend : bool, optional
            Whether to display the legend. Default is True.
        split_by_electrode : bool, optional
            Whether to show the overpotentials for the negative and positive electrodes
            separately. Default is False.
        electrode_phases : (str, str), optional
            The phases for which to plot the anode and cathode overpotentials, respectively.
            Default is `("primary", "primary")`.
        show_plot : bool, optional
            Whether to show the plots. Default is True. Set to False if you want to
            only display the plot after plt.show() has been called.
        kwargs_fill
            Keyword arguments, passed to ax.fill_between.

        """
        if self._solution is None:
            raise ValueError("The simulation has not been solved yet.")

        return pybamm.plot_voltage_components(
            self._solution,
            ax=ax,
            show_legend=show_legend,
            split_by_electrode=split_by_electrode,
            electrode_phases=electrode_phases,
            show_plot=show_plot,
            **kwargs_fill,
        )


def load_sim(filename):
    """Load a saved simulation"""
    return pybamm.load(filename)
