#
# A model to calculate electrode-specific SOH
#
from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np

import pybamm

from .util import (
    _check_stoichiometry_limits,
    get_equilibrium_direction,
    get_initial_ocp,
    get_lithiation_delithiation,
)


def _equilibrium_branch(soc_state, electrode, options):
    """OCP branch the eSOH model equilibrates ``electrode`` on at ``soc_state``."""
    return get_lithiation_delithiation(
        get_equilibrium_direction(soc_state, electrode, options), electrode, options
    )


class _BaseElectrodeSOH(pybamm.BaseModel):
    def __init__(self):
        pybamm.citations.register("Mohtat2019")
        pybamm.citations.register("Weng2023")
        name = "ElectrodeSOH model"
        super().__init__(name)

    def get_100_soc_variables(
        self, x_100, y_100, Un_100, Up_100, Q_Li, Q_n, Q_p, param
    ):
        Acc_cm2 = param.A_cc * 1e4
        variables = {
            "x_100": x_100,
            "y_100": y_100,
            "Un(x_100)": Un_100,
            "Up(y_100)": Up_100,
            "Up(y_100) - Un(x_100)": Up_100 - Un_100,
            "Q_Li": Q_Li,
            "n_Li": Q_Li * 3600 / param.F,
            "Q_n": Q_n,
            "Q_p": Q_p,
            "Cyclable lithium capacity [A.h]": Q_Li,
            "Negative electrode capacity [A.h]": Q_n,
            "Positive electrode capacity [A.h]": Q_p,
            "Cyclable lithium capacity [mA.h.cm-2]": Q_Li * 1e3 / Acc_cm2,
            "Negative electrode capacity [mA.h.cm-2]": Q_n * 1e3 / Acc_cm2,
            "Positive electrode capacity [mA.h.cm-2]": Q_p * 1e3 / Acc_cm2,
            # eq 33 of Weng2023
            "Formation capacity loss [A.h]": Q_p - Q_Li,
            "Formation capacity loss [mA.h.cm-2]": (Q_p - Q_Li) * 1e3 / Acc_cm2,
            # eq 26 of Weng2024
            "Negative positive ratio": Q_n / Q_p,
            "NPR": Q_n / Q_p,
        }
        return variables

    def get_0_soc_variables(
        self, x_0, y_0, x_100, y_100, Un_0, Up_0, Q, Q_n, Q_p, param
    ):
        Acc_cm2 = param.A_cc * 1e4
        # eq 27 of Weng2023
        Q_n_excess = Q_n * (1 - x_100)
        NPR_practical = 1 + Q_n_excess / Q
        variables = {
            "Q": Q,
            "Capacity [A.h]": Q,
            "Capacity [mA.h.cm-2]": Q * 1e3 / Acc_cm2,
            "x_0": x_0,
            "y_0": y_0,
            "Un(x_0)": Un_0,
            "Up(y_0)": Up_0,
            "Up(y_0) - Un(x_0)": Up_0 - Un_0,
            "x_100 - x_0": x_100 - x_0,
            "y_0 - y_100": y_0 - y_100,
            "Q_n * (x_100 - x_0)": Q_n * (x_100 - x_0),
            "Q_p * (y_0 - y_100)": Q_p * (y_0 - y_100),
            "Negative electrode excess capacity ratio": Q_n / Q,
            "Positive electrode excess capacity ratio": Q_p / Q,
            "Practical negative positive ratio": NPR_practical,
            "Practical NPR": NPR_practical,
        }
        return variables

    @property
    def default_solver(self):
        return get_esoh_default_solver()


class _ElectrodeSOH(_BaseElectrodeSOH):
    """
    Model to calculate electrode-specific SOH, from :footcite:t:`Mohtat2019`. This
    model is mainly for internal use, to calculate summary variables in a simulation.
    Some of the output variables are defined in :footcite:t:`Weng2023`.

    .. math::
        Q_{Li} = y_{100}Q_p + x_{100}Q_n,
    .. math::
        V_{max} = U_p(y_{100}) - U_n(x_{100}),
    .. math::
        V_{min} = U_p(y_{0}) - U_n(x_{0}),
    .. math::
        x_0 = x_{100} - \\frac{Q}{Q_n},
    .. math::
        y_0 = y_{100} + \\frac{Q}{Q_p}.

    Stoichiometry limits (x_0, x_100, y_0, y_100) are evaluated in a
    temperature-independent manner (at the reference temperature, ignoring entropy
    effects), so that the SOC range is not temperature-dependent. In the presence of
    a hysteresis model, equilibration in the charging direction is assumed for 100%
    SOC (charging OCP branch), and equilibration in the discharging direction is
    assumed for 0% SOC (discharging OCP branch).

    """

    def __init__(
        self,
        direction=None,
        param=None,
        solve_for=None,
        known_value="cyclable lithium capacity",
        options=None,
    ):
        super().__init__()

        param = param or pybamm.LithiumIonParameters()
        solve_for = solve_for or ["x_0", "x_100"]

        if known_value == "cell capacity" and solve_for != ["x_0", "x_100"]:
            raise ValueError(
                "If known_value is 'cell capacity', solve_for must be ['x_0', 'x_100']"
            )

        # Define parameters and input parameters
        Un = param.n.prim.U
        Up = param.p.prim.U
        T_ref = param.T_ref

        V_max = param.ocp_soc_100
        V_min = param.ocp_soc_0
        Q_n = pybamm.InputParameter("Q_n")
        Q_p = pybamm.InputParameter("Q_p")

        if known_value == "cyclable lithium capacity":
            Q_Li = pybamm.InputParameter("Q_Li")
        elif known_value == "cell capacity":
            Q = pybamm.InputParameter("Q")
        else:
            raise ValueError(
                "Known value must be cell capacity or cyclable lithium capacity"
            )

        # Define variables for 100% state of charge
        if "x_100" in solve_for:
            x_100 = pybamm.Variable("x_100")
            if known_value == "cyclable lithium capacity":
                y_100 = (Q_Li - x_100 * Q_n) / Q_p
            elif known_value == "cell capacity":
                y_100 = pybamm.Variable("y_100")
                Q_Li = y_100 * Q_p + x_100 * Q_n
        else:
            x_100 = pybamm.InputParameter("x_100")
            y_100 = pybamm.InputParameter("y_100")
        Un_100 = Un(
            x_100,
            T_ref,
            _equilibrium_branch("100", "negative", options),
        )
        Up_100 = Up(
            y_100,
            T_ref,
            _equilibrium_branch("100", "positive", options),
        )

        # Define equations for 100% state of charge
        if "x_100" in solve_for:
            self.algebraic[x_100] = Up_100 - Un_100 - V_max
            self.initial_conditions[x_100] = pybamm.Scalar(0.9)

        # These variables are defined in all cases
        self.variables = self.get_100_soc_variables(
            x_100, y_100, Un_100, Up_100, Q_Li, Q_n, Q_p, param
        )

        # Define variables and equations for 0% state of charge
        if "x_0" in solve_for:
            if known_value == "cyclable lithium capacity":
                x_0 = pybamm.Variable("x_0")
                Q = Q_n * (x_100 - x_0)
                # the variable we are solving for is x0, since y_100 is calculated
                # based on Q_Li
                var = x_0
            elif known_value == "cell capacity":
                x_0 = x_100 - Q / Q_n
                # the variable we are solving for is y_100, since x_0 is calculated
                # based on Q
                var = y_100
            y_0 = y_100 + Q / Q_p
            Un_0 = Un(
                x_0,
                T_ref,
                _equilibrium_branch("0", "negative", options),
            )
            Up_0 = Up(
                y_0,
                T_ref,
                _equilibrium_branch("0", "positive", options),
            )
            self.algebraic[var] = Up_0 - Un_0 - V_min
            self.initial_conditions[var] = pybamm.Scalar(0.1)

            # These variables are only defined if x_0 is solved for
            self.variables.update(
                self.get_0_soc_variables(
                    x_0, y_0, x_100, y_100, Un_0, Up_0, Q, Q_n, Q_p, param
                )
            )


class _ElectrodeSOHMSMR(_BaseElectrodeSOH):
    """
    Model to calculate electrode-specific SOH using the MSMR formulation from
    :footcite:t:`Baker2018`. See :class:`_ElectrodeSOH` for more details.
    """

    def __init__(
        self,
        direction,
        param=None,
        solve_for=None,
        known_value="cyclable lithium capacity",
        options=None,
    ):
        pybamm.citations.register("Baker2018")
        super().__init__()

        param = param or pybamm.LithiumIonParameters(
            options or {"open-circuit potential": "MSMR"}
        )
        solve_for = solve_for or ["Un_0", "Un_100"]

        if known_value == "cell capacity" and solve_for != ["Un_0", "Un_100"]:
            raise ValueError(
                "If known_value is 'cell capacity', solve_for must be "
                "['Un_0', 'Un_100']"
            )

        # Define parameters and input parameters
        x_n = param.n.prim.x
        x_p = param.p.prim.x

        T = param.T_ref
        V_max = param.ocp_soc_100
        V_min = param.ocp_soc_0
        Q_n = pybamm.InputParameter("Q_n")
        Q_p = pybamm.InputParameter("Q_p")

        if known_value == "cyclable lithium capacity":
            Q_Li = pybamm.InputParameter("Q_Li")
        elif known_value == "cell capacity":
            Q = pybamm.InputParameter("Q")
        else:
            raise ValueError(
                "Known value must be cell capacity or cyclable lithium capacity"
            )

        # Define variables for 0% state of charge
        # TODO: thermal effects (include dU/dT)
        if "Un_0" in solve_for:
            Un_0 = pybamm.Variable("Un(x_0)")
            Up_0 = V_min + Un_0
            x_0 = x_n(Un_0, T)
            y_0 = x_p(Up_0, T)

        # Define variables for 100% state of charge
        # TODO: thermal effects (include dU/dT)
        if "Un_100" in solve_for:
            Un_100 = pybamm.Variable("Un(x_100)")
            Up_100 = V_max + Un_100
            x_100 = x_n(Un_100, T)
            y_100 = x_p(Up_100, T)
        else:
            Un_100 = pybamm.InputParameter("Un(x_100)")
            Up_100 = pybamm.InputParameter("Up(y_100)")
            x_100 = x_n(Un_100, T)
            y_100 = x_p(Up_100, T)

        # Define equations for 100% state of charge
        if "Un_100" in solve_for:
            if known_value == "cyclable lithium capacity":
                Un_100_eqn = Q_Li - y_100 * Q_p - x_100 * Q_n
            elif known_value == "cell capacity":
                Un_100_eqn = x_100 - x_0 - Q / Q_n
                Q_Li = y_100 * Q_p + x_100 * Q_n
            self.algebraic[Un_100] = Un_100_eqn
            self.initial_conditions[Un_100] = pybamm.Scalar(0)  # better ic?

        # These variables are defined in all cases
        self.variables = self.get_100_soc_variables(
            x_100, y_100, Un_100, Up_100, Q_Li, Q_n, Q_p, param
        )

        # Define equation for 0% state of charge
        if "Un_0" in solve_for:
            if known_value == "cyclable lithium capacity":
                Q = Q_n * (x_100 - x_0)
            self.algebraic[Un_0] = y_100 - y_0 + Q / Q_p
            self.initial_conditions[Un_0] = pybamm.Scalar(1)  # better ic?

            # These variables are only defined if x_0 is solved for
            self.variables.update(
                self.get_0_soc_variables(
                    x_0, y_0, x_100, y_100, Un_0, Up_0, Q, Q_n, Q_p, param
                )
            )


class ElectrodeSOHSolver:
    """
    Class used to check if the electrode SOH model is feasible, and solve it if it is.

    Parameters
    ----------
    parameter_values : :class:`pybamm.ParameterValues.Parameters`
        The parameters of the simulation
    direction : str, optional
        Not used; the solving methods take their own ``direction``.
    param : :class:`pybamm.LithiumIonParameters`, optional
        Specific instance of the symbolic lithium-ion parameter class. If not provided,
        the default set of symbolic lithium-ion parameters will be used.
    known_value : str, optional
        The known value needed to complete the electrode SOH model.
        Can be "cyclable lithium capacity" (default) or "cell capacity".
    options : dict-like, optional
        A dictionary of options to be passed to the model, see
        :class:`pybamm.BatteryModelOptions`.
    """

    def __init__(
        self,
        parameter_values,
        direction=None,
        param=None,
        known_value="cyclable lithium capacity",
        options=None,
    ):
        self.parameter_values = parameter_values
        self.param = param or pybamm.LithiumIonParameters(options)
        if known_value not in ["cell capacity", "cyclable lithium capacity"]:
            raise ValueError(
                "Known value must be cell capacity or cyclable lithium capacity"
            )
        self.known_value = known_value
        self.options = options or pybamm.BatteryModelOptions({})

        self.lims_ocp = self._get_lims_ocp()
        self.OCV_function = None
        self._get_electrode_soh_sims_full = lru_cache()(
            self.__get_electrode_soh_sims_full
        )
        self._get_electrode_soh_sims_split = lru_cache()(
            self.__get_electrode_soh_sims_split
        )
        self._get_energy_ocv_function = lru_cache()(self.__get_energy_ocv_function)
        self._get_initial_soc_model = lru_cache()(self.__get_initial_soc_model)
        self._var_evaluators = {}
        self._last_ics = {}

    @property
    def variable_names(self) -> list[str]:
        """Names of the variables returned by :meth:`solve`."""
        names = list(self._get_electrode_soh_sims_full(None).model.variables)
        if self.options["open-circuit potential"] != "MSMR":
            names.append("Maximum theoretical energy [W.h]")
        return names

    def __getstate__(self):
        """
        Return dictionary of picklable items
        """
        result = self.__dict__.copy()
        result["_get_electrode_soh_sims_full"] = None  # Exclude LRU cache
        result["_get_electrode_soh_sims_split"] = None  # Exclude LRU cache
        result["_get_energy_ocv_function"] = None  # Exclude LRU cache
        result["_get_initial_soc_model"] = None  # Exclude LRU cache
        result.pop("_var_evaluators", None)
        result.pop("_last_ics", None)
        return result

    def __setstate__(self, state):
        """
        Unpickle, restoring unpicklable relationships
        """
        self.__dict__ = state
        self._get_electrode_soh_sims_full = lru_cache()(
            self.__get_electrode_soh_sims_full
        )
        self._get_electrode_soh_sims_split = lru_cache()(
            self.__get_electrode_soh_sims_split
        )
        self._get_energy_ocv_function = lru_cache()(self.__get_energy_ocv_function)
        self._get_initial_soc_model = lru_cache()(self.__get_initial_soc_model)
        self._var_evaluators = {}
        self._last_ics = {}

    def _get_lims_ocp(self):
        """
        Stoichiometry limits ``(x0_min, x100_max, y100_min, y0_max)`` set by the
        range of tabulated OCP data, each read from the OCP branch the eSOH model
        evaluates that limit on.
        """

        def data_range(electrode, soc_state):
            if self.options["open-circuit potential"] == "MSMR":
                return 0, 1
            branch = _equilibrium_branch(soc_state, electrode, self.options)
            branch = f"{branch} " if branch else ""
            ocp = self.parameter_values[
                f"{electrode.capitalize()} electrode {branch}OCP [V]"
            ]
            if not isinstance(ocp, tuple):
                return 0, 1
            sto = ocp[1][0]
            return max(np.min(sto), 0), min(np.max(sto), 1)

        x0_min = data_range("negative", "0")[0] + 1e-6
        x100_max = data_range("negative", "100")[1] - 1e-6
        y100_min = data_range("positive", "100")[0] + 1e-6
        y0_max = data_range("positive", "0")[1] - 1e-6
        return (x0_min, x100_max, y100_min, y0_max)

    def __get_electrode_soh_sims_full(self, direction):
        if self.options["open-circuit potential"] == "MSMR":
            full_model = _ElectrodeSOHMSMR(
                direction,
                param=self.param,
                known_value=self.known_value,
                options=self.options,
            )
        else:
            full_model = _ElectrodeSOH(
                direction,
                param=self.param,
                known_value=self.known_value,
                options=self.options,
            )
        return pybamm.Simulation(full_model, parameter_values=self.parameter_values)

    def __get_electrode_soh_sims_split(self, direction):
        if self.options["open-circuit potential"] == "MSMR":
            x100_model = _ElectrodeSOHMSMR(
                direction,
                param=self.param,
                solve_for=["Un_100"],
                known_value=self.known_value,
                options=self.options,
            )
            x0_model = _ElectrodeSOHMSMR(
                direction,
                param=self.param,
                solve_for=["Un_0"],
                known_value=self.known_value,
                options=self.options,
            )
        else:
            x100_model = _ElectrodeSOH(
                direction,
                param=self.param,
                solve_for=["x_100"],
                known_value=self.known_value,
                options=self.options,
            )
            x0_model = _ElectrodeSOH(
                direction,
                param=self.param,
                solve_for=["x_0"],
                known_value=self.known_value,
                options=self.options,
            )
        x100_sim = pybamm.Simulation(x100_model, parameter_values=self.parameter_values)
        x0_sim = pybamm.Simulation(x0_model, parameter_values=self.parameter_values)
        return [x100_sim, x0_sim]

    def solve(self, inputs, direction=None):
        ics = self._set_up_solve(inputs, direction)
        try:
            sol_dict = self._solve_full(inputs, ics, direction)
        except pybamm.SolverError:
            # A known cell capacity couples the two SOC endpoints.
            if self.known_value == "cell capacity":
                self._check_esoh_feasible(inputs)
                raise
            try:
                sol_dict = self._solve_split(inputs, ics, direction)
            except pybamm.SolverError:
                # check if the error is due to the simulation not being feasible
                self._check_esoh_feasible(inputs)
                # if that didn't raise an error, raise the original error instead
                raise

        # Calculate theoretical energy
        # TODO: energy calc for MSMR
        if self.options["open-circuit potential"] != "MSMR":
            energy_inputs = {**sol_dict, **inputs}
            energy = self.theoretical_energy_integral(energy_inputs)
            sol_dict.update({"Maximum theoretical energy [W.h]": energy})

        return sol_dict

    def _evaluate_all_variables(self, sol):
        """Evaluate every scalar model variable of ``sol`` in one CasADi call."""
        model = sol.all_models[0]
        ys = sol.all_ys[0]
        if (
            len(sol.all_models) != 1
            or len(sol.all_ts[0]) != 1
            or not isinstance(ys, np.ndarray)
            or ys.ndim != 2
        ):
            return {key: sol[key].data[0] for key in model.variables}

        inputs = sol.all_inputs[0]
        cache_key = (
            id(model),
            ys.shape[0],
            tuple((k, v.size) for k, v in inputs.items()),
        )
        entry = self._var_evaluators.get(cache_key)
        if entry is None or entry[0] is not model:
            keys = list(model.variables.keys())
            vars_pybamm = [model.get_processed_variable_or_event(k) for k in keys]
            if any(v.size != 1 for v in vars_pybamm):
                entry = (model, None, None)
            else:
                batched_fn = sol._process_casadi_vars(
                    vars_pybamm, inputs, ys.shape, name="esoh_vars", stack=True
                )
                entry = (model, keys, batched_fn)
            self._var_evaluators[cache_key] = entry

        _, keys, batched_fn = entry
        if batched_fn is None:
            return {key: sol[key].data[0] for key in model.variables}

        vals = np.asarray(
            batched_fn(sol.all_ts[0], ys, sol.all_inputs_stacked[0]), dtype=np.float64
        ).ravel()
        return dict(zip(keys, vals, strict=True))

    def _set_up_solve(self, inputs, direction):
        # Try with full sim
        sim = self._get_electrode_soh_sims_full(direction)
        if sim.solution is not None:
            cached_ics = self._last_ics.get(direction)
            if cached_ics is not None:
                return dict(cached_ics)
            if self.options["open-circuit potential"] == "MSMR":
                Un_100_sol = sim.solution["Un(x_100)"].data
                Un_0_sol = sim.solution["Un(x_0)"].data
                Up_100_sol = sim.solution["Up(y_100)"].data
                Up_0_sol = sim.solution["Up(y_0)"].data
                return {
                    "Un(x_100)": Un_100_sol,
                    "Un(x_0)": Un_0_sol,
                    "Up(y_100)": Up_100_sol,
                    "Up(y_0)": Up_0_sol,
                }
            else:
                x100_sol = sim.solution["x_100"].data
                x0_sol = sim.solution["x_0"].data
                y100_sol = sim.solution["y_100"].data
                y0_sol = sim.solution["y_0"].data
                return {
                    "x_100": x100_sol,
                    "x_0": x0_sol,
                    "y_100": y100_sol,
                    "y_0": y0_sol,
                }

        # Try with split sims
        if self.known_value == "cyclable lithium capacity":
            x100_sim, x0_sim = self._get_electrode_soh_sims_split(direction)
            if x100_sim.solution is not None and x0_sim.solution is not None:
                if self.options["open-circuit potential"] == "MSMR":
                    Un_100_sol = x100_sim.solution["Un_100"].data
                    Un_0_sol = x0_sim.solution["Un_0"].data
                    Up_100_sol = x100_sim.solution["Up_100"].data
                    Up_0_sol = x0_sim.solution["Up_0"].data
                    return {
                        "Un(x_100)": Un_100_sol,
                        "Un(x_0)": Un_0_sol,
                        "Up(y_100)": Up_100_sol,
                        "Up(y_0)": Up_0_sol,
                    }
                else:
                    x100_sol = x100_sim.solution["x_100"].data
                    x0_sol = x0_sim.solution["x_0"].data
                    y100_sol = x100_sim.solution["y_100"].data
                    y0_sol = x0_sim.solution["y_0"].data
                    return {
                        "x_100": x100_sol,
                        "x_0": x0_sol,
                        "y_100": y100_sol,
                        "y_0": y0_sol,
                    }

        # Fall back to initial conditions calculated from limits
        x0_min, x100_max, y100_min, y0_max = self._get_lims(inputs)
        if self.known_value == "cyclable lithium capacity":
            # trial and error suggests theses are good values
            x100_init = np.minimum(x100_max, 0.8)
            x0_init = np.maximum(x0_min, 0.2)
            y100_init = np.maximum(y100_min, 0.2)
            y0_init = np.minimum(y0_max, 0.8)
        elif self.known_value == "cell capacity":
            # Use stoich limits based on cell capacity and
            # electrode capacities
            Q = inputs["Q"]
            Q_n = inputs["Q_n"]
            Q_p = inputs["Q_p"]
            x0_min = np.maximum(x0_min, 0.1)
            x100_max = np.minimum(x100_max, 0.9)
            y100_min = np.maximum(y100_min, 0.1)
            y0_max = np.minimum(y0_max, 0.9)
            x100_init = np.minimum(x0_min + Q / Q_n, 0.9)
            x0_init = np.maximum(x100_max - Q / Q_n, 0.1)
            y100_init = np.maximum(y0_max - Q / Q_p, 0.1)
            y0_init = np.minimum(y100_min + Q / Q_p, 0.9)
        if self.options["open-circuit potential"] == "MSMR":
            msmr_pot_model = _get_msmr_potential_model(
                self.parameter_values, self.param
            )
            solver = get_esoh_default_solver()
            sol0 = solver.solve(
                msmr_pot_model, inputs={**inputs, "x": x0_init, "y": y0_init}
            )
            sol100 = solver.solve(
                msmr_pot_model, inputs={**inputs, "x": x100_init, "y": y100_init}
            )
            return {
                "Un(x_100)": sol100["Un"].data,
                "Un(x_0)": sol0["Un"].data,
                "Up(y_100)": sol100["Up"].data,
                "Up(y_0)": sol0["Up"].data,
            }
        else:
            return {
                "x_100": x100_init,
                "x_0": x0_init,
                "y_100": y100_init,
                "y_0": y0_init,
            }

    def _check_solution(self, sol):
        """Return evaluated variables if the stoichiometries are physical."""
        # OCPs extrapolate, so an infeasible problem can have a root outside [0, 1]
        sol_dict = self._evaluate_all_variables(sol)
        _check_stoichiometry_limits(
            {name: sol_dict[name] for name in ("x_0", "x_100", "y_0", "y_100")}
        )
        return sol_dict

    def _solve_full(self, inputs, ics, direction):
        sim = self._get_electrode_soh_sims_full(direction)
        sim.build()
        sim.built_model.set_initial_conditions_from(ics, inputs=inputs)
        sol = sim.solve([0], inputs=inputs)
        sol_dict = self._check_solution(sol)
        ic_keys = (
            ("Un(x_100)", "Un(x_0)", "Up(y_100)", "Up(y_0)")
            if self.options["open-circuit potential"] == "MSMR"
            else ("x_100", "x_0", "y_100", "y_0")
        )
        self._last_ics[direction] = {k: np.array([sol_dict[k]]) for k in ic_keys}
        return sol_dict

    def _solve_split(self, inputs, ics, direction):
        # Copy, so the 100% SOC solution is not left in the caller's inputs
        inputs = {**inputs}
        x100_sim, x0_sim = self._get_electrode_soh_sims_split(direction)
        x100_sim.build()
        x100_sim.built_model.set_initial_conditions_from(ics, inputs=inputs)
        x100_sol = x100_sim.solve([0], inputs=inputs)
        if self.options["open-circuit potential"] == "MSMR":
            inputs["Un(x_100)"] = x100_sol["Un(x_100)"].data[0]
            inputs["Up(y_100)"] = x100_sol["Up(y_100)"].data[0]
        else:
            inputs["x_100"] = x100_sol["x_100"].data[0]
            inputs["y_100"] = x100_sol["y_100"].data[0]
        x0_sim.build()
        x0_sim.built_model.set_initial_conditions_from(ics, inputs=inputs)
        sol = x0_sim.solve([0], inputs=inputs)
        return self._check_solution(sol)

    def _get_lims(self, inputs):
        """
        Get stoichiometry limits based on Q_Li, Q_n, and Q_p
        """
        Q_p = np.asarray(inputs["Q_p"]).item()
        Q_n = np.asarray(inputs["Q_n"]).item()

        x0_min, x100_max, y100_min, y0_max = self.lims_ocp

        if self.known_value == "cyclable lithium capacity":
            Q_Li = np.asarray(inputs["Q_Li"]).item()
            Q_Li_min = Q_n * x0_min + Q_p * y100_min
            Q_Li_max = Q_n * x100_max + Q_p * y0_max
            if not Q_Li_min <= Q_Li <= Q_Li_max:
                raise ValueError(
                    f"Q_Li={Q_Li:.4f} Ah is outside the range of possible values "
                    f"[{Q_Li_min:.4f}, {Q_Li_max:.4f}]."
                )

            # Update (tighten) stoich limits based on total lithium content and
            # electrode capacities
            x100_max_from_y100_min = (Q_Li - y100_min * Q_p) / Q_n
            x0_min_from_y0_max = (Q_Li - y0_max * Q_p) / Q_n
            y100_min_from_x100_max = (Q_Li - x100_max * Q_n) / Q_p
            y0_max_from_x0_min = (Q_Li - x0_min * Q_n) / Q_p

            x100_max = min(x100_max_from_y100_min, x100_max)
            x0_min = max(x0_min_from_y0_max, x0_min)
            y100_min = max(y100_min_from_x100_max, y100_min)
            y0_max = min(y0_max_from_x0_min, y0_max)
        elif self.known_value == "cell capacity":
            Q = np.asarray(inputs["Q"]).item()
            Q_max = min(Q_n * (x100_max - x0_min), Q_p * (y0_max - y100_min))
            if Q > Q_max:
                raise ValueError(
                    f"Q={Q:.4f} Ah is larger than the maximum possible capacity "
                    f"Q_max={Q_max:.4f} Ah."
                )

        # Check stoich limits are between 0 and 1
        if not (0 < x0_min < x100_max < 1 and 0 < y100_min < y0_max < 1):
            raise ValueError(
                "'0 < x0_min < x100_max < 1' is False for "
                f"x0_min={x0_min:.4f} and x100_max={x100_max:.4f} "
                "or '0 < y100_min < y0_max < 1' is False for "
                f"y100_min={y100_min:.4f} and y0_max={y0_max:.4f}"
            )  # pragma: no cover

        return (x0_min, x100_max, y100_min, y0_max)

    def _check_esoh_feasible(self, inputs):
        """
        Check that the electrode SOH calculation is feasible, based on voltage limits
        """
        x0_min, x100_max, y100_min, y0_max = self._get_lims(inputs)

        # Parameterize the OCP functions
        self.V_max, self.V_min = (
            np.asarray(self.parameter_values.evaluate(ocv, inputs=inputs)).item()
            for ocv in (self.param.ocp_soc_100, self.param.ocp_soc_0)
        )
        if self.OCV_function is None:
            if self.options["open-circuit potential"] == "MSMR":
                # will solve for potentials at the sto limits, so no need
                # to store a function
                self.OCV_function = "MSMR"
            else:
                T = self.parameter_values["Reference temperature [K]"]
                x = pybamm.InputParameter("x")
                y = pybamm.InputParameter("y")
                self.OCV_function = {
                    soc_state: self.parameter_values.process_symbol(
                        self.param.p.prim.U(
                            y,
                            T,
                            _equilibrium_branch(soc_state, "positive", self.options),
                        )
                        - self.param.n.prim.U(
                            x,
                            T,
                            _equilibrium_branch(soc_state, "negative", self.options),
                        )
                    )
                    for soc_state in ["0", "100"]
                }

        # Evaluate OCP function
        if self.options["open-circuit potential"] == "MSMR":
            msmr_pot_model = _get_msmr_potential_model(
                self.parameter_values, self.param
            )
            solver = get_esoh_default_solver(tol=1e-4)
            sol0 = solver.solve(
                msmr_pot_model, inputs={**inputs, "x": x0_min, "y": y0_max}
            )
            sol100 = solver.solve(
                msmr_pot_model, inputs={**inputs, "x": x100_max, "y": y100_min}
            )
            Up0 = sol0["Up"].data[0]
            Un0 = sol0["Un"].data[0]
            Up100 = sol100["Up"].data[0]
            Un100 = sol100["Un"].data[0]
            V_lower_bound = float(Up0 - Un0)
            V_upper_bound = float(Up100 - Un100)
        else:
            # address numpy 1.25 deprecation warning: array should have ndim=0
            # before conversion
            all_inputs = {**inputs, "x": x0_min, "y": y0_max}
            V_lower_bound = float(
                self.OCV_function["0"].evaluate(inputs=all_inputs).item()
            )
            all_inputs.update({"x": x100_max, "y": y100_min})
            V_upper_bound = float(
                self.OCV_function["100"].evaluate(inputs=all_inputs).item()
            )

        # Check that the min and max achievable voltages span wider than the desired
        # voltage range
        if V_lower_bound > self.V_min:
            raise (
                ValueError(
                    f"The lower bound of the voltage, {V_lower_bound:.4f}V, "
                    f"is greater than the target minimum voltage, {self.V_min:.4f}V. "
                    f"Stoichiometry limits are x:[{x0_min:.4f}, {x100_max:.4f}], "
                    f"y:[{y100_min:.4f}, {y0_max:.4f}]."
                )
            )
        if V_upper_bound < self.V_max:
            raise (
                ValueError(
                    f"The upper bound of the voltage, {V_upper_bound:.4f}V, "
                    f"is less than the target maximum voltage, {self.V_max:.4f}V. "
                    f"Stoichiometry limits are x:[{x0_min:.4f}, {x100_max:.4f}], "
                    f"y:[{y100_min:.4f}, {y0_max:.4f}]."
                )
            )

    def get_initial_stoichiometries(
        self, initial_value, direction=None, tol=1e-6, inputs=None
    ):
        """
        Calculate initial stoichiometries to start off the simulation at a particular
        state of charge, given voltage limits, open-circuit potentials, etc defined by
        parameter_values

        Parameters
        ----------
        initial_value : float
            Target initial value.
            If integer, interpreted as SOC, must be between 0 and 1.
            If string e.g. "4 V", interpreted as voltage,
            must be between V_min and V_max.
        direction : str, optional
            The OCV branch to use in the electrode SOH model. Can be "charge" or
            "discharge".
        tol : float, optional
            The tolerance for the solver used to compute the initial stoichiometries.
            A lower value results in higher precision but may increase computation time.
            Default is 1e-6.
        inputs : dict, optional
            A dictionary of input parameters passed to the model.

        Returns
        -------
        x, y
            The initial stoichiometries that give the desired initial state of charge
        """
        details = self._solve_initial_stoichiometries(
            initial_value, direction=direction, tol=tol, inputs=inputs
        )
        return details["x"], details["y"]

    def _solve_initial_stoichiometries(
        self, initial_value, direction=None, tol=1e-6, inputs=None
    ):
        """
        Solve for the initial stoichiometries, keeping the intermediate values.

        Parameters
        ----------
        initial_value : float or str
            Target initial SOC, or voltage as a string ending in "V".
        direction : str, optional
            The OCV branch to use. Can be "charge" or "discharge".
        tol : float, optional
            The tolerance for the initial SOC solve. Default is 1e-6.
        inputs : dict, optional
            A dictionary of input parameters passed to the model.

        Returns
        -------
        dict
            The electrode SOH solution, extended with the initial SOC ("soc"), the
            initial stoichiometries ("x", "y") and, for MSMR voltage
            initialisation, the electrode potentials at that SOC ("Un(soc)",
            "Up(soc)").
        """
        parameter_values = self.parameter_values
        details = self._solve_min_max(inputs)
        limits = tuple(details[k] for k in ["x_0", "x_100", "y_100", "y_0"])

        if isinstance(initial_value, str) and initial_value.endswith("V"):
            V_init = float(initial_value[:-1])
            V_min = parameter_values.evaluate(self.param.ocp_soc_0, inputs=inputs)
            V_max = parameter_values.evaluate(self.param.ocp_soc_100, inputs=inputs)

            if not V_min - tol <= V_init <= V_max + tol:
                warnings.warn(
                    message=f"Initial voltage {V_init}V is outside the voltage limits "
                    f"({V_min}, {V_max})",
                    category=UserWarning,
                    stacklevel=2,
                )

            soc_model, solver = self._get_initial_soc_model(direction, tol)
            soc_inputs = {k: details[k] for k in ["x_0", "x_100", "y_100", "y_0"]}
            soc_solution = solver.solve(
                soc_model,
                [0],
                inputs={**(inputs or {}), **soc_inputs, "V_init": V_init},
            )
            details.update(
                {name: soc_solution[name].data[0] for name in soc_model.variables}
            )
            initial_soc = details["soc"]
        elif isinstance(initial_value, int | float):
            initial_soc = initial_value
            if initial_soc > 1:
                warnings.warn(
                    message=f"Initial SoC {initial_soc} is greater than 1",
                    category=UserWarning,
                    stacklevel=2,
                )
            elif initial_soc < 0:
                warnings.warn(
                    message=f"Initial SoC {initial_soc} is less than 0",
                    category=UserWarning,
                    stacklevel=2,
                )

        else:
            raise ValueError(
                "Invalid initial value. Expected a float (for SoC, "
                "1.0 for 100%) or a string ending in 'V' (for voltage), got "
                f"{initial_value!r} of type {type(initial_value).__name__}"
            )

        x, y = _soc_stoichiometries(initial_soc, *limits)
        details.update({"soc": initial_soc, "x": x, "y": y})
        return details

    def __get_initial_soc_model(self, direction, tol):
        """
        Processed model for the SOC at which the open-circuit voltage is the input
        "V_init", with the stoichiometry limits as inputs so that it can be reused,
        and the solver for it.
        """
        param = self.param
        limits = tuple(
            pybamm.InputParameter(name) for name in ["x_0", "x_100", "y_100", "y_0"]
        )
        V_init = pybamm.InputParameter("V_init")
        V_min = param.ocp_soc_0
        V_max = param.ocp_soc_100
        soc_model = pybamm.BaseModel()
        soc = pybamm.Variable("soc")
        soc_model.algebraic = _initial_soc_equations(
            soc, limits, V_init, param, self.options, direction
        )
        # initial guess for soc linearly interpolates between 0 and 1
        # based on V linearly interpolating between V_max and V_min
        guesses = {
            "soc": (V_init - V_min) / (V_max - V_min),
            "Un(soc)": 0,
            "Up(soc)": V_max,
        }
        soc_model.initial_conditions = {
            var: guesses[var.name] for var in soc_model.algebraic
        }
        soc_model.variables = {var.name: var for var in soc_model.algebraic}
        self.parameter_values.process_model(soc_model)
        return soc_model, pybamm.AlgebraicSolver(tol=tol)

    def _solve_min_max(self, inputs=None):
        """
        Solve the electrode SOH model at the capacities given by the parameters.

        Parameters
        ----------
        inputs : dict, optional
            A dictionary of input parameters passed to the model.

        Returns
        -------
        dict
            The electrode SOH solution, keyed by variable name.
        """
        inputs = inputs or {}
        parameter_values = self.parameter_values

        Q_n = parameter_values.evaluate(self.param.n.Q_init, inputs=inputs)
        Q_p = parameter_values.evaluate(self.param.p.Q_init, inputs=inputs)

        if self.known_value == "cyclable lithium capacity":
            Q_Li = parameter_values.evaluate(
                self.param.Q_Li_particles_init, inputs=inputs
            )
            all_inputs = {**inputs, "Q_n": Q_n, "Q_p": Q_p, "Q_Li": Q_Li}
        else:
            Q = parameter_values.evaluate(self.param.Q, inputs=inputs)
            all_inputs = {**inputs, "Q_n": Q_n, "Q_p": Q_p, "Q": Q}
        return self.solve(all_inputs)

    def get_min_max_stoichiometries(self, inputs=None):
        """
        Calculate min/max stoichiometries
        given voltage limits, open-circuit potentials, etc defined by parameter_values

        Parameters
        ----------
        inputs : dict, optional
            A dictionary of input parameters passed to the model.

        Returns
        -------
        x_0, x_100, y_100, y_0
            The min/max stoichiometries
        """
        sol = self._solve_min_max(inputs)
        return [sol["x_0"], sol["x_100"], sol["y_100"], sol["y_0"]]

    def get_initial_ocps(self, initial_value, direction=None, tol=1e-6, inputs=None):
        """
        Calculate initial open-circuit potentials to start off the simulation at a
        particular state of charge, given voltage limits, open-circuit potentials, etc
        defined by parameter_values

        Parameters
        ----------
        initial_value : float
            Target initial value.
            If integer, interpreted as SOC, must be between 0 and 1.
            If string e.g. "4 V", interpreted as voltage,
            must be between V_min and V_max.
        direction : str, optional
            The OCV branch to use in the electrode SOH model. Can be "charge" or
            "discharge".
        tol: float, optional
            Tolerance for the solver used in calculating initial stoichiometries.
        inputs : dict, optional
            A dictionary of input parameters passed to the model.

        Returns
        -------
        Un, Up
            The initial open-circuit potentials at the desired initial state of charge
        """
        details = self._solve_initial_ocps(
            initial_value, direction=direction, tol=tol, inputs=inputs
        )
        return details["Un"], details["Up"]

    def _solve_initial_ocps(self, initial_value, direction=None, tol=1e-6, inputs=None):
        """
        Solve for the initial open-circuit potentials, keeping the intermediate values.

        Parameters
        ----------
        initial_value : float or str
            Target initial SOC, or voltage as a string ending in "V".
        direction : str, optional
            The OCV branch to use. Can be "charge" or "discharge".
        tol : float, optional
            The tolerance for the initial SOC solve. Default is 1e-6.
        inputs : dict, optional
            A dictionary of input parameters passed to the model.

        Returns
        -------
        dict
            The values returned by :meth:`_solve_initial_stoichiometries`, extended
            with the initial open-circuit potentials ("Un", "Up").
        """
        inputs = inputs or {}
        parameter_values = self.parameter_values
        details = self._solve_initial_stoichiometries(
            initial_value, tol=tol, inputs=inputs, direction=direction
        )
        x, y = details["x"], details["y"]
        if self.options["open-circuit potential"] == "MSMR":
            msmr_pot_model = _get_msmr_potential_model(
                self.parameter_values, self.param
            )
            sol = pybamm.AlgebraicSolver().solve(
                msmr_pot_model, inputs={**inputs, "x": x, "y": y}
            )
            Un = sol["Un"].data[0]
            Up = sol["Up"].data[0]
        else:
            T_init = parameter_values["Initial temperature [K]"]
            # x and y are inputs so that the processed expressions are reused
            ocp_inputs = {**(inputs or {}), "x": x, "y": y}
            Un = parameter_values.evaluate(
                get_initial_ocp(
                    self.param.n.prim,
                    pybamm.InputParameter("x"),
                    T_init,
                    direction,
                    "negative",
                    self.options,
                ),
                inputs=ocp_inputs,
            )
            Up = parameter_values.evaluate(
                get_initial_ocp(
                    self.param.p.prim,
                    pybamm.InputParameter("y"),
                    T_init,
                    direction,
                    "positive",
                    self.options,
                ),
                inputs=ocp_inputs,
            )
        details.update({"Un": Un, "Up": Up})
        return details

    def get_min_max_ocps(self, inputs=None):
        """
        Calculate min/max open-circuit potentials
        given voltage limits, open-circuit potentials, etc defined by parameter_values

        Parameters
        ----------
        inputs : dict, optional
            A dictionary of input parameters passed to the model.

        Returns
        -------
        Un_0, Un_100, Up_100, Up_0
            The min/max ocps
        """
        sol = self._solve_min_max(inputs)
        return [sol["Un(x_0)"], sol["Un(x_100)"], sol["Up(y_100)"], sol["Up(y_0)"]]

    def __get_energy_ocv_function(self, points, direction):
        """
        Processed OCV expression over `points` stoichiometries, which are inputs "x"
        and "y" rather than literals so that the expression can be reused.
        """
        T = self.param.T_amb_av(0)
        x = pybamm.InputParameter("x", expected_size=points)
        y = pybamm.InputParameter("y", expected_size=points)
        pos = get_lithiation_delithiation(direction, "positive", self.options)
        neg = get_lithiation_delithiation(direction, "negative", self.options)
        return self.parameter_values.process_symbol(
            self.param.p.prim.U(y, T, pos) - self.param.n.prim.U(x, T, neg)
        )

    def theoretical_energy_integral(self, inputs, points=1000, direction="discharge"):
        """
        Integrate the open-circuit voltage over the capacity between two pairs of
        stoichiometries.

        Parameters
        ----------
        inputs : dict
            The stoichiometries at the start ("x_100", "y_100") and end ("x_0",
            "y_0") of the integral, the positive electrode capacity ("Q_p") and any
            other input parameters.
        points : int, optional
            The number of points at which to evaluate the voltage. Default is 1000.
        direction : str, optional
            The OCV branch to use. Default is "discharge".

        Returns
        -------
        E
            The energy in Wh
        """
        x_0 = inputs["x_0"]
        y_0 = inputs["y_0"]
        x_100 = inputs["x_100"]
        y_100 = inputs["y_100"]
        Q_p = inputs["Q_p"]
        x_vals = np.linspace(x_100, x_0, num=points)
        y_vals = np.linspace(y_100, y_0, num=points)
        # Calculate OCV at each stoichiometry
        Vs = (
            self._get_energy_ocv_function(points, direction)
            .evaluate(inputs={**inputs, "x": x_vals, "y": y_vals})
            .flatten()
        )
        # Calculate dQ
        Q = Q_p * (y_0 - y_100)
        dQ = Q / (points - 1)
        # Integrate and convert to W-h
        E = np.trapezoid(Vs, dx=dQ)
        return E


def get_initial_stoichiometries(
    initial_value,
    parameter_values,
    direction=None,
    param=None,
    known_value="cyclable lithium capacity",
    options=None,
    tol=1e-6,
    inputs=None,
    esoh_solver=None,
):
    """
    Calculate initial stoichiometries to start off the simulation at a particular
    state of charge, given voltage limits, open-circuit potentials, etc defined by
    parameter_values

    Parameters
    ----------
    initial_value : float
        Target initial value.
        If integer, interpreted as SOC, must be between 0 and 1.
        If string e.g. "4 V", interpreted as voltage, must be between V_min and V_max.
    parameter_values : :class:`pybamm.ParameterValues`
        The parameter values class that will be used for the simulation. Required for
        calculating appropriate initial stoichiometries.
    direction : str, optional
        The OCV branch to use in the electrode SOH model. Can be "charge" or
        "discharge".
    param : :class:`pybamm.LithiumIonParameters`, optional
        The symbolic parameter set to use for the simulation.
        If not provided, the default parameter set will be used.
    known_value : str, optional
        The known value needed to complete the electrode SOH model.
        Can be "cyclable lithium capacity" (default) or "cell capacity".
    options : dict-like, optional
        A dictionary of options to be passed to the model, see
        :class:`pybamm.BatteryModelOptions`.
    tol : float, optional
        The tolerance for the solver used to compute the initial stoichiometries.
        Default is 1e-6.
    inputs : dict, optional
        A dictionary of input parameters passed to the model.
    esoh_solver : :class:`ElectrodeSOHSolver`, optional
        A pre-built solver to reuse. If not provided, a new one is created.

    Returns
    -------
    x, y
        The initial stoichiometries that give the desired initial state of charge
    """
    if esoh_solver is None:
        esoh_solver = ElectrodeSOHSolver(
            parameter_values,
            param=param,
            known_value=known_value,
            options=options,
        )
    return esoh_solver.get_initial_stoichiometries(
        initial_value, tol=tol, inputs=inputs, direction=direction
    )


def get_min_max_stoichiometries(
    parameter_values,
    direction=None,
    param=None,
    known_value="cyclable lithium capacity",
    options=None,
    inputs=None,
):
    """
    Calculate min/max stoichiometries
    given voltage limits, open-circuit potentials, etc defined by parameter_values

    Parameters
    ----------
    parameter_values : :class:`pybamm.ParameterValues`
        The parameter values class that will be used for the simulation. Required for
        calculating appropriate initial stoichiometries.
    direction : str, optional
        The OCV branch to use in the electrode SOH model. Can be "charge" or
        "discharge".
    param : :class:`pybamm.LithiumIonParameters`, optional
        The symbolic parameter set to use for the simulation.
        If not provided, the default parameter set will be used.
    known_value : str, optional
        The known value needed to complete the electrode SOH model.
        Can be "cyclable lithium capacity" (default) or "cell capacity".
    options : dict-like, optional
        A dictionary of options to be passed to the model, see
        :class:`pybamm.BatteryModelOptions`.
    inputs : dict, optional
        A dictionary of input parameters passed to the model.

    Returns
    -------
    x_0, x_100, y_100, y_0
        The min/max stoichiometries
    """
    esoh_solver = ElectrodeSOHSolver(
        parameter_values,
        param=param,
        known_value=known_value,
        options=options,
    )
    return esoh_solver.get_min_max_stoichiometries(inputs=inputs)


def get_initial_ocps(
    initial_value,
    parameter_values,
    param=None,
    direction=None,
    known_value="cyclable lithium capacity",
    options=None,
    tol=1e-6,
    inputs=None,
    esoh_solver=None,
):
    """
    Calculate initial open-circuit potentials to start off the simulation at a
    particular state of charge, given voltage limits, open-circuit potentials, etc
    defined by parameter_values

    Parameters
    ----------
    initial_value : float
        Target initial value.
        If integer, interpreted as SOC, must be between 0 and 1.
        If string e.g. "4 V", interpreted as voltage, must be between V_min and V_max.
    parameter_values : :class:`pybamm.ParameterValues`
        The parameter values class that will be used for the simulation. Required for
        calculating appropriate initial stoichiometries.
    direction : str, optional
        The OCV branch to use in the electrode SOH model. Can be "charge" or
        "discharge".
    param : :class:`pybamm.LithiumIonParameters`, optional
        The symbolic parameter set to use for the simulation.
        If not provided, the default parameter set will be used.
    known_value : str, optional
        The known value needed to complete the electrode SOH model.
        Can be "cyclable lithium capacity" (default) or "cell capacity".
    options : dict-like, optional
        A dictionary of options to be passed to the model, see
        :class:`pybamm.BatteryModelOptions`.
    tol: float, optional
        Tolerance for the solver used in calculating initial open-circuit potentials.
    inputs : dict, optional
        A dictionary of input parameters passed to the model.
    esoh_solver : :class:`ElectrodeSOHSolver`, optional
        A pre-built solver to reuse. If not provided, a new one is created.

    Returns
    -------
    Un, Up
        The initial electrode OCPs that give the desired initial state of charge
    """
    if esoh_solver is None:
        esoh_solver = ElectrodeSOHSolver(
            parameter_values,
            param=param,
            known_value=known_value,
            options=options,
        )
    return esoh_solver.get_initial_ocps(
        initial_value, direction=direction, tol=tol, inputs=inputs
    )


def get_min_max_ocps(
    parameter_values,
    direction=None,
    param=None,
    known_value="cyclable lithium capacity",
    options=None,
    inputs=None,
):
    """
    Calculate min/max open-circuit potentials
    given voltage limits, open-circuit potentials, etc defined by parameter_values

    Parameters
    ----------
    parameter_values : :class:`pybamm.ParameterValues`
        The parameter values class that will be used for the simulation. Required for
        calculating appropriate initial open-circuit potentials.
    direction : str, optional
        The OCV branch to use in the electrode SOH model. Can be "charge" or
        "discharge".
    param : :class:`pybamm.LithiumIonParameters`, optional
        The symbolic parameter set to use for the simulation.
        If not provided, the default parameter set will be used.
    known_value : str, optional
        The known value needed to complete the electrode SOH model.
        Can be "cyclable lithium capacity" (default) or "cell capacity".
    options : dict-like, optional
        A dictionary of options to be passed to the model, see
        :class:`pybamm.BatteryModelOptions`.

    Returns
    -------
    Un_0, Un_100, Up_100, Up_0
        The min/max OCPs
    """
    esoh_solver = ElectrodeSOHSolver(
        parameter_values,
        param=param,
        known_value=known_value,
        options=options,
    )
    return esoh_solver.get_min_max_ocps(inputs=inputs)


def theoretical_energy_integral(parameter_values, param, inputs, points=100):
    """
    Calculate maximum energy possible from a cell given OCV, initial soc, and final soc
    given voltage limits, open-circuit potentials, etc defined by parameter_values

    Parameters
    ----------
    parameter_values : :class:`pybamm.ParameterValues`
        The parameter values class that will be used for the simulation.
    param : :class:`pybamm.LithiumIonParameters`, optional
        Specific instance of the symbolic lithium-ion parameter class. If not provided,
        the default set of symbolic lithium-ion parameters will be used.
    inputs : dict, optional
        A dictionary of input parameters passed to the model.
    points : int
        The number of points at which to calculate voltage.
    Returns
    -------
    E
        The total energy of the cell in Wh
    """
    esoh_solver = ElectrodeSOHSolver(parameter_values, param=param)
    return esoh_solver.theoretical_energy_integral(inputs, points=points)


def calculate_theoretical_energy(
    parameter_values, initial_soc=1.0, final_soc=0.0, points=100, tol=1e-6, inputs=None
):
    """
    Calculate maximum energy possible from a cell given OCV, initial soc, and final soc
    given voltage limits, open-circuit potentials, etc defined by parameter_values

    Parameters
    ----------
    parameter_values : :class:`pybamm.ParameterValues`
        The parameter values class that will be used for the simulation.
    initial_soc : float
        The soc at begining of discharge, default 1.0
    final_soc : float
        The soc at end of discharge, default 0.0
    points : int
        The number of points at which to calculate voltage.
    tol: float
        Tolerance for the solver used in calculating initial and final stoichiometries.
    Returns
    -------
    E
        The total energy of the cell in Wh
    """
    esoh_solver = ElectrodeSOHSolver(parameter_values)
    x_100, y_100 = esoh_solver.get_initial_stoichiometries(
        initial_soc, direction="discharge", tol=tol
    )
    x_0, y_0 = esoh_solver.get_initial_stoichiometries(
        final_soc, direction="discharge", tol=tol
    )
    Q_p = parameter_values.evaluate(esoh_solver.param.p.prim.Q_init, inputs=inputs)
    return esoh_solver.theoretical_energy_integral(
        {"x_100": x_100, "x_0": x_0, "y_100": y_100, "y_0": y_0, "Q_p": Q_p},
        points=points,
    )


def _soc_stoichiometries(soc, x_0, x_100, y_100, y_0):
    """Stoichiometries at an SOC, between those at 0% and 100% SOC."""
    return x_0 + soc * (x_100 - x_0), y_0 - soc * (y_0 - y_100)


def _initial_soc_equations(soc, limits, V_init, param, options, direction):
    """
    Equations for the SOC at which the open-circuit voltage is ``V_init``.

    Parameters
    ----------
    soc : :class:`pybamm.Variable`
        The SOC.
    limits : tuple
        The stoichiometry limits x_0, x_100, y_100 and y_0.
    V_init : float
        The open-circuit voltage [V].
    param : :class:`pybamm.LithiumIonParameters`
        The symbolic parameter set.
    options : dict-like
        Model options.
    direction : str or None
        The OCV branch to use. Can be "charge" or "discharge".

    Returns
    -------
    dict
        The residual of each unknown: the SOC and, for MSMR, the electrode
        potentials "Un(soc)" and "Up(soc)".
    """
    x, y = _soc_stoichiometries(soc, *limits)
    T_init = param.T_init
    if options.get("open-circuit potential") == "MSMR":
        Un = pybamm.Variable("Un(soc)")
        Up = pybamm.Variable("Up(soc)")
        return {
            Un: x - param.n.prim.x(Un, T_init),
            Up: y - param.p.prim.x(Up, T_init),
            soc: Up - Un - V_init,
        }
    return {
        soc: get_initial_ocp(param.p.prim, y, T_init, direction, "positive", options)
        - get_initial_ocp(param.n.prim, x, T_init, direction, "negative", options)
        - V_init
    }


def _msmr_potential_equations(Un, Up, x, y, param):
    """Equations for the MSMR electrode potentials at stoichiometries x and y."""
    T = param.T_ref
    return {Un: param.n.prim.x(Un, T) - x, Up: param.p.prim.x(Up, T) - y}


def _get_msmr_potential_model(parameter_values, param):
    V_max = param.ocp_soc_100
    V_min = param.ocp_soc_0
    model = pybamm.BaseModel()
    Un = pybamm.Variable("Un")
    Up = pybamm.Variable("Up")
    x = pybamm.InputParameter("x")
    y = pybamm.InputParameter("y")
    model.algebraic = _msmr_potential_equations(Un, Up, x, y, param)
    model.initial_conditions = {
        Un: 1 - x,
        Up: V_max * (1 - y) + V_min * y,
    }
    model.variables = {
        "Un": Un,
        "Up": Up,
    }
    parameter_values.process_model(model)
    return model


def get_esoh_default_solver(tol: float = 1e-6) -> pybamm.CompositeSolver:
    return pybamm.CompositeSolver(
        [
            pybamm.NonlinearSolver(atol=tol, rtol=0, step_tol=0, max_backtracks=100),
            pybamm.AlgebraicSolver(tol=tol),
            pybamm.AlgebraicSolver(method="lsq", tol=tol),
            pybamm.AlgebraicSolver(method="minimize", tol=tol),
        ]
    )
