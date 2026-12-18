#
# A model to calculate electrode-specific SOH, adapted for composite electrodes
#
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

import pybamm

from .electrode_soh import _ElectrodeSOH, get_esoh_default_solver
from .util import (
    _check_stoichiometry_limits,
    _default_initial_hysteresis_states,
    check_if_composite,
    get_equilibrium_direction,
    get_initial_ocp,
    get_lithiation_delithiation,
)


def _get_primary_only_options(
    options: dict | pybamm.BatteryModelOptions | None,
) -> dict | None:
    """
    Create options dict with only primary phase OCP settings.

    When composite options have tuple OCP settings like
    (("single", "hysteresis"), "single"), the non-composite model needs only the
    primary (first) element for each electrode to avoid incorrectly detecting
    hysteresis from the secondary phase.

    Parameters
    ----------
    options : dict or pybamm.BatteryModelOptions or None
        Model options that may contain composite OCP settings.

    Returns
    -------
    dict or None
        Options dict with primary-only OCP settings, or None if input is None.

    Examples
    --------
    >>> opts = _get_primary_only_options(
    ...     {
    ...         "particle phases": ("2", "1"),
    ...         "surface form": "algebraic",
    ...         "open-circuit potential": (("single", "current sigmoid"), "single"),
    ...     }
    ... )
    >>> opts["open-circuit potential"]
    ('single', 'single')
    """
    if options is None:
        return None

    if not isinstance(options, pybamm.BatteryModelOptions):
        options = pybamm.BatteryModelOptions(options)

    options_dict = dict(options)

    ocp_option = options_dict.get("open-circuit potential")
    if ocp_option is None:
        return options_dict

    if isinstance(ocp_option, str):
        return options_dict

    if isinstance(ocp_option, tuple) and len(ocp_option) == 2:
        neg_ocp, pos_ocp = ocp_option

        if isinstance(neg_ocp, tuple):
            neg_ocp = neg_ocp[0]

        if isinstance(pos_ocp, tuple):
            pos_ocp = pos_ocp[0]

        options_dict["open-circuit potential"] = (neg_ocp, pos_ocp)

    return options_dict


def _get_stoich_variables(options):
    """Create stoichiometry variables for composite electrodes."""
    variables = {
        "x_100_1": pybamm.Variable("x_100_1", bounds=(0, 1)),
        "y_100_1": pybamm.Variable("y_100_1", bounds=(0, 1)),
        "x_0_1": pybamm.Variable("x_0_1", bounds=(0, 1)),
        "y_0_1": pybamm.Variable("y_0_1", bounds=(0, 1)),
        "x_init_1": pybamm.Variable("x_init_1", bounds=(0, 1)),
        "y_init_1": pybamm.Variable("y_init_1", bounds=(0, 1)),
    }
    is_positive_composite = check_if_composite(options, "positive")
    is_negative_composite = check_if_composite(options, "negative")
    if is_positive_composite:
        variables["y_100_2"] = pybamm.Variable("y_100_2", bounds=(0, 1))
        variables["y_0_2"] = pybamm.Variable("y_0_2", bounds=(0, 1))
        variables["y_init_2"] = pybamm.Variable("y_init_2", bounds=(0, 1))
    if is_negative_composite:
        variables["x_100_2"] = pybamm.Variable("x_100_2", bounds=(0, 1))
        variables["x_0_2"] = pybamm.Variable("x_0_2", bounds=(0, 1))
        variables["x_init_2"] = pybamm.Variable("x_init_2", bounds=(0, 1))
    return variables


def _get_initial_conditions(options, soc_init):
    """Get initial conditions for stoichiometry variables."""
    variables = _get_stoich_variables(options)
    ics = {}
    # Avoid exact boundary values for better numerical stability
    eps = 0.01
    for name, var in variables.items():
        if "100" in name and "x" in name:
            ics[var] = 0.85
        elif ("0" in name and "x" in name) or ("100" in name and "y" in name):
            ics[var] = 0.15
        elif "0" in name and "y" in name:
            ics[var] = 0.85
        elif "init" in name and "x" in name:
            ics[var] = pybamm.maximum(eps, pybamm.minimum(1 - eps, soc_init))
        elif "init" in name and "y" in name:
            ics[var] = pybamm.maximum(eps, pybamm.minimum(1 - eps, 1 - soc_init))
    return ics


def _get_direction(electrode):
    """Get direction multiplier for electrode capacity calculations."""
    if electrode == "positive":
        return pybamm.Scalar(-1)
    else:
        return pybamm.Scalar(1)


def _get_prefix(electrode):
    """Get stoichiometry variable prefix for electrode ('x' or 'y')."""
    if electrode == "positive":
        return "y"
    else:
        return "x"


def _get_electrode_capacity_equation(options, electrode):
    """
    Build equation for electrode capacity in composite electrodes.

    Returns Q = sum_i Q_i * (stoich_100_i - stoich_0_i) for all phases.
    """
    prefix = _get_prefix(electrode)
    e = electrode[0]
    i_am_composite = check_if_composite(options, electrode)
    stoich_variables = _get_stoich_variables(options)
    direction = _get_direction(electrode)
    Q_1 = pybamm.InputParameter(f"Q_{e}_1")
    Q = (
        direction
        * (stoich_variables[f"{prefix}_100_1"] - stoich_variables[f"{prefix}_0_1"])
        * Q_1
    )
    if i_am_composite:
        Q_2 = pybamm.InputParameter(f"Q_{e}_2")
        Q += (
            direction
            * (stoich_variables[f"{prefix}_100_2"] - stoich_variables[f"{prefix}_0_2"])
            * Q_2
        )
    return Q


def _get_cyclable_lithium_equation(options, soc="100"):
    """
    Build equation for total cyclable lithium in composite electrodes.

    Returns Q_Li = sum_i (Q_n_i * x_i + Q_p_i * y_i) for all phases at given SOC.
    """
    x_soc_1 = pybamm.Variable(f"x_{soc}_1", bounds=(0, 1))
    y_soc_1 = pybamm.Variable(f"y_{soc}_1", bounds=(0, 1))
    Q_n_1 = pybamm.InputParameter("Q_n_1")
    Q_p_1 = pybamm.InputParameter("Q_p_1")
    lithium_primary_phases = Q_n_1 * x_soc_1 + Q_p_1 * y_soc_1
    lithium_secondary_phases = 0.0
    is_positive_composite = check_if_composite(options, "positive")
    is_negative_composite = check_if_composite(options, "negative")
    if is_positive_composite:
        Q_p_2 = pybamm.InputParameter("Q_p_2")
        y_soc_2 = pybamm.Variable(f"y_{soc}_2", bounds=(0, 1))
        lithium_secondary_phases += Q_p_2 * y_soc_2
    if is_negative_composite:
        Q_n_2 = pybamm.InputParameter("Q_n_2")
        x_soc_2 = pybamm.Variable(f"x_{soc}_2", bounds=(0, 1))
        lithium_secondary_phases += Q_n_2 * x_soc_2
    return lithium_primary_phases + lithium_secondary_phases


def _solve_secondary_stoichiometry(
    primary_stoich: float,
    parameter_values: pybamm.ParameterValues,
    param: pybamm.LithiumIonParameters,
    electrode: str,
    direction: str | None,
    options: dict | None,
    T: float,
    tol: float = 1e-6,
) -> float:
    """
    Solve U_prim(z_1) = U_sec(z_2) to get z_2 given z_1.

    Parameters
    ----------
    primary_stoich : float
        The primary phase stoichiometry (x_1 or y_1)
    parameter_values : pybamm.ParameterValues
        The parameter values
    param : pybamm.LithiumIonParameters
        The parameter object
    electrode : str
        "negative" or "positive"
    direction : str
        "charge" or "discharge"
    options : dict or None
        Model options
    T : float
        Temperature
    tol : float
        Solver tolerance

    Returns
    -------
    float
        The secondary phase stoichiometry (x_2 or y_2)
    """
    model = pybamm.BaseModel()
    z_2 = pybamm.Variable("z_2", bounds=(0, 1))
    z_1 = pybamm.InputParameter("z_1")

    domain_param = param.n if electrode == "negative" else param.p
    U_prim = get_initial_ocp(
        domain_param.prim, z_1, T, direction, electrode, options, "primary"
    )
    U_sec = get_initial_ocp(
        domain_param.sec, z_2, T, direction, electrode, options, "secondary"
    )

    model.algebraic[z_2] = U_prim - U_sec
    model.initial_conditions[z_2] = primary_stoich
    model.variables["z_2"] = z_2

    sim = pybamm.Simulation(
        model, parameter_values=parameter_values, solver=get_esoh_default_solver(tol)
    )
    sol = sim.solve([0], inputs={"z_1": primary_stoich})
    return sol["z_2"].data[0]


def _parse_initial_value(initial_value: float | str) -> tuple[str, float]:
    """
    Parse an initial SOC or voltage, and warn if an SOC is outside [0, 1].

    Parameters
    ----------
    initial_value : float or str
        Initial SOC as a float, or initial voltage as a string ending in 'V'.

    Returns
    -------
    tuple
        The initialization method ("SOC" or "voltage") and the initial SOC or
        voltage [V].

    Raises
    ------
    ValueError
        If ``initial_value`` is neither a float nor a string ending in 'V', or is not
        finite.
    """
    if isinstance(initial_value, str) and initial_value.endswith("V"):
        method, value = "voltage", float(initial_value[:-1])
    elif isinstance(initial_value, float):
        method, value = "SOC", initial_value
    else:
        raise ValueError(
            "Invalid initial value. Expected a float (for SoC, 1.0 for 100%) or a "
            "string ending in 'V' (for voltage), got "
            f"{initial_value!r} of type {type(initial_value).__name__}"
        )
    if not np.isfinite(value):
        raise ValueError(
            f"Invalid initial value. Expected a finite value, got {initial_value!r}"
        )
    if method == "SOC" and not 0 <= value <= 1:
        side = "greater than 1" if value > 1 else "less than 0"
        warnings.warn(
            f"Initial SoC {value} is {side}",
            UserWarning,
            stacklevel=pybamm.util.user_stacklevel(),
        )
    return method, value


class ElectrodeSOHComposite(pybamm.BaseModel):
    """Model to calculate electrode-specific SOH for a cell with composite electrodes,
    adapted from :footcite:t:`Mohtat2019`. This model is mainly for internal use, to
    calculate summary variables in a simulation.

    Subscript 1 indicates primary phase and subscript 2 indicates secondary phase.

    The model calculates stoichiometries at three states:

    - 100% SOC (x_100, y_100): Limit state reached via charging
    - 0% SOC (x_0, y_0): Limit state reached via discharging
    - Initial SOC (x_init, y_init): Dynamic state, uses specified direction

    Stoichiometry limits (_100 and _0 variables) are evaluated in a
    temperature-independent manner (at the reference temperature, ignoring entropy
    effects), so that the SOC range is not temperature-dependent. In the presence of
    a hysteresis model, equilibration in the charging direction is assumed for 100%
    SOC (charging OCP branch for each material), and equilibration in the discharging
    direction is assumed for 0% SOC (discharging OCP branch for each material). The
    initial stoichiometries (_init variables) use the specified direction to account
    for hysteresis during charge/discharge.

    Parameters
    ----------
    options : dict
        Model options including particle phases and OCP settings
    direction : str, optional
        "charge" or "discharge" - only affects initial stoichiometry calculation
    name : str, optional
        Model name (default: "ElectrodeSOH model")
    initialization_method : str, optional
        "voltage" or "SOC" (default: "voltage")
    """

    def __init__(
        self,
        options,
        direction=None,
        name="ElectrodeSOH model",
        initialization_method="voltage",
    ):
        pybamm.citations.register("Mohtat2019")
        super().__init__(name)
        param = pybamm.LithiumIonParameters(options)

        Q_Li = pybamm.InputParameter("Q_Li")
        is_negative_composite = check_if_composite(options, "negative")
        is_positive_composite = check_if_composite(options, "positive")
        variables = _get_stoich_variables(options)
        x_100_1 = variables["x_100_1"]
        y_100_1 = variables["y_100_1"]
        x_0_1 = variables["x_0_1"]
        y_0_1 = variables["y_0_1"]
        V_max = param.ocp_soc_100
        V_min = param.ocp_soc_0
        if is_negative_composite:
            x_100_2 = variables["x_100_2"]
            x_0_2 = variables["x_0_2"]
            self.algebraic[x_100_2] = param.n.sec.U(
                x_100_2,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("100", "negative", options, "secondary"),
                    "negative",
                    options,
                    phase="secondary",
                ),
            ) - param.n.prim.U(
                x_100_1,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("100", "negative", options, "primary"),
                    "negative",
                    options,
                    phase="primary",
                ),
            )
            self.algebraic[x_0_2] = param.n.sec.U(
                x_0_2,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("0", "negative", options, "secondary"),
                    "negative",
                    options,
                    phase="secondary",
                ),
            ) - param.n.prim.U(
                x_0_1,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("0", "negative", options, "primary"),
                    "negative",
                    options,
                    phase="primary",
                ),
            )
        if is_positive_composite:
            y_100_2 = variables["y_100_2"]
            y_0_2 = variables["y_0_2"]
            self.algebraic[y_100_2] = param.p.sec.U(
                y_100_2,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("100", "positive", options, "secondary"),
                    "positive",
                    options,
                    phase="secondary",
                ),
            ) - param.p.prim.U(
                y_100_1,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("100", "positive", options, "primary"),
                    "positive",
                    options,
                    phase="primary",
                ),
            )
            self.algebraic[y_0_2] = param.p.prim.U(
                y_0_1,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("0", "positive", options, "primary"),
                    "positive",
                    options,
                    phase="primary",
                ),
            ) - param.p.sec.U(
                y_0_2,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("0", "positive", options, "secondary"),
                    "positive",
                    options,
                    phase="secondary",
                ),
            )
        self.algebraic[x_100_1] = (
            param.p.prim.U(
                y_100_1,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("100", "positive", options, "primary"),
                    "positive",
                    options,
                    phase="primary",
                ),
            )
            - param.n.prim.U(
                x_100_1,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("100", "negative", options, "primary"),
                    "negative",
                    options,
                    phase="primary",
                ),
            )
            - V_max
        )
        self.algebraic[x_0_1] = (
            param.p.prim.U(
                y_0_1,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("0", "positive", options, "primary"),
                    "positive",
                    options,
                    phase="primary",
                ),
            )
            - param.n.prim.U(
                x_0_1,
                param.T_ref,
                get_lithiation_delithiation(
                    get_equilibrium_direction("0", "negative", options, "primary"),
                    "negative",
                    options,
                    phase="primary",
                ),
            )
            - V_min
        )
        self.algebraic[y_0_1] = _get_electrode_capacity_equation(
            options, "positive"
        ) - _get_electrode_capacity_equation(options, "negative")
        self.algebraic[y_100_1] = Q_Li - _get_cyclable_lithium_equation(options)

        x_init_1 = variables["x_init_1"]
        y_init_1 = variables["y_init_1"]
        if initialization_method == "voltage":
            V_init = pybamm.InputParameter("V_init")
            self.algebraic[x_init_1] = (
                get_initial_ocp(
                    param.p.prim,
                    y_init_1,
                    param.T_init,
                    direction,
                    "positive",
                    options,
                    "primary",
                )
                - get_initial_ocp(
                    param.n.prim,
                    x_init_1,
                    param.T_init,
                    direction,
                    "negative",
                    options,
                    "primary",
                )
                - V_init
            )
            self.algebraic[y_init_1] = (
                _get_cyclable_lithium_equation(options, "init") - Q_Li
            )
        elif initialization_method == "SOC":
            soc_init = pybamm.InputParameter("SOC_init")
            negative_soc = x_init_1 * pybamm.InputParameter("Q_n_1")
            if is_negative_composite:
                x_init_2 = variables["x_init_2"]
                negative_soc += x_init_2 * pybamm.InputParameter("Q_n_2")

            negative_0_soc = x_0_1 * pybamm.InputParameter("Q_n_1")
            if is_negative_composite:
                negative_0_soc += x_0_2 * pybamm.InputParameter("Q_n_2")

            negative_100_soc = x_100_1 * pybamm.InputParameter("Q_n_1")
            if is_negative_composite:
                negative_100_soc += x_100_2 * pybamm.InputParameter("Q_n_2")
            self.algebraic[x_init_1] = (
                (negative_soc - negative_0_soc) / (negative_100_soc - negative_0_soc)
            ) - soc_init
            self.algebraic[y_init_1] = (
                _get_cyclable_lithium_equation(options, "init") - Q_Li
            )
        else:
            raise ValueError("Invalid initialization method")

        # SOC 0 and 1 are defined at the reference temperature
        T = param.T_init if initialization_method == "voltage" else param.T_ref

        def U(phase_param, sto, electrode, phase):
            return get_initial_ocp(
                phase_param, sto, T, direction, electrode, options, phase
            )

        if is_positive_composite:
            y_init_2 = variables["y_init_2"]
            self.algebraic[y_init_2] = U(
                param.p.prim, y_init_1, "positive", "primary"
            ) - U(param.p.sec, y_init_2, "positive", "secondary")
        if is_negative_composite:
            x_init_2 = variables["x_init_2"]
            self.algebraic[x_init_2] = U(
                param.n.prim, x_init_1, "negative", "primary"
            ) - U(param.n.sec, x_init_2, "negative", "secondary")

        self.variables.update(variables)
        if initialization_method == "SOC":
            soc_init = pybamm.InputParameter("SOC_init")
        else:
            soc_init = (V_init - V_min) / (V_max - V_min)
        self.initial_conditions.update(_get_initial_conditions(options, soc_init))

    @property
    def default_solver(self):
        return get_esoh_default_solver()

    @staticmethod
    def solve(
        initial_value: float | str,
        parameter_values: pybamm.ParameterValues,
        direction: str | None = None,
        param: pybamm.LithiumIonParameters | None = None,
        options: dict | None = None,
        tol: float = 1e-6,
        inputs: dict | None = None,
        try_split_solve: bool = True,
        esoh_sim: pybamm.Simulation | None = None,
    ) -> dict[str, float]:
        """
        Solve the composite electrode SOH for all stoichiometries.

        Runs the full solve. If it fails and ``try_split_solve`` is True, the split
        solve (primary phases first, then secondary phases) gives initial conditions
        for a second full solve.

        Parameters
        ----------
        initial_value : float or str
            Target initial value. If float (0-1), interpreted as SOC.
            If string ending in 'V', interpreted as voltage.
        parameter_values : pybamm.ParameterValues
            Parameter values for the simulation. Unset initial hysteresis states
            default to 0.
        direction : str, optional
            "charge" or "discharge" for hysteresis direction (only affects
            initial stoichiometries, not equilibrium values)
        param : pybamm.LithiumIonParameters, optional
            Parameter object
        options : dict, optional
            Model options
        tol : float, optional
            Solver tolerance (default 1e-6)
        inputs : dict, optional
            Additional inputs
        try_split_solve : bool, optional
            Whether to retry a failed full solve from the split-solve result.
            Default is True.
        esoh_sim : :class:`pybamm.Simulation`, optional
            A pre-built simulation wrapping an :class:`ElectrodeSOHComposite` model
            to reuse for the first full solve. If not provided, a new one is created.

        Returns
        -------
        dict
            Dictionary of stoichiometry values

        Raises
        ------
        ValueError
            If ``initial_value`` is invalid, if the cyclable lithium or the voltage
            limits cannot be reached, or if the solve fails.
        """
        initial_state = _parse_initial_value(initial_value)
        param = param or pybamm.LithiumIonParameters(options)
        parameter_values = _default_initial_hysteresis_states(parameter_values, options)
        kwargs = {
            "direction": direction,
            "param": param,
            "options": options,
            "tol": tol,
            "inputs": inputs,
        }
        try:
            return ElectrodeSOHComposite._solve_full(
                initial_state, parameter_values, esoh_sim=esoh_sim, **kwargs
            )
        except (pybamm.SolverError, ValueError) as first_error:
            message = f"Failed to solve composite electrode SOH: {first_error}"
            cause = first_error
            if try_split_solve:
                try:
                    split_results = ElectrodeSOHComposite._solve_split(
                        initial_state, parameter_values, **kwargs
                    )
                except (pybamm.SolverError, ValueError) as split_error:
                    message = (
                        f"Failed to solve composite electrode SOH. "
                        f"Full solve error: {first_error}. "
                        f"Split solve error: {split_error}"
                    )
                    cause = split_error
                else:
                    # A fresh simulation, so the split-solve guess stays out of esoh_sim
                    try:
                        return ElectrodeSOHComposite._solve_full(
                            initial_state,
                            parameter_values,
                            initial_conditions=split_results,
                            **kwargs,
                        )
                    except (pybamm.SolverError, ValueError) as retry_error:
                        message = (
                            f"Failed to solve composite electrode SOH. "
                            f"Initial full solve error: {first_error}. "
                            f"Retry with split solve initial conditions also "
                            f"failed: {retry_error}"
                        )
                        cause = retry_error
            ElectrodeSOHComposite._check_esoh_feasible(
                parameter_values, param, options, inputs
            )
            raise ValueError(message) from cause

    @staticmethod
    def _check_esoh_feasible(
        parameter_values: pybamm.ParameterValues,
        param: pybamm.LithiumIonParameters,
        options: dict | None,
        inputs: dict | None,
    ) -> None:
        """
        Check that the cyclable lithium and the voltage limits can be reached with
        every phase stoichiometry in [0, 1].

        Parameters
        ----------
        parameter_values : pybamm.ParameterValues
            Parameter values for the simulation
        param : pybamm.LithiumIonParameters
            Parameter object
        options : dict or None
            Model options
        inputs : dict or None
            Additional inputs

        Raises
        ------
        ValueError
            If the cyclable lithium is outside the range the electrodes can hold, or
            a voltage limit is outside the range the open-circuit potentials span.
        """
        inputs = inputs or {}

        def evaluate(symbol):
            return np.asarray(parameter_values.evaluate(symbol, inputs=inputs)).item()

        phase_params = {
            electrode: [domain_param.prim, domain_param.sec]
            if check_if_composite(options, electrode)
            else [domain_param.prim]
            for electrode, domain_param in [
                ("negative", param.n),
                ("positive", param.p),
            ]
        }
        Q_n, Q_p = (
            sum(evaluate(phase_param.Q_init) for phase_param in phase_params[electrode])
            for electrode in ["negative", "positive"]
        )
        Q_Li = evaluate(param.Q_Li_particles_init)
        if not 0 <= Q_Li <= Q_n + Q_p:
            raise ValueError(
                f"Q_Li={Q_Li:.4f} Ah is outside the range of possible values "
                f"[0.0000, {Q_n + Q_p:.4f}]."
            )

        def ocps(electrode, sto, soc):
            return [
                evaluate(
                    phase_param.U(
                        pybamm.Scalar(sto),
                        param.T_ref,
                        get_lithiation_delithiation(
                            get_equilibrium_direction(
                                soc, electrode, options, phase_param.phase
                            ),
                            electrode,
                            options,
                            phase=phase_param.phase,
                        ),
                    )
                )
                for phase_param in phase_params[electrode]
            ]

        # Phases of an electrode share a potential and OCPs fall with stoichiometry,
        # so the potential is bounded by each phase's OCP at the mean stoichiometry
        lithium_n = min(Q_n, Q_Li)
        x, y = lithium_n / Q_n, (Q_Li - lithium_n) / Q_p
        V_upper_bound = min(
            max(ocps("positive", y, "100")), min(ocps("positive", 0, "100"))
        ) - max(min(ocps("negative", x, "100")), max(ocps("negative", 1, "100")))
        lithium_n = max(0, Q_Li - Q_p)
        x, y = lithium_n / Q_n, (Q_Li - lithium_n) / Q_p
        V_lower_bound = max(
            min(ocps("positive", y, "0")), max(ocps("positive", 1, "0"))
        ) - min(max(ocps("negative", x, "0")), min(ocps("negative", 0, "0")))
        V_max = evaluate(param.ocp_soc_100)
        V_min = evaluate(param.ocp_soc_0)
        if V_upper_bound < V_max:
            raise ValueError(
                f"The upper bound of the voltage, {V_upper_bound:.4f}V, "
                f"is less than the target maximum voltage, {V_max:.4f}V."
            )
        if V_lower_bound > V_min:
            raise ValueError(
                f"The lower bound of the voltage, {V_lower_bound:.4f}V, "
                f"is greater than the target minimum voltage, {V_min:.4f}V."
            )

    @staticmethod
    def solve_split(
        initial_value: float | str,
        parameter_values: pybamm.ParameterValues,
        direction: str | None = None,
        param: pybamm.LithiumIonParameters | None = None,
        options: dict | None = None,
        tol: float = 1e-6,
        inputs: dict | None = None,
    ) -> dict[str, float]:
        """
        Split solve for the composite electrode SOH, without a full solve.

        .. deprecated:: 27.1
            Use :meth:`ElectrodeSOHComposite.solve` instead. ``solve_split`` will be
            removed in 27.3.
        """
        warnings.warn(
            "ElectrodeSOHComposite.solve_split is deprecated and will be removed "
            "in 27.3. Use ElectrodeSOHComposite.solve instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return ElectrodeSOHComposite._solve_split(
            _parse_initial_value(initial_value),
            parameter_values,
            direction=direction,
            param=param,
            options=options,
            tol=tol,
            inputs=inputs,
        )

    @staticmethod
    def solve_full(
        initial_value: float | str,
        parameter_values: pybamm.ParameterValues,
        direction: str | None = None,
        param: pybamm.LithiumIonParameters | None = None,
        options: dict | None = None,
        tol: float = 1e-6,
        inputs: dict | None = None,
        initial_conditions: dict[str, float] | None = None,
        esoh_sim: pybamm.Simulation | None = None,
    ) -> dict[str, float]:
        """
        Full solve for the composite electrode SOH, without the split-solve retry.

        .. deprecated:: 27.1
            Use :meth:`ElectrodeSOHComposite.solve` instead. ``solve_full`` will be
            removed in 27.3.
        """
        warnings.warn(
            "ElectrodeSOHComposite.solve_full is deprecated and will be removed "
            "in 27.3. Use ElectrodeSOHComposite.solve instead, which retries a "
            "failed solve from the split-solve result.",
            DeprecationWarning,
            stacklevel=2,
        )
        return ElectrodeSOHComposite._solve_full(
            _parse_initial_value(initial_value),
            parameter_values,
            direction=direction,
            param=param,
            options=options,
            tol=tol,
            inputs=inputs,
            initial_conditions=initial_conditions,
            esoh_sim=esoh_sim,
        )

    @staticmethod
    def _solve_split(
        initial_state: tuple[str, float],
        parameter_values: pybamm.ParameterValues,
        direction: str | None = None,
        param: pybamm.LithiumIonParameters | None = None,
        options: dict | None = None,
        tol: float = 1e-6,
        inputs: dict | None = None,
    ) -> dict[str, float]:
        """
        Split solve approach for composite electrode SOH.

        Solves the primary phases with the non-composite model, then
        U_prim(z_1) = U_sec(z_2) for the secondary phases.

        The equilibrium stoichiometries (x_100, x_0, y_100, y_0) are calculated
        using direction=None (equilibrium branch). Only initial stoichiometries
        (x_init, y_init) use the specified direction to account for hysteresis during
        charge/discharge.

        Parameters
        ----------
        initial_state : tuple
            Result of :func:`_parse_initial_value`
        parameter_values : pybamm.ParameterValues
            Parameter values for the simulation
        direction : str, optional
            "charge" or "discharge" for hysteresis direction (only affects
            initial stoichiometries, not equilibrium values)
        param : pybamm.LithiumIonParameters, optional
            Parameter object
        options : dict, optional
            Model options
        tol : float, optional
            Solver tolerance (default 1e-6)
        inputs : dict, optional
            Additional inputs

        Returns
        -------
        dict
            Dictionary of stoichiometry values
        """
        inputs = inputs or {}
        param = param or pybamm.LithiumIonParameters(options)

        is_positive_composite = check_if_composite(options, "positive")
        is_negative_composite = check_if_composite(options, "negative")

        Q_n_1 = parameter_values.evaluate(param.n.prim.Q_init, inputs=inputs)
        Q_p_1 = parameter_values.evaluate(param.p.prim.Q_init, inputs=inputs)
        Qs = {"Q_n_1": Q_n_1, "Q_p_1": Q_p_1}
        if is_positive_composite:
            Q_p_2 = parameter_values.evaluate(param.p.sec.Q_init, inputs=inputs)
            Qs["Q_p_2"] = Q_p_2
        if is_negative_composite:
            Q_n_2 = parameter_values.evaluate(param.n.sec.Q_init, inputs=inputs)
            Qs["Q_n_2"] = Q_n_2

        Q_Li = parameter_values.evaluate(param.Q_Li_particles_init, inputs=inputs)

        initialization_method, value = initial_state

        Q_n_total = Q_n_1 + (Qs.get("Q_n_2", 0))
        Q_p_total = Q_p_1 + (Qs.get("Q_p_2", 0))

        primary_options = _get_primary_only_options(options)
        # _ElectrodeSOH uses get_equilibrium_direction internally for the equilibrium
        # stoichiometries (x_0, x_100, y_0, y_100), consistent with the full solve
        primary_model = _ElectrodeSOH(
            direction=direction,
            param=param,
            solve_for=["x_0", "x_100"],
            known_value="cyclable lithium capacity",
            options=primary_options,
        )

        primary_inputs = {**inputs, "Q_n": Q_n_total, "Q_p": Q_p_total, "Q_Li": Q_Li}
        primary_sim = pybamm.Simulation(
            primary_model,
            parameter_values=parameter_values,
            solver=get_esoh_default_solver(tol),
        )

        primary_sol = primary_sim.solve([0], inputs=primary_inputs)
        x_100_1 = primary_sol["x_100"].data[0]
        x_0_1 = primary_sol["x_0"].data[0]
        y_100_1 = primary_sol["y_100"].data[0]
        y_0_1 = primary_sol["y_0"].data[0]

        T_ref = parameter_values["Reference temperature [K]"]
        result = {
            "x_100_1": x_100_1,
            "x_0_1": x_0_1,
            "y_100_1": y_100_1,
            "y_0_1": y_0_1,
        }
        _check_stoichiometry_limits(result)

        if is_negative_composite:
            result["x_100_2"] = _solve_secondary_stoichiometry(
                x_100_1,
                parameter_values,
                param,
                "negative",
                "charge",  # 100% SOC is reached via charging
                options,
                T_ref,
                tol,
            )
            result["x_0_2"] = _solve_secondary_stoichiometry(
                x_0_1,
                parameter_values,
                param,
                "negative",
                "discharge",  # 0% SOC is reached via discharging
                options,
                T_ref,
                tol,
            )

        if is_positive_composite:
            result["y_100_2"] = _solve_secondary_stoichiometry(
                y_100_1,
                parameter_values,
                param,
                "positive",
                "charge",  # 100% SOC is reached via charging
                options,
                T_ref,
                tol,
            )
            result["y_0_2"] = _solve_secondary_stoichiometry(
                y_0_1,
                parameter_values,
                param,
                "positive",
                "discharge",  # 0% SOC is reached via discharging
                options,
                T_ref,
                tol,
            )

        if initialization_method == "voltage":
            T_init = parameter_values["Initial temperature [K]"]
            soc_model = pybamm.BaseModel()
            x_init = pybamm.Variable("x_init", bounds=(0, 1))
            y_init = y_0_1 + (x_init - x_0_1) / (x_100_1 - x_0_1) * (y_100_1 - y_0_1)
            Up = get_initial_ocp(
                param.p.prim, y_init, T_init, direction, "positive", options, "primary"
            )
            Un = get_initial_ocp(
                param.n.prim, x_init, T_init, direction, "negative", options, "primary"
            )
            soc_model.algebraic[x_init] = Up - Un - value
            soc_model.initial_conditions[x_init] = (x_0_1 + x_100_1) / 2
            soc_model.variables["x_init"] = x_init
            soc_model.variables["y_init"] = y_init
            soc_sim = pybamm.Simulation(
                soc_model,
                parameter_values=parameter_values,
                solver=get_esoh_default_solver(tol),
            )
            soc_sol = soc_sim.solve([0], inputs=inputs)
            x_init_1 = soc_sol["x_init"].data[0]
            y_init_1 = soc_sol["y_init"].data[0]
        else:  # SOC initialization
            x_init_1 = x_0_1 + value * (x_100_1 - x_0_1)
            y_init_1 = y_0_1 + value * (y_100_1 - y_0_1)

        result["x_init_1"] = x_init_1
        result["y_init_1"] = y_init_1
        _check_stoichiometry_limits(result)

        T_for_init = (
            parameter_values["Initial temperature [K]"]
            if initialization_method == "voltage"
            else T_ref
        )
        if is_negative_composite:
            result["x_init_2"] = _solve_secondary_stoichiometry(
                x_init_1,
                parameter_values,
                param,
                "negative",
                direction,
                options,
                T_for_init,
                tol,
            )
        if is_positive_composite:
            result["y_init_2"] = _solve_secondary_stoichiometry(
                y_init_1,
                parameter_values,
                param,
                "positive",
                direction,
                options,
                T_for_init,
                tol,
            )

        _check_stoichiometry_limits(result)
        return result

    @staticmethod
    def _solve_full(
        initial_state: tuple[str, float],
        parameter_values: pybamm.ParameterValues,
        direction: str | None = None,
        param: pybamm.LithiumIonParameters | None = None,
        options: dict | None = None,
        tol: float = 1e-6,
        inputs: dict | None = None,
        initial_conditions: dict[str, float] | None = None,
        esoh_sim: pybamm.Simulation | None = None,
    ) -> dict[str, float]:
        """
        Full solve approach: solve all stoichiometries simultaneously.

        Uses the full ElectrodeSOHComposite algebraic model to solve for all
        stoichiometries at once. The equilibrium stoichiometries (x_100, x_0,
        y_100, y_0) are calculated using direction=None (equilibrium branch).
        Only initial stoichiometries (x_init, y_init) use the specified direction to
        account for hysteresis.

        Parameters
        ----------
        initial_state : tuple
            Result of :func:`_parse_initial_value`
        parameter_values : pybamm.ParameterValues
            Parameter values for the simulation
        direction : str, optional
            "charge" or "discharge" for hysteresis direction (only affects
            initial stoichiometries, not equilibrium values)
        param : pybamm.LithiumIonParameters, optional
            Parameter object
        options : dict, optional
            Model options
        tol : float, optional
            Solver tolerance (default 1e-6)
        inputs : dict, optional
            Additional inputs
        initial_conditions : dict, optional
            Dictionary of initial conditions for variables (e.g., from split solve)
        esoh_sim : :class:`pybamm.Simulation`, optional
            A pre-built simulation wrapping an :class:`ElectrodeSOHComposite` model
            to reuse across calls. If not provided, a new one is created.

        Returns
        -------
        dict
            Dictionary of stoichiometry values
        """
        inputs = inputs or {}
        param = param or pybamm.LithiumIonParameters(options)

        is_positive_composite = check_if_composite(options, "positive")
        is_negative_composite = check_if_composite(options, "negative")

        Q_n_1 = parameter_values.evaluate(param.n.prim.Q_init, inputs=inputs)
        Q_p_1 = parameter_values.evaluate(param.p.prim.Q_init, inputs=inputs)
        Qs = {"Q_n_1": Q_n_1, "Q_p_1": Q_p_1}
        if is_positive_composite:
            Q_p_2 = parameter_values.evaluate(param.p.sec.Q_init, inputs=inputs)
            Qs["Q_p_2"] = Q_p_2
        if is_negative_composite:
            Q_n_2 = parameter_values.evaluate(param.n.sec.Q_init, inputs=inputs)
            Qs["Q_n_2"] = Q_n_2

        Q_Li = parameter_values.evaluate(param.Q_Li_particles_init, inputs=inputs)

        initialization_method, value = initial_state

        all_inputs = {**inputs, **Qs, "Q_Li": Q_Li}
        name = "V_init" if initialization_method == "voltage" else "SOC_init"
        all_inputs[name] = value

        if esoh_sim is None:
            model = ElectrodeSOHComposite(
                options, direction, initialization_method=initialization_method
            )
            esoh_sim = pybamm.Simulation(
                model,
                parameter_values=parameter_values,
                solver=get_esoh_default_solver(tol),
            )

        if initial_conditions is not None:
            esoh_sim.build()
            esoh_sim.built_model.set_initial_conditions_from(
                initial_conditions, inputs=all_inputs
            )
        sol = esoh_sim.solve([0], inputs=all_inputs)

        values = {var: sol[var].entries[0] for var in sol.all_models[0].variables}
        # OCPs extrapolate, so an infeasible problem can have a root outside [0, 1]
        _check_stoichiometry_limits(values)
        return values


def get_initial_stoichiometries_composite(
    initial_value: float | str,
    parameter_values: pybamm.ParameterValues,
    direction: str | None = None,
    param: pybamm.LithiumIonParameters | None = None,
    options: dict | None = None,
    tol: float = 1e-6,
    inputs: dict | None = None,
    known_value: str = "cyclable lithium capacity",
    try_split_solve: bool = True,
    esoh_sim: pybamm.Simulation | None = None,
    **kwargs: Any,
) -> dict[str, float]:
    """
    Get the stoichiometries for composite electrodes from parameter values.

    Calculates stoichiometries at three states:
    - 100% SOC (x_100, y_100): Equilibrium state (direction=None)
    - 0% SOC (x_0, y_0): Equilibrium state (direction=None)
    - Initial SOC (x_init, y_init): Dynamic state (uses specified direction)

    For electrode models with OCP hysteresis, the equilibrium stoichiometries use
    the charging OCP branch at 100% SOC and the discharging OCP branch at 0% SOC.
    For models without hysteresis there is only one OCP curve, so the direction
    does not affect the equilibrium stoichiometries.

    Parameters
    ----------
    initial_value : float or str
        Target initial value.
        If float between 0 and 1, interpreted as SOC.
        If string ending in 'V' (e.g., "4 V"), interpreted as voltage,
        must be between V_min and V_max.
    parameter_values : pybamm.ParameterValues
        Parameter values for the simulation
    direction : str, optional
        The OCV branch to use for initial stoichiometries. Can be "charge" or
        "discharge". Only affects x_init/y_init, not equilibrium values. If None,
        a hysteresis phase is on the OCP at its "Initial hysteresis state" (0 if
        unset).
    param : pybamm.LithiumIonParameters, optional
        Parameter object
    options : dict, optional
        Model options
    tol : float, optional
        The tolerance for the solver used to compute the initial stoichiometries.
        A lower value results in higher precision but may increase computation time.
        Default is 1e-6.
    inputs : dict, optional
        A dictionary of input parameters passed to the model.
    known_value : str, optional
        The known value needed to complete the electrode SOH model.
        Can be "cyclable lithium capacity".
    try_split_solve : bool, optional
        Whether to retry a failed full solve from the split-solve result. Default
        is True. See :meth:`ElectrodeSOHComposite.solve`.

    Returns
    -------
    dict
        Dictionary of stoichiometry values for all phases at 0%, 100%, and initial SOC
    """
    if known_value != "cyclable lithium capacity":
        raise ValueError(
            "Only `cyclable lithium capacity` is supported for composite electrodes"
        )

    return ElectrodeSOHComposite.solve(
        initial_value,
        parameter_values,
        direction=direction,
        param=param,
        options=options,
        tol=tol,
        inputs=inputs,
        try_split_solve=try_split_solve,
        esoh_sim=esoh_sim,
    )
