#
# Equivalent Circuit Model with split OCV
#
from scipy.optimize import brentq

import pybamm

# Stands in for the negative stoichiometry while the OCV is solved for it
_THETA_N = "Initial state negative stoichiometry"


class SplitOCVR(pybamm.BaseModel):
    """Basic Equivalent Circuit Model that uses two OCV functions
    for each electrode. This model is easily parameterizable with minimal parameters.
    This class differs from the :class: pybamm.equivalent_circuit.Thevenin() due
    to dual OCV functions to make up the voltage from each electrode.

    Parameters
    ----------
    name: str, optional
        The name of the model.
    """

    def __init__(self, name="ECM with split OCV"):
        super().__init__(name)

        ######################
        # Variables
        ######################
        # All variables are only time-dependent
        # No domain definition needed

        theta_n = pybamm.Variable("Negative particle stoichiometry")
        theta_p = pybamm.Variable("Positive particle stoichiometry")
        Q = pybamm.Variable("Discharge capacity [A.h]")
        V = pybamm.Variable("Voltage [V]")

        # model is isothermal
        I = pybamm.FunctionParameter("Current function [A]", {"Time [s]": pybamm.t})

        # Capacity equation
        self.rhs[Q] = I / 3600
        self.initial_conditions[Q] = pybamm.Scalar(0)

        # Capacity in each electrode
        Q_n = pybamm.Parameter("Negative electrode capacity [A.h]")
        Q_p = pybamm.Parameter("Positive electrode capacity [A.h]")

        # State of charge electrode equations
        theta_n_0 = pybamm.Parameter("Negative electrode initial stoichiometry")
        theta_p_0 = pybamm.Parameter("Positive electrode initial stoichiometry")
        self.rhs[theta_n] = -I / Q_n / 3600
        self.rhs[theta_p] = I / Q_p / 3600
        self.initial_conditions[theta_n] = theta_n_0
        self.initial_conditions[theta_p] = theta_p_0

        # Resistance for IR expression
        R = pybamm.Parameter("Ohmic resistance [Ohm]")

        # Open-circuit potential for each electrode
        Un = pybamm.FunctionParameter(
            "Negative electrode OCP [V]", {"Negative particle stoichiometry": theta_n}
        )
        Up = pybamm.FunctionParameter(
            "Positive electrode OCP [V]", {"Positive particle stoichiometry": theta_p}
        )

        # Voltage expression
        V = Up - Un - I * R

        # Parameters for Voltage cutoff
        voltage_high_cut = pybamm.Parameter("Upper voltage cut-off [V]")
        voltage_low_cut = pybamm.Parameter("Lower voltage cut-off [V]")

        self.variables = {
            "Negative particle stoichiometry": theta_n,
            "Positive particle stoichiometry": theta_p,
            "Current [A]": I,
            "Discharge capacity [A.h]": Q,
            "Voltage [V]": V,
            "Times [s]": pybamm.t,
            "Positive electrode OCP [V]": Up,
            "Negative electrode OCP [V]": Un,
            "Current function [A]": I,
        }

        # Events specify points at which a solution should terminate
        self.events += [
            pybamm.Event("Minimum voltage [V]", V - voltage_low_cut),
            pybamm.Event("Maximum voltage [V]", voltage_high_cut - V),
            pybamm.Event("Maximum Negative Electrode stoichiometry", 0.999 - theta_n),
            pybamm.Event("Maximum Positive Electrode stoichiometry", 0.999 - theta_p),
            pybamm.Event("Minimum Negative Electrode stoichiometry", theta_n - 0.0001),
            pybamm.Event("Minimum Positive Electrode stoichiometry", theta_p - 0.0001),
        ]

    def set_initial_state(
        self,
        initial_value,
        parameter_values,
        direction=None,
        inputs=None,
        inplace=True,
        differentiable: bool | list[str] = False,
        cache=None,
    ):
        """
        Set the initial stoichiometries from an initial SOC or voltage, keeping the
        cyclable lithium that the current initial stoichiometries hold. An SOC of 1
        or 0 places the open-circuit voltage at the upper or lower voltage cut-off.

        Parameters
        ----------
        initial_value : float or str
            Initial SOC, or voltage as a string ending in "V".
        parameter_values : :class:`pybamm.ParameterValues`
            The parameter values.
        direction : str, optional
            Not used, as the open-circuit voltage has no hysteresis.
        inputs : dict, optional
            Input parameters.
        inplace : bool, optional
            If True, update ``parameter_values`` in place. Otherwise, return a new
            set of parameter values. Default is True.
        differentiable : bool or list of str, optional
            Must be empty: the initial state cannot carry derivatives with respect
            to inputs. Default is False.
        cache : dict, optional
            Not used, as nothing is kept between calls.

        Returns
        -------
        :class:`pybamm.ParameterValues`
            The parameter values with the initial state set.

        Raises
        ------
        ValueError
            If the initial SOC is outside [0, 1], or the voltage is outside the
            voltage cut-offs or the range the electrodes can reach.
        :class:`pybamm.ModelError`
            If ``differentiable`` names any inputs, or is True.
        """
        if differentiable:
            names = sorted(inputs or {}) if differentiable is True else differentiable
            raise pybamm.ModelError(
                "Sensitivities cannot include the dependence of the initial state "
                f"set by initial_soc on the inputs {list(names)} for "
                f"'{self.name}'. Set the initial state in the parameter values "
                "instead."
            )
        parameter_values = parameter_values if inplace else parameter_values.copy()
        inputs = inputs or {}

        def evaluate(name):
            return float(parameter_values.evaluate(pybamm.Parameter(name), inputs))

        Q_n = evaluate("Negative electrode capacity [A.h]")
        Q_p = evaluate("Positive electrode capacity [A.h]")
        Q_Li = (
            evaluate("Negative electrode initial stoichiometry") * Q_n
            + evaluate("Positive electrode initial stoichiometry") * Q_p
        )
        V_min = evaluate("Lower voltage cut-off [V]")
        V_max = evaluate("Upper voltage cut-off [V]")
        ocv = parameter_values.process_symbol(self._initial_ocv(Q_n, Q_p, Q_Li))
        # The stoichiometries stay in (0, 1) as lithium moves between the electrodes
        tol = 1e-6
        lower = max((Q_Li - Q_p) / Q_n, 0) + tol
        upper = min(Q_Li / Q_n, 1) - tol

        def negative_stoichiometry(V):
            def residual(theta_n):
                return float(ocv.evaluate(inputs={**inputs, _THETA_N: theta_n})) - V

            if residual(lower) * residual(upper) > 0:
                raise ValueError(
                    "No stoichiometries with the cyclable lithium of the initial "
                    f"stoichiometries give an open-circuit voltage of {V}V"
                )
            return brentq(residual, lower, upper, xtol=1e-12)

        if isinstance(initial_value, str) and initial_value.endswith("V"):
            V_init = float(initial_value[:-1])
            if not V_min <= V_init <= V_max:
                raise ValueError(
                    f"Initial voltage {V_init}V is outside the voltage limits "
                    f"({V_min}, {V_max})"
                )
            theta_n = negative_stoichiometry(V_init)
        elif isinstance(initial_value, int | float):
            if not 0 <= initial_value <= 1:
                raise ValueError("Initial SOC should be between 0 and 1")
            theta_n_0 = negative_stoichiometry(V_min)
            theta_n_100 = negative_stoichiometry(V_max)
            theta_n = theta_n_0 + initial_value * (theta_n_100 - theta_n_0)
        else:
            raise ValueError(
                "Initial value must be a float between 0 and 1, or a string ending "
                "in 'V'"
            )
        parameter_values.update(
            {
                "Negative electrode initial stoichiometry": theta_n,
                "Positive electrode initial stoichiometry": (Q_Li - theta_n * Q_n)
                / Q_p,
            }
        )
        return parameter_values

    def get_initial_state_input_names(
        self, initial_value, parameter_values, direction=None
    ):
        """
        Names of the input parameters that the initial state set by
        :meth:`set_initial_state` depends on.
        """
        symbols = [
            pybamm.Parameter(name)
            for name in [
                "Negative electrode capacity [A.h]",
                "Positive electrode capacity [A.h]",
                "Negative electrode initial stoichiometry",
                "Positive electrode initial stoichiometry",
                "Lower voltage cut-off [V]",
                "Upper voltage cut-off [V]",
            ]
        ]
        symbols.append(self._initial_ocv(*symbols[:2], pybamm.Scalar(1)))
        return {
            node.name
            for symbol in symbols
            for node in parameter_values.process_symbol(symbol).pre_order()
            if isinstance(node, pybamm.InputParameter)
        } - {_THETA_N}

    @staticmethod
    def _initial_ocv(Q_n, Q_p, Q_Li):
        """The open-circuit voltage as a function of the negative stoichiometry, for
        a fixed cyclable lithium."""
        theta_n = pybamm.InputParameter(_THETA_N)
        theta_p = (Q_Li - theta_n * Q_n) / Q_p
        Un = pybamm.FunctionParameter(
            "Negative electrode OCP [V]", {"Negative particle stoichiometry": theta_n}
        )
        Up = pybamm.FunctionParameter(
            "Positive electrode OCP [V]", {"Positive particle stoichiometry": theta_p}
        )
        return Up - Un

    @property
    def default_quick_plot_variables(self):
        return [
            "Voltage [V]",
            ["Negative particle stoichiometry", "Positive particle stoichiometry"],
            "Negative electrode OCP [V]",
            "Positive electrode OCP [V]",
            "Current [A]",
        ]
