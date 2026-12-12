#
# Standard electrical parameters
#
from __future__ import annotations

import pybamm
from pybamm.type_definitions import Numeric

from .base_parameters import ModelOptionsParameters


class ElectricalParameters(ModelOptionsParameters):
    """
    Standard electrical parameters
    """

    def __init__(self) -> None:
        # Get geometric parameters
        self.geo = pybamm.geometric_parameters

        self.Q = pybamm.Parameter("Nominal cell capacity [A.h]")
        self.n_cells = pybamm.Parameter(
            "Number of cells connected in series to make a battery"
        )
        self.voltage_low_cut = pybamm.Parameter("Lower voltage cut-off [V]")
        self.voltage_high_cut = pybamm.Parameter("Upper voltage cut-off [V]")
        self.ocp_soc_0 = pybamm.Parameter("Open-circuit voltage at 0% SOC [V]")
        self.ocp_soc_100 = pybamm.Parameter("Open-circuit voltage at 100% SOC [V]")
        # Current as a function of time
        self.current_with_time = pybamm.FunctionParameter(
            "Current function [A]", {"Time [s]": pybamm.t}
        )
        self.current_density_with_time = self.current_with_time / (self.geo.A_cc)

        self._set_parameters()

    def R_contact(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        """
        "Contact resistance [Ohm]" as a function of cell temperature ``T`` [K].

        Despite the name, this represents any additional series resistance not
        already captured by the electrochemical model (e.g. contact resistances
        between layers, and tab, weld and lead resistances), not only the contact
        resistance.
        """
        return pybamm.FunctionParameter(
            "Contact resistance [Ohm]", {"Temperature [K]": T}
        )

    geo: pybamm.GeometricParameters
    Q: pybamm.Parameter
    n_cells: pybamm.Parameter
    voltage_low_cut: pybamm.Parameter
    voltage_high_cut: pybamm.Parameter
    ocp_soc_0: pybamm.Parameter
    ocp_soc_100: pybamm.Parameter
    current_with_time: pybamm.FunctionParameter
    current_density_with_time: pybamm.Symbol


electrical_parameters = ElectricalParameters()
