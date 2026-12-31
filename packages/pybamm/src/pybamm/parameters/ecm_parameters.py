#
# Equivalent circuit model parameters
#
from __future__ import annotations

import pybamm
from pybamm.type_definitions import Numeric


class EcmParameters:
    def __init__(self) -> None:
        self.cell_capacity = pybamm.Parameter("Cell capacity [A.h]")
        self.tau_D = pybamm.Parameter("Diffusion time constant [s]")

        # Each hook runs after its group of parameters, for subclasses that add to it
        self.current_with_time = pybamm.FunctionParameter(
            "Current function [A]", {"Time [s]": pybamm.t}
        )
        self._set_current_parameters()

        self.voltage_high_cut = pybamm.Parameter("Upper voltage cut-off [V]")
        self.voltage_low_cut = pybamm.Parameter("Lower voltage cut-off [V]")
        self._set_voltage_parameters()

        self.cth_cell = pybamm.Parameter("Cell thermal mass [J/K]")
        self.k_cell_jig = pybamm.Parameter("Cell-jig heat transfer coefficient [W/K]")

        self.cth_jig = pybamm.Parameter("Jig thermal mass [J/K]")
        self.k_jig_air = pybamm.Parameter("Jig-air heat transfer coefficient [W/K]")
        self._set_thermal_parameters()

        self.initial_soc = pybamm.Parameter("Initial SoC")
        self.initial_T_cell = pybamm.Parameter("Initial temperature [K]") - 273.15
        self.initial_T_jig = pybamm.Parameter("Initial temperature [K]") - 273.15
        self._set_initial_condition_parameters()

        # These are parameters that for compatibility with
        # external circuits submodels
        self.Q = self.cell_capacity
        self.current_density_with_time = self.current_with_time
        self.n_electrodes_parallel = pybamm.Scalar(1)
        self.A_cc = pybamm.Scalar(1)
        self.n_cells = pybamm.Scalar(1)
        self._set_compatibility_parameters()

    def _set_current_parameters(self) -> None:
        """Hook run once the current parameters are set. It does nothing."""

    def _set_voltage_parameters(self) -> None:
        """Hook run once the voltage parameters are set. It does nothing."""

    def _set_thermal_parameters(self) -> None:
        """Hook run once the thermal parameters are set. It does nothing."""

    def _set_initial_condition_parameters(self) -> None:
        """Hook run once the initial conditions are set. It does nothing."""

    def _set_compatibility_parameters(self) -> None:
        """Hook run once the shared parameters are set. It does nothing."""

    def T_amb(self, t: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        ambient_temperature_K = pybamm.FunctionParameter(
            "Ambient temperature [K]", {"Time [s]": t}
        )
        return ambient_temperature_K - 273.15

    def ocv(self, soc: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        return pybamm.FunctionParameter("Open-circuit voltage [V]", {"SoC": soc})

    def rcr_element(
        self,
        name: str,
        T_cell: pybamm.Symbol | Numeric,
        current: pybamm.Symbol | Numeric,
        soc: pybamm.Symbol | Numeric,
    ) -> pybamm.Symbol:
        inputs = {"Cell temperature [degC]": T_cell, "Current [A]": current, "SoC": soc}

        return pybamm.FunctionParameter(name, inputs)

    def initial_rc_overpotential(self, element_number: int | str) -> pybamm.Parameter:
        return pybamm.Parameter(f"Element-{element_number} initial overpotential [V]")

    def dUdT(
        self, ocv: pybamm.Symbol | Numeric, T_cell: pybamm.Symbol | Numeric
    ) -> pybamm.Symbol:
        inputs = {"Open-circuit voltage [V]": ocv, "Cell temperature [degC]": T_cell}
        return pybamm.FunctionParameter("Entropic change [V/K]", inputs)

    cell_capacity: pybamm.Parameter
    tau_D: pybamm.Parameter
    current_with_time: pybamm.FunctionParameter
    voltage_high_cut: pybamm.Parameter
    voltage_low_cut: pybamm.Parameter
    cth_cell: pybamm.Parameter
    k_cell_jig: pybamm.Parameter
    cth_jig: pybamm.Parameter
    k_jig_air: pybamm.Parameter
    initial_soc: pybamm.Parameter
    initial_T_cell: pybamm.Symbol
    initial_T_jig: pybamm.Symbol
    Q: pybamm.Parameter
    current_density_with_time: pybamm.FunctionParameter
    n_electrodes_parallel: pybamm.Scalar
    A_cc: pybamm.Scalar
    n_cells: pybamm.Scalar
