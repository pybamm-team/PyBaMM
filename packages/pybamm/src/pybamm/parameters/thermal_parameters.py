#
# Standard thermal parameters
#
from __future__ import annotations

import pybamm
from pybamm.type_definitions import Numeric

from .base_parameters import BaseParameters, ModelOptionsParameters


class ThermalParameters(ModelOptionsParameters):
    """
    Standard thermal parameters
    """

    def __init__(self) -> None:
        # Get geometric parameters
        self.geo = pybamm.geometric_parameters

        self.n = DomainThermalParameters("negative", self)
        self.s = DomainThermalParameters("separator", self)
        self.p = DomainThermalParameters("positive", self)
        self.domain_params = {
            "negative": self.n,
            "separator": self.s,
            "positive": self.p,
        }

        # Reference temperature
        self.T_ref = pybamm.Parameter("Reference temperature [K]")

        # Cooling coefficient
        self.h_total = pybamm.Parameter("Total heat transfer coefficient [W.m-2.K-1]")

        # Core-to-surface conduction, used by the lumped surface temperature model
        self.R_core_surface = pybamm.Parameter(
            "Core-to-surface thermal resistance [K.W-1]"
        )

        # Initial temperature
        self.T_init = pybamm.Parameter("Initial temperature [K]")

        # Lumped model heat capacity (volumetric)
        self.cell_heat_capacity = pybamm.Parameter("Cell heat capacity [J.K-1.m-3]")

        # Box geometry faces
        self.h_edge_x_min = pybamm.Parameter(
            "Left face heat transfer coefficient [W.m-2.K-1]"
        )
        self.h_edge_x_max = pybamm.Parameter(
            "Right face heat transfer coefficient [W.m-2.K-1]"
        )
        self.h_edge_y_max = pybamm.Parameter(
            "Front face heat transfer coefficient [W.m-2.K-1]"
        )
        self.h_edge_y_min = pybamm.Parameter(
            "Back face heat transfer coefficient [W.m-2.K-1]"
        )
        self.h_edge_z_min = pybamm.Parameter(
            "Bottom face heat transfer coefficient [W.m-2.K-1]"
        )
        self.h_edge_z_max = pybamm.Parameter(
            "Top face heat transfer coefficient [W.m-2.K-1]"
        )

        # Cylinder specific geometry faces
        self.h_edge_radial_min = pybamm.Parameter(
            "Inner radius heat transfer coefficient [W.m-2.K-1]"
        )
        self.h_edge_radial_max = pybamm.Parameter(
            "Outer radius heat transfer coefficient [W.m-2.K-1]"
        )

        self._set_parameters()

    def T_amb(
        self,
        y: pybamm.Symbol | Numeric,
        z: pybamm.Symbol | Numeric,
        t: pybamm.Symbol | Numeric,
    ) -> pybamm.Symbol:
        """Ambient temperature [K]"""
        return pybamm.FunctionParameter(
            "Ambient temperature [K]",
            {
                "Distance across electrode width [m]": y,
                "Distance across electrode height [m]": z,
                "Time [s]": t,
            },
        )

    def T_amb_av(self, t: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        """YZ-averaged ambient temperature [K]"""
        y = pybamm.standard_spatial_vars.y
        z = pybamm.standard_spatial_vars.z
        return pybamm.yz_average(self.T_amb(y, z, t))

    def h_edge(
        self, y: pybamm.Symbol | Numeric, z: pybamm.Symbol | Numeric
    ) -> pybamm.Symbol:
        """Cell edge heat transfer coefficient [W.m-2.K-1]"""
        inputs = {
            "Distance along electrode width [m]": y,
            "Distance along electrode height [m]": z,
        }
        return pybamm.FunctionParameter(
            "Edge heat transfer coefficient [W.m-2.K-1]",
            inputs,
        )

    def rho_c_p_eff(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        """Effective volumetric heat capacity [J.m-3.K-1]"""
        return (
            self.n.rho_c_p_cc(T) * self.geo.n.L_cc
            + self.n.rho_c_p(T) * self.geo.n.L
            + self.s.rho_c_p(T) * self.geo.s.L
            + self.p.rho_c_p(T) * self.geo.p.L
            + self.p.rho_c_p_cc(T) * self.geo.p.L_cc
        ) / self.geo.L

    def lambda_eff(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        """Effective thermal conductivity [W.m-1.K-1]"""
        return (
            self.n.lambda_cc(T) * self.geo.n.L_cc
            + self.n.lambda_(T) * self.geo.n.L
            + self.s.lambda_(T) * self.geo.s.L
            + self.p.lambda_(T) * self.geo.p.L
            + self.p.lambda_cc(T) * self.geo.p.L_cc
        ) / self.geo.L

    geo: pybamm.GeometricParameters
    n: DomainThermalParameters
    s: DomainThermalParameters
    p: DomainThermalParameters
    domain_params: dict[str, DomainThermalParameters]
    T_ref: pybamm.Parameter
    h_total: pybamm.Parameter
    R_core_surface: pybamm.Parameter
    T_init: pybamm.Parameter
    cell_heat_capacity: pybamm.Parameter
    h_edge_x_min: pybamm.Parameter
    h_edge_x_max: pybamm.Parameter
    h_edge_y_max: pybamm.Parameter
    h_edge_y_min: pybamm.Parameter
    h_edge_z_min: pybamm.Parameter
    h_edge_z_max: pybamm.Parameter
    h_edge_radial_min: pybamm.Parameter
    h_edge_radial_max: pybamm.Parameter


class DomainThermalParameters(BaseParameters):
    def __init__(self, domain: str, main_param: ThermalParameters) -> None:
        self.domain = domain
        self.main_param = main_param

        Domain = domain.capitalize()

        self.h_tab = pybamm.Parameter(
            f"{Domain} tab heat transfer coefficient [W.m-2.K-1]"
        )

        self._set_parameters()

    def h_cc(
        self, y: pybamm.Symbol | Numeric, z: pybamm.Symbol | Numeric
    ) -> pybamm.Symbol:
        """Current collector surface heat transfer coefficient [W.m-2.K-1]"""
        inputs = {
            "Distance across electrode width [m]": y,
            "Distance across electrode height [m]": z,
        }
        Domain = self.domain.capitalize()
        return pybamm.FunctionParameter(
            f"{Domain} current collector surface heat transfer coefficient [W.m-2.K-1]",
            inputs,
        )

    def c_p(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        """Electrode specific heat capacity [J.kg-1.K-1]"""
        inputs = {"Temperature [K]": T}
        if self.domain == "separator":
            name = "Separator specific heat capacity [J.kg-1.K-1]"
        else:
            Domain = self.domain.capitalize()
            name = f"{Domain} electrode specific heat capacity [J.kg-1.K-1]"
        return pybamm.FunctionParameter(name, inputs)

    def c_p_cc(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        """Current collector specific heat capacity [J.kg-1.K-1]"""
        inputs = {"Temperature [K]": T}
        Domain = self.domain.capitalize()
        return pybamm.FunctionParameter(
            f"{Domain} current collector specific heat capacity [J.kg-1.K-1]",
            inputs,
        )

    def lambda_(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        """Electrode thermal conductivity [W.m-1.K-1]"""
        inputs = {"Temperature [K]": T}
        if self.domain == "separator":
            name = "Separator thermal conductivity [W.m-1.K-1]"
        else:
            Domain = self.domain.capitalize()
            name = f"{Domain} electrode thermal conductivity [W.m-1.K-1]"
        return pybamm.FunctionParameter(name, inputs)

    def lambda_cc(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        """Current collector thermal conductivity [W.m-1.K-1]"""
        inputs = {"Temperature [K]": T}
        Domain = self.domain.capitalize()
        return pybamm.FunctionParameter(
            f"{Domain} current collector thermal conductivity [W.m-1.K-1]", inputs
        )

    def rho(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        """Electrode density [kg.m-3]"""
        inputs = {"Temperature [K]": T}
        if self.domain == "separator":
            name = "Separator density [kg.m-3]"
        else:
            Domain = self.domain.capitalize()
            name = f"{Domain} electrode density [kg.m-3]"
        return pybamm.FunctionParameter(name, inputs)

    def rho_cc(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        """Current collector density [kg.m-3]"""
        inputs = {"Temperature [K]": T}
        Domain = self.domain.capitalize()
        return pybamm.FunctionParameter(
            f"{Domain} current collector density [kg.m-3]", inputs
        )

    def rho_c_p(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        return self.rho(T) * self.c_p(T)

    def rho_c_p_cc(self, T: pybamm.Symbol | Numeric) -> pybamm.Symbol:
        return self.rho_cc(T) * self.c_p_cc(T)

    domain: str
    main_param: ThermalParameters
    h_tab: pybamm.Parameter


thermal_parameters = ThermalParameters()
