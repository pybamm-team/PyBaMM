#
# Geometric Parameters
#
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Self, overload

import pybamm

from .base_parameters import (
    BaseParameters,
    ModelOptionsParameters,
    PhaseParameters,
)


class GeometricParameters(ModelOptionsParameters):
    """
    Standard geometric parameters
    """

    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        self._set_options(options)
        self.n = ElectrodeGeometricParameters("negative", self)
        self.s = SeparatorGeometricParameters("separator", self)
        self.p = ElectrodeGeometricParameters("positive", self)
        self.domain_params: dict[
            str, ElectrodeGeometricParameters | SeparatorGeometricParameters
        ] = {
            "negative": self.n,
            "separator": self.s,
            "positive": self.p,
        }

        # Macroscale geometry
        self.L_x = (
            self.n.L + self.s.L + self.p.L
        )  # Total distance between current collectors
        self.L = self.n.L_cc + self.L_x + self.p.L_cc  # Total cell thickness
        self.L_Li = pybamm.Parameter("Lithium counter electrode thickness [m]")
        self.L_y = pybamm.Parameter(
            "Electrode width [m]"
        )  # For a cylindrical cell L_y is the "unwound" length of the electrode
        self.L_z = pybamm.Parameter("Electrode height [m]")
        self.r_inner = pybamm.Parameter("Inner cell radius [m]")
        self.r_outer = pybamm.Parameter("Outer cell radius [m]")
        self.n_electrodes_parallel = pybamm.Parameter(
            "Number of electrodes connected in parallel to make a cell"
        )
        self.A_cc = (
            self.L_y * self.L_z * self.n_electrodes_parallel
        )  # Current collector cross sectional area

        # Cell surface area and volume (for thermal models only)
        cell_geometry = self.options.get("cell geometry", None)
        if cell_geometry == "pouch":
            # assuming a single-layer pouch cell for now, see
            # https://github.com/pybamm-team/PyBaMM/issues/1777
            self.A_cooling = 2 * (
                self.L_y * self.L_z + self.L_z * self.L + self.L_y * self.L
            )
            self.V_cell = self.L_y * self.L_z * self.L
        else:
            self.A_cooling = pybamm.Parameter("Cell cooling surface area [m2]")
            self.V_cell = pybamm.Parameter("Cell volume [m3]")

        self._set_parameters()

    n: ElectrodeGeometricParameters
    s: SeparatorGeometricParameters
    p: ElectrodeGeometricParameters
    domain_params: dict[
        str, ElectrodeGeometricParameters | SeparatorGeometricParameters
    ]
    L_x: pybamm.Symbol
    L: pybamm.Symbol
    L_Li: pybamm.Parameter
    L_y: pybamm.Parameter
    L_z: pybamm.Parameter
    r_inner: pybamm.Parameter
    r_outer: pybamm.Parameter
    n_electrodes_parallel: pybamm.Parameter
    A_cc: pybamm.Symbol
    A_cooling: pybamm.Symbol
    V_cell: pybamm.Symbol


class DomainGeometricParameters(BaseParameters):
    """
    Geometric parameters for one domain of the cell. Creating this class creates an
    :class:`ElectrodeGeometricParameters` or a :class:`SeparatorGeometricParameters`.
    """

    @overload
    def __new__(
        cls: type[Self],
        domain: Literal["separator"],
        main_param: GeometricParameters,
    ) -> SeparatorGeometricParameters: ...

    @overload
    def __new__(
        cls: type[Self],
        domain: Literal["negative", "positive"],
        main_param: GeometricParameters,
    ) -> ElectrodeGeometricParameters: ...

    @overload
    def __new__(
        cls: type[Self],
        domain: str,
        main_param: GeometricParameters,
    ) -> ElectrodeGeometricParameters | SeparatorGeometricParameters: ...

    def __new__(
        cls: type[Self],
        domain: str | None = None,
        main_param: GeometricParameters | None = None,
    ) -> Self | ElectrodeGeometricParameters | SeparatorGeometricParameters:
        if cls is DomainGeometricParameters and domain is not None:
            if domain == "separator":
                return object.__new__(SeparatorGeometricParameters)
            return object.__new__(ElectrodeGeometricParameters)
        return object.__new__(cls)

    def __init__(self, domain: str, main_param: GeometricParameters) -> None:
        self._set_domain(domain)
        self.main_param = main_param

    main_param: GeometricParameters


class ElectrodeGeometricParameters(DomainGeometricParameters):
    """Geometric parameters for an electrode."""

    def __init__(self, domain: str, main_param: GeometricParameters) -> None:
        super().__init__(domain, main_param)

        self.prim = ParticleGeometricParameters(domain, "primary", main_param)
        self.sec = ParticleGeometricParameters(domain, "secondary", main_param)
        self.phase_params = {"primary": self.prim, "secondary": self.sec}

        Domain = domain.capitalize()

        # Macroscale geometry
        self.L_cc = pybamm.Parameter(f"{Domain} current collector thickness [m]")
        self.L = pybamm.Parameter(f"{Domain} electrode thickness [m]")

        # Tab geometry (for pouch cells)
        self.L_tab = pybamm.Parameter(f"{Domain} tab width [m]")
        self.centre_y_tab = pybamm.Parameter(f"{Domain} tab centre y-coordinate [m]")
        self.centre_z_tab = pybamm.Parameter(f"{Domain} tab centre z-coordinate [m]")
        self.A_tab = self.L_tab * self.L_cc  # Area of tab

        # Microscale geometry
        self.b_e = pybamm.Parameter(
            f"{Domain} electrode Bruggeman coefficient (electrolyte)"
        )
        self.b_s = pybamm.Parameter(
            f"{Domain} electrode Bruggeman coefficient (electrode)"
        )
        self.tau_e = pybamm.Parameter(
            f"{Domain} electrode tortuosity factor (electrolyte)"
        )
        self.tau_s = pybamm.Parameter(
            f"{Domain} electrode tortuosity factor (electrode)"
        )

        self._set_parameters()

    prim: ParticleGeometricParameters
    sec: ParticleGeometricParameters
    phase_params: dict[str, ParticleGeometricParameters]
    L_cc: pybamm.Symbol
    L: pybamm.Symbol
    L_tab: pybamm.Symbol
    centre_y_tab: pybamm.Symbol
    centre_z_tab: pybamm.Symbol
    A_tab: pybamm.Symbol
    b_e: pybamm.Symbol
    b_s: pybamm.Symbol
    tau_e: pybamm.Symbol
    tau_s: pybamm.Symbol


class SeparatorGeometricParameters(DomainGeometricParameters):
    """Geometric parameters for the separator."""

    def __init__(self, domain: str, main_param: GeometricParameters) -> None:
        super().__init__(domain, main_param)

        self.phase_params: dict[str, ParticleGeometricParameters] = {}
        self.L = pybamm.Parameter("Separator thickness [m]")
        self.b_e = pybamm.Parameter("Separator Bruggeman coefficient (electrolyte)")
        self.tau_e = pybamm.Parameter("Separator tortuosity factor (electrolyte)")

        self._set_parameters()

    phase_params: dict[str, ParticleGeometricParameters]
    L: pybamm.Symbol
    b_e: pybamm.Symbol
    tau_e: pybamm.Symbol


class ParticleGeometricParameters(PhaseParameters[GeometricParameters]):
    def __init__(
        self, domain: str, phase: str, main_param: GeometricParameters
    ) -> None:
        super().__init__(phase, main_param)
        self._set_domain(domain)
        self.set_phase_name()

        Domain = domain.capitalize()
        pref = self.phase_prefactor

        # Microscale geometry
        # Note: for li-ion cells, the definition of the surface area to
        # volume ratio is overwritten in lithium_ion_parameters.py to be computed
        # based on the assumed particle shape
        self.a = pybamm.Parameter(
            f"{pref}{Domain} electrode surface area to volume ratio [m-1]"
        )

        # Particle-size distribution geometry
        self.R_min = pybamm.Parameter(f"{pref}{Domain} minimum particle radius [m]")
        self.R_max = pybamm.Parameter(f"{pref}{Domain} maximum particle radius [m]")

        self._set_parameters()

    @property
    def R_typ(self) -> pybamm.FunctionParameter:
        # evaluate the typical particle radius
        # in the middle of the electrode
        main = self.main_param
        if self.domain == "negative":
            x = main.n.L / 2
        elif self.domain == "positive":
            x = main.n.L + main.s.L + main.p.L / 2
        else:
            raise pybamm.DomainError(f"No particles in the '{self.domain}' domain")

        inputs = {"Through-cell distance (x) [m]": x}
        Domain = self.domain.capitalize()
        return pybamm.FunctionParameter(
            f"{self.phase_prefactor}{Domain} particle radius [m]", inputs
        )

    @property
    def R(self) -> pybamm.FunctionParameter:
        if self.domain == "negative":
            x = pybamm.standard_spatial_vars.x_n
        elif self.domain == "positive":
            x = pybamm.standard_spatial_vars.x_p
        else:
            raise pybamm.DomainError(f"No particles in the '{self.domain}' domain")

        inputs = {"Through-cell distance (x) [m]": x}
        Domain = self.domain.capitalize()
        return pybamm.FunctionParameter(
            f"{self.phase_prefactor}{Domain} particle radius [m]", inputs
        )

    def f_a_dist(self, R: pybamm.Symbol) -> pybamm.FunctionParameter:
        """
        Dimensional electrode area-weighted particle-size distribution
        """
        Domain = self.domain.capitalize()
        if len(R.domain) == 0:
            self.phase_prefactor = ""
        elif "primary" in R.domains["primary"][0]:
            self.phase_prefactor = "Primary: "
        elif "secondary" in R.domains["primary"][0]:
            self.phase_prefactor = "Secondary: "
        else:
            self.phase_prefactor = ""
        inputs = {f"{self.phase_prefactor}{Domain} particle-size variable [m]": R}
        return pybamm.FunctionParameter(
            f"{self.phase_prefactor}{Domain} "
            "area-weighted particle-size distribution [m-1]",
            inputs,
        )

    a: pybamm.Parameter
    R_min: pybamm.Parameter
    R_max: pybamm.Parameter


geometric_parameters = GeometricParameters()
