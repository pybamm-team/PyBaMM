#
# Class for lumped thermal submodel
#
import pybamm

from .base_thermal import BaseThermal


class Lumped(BaseThermal):
    """
    Class for lumped thermal submodel. For more information see :footcite:t:`Timms2021`
    and :footcite:t:`Marquis2020`. "Core to surface heat flux" is Newton cooling to
    the ambient with an ambient surface temperature, and conduction from the core to
    the casing with a lumped surface temperature; it is positive out of the core.

    Parameters
    ----------
    param : parameter class
        The parameters to use for this submodel
    options : dict, optional
        A dictionary of options to be passed to the model.

    """

    def __init__(self, param, options=None, x_average=False):
        super().__init__(param, options=options, x_average=x_average)
        pybamm.citations.register("Timms2021")
        if self.options["heat source"] == "bernardi":
            pybamm.citations.register("Bernardi1985")

    def get_fundamental_variables(self):
        T_vol_av = pybamm.Variable(
            "Volume-averaged cell temperature [K]",
            scale=self.param.T_ref,
            print_name="T_av",
        )
        T_x_av = pybamm.PrimaryBroadcast(T_vol_av, ["current collector"])
        T_dict = {
            "negative current collector": T_x_av,
            "positive current collector": T_x_av,
            "x-averaged cell": T_x_av,
            "volume-averaged cell": T_vol_av,
        }
        for domain in ["negative electrode", "separator", "positive electrode"]:
            T_dict[domain] = pybamm.PrimaryBroadcast(T_x_av, domain)

        variables = self._get_standard_fundamental_variables(T_dict)

        return variables

    def get_coupled_variables(self, variables):
        variables.update(self._get_standard_coupled_variables(variables))
        if self.options["heat source"] == "bernardi":
            variables.update(self._get_bernardi_heating_variables(variables))

        T_vol_av = variables["Volume-averaged cell temperature [K]"]
        T_surf = variables["Surface temperature [K]"]
        T_surf_av = self._yz_average(T_surf)
        V = variables["Cell thermal volume [m3]"]
        if self.options["surface temperature"] == "lumped":
            # Conduction from the core to the casing
            Q_core_surface_W = (T_vol_av - T_surf_av) / self.param.R_core_surface
        else:
            # Newton cooling straight to the ambient
            Q_core_surface_W = (
                self.param.h_total * self.param.A_cooling * (T_vol_av - T_surf_av)
            )
        Q_core_surface_vol_av = Q_core_surface_W / V

        # Contact resistance heating Q_cr
        if self.options["contact resistance"] == "true":
            I = variables["Current [A]"]
            R_contact = self.param.R_contact(T_vol_av)
            Q_cr_W = self.calculate_Q_cr_W(I, R_contact)
            V = self.param.V_cell
            Q_cr_vol_av = self.calculate_Q_cr_vol_av(I, R_contact, V)
        else:
            Q_cr_W = pybamm.Scalar(0)
            Q_cr_vol_av = Q_cr_W

        variables.update(
            {
                "Core to surface heat flux [W.m-3]": Q_core_surface_vol_av,
                "Core to surface heat flux [W]": Q_core_surface_W,
                # Contact resistance
                "Lumped contact resistance heating [W.m-3]": Q_cr_vol_av,
                "Lumped contact resistance heating [W]": Q_cr_W,
            }
        )
        if self.options["surface temperature"] == "ambient":
            # The surface is at ambient, so heat reaching it leaves the cell
            variables["Surface to environment heat flux [W]"] = Q_core_surface_W
        return variables

    def _get_bernardi_heating_variables(self, variables):
        """
        Whole-cell heat source of :footcite:t:`Bernardi1985`,
        Q = I(U - V) - I T dU/dT, with U and dU/dT at the bulk stoichiometries.
        Replaces the total heating variables; the resolved terms are kept.
        """
        I = variables["Current [A]"]
        V = variables["Voltage [V]"]
        T = variables["Volume-averaged cell temperature [K]"]
        U_p = variables["Positive electrode bulk open-circuit potential [V]"]
        U_n = variables["Negative electrode bulk open-circuit potential [V]"]
        sto_p = variables["Positive electrode stoichiometry"]
        dUdT = self.param.p.prim.dUdT(sto_p)
        if self.options.electrode_types["negative"] == "porous":
            sto_n = variables["Negative electrode stoichiometry"]
            dUdT = dUdT - self.param.n.prim.dUdT(sto_n)

        Q_irr_W = I * (U_p - U_n - V)
        Q_rev_W = -I * T * dUdT
        # bulk quantities can be broadcast over the current collector
        if Q_irr_W.domain:
            Q_irr_W = self._yz_average(Q_irr_W)
        if Q_rev_W.domain:
            Q_rev_W = self._yz_average(Q_rev_W)
        Q_W = Q_irr_W + Q_rev_W

        V_cell = self.param.V_cell
        Q_vol_av = Q_W / V_cell
        Q_Wm2 = Q_W / (
            self.param.n_electrodes_parallel * self.param.L_y * self.param.L_z
        )
        Q_av = pybamm.PrimaryBroadcast(Q_Wm2 / self.param.L, "current collector")
        Q = pybamm.concatenation(
            *[
                pybamm.PrimaryBroadcast(Q_av, domain)
                for domain in self.options.whole_cell_domains
            ]
        )
        return {
            "Bernardi irreversible heating [W]": Q_irr_W,
            "Bernardi reversible heating [W]": Q_rev_W,
            "Total heating [W.m-3]": Q,
            "X-averaged total heating [W.m-3]": Q_av,
            "Volume-averaged total heating [W.m-3]": Q_vol_av,
            "Total heating per unit electrode-pair area [W.m-2]": Q_Wm2,
            "Total heating [W]": Q_W,
        }

    def set_rhs(self, variables):
        T_vol_av = variables["Volume-averaged cell temperature [K]"]
        Q_vol_av = variables["Volume-averaged total heating [W.m-3]"]
        Q_core_surface_vol_av = variables["Core to surface heat flux [W.m-3]"]
        rho_c_p_eff_av = variables[
            "Volume-averaged effective heat capacity [J.K-1.m-3]"
        ]

        self.rhs = {T_vol_av: (Q_vol_av - Q_core_surface_vol_av) / rho_c_p_eff_av}

    def set_initial_conditions(self, variables):
        T_vol_av = variables["Volume-averaged cell temperature [K]"]
        T_init_av = pybamm.x_average(self.param.T_init)
        self.initial_conditions = {T_vol_av: T_init_av}

    def calculate_Q_cr_W(self, current, contact_resistance):
        Q_cr_W = current**2 * contact_resistance
        return Q_cr_W

    def calculate_Q_cr_vol_av(self, current, contact_resistance, volume):
        Q_cr_W = self.calculate_Q_cr_W(current, contact_resistance)
        Q_cr_vol_av = Q_cr_W / volume
        return Q_cr_vol_av
