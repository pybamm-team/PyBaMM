#
# Base class for thermal effects
#
import numpy as np

import pybamm


class BaseThermal(pybamm.BaseSubModel):
    """
    Base class for thermal effects

    Parameters
    ----------
    param : parameter class
        The parameters to use for this submodel
    options : dict, optional
        A dictionary of options to be passed to the model.
    """

    def __init__(self, param, options=None, x_average=False):
        super().__init__(param, options=options)
        self.use_lumped_thermal_capacity = self.options.get(
            "use lumped thermal capacity", "false"
        )
        self.x_average = x_average
        # boundary conditions for the OCPs whose gradients the heat of mixing takes
        self._heat_of_mixing_bcs = {}

    def _get_standard_fundamental_variables(self, T_dict):
        """
        Note: here we explicitly pass in the averages for the temperature as computing
        the average temperature in `BaseThermal` using `self._x_average` requires a
        workaround to avoid raising a `ModelError` (as the key in the equation
        dict gets modified).

        For more information about this method in general,
        see :meth:`pybamm.base_submodel._get_standard_fundamental_variables`
        """

        # The variable T is the concatenation of the temperature in the middle domains
        # (e.g. negative electrode, separator and positive electrode for a full cell),
        # excluding current collectors, for use in the electrochemical models
        T_mid = [T_dict[k] for k in self.options.whole_cell_domains]
        T = pybamm.concatenation(*T_mid)

        # Get the ambient temperature, which can be specified as a function of space
        # (y, z) only and time
        y = pybamm.standard_spatial_vars.y
        z = pybamm.standard_spatial_vars.z
        T_amb = self.param.T_amb(y, z, pybamm.t)
        T_amb_av = self._yz_average(T_amb)

        variables = {
            "Ambient temperature [K]": T_amb,
            "Volume-averaged ambient temperature [K]": T_amb_av,
            "Cell temperature [K]": T,
        }
        for name, var in T_dict.items():
            Name = name.capitalize()
            variables[f"{Name} temperature [K]"] = var
            if name in ["negative electrode", "separator", "positive electrode"]:
                variables[f"X-averaged {name} temperature [K]"] = pybamm.x_average(var)

        # Calculate temperatures in Celsius
        variables_Kelvin = variables.copy()
        for name_K, var in variables_Kelvin.items():
            name_C = name_K.replace("[K]", "[C]")
            variables.update({name_C: var - 273.15})

        return variables

    def _get_standard_coupled_variables(self, variables):
        # Ohmic heating in solid
        i_s_p = variables["Positive electrode current density [A.m-2]"]
        phi_s_p = variables["Positive electrode potential [V]"]
        Q_ohm_s_cn, Q_ohm_s_cp = self._current_collector_heating(variables)
        if self.options.electrode_types["negative"] == "planar":
            i_boundary_cc = variables["Current collector current density [A.m-2]"]
            T_n = variables["Negative electrode temperature [K]"]
            Q_ohm_s_n = i_boundary_cc**2 / self.param.n.sigma(None, T_n)
        else:
            i_s_n = variables["Negative electrode current density [A.m-2]"]
            phi_s_n = variables["Negative electrode potential [V]"]
            Q_ohm_s_n = -pybamm.inner(i_s_n, pybamm.grad(phi_s_n))
        Q_ohm_s_s = pybamm.FullBroadcast(0, ["separator"], "current collector")
        Q_ohm_s_p = -pybamm.inner(i_s_p, pybamm.grad(phi_s_p))
        Q_ohm_s = pybamm.concatenation(Q_ohm_s_n, Q_ohm_s_s, Q_ohm_s_p)

        # Ohmic heating in electrolyte
        # TODO: change full stefan-maxwell conductivity so that i_e is always
        # a Concatenation
        i_e = variables["Electrolyte current density [A.m-2]"]
        # Special case for half cell -- i_e has to be a concatenation for this to work due to a mismatch with Q_ohm, so we make a new i_e which is a concatenation.
        if (not isinstance(i_e, pybamm.Concatenation)) and (
            self.options.electrode_types["negative"] == "planar"
        ):
            i_e = self._get_i_e_for_half_cell_thermal(variables)

        phi_e = variables["Electrolyte potential [V]"]
        if isinstance(i_e, pybamm.Concatenation):
            # compute by domain if possible
            phi_e_s = variables["Separator electrolyte potential [V]"]
            phi_e_p = variables["Positive electrolyte potential [V]"]
            if self.options.electrode_types["negative"] == "planar":
                i_e_s, i_e_p = i_e.orphans
                Q_ohm_e_n = pybamm.FullBroadcast(
                    0, ["negative electrode"], "current collector"
                )
            else:
                i_e_n, i_e_s, i_e_p = i_e.orphans
                phi_e_n = variables["Negative electrolyte potential [V]"]
                Q_ohm_e_n = -pybamm.inner(i_e_n, pybamm.grad(phi_e_n))
            Q_ohm_e_s = -pybamm.inner(i_e_s, pybamm.grad(phi_e_s))
            Q_ohm_e_p = -pybamm.inner(i_e_p, pybamm.grad(phi_e_p))
            Q_ohm_e = pybamm.concatenation(Q_ohm_e_n, Q_ohm_e_s, Q_ohm_e_p)
        else:
            # else compute using i_e across all domains
            if self.options.electrode_types["negative"] == "planar":
                Q_ohm_e_n = pybamm.FullBroadcast(
                    0, ["negative electrode"], "current collector"
                )
                Q_ohm_e_s_p = -pybamm.inner(i_e, pybamm.grad(phi_e))
                Q_ohm_e = pybamm.concatenation(Q_ohm_e_n, Q_ohm_e_s_p)
            else:
                Q_ohm_e = -pybamm.inner(i_e, pybamm.grad(phi_e))

        # Total Ohmic heating
        Q_ohm = Q_ohm_s + Q_ohm_e

        # Electrochemical heating (by electrode and phase)
        num_phases = int(self.options.positive["particle phases"])
        phase_names = [""]
        if num_phases > 1:
            phase_names = ["primary ", "secondary "]
        ocp_options = self.options.positive["open-circuit potential"]
        if isinstance(ocp_options, str):
            # a single option applies to every phase
            ocp_options = (ocp_options,) * len(phase_names)

        Q_rxn_p, Q_rev_p, Q_hys_p = 0, 0, 0
        T_p = variables["Positive electrode temperature [K]"]
        for phase, ocp_option in zip(phase_names, ocp_options, strict=False):
            if self._is_size_distribution("positive", phase):
                q_rxn, q_rev, q_hys = self._size_distribution_heating(
                    variables, "positive", phase, ocp_option
                )
                Q_rxn_p += q_rxn
                Q_rxn_p += self._side_reaction_heating(variables, "positive", phase)
                Q_rev_p += q_rev
                Q_hys_p += q_hys
                continue
            a_j_p = variables[
                f"Positive electrode {phase}volumetric interfacial current density [A.m-3]"
            ]
            eta_r_p = variables[f"Positive electrode {phase}reaction overpotential [V]"]
            eta_sei_p = variables[
                f"Positive electrode {phase}SEI film overpotential [V]"
            ]
            # Irreversible heating. eta_r is the kinetic overpotential net of the
            # film drop, so eta_r - eta_sei adds the resistive loss in the SEI film
            Q_rxn_p += a_j_p * (eta_r_p - eta_sei_p)
            Q_rxn_p += self._side_reaction_heating(variables, "positive", phase)
            # Reversible electrochemical heating
            dUdT_p = variables[f"Positive electrode {phase}entropic change [V.K-1]"]
            Q_rev_p += a_j_p * T_p * dUdT_p
            # Hysteresis electrochemical heating
            if ocp_option == "single":
                V_hys_p = 0
            else:
                pybamm.citations.register("Wycisk2023")
                U_p = variables[f"Positive electrode {phase}open-circuit potential [V]"]
                U_eq_p = variables[
                    f"Positive electrode {phase}equilibrium open-circuit potential [V]"
                ]
                V_hys_p = U_p - U_eq_p
            i_vol_p = variables[
                f"Positive electrode {phase}volumetric interfacial current density [A.m-3]"
            ]
            Q_hys_p += i_vol_p * V_hys_p

        num_phases = int(self.options.negative["particle phases"])
        phase_names = [""]
        if num_phases > 1:
            phase_names = ["primary ", "secondary "]
        ocp_options = self.options.negative["open-circuit potential"]
        if isinstance(ocp_options, str):
            # a single option applies to every phase
            ocp_options = (ocp_options,) * len(phase_names)

        if self.options.electrode_types["negative"] == "planar":
            # The total current splits between lithium plating and SEI growth
            j_pl = variables["Lithium metal plating current density [A.m-2]"]
            eta_r_n = variables["Lithium metal interface reaction overpotential [V]"]
            eta_sei_n = variables["Negative electrode SEI film overpotential [V]"]
            Q_rxn_n = j_pl * (eta_r_n - eta_sei_n)
            if self.options.negative["SEI"] not in ["none", "constant"]:
                j_sei = variables[
                    "Negative electrode SEI interfacial current density [A.m-2]"
                ]
                delta_phi_n = variables[
                    "Lithium metal interface surface potential difference [V]"
                ]
                Q_rxn_n += j_sei * (delta_phi_n - self.param.n.prim.U_sei)
            Q_rxn_n = pybamm.PrimaryBroadcast(
                Q_rxn_n / self.param.n.L,
                ["negative electrode"],
                "current collector",
            )
            Q_rev_n = pybamm.FullBroadcast(
                0, ["negative electrode"], "current collector"
            )
            Q_hys_n = pybamm.FullBroadcast(
                0, ["negative electrode"], "current collector"
            )
        else:
            T_n = variables["Negative electrode temperature [K]"]
            Q_rxn_n, Q_rev_n, Q_hys_n = 0, 0, 0
            for phase, ocp_option in zip(phase_names, ocp_options, strict=False):
                if self._is_size_distribution("negative", phase):
                    q_rxn, q_rev, q_hys = self._size_distribution_heating(
                        variables, "negative", phase, ocp_option
                    )
                    Q_rxn_n += q_rxn
                    Q_rxn_n += self._side_reaction_heating(variables, "negative", phase)
                    Q_rev_n += q_rev
                    Q_hys_n += q_hys
                    continue
                a_j_n = variables[
                    f"Negative electrode {phase}volumetric interfacial current density [A.m-3]"
                ]
                eta_r_n = variables[
                    f"Negative electrode {phase}reaction overpotential [V]"
                ]
                eta_sei_n = variables[
                    f"Negative electrode {phase}SEI film overpotential [V]"
                ]
                # Irreversible heating. eta_r is the kinetic overpotential net of the
                # film drop, so eta_r - eta_sei adds the resistive loss in the SEI film
                Q_rxn_n += a_j_n * (eta_r_n - eta_sei_n)
                Q_rxn_n += self._side_reaction_heating(variables, "negative", phase)
                # Reversible electrochemical heating
                dUdT_n = variables[f"Negative electrode {phase}entropic change [V.K-1]"]
                Q_rev_n += a_j_n * T_n * dUdT_n
                # Hysteresis electrochemical heating
                if ocp_option == "single":
                    V_hys_n = 0
                else:
                    pybamm.citations.register("Wycisk2023")
                    U_n = variables[
                        f"Negative electrode {phase}open-circuit potential [V]"
                    ]
                    U_eq_n = variables[
                        f"Negative electrode {phase}equilibrium open-circuit potential [V]"
                    ]
                    V_hys_n = U_n - U_eq_n
                i_vol_n = variables[
                    f"Negative electrode {phase}volumetric interfacial current density [A.m-3]"
                ]
                Q_hys_n += i_vol_n * V_hys_n

        # Irreversible electrochemical heating
        Q_rxn = pybamm.concatenation(
            Q_rxn_n, pybamm.FullBroadcast(0, "separator", "current collector"), Q_rxn_p
        )

        # Reversible electrochemical heating
        Q_rev = pybamm.concatenation(
            Q_rev_n, pybamm.FullBroadcast(0, "separator", "current collector"), Q_rev_p
        )

        # Heat of mixing
        Q_mix_s_n, Q_mix_s_s, Q_mix_s_p = self._heat_of_mixing(variables)
        Q_mix = pybamm.concatenation(Q_mix_s_n, Q_mix_s_s, Q_mix_s_p)

        # Heating due to hysteresis
        Q_hys = pybamm.concatenation(
            Q_hys_n, pybamm.FullBroadcast(0, "separator", "current collector"), Q_hys_p
        )

        # The contact resistance lumps unresolved series resistances, so its heat has
        # no location and is spread uniformly over the electrode stack
        if self.options["contact resistance"] == "true":
            I = variables["Current [A]"]
            T_vol_av = variables["Volume-averaged cell temperature [K]"]
            V_stack = (
                self.param.n_electrodes_parallel
                * self.param.L_y
                * self.param.L_z
                * self.param.L_x
            )
            Q_cr = I**2 * self.param.R_contact(T_vol_av) / V_stack
        else:
            Q_cr = pybamm.Scalar(0)
        Q_cr = pybamm.FullBroadcast(Q_cr, Q_ohm.domain, "current collector")

        # Total heating
        Q = Q_ohm + Q_rxn + Q_rev + Q_mix + Q_hys + Q_cr

        # Compute the X-average over the entire cell, including current collectors
        # Note: this can still be a function of y and z for higher-dimensional pouch
        # cell models
        Q_ohm_av = self._x_average(Q_ohm, Q_ohm_s_cn, Q_ohm_s_cp)
        Q_rxn_av = self._x_average(Q_rxn, 0, 0)
        Q_rev_av = self._x_average(Q_rev, 0, 0)
        Q_mix_av = self._x_average(Q_mix, 0, 0)
        Q_hys_av = self._x_average(Q_hys, 0, 0)
        Q_cr_av = self._x_average(Q_cr, 0, 0)
        Q_av = self._x_average(Q, Q_ohm_s_cn, Q_ohm_s_cp)

        # Compute the integrated heat source per unit simulated electrode-pair area
        # in W.m-2. Note: this can still be a function of y and z for
        # higher-dimensional pouch cell models
        Q_ohm_Wm2 = Q_ohm_av * self.param.L
        Q_rxn_Wm2 = Q_rxn_av * self.param.L
        Q_rev_Wm2 = Q_rev_av * self.param.L
        Q_mix_Wm2 = Q_mix_av * self.param.L
        Q_hys_Wm2 = Q_hys_av * self.param.L
        Q_cr_Wm2 = Q_cr_av * self.param.L
        Q_Wm2 = Q_av * self.param.L

        # Now average over the electrode height and width
        Q_ohm_Wm2_av = self._yz_average(Q_ohm_Wm2)
        Q_rxn_Wm2_av = self._yz_average(Q_rxn_Wm2)
        Q_rev_Wm2_av = self._yz_average(Q_rev_Wm2)
        Q_mix_Wm2_av = self._yz_average(Q_mix_Wm2)
        Q_hys_Wm2_av = self._yz_average(Q_hys_Wm2)
        Q_cr_Wm2_av = self._yz_average(Q_cr_Wm2)
        Q_Wm2_av = self._yz_average(Q_Wm2)

        # Compute total heat source terms (in W) over the *entire cell volume*, not
        # the product of electrode height * electrode width * electrode stack thickness
        # Note: we multiply by the number of electrode pairs, since the Q_xx_Wm2_av
        # variables are per electrode pair
        n_elec = self.param.n_electrodes_parallel
        A = self.param.L_y * self.param.L_z  # *modelled* electrode area
        Q_ohm_W = Q_ohm_Wm2_av * n_elec * A
        Q_rxn_W = Q_rxn_Wm2_av * n_elec * A
        Q_rev_W = Q_rev_Wm2_av * n_elec * A
        Q_mix_W = Q_mix_Wm2_av * n_elec * A
        Q_hys_W = Q_hys_Wm2_av * n_elec * A
        Q_cr_W = Q_cr_Wm2_av * n_elec * A
        Q_W = Q_Wm2_av * n_elec * A

        # Compute volume-averaged heat source terms over the *entire cell volume*, not
        # the product of electrode height * electrode width * electrode stack thickness
        V = self.param.V_cell  # *actual* cell volume
        Q_ohm_vol_av = Q_ohm_W / V
        Q_rxn_vol_av = Q_rxn_W / V
        Q_rev_vol_av = Q_rev_W / V
        Q_mix_vol_av = Q_mix_W / V
        Q_hys_vol_av = Q_hys_W / V
        Q_cr_vol_av = Q_cr_W / V
        Q_vol_av = Q_W / V

        # Add lumped heat capacity if option is enabled
        if self.use_lumped_thermal_capacity == "true":
            rho_c_p_eff_av = self.param.cell_heat_capacity
        else:
            # Effective heat capacity
            T_vol_av = variables["Volume-averaged cell temperature [K]"]
            rho_c_p_eff_av = self.param.rho_c_p_eff(T_vol_av)

        variables.update(
            {
                # Ohmic
                "Ohmic heating [W.m-3]": Q_ohm,
                "X-averaged Ohmic heating [W.m-3]": Q_ohm_av,
                "Volume-averaged Ohmic heating [W.m-3]": Q_ohm_vol_av,
                "Volume-averaged heat of mixing [W.m-3]": Q_mix_vol_av,
                "Ohmic heating per unit electrode-pair area [W.m-2]": Q_ohm_Wm2,
                "Ohmic heating [W]": Q_ohm_W,
                # Irreversible
                "Irreversible electrochemical heating [W.m-3]": Q_rxn,
                "X-averaged irreversible electrochemical heating [W.m-3]": Q_rxn_av,
                "Volume-averaged irreversible electrochemical heating "
                + "[W.m-3]": Q_rxn_vol_av,
                "Irreversible electrochemical heating per unit "
                + "electrode-pair area [W.m-2]": Q_rxn_Wm2,
                "Irreversible electrochemical heating [W]": Q_rxn_W,
                # Reversible
                "Reversible heating [W.m-3]": Q_rev,
                "X-averaged reversible heating [W.m-3]": Q_rev_av,
                "Volume-averaged reversible heating [W.m-3]": Q_rev_vol_av,
                "Reversible heating per unit electrode-pair area [W.m-2]": Q_rev_Wm2,
                "Reversible heating [W]": Q_rev_W,
                # Mixing
                "Heat of mixing [W.m-3]": Q_mix,
                "X-averaged heat of mixing [W.m-3]": Q_mix_av,
                "Volume-averaged heating of mixing [W.m-3]": Q_mix_vol_av,
                "Heat of mixing per unit electrode-pair area [W.m-2]": Q_mix_Wm2,
                "Heat of mixing [W]": Q_mix_W,
                # Hysteresis
                "Hysteresis electrochemical heating [W.m-3]": Q_hys,
                "X-averaged hysteresis electrochemical heating [W.m-3]": Q_hys_av,
                "Volume-averaged hysteresis electrochemical heating [W.m-3]": Q_hys_vol_av,
                "Hysteresis electrochemical heating per unit electrode-pair area [W.m-2]": Q_hys_Wm2,
                "Hysteresis electrochemical heating [W]": Q_hys_W,
                # Contact resistance
                "Contact resistance heating [W.m-3]": Q_cr,
                "X-averaged contact resistance heating [W.m-3]": Q_cr_av,
                "Volume-averaged contact resistance heating [W.m-3]": Q_cr_vol_av,
                "Contact resistance heating per unit electrode-pair area [W.m-2]": Q_cr_Wm2,
                "Contact resistance heating [W]": Q_cr_W,
                # Total
                "Total heating [W.m-3]": Q,
                "X-averaged total heating [W.m-3]": Q_av,
                "Volume-averaged total heating [W.m-3]": Q_vol_av,
                "Total heating per unit electrode-pair area [W.m-2]": Q_Wm2,
                "Total heating [W]": Q_W,
                # Current collector
                "Negative current collector Ohmic heating [W.m-3]": Q_ohm_s_cn,
                "Positive current collector Ohmic heating [W.m-3]": Q_ohm_s_cp,
                # Effective heat capacity
                "Volume-averaged effective heat capacity [J.K-1.m-3]": rho_c_p_eff_av,
                "Cell thermal volume [m3]": V,
            }
        )
        return variables

    def _current_collector_heating(self, variables):
        """Compute Ohmic heating in current collectors."""
        cc_dimension = self.options["dimensionality"]

        # Compute the Ohmic heating for 0D current collectors
        if cc_dimension == 0:
            i_boundary_cc = variables["Current collector current density [A.m-2]"]
            Q_s_cn = i_boundary_cc**2 / self.param.n.sigma_cc
            Q_s_cp = i_boundary_cc**2 / self.param.p.sigma_cc
        # Otherwise we compute the Ohmic heating for 1 or 2D current collectors
        # In this limit the current flow is all in the y,z direction in the current
        # collectors
        elif cc_dimension in [1, 2]:
            phi_s_cn = variables["Negative current collector potential [V]"]
            phi_s_cp = variables["Positive current collector potential [V]"]
            # TODO: implement grad_squared in other spatial methods so that the
            # if statement can be removed
            if cc_dimension == 1:
                Q_s_cn = self.param.n.sigma_cc * pybamm.inner(
                    pybamm.grad(phi_s_cn), pybamm.grad(phi_s_cn)
                )
                Q_s_cp = self.param.p.sigma_cc * pybamm.inner(
                    pybamm.grad(phi_s_cp), pybamm.grad(phi_s_cp)
                )
            elif cc_dimension == 2:
                # Inner not implemented in 2D -- have to call grad_squared directly
                Q_s_cn = self.param.n.sigma_cc * pybamm.grad_squared(phi_s_cn)
                Q_s_cp = self.param.p.sigma_cc * pybamm.grad_squared(phi_s_cp)
        return Q_s_cn, Q_s_cp

    def _is_size_distribution(self, domain, phase_name):
        phase = phase_name.strip() or "primary"
        domain_options = getattr(self.options, domain)
        return getattr(domain_options, phase)["particle size"] == "distribution"

    def _size_distribution_heating(self, variables, domain, phase_name, ocp_option):
        """
        Reaction, reversible and hysteresis heating for a particle-size distribution,
        integrating the size-dependent current, OCP and entropic change against the
        area-weighted distribution rather than multiplying their size averages
        """
        Domain = domain.capitalize()
        phase_param = self.param.domain_params[domain].phase_params[
            phase_name.strip() or "primary"
        ]
        size_domain = [f"{domain} {phase_name}particle size"]
        a = variables[
            f"{Domain} electrode {phase_name}surface area to volume ratio [m-1]"
        ]
        f_a = variables[
            f"{phase_param.phase_prefactor}{Domain} area-weighted {phase_name}"
            "particle-size distribution [m-1]"
        ]
        j = variables[
            f"{Domain} electrode {phase_name}interfacial current density "
            "distribution [A.m-2]"
        ]
        U = variables[
            f"{Domain} electrode {phase_name}open-circuit potential distribution [V]"
        ]
        sto_surf = variables[
            f"{Domain} {phase_name}particle surface stoichiometry distribution"
        ]
        delta_phi = pybamm.PrimaryBroadcast(
            variables[f"{Domain} electrode surface potential difference [V]"],
            size_domain,
        )
        T = pybamm.PrimaryBroadcast(
            variables[f"{Domain} electrode temperature [K]"], size_domain
        )
        dUdT = phase_param.dUdT(sto_surf)
        if ocp_option == "single":
            V_hys = 0
        else:
            U_eq = variables[
                f"{Domain} electrode {phase_name}equilibrium open-circuit potential "
                "distribution [V]"
            ]
            if U_eq.domains["secondary"] != [f"{domain} electrode"]:
                U_eq = pybamm.SecondaryBroadcast(U_eq, [f"{domain} electrode"])
            V_hys = U - U_eq

        def size_integral(q):
            integrand = a * f_a * j * q
            R = pybamm.SpatialVariable("R", domains=integrand.domains)
            return pybamm.Integral(integrand, R)

        # delta_phi - U is the kinetic and SEI film loss, as eta_r - eta_sei for a
        # single size
        Q_rxn = size_integral(delta_phi - U)
        Q_rev = size_integral(T * dUdT)
        Q_hys = size_integral(V_hys) if ocp_option != "single" else 0 * Q_rxn
        return Q_rxn, Q_rev, Q_hys

    def _side_reaction_heating(self, variables, domain, phase_name):
        """
        Irreversible heating from SEI growth and lithium plating in a porous
        electrode, as each side-reaction current times ``delta_phi - U`` for that
        reaction, which includes any SEI film drop.
        """
        Domain = domain.capitalize()
        phase = phase_name.strip() or "primary"
        domain_options = getattr(self.options, domain)
        phase_options = getattr(domain_options, phase)
        delta_phi = variables[f"{Domain} electrode surface potential difference [V]"]
        prefix = f"{Domain} electrode {phase_name}"
        suffix = "volumetric interfacial current density [A.m-3]"

        Q = 0
        if phase_options["SEI"] not in ["none", "constant"]:
            U_sei = self.param.domain_params[domain].phase_params[phase].U_sei
            reactions = ["SEI"]
            if domain_options["SEI on cracks"] == "true":
                reactions.append("SEI on cracks")
            for reaction in reactions:
                a_j_sei = variables[f"{prefix}{reaction} {suffix}"]
                Q += a_j_sei * (delta_phi - U_sei)
        if phase_options["lithium plating"] != "none":
            # Lithium plating has zero open-circuit potential
            a_j_pl = variables[f"{prefix}lithium plating {suffix}"]
            Q += a_j_pl * delta_phi
        return Q

    def _phase_heat_of_mixing(self, variables, domain, phase_name, phase_param):
        """
        Compute the heat of mixing source term for a single particle phase.

        The OCP is the phase's equilibrium OCP, the same one the hysteresis heat is
        referenced to, not the hysteresis-weighted OCP that sets the voltage. Energy
        only balances if both heat sources share that reference.
        """
        phase_options = getattr(getattr(self.options, domain), phase_param.phase)
        if phase_options["particle"] == "uniform profile":
            # no concentration gradient, so nothing to mix
            return pybamm.FullBroadcast(0, [f"{domain} electrode"], "current collector")
        pybamm.citations.register("Richardson2021")
        Domain = domain.capitalize()
        F = pybamm.constants.F.value
        a = variables[
            f"{Domain} electrode {phase_name}surface area to volume ratio [m-1]"
        ]
        if phase_options["particle size"] == "distribution":
            return self._phase_heat_of_mixing_distribution(
                variables, domain, phase_name, phase_param, a
            )
        R = variables[f"{Domain} {phase_name}particle radius [m]"]
        N = a / (4 * np.pi * R**2)
        prefix = f"X-averaged {domain}" if self.x_average else Domain
        c = variables[f"{prefix} {phase_name}particle concentration [mol.m-3]"]
        T = variables[f"{prefix} electrode temperature [K]"]
        N_s = variables[f"{prefix} {phase_name}particle flux [mol.m-2.s-1]"]
        T_part = pybamm.PrimaryBroadcast(T, [f"{domain} {phase_name}particle"])
        U_eq = phase_param.U(c / phase_param.c_max, T_part)
        if phase_options["particle"] in ["quadratic profile", "quartic profile"]:
            # c is a polynomial in r on the nodes, so take dU/dr in closed form; a
            # finite-volume gradient doesn't apply
            r = pybamm.SpatialVariable(
                f"r_{domain[0]}", domains=c.domains, coord_sys="spherical polar"
            )
            integrand_r = -N_s * U_eq.diff(r)
        else:
            U_surf = phase_param.U(pybamm.surf(c) / phase_param.c_max, T)
            integrand_r = self._flux_form_mixing_integrand(N_s, U_eq, U_surf)
            if not self.x_average:
                # the particle mesh spans [0, R_typ]; a particle of radius R is that
                # mesh scaled by R / R_typ and dissipates R / R_typ times its integral
                N = N * R / phase_param.R_typ
        integration_variable_r = [
            pybamm.SpatialVariable("r", domain=integrand_r.domain)
        ]
        integral_r = pybamm.Integral(integrand_r, integration_variable_r)
        return -F * N * integral_r

    def _phase_heat_of_mixing_distribution(
        self, variables, domain, phase_name, phase_param, a
    ):
        """
        Heat of mixing for a particle-size distribution. Every size shares one
        particle mesh r in [0, R_typ], so a particle of radius R is the mesh scaled
        by s = R / R_typ and dissipates s times the mesh integral. Sizes are
        weighted by their number density a f_a(R) / (4 pi R^2).
        """
        Domain = domain.capitalize()
        F = pybamm.constants.F.value
        prefactor = phase_param.phase_prefactor
        if self.x_average:
            c = variables[
                f"X-averaged {domain} {phase_name}particle concentration "
                "distribution [mol.m-3]"
            ]
            T = variables[f"X-averaged {domain} electrode temperature [K]"]
            R = variables[f"X-averaged {domain} {phase_name}particle sizes [m]"]
            f_a = variables[
                f"X-averaged {domain} area-weighted {phase_name}particle-size "
                "distribution [m-1]"
            ]
        else:
            c = variables[
                f"{Domain} {phase_name}particle concentration distribution [mol.m-3]"
            ]
            T = variables[f"{Domain} electrode temperature [K]"]
            R = variables[f"{prefactor}{Domain} {phase_name}particle sizes [m]"]
            f_a = variables[
                f"{prefactor}{Domain} area-weighted {phase_name}particle-size "
                "distribution [m-1]"
            ]
        flux_prefix = f"X-averaged {domain}" if self.x_average else Domain
        N_s = variables[
            f"{flux_prefix} {phase_name}particle flux distribution [mol.m-2.s-1]"
        ]
        T_size = pybamm.PrimaryBroadcast(T, [f"{domain} {phase_name}particle size"])
        T_part = pybamm.PrimaryBroadcast(T_size, [f"{domain} {phase_name}particle"])
        U_eq = phase_param.U(c / phase_param.c_max, T_part)
        U_surf = phase_param.U(pybamm.surf(c) / phase_param.c_max, T_size)
        integrand_r = self._flux_form_mixing_integrand(N_s, U_eq, U_surf)
        integral_r = pybamm.Integral(
            integrand_r, [pybamm.SpatialVariable("r", domain=integrand_r.domain)]
        )
        integrand_R = f_a / (4 * np.pi * R**2) * (R / phase_param.R_typ) * integral_r
        integral_R = pybamm.Integral(
            integrand_R, [pybamm.SpatialVariable("R", domains=integrand_R.domains)]
        )
        if self.x_average:
            integral_R = pybamm.PrimaryBroadcast(integral_R, [f"{domain} electrode"])
        return -F * a * integral_R

    def _flux_form_mixing_integrand(self, N_s, U_eq, U_surf):
        """
        Dissipation density D (dc/dr)^2 dU/dc written as -N . grad(U). The surface
        gradient of c is the flux divided by the diffusivity extrapolated to the
        surface, which can pass through zero, whereas N is finite there and the last
        half-cell sees U drop to U(c_surf), the OCP the reaction heat uses
        """
        self._heat_of_mixing_bcs[U_eq] = {
            "left": (pybamm.Scalar(0), "Neumann"),
            "right": (U_surf, "Dirichlet"),
        }
        # Multiply on faces so radial integration preserves the discrete energy balance.
        return -N_s * pybamm.grad(U_eq)

    def set_boundary_conditions(self, variables):
        self.boundary_conditions.update(self._heat_of_mixing_bcs)

    def _electrode_heat_of_mixing(self, variables, domain):
        """Sum the heat of mixing over the particle phases of one electrode."""
        electrode_param = self.param.domain_params[domain]
        phases = self.options.phases[domain]
        names = [""] if len(phases) == 1 else [f"{phase} " for phase in phases]
        return sum(
            self._phase_heat_of_mixing(
                variables, domain, name, electrode_param.phase_params[phase]
            )
            for name, phase in zip(names, phases, strict=True)
        )

    def _heat_of_mixing(self, variables):
        """Compute heat of mixing source terms."""

        if self.options["heat of mixing"] == "true":
            # Compute heat of mixing in negative electrode
            if self.options.electrode_types["negative"] == "planar":
                Q_mix_s_n = pybamm.FullBroadcast(
                    0, ["negative electrode"], "current collector"
                )
            else:
                Q_mix_s_n = self._electrode_heat_of_mixing(variables, "negative")

            # Compute heat of mixing in positive electrode
            Q_mix_s_p = self._electrode_heat_of_mixing(variables, "positive")
            Q_mix_s_s = pybamm.FullBroadcast(0, ["separator"], "current collector")
        else:
            Q_mix_s_n = pybamm.FullBroadcast(
                0, ["negative electrode"], "current collector"
            )
            Q_mix_s_p = pybamm.FullBroadcast(
                0, ["positive electrode"], "current collector"
            )
            Q_mix_s_s = pybamm.FullBroadcast(0, ["separator"], "current collector")

        return Q_mix_s_n, Q_mix_s_s, Q_mix_s_p

    def _x_average(self, var, var_cn, var_cp):
        """
        Computes the X-average over the whole cell (including current collectors)
        from the variable in the cell (negative electrode, separator,
        positive electrode), negative current collector, and positive current
        collector.
        Note: we do this as we cannot create a single variable which is
        the concatenation [var_cn, var, var_cp] since var_cn and var_cp share the
        same domain. (In the N+1D formulation the current collector variables are
        assumed independent of x, so we do not make the distinction between negative
        and positive current collectors in the geometry).
        """
        out = (
            self.param.n.L_cc * var_cn
            + self.param.L_x * pybamm.x_average(var)
            + self.param.p.L_cc * var_cp
        ) / self.param.L
        return out

    def _yz_average(self, var):
        """Computes the y-z average."""
        # TODO: change the behaviour of z_average and yz_average so the if statement
        # can be removed
        if self.options["dimensionality"] in [0, 1]:
            return pybamm.z_average(var)
        elif self.options["dimensionality"] == 2:
            return pybamm.yz_average(var)

    def _get_i_e_for_half_cell_thermal(self, variables):
        c_e_s = variables["Separator electrolyte concentration [mol.m-3]"]
        c_e_p = variables["Positive electrolyte concentration [mol.m-3]"]
        grad_phi_e_s = variables["Gradient of separator electrolyte potential [V.m-1]"]
        grad_phi_e_p = variables["Gradient of positive electrolyte potential [V.m-1]"]
        grad_c_e_s = pybamm.grad(c_e_s)
        grad_c_e_p = pybamm.grad(c_e_p)
        T_s = variables["Separator temperature [K]"]
        T_p = variables["Positive electrode temperature [K]"]
        tor_s = variables["Separator electrolyte transport efficiency"]
        tor_p = variables["Positive electrolyte transport efficiency"]
        i_e_s = (self.param.kappa_e(c_e_s, T_s) * tor_s) * (
            self.param.chiRT_over_Fc(c_e_s, T_s) * grad_c_e_s - grad_phi_e_s
        )
        i_e_p = (self.param.kappa_e(c_e_p, T_p) * tor_p) * (
            self.param.chiRT_over_Fc(c_e_p, T_p) * grad_c_e_p - grad_phi_e_p
        )
        i_e = pybamm.concatenation(i_e_s, i_e_p)
        return i_e
