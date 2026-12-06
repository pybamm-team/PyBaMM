#
# Composite electrolyte potential employing stefan-maxwell
#
from __future__ import annotations

import pybamm

from .base_electrolyte_conductivity import BaseElectrolyteConductivity


class Composite(BaseElectrolyteConductivity):
    """
    Composite model for conservation of charge in the electrolyte, obtained by
    integrating the Stefan-Maxwell constitutive equations with the electrolyte
    current of a uniform reaction, as in :footcite:t:`BrosaPlanella2021`.

    The electrolyte current density is

    .. math::
        i_\\mathrm{e} =
        \\begin{cases}
            i_\\mathrm{app} \\dfrac{x}{L_\\mathrm{n}},
                & 0 \\leq x < L_\\mathrm{n}, \\\\
            i_\\mathrm{app},
                & L_\\mathrm{n} \\leq x < L_x - L_\\mathrm{p}, \\\\
            i_\\mathrm{app} \\dfrac{L_x - x}{L_\\mathrm{p}},
                & L_x - L_\\mathrm{p} \\leq x \\leq L_x,
        \\end{cases}

    and the electrolyte potential is

    .. math::
        \\phi_\\mathrm{e} = \\phi_\\mathrm{e}|_{x = 0}
        + \\int_0^x \\chi(c_\\mathrm{e}, T) \\frac{R T}{F}
            \\frac{\\partial \\log c_\\mathrm{e}}{\\partial s} \\, \\mathrm{d} s
        - \\int_0^x \\frac{i_\\mathrm{e}}
            {\\kappa_\\mathrm{e}(c_\\mathrm{e}, T) \\mathcal{B}} \\, \\mathrm{d} s,

    where :math:`\\chi = 2 (1 - t^+) f_\\mathrm{therm}`, :math:`\\mathcal{B}` is the
    transport efficiency, and the integrands are evaluated with the local
    electrolyte concentration and temperature. The constant
    :math:`\\phi_\\mathrm{e}|_{x = 0}` is set by the x-averaged negative electrode
    potential and surface potential difference,

    .. math::
        \\frac{1}{L_\\mathrm{n}} \\int_0^{L_\\mathrm{n}} \\phi_\\mathrm{e} \\,
        \\mathrm{d} x = \\overline{\\phi}_\\mathrm{s,n}
        - \\overline{\\Delta \\phi}_\\mathrm{n},

    or, for a half-cell, by the electrolyte potential at the lithium metal
    interface, where the integrals then start.

    Parameters
    ----------
    param : parameter class
        The parameters to use for this submodel
    domain : str, optional
        The domain in which the model holds
    options : dict, optional
        A dictionary of options to be passed to the model.
    """

    def __init__(self, param, domain=None, options=None):
        super().__init__(param, domain, options=options)
        pybamm.citations.register("BrosaPlanella2021")

    @property
    def _use_surface_form_sparsity_fixes(self) -> bool:
        return (
            self.options["surface form"] != "false"
            and self.options.electrode_types["negative"] == "porous"
            and self.domain in (None, "negative")
        )

    def get_fundamental_variables(self):
        variables = {}
        if self._use_surface_form_sparsity_fixes:
            variables["X-averaged negative electrolyte potential drop [V]"] = (
                pybamm.Variable(
                    "X-averaged negative electrolyte potential drop [V]",
                    domain="current collector",
                )
            )
            variables["X-averaged positive electrolyte potential [V]"] = (
                pybamm.Variable(
                    "X-averaged positive electrolyte potential [V]",
                    domain="current collector",
                )
            )
        return variables

    def _get_standard_potential_variables(self, phi_e_dict, variables=None):
        result = super()._get_standard_potential_variables(phi_e_dict)
        if self._use_surface_form_sparsity_fixes and variables is not None:
            key = "X-averaged positive electrolyte potential [V]"
            result[key] = variables[key]
        return result

    def _get_potential_drops(self, variables, domain, i_e_edge):
        """
        Indefinite integrals, from the left edge of a domain, of the two terms in the
        gradient of the electrolyte potential.

        Parameters
        ----------
        variables : dict
            The variables in the model.
        domain : str
            The domain to integrate over, e.g. "negative electrode".
        i_e_edge : :class:`pybamm.Symbol`
            The electrolyte current density evaluated on the edges of the domain.

        Returns
        -------
        eta_c : :class:`pybamm.Symbol`
            The integral of the concentration overpotential term.
        delta_phi_e : :class:`pybamm.Symbol`
            The integral of the ohmic term.
        """
        name = domain.split()[0]
        Name = name.capitalize()
        x = getattr(pybamm.standard_spatial_vars, f"x_{name[0]}")
        c_e = variables[f"{Name} electrolyte concentration [mol.m-3]"]
        tor = variables[f"{Name} electrolyte transport efficiency"]
        T = variables[f"{domain.capitalize()} temperature [K]"]

        eta_c = pybamm.IndefiniteIntegral(
            self.param.chiRT_over_Fc(c_e, T) * pybamm.grad(c_e), x
        )
        delta_phi_e = pybamm.IndefiniteIntegral(
            i_e_edge / (self.param.kappa_e(c_e, T) * tor), x
        )
        return eta_c, delta_phi_e

    def get_coupled_variables(self, variables):
        i_boundary_cc = variables["Current collector current density [A.m-2]"]

        L_n = self.param.n.L
        L_p = self.param.p.L
        L_x = self.param.L_x
        x_p = pybamm.standard_spatial_vars.x_p
        x_p_edge = pybamm.standard_spatial_vars.x_p_edge

        # electrolyte current, on nodes for output and on edges to be integrated
        i_e_s = pybamm.PrimaryBroadcast(i_boundary_cc, "separator")
        i_e_s_edge = pybamm.PrimaryBroadcastToEdges(i_boundary_cc, "separator")
        i_e_p = i_boundary_cc * (L_x - x_p) / L_p
        i_e_p_edge = i_boundary_cc * (L_x - x_p_edge) / L_p

        phi_e_dict = {}

        # Each domain integrates from its own left edge, so the value at the right
        # edge of the previous domain is added to keep the potential continuous
        if self.options.electrode_types["negative"] == "planar":
            i_e_n = None
            phi_e_left_s = variables[
                "Lithium metal interface electrolyte potential [V]"
            ]
            eta_c_n_av = pybamm.Scalar(0)
            delta_phi_e_n_av = pybamm.Scalar(0)
            eta_c_left_s = pybamm.Scalar(0)
            delta_phi_e_left_s = pybamm.Scalar(0)
        else:
            x_n = pybamm.standard_spatial_vars.x_n
            x_n_edge = pybamm.standard_spatial_vars.x_n_edge
            i_e_n = i_boundary_cc * x_n / L_n
            i_e_n_edge = i_boundary_cc * x_n_edge / L_n

            delta_phi_n_av = variables[
                "X-averaged negative electrode surface potential difference [V]"
            ]
            phi_s_n_av = variables["X-averaged negative electrode potential [V]"]

            eta_c_n, delta_phi_e_n = self._get_potential_drops(
                variables, "negative electrode", i_e_n_edge
            )
            if self._use_surface_form_sparsity_fixes:
                phi_e_drop_n_av = variables[
                    "X-averaged negative electrolyte potential drop [V]"
                ]
            else:
                phi_e_drop_n_av = pybamm.x_average(delta_phi_e_n - eta_c_n)
            eta_c_n_av = pybamm.x_average(eta_c_n)
            delta_phi_e_n_av = pybamm.x_average(delta_phi_e_n)

            # the constant is fixed by the x-averaged negative electrode potentials
            phi_e_left_n = phi_s_n_av - delta_phi_n_av + phi_e_drop_n_av
            phi_e_dict["negative electrode"] = phi_e_left_n + eta_c_n - delta_phi_e_n

            eta_c_left_s = pybamm.boundary_value(eta_c_n, "right")
            delta_phi_e_left_s = pybamm.boundary_value(delta_phi_e_n, "right")
            phi_e_left_s = phi_e_left_n + eta_c_left_s - delta_phi_e_left_s

        eta_c_s, delta_phi_e_s = self._get_potential_drops(
            variables, "separator", i_e_s_edge
        )
        phi_e_dict["separator"] = phi_e_left_s + eta_c_s - delta_phi_e_s

        eta_c_left_p = eta_c_left_s + pybamm.boundary_value(eta_c_s, "right")
        delta_phi_e_left_p = delta_phi_e_left_s + pybamm.boundary_value(
            delta_phi_e_s, "right"
        )
        phi_e_left_p = phi_e_left_s + pybamm.boundary_value(
            eta_c_s - delta_phi_e_s, "right"
        )

        eta_c_p, delta_phi_e_p = self._get_potential_drops(
            variables, "positive electrode", i_e_p_edge
        )
        phi_e_dict["positive electrode"] = phi_e_left_p + eta_c_p - delta_phi_e_p

        i_e = pybamm.concatenation(i_e_n, i_e_s, i_e_p)

        # split the x-averaged electrolyte overpotential into its two contributions
        eta_c_av = eta_c_left_p + pybamm.x_average(eta_c_p) - eta_c_n_av
        delta_phi_e_av = -(
            delta_phi_e_left_p + pybamm.x_average(delta_phi_e_p) - delta_phi_e_n_av
        )

        variables.update(self._get_standard_potential_variables(phi_e_dict, variables))
        variables.update(self._get_standard_current_variables(i_e))
        variables.update(self._get_split_overpotential(eta_c_av, delta_phi_e_av))

        # Override print_name
        i_e.print_name = "i_e"

        return variables

    def set_algebraic(self, variables):
        if not self._use_surface_form_sparsity_fixes:
            return
        phi_e_drop_n_av = variables[
            "X-averaged negative electrolyte potential drop [V]"
        ]
        i_boundary_cc = variables["Current collector current density [A.m-2]"]
        i_e_n_edge = (
            i_boundary_cc * pybamm.standard_spatial_vars.x_n_edge / self.param.n.L
        )
        eta_c_n, delta_phi_e_n = self._get_potential_drops(
            variables, "negative electrode", i_e_n_edge
        )
        self.algebraic[phi_e_drop_n_av] = phi_e_drop_n_av - pybamm.x_average(
            delta_phi_e_n - eta_c_n
        )

        phi_e_p_av = variables["X-averaged positive electrolyte potential [V]"]
        phi_e_p = variables["Positive electrolyte potential [V]"]
        phi_e_p_av_expr = pybamm.x_average(phi_e_p)
        self.algebraic[phi_e_p_av] = phi_e_p_av - phi_e_p_av_expr

    def set_initial_conditions(self, variables):
        if not self._use_surface_form_sparsity_fixes:
            return
        phi_e_drop_n_av = variables[
            "X-averaged negative electrolyte potential drop [V]"
        ]
        self.initial_conditions[phi_e_drop_n_av] = pybamm.Scalar(0)

        phi_e_p_av = variables["X-averaged positive electrolyte potential [V]"]
        self.initial_conditions[phi_e_p_av] = -self.param.n.prim.U_init
