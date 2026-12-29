#
# Class for cation-exchange membrane transport_efficiency
#
import pybamm

from .base_transport_efficiency import BaseModel


class CationExchangeMembrane(BaseModel):
    """Submodel for Cation Exchange Membrane transport_efficiency,
    :footcite:t:`Mackie1955`, :footcite:t:`Shen2007`

    The transport efficiency of a phase with volume fraction ``eps`` is ``eps / tau``,
    with the tortuosity factor ``tau = ((2 - eps) / eps) ** 2``.

    The relation is also applied to the electrode conductivity, which should therefore
    be a bulk value. If it is already an effective value, use the
    ``"tortuosity factor"`` option instead, with the electrode tortuosity factor set to
    ``1 - porosity``.

    Parameters
    ----------
    param : parameter class
        The parameters to use for this submodel
    component : str
        The material for the model ('electrolyte' or 'electrode').
    options : dict, optional
        A dictionary of options to be passed to the model.
    """

    def __init__(self, param, component, options=None):
        super().__init__(param, component, options=options)

    def get_coupled_variables(self, variables):
        pybamm.citations.register("Shen2007")
        pybamm.citations.register("Mackie1955")
        if self.component == "Electrolyte":
            tor_dict = {}
            for domain in self.options.whole_cell_domains:
                Domain = domain.capitalize()
                eps_k = variables[f"{Domain} porosity"]
                tau_k = ((2 - eps_k) / eps_k) ** 2
                tor_k = eps_k / tau_k
                tor_dict[domain] = tor_k
        elif self.component == "Electrode":
            tor_dict = {}
            for domain in self.options.whole_cell_domains:
                if domain == "separator":
                    tor_k = pybamm.FullBroadcast(0, "separator", "current collector")
                else:
                    Domain = domain.capitalize()
                    phi_k = 1 - variables[f"{Domain} porosity"]
                    tau_k = ((2 - phi_k) / phi_k) ** 2
                    tor_k = phi_k / tau_k
                tor_dict[domain] = tor_k
        variables.update(self._get_standard_transport_efficiency_variables(tor_dict))

        return variables
