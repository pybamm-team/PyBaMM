#
# Class for Ordered packing transport_efficiency
#
import pybamm

from .base_transport_efficiency import BaseModel


class OrderedPacking(BaseModel):
    """Submodel for Ordered Packing transport_efficiency
    :footcite:t:`Akanni1987`, :footcite:t:`Shen2007`

    The transport efficiency of a phase with volume fraction ``eps`` is ``eps / tau``,
    with the tortuosity factor ``tau = (3 - eps) / 2``.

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
        pybamm.citations.register("Akanni1987")
        if self.component == "Electrolyte":
            tor_dict = {}
            for domain in self.options.whole_cell_domains:
                Domain = domain.capitalize()
                eps_k = variables[f"{Domain} porosity"]
                tau_k = (3 - eps_k) * 0.5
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
                    tau_k = (3 - phi_k) * 0.5
                    tor_k = phi_k / tau_k
                tor_dict[domain] = tor_k
        variables.update(self._get_standard_transport_efficiency_variables(tor_dict))

        return variables
