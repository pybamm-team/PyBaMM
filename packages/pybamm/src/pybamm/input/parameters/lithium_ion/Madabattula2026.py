import pybamm
from pybamm.input.parameters.lithium_ion import OKane2022


def _ec_diffusivity():
    """
    EC diffusivity in the SEI [m2.s-1], with the Arrhenius temperature dependence given
    in Table 1 of :footcite:t:`Madabattula2026`.

    The SEI submodel reads this value as a scalar parameter, not as a function of the
    cell temperature, so the dependence is on the ambient temperature.
    """
    D_ref = 6e-20
    E_D = 10000
    T_amb = pybamm.Parameter("Ambient temperature [K]")
    return D_ref * pybamm.exp(E_D / pybamm.constants.R * (1 / 298.15 - 1 / T_amb))


# Call dict via a function to avoid errors when editing in place
def get_parameter_values():
    """
    LG M50 degradation parameters from the preprint :footcite:t:`Madabattula2026`:
    its Table 1 values on top of the :footcite:t:`OKane2022` set.

    .. note::
        Tuned to the data sheet cycle life and published degradation mode trends, not
        validated against independent ageing data. The contact resistance needs the
        option ``"contact resistance": "true"``, which the preprint does not list.

    Examples
    --------
    The options the values were tuned with:

    >>> options = {
    ...     "thermal": "lumped",
    ...     "lithium plating": "irreversible",
    ...     "SEI": "ec reaction limited",
    ...     "SEI film resistance": "average",
    ...     "SEI porosity change": "true",
    ...     "loss of active material": "stress-driven",
    ...     "particle mechanics": "swelling only",
    ... }
    """
    values = OKane2022.get_parameter_values()
    values.update(
        {
            "Lithium plating kinetic rate constant [m.s-1]": 1e-12,
            "SEI partial molar volume [m3.mol-1]": 3.834e-05,
            "EC diffusivity [m2.s-1]": _ec_diffusivity(),
            "SEI kinetic rate constant [m.s-1]": 1e-15,
            "SEI growth activation energy [J.mol-1]": 48000.0,
            "Contact resistance [Ohm]": 0.001,
            "Negative electrode OCP entropic change [V.K-1]": -0.0002,
            "Negative electrode LAM constant proportional term [s-1]": 0.1425 / 3600,
            "Negative electrode LAM constant exponential term": 2.2,
            "Positive electrode OCP entropic change [V.K-1]": -0.0004,
            "Positive electrode LAM constant proportional term [s-1]": 0.075 / 3600,
            "Positive electrode LAM constant exponential term": 2.2,
            "Total heat transfer coefficient [W.m-2.K-1]": 10.0,
            "citations": ["Madabattula2026", "OKane2022", "OKane2020", "Chen2020"],
        }
    )
    return values
