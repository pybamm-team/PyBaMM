import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any
from warnings import warn

import numpy as np
import numpy.typing as npt
from bpx import BPX, Function, InterpolatedTable
from bpx.schema import ElectrodeBlended, ElectrodeBlendedSPM

import pybamm
from pybamm import constants, exp
from pybamm.type_definitions import Numeric


def _callable_func(var: pybamm.Symbol, fun: Callable[..., Any]) -> Any:
    # A user's callable: its output is used as a parameter value unchecked
    return fun(var)


def _interpolant_func(
    var: pybamm.Symbol,
    name: str,
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
) -> pybamm.Interpolant:
    return pybamm.Interpolant(x, y, var, name=name, interpolator="linear")


def _table_to_interpolant(
    value: tuple[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]],
) -> Callable[[pybamm.Symbol], pybamm.Interpolant]:
    """Wrap a ``(name, (x, y))`` FloatFunctionTable placeholder in an interpolant."""
    name, (x, y) = value
    return partial(_interpolant_func, name=name, x=x, y=y)


preamble = "from pybamm import exp, tanh, cosh\n\n"


def process_float_function_table(value: Any, name: str) -> Any:
    """
    Process BPX FloatFunctionTable to a float, python function or data for a pybamm
    Interpolant.
    """
    # The raw BPX value is any JSON-compatible field value
    if isinstance(value, Function):
        value = value.to_python_function(preamble=preamble)
    elif isinstance(value, InterpolatedTable):
        # return (name, (x, y)) to match the output of
        # `pybamm.parameters.process_1D_data` we will create an interpolant on a
        # case-by-case basis to get the correct argument for each parameter
        x = np.array(value.x)
        y = np.array(value.y)
        # sort the arrays as CasADi requires x to be in ascending order
        sort_idx = np.argsort(x)
        x = x[sort_idx]
        y = y[sort_idx]
        value = (name, (x, y))
    return value


@dataclass
class Domain:
    name: str
    pre_name: str
    short_pre_name: str


cell = Domain(name="cell", pre_name="", short_pre_name="")
negative_electrode = Domain(
    name="negative electrode",
    pre_name="Negative electrode ",
    short_pre_name="Negative ",
)
positive_electrode = Domain(
    name="positive electrode",
    pre_name="Positive electrode ",
    short_pre_name="Positive ",
)
negative_particle = Domain(
    name="negative particle",
    pre_name="Negative particle ",
    short_pre_name="Negative ",
)
positive_particle = Domain(
    name="positive particle",
    pre_name="Positive particle ",
    short_pre_name="Positive ",
)
positive_current_collector = Domain(
    name="positive current collector",
    pre_name="Positive current collector ",
    short_pre_name="",
)
negative_current_collector = Domain(
    name="negative current collector",
    pre_name="Negative current collector ",
    short_pre_name="",
)

electrolyte = Domain(name="electrolyte", pre_name="Electrolyte ", short_pre_name="")
separator = Domain(name="separator", pre_name="Separator ", short_pre_name="")
experiment = Domain(name="experiment", pre_name="", short_pre_name="")

PHASE_NAMES = ["Primary: ", "Secondary: "]

# 1 M, the conventional BPX reference electrolyte concentration.
_DEFAULT_ELECTROLYTE_CONCENTRATION = 1000


def _get_phase_names(domain: object) -> list[str]:
    """
    Return a list of the phase names in a given domain
    """
    if isinstance(domain, ElectrodeBlended | ElectrodeBlendedSPM):
        phases = len(domain.particle.keys())
    else:
        phases = 1
    if phases == 1:
        return [""]
    elif phases == 2:
        return ["Primary: ", "Secondary: "]
    else:
        raise NotImplementedError(
            "PyBaMM does not support more than two "
            "particle phases in blended electrodes"
        )


def _get_particle_phases_option(bpx: BPX) -> tuple[str, str]:
    """Return the (negative, positive) 'particle phases' model option for a BPX."""
    return (
        str(len(_get_phase_names(bpx.parameterisation.negative_electrode))),
        str(len(_get_phase_names(bpx.parameterisation.positive_electrode))),
    )


def bpx_to_param_dict(bpx: BPX) -> dict[str, Any]:
    """
    Turns a BPX object in to a dictionary of parameters for PyBaMM
    """
    domain_phases = {
        "negative electrode": _get_phase_names(bpx.parameterisation.negative_electrode),
        "positive electrode": _get_phase_names(bpx.parameterisation.positive_electrode),
    }

    # Loop over each component of BPX and add to pybamm dictionary
    pybamm_dict: dict[str, Any] = {}
    pybamm_dict = _bpx_to_domain_param_dict(
        bpx.parameterisation.positive_electrode, pybamm_dict, positive_electrode
    )
    pybamm_dict = _bpx_to_domain_param_dict(
        bpx.parameterisation.cell, pybamm_dict, cell
    )
    pybamm_dict = _bpx_to_domain_param_dict(
        bpx.parameterisation.negative_electrode, pybamm_dict, negative_electrode
    )

    pybamm_dict = _bpx_to_domain_param_dict(
        bpx.parameterisation.electrolyte, pybamm_dict, electrolyte
    )
    pybamm_dict = _bpx_to_domain_param_dict(
        bpx.parameterisation.separator, pybamm_dict, separator
    )
    pybamm_dict = _bpx_to_domain_param_dict(
        bpx.parameterisation.separator, pybamm_dict, experiment
    )

    # BPX State section (optional in bpx>=1.1.1, and may be absent entirely).
    state = bpx.state
    ic = state.initial_conditions if state is not None else None
    te = state.thermal_environment if state is not None else None

    # Fields PyBaMM always needs: temperatures default to the (always-present)
    # reference temperature, the electrolyte concentration to 1 M (the reference
    # c_e0 that normalises the exchange-current density).
    T_ref = pybamm_dict["Reference temperature [K]"]
    defaulted: list[str] = []
    for target, bpx_value, default in (
        (
            "Ambient temperature [K]",
            te.ambient_temperature if te is not None else None,
            T_ref,
        ),
        (
            "Initial temperature [K]",
            ic.initial_temperature if ic is not None else None,
            T_ref,
        ),
        (
            "Initial concentration in electrolyte [mol.m-3]",
            ic.initial_electrolyte_concentration if ic is not None else None,
            _DEFAULT_ELECTROLYTE_CONCENTRATION,
        ),
    ):
        if bpx_value is not None:
            pybamm_dict[target] = bpx_value
        else:
            pybamm_dict[target] = default
            defaulted.append(f"{target} = {default}")
            pybamm.logger.info(
                f"BPX 'State' omits '{target}'; PyBaMM is defaulting it to {default}."
            )

    # Initial hysteresis state: opt-in, left unset when absent.
    for domain_str, bpx_value, bpx_electrode in (
        (
            "negative",
            ic.initial_hysteresis_state_negative if ic is not None else None,
            bpx.parameterisation.negative_electrode,
        ),
        (
            "positive",
            ic.initial_hysteresis_state_positive if ic is not None else None,
            bpx.parameterisation.positive_electrode,
        ),
    ):
        target = f"Initial hysteresis state in {domain_str} electrode"
        if bpx_value is None:
            continue
        if not isinstance(bpx_value, dict):
            pybamm_dict[target] = bpx_value
            continue
        phase_prefixes = domain_phases[f"{domain_str} electrode"]
        if phase_prefixes == [""]:
            continue
        for bpx_phase, pybamm_prefix in zip(
            bpx_electrode.particle.keys(), phase_prefixes, strict=True
        ):
            if bpx_phase in bpx_value:
                pybamm_dict[f"{pybamm_prefix}{target}"] = bpx_value[bpx_phase]

    # Heat transfer coefficient: opt-in; the setdefault below applies the
    # adiabatic default (0) when absent.
    if te is not None and te.heat_transfer_coefficient is not None:
        pybamm_dict["Total heat transfer coefficient [W.m-2.K-1]"] = (
            te.heat_transfer_coefficient
        )

    if defaulted:
        warn(
            "The BPX 'State' section did not provide the following field(s); "
            f"PyBaMM applied defaults (see the info log): {', '.join(defaulted)}.",
            UserWarning,
            stacklevel=2,
        )

    # set a default current function and typical current based on the nominal capacity
    # i.e. a default C-rate of 1
    pybamm_dict["Current function [A]"] = pybamm_dict["Nominal cell capacity [A.h]"]

    # activity
    pybamm_dict["Thermodynamic factor"] = 1.0

    # solid phase properties reported in BPX are already "effective",
    # so no correction is applied
    for domain in [negative_electrode, positive_electrode]:
        pybamm_dict[domain.pre_name + "Bruggeman coefficient (electrode)"] = 0

    # BPX is for single cell in series, user can change this later
    pybamm_dict["Number of cells connected in series to make a battery"] = 1
    pybamm_dict["Number of electrodes connected in parallel to make a cell"] = (
        pybamm_dict["Number of electrode pairs connected in parallel to make a cell"]
    )

    # electrode area
    equal_len_width = math.sqrt(pybamm_dict["Electrode area [m2]"])
    pybamm_dict["Electrode width [m]"] = equal_len_width
    pybamm_dict["Electrode height [m]"] = equal_len_width

    # surface area
    pybamm_dict["Cell cooling surface area [m2]"] = pybamm_dict[
        "External surface area [m2]"
    ]

    # volume
    pybamm_dict["Cell volume [m3]"] = pybamm_dict["Volume [m3]"]

    # reference temperature
    T_ref = pybamm_dict["Reference temperature [K]"]

    # lumped parameters
    for name in [
        "Specific heat capacity [J.K-1.kg-1]",
        "Density [kg.m-3]",
        "Thermal conductivity [W.m-1.K-1]",
    ]:
        for domain in [
            negative_electrode,
            positive_electrode,
            separator,
            negative_current_collector,
            positive_current_collector,
        ]:
            pybamm_name = domain.pre_name + name[:1].lower() + name[1:]
            if name in pybamm_dict:
                pybamm_dict[pybamm_name] = pybamm_dict[name]

    # correct BPX specific heat capacity units to be consistent with pybamm
    for domain in [
        negative_electrode,
        positive_electrode,
        separator,
        negative_current_collector,
        positive_current_collector,
    ]:
        incorrect_name = domain.pre_name + "specific heat capacity [J.K-1.kg-1]"
        new_name = domain.pre_name + "specific heat capacity [J.kg-1.K-1]"
        if incorrect_name in pybamm_dict:
            pybamm_dict[new_name] = pybamm_dict[incorrect_name]
            del pybamm_dict[incorrect_name]

    # lumped thermal model requires current collector parameters. Arbitrarily assign
    for domain in [negative_current_collector, positive_current_collector]:
        pybamm_dict[domain.pre_name + "thickness [m]"] = 0
        pybamm_dict[domain.pre_name + "conductivity [S.m-1]"] = 4e7

    # setdefault, not update — preserve any BPX State.thermal_environment value
    pybamm_dict.setdefault("Total heat transfer coefficient [W.m-2.K-1]", 0)

    # transport efficiency
    # Compute Bruggeman coefficient from BPX-specified porosity and transport efficiency
    for domain in [negative_electrode, separator, positive_electrode]:
        pybamm_dict[domain.pre_name + "Bruggeman coefficient (electrolyte)"] = math.log(
            pybamm_dict[domain.pre_name + "transport efficiency"]
        ) / math.log(pybamm_dict[domain.pre_name + "porosity"])

    def _get_activation_energy(var_name: str) -> float:
        return pybamm_dict.get(var_name) or 0.0

    # define functional forms for pybamm parameters that depend on more than one
    # variable

    def _arrhenius(Ea: Numeric, T: pybamm.Symbol) -> pybamm.Symbol:
        return exp(Ea / constants.R * (1 / T_ref - 1 / T))

    # reaction rates in pybamm exchange current is defined j0 = k * sqrt(ce * cs *
    # (cs-cs_max)) in BPX exchange current is defined j0 = F * k_norm * sqrt((ce/ce0) *
    # (cs/cs_max) * (1-cs/cs_max))
    c_e = pybamm_dict["Initial concentration in electrolyte [mol.m-3]"]
    F = pybamm.constants.F.value

    def _exchange_current_density(
        c_e: pybamm.Symbol,
        c_s_surf: pybamm.Symbol,
        c_s_max: pybamm.Symbol,
        T: pybamm.Symbol,
        k_ref: Numeric,
        Ea: Numeric,
    ) -> pybamm.Symbol:
        return (
            k_ref
            * _arrhenius(Ea, T)
            * c_e**0.5
            * c_s_surf**0.5
            * (c_s_max - c_s_surf) ** 0.5
        )

    def _diffusivity(
        sto: pybamm.Symbol,
        T: pybamm.Symbol,
        D_ref: Callable[[pybamm.Symbol], pybamm.Symbol] | Numeric,
        Ea: Numeric,
        constant: bool = False,
    ) -> pybamm.Symbol:
        if constant and not callable(D_ref):
            return _arrhenius(Ea, T) * D_ref
        reference = D_ref(sto) if callable(D_ref) else D_ref
        return _arrhenius(Ea, T) * reference

    def _conductivity(
        c_e: pybamm.Symbol,
        T: pybamm.Symbol,
        Ea: Numeric,
        sigma_ref: Callable[[pybamm.Symbol], pybamm.Symbol] | Numeric,
        constant: bool = False,
    ) -> pybamm.Symbol:
        if constant and not callable(sigma_ref):
            return _arrhenius(Ea, T) * sigma_ref
        reference = sigma_ref(c_e) if callable(sigma_ref) else sigma_ref
        return _arrhenius(Ea, T) * reference

    # Loop over electrodes and construct derived parameters
    for domain in [negative_electrode, positive_electrode]:
        for phase_pre_name in domain_phases[domain.name]:
            phase_domain_pre_name = phase_pre_name + domain.pre_name

            # BET surface area
            pybamm_dict[phase_domain_pre_name + "active material volume fraction"] = (
                pybamm_dict[
                    phase_domain_pre_name + "surface area per unit volume [m-1]"
                ]
                * pybamm_dict[
                    phase_pre_name + domain.short_pre_name + "particle radius [m]"
                ]
            ) / 3.0

            # reaction rate
            c_max = pybamm_dict[
                phase_pre_name
                + "Maximum concentration in "
                + domain.pre_name.lower()
                + "[mol.m-3]"
            ]
            k_norm = pybamm_dict[
                phase_domain_pre_name + "reaction rate constant [mol.m-2.s-1]"
            ]
            Ea_k = _get_activation_energy(
                phase_domain_pre_name
                + "reaction rate constant activation energy [J.mol-1]"
            )
            pybamm_dict[
                phase_domain_pre_name
                + "reaction rate constant activation energy [J.mol-1]"
            ] = Ea_k

            # Note that in BPX j = 2*F*k_norm*sqrt((ce/ce0)*(c/c_max)*(1-c/c_max))...
            # *sinh(),
            # and in PyBaMM j = 2*k*sqrt(ce*c*(c_max - c))*sinh()
            k = k_norm * F / (c_max * c_e**0.5)
            pybamm_dict[phase_domain_pre_name + "exchange-current density [A.m-2]"] = (
                partial(_exchange_current_density, k_ref=k, Ea=Ea_k)
            )

            # diffusivity is a particle parameter in PyBaMM
            particle = (
                negative_particle
                if domain.name == "negative electrode"
                else positive_particle
            )
            particle_pre_name = phase_pre_name + particle.pre_name
            old_Ea_D_name = (
                phase_domain_pre_name + "diffusivity activation energy [J.mol-1]"
            )
            Ea_D = _get_activation_energy(old_Ea_D_name)
            pybamm_dict.pop(old_Ea_D_name, None)
            pybamm_dict[
                particle_pre_name + "diffusivity activation energy [J.mol-1]"
            ] = Ea_D
            D_ref = pybamm_dict.pop(phase_domain_pre_name + "diffusivity [m2.s-1]")

            if callable(D_ref):
                pybamm_dict[particle_pre_name + "diffusivity [m2.s-1]"] = partial(
                    _diffusivity, D_ref=D_ref, Ea=Ea_D
                )
            elif isinstance(D_ref, tuple):
                pybamm_dict[particle_pre_name + "diffusivity [m2.s-1]"] = partial(
                    _diffusivity, D_ref=_table_to_interpolant(D_ref), Ea=Ea_D
                )
            else:
                pybamm_dict[particle_pre_name + "diffusivity [m2.s-1]"] = partial(
                    _diffusivity, D_ref=D_ref, Ea=Ea_D, constant=True
                )

    # electrolyte
    Ea_D_e = _get_activation_energy(
        electrolyte.pre_name + "diffusivity activation energy [J.mol-1]"
    )
    pybamm_dict[electrolyte.pre_name + "diffusivity activation energy [J.mol-1]"] = (
        Ea_D_e
    )
    D_e_ref = pybamm_dict[electrolyte.pre_name + "diffusivity [m2.s-1]"]

    if callable(D_e_ref):
        pybamm_dict[electrolyte.pre_name + "diffusivity [m2.s-1]"] = partial(
            _diffusivity, D_ref=D_e_ref, Ea=Ea_D_e
        )
    elif isinstance(D_e_ref, tuple):
        pybamm_dict[electrolyte.pre_name + "diffusivity [m2.s-1]"] = partial(
            _diffusivity, D_ref=_table_to_interpolant(D_e_ref), Ea=Ea_D_e
        )
    else:
        pybamm_dict[electrolyte.pre_name + "diffusivity [m2.s-1]"] = partial(
            _diffusivity, D_ref=D_e_ref, Ea=Ea_D_e, constant=True
        )

    # conductivity
    Ea_sigma_e = _get_activation_energy(
        electrolyte.pre_name + "conductivity activation energy [J.mol-1]"
    )
    pybamm_dict[electrolyte.pre_name + "conductivity activation energy [J.mol-1]"] = (
        Ea_sigma_e
    )
    sigma_e_ref = pybamm_dict[electrolyte.pre_name + "conductivity [S.m-1]"]

    if callable(sigma_e_ref):
        pybamm_dict[electrolyte.pre_name + "conductivity [S.m-1]"] = partial(
            _conductivity, sigma_ref=sigma_e_ref, Ea=Ea_sigma_e
        )
    elif isinstance(sigma_e_ref, tuple):
        pybamm_dict[electrolyte.pre_name + "conductivity [S.m-1]"] = partial(
            _conductivity, sigma_ref=_table_to_interpolant(sigma_e_ref), Ea=Ea_sigma_e
        )
    else:
        pybamm_dict[electrolyte.pre_name + "conductivity [S.m-1]"] = partial(
            _conductivity, sigma_ref=sigma_e_ref, Ea=Ea_sigma_e, constant=True
        )

    # Add user-defined parameters, if any
    user_defined = bpx.parameterisation.user_defined
    if user_defined:
        for name, value in user_defined:
            value = process_float_function_table(value, name)
            if callable(value):
                pybamm_dict[name] = partial(_callable_func, fun=value)
            else:
                pybamm_dict[name] = value

    # The only tuples left in the dict are (name, (x, y)) interpolant placeholders
    # from process_float_function_table (OCP, entropic change, hysteresis branches);
    # temperature-dependent params are already wrapped into partials above. Convert
    # them generically so new 1:1 table params need no hand-maintained list.
    for key, value in pybamm_dict.items():
        if isinstance(value, tuple):
            pybamm_dict[key] = _table_to_interpolant(value)
    return pybamm_dict


def _get_pybamm_name(pybamm_name: str, domain: Domain) -> list[str]:
    """
    Map a BPX field alias to one or more PyBaMM parameter names.

    Returns a list. Most BPX fields map 1:1; ``"OCP hysteresis decay constant"``
    is the exception and fans out to two PyBaMM parameters with the same value:

      * ``<Domain> particle lithiation hysteresis decay rate``
      * ``<Domain> particle delithiation hysteresis decay rate``
    """
    pybamm_name_lower = pybamm_name[:1].lower() + pybamm_name[1:]
    if pybamm_name.startswith(("Initial concentration", "Maximum concentration")):
        init_len = len("Initial concentration ")
        return [
            pybamm_name[:init_len]
            + "in "
            + domain.pre_name.lower()
            + pybamm_name[init_len:]
        ]
    if pybamm_name.startswith("Particle radius"):
        return [domain.short_pre_name + pybamm_name_lower]
    if pybamm_name in _BPX_OCP_HYSTERESIS_RENAMES:
        return [domain.pre_name + _BPX_OCP_HYSTERESIS_RENAMES[pybamm_name]]
    if pybamm_name == "OCP hysteresis decay constant":
        particle = (
            negative_particle
            if domain.name == "negative electrode"
            else positive_particle
        )
        return [
            particle.pre_name + "lithiation hysteresis decay rate",
            particle.pre_name + "delithiation hysteresis decay rate",
        ]
    if pybamm_name.startswith("OCP"):
        return [domain.pre_name + pybamm_name]
    if pybamm_name.startswith("Entropic change"):
        return [
            domain.pre_name
            + pybamm_name.replace("Entropic change coefficient", "OCP entropic change")
        ]
    if pybamm_name.startswith("Cation transference number"):
        return [pybamm_name]
    if domain.pre_name != "":
        return [domain.pre_name + pybamm_name_lower]
    return [pybamm_name]


_BPX_OCP_HYSTERESIS_RENAMES = {
    "OCP (lithiation) [V]": "lithiation OCP [V]",
    "OCP (delithiation) [V]": "delithiation OCP [V]",
}


def _bpx_to_domain_param_dict(
    instance: BPX, pybamm_dict: dict[str, Any], domain: Domain
) -> dict[str, Any]:
    """
    Turns a BPX instance in to a dictionary of parameters for PyBaMM for a given domain.

    Fields the BPX schema marks optional (e.g. the cell density and specific heat
    capacity, or the electrode hysteresis branches) surface as ``None`` when absent,
    because pydantic only guarantees *required* fields are populated. Such ``None``s
    are omitted rather than written into ``pybamm_dict``: injecting ``None`` would
    leave a broken parameter in ``ParameterValues`` that fails with a cryptic type
    error deep in the expression tree if a model later needs it. Omitting them keeps
    the isothermal path working when a BPX ships no thermal data, and lets PyBaMM's
    usual "parameter not found" error name the missing parameter if a thermal model
    does need it.
    """
    # Loop over fields in BPX instance and add to pybamm dictionary
    for name, field in type(instance).model_fields.items():
        value = getattr(instance, name)
        # Handle blended electrodes, where the field is now an instance of
        # ElectrodeBlended or ElectrodeBlendedSPM
        if (
            isinstance(instance, ElectrodeBlended | ElectrodeBlendedSPM)
            and name == "particle"
        ):
            particle_instance = instance.particle
            # Loop over phases
            for i, phase_name in enumerate(particle_instance.keys()):
                phase_instance = particle_instance[phase_name]
                # Loop over fields in phase instance and add to pybamm dictionary
                for name_to_add, field_to_add in type(
                    phase_instance
                ).model_fields.items():
                    value = getattr(phase_instance, name_to_add)
                    if value is None:  # absent optional field: omit, don't emit None
                        continue
                    pybamm_names = _get_pybamm_name(field_to_add.alias, domain)
                    value = process_float_function_table(value, name_to_add)
                    for pybamm_name in pybamm_names:
                        pybamm_dict[PHASE_NAMES[i] + pybamm_name] = value
        # Handle other fields, which correspond directly to parameters
        else:
            if value is None:  # absent optional field: omit, don't emit None
                continue
            pybamm_names = _get_pybamm_name(field.alias, domain)
            value = process_float_function_table(value, name)
            for pybamm_name in pybamm_names:
                pybamm_dict[pybamm_name] = value
    return pybamm_dict
