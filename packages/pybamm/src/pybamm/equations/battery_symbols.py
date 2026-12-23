"""The LaTeX symbols of battery quantities, worked out from their names."""

from __future__ import annotations

import re

UNITS = re.compile(r"\s*\[(?P<units>[^\[\]]*)\]$")
AVERAGE = re.compile(r"\b(?:(?P<over>x|volume)-averaged|r-averaged|average) ")
DOMAIN = re.compile(r"\b(negative|positive|separator) ?")
PHASE = re.compile(r"\b(primary|secondary):? ")
NUMBER = re.compile(r" \((\d+)\)$")
# The reactions of the MSMR model, such as j0_n_1
REACTION = re.compile(r"^(x|j|j0|dxdu)_([np])_(\d+)$")

# The letter, subscript and superscript of each quantity, keyed by its name in lower
# case without its average, electrode, phase, number and units
QUANTITIES: dict[str, tuple[str, str, str]] = {
    # Cell
    "voltage": ("V", "", ""),
    "voltage expression": ("V", "expr", ""),
    "voltage function": ("V", "app", ""),
    "lower voltage cut-off": ("V", "min", ""),
    "upper voltage cut-off": ("V", "max", ""),
    "open-circuit voltage": ("U", "", ""),
    "contact overpotential": (r"\eta", "contact", ""),
    "overpotential": (r"\eta", "", ""),
    "current": ("I", "cell", ""),
    "current variable": ("I", "var", ""),
    "current function": ("I", "", ""),
    "cccv current function": ("I", "CCCV", ""),
    "total current density": ("i", "cell", ""),
    "terminal power": ("P", "", ""),
    "power function": ("P", "app", ""),
    "resistance function": ("R", "app", ""),
    "cell capacity": ("Q", "", ""),
    "nominal cell capacity": ("Q", "nom", ""),
    "discharge capacity": ("Q", "dis", ""),
    "throughput capacity": ("Q", "thr", ""),
    "discharge energy": ("E", "dis", ""),
    "throughput energy": ("E", "thr", ""),
    "number of cells connected in series to make a battery": ("n", "series", ""),
    "number of electrodes connected in parallel to make a cell": ("n", "parallel", ""),
    # Potentials
    "electrode potential": (r"\phi", "s", ""),
    "electrode potential drop": (r"\Delta\phi", "s", ""),
    "electrolyte potential": (r"\phi", "e", ""),
    "current collector potential": (r"\phi", "cc", ""),
    "electrode surface potential difference": (r"\Delta\phi", "", ""),
    "electrode surface potential difference at separator interface": (
        r"\Delta\phi",
        "",
        "sep",
    ),
    "grad(delta_phi) left": (r"(\nabla \Delta\phi)", "", "left"),
    "grad(delta_phi) right": (r"(\nabla \Delta\phi)", "", "right"),
    "electrode reaction overpotential": (r"\eta", "", ""),
    "electrode sei film overpotential": (r"\eta", "SEI", ""),
    "electrode lithium plating reaction overpotential": (r"\eta", "pl", ""),
    "lithium metal interface electrode potential": (r"\phi", "s,Li", ""),
    "lithium metal interface electrolyte potential": (r"\phi", "e,Li", ""),
    "lithium metal interface reaction overpotential": (r"\eta", "Li", ""),
    "electrode open-circuit potential": ("U", "eq", ""),
    "electrode ocp": ("U", "", ""),
    "electrode lithiation ocp": ("U", "", "lith"),
    "electrode delithiation ocp": ("U", "", "delith"),
    "electrode ocp entropic change": (r"(\partial U/\partial T)", "", ""),
    "electrode hysteresis state": ("h", "", ""),
    "particle hysteresis decay rate": (r"\gamma", "", ""),
    "particle lithiation hysteresis decay rate": (r"\gamma", "", "lith"),
    "particle delithiation hysteresis decay rate": (r"\gamma", "", "delith"),
    "particle hysteresis switching factor": (r"\Gamma", "", ""),
    "electrode differential capacity": ("C", "diff", ""),
    "electrode capacity": ("Q", "", ""),
    # Currents
    "electrode current density": ("i", "s", ""),
    "electrolyte current density": ("i", "e", ""),
    "current collector current density": ("i", "cc", ""),
    "electrode interfacial current density": ("j", "", ""),
    "total electrode interfacial current density variable": ("j", "tot", ""),
    "electrode total interfacial current density": ("j", "tot", ""),
    "electrode sei interfacial current density": ("j", "SEI", ""),
    "electrode sei on cracks interfacial current density": ("j", "SEI,cr", ""),
    "electrode lithium plating interfacial current density": ("j", "pl", ""),
    "electrode volumetric interfacial current density": ("(aj)", "", ""),
    "electrode total volumetric interfacial current density": ("(aj)", "tot", ""),
    "electrode sei volumetric interfacial current density": ("(aj)", "SEI", ""),
    "electrode sei on cracks volumetric interfacial current density": (
        "(aj)",
        "SEI,cr",
        "",
    ),
    "electrode lithium plating volumetric interfacial current density": (
        "(aj)",
        "pl",
        "",
    ),
    "sum of volumetric interfacial current densities": ("(aj)", "tot", ""),
    "sum of electrolyte reaction source terms": ("(aj)", "e", ""),
    "sum of electrode electrolyte reaction source terms": ("(aj)", "e", ""),
    "electrode exchange current density": ("j", "0", ""),
    "electrode exchange-current density": ("j", "", "0"),
    "electrode lithiation exchange-current density": ("j", "", "0,lith"),
    "electrode delithiation exchange-current density": ("j", "", "0,delith"),
    "electrode interface utilisation": ("u", "", ""),
    "electrode interface utilisation variable": ("u", "var", ""),
    "electrode reorganization energy": ("E", "reorg", ""),
    "electrode host site charge transfer coefficient": (r"\alpha", "", ""),
    "electrode host site ideality factor": ("w", "", ""),
    "electrode host site occupancy fraction": ("X", "", ""),
    "electrode host site reference exchange-current density": ("j", "ref", "0"),
    "electrode host site standard potential": ("U", "", "0"),
    # Particles
    "particle concentration": ("c", "s", ""),
    "particle surface concentration": ("c", "s", "surf"),
    "particle concentration gradient": (r"(\partial c/\partial r)", "s", ""),
    "particle bc": ("g", "s", ""),
    "particle flux": ("N", "s", ""),
    "particle potential": ("U", "s", ""),
    "particle surface potential": ("U", "s", "surf"),
    "particle differential stoichiometry": (r"(\partial x/\partial U)", "", ""),
    "particle diffusivity": ("D", "", ""),
    "particle lithiation diffusivity": ("D", "", "lith"),
    "particle delithiation diffusivity": ("D", "", "delith"),
    "particle effective diffusivity": ("D", "", "eff"),
    "particle radius": ("R", "", ""),
    "particle sizes": ("R", "size", ""),
    "area-weighted particle-size distribution": ("f", "a", ""),
    "volume-weighted particle-size distribution": ("f", "v", ""),
    "initial concentration in electrode": ("c", "", "init"),
    "maximum concentration in electrode": ("c", "", "max"),
    # Electrolyte
    "electrolyte concentration": ("c", "e", ""),
    "electrolyte flux": ("N", "e", ""),
    "electrolyte diffusion flux": ("N", "e", "diff"),
    "electrolyte migration flux": ("N", "e", "mig"),
    "electrolyte convection flux": ("N", "e", "conv"),
    "grad(c_e) internal": (r"(\nabla c)", "e", "int"),
    "initial concentration in electrolyte": ("c", "e", "init"),
    # Structure
    "porosity": (r"\epsilon", "", ""),
    "electrode porosity": (r"\epsilon", "", ""),
    "electrode porosity change": (r"\dot{\epsilon}", "", ""),
    "porosity times concentration": (r"(\epsilon c)", "e", ""),
    "electrode porosity times concentration": (r"(\epsilon c)", "e", ""),
    "electrode active material volume fraction": (r"\epsilon", "s", ""),
    "electrode active material volume fraction change": (r"\dot{\epsilon}", "s", ""),
    "electrode surface area to volume ratio": ("a", "", ""),
    "electrode transport efficiency": (r"\mathcal{B}", "s", ""),
    "electrolyte transport efficiency": (r"\mathcal{B}", "e", ""),
    "electrode effective conductivity": (r"\sigma", "", "eff"),
    "electrode thickness": ("L", "", ""),
    "electrode width": ("L", "y", ""),
    "electrode height": ("L", "z", ""),
    "cell volume": (r"\mathcal{V}", "cell", ""),
    "cell cooling surface area": ("A", "cool", ""),
    "electrode bruggeman coefficient (electrode)": ("b", "s", ""),
    "electrode bruggeman coefficient (electrolyte)": ("b", "e", ""),
    "bruggeman coefficient (electrolyte)": ("b", "e", ""),
    "current collector conductivity": (r"\sigma", "cc", ""),
    "thickness": ("L", "", ""),
    "current collector thickness": ("L", "cc", ""),
    "tab centre y-coordinate": ("y", "tab", ""),
    "tab centre z-coordinate": ("z", "tab", ""),
    # Degradation
    "sei concentration": ("c", "SEI", ""),
    "sei on cracks concentration": ("c", "SEI,cr", ""),
    "sei thickness": ("L", "SEI", ""),
    "sei on cracks thickness": ("L", "SEI,cr", ""),
    "initial sei thickness": ("L", "SEI", "init"),
    "initial sei on cracks thickness": ("L", "SEI,cr", "init"),
    "lithium plating concentration": ("c", "pl", ""),
    "dead lithium concentration": ("c", "dead", ""),
    "dead lithium decay rate": ("k", "dead", ""),
    "loss of lithium due to loss of active material in electrode": (
        "n",
        "Li,LAM",
        "",
    ),
    "electrode current-driven lam rate": ("k", "LAM", ""),
    "electrode lam constant proportional term": (r"\beta", "LAM", ""),
    "electrode lam constant proportional term (tensile)": (r"\beta", "LAM", "tens"),
    "electrode lam constant proportional term (compressive)": (
        r"\beta",
        "LAM",
        "comp",
    ),
    "electrode critical stress": (r"\sigma", "", "crit"),
    "particle surface tangential stress": (r"\sigma", "t", "surf"),
    "particle crack length": ("l", "cr", ""),
    # Temperature and heat
    "temperature": ("T", "", ""),
    "cell temperature": ("T", "", ""),
    "electrode temperature": ("T", "", ""),
    "current collector temperature": ("T", "cc", ""),
    "surface temperature": ("T", "surf", ""),
    "jig temperature": ("T", "jig", ""),
    "ambient temperature": ("T", "amb", ""),
    "initial temperature": ("T", "", "init"),
    "reference temperature": ("T", "", "ref"),
    "total heat transfer coefficient": ("h", "tot", ""),
    "total heating": (r"\dot{q}", "tot", ""),
    "ohmic heating": (r"\dot{q}", "Ohm", ""),
    "current collector ohmic heating": (r"\dot{q}", "Ohm,cc", ""),
    "irreversible electrochemical heating": (r"\dot{q}", "irr", ""),
    "reversible heating": (r"\dot{q}", "rev", ""),
    "heat of mixing": (r"\dot{q}", "mix", ""),
    "core to surface heat flux": (r"\dot{q}", "surf", ""),
    "surface to environment heat flux": (r"\dot{q}", "env", ""),
    "total heat generation": (r"\dot{q}", "tot", ""),
    "irreversible heat generation": (r"\dot{q}", "irr", ""),
    "reversible heat generation": (r"\dot{q}", "rev", ""),
    "heat transfer from cell to jig": (r"\dot{q}", "jig", ""),
    "heat transfer from jig to ambient": (r"\dot{q}", "amb", ""),
    "effective heat capacity": (r"(\rho c_p)", "", "eff"),
    "specific heat capacity": ("c", "p", ""),
    "electrode specific heat capacity": ("c", "p", ""),
    "current collector specific heat capacity": ("c", "p,cc", ""),
    "casing heat capacity": ("C", "case", ""),
    # Equivalent circuits
    "soc": (r"\mathrm{SoC}", "", ""),
    "initial soc": (r"\mathrm{SoC}", "", "init"),
    "r0": ("R", "0", ""),
    "r1": ("R", "1", ""),
    "c1": ("C", "1", ""),
    "tau1": (r"\tau", "1", ""),
    "element-0 overpotential": (r"\eta", "0", ""),
    "element-1 overpotential": (r"\eta", "1", ""),
    "element-1 initial overpotential": (r"\eta", "1", "init"),
    "element-0 irreversible heat generation": (r"\dot{q}", "irr,0", ""),
    "element-1 irreversible heat generation": (r"\dot{q}", "irr,1", ""),
    "cell thermal mass": ("C", "cell", ""),
    "jig thermal mass": ("C", "jig", ""),
    "cell-jig heat transfer coefficient": ("h", "jig", ""),
    "jig-air heat transfer coefficient": ("h", "amb", ""),
}
REACTION_LETTERS = {
    "x": ("x", ""),
    "j": ("j", ""),
    "j0": ("j", "0"),
    "dxdu": (r"(\partial x/\partial U)", ""),
}
# Quantities that are scaled if their names have no units
SCALED = {
    "particle concentration",
    "particle surface concentration",
    "particle radius",
}


def battery_symbol(name: str) -> str | None:
    """
    The LaTeX symbol of a battery quantity.

    An average has a line above the letter or angle brackets around it, a quantity
    for each particle size has a tilde, and a scaled quantity has a hat.

    Parameters
    ----------
    name : str
        The name of a variable or parameter, such as
        ``"X-averaged negative particle concentration [mol.m-3]"``.

    Returns
    -------
    str or None
        The symbol, or None if the name is not that of a known quantity.
    """
    match = UNITS.search(name)
    units = match["units"] if match else ""
    text = UNITS.sub("", name).lower()
    if match := REACTION.match(text):
        letter, superscript = REACTION_LETTERS[match[1]]
        return _write(letter, [match[2], match[3]], superscript)

    average = AVERAGE.search(text)
    text = AVERAGE.sub("", text)
    phase = PHASE.search(text)
    text = PHASE.sub("", text)
    number = NUMBER.search(text)
    text = NUMBER.sub("", text)
    domain = DOMAIN.search(text)
    if text not in QUANTITIES:
        text = DOMAIN.sub("", text, count=1)
    is_distribution = text not in QUANTITIES and text.endswith(" distribution")
    if is_distribution:
        text = text.removesuffix(" distribution")
    if text not in QUANTITIES:
        return None

    letter, subscript, superscript = QUANTITIES[text]
    if units == "W":
        letter = letter.replace("q", "Q")
    if text in SCALED and not units:
        letter = rf"\hat{{{letter}}}"
    if is_distribution:
        letter = rf"\tilde{{{letter}}}"
    if average:
        is_line = average["over"] is not None
        letter = rf"\overline{{{letter}}}" if is_line else rf"\langle {letter} \rangle"
    subscripts = [
        subscript,
        domain[1][0] if domain else "",
        {"primary": "1", "secondary": "2"}[phase[1]] if phase else "",
        number[1] if number else "",
        r"{}^{\circ}C" if units == "degC" else "",
    ]
    return _write(letter, subscripts, superscript)


def _write(letter: str, subscripts: list[str], superscript: str) -> str:
    subscript = ",".join(part for part in subscripts if part)
    if subscript in ("x", "y", "z"):
        latex = f"{letter}_{{{subscript}}}"
    else:
        latex = letter + (rf"_{{\mathrm{{{subscript}}}}}" if subscript else "")
    return latex + (rf"^{{\mathrm{{{superscript}}}}}" if superscript else "")
