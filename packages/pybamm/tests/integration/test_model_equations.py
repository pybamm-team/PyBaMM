"""Check the equations page of every model, and of the DFN with every option."""

import json
import re

import pytest

import pybamm
from pybamm.equations.battery_symbols import battery_symbol
from pybamm.equations.collect import _Collector
from pybamm.equations.fold import strip_broadcasts
from pybamm.equations.names import SHORT_NAME
from pybamm.equations.typeset import equation_latex, to_latex
from pybamm.expression_tree.operations.serialise import Serialise
from pybamm.models.full_battery_models.lithium_ion.electrode_soh import _ElectrodeSOH
from pybamm.models.full_battery_models.lithium_ion.electrode_soh_composite import (
    ElectrodeSOHComposite,
)
from tests.unit.test_equations.shared import (
    assert_lossless,
    page_definitions,
    page_expressions,
)

NEED_CONDITIONS = (
    pybamm.Gradient,
    pybamm.Laplacian,
    pybamm.GradientSquared,
    pybamm.UpwindDownwind,
)
DEGRADATION = {
    "SEI": "solvent-diffusion limited",
    "SEI porosity change": "true",
    "SEI on cracks": "true",
    "lithium plating": "partially reversible",
    "lithium plating porosity change": "true",
    "particle mechanics": ("swelling and cracking", "swelling only"),
    "loss of active material": "stress-driven",
}


def rod():
    model = pybamm.BaseModel("Rod")
    u = pybamm.Variable("u", domain="rod")
    model.rhs = {u: pybamm.div(pybamm.Parameter("D") * pybamm.grad(u))}
    model.initial_conditions = {u: pybamm.Scalar(1)}
    model.boundary_conditions = {
        u: {
            "left": (pybamm.Scalar(0), "Dirichlet"),
            "right": (pybamm.Scalar(2), "Neumann"),
        }
    }
    return model


lithium_ion = pybamm.lithium_ion
MODELS = {
    "SPM": lithium_ion.SPM,
    "SPMe": lithium_ion.SPMe,
    "DFN": lithium_ion.DFN,
    "MPM": lithium_ion.MPM,
    "MSMR": lambda: lithium_ion.MSMR({"number of MSMR reactions": ("6", "4")}),
    "NewmanTobias": lithium_ion.NewmanTobias,
    "BasicSPM": lithium_ion.BasicSPM,
    "BasicDFN": lithium_ion.BasicDFN,
    "Yang2017": lithium_ion.Yang2017,
    "BasicDFNHalfCell": lithium_ion.BasicDFNHalfCell,
    "BasicDFNComposite": lithium_ion.BasicDFNComposite,
    "BasicDFN2D": lithium_ion.BasicDFN2D,
    "BasicDFNUnstructured": lithium_ion.BasicDFNUnstructured,
    "ElectrodeSOH": _ElectrodeSOH,
    "ElectrodeSOHHalfCell": lithium_ion.ElectrodeSOHHalfCell,
    "ElectrodeSOHComposite": lambda: ElectrodeSOHComposite(
        {"particle phases": ("2", "1")}
    ),
    "SplitOCVR": lithium_ion.SplitOCVR,
    "Thevenin": pybamm.equivalent_circuit.Thevenin,
    "LOQS": pybamm.lead_acid.LOQS,
    "lead-acid Full": pybamm.lead_acid.Full,
    "rod": rod,
    "pouch SPM": lambda: lithium_ion.SPM(
        {"current collector": "potential pair", "dimensionality": 2}
    ),
    "3D pouch SPM": lambda: lithium_ion.Basic3DThermalSPM(
        {"cell geometry": "pouch", "dimensionality": 3}
    ),
    "3D cylindrical SPM": lambda: lithium_ion.Basic3DThermalSPM(
        {"cell geometry": "cylindrical", "dimensionality": 3}
    ),
    "half-cell DFN": lambda: lithium_ion.DFN({"working electrode": "positive"}),
    "composite DFN": lambda: lithium_ion.DFN(
        {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "current sigmoid"), "single"),
        }
    ),
    "degradation DFN": lambda: lithium_ion.DFN(DEGRADATION),
}
OPTIONS = [
    (option, value)
    for option, values in pybamm.BatteryModelOptions({}).possible_options.items()
    for value in values
    # The parameters of the DFN cannot be built without particles
    if value != "no particles"
]


def needed_conditions(model, roots):
    """The keys of every boundary condition that the page needs."""
    keys = {}
    pending = list(roots)
    while pending:
        for node in pending.pop().pre_order():
            if not isinstance(node, NEED_CONDITIONS):
                continue
            for key in (node.child, strip_broadcasts(node.child)):
                if key in model.boundary_conditions and key not in keys:
                    keys[key] = None
                    for value, kind in model.boundary_conditions[key].values():
                        pending += [value, *([kind[1]] if len(kind) == 2 else [])]
                if key in model.boundary_conditions:
                    break
    return keys


def assert_symbols_are_unique(page):
    names = {}
    for row in [*page.variables, *page.parameters]:
        names.setdefault(row.symbol, set()).add(row.name)
    assert all(len(shared) == 1 for shared in names.values())
    defined = [definition.symbol for definition in page_definitions(page)]
    assert len(defined) == len(set(defined))


def assert_no_raw_names_in_maths(page):
    """Names have units in brackets, and words, which must be written as text."""
    latex = [to_latex(expression) for expression in page_expressions(page)]
    latex += [row.symbol for row in [*page.variables, *page.parameters]]
    for block in page.blocks:
        latex += [equation.lhs for equation in block.equations]
    for source in latex:
        assert not re.search(r"\\text\{[^{}]*[_%&#$][^{}]*\}", source), source
        source = re.sub(r"\\(text|mathrm|operatorname)\{[^{}]*\}", "", source)
        source = re.sub(r"\\left\[|\\right\]|\\sqrt\[\d+\]", "", source)
        # Two subscripts or superscripts in a row are not valid
        assert not re.search(r"_\w+_|_\{[^{}]*\}_|\^\w\^", source), source
        assert "[" not in source
        assert not re.search(r"(?<![\\A-Za-z])[a-zA-Z]{3,} [a-zA-Z]{3,}", source), (
            source
        )


def has_usual_symbol(row):
    symbol = battery_symbol(row.name)
    if symbol is None and SHORT_NAME.match(row.name):
        return True
    # A quantity with the name or symbol of another has a different symbol
    exceptions = ["particle radius [m]", "particle-size distribution [m-1]"]
    return row.symbol in (symbol, f"{symbol}^{{\\mathrm{{init}}}}") or any(
        row.name.endswith(name) for name in exceptions
    )


def check(model):
    equations = {**model.rhs, **model.algebraic}
    collector = _Collector(model, None, None)
    page, folder = collector.collect(), collector.folder

    shown = [equation for block in page.blocks for equation in block.equations]
    assert {equation.state for equation in shown} == set(equations)
    assert len(shown) == len(equations)

    for equation in shown:
        assert_lossless(equation.rhs, equations[equation.state], folder)
    for output in page.outputs:
        assert_lossless(output.rhs, model.variables[output.name], folder)

    holders = [*shown, *page_definitions(page)]
    conditions = [
        condition
        for holder in holders
        for condition in holder.conditions
        if condition.kind == "boundary"
    ]
    roots = [*equations.values(), *(model.variables[o.name] for o in page.outputs)]
    roots += [model.initial_conditions[s] for s in model.rhs]
    needed = needed_conditions(model, roots)
    assert len(conditions) == sum(len(model.boundary_conditions[k]) for k in needed)

    assert_symbols_are_unique(page)
    assert_no_raw_names_in_maths(page)
    rows = [*page.variables, *page.parameters]
    assert [row.name for row in rows if r"\text{" in row.symbol] == []
    if model.name != "Rod":
        assert [row.name for row in rows if not has_usual_symbol(row)] == []
    for holder in holders:
        assert equation_latex("y", holder.rhs)
    return page


class TestModelEquations:
    @pytest.mark.parametrize("name", MODELS)
    def test_model(self, name):
        check(MODELS[name]())

    @pytest.mark.parametrize("name", ["SPM", "DFN", "MPM", "MSMR"])
    def test_every_variable(self, name):
        model = MODELS[name]()
        assert str(model.equations(output_variables=list(model.variables)))

    def test_size_distribution_is_shown(self):
        page = MODELS["MPM"]().equations().page
        rows = {row.name: row for row in page.parameters}
        name = "Negative area-weighted particle-size distribution [m-1]"
        assert rows[name].used_on_page

    def test_saved_model_has_symbols(self):
        model = lithium_ion.DFN({"thermal": "lumped"})
        saved = Serialise.serialise_custom_model(model)
        saved = json.loads(json.dumps(saved, default=Serialise._json_encoder))
        check(Serialise.load_custom_model(saved))

    @pytest.mark.parametrize(("option", "value"), OPTIONS)
    def test_option(self, option, value):
        try:
            model = pybamm.lithium_ion.DFN({option: value})
        except (pybamm.OptionError, NotImplementedError) as error:
            pytest.skip(f"The DFN does not support this option: {error}")
        check(model)
