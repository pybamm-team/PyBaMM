"""Tests for collecting the contents of a model's equations page."""

import pytest

import pybamm
from pybamm.equations.collect import collect_page
from pybamm.equations.typeset import to_latex

from .shared import page_definitions, page_expressions


def rod_model(right=None):
    model = pybamm.BaseModel("Rod")
    u = pybamm.Variable("u", domain="rod")
    flux = -pybamm.Parameter("D") * pybamm.grad(u)
    model.rhs = {u: -pybamm.div(flux)}
    model.initial_conditions = {u: pybamm.Scalar(1)}
    if right == "flux":
        right = (pybamm.Scalar(3), ("Flux", flux))
    model.boundary_conditions = {
        u: {
            "left": (pybamm.Scalar(0), "Dirichlet"),
            "right": right or (pybamm.Scalar(2), "Neumann"),
        }
    }
    return model


def all_equations(page):
    return [equation for block in page.blocks for equation in block.equations]


def all_conditions(page):
    holders = [*all_equations(page), *page_definitions(page)]
    return [condition for holder in holders for condition in holder.conditions]


@pytest.fixture(scope="module")
def dfn():
    return pybamm.lithium_ion.DFN()


@pytest.fixture(scope="module")
def dfn_page(dfn):
    return collect_page(dfn)


class TestCollect:
    def test_dfn_electrolyte_conditions_are_shown(self, dfn_page):
        (equation,) = [
            equation
            for equation in all_equations(dfn_page)
            if equation.state.name == "Porosity times concentration [mol.m-3]"
        ]
        boundary = [c for c in equation.conditions if c.kind == "boundary"]
        assert len(boundary) == 2
        assert all("c_{" in condition.lhs for condition in boundary)
        assert boundary[0].location == "x = 0"
        assert equation.lhs.startswith(r"\frac{\partial")
        assert equation.region.startswith("0 < x < ")

    def test_conditions_are_shown_once(self, dfn_page):
        boundary = [c for c in all_conditions(dfn_page) if c.kind == "boundary"]
        labels = [(condition.lhs, condition.location) for condition in boundary]
        assert len(labels) == len(set(labels)) == 12

    def test_custom_pde_without_geometry(self):
        (equation,) = all_equations(collect_page(rod_model()))
        assert equation.region == r"\text{in rod}"
        shown = [(c.lhs, to_latex(c.rhs), c.location) for c in equation.conditions]
        assert shown == [
            ("u", "0", r"\text{left}"),
            (r"\nabla u", "2", r"\text{right}"),
            ("u", "1", "t = 0"),
        ]

    @pytest.mark.parametrize(
        ("z_range", "derivative", "region"),
        [
            ({"position": 1}, r"\frac{\mathrm{d} u}{\mathrm{d} t}", None),
            ({"min": 0, "max": 1}, r"\frac{\partial u}{\partial t}", "0 < z < 1"),
        ],
        ids=["point domain", "domain spanning a range"],
    )
    def test_time_derivative(self, z_range, derivative, region):
        class Model(pybamm.BaseModel):
            @property
            def default_geometry(self):
                # The tabs have no range, so they must not name the coordinate
                return {
                    "current collector": {
                        pybamm.standard_spatial_vars.z: z_range,
                        "tabs": {"negative": {"z_centre": 1}},
                    }
                }

        model = Model()
        u = pybamm.Variable("u", domain="current collector")
        model.rhs = {u: -u}
        model.initial_conditions = {u: pybamm.Scalar(1)}
        (equation,) = all_equations(collect_page(model))
        assert (equation.lhs, equation.region) == (derivative, region)

    def test_flux_condition(self):
        (equation,) = all_equations(collect_page(rod_model("flux")))
        condition = equation.conditions[1]
        assert condition.lhs == r"- D \nabla u"
        assert to_latex(condition.rhs) == "3"

    def test_pouch_tab_conditions(self):
        options = {"current collector": "potential pair", "dimensionality": 2}
        page = collect_page(pybamm.lithium_ion.SPM(options))
        locations = {condition.location for condition in all_conditions(page)}
        assert {r"\text{negative tab}", r"\text{positive tab}"} <= locations
        assert any(r"\mathbf{n}" in c.lhs for c in all_conditions(page))

    def test_voltage_only_condition(self):
        model = pybamm.lithium_ion.DFN({"surface form": "algebraic"})
        page = collect_page(model)
        latex = [condition.lhs for condition in all_conditions(page)]
        assert any(r"c_{\mathrm{e,sep}}" in lhs for lhs in latex)

    @pytest.mark.parametrize("has_conditions", [True, False])
    def test_conditions_on_an_unnamed_expression(self, has_conditions):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u", domain="rod")
        model.rhs = {u: pybamm.div(pybamm.grad(u**2))}
        model.initial_conditions = {u: 1}
        if has_conditions:
            sides = {"left": (0, "Neumann"), "right": (1, "Dirichlet")}
            model.boundary_conditions = {u**2: sides}
        shown = [condition.lhs for condition in all_conditions(collect_page(model))]
        expected = [r"\nabla \left(u^{2}\right)", "u^{2}"] if has_conditions else []
        assert shown == [*expected, "u"]

    def test_algebraic_equation_without_initial_guess(self):
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        model.algebraic = {a: a - 1}
        (equation,) = all_equations(collect_page(model))
        assert equation.conditions == ()

    def test_blocks_are_submodels(self, dfn_page):
        assert all(block.submodel for block in dfn_page.blocks)
        assert "FickianDiffusion" in {block.submodel for block in dfn_page.blocks}

    def test_equation_added_by_user_gets_a_block(self):
        model = pybamm.lithium_ion.SPM()
        extra = pybamm.Variable("Extra")
        model.rhs[extra] = -extra
        model.initial_conditions[extra] = pybamm.Scalar(1)
        block = collect_page(model).blocks[-1]
        assert (block.title, block.submodel) == ("Extra", None)

    def test_function_that_also_gives_a_limit_shows_its_arguments(self):
        latex = str(pybamm.lithium_ion.SPM().equations())
        assert r"R_{\mathrm{n}}\left(x\right)" in latex
        assert r"R_{\mathrm{n}} = " not in latex

    def test_upwind_condition_is_shown(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u", domain="rod")
        model.rhs = {
            u: -pybamm.div(pybamm.PrimaryBroadcastToEdges(1, "rod") * pybamm.upwind(u))
        }
        model.initial_conditions = {u: pybamm.Scalar(1)}
        model.boundary_conditions = {u: {"left": (pybamm.Scalar(7), "Dirichlet")}}
        conditions = all_conditions(collect_page(model))
        assert [to_latex(c.rhs) for c in conditions if c.kind == "boundary"] == ["7"]

    def test_conditions_can_be_numbers(self):
        model = rod_model()
        (u,) = model.rhs
        model.initial_conditions.update({u: 0.5})
        model.boundary_conditions[u] = {
            "left": (0, "Dirichlet"),
            "right": (3, "Neumann"),
        }
        latex = [to_latex(c.rhs) for c in all_conditions(collect_page(model))]
        assert latex == ["0", "3", r"\frac{1}{2}"]

    def test_variable_can_be_a_number(self):
        model = rod_model()
        model.variables = {"One": 1.0}
        page = collect_page(model, output_variables=["One"])
        assert [to_latex(output.rhs) for output in page.outputs] == ["1"]

    def test_unknown_output_suggests_names(self, dfn):
        with pytest.raises(KeyError, match=r"Best matches are"):
            dfn.equations(output_variables=["Voltge [V]"])

    def test_output_variables_must_be_a_sequence_of_names(self, dfn):
        with pytest.raises(TypeError, match=r"output_variables"):
            dfn.equations(output_variables="Voltage [V]")

    def test_model_can_choose_its_symbols(self):
        class Rod(pybamm.BaseModel):
            @property
            def default_latex_symbols(self):
                return {"u": "w"}

        model = Rod("Rod")
        u = pybamm.Variable("u")
        model.rhs = {u: -u}
        model.initial_conditions = {u: 1}
        assert collect_page(model).variables[0].symbol == "w"

    @pytest.mark.parametrize("function_first", [True, False])
    def test_limit_in_a_definition_does_not_depend_on_order(self, function_first):
        model = pybamm.BaseModel()
        u, v = pybamm.Variable("u"), pybamm.Variable("v")
        positive = pybamm.maximum(v, pybamm.Parameter("a"))
        of_positive = pybamm.FunctionParameter("Rate", {"Positive part": positive})
        rhs = [(u, of_positive), (v, -positive)]
        model.rhs = dict(rhs if function_first else rhs[::-1])
        model.initial_conditions = {u: 0, v: 0}
        model.variables = {"Positive part": positive}
        page = collect_page(model)
        shown = {d.name: to_latex(d.rhs) for d in page_definitions(page)}
        assert r"\max" in shown["Positive part"]
        assert page.notes == ()

    def test_sum_without_a_name_is_shown_by_its_contents(self, dfn_page):
        symbols = [equation.region or "" for equation in all_equations(dfn_page)]
        assert not any("q_" in symbol for symbol in symbols)

    def test_region_includes_the_position_of_a_particle(self, dfn_page):
        regions = [
            e.region for e in all_equations(dfn_page) if "< r <" in (e.region or "")
        ]
        assert len(regions) == 2
        assert all("< x <" in region for region in regions)

    def test_unused_parameters_are_in_order(self, dfn_page):
        names = [row.name for row in dfn_page.parameters if not row.used_on_page]
        assert names == sorted(names)

    def test_input_and_parameter_with_one_name_have_two_rows(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: pybamm.InputParameter("a") * u + pybamm.Parameter("a")}
        model.initial_conditions = {u: 0}
        rows = collect_page(model).parameters
        assert [row.kind for row in rows] == ["input", "constant"]
        assert len({row.symbol for row in rows}) == 2

    def test_ode_only(self):
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        model.rhs = {a: -a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        (equation,) = all_equations(collect_page(model))
        assert equation.lhs == r"\frac{\mathrm{d} a}{\mathrm{d} t}"
        assert equation.region is None
        assert [condition.kind for condition in equation.conditions] == ["initial"]

    def test_algebraic_only(self):
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        model.algebraic = {a: a - 1}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        (equation,) = all_equations(collect_page(model))
        assert equation.lhs == "0"
        assert [c.kind for c in equation.conditions] == ["initial guess"]

    def test_empty_model_raises(self):
        with pytest.raises(pybamm.ModelError, match="no equations"):
            collect_page(pybamm.BaseModel())

    @pytest.mark.parametrize("process", ["parameters", "discretised"])
    def test_processed_model_raises(self, process):
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        model.rhs = {a: -pybamm.Parameter("k") * a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        pybamm.ParameterValues({"k": 1}).process_model(model)
        if process == "discretised":
            pybamm.Discretisation().process_model(model)
        with pytest.raises(pybamm.ModelError, match="before applying parameter values"):
            collect_page(model)

    def test_missing_initial_condition_raises(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -u}
        with pytest.raises(pybamm.ModelError, match=r"'u' has an rhs equation but no"):
            collect_page(model)

    def test_changed_options_only(self, dfn_page):
        model = pybamm.lithium_ion.DFN({"thermal": "lumped"})
        assert collect_page(model).options == {"thermal": "lumped"}
        assert dfn_page.options == {}

    def test_shared_definitions_appear_once(self, dfn_page):
        symbols = [definition.symbol for definition in page_definitions(dfn_page)]
        assert len(symbols) == len(set(symbols))

    def test_quantities_are_used_before_they_are_defined(self, dfn_page):
        for block in dfn_page.blocks:
            seen = set()
            for definition in block.definitions:
                seen.add(definition.symbol)
                used = {node.label for node in definition.rhs.pre_order()}
                assert not (used & seen) - {definition.symbol}

    def test_every_label_is_explained(self, dfn_page):
        explained = {
            "t",
            "x",
            "r",
            *(definition.symbol for definition in page_definitions(dfn_page)),
            *(row.symbol for row in dfn_page.variables),
            *(row.symbol for row in dfn_page.parameters),
            *(n.shown.label for n in dfn_page.notes if n.kind == "asymptote"),
        }
        shown = {
            node.label
            for expression in page_expressions(dfn_page)
            for node in expression.pre_order()
            if node.label is not None
        }
        assert shown <= explained

    def test_variables(self, dfn_page):
        rows = {row.name: row for row in dfn_page.variables}
        row = rows["Negative particle concentration [mol.m-3]"]
        assert (row.symbol, row.units) == (r"c_{\mathrm{s,n}}", "mol.m-3")

    def test_parameters_are_complete(self, dfn, dfn_page):
        names = [row.name for row in dfn_page.parameters]
        assert {parameter.name for parameter in dfn.parameters} <= set(names)
        assert len(names) == len(set(names))
        used = [row.used_on_page for row in dfn_page.parameters]
        assert used == sorted(used, reverse=True)
        assert set(used) == {True, False}

    def test_function_dependencies(self, dfn_page):
        rows = {row.name: row for row in dfn_page.parameters}
        row = rows["Electrolyte diffusivity [m2.s-1]"]
        assert row.kind == "function"
        (call,) = row.dependencies
        assert [name for _, name in call] == [
            "Electrolyte concentration [mol.m-3]",
            "Temperature [K]",
        ]
        assert call[0][0] == r"c_{\mathrm{e}}"

    def test_function_with_two_calls_has_one_row(self):
        x, y = pybamm.Variable("x"), pybamm.Variable("y")
        model = pybamm.BaseModel()
        ocp = [pybamm.FunctionParameter("U [V]", {"sto": s}) for s in (x, y)]
        model.algebraic = {x: ocp[0] - ocp[1], y: x + y - 1}
        model.initial_conditions = {x: pybamm.Scalar(0), y: pybamm.Scalar(1)}
        (row,) = collect_page(model).parameters
        assert row.dependencies == ((("x", "sto"),), (("y", "sto"),))

    def test_input_and_fixed_parameters(self, dfn_page):
        fixed = {row.symbol: row for row in dfn_page.parameters if row.kind == "fixed"}
        assert set(fixed) == {"F", "R"}
        assert fixed["F"].name == "Faraday constant"
        assert fixed["F"].value == pybamm.constants.F.value

        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        model.rhs = {a: pybamm.InputParameter("k [s-1]") * a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        (row,) = collect_page(model).parameters
        assert (row.name, row.units, row.kind) == ("k [s-1]", "s-1", "input")

    def test_output_variables(self, dfn, dfn_page):
        assert [output.name for output in dfn_page.outputs] == ["Voltage [V]"]
        model = pybamm.BaseModel()
        a = pybamm.Variable("A [m]")
        model.rhs = {a: -a}
        model.initial_conditions = {a: pybamm.Scalar(1)}
        model.variables = {"A [m]": a, "Twice A [m]": 2 * a}
        assert collect_page(model).outputs == ()
        outputs = collect_page(model, ["A [m]", "Twice A [m]"]).outputs
        shown = [(output.symbol, to_latex(output.rhs)) for output in outputs]
        assert shown == [
            (r"\text{A}", r"\text{A}"),
            (r"\text{Twice A}", r"2 \, \text{A}"),
        ]
        with pytest.raises(KeyError, match="Nonsense"):
            collect_page(dfn, ["Nonsense"])

    def test_scaling_notes_name_the_equation(self, dfn_page):
        scaling = [note for note in dfn_page.notes if note.kind == "scaling"]
        assert len({note.within for note in scaling}) == len(scaling) == 3
