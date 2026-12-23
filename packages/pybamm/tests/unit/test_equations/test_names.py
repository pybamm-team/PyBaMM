"""Tests for the LaTeX symbols of model quantities."""

import pytest

import pybamm
from pybamm.equations.names import SymbolNames, maths_text, split_units


class TestSymbolNames:
    def test_order(self):
        x = pybamm.Variable("Thing [m]")
        assert SymbolNames({"Thing [m]": "z"}, {"Thing [m]": "y"}).latex(x) == "z"
        assert SymbolNames({}, {"Thing [m]": "y"}).latex(x) == "y"
        assert SymbolNames({}, {}).latex(x) == r"\text{Thing}"

    def test_print_name(self):
        x = pybamm.Variable("Thing [m]")
        x.print_name = "phi_s_n"
        assert SymbolNames({}, {}).latex(x) == r"\phi_{\mathrm{s,n}}"

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("c", "c"),
            ("c_n", r"c_{\mathrm{n}}"),
            ("phi", r"\phi"),
            ("rod", r"\text{rod}"),
        ],
    )
    def test_short_names_are_maths(self, name, expected):
        assert SymbolNames({}, {}).latex(pybamm.Variable(name)) == expected

    def test_function_calls_share_a_symbol(self):
        def diffusivity(x):
            return pybamm.FunctionParameter("D [m2.s-1]", {"x": x}, print_name="D")

        names = SymbolNames({}, {})
        assert names.latex(diffusivity(pybamm.Variable("a"))) == "D"
        assert names.latex(diffusivity(pybamm.Variable("b"))) == "D"

    @pytest.mark.parametrize(
        ("print_name", "expected"),
        [
            ("Q_Ah", r"Q_{\mathrm{Ah}}"),
            ("a_j_scale", r"a_{\mathrm{j,scale}}"),
            ("L_a + L_b", r"\text{Thing}"),
            (r"D^{\mathrm{0}}", r"D^{\mathrm{0}}"),
            (r"D_ec_{\mathrm{n}}", r"D_{\mathrm{ec,n}}"),
            (r"lambda__{\mathrm{n}}", r"\lambda_{\mathrm{n}}"),
            ("kappa_Li_ion", r"\kappa_{\mathrm{Li,ion}}"),
            (r"c_li_{\mathrm{n}}^{\mathrm{0}}", r"c_{\mathrm{li,n}}^{\mathrm{0}}"),
            (r"c_ox^{\mathrm{typ}}", r"c_{\mathrm{ox}}^{\mathrm{typ}}"),
            ("L_x", "L_{x}"),
            ("dUdT_n", r"dUdT_{\mathrm{n}}"),
            ("get_coupled_variables", r"\text{Thing}"),
            ("electrolyte potential [V]", r"\text{Thing}"),
        ],
    )
    def test_print_names_are_valid_maths(self, print_name, expected):
        thing = 2 * pybamm.Variable("a")
        thing.print_name = print_name
        assert SymbolNames({}, {}).latex(thing, "Thing [m]") == expected

    def test_angle_brackets_and_bars_are_outside_text(self):
        assert maths_text("a<b|c>d") == (r"{\text{a}<\text{b}\vert \text{c}>\text{d}}")

    def test_only_a_function_of_position_is_an_initial_value(self):
        voltage = pybamm.Variable("Voltage [V]")
        x = pybamm.SpatialVariable("x", domain="separator")
        of_position = pybamm.FunctionParameter("Voltage [V]", {"x": x})
        of_state = pybamm.FunctionParameter("Voltage [V]", {"V": voltage})
        for parameter, expected in [
            (of_position, r"V^{\mathrm{init}}"),
            (of_state, r"\text{Voltage}"),
        ]:
            names = SymbolNames({}, {})
            assert names.latex(voltage) == "V"
            assert names.latex(parameter) == expected

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("k_100", r"k_{\mathrm{100}}"),
            ("c_electrolyte", r"c_{\mathrm{electrolyte}}"),
            ("k_plate", r"k_{\mathrm{plate}}"),
        ],
    )
    def test_short_names_keep_every_letter(self, name, expected):
        assert SymbolNames({}, {}).latex(pybamm.Variable(name)) == expected

    @pytest.mark.parametrize("print_name", ["<module>", "<lambda>"])
    def test_code_locations_are_not_symbols(self, print_name):
        function = pybamm.FunctionParameter("Diffusivity [m2.s-1]", {})
        function.print_name = print_name
        assert SymbolNames({}, {}).latex(function) == r"\text{Diffusivity}"

    def test_name_of_an_expression(self):
        a = pybamm.Variable("a")
        assert SymbolNames({}, {}).latex(2 * a, "Flux [A]") == r"\text{Flux}"

    def test_broadcasts_share_a_symbol(self):
        a = pybamm.Variable("A [m]", domain="current collector")
        b = pybamm.Variable("B [m]")
        a.print_name = b.print_name = "c"
        names = SymbolNames({}, {})
        assert names.latex(a) == "c"
        assert names.latex(pybamm.PrimaryBroadcast(a, "separator")) == "c"

    def test_clash_falls_back(self):
        a, b = pybamm.Variable("A [m]"), pybamm.Variable("B [m]")
        a.print_name = b.print_name = "c"
        names = SymbolNames({}, {})
        assert names.latex(a) == "c"
        assert names.latex(b) == r"\text{B}"
        assert names.latex(a) == "c"

    def test_exhausted_names_are_generated(self):
        a, b = pybamm.Variable("A [m]"), pybamm.Variable("A [cm]")
        names = SymbolNames({}, {})
        assert names.latex(a) == r"\text{A}"
        assert names.latex(b) == r"\text{A [cm]}"
        assert names.latex(2 * a, "A [cm]") == "q_{1}"
        assert names.generated() == "q_{2}"

    def test_override_clash_raises(self):
        names = SymbolNames({"A": "c", "B": "c"}, {})
        names.latex(pybamm.Variable("A"))
        with pytest.raises(pybamm.ModelError, match="same symbol"):
            names.latex(pybamm.Variable("B"))

    def test_special_characters(self):
        latex = SymbolNames({}, {}).latex(pybamm.Variable("a_b 5% & #1"))
        assert latex == r"{\text{a}\_\text{b 5}\%\text{ }\&\text{ }\#\text{1}}"

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("Voltage [V]", ("Voltage", "V")),
            ("Porosity", ("Porosity", "")),
            ("Density [kg.m-3]", ("Density", "kg.m-3")),
        ],
    )
    def test_split_units(self, name, expected):
        assert split_units(name) == expected
