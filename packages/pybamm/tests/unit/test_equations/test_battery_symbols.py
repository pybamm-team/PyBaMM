"""Tests for the LaTeX symbols of battery quantities."""

import pytest

import pybamm
from pybamm.equations.battery_symbols import QUANTITIES, battery_symbol
from pybamm.equations.names import SymbolNames


class TestBatterySymbol:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("Voltage [V]", "V"),
            ("Electrolyte flux [mol.m-2.s-1]", r"N_{\mathrm{e}}"),
            ("Negative electrode reaction overpotential [V]", r"\eta_{\mathrm{n}}"),
            ("Separator electrolyte potential [V]", r"\phi_{\mathrm{e,sep}}"),
            (
                "Maximum concentration in positive electrode [mol.m-3]",
                r"c_{\mathrm{s,p}}^{\mathrm{max}}",
            ),
            (
                "Secondary: Negative particle diffusivity [m2.s-1]",
                r"D_{\mathrm{n,2}}",
            ),
            (
                "Negative electrode secondary reaction overpotential [V]",
                r"\eta_{\mathrm{n,2}}",
            ),
            (
                "X-averaged electrolyte concentration [mol.m-3]",
                r"\overline{c}_{\mathrm{e}}",
            ),
            (
                "R-averaged negative particle concentration [mol.m-3]",
                r"\langle c \rangle_{\mathrm{s,n}}",
            ),
            (
                "Positive particle concentration distribution [mol.m-3]",
                r"\tilde{c}_{\mathrm{s,p}}",
            ),
            (
                "Negative electrode host site occupancy fraction (2)",
                r"X_{\mathrm{n,2}}",
            ),
            ("Electrode width [m]", "L_{y}"),
            ("Negative electrode ocp [V]", r"U_{\mathrm{eq,n}}"),
            ("Negative electrode OCP [V]", r"U_{\mathrm{n}}"),
            ("x_100", r"x_{\mathrm{100}}"),
            ("y_0_1", r"y_{\mathrm{0,1}}"),
            ("Un(x_100)", r"U_{\mathrm{n,100}}"),
            ("y_init_2", r"y_{\mathrm{2}}^{\mathrm{init}}"),
            ("Open-circuit voltage at 0% SOC [V]", r"U_{\mathrm{0}}"),
            ("Negative electrode overpotential [V]", r"\eta_{\mathrm{n}}"),
            ("j0_p_3 [A.m-2]", r"j_{\mathrm{p,3}}^{\mathrm{0}}"),
        ],
    )
    def test_symbol(self, name, expected):
        assert battery_symbol(name) == expected

    def test_scaled_quantities_have_a_hat(self):
        name = "Negative particle concentration"
        assert battery_symbol(name) == r"\hat{c}_{\mathrm{s,n}}"
        assert battery_symbol(name + " [mol.m-3]") == r"c_{\mathrm{s,n}}"

    def test_units_tell_quantities_apart(self):
        names = ["Total heating [W]", "Total heating [W.m-3]"]
        names += ["Cell temperature [K]", "Cell temperature [degC]"]
        assert len({battery_symbol(name) for name in names}) == len(names)

    @pytest.mark.parametrize(
        "name", ["Thing [m]", "Negative", "Negative thing", "X_n_1", "X_100", ""]
    )
    def test_other_names_have_no_symbol(self, name):
        assert battery_symbol(name) is None

    def test_quantities_are_lower_case(self):
        assert [name for name in QUANTITIES if name != name.lower()] == []

    def test_symbols_are_written_alike(self):
        parts = {part for _, sub, _ in QUANTITIES.values() for part in sub.split(",")}
        # The state of a quantity is a superscript, and what it belongs to a subscript
        assert parts.isdisjoint({"init", "ref", "typ", "max", "min", "eff"})
        words = {part for part in parts if len(part) > 1}
        assert len({word.lower() for word in words}) == len(words)

    def test_parameter_with_the_name_of_a_variable(self):
        name = "Negative electrode active material volume fraction"
        names = SymbolNames({}, {})
        assert names.latex(pybamm.Variable(name)) == r"\epsilon_{\mathrm{s,n}}"
        latex = names.latex(pybamm.Parameter(name))
        assert latex == r"\epsilon_{\mathrm{s,n}}^{\mathrm{init}}"

    def test_model_table_comes_first(self):
        name = "Voltage [V]"
        assert SymbolNames({}, {name: "E"}).latex(pybamm.Variable(name)) == "E"
