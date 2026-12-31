"""Tests for typesetting folded expression trees."""

import numpy as np
import pytest

import pybamm
from pybamm.equations.fold import plain_fold
from pybamm.equations.typeset import equation_latex, to_latex, to_sympy


class TestTypeset:
    def test_heaviside_in_product(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        latex = to_latex(plain_fold(a * (a > b)))
        assert r"\begin{cases}" in latex

    def test_laplacian(self):
        u = pybamm.Variable("u", domain="current collector")
        assert r"\nabla^{2}" in to_latex(plain_fold(pybamm.laplacian(u)))

    def test_grad_squared(self):
        u = pybamm.Variable("u", domain="current collector")
        latex = to_latex(plain_fold(pybamm.grad_squared(u)))
        assert r"\left|\nabla u\right|^{2}" in latex

    def test_unknown_operator_falls_back(self):
        class Mystery(pybamm.UnaryOperator):
            __slots__ = ()

            def __init__(self, child):
                super().__init__("mystery", child)

        latex = to_latex(plain_fold(Mystery(pybamm.Variable("a"))))
        assert latex == r"\operatorname{mystery}\left(a\right)"

    def test_generic_function_keeps_its_name(self):
        def wobble(x):
            return x

        latex = to_latex(plain_fold(pybamm.Function(wobble, pybamm.Variable("a"))))
        assert "wobble" in latex

    def test_whole_number_float(self):
        latex = to_latex(plain_fold(2.0 * pybamm.Variable("a")))
        assert latex == "2 a"

    def test_infinity(self):
        assert to_latex(plain_fold(pybamm.Scalar(np.inf))) == r"\infty"

    def test_vector_shows_its_entries(self):
        latex = to_latex(plain_fold(pybamm.Vector([1.5, 2.5])))
        assert "matrix" in latex and r"1.5\\2.5" in latex

    def test_simple_fraction(self):
        latex = to_latex(plain_fold(0.5 * pybamm.Variable("a")))
        assert latex == r"\frac{a}{2}"

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (1 / 3600, r"\frac{a}{3600}"),
            (0.01, "0.01 a"),
            (0.123456789, "0.123456789 a"),
        ],
    )
    def test_numbers_are_exact(self, value, expected):
        assert to_latex(plain_fold(value * pybamm.Variable("a"))) == expected

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            (pybamm.IndefiniteIntegral, r"\int_{\text{left}}^{x} u \, \mathrm{d}x"),
            (
                pybamm.BackwardIndefiniteIntegral,
                r"\int_{x}^{\text{right}} u \, \mathrm{d}x",
            ),
        ],
    )
    def test_indefinite_integral(self, operator, expected):
        u = pybamm.Variable("u", domain="separator")
        x_s = pybamm.SpatialVariable("x_s", domain="separator")
        assert to_latex(plain_fold(operator(u, x_s))) == expected

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            (lambda u, x: pybamm.grad(u) ** 2, r"\left(\nabla u\right)^{2}"),
            (lambda u, x: 1 / pybamm.grad(u), r"\left(\nabla u\right)^{-1}"),
            (
                lambda u, x: pybamm.Integral(u, x) ** 2,
                r"\left(\int_{\text{separator}} u \, \mathrm{d}x\right)^{2}",
            ),
            (
                lambda u, x: pybamm.boundary_value(u, "right") ** 2,
                r"\left(\left. u \right|_{\text{right}}\right)^{2}",
            ),
            (
                lambda u, x: pybamm.Integral(u + x, x),
                r"\int_{\text{separator}} \left(u + x\right) \, \mathrm{d}x",
            ),
            (
                lambda u, x: pybamm.IndefiniteIntegral(u + x, x),
                r"\int_{\text{left}}^{x} \left(u + x\right) \, \mathrm{d}x",
            ),
            (
                lambda u, x: pybamm.BoundaryValue(u + x, "right"),
                r"\left. \left(u + x\right) \right|_{\text{right}}",
            ),
        ],
    )
    def test_operators_are_bracketed(self, build, expected):
        u = pybamm.Variable("u", domain="separator")
        x = pybamm.SpatialVariable("x", domain="separator")
        assert to_latex(plain_fold(build(u, x))) == expected

    def test_different_operators_with_one_name_do_not_cancel(self):
        class Shift(pybamm.UnaryOperator):
            __slots__ = ("by",)
            _json_extra_fields = ("by",)

            def __init__(self, child, by):
                self.by = by
                super().__init__("shift", child)

        a = pybamm.Variable("a")
        latex = to_latex(plain_fold(Shift(a, 1) / Shift(a, 2)))
        shift = r"\operatorname{shift}\left(a\right)"
        assert latex == rf"\frac{{{shift}}}{{{shift}}}"

    def test_time_integral(self):
        a, start = pybamm.Variable("a"), pybamm.Parameter("b")
        integral = pybamm.ExplicitTimeIntegral(a**2, pybamm.Scalar(0))
        assert to_latex(plain_fold(integral)) == r"\int_{0}^{t} a^{2} \, \mathrm{d}t"
        integral = pybamm.ExplicitTimeIntegral(a, start)
        assert to_latex(plain_fold(integral)) == r"b + \int_{0}^{t} a \, \mathrm{d}t"

    def test_discrete_time_sum(self):
        times = np.array([0.0, 1.0])
        data = pybamm.DiscreteTimeData(times, times, "data")
        total = pybamm.DiscreteTimeSum((pybamm.Variable("a") - data) ** 2)
        latex = to_latex(plain_fold(total))
        assert latex.startswith(r"\sum_{t_{i}} \left(")

    def test_integral_over_several_domains(self):
        domains = ["negative electrode", "separator", "positive electrode"]
        u = pybamm.Variable("u", domain=domains)
        x = pybamm.SpatialVariable("x", domain=domains)
        assert to_latex(plain_fold(pybamm.Integral(u, x))) == (
            r"\int_{\text{negative electrode to positive electrode}} u"
            r" \, \mathrm{d}x"
        )

    @pytest.mark.parametrize("sign", ["", "- "])
    def test_short_decimals_do_not_become_fractions(self, sign):
        value = -273.15 if sign else 273.15
        assert to_latex(plain_fold(pybamm.Scalar(value))) == sign.strip() + "273.15"

    def test_evaluate_at(self):
        u = pybamm.Variable("u", domain="separator")
        latex = to_latex(plain_fold(pybamm.EvaluateAt(u, 0.25)))
        assert latex == r"\left. u \right|_{\frac{1}{4}}"

    def test_comparison_is_a_number(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        assert r"\begin{cases} 1 &" in to_latex(plain_fold(a < b))

    def test_long_sum_of_text_factors_is_spaced(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        a.print_name, b.print_name = r"\text{one}", r"\text{two}"
        terms = plain_fold(a * b + a + b + pybamm.exp(a) + pybamm.exp(b))
        latex = equation_latex("y", terms)
        assert latex.startswith(r"\begin{aligned}")
        assert r"\text{one} \, \text{two}" in latex

    def test_boundary_gradient(self):
        u = pybamm.Variable("u", domain="separator")
        latex = to_latex(plain_fold(pybamm.BoundaryGradient(u, "left")))
        assert latex == r"\left. \nabla u \right|_{\text{left}}"

    def test_names_of_sides_and_domains_are_escaped(self):
        u = pybamm.Variable("u", domain="my_domain")
        latex = to_latex(plain_fold(pybamm.BoundaryValue(u, "x_min")))
        assert latex == r"\left. u \right|_{{\text{x}\_\text{min}}}"
        v = pybamm.Variable("v", domain="other")
        latex = to_latex(plain_fold(pybamm.concatenation(2 * u, 3 * v)))
        assert r"{\text{my}\_\text{domain}}" in latex

    @pytest.mark.parametrize("operator", [pybamm.grad, pybamm.div, pybamm.laplacian])
    def test_derivatives_are_the_last_factor(self, operator):
        u = pybamm.Variable("u", domain="test")
        z = pybamm.Variable("z", domain="test")
        operand = pybamm.grad(u) if operator is pybamm.div else u
        derivative = operator(operand)
        assert to_latex(plain_fold(derivative * z)).startswith(r"z \nabla")
        in_sum = to_latex(plain_fold(derivative * (z + 1) / z))
        assert in_sum.startswith(r"\frac{\left(z + 1\right) \nabla")

    def test_text_factors_are_spaced(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        a.print_name, b.print_name = r"\text{one}", r"\text{two}"
        assert to_latex(plain_fold(a * b)) == r"\text{one} \, \text{two}"

    def test_boundary_value(self):
        u = pybamm.Variable("u", domain="negative electrode")
        latex = to_latex(plain_fold(pybamm.boundary_value(u, "right")))
        assert latex == r"\left. u \right|_{\text{right}}"

    def test_x_average(self):
        u = pybamm.Variable("u", domain="negative electrode")
        assert to_latex(plain_fold(pybamm.x_average(u))) == r"\overline{u}"

    def test_integral_names_each_variable_once(self):
        u = pybamm.Variable("u", domain="negative electrode")
        x = pybamm.SpatialVariable("x_n", domain="negative electrode")
        assert (
            to_latex(plain_fold(pybamm.Integral(u, x)))
            == r"\int_{\text{negative electrode}} u \, \mathrm{d}x"
        )

    def test_concatenation_names_domains(self):
        a = pybamm.Variable("a", domain="negative electrode")
        b = pybamm.Variable("b", domain="separator")
        latex = to_latex(plain_fold(pybamm.concatenation(2 * a, 3 * b)))
        assert r"2 a & \text{negative electrode}" in latex
        assert r"3 b & \text{separator}" in latex

    def test_function_parameter_shows_arguments(self):
        c = pybamm.Variable("c")
        d = pybamm.FunctionParameter("D", {"Conc": c}, print_name="D")
        assert to_latex(plain_fold(d)) == r"D\left(c\right)"

    def test_long_sum_is_split(self):
        terms = sum((pybamm.Variable(n) for n in "bcdefgh"), pybamm.Variable("a"))
        latex = equation_latex("y", plain_fold(terms))
        assert latex.count(r"\\") >= 2
        assert latex.startswith(r"\begin{aligned}")

    def test_short_sum_is_one_line(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        assert equation_latex("y", plain_fold(a + b)) == "y = a + b"

    @pytest.mark.parametrize(
        "build",
        [
            lambda a, b: a * b - a / b,
            lambda a, b: a**b,
            lambda a, b: a * (a > b),
            lambda a, b: pybamm.maximum(a, b),
            lambda a, b: pybamm.sinh(a) + pybamm.exp(-b),
            lambda a, b: pybamm.sign(a - b) * abs(b),
        ],
        ids=["arithmetic", "power", "heaviside", "maximum", "functions", "sign"],
    )
    def test_sympy_value_matches_pybamm(self, build):
        a, b = pybamm.InputParameter("a"), pybamm.InputParameter("b")
        expression = build(a, b)
        typeset = to_sympy(plain_fold(expression))
        value = float(typeset.subs({"a": 1.3, "b": 0.7}))
        expected = float(np.squeeze(expression.evaluate(inputs={"a": 1.3, "b": 0.7})))
        np.testing.assert_allclose(value, expected, rtol=1e-12)


class TestLookalikes:
    """Quantities that differ must not cancel or merge because they look alike."""

    def test_functions_of_different_coordinates(self):
        def porosity(domain):
            x = pybamm.SpatialVariable("x_" + domain[0], domain=domain)
            return pybamm.FunctionParameter("Porosity", {"x": x}), x

        (left, x_n), (right, x_p) = map(
            porosity, ["negative electrode", "positive electrode"]
        )
        for a, b in [
            (pybamm.XAverage(left), pybamm.XAverage(right)),
            (pybamm.XAverage(x_n), pybamm.XAverage(x_p)),
        ]:
            latex = to_latex(plain_fold(pybamm.Subtraction(a, b)))
            assert latex not in ("0", "")
            assert to_latex(plain_fold(a)) in latex

    def test_size_averages_with_different_weights(self):
        domain = "negative particle size"
        c = pybamm.Variable("c", domain=domain)
        f, g = (pybamm.Variable(name, domain=domain) for name in "fg")
        difference = pybamm.SizeAverage(c, f) - pybamm.SizeAverage(c, g)
        latex = to_latex(plain_fold(difference))
        assert latex.count(r"\int") == 4
        assert to_latex(plain_fold(pybamm.SizeAverage(c, f))) == (
            r"\frac{\int f c \, \mathrm{d}\mathcal{R}}"
            r"{\int f \, \mathrm{d}\mathcal{R}}"
        )

    def test_powers_of_operators_and_symbols(self):
        u = pybamm.Variable("u", domain="separator")
        product = pybamm.Parameter("a") ** 2 * pybamm.grad(u) ** 2
        product *= pybamm.XAverage(u) ** 2
        latex = to_latex(plain_fold(product))
        assert "a^{2}" in latex and r"\overline{u}^{2}" in latex

    def test_averages_are_not_bracketed_in_powers(self):
        u = pybamm.Variable("u", domain="separator")
        assert to_latex(plain_fold(pybamm.XAverage(u) ** 2)) == r"\overline{u}^{2}"


class TestReviewedOperators:
    @pytest.mark.parametrize("function", ["min", "max"])
    def test_reductions(self, function):
        u = pybamm.Variable("u", domain="separator")
        latex = to_latex(plain_fold(getattr(pybamm, function)(u)))
        assert latex == rf"\operatorname{{{function}}}\left(u\right)"

    @pytest.mark.parametrize(
        ("coordinates", "measure"),
        [
            ("cartesian", ""),
            ("cylindrical polar", r"2 \pi r \, "),
            ("spherical polar", r"4 \pi r^{2} \, "),
        ],
    )
    def test_integral_has_the_measure_of_its_coordinates(self, coordinates, measure):
        domain = "negative particle"
        u = pybamm.Variable("u", domain=domain)
        r = pybamm.SpatialVariable("r_n", domain=domain, coord_sys=coordinates)
        latex = to_latex(plain_fold(pybamm.Integral(u, r)))
        assert latex == (
            r"\int_{\text{negative particle}} u \, " + measure + r"\mathrm{d}r"
        )

    def test_inner_product(self):
        u, v = (pybamm.Variable(name, domain="separator") for name in "uv")
        product = pybamm.inner(pybamm.grad(u), pybamm.grad(v))
        assert to_latex(plain_fold(product)) == r"\nabla u \cdot \nabla v"

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (1e25, r"1.0 \cdot 10^{25}"),
            (123456, "123456"),
            (1234.5678, "1234.5678"),
            (1 / 3, r"\frac{1}{3}"),
        ],
    )
    def test_numbers_are_short(self, value, expected):
        assert to_latex(plain_fold(pybamm.Scalar(value))) == expected

    def test_equation_with_a_comparison(self):
        u = pybamm.Variable("u")
        latex = equation_latex("y", plain_fold(u < pybamm.Parameter("a")))
        assert r"\begin{cases}" in latex

    def test_wide_sums_are_split_further(self):
        names = [f"{letter * 40}" for letter in "abc"]
        terms = [pybamm.Parameter(f"Long {name}") for name in names]
        narrow = [pybamm.Parameter(name) for name in "abc"]
        assert "aligned" not in equation_latex(
            "y", plain_fold(sum(narrow[1:], narrow[0]))
        )
        latex = equation_latex("y", plain_fold(sum(terms[1:], terms[0])))
        assert latex.count(r"\\") == 1


class TestPi:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (np.pi, r"\pi"),
            (-np.pi, r"- \pi"),
            (4 * np.pi / 3, r"\frac{4 \pi}{3}"),
            (np.sqrt(np.pi), r"\sqrt{\pi}"),
            (np.sqrt(2 * np.pi), r"\sqrt{2} \sqrt{\pi}"),
            (2 / np.sqrt(np.pi), r"\frac{2}{\sqrt{\pi}}"),
            (3.14159, "3.14159"),
            (3.141592653589, "3.141592653589"),
        ],
    )
    def test_multiples_of_pi(self, value, expected):
        assert to_latex(plain_fold(pybamm.Scalar(value))) == expected
