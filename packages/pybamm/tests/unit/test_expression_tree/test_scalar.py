#
# Tests for the Scalar class
#

import numpy as np
import pytest

import pybamm
from tests import get_discretisation_for_testing


class TestScalar:
    def test_scalar_eval(self):
        a = pybamm.Scalar(5)
        assert a.value == 5
        assert a.evaluate() == 5

    def test_scalar_operations(self):
        a = pybamm.Scalar(5)
        b = pybamm.Scalar(6)
        assert (a + b).evaluate() == 11
        assert (a - b).evaluate() == -1
        assert (a * b).evaluate() == 30
        assert (a / b).evaluate() == 5 / 6

    def test_scalar_eq(self):
        a1 = pybamm.Scalar(4)
        a2 = pybamm.Scalar(4)
        assert a1 == a2
        a3 = pybamm.Scalar(5)
        assert a1 != a3

    @pytest.mark.parametrize("number", [2, 2.0, 2 + 0j, np.int64(2), np.float64(2)])
    def test_numeric_dictionary_keys(self, number):
        scalar = pybamm.Scalar(2)
        assert {scalar: "value"}[number] == "value"
        assert {number: "value"}[scalar] == "value"
        assert len({scalar, number, 2 + 1j}) == 2

    def test_numeric_comparison_preserves_precision(self):
        assert pybamm.Scalar(2**53) != 2**53 + 1
        assert pybamm.Scalar(2**53) != np.int64(2**53 + 1)
        assert np.int64(2**53 + 1) != pybamm.Scalar(2**53)

    def test_signed_zero_dictionary_keys(self):
        positive, negative = pybamm.Scalar(0.0), pybamm.Scalar(-0.0)
        assert positive.id != negative.id
        assert hash(positive) == hash(negative) == hash(0)
        assert {positive: "positive", negative: "negative"}[-0.0] == "positive"
        assert len({positive, negative, 0}) == len({0, negative, positive}) == 2
        assert np.signbit(negative.evaluate())

    def test_signed_zero_in_cached_expressions(self):
        positive = pybamm.Function(np.copysign, pybamm.t, 0.0)
        negative = pybamm.Function(np.copysign, pybamm.t, -0.0)
        expression = pybamm.Subtraction(positive, negative)
        expected = expression.evaluate(t=1.0)
        assert expected == pytest.approx(2.0)
        assert pybamm.EvaluatorPython(expression)(t=1.0) == pytest.approx(expected)
        rewritten = pybamm.replace(expression, {pybamm.t: 1.0}, simplify=False)
        assert rewritten.evaluate() == pytest.approx(expected)

    def test_nan_dictionary_keys(self):
        number = float("nan")
        scalar = pybamm.Scalar(number)
        assert {scalar: "value"}[scalar.create_copy()] == "value"
        assert scalar != number

    def test_only_plain_scalars_compare_equal_to_numbers(self):
        assert pybamm.Constant(2, "c") != 2
        assert pybamm.Scalar(2).with_domains({"primary": "separator"}) != 2

    def test_to_equation(self):
        a = pybamm.Scalar(3)
        b = pybamm.Scalar(4)

        # Test value
        assert str(a.to_equation()) == "3.0"

        # Test print_name
        b.print_name = "test"
        assert str(b.to_equation()) == "test"

    def test_copy(self):
        a = pybamm.Scalar(5)
        b = a.create_copy()
        assert a == b

    def test_to_from_json(self, mocker):
        a = pybamm.Scalar(5)
        json_dict = {"name": "5.0", "value": 5.0}

        assert a.to_json() == json_dict

        assert pybamm.Scalar._from_json(json_dict) == a


class TestConstant:
    def test_constant_eval(self):
        a = pybamm.Constant(5, "a")
        assert a.value == 5
        assert a.evaluate() == 5
        assert a.name == "a"

    def test_constant_operations(self):
        a = pybamm.Constant(5, "a")
        b = pybamm.Constant(6, "b")
        c = a + b
        assert str(c) == "a + b"
        assert c.is_constant() is False
        assert c.evaluate() == 11
        assert isinstance(c, pybamm.Addition)

    def test_simplify_on_discretisation(self):
        a = pybamm.Variable("a")
        b = pybamm.Scalar(4)
        c = pybamm.Constant(5, "c")
        expr = a * (b * c)

        disc = get_discretisation_for_testing()
        disc.y_slices = {a: [slice(0, 1)]}

        disc_expr = disc.process_symbol(expr)
        assert isinstance(disc_expr, pybamm.Multiplication)
        assert disc_expr.children[0] == pybamm.Scalar(20)
        assert isinstance(disc_expr.children[1], pybamm.StateVector)
        assert disc_expr.children[1].y_slices == (slice(0, 1, None),)
