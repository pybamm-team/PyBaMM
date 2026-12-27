#
# Tests for the Parameter class
#

import numbers
import pickle

import numpy as np
import pytest
import sympy

import pybamm


class UnhashableScale:
    """A picklable post-processor that defines ``__eq__`` but not ``__hash__``."""

    def __eq__(self, other):
        return isinstance(other, UnhashableScale)

    def __call__(self, symbol, inputs=None):
        return 2 * symbol


class TestParameter:
    def test_parameter_init(self):
        a = pybamm.Parameter("a")
        assert a.name == "a"
        assert a.domain == []

    def test_evaluate_for_shape(self):
        a = pybamm.Parameter("a")
        assert isinstance(a.evaluate_for_shape(), numbers.Number)

    def test_to_equation(self):
        func = pybamm.Parameter("test_string")
        func1 = pybamm.Parameter("test_name")

        # Test print_name
        func.print_name = "test"
        assert func.to_equation() == sympy.Symbol("test")

        # Test name
        assert func1.to_equation() == sympy.Symbol("test_name")

    def test_to_from_json_round_trip(self):
        from pybamm.expression_tree.operations.serialise import (
            convert_symbol_from_json,
            convert_symbol_to_json,
        )

        func = pybamm.Parameter("test_string")
        reconstructed = convert_symbol_from_json(convert_symbol_to_json(func))

        assert isinstance(reconstructed, pybamm.Parameter)
        assert reconstructed.name == func.name
        assert reconstructed.id == func.id


class TestFunctionParameter:
    def test_function_parameter_init(self):
        var = pybamm.Variable("var")
        func = pybamm.FunctionParameter("func", {"var": var})
        assert func.name == "func"
        assert func.children[0] == var
        assert func.domain == []
        assert func.diff_variable is None

    def test_function_parameter_diff(self):
        var = pybamm.Variable("var")
        func = pybamm.FunctionParameter("a", {"var": var}).diff(var)
        assert func.diff_variable == var

    def test_evaluate_for_shape(self):
        a = pybamm.Parameter("a")
        func = pybamm.FunctionParameter("func", {"2a": 2 * a})
        assert isinstance(func.evaluate_for_shape(), numbers.Number)

    def test_evaluate_for_shape_with_vector_input(self):
        x = pybamm.InputParameter("x", expected_size=2)
        func = pybamm.FunctionParameter("func", {"x": x})
        result = func.evaluate_for_shape()
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 1)

    def test_copy(self):
        a = pybamm.Parameter("a")
        func = pybamm.FunctionParameter("func", {"2a": 2 * a})

        new_func = func.create_copy()
        assert func.input_names == new_func.input_names

    def test_print_input_names(self):
        var = pybamm.Variable("var")
        func = pybamm.FunctionParameter("a", {"var": var})
        func.print_input_names()

    def test_get_children_domains(self):
        var = pybamm.Variable("var", domain=["negative electrode"])
        var_2 = pybamm.Variable("var", domain=["positive electrode"])
        with pytest.raises(pybamm.DomainError):
            pybamm.FunctionParameter("a", {"var": var, "var 2": var_2})

    def test_set_input_names(self):
        var = pybamm.Variable("var")
        func = pybamm.FunctionParameter("a", {"var": var})

        assert func.input_names == ["var"]
        # input names are fixed at construction
        with pytest.raises(AttributeError):
            func.input_names = ["first", "second"]

        with pytest.raises(TypeError):
            pybamm.FunctionParameter._check_input_names({"wrong": "input type"})

        with pytest.raises(TypeError):
            pybamm.FunctionParameter._check_input_names([var])

    def test_print_name(self):
        def myfun(x):
            return pybamm.FunctionParameter("my function", {"x": x})

        def _myfun(x):
            return pybamm.FunctionParameter("my function", {"x": x})

        x = pybamm.Scalar(1)
        assert myfun(x).print_name == "myfun"
        assert _myfun(x).print_name is None

    def test_diff_without_print_name(self):
        # A parameter with no print name stays without one when differentiated
        t = pybamm.t
        param = pybamm.FunctionParameter("my function", {"t": t}, print_name=None)
        derivative = param.diff(t)
        assert derivative.print_name is None
        assert derivative.to_equation() == sympy.Symbol("my function'")

        param.print_name = "f"
        assert param.diff(t).print_name == "f'"

    def test_function_parameter_to_equation(self):
        func = pybamm.FunctionParameter("test", {"x": pybamm.Scalar(1)})
        func1 = pybamm.FunctionParameter("func", {"var": pybamm.Variable("var")})

        # Test print_name
        func.print_name = "test"
        assert func.to_equation() == sympy.Symbol("test")

        # Test name
        func1.print_name = None
        assert func1.to_equation() == sympy.Symbol("func")

    def test_to_from_json_round_trip(self):
        from pybamm.expression_tree.operations.serialise import (
            convert_symbol_from_json,
            convert_symbol_to_json,
        )

        func = pybamm.FunctionParameter("test", {"x": pybamm.Scalar(1)})
        reconstructed = convert_symbol_from_json(convert_symbol_to_json(func))

        assert isinstance(reconstructed, pybamm.FunctionParameter)
        assert reconstructed.name == func.name
        assert reconstructed.input_names == func.input_names
        assert reconstructed.id == func.id

    def test_function_parameter_post_processor(self):
        """Test that post_processor is stored and propagated correctly."""
        var = pybamm.Variable("var")

        # Define a simple post processor
        def my_processor(symbol, processor=None):
            return symbol * 2

        func = pybamm.FunctionParameter(
            "func", {"var": var}, post_processor=my_processor
        )
        assert func.post_processor is my_processor

        # Test post_processor is preserved in create_copy
        new_func = func.create_copy()
        assert new_func.post_processor is my_processor

        # Test post_processor is preserved in diff
        diff_func = func.diff(var)
        assert diff_func.post_processor is my_processor

        # Test without post_processor (default)
        func_no_pp = pybamm.FunctionParameter("func2", {"var": var})
        assert func_no_pp.post_processor is None

    def test_function_parameter_post_processor_in_id(self):
        x0 = pybamm.Parameter("x0")
        values = {"f": lambda x: x + 1, "x0": 1.0}
        plain = pybamm.FunctionParameter("f", {"x": x0})
        doubled = pybamm.FunctionParameter(
            "f", {"x": x0}, post_processor=lambda f, inputs: 2 * f
        )
        assert plain.id != doubled.id

        # a shared ParameterValues must not reuse one result for the other
        param = pybamm.ParameterValues(values)
        assert param.process_symbol(plain).evaluate() == pytest.approx(2)
        assert param.process_symbol(doubled).evaluate() == pytest.approx(4)

    def test_function_parameter_post_processor_key_after_unpickling(self):
        """A FunctionParameter pickled before its post-processor key was stored
        gets the key back when unpickled, so its id matches the original."""
        c = pybamm.Variable("c")
        inputs = {"c": c}
        regulariser = pybamm.RegulariseSqrtAndPower({c: 1.0}, inputs=inputs)
        func_param = pybamm.FunctionParameter("j0", inputs, post_processor=regulariser)

        assert pickle.loads(pickle.dumps(func_param)).id == func_param.id
        state = func_param.__getstate__()
        del state["_post_processor_key"]
        restored = object.__new__(pybamm.FunctionParameter)
        restored.__setstate__(state)
        assert restored.id == func_param.id

    def test_function_parameter_unhashable_key_after_unpickling(self):
        """An unhashable post-processor is a new object once unpickled, so its key
        is rebuilt for that object rather than kept from the pickled state."""
        unhashable = pybamm.FunctionParameter(
            "f", {"x": pybamm.Parameter("x0")}, post_processor=UnhashableScale()
        )
        restored = pickle.loads(pickle.dumps(unhashable))
        key = (UnhashableScale, id(restored.post_processor))
        assert restored._post_processor_key == key
        assert restored.id != unhashable.id

    def test_function_parameter_unhashable_post_processor(self):
        """A post-processor that defines __eq__ but not __hash__ is compared by
        object identity: the same object gives equal ids, two instances give
        different ids, and processing still works."""
        x0 = pybamm.Parameter("x0")
        scale = UnhashableScale()
        first = pybamm.FunctionParameter("f", {"x": x0}, post_processor=scale)
        same = pybamm.FunctionParameter("f", {"x": x0}, post_processor=scale)
        other = pybamm.FunctionParameter(
            "f", {"x": x0}, post_processor=UnhashableScale()
        )
        assert first.id == same.id
        assert first.id != other.id

        param = pybamm.ParameterValues({"f": lambda x: x + 1, "x0": 1.0})
        assert param.process_symbol(first).evaluate() == pytest.approx(4)
