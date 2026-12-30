"""Tests for the ParameterSubstitutor class."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import pybamm
from pybamm.parameters.parameter_store import ParameterStore
from pybamm.parameters.parameter_substitutor import ParameterSubstitutor


class TestParameterSubstitutor:
    """Test the ParameterSubstitutor class."""

    def test_init(self):
        store = ParameterStore({"a": 1})
        processor = ParameterSubstitutor(store)
        assert processor._store is store
        assert processor._cache == {}

    def test_clear_cache(self):
        store = ParameterStore({"a": 1})
        processor = ParameterSubstitutor(store)
        # Process a symbol to populate cache
        param = pybamm.Parameter("a")
        processor.process_symbol(param)
        assert len(processor._cache) > 0
        # Clear and verify
        processor.clear_cache()
        assert processor._cache == {}

    def test_cache_property(self):
        store = ParameterStore({"a": 1})
        processor = ParameterSubstitutor(store)
        assert processor.cache == {}


class TestProcessSymbol:
    """Test the process_symbol method."""

    def test_process_parameter(self):
        store = ParameterStore({"My param": 42})
        processor = ParameterSubstitutor(store)
        param = pybamm.Parameter("My param")
        result = processor.process_symbol(param)
        assert isinstance(result, pybamm.Scalar)
        assert result.evaluate() == 42

    def test_process_parameter_caching(self):
        store = ParameterStore({"My param": 42})
        processor = ParameterSubstitutor(store)
        param = pybamm.Parameter("My param")
        result1 = processor.process_symbol(param)
        result2 = processor.process_symbol(param)
        assert result1 is result2  # Should be same object from cache

    def test_process_input_parameter(self):
        store = ParameterStore({"My param": pybamm.InputParameter("My param")})
        processor = ParameterSubstitutor(store)
        param = pybamm.Parameter("My param")
        result = processor.process_symbol(param)
        assert isinstance(result, pybamm.InputParameter)

    def test_process_scalar(self):
        store = ParameterStore({})
        processor = ParameterSubstitutor(store)
        scalar = pybamm.Scalar(42)
        result = processor.process_symbol(scalar)
        assert result is scalar  # Scalars pass through unchanged

    def test_process_number(self):
        store = ParameterStore({})
        processor = ParameterSubstitutor(store)
        result = processor.process_symbol(3.14)
        assert isinstance(result, pybamm.Scalar)
        assert result.evaluate() == 3.14

    def test_process_addition(self):
        store = ParameterStore({"a": 1, "b": 2})
        processor = ParameterSubstitutor(store)
        expr = pybamm.Parameter("a") + pybamm.Parameter("b")
        result = processor.process_symbol(expr)
        assert result.evaluate() == 3

    def test_process_multiplication(self):
        store = ParameterStore({"a": 3, "b": 4})
        processor = ParameterSubstitutor(store)
        expr = pybamm.Parameter("a") * pybamm.Parameter("b")
        result = processor.process_symbol(expr)
        assert result.evaluate() == 12

    def test_process_function_parameter_scalar(self):
        store = ParameterStore({"My func": 42})
        processor = ParameterSubstitutor(store)
        x = pybamm.Scalar(1)
        func_param = pybamm.FunctionParameter("My func", {"x": x})
        result = processor.process_symbol(func_param)
        # Function parameters with scalar values may return Scalar or multiplied result
        assert result.evaluate() == 42

    def test_process_function_parameter_callable(self):
        def my_func(x):
            return 2 * x

        store = ParameterStore({"My func": my_func})
        processor = ParameterSubstitutor(store)
        x = pybamm.Scalar(5)
        func_param = pybamm.FunctionParameter("My func", {"x": x})
        result = processor.process_symbol(func_param)
        assert result.evaluate() == 10

    def test_process_function_parameter_keeps_direct_interpolant_children(self):
        interpolant = pybamm.Interpolant(
            np.array([0, 1]), np.array([298.15, 299.15]), pybamm.t
        )
        original_time = interpolant.children[0]
        original_domains = original_time.domains.copy()
        processor = ParameterSubstitutor(
            ParameterStore({"Ambient temperature [K]": interpolant})
        )
        time = pybamm.PrimaryBroadcast(pybamm.t, "current collector")
        function_parameter = pybamm.FunctionParameter(
            "Ambient temperature [K]", {"Time [s]": time}
        )

        result = processor.process_symbol(function_parameter)
        processed_interpolant = next(
            node for node in result.pre_order() if isinstance(node, pybamm.Interpolant)
        )

        # a directly supplied interpolant is used as given, not rebound to the
        # function parameter's children; it is broadcast onto their domain instead
        assert processed_interpolant.children[0] is original_time
        assert interpolant.children[0] is original_time
        assert original_time.domains == original_domains
        assert result.domains == time.domains
        np.testing.assert_allclose(
            processed_interpolant.evaluate(t=0.5), 298.65, rtol=1e-12
        )

    @pytest.mark.parametrize("differentiate", [False, True])
    def test_post_processor_scales_survive_json(self, differentiate):
        """Scales are matched by input name, not by the function's argument name."""
        c = pybamm.StateVector(slice(0, 1))
        inputs = {"Concentration [mol.m-3]": c}
        j0 = pybamm.FunctionParameter(
            "j0",
            inputs,
            diff_variable=c if differentiate else None,
            post_processor=pybamm.RegulariseSqrtAndPower(
                {c: pybamm.Parameter("c_max")}, inputs
            ),
        )

        def sqrt(c_s):
            return c_s**0.5

        original = pybamm.ParameterValues({"c_max": 1000.0, "j0": sqrt})
        loaded = pybamm.ParameterValues.from_json(original.to_json())

        for concentration in (0.0, 1e-3, 500.0):
            y = np.array([[concentration]])
            np.testing.assert_allclose(
                loaded.process_symbol(j0).evaluate(y=y),
                original.process_symbol(j0).evaluate(y=y),
            )

    def test_process_variable_with_sparse_reference(self):
        store = ParameterStore({})
        processor = ParameterSubstitutor(store)
        variable = pybamm.Variable("a", reference=pybamm.Vector(csr_matrix([[2.0]])))

        result = processor.process_symbol(variable)

        assert isinstance(result.reference, pybamm.Scalar)
        np.testing.assert_allclose(result.reference.evaluate(), 2.0)

    def test_process_missing_parameter(self):
        store = ParameterStore({"a": 1})
        processor = ParameterSubstitutor(store)
        param = pybamm.Parameter("nonexistent")
        with pytest.raises(KeyError, match="not found"):
            processor.process_symbol(param)


class TestEvaluate:
    """Test the evaluate method."""

    def test_evaluate_constant(self):
        store = ParameterStore({"a": 42})
        processor = ParameterSubstitutor(store)
        param = pybamm.Parameter("a")
        result = processor.evaluate(param)
        assert result == 42

    def test_evaluate_expression(self):
        store = ParameterStore({"a": 3, "b": 4})
        processor = ParameterSubstitutor(store)
        expr = pybamm.Parameter("a") + pybamm.Parameter("b")
        result = processor.evaluate(expr)
        assert result == 7

    def test_evaluate_with_input(self):
        store = ParameterStore({"a": pybamm.InputParameter("a")})
        processor = ParameterSubstitutor(store)
        param = pybamm.Parameter("a")
        result = processor.evaluate(param, inputs={"a": 99})
        assert result == 99


class TestProcessGeometry:
    """Test the process_geometry method."""

    def test_process_geometry_basic(self):
        store = ParameterStore({"L_n": 0.1, "L_s": 0.2})
        processor = ParameterSubstitutor(store)

        x_n = pybamm.SpatialVariable("x_n", domain="negative electrode")
        geometry = {
            "negative electrode": {
                x_n: {
                    "min": pybamm.Scalar(0),
                    "max": pybamm.Parameter("L_n"),
                }
            }
        }

        processor.process_geometry(geometry)

        # Check that the parameter was replaced
        assert isinstance(geometry["negative electrode"][x_n]["max"], pybamm.Scalar)
        assert geometry["negative electrode"][x_n]["max"].evaluate() == 0.1
