#
# Test for the evaluate-to-python functions
#

import math
import pickle
import re
from collections import OrderedDict

import numpy as np
import pytest
import scipy.sparse

import pybamm
from tests import get_1p1d_discretisation_for_testing, get_discretisation_for_testing

if pybamm.has_jax():
    import jax
from tests import (
    function_test,
    multi_var_function_test,
)


class TestEvaluate:
    def test_find_symbols(self):
        a = pybamm.StateVector(slice(0, 1))
        b = pybamm.StateVector(slice(1, 2))

        # test a + b
        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        expr = a + b
        pybamm.find_symbols(expr, constant_symbols, variable_symbols)
        assert len(constant_symbols) == 0

        # test keys of known_symbols
        assert next(iter(variable_symbols.keys())) == a.id
        assert list(variable_symbols.keys())[1] == b.id
        assert list(variable_symbols.keys())[2] == expr.id

        # test values of variable_symbols
        assert next(iter(variable_symbols.values())) == "y[0:1]"
        assert list(variable_symbols.values())[1] == "y[1:2]"

        var_a = pybamm.id_to_python_variable(a.id)
        var_b = pybamm.id_to_python_variable(b.id)
        assert list(variable_symbols.values())[2] == f"{var_a} + {var_b}"

        # test identical subtree
        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        expr = a + b + b
        pybamm.find_symbols(expr, constant_symbols, variable_symbols)
        assert len(constant_symbols) == 0

        # test keys of variable_symbols
        assert next(iter(variable_symbols.keys())) == a.id
        assert list(variable_symbols.keys())[1] == b.id
        assert list(variable_symbols.keys())[2] == expr.children[0].id
        assert list(variable_symbols.keys())[3] == expr.id

        # test values of variable_symbols
        assert next(iter(variable_symbols.values())) == "y[0:1]"
        assert list(variable_symbols.values())[1] == "y[1:2]"
        assert list(variable_symbols.values())[2] == f"{var_a} + {var_b}"

        var_child = pybamm.id_to_python_variable(expr.children[0].id)
        assert list(variable_symbols.values())[3] == f"{var_child} + {var_b}"

        # test unary op
        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        expr = pybamm.maximum(a, -(b))
        pybamm.find_symbols(expr, constant_symbols, variable_symbols)
        assert len(constant_symbols) == 0

        # test keys of variable_symbols
        assert next(iter(variable_symbols.keys())) == a.id
        assert list(variable_symbols.keys())[1] == b.id
        assert list(variable_symbols.keys())[2] == expr.children[1].id
        assert list(variable_symbols.keys())[3] == expr.id

        # test values of variable_symbols
        assert next(iter(variable_symbols.values())) == "y[0:1]"
        assert list(variable_symbols.values())[1] == "y[1:2]"
        assert list(variable_symbols.values())[2] == f"-({var_b})"
        var_child = pybamm.id_to_python_variable(expr.children[1].id)
        assert list(variable_symbols.values())[3] == f"np.maximum({var_a},{var_child})"

        # test function
        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        expr = pybamm.Function(function_test, a)
        pybamm.find_symbols(expr, constant_symbols, variable_symbols)
        assert next(iter(constant_symbols.keys())) == expr.id
        assert next(iter(constant_symbols.values())) == function_test
        assert next(iter(variable_symbols.keys())) == a.id
        assert list(variable_symbols.keys())[1] == expr.id
        assert next(iter(variable_symbols.values())) == "y[0:1]"
        var_funct = pybamm.id_to_python_variable(expr.id, True)
        assert list(variable_symbols.values())[1] == f"{var_funct}({var_a})"

        # test matrix
        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        A = pybamm.Matrix([[1, 2], [3, 4]])
        pybamm.find_symbols(A, constant_symbols, variable_symbols)
        assert len(variable_symbols) == 0
        assert next(iter(constant_symbols.keys())) == A.id
        np.testing.assert_allclose(
            next(iter(constant_symbols.values())), np.array([[1, 2], [3, 4]])
        )

        # test sparse matrix
        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        A = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[0, 2], [0, 4]])))
        pybamm.find_symbols(A, constant_symbols, variable_symbols)
        assert len(variable_symbols) == 0
        assert next(iter(constant_symbols.keys())) == A.id
        np.testing.assert_allclose(
            next(iter(constant_symbols.values())).toarray(), A.entries.toarray()
        )

        # test numpy concatentate
        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        expr = pybamm.NumpyConcatenation(a, b)
        pybamm.find_symbols(expr, constant_symbols, variable_symbols)
        assert len(constant_symbols) == 0
        assert next(iter(variable_symbols.keys())) == a.id
        assert list(variable_symbols.keys())[1] == b.id
        assert list(variable_symbols.keys())[2] == expr.id
        assert (
            list(variable_symbols.values())[2] == f"np.concatenate(({var_a},{var_b}))"
        )

        # test domain concatentate
        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        expr = pybamm.NumpyConcatenation(a, b)
        pybamm.find_symbols(expr, constant_symbols, variable_symbols)
        assert len(constant_symbols) == 0
        assert next(iter(variable_symbols.keys())) == a.id
        assert list(variable_symbols.keys())[1] == b.id
        assert list(variable_symbols.keys())[2] == expr.id
        assert (
            list(variable_symbols.values())[2] == f"np.concatenate(({var_a},{var_b}))"
        )

        # test that Concatentation throws
        a = pybamm.StateVector(slice(0, 1), domain="test a")
        b = pybamm.StateVector(slice(1, 2), domain="test b")

        expr = pybamm.concatenation(a, b)
        with pytest.raises(NotImplementedError):
            pybamm.find_symbols(expr, constant_symbols, variable_symbols)

        # test that these nodes throw
        for expr in (pybamm.Variable("a"), pybamm.Parameter("a")):
            with pytest.raises(NotImplementedError):
                pybamm.find_symbols(expr, constant_symbols, variable_symbols)

    def test_domain_concatenation(self):
        disc = get_discretisation_for_testing()
        mesh = disc.mesh

        a_dom = ["negative electrode"]
        b_dom = ["positive electrode"]
        a_pts = mesh[a_dom[0]].npts
        b_pts = mesh[b_dom[0]].npts
        a = pybamm.StateVector(slice(0, a_pts), domain=a_dom)
        b = pybamm.StateVector(slice(a_pts, a_pts + b_pts), domain=b_dom)
        y = np.empty((a_pts + b_pts, 1))
        for i in range(len(y)):
            y[i] = i

        # concatenate
        expr = pybamm.DomainConcatenation([a, b], mesh)

        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        pybamm.find_symbols(expr, constant_symbols, variable_symbols)
        assert next(iter(variable_symbols.keys())) == a.id
        assert list(variable_symbols.keys())[1] == b.id
        assert list(variable_symbols.keys())[2] == expr.id

        var_a = pybamm.id_to_python_variable(a.id)
        var_b = pybamm.id_to_python_variable(b.id)
        assert len(constant_symbols) == 0
        assert (
            list(variable_symbols.values())[2]
            == f"np.concatenate(({var_a}[0:{a_pts}],{var_b}[0:{b_pts}]))"
        )

        evaluator = pybamm.EvaluatorPython(expr)
        result = evaluator(y=y)
        np.testing.assert_allclose(result, expr.evaluate(y=y))

        # check that concatenating a single domain is consistent
        expr = pybamm.DomainConcatenation([a], mesh)
        evaluator = pybamm.EvaluatorPython(expr)
        result = evaluator(y=y)
        np.testing.assert_allclose(result, expr.evaluate(y=y))

        # check the reordering in case a child vector has to be split up
        a_dom = ["separator"]
        b_dom = ["negative electrode", "positive electrode"]
        b0_pts = mesh[b_dom[0]].npts
        a0_pts = mesh[a_dom[0]].npts
        b1_pts = mesh[b_dom[1]].npts

        a = pybamm.StateVector(slice(0, a0_pts), domain=a_dom)
        b = pybamm.StateVector(slice(a0_pts, a0_pts + b0_pts + b1_pts), domain=b_dom)

        y = np.empty((a0_pts + b0_pts + b1_pts, 1))
        for i in range(len(y)):
            y[i] = i

        var_a = pybamm.id_to_python_variable(a.id)
        var_b = pybamm.id_to_python_variable(b.id)
        expr = pybamm.DomainConcatenation([a, b], mesh)
        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        pybamm.find_symbols(expr, constant_symbols, variable_symbols)

        b0_str = f"{var_b}[0:{b0_pts}]"
        a0_str = f"{var_a}[0:{a0_pts}]"
        b1_str = f"{var_b}[{b0_pts}:{b0_pts + b1_pts}]"

        assert len(constant_symbols) == 0
        assert (
            list(variable_symbols.values())[2]
            == f"np.concatenate(({a0_str},{b0_str},{b1_str}))"
        )

        evaluator = pybamm.EvaluatorPython(expr)
        result = evaluator(y=y)
        np.testing.assert_allclose(result, expr.evaluate(y=y))

    def test_domain_concatenation_2D(self):
        disc = get_1p1d_discretisation_for_testing()

        a_dom = ["negative electrode"]
        b_dom = ["separator"]
        a = pybamm.Variable("a", domain=a_dom)
        b = pybamm.Variable("b", domain=b_dom)
        conc = pybamm.concatenation(2 * a, 3 * b)
        disc.set_variable_slices([a, b])
        expr = disc.process_symbol(conc)
        assert isinstance(expr, pybamm.DomainConcatenation)

        y = np.empty((expr._size, 1))
        for i in range(len(y)):
            y[i] = i

        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        pybamm.find_symbols(expr, constant_symbols, variable_symbols)

        assert len(constant_symbols) == 0

        evaluator = pybamm.EvaluatorPython(expr)
        result = evaluator(y=y)
        np.testing.assert_allclose(result, expr.evaluate(y=y))

        # check that concatenating a single domain is consistent
        expr = disc.process_symbol(pybamm.concatenation(a))
        evaluator = pybamm.EvaluatorPython(expr)
        result = evaluator(y=y)
        np.testing.assert_allclose(result, expr.evaluate(y=y))

    def test_to_python(self):
        a = pybamm.StateVector(slice(0, 1))
        b = pybamm.StateVector(slice(1, 2))

        # test a * b
        expr = a + b
        _constant_str, variable_str = pybamm.to_python(expr)
        expected_str = (
            r"var_[0-9m]+ = y\[0:1\].*\n"
            r"var_[0-9m]+ = y\[1:2\].*\n"
            r"var_[0-9m]+ = var_[0-9m]+ \+ var_[0-9m]+"
        )

        assert re.search(expected_str, variable_str)

    def test_evaluator_python(self):
        a = pybamm.StateVector(slice(0, 1))
        b = pybamm.StateVector(slice(1, 2))

        y_tests = [np.array([[2], [3]]), np.array([[1], [3]])]
        t_tests = [1, 2]

        # test a * b
        expr = a * b
        evaluator = pybamm.EvaluatorPython(expr)
        result = evaluator(t=None, y=np.array([[2], [3]]))
        assert result == 6
        result = evaluator(t=None, y=np.array([[1], [3]]))
        assert result == 3

        # test function(a*b)
        expr = pybamm.Function(function_test, a * b)
        evaluator = pybamm.EvaluatorPython(expr)
        result = evaluator(t=None, y=np.array([[2], [3]]))
        assert result == 12

        expr = pybamm.Function(multi_var_function_test, a, b)
        evaluator = pybamm.EvaluatorPython(expr)
        result = evaluator(t=None, y=np.array([[2], [3]]))
        assert result == 5

        # test a constant expression
        expr = pybamm.Scalar(2) * pybamm.Scalar(3)
        evaluator = pybamm.EvaluatorPython(expr)
        result = evaluator()
        assert result == 6

        # test a larger expression
        expr = a * b + b + a**2 / b + 2 * a + b / 2 + 4
        evaluator = pybamm.EvaluatorPython(expr)
        for y in y_tests:
            result = evaluator(t=None, y=y)
            assert result == expr.evaluate(t=None, y=y)

        # test something with time
        expr = a * pybamm.t
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            assert result == expr.evaluate(t=t, y=y)

        # test something with a matrix multiplication
        A = pybamm.Matrix([[1, 2], [3, 4]])
        expr = A @ pybamm.StateVector(slice(0, 2))
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test something with a heaviside
        a = pybamm.Vector([1, 2])
        expr = a <= pybamm.StateVector(slice(0, 2))
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        expr = a > pybamm.StateVector(slice(0, 2))
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        expr = -(a > pybamm.StateVector(slice(0, 2)))
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, -1.0 * (a.entries > y[:2]))

        # test something with a minimum or maximum
        a = pybamm.Vector([1, 2])
        expr = pybamm.minimum(a, pybamm.StateVector(slice(0, 2)))
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        expr = pybamm.maximum(a, pybamm.StateVector(slice(0, 2)))
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test something with an index
        expr = pybamm.Index(A @ pybamm.StateVector(slice(0, 2)), 0)
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            assert result == expr.evaluate(t=t, y=y)

        # test something with a sparse matrix multiplication
        A = pybamm.Matrix([[1, 2], [3, 4]])
        B = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[1, 0], [0, 4]])))
        C = pybamm.Matrix(scipy.sparse.coo_matrix(np.array([[1, 0], [0, 4]])))
        expr = A @ B @ C @ pybamm.StateVector(slice(0, 2))
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        expr = B @ pybamm.StateVector(slice(0, 2))
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test numpy concatenation
        a = pybamm.StateVector(slice(0, 1))
        b = pybamm.StateVector(slice(1, 2))
        c = pybamm.StateVector(slice(2, 3))

        y_tests = [np.array([[2], [3], [4]]), np.array([[1], [3], [2]])]
        t_tests = [1, 2]
        expr = pybamm.NumpyConcatenation(a, b)
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))
        expr = pybamm.NumpyConcatenation(a, c)
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test sparse stack
        A = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[1, 0], [0, 4]])))
        B = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[2, 0], [5, 0]])))
        a = pybamm.StateVector(slice(0, 1))
        expr = pybamm.SparseStack(A, a * B)
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y).toarray()
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y).toarray())
        expr = pybamm.SparseStack(A)
        evaluator = pybamm.EvaluatorPython(expr)
        result = evaluator().toarray()
        np.testing.assert_allclose(result, expr.evaluate().toarray())

        # test Inner
        expr = pybamm.Inner(a, b)
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        v = pybamm.StateVector(slice(0, 2))
        A = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[1, 0], [0, 4]])))
        for expr in [pybamm.Inner(A, v), pybamm.Inner(v, A)]:
            evaluator = pybamm.EvaluatorPython(expr)
            for t, y in zip(t_tests, y_tests, strict=False):
                result = evaluator(t=t, y=y).toarray()
                np.testing.assert_allclose(result, expr.evaluate(t=t, y=y).toarray())

        y_tests = [np.array([[2], [3], [4], [5]]), np.array([[1], [3], [2], [1]])]
        t_tests = [1, 2]
        a = pybamm.StateVector(slice(0, 1), slice(3, 4))
        b = pybamm.StateVector(slice(1, 3))
        expr = a * b
        evaluator = pybamm.EvaluatorPython(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test Arcsinh2 (two-argument arcsinh with regularisation)
        a = pybamm.StateVector(slice(0, 1))
        b = pybamm.StateVector(slice(1, 2))
        expr = pybamm.Arcsinh2(a, b)
        evaluator = pybamm.EvaluatorPython(expr)
        for y in y_tests:
            result = evaluator(t=None, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=None, y=y))

        # test RegPower without scale
        x = pybamm.StateVector(slice(0, 1))
        rp = pybamm.RegPower(x, 0.5)
        evaluator = pybamm.EvaluatorPython(rp)
        for y in [np.array([[4.0]]), np.array([[9.0]]), np.array([[0.0]])]:
            result = evaluator(y=y)
            np.testing.assert_allclose(result, rp.evaluate(y=y))

        # test RegPower with constant scale
        rp_scaled = pybamm.RegPower(x, 0.5, scale=10.0)
        evaluator_scaled = pybamm.EvaluatorPython(rp_scaled)
        for y in [np.array([[4.0]]), np.array([[100.0]])]:
            result = evaluator_scaled(y=y)
            np.testing.assert_allclose(result, rp_scaled.evaluate(y=y))

        # test RegPower with non-constant scale (StateVector)
        scale_sv = pybamm.StateVector(slice(1, 2))
        rp_var_scale = pybamm.RegPower(x, 0.5, scale=scale_sv)
        evaluator_var_scale = pybamm.EvaluatorPython(rp_var_scale)
        for y in [np.array([[4.0], [10.0]]), np.array([[100.0], [50.0]])]:
            result = evaluator_var_scale(y=y)
            np.testing.assert_allclose(result, rp_var_scale.evaluate(y=y))

        # test RegPower with delta=0 (fallback to power)
        x = pybamm.InputParameter("x")
        reg = pybamm.RegPower(x, 0.5, delta=0)
        result = reg._casadi_evaluate(4, 0.5, 1.0)
        assert float(result) == pytest.approx(2.0)

    def test_evaluator_python_pickle_roundtrip(self):
        a = pybamm.StateVector(slice(0, 1))
        expr = a**2 + pybamm.Scalar(2)
        evaluator = pybamm.EvaluatorPython(expr)
        restored = pickle.loads(pickle.dumps(evaluator))
        y = np.array([[3.0]])
        np.testing.assert_allclose(restored(y=y), evaluator(y=y))

    @pytest.mark.skipif(not pybamm.has_jax(), reason="JAX is not available")
    def test_jax_index_and_equality(self):
        value = pybamm.Index(pybamm.InputParameter("value"), 0)
        state = pybamm.StateVector(slice(0, 2))
        total = pybamm.Equality(state, 1) + pybamm.Equality(state, value)
        result = pybamm.EvaluatorJax(total)(
            y=np.array([1.0, 2.0]), inputs={"value": 1.0}
        )
        np.testing.assert_array_equal(result, [[2.0], [0.0]])

    def test_evaluator_python_modulo_truncates_toward_zero(self):
        expr = pybamm.Modulo(pybamm.InputParameter("a"), pybamm.InputParameter("b"))
        evaluator = pybamm.EvaluatorPython(expr)
        for left, right in [(7, 3), (-7, 3), (7, -3), (-7, -3)]:
            result = evaluator(inputs={"a": left, "b": right})
            assert result == pytest.approx(math.fmod(left, right))

    @pytest.mark.skipif(not pybamm.has_jax(), reason="jax or jaxlib is not installed")
    def test_find_symbols_jax(self):
        # test sparse conversion
        constant_symbols = OrderedDict()
        variable_symbols = OrderedDict()
        A = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[0, 2], [0, 4]])))
        pybamm.find_symbols(A, constant_symbols, variable_symbols, output_jax=True)
        assert len(variable_symbols) == 0
        assert next(iter(constant_symbols.keys())) == A.id
        np.testing.assert_allclose(
            next(iter(constant_symbols.values())).toarray(), A.entries.toarray()
        )

    @pytest.mark.skipif(not pybamm.has_jax(), reason="jax or jaxlib is not installed")
    def test_evaluator_jax(self):
        a = pybamm.StateVector(slice(0, 1))
        b = pybamm.StateVector(slice(1, 2))

        y_tests = [
            np.array([[2.0], [3.0]]),
            np.array([[1.0], [3.0]]),
            np.array([1.0, 3.0]),
        ]
        t_tests = [1.0, 2.0]

        # test a * b
        expr = a * b
        evaluator = pybamm.EvaluatorJax(expr)
        result = evaluator(t=None, y=np.array([[2], [3]]))
        assert result == 6
        result = evaluator(t=None, y=np.array([[1], [3]]))
        assert result == 3

        # test function(a*b)
        expr = pybamm.Function(function_test, a * b)
        evaluator = pybamm.EvaluatorJax(expr)
        result = evaluator(t=None, y=np.array([[2], [3]]))
        assert result == 12

        # test exp
        expr = pybamm.exp(a * b)
        evaluator = pybamm.EvaluatorJax(expr)
        result = evaluator(t=None, y=np.array([[2], [3]]))
        np.testing.assert_allclose(result, np.exp(6), rtol=1e-16, atol=1e-15)

        # test a constant expression
        expr = pybamm.Scalar(2) * pybamm.Scalar(3)
        evaluator = pybamm.EvaluatorJax(expr)
        result = evaluator()
        assert result == 6

        # test a larger expression
        expr = a * b + b + a**2 / b + 2 * a + b / 2 + 4
        evaluator = pybamm.EvaluatorJax(expr)
        for y in y_tests:
            result = evaluator(t=None, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=None, y=y))

        # test something with time
        expr = a * pybamm.t
        evaluator = pybamm.EvaluatorJax(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            assert result == expr.evaluate(t=t, y=y)

        # test something with a matrix multiplication
        A = pybamm.Matrix(np.array([[1, 2], [3, 4]]))
        expr = A @ pybamm.StateVector(slice(0, 2))
        evaluator = pybamm.EvaluatorJax(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test something with a heaviside
        a = pybamm.Vector(np.array([1, 2]))
        expr = a <= pybamm.StateVector(slice(0, 2))
        evaluator = pybamm.EvaluatorJax(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        expr = a > pybamm.StateVector(slice(0, 2))
        evaluator = pybamm.EvaluatorJax(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test something with a minimum or maximum
        a = pybamm.Vector(np.array([1, 2]))
        expr = pybamm.minimum(a, pybamm.StateVector(slice(0, 2)))
        evaluator = pybamm.EvaluatorJax(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        expr = pybamm.maximum(a, pybamm.StateVector(slice(0, 2)))
        evaluator = pybamm.EvaluatorJax(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test Arcsinh2 (two-argument arcsinh with regularisation)
        expr = pybamm.Arcsinh2(a, b)
        evaluator = pybamm.EvaluatorJax(expr)
        for y in y_tests:
            result = evaluator(t=None, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=None, y=y), rtol=1e-6)

        # test something with an index
        expr = pybamm.Index(A @ pybamm.StateVector(slice(0, 2)), 0)
        evaluator = pybamm.EvaluatorJax(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            assert result == expr.evaluate(t=t, y=y)

        # test something with a sparse matrix-vector multiplication
        A = pybamm.Matrix(np.array([[1, 2], [3, 4]]))
        B = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[1, 0], [0, 4]])))
        C = pybamm.Matrix(scipy.sparse.coo_matrix(np.array([[1, 0], [0, 4]])))
        expr = A @ B @ C @ pybamm.StateVector(slice(0, 2))
        evaluator = pybamm.EvaluatorJax(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test the sparse-scalar multiplication
        A = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[1, 0], [0, 4]])))
        for expr in [
            A * pybamm.t @ pybamm.StateVector(slice(0, 2)),
            pybamm.t * A @ pybamm.StateVector(slice(0, 2)),
        ]:
            evaluator = pybamm.EvaluatorJax(expr)
            for t, y in zip(t_tests, y_tests, strict=False):
                result = evaluator(t=t, y=y)
                np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test the sparse-scalar division
        A = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[1, 0], [0, 4]])))
        expr = A / (1.0 + pybamm.t) @ pybamm.StateVector(slice(0, 2))
        evaluator = pybamm.EvaluatorJax(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test sparse stack
        A = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[1, 0], [0, 4]])))
        B = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[2, 0], [5, 0]])))
        a = pybamm.StateVector(slice(0, 1))
        expr = pybamm.SparseStack(A, a * B)
        with pytest.raises(NotImplementedError):
            evaluator = pybamm.EvaluatorJax(expr)

        # test sparse mat-mat mult
        A = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[1, 0], [0, 4]])))
        B = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[2, 0], [5, 0]])))
        a = pybamm.StateVector(slice(0, 1))
        expr = A @ (a * B)
        with pytest.raises(NotImplementedError):
            evaluator = pybamm.EvaluatorJax(expr)

        # test numpy concatenation
        a = pybamm.Vector(np.array([[1], [2]]))
        b = pybamm.Vector(np.array([[3]]))
        expr = pybamm.NumpyConcatenation(a, b)
        evaluator = pybamm.EvaluatorJax(expr)
        for t, y in zip(t_tests, y_tests, strict=False):
            result = evaluator(t=t, y=y)
            np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

        # test Inner
        A = pybamm.Matrix(scipy.sparse.csr_matrix(np.array([[1]])))
        v = pybamm.StateVector(slice(0, 1))
        for expr in [
            pybamm.Inner(A, v) @ v,
            pybamm.Inner(v, A) @ v,
            pybamm.Inner(v, v) @ v,
        ]:
            evaluator = pybamm.EvaluatorJax(expr)
            for t, y in zip(t_tests, y_tests, strict=False):
                result = evaluator(t=t, y=y)
                np.testing.assert_allclose(result, expr.evaluate(t=t, y=y))

    @pytest.mark.skipif(not pybamm.has_jax(), reason="jax or jaxlib is not installed")
    def test_evaluator_jax_modulo_truncates_toward_zero(self):
        expr = pybamm.Modulo(pybamm.InputParameter("a"), pybamm.InputParameter("b"))
        evaluator = pybamm.EvaluatorJax(expr)
        for left, right in [(7, 3), (-7, 3), (7, -3), (-7, -3)]:
            result = evaluator(inputs={"a": left, "b": right})
            np.testing.assert_allclose(result, math.fmod(left, right))

    @pytest.mark.skipif(not pybamm.has_jax(), reason="jax or jaxlib is not installed")
    def test_evaluator_jax_jacobian(self):
        a = pybamm.StateVector(slice(0, 1))
        y_tests = [np.array([[2.0]]), np.array([[1.0]]), np.array([1.0])]

        expr = a**2
        expr_jac = 2 * a
        evaluator = pybamm.EvaluatorJax(expr)
        evaluator_jac_test = evaluator.get_jacobian()
        evaluator_jac = pybamm.EvaluatorJax(expr_jac)
        for y in y_tests:
            result_test = evaluator_jac_test(t=None, y=y)
            result_true = evaluator_jac(t=None, y=y)
            np.testing.assert_allclose(result_test, result_true)

    @pytest.mark.skipif(not pybamm.has_jax(), reason="jax or jaxlib is not installed")
    def test_evaluator_jax_jvp(self):
        a = pybamm.StateVector(slice(0, 1))
        y_tests = [np.array([[2.0]]), np.array([[1.0]]), np.array([1.0])]
        v_tests = [np.array([[2.9]]), np.array([[0.9]]), np.array([1.3])]

        expr = a**2
        expr_jac = 2 * a
        evaluator = pybamm.EvaluatorJax(expr)
        evaluator_jac_test = evaluator.get_jacobian()
        evaluator_jac_action_test = evaluator.get_jacobian_action()
        evaluator_jac = pybamm.EvaluatorJax(expr_jac)
        for y, v in zip(y_tests, v_tests, strict=False):
            result_test = evaluator_jac_test(t=None, y=y)
            result_test_times_v = evaluator_jac_action_test(t=None, y=y, v=v)
            result_true = evaluator_jac(t=None, y=y)
            result_true_times_v = evaluator_jac(t=None, y=y) @ v.reshape(-1, 1)
            np.testing.assert_allclose(result_test, result_true)
            np.testing.assert_allclose(result_test_times_v, result_true_times_v)

    @pytest.mark.skipif(not pybamm.has_jax(), reason="jax or jaxlib is not installed")
    def test_evaluator_jax_debug(self):
        a = pybamm.StateVector(slice(0, 1))
        expr = a**2
        y_test = np.array([2.0, 3.0])
        evaluator = pybamm.EvaluatorJax(expr)
        evaluator.debug(y=y_test)

    @pytest.mark.skipif(not pybamm.has_jax(), reason="jax or jaxlib is not installed")
    def test_evaluator_jax_inputs(self):
        a = pybamm.InputParameter("a")
        expr = a**2
        evaluator = pybamm.EvaluatorJax(expr)
        result = evaluator(inputs={"a": 2})
        assert result == 4

    @pytest.mark.skipif(not pybamm.has_jax(), reason="jax or jaxlib is not installed")
    def test_jax_coo_matrix(self):
        A = pybamm.JaxCooMatrix([0, 1], [0, 1], [1.0, 2.0], (2, 2))
        Adense = jax.numpy.array([[1.0, 0], [0, 2.0]])
        v = jax.numpy.array([[2.0], [1.0]])

        np.testing.assert_allclose(A.toarray(), Adense)
        np.testing.assert_allclose(A @ v, Adense @ v)
        np.testing.assert_allclose(A.scalar_multiply(3.0).toarray(), Adense * 3.0)

        with pytest.raises(NotImplementedError):
            A.multiply(v)
