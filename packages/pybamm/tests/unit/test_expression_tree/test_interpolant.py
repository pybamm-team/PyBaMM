#
# Tests for the Function classes
#

import itertools
import re

import casadi
import numpy as np
import pytest
import sympy
from scipy import interpolate

import pybamm


class TestInterpolant:
    def test_rust_rejection_includes_the_casadi_fallback(self):
        from pybamm.rust import ExprGraph, InvalidInputError

        table = pybamm.Interpolant(
            np.array([0.0, np.inf]), np.array([1.0, 2.0]), pybamm.t
        )
        with pytest.raises(pybamm.ModelError, match=r"(?i)casadi") as caught:
            table.to_rust(ExprGraph(), {})
        assert isinstance(caught.value.__cause__, InvalidInputError)

    def test_errors(self):
        with pytest.raises(ValueError, match=r"x1"):
            pybamm.Interpolant(np.ones(10), np.ones(11), pybamm.Symbol("a"))
        with pytest.raises(ValueError, match=r"x2"):
            pybamm.Interpolant(
                (np.ones(10), np.ones(11)), np.ones((10, 12)), pybamm.Symbol("a")
            )
        with pytest.raises(ValueError, match=r"x1"):
            pybamm.Interpolant(
                (np.ones(11), np.ones(12)), np.ones((10, 12)), pybamm.Symbol("a")
            )
        with pytest.raises(ValueError, match=r"y should"):
            pybamm.Interpolant(
                (np.ones(10), np.ones(11)), np.ones(10), pybamm.Symbol("a")
            )
        with pytest.raises(ValueError, match=r"interpolator 'bla' not recognised"):
            pybamm.Interpolant(
                np.ones(10), np.ones(10), pybamm.Symbol("a"), interpolator="bla"
            )
        with pytest.raises(ValueError, match=r"child should have size 1"):
            pybamm.Interpolant(
                np.ones(10), np.ones((10, 11)), pybamm.StateVector(slice(0, 2))
            )
        with pytest.raises(ValueError, match=r"should equal"):
            pybamm.Interpolant(
                (np.ones(12), np.ones(10)), np.ones((10, 12)), pybamm.Symbol("a")
            )

        with pytest.raises(
            ValueError, match=re.escape("len(x) should equal len(children)")
        ):
            pybamm.Interpolant(
                (np.ones(10), np.ones(12)), np.ones((10, 12)), pybamm.Symbol("a")
            )

    def test_interpolation(self):
        x = np.linspace(0, 1, 200)
        y = pybamm.StateVector(slice(0, 2))
        # linear
        for interpolator in ["linear", "cubic", "pchip"]:
            interp = pybamm.Interpolant(x, 2 * x, y, interpolator=interpolator)
            np.testing.assert_allclose(
                interp.evaluate(y=np.array([0.397, 1.5]))[:, 0],
                np.array([0.794, 3]),
                rtol=1e-7,
                atol=1e-6,
            )
        # square
        y = pybamm.StateVector(slice(0, 1))
        for interpolator in ["linear", "cubic", "pchip"]:
            interp = pybamm.Interpolant(x, x**2, y, interpolator=interpolator)
            np.testing.assert_allclose(
                interp.evaluate(y=np.array([0.397]))[:, 0],
                np.array([0.397**2]),
                rtol=1e-7,
                atol=1e-6,
            )

        # with extrapolation set to False
        for interpolator in ["linear", "cubic", "pchip"]:
            interp = pybamm.Interpolant(
                x, x**2, y, interpolator=interpolator, extrapolate=False
            )
            np.testing.assert_array_equal(
                interp.evaluate(y=np.array([2]))[:, 0], np.array([np.nan])
            )

    def test_interpolation_non_increasing(self):
        x = np.flip(np.linspace(0, 1, 200))
        with pytest.raises(ValueError, match=r"x should be monotonically increasing"):
            pybamm.Interpolant(x, 2 * x, 0.5)

    def test_interpolation_float(self):
        x = np.linspace(0, 1, 200)
        interp = pybamm.Interpolant(x, 2 * x, 0.5)
        assert interp.evaluate() == 1

    def test_interpolation_1_x_2d_y(self):
        x = np.linspace(0, 1, 200)
        y = np.tile(2 * x, (10, 1)).T
        var = pybamm.StateVector(slice(0, 1))
        # linear
        for interpolator in ["linear", "cubic", "pchip"]:
            interp = pybamm.Interpolant(x, y, var, interpolator=interpolator)
            np.testing.assert_allclose(
                interp.evaluate(y=np.array([0.397])),
                0.794 * np.ones((10, 1)),
                rtol=1e-7,
                atol=1e-6,
            )

    def test_interpolation_2_x_2d_y(self):
        x = (np.arange(-5.01, 5.01, 0.05), np.arange(-5.01, 5.01, 0.01))
        xx, yy = np.meshgrid(x[0], x[1], indexing="ij")
        z = np.sin(xx**2 + yy**2)
        var1 = pybamm.StateVector(slice(0, 1))
        var2 = pybamm.StateVector(slice(1, 2))
        # linear
        interp = pybamm.Interpolant(x, z, (var1, var2), interpolator="linear")
        np.testing.assert_allclose(
            interp.evaluate(y=np.array([0, 0])), 0, rtol=1e-4, atol=1e-3
        )
        # cubic
        interp = pybamm.Interpolant(x, z, (var1, var2), interpolator="cubic")
        np.testing.assert_allclose(
            interp.evaluate(y=np.array([0, 0])), 0, rtol=1e-4, atol=1e-3
        )

    def test_interpolation_2_x(self):
        def f(x, y):
            return 2 * x**3 + 3 * y**2

        x = np.linspace(1, 4, 11)
        y = np.linspace(4, 7, 22)
        xg, yg = np.meshgrid(x, y, indexing="ij", sparse=True)
        data = f(xg, yg)

        var1 = pybamm.StateVector(slice(0, 1))
        var2 = pybamm.StateVector(slice(1, 2))

        x_in = (x, y)
        interp = pybamm.Interpolant(x_in, data, (var1, var2), interpolator="linear")

        value = interp.evaluate(y=np.array([1, 5]))
        np.testing.assert_equal(value, f(1, 5))

        value = interp.evaluate(y=np.array([x[1], y[1]]))
        np.testing.assert_equal(value, f(x[1], y[1]))

        value = interp.evaluate(y=np.array([[1, 1, x[1]], [5, 4, y[1]]]))
        np.testing.assert_array_equal(
            value, np.array([[f(1, 5), f(1, 4), f(x[1], y[1])]])
        )

        # check also works for cubic
        interp = pybamm.Interpolant(x_in, data, (var1, var2), interpolator="cubic")
        value = interp.evaluate(y=np.array([1, 5]))
        np.testing.assert_almost_equal(value, f(1, 5), decimal=3)

        # Test raising error if data is not 2D
        data_3d = np.zeros((11, 22, 33))
        with pytest.raises(ValueError, match=r"y should be 2-dimensional"):
            interp = pybamm.Interpolant(
                x_in, data_3d, (var1, var2), interpolator="linear"
            )

        # Test raising error if wrong shapes
        with pytest.raises(ValueError, match=r"x1.shape"):
            interp = pybamm.Interpolant(
                x_in, np.zeros((12, 22)), (var1, var2), interpolator="linear"
            )

        with pytest.raises(ValueError, match=r"x2.shape"):
            interp = pybamm.Interpolant(
                x_in, np.zeros((11, 23)), (var1, var2), interpolator="linear"
            )

        # Raise error if not linear
        with pytest.raises(
            ValueError, match=r"interpolator should be 'linear' or 'cubic'"
        ):
            interp = pybamm.Interpolant(x_in, data, (var1, var2), interpolator="pchip")

        # Check returns nan if extrapolate set to False
        interp = pybamm.Interpolant(
            x_in, data, (var1, var2), interpolator="linear", extrapolate=False
        )
        value = interp.evaluate(y=np.array([0, 0, 0]))
        np.testing.assert_equal(value, np.nan)

        # Check testing for shape works (i.e. using nans)
        interp = pybamm.Interpolant(x_in, data, (var1, var2), interpolator="cubic")
        interp.test_shape()

        # test with inconsistent children shapes
        # (this can occur is one child is a scaler and the others
        # are variables)
        evaluated_children = [np.array([[1]]), 4]
        value = interp._function_evaluate(evaluated_children)

        evaluated_children = [np.array([[1]]), np.ones(()) * 4]
        value = interp._function_evaluate(evaluated_children)

        # Test evaluation fails with different child shapes
        with pytest.raises(ValueError, match=r"All children must"):
            evaluated_children = [np.array([[1, 1]]), np.array([7])]
            value = interp._function_evaluate(evaluated_children)

        # Test runs when all children are scalars
        evaluated_children = [1, 4]
        value = interp._function_evaluate(evaluated_children)

        # Test that the interpolant shape is the same as the input data shape
        interp = pybamm.Interpolant(x_in, data, (var1, var2), interpolator="linear")

        evaluated_children = [np.array([[1, 1]]), np.array([[7, 7]])]
        value = interp._function_evaluate(evaluated_children)
        assert value.shape == evaluated_children[0].shape

        evaluated_children = [np.array([[1, 1], [1, 1]]), np.array([[7, 7], [7, 7]])]
        value = interp._function_evaluate(evaluated_children)
        assert value.shape == evaluated_children[0].shape

    def test_interpolation_3_x(self):
        def f(x, y, z):
            return 2 * x**3 + 3 * y**2 - z

        x = np.linspace(1, 4, 11)
        y = np.linspace(4, 7, 22)
        z = np.linspace(7, 9, 33)
        xg, yg, zg = np.meshgrid(x, y, z, indexing="ij", sparse=True)
        data = f(xg, yg, zg)

        var1 = pybamm.StateVector(slice(0, 1))
        var2 = pybamm.StateVector(slice(1, 2))
        var3 = pybamm.StateVector(slice(2, 3))

        x_in = (x, y, z)
        interp = pybamm.Interpolant(
            x_in, data, (var1, var2, var3), interpolator="linear"
        )

        value = interp.evaluate(y=np.array([1, 5, 8]))
        np.testing.assert_equal(value, f(1, 5, 8))

        value = interp.evaluate(y=np.array([[1, 1, 1], [5, 4, 4], [8, 7, 7]]))
        np.testing.assert_array_equal(
            value, np.array([[f(1, 5, 8), f(1, 4, 7), f(1, 4, 7)]])
        )

        # check also works for cubic
        interp = pybamm.Interpolant(
            x_in, data, (var1, var2, var3), interpolator="cubic"
        )
        value = interp.evaluate(y=np.array([1, 5, 8]))
        np.testing.assert_almost_equal(value, f(1, 5, 8), decimal=3)

        # Test raising error if data is not 3D
        data_4d = np.zeros((11, 22, 33, 5))
        with pytest.raises(ValueError, match=r"y should be 3-dimensional"):
            interp = pybamm.Interpolant(
                x_in, data_4d, (var1, var2, var3), interpolator="linear"
            )

        # Test raising error if wrong shapes
        with pytest.raises(ValueError, match=r"x1.shape"):
            interp = pybamm.Interpolant(
                x_in, np.zeros((12, 22, 33)), (var1, var2, var3), interpolator="linear"
            )

        with pytest.raises(ValueError, match=r"x2.shape"):
            interp = pybamm.Interpolant(
                x_in, np.zeros((11, 23, 33)), (var1, var2, var3), interpolator="linear"
            )

        with pytest.raises(ValueError, match=r"x3.shape"):
            interp = pybamm.Interpolant(
                x_in, np.zeros((11, 22, 34)), (var1, var2, var3), interpolator="linear"
            )

        # Raise error if not linear
        with pytest.raises(
            ValueError, match=r"interpolator should be 'linear' or 'cubic'"
        ):
            interp = pybamm.Interpolant(
                x_in, data, (var1, var2, var3), interpolator="pchip"
            )

        # Check returns nan if extrapolate set to False
        interp = pybamm.Interpolant(
            x_in, data, (var1, var2, var3), interpolator="linear", extrapolate=False
        )
        value = interp.evaluate(y=np.array([0, 0, 0]))
        np.testing.assert_equal(value, np.nan)

        # Check testing for shape works (i.e. using nans)
        interp = pybamm.Interpolant(
            x_in, data, (var1, var2, var3), interpolator="cubic"
        )
        interp.test_shape()

        # test with inconsistent children shapes
        # (this can occur is one child is a scaler and the others
        # are vaiables)
        evaluated_children = [np.array([[1]]), 4, np.array([[7]])]
        value = interp._function_evaluate(evaluated_children)

        evaluated_children = [np.array([[1]]), np.ones(()) * 4, np.array([[7]])]
        value = interp._function_evaluate(evaluated_children)

        # Test evaluation fails with different child shapes
        with pytest.raises(ValueError, match=r"All children must"):
            evaluated_children = [np.array([[1, 1]]), np.ones(()) * 4, np.array([[7]])]
            value = interp._function_evaluate(evaluated_children)

        # Test runs when all children are scalsrs
        evaluated_children = [1, 4, 7]
        value = interp._function_evaluate(evaluated_children)

    def test_name(self):
        a = pybamm.Symbol("a")
        x = np.linspace(0, 1, 200)
        interp = pybamm.Interpolant(x, x, a, "name")
        assert interp.name == "name"
        interp = pybamm.Interpolant(x, x, a)
        assert interp.name == "interpolating_function"

    def test_to_equation(self):
        # The interpolant is an opaque function of its children, whatever their
        # number: one per interpolation dimension
        a = pybamm.Symbol("a")
        x = np.array([0.0, 1.0, 2.0])
        interp = pybamm.Interpolant(x, 2 * x, pybamm.t)
        assert interp.to_equation() == sympy.Function("interpolating_function")(
            sympy.Symbol("t")
        )

        x_2d = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        y_2d = np.array([[0.0, 1.0], [2.0, 3.0]])
        interp_2d = pybamm.Interpolant(x_2d, y_2d, [pybamm.t, a], name="table")
        assert interp_2d.to_equation() == sympy.Function("table")(
            sympy.Symbol("t"), sympy.Symbol("a")
        )

    def test_diff(self):
        x = np.linspace(0, 1, 200)
        y = pybamm.StateVector(slice(0, 2))
        # derivative should be 2
        for interpolator in ["linear", "cubic", "pchip"]:
            interp_diff = pybamm.Interpolant(
                x, 2 * x, y, interpolator=interpolator
            ).diff(y)
            np.testing.assert_allclose(
                interp_diff.evaluate(y=np.array([0.397, 1.5]))[:, 0],
                np.array([2, 2]),
                rtol=1e-7,
                atol=1e-6,
            )
        # square (derivative should be 2*x)
        for interpolator in ["cubic", "pchip"]:
            interp_diff = pybamm.Interpolant(
                x, x**2, y, interpolator=interpolator
            ).diff(y)
            np.testing.assert_allclose(
                interp_diff.evaluate(y=np.array([0.397, 0.806]))[:, 0],
                np.array([0.794, 1.612]),
                rtol=1e-4,
                atol=1e-3,
            )

        # test 2D interpolation diff fails
        x = (np.arange(-5.01, 5.01, 0.05), np.arange(-5.01, 5.01, 0.01))
        xx, yy = np.meshgrid(x[0], x[1], indexing="ij")
        z = np.sin(xx**2 + yy**2)
        var1 = pybamm.StateVector(slice(0, 1))
        var2 = pybamm.StateVector(slice(1, 2))
        # linear
        interp = pybamm.Interpolant(x, z, (var1, var2), interpolator="linear")
        with pytest.raises(
            NotImplementedError,
            match=r"differentiation not implemented for functions with more than one child",
        ):
            interp.diff(var1)
        with pytest.raises(NotImplementedError, match=r"N-D interpolants"):
            pybamm.Interpolant(x, z, (var1, var2), _num_derivatives=1)

    @pytest.fixture
    def assert_casadi_matches_evaluate(self):
        def _check(diff_expr, casadi_sym, test_point):
            f = casadi.Function("f", [casadi_sym], [diff_expr.to_casadi(y=casadi_sym)])
            np.testing.assert_allclose(
                np.array(f(test_point)).flatten(),
                diff_expr.evaluate(y=test_point).flatten(),
                rtol=1e-6,
                atol=1e-6,
            )

        return _check

    @pytest.fixture(params=["uniform", "non_uniform"])
    def grid(self, request):
        if request.param == "uniform":
            return np.linspace(0, 1, 200)
        return np.sort(
            np.concatenate([np.linspace(0, 0.5, 50), np.linspace(0.5, 1, 150)[1:]])
        )

    @pytest.mark.parametrize("interpolator", ["cubic", "pchip"])
    def test_diff_to_casadi(self, grid, interpolator, assert_casadi_matches_evaluate):
        # Regression for #5582: the CasADi conversion ignored _num_derivatives
        # and returned the original, un-differentiated function.
        y = pybamm.StateVector(slice(0, 2))
        casadi_y = casadi.MX.sym("y", 2)
        y_test = np.array([0.4, 0.6])
        interp = pybamm.Interpolant(grid, grid**2, y, interpolator=interpolator)

        assert_casadi_matches_evaluate(interp.diff(y), casadi_y, y_test)
        assert_casadi_matches_evaluate(interp.diff(y).diff(y), casadi_y, y_test)

    @pytest.mark.parametrize(("interpolator", "order"), [("linear", 1), ("pchip", 2)])
    def test_to_casadi_uses_the_segment_holding_x_on_a_uniform_grid(
        self, interpolator, order
    ):
        # At and beside each knot, only the segment holding x has the right slope
        # (linear) or curvature (pchip); a neighbour's differs.
        grid = np.linspace(0.0, 1.0, 101)
        knots = grid[1:-1]
        x = np.concatenate(
            [np.nextafter(knots, -np.inf), knots, np.nextafter(knots, np.inf)]
        )
        child = pybamm.StateVector(slice(0, 1))
        interp = pybamm.Interpolant(grid, grid**3, child, interpolator=interpolator)
        casadi_x = casadi.MX.sym("x", 1)
        derivative = interp.to_casadi(y=casadi_x)
        for _ in range(order):
            derivative = casadi.jacobian(derivative, casadi_x)
        f = casadi.Function("f", [casadi_x], [derivative])
        got = np.array([float(f(v)) for v in x])

        segment = np.searchsorted(grid, x, side="right") - 1
        if interpolator == "linear":
            y = grid**3
            want = (y[segment + 1] - y[segment]) / (grid[segment + 1] - grid[segment])
        else:
            want = interpolate.PchipInterpolator(grid, grid**3).derivative(2)(x)
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)

    @pytest.mark.parametrize("interpolator", ["cubic", "pchip"])
    def test_diff_to_casadi_vector_valued(
        self, interpolator, assert_casadi_matches_evaluate
    ):
        x = np.linspace(0, 1, 200)
        data = np.column_stack([x**2, x**3])
        child = pybamm.StateVector(slice(0, 1))
        casadi_child = casadi.MX.sym("y", 1)
        interp = pybamm.Interpolant(x, data, child, interpolator=interpolator)

        assert_casadi_matches_evaluate(
            interp.diff(child), casadi_child, np.array([0.4])
        )

    @pytest.mark.parametrize("interpolator", ["linear", "cubic", "pchip"])
    @pytest.mark.parametrize("vector_valued", [False, True])
    def test_derivatives_follow_the_interpolant(self, interpolator, vector_valued):
        # Each derivative matches a finite difference of the one below it, inside
        # and outside the data, and CasADi and Rust match evaluate()
        from pybamm.rust import ExprGraph

        rng = np.random.default_rng(0)
        x = np.concatenate([[0.0], np.sort(rng.uniform(0, 10, 7)), [10.0]])
        y = rng.normal(size=(9, 2) if vector_valued else 9)
        child = pybamm.StateVector(slice(0, 1))
        casadi_child = casadi.MX.sym("y", 1)
        points = np.concatenate([[-2.0, -0.3, 10.4, 12.0], x, (x[:-1] + x[1:]) / 2])

        def evaluate(symbol, point):
            return symbol.evaluate(y=np.array([point])).ravel()

        symbols = [pybamm.Interpolant(x, y, child, interpolator=interpolator)]
        for _ in range(3):
            symbols.append(symbols[-1].diff(child))
        h = 1e-6
        for lower, symbol in itertools.pairwise(symbols):
            for point in points[~np.isin(points, x)]:
                finite_difference = (
                    evaluate(lower, point + h) - evaluate(lower, point - h)
                ) / (2 * h)
                np.testing.assert_allclose(
                    evaluate(symbol, point), finite_difference, rtol=1e-4, atol=1e-4
                )
        for symbol in symbols:
            f = casadi.Function("f", [casadi_child], [symbol.to_casadi(y=casadi_child)])
            graph = ExprGraph()
            compiled = graph.compile(symbol.to_rust(graph, {}), n_states=1)
            for point in points:
                expected = evaluate(symbol, point)
                np.testing.assert_allclose(
                    np.array(f(point)).ravel(), expected, rtol=1e-10, atol=1e-10
                )
                np.testing.assert_allclose(
                    np.asarray(compiled(0.0, np.array([point]), np.array([]))).ravel(),
                    expected,
                    rtol=1e-10,
                    atol=1e-10,
                )

    @pytest.mark.parametrize("interpolator", ["linear", "cubic"])
    @pytest.mark.parametrize("ndim", [2, 3])
    def test_nd_to_casadi_and_rust_match_evaluate(self, interpolator, ndim):
        # Inside, at and outside the data, on a non-uniform grid, for scalar and
        # vector children
        from pybamm.rust import ExprGraph

        rng = np.random.default_rng(1)
        x = [
            np.concatenate([[0.0], np.sort(rng.uniform(0, 1, 4 + axis)), [1.0]])
            for axis in range(ndim)
        ]
        data = rng.normal(size=[len(xi) for xi in x])
        n = 12
        points = np.concatenate(
            [rng.uniform(-0.4, 1.4, (n - 2, ndim)), [[0.0] * ndim, [1.0] * ndim]]
        )
        y = points.T.ravel()
        children = [pybamm.StateVector(slice(a * n, (a + 1) * n)) for a in range(ndim)]
        casadi_y = casadi.MX.sym("y", ndim * n)
        interp = pybamm.Interpolant(x, data, children, interpolator=interpolator)
        expected = interp.evaluate(y=y).ravel()

        converted = interp.to_casadi(y=casadi_y)
        assert converted.shape == (n, 1)
        f = casadi.Function("f", [casadi_y], [converted])
        np.testing.assert_allclose(
            np.array(f(y)).ravel(), expected, rtol=1e-10, atol=1e-10
        )
        scalar_children = [pybamm.StateVector(slice(a, a + 1)) for a in range(ndim)]
        scalar_interp = pybamm.Interpolant(
            x, data, scalar_children, interpolator=interpolator
        )
        graph = ExprGraph()
        compiled = graph.compile(scalar_interp.to_rust(graph, {}), n_states=ndim)
        for point, value in zip(points, expected, strict=True):
            np.testing.assert_allclose(
                np.asarray(compiled(0.0, point, np.array([]))).ravel(),
                value,
                rtol=1e-10,
                atol=1e-10,
            )

    @pytest.mark.parametrize(
        ("x", "data", "value"),
        [
            ([2.0], [3.0], 3.0),
            # all at one x: a step, so the last value is taken
            ([2.0, 2.0, 2.0], [3.0, 5.0, 1.0], 1.0),
        ],
    )
    def test_linear_single_x_is_a_constant(self, x, data, value):
        from pybamm.rust import ExprGraph

        child = pybamm.StateVector(slice(0, 1))
        casadi_child = casadi.MX.sym("y", 1)
        interp = pybamm.Interpolant(np.array(x), np.array(data), child)
        points = [-1.0, 2.0, 7.0]
        for symbol, expected in ((interp, value), (interp.diff(child), 0.0)):
            f = casadi.Function("f", [casadi_child], [symbol.to_casadi(y=casadi_child)])
            graph = ExprGraph()
            compiled = graph.compile(symbol.to_rust(graph, {}), n_states=1)
            for point in points:
                for result in (
                    symbol.evaluate(y=np.array([point])),
                    f(point),
                    compiled(0.0, np.array([point]), np.array([])),
                ):
                    np.testing.assert_array_equal(np.ravel(result), [expected])
        # without extrapolation it is only defined at its x
        bounded = pybamm.Interpolant(
            np.array(x), np.array(data), child, extrapolate=False
        )
        np.testing.assert_array_equal(
            bounded.evaluate(y=np.array([7.0])).item(), np.nan
        )
        assert bounded.diff(child).evaluate(y=np.array([2.0])).item() == 0.0

    def test_linear_values_and_extrapolation(self):
        # Building the linear interpolant on a degree-1 spline must not change
        # its values, nor its NaN / linear behaviour outside the data
        x = np.array([0.0, 0.5, 2.0, 3.0])
        y = np.array([1.0, 3.0, 2.0, 6.0])
        child = pybamm.StateVector(slice(0, 5))
        points = np.array([0.0, 0.25, 0.5, 1.0, 3.0])
        np.testing.assert_allclose(
            pybamm.Interpolant(x, y, child).evaluate(y=points)[:, 0],
            np.interp(points, x, y),
        )
        outside = np.array([-1.0, 4.0, 0.5, 2.5, 3.0])
        extrapolated = pybamm.Interpolant(x, y, child, extrapolate=True)
        np.testing.assert_allclose(
            extrapolated.evaluate(y=outside)[:, 0],
            [-3.0, 6 + 4.0, 3.0, 4.0, 6.0],
        )
        bounded = pybamm.Interpolant(x, y, child, extrapolate=False)
        np.testing.assert_allclose(
            bounded.evaluate(y=outside)[:, 0],
            [np.nan, np.nan, 3.0, 4.0, 6.0],
        )
        # derivatives keep the extrapolation behaviour
        np.testing.assert_allclose(
            bounded.diff(child).evaluate(y=outside)[:, 0],
            [np.nan, np.nan, -1 / 1.5, 4.0, 4.0],
        )
        np.testing.assert_allclose(
            extrapolated.diff(child).evaluate(y=outside)[:, 0],
            [4.0, 4.0, -1 / 1.5, 4.0, 4.0],
        )

    def test_linear_diff(self, assert_casadi_matches_evaluate):
        # 1D linear interpolants can be differentiated any number of times: the
        # first derivative is the piecewise-constant slope, the second is zero
        x = np.array([0.0, 0.5, 2.0, 3.0])
        y = np.array([1.0, 3.0, 2.0, 6.0])
        child = pybamm.StateVector(slice(0, 3))
        casadi_child = casadi.MX.sym("y", 3)
        points = np.array([0.25, 1.0, 2.5])
        interp = pybamm.Interpolant(x, y, child)

        first = interp.diff(child)
        np.testing.assert_allclose(first.evaluate(y=points)[:, 0], [4.0, -1 / 1.5, 4.0])
        second = first.diff(child)
        np.testing.assert_allclose(second.evaluate(y=points)[:, 0], 0.0)

        for derivative in (first, second, second.diff(child)):
            assert_casadi_matches_evaluate(derivative, casadi_child, points)
        # beside and on the knots the slope is that of the segment holding x
        knots = np.array([0.5, 2.0, 3.0])
        assert_casadi_matches_evaluate(first, casadi_child, knots)
        # outside the data the end segments' slope continues
        assert_casadi_matches_evaluate(first, casadi_child, np.array([-1.0, 4.0, 9.0]))

    def test_linear_diff_with_a_step(self, assert_casadi_matches_evaluate):
        # A repeated x is a step: right-continuous, with zero slope either side
        x = np.array([0.0, 1.0, 1.0, 3.0])
        y = np.array([0.0, 1.0, 5.0, 5.0])
        child = pybamm.StateVector(slice(0, 4))
        casadi_child = casadi.MX.sym("y", 4)
        points = np.array([0.5, 1.0, 2.0, 3.0])
        interp = pybamm.Interpolant(x, y, child)
        np.testing.assert_allclose(interp.evaluate(y=points)[:, 0], [0.5, 5, 5, 5])
        first = interp.diff(child)
        # the zero-width segment of the step has no slope of its own
        np.testing.assert_array_equal(first.x[0], [0.0, 1.0, 1.0, 3.0])
        np.testing.assert_allclose(first.evaluate(y=points)[:, 0], [1.0, 0, 0, 0])
        assert_casadi_matches_evaluate(first, casadi_child, points)

    @pytest.mark.parametrize("interpolator", ["linear", "cubic", "pchip"])
    def test_to_casadi_matches_evaluate_beside_the_knots(self, interpolator):
        # Points within ulps of a knot pick the same segment as evaluate, which
        # matters where a derivative or a step jumps there
        x = np.linspace(-3.0, 3.0, 41) ** 3
        knots = x if interpolator != "linear" else np.repeat(x, 2)
        data = np.cos(np.arange(len(knots), dtype=float))
        points = np.concatenate(
            [x, np.nextafter(x, -np.inf), np.nextafter(x, np.inf), [-40.0, 40.0]]
        )
        child = pybamm.StateVector(slice(0, len(points)))
        casadi_child = casadi.MX.sym("y", len(points))
        interp = pybamm.Interpolant(knots, data, child, interpolator=interpolator)
        for symbol in (interp, interp.diff(child), interp.diff(child).diff(child)):
            f = casadi.Function("f", [casadi_child], [symbol.to_casadi(y=casadi_child)])
            np.testing.assert_allclose(
                np.ravel(f(points)),
                np.ravel(symbol.evaluate(y=points)),
                rtol=1e-12,
                atol=1e-12,
            )

    @pytest.mark.parametrize("interpolator", ["linear", "cubic", "pchip"])
    def test_to_casadi_holds_a_large_table_in_core_nodes(self, interpolator):
        # An MX constant is copied into the work vector on every call, and the
        # solver's own CasADi may not load an interpolant plugin
        def called_classes(function):
            classes = set()
            for k in range(function.n_instructions()):
                instruction = function.instruction_MX(k)
                if instruction.is_call():
                    inner = instruction.which_function()
                    classes |= {inner.class_name()} | called_classes(inner)
            for name in function.get_function():
                inner = function.get_function(name)
                classes |= {inner.class_name()} | called_classes(inner)
            return classes

        x = np.linspace(0.0, 1.0, 100_000)
        child = pybamm.StateVector(slice(0, 1))
        casadi_child = casadi.MX.sym("y", 1)
        interp = pybamm.Interpolant(x, np.sin(x), child, interpolator=interpolator)
        for symbol in (interp, interp.diff(child)):
            f = casadi.Function("f", [casadi_child], [symbol.to_casadi(y=casadi_child)])
            assert f.sz_w() < 100
            assert not any("Interpolant" in name for name in called_classes(f))

    @pytest.mark.parametrize("extrapolate", [True, False])
    @pytest.mark.parametrize(
        ("x", "data"),
        [
            ([0.0, 1.0, 1.0, 2.0], [0.0, 1.0, 5.0, 6.0]),
            ([0.0, 1.0, 1.0], [0.0, 1.0, 5.0]),
            ([0.0, 0.0, 1.0, 2.0, 2.0], [2.0, 0.0, 1.0, 4.0, 9.0]),
            ([1.0, 1.0], [3.0, 4.0]),
        ],
    )
    def test_linear_symbolic_y_steps_match_fixed_data(self, x, data, extrapolate):
        points = np.array([-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
        child = pybamm.StateVector(slice(0, len(points)))
        inputs = {f"v{i}": value for i, value in enumerate(data)}
        values = pybamm.numpy_concatenation(
            *[pybamm.InputParameter(name) for name in inputs]
        )
        symbolic = pybamm.Interpolant(
            np.array(x), values, child, extrapolate=extrapolate
        )
        fixed = pybamm.Interpolant(
            np.array(x), np.array(data), child, extrapolate=extrapolate
        )
        expected = fixed.evaluate(y=points)
        np.testing.assert_array_equal(
            symbolic.evaluate(y=points, inputs=inputs), expected
        )
        # CasADi ignores extrapolate
        casadi_y = casadi.MX.sym("y", len(points))
        casadi_inputs = {name: casadi.MX.sym(name) for name in inputs}
        f = casadi.Function(
            "f",
            [casadi_y, *casadi_inputs.values()],
            [symbolic.to_casadi(y=casadi_y, inputs=casadi_inputs)],
        )
        unbounded = pybamm.Interpolant(np.array(x), np.array(data), child)
        np.testing.assert_allclose(
            np.array(f(points, *inputs.values())), unbounded.evaluate(y=points)
        )

    def test_linear_step_at_an_end(self, assert_casadi_matches_evaluate):
        # A step at an end takes the later value at its x, like any step, and
        # holds its outer value outside the data
        child = pybamm.StateVector(slice(0, 5))
        casadi_child = casadi.MX.sym("y", 5)
        points = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
        for x, y, expected, slopes in [
            ([0.0, 0.0, 2.0], [1.0, 3.0, 5.0], [1, 3, 4, 5, 6], [0, 1, 1, 1, 1]),
            ([0.0, 2.0, 2.0], [1.0, 3.0, 5.0], [0, 1, 2, 5, 5], [1, 1, 1, 0, 0]),
        ]:
            interp = pybamm.Interpolant(np.array(x), np.array(y), child)
            np.testing.assert_allclose(interp.evaluate(y=points)[:, 0], expected)
            assert_casadi_matches_evaluate(interp, casadi_child, points)
            first = interp.diff(child)
            np.testing.assert_allclose(first.evaluate(y=points)[:, 0], slopes)
            assert_casadi_matches_evaluate(first, casadi_child, points)

    def test_linear_diff_vector_valued(self, assert_casadi_matches_evaluate):
        x = np.array([0.0, 1.0, 3.0])
        data = np.column_stack([[0.0, 2.0, 2.0], [1.0, 0.0, 4.0]])
        child = pybamm.StateVector(slice(0, 1))
        casadi_child = casadi.MX.sym("y", 1)
        first = pybamm.Interpolant(x, data, child).diff(child)
        np.testing.assert_allclose(first.evaluate(y=np.array([2.0]))[:, 0], [0.0, 2.0])
        assert_casadi_matches_evaluate(first, casadi_child, np.array([2.0]))
        assert_casadi_matches_evaluate(first.diff(child), casadi_child, np.array([2.0]))

    def test_linear_diff_json_round_trip(self):
        child = pybamm.StateVector(slice(0, 1))
        x = np.linspace(0, 1, 5)
        derivative = pybamm.Interpolant(x, x**2, child).diff(child)
        restored = pybamm.Interpolant._from_json(
            derivative.to_json() | {"children": [child]}
        )
        np.testing.assert_allclose(
            restored.evaluate(y=np.array([0.3])), derivative.evaluate(y=np.array([0.3]))
        )

    def test_piecewise_constant_derivative_in_a_solution(self):
        # A piecewise-constant derivative still depends on its child structurally,
        # so the solution's time interpolation updates the state it reads
        x = np.linspace(0.0, 1.0, 11)
        y = np.sin(3 * x) + x
        model = pybamm.BaseModel()
        state = pybamm.Variable("state")
        interp = pybamm.Interpolant(x, y, state)
        model.rhs = {state: pybamm.Scalar(0.1)}
        model.initial_conditions = {state: pybamm.Scalar(0.05)}
        model.variables = {"state": state, "slope": interp.diff(state)}
        solution = pybamm.Simulation(model).solve([0, 8])
        t = np.array([1.0, 4.0, 7.0])
        child = pybamm.StateVector(slice(0, 1))
        slope = pybamm.Interpolant(x, y, child).diff(child)
        expected = [
            slope.evaluate(y=np.array([v])).item() for v in solution["state"](t)
        ]
        np.testing.assert_allclose(solution["slope"](t), expected, rtol=1e-12)

    def test_ecm_example_open_circuit_voltage_time_derivative(self):
        # The OCV of ECM_Example is a 1D linear interpolant of the state of
        # charge, so its time derivative must process
        model = pybamm.equivalent_circuit.Thevenin()
        parameter_values = pybamm.ParameterValues("ECM_Example")
        derivative = parameter_values.process_symbol(
            model.variables["Open-circuit voltage [V]"].diff(pybamm.t)
        )
        (interpolant,) = [
            node
            for node in derivative.pre_order()
            if isinstance(node, pybamm.Interpolant)
        ]
        assert interpolant.interpolator == "linear"
        assert interpolant._num_derivatives == 1

    def test_processing(self):
        x = np.linspace(0, 1, 200)
        y = pybamm.StateVector(slice(0, 2))
        interp = pybamm.Interpolant(x, 2 * x, y)

        assert interp == interp.create_copy()

    def test_to_from_json(self, mocker):
        x = np.linspace(0, 1, 10)
        y = pybamm.StateVector(slice(0, 2))
        interp = pybamm.Interpolant(x, 2 * x, y)

        expected_json = {
            "name": "interpolating_function",
            "x": [
                [
                    0.0,
                    0.1111111111111111,
                    0.2222222222222222,
                    0.3333333333333333,
                    0.4444444444444444,
                    0.5555555555555556,
                    0.6666666666666666,
                    0.7777777777777777,
                    0.8888888888888888,
                    1.0,
                ]
            ],
            "y": [
                0.0,
                0.2222222222222222,
                0.4444444444444444,
                0.6666666666666666,
                0.8888888888888888,
                1.1111111111111112,
                1.3333333333333333,
                1.5555555555555554,
                1.7777777777777777,
                2.0,
            ],
            "interpolator": "linear",
            "extrapolate": True,
            "_num_derivatives": 0,
        }

        # check correct writing to json
        assert interp.to_json() == expected_json

        expected_json["children"] = [y]
        # check correct re-creation
        assert pybamm.Interpolant._from_json(expected_json) == interp

        # test to_from_json for 2d x & y
        x = (np.arange(-5.01, 5.01, 0.05), np.arange(-5.01, 5.01, 0.01))
        xx, yy = np.meshgrid(x[0], x[1], indexing="ij")
        z = np.sin(xx**2 + yy**2)
        var1 = pybamm.StateVector(slice(0, 1))
        var2 = pybamm.StateVector(slice(1, 2))
        # linear
        interp = pybamm.Interpolant(x, z, (var1, var2), interpolator="linear")

        interp2d_json = interp.to_json()
        interp2d_json["children"] = (var1, var2)

        assert pybamm.Interpolant._from_json(interp2d_json) == interp


class TestInterpolantSymbolicY:
    KNOTS = np.array([0.0, 0.1, 0.3, 0.7])
    VALUES = (0.2, -1.3, 2.9, 0.05)
    # Named by breakpoint, so they sort out of knot order as solvers register them.
    NAMES = ("R at T 1000", "R at T 25", "R at T 300", "R at T -10")

    def _inputs(self):
        return dict(zip(self.NAMES, self.VALUES, strict=True))

    def _fitted(self, child):
        values = [pybamm.InputParameter(name) for name in self.NAMES]
        return pybamm.Interpolant(
            self.KNOTS, pybamm.numpy_concatenation(*values), child, name="R"
        )

    def test_evaluates_as_the_fixed_table_of_its_values(self):
        child = pybamm.StateVector(slice(0, 5))
        fitted = self._fitted(child)
        fixed = pybamm.Interpolant(self.KNOTS, np.array(self.VALUES), child, name="R")
        assert fitted.y is None
        x_child, y_child = fitted.children
        assert x_child == child
        assert y_child == pybamm.numpy_concatenation(
            *(pybamm.InputParameter(name) for name in self.NAMES)
        )
        assert fitted != fixed
        # Below, on, between and past the knots.
        y = np.array([-0.2, 0.1, 0.15, 0.5, 0.9])
        np.testing.assert_allclose(
            fitted.evaluate(y=y, inputs=self._inputs()), fixed.evaluate(y=y), rtol=1e-15
        )
        assert fitted.evaluate_for_shape().shape == (5, 1)

    @pytest.mark.parametrize("extrapolate", [True, False])
    def test_evaluate_reads_only_the_values_beside_x(self, extrapolate):
        # A repeated interior knot, and points on, beside, between and past each knot
        knots = np.array([0.0, 0.1, 0.3, 0.3, 0.7, 1.0])
        names = [f"v{i}" for i in range(len(knots))]
        inputs = {name: float(np.cos(3 * i)) for i, name in enumerate(names)}
        xs = np.concatenate(
            [
                knots,
                np.nextafter(knots, -np.inf),
                np.nextafter(knots, np.inf),
                [-0.5, 0.2, 0.5, 1.5, np.nan],
            ]
        )
        values = [pybamm.InputParameter(name) for name in names]
        point = pybamm.Interpolant(
            knots,
            pybamm.numpy_concatenation(*values),
            pybamm.StateVector(slice(0, 1)),
            extrapolate=extrapolate,
        )
        ordinates = np.array(list(inputs.values()))
        # One point at a time, so a value it needs but skips shows as NaN
        for x in xs:
            np.testing.assert_array_equal(
                point.evaluate(y=np.array([x]), inputs=inputs).ravel(),
                point.function(np.array([x]), ordinates).ravel(),
                err_msg=f"x={x!r}",
            )

        # Between knots 1 and 2, only their two values are read
        beside = {name: inputs[name] for name in ("v1", "v2")}
        np.testing.assert_array_equal(
            point.evaluate(y=np.array([0.2]), inputs=beside).ravel(),
            point.function(np.array([0.2]), ordinates).ravel(),
        )

    def test_a_vector_input_evaluates_as_the_fixed_table_of_its_values(self):
        child = pybamm.StateVector(slice(0, 5))
        values = pybamm.InputParameter("R", expected_size=len(self.KNOTS))
        fitted = pybamm.Interpolant(self.KNOTS, values, child, name="R")
        fixed = pybamm.Interpolant(self.KNOTS, np.array(self.VALUES), child, name="R")
        assert fitted.children == [child, values]
        y = np.array([-0.2, 0.1, 0.15, 0.5, 0.9])
        np.testing.assert_allclose(
            fitted.evaluate(y=y, inputs={"R": np.array(self.VALUES)}),
            fixed.evaluate(y=y),
            rtol=1e-15,
        )

    def test_constant_values_make_a_fixed_table(self):
        child = pybamm.StateVector(slice(0, 1))
        fixed = pybamm.Interpolant(self.KNOTS, np.array(self.VALUES), child)
        for values in (
            pybamm.Vector(np.array(self.VALUES)),
            pybamm.NumpyConcatenation(*(pybamm.Scalar(v) for v in self.VALUES)),
        ):
            interp = pybamm.Interpolant(self.KNOTS, values, child)
            assert interp == fixed
            assert interp.children == [child]

    def test_parameter_values_set_symbolic_or_fixed_values(self):
        child = pybamm.StateVector(slice(0, 1))
        parameters = [pybamm.Parameter(name) for name in self.NAMES]
        interp = pybamm.Interpolant(
            self.KNOTS, pybamm.numpy_concatenation(*parameters), child, name="R"
        )
        fitted = pybamm.ParameterValues(dict.fromkeys(self.NAMES, "[input]"))
        processed = fitted.process_symbol(interp)
        assert processed == self._fitted(child)
        assert processed.create_copy() == processed
        fixed = pybamm.ParameterValues(self._inputs()).process_symbol(interp)
        assert fixed == pybamm.Interpolant(
            self.KNOTS, np.array(self.VALUES), child, name="R"
        )

    def test_errors(self):
        child = pybamm.StateVector(slice(0, 1))
        inputs = [pybamm.InputParameter(name) for name in self.NAMES]
        values = pybamm.numpy_concatenation(*inputs)
        with pytest.raises(NotImplementedError, match=r"1D linear interpolation"):
            pybamm.Interpolant(self.KNOTS, values, child, interpolator="cubic")
        with pytest.raises(NotImplementedError, match=r"1D linear interpolation"):
            pybamm.Interpolant([self.KNOTS, self.KNOTS], values, [child, child])
        with pytest.raises(pybamm.ShapeError, match=r"y.shape=\(3, 1\)"):
            pybamm.Interpolant(
                self.KNOTS, pybamm.numpy_concatenation(*inputs[:3]), child
            )
        with pytest.raises(ValueError, match=r"monotonically increasing"):
            pybamm.Interpolant(self.KNOTS[::-1], values, child)
        with pytest.raises(pybamm.ShapeError, match=r"at least 2 points"):
            pybamm.Interpolant(
                self.KNOTS[:1], pybamm.numpy_concatenation(inputs[0]), child
            )
        with pytest.raises(TypeError, match=r"pybamm.numpy_concatenation"):
            pybamm.Interpolant(self.KNOTS, inputs, child)
        with pytest.raises(NotImplementedError, match=r"cannot be differentiated"):
            self._fitted(child).diff(child)
        with pytest.raises(NotImplementedError, match=r"cannot be differentiated"):
            pybamm.Interpolant(self.KNOTS, values, child, _num_derivatives=1)

    def test_to_casadi_differentiates_by_slope_and_value_weights(self):
        y = casadi.MX.sym("y")
        inputs = {name: casadi.MX.sym(name) for name in self.NAMES}
        expr = self._fitted(pybamm.StateVector(slice(0, 1))).to_casadi(
            y=y, inputs=inputs
        )
        p = casadi.vertcat(*inputs.values())
        f = casadi.Function(
            "f", [y, p], [expr, casadi.jacobian(expr, y), casadi.jacobian(expr, p)]
        )
        # A quarter of the way along the segment between knots 1 and 2.
        value, d_y, d_p = (np.array(o) for o in f(0.15, self.VALUES))
        np.testing.assert_allclose(value, -1.3 + 0.25 * (2.9 + 1.3), rtol=1e-15)
        np.testing.assert_allclose(d_y, (2.9 + 1.3) / 0.2, rtol=1e-14)
        np.testing.assert_allclose(d_p, [[0.0, 0.75, 0.25, 0.0]], rtol=1e-15)

    def test_to_from_json(self):
        child = pybamm.StateVector(slice(0, 2))
        interp = self._fitted(child)
        json_dict = interp.to_json()
        assert json_dict["y"] is None
        json_dict["children"] = interp.children
        assert pybamm.Interpolant._from_json(json_dict) == interp

    def _values(self, construction):
        """The table's values as inputs, some fixed, or in the slopes formulation."""
        inputs = [pybamm.InputParameter(name) for name in self.NAMES]
        if construction == "inputs":
            return pybamm.numpy_concatenation(*inputs)
        if construction == "some fixed":
            fixed = pybamm.Scalar(self.VALUES[1])
            return pybamm.numpy_concatenation(inputs[0], fixed, *inputs[2:])
        # The first value, then each the one before plus a slope times the knot spacing
        values = [inputs[0]]
        for knot, slope in enumerate(inputs[1:], start=1):
            values.append(
                values[-1] + slope * (self.KNOTS[knot] - self.KNOTS[knot - 1])
            )
        return pybamm.numpy_concatenation(*values)

    @pytest.mark.parametrize("construction", ["inputs", "some fixed", "slopes"])
    def test_fitted_values_solve_with_sensitivities_as_on_casadi(self, construction):
        def solve(convert_to_format):
            model = pybamm.BaseModel()
            u = pybamm.Variable("u")
            table = pybamm.Interpolant(self.KNOTS, self._values(construction), u)
            # Starts above the knots, then crosses them as it decays
            model.rhs = {u: -table}
            model.initial_conditions = {u: pybamm.Scalar(0.75)}
            model.variables = {"u": u}
            model.convert_to_format = convert_to_format
            pybamm.Discretisation().process_model(model)
            return pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12).solve(
                model,
                np.linspace(0, 1, 11),
                inputs=self._inputs(),
                calculate_sensitivities=True,
            )

        rust, reference = solve("rust"), solve("casadi")
        t = np.linspace(0, 1, 21)
        np.testing.assert_allclose(rust["u"](t), reference["u"](t), rtol=1e-8)
        sensitivities = reference["u"].sensitivities
        assert rust["u"].sensitivities.keys() == sensitivities.keys()
        for name, expected in sensitivities.items():
            np.testing.assert_allclose(
                rust["u"].sensitivities[name], expected, rtol=1e-6, atol=1e-10
            )
