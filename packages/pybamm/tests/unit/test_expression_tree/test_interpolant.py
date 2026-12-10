#
# Tests for the Function classes
#

import re

import casadi
import numpy as np
import pytest
from scipy import interpolate

import pybamm


class TestInterpolant:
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

    def test_diff(self):
        x = np.linspace(0, 1, 200)
        y = pybamm.StateVector(slice(0, 2))
        # linear (derivative should be 2)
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

    @pytest.mark.parametrize("interpolator", ["linear", "cubic", "pchip"])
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

    @pytest.mark.parametrize("interpolator", ["linear", "cubic", "pchip"])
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

    def test_diff_to_casadi_pchip_third_derivative(
        self, assert_casadi_matches_evaluate
    ):
        # pchip uses a Horner polynomial, not a b-spline, so its (nonzero,
        # piecewise-constant) third derivative converts correctly, unlike cubic.
        x = np.linspace(0, 1, 50)
        y = pybamm.StateVector(slice(0, 1))
        casadi_y = casadi.MX.sym("y", 1)
        third = pybamm.Interpolant(x, x**3, y, interpolator="pchip")
        for _ in range(3):
            third = third.diff(y)
        assert_casadi_matches_evaluate(third, casadi_y, np.array([0.3673]))

    def test_diff_to_casadi_cubic_degree_zero_raises(self):
        # A cubic differentiated three times is a degree-0 spline that CasADi
        # mis-evaluates, so it must raise rather than return wrong values (#5582).
        x = np.linspace(0, 1, 50)
        y = pybamm.StateVector(slice(0, 1))
        casadi_y = casadi.MX.sym("y", 1)
        third = pybamm.Interpolant(x, x**3, y, interpolator="cubic")
        for _ in range(3):
            third = third.diff(y)
        with pytest.raises(NotImplementedError, match="degree-0"):
            third.to_casadi(y=casadi_y)

    @pytest.mark.parametrize("interpolator", ["linear", "cubic", "pchip"])
    def test_diff_to_casadi_jacobian(self, grid, interpolator):
        # Solvers take CasADi's Jacobian of a differentiated interpolant, e.g. of
        # dU/dc in the heat of mixing, so it must match the second derivative
        y = pybamm.StateVector(slice(0, 2))
        casadi_y = casadi.MX.sym("y", 2)
        y_test = np.array([0.4, 0.6])
        first = pybamm.Interpolant(
            grid, np.exp(-5 * grid), y, interpolator=interpolator
        ).diff(y)
        jacobian = casadi.Function(
            "jacobian",
            [casadi_y],
            [casadi.jacobian(first.to_casadi(y=casadi_y), casadi_y)],
        )
        np.testing.assert_allclose(
            np.array(jacobian(y_test)),
            np.diag(first.diff(y).evaluate(y=y_test).flatten()),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_linear_diff_is_interval_slope(self):
        # points on knots take the interval to their right, as scipy does
        x = np.array([0.0, 0.1, 0.4, 0.5, 1.0])
        data = np.column_stack([x**2, np.exp(x)])
        slopes = np.diff(data, axis=0) / np.diff(x)[:, np.newaxis]
        points = np.array([-0.5, 0.0, 0.05, 0.1, 0.45, 0.5, 1.0, 1.5])
        expected = slopes[[0, 0, 0, 1, 2, 3, 3, 3]]

        child = pybamm.StateVector(slice(0, 1))
        casadi_child = casadi.MX.sym("y", 1)
        first = pybamm.Interpolant(x, data, child, interpolator="linear").diff(child)
        second = first.diff(child)
        first_casadi = casadi.Function(
            "first", [casadi_child], [first.to_casadi(y=casadi_child)]
        )
        second_casadi = casadi.Function(
            "second", [casadi_child], [second.to_casadi(y=casadi_child)]
        )
        for point, slope in zip(points, expected, strict=True):
            y_test = np.array([point])
            np.testing.assert_allclose(first.evaluate(y=y_test).flatten(), slope)
            np.testing.assert_allclose(np.array(first_casadi(y_test)).flatten(), slope)
            np.testing.assert_array_equal(second.evaluate(y=y_test).flatten(), 0)
            np.testing.assert_array_equal(np.array(second_casadi(y_test)).flatten(), 0)

    def test_linear_diff_repeated_knots_raises(self):
        # a repeated knot would make an interval slope divide by zero
        x = np.array([0.0, 0.5, 0.5, 1.0])
        child = pybamm.StateVector(slice(0, 1))
        interp = pybamm.Interpolant(x, np.arange(4.0), child, interpolator="linear")
        np.testing.assert_allclose(interp.evaluate(y=np.array([0.25])), [[0.5]])
        with pytest.raises(ValueError, match=r"repeated x values"):
            interp.diff(child)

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
