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
        # linear interpolator cannot be differentiated
        for interpolator in ["cubic", "pchip"]:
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
