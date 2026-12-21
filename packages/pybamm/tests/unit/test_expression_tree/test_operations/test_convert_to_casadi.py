#
# Test for the Simplify class
#

import casadi
import numpy as np
import pytest
from scipy import special
from scipy.sparse import csr_matrix

import pybamm
from pybamm.expression_tree.operations._casadi_matmul import try_repeated_row_matmul
from tests import get_1p1d_discretisation_for_testing, get_mesh_for_testing


class TestCasadiConverter:
    def assert_casadi_equal(self, a, b, evalf=False):
        if evalf is True:
            assert (casadi.evalf(a) - casadi.evalf(b)).is_zero()
        else:
            assert (a - b).is_zero()

    def assert_casadi_almost_equal(self, a, b, decimal=7, evalf=False):
        tol = 1.5 * 10 ** (-decimal)
        if evalf is True:
            assert (casadi.fabs(casadi.evalf(a) - casadi.evalf(b)) < tol).is_one()
        else:
            assert (casadi.fabs(a - b) < tol).is_one()

    def test_convert_scalar_symbols(self):
        a = pybamm.Scalar(0)
        b = pybamm.Scalar(1)
        c = pybamm.Scalar(-1)
        d = pybamm.Scalar(2)
        e = pybamm.Scalar(3)
        g = pybamm.Scalar(3.3)

        assert a.to_casadi() == casadi.MX(0)
        assert d.to_casadi() == casadi.MX(2)

        # negate
        assert (-b).to_casadi() == casadi.MX(-1)
        # absolute value
        assert abs(c).to_casadi() == casadi.MX(1)
        # floor
        assert pybamm.Floor(g).to_casadi() == casadi.MX(3)
        # ceiling
        assert pybamm.Ceiling(g).to_casadi() == casadi.MX(4)

        # function
        def square_plus_one(x):
            return x**2 + 1

        f = pybamm.Function(square_plus_one, b)
        assert f.to_casadi() == 2

        def myfunction(x, y):
            return x + y

        f = pybamm.Function(myfunction, b, d)
        assert f.to_casadi() == casadi.MX(3)

        # use classes to avoid simplification
        # addition
        assert (pybamm.Addition(a, b)).to_casadi() == casadi.MX(1)
        # subtraction
        assert pybamm.Subtraction(c, d).to_casadi() == casadi.MX(-3)
        # multiplication
        assert pybamm.Multiplication(c, d).to_casadi() == casadi.MX(-2)
        # power
        assert pybamm.Power(c, d).to_casadi() == casadi.MX(1)
        # division
        assert pybamm.Division(b, d).to_casadi() == casadi.MX(1 / 2)

        # modulo
        assert pybamm.Modulo(e, d).to_casadi() == casadi.MX(1)

        # minimum and maximum
        assert pybamm.Minimum(a, b).to_casadi() == casadi.MX(0)
        assert pybamm.Maximum(a, b).to_casadi() == casadi.MX(1)

        # hypot
        assert pybamm.Hypot(e, d).to_casadi() == casadi.MX(np.hypot(3, 2))

    def test_convert_array_symbols(self):
        # Arrays
        a = np.array([1, 2, 3, 4, 5])
        pybamm_a = pybamm.Array(a)
        casadi_a = casadi.MX(a)
        self.assert_casadi_equal(pybamm_a.to_casadi(), casadi_a)

        casadi_t = casadi.MX.sym("t")
        casadi_y = casadi.MX.sym("y", 10)
        casadi_y_dot = casadi.MX.sym("y_dot", 10)

        pybamm_t = pybamm.Time()
        pybamm_y = pybamm.StateVector(slice(0, 10))
        pybamm_y_dot = pybamm.StateVectorDot(slice(0, 10))

        # Time
        assert pybamm_t.to_casadi(casadi_t, casadi_y) == casadi_t

        # State Vector
        self.assert_casadi_equal(pybamm_y.to_casadi(casadi_t, casadi_y), casadi_y)

        # State Vector Dot
        self.assert_casadi_equal(
            pybamm_y_dot.to_casadi(casadi_t, casadi_y, casadi_y_dot), casadi_y_dot
        )

    def test_special_functions(self):
        a = pybamm.Array(np.array([1, 2, 3, 4, 5]))
        self.assert_casadi_equal(pybamm.max(a).to_casadi(), casadi.MX(5), evalf=True)
        self.assert_casadi_equal(pybamm.min(a).to_casadi(), casadi.MX(1), evalf=True)
        b = pybamm.Array(np.array([-2]))
        c = pybamm.Array(np.array([3]))
        self.assert_casadi_equal(np.abs(b).to_casadi(), casadi.MX(2), evalf=True)
        self.assert_casadi_equal(np.abs(c).to_casadi(), casadi.MX(3), evalf=True)

        # test functions with assert_casadi_equal
        for np_fun in [
            np.sqrt,
            np.tanh,
            np.sinh,
            np.exp,
            np.log,
            np.sign,
            np.sin,
            np.cos,
            np.arccosh,
            np.arcsinh,
        ]:
            self.assert_casadi_almost_equal(
                pybamm.Function(np_fun, c).to_casadi(), casadi.MX(np_fun(3)), evalf=True
            )

        # A workaround to fix the tests running on GitHub Actions -
        # casadi.evalf(
        #       pybamm.Function(np_fun, c).to_casadi()
        # ) - casadi.evalf(casadi.MX(np_fun(3)))
        # is not zero, but a small number of the order 10^-15 when np_func is np.cosh
        for np_fun in [np.cosh]:
            self.assert_casadi_almost_equal(
                pybamm.Function(np_fun, c).to_casadi(),
                casadi.MX(np_fun(3)),
                decimal=14,
                evalf=True,
            )

        # test functions with assert_casadi_almost_equal
        for np_fun in [special.erf]:
            self.assert_casadi_almost_equal(
                pybamm.Function(np_fun, c).to_casadi(),
                casadi.MX(np_fun(3)),
                decimal=15,
                evalf=True,
            )

    def test_arcsinh2_casadi(self):
        """Test CasADi conversion of arcsinh2."""
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")

        casadi_inputs = {
            "a": casadi.MX.sym("a"),
            "b": casadi.MX.sym("b"),
        }

        # Test arcsinh2 conversion
        fun = pybamm.arcsinh2(a, b)
        casadi_expr = fun.to_casadi(inputs=casadi_inputs)

        # Create a CasADi function to evaluate
        f = casadi.Function(
            "f", [casadi_inputs["a"], casadi_inputs["b"]], [casadi_expr]
        )

        # Test numerical values match
        test_cases = [
            (3.0, 1.0),  # arcsinh(3)
            (1.0, 2.0),  # arcsinh(0.5)
            (-3.0, 1.0),  # arcsinh(-3)
            (3.0, -1.0),  # -arcsinh(3)
            (0.0, 1.0),  # arcsinh(0) = 0
        ]

        for a_val, b_val in test_cases:
            casadi_result = float(f(a_val, b_val))
            pybamm_result = fun.evaluate(inputs={"a": a_val, "b": b_val})
            np.testing.assert_allclose(casadi_result, pybamm_result, rtol=1e-10)

    def test_hypot_casadi(self):
        """Test CasADi conversion of hypot."""
        casadi_y = casadi.MX.sym("y", 2)

        a = pybamm.StateVector(slice(0, 1))
        b = pybamm.StateVector(slice(1, 2))

        h = pybamm.hypot(a, b)
        casadi_expr = h.to_casadi(y=casadi_y)

        # Create a CasADi function
        f = casadi.Function("f", [casadi_y], [casadi_expr])

        # Test 3-4-5 triangle
        y_test = np.array([3.0, 4.0])
        casadi_result = float(f(y_test))
        np.testing.assert_allclose(casadi_result, 5.0, rtol=1e-14)

        # Test other values
        y_test2 = np.array([5.0, 12.0])
        casadi_result2 = float(f(y_test2))
        np.testing.assert_allclose(casadi_result2, 13.0, rtol=1e-14)

    def test_reg_power_casadi(self):
        """Test CasADi conversion of RegPower."""
        x = pybamm.InputParameter("x")
        casadi_inputs = {"x": casadi.MX.sym("x")}

        # Test RegPower without scale
        rp = pybamm.reg_power(x, 0.5)
        casadi_expr = rp.to_casadi(inputs=casadi_inputs)
        f = casadi.Function("f", [casadi_inputs["x"]], [casadi_expr])

        # Test values: should behave like sqrt for large positive values
        for x_val in [100.0, 10.0, 1.0]:
            casadi_result = float(f(x_val))
            pybamm_result = rp.evaluate(inputs={"x": x_val})
            np.testing.assert_allclose(casadi_result, pybamm_result, rtol=1e-10)

        # Test antisymmetry: reg_power(-x, a) = -reg_power(x, a)
        for x_val in [10.0, 1.0, 0.1]:
            pos_result = float(f(x_val))
            neg_result = float(f(-x_val))
            np.testing.assert_allclose(neg_result, -pos_result, rtol=1e-12)

    def test_reg_power_casadi_with_scale(self):
        """Test CasADi conversion of RegPower with scale."""
        x = pybamm.InputParameter("x")
        casadi_inputs = {"x": casadi.MX.sym("x")}
        scale = 10.0

        # Test RegPower with scale
        rp_scaled = pybamm.reg_power(x, 0.5, scale=scale)
        casadi_expr_scaled = rp_scaled.to_casadi(inputs=casadi_inputs)
        f_scaled = casadi.Function("f", [casadi_inputs["x"]], [casadi_expr_scaled])

        # Test values match pybamm evaluation
        for x_val in [100.0, 10.0, 1.0, -1.0, -10.0]:
            casadi_result = float(f_scaled(x_val))
            pybamm_result = rp_scaled.evaluate(inputs={"x": x_val})
            np.testing.assert_allclose(casadi_result, pybamm_result, rtol=1e-10)

    def test_reg_power_casadi_general_exponent(self):
        x = pybamm.InputParameter("x")
        casadi_inputs = {"x": casadi.MX.sym("x")}

        for exponent, scale in [
            (0.5, 1.0),
            (0.5, 10.0),
            (0.7, 1.0),
            (1.0, 2.0),
            (2.0, 1.0),
            (-0.3, 0.5),
        ]:
            rp = pybamm.reg_power(x, exponent, scale=scale)
            f = casadi.Function(
                "f", [casadi_inputs["x"]], [rp.to_casadi(inputs=casadi_inputs)]
            )
            for x_val in [100.0, 10.0, 1.0, 0.1, -0.1, -1.0, -10.0]:
                np.testing.assert_allclose(
                    float(f(x_val)),
                    rp.evaluate(inputs={"x": x_val}),
                    rtol=1e-10,
                    err_msg=f"exponent={exponent}, scale={scale}, x={x_val}",
                )

    @pytest.mark.parametrize("exponent", [0.5, 2.0])
    @pytest.mark.parametrize("scale", [1.0, 33133.0])
    def test_reg_power_casadi_is_bitwise_identical_to_evaluate(self, exponent, scale):
        # These exponents use only operations IEEE 754 rounds correctly
        magnitudes = np.concatenate([[0.0, 5e-324], np.geomspace(1e-12, 2.0, 2000)])
        base = scale * np.concatenate([magnitudes, -magnitudes])
        y = pybamm.StateVector(slice(0, base.size))
        expr = pybamm.reg_power(y, exponent, scale=scale)

        reference = expr.evaluate(y=base).ravel()
        y_casadi = casadi.MX.sym("y", base.size)
        f = casadi.Function("f", [y_casadi], [expr.to_casadi(y=y_casadi)])
        for name, function in {"MX": f, "SX": f.expand()}.items():
            np.testing.assert_array_equal(
                np.asarray(function(base), dtype=np.float64).ravel().view(np.uint64),
                reference.view(np.uint64),
                err_msg=name,
            )

    @pytest.mark.parametrize("exponent", [0.5, 2.0])
    def test_reg_power_with_zero_delta_is_power_in_evaluate_and_casadi(self, exponent):
        base = np.array([0.0, -4.0, 4.0])
        y = pybamm.StateVector(slice(0, base.size))
        expr = pybamm.RegPower(y, exponent, delta=0)
        y_casadi = casadi.MX.sym("y", base.size)
        f = casadi.Function("f", [y_casadi], [expr.to_casadi(y=y_casadi)])

        with np.errstate(invalid="ignore"):
            expected = np.power(base, exponent)
            evaluated = expr.evaluate(y=base).ravel()
        np.testing.assert_array_equal(evaluated, expected)
        np.testing.assert_array_equal(np.asarray(f(base)).ravel(), expected)

    @pytest.mark.parametrize("exponent", [0.5, 2.0])
    def test_reg_power_with_zero_delta_jacobian_matches_casadi(self, exponent):
        base = np.array([0.0, -4.0, 4.0])
        y = pybamm.StateVector(slice(0, base.size))
        expr = pybamm.RegPower(y, exponent, delta=0)
        y_casadi = casadi.MX.sym("y", base.size)
        casadi_jac = casadi.Function(
            "J", [y_casadi], [casadi.jacobian(expr.to_casadi(y=y_casadi), y_casadi)]
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            jac = expr.jac(y).evaluate(y=base)
        np.testing.assert_array_equal(
            np.diag(jac.toarray()), np.diag(np.asarray(casadi_jac(base)))
        )

    def test_kronecker_product(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([[1, 2, 3], [4, 5, 6]])
        pybamm_a = pybamm.Vector(a)
        pybamm_b = pybamm.Matrix(b)
        symbol_pybamm = pybamm.KroneckerProduct(pybamm_a, pybamm_b)
        symbol_casadi = casadi.kron(casadi.MX(a), casadi.MX(b))
        self.assert_casadi_equal(symbol_pybamm.to_casadi(), symbol_casadi, evalf=True)

    def test_transpose(self):
        a = np.array([[1, 2, 3], [4, 5, 6]])
        pybamm_a = pybamm.Matrix(a)
        symbol_pybamm = pybamm.Transpose(pybamm_a)
        symbol_casadi = casadi.MX(a).T
        self.assert_casadi_equal(symbol_pybamm.to_casadi(), symbol_casadi, evalf=True)

    def test_interpolation(self):
        x = np.linspace(0, 1)
        y = pybamm.StateVector(slice(0, 2))
        casadi_y = casadi.MX.sym("y", 2)
        # linear
        y_test = np.array([0.4, 0.6])
        for interpolator in ["linear", "cubic", "pchip"]:
            interp = pybamm.Interpolant(x, 2 * x, y, interpolator=interpolator)
            interp_casadi = interp.to_casadi(y=casadi_y)
            f = casadi.Function("f", [casadi_y], [interp_casadi])
            expected = interp.evaluate(y=y_test)
            np.testing.assert_allclose(expected, f(y_test), rtol=1e-7, atol=1e-6)

        # square
        y = pybamm.StateVector(slice(0, 1))
        interp = pybamm.Interpolant(x, x**2, y, interpolator="cubic")
        interp_casadi = interp.to_casadi(y=casadi_y)
        f = casadi.Function("f", [casadi_y], [interp_casadi])
        np.testing.assert_allclose(
            interp.evaluate(y=y_test), f(y_test), rtol=1e-7, atol=1e-6
        )

        # len(x)=1 but y is 2d
        y = pybamm.StateVector(slice(0, 1))
        casadi_y = casadi.MX.sym("y", 1)
        data = np.tile(2 * x, (10, 1)).T
        y_test = np.array([0.4])
        for interpolator in ["linear", "cubic"]:
            interp = pybamm.Interpolant(x, data, y, interpolator=interpolator)
            interp_casadi = interp.to_casadi(y=casadi_y)
            f = casadi.Function("f", [casadi_y], [interp_casadi])
            np.testing.assert_allclose(
                interp.evaluate(y=y_test), f(y_test), rtol=1e-7, atol=1e-6
            )

        # error for not recognized interpolator
        with pytest.raises(ValueError, match=r"interpolator"):
            interp = pybamm.Interpolant(x, data, y, interpolator="idonotexist")
            interp_casadi = interp.to_casadi(y=casadi_y)

        # 4D linear interpolation now works; wrong y shape gives a clear error
        y4 = (
            pybamm.StateVector(slice(0, 1)),
            pybamm.StateVector(slice(0, 1)),
            pybamm.StateVector(slice(0, 1)),
            pybamm.StateVector(slice(0, 1)),
        )
        x4_ = [np.linspace(0, 1, 5) for _ in range(4)]
        # Wrong shape: y must be 4-D for a 4-D grid
        data4_bad = np.zeros((5, 5))
        with pytest.raises(ValueError, match=r"y should be 4-dimensional"):
            pybamm.Interpolant(x4_, data4_bad, y4, interpolator="linear")

    def test_interpolation_2d(self):
        x_ = [np.linspace(0, 1), np.linspace(0, 1)]

        X = list(np.meshgrid(*x_))

        x = np.column_stack([el.reshape(-1, 1) for el in X])
        y = (pybamm.StateVector(slice(0, 2)), pybamm.StateVector(slice(0, 2)))
        casadi_y = casadi.MX.sym("y", 2)
        # linear
        y_test = np.array([0.4, 0.6])
        Y = (2 * x).sum(axis=1).reshape(*[len(el) for el in x_])
        for interpolator in ["linear", "cubic"]:
            interp = pybamm.Interpolant(x_, Y, y, interpolator=interpolator)
            interp_casadi = interp.to_casadi(y=casadi_y)
            f = casadi.Function("f", [casadi_y], [interp_casadi])
            np.testing.assert_allclose(
                interp.evaluate(y=y_test), f(y_test), rtol=1e-6, atol=1e-6
            )
        # square
        y = (pybamm.StateVector(slice(0, 1)), pybamm.StateVector(slice(0, 1)))
        Y = (x**2).sum(axis=1).reshape(*[len(el) for el in x_])
        interp = pybamm.Interpolant(x_, Y, y, interpolator="linear")
        interp_casadi = interp.to_casadi(y=casadi_y)
        f = casadi.Function("f", [casadi_y], [interp_casadi])
        np.testing.assert_allclose(
            interp.evaluate(y=y_test), f(y_test), rtol=1e-7, atol=1e-6
        )

        # # len(x)=1 but y is 2d
        # y = pybamm.StateVector(slice(0, 1), slice(0, 1))
        # casadi_y = casadi.MX.sym("y", 1)
        # data = np.tile((2 * x).sum(axis=1), (10, 1)).T
        # y_test = np.array([0.4])
        # for interpolator in ["linear"]:
        #     interp = pybamm.Interpolant(x_, data, y, interpolator=interpolator)
        #     interp_casadi = interp.to_casadi(y=casadi_y)
        #     f = casadi.Function("f", [casadi_y], [interp_casadi])
        #     np.testing.assert_allclose(interp.evaluate(y=y_test), f(y_test), rtol=1e-7, atol=1e-6)

        # error for pchip interpolator
        with pytest.raises(ValueError, match=r"interpolator should be"):
            interp = pybamm.Interpolant(x_, Y, y, interpolator="pchip")
            interp_casadi = interp.to_casadi(y=casadi_y)

    def test_interpolation_3d(self):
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

        casadi_y = casadi.MX.sym("y", 3)
        interp_casadi = interp.to_casadi(y=casadi_y)
        casadi_f = casadi.Function("f", [casadi_y], [interp_casadi])

        y_test = np.array([1, 5, 8])

        casadi_sol = casadi_f(y_test)
        true_value = f(1, 5, 8)

        assert isinstance(casadi_sol, casadi.DM)

        np.testing.assert_equal(true_value, casadi_sol.__float__())

    def test_interpolation_4d_linear(self):
        """4-D linear interpolation must round-trip through CasADi."""

        def f4(x1, x2, x3, x4):
            return x1 + 2 * x2 + 3 * x3 + 4 * x4

        n = 8
        grids = [np.linspace(0, 1, n) for _ in range(4)]
        g1, g2, g3, g4 = np.meshgrid(*grids, indexing="ij", sparse=True)
        data = f4(g1, g2, g3, g4)

        vars_ = tuple(pybamm.StateVector(slice(i, i + 1)) for i in range(4))
        interp = pybamm.Interpolant(grids, data, vars_, interpolator="linear")

        casadi_y = casadi.MX.sym("y", 4)
        interp_casadi = interp.to_casadi(y=casadi_y)
        casadi_f = casadi.Function("f4d", [casadi_y], [interp_casadi])

        test_pts = np.array([0.5, 0.25, 0.75, 0.1])
        np.testing.assert_allclose(
            float(casadi_f(test_pts)),
            f4(*test_pts),
            rtol=1e-12,
        )

    def test_concatenations(self):
        y = np.linspace(0, 1, 10)[:, np.newaxis]
        a = pybamm.Vector(y)
        b = pybamm.Scalar(16)
        c = pybamm.Scalar(3)
        conc = pybamm.NumpyConcatenation(a, b, c)
        self.assert_casadi_equal(
            conc.to_casadi(), casadi.MX(conc.evaluate()), evalf=True
        )

        # Domain concatenation
        mesh = get_mesh_for_testing()
        a_dom = ["negative electrode"]
        b_dom = ["separator"]
        a = 2 * pybamm.Vector(np.ones_like(mesh[a_dom[0]].nodes), domain=a_dom)
        b = pybamm.Vector(np.ones_like(mesh[b_dom[0]].nodes), domain=b_dom)
        conc = pybamm.DomainConcatenation([b, a], mesh)
        self.assert_casadi_equal(
            conc.to_casadi(), casadi.MX(conc.evaluate()), evalf=True
        )

        # 2d
        disc = get_1p1d_discretisation_for_testing()
        a = pybamm.Variable("a", domain=a_dom)
        b = pybamm.Variable("b", domain=b_dom)
        conc = pybamm.concatenation(a, b)
        disc.set_variable_slices([conc])
        expr = disc.process_symbol(conc)
        y = casadi.SX.sym("y", expr.size)
        x = expr.to_casadi(None, y)
        f = casadi.Function("f", [x], [x])
        y_eval = np.linspace(0, 1, expr.size)
        self.assert_casadi_equal(f(y_eval), casadi.SX(expr.evaluate(y=y_eval)))

    def test_convert_input_parameter(self):
        casadi_t = casadi.MX.sym("t")
        casadi_y = casadi.MX.sym("y", 10)
        casadi_ydot = casadi.MX.sym("ydot", 10)
        casadi_inputs = {
            "Input 1": casadi.MX.sym("Input 1"),
            "Input 2": casadi.MX.sym("Input 2"),
        }

        pybamm_y = pybamm.StateVector(slice(0, 10))
        pybamm_u1 = pybamm.InputParameter("Input 1")
        pybamm_u2 = pybamm.InputParameter("Input 2")

        # Input only
        self.assert_casadi_equal(
            pybamm_u1.to_casadi(casadi_t, casadi_y, casadi_ydot, casadi_inputs),
            casadi_inputs["Input 1"],
        )

        # More complex
        expr = pybamm_u1 + pybamm_y
        self.assert_casadi_equal(
            expr.to_casadi(casadi_t, casadi_y, casadi_ydot, casadi_inputs),
            casadi_inputs["Input 1"] + casadi_y,
        )
        expr = pybamm_u2 * pybamm_y
        self.assert_casadi_equal(
            expr.to_casadi(casadi_t, casadi_y, casadi_ydot, casadi_inputs),
            casadi_inputs["Input 2"] * casadi_y,
        )

    def test_errors(self):
        y = pybamm.StateVector(slice(0, 10))
        with pytest.raises(
            pybamm.ModelError, match=r"Must provide a 'y' for converting state vectors"
        ):
            y.to_casadi()
        y_dot = pybamm.StateVectorDot(slice(0, 10))
        with pytest.raises(
            pybamm.ModelError,
            match=r"Must provide a 'y_dot' for converting state vectors",
        ):
            y_dot.to_casadi()
        var = pybamm.Variable("var")
        with pytest.raises(TypeError, match=r"Cannot convert symbol of type"):
            var.to_casadi()
        with pytest.raises(ValueError, match=r"t must be provided"):
            pybamm.Time().to_casadi()
        with pytest.raises(KeyError, match=r"Input parameter 'x' not found"):
            pybamm.InputParameter("x").to_casadi(inputs={})

    def test_citation_registered_once(self, mocker):
        spy = mocker.spy(pybamm.citations, "register")

        expr = pybamm.Scalar(1) + pybamm.Scalar(2)
        expr.to_casadi()

        andersson_calls = [
            c for c in spy.call_args_list if c.args == ("Andersson2019",)
        ]
        assert len(andersson_calls) == 1

    def test_to_casadi_rejects_bad_types(self):
        s = pybamm.Scalar(1)
        with pytest.raises(TypeError, match="casadi_symbols must be a dict"):
            s.to_casadi(casadi_symbols="not a dict")
        with pytest.raises(TypeError, match="inputs must be a dict"):
            s.to_casadi(inputs="not a dict")


class TestRepeatedRowMatmulOptimization:
    """Tests for try_repeated_row_matmul optimization."""

    def test_identical_rows(self):
        """Test optimization when all rows are identical."""

        rng = np.random.default_rng(0)
        n, m = 100, 50
        row = rng.random(n)
        M = np.tile(row, (m, 1))

        mat = pybamm.Matrix(M)
        y = casadi.MX.sym("y", n)

        result = try_repeated_row_matmul(mat, y)
        assert result is not None

        # Evaluate and compare
        x = rng.random(n)
        f = casadi.Function("f", [y], [result])
        expected = M @ x
        actual = np.array(f(x)).flatten()
        np.testing.assert_allclose(actual, expected, rtol=1e-14)

    def test_boundary_differs(self):
        """Test optimization when interior rows identical but boundaries differ."""

        rng = np.random.default_rng(0)
        n, m = 100, 50
        interior_row = rng.random(n)
        first_row = rng.random(n) * 0.5
        last_row = rng.random(n) * 2

        M = np.tile(interior_row, (m, 1))
        M[0, :] = first_row
        M[-1, :] = last_row

        mat = pybamm.Matrix(M)
        y = casadi.MX.sym("y", n)

        result = try_repeated_row_matmul(mat, y)
        assert result is not None

        # Evaluate and compare
        x = rng.random(n)
        f = casadi.Function("f", [y], [result])
        expected = M @ x
        actual = np.array(f(x)).flatten()
        np.testing.assert_allclose(actual, expected, rtol=1e-14)

    def test_matrix_right_operand(self):
        """M @ R when R is a matrix (e.g. a jacobian seed), not just a column vector.

        The repeated-row optimization must broadcast with matmul, not element-wise ``*``
        (which only works for a column vector and otherwise raises a dimension mismatch).
        """
        rng = np.random.default_rng(0)
        n, m, k = 20, 8, 5
        R = casadi.MX.sym("R", n, k)
        Rv = rng.random((n, k))
        row = rng.random(n)

        # all rows identical
        M = np.tile(row, (m, 1))
        result = try_repeated_row_matmul(pybamm.Matrix(M), R)
        assert result is not None
        f = casadi.Function("f", [R], [result])
        np.testing.assert_allclose(np.array(f(Rv)), M @ Rv, rtol=1e-12)

        # interior rows identical, boundaries differ
        M2 = np.tile(row, (m, 1))
        M2[0, :] = rng.random(n)
        M2[-1, :] = rng.random(n)
        result2 = try_repeated_row_matmul(pybamm.Matrix(M2), R)
        assert result2 is not None
        f2 = casadi.Function("f2", [R], [result2])
        np.testing.assert_allclose(np.array(f2(Rv)), M2 @ Rv, rtol=1e-12)

    def test_two_rows_identical(self):
        """Test m=2 with identical rows."""

        rng = np.random.default_rng(0)
        n = 100
        row = rng.random(n)
        M = np.vstack([row, row])

        mat = pybamm.Matrix(M)
        y = casadi.MX.sym("y", n)

        result = try_repeated_row_matmul(mat, y)
        assert result is not None

        x = rng.random(n)
        f = casadi.Function("f", [y], [result])
        expected = M @ x
        actual = np.array(f(x)).flatten()
        np.testing.assert_allclose(actual, expected, rtol=1e-14)

    def test_two_rows_different(self):
        """Test m=2 with different rows returns None."""

        rng = np.random.default_rng(0)
        n = 100
        M = rng.random((2, n))

        mat = pybamm.Matrix(M)
        y = casadi.MX.sym("y", n)

        result = try_repeated_row_matmul(mat, y)
        assert result is None

    def test_random_matrix_returns_none(self):
        """Test that random matrices return None (no optimization)."""

        rng = np.random.default_rng(0)
        n, m = 100, 50
        M = rng.random((m, n))

        mat = pybamm.Matrix(M)
        y = casadi.MX.sym("y", n)

        result = try_repeated_row_matmul(mat, y)
        assert result is None

    def test_non_array_returns_none(self):
        """Test that non-Array symbols return None."""

        y = casadi.MX.sym("y", 10)
        scalar = pybamm.Scalar(5)

        result = try_repeated_row_matmul(scalar, y)
        assert result is None

    def test_non_array_with_entries_returns_none(self):
        """A non-Array symbol is not treated as a matrix, even with entries."""

        class DuckSymbol(pybamm.Symbol):
            __slots__ = ("_entries",)

            def __init__(self):
                super().__init__("duck")
                self._entries = np.ones((3, 2))

            @property
            def entries(self):
                return self._entries

        y = casadi.MX.sym("y", 2)
        assert try_repeated_row_matmul(DuckSymbol(), y) is None

    def test_sparse_identical_rows(self):
        """Test optimization with sparse matrix where all rows are identical."""

        rng = np.random.default_rng(0)
        n, m = 100, 50
        row = rng.random(n)
        M = csr_matrix(np.tile(row, (m, 1)))

        mat = pybamm.Matrix(M)
        y = casadi.MX.sym("y", n)

        result = try_repeated_row_matmul(mat, y)
        assert result is not None

        x = rng.random(n)
        f = casadi.Function("f", [y], [result])
        expected = M @ x
        actual = np.array(f(x)).flatten()
        np.testing.assert_allclose(actual, expected, rtol=1e-14)

    def test_sparse_boundary_differs(self):
        """Test optimization with sparse matrix where boundaries differ."""

        rng = np.random.default_rng(0)
        n, m = 100, 50
        interior_row = rng.random(n)
        first_row = rng.random(n) * 0.5
        last_row = rng.random(n) * 2

        M_dense = np.tile(interior_row, (m, 1))
        M_dense[0, :] = first_row
        M_dense[-1, :] = last_row
        M = csr_matrix(M_dense)

        mat = pybamm.Matrix(M)
        y = casadi.MX.sym("y", n)

        result = try_repeated_row_matmul(mat, y)
        assert result is not None

        x = rng.random(n)
        f = casadi.Function("f", [y], [result])
        expected = M @ x
        actual = np.array(f(x)).flatten()
        np.testing.assert_allclose(actual, expected, rtol=1e-14)

    def test_sparse_no_match(self):
        """Test that sparse matrices with non-identical rows return None."""

        rng = np.random.default_rng(0)
        n, m = 100, 50
        M = csr_matrix(rng.random((m, n)))

        mat = pybamm.Matrix(M)
        y = casadi.MX.sym("y", n)

        result = try_repeated_row_matmul(mat, y)
        assert result is None

    def test_sparse_two_rows_identical(self):
        """Test m=2 sparse with identical rows."""

        rng = np.random.default_rng(0)
        n = 100
        row = rng.random(n)
        M = csr_matrix(np.vstack([row, row]))

        mat = pybamm.Matrix(M)
        y = casadi.MX.sym("y", n)

        result = try_repeated_row_matmul(mat, y)
        assert result is not None

        x = rng.random(n)
        f = casadi.Function("f", [y], [result])
        expected = M @ x
        actual = np.array(f(x)).flatten()
        np.testing.assert_allclose(actual, expected, rtol=1e-14)

    def test_sparse_two_rows_different(self):
        """Test m=2 sparse with different rows returns None."""

        rng = np.random.default_rng(0)
        n = 100
        M = csr_matrix(rng.random((2, n)))

        mat = pybamm.Matrix(M)
        y = casadi.MX.sym("y", n)

        result = try_repeated_row_matmul(mat, y)
        assert result is None
