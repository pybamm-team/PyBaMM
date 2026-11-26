#
# Interpolating class
#
from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Sequence
from typing import Any, cast

import casadi
import numpy as np
import numpy.typing as npt

import pybamm


class Interpolant(pybamm.Function):
    """
    Interpolate data in 1D, 2D, or 3D. Interpolation in 3D requires the input data to be
    on a regular grid (as per scipy.interpolate.RegularGridInterpolator).

    Parameters
    ----------
    x : iterable of :class:`numpy.ndarray`
        The data point coordinates. If 1-D, then this is an array(s) of real values. If,
        2D or 3D interpolation, then this is to ba a tuple of 1D arrays (one for each
        dimension) which together define the coordinates of the points.
    y : :class:`numpy.ndarray` or sequence of :class:`pybamm.Symbol`
        The values of the function to interpolate at the data points. In 2D and 3D, this
        should be a matrix of two and three dimensions respectively. For 1D linear
        interpolation, ``y`` may instead be one scalar symbol per data point, such as
        input parameters to fit. On the Rust backend, input parameters and constants
        evaluate fastest. Like a linear table of fixed values, it cannot be
        differentiated symbolically; the CasADi and Rust backends differentiate it
        themselves.
    children : iterable of :class:`pybamm.Symbol`
        Node(s) to use when evaluating the interpolant. Each child corresponds to an
        entry of x
    name : str, optional
        Name of the interpolant. Default is None, in which case the name "interpolating
        function" is given.
    interpolator : str, optional
        Which interpolator to use. Can be "linear", "cubic", or "pchip". Default is
        "linear". For 3D interpolation, only "linear" an "cubic" are currently
        supported.
    extrapolate : bool, optional
        Whether to extrapolate for points that are outside of the parametrisation
        range, or return NaN (following default behaviour from scipy). Default is True.
        Generally, it is best to set this to be False for 3D interpolation due to
        the higher potential for errors in extrapolation. The CasADi and Rust
        conversions ignore this setting.
    """

    __slots__ = (
        "_entries_string",
        "_num_derivatives",
        "dimension",
        "extrapolate",
        "interpolator",
        "x",
        "y",
    )
    # the data arrays are identified through their string form
    _id_excluded_fields = ("x", "y")

    # entries_string is a derived hash cache of x/y, which are emitted by to_json.
    _serialise_derived_params = frozenset({"entries_string"})

    def __init__(
        self,
        x: npt.NDArray[np.float64]
        | list[npt.NDArray[np.float64]]
        | tuple[npt.NDArray[np.float64], ...],
        y: npt.NDArray[Any] | Sequence[pybamm.Symbol | float],
        children: Sequence[pybamm.Symbol] | pybamm.Symbol,
        name: str | None = None,
        interpolator: str | None = "linear",
        extrapolate: bool = True,
        entries_string: str | None = None,
        _num_derivatives: int = 0,
    ):
        from scipy import interpolate

        # Check interpolator is valid
        if interpolator not in ["linear", "cubic", "pchip"]:
            raise ValueError(f"interpolator '{interpolator}' not recognised")

        # Normalise x to a list of arrays
        if not isinstance(x, tuple | list):
            x = [x]

        values = self._symbolic_values(y)
        if values is not None and all(
            value.evaluates_to_constant_number() for value in values
        ):
            # Constant values, as parameter processing may leave, make a fixed table
            y = np.array([float(value.evaluate()) for value in values])
            values = None

        # Perform some checks on the data
        ndim = len(x)
        data: npt.NDArray[Any] | None
        if values is not None:
            data = None
            if ndim != 1 or interpolator != "linear":
                raise NotImplementedError(
                    "y can be symbolic only for 1D linear interpolation"
                )
            if len(values) != x[0].shape[0]:
                raise pybamm.ShapeError(
                    "len(x1) should equal len(y), "
                    f"but x1.shape={x[0].shape} and len(y)={len(values)}"
                )
            if np.any(x[0][:-1] > x[0][1:]):
                raise ValueError("x should be monotonically increasing")
            if any(value.size_for_testing != 1 for value in values):
                raise pybamm.ShapeError("Each symbolic value of y should be a scalar")
        else:
            data = np.asarray(y)
            if ndim == 1:
                x1 = x[0]
                if x1.shape[0] != data.shape[0]:
                    raise ValueError(
                        "len(x1) should equal y=shape[0], "
                        f"but x1.shape={x1.shape} and y.shape={data.shape}"
                    )
                if np.any(x1[:-1] > x1[1:]):
                    raise ValueError("x should be monotonically increasing")
            else:
                if data.ndim != ndim:
                    raise ValueError(
                        f"y should be {ndim}-dimensional if len(x)={ndim}, "
                        f"but y.ndim={data.ndim}"
                    )
                for i, xi in enumerate(x):
                    if xi.shape[0] != data.shape[i]:
                        raise ValueError(
                            f"len(x{i + 1}) should equal y.shape[{i}], "
                            f"but x{i + 1}.shape={xi.shape} and y.shape={data.shape}"
                        )
                if interpolator == "pchip":
                    raise ValueError(
                        "interpolator should be 'linear' or 'cubic' "
                        f"if x is {ndim}-dimensional"
                    )

        # children should be a list not a symbol or a number
        if isinstance(children, pybamm.Symbol | numbers.Number):
            children = [children]
        if len(x) != len(children):
            raise ValueError("len(x) should equal len(children)")
        if data is not None and ndim == 1 and data.ndim == 2 and children[0].size != 1:
            raise ValueError(
                "child should have size 1 if y is two-dimensional and len(x)==1"
            )

        # Create interpolating function
        self.dimension = ndim
        interpolating_function: Any
        if data is None:
            interpolating_function = _LinearOverValues(x[0], extrapolate)
        elif ndim == 1:
            x1 = x[0]
            if interpolator == "linear":
                fill_value: float | str | None = (
                    "extrapolate" if extrapolate else np.nan
                )
                interpolating_function = interpolate.interp1d(
                    x1,
                    data,
                    bounds_error=False,
                    fill_value=fill_value,
                    axis=0,
                )
            elif interpolator == "cubic":
                interpolating_function = interpolate.CubicSpline(
                    x1, data, extrapolate=extrapolate
                )
            elif interpolator == "pchip":
                interpolating_function = interpolate.PchipInterpolator(
                    x1, data, extrapolate=extrapolate
                )
        else:
            fill_value = None if extrapolate else np.nan
            interpolating_function = interpolate.RegularGridInterpolator(
                tuple(x),
                data,
                method=interpolator,
                bounds_error=False,
                fill_value=fill_value,
            )

        # Set name
        if name is None:
            name = "interpolating_function"
        self.x = x
        # Symbolic values are children, after the interpolated children
        self.y = data
        self._entries_string = self._make_entries_string(entries_string)

        # Differentiate the interpolating function if necessary
        self._num_derivatives = _num_derivatives
        for _ in range(_num_derivatives):
            interpolating_function = interpolating_function.derivative()

        super().__init__(interpolating_function, *children, *(values or ()), name=name)

        # Store information as attributes
        self.interpolator = interpolator
        self.extrapolate = extrapolate

    @staticmethod
    def _symbolic_values(y) -> list[pybamm.Symbol] | None:
        """``y`` as one symbol per value when any value is a symbol, else ``None``."""
        if isinstance(y, list | tuple) and any(
            isinstance(value, pybamm.Symbol) for value in y
        ):
            return [pybamm.convert_to_symbol(value) for value in y]
        return None

    @classmethod
    def _from_json(cls, snippet: dict):
        """Create an Interpolant object from JSON data"""

        x1 = []

        if len(snippet["x"]) == 1:
            x1 = [np.array(x) for x in snippet["x"]]

        n_x = len(snippet["x"])
        children = snippet["children"]
        if snippet["y"] is None:
            y, children = list(children[n_x:]), children[:n_x]
        else:
            y = np.array(snippet["y"])

        return cls(
            x1 if x1 else tuple(np.array(x) for x in snippet["x"]),
            y,
            children,
            name=snippet["name"],
            interpolator=snippet["interpolator"],
            # the legacy compact format omits these two; default like its decoder did
            extrapolate=snippet.get("extrapolate", True),
            _num_derivatives=snippet.get("_num_derivatives", 0),
        )

    @property
    def entries_string(self):
        return self._entries_string

    @entries_string.setter
    def entries_string(self, value):
        pybamm.expression_tree.symbol._warn_mutation(
            "entries_string", "Construct a new Interpolant with the desired data."
        )
        object.__setattr__(self, "_entries_string", self._make_entries_string(value))

    def _make_entries_string(self, value: str | None) -> str:
        """The hashable form of the data: ``value`` if given, else computed."""
        # We must include the data in the hash, since different interpolants can be
        # indistinguishable by class, name and domain alone
        if value is not None:
            return value
        entries_string = ""
        for i, x in enumerate(self.x):
            entries_string += "x" + str(i) + "_" + str(x.tobytes())
        if self.y is None:
            # Symbolic values are children, whose ids are part of the identity
            return entries_string
        return entries_string + "y_" + str(self.y.tobytes())

    def create_copy(self, new_children=None, perform_simplifications=True):
        """See :meth:`pybamm.Symbol.new_copy()`."""
        children = self._children_for_copying(new_children)
        if self.y is None:
            n_x = len(self.x)
            return pybamm.Interpolant(
                self.x,
                list(children[n_x:]),
                children[:n_x],
                name=self.name,
                interpolator=self.interpolator,
                extrapolate=self.extrapolate,
            )

        return pybamm.Interpolant(
            self.x,
            self.y,
            children,
            name=self.name,
            interpolator=self.interpolator,
            extrapolate=self.extrapolate,
            entries_string=self.entries_string,
            _num_derivatives=self._num_derivatives,
        )

    def evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict | str | None = None,
    ):
        """See :meth:`pybamm.Symbol.evaluate()`."""
        if self.y is not None:
            return super().evaluate(t, y, y_dot, inputs)
        # Each point reads only the values beside it, so only those are evaluated
        x_child, *value_children = self.children
        x = x_child.evaluate(t, y, y_dot, inputs)
        values: list = [np.nan] * len(value_children)
        for knot in cast(_LinearOverValues, self.function).knots_read(x):
            values[knot] = value_children[knot].evaluate(t, y, y_dot, inputs)
        return self._function_evaluate([x, *values])

    def _function_evaluate(self, evaluated_children):
        children_eval_flat = []
        for child in evaluated_children:
            if isinstance(child, np.ndarray):
                children_eval_flat.append(child.flatten())
            else:
                children_eval_flat.append(child)
        if self.dimension == 1:
            return self.function(*children_eval_flat).flatten()[:, np.newaxis]
        else:
            shapes = set()
            for child in evaluated_children:
                if isinstance(child, float | int):
                    continue
                shapes.add(child.shape)

            if len(shapes) > 1:
                raise ValueError(
                    "All children must have the same shape for N-D interpolation"
                )

            shape = shapes.pop() if shapes else (1,)
            new_evaluated_children = []
            for child in evaluated_children:
                if hasattr(child, "shape") and child.shape == shape:
                    new_evaluated_children.append(child.flatten())
                else:
                    new_evaluated_children.append(np.reshape(child, shape).flatten())

            nans = np.isnan(new_evaluated_children)
            if np.any(nans):
                nan_children = []
                for child, interp_range in zip(
                    new_evaluated_children, self.function.grid, strict=True
                ):
                    nan_children.append(np.ones_like(child) * interp_range.mean())
                nan_eval = self.function(np.transpose(nan_children))
                return np.reshape(nan_eval, shape)
            else:
                res = self.function(np.transpose(new_evaluated_children))
                return np.reshape(res, shape)

    def _to_casadi(self, t, y, y_dot, inputs, casadi_symbols):
        """See :meth:`pybamm.Symbol._to_casadi()`."""
        converted_children = super()._children_to_casadi(
            t, y, y_dot, inputs, casadi_symbols
        )

        if self.interpolator == "linear":
            return self._linear_to_casadi(converted_children)
        elif self.interpolator == "pchip":
            return self._pchip_to_casadi(converted_children)
        elif self.interpolator == "cubic":
            return self._cubic_to_casadi(converted_children)
        else:
            raise NotImplementedError(  # pragma: no cover
                f"Unknown interpolator: {self.interpolator}"
            )

    def _linear_to_casadi(self, converted_children):
        n_x = len(self.x)
        if self.y is None:
            v = casadi.vertcat(*converted_children[n_x:])
        elif self.dimension == 1:
            v = self.y.flatten()
        else:
            v = self.y.ravel(order="F")
        # CasADi's "exact" lookup can pick a neighbouring segment beside a knot
        lookup_modes = ["binary"] * n_x
        result = casadi.MX.interpn_linear(
            self.x, v, converted_children[:n_x], {"lookup_mode": lookup_modes}
        )
        if result.shape[0] == 1 and result.shape[1] > 1:
            result = result.T
        return result

    def _cubic_to_casadi(self, converted_children):
        from scipy import interpolate

        if self.dimension == 1:
            # A cubic differentiated three or more times gives a degree-0
            # (piecewise-constant) spline, which CasADi mis-evaluates at the
            # knots (returns 0), so refuse rather than return wrong values (#5582).
            if self._num_derivatives >= 3:
                raise NotImplementedError(
                    "CasADi cannot evaluate the degree-0 spline produced by "
                    "differentiating a 'cubic' interpolant three or more times."
                )
            bspline = interpolate.make_interp_spline(self.x[0], self.y, k=3)
            # Differentiate the spline to match scipy's evaluate (#5582)
            for _ in range(self._num_derivatives):
                bspline = bspline.derivative()
            c_flat = bspline.c.flatten()
            n_basis = len(bspline.t) - bspline.k - 1
            m = c_flat.size // n_basis
            f = casadi.Function.bspline(
                self.name, [bspline.t], c_flat.tolist(), [bspline.k], m
            )
            return f(converted_children[0])
        elif self.dimension == 2:
            bspline = interpolate.RectBivariateSpline(self.x[0], self.x[1], self.y)
            [tx, ty, c] = bspline.tck
            [kx, ky] = bspline.degrees
            f = casadi.Function.bspline(self.name, [tx, ty], c.tolist(), [kx, ky], 1)
            return f(casadi.hcat(converted_children).T).T
        else:
            LUT = casadi.interpolant("LUT", "bspline", self.x, self.y.ravel(order="F"))
            return LUT(casadi.hcat(converted_children).T).T

    def _pchip_to_casadi(self, converted_children):
        from scipy import interpolate

        x_np = np.asarray(self.x[0], dtype=np.float64)
        y_np = np.asarray(self.y, dtype=np.float64)
        d_np = interpolate.PchipInterpolator(x_np, y_np).derivative()(x_np)

        n = len(x_np) - 1
        h = np.diff(x_np)
        is_vector_valued = y_np.ndim > 1
        y_2d = y_np if is_vector_valued else y_np[:, np.newaxis]
        d_2d = d_np if d_np.ndim > 1 else d_np[:, np.newaxis]
        m = y_2d.shape[1]

        # Precompute Hermite cubic coefficients per interval, pre-divided by h^k.
        # p(dx) = c0 + c1*dx + c2*dx² + c3*dx³,  dx = x - x_lo
        stride = 5
        coeffs = np.empty((n, stride, m))

        y0 = y_2d[:-1]  # (n, m)
        y1 = y_2d[1:]
        inv_h = (1.0 / h)[:, np.newaxis]  # (n, 1) for broadcasting
        hd0 = h[:, np.newaxis] * d_2d[:-1]
        hd1 = h[:, np.newaxis] * d_2d[1:]

        coeffs[:, 0] = y0
        coeffs[:, 1] = hd0 * inv_h
        coeffs[:, 2] = (-3 * y0 - 2 * hd0 + 3 * y1 - hd1) * inv_h**2
        coeffs[:, 3] = (2 * y0 + hd0 - 2 * y1 + hd1) * inv_h**3
        coeffs[:, 4, :] = x_np[:-1, np.newaxis]

        # Honour _num_derivatives (#5582): since dx = x - x_lo, d/dx == d/d(dx),
        # so differentiating just shifts/scales the coeffs (x_lo row untouched).
        # Each row reads the next one up, so this is safe to do in place.
        for _ in range(self._num_derivatives):
            coeffs[:, 0, :] = coeffs[:, 1, :]
            coeffs[:, 1, :] = 2 * coeffs[:, 2, :]
            coeffs[:, 2, :] = 3 * coeffs[:, 3, :]
            coeffs[:, 3, :] = 0.0

        coeffs_flat = casadi.MX(coeffs.reshape(n * stride, m))

        # 1. Single interval index lookup (clamp handles extrapolation)
        x = converted_children[0]
        idx = casadi.low(casadi.MX(x_np), x, {"lookup_mode": "binary"})
        idx = casadi.fmin(casadi.fmax(idx, 0), n - 1)
        base = idx * stride

        # 2. Compute dx = x - x_lo
        dx = x - coeffs_flat[base + 4, 0]

        # 3. Coefficient lookup and Horner evaluation
        c0 = coeffs_flat[base, :]
        c1 = coeffs_flat[base + 1, :]
        c2 = coeffs_flat[base + 2, :]
        c3 = coeffs_flat[base + 3, :]
        result = c0 + (c1 + (c2 + c3 * dx) * dx) * dx

        if is_vector_valued:
            result = result.T
        return result

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: dict
    ) -> pybamm.rust.Expr:
        converted_children = self._children_to_rust(graph, rust_symbols)
        if self.y is None:
            child, *values = converted_children
            return self._rust_table(
                graph.interpolant_1d_linear, self.x[0].tolist(), values, child
            )
        if self.dimension in (2, 3):
            return self._nd_to_rust(graph, converted_children)
        if self.dimension != 1:
            raise NotImplementedError(
                f"Rust conversion is not implemented for {self.dimension}D "
                f"{self.interpolator} interpolation. {self._RUST_FALLBACK_HINT}"
            )
        if self.y.ndim > 2:
            raise NotImplementedError(
                f"Rust conversion of 1D {self.interpolator} interpolation does "
                f"not support y data with more than two dimensions "
                f"(y.ndim={self.y.ndim}). {self._RUST_FALLBACK_HINT}"
            )
        (child,) = converted_children
        if self.interpolator == "linear":
            tables = self._linear_tables_to_rust(graph, child)
        else:
            tables = self._spline_tables_to_rust(graph, child)
        # Vector-valued y (n, m): one table per column, in evaluate()'s order
        return graph.concat(tables) if self.y.ndim == 2 else tables[0]

    def _linear_tables_to_rust(
        self, graph: pybamm.rust.ExprGraph, child: pybamm.rust.Expr
    ) -> list[pybamm.rust.Expr]:
        """Allocate one 1D linear table per column of ``y``."""
        breakpoints = self.x[0].tolist()
        values = np.asarray(self.y, dtype=float)
        values = values.reshape(values.shape[0], -1)
        return [
            self._rust_table(
                graph.interpolant_1d_linear,
                breakpoints,
                values[:, column].tolist(),
                child,
            )
            for column in range(values.shape[1])
        ]

    def _spline_tables_to_rust(
        self, graph: pybamm.rust.ExprGraph, child: pybamm.rust.Expr
    ) -> list[pybamm.rust.Expr]:
        """Allocate one 1D cubic table per column of ``y``, from the piecewise
        polynomial :meth:`evaluate` uses."""
        from scipy import interpolate

        polynomial = cast(interpolate.PPoly, self.function)
        # Indexed (degree - power, segment, column); scalar y gains a column axis
        coefficients = polynomial.c.reshape(
            polynomial.c.shape[0], polynomial.c.shape[1], -1
        )
        degree = coefficients.shape[0] - 1
        if degree > 3:
            raise pybamm.ModelError(
                f"Rust conversion cannot represent interpolant '{self.name}': "
                f"its {self.interpolator} spline has degree {degree}, above 3. "
                f"{self._RUST_FALLBACK_HINT}"
            )
        breakpoints = polynomial.x.tolist()
        tables = []
        for column in range(coefficients.shape[2]):
            # Ascending powers [c0, c1, c2, c3] per segment, zero-padded to a cubic
            powers = np.zeros((coefficients.shape[1], 4))
            powers[:, : degree + 1] = coefficients[::-1, :, column].T
            tables.append(
                self._rust_table(
                    graph.interpolant_1d_cubic,
                    breakpoints,
                    powers.ravel().tolist(),
                    child,
                )
            )
        return tables

    def _nd_to_rust(
        self, graph: pybamm.rust.ExprGraph, children: list[pybamm.rust.Expr]
    ) -> pybamm.rust.Expr:
        """Allocate one 2D or 3D table over every child."""
        # The constructor rejects ND pchip, so this is linear or cubic
        breakpoints = [np.asarray(xi, dtype=float).tolist() for xi in self.x]
        if self.interpolator == "linear":
            order, coefficients = self._nd_linear_coeffs()
        else:
            order, coefficients = self._nd_cubic_coeffs()
        return self._rust_table(
            graph.interpolant_nd, breakpoints, coefficients.tolist(), order, children
        )

    def _rust_table(self, build, *args):
        """Build a Rust interpolant table, raising one Rust refuses as a ModelError."""
        from pybamm.rust import InvalidInputError

        try:
            return build(*args)
        except InvalidInputError as error:
            raise pybamm.ModelError(
                f"Rust conversion cannot represent interpolant '{self.name}': "
                f"{error}. {self._RUST_FALLBACK_HINT}"
            ) from error

    def _nd_tensor_layout(self, coeff):
        """Flatten to the Rust layout: cell-major, then within-cell powers ascending.

        Axis 0 varies slowest in both the cell and the power index.
        """
        ndim = self.dimension
        seg_axes = tuple(2 * a + 1 for a in range(ndim))
        pow_axes = tuple(2 * a for a in range(ndim))
        return np.ascontiguousarray(np.transpose(coeff, seg_axes + pow_axes)).ravel()

    def _nd_linear_coeffs(self):
        """Per-cell multilinear coefficients, matching linear RGI exactly."""
        coeff = np.asarray(self.y, dtype=float)
        for a in range(self.dimension):
            pos = 2 * a  # raw data axis a position after processing axes < a
            coeff = np.moveaxis(coeff, pos, 0)
            h = np.diff(self.x[a]).reshape((-1,) + (1,) * (coeff.ndim - 1))
            coeff = np.stack([coeff[:-1], np.diff(coeff, axis=0) / h])
            coeff = np.moveaxis(coeff, (0, 1), (pos, pos + 1))
        return 2, self._nd_tensor_layout(coeff)

    def _nd_cubic_coeffs(self):
        """Per-cell ND cubic power coefficients matching ``self.function``.

        scipy >= 1.13 fits RGI cubic approximately, so Taylor-extract via ``nu=``
        rather than refit; older scipy is reproduced by sequential CubicSplines.
        """
        ndim = self.dimension
        mesh = np.meshgrid(*(np.asarray(xi)[:-1] for xi in self.x), indexing="ij")
        corners = np.column_stack([m.ravel() for m in mesh])
        try:
            self.function(corners[:1], nu=(0,) * ndim)
            has_nu = True
        except TypeError:  # scipy < 1.13
            has_nu = False
        if has_nu:
            coeffs = np.empty((corners.shape[0],) + (4,) * ndim)
            for nu in itertools.product(range(4), repeat=ndim):
                scale = math.prod(math.factorial(v) for v in nu)
                coeffs[(slice(None), *nu)] = self.function(corners, nu=nu) / scale
            return 4, coeffs.ravel()
        from scipy import interpolate

        coeff = np.asarray(self.y, dtype=float)
        for a in range(ndim):
            pos = 2 * a
            coeff = np.moveaxis(coeff, pos, 0)
            coeff = interpolate.CubicSpline(self.x[a], coeff, axis=0).c[::-1]
            coeff = np.moveaxis(coeff, (0, 1), (pos, pos + 1))
        return 4, self._nd_tensor_layout(coeff)

    def _function_diff(self, children: Sequence[pybamm.Symbol], idx: float):
        """
        Derivative with respect to child number 'idx'.
        See :meth:`pybamm.Symbol._diff()`.
        """
        if self.y is None:
            raise NotImplementedError(
                f"Interpolant '{self.name}' has symbolic y, so cannot be "
                "differentiated symbolically"
            )
        if len(children) > 1:
            raise NotImplementedError(
                "differentiation not implemented for functions with more than one child"
            )
        else:
            # keep using "derivative" as derivative
            return Interpolant(
                self.x,
                self.y,
                children,
                name=self.name,
                interpolator=self.interpolator,
                extrapolate=self.extrapolate,
                _num_derivatives=self._num_derivatives + 1,
            )

    def to_json(self):
        """
        Method to serialise an Interpolant object into JSON.
        """

        json_dict = {
            "name": self.name,
            "x": [x_item.tolist() for x_item in self.x],
            "y": None if self.y is None else self.y.tolist(),
            "interpolator": self.interpolator,
            "extrapolate": self.extrapolate,
            "_num_derivatives": self._num_derivatives,
        }

        return json_dict


class _LinearOverValues:
    """
    1D linear interpolation over fixed knots, of values given at each call.

    Parameters
    ----------
    knots : :class:`numpy.ndarray`
        The data point coordinates, non-decreasing.
    extrapolate : bool
        Whether to extend the boundary segments past the knots, or return NaN.
    """

    def __init__(self, knots: npt.NDArray[np.float64], extrapolate: bool):
        self.knots = knots
        self.fill_value: float | str = "extrapolate" if extrapolate else np.nan

    def knots_read(self, x) -> npt.NDArray[np.intp]:
        """The knots whose values interpolating at ``x`` reads, by either linear path."""
        x = np.ravel(x)
        last = len(self.knots) - 1
        # With extrapolation, interp1d reads the segment a left `searchsorted` ends
        hi = np.clip(np.searchsorted(self.knots, x), 1, last)
        # Without, np.interp reads from the last knot at or below x
        lo = np.clip(np.searchsorted(self.knots, x, side="right") - 1, 0, last - 1)
        return np.unique(np.concatenate([hi - 1, hi, lo, lo + 1]))

    def __call__(self, x, *values):
        from scipy import interpolate

        ordinates = np.array(
            [np.asarray(value, dtype=float).item() for value in values]
        )
        interpolating_function = interpolate.interp1d(
            self.knots, ordinates, bounds_error=False, fill_value=self.fill_value
        )
        return interpolating_function(x)
