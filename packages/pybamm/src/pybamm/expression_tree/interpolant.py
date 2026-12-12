#
# Interpolating class
#
from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ParamSpec, Self

import casadi
import numpy as np
import numpy.typing as npt

import pybamm

if TYPE_CHECKING:  # pragma: no cover
    from scipy.interpolate import PPoly

    from pybamm.type_definitions import ChildValue, RustSymbols, SympyExpression

# The arguments a Rust table builder takes
_BuildArguments = ParamSpec("_BuildArguments")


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
    y : :class:`numpy.ndarray` or :class:`pybamm.Symbol`
        The values of the function to interpolate at the data points. In 2D and 3D, this
        should be a matrix of two and three dimensions respectively. For 1D linear
        interpolation, ``y`` may instead be a symbol with one value per data point,
        such as ``pybamm.numpy_concatenation(*values)`` of input parameters to fit.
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
        the higher potential for errors in extrapolation. The CasADi, Rust and
        DiffSL conversions ignore this setting.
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
    x: list[npt.NDArray[np.float64]] | tuple[npt.NDArray[np.float64], ...]
    # None when y is symbolic, which only 1D linear interpolation allows
    y: npt.NDArray[Any] | None
    dimension: int
    extrapolate: bool
    interpolator: str
    # the data arrays are identified through their string form
    _id_excluded_fields = ("x", "y")

    # entries_string is a derived hash cache of x/y, which are emitted by to_json.
    _serialise_derived_params = frozenset({"entries_string"})

    def __init__(
        self,
        x: npt.NDArray[np.float64]
        | list[npt.NDArray[np.float64]]
        | tuple[npt.NDArray[np.float64], ...],
        y: npt.NDArray[Any] | pybamm.Symbol,
        children: Sequence[pybamm.Symbol] | pybamm.Symbol,
        name: str | None = None,
        interpolator: str | None = "linear",
        extrapolate: bool = True,
        entries_string: str | None = None,
        _num_derivatives: int = 0,
    ) -> None:
        from scipy import interpolate

        # Check interpolator is valid
        if interpolator not in ["linear", "cubic", "pchip"]:
            raise ValueError(f"interpolator '{interpolator}' not recognised")

        # Normalise x to a list of arrays
        if not isinstance(x, (tuple, list)):
            x = [x]

        if isinstance(y, (tuple, list)) and any(
            isinstance(value, pybamm.Symbol) for value in y
        ):
            raise TypeError(
                "y should be one symbol, not a sequence of them: join them with "
                "pybamm.numpy_concatenation"
            )

        # Perform some checks on the data
        ndim = len(x)
        values: pybamm.Symbol | None = None
        data: npt.NDArray[Any] | None
        if isinstance(y, pybamm.Symbol):
            if ndim != 1 or interpolator != "linear":
                raise NotImplementedError(
                    "y can be symbolic only for 1D linear interpolation"
                )
            if x[0].shape[0] < 2:
                raise pybamm.ShapeError(
                    f"x1 should have at least 2 points, but x1.shape={x[0].shape}"
                )
            if y.shape_for_testing != (x[0].shape[0], 1):
                raise pybamm.ShapeError(
                    "y should be a column with one value per x1, "
                    f"but x1.shape={x[0].shape} and y.shape={y.shape_for_testing}"
                )
            if np.any(x[0][:-1] > x[0][1:]):
                raise ValueError("x should be monotonically increasing")
            if y.is_constant():
                # A constant y, as parameter processing may leave, makes a fixed table
                data = np.asarray(y.evaluate(), dtype=float).ravel()
            else:
                values, data = y, None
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
                interpolating_function = self._linear_polynomial(x1, data, extrapolate)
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
        # None for a symbolic y, which is the last child, after the interpolated ones
        self.y = data
        self._entries_string = self._make_entries_string(entries_string)

        # Differentiate the interpolating function if necessary
        if _num_derivatives > 0 and len(x) > 1:
            raise NotImplementedError(
                "differentiation not implemented for N-D interpolants"
            )
        self._num_derivatives = _num_derivatives
        for _ in range(_num_derivatives):
            if not isinstance(interpolating_function, interpolate.PPoly):
                # A symbolic y's table, unlike a piecewise polynomial, has no derivative
                raise AttributeError(
                    f"'{type(interpolating_function).__name__}' object has no "
                    "attribute 'derivative'"
                )
            interpolating_function = interpolating_function.derivative()

        if values is not None:
            children = [*children, values]
        super().__init__(interpolating_function, *children, name=name)

        # Store information as attributes
        self.interpolator = interpolator
        self.extrapolate = extrapolate

    @staticmethod
    def _linear_polynomial(
        x: npt.NDArray[np.float64], y: npt.NDArray[Any], extrapolate: bool
    ) -> PPoly:
        """A 1D linear interpolant as a degree-1 piecewise polynomial.

        Unlike ``interp1d``, it can be differentiated. A repeated x is a step whose
        zero-width segment is dropped, so the later value is taken at it, as in
        CasADi. A step at an end holds its outer value outside the data, and data
        at a single x is a constant.
        """
        from scipy import interpolate

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        dx = np.diff(x)
        keep = dx > 0
        if not keep.any():
            constant = np.stack([np.zeros_like(y[-1:]), y[-1:]])
            breakpoints = np.append(x[-1], np.nextafter(x[-1], np.inf))
            return interpolate.PPoly(constant, breakpoints, extrapolate)
        slopes = np.diff(y, axis=0)[keep] / dx[keep].reshape(
            (-1,) + (1,) * (y.ndim - 1)
        )
        coefficients = np.stack([slopes, y[:-1][keep]])
        breakpoints = np.append(x[:-1][keep], x[-1])
        # An end step is a constant segment one ulp wide: PPoly and the backends
        # need strictly increasing breakpoints
        zero = np.zeros_like(y[:1])
        if not keep[0]:
            start = np.stack([zero, y[:1]])
            coefficients = np.concatenate([start, coefficients], axis=1)
            breakpoints = np.insert(breakpoints, 0, np.nextafter(x[0], -np.inf))
        if not keep[-1]:
            end = np.stack([zero, y[-1:]])
            coefficients = np.concatenate([coefficients, end], axis=1)
            breakpoints = np.append(breakpoints, np.nextafter(x[-1], np.inf))
        return interpolate.PPoly(coefficients, breakpoints, extrapolate)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """Create an Interpolant object from JSON data"""

        x1: list[npt.NDArray[Any]] = []

        if len(snippet["x"]) == 1:
            x1 = [np.array(x) for x in snippet["x"]]

        n_x = len(snippet["x"])
        children = snippet["children"]
        if snippet["y"] is None:
            y, children = children[n_x], children[:n_x]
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
    def entries_string(self) -> str:
        return self._entries_string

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
            # A symbolic y is a child, whose id is part of the identity
            return entries_string
        return entries_string + "y_" + str(self.y.tobytes())

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.create_copy()`."""
        children = self._children_for_copying(new_children)
        if self.y is None:
            n_x = len(self.x)
            return pybamm.Interpolant(
                self.x,
                children[n_x],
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
        inputs: dict[str, Any] | str | None = None,
    ) -> ChildValue:
        """See :meth:`pybamm.Symbol.evaluate()`."""
        if self.y is not None:
            return super().evaluate(t, y, y_dot, inputs)
        x_child, y_child = self.children
        x = x_child.evaluate(t, y, y_dot, inputs)
        function = self._values_function()
        if not (
            isinstance(y_child, pybamm.NumpyConcatenation)
            and len(y_child.children) == len(function.knots)
        ):
            return self._function_evaluate([x, y_child.evaluate(t, y, y_dot, inputs)])
        # One child per value: each point reads only the values beside it
        values = np.full(len(function.knots), np.nan)
        for knot in function.knots_read(x):
            value = y_child.children[knot].evaluate(t, y, y_dot, inputs)
            values[knot] = np.asarray(value, dtype=float).item()
        return self._function_evaluate([x, values])

    def _values_function(self) -> _LinearOverValues:
        """The table of values a symbolic y is evaluated through."""
        function = self.function
        if not isinstance(function, _LinearOverValues):
            raise pybamm.ModelError(f"Interpolant '{self.name}' has no values table")
        return function

    def _function_evaluate(
        self, evaluated_children: list[ChildValue]
    ) -> npt.NDArray[Any]:
        children_eval_flat: list[ChildValue] = []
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
                if isinstance(child, np.ndarray) and child.shape == shape:
                    new_evaluated_children.append(child.flatten())
                else:
                    new_evaluated_children.append(np.reshape(child, shape).flatten())

            nans = np.isnan(new_evaluated_children)
            if np.any(nans):
                nan_children = []
                for child, interp_range in zip(
                    new_evaluated_children, self.x, strict=True
                ):
                    nan_children.append(np.ones_like(child) * interp_range.mean())
                nan_eval = self.function(np.transpose(nan_children))
                return np.reshape(nan_eval, shape)
            else:
                res = self.function(np.transpose(new_evaluated_children))
                return np.reshape(res, shape)

    def _sympy_operator(self, *children: SympyExpression) -> SympyExpression:
        """Apply appropriate SymPy operators."""
        import sympy

        # An interpolant has no closed form, so keep it as an opaque function
        return sympy.Function(self.name)(*children)

    def _to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[pybamm.Symbol, casadi.MX],
    ) -> casadi.MX:
        """See :meth:`pybamm.Symbol._to_casadi()`."""
        converted_children = super()._children_to_casadi(
            t, y, y_dot, inputs, casadi_symbols
        )

        if self.y is None:
            return self._linear_to_casadi(converted_children)
        elif self.dimension == 1:
            return self._piecewise_polynomial_to_casadi(self.y, converted_children[0])
        elif self.interpolator == "linear":
            return self._linear_to_casadi(converted_children)
        else:
            return self._nd_cubic_to_casadi(converted_children)

    def _linear_to_casadi(self, converted_children: list[casadi.MX]) -> casadi.MX:
        n_x = len(self.x)
        x = self.x
        v = converted_children[n_x] if self.y is None else self.y.ravel(order="F")
        if n_x == 1:
            # Steps at the ends hold their outer value, as in _linear_polynomial
            knots = x[0]
            child = converted_children[0]
            if knots[0] == knots[-1]:
                return v[-1] * casadi.MX.ones(child.shape)
            start = np.searchsorted(knots, knots[0], side="right") - 1
            stop = np.searchsorted(knots, knots[-1])
            result = casadi.MX.interpn_linear(
                [knots[start : stop + 1]],
                v[start : stop + 1],
                [child],
                {"lookup_mode": ["binary"]},
            )
            if start > 0:
                result = casadi.if_else(child < knots[0], v[0], result)
            if stop < len(knots) - 1:
                result = casadi.if_else(child >= knots[-1], v[-1], result)
            return result
        # CasADi's "exact" lookup can pick a neighbouring segment beside a knot
        lookup_modes = ["binary"] * n_x
        return casadi.MX.interpn_linear(
            x, v, converted_children[:n_x], {"lookup_mode": lookup_modes}
        )

    def _nd_cubic_to_casadi(self, converted_children: list[casadi.MX]) -> casadi.MX:
        """The per-cell tensor-product cubic that :meth:`evaluate` uses.

        Built from the same coefficients as the Rust conversion rather than a CasADi
        b-spline, which fits a different spline and returns 0 outside the knots.
        The edge cells continue outside the data.
        """
        order, flat_coefficients = self._nd_cubic_coeffs()
        n_segments = [len(xi) - 1 for xi in self.x]
        # One row per cell (axis 0 slowest), one column per power combination
        coefficients = flat_coefficients.reshape(
            math.prod(n_segments), order**self.dimension
        )
        row = casadi.MX(0)
        monomials = casadi.MX(1)
        for xi, segments, child in zip(
            self.x, n_segments, converted_children, strict=True
        ):
            idx, start = _segment_lookup(np.asarray(xi, dtype=np.float64), child)
            row = row * segments + idx
            dx = child - start
            powers = [casadi.MX.ones(dx.shape)]
            for _ in range(order - 1):
                powers.append(powers[-1] * dx)
            # Row-wise Kronecker product, so this axis's power varies fastest
            monomials = casadi.horzcat(
                *[
                    monomials[:, i] * power
                    for i in range(monomials.shape[1])
                    for power in powers
                ]
            )
        return casadi.sum2(_table_rows(coefficients, row) * monomials)

    def _piecewise_polynomial_to_casadi(
        self, data: npt.NDArray[Any], child: casadi.MX
    ) -> casadi.MX:
        """The (differentiated) 1D piecewise polynomial that :meth:`evaluate` uses.

        Built from a segment lookup and Horner evaluation rather than a CasADi
        b-spline, which returns 0 outside the knots and mis-evaluates a degree-0
        spline at them (#5582). The end segments continue outside the data.
        """
        from scipy import interpolate

        polynomial = self.function
        if not isinstance(polynomial, interpolate.PPoly):
            # only the piecewise polynomials are lowered by segment lookup
            raise pybamm.ModelError(f"Interpolant '{self.name}' is not a spline")
        breakpoints = np.asarray(polynomial.x, dtype=np.float64)
        # Indexed (degree - power, segment, column); scalar y gains a column axis
        coefficients = polynomial.c.reshape(
            polynomial.c.shape[0], polynomial.c.shape[1], -1
        )
        if len(coefficients) == 1:
            # A zero slope keeps a structural dependence on the child, which the
            # segment lookup alone lacks (the observer reads its Jacobian sparsity)
            coefficients = np.concatenate([np.zeros_like(coefficients), coefficients])
        idx, start = _segment_lookup(breakpoints, child)
        dx = child - start
        # One row per segment: each power's coefficients, highest power first
        degree, segments, columns = coefficients.shape
        rows = _table_rows(coefficients.transpose(1, 0, 2).reshape(segments, -1), idx)
        result = rows[:, :columns]
        for power in range(1, degree):
            result = result * dx + rows[:, power * columns : (power + 1) * columns]
        if data.ndim > 1:
            result = result.T
        return result

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        converted_children = self._children_to_rust(graph, rust_symbols)
        if self.y is None:
            child, values = converted_children
            return self._rust_table(
                graph.interpolant_1d_linear, self.x[0], values, child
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
        tables = self._spline_tables_to_rust(graph, child)
        # Vector-valued y (n, m): one table per column, in evaluate()'s order
        return graph.concat(tables) if self.y.ndim == 2 else tables[0]

    def _spline_tables_to_rust(
        self, graph: pybamm.rust.ExprGraph, child: pybamm.rust.Expr
    ) -> list[pybamm.rust.Expr]:
        """Allocate one 1D cubic table per column of ``y``, from the (linear or
        spline) piecewise polynomial :meth:`evaluate` uses."""
        from scipy import interpolate

        polynomial = self.function
        if not isinstance(polynomial, interpolate.PPoly):
            # only the piecewise polynomials are lowered as spline tables
            raise pybamm.ModelError(f"Interpolant '{self.name}' is not a spline")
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
        breakpoints = polynomial.x
        tables = []
        for column in range(coefficients.shape[2]):
            # Ascending powers [c0, c1, c2, c3] per segment, zero-padded to a cubic
            powers = np.zeros((coefficients.shape[1], 4))
            powers[:, : degree + 1] = coefficients[::-1, :, column].T
            tables.append(
                self._rust_table(
                    graph.interpolant_1d_cubic,
                    breakpoints,
                    powers.ravel(),
                    child,
                )
            )
        return tables

    def _nd_to_rust(
        self, graph: pybamm.rust.ExprGraph, children: list[pybamm.rust.Expr]
    ) -> pybamm.rust.Expr:
        """Allocate one 2D or 3D table over every child."""
        # The constructor rejects ND pchip, so this is linear or cubic
        breakpoints = list(self.x)
        if self.interpolator == "linear":
            order, coefficients = self._nd_linear_coeffs()
        else:
            order, coefficients = self._nd_cubic_coeffs()
        return self._rust_table(
            graph.interpolant_nd, breakpoints, coefficients, order, children
        )

    def _rust_table(
        self,
        build: Callable[_BuildArguments, pybamm.rust.Expr],
        *args: _BuildArguments.args,
        **kwargs: _BuildArguments.kwargs,
    ) -> pybamm.rust.Expr:
        """Build a Rust interpolant table, raising one Rust refuses as a ModelError."""
        from pybamm.rust import InvalidInputError

        try:
            return build(*args, **kwargs)
        except InvalidInputError as error:
            raise pybamm.ModelError(
                f"Rust conversion cannot represent interpolant '{self.name}': "
                f"{error}. {self._RUST_FALLBACK_HINT}"
            ) from error

    def _nd_tensor_layout(self, coeff: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Flatten to the Rust layout: cell-major, then within-cell powers ascending.

        Axis 0 varies slowest in both the cell and the power index.
        """
        ndim = self.dimension
        seg_axes = tuple(2 * a + 1 for a in range(ndim))
        pow_axes = tuple(2 * a for a in range(ndim))
        return np.ascontiguousarray(np.transpose(coeff, seg_axes + pow_axes)).ravel()

    def _nd_linear_coeffs(self) -> tuple[int, npt.NDArray[Any]]:
        """Per-cell multilinear coefficients, matching linear RGI exactly."""
        coeff = np.asarray(self.y, dtype=float)
        for a in range(self.dimension):
            pos = 2 * a  # raw data axis a position after processing axes < a
            coeff = np.moveaxis(coeff, pos, 0)
            h = np.diff(self.x[a]).reshape((-1,) + (1,) * (coeff.ndim - 1))
            coeff = np.stack([coeff[:-1], np.diff(coeff, axis=0) / h])
            coeff = np.moveaxis(coeff, (0, 1), (pos, pos + 1))
        return 2, self._nd_tensor_layout(coeff)

    def _nd_cubic_coeffs(self) -> tuple[int, npt.NDArray[Any]]:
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

    def _function_diff(
        self, children: Sequence[pybamm.Symbol], idx: float
    ) -> pybamm.Symbol:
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

    def to_json(self) -> dict[str, Any]:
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

    def __init__(self, knots: npt.NDArray[np.float64], extrapolate: bool) -> None:
        self.knots = knots
        self.extrapolate = extrapolate

    def knots_read(self, x: ChildValue) -> npt.NDArray[np.intp]:
        """Indices of the knots read to interpolate at ``x``, extrapolating or not."""
        x = np.ravel(x)
        last = len(self.knots) - 1
        # With extrapolation, interp1d reads the segment ending at a left `searchsorted`
        hi = np.clip(np.searchsorted(self.knots, x), 1, last)
        # Without, np.interp reads from the last knot at or below x
        lo = np.clip(np.searchsorted(self.knots, x, side="right") - 1, 0, last - 1)
        return np.unique(np.concatenate([hi - 1, hi, lo, lo + 1]))

    def __call__(
        self, x: float | npt.NDArray[Any], values: float | npt.NDArray[Any]
    ) -> npt.NDArray[Any]:
        # The same polynomial as fixed data, so steps behave alike
        values = np.asarray(values, dtype=np.float64).ravel()
        return Interpolant._linear_polynomial(self.knots, values, self.extrapolate)(x)


def _table_rows(table: npt.NDArray[np.float64], index: casadi.MX) -> casadi.MX:
    """The rows of ``table`` at the integer entries of the column ``index``.

    A degree-0 core B-spline holds the table in its node: CasADi copies an ``MX``
    constant in full on every call, and its interpolant plugins may not load in
    the solver's own CasADi.
    """
    table = np.asarray(table, dtype=np.float64).reshape(len(table), -1)
    cell = casadi.MX.sym("cell")
    # Evaluated mid-cell: a degree-0 B-spline can misread a point on a knot
    rows = casadi.bspline(
        cell,
        casadi.DM(table.ravel()),
        [list(np.arange(len(table) + 1, dtype=np.float64))],
        [0],
        table.shape[1],
        {},
    )
    lookup = casadi.Function("rows", [cell], [rows])
    return lookup.map(index.shape[0])(index.T + 0.5).T


def _segment_lookup(
    breakpoints: npt.NDArray[np.float64], child: casadi.MX
) -> tuple[casadi.MX, casadi.MX]:
    """The segment of strictly increasing ``breakpoints`` holding each entry of the
    column ``child`` (the later one at a knot, the end ones outside), and its start.
    """
    point = casadi.MX.sym("point")
    # A degree-1 B-spline of the knot indices is exact at the knots, but 0 outside
    inside = casadi.fmin(casadi.fmax(point, breakpoints[0]), breakpoints[-1])
    knots = np.concatenate([breakpoints[:1], breakpoints, breakpoints[-1:]])
    position = casadi.bspline(
        inside,
        casadi.DM(np.arange(len(breakpoints), dtype=np.float64)),
        [list(knots)],
        [1],
        1,
        {},
    )
    lookup = casadi.Function("position", [point], [position])
    last = len(breakpoints) - 2
    idx = casadi.floor(lookup.map(child.shape[0])(child.T).T)
    idx = casadi.fmin(casadi.fmax(idx, 0), last)
    # Rounding in the position can land an x within ulps of a knot one segment off
    bounds = _table_rows(np.column_stack([breakpoints[:-1], breakpoints[1:]]), idx)
    idx = idx - (child < bounds[:, 0]) * (idx > 0)
    idx = idx + (child >= bounds[:, 1]) * (idx < last)
    return idx, _table_rows(breakpoints[:-1], idx)
