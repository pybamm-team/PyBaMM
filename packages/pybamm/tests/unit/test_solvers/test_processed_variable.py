import pickle

import casadi
import numpy as np
import pytest
from scipy.interpolate import CubicHermiteSpline

import pybamm
import tests

_hermite_args = [True, False]


def to_casadi(var_pybamm, y, inputs=None):
    t_MX = casadi.MX.sym("t")
    y_MX = casadi.MX.sym("y", y.shape[0])

    inputs_MX_dict = {}
    inputs = inputs or {}
    for key, value in inputs.items():
        inputs_MX_dict[key] = casadi.MX.sym("input", value.shape[0])

    inputs_MX = casadi.vertcat(*[p for p in inputs_MX_dict.values()])

    var_sym = var_pybamm.to_casadi(t_MX, y_MX, inputs=inputs_MX_dict)

    var_casadi = casadi.Function("variable", [t_MX, y_MX, inputs_MX], [var_sym])
    return var_casadi


class TestProcessedVariable:
    @staticmethod
    def _get_yps(y, hermite_interp, values=1):
        if hermite_interp:
            yp_sol = values * np.ones_like(y)
        else:
            yp_sol = None
        return yp_sol

    @staticmethod
    def _sol_default(t_sol, y_sol, yp_sol=None, model=None, inputs=None):
        if inputs is None:
            inputs = {}
        if model is None:
            model = tests.get_base_model_with_battery_geometry()
        return pybamm.Solution(
            t_sol,
            y_sol,
            model,
            inputs,
            all_yps=yp_sol,
        )

    def _process_and_check_2D_variable(
        self,
        var,
        first_spatial_var,
        second_spatial_var,
        disc=None,
        geometry_options=None,
        hermite_interp=False,
    ):
        # first_spatial_var should be on the "smaller" domain, i.e "r" for an "r-x" variable
        if geometry_options is None:
            geometry_options = {}
        if disc is None:
            disc = tests.get_discretisation_for_testing()
        disc.set_variable_slices([var])

        first_sol = disc.process_symbol(first_spatial_var).entries[:, 0]
        second_sol = disc.process_symbol(second_spatial_var).entries[:, 0]

        # Keep only the first iteration of entries
        first_sol = first_sol[: len(first_sol) // len(second_sol)]
        var_sol = disc.process_symbol(var)
        t_sol = np.linspace(0, 1)
        y_sol = 5 * t_sol * np.ones(len(second_sol) * len(first_sol))[:, np.newaxis]
        yp_sol = self._get_yps(y_sol, hermite_interp, values=5)

        var_casadi = to_casadi(var_sol, y_sol)
        model = tests.get_base_model_with_battery_geometry(**geometry_options)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )
        np.testing.assert_array_equal(
            processed_var.entries,
            np.reshape(y_sol, [len(first_sol), len(second_sol), len(t_sol)]),
        )

        return y_sol, first_sol, second_sol, t_sol, yp_sol

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_0D(self, hermite_interp):
        # without space
        t = pybamm.t
        y = pybamm.StateVector(slice(0, 1))
        var = t * y
        model = pybamm.BaseModel()
        t_sol = np.linspace(0, 1)
        y_sol = np.array([np.linspace(0, 5)])
        yp_sol = self._get_yps(y_sol, hermite_interp)
        var_casadi = to_casadi(var, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )
        np.testing.assert_array_equal(processed_var.entries, t_sol * y_sol[0])

        # scalar value
        var = y
        t_sol = np.array([0])
        y_sol = np.array([1])[:, np.newaxis]
        yp_sol = np.array([1])[:, np.newaxis]
        sol = self._sol_default(t_sol, y_sol, yp_sol, model)
        var_casadi = to_casadi(var, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [var_casadi],
            sol,
        )
        np.testing.assert_array_equal(processed_var.entries, y_sol[0])

        # check that repeated calls return the same data
        data1 = processed_var.data

        assert processed_var.entries_raw_initialized

        data2 = processed_var.data

        np.testing.assert_array_equal(data1, data2)

        data_t1 = processed_var(sol.t)

        data_t2 = processed_var(sol.t)

        np.testing.assert_array_equal(data_t1, data_t2)

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_0D_at_solution_times(self, hermite_interp):
        y = pybamm.StateVector(slice(0, 1))
        var = pybamm.t * y
        t_sol = np.linspace(0, 1, 7)
        y_sol = np.array([np.linspace(0, 5, 7)])
        yp_sol = self._get_yps(y_sol, hermite_interp)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [to_casadi(var, y_sol)],
            self._sol_default(t_sol, y_sol, yp_sol),
        )

        for t in [None, t_sol, list(t_sol)]:
            data = processed_var(t)
            np.testing.assert_array_equal(data, processed_var.entries)
            assert data is not processed_var.entries

        # A spatial coordinate is rejected for a 0D variable
        with pytest.raises(ValueError, match=r"Cannot interpolate in \['x'\]"):
            processed_var(t_sol, x=0.5)

    def _build_0D_var(self, t_sol=None):
        # No Hermite data, and entries are 5 * t, so linear interpolation is exact
        if t_sol is None:
            t_sol = np.linspace(0, 1)
        y_sol = 5 * t_sol[np.newaxis, :]
        var = pybamm.StateVector(slice(0, 1))
        return pybamm.process_variable(
            "test",
            [var],
            [to_casadi(var, y_sol)],
            self._sol_default(t_sol, y_sol, model=pybamm.BaseModel()),
        )

    @pytest.mark.parametrize(
        ("t_query", "shape"),
        [
            (0.5, ()),
            (np.float64(0.5), ()),
            (np.array(0.5), ()),
            ([0.9, 0.3], (2,)),
            (np.array([0.9, 0.3, 0.6]), (3,)),
            (np.array([0.0, 0.5, 1.0, 2.0]), (4,)),
            (np.array([0.5, 2.0, 0.25]), (3,)),
        ],
    )
    def test_0D_call_interpolates_in_time(self, t_query, shape):
        processed_var = self._build_0D_var()
        values = processed_var(t_query)

        assert isinstance(values, np.ndarray)
        assert values.shape == shape
        t_array = np.asarray(t_query)
        in_range = (t_array >= 0) & (t_array <= 1)
        np.testing.assert_allclose(values[in_range], 5 * t_array[in_range])
        np.testing.assert_array_equal(
            values,
            np.interp(
                t_query,
                processed_var.t_pts,
                processed_var.entries,
                left=np.nan,
                right=np.nan,
            ),
        )
        # out-of-range queries take the fill value
        assert np.isnan(values[~in_range]).all()

    def test_0D_call_checks_its_time_grid_once(self):
        processed_var = self._build_0D_var()
        processed_var(0.25)
        grid = processed_var._grid_raw
        checked = grid._increasing["t"]
        processed_var([0.5, 0.75])
        assert processed_var._grid_raw is grid
        assert grid._increasing["t"] is checked

    def test_pickling_leaves_out_the_grid(self):
        processed_var = self._build_0D_var()
        expected = processed_var([0.25, 0.5])
        assert "_grid_raw" in vars(processed_var)
        pickled = pickle.dumps(processed_var)
        assert b"RectilinearGrid" not in pickled
        restored = pickle.loads(pickled)
        assert "_grid_raw" not in vars(restored)
        np.testing.assert_array_equal(restored([0.25, 0.5]), expected)

    def test_0D_call_fill_value(self):
        processed_var = self._build_0D_var()
        t_query = np.array([0.5, 2.0])

        np.testing.assert_array_equal(
            processed_var(t_query, fill_value=-1.0), [2.5, -1.0]
        )
        np.testing.assert_allclose(
            processed_var(t_query, fill_value="extrapolate"), [2.5, 10.0]
        )

    def test_0D_call_errors(self):
        processed_var = self._build_0D_var()
        with pytest.raises(ValueError, match=r"must be a scalar or 1D, not 2D"):
            processed_var(np.array([[0.1], [0.2]]))

        # a repeated solution time has no single value to interpolate from
        processed_var = self._build_0D_var(np.array([0.0, 0.5, 0.5, 1.0]))
        with pytest.raises(ValueError, match=r"repeats a point"):
            processed_var(0.25)
        # but reading at the stored times needs no interpolation
        np.testing.assert_array_equal(
            processed_var(processed_var.t_pts), processed_var.entries
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_0D_discrete_data(self, hermite_interp):
        y = pybamm.StateVector(slice(0, 1))
        t_sol = np.linspace(0, 1)
        y_sol = np.array([np.linspace(0, 5)])
        data_const = 3.6
        if hermite_interp:
            yp_sol = 5 * np.ones_like(y_sol)
        else:
            yp_sol = None

        # hermite interpolation can do order 2 interpolation, otherwise make sure result is linear
        order = 2 if hermite_interp else 1

        # data is same timepoints as solution
        data_t = t_sol
        data_v = -data_const * data_t
        data = pybamm.DiscreteTimeData(data_t, data_v, "test_data")
        var = (y - data) ** order
        expected_entries = (y_sol - data_v) ** order
        model = pybamm.BaseModel()
        var_casadi = to_casadi(var, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )
        np.testing.assert_array_equal(processed_var.entries, expected_entries.flatten())
        np.testing.assert_array_equal(processed_var(data_t), expected_entries.flatten())

        # data is different timepoints as solution
        data_t = np.linspace(0, 1, 7)
        data_v = -data_const * data_t
        y_sol_interp = (np.interp(data_t, t_sol, y_sol[0]),)
        data_v_interp = np.interp(t_sol, data_t, data_v)
        data = pybamm.DiscreteTimeData(data_t, data_v, "test_data")

        # check data interp
        np.testing.assert_allclose(
            data.evaluate(t=t_sol).flatten(), data_v_interp, rtol=1e-7, atol=1e-6
        )

        var = (y - data) ** order
        expected = (y_sol_interp - data_v) ** order
        expected_entries = (y_sol - data_v_interp) ** order
        model = pybamm.BaseModel()
        var_casadi = to_casadi(var, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )
        np.testing.assert_allclose(
            processed_var.entries, expected_entries.flatten(), rtol=1e-11, atol=1e-10
        )
        np.testing.assert_allclose(
            processed_var(t=data_t), expected.flatten(), rtol=1e-11, atol=1e-10
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_0D_no_sensitivity(self, hermite_interp):
        # without space
        t = pybamm.t
        y = pybamm.StateVector(slice(0, 1))
        var = t * y
        t_sol = np.linspace(0, 1)
        y_sol = np.array([np.linspace(0, 5)])
        yp_sol = self._get_yps(y_sol, hermite_interp)
        var_casadi = to_casadi(var, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, pybamm.BaseModel()),
        )

        # test no inputs (i.e. no sensitivity)
        assert processed_var.sensitivities == {}

        # with parameter
        t = pybamm.t
        y = pybamm.StateVector(slice(0, 1))
        a = pybamm.InputParameter("a")
        var = t * y * a
        t_sol = np.linspace(0, 1)
        y_sol = np.array([np.linspace(0, 5)])
        inputs = {"a": np.array([1.0])}
        var_casadi = to_casadi(var, y_sol, inputs=inputs)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [var_casadi],
            pybamm.Solution(t_sol, y_sol, pybamm.BaseModel(), inputs),
        )

        # test no sensitivity raises error
        with pytest.raises(
            pybamm.SolverError,
            match=r"Variable 'test' has no sensitivities because its solve did not",
        ):
            _ = processed_var.sensitivities

    def test_0D_call_at_repeated_solution_times(self):
        # A repeated time, e.g. at a step boundary, keeps both stored values
        t_sol = np.array([0.0, 0.5, 0.5, 1.0])
        y_sol = np.array([[0.0, 1.0, 2.0, 3.0]])
        var = pybamm.StateVector(slice(0, 1))
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [to_casadi(var, y_sol)],
            self._sol_default(t_sol, y_sol, model=pybamm.BaseModel()),
        )
        for t in [None, t_sol, list(t_sol)]:
            np.testing.assert_array_equal(processed_var(t), y_sol[0])

    def test_0D_call_fill_value_after_the_last_time(self):
        processed_var = self._build_0D_var()
        values = processed_var(np.array([0.5, 2.0, 0.25]), fill_value=-1.0)
        np.testing.assert_array_equal(values, [2.5, -1.0, 1.25])

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_1D(self, hermite_interp):
        t = pybamm.t
        var = pybamm.Variable("var", domain=["negative electrode", "separator"])
        x = pybamm.SpatialVariable("x", domain=["negative electrode", "separator"])
        eqn = t * var + x

        # On nodes
        disc = tests.get_discretisation_for_testing()
        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        var_sol = disc.process_symbol(var)
        eqn_sol = disc.process_symbol(eqn)
        t_sol = np.linspace(0, 1)
        y_sol = np.ones_like(x_sol)[:, np.newaxis] * np.linspace(0, 5)
        yp_sol = self._get_yps(y_sol, hermite_interp, values=5)

        var_casadi = to_casadi(var_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        np.testing.assert_array_equal(processed_var.entries, y_sol)
        np.testing.assert_allclose(
            processed_var(t_sol, x_sol), y_sol, rtol=1e-7, atol=1e-6
        )
        eqn_casadi = to_casadi(eqn_sol, y_sol)
        processed_eqn = pybamm.process_variable(
            "test",
            [eqn_sol],
            [eqn_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        np.testing.assert_allclose(
            processed_eqn(t_sol, x_sol),
            t_sol * y_sol + x_sol[:, np.newaxis],
            rtol=1e-7,
            atol=1e-6,
        )

        # Test extrapolation
        np.testing.assert_array_equal(processed_var.entries[0], 2 * y_sol[0] - y_sol[1])
        np.testing.assert_array_equal(
            processed_var.entries[1], 2 * y_sol[-1] - y_sol[-2]
        )

        # On edges
        x_s_edge = pybamm.Matrix(disc.mesh["separator"].edges, domain="separator")
        x_s_edge = x_s_edge.with_mesh(disc.mesh["separator"])
        x_s_casadi = to_casadi(x_s_edge, y_sol)
        processed_x_s_edge = pybamm.process_variable(
            "test",
            [x_s_edge],
            [x_s_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        np.testing.assert_array_equal(
            x_s_edge.entries[:, 0], processed_x_s_edge.entries[:, 0]
        )

        # space only
        eqn = var + x
        eqn_sol = disc.process_symbol(eqn)
        t_sol = np.array([0])
        y_sol = np.ones_like(x_sol)[:, np.newaxis]
        yp_sol = self._get_yps(y_sol, hermite_interp, values=0)
        eqn_casadi = to_casadi(eqn_sol, y_sol)
        processed_eqn2 = pybamm.process_variable(
            "test",
            [eqn_sol],
            [eqn_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        np.testing.assert_array_equal(
            processed_eqn2.entries, y_sol + x_sol[:, np.newaxis]
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_1D_unknown_domain(self, hermite_interp):
        x = pybamm.SpatialVariable("x", domain="SEI layer", coord_sys="cartesian")
        geometry = pybamm.Geometry(
            {"SEI layer": {x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}}
        )

        submesh_types = {"SEI layer": pybamm.Uniform1DSubMesh}
        var_pts = {x: 100}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        nt = 100

        y_sol = np.zeros((var_pts[x], nt))
        yp_sol = self._get_yps(y_sol, hermite_interp)
        model = tests.get_base_model_with_battery_geometry()
        model._geometry = geometry
        solution = pybamm.Solution(
            np.linspace(0, 1, nt),
            y_sol,
            model,
            {},
            np.linspace(0, 1, 1),
            np.zeros(var_pts[x]),
            "test",
            all_yps=yp_sol,
        )

        c = pybamm.StateVector(slice(0, var_pts[x]), domain=["SEI layer"])
        c = c.with_mesh(mesh["SEI layer"])
        c_casadi = to_casadi(c, y_sol)
        pybamm.process_variable("test", [c], [c_casadi], solution)

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_2D_x_r(self, hermite_interp):
        var = pybamm.Variable(
            "var",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )
        x = pybamm.SpatialVariable("x", domain=["negative electrode"])
        r = pybamm.SpatialVariable(
            "r",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )

        disc = tests.get_p2d_discretisation_for_testing()
        self._process_and_check_2D_variable(
            var, r, x, disc=disc, hermite_interp=hermite_interp
        )

    def test_processed_variable_2D_fvm(self, mesh_2d):
        var = pybamm.Variable("var", domain=["negative electrode"])
        mesh = mesh_2d
        fin_vol = pybamm.FiniteVolume2D()
        disc = pybamm.Discretisation(mesh, {"negative electrode": fin_vol})
        disc.set_variable_slices([var])
        x = pybamm.SpatialVariable("x", domain=["negative electrode"], direction="lr")
        z = pybamm.SpatialVariable("z", domain=["negative electrode"], direction="tb")

        first_sol = disc.process_symbol(x).entries[:, 0]
        second_sol = disc.process_symbol(z).entries[:, 0]

        # Keep only the first iteration of entries
        first_sol = first_sol[: len(first_sol) // len(second_sol)]
        var_sol = disc.process_symbol(var)
        t_sol = np.linspace(0, 1)
        y_sol = 5 * t_sol * np.zeros(len(second_sol) * len(first_sol))[:, np.newaxis]
        yp_sol = self._get_yps(y_sol, True, values=5)

        var_casadi = to_casadi(var_sol, y_sol)
        model = tests.get_base_model_with_battery_geometry()
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )
        np.testing.assert_array_equal(
            processed_var.entries,
            y_sol.reshape(processed_var.entries.shape),
        )

        var_edges_tb = pybamm.Component(pybamm.grad(var), 1)
        disc.bcs = {
            var: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(0), "Dirichlet"),
                "top": (pybamm.Scalar(0), "Dirichlet"),
                "bottom": (pybamm.Scalar(0), "Dirichlet"),
            },
        }
        var_edges_tb_sol = disc.process_symbol(var_edges_tb)
        var_edges_tb_casadi = to_casadi(var_edges_tb_sol, y_sol)
        processed_var_edges_tb = pybamm.process_variable(
            "test",
            [var_edges_tb_sol],
            [var_edges_tb_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )
        np.testing.assert_array_equal(
            processed_var_edges_tb.entries,
            np.zeros(
                (
                    len(mesh["negative electrode"].nodes_lr),
                    len(mesh["negative electrode"].edges_tb),
                    len(t_sol),
                )
            ),
        )

        var_edges_lr = pybamm.Component(pybamm.grad(var), 0)
        disc.bcs = {
            var: {
                "left": (pybamm.Scalar(0), "Dirichlet"),
                "right": (pybamm.Scalar(0), "Dirichlet"),
                "top": (pybamm.Scalar(0), "Dirichlet"),
                "bottom": (pybamm.Scalar(0), "Dirichlet"),
            },
        }
        var_edges_lr_sol = disc.process_symbol(var_edges_lr)
        var_edges_lr_casadi = to_casadi(var_edges_lr_sol, y_sol)
        processed_var_edges_lr = pybamm.process_variable(
            "test",
            [var_edges_lr_sol],
            [var_edges_lr_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )
        np.testing.assert_array_equal(
            processed_var_edges_lr.entries,
            np.zeros(
                (
                    len(mesh["negative electrode"].edges_lr),
                    len(mesh["negative electrode"].nodes_tb),
                    len(t_sol),
                )
            ),
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_2D_R_x(self, hermite_interp):
        var = pybamm.Variable(
            "var",
            domain=["negative particle size"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )
        R = pybamm.SpatialVariable(
            "R",
            domain=["negative particle size"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )
        x = pybamm.SpatialVariable("x", domain=["negative electrode"])

        disc = tests.get_size_distribution_disc_for_testing()
        self._process_and_check_2D_variable(
            var,
            R,
            x,
            disc=disc,
            geometry_options={"options": {"particle size": "distribution"}},
            hermite_interp=hermite_interp,
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_2D_R_z(self, hermite_interp):
        var = pybamm.Variable(
            "var",
            domain=["negative particle size"],
            auxiliary_domains={"secondary": ["current collector"]},
        )
        R = pybamm.SpatialVariable(
            "R",
            domain=["negative particle size"],
            auxiliary_domains={"secondary": ["current collector"]},
        )
        z = pybamm.SpatialVariable("z", domain=["current collector"])

        disc = tests.get_size_distribution_disc_for_testing()
        self._process_and_check_2D_variable(
            var,
            R,
            z,
            disc=disc,
            geometry_options={"options": {"particle size": "distribution"}},
            hermite_interp=hermite_interp,
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_2D_r_R(self, hermite_interp):
        var = pybamm.Variable(
            "var",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative particle size"]},
        )
        r = pybamm.SpatialVariable(
            "r",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative particle size"]},
        )
        R = pybamm.SpatialVariable("R", domain=["negative particle size"])

        disc = tests.get_size_distribution_disc_for_testing()
        self._process_and_check_2D_variable(
            var,
            r,
            R,
            disc=disc,
            geometry_options={"options": {"particle size": "distribution"}},
            hermite_interp=hermite_interp,
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_2D_x_z(self, hermite_interp):
        var = pybamm.Variable(
            "var",
            domain=["negative electrode", "separator"],
            auxiliary_domains={"secondary": "current collector"},
        )
        x = pybamm.SpatialVariable(
            "x",
            domain=["negative electrode", "separator"],
            auxiliary_domains={"secondary": "current collector"},
        )
        z = pybamm.SpatialVariable("z", domain=["current collector"])

        disc = tests.get_1p1d_discretisation_for_testing()
        y_sol, x_sol, z_sol, t_sol, yp_sol = self._process_and_check_2D_variable(
            var, x, z, disc=disc, hermite_interp=hermite_interp
        )
        del x_sol

        # On edges
        x_s_edge = pybamm.Matrix(
            np.tile(disc.mesh["separator"].edges, len(z_sol)),
            domain="separator",
            auxiliary_domains={"secondary": "current collector"},
        )
        x_s_edge = x_s_edge.with_mesh(
            disc.mesh["separator"], secondary_mesh=disc.mesh["current collector"]
        )
        x_s_casadi = to_casadi(x_s_edge, y_sol)
        processed_x_s_edge = pybamm.process_variable(
            "test",
            [x_s_edge],
            [x_s_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        np.testing.assert_array_equal(
            x_s_edge.entries.flatten(), processed_x_s_edge.entries[:, :, 0].T.flatten()
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_2D_space_only(self, hermite_interp):
        var = pybamm.Variable(
            "var",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )
        x = pybamm.SpatialVariable("x", domain=["negative electrode"])
        r = pybamm.SpatialVariable(
            "r",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )

        disc = tests.get_p2d_discretisation_for_testing()
        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        r_sol = disc.process_symbol(r).entries[:, 0]
        # Keep only the first iteration of entries
        r_sol = r_sol[: len(r_sol) // len(x_sol)]
        var_sol = disc.process_symbol(var)
        t_sol = np.array([0])
        y_sol = np.ones(len(x_sol) * len(r_sol))[:, np.newaxis]
        yp_sol = self._get_yps(y_sol, hermite_interp)

        var_casadi = to_casadi(var_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        np.testing.assert_array_equal(
            processed_var.entries,
            np.reshape(y_sol, [len(r_sol), len(x_sol), len(t_sol)]),
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_2D_scikit(self, hermite_interp):
        var = pybamm.Variable("var", domain=["current collector"])

        disc = tests.get_2p1d_discretisation_for_testing()
        disc.set_variable_slices([var])
        y = disc.mesh["current collector"].edges["y"]
        z = disc.mesh["current collector"].edges["z"]
        var_sol = disc.process_symbol(var)
        var_sol = var_sol.with_mesh(disc.mesh["current collector"])
        t_sol = np.linspace(0, 1)
        u_sol = np.ones(var_sol.shape[0])[:, np.newaxis] * np.linspace(0, 5)
        yp_sol = self._get_yps(u_sol, hermite_interp)

        var_casadi = to_casadi(var_sol, u_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, u_sol, yp_sol),
        )
        np.testing.assert_array_equal(
            processed_var.entries, np.reshape(u_sol, [len(y), len(z), len(t_sol)])
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_variable_2D_fixed_t_scikit(self, hermite_interp):
        var = pybamm.Variable("var", domain=["current collector"])

        disc = tests.get_2p1d_discretisation_for_testing()
        disc.set_variable_slices([var])
        y = disc.mesh["current collector"].edges["y"]
        z = disc.mesh["current collector"].edges["z"]
        var_sol = disc.process_symbol(var)
        var_sol = var_sol.with_mesh(disc.mesh["current collector"])
        t_sol = np.array([0])
        u_sol = np.ones(var_sol.shape[0])[:, np.newaxis]
        yp_sol = self._get_yps(u_sol, hermite_interp)

        var_casadi = to_casadi(var_sol, u_sol)
        model = tests.get_base_model_with_battery_geometry(
            options={"dimensionality": 2}
        )
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            pybamm.Solution(t_sol, u_sol, model, {}, all_yps=yp_sol),
        )
        np.testing.assert_array_equal(
            processed_var.entries, np.reshape(u_sol, [len(y), len(z), len(t_sol)])
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_0D_interpolation(self, hermite_interp):
        # without spatial dependence
        t = pybamm.t
        y = pybamm.StateVector(slice(0, 1))
        var = y
        eqn = t * y

        t_sol = np.linspace(0, 1, 1000)
        y_sol = np.array([5 * t_sol])
        yp_sol = self._get_yps(y_sol, hermite_interp, values=5)
        var_casadi = to_casadi(var, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        # vector
        np.testing.assert_array_equal(processed_var(t_sol), y_sol[0])
        # scalar
        np.testing.assert_allclose(processed_var(0.5), 2.5, rtol=1e-7, atol=1e-6)
        np.testing.assert_allclose(processed_var(0.7), 3.5, rtol=1e-7, atol=1e-6)
        # JAX hands the IDAKLU-JAX primitives a scalar time as a 0-d array
        assert processed_var(np.array(0.5)).shape == ()
        np.testing.assert_allclose(
            processed_var(np.array(0.5)), 2.5, rtol=1e-7, atol=1e-6
        )

        eqn_casadi = to_casadi(eqn, y_sol)
        processed_eqn = pybamm.process_variable(
            "test",
            [eqn],
            [eqn_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        np.testing.assert_array_equal(processed_eqn(t_sol), t_sol * y_sol[0])

        assert processed_eqn(0.5).shape == ()

        np.testing.assert_allclose(processed_eqn(0.5), 0.5 * 2.5, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(processed_eqn(2, fill_value=100), 100)
        # Suppress warning for this test
        pybamm.set_logging_level("ERROR")
        np.testing.assert_array_equal(processed_eqn(2), np.nan)
        pybamm.set_logging_level("WARNING")

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_0D_fixed_t_interpolation(self, hermite_interp):
        y = pybamm.StateVector(slice(0, 1))
        eqn = 2 * y

        t_sol = np.array([10])
        y_sol = np.array([[100]])
        yp_sol = self._get_yps(y_sol, hermite_interp)
        eqn_casadi = to_casadi(eqn, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [eqn],
            [eqn_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, pybamm.BaseModel()),
        )

        assert processed_var() == 200

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_1D_interpolation(self, hermite_interp):
        t = pybamm.t
        var = pybamm.Variable("var", domain=["negative electrode", "separator"])
        x = pybamm.SpatialVariable("x", domain=["negative electrode", "separator"])
        eqn = t * var + x

        disc = tests.get_discretisation_for_testing()
        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        var_sol = disc.process_symbol(var)
        eqn_sol = disc.process_symbol(eqn)
        t_sol = np.linspace(0, 1)
        y_sol = x_sol[:, np.newaxis] * (5 * t_sol)
        yp_sol = self._get_yps(y_sol, hermite_interp, values=5)

        var_casadi = to_casadi(var_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )

        # 2 vectors
        np.testing.assert_allclose(
            processed_var(t_sol, x_sol), y_sol, rtol=1e-7, atol=1e-6
        )
        # 1 vector, 1 scalar
        np.testing.assert_allclose(
            processed_var(0.5, x_sol), 2.5 * x_sol, rtol=1e-7, atol=1e-6
        )
        np.testing.assert_allclose(
            processed_var(t_sol, x_sol[-1]),
            x_sol[-1] * np.linspace(0, 5),
            rtol=1e-7,
            atol=1e-6,
        )
        # 2 scalars
        np.testing.assert_allclose(
            processed_var(0.5, x_sol[-1]), 2.5 * x_sol[-1], rtol=1e-7, atol=1e-6
        )
        eqn_casadi = to_casadi(eqn_sol, y_sol)
        processed_eqn = pybamm.process_variable(
            "test",
            [eqn_sol],
            [eqn_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        # 2 vectors
        np.testing.assert_allclose(
            processed_eqn(t_sol, x_sol),
            t_sol * y_sol + x_sol[:, np.newaxis],
            rtol=1e-7,
            atol=1e-6,
        )
        # 1 vector, 1 scalar
        assert processed_eqn(0.5, x_sol[10:30]).shape == (20,)
        assert processed_eqn(t_sol[4:9], x_sol[-1]).shape == (5,)
        # 2 scalars
        assert processed_eqn(0.5, x_sol[-1]).shape == ()

        # test x
        x_disc = disc.process_symbol(x)
        x_casadi = to_casadi(x_disc, y_sol)

        processed_x = pybamm.process_variable(
            "test",
            [x_disc],
            [x_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        np.testing.assert_allclose(
            processed_x(t=0, x=x_sol), x_sol, rtol=1e-7, atol=1e-6
        )

        # In particles
        r_n = pybamm.Matrix(
            disc.mesh["negative particle"].nodes, domain="negative particle"
        )
        r_n = r_n.with_mesh(disc.mesh["negative particle"])
        r_n_casadi = to_casadi(r_n, y_sol)
        processed_r_n = pybamm.process_variable(
            "test",
            [r_n],
            [r_n_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        np.testing.assert_array_equal(r_n.entries[:, 0], processed_r_n.entries[:, 0])
        r_test = np.linspace(0, 0.5)
        np.testing.assert_allclose(
            processed_r_n(0, r=r_test), r_test, rtol=1e-7, atol=1e-6
        )

        # On size domain
        R_n = pybamm.Matrix(
            disc.mesh["negative particle size"].nodes, domain="negative particle size"
        )
        R_n = R_n.with_mesh(disc.mesh["negative particle size"])
        R_n_casadi = to_casadi(R_n, y_sol)
        model = tests.get_base_model_with_battery_geometry(
            options={"particle size": "distribution"}
        )
        processed_R_n = pybamm.process_variable(
            "test",
            [R_n],
            [R_n_casadi],
            pybamm.Solution(t_sol, y_sol, model, {}),
        )
        np.testing.assert_array_equal(R_n.entries[:, 0], processed_R_n.entries[:, 0])
        R_test = np.linspace(0, 1)
        np.testing.assert_allclose(
            processed_R_n(0, R=R_test), R_test, rtol=1e-7, atol=1e-6
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_1D_fixed_t_interpolation(self, hermite_interp):
        var = pybamm.Variable("var", domain=["negative electrode", "separator"])
        x = pybamm.SpatialVariable("x", domain=["negative electrode", "separator"])
        eqn = var + x

        disc = tests.get_discretisation_for_testing()
        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        eqn_sol = disc.process_symbol(eqn)
        t_sol = np.array([1])
        y_sol = x_sol[:, np.newaxis]
        yp_sol = self._get_yps(y_sol, hermite_interp)

        eqn_casadi = to_casadi(eqn_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [eqn_sol],
            [eqn_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )

        # vector
        np.testing.assert_allclose(
            processed_var(x=x_sol), 2 * x_sol[:, np.newaxis], rtol=1e-7, atol=1e-6
        )
        # scalar
        np.testing.assert_allclose(processed_var(x=0.5), 1, rtol=1e-7, atol=1e-6)

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_wrong_spatial_variable_names(self, hermite_interp):
        var = pybamm.Variable(
            "var",
            domain=["domain A", "domain B"],
        )
        a = pybamm.SpatialVariable("a", domain=["domain A"])
        b = pybamm.SpatialVariable("b", domain=["domain B"])
        geometry = {
            "domain A": {a: {"min": 0, "max": 1}},
            "domain B": {b: {"min": 1, "max": 2}},
        }
        submesh_types = {
            "domain A": pybamm.Uniform1DSubMesh,
            "domain B": pybamm.Uniform1DSubMesh,
        }
        var_pts = {a: 10, b: 20}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        spatial_methods = {
            "domain A": pybamm.FiniteVolume(),
            "domain B": pybamm.FiniteVolume(),
        }

        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.set_variable_slices([var])
        a_sol = disc.process_symbol(a).entries[:, 0]
        b_sol = disc.process_symbol(b).entries[:, 0]
        var_sol = disc.process_symbol(var)
        t_sol = np.linspace(0, 1)
        y_sol = np.ones(len(a_sol) * len(b_sol))[:, np.newaxis] * np.linspace(0, 5)
        yp_sol = self._get_yps(y_sol, hermite_interp)

        var_casadi = to_casadi(var_sol, y_sol)
        model = pybamm.BaseModel()
        model._geometry = pybamm.Geometry(
            {
                "domain A": {a: {"min": 0, "max": 1}},
                "domain B": {b: {"min": 0, "max": 1}},
            }
        )
        with pytest.raises(NotImplementedError, match=r"Spatial variable name"):
            pybamm.process_variable(
                "test",
                [var_sol],
                [var_casadi],
                pybamm.Solution(t_sol, y_sol, model, {}, all_yps=yp_sol),
            ).initialise()

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_2D_interpolation(self, hermite_interp):
        var = pybamm.Variable(
            "var",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )
        x = pybamm.SpatialVariable("x", domain=["negative electrode"])
        r = pybamm.SpatialVariable(
            "r",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )

        disc = tests.get_p2d_discretisation_for_testing()
        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        r_sol = disc.process_symbol(r).entries[:, 0]
        # Keep only the first iteration of entries
        r_sol = r_sol[: len(r_sol) // len(x_sol)]
        var_sol = disc.process_symbol(var)
        t_sol = np.linspace(0, 1)
        y_sol = np.ones(len(x_sol) * len(r_sol))[:, np.newaxis] * np.linspace(0, 5)
        yp_sol = self._get_yps(y_sol, hermite_interp)

        var_casadi = to_casadi(var_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        # 3 vectors
        np.testing.assert_array_equal(
            processed_var(t_sol, x_sol, r_sol).shape, (10, 40, 50)
        )
        np.testing.assert_allclose(
            processed_var(t_sol, x_sol, r_sol),
            np.reshape(y_sol, [len(r_sol), len(x_sol), len(t_sol)]),
            rtol=1e-7,
            atol=1e-6,
        )
        # 2 vectors, 1 scalar
        np.testing.assert_array_equal(processed_var(0.5, x_sol, r_sol).shape, (10, 40))
        np.testing.assert_array_equal(processed_var(t_sol, 0.2, r_sol).shape, (10, 50))
        np.testing.assert_array_equal(processed_var(t_sol, x_sol, 0.5).shape, (40, 50))
        # 1 vectors, 2 scalar
        np.testing.assert_array_equal(processed_var(0.5, 0.2, r_sol).shape, (10,))
        np.testing.assert_array_equal(processed_var(0.5, x_sol, 0.5).shape, (40,))
        np.testing.assert_array_equal(processed_var(t_sol, 0.2, 0.5).shape, (50,))
        # 3 scalars
        np.testing.assert_array_equal(processed_var(0.2, 0.2, 0.2).shape, ())

        # positive particle
        var = pybamm.Variable(
            "var",
            domain=["positive particle"],
            auxiliary_domains={"secondary": ["positive electrode"]},
        )
        x = pybamm.SpatialVariable("x", domain=["positive electrode"])
        r = pybamm.SpatialVariable(
            "r",
            domain=["positive particle"],
            auxiliary_domains={"secondary": ["positive electrode"]},
        )

        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        r_sol = disc.process_symbol(r).entries[:, 0]
        # Keep only the first iteration of entries
        r_sol = r_sol[: len(r_sol) // len(x_sol)]
        var_sol = disc.process_symbol(var)
        t_sol = np.linspace(0, 1)
        y_sol = np.ones(len(x_sol) * len(r_sol))[:, np.newaxis] * np.linspace(0, 5)

        var_casadi = to_casadi(var_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        # 3 vectors
        np.testing.assert_array_equal(
            processed_var(t_sol, x_sol, r_sol).shape, (10, 35, 50)
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_2D_fixed_t_interpolation(self, hermite_interp):
        var = pybamm.Variable(
            "var",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )
        x = pybamm.SpatialVariable("x", domain=["negative electrode"])
        r = pybamm.SpatialVariable(
            "r",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )

        disc = tests.get_p2d_discretisation_for_testing()
        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        r_sol = disc.process_symbol(r).entries[:, 0]
        # Keep only the first iteration of entries
        r_sol = r_sol[: len(r_sol) // len(x_sol)]
        var_sol = disc.process_symbol(var)
        t_sol = np.array([0])
        y_sol = np.ones(len(x_sol) * len(r_sol))[:, np.newaxis]
        yp_sol = self._get_yps(y_sol, hermite_interp)

        var_casadi = to_casadi(var_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        # 2 vectors
        np.testing.assert_array_equal(
            processed_var(t=0, x=x_sol, r=r_sol).shape, (10, 40)
        )
        # 1 vector, 1 scalar
        np.testing.assert_array_equal(processed_var(t=0, x=0.2, r=r_sol).shape, (10,))
        np.testing.assert_array_equal(processed_var(t=0, x=x_sol, r=0.5).shape, (40,))
        # 2 scalars
        np.testing.assert_array_equal(processed_var(t=0, x=0.2, r=0.2).shape, ())

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_2D_secondary_broadcast(self, hermite_interp):
        var = pybamm.Variable("var", domain=["negative particle"])
        broad_var = pybamm.SecondaryBroadcast(var, "negative electrode")
        x = pybamm.SpatialVariable("x", domain=["negative electrode"])
        r = pybamm.SpatialVariable("r", domain=["negative particle"])

        disc = tests.get_discretisation_for_testing()
        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        r_sol = disc.process_symbol(r).entries[:, 0]
        var_sol = disc.process_symbol(broad_var)
        t_sol = np.linspace(0, 1)
        y_sol = np.ones(len(x_sol) * len(r_sol))[:, np.newaxis] * np.linspace(0, 5)
        yp_sol = self._get_yps(y_sol, hermite_interp)

        var_casadi = to_casadi(var_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        # 3 vectors
        np.testing.assert_array_equal(
            processed_var(t_sol, x_sol, r_sol).shape, (10, 40, 50)
        )
        np.testing.assert_allclose(
            processed_var(t_sol, x_sol, r_sol),
            np.reshape(y_sol, [len(r_sol), len(x_sol), len(t_sol)]),
            rtol=1e-7,
            atol=1e-6,
        )
        # 2 vectors, 1 scalar
        np.testing.assert_array_equal(processed_var(0.5, x_sol, r_sol).shape, (10, 40))
        np.testing.assert_array_equal(processed_var(t_sol, 0.2, r_sol).shape, (10, 50))
        np.testing.assert_array_equal(processed_var(t_sol, x_sol, 0.5).shape, (40, 50))
        # 1 vectors, 2 scalar
        np.testing.assert_array_equal(processed_var(0.5, 0.2, r_sol).shape, (10,))
        np.testing.assert_array_equal(processed_var(0.5, x_sol, 0.5).shape, (40,))
        np.testing.assert_array_equal(processed_var(t_sol, 0.2, 0.5).shape, (50,))
        # 3 scalars
        np.testing.assert_array_equal(processed_var(0.2, 0.2, 0.2).shape, ())

        # positive particle
        var = pybamm.Variable("var", domain=["positive particle"])
        broad_var = pybamm.SecondaryBroadcast(var, "positive electrode")
        x = pybamm.SpatialVariable("x", domain=["positive electrode"])
        r = pybamm.SpatialVariable("r", domain=["positive particle"])

        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        r_sol = disc.process_symbol(r).entries[:, 0]
        var_sol = disc.process_symbol(broad_var)
        t_sol = np.linspace(0, 1)
        y_sol = np.ones(len(x_sol) * len(r_sol))[:, np.newaxis] * np.linspace(0, 5)
        yp_sol = self._get_yps(y_sol, hermite_interp, values=5)

        var_casadi = to_casadi(var_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )
        # 3 vectors
        np.testing.assert_array_equal(
            processed_var(t_sol, x_sol, r_sol).shape, (10, 35, 50)
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_2_d_scikit_interpolation(self, hermite_interp):
        var = pybamm.Variable("var", domain=["current collector"])

        disc = tests.get_2p1d_discretisation_for_testing()
        disc.set_variable_slices([var])
        y_sol = disc.mesh["current collector"].edges["y"]
        z_sol = disc.mesh["current collector"].edges["z"]
        var_sol = disc.process_symbol(var)
        var_sol = var_sol.with_mesh(disc.mesh["current collector"])
        t_sol = np.linspace(0, 1)
        u_sol = np.ones(var_sol.shape[0])[:, np.newaxis] * np.linspace(0, 5)
        yp_sol = self._get_yps(u_sol, hermite_interp)

        var_casadi = to_casadi(var_sol, u_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, u_sol, yp_sol),
        )
        # 3 vectors
        np.testing.assert_array_equal(
            processed_var(t_sol, y=y_sol, z=z_sol).shape, (15, 15, 50)
        )
        np.testing.assert_allclose(
            processed_var(t_sol, y=y_sol, z=z_sol),
            np.reshape(u_sol, [len(y_sol), len(z_sol), len(t_sol)]),
            rtol=1e-7,
            atol=1e-6,
        )
        # 2 vectors, 1 scalar
        np.testing.assert_array_equal(
            processed_var(0.5, y=y_sol, z=z_sol).shape, (15, 15)
        )
        np.testing.assert_array_equal(
            processed_var(t_sol, y=0.2, z=z_sol).shape, (15, 50)
        )
        np.testing.assert_array_equal(
            processed_var(t_sol, y=y_sol, z=0.5).shape, (15, 50)
        )
        # 1 vectors, 2 scalar
        np.testing.assert_array_equal(processed_var(0.5, y=0.2, z=z_sol).shape, (15,))
        np.testing.assert_array_equal(processed_var(0.5, y=y_sol, z=0.5).shape, (15,))
        np.testing.assert_array_equal(processed_var(t_sol, y=0.2, z=0.5).shape, (50,))
        # 3 scalars
        np.testing.assert_array_equal(processed_var(0.2, y=0.2, z=0.2).shape, ())

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_2D_fixed_t_scikit_interpolation(self, hermite_interp):
        var = pybamm.Variable("var", domain=["current collector"])

        disc = tests.get_2p1d_discretisation_for_testing()
        disc.set_variable_slices([var])
        y_sol = disc.mesh["current collector"].edges["y"]
        z_sol = disc.mesh["current collector"].edges["z"]
        var_sol = disc.process_symbol(var)
        var_sol = var_sol.with_mesh(disc.mesh["current collector"])
        t_sol = np.array([0])
        u_sol = np.ones(var_sol.shape[0])[:, np.newaxis]
        yp_sol = self._get_yps(u_sol, hermite_interp)

        var_casadi = to_casadi(var_sol, u_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, u_sol, yp_sol),
        )
        # 2 vectors
        np.testing.assert_array_equal(
            processed_var(t=0, y=y_sol, z=z_sol).shape, (15, 15)
        )
        # 1 vector, 1 scalar
        np.testing.assert_array_equal(processed_var(t=0, y=0.2, z=z_sol).shape, (15,))
        np.testing.assert_array_equal(processed_var(t=0, y=y_sol, z=0.5).shape, (15,))
        # 2 scalars
        np.testing.assert_array_equal(processed_var(t=0, y=0.2, z=0.2).shape, ())

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_processed_var_2D_unknown_domain(self, hermite_interp):
        var = pybamm.Variable(
            "var",
            domain=["domain B"],
            auxiliary_domains={"secondary": ["domain A"]},
        )
        x = pybamm.SpatialVariable("x", domain=["domain A"])
        z = pybamm.SpatialVariable(
            "z",
            domain=["domain B"],
            auxiliary_domains={"secondary": ["domain A"]},
        )

        geometry = {
            "domain A": {x: {"min": 0, "max": 1}},
            "domain B": {z: {"min": 0, "max": 1}},
        }
        submesh_types = {
            "domain A": pybamm.Uniform1DSubMesh,
            "domain B": pybamm.Uniform1DSubMesh,
        }
        var_pts = {x: 10, z: 20}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        spatial_methods = {
            "domain A": pybamm.FiniteVolume(),
            "domain B": pybamm.FiniteVolume(),
        }

        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        z_sol = disc.process_symbol(z).entries[:, 0]
        # Keep only the first iteration of entries
        z_sol = z_sol[: len(z_sol) // len(x_sol)]
        var_sol = disc.process_symbol(var)
        t_sol = np.linspace(0, 1)
        y_sol = np.ones(len(x_sol) * len(z_sol))[:, np.newaxis] * np.linspace(0, 5)
        yp_sol = self._get_yps(y_sol, hermite_interp, values=5)

        var_casadi = to_casadi(var_sol, y_sol)
        model = pybamm.BaseModel()
        model._geometry = pybamm.Geometry(
            {
                "domain A": {x: {"min": 0, "max": 1}},
                "domain B": {z: {"min": 0, "max": 1}},
            }
        )
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            pybamm.Solution(t_sol, y_sol, model, {}, all_yps=yp_sol),
        )
        # 3 vectors
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=x_sol, z=z_sol).shape, (20, 10, 50)
        )
        np.testing.assert_allclose(
            processed_var(t_sol, x=x_sol, z=z_sol),
            np.reshape(y_sol, [len(z_sol), len(x_sol), len(t_sol)]),
            rtol=1e-7,
            atol=1e-6,
        )
        # 2 vectors, 1 scalar
        np.testing.assert_array_equal(
            processed_var(t=0.5, x=x_sol, z=z_sol).shape, (20, 10)
        )
        np.testing.assert_array_equal(
            processed_var(t_sol, x=0.2, z=z_sol).shape, (20, 50)
        )
        np.testing.assert_array_equal(
            processed_var(t_sol, x=x_sol, z=0.5).shape, (10, 50)
        )
        # 1 vectors, 2 scalar
        np.testing.assert_array_equal(processed_var(t=0.5, x=0.2, z=z_sol).shape, (20,))
        np.testing.assert_array_equal(processed_var(t=0.5, x=x_sol, z=0.5).shape, (10,))
        np.testing.assert_array_equal(processed_var(t=t_sol, x=0.2, z=0.5).shape, (50,))
        # 3 scalars
        np.testing.assert_array_equal(processed_var(t=0.2, x=0.2, z=0.2).shape, ())

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    @pytest.mark.parametrize("edges_eval", [False, True])
    def test_processed_var_3D(self, hermite_interp, edges_eval):
        disc = tests.get_size_distribution_disc_for_testing(xpts=5, rpts=6, Rpts=7)
        if edges_eval:
            var_Rx = pybamm.Variable(
                "var_Rx",
                domain=["negative particle size"],
                auxiliary_domains={"secondary": ["negative electrode"]},
            )
            var = pybamm.PrimaryBroadcastToEdges(var_Rx, ["negative particle"])
            x_sol = disc.mesh["negative electrode"].edges
            disc.set_variable_slices([var_Rx])
        else:
            var = pybamm.Variable(
                "var",
                domain=["negative particle"],
                auxiliary_domains={
                    "secondary": ["negative particle size"],
                    "tertiary": ["negative electrode"],
                },
            )
            x_sol = disc.mesh["negative electrode"].nodes
            disc.set_variable_slices([var])

        Nx = len(x_sol)
        R_sol = disc.mesh["negative particle size"].nodes
        r_sol = disc.mesh["negative particle"].nodes
        var_sol = disc.process_symbol(var)
        t_sol = np.linspace(0, 1)
        y_sol = np.ones(len(x_sol) * len(R_sol) * len(r_sol))[:, np.newaxis] * t_sol
        yp_sol = self._get_yps(y_sol, hermite_interp)

        var_casadi = to_casadi(var_sol, y_sol)
        geometry_options = {"options": {"particle size": "distribution"}}
        model = tests.get_base_model_with_battery_geometry(**geometry_options)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )
        # 4 vectors
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=x_sol, R=R_sol, r=r_sol).shape, (6, 7, Nx, 50)
        )
        # 3 vectors, 1 scalar
        np.testing.assert_array_equal(
            processed_var(t=0.5, x=x_sol, R=R_sol, r=r_sol).shape, (6, 7, Nx)
        )
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=0.2, R=R_sol, r=r_sol).shape, (6, 7, 50)
        )
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=x_sol, R=0.5, r=r_sol).shape, (6, Nx, 50)
        )
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=x_sol, R=R_sol, r=0.5).shape, (7, Nx, 50)
        )
        # 2 vectors, 2 scalars
        np.testing.assert_array_equal(
            processed_var(t=0.5, x=0.2, R=R_sol, r=r_sol).shape, (6, 7)
        )
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=0.2, R=0.5, r=r_sol).shape, (6, 50)
        )
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=x_sol, R=R_sol, r=0.5).shape, (7, Nx, 50)
        )
        # 1 vector, 3 scalars
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=0.2, R=0.5, r=0.5).shape, (50,)
        )
        np.testing.assert_array_equal(
            processed_var(t=0.2, x=x_sol, R=0.5, r=0.5).shape, (Nx,)
        )
        np.testing.assert_array_equal(
            processed_var(t=0.2, x=0.2, R=R_sol, r=0.5).shape, (7,)
        )
        np.testing.assert_array_equal(
            processed_var(t=0.2, x=0.2, R=0.5, r=r_sol).shape, (6,)
        )
        # 4 scalars
        np.testing.assert_array_equal(
            processed_var(t=0.2, x=0.2, R=0.2, r=0.2).shape, ()
        )

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    @pytest.mark.parametrize("edges_eval", [False, True])
    def test_processed_var_3D_scikit_interpolation(self, hermite_interp, edges_eval):
        disc = tests.get_2p1d_discretisation_for_testing(xpts=5, ypts=6, zpts=7)
        if edges_eval:
            var_cc = pybamm.Variable("var_cc", domain=["current collector"])
            var = pybamm.PrimaryBroadcastToEdges(var_cc, ["negative electrode"])
            x_sol = disc.mesh["negative electrode"].edges
            disc.set_variable_slices([var_cc])
        else:
            var = pybamm.Variable(
                "var",
                domain=["negative electrode"],
                auxiliary_domains={"secondary": ["current collector"]},
            )
            x_sol = disc.mesh["negative electrode"].nodes
            disc.set_variable_slices([var])

        Nx = len(x_sol)
        y_sol = disc.mesh["current collector"].edges["y"]
        z_sol = disc.mesh["current collector"].edges["z"]
        var_sol = disc.process_symbol(var)
        t_sol = np.array([0, 1, 2])
        u_sol = np.ones(var_sol.shape[0])[:, np.newaxis] * t_sol
        up_sol = self._get_yps(u_sol, hermite_interp)
        var_casadi = to_casadi(var_sol, u_sol)

        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, u_sol, up_sol),
        )
        # 4 vectors
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=x_sol, y=y_sol, z=z_sol).shape, (Nx, 6, 7, 3)
        )
        # 3 vectors, 1 scalar
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=0.2, y=y_sol, z=z_sol).shape, (6, 7, 3)
        )
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=x_sol, y=0.2, z=z_sol).shape, (Nx, 7, 3)
        )
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=x_sol, y=y_sol, z=0.5).shape, (Nx, 6, 3)
        )
        np.testing.assert_array_equal(
            processed_var(t=0.2, x=x_sol, y=y_sol, z=z_sol).shape, (Nx, 6, 7)
        )
        # 2 vectors, 2 scalars
        np.testing.assert_array_equal(
            processed_var(t=0.5, x=0.2, y=y_sol, z=z_sol).shape, (6, 7)
        )
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=0.2, y=0.2, z=z_sol).shape, (7, 3)
        )
        # 1 vector, 3 scalars
        np.testing.assert_array_equal(
            processed_var(t=0.5, x=0.2, y=0.2, z=z_sol).shape, (7,)
        )
        np.testing.assert_array_equal(
            processed_var(t=0.5, x=0.2, y=y_sol, z=0.2).shape, (6,)
        )
        np.testing.assert_array_equal(
            processed_var(t=0.5, x=x_sol, y=0.2, z=0.5).shape, (Nx,)
        )
        np.testing.assert_array_equal(
            processed_var(t=t_sol, x=0.2, y=0.2, z=0.5).shape, (3,)
        )
        # 4 scalars
        np.testing.assert_array_equal(
            processed_var(t=0.2, x=0.2, y=0.2, z=0.2).shape, ()
        )

    def test_process_spatial_variable_names(self):
        # initialise dummy variable to access method
        t = pybamm.t
        y = pybamm.StateVector(slice(0, 1))
        var = t * y
        t_sol = np.linspace(0, 1)
        y_sol = np.array([np.linspace(0, 5)])
        var_casadi = to_casadi(var, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [var_casadi],
            pybamm.Solution(t_sol, y_sol, pybamm.BaseModel(), {}),
        )

        # Test empty list returns None
        assert processed_var._process_spatial_variable_names([]) is None

        # Test tabs is ignored
        assert processed_var._process_spatial_variable_names(["tabs", "var"]) == "var"

        # Test strings stay strings
        assert processed_var._process_spatial_variable_names(["y"]) == "y"

        # Test spatial variables are converted to strings
        x = pybamm.SpatialVariable("x", domain=["domain"])
        assert processed_var._process_spatial_variable_names([x]) == "x"

        # Test renaming for PyBaMM convention
        assert processed_var._process_spatial_variable_names(["x_a", "x_b"]) == "x"
        assert processed_var._process_spatial_variable_names(["r_a", "r_b"]) == "r"
        assert processed_var._process_spatial_variable_names(["R_a", "R_b"]) == "R"

        # Test error raised if spatial variable name not recognised
        with pytest.raises(NotImplementedError, match=r"Spatial variable name"):
            processed_var._process_spatial_variable_names(["var1", "var2"])

    def test_hermite_interpolator(self):
        # initialise dummy solution to access method
        def solution_setup(t_sol, sign):
            y_sol = np.array([sign * np.sin(t_sol)])
            yp_sol = np.array([sign * np.cos(t_sol)])
            sol = self._sol_default(t_sol, y_sol, yp_sol)
            return sol

        # without spatial dependence
        y = pybamm.StateVector(slice(0, 1))
        var = y

        sign1 = +1
        t_sol1 = np.linspace(0, 1, 100)
        sol1 = solution_setup(t_sol1, sign1)

        # Discontinuity in the solution
        sign2 = -1
        t_sol2 = np.linspace(np.nextafter(t_sol1[-1], np.inf), t_sol1[-1] + 3, 99)
        sol2 = solution_setup(t_sol2, sign2)

        sol = sol1 + sol2
        var_casadi = to_casadi(var, sol.all_ys[0])
        processed_var = pybamm.process_variable(
            "test",
            [var] * len(sol.all_ts),
            [var_casadi] * len(sol.all_ts),
            sol,
        )

        # Ground truth spline interpolants from scipy
        spls = [
            CubicHermiteSpline(t, y, yp, axis=1)
            for t, y, yp in zip(sol.all_ts, sol.all_ys, sol.all_yps, strict=False)
        ]

        def spl(t):
            t = np.array(t)
            out = np.zeros(len(t))
            for i, spl in enumerate(spls):
                t0 = sol.all_ts[i][0]
                tf = sol.all_ts[i][-1]

                mask = t >= t0
                # Extrapolation is allowed for the final solution
                if i < len(spls) - 1:
                    mask &= t <= tf

                out[mask] = spl(t[mask]).flatten()
            return out

        t0 = sol.t[0]
        tf = sol.t[-1]

        # Test extrapolation before the first solution time
        t_left_extrap = t0 - 1
        with pytest.raises(
            ValueError, match=r"interpolation points must be greater than"
        ):
            processed_var(t_left_extrap)

        # Test extrapolation after the last solution time
        t_right_extrap = [tf + 1]
        np.testing.assert_almost_equal(
            spl(t_right_extrap),
            processed_var(t_right_extrap, fill_value="extrapolate"),
            decimal=8,
        )

        t_dense = np.linspace(t0, tf + 1, 1000)
        np.testing.assert_almost_equal(
            spl(t_dense),
            processed_var(t_dense, fill_value="extrapolate"),
            decimal=8,
        )

        t_extended = np.union1d(sol.t, sol.t[-1] + 1)
        np.testing.assert_almost_equal(
            spl(t_extended),
            processed_var(t_extended, fill_value="extrapolate"),
            decimal=8,
        )

        ## Unsorted arrays
        t_unsorted = np.array([0.5, 0.4, 0.6, 0, 1])
        idxs_sort = np.argsort(t_unsorted)
        t_sorted = np.sort(t_unsorted)

        y_sorted = processed_var(t_sorted)

        idxs_unsort = np.zeros_like(idxs_sort)
        idxs_unsort[idxs_sort] = np.arange(len(t_unsorted))

        # Check that the unsorted and sorted arrays are the same
        assert np.all(t_sorted == t_unsorted[idxs_sort])

        y_unsorted = processed_var(t_unsorted)

        # Check that the unsorted and sorted arrays are the same
        assert np.all(y_unsorted == y_sorted[idxs_unsort])

    @pytest.mark.parametrize("hermite_interp", _hermite_args)
    def test_unsorted_t_query_returns_query_order(self, hermite_interp):
        t = pybamm.t
        y = pybamm.StateVector(slice(0, 1))
        var = t * y
        model = pybamm.BaseModel()
        t_sol = np.linspace(0, 1)
        y_sol = np.array([np.linspace(0, 5)])
        yp_sol = self._get_yps(y_sol, hermite_interp, values=5)
        var_casadi = to_casadi(var, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )

        t_unsorted = np.array([0.9, 0.3, 0.6])
        # var = t * y = 5 t^2; atol covers linear-interp error on the xr route
        np.testing.assert_allclose(
            processed_var(t_unsorted), 5 * t_unsorted**2, atol=2e-3
        )

    def test_as_computed_0D(self):
        # 0D
        t = pybamm.t
        y = pybamm.StateVector(slice(0, 1))
        var = t * y
        model = pybamm.BaseModel()
        t_sol = np.linspace(0, 1)
        y_sol = np.array([np.linspace(0, 5)])
        yp_sol = self._get_yps(y_sol, False)
        var_casadi = to_casadi(var, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )
        computed_var = processed_var.as_computed()

        np.testing.assert_array_equal(computed_var.entries, t_sol * y_sol[0])

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_scalar_time_integral(self, convert_to_format):
        model = pybamm.BaseModel()
        model.convert_to_format = convert_to_format
        y = pybamm.Variable("y")
        model.rhs = {y: 0 * y}
        model.initial_conditions = {y: 1}
        model.variables["twice integral"] = 2 * pybamm.ExplicitTimeIntegral(
            pybamm.Scalar(2), pybamm.Scalar(0)
        )

        solution = pybamm.IDAKLUSolver().solve(
            model, [0, 2], t_interp=np.array([0.0, 1.0, 2.0])
        )

        np.testing.assert_allclose(solution["twice integral"](), [8.0])

    def test_as_computed_with_sensitivities(self):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        a = pybamm.InputParameter("a")
        model.rhs = {y: 0 * y}
        model.initial_conditions = {y: 1}
        model.variables = {"a times y": a * y}

        solution = pybamm.IDAKLUSolver().solve(
            model,
            [0, 1],
            inputs={"a": 2.0},
            calculate_sensitivities=True,
            t_interp=np.array([0, 1]),
        )
        processed_var = solution["a times y"]

        computed_var = processed_var.as_computed()

        np.testing.assert_array_equal(computed_var.entries, np.array([2.0, 2.0]))
        np.testing.assert_array_equal(
            computed_var.sensitivities["a"], np.array([1.0, 1.0])
        )

    def test_as_computed_1D(self):
        var = pybamm.Variable("var", domain=["negative electrode", "separator"])
        x = pybamm.SpatialVariable("x", domain=["negative electrode", "separator"])

        disc = tests.get_discretisation_for_testing()
        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        var_sol = disc.process_symbol(var)
        t_sol = np.linspace(0, 1)
        y_sol = x_sol[:, np.newaxis] * (5 * t_sol)
        yp_sol = self._get_yps(y_sol, False, values=5)

        var_casadi = to_casadi(var_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )

        computed_var = processed_var.as_computed()

        # 2 vectors
        np.testing.assert_allclose(
            computed_var(t_sol, x_sol), y_sol, rtol=1e-7, atol=1e-6
        )
        # 1 vector, 1 scalar
        np.testing.assert_allclose(
            computed_var(0.5, x_sol), 2.5 * x_sol, rtol=1e-7, atol=1e-6
        )
        np.testing.assert_allclose(
            computed_var(t_sol, x_sol[-1]),
            x_sol[-1] * np.linspace(0, 5),
            rtol=1e-7,
            atol=1e-6,
        )
        # 2 scalars
        np.testing.assert_allclose(
            computed_var(0.5, x_sol[-1]), 2.5 * x_sol[-1], rtol=1e-7, atol=1e-6
        )

    def test_as_computed_2D(self):
        var = pybamm.Variable(
            "var",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )
        x = pybamm.SpatialVariable("x", domain=["negative electrode"])
        r = pybamm.SpatialVariable(
            "r",
            domain=["negative particle"],
            auxiliary_domains={"secondary": ["negative electrode"]},
        )

        disc = tests.get_p2d_discretisation_for_testing()
        disc.set_variable_slices([var])
        x_sol = disc.process_symbol(x).entries[:, 0]
        r_sol = disc.process_symbol(r).entries[:, 0]
        # Keep only the first iteration of entries
        r_sol = r_sol[: len(r_sol) // len(x_sol)]
        var_sol = disc.process_symbol(var)
        t_sol = np.linspace(0, 1)
        # Varies in space, so a round trip that transposes r and x cannot pass
        y_sol = np.linspace(1, 2, len(x_sol) * len(r_sol))[:, np.newaxis] * t_sol
        yp_sol = self._get_yps(y_sol, False)

        var_casadi = to_casadi(var_sol, y_sol)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol),
        )

        computed_var = processed_var.as_computed()
        np.testing.assert_array_equal(computed_var.entries, processed_var.entries)
        # 3 vectors
        np.testing.assert_array_equal(
            computed_var(t_sol, x_sol, r_sol).shape, (10, 40, 50)
        )
        np.testing.assert_allclose(
            computed_var(t_sol, x_sol, r_sol),
            processed_var(t=t_sol, x=x_sol, r=r_sol),
            rtol=1e-7,
            atol=1e-6,
        )
        # 2 vectors, 1 scalar
        np.testing.assert_array_equal(computed_var(0.5, x_sol, r_sol).shape, (10, 40))
        np.testing.assert_array_equal(computed_var(t_sol, 0.2, r_sol).shape, (10, 50))
        np.testing.assert_array_equal(computed_var(t_sol, x_sol, 0.5).shape, (40, 50))
        # 1 vectors, 2 scalar
        np.testing.assert_array_equal(computed_var(0.5, 0.2, r_sol).shape, (10,))
        np.testing.assert_array_equal(computed_var(0.5, x_sol, 0.5).shape, (40,))
        np.testing.assert_array_equal(computed_var(t_sol, 0.2, 0.5).shape, (50,))
        # 3 scalars
        np.testing.assert_array_equal(computed_var(0.2, 0.2, 0.2).shape, ())

    def test_as_computed_3D(self):
        disc = tests.get_size_distribution_disc_for_testing(xpts=5, rpts=6, Rpts=7)
        var = pybamm.Variable(
            "var",
            domain=["negative particle"],
            auxiliary_domains={
                "secondary": ["negative particle size"],
                "tertiary": ["negative electrode"],
            },
        )
        x_sol = disc.mesh["negative electrode"].nodes
        disc.set_variable_slices([var])

        Nx = len(x_sol)
        R_sol = disc.mesh["negative particle size"].nodes
        r_sol = disc.mesh["negative particle"].nodes
        var_sol = disc.process_symbol(var)
        t_sol = np.linspace(0, 1)
        # Varies in space, so a round trip that reorders r, R and x cannot pass
        n_space = len(x_sol) * len(R_sol) * len(r_sol)
        y_sol = np.linspace(1, 2, n_space)[:, np.newaxis] * t_sol
        yp_sol = self._get_yps(y_sol, False)

        var_casadi = to_casadi(var_sol, y_sol)
        geometry_options = {"options": {"particle size": "distribution"}}
        model = tests.get_base_model_with_battery_geometry(**geometry_options)
        processed_var = pybamm.process_variable(
            "test",
            [var_sol],
            [var_casadi],
            self._sol_default(t_sol, y_sol, yp_sol, model),
        )
        computed_var = processed_var.as_computed()
        np.testing.assert_array_equal(computed_var.entries, processed_var.entries)

        # 4 vectors
        np.testing.assert_array_equal(
            computed_var(t=t_sol, x=x_sol, R=R_sol, r=r_sol).shape, (6, 7, Nx, 50)
        )

    def test_solution_at_inputs_on_combined_symbolic_mesh(self):
        domains = ["negative electrode", "separator", "positive electrode"]
        lengths = dict(zip(domains, [1.0, 2.0, 3.0], strict=True))
        input_names = dict(zip(domains, ["L_n", "L_s", "L_p"], strict=True))
        x = pybamm.SpatialVariable("x", domain=domains, coord_sys="cartesian")
        c = pybamm.Variable("c", domain=domains)
        model = pybamm.BaseModel()
        model.rhs = {c: pybamm.Scalar(0)}
        model.initial_conditions = {c: x}
        model.variables = {"c": c}

        def solve(symbolic):
            geometry = {}
            start = 0
            for domain in domains:
                if symbolic:
                    length = pybamm.InputParameter(input_names[domain])
                else:
                    length = lengths[domain]
                geometry[domain] = {x: {"min": start, "max": start + length}}
                start = start + length
            submesh_type = (
                pybamm.SymbolicUniform1DSubMesh if symbolic else pybamm.Uniform1DSubMesh
            )
            simulation = pybamm.Simulation(
                model,
                geometry=geometry,
                submesh_types=dict.fromkeys(domains, submesh_type),
                var_pts={x: 2},
                spatial_methods=dict.fromkeys(domains, pybamm.FiniteVolume()),
            )
            inputs = {input_names[domain]: lengths[domain] for domain in domains}
            return simulation.solve([0, 1], inputs=inputs)["c"]

        symbolic = solve(True)
        numeric = solve(False)
        query = np.linspace(0, sum(lengths.values()), 7)
        np.testing.assert_allclose(
            symbolic(t=1, x=query), numeric(t=1, x=query), rtol=1e-12
        )
        np.testing.assert_allclose(symbolic.mesh.edges, numeric.mesh.edges, rtol=1e-15)

    def test_as_computed_spatial_time_integral(self):
        model = pybamm.lithium_ion.SPM()
        name = "Time-integrated electrolyte concentration [mol.m-3.s]"
        model.variables[name] = pybamm.ExplicitTimeIntegral(
            model.variables["Electrolyte concentration [mol.m-3]"], pybamm.Scalar(0)
        )
        solution = pybamm.Simulation(model).solve([0, 600])
        variable = solution[name]

        computed = variable.as_computed()

        x = np.linspace(0, 1e-4, 5)
        np.testing.assert_array_equal(computed(), variable())
        np.testing.assert_allclose(computed(x=x), variable(x=x), rtol=1e-12)

    def test_processed_variable_unstructured_3d_pouch(self):
        from pybamm.meshes.scikit_fem_submeshes_3d import ScikitFemGenerator3D

        x = pybamm.SpatialVariable(
            "x", domain=["current collector"], coord_sys="cartesian"
        )
        y = pybamm.SpatialVariable(
            "y", domain=["current collector"], coord_sys="cartesian"
        )
        z = pybamm.SpatialVariable(
            "z", domain=["current collector"], coord_sys="cartesian"
        )

        geometry = {
            "current collector": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                y: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            }
        }

        submesh_types = {
            "current collector": ScikitFemGenerator3D(geom_type="pouch", h=0.3)
        }
        var_pts = {x: None, y: None, z: None}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        spatial_methods = {"current collector": pybamm.ScikitFiniteElement3D()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        var = pybamm.Variable("var", domain=["current collector"])
        disc.set_variable_slices([var])
        var_disc = disc.process_symbol(var)

        t_sol = np.linspace(0, 1, 10)
        y_sol = np.ones((var_disc.shape[0], len(t_sol))) * np.linspace(0, 5, len(t_sol))

        var_casadi = to_casadi(var_disc, y_sol)
        model = pybamm.BaseModel()
        model._geometry = geometry

        solution = pybamm.Solution(t_sol, y_sol, model, {})

        processed_var = pybamm.ProcessedVariableUnstructured(
            "test", [var_disc], [var_casadi], solution
        )

        assert processed_var.dimensions == 3
        assert processed_var._time_interpolator is None

        processed_var.initialise()
        assert processed_var.entries_raw_initialized
        assert processed_var._time_interpolator is not None

        nodes = var_disc.mesh.nodes
        x_test = nodes[:5, 0]
        y_test = nodes[:5, 1]
        z_test = nodes[:5, 2]

        result_scalar_t = processed_var(0.5, x=x_test, y=y_test, z=z_test)
        assert result_scalar_t.shape == (5,)

        result_vector_t = processed_var(t_sol[:3], x=x_test, y=y_test, z=z_test)
        assert result_vector_t.shape == (5, 3)

        result_no_coords = processed_var(0.5)
        assert result_no_coords.shape == (var_disc.mesh.npts,)

    def test_processed_variable_unstructured_scalar_vs_vector_time(self):
        from pybamm.meshes.scikit_fem_submeshes_3d import ScikitFemGenerator3D

        x = pybamm.SpatialVariable(
            "x", domain=["current collector"], coord_sys="cartesian"
        )
        y = pybamm.SpatialVariable(
            "y", domain=["current collector"], coord_sys="cartesian"
        )
        z = pybamm.SpatialVariable(
            "z", domain=["current collector"], coord_sys="cartesian"
        )

        geometry = {
            "current collector": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                y: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            }
        }

        submesh_types = {
            "current collector": ScikitFemGenerator3D(geom_type="pouch", h=0.3)
        }
        var_pts = {x: None, y: None, z: None}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        spatial_methods = {"current collector": pybamm.ScikitFiniteElement3D()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        var = pybamm.Variable("var", domain=["current collector"])
        disc.set_variable_slices([var])
        var_disc = disc.process_symbol(var)

        t_sol = np.array([0.0, 0.5, 1.0])
        y_sol = np.ones((var_disc.shape[0], len(t_sol))) * np.array([1, 2, 3])

        var_casadi = to_casadi(var_disc, y_sol)
        model = pybamm.BaseModel()
        model._geometry = geometry

        solution = pybamm.Solution(t_sol, y_sol, model, {})

        processed_var = pybamm.ProcessedVariableUnstructured(
            "test", [var_disc], [var_casadi], solution
        )

        nodes = var_disc.mesh.nodes
        x_test = nodes[:3, 0]
        y_test = nodes[:3, 1]
        z_test = nodes[:3, 2]

        result_scalar_int = processed_var(0, x=x_test, y=y_test, z=z_test)
        assert isinstance(0, int)
        assert result_scalar_int.shape == (3,)

        result_scalar_float = processed_var(0.0, x=x_test, y=y_test, z=z_test)
        assert isinstance(0.0, float)
        assert result_scalar_float.shape == (3,)

        result_vector = processed_var(
            np.array([0.0, 0.5]), x=x_test, y=y_test, z=z_test
        )
        assert result_vector.shape == (3, 2)

    def test_processed_variable_unstructured_fill_value(self):
        from pybamm.meshes.scikit_fem_submeshes_3d import ScikitFemGenerator3D

        x = pybamm.SpatialVariable(
            "x", domain=["current collector"], coord_sys="cartesian"
        )
        y = pybamm.SpatialVariable(
            "y", domain=["current collector"], coord_sys="cartesian"
        )
        z = pybamm.SpatialVariable(
            "z", domain=["current collector"], coord_sys="cartesian"
        )

        geometry = {
            "current collector": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                y: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            }
        }

        submesh_types = {
            "current collector": ScikitFemGenerator3D(geom_type="pouch", h=0.3)
        }
        var_pts = {x: None, y: None, z: None}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        spatial_methods = {"current collector": pybamm.ScikitFiniteElement3D()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        var = pybamm.Variable("var", domain=["current collector"])
        disc.set_variable_slices([var])
        var_disc = disc.process_symbol(var)

        t_sol = np.array([0])
        y_sol = np.ones((var_disc.shape[0], 1))

        var_casadi = to_casadi(var_disc, y_sol)
        model = pybamm.BaseModel()
        model._geometry = geometry

        solution = pybamm.Solution(t_sol, y_sol, model, {})

        processed_var = pybamm.ProcessedVariableUnstructured(
            "test", [var_disc], [var_casadi], solution
        )

        x_outside = np.array([2.0])
        y_outside = np.array([2.0])
        z_outside = np.array([2.0])

        result_default = processed_var(0, x=x_outside, y=y_outside, z=z_outside)
        assert np.isnan(result_default)

        result_custom = processed_var(
            0, x=x_outside, y=y_outside, z=z_outside, fill_value=999
        )
        assert result_custom == 999

    def test_processed_variable_unstructured_shape_method(self):
        from pybamm.meshes.scikit_fem_submeshes_3d import ScikitFemGenerator3D

        x = pybamm.SpatialVariable(
            "x", domain=["current collector"], coord_sys="cartesian"
        )
        y = pybamm.SpatialVariable(
            "y", domain=["current collector"], coord_sys="cartesian"
        )
        z = pybamm.SpatialVariable(
            "z", domain=["current collector"], coord_sys="cartesian"
        )

        geometry = {
            "current collector": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                y: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            }
        }

        submesh_types = {
            "current collector": ScikitFemGenerator3D(geom_type="pouch", h=0.3)
        }
        var_pts = {x: None, y: None, z: None}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        spatial_methods = {"current collector": pybamm.ScikitFiniteElement3D()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        var = pybamm.Variable("var", domain=["current collector"])
        disc.set_variable_slices([var])
        var_disc = disc.process_symbol(var)

        t_sol = np.linspace(0, 1, 5)
        y_sol = np.ones((var_disc.shape[0], len(t_sol)))

        var_casadi = to_casadi(var_disc, y_sol)
        model = pybamm.BaseModel()
        model._geometry = geometry

        solution = pybamm.Solution(t_sol, y_sol, model, {})

        processed_var = pybamm.ProcessedVariableUnstructured(
            "test", [var_disc], [var_casadi], solution
        )

        shape = processed_var._shape(t_sol)
        assert shape == [var_disc.mesh.npts, len(t_sol)]

    def test_processed_variable_unstructured_time_integral(self):
        from pybamm.meshes.scikit_fem_submeshes_3d import ScikitFemGenerator3D

        x = pybamm.SpatialVariable(
            "x", domain=["current collector"], coord_sys="cartesian"
        )
        y = pybamm.SpatialVariable(
            "y", domain=["current collector"], coord_sys="cartesian"
        )
        z = pybamm.SpatialVariable(
            "z", domain=["current collector"], coord_sys="cartesian"
        )

        geometry = {
            "current collector": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                y: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            }
        }

        submesh_types = {
            "current collector": ScikitFemGenerator3D(geom_type="pouch", h=0.3)
        }
        var_pts = {x: None, y: None, z: None}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        spatial_methods = {"current collector": pybamm.ScikitFiniteElement3D()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        var = pybamm.Variable("var", domain=["current collector"])
        disc.set_variable_slices([var])
        var_disc = disc.process_symbol(var)

        t_sol = np.linspace(0, 1, 5)
        y_sol = np.ones((var_disc.shape[0], len(t_sol)))

        var_casadi = to_casadi(var_disc, y_sol)
        model = pybamm.BaseModel()
        model._geometry = geometry

        solution = pybamm.Solution(t_sol, y_sol, model, {})

        processed_var = pybamm.ProcessedVariableUnstructured(
            "test", [var_disc], [var_casadi], solution
        )

        assert processed_var.time_integral is None

        time_integral = pybamm.ProcessedVariableTimeIntegral(
            method="simpson",
            sum_node=True,
            initial_condition=np.zeros(var_disc.shape[0]),
            discrete_times=t_sol,
        )

        processed_var_with_integral = pybamm.ProcessedVariableUnstructured(
            "test", [var_disc], [var_casadi], solution, time_integral=time_integral
        )

        assert processed_var_with_integral.time_integral is time_integral

    def test_process_variable_regular_mesh_fallback(self):
        var = pybamm.Variable("var", domain=["negative electrode"])

        disc = tests.get_discretisation_for_testing()
        disc.set_variable_slices([var])
        var_sol = disc.process_symbol(var)

        t_sol = np.array([0, 1])
        y_sol = np.ones((var_sol.shape[0], 2))

        var_casadi = to_casadi(var_sol, y_sol)

        model = tests.get_base_model_with_battery_geometry()
        solution = pybamm.Solution(t_sol, y_sol, model, {})

        processed_var = pybamm.process_variable(
            "test", [var_sol], [var_casadi], solution
        )

        assert not isinstance(processed_var, pybamm.ProcessedVariableUnstructured)

    def test_process_variable_unstructured_detection(self):
        from pybamm.meshes.scikit_fem_submeshes_3d import ScikitFemGenerator3D

        x = pybamm.SpatialVariable(
            "x", domain=["current collector"], coord_sys="cartesian"
        )
        y = pybamm.SpatialVariable(
            "y", domain=["current collector"], coord_sys="cartesian"
        )
        z = pybamm.SpatialVariable(
            "z", domain=["current collector"], coord_sys="cartesian"
        )

        geometry = {
            "current collector": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                y: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            }
        }

        submesh_types = {
            "current collector": ScikitFemGenerator3D(geom_type="pouch", h=0.3)
        }
        var_pts = {x: None, y: None, z: None}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        spatial_methods = {"current collector": pybamm.ScikitFiniteElement3D()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        var = pybamm.Variable("var", domain=["current collector"])
        disc.set_variable_slices([var])
        var_disc = disc.process_symbol(var)

        t_sol = np.array([0, 1])
        y_sol = np.ones((var_disc.shape[0], 2))

        var_casadi = to_casadi(var_disc, y_sol)
        model = pybamm.BaseModel()
        model._geometry = geometry

        solution = pybamm.Solution(t_sol, y_sol, model, {})

        processed_var = pybamm.process_variable(
            "test", [var_disc], [var_casadi], solution
        )

        assert isinstance(processed_var, pybamm.ProcessedVariableUnstructured)

    @staticmethod
    def _scalar_variable():
        """A scalar variable, its CasADi function and a solution to read it from."""
        var = pybamm.t * pybamm.StateVector(slice(0, 1))
        t_sol = np.linspace(0, 1)
        y_sol = np.array([np.linspace(0, 5)])
        solution = pybamm.Solution(t_sol, y_sol, pybamm.BaseModel(), {})
        return var, to_casadi(var, y_sol), solution

    def test_base_variables_casadi_is_removed(self):
        var, var_casadi, solution = self._scalar_variable()
        with pytest.raises(TypeError, match=r"base_variables_casadi"):
            pybamm.ProcessedVariable(
                "test", [var], base_variables_casadi=[var_casadi], solution=solution
            )
        processed_var = pybamm.process_variable("test", [var], [var_casadi], solution)
        assert not hasattr(processed_var, "base_variables_casadi")


class TestProcessedVariableUnstructuredFVM:
    @staticmethod
    def _make_setup(dim=2, n=6):
        from pybamm.meshes.unstructured_submesh import UnstructuredMeshGenerator

        domain = "negative electrode"
        x = pybamm.SpatialVariable("x_n", domain=[domain], coord_sys="cartesian")
        if dim == 2:
            z = pybamm.SpatialVariable(
                "z_2d", domain=[domain], coord_sys="cartesian", direction="tb"
            )
            geometry = {
                domain: {x: {"min": 0.0, "max": 1.0}, z: {"min": 0.0, "max": 1.0}}
            }
            var_pts = {x: n, z: n}
        else:
            y = pybamm.SpatialVariable("y", domain=[domain], coord_sys="cartesian")
            z = pybamm.SpatialVariable("z", domain=[domain], coord_sys="cartesian")
            geometry = {
                domain: {
                    x: {"min": 0.0, "max": 1.0},
                    y: {"min": 0.0, "max": 1.0},
                    z: {"min": 0.0, "max": 1.0},
                }
            }
            var_pts = {x: n, y: n, z: n}

        mesh = pybamm.Mesh(geometry, {domain: UnstructuredMeshGenerator()}, var_pts)
        disc = pybamm.Discretisation(mesh, {domain: pybamm.FiniteVolumeUnstructured()})
        var = pybamm.Variable("u", domain=[domain])
        disc.set_variable_slices([var])
        var_disc = disc.process_symbol(var)
        return geometry, mesh[domain], disc, var, var_disc

    def _make_pv(self, var_disc, geometry, t_sol, y_sol):
        var_casadi = to_casadi(var_disc, y_sol)
        model = pybamm.BaseModel()
        model._geometry = geometry
        solution = pybamm.Solution(t_sol, y_sol, model, {})
        return pybamm.process_variable("u", [var_disc], [var_casadi], solution)

    def test_2d_dispatch_and_interpolation(self):
        geometry, submesh, _, _, var_disc = self._make_setup(dim=2)
        centroid_x = submesh.cell_centroids[:, 0]
        t_sol = np.linspace(0, 1, 5)
        y_sol = centroid_x[:, np.newaxis] * (1 + t_sol)[np.newaxis, :]

        pv = self._make_pv(var_disc, geometry, t_sol, y_sol)
        assert isinstance(pv, pybamm.ProcessedVariableUnstructuredFVM)
        assert pv.dimensions == 2

        # At solver times with no spatial coords: raw cell data
        np.testing.assert_allclose(pv(t_sol), y_sol, rtol=1e-12)

        # Linear time interpolation between solver times
        np.testing.assert_allclose(pv(0.5).ravel(), centroid_x * 1.5, rtol=1e-10)

        # Spatial interpolation reproduces the linear field in the interior
        x_q = np.linspace(0.4, 0.6, 3)
        z_q = np.linspace(0.4, 0.6, 3)
        result = pv(0.5, x=x_q, z=z_q)
        assert result.shape == (3, 3)
        expected = 1.5 * x_q[:, np.newaxis] * np.ones((1, 3))
        np.testing.assert_allclose(result, expected, rtol=1e-8)

        # Vector time: interpolation per time slice, time on the last axis
        result_t = pv(t_sol[:2], x=x_q, z=z_q)
        assert result_t.shape == (3, 3, 2)
        np.testing.assert_allclose(
            result_t[..., 0], x_q[:, np.newaxis] * np.ones((1, 3)), rtol=1e-8
        )

    def test_2d_outside_domain_is_nan(self):
        geometry, submesh, _, _, var_disc = self._make_setup(dim=2, n=3)
        t_sol = np.array([0.0, 1.0])
        y_sol = np.ones((submesh.npts, 2))
        pv = self._make_pv(var_disc, geometry, t_sol, y_sol)

        outside = pv(0.5, x=np.array([-0.5]), z=np.array([0.5]))
        assert np.isnan(outside).all()
        # Second call goes through the cached boundary mask
        outside_again = pv(0.5, x=np.array([-0.5]), z=np.array([0.5]))
        assert np.isnan(outside_again).all()
        inside = pv(0.5, x=np.array([0.5]), z=np.array([0.5]))
        np.testing.assert_allclose(inside, 1.0, rtol=1e-10)

    def test_call_coordinate_handling(self):
        geometry, submesh, _, _, var_disc = self._make_setup(dim=2)
        centroid_x = submesh.cell_centroids[:, 0]
        t_sol = np.linspace(0, 1, 5)
        y_sol = centroid_x[:, np.newaxis] * np.ones_like(t_sol)[np.newaxis, :]
        pv = self._make_pv(var_disc, geometry, t_sol, y_sol)

        # z only: x defaults to the domain midplane (0.5), not 0.0
        z_q = np.linspace(0.4, 0.6, 3)
        result = pv(0.5, z=z_q)
        assert result.shape == (1, 3)
        np.testing.assert_allclose(result, 0.5, rtol=1e-8)

        # length-1 time arrays keep the time axis; scalars drop it
        x_q = np.array([0.5])
        assert pv(np.array([0.5]), x=x_q, z=z_q).shape == (1, 3, 1)
        assert pv(0.5, x=x_q, z=z_q).shape == (1, 3)

        # fill_value replaces NaN outside the domain
        outside = pv(0.5, x=np.array([-0.5]), z=np.array([0.5]), fill_value=-7.0)
        np.testing.assert_allclose(outside, -7.0)

        # r/R are not unstructured coordinates
        with pytest.raises(ValueError, match="no r or R"):
            pv(0.5, r=np.array([0.5]))

        # y is not a 2D-mesh coordinate; silently ignoring it would return
        # midplane values for a query the user thinks is at y
        with pytest.raises(ValueError, match="no y coordinate"):
            pv(0.5, x=x_q, y=np.array([0.5]))

    def test_nan_time_slice_does_not_corrupt_others(self):
        # One all-NaN time step must propagate as NaN without triggering
        # nearest-neighbour refill of the valid time steps (rows are only
        # refilled when NaN in every column, the outside-hull signature).
        geometry, submesh, _, _, var_disc = self._make_setup(dim=2)
        centroid_x = submesh.cell_centroids[:, 0]
        t_sol = np.array([0.0, 1.0])
        y_sol = np.column_stack([centroid_x, np.full_like(centroid_x, np.nan)])
        pv = self._make_pv(var_disc, geometry, t_sol, y_sol)

        x_q = np.linspace(0.4, 0.6, 3)
        z_q = np.linspace(0.4, 0.6, 3)
        result = pv(t_sol, x=x_q, z=z_q)
        np.testing.assert_allclose(
            result[..., 0], x_q[:, np.newaxis] * np.ones((1, 3)), rtol=1e-8
        )
        assert np.isnan(result[..., 1]).all()

    def test_time_integral_raises(self):
        geometry, submesh, _, _, var_disc = self._make_setup(dim=2, n=3)
        t_sol = np.array([0.0, 1.0])
        y_sol = np.ones((submesh.npts, 2))
        var_casadi = to_casadi(var_disc, y_sol)
        model = pybamm.BaseModel()
        model._geometry = geometry
        solution = pybamm.Solution(t_sol, y_sol, model, {})
        time_integral = object()  # any non-None marker
        with pytest.raises(NotImplementedError, match="Time integrals"):
            pybamm.process_variable(
                "u", [var_disc], [var_casadi], solution, time_integral=time_integral
            )

    def test_vector_field_pv_interface(self):
        geometry, submesh, disc, _, _ = self._make_setup(dim=2, n=3)
        var = pybamm.Variable("u", domain=["negative electrode"])
        disc.set_variable_slices([var])
        grad_disc = disc.process_symbol(pybamm.grad(var))
        grad_disc = grad_disc.with_mesh(submesh)

        t_sol = np.array([0.0, 1.0])
        y_sol = np.ones((submesh.npts, 2))
        comp_casadi = [to_casadi(comp, y_sol) for comp in grad_disc.components]
        model = pybamm.BaseModel()
        model._geometry = geometry
        solution = pybamm.Solution(t_sol, y_sol, model, {})
        pv = pybamm.process_variable("grad u", [grad_disc], [comp_casadi], solution)

        assert isinstance(pv, pybamm.ProcessedVariableVectorFieldUnstructuredFVM)
        # entries and data return one array per component, not component 0
        assert isinstance(pv.entries, tuple)
        assert len(pv.entries) == 2
        assert isinstance(pv.data, tuple)
        # merging across solution segments is not supported: clear error
        with pytest.raises(NotImplementedError, match="merged across"):
            pv.update(pv, solution)

    def test_single_cell_mesh_variable_stays_spatial(self):
        # a one-cell mesh also evaluates to size 1, but it is a genuine
        # spatial variable and must not be routed to the 0D PV
        from pybamm.meshes.unstructured_submesh import UnstructuredSubMesh

        submesh = UnstructuredSubMesh(
            np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            ),
            np.array([[0, 1, 2, 3]]),
        )
        submesh.detect_box_boundaries()
        var_disc = pybamm.StateVector(slice(0, 1))
        var_disc = var_disc.with_mesh(submesh)
        t_sol = np.array([0.0, 1.0])
        y_sol = np.array([[1.0, 2.0]])
        var_casadi = to_casadi(var_disc, y_sol)
        model = pybamm.BaseModel()
        model._geometry = {"mesh": {}}
        solution = pybamm.Solution(t_sol, y_sol, model, {})
        pv = pybamm.process_variable("u", [var_disc], [var_casadi], solution)
        assert isinstance(pv, pybamm.ProcessedVariableUnstructuredFVM)

    def test_disconnected_component_is_not_masked(self):
        from pybamm.meshes.unstructured_submesh import (
            UnstructuredSubMesh,
            _make_quad_grid,
        )

        # two disjoint unit squares with a gap between x = 1 and x = 2
        nodes_a, elems_a = _make_quad_grid(np.linspace(0, 1, 3), np.linspace(0, 1, 3))
        nodes_b, elems_b = _make_quad_grid(np.linspace(2, 3, 3), np.linspace(0, 1, 3))
        nodes = np.vstack([nodes_a, nodes_b])
        elements = np.vstack([elems_a, elems_b + len(nodes_a)])
        submesh = UnstructuredSubMesh(nodes, elements)
        submesh.detect_box_boundaries()

        var_disc = pybamm.StateVector(slice(0, submesh.npts))
        var_disc = var_disc.with_mesh(submesh)
        t_sol = np.array([0.0, 1.0])
        y_sol = np.ones((submesh.npts, 2))
        geometry = {"domain": {}}
        pv = self._make_pv(var_disc, geometry, t_sol, y_sol)

        in_second_square = pv(0.5, x=np.array([2.5]), z=np.array([0.5]))
        np.testing.assert_allclose(in_second_square, 1.0, rtol=1e-10)
        in_gap = pv(0.5, x=np.array([1.5]), z=np.array([0.5]))
        assert np.isnan(in_gap).all()

    def test_auxiliary_domain_variable_raises(self):
        geometry, submesh, _, _, _ = self._make_setup(dim=2, n=3)
        # hand-build a repeated state vector, as an auxiliary-domain
        # variable's discretisation would produce
        repeats = 4
        var_disc = pybamm.StateVector(slice(0, submesh.npts * repeats))
        var_disc = var_disc.with_mesh(submesh)
        t_sol = np.array([0.0, 1.0])
        y_sol = np.ones((submesh.npts * repeats, 2))
        with pytest.raises(NotImplementedError, match="auxiliary domains"):
            self._make_pv(var_disc, geometry, t_sol, y_sol)

    def test_3d_dispatch_slices_and_mask(self):
        geometry, submesh, _, _, var_disc = self._make_setup(dim=3, n=3)
        t_sol = np.array([0.0, 1.0])
        # Spatially-constant field with linear time dependence: 7 * (1 + t)
        y_sol = 7.0 * np.ones((submesh.npts, 1)) * (1 + t_sol)[np.newaxis, :]
        pv = self._make_pv(var_disc, geometry, t_sol, y_sol)

        assert isinstance(pv, pybamm.ProcessedVariableUnstructuredFVM)
        assert pv.dimensions == 3

        # Scalar-time spatial query inside the domain
        result = pv(0.5, x=np.array([0.5]), y=np.array([0.5]), z=np.array([0.5]))
        assert result.shape == (1, 1, 1)
        np.testing.assert_allclose(result, 10.5, rtol=1e-10)

        # Vector time keeps time on the last axis
        result_t = pv(
            t_sol, x=np.array([0.3, 0.7]), y=np.array([0.5]), z=np.array([0.5])
        )
        assert result_t.shape == (2, 1, 1, 2)
        np.testing.assert_allclose(result_t[..., 0], 7.0, rtol=1e-10)
        np.testing.assert_allclose(result_t[..., 1], 14.0, rtol=1e-10)

        # Points outside the domain are masked (3D winding-number path)
        outside = pv(0.5, x=np.array([-1.0]), y=np.array([0.5]), z=np.array([0.5]))
        assert np.isnan(outside).all()

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_vector_field_via_solution_2d(self, convert_to_format):
        """Requesting a VectorField variable from a Solution goes through the
        per-component wiring and the unstructured vector-field PV."""
        geometry, submesh, disc, var, _ = self._make_setup(dim=2, n=4)
        domain = "negative electrode"

        flux = pybamm.VectorField(
            pybamm.PrimaryBroadcast(pybamm.Scalar(2), domain),
            pybamm.PrimaryBroadcast(pybamm.Scalar(-3), domain),
        )
        model = pybamm.BaseModel()
        model.rhs = {var: pybamm.Scalar(0)}
        model.initial_conditions = {var: pybamm.Scalar(0)}
        model.variables = {"u": var, "flux": flux}
        model_disc = disc.process_model(model, inplace=False)
        model_disc._geometry = geometry
        model_disc.convert_to_format = convert_to_format

        centroid_x = submesh.cell_centroids[:, 0]
        t_sol = np.array([0.0, 1.0])
        y_sol = centroid_x[:, np.newaxis] * (1 + t_sol)[np.newaxis, :]
        solution = pybamm.Solution(t_sol, y_sol, model_disc, {})

        scalar_pv = solution["u"]
        assert isinstance(scalar_pv, pybamm.ProcessedVariableUnstructuredFVM)

        flux_pv = solution["flux"]
        assert isinstance(flux_pv, pybamm.ProcessedVariableVectorFieldUnstructuredFVM)
        assert flux_pv.is_vector_field
        assert flux_pv.n_components == 2
        assert flux_pv.dimensions == 2
        # A rust model reads each component natively
        observer = {"casadi": "CasadiObserver", "rust": "NativeObserver"}
        for component in flux_pv._component_vars:
            assert type(component._observer).__name__ == observer[convert_to_format]

        # entries returns one array per component
        entries = flux_pv.entries
        assert isinstance(entries, tuple)
        np.testing.assert_allclose(entries[0], 2.0, rtol=1e-12)
        np.testing.assert_allclose(entries[1], -3.0, rtol=1e-12)

        # Calling returns one array per component
        comps = flux_pv(t=t_sol)
        assert isinstance(comps, tuple)
        assert len(comps) == 2
        np.testing.assert_allclose(comps[0], 2.0, rtol=1e-12)
        np.testing.assert_allclose(comps[1], -3.0, rtol=1e-12)

        # QuickPlot samples unstructured variables through the plotting helpers
        quick_plot = pybamm.QuickPlot(solution, ["u"])
        assert list(quick_plot._unstructured_grids[("u",)]) == ["x", "z"]
        pybamm.close_plots()

    @pytest.mark.parametrize("convert_to_format", ["casadi", "rust"])
    def test_vector_field_with_time_integral_raises(self, convert_to_format):
        geometry, _, disc, var, _ = self._make_setup(dim=2, n=4)
        one = pybamm.PrimaryBroadcast(pybamm.Scalar(1), "negative electrode")
        model = pybamm.BaseModel()
        model.rhs = {var: pybamm.Scalar(0)}
        model.initial_conditions = {var: pybamm.Scalar(0)}
        model.variables = {
            "u": var,
            "flux": pybamm.VectorField(
                2 * pybamm.ExplicitTimeIntegral(one, pybamm.Scalar(0)), one
            ),
        }
        model_disc = disc.process_model(model, inplace=False)
        model_disc._geometry = geometry
        model_disc.convert_to_format = convert_to_format
        t_sol = np.array([0.0, 1.0])
        solution = pybamm.Solution(
            t_sol, np.zeros((model_disc.len_rhs_and_alg, 2)), model_disc, {}
        )

        with pytest.raises(NotImplementedError, match=r"'flux'.*time integral"):
            solution["flux"]

    def test_vector_field_3d(self):
        geometry, submesh, disc, _, _ = self._make_setup(dim=3, n=3)
        domain = "negative electrode"

        flux = pybamm.VectorField(
            pybamm.PrimaryBroadcast(pybamm.Scalar(1), domain),
            pybamm.PrimaryBroadcast(pybamm.Scalar(2), domain),
            pybamm.PrimaryBroadcast(pybamm.Scalar(3), domain),
        )
        flux_disc = disc.process_symbol(flux)

        t_sol = np.array([0.0, 1.0])
        y_sol = np.ones((submesh.npts, 2))
        comp_casadi = [to_casadi(c, y_sol) for c in flux_disc.components]
        model = pybamm.BaseModel()
        model._geometry = geometry
        solution = pybamm.Solution(t_sol, y_sol, model, {})

        flux_pv = pybamm.process_variable("flux", [flux_disc], [comp_casadi], solution)
        assert isinstance(flux_pv, pybamm.ProcessedVariableVectorFieldUnstructuredFVM)
        assert flux_pv.dimensions == 3
        components = flux_pv(
            0.5, x=np.array([0.5]), y=np.array([0.5]), z=np.array([0.5])
        )
        assert len(components) == 3
        for value, component in zip([1.0, 2.0, 3.0], components, strict=True):
            np.testing.assert_allclose(component, value, rtol=1e-10)

    def test_2d_domain_with_hole_masks_hole(self):
        from pybamm.meshes.meshes import MeshGenerator
        from pybamm.meshes.unstructured_submesh import (
            UnstructuredSubMesh,
            _make_quad_grid,
        )

        class HoleGenerator(MeshGenerator):
            """3x3 quad grid on [0,1]^2 with the centre cell removed."""

            def __init__(self):
                self.submesh_type = UnstructuredSubMesh
                self.submesh_params = {}

            def __call__(self, lims, npts):
                nodes, elements = _make_quad_grid(
                    np.linspace(0, 1, 4), np.linspace(0, 1, 4)
                )
                centroids = nodes[elements].mean(axis=1)
                keep = ~(
                    np.isclose(centroids[:, 0], 0.5) & np.isclose(centroids[:, 1], 0.5)
                )
                sub = UnstructuredSubMesh(nodes, elements[keep])
                sub.detect_box_boundaries()
                return sub

        domain = "negative electrode"
        x = pybamm.SpatialVariable("x_n", domain=[domain], coord_sys="cartesian")
        z = pybamm.SpatialVariable(
            "z_2d", domain=[domain], coord_sys="cartesian", direction="tb"
        )
        geometry = {domain: {x: {"min": 0.0, "max": 1.0}, z: {"min": 0.0, "max": 1.0}}}
        mesh = pybamm.Mesh(geometry, {domain: HoleGenerator()}, {x: 3, z: 3})
        disc = pybamm.Discretisation(mesh, {domain: pybamm.FiniteVolumeUnstructured()})
        var = pybamm.Variable("u", domain=[domain])
        disc.set_variable_slices([var])
        var_disc = disc.process_symbol(var)

        submesh = mesh[domain]
        assert submesh.npts == 8
        t_sol = np.array([0.0, 1.0])
        y_sol = 3.0 * np.ones((submesh.npts, 2))
        pv = self._make_pv(var_disc, geometry, t_sol, y_sol)

        in_hole = pv(0.5, x=np.array([0.5]), z=np.array([0.5]))
        assert np.isnan(in_hole).all()
        in_domain = pv(0.5, x=np.array([1 / 6]), z=np.array([1 / 6]))
        np.testing.assert_allclose(in_domain, 3.0, rtol=1e-10)


class TestProcessedVariableSecondaryUnstructuredFVM:
    def test_call(self):
        pv = tests.get_secondary_unstructured_solution_for_testing()["field"]
        assert isinstance(pv, pybamm.ProcessedVariableSecondaryUnstructuredFVM)
        n_cells = pv.mesh.npts
        assert pv(t=0.5).shape == (2, n_cells)
        assert pv(t=[0.0, 1.0]).shape == (2, n_cells, 2)
        result = pv(t=0.5, x=[0.0, 0.25, 1.0], y=[1.0], z=[0.5])
        assert result.shape == (3, 1, 1)
        np.testing.assert_allclose(result, 1.0)
        assert np.isnan(pv(t=0.5, x=[2.0], y=[1.0], z=[0.5])).all()


class TestTimesBetweenSubSolutions:
    """Two solves of ``du/dt = -u / 2`` from ``u0`` joined; the first from u = 1."""

    _ROUTES = ["hermite", "linear", "output_variables"]

    @staticmethod
    def _solve(t0, t1, u0, route, discrete_times=None):
        """Also with "sum", u summed at ``discrete_times``, if they are given."""
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -0.5 * u}
        model.initial_conditions = {u: pybamm.InputParameter("u0")}
        model.variables = {"u": u}
        if discrete_times is not None:
            data = pybamm.DiscreteTimeData(
                discrete_times, np.zeros_like(discrete_times), "data"
            )
            model.variables["sum"] = pybamm.DiscreteTimeSum(u + data)
        output_variables = (
            list(model.variables) if route == "output_variables" else None
        )
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10, atol=1e-12, output_variables=output_variables
        )
        # Hermite data is stored only without t_interp
        t_interp = None if route == "hermite" else np.linspace(t0, t1, 101)
        return solver.solve(model, [t0, t1], t_interp=t_interp, inputs={"u0": u0})

    @pytest.mark.parametrize("route", _ROUTES)
    def test_a_read_at_a_split_takes_the_segment_holding_it(self, route):
        # The switch t > p splits the solve at p = 1, where v jumps by 1
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        switch = pybamm.t > pybamm.InputParameter("p")
        model.rhs = {u: -0.5 * u + switch}
        model.initial_conditions = {u: 1}
        model.variables = {"v": u + switch}
        output_variables = ["v"] if route == "output_variables" else None
        solver = pybamm.IDAKLUSolver(
            rtol=1e-10, atol=1e-12, output_variables=output_variables
        )
        t_interp = None if route == "hermite" else np.linspace(0, 2, 101)
        solution = solver.solve(model, [0, 2], t_interp=t_interp, inputs={"p": 1.0})
        v = solution["v"]
        after = np.nextafter(1.0, np.inf)

        tests.assert_sub_solutions_meet(solution)
        np.testing.assert_allclose(v(1.0), np.exp(-0.5), rtol=1e-8)
        np.testing.assert_allclose(v(after), np.exp(-0.5) + 1, rtol=1e-8)
        later = np.array([1.25, 1.5])
        np.testing.assert_array_equal(v(np.array([1.0, *later]))[1:], v(later))

    @pytest.mark.parametrize("route", _ROUTES)
    def test_a_time_in_a_longer_gap_has_no_value(self, route):
        # As when save_at_cycles drops the cycles in between
        solution = self._solve(0, 1, 1.0, route) + self._solve(3, 4, 1.0, route)
        u = solution["u"]

        values = u(np.array([3.5, 2.0, 0.5]))

        assert np.isnan(values[1])
        np.testing.assert_allclose(values[[0, 2]], np.exp(-0.25), rtol=1e-4)
        assert np.isnan(u(2.0))

    def test_a_solution_built_from_separate_time_arrays_has_a_gap(self):
        first = self._solve(0, 1, 1.0, "linear")
        later = self._solve(3, 4, 1.0, "linear")
        solution = pybamm.Solution(
            first.all_ts + later.all_ts,
            first.all_ys + later.all_ys,
            first.all_models + later.all_models,
            first.all_inputs + later.all_inputs,
        )

        assert np.isnan(solution["u"](2.0))

    def test_reducing_a_solution_preserves_gaps(self):
        times = np.array([0.5, 2.0])
        solution = self._solve(0, 1, 1.0, "hermite", times) + self._solve(
            3, 4, 1.0, "hermite", times
        )
        reduced = pybamm.IDAKLUSolver().reduce_solution(solution)

        assert np.isnan(reduced["u"](2.0))
        with pytest.raises(pybamm.SolverError, match=r"fall in a gap"):
            reduced["sum"]()

    @pytest.mark.parametrize("route", _ROUTES)
    def test_a_time_between_touching_solves_reads_between_their_stored_times(
        self, route
    ):
        # The join drops the later solve's first time, 1, for repeating the earlier's
        solution = self._solve(0, 1, 1.0, route) + self._solve(
            1, 2, np.exp(-0.5), route
        )
        u = solution["u"]
        t_after = solution.t[np.searchsorted(solution.t, 1.0, side="right")]
        between = (1.0 + t_after) / 2

        np.testing.assert_array_equal(solution._gaps, ())
        assert 1.0 < between < t_after
        np.testing.assert_allclose(u(between), (u(1.0) + u(t_after)) / 2, rtol=1e-12)
        np.testing.assert_allclose(u(between), np.exp(-0.5 * between), rtol=1e-5)
        np.testing.assert_allclose(
            u(np.array([0.5, between, 1.5]))[1], u(between), rtol=1e-12
        )

    @pytest.mark.parametrize("route", _ROUTES)
    @pytest.mark.parametrize(
        "times",
        [[0.5, 2.0, 3.5], [2.0, 3.5], [0.5, 2.0]],
        ids=["between terms", "before the only terms", "after the only terms"],
    )
    def test_a_discrete_time_in_a_longer_gap_raises(self, route, times):
        times = np.array(times)
        solution = self._solve(0, 1, 1.0, route, times) + self._solve(
            3, 4, 1.0, route, times
        )

        with pytest.raises(pybamm.SolverError, match=r"fall in a gap"):
            solution["sum"]()

    @pytest.mark.parametrize("route", ["hermite", "linear"])
    def test_a_discrete_sum_at_a_split_takes_the_segment_holding_it(self, route):
        # The switch t > p splits the solve at t = 3, a discrete time; the segment
        # ending there holds it, where the summand is still 0 before jumping to 1
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        z = pybamm.Variable("z")
        model.rhs = {y: -y}
        model.algebraic = {z: z - (pybamm.t > pybamm.InputParameter("p"))}
        model.initial_conditions = {y: 1, z: 0}
        times = np.array([1.0, 3.0, 4.0])
        data = pybamm.DiscreteTimeData(times, np.zeros_like(times), "data")
        model.variables = {"sum": pybamm.DiscreteTimeSum(z - data)}
        pybamm.Discretisation().process_model(model)
        # Hermite interpolation reads 4, which is not a solution time
        t_interp = None if route == "hermite" else np.array([0, 1, 3, 4, 5])
        solution = pybamm.IDAKLUSolver().solve(
            model, [0, 5], t_interp=t_interp, inputs={"p": 3.0}
        )

        tests.assert_sub_solutions_meet(solution)
        # z at t = 1, t = 3 and t = 4
        np.testing.assert_allclose(solution["sum"](), [0 + 0 + 1], atol=1e-8)

    @pytest.mark.parametrize("route", _ROUTES)
    def test_a_time_before_the_start_is_rejected_in_any_order(self, route):
        solution = self._solve(1, 2, 1.0, route)
        for times in (0.5, np.array([1.5, 0.5]), np.array([0.5, 1.5])):
            with pytest.raises(
                ValueError, match=r"greater than or equal to the initial"
            ):
                solution["u"](times)
