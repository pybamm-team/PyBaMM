#
# Tests for the base model class
#

import pickle
import random
import warnings

import numpy as np
import pytest
from scipy.sparse import block_diag, csr_matrix, issparse

import pybamm
from tests import (
    get_1p1d_discretisation_for_testing,
    get_2p1d_mesh_for_testing,
    get_discretisation_for_testing,
    get_mesh_for_testing,
)
from tests.shared import SpatialMethodForTesting, pickle_with_state


class _CustomOperatorMethod(pybamm.SpatialMethod):
    def boundary_mass_matrix(self, symbol, boundary_conditions):
        return pybamm.Scalar(1)

    def definite_integral_matrix(self, child, vector_type="row"):
        return pybamm.Scalar(1)

    def one_dimensional_integral(
        self, symbol, child, discretised_child, integration_domain, direction
    ):
        return pybamm.Scalar(1)

    def node_to_edge(self, discretised_symbol, method="arithmetic", direction="lr"):
        return pybamm.Scalar(1)

    def upwind_or_downwind(
        self, symbol, discretised_symbol, bcs, direction, tb_direction=None
    ):
        return pybamm.Scalar(1)


class _Custom2DSubMesh(pybamm.SubMesh):
    def __init__(self, npts_lr=2, npts_tb=2):
        super().__init__()
        self.dimension = 2
        self.npts_lr = npts_lr
        self.npts_tb = npts_tb
        self.npts = npts_lr * npts_tb


def _missing_operator_setup(case):
    if case == "upwind_downwind_finite_volume_2d":
        mesh = get_2p1d_mesh_for_testing(include_particles=False, ypts=4, zpts=3)
        with pytest.warns(DeprecationWarning, match=r"FiniteVolume2D is deprecated"):
            spatial_method = pybamm.FiniteVolume2D()
        disc = pybamm.Discretisation(mesh, {"current collector": spatial_method})
        variable = pybamm.Variable("var", domain="current collector")
        disc.set_variable_slices([variable])
        return disc, pybamm.UpwindDownwind("upwind", variable)

    if case in (
        "upwind_downwind_2d_finite_volume",
        "node_to_edge_2d_finite_volume",
    ):
        disc = pybamm.Discretisation(
            get_mesh_for_testing(), {"macroscale": pybamm.FiniteVolume()}
        )
    else:
        disc = get_discretisation_for_testing()
    variable = pybamm.Variable("var", domain=["negative electrode"])
    disc.set_variable_slices([variable])
    symbols = {
        "upwind_downwind": pybamm.UpwindDownwind("upwind", variable),
        "upwind_downwind_2d": pybamm.UpwindDownwind2D(variable, "upwind", "upwind"),
        "upwind_downwind_2d_finite_volume": pybamm.UpwindDownwind2D(
            variable, "upwind", "upwind"
        ),
        "node_to_edge_2d": pybamm.NodeToEdge2D(variable, "lr"),
        "node_to_edge_2d_finite_volume": pybamm.NodeToEdge2D(variable, "lr"),
        "one_dimensional_integral": pybamm.OneDimensionalIntegral(
            variable, ["negative electrode"], "lr"
        ),
        "boundary_mass": pybamm.BoundaryMass(variable),
        "definite_integral_vector": pybamm.DefiniteIntegralVector(variable),
    }
    return disc, symbols[case]


class TestDiscretise:
    def test_concatenate_in_order(self):
        a = pybamm.Variable("a")
        b = pybamm.Variable("b")
        c = pybamm.Variable("c")

        initial_conditions = {
            c: pybamm.Scalar(1),
            a: pybamm.Scalar(2),
            b: pybamm.Scalar(3),
        }

        # create discretisation
        disc = get_discretisation_for_testing()

        disc.y_slices = {c: [slice(0, 1)], a: [slice(2, 3)], b: [slice(3, 4)]}
        result = disc._concatenate_in_order(initial_conditions)

        assert isinstance(result, pybamm.Vector)
        np.testing.assert_array_equal(result.evaluate(), [[1], [2], [3]])

        initial_conditions = {a: pybamm.Scalar(2), b: pybamm.Scalar(3)}
        with pytest.raises(pybamm.ModelError):
            result = disc._concatenate_in_order(initial_conditions, check_complete=True)

    def test_no_mesh(self):
        disc = pybamm.Discretisation(None, None)
        assert disc._spatial_methods == {}

    def test_mesh_without_spatial_methods(self):
        with pytest.raises(
            pybamm.DiscretisationError,
            match=r"spatial_methods must be given with a mesh",
        ):
            pybamm.Discretisation(get_mesh_for_testing(), None)

    def test_process_model_without_mesh_needs_mesh_for_bcs(self):
        model = pybamm.BaseModel()
        a = pybamm.Variable("a")
        c = pybamm.Variable("c", domain=["negative electrode"])
        model.rhs = {a: pybamm.Scalar(1)}
        model.initial_conditions = {a: pybamm.Scalar(0)}
        model.boundary_conditions = {c: {"left": (pybamm.Scalar(0), "Neumann")}}
        model.variables = {"a": a}
        with pytest.raises(pybamm.DiscretisationError, match=r"has no mesh"):
            pybamm.Discretisation().process_model(model)

    def test_process_symbol_with_domain_without_mesh(self):
        with pytest.raises(pybamm.DiscretisationError, match=r"has no mesh"):
            pybamm.Discretisation().process_symbol(
                pybamm.Vector([1], domain="negative electrode")
            )

    def test_check_tab_conditions_without_mesh(self):
        symbol = pybamm.Variable("a", domain=["current collector"])
        bcs = {"negative tab": (pybamm.Scalar(0), "Neumann")}
        with pytest.raises(pybamm.DiscretisationError, match=r"has no mesh"):
            pybamm.Discretisation().check_tab_conditions(symbol, bcs)

    def test_symbol_without_primary_domain_needs_spatial_method(self):
        disc = pybamm.Discretisation()
        symbols = [
            pybamm.Broadcast(
                pybamm.Scalar(1),
                {"primary": []},
                broadcast_domain=[],
                broadcast_type="primary to nodes",
            ),
            pybamm.DeltaFunction(pybamm.Scalar(1), "left", []),
        ]
        for symbol in symbols:
            with pytest.raises(
                pybamm.DiscretisationError, match=r"has no primary domain"
            ):
                disc.process_symbol(symbol)

    @pytest.mark.parametrize(
        ("case", "method_name", "operator"),
        [
            ("upwind_downwind", "SpatialMethodForTesting", "upwind_or_downwind"),
            (
                "upwind_downwind_finite_volume_2d",
                "FiniteVolume2D",
                "upwind_or_downwind",
            ),
            ("upwind_downwind_2d", "SpatialMethodForTesting", "upwind_or_downwind"),
            (
                "upwind_downwind_2d_finite_volume",
                "FiniteVolume",
                "upwind_or_downwind",
            ),
            ("node_to_edge_2d", "SpatialMethodForTesting", "node_to_edge"),
            (
                "node_to_edge_2d_finite_volume",
                "FiniteVolume",
                "node_to_edge",
            ),
            (
                "one_dimensional_integral",
                "SpatialMethodForTesting",
                "one_dimensional_integral",
            ),
            ("boundary_mass", "SpatialMethodForTesting", "boundary_mass_matrix"),
            (
                "definite_integral_vector",
                "SpatialMethodForTesting",
                "definite_integral_matrix",
            ),
        ],
    )
    def test_spatial_method_without_operator(self, case, method_name, operator):
        disc, symbol = _missing_operator_setup(case)
        with pytest.raises(
            pybamm.DiscretisationError,
            match=rf"{method_name} does not implement {operator}",
        ):
            disc.process_symbol(symbol)

    @pytest.mark.parametrize(
        "case",
        [
            "upwind_downwind",
            "upwind_downwind_2d",
            "node_to_edge_2d",
            "one_dimensional_integral",
            "boundary_mass",
            "definite_integral_vector",
        ],
    )
    def test_custom_spatial_method_operator(self, case):
        mesh = get_mesh_for_testing()
        disc = pybamm.Discretisation(mesh, {"macroscale": _CustomOperatorMethod()})
        variable = pybamm.Variable("var", domain=["negative electrode"])
        disc.set_variable_slices([variable])
        symbols = {
            "upwind_downwind": pybamm.UpwindDownwind("upwind", variable),
            "upwind_downwind_2d": pybamm.UpwindDownwind2D(variable, "upwind", "upwind"),
            "node_to_edge_2d": pybamm.NodeToEdge2D(variable, "lr"),
            "one_dimensional_integral": pybamm.OneDimensionalIntegral(
                variable, ["negative electrode"], "lr"
            ),
            "boundary_mass": pybamm.BoundaryMass(variable),
            "definite_integral_vector": pybamm.DefiniteIntegralVector(variable),
        }
        result = disc.process_symbol(symbols[case])
        assert isinstance(result, pybamm.Scalar)
        assert result.value == 1

    def test_bounds_and_y_slices_explicit_not_set(self):
        disc = pybamm.Discretisation()
        with pytest.raises(pybamm.NotSetUpError, match=r"until set_variable_slices"):
            disc.bounds
        with pytest.raises(pybamm.NotSetUpError, match=r"until set_variable_slices"):
            disc.y_slices_explicit

    def test_old_pickle_keeps_bounds_and_y_slices_explicit(self):
        # Pickles from before they were properties hold them under their own names
        disc = pybamm.Discretisation()
        var = pybamm.Variable("var")
        bounds = (np.array([-1.0]), np.array([1.0]))
        slices = {var: [slice(0, 1)]}
        state = {**vars(disc), "bounds": bounds, "y_slices_explicit": slices}
        loaded = pickle.loads(pickle_with_state(pybamm.Discretisation, state))
        np.testing.assert_array_equal(loaded.bounds[0], bounds[0])
        np.testing.assert_array_equal(loaded.bounds[1], bounds[1])
        assert loaded.y_slices_explicit == slices
        assert "bounds" not in vars(loaded)
        assert "y_slices_explicit" not in vars(loaded)

    def test_add_internal_boundary_conditions(self):
        model = pybamm.BaseModel()
        c_e_n = pybamm.Variable("c_e_n", ["negative electrode"])
        c_e_s = pybamm.Variable("c_e_s", ["separator"])
        c_e_p = pybamm.Variable("c_e_p", ["positive electrode"])
        c_e = pybamm.concatenation(c_e_n, c_e_s, c_e_p)
        lbc = (pybamm.Scalar(0), "Neumann")
        rbc = (pybamm.Scalar(0), "Neumann")
        model.boundary_conditions = {c_e: {"left": lbc, "right": rbc}}

        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": SpatialMethodForTesting()}

        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.set_variable_slices([c_e_n, c_e_s, c_e_p])
        disc.bcs = disc.process_boundary_conditions(model)
        disc.set_internal_boundary_conditions(model)

        for child in c_e.children:
            assert child in disc.bcs

    def test_boundary_conditions_on_a_submesh_without_coord_sys(self):
        class BareSubMesh(pybamm.SubMesh):
            npts = 3

        mesh = get_mesh_for_testing()
        mesh["negative electrode"] = BareSubMesh()
        disc = pybamm.Discretisation(mesh, {"macroscale": SpatialMethodForTesting()})
        var = pybamm.Variable("var", domain="negative electrode")
        model = pybamm.BaseModel()
        model.boundary_conditions = {var: {"left": (pybamm.Scalar(0), "Neumann")}}
        with pytest.raises(
            AttributeError, match=r"'BareSubMesh' object has no attribute 'coord_sys'"
        ):
            disc.process_boundary_conditions(model)

    def test_internal_boundary_conditions_require_left_right(self):
        model = pybamm.BaseModel()
        c_e_n = pybamm.Variable("c_e_n", ["negative electrode"])
        c_e_s = pybamm.Variable("c_e_s", ["separator"])
        c_e_p = pybamm.Variable("c_e_p", ["positive electrode"])
        c_e = pybamm.concatenation(c_e_n, c_e_s, c_e_p)
        bc = (pybamm.Scalar(0), "Neumann")
        model.boundary_conditions = {c_e: {"top": bc, "bottom": bc}}

        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": SpatialMethodForTesting()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.set_variable_slices([c_e_n, c_e_s, c_e_p])
        disc.bcs = model.boundary_conditions
        # the base hook declines, so the legacy 1D-stack routine runs (and
        # raises here because it requires left/right BCs)
        assert (
            spatial_methods["macroscale"].set_internal_bcs_for_concat(
                disc, c_e, c_e.orphans, disc.bcs[c_e]
            )
            is None
        )
        with pytest.raises(pybamm.DiscretisationError, match="'left' and 'right'"):
            disc.set_internal_boundary_conditions(model)

    def test_custom_side_containing_tab_substring(self):
        # arbitrary mesh region tags containing "tab" (e.g. "tab_weld") must
        # not be routed into the legacy tab-condition check, which raises
        # ModelError outside the current-collector domain
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": SpatialMethodForTesting()}
        disc = pybamm.Discretisation(mesh, spatial_methods)
        var = pybamm.Variable("var", domain=["negative electrode"])
        disc.set_variable_slices([var])
        disc.bcs = {var: {"tab_region": (pybamm.Scalar(0), "Neumann")}}
        disc.process_symbol(var)

    def test_add_internal_boundary_conditions_symbolic(self):
        submesh_types = {
            "left domain": pybamm.SymbolicUniform1DSubMesh,
            "middle domain": pybamm.SymbolicUniform1DSubMesh,
            "right domain": pybamm.SymbolicUniform1DSubMesh,
        }
        spatial_methods = {
            "left domain": pybamm.FiniteVolume(),
            "middle domain": pybamm.FiniteVolume(),
            "right domain": pybamm.FiniteVolume(),
        }
        x_l = pybamm.SpatialVariable("x_l", ["left domain"], coord_sys="cartesian")
        x_m = pybamm.SpatialVariable("x_m", ["middle domain"], coord_sys="cartesian")
        x_r = pybamm.SpatialVariable("x_r", ["right domain"], coord_sys="cartesian")
        geometry = {
            "left domain": {x_l: {"min": 0, "max": 1}},
            "middle domain": {x_m: {"min": 1, "max": 2}},
            "right domain": {x_r: {"min": 2, "max": 3}},
        }
        var_pts = {x_l: 10, x_m: 10, x_r: 10}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        disc = pybamm.Discretisation(mesh, spatial_methods)

        model = pybamm.BaseModel()
        c_e_n = pybamm.Variable("c_e_n", domain=["left domain"])
        c_e_s = pybamm.Variable("c_e_s", domain=["middle domain"])
        c_e_p = pybamm.Variable("c_e_p", domain=["right domain"])
        c_e = pybamm.concatenation(c_e_n, c_e_s, c_e_p)
        lbc = (pybamm.Scalar(0), "Neumann")
        rbc = (pybamm.Scalar(0), "Neumann")
        model.boundary_conditions = {c_e: {"left": lbc, "right": rbc}}
        disc.bcs = model.boundary_conditions
        disc.set_variable_slices([c_e_n, c_e_s, c_e_p])
        disc.set_internal_boundary_conditions(model)

        for child in c_e.children:
            assert child in disc.bcs

    def test_discretise_slicing(self):
        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": pybamm.FiniteVolume()}
        disc = pybamm.Discretisation(mesh, spatial_methods)

        whole_cell = ["negative electrode", "separator", "positive electrode"]
        c = pybamm.Variable("c", domain=whole_cell)
        variables = [c]
        disc.set_variable_slices(variables)

        assert disc.y_slices == {c: [slice(0, 100)]}

        submesh = mesh[whole_cell]

        c_true = submesh.nodes**2
        y = c_true
        np.testing.assert_array_equal(y[disc.y_slices[c][0]], c_true)

        # Several variables
        d = pybamm.Variable("d", domain=whole_cell, bounds=(0, 1))
        jn = pybamm.Variable("jn", domain=["negative electrode"])
        variables = [c, d, jn]
        disc.set_variable_slices(variables)

        assert disc.y_slices == {
            c: [slice(0, 100)],
            d: [slice(100, 200)],
            jn: [slice(200, 240)],
        }
        np.testing.assert_array_equal(
            disc.bounds[0], [-np.inf] * 100 + [0] * 100 + [-np.inf] * 40
        )
        np.testing.assert_array_equal(
            disc.bounds[1], [np.inf] * 100 + [1] * 100 + [np.inf] * 40
        )
        d_true = 4 * submesh.nodes
        jn_true = mesh["negative electrode"].nodes ** 3
        y = np.concatenate([c_true, d_true, jn_true])
        np.testing.assert_array_equal(y[disc.y_slices[c][0]], c_true)
        np.testing.assert_array_equal(y[disc.y_slices[d][0]], d_true)
        np.testing.assert_array_equal(y[disc.y_slices[jn][0]], jn_true)

        # Variables with a concatenation
        js = pybamm.Variable("js", domain=["separator"])
        jp = pybamm.Variable("jp", domain=["positive electrode"])
        j = pybamm.concatenation(jn, js, jp)
        variables = [c, d, j]
        disc.set_variable_slices(variables)
        assert disc.y_slices == {
            c: [slice(0, 100)],
            d: [slice(100, 200)],
            jn: [slice(200, 240)],
            js: [slice(240, 265)],
            jp: [slice(265, 300)],
            j: [slice(200, 300)],
        }
        np.testing.assert_array_equal(
            disc.bounds[0], [-np.inf] * 100 + [0] * 100 + [-np.inf] * 100
        )
        np.testing.assert_array_equal(
            disc.bounds[1], [np.inf] * 100 + [1] * 100 + [np.inf] * 100
        )
        d_true = 4 * submesh.nodes
        jn_true = mesh["negative electrode"].nodes ** 3
        y = np.concatenate([c_true, d_true, jn_true])
        np.testing.assert_array_equal(y[disc.y_slices[c][0]], c_true)
        np.testing.assert_array_equal(y[disc.y_slices[d][0]], d_true)
        np.testing.assert_array_equal(y[disc.y_slices[jn][0]], jn_true)

        with pytest.raises(TypeError, match=r"y_slices should be"):
            disc.y_slices = 1

        # bounds with an InputParameter
        a = pybamm.InputParameter("a")
        b = pybamm.InputParameter("b")
        v = pybamm.Variable("v", domain=whole_cell, bounds=(a, b))
        disc.set_variable_slices([v])
        np.testing.assert_array_equal(disc.bounds[0], [-np.inf] * 100)
        np.testing.assert_array_equal(disc.bounds[1], [np.inf] * 100)

    def test_boundary_operator_time_derivative(self):
        var = pybamm.Variable("var", domain="negative electrode")
        surface_dot = pybamm.boundary_value(var, "left").diff(pybamm.t)
        flux_dot = pybamm.BoundaryGradient(var, "right").diff(pybamm.t)
        bcs = {var: {"left": (pybamm.t, "Dirichlet"), "right": (pybamm.t, "Neumann")}}
        mesh = get_mesh_for_testing(xpts=5)

        # extrapolating from the interior commutes with d/dt
        disc = pybamm.Discretisation(mesh, {"macroscale": pybamm.FiniteVolume()})
        disc.set_variable_slices([var])
        disc.bcs = bcs
        y_dot = np.arange(5.0)[:, np.newaxis]
        np.testing.assert_allclose(
            disc.process_symbol(surface_dot).evaluate(y_dot=y_dot), [[-0.5]]
        )

        # the boundary conditions of a time derivative are not available
        options = {"extrapolation": {"use bcs": True}}
        disc = pybamm.Discretisation(mesh, {"macroscale": pybamm.FiniteVolume(options)})
        disc.set_variable_slices([var])
        disc.bcs = bcs
        for symbol in [surface_dot, flux_dot]:
            with pytest.raises(NotImplementedError, match="use bcs"):
                disc.process_symbol(symbol)

    def test_process_symbol_base(self):
        # create discretisation
        mesh = get_mesh_for_testing()
        spatial_methods = {
            "macroscale": pybamm.SpatialMethod(),
            "negative particle": pybamm.SpatialMethod(),
            "positive particle": pybamm.SpatialMethod(),
            "current collector": pybamm.SpatialMethod(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)

        # variable
        var = pybamm.Variable("var")
        var_vec = pybamm.Variable("var vec", domain=["negative electrode"])
        disc.y_slices = {var: [slice(53)], var_vec: [slice(53, 93)]}
        var_disc = disc.process_symbol(var)
        assert isinstance(var_disc, pybamm.StateVector)
        assert var_disc.y_slices[0] == slice(0, 53)

        # variable dot
        var_dot = pybamm.VariableDot("var'")
        var_dot_disc = disc.process_symbol(var_dot)
        assert isinstance(var_dot_disc, pybamm.StateVectorDot)
        assert var_dot_disc.y_slices[0] == slice(0, 53)

        # the constant reference drops out of a time derivative
        var_ref = pybamm.Variable("var ref", scale=2, reference=3)
        disc.y_slices[var_ref] = [slice(93, 94)]
        var_ref_dot_disc = disc.process_symbol(var_ref.diff(pybamm.t))
        np.testing.assert_array_equal(
            var_ref_dot_disc.evaluate(y_dot=np.full(94, 5.0)), [[10.0]]
        )

        # scalar
        scal = pybamm.Scalar(5)
        scal_disc = disc.process_symbol(scal)
        assert isinstance(scal_disc, pybamm.Scalar)
        assert scal_disc.value == scal.value
        # vector
        vec = pybamm.Vector([1, 2, 3, 4])
        vec_disc = disc.process_symbol(vec)
        assert isinstance(vec_disc, pybamm.Vector)
        np.testing.assert_array_equal(vec_disc.entries, vec.entries)
        # matrix
        mat = pybamm.Matrix([[1, 2, 3, 4], [5, 6, 7, 8]])
        mat_disc = disc.process_symbol(mat)
        assert isinstance(mat_disc, pybamm.Matrix)
        np.testing.assert_array_equal(mat_disc.entries, mat.entries)

        # binary operator
        binary = var + scal
        binary_disc = disc.process_symbol(binary)
        assert binary_disc == 5 + pybamm.StateVector(slice(0, 53))

        # non-spatial unary operator
        un1 = -var
        un1_disc = disc.process_symbol(un1)
        assert isinstance(un1_disc, pybamm.Negate)
        assert isinstance(un1_disc.children[0], pybamm.StateVector)

        un2 = abs(var)
        un2_disc = disc.process_symbol(un2)
        assert isinstance(un2_disc, pybamm.AbsoluteValue)
        assert isinstance(un2_disc.children[0], pybamm.StateVector)

        # function of one variable
        def myfun(x):
            return np.exp(x)

        func = pybamm.Function(myfun, var)
        func_disc = disc.process_symbol(func)
        assert isinstance(func_disc, pybamm.Function)
        assert isinstance(func_disc.children[0], pybamm.StateVector)

        # function of a scalar gets simplified
        func = pybamm.Function(myfun, scal)
        func_disc = disc.process_symbol(func)
        assert isinstance(func_disc, pybamm.Scalar)

        # function of multiple variables
        def myfun(x, y):
            return np.exp(x) * y

        func = pybamm.Function(myfun, var, scal)
        func_disc = disc.process_symbol(func)
        assert isinstance(func_disc, pybamm.Function)
        assert isinstance(func_disc.children[0], pybamm.StateVector)
        assert isinstance(func_disc.children[1], pybamm.Scalar)

        # boundary value
        bv_left = pybamm.BoundaryValue(var_vec, "left")
        bv_left_disc = disc.process_symbol(bv_left)
        assert isinstance(bv_left_disc, pybamm.MatrixMultiplication)
        assert isinstance(bv_left_disc.left, pybamm.Matrix)
        assert isinstance(bv_left_disc.right, pybamm.StateVector)
        bv_right = pybamm.BoundaryValue(var_vec, "left")
        bv_right_disc = disc.process_symbol(bv_right)
        assert isinstance(bv_right_disc, pybamm.MatrixMultiplication)
        assert isinstance(bv_right_disc.left, pybamm.Matrix)
        assert isinstance(bv_right_disc.right, pybamm.StateVector)

        # not implemented
        sym = pybamm.Symbol("sym")
        with pytest.raises(NotImplementedError):
            disc.process_symbol(sym)

    def test_process_variable_with_spatial_scale_and_reference(self):
        mesh = get_mesh_for_testing()
        disc = pybamm.Discretisation(mesh, {"macroscale": pybamm.FiniteVolume()})
        x = pybamm.SpatialVariable(
            "x", domain=["negative electrode"], coord_sys="cartesian"
        )
        scale = pybamm.x_average(x)
        variable = pybamm.Variable(
            "variable",
            domain=["negative electrode"],
            scale=scale,
            reference=2 * scale,
        )
        disc.set_variable_slices([variable])

        discretised_variable = disc.process_symbol(variable)
        values = np.ones((mesh["negative electrode"].npts, 1))

        np.testing.assert_allclose(discretised_variable.evaluate(y=values), 0.5)

    def test_process_concatenation_variable_with_spatial_scale_and_reference(self):
        mesh = get_mesh_for_testing()
        disc = pybamm.Discretisation(mesh, {"macroscale": pybamm.FiniteVolume()})
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        x = pybamm.SpatialVariable("x", domain=whole_cell, coord_sys="cartesian")
        scale = pybamm.x_average(x)
        variable = pybamm.concatenation(
            *(
                pybamm.Variable(f"variable {domain}", domain=domain, scale=scale)
                for domain in whole_cell
            )
        )
        model = pybamm.BaseModel()
        model.rhs = {variable: -variable}
        model.initial_conditions = {variable: 1}
        model_disc = disc.process_model(model, inplace=False)

        n = mesh[whole_cell].npts
        values = np.ones((n, 1))
        edges = mesh[whole_cell].edges
        x_average = (edges[0] + edges[-1]) / 2
        np.testing.assert_allclose(
            disc.process_symbol(variable).evaluate(y=values), x_average
        )
        disc_scale, disc_reference = model_disc.state_scales[variable]
        np.testing.assert_allclose(disc_scale.evaluate(), x_average)
        np.testing.assert_allclose(disc_reference.evaluate(), 0)

    def test_process_complex_expression(self):
        var1 = pybamm.Variable("var1")
        var2 = pybamm.Variable("var2")
        expression = (5 * (3**var2)) / ((var1 - 4) + var2)

        # create discretisation
        disc = get_discretisation_for_testing()

        disc.y_slices = {var1: [slice(53)], var2: [slice(53, 106)]}
        exp_disc = disc.process_symbol(expression)
        assert exp_disc == (5.0 * (3.0 ** pybamm.StateVector(slice(53, 106)))) / (
            (-4.0 + pybamm.StateVector(slice(0, 53)))
            + pybamm.StateVector(slice(53, 106))
        )

    def test_discretise_spatial_operator(self):
        # create discretisation
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        var = pybamm.Variable("var", domain=whole_cell)
        disc = get_discretisation_for_testing()
        mesh = disc.mesh
        variables = [var]
        disc.set_variable_slices(variables)

        # Simple expressions
        for eqn in [pybamm.grad(var), pybamm.div(pybamm.grad(var))]:
            eqn_disc = disc.process_symbol(eqn)

            assert isinstance(eqn_disc, pybamm.MatrixMultiplication)
            assert isinstance(eqn_disc.children[0], pybamm.Matrix)

            submesh = mesh[whole_cell]
            y = submesh.nodes**2
            var_disc = disc.process_symbol(var)
            # grad and var are identity operators here (for testing purposes)
            np.testing.assert_array_equal(
                eqn_disc.evaluate(None, y), var_disc.evaluate(None, y)
            )

        # More complex expressions
        for eqn in [var * pybamm.grad(var), var * pybamm.div(pybamm.grad(var))]:
            eqn_disc = disc.process_symbol(eqn)

            assert isinstance(eqn_disc, pybamm.Multiplication)
            assert isinstance(eqn_disc.children[0], pybamm.StateVector)
            assert isinstance(eqn_disc.children[1], pybamm.MatrixMultiplication)
            assert isinstance(eqn_disc.children[1].children[0], pybamm.Matrix)

            y = submesh.nodes**2
            var_disc = disc.process_symbol(var)
            # grad and var are identity operators here (for testing purposes)
            np.testing.assert_array_equal(
                eqn_disc.evaluate(None, y), var_disc.evaluate(None, y) ** 2
            )

    def test_discretise_average(self):
        var = pybamm.Variable("var", domain="negative particle size")
        R = pybamm.SpatialVariable("R", "negative particle size")
        f_a_dist = (R * 2) ** 2 * 2
        var_av = pybamm.SizeAverage(var, f_a_dist)

        geometry = {"negative particle size": {"R_n": {"min": 0.5, "max": 1.5}}}
        var_pts = {"R_n": 10}
        submesh_types = {"negative particle size": pybamm.Uniform1DSubMesh}
        spatial_methods = {"negative particle size": pybamm.FiniteVolume()}

        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        disc = pybamm.Discretisation(mesh, spatial_methods)

        disc.set_variable_slices([var])
        var_av_proc = disc.process_symbol(var_av)

        assert isinstance(var_av_proc, pybamm.MatrixMultiplication)
        assert isinstance(var_av_proc.right.right, pybamm.StateVector)

    def test_process_dict(self):
        # one equation
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        c = pybamm.Variable("c", domain=whole_cell)
        N = pybamm.grad(c)
        rhs = {c: pybamm.div(N)}
        initial_conditions = {c: pybamm.Scalar(3)}
        variables = {"c_squared": c**2}
        boundary_conditions = {c: {"left": (0, "Neumann"), "right": (0, "Neumann")}}

        # create discretisation
        disc = get_discretisation_for_testing()
        mesh = disc.mesh

        submesh = mesh[whole_cell]

        y = submesh.nodes[:, np.newaxis] ** 2
        disc.bcs = boundary_conditions

        disc.set_variable_slices(list(rhs.keys()))
        # rhs - grad and div are identity operators here
        processed_rhs = disc.process_dict(rhs)
        np.testing.assert_array_equal(y, processed_rhs[c].evaluate(None, y))
        # initial conditions
        y0 = disc.process_dict(initial_conditions)
        np.testing.assert_array_equal(
            y0[c].evaluate(0, None),
            3 * np.ones_like(submesh.nodes[:, np.newaxis]),
        )
        # vars
        processed_vars = disc.process_dict(variables)
        np.testing.assert_array_equal(
            y**2, processed_vars["c_squared"].evaluate(None, y)
        )

        # two equations
        T = pybamm.Variable("T", domain=["negative electrode"])
        q = pybamm.grad(T)
        rhs = {c: pybamm.div(N), T: pybamm.div(q)}
        initial_conditions = {c: pybamm.Scalar(3), T: pybamm.Scalar(5)}
        boundary_conditions = {}
        y = np.concatenate([submesh.nodes**2, mesh["negative electrode"].nodes ** 4])[
            :, np.newaxis
        ]

        variables = list(rhs.keys())
        disc.set_variable_slices(variables)
        # rhs
        processed_rhs = disc.process_dict(rhs)
        np.testing.assert_array_equal(
            y[disc.y_slices[c][0]], processed_rhs[c].evaluate(None, y)
        )
        np.testing.assert_array_equal(
            y[disc.y_slices[T][0]], processed_rhs[T].evaluate(None, y)
        )
        # initial conditions
        y0 = disc.process_dict(initial_conditions)
        np.testing.assert_array_equal(
            y0[c].evaluate(0, None),
            3 * np.ones_like(submesh.nodes[:, np.newaxis]),
        )
        np.testing.assert_array_equal(
            y0[T].evaluate(0, None),
            5 * np.ones_like(mesh["negative electrode"].nodes[:, np.newaxis]),
        )

    def test_process_variables_dict(self):
        # want to check the case where the keys are strings and
        # and the equation evals to a number

        variables = {"c": pybamm.Scalar(0)}

        disc = get_discretisation_for_testing()
        disc.process_dict(variables)

    def test_process_model_ode(self):
        # one equation
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        c = pybamm.Variable("c", domain=whole_cell)
        N = pybamm.grad(c)
        model = pybamm.BaseModel()
        model.rhs = {c: pybamm.div(N)}
        model.initial_conditions = {c: pybamm.Scalar(3)}
        model.boundary_conditions = {
            c: {"left": (0, "Neumann"), "right": (0, "Neumann")}
        }
        model.variables = {"c": c, "N": N}

        # create discretisation
        disc = get_discretisation_for_testing()
        mesh = disc.mesh

        submesh = mesh[whole_cell]
        disc.process_model(model)

        y0 = model.concatenated_initial_conditions.evaluate()
        np.testing.assert_array_equal(
            y0, 3 * np.ones_like(submesh.nodes[:, np.newaxis])
        )
        np.testing.assert_array_equal(y0, model.concatenated_rhs.evaluate(None, y0))

        # grad and div are identity operators here
        # Use get_processed_variable to get the discretised variables
        np.testing.assert_array_equal(
            y0, model.get_processed_variable("c").evaluate(None, y0)
        )
        np.testing.assert_array_equal(
            y0, model.get_processed_variable("N").evaluate(None, y0)
        )

        # mass matrix is identity
        np.testing.assert_array_equal(
            np.eye(submesh.nodes.shape[0]), model.mass_matrix.entries.toarray()
        )

        assert model.is_standard_form_dae

        # Create StateVector to differentiate model with respect to
        y = pybamm.StateVector(slice(0, submesh.npts))

        # jacobian is identity
        jacobian = model.concatenated_rhs.jac(y).evaluate(0, y0)
        np.testing.assert_array_equal(np.eye(submesh.npts), jacobian.toarray())

        # several equations
        T = pybamm.Variable("T", domain=["negative electrode"])
        q = pybamm.grad(T)
        S = pybamm.Variable("S", domain=["negative electrode"])
        p = pybamm.grad(S)
        model = pybamm.BaseModel()
        model.rhs = {c: pybamm.div(N), T: pybamm.div(q), S: pybamm.div(p)}
        model.initial_conditions = {
            c: pybamm.Scalar(2),
            T: pybamm.Scalar(5),
            S: pybamm.Scalar(8),
        }
        model.boundary_conditions = {
            c: {"left": (0, "Neumann"), "right": (0, "Neumann")},
            T: {"left": (0, "Neumann"), "right": (0, "Neumann")},
            S: {"left": (0, "Neumann"), "right": (0, "Neumann")},
        }
        model.variables = {"ST": S * T}

        disc.process_model(model)
        y0 = model.concatenated_initial_conditions.evaluate()
        y0_expect = np.empty((0, 1))
        for var_id, _ in sorted(disc.y_slices.items(), key=lambda kv: kv[1]):
            if var_id == c:
                vect = 2 * np.ones_like(submesh.nodes[:, np.newaxis])
            elif var_id == T:
                vect = 5 * np.ones_like(mesh["negative electrode"].nodes[:, np.newaxis])
            else:
                vect = 8 * np.ones_like(mesh["negative electrode"].nodes[:, np.newaxis])

            y0_expect = np.concatenate([y0_expect, vect])

        np.testing.assert_array_equal(y0, y0_expect)

        # grad and div are identity operators here
        np.testing.assert_array_equal(y0, model.concatenated_rhs.evaluate(None, y0))

        S0 = model.initial_conditions[S].evaluate() * np.ones_like(
            mesh[S.domain[0]].nodes[:, np.newaxis]
        )
        T0 = model.initial_conditions[T].evaluate() * np.ones_like(
            mesh[T.domain[0]].nodes[:, np.newaxis]
        )
        np.testing.assert_array_equal(
            S0 * T0, model.get_processed_variable("ST").evaluate(None, y0)
        )

        # mass matrix is identity
        np.testing.assert_array_equal(
            np.eye(np.size(y0)), model.mass_matrix.entries.toarray()
        )

        assert model.is_standard_form_dae

        # Create StateVector to differentiate model with respect to
        y = pybamm.StateVector(slice(0, np.size(y0)))

        # jacobian is identity
        jacobian = model.concatenated_rhs.jac(y).evaluate(0, y0)
        np.testing.assert_array_equal(np.eye(np.size(y0)), jacobian.toarray())

        # test that discretising again gives an error
        with pytest.raises(pybamm.ModelError, match=r"Cannot re-discretise a model"):
            disc.process_model(model)

        # test that not enough initial conditions raises an error
        model = pybamm.BaseModel()
        model.rhs = {c: pybamm.div(N), T: pybamm.div(q), S: pybamm.div(p)}
        model.initial_conditions = {T: pybamm.Scalar(5), S: pybamm.Scalar(8)}
        model.boundary_conditions = {}
        model.variables = {"ST": S * T}
        with pytest.raises(pybamm.ModelError):
            disc.process_model(model)

        # test that any time derivatives of variables in rhs raises an
        # error
        model = pybamm.BaseModel()
        model.rhs = {
            c: pybamm.div(N) + c.diff(pybamm.t),
            T: pybamm.div(q),
            S: pybamm.div(p),
        }
        model.initial_conditions = {
            c: pybamm.Scalar(2),
            T: pybamm.Scalar(5),
            S: pybamm.Scalar(8),
        }
        model.boundary_conditions = {
            c: {"left": (0, "Neumann"), "right": (0, "Neumann")},
            T: {"left": (0, "Neumann"), "right": (0, "Neumann")},
            S: {"left": (0, "Neumann"), "right": (0, "Neumann")},
        }
        model.variables = {"ST": S * T}
        with pytest.raises(pybamm.ModelError):
            disc.process_model(model)

    def test_process_model_fail(self):
        # one equation
        c = pybamm.Variable("c")
        d = pybamm.Variable("d")
        model = pybamm.BaseModel()
        model.rhs = {c: -c}
        model.initial_conditions = {c: pybamm.Scalar(3)}
        model.variables = {"c": c, "d": d}

        disc = pybamm.Discretisation()
        # turn debug mode off to not check well posedness
        debug_mode = pybamm.settings.debug_mode
        pybamm.settings.debug_mode = False
        with pytest.raises(pybamm.ModelError, match=r"No key set for variable"):
            disc.process_model(model)
        pybamm.settings.debug_mode = debug_mode

    def test_process_model_dae(self):
        # one rhs equation and one algebraic
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        c = pybamm.Variable("c", domain=whole_cell)
        d = pybamm.Variable("d", domain=whole_cell)
        N = pybamm.grad(c)
        model = pybamm.BaseModel()
        model.rhs = {c: pybamm.div(N)}
        model.algebraic = {d: d - 2 * c}
        model.initial_conditions = {d: pybamm.Scalar(6), c: pybamm.Scalar(3)}

        model.boundary_conditions = {
            c: {"left": (0, "Neumann"), "right": (0, "Neumann")}
        }
        model.variables = {"c": c, "N": N, "d": d}

        # create discretisation
        disc = get_discretisation_for_testing()
        mesh = disc.mesh

        disc.process_model(model)
        submesh = mesh[whole_cell]

        y0 = model.concatenated_initial_conditions.evaluate()
        np.testing.assert_array_equal(
            y0,
            np.concatenate(
                [
                    3 * np.ones_like(submesh.nodes),
                    6 * np.ones_like(submesh.nodes),
                ]
            )[:, np.newaxis],
        )

        # grad and div are identity operators here
        np.testing.assert_array_equal(
            y0[: submesh.npts], model.concatenated_rhs.evaluate(None, y0)
        )

        np.testing.assert_array_equal(
            model.concatenated_algebraic.evaluate(None, y0),
            np.zeros_like(submesh.nodes[:, np.newaxis]),
        )

        # mass matrix is identity upper left, zeros elsewhere
        mass = block_diag(
            (
                np.eye(np.size(submesh.nodes)),
                np.zeros((np.size(submesh.nodes), np.size(submesh.nodes))),
            )
        )
        np.testing.assert_array_equal(
            mass.toarray(), model.mass_matrix.entries.toarray()
        )
        assert model.is_standard_form_dae

        # jacobian
        y = pybamm.StateVector(slice(0, np.size(y0)))
        jac_rhs = model.concatenated_rhs.jac(y)
        jac_algebraic = model.concatenated_algebraic.jac(y)
        jacobian = pybamm.SparseStack(jac_rhs, jac_algebraic).evaluate(0, y0)

        jacobian_actual = np.block(
            [
                [
                    np.eye(np.size(submesh.nodes)),
                    np.zeros(
                        (
                            np.size(submesh.nodes),
                            np.size(submesh.nodes),
                        )
                    ),
                ],
                [
                    -2 * np.eye(np.size(submesh.nodes)),
                    np.eye(np.size(submesh.nodes)),
                ],
            ]
        )
        np.testing.assert_array_equal(jacobian_actual, jacobian.toarray())

        # check that any time derivatives of variables in algebraic raises an
        # error
        model = pybamm.BaseModel()
        model.rhs = {c: pybamm.div(N)}
        model.algebraic = {d: d - 2 * c.diff(pybamm.t)}
        model.initial_conditions = {d: pybamm.Scalar(6), c: pybamm.Scalar(3)}
        model.boundary_conditions = {
            c: {"left": (0, "Neumann"), "right": (0, "Neumann")}
        }
        model.variables = {"c": c, "N": N, "d": d}

        with pytest.raises(pybamm.ModelError):
            disc.process_model(model)

    def test_process_model_algebraic(self):
        # TODO: implement this based on test_process_model_dae
        # one rhs equation and one algebraic
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        c = pybamm.Variable("c", domain=whole_cell)
        N = pybamm.grad(c)
        Q = pybamm.Scalar(1)
        model = pybamm.BaseModel()
        model.algebraic = {c: pybamm.div(N) - Q}
        model.initial_conditions = {c: pybamm.Scalar(0)}

        model.boundary_conditions = {
            c: {"left": (0, "Dirichlet"), "right": (0, "Dirichlet")}
        }
        model.variables = {"c": c, "N": N}

        # create discretisation
        disc = get_discretisation_for_testing()
        mesh = disc.mesh

        disc.process_model(model)
        submesh = mesh[whole_cell]

        y0 = model.concatenated_initial_conditions.evaluate()
        np.testing.assert_array_equal(
            y0,
            np.zeros_like(submesh.nodes)[:, np.newaxis],
        )

        # grad and div are identity operators here
        np.testing.assert_array_equal(
            model.concatenated_rhs.evaluate(None, y0), np.ones([0, 1])
        )

        np.testing.assert_array_equal(
            model.concatenated_algebraic.evaluate(None, y0),
            -np.ones_like(submesh.nodes[:, np.newaxis]),
        )

        # mass matrix is identity upper left, zeros elsewhere
        mass = np.zeros((np.size(submesh.nodes), np.size(submesh.nodes)))
        np.testing.assert_array_equal(mass, model.mass_matrix.entries.toarray())

        assert not model.is_standard_form_dae

        # jacobian
        y = pybamm.StateVector(slice(0, np.size(y0)))
        jacobian = model.concatenated_algebraic.jac(y).evaluate(0, y0)
        np.testing.assert_array_equal(np.eye(submesh.npts), jacobian.toarray())

    def test_process_model_concatenation(self):
        # concatenation of variables as the key
        cn = pybamm.Variable("c", domain=["negative electrode"])
        cs = pybamm.Variable("c", domain=["separator"])
        cp = pybamm.Variable("c", domain=["positive electrode"])
        c = pybamm.concatenation(cn, cs, cp)
        N = pybamm.grad(c)
        model = pybamm.BaseModel()
        model.rhs = {c: pybamm.div(N)}
        model.initial_conditions = {c: pybamm.Scalar(3)}

        model.boundary_conditions = {
            c: {"left": (0, "Neumann"), "right": (0, "Neumann")}
        }
        model.check_well_posedness()

        # create discretisation
        disc = get_discretisation_for_testing()
        mesh = disc.mesh

        submesh = mesh[("negative electrode", "separator", "positive electrode")]

        disc.process_model(model)
        y0 = model.concatenated_initial_conditions.evaluate()
        np.testing.assert_array_equal(
            y0, 3 * np.ones_like(submesh.nodes[:, np.newaxis])
        )

        # grad and div are identity operators here
        np.testing.assert_array_equal(y0, model.concatenated_rhs.evaluate(None, y0))
        model.check_well_posedness()

    def test_process_model_not_inplace(self):
        # concatenation of variables as the key
        c = pybamm.Variable("c", domain=["negative electrode"])
        N = pybamm.grad(c)
        model = pybamm.BaseModel()
        model.rhs = {c: pybamm.div(N)}
        model.initial_conditions = {c: pybamm.Scalar(3)}
        model.boundary_conditions = {
            c: {"left": (0, "Neumann"), "right": (0, "Neumann")}
        }
        model.check_well_posedness()

        # create discretisation
        disc = get_discretisation_for_testing()
        mesh = disc.mesh
        submesh = mesh["negative electrode"]

        discretised_model = disc.process_model(model, inplace=False)
        y0 = discretised_model.concatenated_initial_conditions.evaluate()
        np.testing.assert_array_equal(
            y0, 3 * np.ones_like(submesh.nodes[:, np.newaxis])
        )

        # grad and div are identity operators here
        np.testing.assert_array_equal(
            y0, discretised_model.concatenated_rhs.evaluate(None, y0)
        )
        discretised_model.check_well_posedness()

    def test_initial_condition_bounds(self):
        # concatenation of variables as the key
        c = pybamm.Variable("c", bounds=(0, 1))
        model = pybamm.BaseModel()
        model.rhs = {c: 1}
        model.initial_conditions = {c: pybamm.Scalar(3)}

        disc = pybamm.Discretisation()
        with pytest.raises(
            pybamm.ModelError, match=r"initial condition is outside of variable bounds"
        ):
            disc.process_model(model)

    def test_initial_condition_bounds_with_inputs(self):
        # bounds that depend on inputs cannot be checked before solving
        c = pybamm.Variable("c", bounds=(0, pybamm.InputParameter("c_max")))
        model = pybamm.BaseModel()
        model.rhs = {c: 1}
        model.initial_conditions = {c: pybamm.Scalar(3)}
        pybamm.Discretisation().process_model(model, inplace=False)

        # the other bound is still checked
        model.initial_conditions = {c: pybamm.Scalar(-1)}
        with pytest.raises(
            pybamm.ModelError, match=r"initial condition is outside of variable bounds"
        ):
            pybamm.Discretisation().process_model(model)

    def test_process_empty_model(self):
        model = pybamm.BaseModel()
        disc = pybamm.Discretisation()
        with pytest.raises(pybamm.ModelError, match=r"Cannot discretise empty model"):
            disc.process_model(model)

    def test_broadcast(self):
        whole_cell = ["negative electrode", "separator", "positive electrode"]

        a = pybamm.InputParameter("a")
        var = pybamm.Variable("var")

        # create discretisation
        disc = get_discretisation_for_testing()
        mesh = disc.mesh

        submesh = mesh[whole_cell]

        # scalar
        broad = disc.process_symbol(pybamm.FullBroadcast(a, whole_cell, {}))
        np.testing.assert_array_equal(
            broad.evaluate(inputs={"a": 7}),
            7 * np.ones_like(submesh.nodes[:, np.newaxis]),
        )
        assert broad.domain == whole_cell

        broad_disc = disc.process_symbol(broad)
        assert isinstance(broad_disc, pybamm.Multiplication)
        assert isinstance(broad_disc.children[0], pybamm.Vector)
        assert isinstance(broad_disc.children[1], pybamm.InputParameter)

        # process Broadcast variable
        disc.y_slices = {var: [slice(1)]}
        broad1 = pybamm.FullBroadcast(var, ["negative electrode"], None)
        broad1_disc = disc.process_symbol(broad1)
        assert isinstance(broad1_disc, pybamm.Multiplication)
        assert isinstance(broad1_disc.children[0], pybamm.Vector)
        assert isinstance(broad1_disc.children[1], pybamm.StateVector)

        # broadcast to edges
        broad_to_edges = pybamm.FullBroadcastToEdges(a, ["negative electrode"], None)
        broad_to_edges_disc = disc.process_symbol(broad_to_edges)
        np.testing.assert_array_equal(
            broad_to_edges_disc.evaluate(inputs={"a": 7}),
            7 * np.ones_like(mesh["negative electrode"].edges[:, np.newaxis]),
        )

    def test_broadcast_2D(self):
        # broadcast in 2D --> MatrixMultiplication
        var = pybamm.Variable("var", ["current collector"])
        disc = get_1p1d_discretisation_for_testing()
        mesh = disc.mesh
        broad = pybamm.PrimaryBroadcast(var, "separator")

        disc.set_variable_slices([var])
        broad_disc = disc.process_symbol(broad)
        assert isinstance(broad_disc, pybamm.MatrixMultiplication)
        assert isinstance(broad_disc.children[0], pybamm.Matrix)
        assert isinstance(broad_disc.children[1], pybamm.StateVector)
        assert broad_disc.shape == (
            mesh["separator"].npts * mesh["current collector"].npts,
            1,
        )
        y_test = np.linspace(0, 1, mesh["current collector"].npts)
        np.testing.assert_array_equal(
            broad_disc.evaluate(y=y_test),
            np.outer(y_test, np.ones(mesh["separator"].npts)).reshape(-1, 1),
        )

        # test broadcast to edges
        broad_to_edges = pybamm.PrimaryBroadcastToEdges(var, "separator")
        broad_to_edges_disc = disc.process_symbol(broad_to_edges)
        assert isinstance(broad_to_edges_disc, pybamm.MatrixMultiplication)
        assert isinstance(broad_to_edges_disc.children[0], pybamm.Matrix)
        assert isinstance(broad_to_edges_disc.children[1], pybamm.StateVector)
        assert broad_to_edges_disc.shape == (
            (mesh["separator"].npts + 1) * mesh["current collector"].npts,
            1,
        )
        y_test = np.linspace(0, 1, mesh["current collector"].npts)
        np.testing.assert_array_equal(
            broad_to_edges_disc.evaluate(y=y_test),
            np.outer(y_test, np.ones(mesh["separator"].npts + 1)).reshape(-1, 1),
        )

    def test_secondary_broadcast_2D(self):
        # secondary broadcast in 2D --> Matrix multiplication
        disc = get_discretisation_for_testing()
        mesh = disc.mesh
        var = pybamm.Variable("var", domain=["negative particle"])
        broad = pybamm.SecondaryBroadcast(var, "negative electrode")

        disc.set_variable_slices([var])
        broad_disc = disc.process_symbol(broad)
        assert isinstance(broad_disc, pybamm.MatrixMultiplication)
        assert isinstance(broad_disc.children[0], pybamm.Matrix)
        assert isinstance(broad_disc.children[1], pybamm.StateVector)
        assert broad_disc.shape == (
            mesh["negative particle"].npts * mesh["negative electrode"].npts,
            1,
        )
        broad = pybamm.SecondaryBroadcast(var, "negative electrode")

        # test broadcast to edges
        broad_to_edges = pybamm.SecondaryBroadcastToEdges(var, "negative electrode")
        disc.set_variable_slices([var])
        broad_to_edges_disc = disc.process_symbol(broad_to_edges)
        assert isinstance(broad_to_edges_disc, pybamm.MatrixMultiplication)
        assert isinstance(broad_to_edges_disc.children[0], pybamm.Matrix)
        assert isinstance(broad_to_edges_disc.children[1], pybamm.StateVector)
        assert broad_to_edges_disc.shape == (
            mesh["negative particle"].npts * (mesh["negative electrode"].npts + 1),
            1,
        )

    def test_tertiary_broadcast_3D(self):
        disc = get_1p1d_discretisation_for_testing()
        mesh = disc.mesh
        var = pybamm.Variable(
            "var",
            domain=["negative particle"],
            auxiliary_domains={"secondary": "negative electrode"},
        )
        broad = pybamm.TertiaryBroadcast(var, "current collector")

        disc.set_variable_slices([var])
        broad_disc = disc.process_symbol(broad)
        assert isinstance(broad_disc, pybamm.MatrixMultiplication)
        assert isinstance(broad_disc.children[0], pybamm.Matrix)
        assert isinstance(broad_disc.children[1], pybamm.StateVector)
        assert broad_disc.shape == (
            mesh["negative particle"].npts
            * mesh["negative electrode"].npts
            * mesh["current collector"].npts,
            1,
        )

        # test broadcast to edges
        broad_to_edges = pybamm.TertiaryBroadcastToEdges(var, "current collector")
        disc.set_variable_slices([var])
        broad_to_edges_disc = disc.process_symbol(broad_to_edges)
        assert isinstance(broad_to_edges_disc, pybamm.MatrixMultiplication)
        assert isinstance(broad_to_edges_disc.children[0], pybamm.Matrix)
        assert isinstance(broad_to_edges_disc.children[1], pybamm.StateVector)
        assert broad_to_edges_disc.shape == (
            mesh["negative particle"].npts
            * mesh["negative electrode"].npts
            * (mesh["current collector"].npts + 1),
            1,
        )

    def test_concatenation(self):
        a = pybamm.Parameter("a")
        b = pybamm.Parameter("b")
        c = pybamm.Parameter("c")

        # create discretisation
        disc = get_discretisation_for_testing()

        conc = disc.concatenate(a, b, c)
        assert isinstance(conc, pybamm.NumpyConcatenation)

    def test_numpy_concatenation_without_a_domain(self):
        a, b = pybamm.InputParameter("a"), pybamm.InputParameter("b")
        conc = pybamm.numpy_concatenation(a, 2 * b)
        disc = get_discretisation_for_testing()
        assert disc.process_symbol(conc) == conc

    def test_concatenation_of_scalars(self):
        whole_cell = ["negative electrode", "separator", "positive electrode"]
        a = pybamm.PrimaryBroadcast(5, ["negative electrode"])
        b = pybamm.PrimaryBroadcast(4, ["separator"])

        # create discretisation
        disc = get_discretisation_for_testing()
        mesh = disc.mesh

        variables = [pybamm.Variable("var", domain=whole_cell)]
        disc.set_variable_slices(variables)

        eqn = pybamm.concatenation(a, b)
        eqn_disc = disc.process_symbol(eqn)
        expected_vector = np.concatenate(
            [
                5 * np.ones_like(mesh["negative electrode"].nodes),
                4 * np.ones_like(mesh["separator"].nodes),
            ]
        )[:, np.newaxis]
        np.testing.assert_allclose(eqn_disc.evaluate(), expected_vector)

    def test_concatenation_2D(self):
        disc = get_1p1d_discretisation_for_testing(zpts=3)

        a = pybamm.Variable(
            "a",
            domain=["negative electrode"],
            auxiliary_domains={"secondary": "current collector"},
            bounds=(0, 1),
        )
        b = pybamm.Variable(
            "b",
            domain=["separator"],
            auxiliary_domains={"secondary": "current collector"},
            bounds=(0, 1),
        )
        c = pybamm.Variable(
            "c",
            domain=["positive electrode"],
            auxiliary_domains={"secondary": "current collector"},
            bounds=(0, 1),
        )

        # With simplification
        conc = pybamm.concatenation(a, b, c)
        disc.set_variable_slices([conc])
        assert disc.y_slices[a] == [slice(0, 40), slice(100, 140), slice(200, 240)]
        assert disc.y_slices[b] == [slice(40, 65), slice(140, 165), slice(240, 265)]
        assert disc.y_slices[c] == [slice(65, 100), slice(165, 200), slice(265, 300)]
        expr = disc.process_symbol(conc)
        assert isinstance(expr, pybamm.StateVector)

        # Evaulate
        y = np.linspace(0, 1, 300)
        assert expr.evaluate(0, y).shape == (120 + 75 + 105, 1)
        np.testing.assert_equal(expr.evaluate(0, y), y[:, np.newaxis])

        # Without simplification
        conc = pybamm.concatenation(2 * a, 3 * b, 4 * c)
        disc.set_variable_slices([a, b, c])
        expr = disc.process_symbol(conc)
        assert isinstance(expr, pybamm.DomainConcatenation)

        # Evaulate
        y = np.linspace(0, 1, 300)
        assert expr.children[0].evaluate(0, y).shape == (120, 1)
        assert expr.children[1].evaluate(0, y).shape == (75, 1)
        assert expr.children[2].evaluate(0, y).shape == (105, 1)

    def test_concatenation_variable_with_scikit_2d_submeshes(self):
        tabs = {
            "negative": {"y_centre": 0.5, "z_centre": 0.0, "width": 0.2},
            "positive": {"y_centre": 0.5, "z_centre": 1.0, "width": 0.2},
        }
        geometry = {
            domain: {
                "y": {"min": 0, "max": 1},
                "z": {"min": 0, "max": 1},
                "tabs": tabs,
            }
            for domain in ["negative electrode", "separator"]
        }
        mesh = pybamm.Mesh(
            geometry,
            {
                "negative electrode": pybamm.ScikitUniform2DSubMesh,
                "separator": pybamm.ScikitUniform2DSubMesh,
            },
            {"y": 4, "z": 3},
        )
        disc = pybamm.Discretisation(mesh, {"macroscale": SpatialMethodForTesting()})
        a = pybamm.Variable("a", domain=["negative electrode"])
        b = pybamm.Variable("b", domain=["separator"])
        conc = pybamm.ConcatenationVariable(a, b)
        with pytest.raises(
            pybamm.DiscretisationError,
            match=r"npts_lr and npts_tb.*ScikitUniform2DSubMesh",
        ):
            disc.set_variable_slices([conc])

    def test_concatenation_variable_with_custom_2d_submeshes(self, mesh_2d):
        mesh_2d["negative electrode"] = _Custom2DSubMesh(2, 2)
        mesh_2d["separator"] = _Custom2DSubMesh(2, 2)
        disc = pybamm.Discretisation(
            mesh_2d,
            {
                "negative electrode": SpatialMethodForTesting(),
                "separator": SpatialMethodForTesting(),
            },
        )
        a = pybamm.Variable("a", domain=["negative electrode"])
        b = pybamm.Variable("b", domain=["separator"])
        conc = pybamm.ConcatenationVariable(a, b)
        disc.set_variable_slices([conc])
        assert disc.y_slices[a] == [slice(0, 2), slice(4, 6)]
        assert disc.y_slices[b] == [slice(2, 4), slice(6, 8)]

    def test_exceptions(self):
        c_n = pybamm.Variable("c_n", domain=["negative electrode"])
        N_n = pybamm.grad(c_n)
        c_s = pybamm.Variable("c_s", domain=["separator"])
        N_s = pybamm.grad(c_s)
        model = pybamm.BaseModel()
        model.rhs = {c_n: pybamm.div(N_n), c_s: pybamm.div(N_s)}
        model.initial_conditions = {c_n: pybamm.Scalar(3), c_s: pybamm.Scalar(1)}
        model.boundary_conditions = {
            c_n: {"left": (0, "Neumann"), "right": (0, "Neumann")},
            c_s: {"left": (0, "Neumann"), "right": (0, "Neumann")},
        }

        disc = get_discretisation_for_testing()
        disc.process_model(model)

        # Check setting up a 0D spatial method with 1D mesh raises error
        mesh = get_mesh_for_testing()
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
            "positive particle": pybamm.ZeroDimensionalSpatialMethod(),
        }
        with pytest.raises(
            pybamm.DiscretisationError,
            match=r"Zero-dimensional spatial method for the ",
        ):
            pybamm.Discretisation(mesh, spatial_methods)

    def test_check_tab_bcs_error(self):
        a = pybamm.Variable("a", domain=["current collector"])
        b = pybamm.Variable("b", domain=["negative electrode"])
        bcs = {"negative tab": (0, "Dirichlet"), "positive tab": (0, "Neumann")}

        disc = get_discretisation_for_testing()

        # for 0D bcs keys should be unchanged
        new_bcs = disc.check_tab_conditions(a, bcs)
        assert list(bcs.keys()) == list(new_bcs.keys())

        # error if domain not "current collector"
        with pytest.raises(pybamm.ModelError, match=r"Boundary conditions"):
            disc.check_tab_conditions(b, bcs)

    def test_mass_matrix_with_finite_element(self):
        mesh = get_2p1d_mesh_for_testing(ypts=5, zpts=5)
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume(),
            "current collector": pybamm.ScikitFiniteElement(),
        }
        a = pybamm.Variable(
            "a",
            domain="negative electrode",
            auxiliary_domains={"secondary": "current collector"},
        )
        b = pybamm.Variable("b", domain="current collector")
        model = pybamm.BaseModel()
        model.rhs = {a: pybamm.Laplacian(a), b: 4 * pybamm.Laplacian(b)}
        model.initial_conditions = {a: pybamm.Scalar(3), b: pybamm.Scalar(10)}
        model.boundary_conditions = {
            a: {"left": (0, "Neumann"), "right": (0, "Neumann")},
            b: {"negative tab": (0, "Neumann"), "positive tab": (0, "Neumann")},
        }
        model.variables = {"a": a, "b": b}

        disc = pybamm.Discretisation(mesh, spatial_methods)
        disc.process_model(model)

        assert issparse(model.mass_matrix.entries)
        assert not model.is_standard_form_dae

    @pytest.mark.parametrize("domain", [[], "current collector"])
    def test_mass_matrix_of_dense_blocks_is_a_sparse_matrix(self, domain):
        u = pybamm.Variable("u", domain=domain)
        v = pybamm.Variable("v", domain=domain)
        model = pybamm.BaseModel()
        model.rhs = {u: -u, v: -v}
        model.initial_conditions = {u: 1, v: 2}
        model.variables = {"u": u, "v": v}
        disc = get_discretisation_for_testing(
            cc_method=pybamm.ZeroDimensionalSpatialMethod
        )

        with warnings.catch_warnings():
            # scipy 1.18 deprecates block_diag of only dense blocks
            warnings.simplefilter("error", DeprecationWarning)
            disc.process_model(model)

        assert isinstance(model.mass_matrix.entries, csr_matrix)
        np.testing.assert_array_equal(model.mass_matrix.entries.toarray(), np.eye(2))

    def test_process_input_variable(self):
        disc = get_discretisation_for_testing()

        a = pybamm.InputParameter("a")
        a_disc = disc.process_symbol(a)
        assert a_disc._expected_size == 1

        a = pybamm.InputParameter("a", ["negative electrode", "separator"])
        a_disc = disc.process_symbol(a)
        n = disc.mesh[a.domain].npts
        assert a_disc._expected_size == n

    def test_process_not_constant(self):
        disc = pybamm.Discretisation()

        a = pybamm.NotConstant(pybamm.Scalar(1))
        assert disc.process_symbol(a) == pybamm.Scalar(1)
        assert disc.process_symbol(2 * a) == pybamm.Scalar(2)

    def test_bc_symmetry(self):
        # define model
        model = pybamm.BaseModel()
        c = pybamm.Variable("Concentration", domain="negative particle")
        N = -pybamm.grad(c)
        dcdt = -pybamm.div(N)
        model.rhs = {c: dcdt}

        # initial conditions
        model.initial_conditions = {c: pybamm.Scalar(1)}

        # define geometry
        r = pybamm.SpatialVariable(
            "r", domain=["negative particle"], coord_sys="spherical polar"
        )
        geometry = {
            "negative particle": {r: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}
        }

        # mesh
        submesh_types = {"negative particle": pybamm.Uniform1DSubMesh}
        var_pts = {r: 20}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        spatial_methods = {"negative particle": pybamm.FiniteVolume()}

        # boundary conditions (Dirichlet)
        lbc = pybamm.Scalar(0)
        rbc = pybamm.Scalar(2)
        model.boundary_conditions = {
            c: {"left": (lbc, "Dirichlet"), "right": (rbc, "Neumann")}
        }

        # discretise
        disc = pybamm.Discretisation(mesh, spatial_methods)
        with pytest.raises(pybamm.ModelError, match=r"Boundary condition at r = 0"):
            disc.process_model(model)

        # boundary conditions (non-homog Neumann)
        lbc = pybamm.Scalar(0)
        rbc = pybamm.Scalar(2)
        model.boundary_conditions = {
            c: {"left": (rbc, "Neumann"), "right": (rbc, "Neumann")}
        }

        # discretise
        disc = pybamm.Discretisation(mesh, spatial_methods)
        with pytest.raises(pybamm.ModelError, match=r"Boundary condition at r = 0"):
            disc.process_model(model)

        # boundary conditions (symbolic Neumann, which cannot be checked for zero)
        model.boundary_conditions = {
            c: {
                "left": (pybamm.InputParameter("a"), "Neumann"),
                "right": (rbc, "Neumann"),
            }
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)
        with pytest.raises(pybamm.ModelError, match=r"Boundary condition at r = 0"):
            disc.process_model(model)

    def test_check_initial_conditions_of_a_key_without_bounds(self):
        model = pybamm.BaseModel()
        model.initial_conditions = {pybamm.Parameter("a"): pybamm.Vector([1])}
        with pytest.raises(
            pybamm.ModelError, match=r"to check its bounds, not .*Parameter"
        ):
            pybamm.Discretisation().check_initial_conditions(model)

    def test_check_model_errors(self):
        disc = pybamm.Discretisation()
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: pybamm.Vector([1, 1])}
        model.initial_conditions = {var: 1}
        with pytest.raises(
            pybamm.ModelError, match=r"initial conditions must be numpy array"
        ):
            disc.check_model(model)
        model.initial_conditions = {var: pybamm.Vector([1, 1, 1])}
        with pytest.raises(
            pybamm.ModelError,
            match=r"rhs and initial conditions must have the same shape",
        ):
            disc.check_model(model)
        model.rhs = {}
        model.algebraic = {var: pybamm.Vector([1, 1])}
        with pytest.raises(
            pybamm.ModelError,
            match=r"algebraic and initial conditions must have the same shape",
        ):
            disc.check_model(model)

    def test_length_scale_errors(self):
        disc = pybamm.Discretisation()
        model = pybamm.BaseModel()
        var = pybamm.Variable("var")
        model.rhs = {var: pybamm.Scalar(1)}
        model.initial_conditions = {var: pybamm.Scalar(1)}
        disc.process_model(model)

    def test_independent_rhs(self):
        a = pybamm.Variable("a")
        b = pybamm.Variable("b")
        # Include a concatenation for the test
        c_n = pybamm.Variable("c_n", ["negative electrode"])
        c_s = pybamm.Variable("c_s", ["separator"])
        c = pybamm.concatenation(c_n, c_s)

        model = pybamm.BaseModel()
        model.rhs = {a: b, b: 0, c: -c}
        model.initial_conditions = {a: 0, b: 1, c: 1}
        # test edge case where variable appears twice with different names
        model.variables = {"a": a, "a again": a}
        mesh = get_mesh_for_testing()
        spatial_methods = {"macroscale": SpatialMethodForTesting()}
        disc = pybamm.Discretisation(
            mesh, spatial_methods, remove_independent_variables_from_rhs=True
        )
        disc.process_model(model)
        assert len(model.rhs) == 2
        assert model.variables["a"] == model.variables["a again"]

    def test_independent_rhs_one_equation(self):
        # Test that if there is only one equation, it is not removed
        a = pybamm.Variable("a")
        model = pybamm.BaseModel()
        model.rhs = {a: 0}
        model.initial_conditions = {a: 0}
        disc = pybamm.Discretisation(remove_independent_variables_from_rhs=True)
        disc.process_model(model)
        assert len(model.rhs) == 1

    def test_discretised_nodes_keep_symbol_domains(self):
        # a boundary value discretises onto the current collector; its parents
        # must still carry the symbol's (empty) domains
        model = pybamm.lithium_ion.SPM({"SEI": "reaction limited"})
        sim = pybamm.Simulation(model)
        sim.build()
        name = "Loss of lithium to negative SEI [mol]"
        assert sim.built_model.get_processed_variable(name).domain == []

    def test_independent_rhs_keeps_last_equation(self):
        x, y = pybamm.Variable("x"), pybamm.Variable("y")
        model = pybamm.BaseModel()
        model.rhs = {x: 1, y: 2}
        model.initial_conditions = {x: 0, y: 0}
        model.variables = {"x": x, "y": y}
        disc = pybamm.Discretisation(remove_independent_variables_from_rhs=True)
        disc.process_model(model)
        assert len(model.rhs) == 1
        solution = pybamm.IDAKLUSolver().solve(model, [0, 1])
        np.testing.assert_allclose(solution["x"](1), 1, rtol=1e-6)
        np.testing.assert_allclose(solution["y"](1), 2, rtol=1e-6)

    def test_independent_rhs_with_event(self):
        a = pybamm.Variable("a")
        b = pybamm.Variable("b")
        c = pybamm.Variable("c")
        model = pybamm.BaseModel()
        model.rhs = {a: b, b: c, c: -c}
        model.initial_conditions = {
            a: pybamm.Scalar(0),
            b: pybamm.Scalar(1),
            c: pybamm.Scalar(1),
        }
        model.events = [pybamm.Event("a=1", a - 1)]
        disc = pybamm.Discretisation(remove_independent_variables_from_rhs=True)
        disc.process_model(model)
        assert len(model.rhs) == 3

    def test_pre_process_variables(self):
        a = pybamm.Variable("a")
        b = pybamm.Variable("b")
        model = pybamm.BaseModel()
        model.rhs = {a: b, b: a}
        model.initial_conditions = {
            a: pybamm.Scalar(0),
            b: pybamm.Scalar(1),
        }
        model.variables = {
            "a": a,  # correct
            # b missing
        }
        disc = pybamm.Discretisation()
        disc_model = disc.process_model(model, inplace=False)
        assert list(disc_model.variables.keys()) == ["a", "b"]

        model.variables = {
            "a": a,
            "b": 2 * a,
        }
        with pytest.raises(
            pybamm.ModelError, match=r"Variable 'b' should have expression"
        ):
            disc.process_model(model, inplace=False)

    def test_process_model_attaches_to_symbol_processor(self):
        """Test that process_model attaches discretisation to model's symbol_processor."""
        model = pybamm.lithium_ion.SPM()
        param = pybamm.ParameterValues("Chen2020")
        param.process_model(model)
        geometry = model.default_geometry
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)

        disc.process_model(model)

        assert model.symbol_processor.discretisation is not None
        # Should be a copy, not the same object
        assert model.symbol_processor.discretisation is not disc

    def test_delayed_variable_processing(self):
        """Test that delayed_variable_processing defers variable processing."""
        model = pybamm.lithium_ion.SPM()
        param = pybamm.ParameterValues("Chen2020")
        param.process_model(model, delayed_variable_processing=True)
        geometry = model.default_geometry
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)

        # With delayed_variable_processing=True, variables should not be processed
        disc.process_model(model, delayed_variable_processing=True)

        assert model.is_discretised is True
        # _variables_processed should be empty (not processed yet)
        assert len(model._variables_processed) == 0

        # With delayed_variable_processing=False (default), variables are processed
        model2 = pybamm.lithium_ion.SPM()
        param2 = pybamm.ParameterValues("Chen2020")
        param2.process_model(model2)
        geometry2 = model2.default_geometry
        param2.process_geometry(geometry2)
        mesh2 = pybamm.Mesh(
            geometry2, model2.default_submesh_types, model2.default_var_pts
        )
        disc2 = pybamm.Discretisation(mesh2, model2.default_spatial_methods)
        disc2.process_model(model2, delayed_variable_processing=False)

        assert model2.is_discretised is True
        # Variables should be processed
        assert len(model2._variables_processed) > 0

    def test_process_model_preserves_variables_except_pre_process(self):
        """Test that process_model preserves model.variables, except for _pre_process_variables."""
        model = pybamm.lithium_ion.SPM()
        param = pybamm.ParameterValues("Chen2020")
        param.process_model(model)

        # Store original variable expressions (by id) before discretisation
        original_var_ids = {name: var.id for name, var in model.variables.items()}
        original_var_names = set(model.variables.keys())

        geometry = model.default_geometry
        param.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)

        # Existing variables should have the same expressions (same ids)
        for name in original_var_names:
            assert model.variables[name].id == original_var_ids[name], (
                f"Variable '{name}' expression was modified by process_model"
            )

        # _pre_process_variables may add new variables for state variables
        # These are the only additions allowed
        new_var_names = set(model.variables.keys()) - original_var_names
        for name in new_var_names:
            # New variables should be state variables (from initial_conditions)
            var = model.variables[name]
            assert isinstance(var, (pybamm.Variable | pybamm.Concatenation)), (
                f"Unexpected new variable '{name}' added by process_model"
            )

    def test_process_model_is_independent_of_variable_order(self):
        # a one-point integration or broadcast can simplify back to its child,
        # which discretisation caches and would otherwise be mutated in place
        def discretise(shuffle_seed):
            model = pybamm.lithium_ion.SPMe()
            names = list(model.variables)
            if shuffle_seed is not None:
                random.Random(shuffle_seed).shuffle(names)
            model.variables = pybamm.FuzzyDict(
                {name: model.variables[name] for name in names}
            )
            parameter_values = pybamm.ParameterValues("Chen2020")
            parameter_values.process_model(model)
            geometry = model.default_geometry
            parameter_values.process_geometry(geometry)
            mesh = pybamm.Mesh(
                geometry, model.default_submesh_types, model.default_var_pts
            )
            disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
            disc.process_model(model)
            return model.get_processed_variables_dict()

        reference = discretise(None)
        for seed in (1, 2):
            shuffled = discretise(seed)
            differing = [
                name for name, expr in reference.items() if expr.id != shuffled[name].id
            ]
            assert differing == []

    def test_process_model_copies_function_subclass_child(self):
        # a one-point integration simplifies back to its child; copying that child
        # must go through the subclass, or Arcsinh2's bound `eps` is lost
        model = pybamm.lithium_ion.SPM({"thermal": "lumped"})
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.process_model(model)
        geometry = model.default_geometry
        parameter_values.process_geometry(geometry)
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)

        disc.process_model(model)

        assert "Voltage [V]" in model.get_processed_variables_dict()

    def test_one_point_integral_copies_time_derivative_child(self):
        # a one-point integration simplifies back to its child; the copy made to
        # spare the cached child must still read y_dot rather than y
        disc = get_discretisation_for_testing(
            cc_method=pybamm.ZeroDimensionalSpatialMethod
        )
        variable = pybamm.Variable("variable", domain="current collector")
        disc.y_slices = {variable: [slice(0, 1)]}
        z = pybamm.SpatialVariable("z", ["current collector"])
        time_derivative = variable.diff(pybamm.t)
        disc_time_derivative = disc.process_symbol(time_derivative)

        integral = disc.process_symbol(pybamm.Integral(time_derivative, z))

        assert integral is not disc_time_derivative
        assert type(integral) is pybamm.StateVectorDot
        np.testing.assert_array_equal(
            integral.evaluate(y=np.array([7.0]), y_dot=np.array([3.0])), [[3.0]]
        )
