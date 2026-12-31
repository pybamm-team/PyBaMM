import copy
import json
import pickle
import warnings

import numpy as np
import pytest

import pybamm
from pybamm.expression_tree.operations.serialise_kernel import decode, encode
from tests import pickle_with_state


class CustomSPGSubMesh(pybamm.SymmetricPolynomialGalerkin1DSubMesh):
    """A custom submesh that adds a method to the polynomial Galerkin submesh."""

    def describe(self):
        return f"{self.npts} points"


class CustomSPGSubMeshWithLabel(pybamm.SymmetricPolynomialGalerkin1DSubMesh):
    """A custom polynomial Galerkin submesh that takes another argument."""

    def __init__(self, lims, npts, label="x"):
        super().__init__(lims, npts)
        self.label = label


class CustomLimsMixin:
    """A mixin whose ``read_lims`` calls ``super()`` and adds a custom method."""

    def read_lims(self, lims):
        return super().read_lims(lims)

    def custom_method(self):
        return "custom method"


class MyNumericSubMesh(CustomLimsMixin, pybamm.Uniform1DSubMesh):
    """The numeric class of :class:`MySymbolicSubMesh`."""


class MySymbolicSubMesh(CustomLimsMixin, pybamm.SymbolicUniform1DSubMesh):
    """A symbolic submesh that names its numeric class."""

    @classmethod
    def numeric_class(cls):
        return MyNumericSubMesh


class NoHookSymbolicSubMesh(pybamm.SymbolicUniform1DSubMesh):
    """A symbolic submesh that keeps the parent's numeric class."""


class OldStyleJsonSubMesh(pybamm.SubMesh1D):
    """A deprecated custom symbolic submesh with a JSON reader."""

    supports_symbolic_limits = True

    def __init__(self, lims, npts):
        super().__init__(np.linspace(0, 1, 3), "cartesian")
        self.length = pybamm.InputParameter("L")
        self.min = 0

    @classmethod
    def _from_json(cls, snippet):
        from pybamm.expression_tree.operations.serialise import convert_symbol_from_json

        instance = cls.__new__(cls)
        pybamm.SubMesh1D.__init__(
            instance,
            np.array(snippet["edges"]),
            snippet["coord_sys"],
            tabs=snippet.get("tabs"),
        )
        instance.length = convert_symbol_from_json(snippet["length"])
        instance.min = convert_symbol_from_json(snippet["min"])
        return instance


@pytest.fixture()
def r():
    r = pybamm.SpatialVariable(
        "r", domain=["negative particle"], coord_sys="spherical polar"
    )
    return r


@pytest.fixture()
def x():
    return pybamm.SpatialVariable(
        "x", domain=["negative electrode"], coord_sys="cartesian"
    )


def old_state(submesh, **extra):
    """
    The state of ``submesh`` as an earlier version held it: npts under its own name,
    and symbolic limits as ``extra`` attributes.
    """
    state = {key: value for key, value in vars(submesh).items() if key != "_npts"}
    return {**state, "npts": submesh.npts, **extra}


@pytest.fixture()
def geometry(r):
    geometry = {
        "negative particle": {r: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}
    }
    return geometry


class TestSubMesh1D:
    def test_tabs(self):
        edges = np.linspace(0, 1, 10)
        tabs = {"negative": {"z_centre": 0}, "positive": {"z_centre": 1}}
        mesh = pybamm.SubMesh1D(edges, None, tabs=tabs)
        assert mesh.tabs["negative tab"] == "left"
        assert mesh.tabs["positive tab"] == "right"

    def test_ghost_cell_top_bottom_error(self):
        edges = np.linspace(0, 1, 10)
        tabs = {"negative": {"z_centre": 0}, "positive": {"z_centre": 1}}
        mesh = pybamm.SubMesh1D(edges, None, tabs=tabs)
        with pytest.raises(NotImplementedError, match=r"left and right ghost cells"):
            mesh.create_ghost_cell("top")

    def test_exceptions(self):
        edges = np.linspace(0, 1, 10)
        tabs = {"negative": {"z_centre": 0.2}, "positive": {"z_centre": 1}}
        with pytest.raises(pybamm.GeometryError):
            pybamm.SubMesh1D(edges, None, tabs=tabs)

    @pytest.mark.parametrize(
        ("tabs", "match"),
        [
            (
                {
                    "negative": {"z_centre": pybamm.Scalar(0)},
                    "positive": {"z_centre": 1},
                },
                r"The position 'z_centre' of tab 'negative' is the symbol",
            ),
            (
                {"negative": "left", "positive": {"z_centre": 1}},
                r"Tab 'negative' is the side 'left'",
            ),
            (
                {"negative": 0.5, "positive": {"z_centre": 1}},
                r"Tab 'negative'.*must be a dict of positions",
            ),
            (
                {"negative": [0.5], "positive": {"z_centre": 1}},
                r"Tab 'negative'.*must be a dict of positions",
            ),
            (
                {"negative": None, "positive": {"z_centre": 1}},
                r"Tab 'negative'.*must be a dict of positions",
            ),
            (
                {"negative": {"z_centre": 0}, "positive": {"y_centre": 1}},
                r"Tab 'positive' has no 'z_centre' position",
            ),
            (
                {"negative tab": "left", "positive tab": 1},
                r"The sides of the tabs \['positive tab'\] are not strings",
            ),
        ],
    )
    def test_malformed_tabs(self, tabs, match):
        with pytest.raises(pybamm.GeometryError, match=match):
            pybamm.SubMesh1D(np.linspace(0, 1, 5), None, tabs=tabs)

    @pytest.mark.parametrize("tabs", [0.5, [], [("negative", {"z_centre": 0})]])
    def test_malformed_tabs_container(self, tabs, x):
        with pytest.raises(pybamm.GeometryError, match=r"tabs.*must be a dict"):
            pybamm.SubMesh1D(np.linspace(0, 1, 5), "cartesian", tabs=tabs)
        lims = {x: {"min": 0, "max": 1}, "tabs": tabs}
        with pytest.raises(pybamm.GeometryError, match=r"tabs.*must be a dict"):
            pybamm.SubMesh1D(np.linspace(0, 1, 5), "cartesian").read_lims(lims)

    def test_interpolation_defaults(self):
        edges = np.linspace(0, 1, 10)
        submesh = pybamm.SubMesh1D(edges, None)
        assert submesh.n_edges == submesh.npts + 1
        assert submesh.basis is None
        assert submesh.plot_points is submesh.edges
        assert pybamm.SubMesh0D({"x": {"position": 0}}).n_edges == 2

    def test_to_json(self):
        edges = np.linspace(0, 1, 10)
        tabs = {"negative": {"z_centre": 0}, "positive": {"z_centre": 1}}
        mesh = pybamm.SubMesh1D(edges, None, tabs=tabs)

        mesh_json = mesh.to_json()

        expected_json = {
            "edges": [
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
            ],
            "coord_sys": None,
            "tabs": {"negative tab": "left", "positive tab": "right"},
        }

        assert mesh_json == expected_json

        # check tabs work
        new_mesh = pybamm.Uniform1DSubMesh._from_json(mesh_json)
        assert mesh.tabs == new_mesh.tabs

    def test_no_tabs(self):
        mesh = pybamm.SubMesh1D(np.linspace(0, 1, 10), None)
        assert mesh.tabs is None
        assert "tabs" not in mesh.to_json()
        assert pybamm.Uniform1DSubMesh._from_json(mesh.to_json()).tabs is None


class TestSymbolicSubMesh1D:
    @staticmethod
    def submesh():
        edges = np.linspace(0, 1, 5)
        return pybamm.SymbolicSubMesh1D(
            edges, "cartesian", pybamm.InputParameter("L"), 2.0
        )

    def test_points(self):
        submesh = self.submesh()
        assert isinstance(submesh, pybamm.SubMesh1D)
        assert submesh.npts == 4
        np.testing.assert_array_equal(submesh.nodes, [0.125, 0.375, 0.625, 0.875])
        assert submesh.length == pybamm.InputParameter("L")
        assert submesh.min == pytest.approx(2.0)

    def test_at_inputs(self):
        submesh = self.submesh()
        physical = submesh.at_inputs({"L": 4.0})
        assert type(physical) is pybamm.SubMesh1D
        assert not hasattr(physical, "length")
        assert not hasattr(physical, "min")
        np.testing.assert_array_equal(physical.edges, [2, 3, 4, 5, 6])
        np.testing.assert_array_equal(physical.nodes, [2.5, 3.5, 4.5, 5.5])
        np.testing.assert_array_equal(physical.d_edges, [1, 1, 1, 1])
        np.testing.assert_array_equal(physical.d_nodes, [1, 1, 1])
        assert physical.npts == 4
        assert physical.at_inputs({"L": 1.0}) is physical
        np.testing.assert_array_equal(submesh.edges, np.linspace(0, 1, 5))

    def test_subclass_names_numeric_class(self, x):
        submesh = MySymbolicSubMesh(
            {x: {"min": 0, "max": pybamm.InputParameter("L")}}, {"x": 3}
        )
        physical = submesh.at_inputs({"L": 2.0})
        assert type(physical) is MyNumericSubMesh
        assert physical.custom_method() == "custom method"
        spatial_var, limits, tabs = physical.read_lims({x: {"min": 5, "max": 7}})
        assert spatial_var == x
        assert limits == {"min": 5, "max": 7}
        assert tabs is None
        np.testing.assert_array_equal(physical.edges, np.linspace(0, 2, 4))

        no_hook = NoHookSymbolicSubMesh(
            {x: {"min": 0, "max": pybamm.InputParameter("L")}}, {"x": 3}
        )
        assert type(no_hook.at_inputs({"L": 2.0})) is pybamm.SubMesh1D

    def test_symbolic_submesh_is_its_own_symbolic_class(self):
        assert MySymbolicSubMesh._symbolic_class() is MySymbolicSubMesh

    def test_ghost_cells(self):
        submesh = self.submesh()
        left = submesh.create_ghost_cell("left")
        right = submesh.create_ghost_cell("right")
        for ghost in [left, right]:
            assert type(ghost) is pybamm.SymbolicSubMesh1D
            assert ghost.length == submesh.length
            assert ghost.min == submesh.min
        np.testing.assert_array_equal(left.edges, [-0.25, 0])
        np.testing.assert_array_equal(right.edges, [1, 1.25])

    def test_json_round_trip(self):
        submesh = self.submesh()
        loaded = pybamm.SymbolicSubMesh1D._from_json(submesh.to_json())
        assert type(loaded) is pybamm.SymbolicSubMesh1D
        assert loaded.length == submesh.length
        assert loaded.min == submesh.min
        assert loaded.tabs is None
        for name in ["edges", "nodes", "d_edges", "d_nodes"]:
            np.testing.assert_array_equal(getattr(loaded, name), getattr(submesh, name))

    def test_old_pickle_with_length_loads_as_symbolic(self):
        # Combined submeshes and ghost cells were SubMesh1D, with a length if symbolic
        submesh = pybamm.SubMesh1D(np.linspace(0, 1, 5), "cartesian")
        state = old_state(submesh, length=pybamm.InputParameter("L"), min=2.0)
        loaded = pickle.loads(pickle_with_state(pybamm.SubMesh1D, state))
        assert type(loaded) is pybamm.SymbolicSubMesh1D
        assert loaded.length == pybamm.InputParameter("L")
        assert loaded.min == pytest.approx(2.0)
        assert loaded.npts == 4
        np.testing.assert_array_equal(loaded.edges, submesh.edges)

    def test_old_pickle_without_length_loads_as_numeric(self):
        # at_inputs kept the class of a symbolic uniform submesh, without a length
        submesh = self.submesh().at_inputs({"L": 4.0})
        state = old_state(submesh, min=2.0)
        data = pickle_with_state(pybamm.SymbolicUniform1DSubMesh, state)
        loaded = pickle.loads(data)
        assert type(loaded) is pybamm.SubMesh1D
        assert loaded.npts == 4
        np.testing.assert_array_equal(loaded.edges, submesh.edges)

    def test_pickle_round_trip(self):
        submesh = self.submesh()
        loaded = pickle.loads(pickle.dumps(submesh))
        assert type(loaded) is pybamm.SymbolicSubMesh1D
        assert loaded.length == submesh.length
        assert loaded.npts == submesh.npts

    def test_old_style_custom_json_round_trip(self, x):
        geometry = {
            "negative electrode": {x: {"min": 0, "max": pybamm.InputParameter("L")}}
        }
        with pytest.warns(DeprecationWarning, match=r"OldStyleJsonSubMesh sets length"):
            mesh = pybamm.Mesh(
                geometry, {"negative electrode": OldStyleJsonSubMesh}, {x: 3}
            )
        submesh = mesh["negative electrode"]
        loaded = decode(json.loads(json.dumps(encode(submesh))))
        np.testing.assert_array_equal(loaded.at_inputs({"L": 2.0}).edges, [0, 1, 2])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            restored = decode(json.loads(json.dumps(encode(mesh))))
        assert not [
            warning
            for warning in caught
            if issubclass(warning.category, DeprecationWarning)
        ]
        np.testing.assert_array_equal(
            restored["negative electrode"].at_inputs({"L": 2.0}).edges, [0, 1, 2]
        )
        direct = OldStyleJsonSubMesh(
            {x: {"min": 0, "max": pybamm.InputParameter("L")}}, {x: 3}
        )
        direct_loaded = decode(json.loads(json.dumps(encode(direct))))
        np.testing.assert_array_equal(
            direct_loaded.at_inputs({"L": 2.0}).edges, [0, 1, 2]
        )


class TestUniform1DSubMesh:
    def test_exceptions(self):
        lims = {"a": 1, "b": 2}
        with pytest.raises(pybamm.GeometryError):
            pybamm.Uniform1DSubMesh(lims, None)

    def test_symmetric_mesh_creation_no_parameters(self, r, geometry):
        submesh_types = {"negative particle": pybamm.Uniform1DSubMesh}
        var_pts = {r: 20}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # check boundary locations
        assert mesh["negative particle"].edges[0] == 0
        assert mesh["negative particle"].edges[-1] == 1

        # check number of edges and nodes
        assert len(mesh["negative particle"].nodes) == var_pts[r]
        assert (
            len(mesh["negative particle"].edges)
            == len(mesh["negative particle"].nodes) + 1
        )


class TestSymbolicUniform1DSubMesh:
    def test_exceptions(self, r):
        lims = {"a": 1, "b": 2}
        with pytest.raises(pybamm.GeometryError):
            pybamm.SymbolicUniform1DSubMesh(lims, None)
        lims = {"x_n": {"min": 0, "max": 1}}
        npts = {"x_n": 10}
        tabs = {"negative": {"z_centre": 0}, "positive": {"z_centre": 1}}
        lims["tabs"] = tabs

        with pytest.raises(NotImplementedError):
            pybamm.SymbolicUniform1DSubMesh(lims, npts, tabs=tabs)

        submesh_types = {"negative particle": pybamm.SymbolicUniform1DSubMesh}
        var_pts = {r: 20}
        geometry = {
            "negative particle": {
                r: {"min": pybamm.InputParameter("min"), "max": pybamm.Scalar(2)}
            }
        }
        with pytest.raises(pybamm.GeometryError):
            pybamm.Mesh(geometry, submesh_types, var_pts)

    def test_mesh_creation(self, r, x):
        submesh_types = {"negative particle": pybamm.SymbolicUniform1DSubMesh}
        var_pts = {r: 20}
        geometry = {
            "negative particle": {r: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(2)}}
        }

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # check boundary locations
        assert mesh["negative particle"].edges[0] == 0
        assert mesh["negative particle"].edges[-1] == 1

        # check scaling and min/max
        assert mesh["negative particle"].length == 2
        assert mesh["negative particle"].min == 0

        # check number of edges and nodes
        assert len(mesh["negative particle"].nodes) == var_pts[r]
        assert (
            len(mesh["negative particle"].edges)
            == len(mesh["negative particle"].nodes) + 1
        )

        # Check that length and min are scaled correctly
        submesh_types = {"negative electrode": pybamm.SymbolicUniform1DSubMesh}
        var_pts = {x: 20}
        geometry = {
            "negative electrode": {
                x: {"min": pybamm.InputParameter("min"), "max": pybamm.Scalar(2)}
            }
        }
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        assert mesh["negative electrode"].length == pybamm.Scalar(
            2
        ) - pybamm.InputParameter("min")
        assert mesh["negative electrode"].min == pybamm.InputParameter("min")

    def test_is_symbolic(self, x):
        geometry = {"negative electrode": {x: {"min": 0, "max": 2}}}
        submesh_types = {"negative electrode": pybamm.SymbolicUniform1DSubMesh}
        mesh = pybamm.Mesh(geometry, submesh_types, {x: 4})
        for domain in ["negative electrode", "negative electrode_left ghost cell"]:
            assert isinstance(mesh[domain], pybamm.SymbolicSubMesh1D)

    def test_json_round_trip(self, x):
        geometry = {
            "negative electrode": {x: {"min": 1, "max": pybamm.InputParameter("L")}}
        }
        submesh_types = {"negative electrode": pybamm.SymbolicUniform1DSubMesh}
        submesh = pybamm.Mesh(geometry, submesh_types, {x: 4})["negative electrode"]
        loaded = pybamm.SymbolicUniform1DSubMesh._from_json(submesh.to_json())
        assert type(loaded) is pybamm.SymbolicUniform1DSubMesh
        assert loaded.length == submesh.length
        assert loaded.min == submesh.min
        for name in ["edges", "nodes", "d_edges", "d_nodes"]:
            np.testing.assert_array_equal(getattr(loaded, name), getattr(submesh, name))


class TestExponential1DSubMesh:
    @pytest.mark.parametrize("odd_even", [20, 21])
    def test_symmetric_mesh_creation(self, r, geometry, odd_even):
        submesh_params = {"side": "symmetric", "stretch": 1.5}
        submesh_types = {
            "negative particle": pybamm.MeshGenerator(
                pybamm.Exponential1DSubMesh, submesh_params
            )
        }
        var_pts = {r: odd_even}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # check boundary locations
        assert mesh["negative particle"].edges[0] == 0
        assert mesh["negative particle"].edges[-1] == 1

        # check number of edges and nodes
        assert len(mesh["negative particle"].nodes) == var_pts[r]
        assert (
            len(mesh["negative particle"].edges)
            == len(mesh["negative particle"].nodes) + 1
        )

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_mesh_creation_with_side(self, r, geometry, side):
        submesh_params = {"side": side}
        submesh_types = {
            "negative particle": pybamm.MeshGenerator(
                pybamm.Exponential1DSubMesh, submesh_params
            )
        }
        var_pts = {r: 20}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # check boundary locations
        assert mesh["negative particle"].edges[0] == 0
        assert mesh["negative particle"].edges[-1] == 1

        # check number of edges and nodes
        assert len(mesh["negative particle"].nodes) == var_pts[r]
        assert (
            len(mesh["negative particle"].edges)
            == len(mesh["negative particle"].nodes) + 1
        )

        # check monotonicity based on side
        if side == "left":
            # spacing should increase from left to right
            assert np.all(np.diff(np.diff(mesh["negative particle"].edges)) > 0)
        else:  # right
            # spacing should decrease from left to right
            assert np.all(np.diff(np.diff(mesh["negative particle"].edges)) < 0)

    def test_invalid_side(self, r, geometry):
        submesh_types = {
            "negative particle": pybamm.MeshGenerator(
                pybamm.Exponential1DSubMesh, {"side": "middle"}
            )
        }
        with pytest.raises(pybamm.GeometryError, match=r"Invalid side 'middle'"):
            pybamm.Mesh(geometry, submesh_types, {r: 20})

    @pytest.mark.parametrize("side", ["left", "right", "symmetric"])
    def test_mesh_creation_non_zero_min(self, r, side):
        geometry = {
            "negative particle": {r: {"min": pybamm.Scalar(1), "max": pybamm.Scalar(2)}}
        }
        submesh_types = {
            "negative particle": pybamm.MeshGenerator(
                pybamm.Exponential1DSubMesh, {"side": side}
            )
        }
        var_pts = {r: 20}
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # check boundary locations
        assert mesh["negative particle"].edges[0] == 1
        assert mesh["negative particle"].edges[-1] == 2
        # check number of edges and nodes
        assert len(mesh["negative particle"].nodes) == var_pts[r]
        assert (
            len(mesh["negative particle"].edges)
            == len(mesh["negative particle"].nodes) + 1
        )
        # check monotonically increasing
        assert np.all(np.diff(mesh["negative particle"].edges) > 0)


class TestChebyshev1DSubMesh:
    def test_mesh_creation_no_parameters(self, r, geometry):
        submesh_types = {"negative particle": pybamm.Chebyshev1DSubMesh}
        var_pts = {r: 20}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # check boundary locations
        assert mesh["negative particle"].edges[0] == 0
        assert mesh["negative particle"].edges[-1] == 1

        # check number of edges and nodes
        assert len(mesh["negative particle"].nodes) == var_pts[r]
        assert (
            len(mesh["negative particle"].edges)
            == len(mesh["negative particle"].nodes) + 1
        )


class TestUser1DSubMesh:
    def test_exceptions(self):
        edges = np.array([0, 0.3, 1])
        submesh_params = {"edges": edges}
        mesh = pybamm.MeshGenerator(pybamm.UserSupplied1DSubMesh, submesh_params)

        # error if npts+1 != len(edges)
        lims = {"x_n": {"min": 0, "max": 1}}
        npts = {"x_n": 10}
        with pytest.raises(pybamm.GeometryError):
            mesh(lims, npts)

        # error if lims[0] not equal to edges[0]
        lims = {"x_n": {"min": 0.1, "max": 1}}
        npts = {"x_n": len(edges) - 1}
        with pytest.raises(pybamm.GeometryError):
            mesh(lims, npts)

        # error if lims[-1] not equal to edges[-1]
        lims = {"x_n": {"min": 0, "max": 10}}
        npts = {"x_n": len(edges) - 1}
        with pytest.raises(pybamm.GeometryError):
            mesh(lims, npts)

        # no user points
        mesh = pybamm.MeshGenerator(pybamm.UserSupplied1DSubMesh)
        with pytest.raises(pybamm.GeometryError, match=r"User mesh requires"):
            mesh(None, None)

    def test_mesh_creation_no_parameters(self, r, geometry):
        edges = np.array([0, 0.3, 1])
        submesh_params = {"edges": edges}
        submesh_types = {
            "negative particle": pybamm.MeshGenerator(
                pybamm.UserSupplied1DSubMesh, submesh_params
            )
        }
        var_pts = {r: len(edges) - 1}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # check boundary locations
        assert mesh["negative particle"].edges[0] == 0
        assert mesh["negative particle"].edges[-1] == 1

        # check number of edges and nodes
        assert len(mesh["negative particle"].nodes) == var_pts[r]
        assert (
            len(mesh["negative particle"].edges)
            == len(mesh["negative particle"].nodes) + 1
        )


class TestSpectralVolume1DSubMesh:
    def test_exceptions(self):
        edges = np.array([0, 0.3, 1])
        submesh_params = {"edges": edges}
        mesh = pybamm.MeshGenerator(pybamm.SpectralVolume1DSubMesh, submesh_params)

        # error if npts+1 != len(edges)
        lims = {"x_n": {"min": 0, "max": 1}}
        npts = {"x_n": 10}
        with pytest.raises(pybamm.GeometryError):
            mesh(lims, npts)

        # error if lims[0] not equal to edges[0]
        lims = {"x_n": {"min": 0.1, "max": 1}}
        npts = {"x_n": len(edges) - 1}
        with pytest.raises(pybamm.GeometryError):
            mesh(lims, npts)

        # error if lims[-1] not equal to edges[-1]
        lims = {"x_n": {"min": 0, "max": 10}}
        npts = {"x_n": len(edges) - 1}
        with pytest.raises(pybamm.GeometryError):
            mesh(lims, npts)

    def test_mesh_creation_no_parameters(self, r, geometry):
        edges = np.array([0, 0.3, 1])
        order = 3
        submesh_params = {"edges": edges, "order": order}
        submesh_types = {
            "negative particle": pybamm.MeshGenerator(
                pybamm.SpectralVolume1DSubMesh, submesh_params
            )
        }
        var_pts = {r: len(edges) - 1}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # check boundary locations
        assert mesh["negative particle"].edges[0] == 0
        assert mesh["negative particle"].edges[-1] == 1

        # check number of edges and nodes
        assert len(mesh["negative particle"].sv_nodes) == var_pts[r]
        assert len(mesh["negative particle"].nodes) == order * var_pts[r]
        assert (
            len(mesh["negative particle"].edges)
            == len(mesh["negative particle"].nodes) + 1
        )

        # check Chebyshev subdivision locations
        for a, b in zip(
            mesh["negative particle"].edges.tolist(),
            [0, 0.075, 0.225, 0.3, 0.475, 0.825, 1],
            strict=False,
        ):
            assert a == pytest.approx(b)

        # test uniform submesh creation
        submesh_params = {"order": order}
        submesh_types = {
            "negative particle": pybamm.MeshGenerator(
                pybamm.SpectralVolume1DSubMesh, submesh_params
            )
        }
        var_pts = {r: 2}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        for a, b in zip(
            mesh["negative particle"].edges.tolist(),
            [0.0, 0.125, 0.375, 0.5, 0.625, 0.875, 1.0],
            strict=False,
        ):
            assert a == pytest.approx(b)


class TestSymmetricPolynomialGalerkin1DSubMesh:
    def test_exceptions(self):
        mesh = pybamm.SymmetricPolynomialGalerkin1DSubMesh
        with pytest.raises(pybamm.GeometryError, match="sphere"):
            mesh({"x_n": {"min": 0, "max": 1}}, {"x_n": 6})
        with pytest.raises(pybamm.GeometryError, match="sphere"):
            mesh({"r_n": {"min": 0.1, "max": 1}}, {"r_n": 6})
        with pytest.raises(pybamm.GeometryError, match="at least 2"):
            mesh({"r_n": {"min": 0, "max": 1}}, {"r_n": 1})
        with pytest.raises(pybamm.GeometryError, match="a single variable"):
            mesh({}, {"r_n": 6})

    @pytest.mark.parametrize("npts", [2, 6, 11])
    def test_mesh_creation(self, r, npts):
        geometry = {"negative particle": {r: {"min": 0, "max": 2}}}
        submesh_types = {
            "negative particle": pybamm.SymmetricPolynomialGalerkin1DSubMesh
        }
        submesh = pybamm.Mesh(geometry, submesh_types, {r: npts})["negative particle"]

        assert submesh.npts == npts
        assert submesh.nodes.size == npts
        assert submesh.edges.size == submesh.n_edges == 2 * npts - 1
        assert submesh.nodes[-1] == submesh.edges[-1] == 2
        assert np.all(np.diff(submesh.nodes) > 0)
        assert np.all(np.diff(submesh.edges) > 0)
        x, _ = pybamm.SymmetricPolynomialGalerkin1DSubMesh.gauss_rule(npts - 1)
        np.testing.assert_allclose(submesh.nodes[:-1], 2 * x, rtol=1e-15)

    @pytest.mark.parametrize("n", range(1, 11))
    def test_gauss_rule_averages_even_polynomials_exactly(self, n):
        x, w = pybamm.SymmetricPolynomialGalerkin1DSubMesh.gauss_rule(n)
        k = np.arange(2 * n)
        averages = (w[:, None] * x[:, None] ** (2 * k)).sum(axis=0)
        np.testing.assert_allclose(averages, 3 / (2 * k + 3), rtol=1e-12)

    def test_gauss_rule_is_cached_and_read_only(self):
        x, w = pybamm.SymmetricPolynomialGalerkin1DSubMesh.gauss_rule(5)
        assert pybamm.SymmetricPolynomialGalerkin1DSubMesh.gauss_rule(5)[0] is x
        assert not x.flags.writeable
        assert not w.flags.writeable

    def test_input_radius_gives_symbolic_submesh(self, r):
        mesh = pybamm.SymmetricPolynomialGalerkin1DSubMesh
        radius = pybamm.InputParameter("R")
        submesh = mesh({r: {"min": 0, "max": radius}}, {"r": 6})
        assert type(submesh) is pybamm.SymbolicSymmetricPolynomialGalerkin1DSubMesh
        assert isinstance(submesh, mesh)
        assert submesh.length == radius
        assert submesh.min == 0
        assert submesh.edges[-1] == submesh.nodes[-1] == 1

        numeric = mesh({r: {"min": 0, "max": 2}}, {"r": 6})
        assert type(numeric) is mesh
        physical = submesh.at_inputs({"R": 2.0})
        assert type(physical) is mesh
        for name in ["edges", "nodes", "d_edges", "d_nodes"]:
            np.testing.assert_array_equal(
                getattr(physical, name), getattr(numeric, name)
            )
        ghost = submesh.create_ghost_cell("right")
        assert type(ghost) is pybamm.SymbolicSubMesh1D
        assert ghost.length == radius

    def test_symbolic_class_with_numerical_radius(self, r):
        lims = {r: {"min": 0, "max": 2}}
        submesh = pybamm.SymbolicSymmetricPolynomialGalerkin1DSubMesh(lims, {"r": 6})
        assert submesh.length == 2
        assert submesh.edges[-1] == 1

    def test_subclass_with_input_radius_is_deprecated(self, r):
        lims = {r: {"min": 0, "max": pybamm.InputParameter("R")}}
        with pytest.warns(DeprecationWarning, match=r"CustomSPGSubMesh has a radius"):
            submesh = CustomSPGSubMesh(lims, {"r": 6})
        expected = pybamm.SymmetricPolynomialGalerkin1DSubMesh(lims, {"r": 6})
        assert isinstance(submesh, CustomSPGSubMesh)
        assert isinstance(submesh, pybamm.SymbolicSymmetricPolynomialGalerkin1DSubMesh)
        assert type(submesh).__name__ == "CustomSPGSubMesh"
        assert submesh.describe() == "6 points"
        assert submesh.length == expected.length
        for name in ["edges", "nodes", "d_edges", "d_nodes"]:
            np.testing.assert_array_equal(
                getattr(submesh, name), getattr(expected, name)
            )
        physical = submesh.at_inputs({"R": 2.0})
        assert type(physical) is CustomSPGSubMesh
        np.testing.assert_array_equal(
            physical.nodes, expected.at_inputs({"R": 2.0}).nodes
        )

    def test_subclass_with_input_radius_pickles(self, r):
        lims = {r: {"min": 0, "max": pybamm.InputParameter("R")}}
        with pytest.warns(DeprecationWarning, match=r"CustomSPGSubMesh has a radius"):
            submesh = CustomSPGSubMesh(lims, {"r": 6})
        loaded = pickle.loads(pickle.dumps(submesh))
        copied = copy.copy(submesh)
        json_loaded = decode(json.loads(json.dumps(encode(submesh))))
        for other in [loaded, copied, json_loaded]:
            assert type(other) is type(submesh)
            assert other.length == submesh.length
            np.testing.assert_array_equal(other.nodes, submesh.nodes)

    @pytest.mark.parametrize("radius", [1.0, pybamm.InputParameter("R")])
    def test_subclass_with_more_arguments(self, r, radius):
        geometry = {"negative particle": {r: {"min": 0, "max": radius}}}
        generator = pybamm.MeshGenerator(CustomSPGSubMeshWithLabel, {"label": "y"})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            mesh = pybamm.Mesh(geometry, {"negative particle": generator}, {r: 6})
            positional = CustomSPGSubMeshWithLabel(
                {r: {"min": 0, "max": radius}}, {"r": 6}, "z"
            )
        assert mesh["negative particle"].label == "y"
        assert positional.label == "z"
        assert positional.npts == 6

    def test_subclass_calling_the_initialiser_by_name(self, r):
        class Subclass(pybamm.SymmetricPolynomialGalerkin1DSubMesh):
            def __init__(self, lims, npts):
                pybamm.SymmetricPolynomialGalerkin1DSubMesh.__init__(self, lims, npts)

        lims = {r: {"min": 0, "max": pybamm.InputParameter("R")}}
        with pytest.warns(DeprecationWarning, match=r"Subclass has a radius"):
            submesh = Subclass(lims, {"r": 6})
        assert isinstance(submesh, pybamm.SymbolicSubMesh1D)
        assert submesh.length == pybamm.InputParameter("R")
        assert submesh.edges[-1] == 1

    def test_subclass_that_cannot_be_symbolic(self, r):
        class Subclass(pybamm.SymmetricPolynomialGalerkin1DSubMesh):
            def __new__(cls, lims, npts):
                return object.__new__(cls)

        lims = {r: {"min": 0, "max": pybamm.InputParameter("R")}}
        with pytest.raises(pybamm.GeometryError, match=r"Subclass needs a radius that"):
            Subclass(lims, {"r": 6})

    def test_old_json_with_length_loads_as_symbolic(self, r):
        # Files from before the symbolic class store an input radius as "length"
        lims = {r: {"min": 0, "max": pybamm.InputParameter("R")}}
        submesh = pybamm.SymmetricPolynomialGalerkin1DSubMesh(lims, {"r": 6})
        snippet = {
            key: value for key, value in submesh.to_json().items() if key != "tabs"
        }
        loaded = pybamm.SymmetricPolynomialGalerkin1DSubMesh._from_json(snippet)
        assert type(loaded) is pybamm.SymbolicSymmetricPolynomialGalerkin1DSubMesh
        assert loaded.length == submesh.length
        np.testing.assert_array_equal(loaded.nodes, submesh.nodes)

    def test_old_pickle_with_length_loads_as_symbolic(self, r):
        lims = {r: {"min": 0, "max": pybamm.InputParameter("R")}}
        submesh = pybamm.SymmetricPolynomialGalerkin1DSubMesh(lims, {"r": 6})
        state = old_state(submesh)
        data = pickle_with_state(pybamm.SymmetricPolynomialGalerkin1DSubMesh, state)
        loaded = pickle.loads(data)
        assert type(loaded) is pybamm.SymbolicSymmetricPolynomialGalerkin1DSubMesh
        assert loaded.length == submesh.length
        assert loaded.npts == 6
        np.testing.assert_array_equal(loaded.nodes, submesh.nodes)

    def test_copy_keeps_class(self, r):
        lims = {r: {"min": 0, "max": pybamm.InputParameter("R")}}
        submesh = pybamm.SymmetricPolynomialGalerkin1DSubMesh(lims, {"r": 6})
        for copied in [copy.copy(submesh), pickle.loads(pickle.dumps(submesh))]:
            assert type(copied) is type(submesh)
            assert copied.length == submesh.length

    def test_to_json_round_trip(self, r):
        geometry = {"negative particle": {r: {"min": 0, "max": 2}}}
        submesh_types = {
            "negative particle": pybamm.SymmetricPolynomialGalerkin1DSubMesh
        }
        submesh = pybamm.Mesh(geometry, submesh_types, {r: 6})["negative particle"]

        new_submesh = pybamm.SymmetricPolynomialGalerkin1DSubMesh._from_json(
            submesh.to_json()
        )

        np.testing.assert_array_equal(new_submesh.edges, submesh.edges)
        np.testing.assert_array_equal(new_submesh.nodes, submesh.nodes)
        assert new_submesh.npts == submesh.npts
        assert new_submesh.coord_sys == "spherical polar"
