#
# Test for the Finite Volume Mesh class
#

import copy
import pickle
import re
import warnings

import numpy as np
import pytest

import pybamm
from pybamm.expression_tree.operations.serialise_kernel import encode
from tests import pickle_with_state


class LengthSubMesh(pybamm.SubMesh1D):
    """A custom submesh that sets its length, as symbolic submeshes once did."""

    supports_symbolic_limits = True

    def __init__(self, lims, npts):
        spatial_var, spatial_lims, _ = self.read_lims(lims)
        points = npts[spatial_var.name]
        super().__init__(np.linspace(0, 1, points + 1), spatial_var.coord_sys)
        self.length = spatial_lims["max"] - spatial_lims["min"]
        self.min = spatial_lims["min"]

    def describe(self):
        return f"{self.npts} points"


class SlottedSubMesh(pybamm.SubMesh):
    __slots__ = ("extra",)

    def __init__(self):
        self._npts = 2
        self._dimension = 1
        self.coord_sys = "cartesian"
        self.extra = "hello"


class SlottedSubMesh1D(pybamm.SubMesh1D):
    __slots__ = ("extra",)

    def __init__(self):
        super().__init__(np.linspace(0, 1, 3), "cartesian")
        self.extra = "hello"


def get_param():
    return pybamm.ParameterValues(
        {
            "Negative electrode thickness [m]": 0.1,
            "Separator thickness [m]": 0.2,
            "Positive electrode thickness [m]": 0.3,
            "Negative particle radius [m]": 0.4,
            "Positive particle radius [m]": 0.5,
        }
    )


class TestMesh:
    @pytest.fixture(scope="class")
    def submesh_types(self):
        submesh_types = {
            "negative electrode": pybamm.Uniform1DSubMesh,
            "separator": pybamm.Uniform1DSubMesh,
            "positive electrode": pybamm.Uniform1DSubMesh,
            "negative particle": pybamm.Uniform1DSubMesh,
            "positive particle": pybamm.Uniform1DSubMesh,
            "current collector": pybamm.SubMesh0D,
        }
        return submesh_types

    def test_mesh_creation_no_parameters(self):
        r = pybamm.SpatialVariable(
            "r", domain=["negative particle"], coord_sys="spherical polar"
        )

        geometry = {
            "negative particle": {r: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}
        }

        submesh_types = {"negative particle": pybamm.Uniform1DSubMesh}
        var_pts = {r: 20}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # check geometry
        assert mesh.geometry == geometry

        # check boundary locations
        assert mesh["negative particle"].edges[0] == 0
        assert mesh["negative particle"].edges[-1] == 1

        # check number of edges and nodes
        assert len(mesh["negative particle"].nodes) == var_pts[r]
        assert (
            len(mesh["negative particle"].edges)
            == len(mesh["negative particle"].nodes) + 1
        )

        # errors if old format
        geometry = {
            "negative particle": {
                "primary": {r: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}
            }
        }
        with pytest.raises(
            pybamm.GeometryError, match=r"Geometry should no longer be given keys"
        ):
            mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

    def test_mesh_creation(self, submesh_types):
        param = get_param()

        geometry = pybamm.battery_geometry()
        param.process_geometry(geometry)

        var_pts = {"x_n": 10, "x_s": 10, "x_p": 12, "r_n": 5, "r_p": 6}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # check geometry
        assert mesh.geometry == geometry

        # check boundary locations
        assert mesh["negative electrode"].edges[0] == 0
        assert mesh["positive electrode"].edges[-1] == pytest.approx(0.6)

        # check internal boundary locations
        assert mesh["negative electrode"].edges[-1] == mesh["separator"].edges[0]
        assert mesh["positive electrode"].edges[0] == mesh["separator"].edges[-1]
        for domain in mesh.base_domains:
            if domain != "current collector":
                assert len(mesh[domain].edges) == len(mesh[domain].nodes) + 1

    def test_init_failure(self, submesh_types):
        geometry = pybamm.battery_geometry()

        with pytest.raises(KeyError, match=r"Points not given"):
            pybamm.Mesh(geometry, submesh_types, {})

        var_pts = {"x_n": 10, "x_s": 10, "x_p": 12}
        geometry = pybamm.battery_geometry(options={"dimensionality": 1})
        with pytest.raises(KeyError, match=r"Points not given"):
            pybamm.Mesh(geometry, submesh_types, var_pts)

        # Not processing geometry parameters
        geometry = pybamm.battery_geometry()

        var_pts = {"x_n": 10, "x_s": 10, "x_p": 12, "r_n": 5, "r_p": 6}

        with pytest.raises(pybamm.DiscretisationError, match=r"Parameter values"):
            pybamm.Mesh(geometry, submesh_types, var_pts)

        # Geometry has an unrecognized variable type
        geometry["negative electrode"] = {
            "x_n": {"min": 0, "max": pybamm.Variable("var")}
        }
        with pytest.raises(NotImplementedError, match=r"for symbol var"):
            pybamm.Mesh(geometry, submesh_types, var_pts)

    def test_mesh_sizes(self, submesh_types):
        param = get_param()

        geometry = pybamm.battery_geometry()
        param.process_geometry(geometry)

        # provide mesh properties
        var_pts = {"x_n": 10, "x_s": 10, "x_p": 12, "r_n": 5, "r_p": 6}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        assert mesh["negative electrode"].npts == var_pts["x_n"]
        assert mesh["separator"].npts == var_pts["x_s"]
        assert mesh["positive electrode"].npts == var_pts["x_p"]

        assert len(mesh["negative electrode"].edges) - 1 == var_pts["x_n"]
        assert len(mesh["separator"].edges) - 1 == var_pts["x_s"]
        assert len(mesh["positive electrode"].edges) - 1 == var_pts["x_p"]

    def test_mesh_sizes_using_standard_spatial_vars(self, submesh_types):
        param = get_param()

        geometry = pybamm.battery_geometry()
        param.process_geometry(geometry)

        # provide mesh properties
        var = pybamm.standard_spatial_vars
        var_pts = {var.x_n: 10, var.x_s: 10, var.x_p: 12, var.r_n: 5, var.r_p: 6}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        assert mesh["negative electrode"].npts == var_pts[var.x_n]
        assert mesh["separator"].npts == var_pts[var.x_s]
        assert mesh["positive electrode"].npts == var_pts[var.x_p]

        assert len(mesh["negative electrode"].edges) - 1 == var_pts[var.x_n]
        assert len(mesh["separator"].edges) - 1 == var_pts[var.x_s]
        assert len(mesh["positive electrode"].edges) - 1 == var_pts[var.x_p]

    def test_combine_submeshes(self, submesh_types):
        param = get_param()

        geometry = pybamm.battery_geometry()
        param.process_geometry(geometry)

        # provide mesh properties
        var_pts = {"x_n": 10, "x_s": 10, "x_p": 12, "r_n": 5, "r_p": 6}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # create submesh
        submesh = mesh[("negative electrode", "separator")]
        assert submesh.edges[0] == 0
        assert submesh.edges[-1] == mesh["separator"].edges[-1]
        np.testing.assert_almost_equal(
            submesh.nodes
            - np.concatenate(
                [mesh["negative electrode"].nodes, mesh["separator"].nodes]
            ),
            0,
        )
        assert submesh.internal_boundaries == [0.1]
        with pytest.raises(pybamm.DomainError):
            mesh.combine_submeshes("negative electrode", "positive electrode")
        with pytest.raises(KeyError, match=r"'not a domain' is not a domain"):
            mesh["not a domain"]
        with pytest.raises(KeyError, match=r"'not a domain' is not a domain"):
            mesh[("negative electrode", "not a domain")]
        nested = mesh[[("negative electrode", "separator")]]
        np.testing.assert_array_equal(nested.nodes, submesh.nodes)
        with pytest.raises(KeyError) as error:
            mesh["not a domain"]
        assert "('negative electrode', 'separator')" not in str(error.value)

        # test errors
        geometry = {
            "negative electrode": {"x_n": {"min": 0, "max": 0.5}},
            "negative particle": {"r_n": {"min": 0.5, "max": 1}},
        }
        param.process_geometry(geometry)

        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        with pytest.raises(pybamm.DomainError, match=r"trying"):
            mesh.combine_submeshes("negative electrode", "negative particle")

        with pytest.raises(
            ValueError, match=r"Submesh domains being combined cannot be empty"
        ):
            mesh.combine_submeshes()

        # test symbolic submesh
        new_submesh_types = submesh_types.copy()
        geometry = {
            "negative electrode": {
                "x_n": {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}
            },
            "separator": {
                "x_s": {"min": pybamm.Scalar(1), "max": pybamm.InputParameter("L")}
            },
        }
        param.process_geometry(geometry)
        for k in new_submesh_types:
            new_submesh_types[k] = pybamm.SymbolicUniform1DSubMesh
        mesh = pybamm.Mesh(geometry, new_submesh_types, var_pts)
        submesh = mesh[("negative electrode", "separator")]
        mesh.combine_submeshes("negative electrode", "separator")
        assert type(submesh) is pybamm.SymbolicSubMesh1D
        assert (
            submesh.length
            == mesh["separator"].length + mesh["negative electrode"].length
        )
        assert submesh.min == mesh["negative electrode"].min
        assert submesh.internal_boundaries == [mesh["separator"].min]
        ghost = mesh[("negative electrode_left ghost cell", "negative electrode")]
        assert type(ghost) is pybamm.SymbolicSubMesh1D
        assert ghost.length == mesh["negative electrode"].length

    @staticmethod
    def _combined_symbolic_and_numeric_meshes():
        """Three symbolic domains of different lengths, and the same geometry numeric."""
        domains = ["negative electrode", "separator", "positive electrode"]
        lengths = dict(zip(domains, [1.0, 2.0, 3.0], strict=True))
        input_names = dict(zip(domains, ["L_n", "L_s", "L_p"], strict=True))
        npts = dict(zip(domains, [2, 3, 4], strict=True))
        variables = {
            domain: pybamm.SpatialVariable(
                f"x_{domain[0]}", [domain], coord_sys="cartesian"
            )
            for domain in domains
        }

        def make_mesh(symbolic):
            geometry = {}
            start = 0
            for domain in domains:
                if symbolic:
                    length = pybamm.InputParameter(input_names[domain])
                else:
                    length = lengths[domain]
                geometry[domain] = {
                    variables[domain]: {"min": start, "max": start + length}
                }
                start = start + length
            submesh_type = (
                pybamm.SymbolicUniform1DSubMesh if symbolic else pybamm.Uniform1DSubMesh
            )
            return pybamm.Mesh(
                geometry,
                dict.fromkeys(domains, submesh_type),
                {variables[domain]: npts[domain] for domain in domains},
            )

        inputs = {input_names[domain]: lengths[domain] for domain in domains}
        return make_mesh(True), make_mesh(False), domains, inputs

    def test_combined_symbolic_submesh_at_inputs(self):
        symbolic, numeric, domains, inputs = (
            self._combined_symbolic_and_numeric_meshes()
        )
        nested_key = (("negative electrode", "separator"), "positive electrode")
        nested = symbolic[nested_key]
        np.testing.assert_allclose(
            [
                float(np.squeeze(boundary.evaluate(inputs=inputs)))
                for boundary in nested.internal_boundaries
            ],
            [1.0, 3.0],
            rtol=1e-15,
        )
        keys = [
            tuple(domains),
            nested_key,
            ("negative electrode_left ghost cell", "negative electrode"),
        ]
        for key in keys:
            physical = symbolic[key].at_inputs(inputs)
            expected = numeric[key]
            assert type(physical) is pybamm.SubMesh1D
            assert physical.tabs == expected.tabs
            assert physical.npts == expected.npts
            for name in ["edges", "nodes", "d_edges", "d_nodes"]:
                np.testing.assert_allclose(
                    getattr(physical, name), getattr(expected, name), rtol=1e-15
                )
            np.testing.assert_allclose(
                physical.internal_boundaries, expected.internal_boundaries, rtol=1e-15
            )

    def test_submesh_coord_sys_unset_raises_like_a_missing_attribute(self):
        class BareSubMesh(pybamm.SubMesh):
            pass

        submesh = BareSubMesh()
        assert not hasattr(submesh, "coord_sys")
        with pytest.raises(AttributeError, match=r"coord_sys"):
            submesh.coord_sys

    def test_combined_symbolic_submesh_json_round_trip(self):
        symbolic, _, domains, inputs = self._combined_symbolic_and_numeric_meshes()
        submesh = symbolic[tuple(domains)]
        loaded = pybamm.SymbolicSubMesh1D._from_json(submesh.to_json())
        assert loaded.parts is not None
        assert [part.n_edges for part in loaded.parts] == [
            part.n_edges for part in submesh.parts
        ]
        for loaded_part, part in zip(loaded.parts, submesh.parts, strict=True):
            assert loaded_part.length == part.length
            assert loaded_part.min == part.min
        np.testing.assert_allclose(
            loaded.at_inputs(inputs).edges, submesh.at_inputs(inputs).edges, rtol=1e-15
        )

    @pytest.mark.parametrize("symbolic", ["negative electrode", "separator"])
    def test_combine_symbolic_and_numerical_submeshes_raises(self, symbolic):
        # A numerical submesh first used to give wrong points, and a symbolic one
        # first an AttributeError
        x_n = pybamm.SpatialVariable(
            "x_n", ["negative electrode"], coord_sys="cartesian"
        )
        x_s = pybamm.SpatialVariable("x_s", ["separator"], coord_sys="cartesian")
        geometry = {
            "negative electrode": {x_n: {"min": 0, "max": 1}},
            "separator": {x_s: {"min": 1, "max": 2}},
        }
        submesh_types = dict.fromkeys(geometry, pybamm.Uniform1DSubMesh)
        submesh_types[symbolic] = pybamm.SymbolicUniform1DSubMesh
        mesh = pybamm.Mesh(geometry, submesh_types, {x_n: 3, x_s: 3})
        (numerical,) = set(geometry) - {symbolic}
        with pytest.raises(
            pybamm.GeometryError,
            match=re.escape(
                f"Cannot combine the submeshes of ['{numerical}'], whose limits are "
                f"numbers, with the symbolic submeshes of ['{symbolic}']"
            ),
        ):
            mesh[("negative electrode", "separator")]

    @staticmethod
    def make_input_length_mesh(submesh_type):
        """A mesh of one domain whose length is an input, with ``submesh_type``."""
        x = pybamm.SpatialVariable("x", ["negative electrode"], coord_sys="cartesian")
        geometry = {
            "negative electrode": {x: {"min": 1, "max": pybamm.InputParameter("L")}}
        }
        return pybamm.Mesh(geometry, {"negative electrode": submesh_type}, {x: 4})

    def test_submesh_setting_length_is_deprecated(self):
        with pytest.warns(DeprecationWarning, match=r"LengthSubMesh sets length"):
            mesh = self.make_input_length_mesh(LengthSubMesh)
        expected = self.make_input_length_mesh(pybamm.SymbolicUniform1DSubMesh)
        submesh = mesh["negative electrode"]
        assert isinstance(submesh, LengthSubMesh)
        assert isinstance(submesh, pybamm.SymbolicSubMesh1D)
        assert type(submesh).__name__ == "LengthSubMesh"
        assert submesh.describe() == "4 points"
        ghost = mesh["negative electrode_left ghost cell"]
        assert type(ghost) is pybamm.SymbolicSubMesh1D
        for domain in ["negative electrode", "negative electrode_left ghost cell"]:
            assert mesh[domain].length == expected[domain].length
            assert mesh[domain].min == expected[domain].min
            np.testing.assert_array_equal(mesh[domain].edges, expected[domain].edges)

        physical = submesh.at_inputs({"L": 3.0})
        assert type(physical) is LengthSubMesh
        assert not hasattr(physical, "length")
        np.testing.assert_array_equal(physical.edges, [1, 1.5, 2, 2.5, 3])

    def test_submesh_setting_length_is_stored_as_is(self):
        x = pybamm.SpatialVariable("x", ["negative electrode"], coord_sys="cartesian")
        lims = {x: {"min": 0, "max": pybamm.InputParameter("L")}}
        submesh = LengthSubMesh(lims, {"x": 4})
        mesh = self.make_input_length_mesh(pybamm.SymbolicUniform1DSubMesh)
        with pytest.warns(DeprecationWarning, match=r"LengthSubMesh sets length"):
            mesh["negative electrode"] = submesh
        assert mesh["negative electrode"] is submesh
        assert isinstance(submesh, pybamm.SymbolicSubMesh1D)

    def test_submesh_setting_length_discretises_as_symbolic(self):
        results = []
        for submesh_type in [LengthSubMesh, pybamm.SymbolicUniform1DSubMesh]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                mesh = self.make_input_length_mesh(submesh_type)
            disc = pybamm.Discretisation(
                mesh, {"negative electrode": pybamm.FiniteVolume()}
            )
            var = pybamm.Variable("c", domain="negative electrode")
            disc.bcs = {
                var: {
                    "left": (pybamm.Scalar(0), "Neumann"),
                    "right": (pybamm.Scalar(1), "Dirichlet"),
                }
            }
            disc.set_variable_slices([var])
            symbol = disc.process_symbol(pybamm.div(pybamm.grad(var)))
            y = np.linspace(0, 1, 4) ** 2
            results.append(symbol.evaluate(None, y, inputs={"L": 3.0}))
        np.testing.assert_array_equal(results[0], results[1])

    def test_submesh_setting_length_pickles(self):
        with pytest.warns(DeprecationWarning, match=r"LengthSubMesh sets length"):
            mesh = self.make_input_length_mesh(LengthSubMesh)
        submesh = mesh["negative electrode"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded = pickle.loads(pickle.dumps(mesh))["negative electrode"]
            copied = copy.copy(submesh)
        for other in [loaded, copied]:
            assert type(other) is type(submesh)
            assert other.length == submesh.length
            assert other.describe() == "4 points"

    def test_submesh_setting_length_without_json_hooks_fails_to_save(self):
        # As before SymbolicSubMesh1D: the custom class cannot read the file back
        with pytest.warns(DeprecationWarning, match=r"LengthSubMesh sets length"):
            mesh = self.make_input_length_mesh(LengthSubMesh)
        with pytest.raises(
            pybamm.SerialisationError, match=r"LengthSubMesh is missing _from_json"
        ):
            encode(mesh["negative electrode"])

    def test_old_pickle_of_submesh_setting_length(self):
        # Before SymbolicSubMesh1D, a pickle held the custom class itself
        x = pybamm.SpatialVariable("x", ["negative electrode"], coord_sys="cartesian")
        lims = {x: {"min": 0, "max": pybamm.InputParameter("L")}}
        submesh = LengthSubMesh(lims, {"x": 4})
        state = {key: value for key, value in vars(submesh).items() if key != "_npts"}
        state["npts"] = submesh.npts
        loaded = pickle.loads(pickle_with_state(LengthSubMesh, state))
        assert isinstance(loaded, LengthSubMesh)
        assert isinstance(loaded, pybamm.SymbolicSubMesh1D)
        assert loaded.length == submesh.length
        assert loaded.describe() == "4 points"

    def test_combine_submeshes_unsupported_dimension(self, submesh_types):
        class Block(pybamm.SubMesh):
            def __init__(self):
                self.npts = 1
                self.dimension = 3
                self.coord_sys = "cartesian"

        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(geometry, submesh_types, {"x_n": 10})
        mesh["block"] = Block()
        with pytest.raises(
            pybamm.GeometryError, match=r"Cannot combine submeshes of types \['Block'\]"
        ):
            mesh.combine_submeshes("block")

    def test_submeshes_of_kind_checks_every_submesh(self, submesh_types):
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(geometry, submesh_types, {"x_n": 10})
        names = ("negative electrode",)
        assert mesh._submeshes_of_kind(names, pybamm.SubMesh1D) == [mesh[names[0]]]
        with pytest.raises(pybamm.GeometryError, match=r"types \['Uniform1DSubMesh'\]"):
            mesh._submeshes_of_kind(names, pybamm.SubMesh2D)

    def test_limit_that_is_a_dict(self, submesh_types):
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": {"value": 1}}}}
        with pytest.raises(
            pybamm.GeometryError, match=r"The limits \['max'\] of 'x_n' are dicts"
        ):
            pybamm.Mesh(geometry, submesh_types, {"x_n": 10})

    def test_tab_that_is_not_a_dict(self):
        geometry = {
            "current collector": {
                "z": {"min": 0, "max": 1},
                "tabs": {"negative": 0.5, "positive": {"z_centre": 1}},
            }
        }
        with pytest.raises(
            pybamm.GeometryError, match=r"The tabs \['negative'\] are not dicts"
        ):
            pybamm.Mesh(
                geometry, {"current collector": pybamm.Uniform1DSubMesh}, {"z": 10}
            )

    @pytest.mark.parametrize("submesh_type", ["Uniform1DSubMesh", dict])
    def test_submesh_type_neither_submesh_class_nor_generator(self, submesh_type):
        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        with pytest.raises(
            pybamm.GeometryError,
            match=r"domain 'negative electrode'.*neither a pybamm.SubMesh class",
        ):
            pybamm.Mesh(geometry, {"negative electrode": submesh_type}, {"x_n": 10})

    def test_combine_submeshes_of_kinds_that_do_not_combine(self, submesh_types):
        class Sheet(pybamm.SubMesh):
            def __init__(self):
                self.npts = 1
                self.dimension = 2
                self.coord_sys = "cartesian"

        geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(geometry, submesh_types, {"x_n": 10})
        mesh["left sheet"] = Sheet()
        mesh["right sheet"] = Sheet()
        with pytest.raises(
            pybamm.GeometryError, match=r"Cannot combine submeshes of types \['Sheet'\]"
        ):
            mesh.combine_submeshes("left sheet", "right sheet")

        mesh["left point"] = pybamm.SubMesh0D({"x": {"position": 0}})
        mesh["right point"] = pybamm.SubMesh0D({"x": {"position": 0}})
        with pytest.raises(
            pybamm.GeometryError,
            match=r"Cannot combine submeshes of types \['SubMesh0D'\]",
        ):
            mesh.combine_submeshes("left point", "right point")

    def test_numeric_limit_after_symbolic_limit(self):
        r = pybamm.SpatialVariable(
            "r", domain=["negative particle"], coord_sys="spherical polar"
        )
        # A limit that is neither a symbol nor a number is used as it is
        geometry = {
            "negative particle": {r: {"min": pybamm.Scalar(0), "max": np.array(1.0)}}
        }
        mesh = pybamm.Mesh(
            geometry, {"negative particle": pybamm.Uniform1DSubMesh}, {r: 10}
        )
        np.testing.assert_allclose(mesh["negative particle"].edges[[0, -1]], [0, 1])

    def test_combine_submeshes_2d(self):
        # 2D geometry
        x = pybamm.SpatialVariable(
            "x", domain=["negative electrode", "separator"], direction="lr"
        )
        z = pybamm.SpatialVariable(
            "z", domain=["negative electrode", "separator"], direction="tb"
        )
        geometry = {
            "negative electrode": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            },
            "separator": {
                x: {"min": pybamm.Scalar(1), "max": pybamm.Scalar(2)},
            },
        }
        submesh_types = {
            "negative electrode": pybamm.Uniform2DSubMesh,
            "separator": pybamm.Uniform1DSubMesh,
        }
        var_pts = {
            x: 10,
            z: 10,
        }
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        with pytest.raises(pybamm.GeometryError, match=r"Cannot combine"):
            mesh[("negative electrode", "separator")]

        geometry = {
            "negative electrode": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            },
            "separator": {
                x: {"min": pybamm.Scalar(1), "max": pybamm.Scalar(2)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(0.5)},
            },
        }
        submesh_types = {
            "negative electrode": pybamm.Uniform2DSubMesh,
            "separator": pybamm.Uniform2DSubMesh,
        }
        var_pts = {
            x: 10,
            z: 10,
        }
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        with pytest.raises(pybamm.DomainError, match=r"lr edges are not aligned"):
            mesh[("negative electrode_left ghost cell", "separator")]

        geometry = {
            "left": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            },
            "right": {
                x: {"min": pybamm.Scalar(1), "max": pybamm.Scalar(2)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(0.5)},
            },
        }
        submesh_types = {
            "left": pybamm.Uniform2DSubMesh,
            "right": pybamm.Uniform2DSubMesh,
        }
        var_pts = {
            x: 10,
            z: 10,
        }
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        with pytest.raises(pybamm.DomainError, match=r"tb edges are not aligned"):
            mesh[("left", "right")]

        geometry = {
            "top": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            },
            "bottom": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(2), "max": pybamm.Scalar(3)},
            },
        }
        submesh_types = {
            "top": pybamm.Uniform2DSubMesh,
            "bottom": pybamm.Uniform2DSubMesh,
        }
        var_pts = {
            x: 10,
            z: 10,
        }
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        with pytest.raises(pybamm.DomainError, match=r"tb edges are not aligned"):
            mesh[("top", "bottom")]

        geometry = {
            "top": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            },
            "bottom": {
                x: {"min": pybamm.Scalar(1), "max": pybamm.Scalar(2)},
                z: {"min": pybamm.Scalar(1), "max": pybamm.Scalar(2)},
            },
        }
        submesh_types = {
            "top": pybamm.Uniform2DSubMesh,
            "bottom": pybamm.Uniform2DSubMesh,
        }
        var_pts = {
            x: 10,
            z: 10,
        }
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        with pytest.raises(pybamm.DomainError, match=r"lr edges are not aligned"):
            mesh[("top", "bottom")]

        geometry = {
            "top": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
            },
            "bottom": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)},
                z: {"min": pybamm.Scalar(1), "max": pybamm.Scalar(2)},
            },
        }
        submesh_types = {
            "top": pybamm.Uniform2DSubMesh,
            "bottom": pybamm.Uniform2DSubMesh,
        }
        var_pts = {
            x: 10,
            z: 10,
        }
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        assert mesh[("top", "bottom")].edges_lr[0] == 0
        assert mesh[("top", "bottom")].edges_lr[-1] == 1
        assert mesh[("top", "bottom")].edges_tb[0] == 0
        assert mesh[("top", "bottom")].edges_tb[-1] == 2

    def test_ghost_cells(self, submesh_types):
        param = get_param()

        geometry = pybamm.battery_geometry()
        param.process_geometry(geometry)

        # provide mesh properties
        var_pts = {"x_n": 10, "x_s": 10, "x_p": 12, "r_n": 5, "r_p": 6}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        np.testing.assert_array_equal(
            mesh["negative electrode_left ghost cell"].edges[1],
            mesh["negative electrode"].edges[0],
        )
        np.testing.assert_array_equal(
            mesh["negative electrode_left ghost cell"].edges[0],
            -mesh["negative electrode"].edges[1],
        )
        np.testing.assert_array_equal(
            mesh["positive electrode_right ghost cell"].edges[0],
            mesh["positive electrode"].edges[-1],
        )

        # test symbolic mesh
        geometry = {
            "negative electrode": {
                "x_n": {"min": pybamm.Scalar(0), "max": pybamm.InputParameter("L_n")}
            },
            "separator": {
                "x_s": {
                    "min": pybamm.InputParameter("L_n"),
                    "max": pybamm.InputParameter("L"),
                }
            },
        }
        submesh_types = {
            "negative electrode": pybamm.SymbolicUniform1DSubMesh,
            "separator": pybamm.SymbolicUniform1DSubMesh,
        }
        var_pts = {
            "x_n": 10,
            "x_s": 10,
        }
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        np.testing.assert_array_equal(
            mesh["negative electrode_left ghost cell"].edges[1],
            mesh["negative electrode"].edges[0],
        )
        np.testing.assert_array_equal(
            mesh["negative electrode_left ghost cell"].edges[0],
            -mesh["negative electrode"].edges[1],
        )
        np.testing.assert_array_equal(
            mesh["separator_left ghost cell"].edges[1],
            mesh["separator"].edges[0],
        )
        np.testing.assert_array_equal(
            mesh["separator_left ghost cell"].edges[0],
            -mesh["separator"].edges[1],
        )

    def test_symbolic_mesh_ghost_cells(self, submesh_types):
        param = get_param()

        submesh_types.update({"negative electrode": pybamm.SymbolicUniform1DSubMesh})

        geometry = pybamm.battery_geometry()
        param.process_geometry(geometry)

        var_pts = {"x_n": 10, "x_s": 10, "x_p": 12, "r_n": 5, "r_p": 6}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        lgs_submesh = mesh["negative electrode_left ghost cell"]
        rgs_submesh = mesh["negative electrode_right ghost cell"]
        submesh = mesh["negative electrode"]

        np.testing.assert_array_equal(
            lgs_submesh.edges[1] * lgs_submesh.length + lgs_submesh.min,
            submesh.edges[0],
        )
        np.testing.assert_array_equal(
            rgs_submesh.edges[0] * rgs_submesh.length + rgs_submesh.min,
            submesh.edges[-1] * submesh.length + submesh.min,
        )

    def test_input_dependent_geometry_needs_symbolic_submesh(self):
        param = get_param()
        param.update(
            {
                "Negative electrode thickness [m]": "[input]",
                "Negative particle radius [m]": "[input]",
            }
        )
        var_pts = {"x_n": 10, "x_s": 10, "x_p": 12, "r_n": 5, "r_p": 6}

        def make_mesh(submesh_types):
            geometry = pybamm.battery_geometry()
            param.process_geometry(geometry)
            return pybamm.Mesh(geometry, submesh_types, var_pts)

        submesh_types = {
            "negative electrode": pybamm.Uniform1DSubMesh,
            "separator": pybamm.Uniform1DSubMesh,
            "positive electrode": pybamm.Uniform1DSubMesh,
            "negative particle": pybamm.Uniform1DSubMesh,
            "positive particle": pybamm.Uniform1DSubMesh,
            "current collector": pybamm.SubMesh0D,
        }
        thickness = "['Negative electrode thickness [m]']"
        radius = "['Negative particle radius [m]']"
        match = re.escape(
            "Geometry limits depend on input parameters, but the submesh types need "
            f"numerical limits: 'negative electrode' (Uniform1DSubMesh) depends on "
            f"{thickness}; 'separator' (Uniform1DSubMesh) depends on {thickness}; "
            f"'positive electrode' (Uniform1DSubMesh) depends on {thickness}; "
            f"'negative particle' (Uniform1DSubMesh) depends on {radius}. Use "
            "pybamm.SymbolicUniform1DSubMesh for ['negative electrode', "
            "'separator', 'positive electrode', 'negative particle'], or a custom "
            "submesh that subclasses pybamm.SymbolicSubMesh1D."
        )
        with pytest.raises(pybamm.GeometryError, match=match + "$"):
            make_mesh(dict(submesh_types))

        symbolic_domains = [
            "negative electrode",
            "separator",
            "positive electrode",
            "negative particle",
        ]
        mesh = make_mesh(
            {
                **submesh_types,
                **dict.fromkeys(symbolic_domains, pybamm.SymbolicUniform1DSubMesh),
            }
        )
        assert isinstance(mesh["negative particle"].length, pybamm.InputParameter)
        assert mesh["positive particle"].edges[-1] == pytest.approx(0.5)

    def test_input_dependent_geometry_names_the_domains_that_meet(self):
        # Following the advice must not lead to combining symbolic and numerical
        # submeshes, so the domains that meet the input-dependent one are named too
        param = get_param()
        param.update({"Positive electrode thickness [m]": "[input]"})
        geometry = pybamm.battery_geometry()
        param.process_geometry(geometry)
        var_pts = {"x_n": 10, "x_s": 10, "x_p": 12, "r_n": 5, "r_p": 6}
        submesh_types = {
            **dict.fromkeys(geometry, pybamm.Uniform1DSubMesh),
            "current collector": pybamm.SubMesh0D,
        }
        x_domains = ["negative electrode", "separator", "positive electrode"]
        match = re.escape(
            f"Use pybamm.SymbolicUniform1DSubMesh for {x_domains}, or a custom "
            "submesh that subclasses pybamm.SymbolicSubMesh1D. This includes the "
            "domains that meet them, as a symbolic submesh cannot be combined with a "
            "numerical one."
        )
        with pytest.raises(pybamm.GeometryError, match=match):
            pybamm.Mesh(geometry, dict(submesh_types), var_pts)

        submesh_types.update(dict.fromkeys(x_domains, pybamm.SymbolicUniform1DSubMesh))
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
        combined = mesh[tuple(x_domains)]
        assert isinstance(combined, pybamm.SymbolicSubMesh1D)

    def test_input_dependent_limit_does_not_meet_a_number(self):
        geometry = {
            "negative electrode": {"x_n": {"min": 0, "max": 1}},
            "positive electrode": {
                "x_p": {"min": pybamm.InputParameter("L"), "max": 2}
            },
        }
        submesh_types = dict.fromkeys(geometry, pybamm.Uniform1DSubMesh)
        with pytest.raises(
            pybamm.GeometryError,
            match=r"Use pybamm.SymbolicUniform1DSubMesh for \['positive electrode'\]",
        ):
            pybamm.Mesh(geometry, submesh_types, {"x_n": 3, "x_p": 3})

    def test_input_dependent_geometry_with_array_limit_raises(self):
        x_n = pybamm.SpatialVariable(
            "x_n", ["negative electrode"], coord_sys="cartesian"
        )
        x_s = pybamm.SpatialVariable("x_s", ["separator"], coord_sys="cartesian")
        geometry = {
            "negative electrode": {x_n: {"min": 0, "max": pybamm.InputParameter("L")}},
            "separator": {x_s: {"min": 1, "max": np.array([2.0, 3.0])}},
        }
        submesh_types = dict.fromkeys(geometry, pybamm.Uniform1DSubMesh)
        with pytest.raises(
            pybamm.GeometryError, match=r"'negative electrode' \(Uniform1DSubMesh\)"
        ):
            pybamm.Mesh(geometry, submesh_types, {x_n: 3, x_s: 3})

    def test_input_dependent_tabs_raise(self):
        z = pybamm.SpatialVariable("z", ["current collector"])
        geometry = {
            "current collector": {
                z: {"min": 0, "max": 1},
                "tabs": {
                    "negative": {"z_centre": pybamm.InputParameter("tab")},
                    "positive": {"z_centre": 1},
                },
            }
        }
        with pytest.raises(
            pybamm.GeometryError,
            match=re.escape(
                "Tab z_centre for 'negative' in domain 'current collector' depends "
                "on input parameter(s) ['tab']"
            ),
        ):
            pybamm.Mesh(
                geometry, {"current collector": pybamm.Uniform1DSubMesh}, {z: 10}
            )

    def test_mesh_coord_sys(self, submesh_types):
        param = get_param()

        geometry = pybamm.battery_geometry()
        param.process_geometry(geometry)

        var_pts = {"x_n": 10, "x_s": 10, "x_p": 12, "r_n": 5, "r_p": 6}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        for submesh in mesh.values():
            if not isinstance(submesh, pybamm.SubMesh0D):
                assert submesh.coord_sys in pybamm.KNOWN_COORD_SYS

    def test_unimplemented_meshes(self):
        var_pts = {"x_n": 10, "y": 10}
        geometry = {
            "negative electrode": {
                "x_n": {"min": 0, "max": 1},
                "y": {"min": 0, "max": 1},
            }
        }
        submesh_types = {"negative electrode": pybamm.Uniform1DSubMesh}
        with pytest.raises(pybamm.GeometryError):
            pybamm.Mesh(geometry, submesh_types, var_pts)

    def test_1plus1_d_tabs_left_right(self):
        param = pybamm.ParameterValues(
            values={
                "Electrode width [m]": 0.4,
                "Electrode height [m]": 0.5,
                "Negative tab centre z-coordinate [m]": 0.0,
                "Positive tab centre z-coordinate [m]": 0.5,
                "Negative electrode thickness [m]": 0.3,
                "Separator thickness [m]": 0.3,
                "Positive electrode thickness [m]": 0.3,
            }
        )

        geometry = pybamm.battery_geometry(
            include_particles=False, options={"dimensionality": 1}
        )
        param.process_geometry(geometry)

        var_pts = {"x_n": 10, "x_s": 7, "x_p": 12, "z": 24}

        submesh_types = {
            "negative electrode": pybamm.Uniform1DSubMesh,
            "separator": pybamm.Uniform1DSubMesh,
            "positive electrode": pybamm.Uniform1DSubMesh,
            "current collector": pybamm.Uniform1DSubMesh,
        }

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # negative tab should be "left"
        assert mesh["current collector"].tabs["negative tab"] == "left"

        # positive tab should be "right"
        assert mesh["current collector"].tabs["positive tab"] == "right"

    def test_1plus1_d_tabs_right_left(self):
        param = pybamm.ParameterValues(
            values={
                "Electrode width [m]": 0.4,
                "Electrode height [m]": 0.5,
                "Negative tab centre z-coordinate [m]": 0.5,
                "Positive tab centre z-coordinate [m]": 0.0,
                "Negative electrode thickness [m]": 0.3,
                "Separator thickness [m]": 0.3,
                "Positive electrode thickness [m]": 0.3,
            }
        )

        geometry = pybamm.battery_geometry(
            include_particles=False, options={"dimensionality": 1}
        )
        param.process_geometry(geometry)

        var_pts = {"x_n": 10, "x_s": 7, "x_p": 12, "z": 24}

        submesh_types = {
            "negative electrode": pybamm.Uniform1DSubMesh,
            "separator": pybamm.Uniform1DSubMesh,
            "positive electrode": pybamm.Uniform1DSubMesh,
            "current collector": pybamm.Uniform1DSubMesh,
        }

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        # negative tab should be "right"
        assert mesh["current collector"].tabs["negative tab"] == "right"

        # positive tab should be "left"
        assert mesh["current collector"].tabs["positive tab"] == "left"

    def test_to_json(self):
        r = pybamm.SpatialVariable(
            "r", domain=["negative particle"], coord_sys="spherical polar"
        )

        geometry = {
            "negative particle": {r: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}
        }

        submesh_types = {"negative particle": pybamm.Uniform1DSubMesh}
        var_pts = {r: 20}

        # create mesh
        mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

        mesh_json = mesh.to_json()

        assert mesh_json["submesh_pts"] == {"negative particle": {"r": 20}}
        assert mesh_json["base_domains"] == ["negative particle"]
        assert mesh_json["sub_mesh_domains"] == ["negative particle"]
        assert len(mesh_json["children"]) == 1
        assert isinstance(mesh_json["children"][0], pybamm.Uniform1DSubMesh)

    def test_compute_var_pts_from_thicknesses_cell_size(self):
        from pybamm.meshes.meshes import compute_var_pts_from_thicknesses

        electrode_thicknesses = {
            "negative electrode": 100e-6,
            "separator": 25e-6,
            "positive electrode": 100e-6,
        }

        cell_size = 5e-6  # 5 micrometres per cell
        var_pts = compute_var_pts_from_thicknesses(electrode_thicknesses, cell_size)

        assert isinstance(var_pts, dict)
        assert all(isinstance(v, dict) for v in var_pts.values())
        assert var_pts["negative electrode"]["x_n"] == 20
        assert var_pts["separator"]["x_s"] == 5
        assert var_pts["positive electrode"]["x_p"] == 20

    def test_compute_var_pts_from_thicknesses_invalid_thickness_type(self):
        from pybamm.meshes.meshes import compute_var_pts_from_thicknesses

        with pytest.raises(TypeError):
            compute_var_pts_from_thicknesses(["not", "a", "dict"], 1e-6)

    def test_compute_var_pts_from_thicknesses_invalid_grid_size(self):
        from pybamm.meshes.meshes import compute_var_pts_from_thicknesses

        electrode_thicknesses = {"negative electrode": 100e-6}
        with pytest.raises(ValueError):
            compute_var_pts_from_thicknesses(electrode_thicknesses, -1e-6)


class TestSubMesh:
    def test_npts_not_set(self):
        class NoPoints(pybamm.SubMesh):
            pass

        with pytest.raises(pybamm.NotSetUpError, match=r"NoPoints has not set npts"):
            NoPoints().npts
        assert not hasattr(NoPoints(), "npts")

    def test_old_pickle_keeps_npts_and_supplies_zero_dimension(self):
        # Pickles from before npts was a property hold it under its own name
        submesh = pybamm.SubMesh0D({"x": {"position": 0.5}})
        state = {
            key: value
            for key, value in vars(submesh).items()
            if key not in ("_npts", "_dimension")
        }
        data = pickle_with_state(pybamm.SubMesh0D, {**state, "npts": 1})
        loaded = pickle.loads(data)
        assert loaded.npts == 1
        assert loaded.dimension == 0
        assert "npts" not in vars(loaded)
        np.testing.assert_array_equal(loaded.nodes, submesh.nodes)

    def test_slotted_submesh_pickle(self):
        for obj in [SlottedSubMesh(), SlottedSubMesh1D()]:
            loaded = pickle.loads(pickle.dumps(obj))
            assert type(loaded) is type(obj)
            assert loaded.extra == "hello"
            assert loaded.npts == obj.npts
            assert loaded.dimension == obj.dimension

    def test_npts_for_broadcast_to_nodes_not_set(self):
        submesh = pybamm.SubMesh1D(np.linspace(0, 1, 5), "cartesian")
        with pytest.raises(
            pybamm.NotSetUpError, match=r"until a spatial method is built"
        ):
            submesh.npts_for_broadcast_to_nodes
        submesh.npts_for_broadcast_to_nodes = 4
        assert submesh.npts_for_broadcast_to_nodes == 4

    def test_old_pickle_keeps_npts_for_broadcast_to_nodes(self):
        # Pickles from before it was a property hold it under its own name
        submesh = pybamm.SubMesh1D(np.linspace(0, 1, 5), "cartesian")
        state = {**vars(submesh), "npts_for_broadcast_to_nodes": 4}
        loaded = pickle.loads(pickle_with_state(pybamm.SubMesh1D, state))
        assert loaded.npts_for_broadcast_to_nodes == 4
        assert "npts_for_broadcast_to_nodes" not in vars(loaded)

    def test_dimension_not_set(self):
        class NoDimension(pybamm.SubMesh):
            pass

        with pytest.raises(
            pybamm.NotSetUpError, match=r"NoDimension has not set dimension"
        ):
            NoDimension().dimension

    def test_old_pickle_keeps_dimension(self):
        # Pickles from before dimension was a property hold it under its own name
        submesh = pybamm.SubMesh1D(np.linspace(0, 1, 5), "cartesian")
        state = {
            key: value
            for key, value in vars(submesh).items()
            if key not in ("_npts", "_dimension")
        }
        data = pickle_with_state(pybamm.SubMesh1D, {**state, "npts": 4, "dimension": 1})
        loaded = pickle.loads(data)
        assert loaded.dimension == 1
        assert "dimension" not in vars(loaded)


class TestMeshGenerator:
    def test_init_name(self):
        mesh_generator = pybamm.MeshGenerator(pybamm.SubMesh0D)
        assert mesh_generator.__repr__() == "Generator for SubMesh0D"


class TestPrebuiltSubMesh:
    @staticmethod
    def _box_inputs():
        """Geometry and points for a 2D box on the negative electrode."""
        x = pybamm.SpatialVariable("x_n", domain=["negative electrode"])
        z = pybamm.SpatialVariable("z_2d", domain=["negative electrode"])
        geometry = {
            "negative electrode": {
                x: {"min": 0.0, "max": 1.0},
                z: {"min": 0.0, "max": 2.0},
            }
        }
        return geometry, {x: 3, z: 4}

    def _generated_mesh(self):
        geometry, var_pts = self._box_inputs()
        submesh_types = {"negative electrode": pybamm.UnstructuredMeshGenerator()}
        return pybamm.Mesh(geometry, submesh_types, var_pts)

    def test_prebuilt_submesh_is_used_as_is(self):
        submesh = self._generated_mesh()["negative electrode"]
        r = pybamm.SpatialVariable("r_n", domain=["negative particle"])
        geometry = {"negative particle": {r: {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry,
            {
                "negative particle": pybamm.Uniform1DSubMesh,
                "negative electrode": submesh,
            },
            {r: 5},
        )

        np.testing.assert_array_equal(
            mesh["negative electrode"].vertices, submesh.vertices
        )
        assert mesh["negative particle"].npts == 5
        assert "negative electrode" not in geometry
        assert mesh.geometry["negative electrode"] == {}
        assert mesh.base_domains == ["negative particle", "negative electrode"]

    def test_prebuilt_submeshes_keep_submesh_types_order(self):
        submesh = self._generated_mesh()["negative electrode"]
        domains = [f"domain {i}" for i in range(8)]
        mesh = pybamm.Mesh({}, dict.fromkeys(domains, submesh), {})
        assert mesh.base_domains == domains
        assert list(mesh.geometry) == domains

    def test_prebuilt_submesh_reused_in_two_meshes(self):
        submesh = self._generated_mesh()["negative electrode"]
        x = pybamm.SpatialVariable("x_s", domain=["separator"])
        z = pybamm.SpatialVariable("z_2d", domain=["separator"])
        separator = {
            "separator": {x: {"min": 1.0, "max": 2.0}, z: {"min": 0.0, "max": 2.0}}
        }
        submesh_types = {
            "negative electrode": submesh,
            "separator": pybamm.UnstructuredMeshGenerator(),
        }
        coupled = pybamm.Mesh(separator, submesh_types, {x: 3, z: 4})
        alone = pybamm.Mesh({}, {"negative electrode": submesh}, {})

        assert "separator" in coupled["negative electrode"].interface_data
        assert submesh.interface_data == {}
        assert alone["negative electrode"].interface_data == {}
        assert alone["negative electrode"].boundary_faces is not submesh.boundary_faces
        np.testing.assert_array_equal(
            alone["negative electrode"].vertices, submesh.vertices
        )

    def test_prebuilt_submesh_with_empty_geometry_entry(self):
        submesh = self._generated_mesh()["negative electrode"]
        mesh = pybamm.Mesh(
            {"negative electrode": {}}, {"negative electrode": submesh}, {}
        )
        np.testing.assert_array_equal(
            mesh["negative electrode"].vertices, submesh.vertices
        )

    def test_prebuilt_submesh_matches_generated_solution(self):
        def solve(geometry, submesh_types, var_pts):
            model = pybamm.BaseModel()
            u = pybamm.Variable("u", domain="negative electrode")
            model.rhs = {u: pybamm.div(pybamm.grad(u))}
            model.initial_conditions = {u: pybamm.Scalar(1)}
            model.boundary_conditions = {
                u: {
                    "left": (pybamm.Scalar(0), "Dirichlet"),
                    "right": (pybamm.Scalar(1), "Dirichlet"),
                }
            }
            model.variables = {"u": u}
            simulation = pybamm.Simulation(
                model,
                geometry=geometry,
                submesh_types=submesh_types,
                var_pts=var_pts,
                spatial_methods={
                    "negative electrode": pybamm.FiniteVolumeUnstructured()
                },
            )
            return simulation.solve([0, 0.1])["u"](t=0.1)

        geometry, var_pts = self._box_inputs()
        expected = solve(
            geometry,
            {"negative electrode": pybamm.UnstructuredMeshGenerator()},
            var_pts,
        )
        submesh = self._generated_mesh()["negative electrode"]
        prebuilt = solve({}, {"negative electrode": submesh}, {})
        np.testing.assert_allclose(prebuilt, expected, rtol=1e-12, atol=1e-12)

    def test_prebuilt_submesh_in_lithium_ion_simulation(self):
        model = pybamm.lithium_ion.BasicDFNUnstructured()
        var_pts = {name: 3 for name in model.default_var_pts}
        geometry = model.default_geometry
        model.default_parameter_values.process_geometry(geometry)
        submesh = pybamm.Mesh(
            {"negative electrode": geometry["negative electrode"]},
            {"negative electrode": model.default_submesh_types["negative electrode"]},
            var_pts,
        )["negative electrode"]

        expected = pybamm.Simulation(model, var_pts=var_pts).solve([0, 60])
        simulation = pybamm.Simulation(
            model,
            submesh_types={
                **model.default_submesh_types,
                "negative electrode": submesh,
            },
            var_pts=var_pts,
        )
        solution = simulation.solve([0, 60])

        assert "negative electrode" not in simulation.geometry
        assert submesh.interface_data == {}
        np.testing.assert_allclose(
            solution["Voltage [V]"](t=[0, 30, 60]),
            expected["Voltage [V]"](t=[0, 30, 60]),
            rtol=1e-10,
            atol=1e-10,
        )

    def test_prebuilt_submesh_rejects_simulation_geometry(self):
        model = pybamm.lithium_ion.BasicDFNUnstructured()
        submesh = self._generated_mesh()["negative electrode"]
        simulation = pybamm.Simulation(
            model,
            geometry=model.default_geometry,
            submesh_types={
                **model.default_submesh_types,
                "negative electrode": submesh,
            },
        )
        with pytest.raises(pybamm.GeometryError, match=r"cannot also have a geometry"):
            simulation.build()

    def test_prebuilt_submesh_rejects_geometry(self):
        submesh = self._generated_mesh()["negative electrode"]
        x = pybamm.SpatialVariable("x_n", domain=["negative electrode"])
        with pytest.raises(pybamm.GeometryError, match=r"cannot also have a geometry"):
            pybamm.Mesh(
                {"negative electrode": {x: {"min": 0, "max": 1}}},
                {"negative electrode": submesh},
                {x: 3},
            )

    def test_prebuilt_structured_submesh_raises(self):
        r = pybamm.SpatialVariable("r_n", domain=["negative particle"])
        submesh = pybamm.Uniform1DSubMesh({r: {"min": 0, "max": 1}}, {"r_n": 5})
        with pytest.raises(
            pybamm.GeometryError, match=r"only a pybamm.UnstructuredSubMesh"
        ):
            pybamm.Mesh({}, {"negative particle": submesh}, {})

    def test_string_var_pts_key_names_custom_spatial_variable(self):
        x_custom = pybamm.SpatialVariable("x_custom", domain=["negative electrode"])
        z_custom = pybamm.SpatialVariable("z_custom", domain=["negative electrode"])
        geometry = {
            "negative electrode": {
                x_custom: {"min": 0.0, "max": 1.0},
                z_custom: {"min": 0.0, "max": 2.0},
            }
        }
        submesh_types = {"negative electrode": pybamm.UnstructuredMeshGenerator()}
        by_name = pybamm.Mesh(geometry, submesh_types, {"x_custom": 3, "z_custom": 4})
        by_variable = pybamm.Mesh(geometry, submesh_types, {x_custom: 3, z_custom: 4})

        assert by_name.submesh_pts == by_variable.submesh_pts
        np.testing.assert_array_equal(
            by_name["negative electrode"].vertices,
            by_variable["negative electrode"].vertices,
        )

    @pytest.mark.parametrize("name", ["whole_cell", "pybamm"])
    def test_var_pts_key_shadowing_a_non_variable_names_a_custom_one(self, name):
        """``standard_spatial_vars`` also holds lists and modules under these names."""
        var = pybamm.SpatialVariable(name, domain=["negative electrode"])
        geometry = {"negative electrode": {var: {"min": 0.0, "max": 1.0}}}
        submesh_types = {"negative electrode": pybamm.Uniform1DSubMesh}

        mesh = pybamm.Mesh(geometry, submesh_types, {name: 5})

        assert mesh["negative electrode"].npts == 5

    def test_mesh_json_round_trip_keeps_auto_paired_interfaces(self):
        """A star: b sits on top of a, which only discretisation's auto-pairing
        finds; c sits to the right of a, which the 1D-stack pairing finds."""
        import json

        from pybamm.expression_tree.operations.serialise_kernel import decode, encode
        from pybamm.spatial_methods.finite_volume_unstructured import (
            FiniteVolumeUnstructured,
        )

        def axes(domain):
            return [
                pybamm.SpatialVariable(f"{a}_{domain}", domain=[domain])
                for a in ("x", "z")
            ]

        bounds = {"a": ((0, 1), (0, 1)), "b": ((0, 1), (1, 2)), "c": ((1, 2), (0, 1))}
        geometry, var_pts = {}, {}
        for domain, limits in bounds.items():
            geometry[domain] = {}
            for var, (low, high) in zip(axes(domain), limits, strict=True):
                geometry[domain][var] = {"min": low, "max": high}
                var_pts[var] = 3
        generator = pybamm.UnstructuredMeshGenerator(element_type="quad")
        mesh = pybamm.Mesh(geometry, dict.fromkeys(bounds, generator), var_pts)
        pybamm.Discretisation(mesh, dict.fromkeys(bounds, FiniteVolumeUnstructured()))
        assert "b" in mesh["a"].interface_data

        loaded = decode(json.loads(json.dumps(encode(mesh))))

        for domain in bounds:
            original, restored = mesh[domain], loaded[domain]
            assert sorted(restored.boundary_faces) == sorted(original.boundary_faces)
            assert sorted(restored.interface_data) == sorted(original.interface_data)
            for other, data in original.interface_data.items():
                for key, value in data.items():
                    if key != "other_mesh":
                        np.testing.assert_allclose(
                            restored.interface_data[other][key], value
                        )
                assert restored.interface_data[other]["other_mesh"] is loaded[other]

    def test_mesh_json_round_trip_recomputes_interfaces(self):
        import json

        from pybamm.expression_tree.operations.serialise_kernel import decode, encode

        geometry, var_pts = self._box_inputs()
        x_s = pybamm.SpatialVariable("x_s", domain=["separator"])
        z_s = pybamm.SpatialVariable("z_2d", domain=["separator"])
        geometry["separator"] = {
            x_s: {"min": 1.0, "max": 2.0},
            z_s: {"min": 0.0, "max": 2.0},
        }
        mesh = pybamm.Mesh(
            geometry,
            {
                "negative electrode": pybamm.UnstructuredMeshGenerator(),
                "separator": pybamm.UnstructuredMeshGenerator(),
            },
            {**var_pts, x_s: 2},
        )
        loaded = decode(json.loads(json.dumps(encode(mesh))))

        expected = mesh["negative electrode"].interface_data["separator"]
        actual = loaded["negative electrode"].interface_data["separator"]
        assert actual["other_mesh"] is loaded["separator"]
        np.testing.assert_array_equal(actual["left_cells"], expected["left_cells"])
        np.testing.assert_array_equal(actual["right_cells"], expected["right_cells"])
        assert "negative electrode" in loaded["separator"].interface_data
