import os
import types
import xml.etree.ElementTree as ET  # nosec B405 - parses files the test wrote

import numpy as np
import pytest

import pybamm
from pybamm.solvers import vtu_export
from tests import get_secondary_unstructured_solution_for_testing

vtk = pytest.importorskip("vtk")
from vtk.util.numpy_support import vtk_to_numpy


def _strip_mesh(x_min, x_max, n_cells, dimension):
    """A row of ``n_cells`` quads (2D) or hexahedra (3D) along x."""
    x = np.linspace(x_min, x_max, n_cells + 1)
    if dimension == 2:
        vertices = np.array([[xi, z] for z in (0.0, 1.0) for xi in x])
        n = n_cells + 1
        elements = [[i, i + 1, n + i + 1, n + i] for i in range(n_cells)]
    else:
        vertices = np.array(
            [[xi, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for xi in x]
        )
        n = n_cells + 1
        elements = [
            [
                *(i, i + 1, n + i + 1, n + i),
                *(2 * n + i, 2 * n + i + 1, 3 * n + i + 1, 3 * n + i),
            ]
            for i in range(n_cells)
        ]
    return pybamm.UnstructuredSubMesh(vertices, np.array(elements))


def _geometry(domains, dimension):
    axes = "xz" if dimension == 2 else "xyz"
    return {
        domain: {
            pybamm.SpatialVariable(axis, domain=domain): {
                "min": pybamm.Scalar(0),
                "max": pybamm.Scalar(1),
            }
            for axis in axes
        }
        for domain in domains
    }


def _two_region_solution(dimension):
    """Solution with variables over regions a and b, over a only, a vector and a 0D.

    Region a holds 2 cells on x in [0, 1] and region b 3 cells on x in [1, 2];
    ``y`` stores 1-5 (both regions), 6-7 (region a) at t = 0 and doubles by t = 2.
    """
    mesh_a = _strip_mesh(0.0, 1.0, 2, dimension)
    mesh_b = _strip_mesh(1.0, 2.0, 3, dimension)
    mesh_ab = pybamm.UnstructuredSubMesh.combine([mesh_a, mesh_b])

    model = pybamm.BaseModel()
    model._geometry = _geometry(["a", "b"], dimension)
    both = pybamm.StateVector(slice(0, 5), domain=["a", "b"]).with_mesh(mesh_ab)
    only_a = pybamm.StateVector(slice(5, 7), domain="a").with_mesh(mesh_a)
    components = [(k * both).with_mesh(mesh_ab) for k in range(1, dimension + 1)]
    vector = pybamm.VectorField(*components).with_mesh(mesh_ab)
    model.variables = {
        "Both regions [K]": both,
        "Region a only [V]": only_a,
        "Flux [A.m-2]": vector,
        "Voltage [V]": 4 - pybamm.t,
    }
    model.update_processed_variables(model.variables)

    t = np.array([0.0, 1.0, 2.0])
    y0 = np.arange(1.0, 8.0)
    y = np.asfortranarray(np.outer(y0, [1.0, 1.5, 2.0]))
    return pybamm.Solution(t, y, model, {}), mesh_ab


_VTK_CELL_TYPES = {
    vtk.VTK_TRIANGLE: "triangle",
    vtk.VTK_QUAD: "quad",
    vtk.VTK_TETRA: "tetra",
    vtk.VTK_HEXAHEDRON: "hexahedron",
}


def _read(directory, name):
    """Read a ``.vtu`` with VTK into a meshio-like namespace.

    meshio's reader cannot decode VTK's appended base64 data on Python 3.14.
    """
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(os.path.join(directory, name))
    reader.Update()
    grid = reader.GetOutput()

    cells_dict = {}
    for i in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(i)
        ids = [cell.GetPointId(j) for j in range(cell.GetNumberOfPoints())]
        cells_dict.setdefault(_VTK_CELL_TYPES[cell.GetCellType()], []).append(ids)

    def arrays(data):
        return {
            data.GetArrayName(i): vtk_to_numpy(data.GetAbstractArray(i))
            for i in range(data.GetNumberOfArrays())
        }

    return types.SimpleNamespace(
        points=vtk_to_numpy(grid.GetPoints().GetData()),
        cells_dict={k: np.array(v) for k, v in cells_dict.items()},
        cell_data={k: [v] for k, v in arrays(grid.GetCellData()).items()},
        field_data=arrays(grid.GetFieldData()),
    )


class TestSaveVtu:
    @pytest.mark.parametrize("dimension", [2, 3])
    def test_round_trip_multi_region_and_partial_variables(self, tmp_path, dimension):
        solution, mesh_ab = _two_region_solution(dimension)
        variables = list(solution.all_models[0].variables)
        pvd = solution.save_vtu(tmp_path / "out.pvd", variables)

        assert pvd == os.fspath(tmp_path / "out.pvd")
        for i, t in enumerate(solution.t):
            vtu = _read(tmp_path, f"out/out_{i:04d}.vtu")
            factor = 1 + 0.5 * t

            cell_type = "quad" if dimension == 2 else "hexahedron"
            assert list(vtu.cells_dict) == [cell_type]
            assert len(vtu.cells_dict[cell_type]) == 5
            # 2D (x, z) meshes are written in the z = 0 plane
            np.testing.assert_allclose(
                vtu.points[:, :dimension].min(axis=0), np.zeros(dimension)
            )
            np.testing.assert_allclose(vtu.points[:, dimension:], 0.0)
            centroids = vtu.points[vtu.cells_dict[cell_type]].mean(axis=1)
            np.testing.assert_allclose(
                centroids[:, :dimension], mesh_ab.cell_centroids, atol=1e-12
            )

            both = vtu.cell_data["Both regions [K]"][0]
            np.testing.assert_allclose(both, factor * np.arange(1.0, 6.0))
            np.testing.assert_allclose(
                solution["Both regions [K]"](t=t).ravel(), both, rtol=1e-12
            )

            # cells outside the variable's region are blanked with NaN
            only_a = vtu.cell_data["Region a only [V]"][0]
            np.testing.assert_allclose(only_a[:2], factor * np.array([6.0, 7.0]))
            assert np.isnan(only_a[2:]).all()

            flux = vtu.cell_data["Flux [A.m-2]"][0]
            assert flux.shape == (5, 3)
            expected = np.zeros((5, 3))
            for k in range(dimension):
                expected[:, k] = (k + 1) * factor * np.arange(1.0, 6.0)
            np.testing.assert_allclose(flux, expected)

            # 0D variables and the time are stored as field data
            np.testing.assert_allclose(vtu.field_data["TimeValue"], [t])
            np.testing.assert_allclose(vtu.field_data["Voltage [V]"], [4 - t])

    def test_secondary_unstructured_variable_raises(self, tmp_path):
        solution = get_secondary_unstructured_solution_for_testing()
        with pytest.raises(pybamm.OptionError, match=r"secondary unstructured"):
            solution.save_vtu(tmp_path / "out.pvd", ["field"])

    def test_times_are_written_in_chunks(self, tmp_path, monkeypatch):
        monkeypatch.setattr(vtu_export, "_TIME_CHUNK_SIZE", 2)
        solution, _ = _two_region_solution(2)
        times = [0.0, 0.5, 1.0, 1.5, 2.0]
        solution.save_vtu(
            tmp_path / "out",
            ["Both regions [K]", "Flux [A.m-2]", "Voltage [V]"],
            t=times,
        )

        for i, t in enumerate(times):
            vtu = _read(tmp_path, f"out/out_{i:04d}.vtu")
            expected = (1 + 0.5 * t) * np.arange(1.0, 6.0)
            np.testing.assert_allclose(vtu.cell_data["Both regions [K]"][0], expected)
            np.testing.assert_allclose(
                vtu.cell_data["Flux [A.m-2]"][0],
                np.column_stack([expected, 2 * expected, np.zeros(5)]),
            )
            np.testing.assert_allclose(vtu.field_data["TimeValue"], [t])
            np.testing.assert_allclose(vtu.field_data["Voltage [V]"], [4 - t])

    def test_single_region_variables_share_cells(self, tmp_path):
        solution, _ = _two_region_solution(2)
        solution.save_vtu(tmp_path / "a", "Region a only [V]", t=0.0)

        vtu = _read(tmp_path, "a/a_0000.vtu")
        assert len(vtu.cells_dict["quad"]) == 2
        np.testing.assert_allclose(vtu.cell_data["Region a only [V]"][0], [6.0, 7.0])

    @pytest.mark.parametrize("dimension", [2, 3])
    def test_adjacent_region_meshes_share_interface_vertices(self, tmp_path, dimension):
        mesh_a = _strip_mesh(0.0, 1.0, 2, dimension)
        mesh_b = _strip_mesh(1.0, 2.0, 3, dimension)
        model = pybamm.BaseModel()
        model._geometry = _geometry(["a", "b"], dimension)
        model.variables = {
            "a": pybamm.StateVector(slice(0, 2), domain="a").with_mesh(mesh_a),
            "b": pybamm.StateVector(slice(2, 5), domain="b").with_mesh(mesh_b),
        }
        model.update_processed_variables(model.variables)
        solution = pybamm.Solution(
            np.array([0.0, 1.0]),
            np.asfortranarray(np.outer(np.arange(1.0, 6.0), [1.0, 1.0])),
            model,
            {},
        )

        solution.save_vtu(tmp_path / "ab", ["a", "b"], t=[0.0])

        vtu = _read(tmp_path, "ab/ab_0000.vtu")
        # 6 x-positions of the 5-cell strip, times 2 (2D) or 4 (3D) cross-section
        assert len(vtu.points) == 6 * 2 ** (dimension - 1)
        assert len(np.unique(vtu.points, axis=0)) == len(vtu.points)
        # the larger mesh (region b) is written first; corners keep _strip_mesh's order
        x_ranges = [(1.0, 4 / 3), (4 / 3, 5 / 3), (5 / 3, 2.0), (0.0, 0.5), (0.5, 1.0)]
        face = [(0, 0.0), (1, 0.0), (1, 1.0), (0, 1.0)]
        expected = []
        for x_range in x_ranges:
            if dimension == 2:
                corners = [[x_range[i], z, 0.0] for i, z in face]
            else:
                corners = [[x_range[i], y, z] for z in (0.0, 1.0) for i, y in face]
            expected.append(corners)
        cell_type = "quad" if dimension == 2 else "hexahedron"
        np.testing.assert_allclose(
            vtu.points[vtu.cells_dict[cell_type]], expected, atol=1e-12
        )
        np.testing.assert_allclose(
            vtu.cell_data["a"][0], [np.nan, np.nan, np.nan, 1.0, 2.0]
        )
        np.testing.assert_allclose(
            vtu.cell_data["b"][0], [3.0, 4.0, 5.0, np.nan, np.nan]
        )

    def test_disjoint_meshes_are_merged(self, tmp_path):
        nodes = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        mesh = pybamm.UnstructuredSubMesh(nodes, np.array([[0, 1, 2, 3]]))
        shifted_mesh = pybamm.UnstructuredSubMesh(
            nodes + np.array([2.0, 0.0, 0.0]), mesh.elements
        )
        model = pybamm.BaseModel()
        model._geometry = _geometry(["mesh", "shifted"], 3)
        model.variables = {
            "field": pybamm.StateVector(slice(0, 1), domain="mesh").with_mesh(mesh),
            "shifted": pybamm.StateVector(slice(1, 2), domain="shifted").with_mesh(
                shifted_mesh
            ),
        }
        model.update_processed_variables(model.variables)
        solution = pybamm.Solution(
            np.array([0.0, 1.0]),
            np.asfortranarray([[1.0, 2.0], [10.0, 20.0]]),
            model,
            {},
        )

        solution.save_vtu(tmp_path / "tet", ["field", "shifted"], t=[1.0])

        vtu = _read(tmp_path, "tet/tet_0000.vtu")
        assert len(vtu.cells_dict["tetra"]) == 2
        assert vtu.points.shape == (8, 3)
        np.testing.assert_allclose(vtu.cell_data["field"][0], [2.0, np.nan])
        np.testing.assert_allclose(vtu.cell_data["shifted"][0], [np.nan, 20.0])

    def test_pvd_indexes_vtu_files_by_time(self, tmp_path):
        solution, _ = _two_region_solution(2)
        pvd = solution.save_vtu(str(tmp_path / "series"), ["Both regions [K]"])

        assert pvd == str(tmp_path / "series.pvd")
        root = ET.parse(pvd).getroot()  # nosec B314
        assert root.get("type") == "Collection"
        datasets = root.find("Collection").findall("DataSet")
        np.testing.assert_allclose(
            [float(d.get("timestep")) for d in datasets], solution.t
        )
        for i, dataset in enumerate(datasets):
            assert dataset.get("file") == f"series/series_{i:04d}.vtu"
            vtu = _read(tmp_path, dataset.get("file"))
            np.testing.assert_allclose(vtu.field_data["TimeValue"], [solution.t[i]])

    def test_output_times_are_interpolated(self, tmp_path):
        solution, _ = _two_region_solution(2)
        solution.save_vtu(
            tmp_path / "out", ["Both regions [K]", "Voltage [V]"], t=[0.5]
        )

        root = ET.parse(tmp_path / "out.pvd").getroot()  # nosec B314
        datasets = root.find("Collection").findall("DataSet")
        np.testing.assert_array_equal(
            [float(d.get("timestep")) for d in datasets], [0.5]
        )
        vtu = _read(tmp_path, "out/out_0000.vtu")
        np.testing.assert_allclose(
            vtu.cell_data["Both regions [K]"][0], 1.25 * np.arange(1.0, 6.0)
        )
        np.testing.assert_allclose(vtu.field_data["Voltage [V]"], [3.5])

    @pytest.mark.parametrize("t", [1.0, [1.0]])
    def test_vector_field_at_a_single_time(self, tmp_path, t):
        solution, _ = _two_region_solution(2)
        solution.save_vtu(tmp_path / "out", "Flux [A.m-2]", t=t)

        flux = _read(tmp_path, "out/out_0000.vtu").cell_data["Flux [A.m-2]"][0]
        expected = 1.5 * np.arange(1.0, 6.0)
        np.testing.assert_allclose(
            flux, np.column_stack([expected, 2 * expected, np.zeros(5)])
        )

    def test_filename_is_escaped_in_the_pvd(self, tmp_path):
        solution, _ = _two_region_solution(2)
        # needs escaping in XML yet is a legal file name on Windows (no " or <>)
        name = "run 1 & 'a'"
        pvd = solution.save_vtu(tmp_path / name, ["Both regions [K]"], t=[0.0])

        dataset = ET.parse(pvd).getroot().find("Collection").find("DataSet")  # nosec B314
        assert dataset.get("file") == f"{name}/{name}_0000.vtu"
        assert (tmp_path / dataset.get("file")).is_file()

    def test_pvd_is_utf8_whatever_the_locale(self, tmp_path):
        solution, _ = _two_region_solution(2)
        name = "Zelle_é_温度"
        pvd = solution.save_vtu(tmp_path / name, ["Both regions [K]"], t=[0.0])

        with open(pvd, "rb") as f:
            content = f.read()
        assert content.startswith(b'<?xml version="1.0" encoding="UTF-8"?>')
        assert f"{name}/{name}_0000.vtu".encode() in content

    def test_variable_names_with_xml_characters_read_back(self, tmp_path):
        mesh = _strip_mesh(0.0, 1.0, 2, 2)
        model = pybamm.BaseModel()
        model._geometry = _geometry(["a"], 2)
        field_name = 'T & "q" <x> [K]'
        scalar_name = "V & <I> [V]"
        model.variables = {
            field_name: pybamm.StateVector(slice(0, 2), domain="a").with_mesh(mesh),
            scalar_name: 4 - pybamm.t,
        }
        model.update_processed_variables(model.variables)
        solution = pybamm.Solution(
            np.array([0.0, 1.0]),
            np.asfortranarray([[1.0, 1.0], [2.0, 2.0]]),
            model,
            {},
        )

        solution.save_vtu(tmp_path / "out", [field_name, scalar_name], t=[1.0])

        vtu = _read(tmp_path, "out/out_0000.vtu")
        np.testing.assert_allclose(vtu.cell_data[field_name][0], [1.0, 2.0])
        np.testing.assert_allclose(vtu.field_data[scalar_name], [3.0])

    def test_times_at_the_ends_tolerate_rounding(self, tmp_path):
        solution, _ = _two_region_solution(2)
        solution.save_vtu(
            tmp_path / "out", ["Both regions [K]"], t=[-1e-13, 2.0 + 1e-13]
        )

        root = ET.parse(tmp_path / "out.pvd").getroot()  # nosec B314
        datasets = root.find("Collection").findall("DataSet")
        np.testing.assert_array_equal(
            [float(d.get("timestep")) for d in datasets], [0.0, 2.0]
        )
        vtu = _read(tmp_path, "out/out_0001.vtu")
        np.testing.assert_allclose(
            vtu.cell_data["Both regions [K]"][0], 2.0 * np.arange(1.0, 6.0)
        )

    def test_invalid_inputs(self, tmp_path):
        solution, _ = _two_region_solution(2)
        path = tmp_path / "out"
        with pytest.raises(pybamm.OptionError, match=r"at least one variable"):
            solution.save_vtu(path, [])
        with pytest.raises(pybamm.OptionError, match=r"written alongside them"):
            solution.save_vtu(path, ["Voltage [V]"])
        with pytest.raises(pybamm.OptionError, match=r"time range"):
            solution.save_vtu(path, ["Both regions [K]"], t=[3.0])
        with pytest.raises(pybamm.OptionError, match=r"1D array"):
            solution.save_vtu(path, ["Both regions [K]"], t=[[0.0, 1.0]])
        with pytest.raises(pybamm.OptionError, match=r"1D array"):
            solution.save_vtu(path, ["Both regions [K]"], t=[])
        with pytest.raises(pybamm.OptionError, match=r"finite"):
            solution.save_vtu(path, ["Both regions [K]"], t=[np.nan])
        for t in ([1.0, 0.5], [0.5, 0.5]):
            with pytest.raises(pybamm.OptionError, match=r"strictly increasing"):
                solution.save_vtu(path, ["Both regions [K]"], t=t)
        for t in ([2.0, 2.0 + 1e-13], [-1e-13, 0.0]):
            with pytest.raises(pybamm.OptionError, match=r"same end"):
                solution.save_vtu(path, ["Both regions [K]"], t=t)
        for bad_name in ["dir/", ".pvd"]:
            with pytest.raises(pybamm.OptionError, match=r"no file name"):
                solution.save_vtu(
                    os.path.join(tmp_path, bad_name), ["Both regions [K]"]
                )
        assert not path.exists()

    def test_rejects_0d_variable_named_time_value(self, tmp_path):
        solution, _ = _two_region_solution(2)
        model = solution.all_models[0]
        model.variables["TimeValue"] = 100 + pybamm.t
        model.update_processed_variables({"TimeValue": model.variables["TimeValue"]})
        with pytest.raises(pybamm.OptionError, match=r"named 'TimeValue'"):
            solution.save_vtu(tmp_path / "out", ["Both regions [K]", "TimeValue"])
        assert not (tmp_path / "out").exists()

    def test_rejects_structured_variables(self, tmp_path):
        model = pybamm.BaseModel()
        x = pybamm.SpatialVariable("x", domain="line")
        model._geometry = {
            "line": {x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(1)}}
        }
        line = pybamm.StateVector(slice(0, 2), domain="line").with_mesh(
            pybamm.SubMesh1D(np.array([0.0, 0.5, 1.0]), "cartesian")
        )
        model.variables = {"line": line}
        model.update_processed_variables(model.variables)
        solution = pybamm.Solution(
            np.array([0.0, 1.0]), np.asfortranarray([[1.0, 2.0], [3.0, 4.0]]), model, {}
        )
        with pytest.raises(pybamm.OptionError, match=r"Cannot export 'line'"):
            solution.save_vtu(tmp_path / "out", ["line"])
        assert not (tmp_path / "out").exists()

    def test_rejects_incompatible_meshes(self, tmp_path):
        quad = _strip_mesh(0.0, 1.0, 1, 2)
        hexahedron = _strip_mesh(0.0, 1.0, 1, 3)
        triangle = pybamm.UnstructuredSubMesh(
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([[0, 1, 2]])
        )
        model = pybamm.BaseModel()
        model._geometry = {
            **_geometry(["quad", "triangle"], 2),
            **_geometry(["hexahedron"], 3),
        }
        model.variables = {
            name: pybamm.StateVector(slice(0, 1), domain=name).with_mesh(mesh)
            for name, mesh in [
                ("quad", quad),
                ("hexahedron", hexahedron),
                ("triangle", triangle),
            ]
        }
        model.update_processed_variables(model.variables)
        solution = pybamm.Solution(
            np.array([0.0, 1.0]), np.asfortranarray([[1.0, 2.0]]), model, {}
        )
        with pytest.raises(pybamm.GeometryError, match=r"different dimensions"):
            solution.save_vtu(tmp_path / "out", ["quad", "hexahedron"])
        with pytest.raises(pybamm.GeometryError, match=r"different element types"):
            solution.save_vtu(tmp_path / "out", ["quad", "triangle"])
        assert not (tmp_path / "out").exists()

    def test_write_failure_raises(self, tmp_path):
        solution, _ = _two_region_solution(2)
        # a directory where the .vtu should go makes VTK's writer fail
        (tmp_path / "out" / "out_0000.vtu").mkdir(parents=True)
        with pytest.raises(OSError, match=r"VTK failed to write"):
            solution.save_vtu(tmp_path / "out", ["Both regions [K]"], t=[0.0])
