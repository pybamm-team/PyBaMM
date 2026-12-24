#
# Tests for the parameter processing functions
#

from pathlib import Path

import numpy as np
import pytest

import pybamm


@pytest.fixture
def parameters_path():
    return Path(__file__).parent.resolve()


@pytest.fixture(
    params=[
        ("lico2_ocv_example", pybamm.parameters.process_1D_data),
        ("lico2_diffusivity_Dualfoil1998_2D", pybamm.parameters.process_2D_data),
        ("data_for_testing_2D", pybamm.parameters.process_2D_data_csv),
        ("data_for_testing_3D", pybamm.parameters.process_3D_data_csv),
    ]
)
def parameter_data(request, parameters_path):
    name, processing_function = request.param
    processed = processing_function(name, parameters_path)
    return name, processed


class TestProcessParameterData:
    def test_processed_name(self, parameter_data):
        name, processed = parameter_data
        assert processed[0] == name

    def test_processed_structure(self, parameter_data):
        _name, processed = parameter_data
        assert isinstance(processed[1], tuple)
        assert isinstance(processed[1][0][0], np.ndarray)
        assert isinstance(processed[1][1], np.ndarray)

        if len(processed[1][0]) > 1:
            assert isinstance(processed[1][0][1], np.ndarray)

        elif len(processed[1]) == 3:
            assert isinstance(processed[1][0][1], np.ndarray)
            assert isinstance(processed[1][0][2], np.ndarray)

    @pytest.mark.parametrize(
        ("name", "process"),
        [
            ("data_for_testing_2D", pybamm.parameters.process_2D_data_csv),
            ("data_for_testing_3D", pybamm.parameters.process_3D_data_csv),
        ],
    )
    @pytest.mark.parametrize("order", ["descending", "last_axis_slowest"])
    def test_csv_row_order(self, name, process, order, parameters_path, tmp_path):
        _, (axes, values) = process(name, parameters_path)
        grid = np.meshgrid(*axes, indexing="ij")
        rows = np.column_stack([a.ravel() for a in (*grid, values)])
        if order == "descending":
            rows = rows[::-1]
        else:
            rows = rows[np.lexsort(rows[:, :-1].T)]
        np.savetxt(tmp_path / "reordered.csv", rows, delimiter=",", header="data")

        _, (new_axes, new_values) = process("reordered", tmp_path)
        for new_axis, axis in zip(new_axes, axes, strict=True):
            np.testing.assert_array_equal(new_axis, axis)
        np.testing.assert_array_equal(new_values, values)

    def test_error(self):
        with pytest.raises(FileNotFoundError, match=r"Could not find file"):
            pybamm.parameters.process_1D_data("not_a_real_file", "not_a_real_path")
