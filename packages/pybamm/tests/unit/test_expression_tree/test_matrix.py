#
# Tests for the Matrix class
#
import json

import numpy as np
import pytest
import sympy
from scipy.sparse import (
    coo_array,
    coo_matrix,
    csc_array,
    csc_matrix,
    csr_array,
    csr_matrix,
    dia_array,
    dia_matrix,
    lil_array,
    lil_matrix,
    sparray,
)

import pybamm
from pybamm.expression_tree.operations.serialise_kernel import decode, encode


class TestMatrix:
    def setup_method(self):
        self.A = np.array([[1, 2, 0], [0, 1, 0], [0, 0, 1]])
        self.x = np.array([1, 2, 3])
        self.mat = pybamm.Matrix(self.A)
        self.vect = pybamm.Vector(self.x)

    def test_array_wrapper(self):
        assert self.mat.ndim == 2
        assert self.mat.shape == (3, 3)
        assert self.mat.size == 9

    def test_list_entry(self):
        mat = pybamm.Matrix([[1, 2, 0], [0, 1, 0], [0, 0, 1]])
        np.testing.assert_array_equal(
            mat.entries, np.array([[1, 2, 0], [0, 1, 0], [0, 0, 1]])
        )

    @pytest.mark.parametrize(
        "sparse_format",
        [
            coo_matrix,
            csc_matrix,
            dia_matrix,
            lil_matrix,
            coo_array,
            csc_array,
            dia_array,
            lil_array,
        ],
    )
    def test_sparse_entries_become_csr(self, sparse_format):
        mat = pybamm.Matrix(sparse_format(self.A))
        expected = csr_array if issubclass(sparse_format, sparray) else csr_matrix
        assert isinstance(mat.entries, expected)
        np.testing.assert_array_equal(mat.entries.toarray(), self.A)

    def test_one_dimensional_sparse_array(self):
        entries = csr_array(np.array([1.0, 2.0]))
        mat = pybamm.Matrix(entries)
        assert isinstance(mat.entries, csr_array)
        assert mat.shape == (2,)
        np.testing.assert_array_equal(mat.entries.toarray(), [1.0, 2.0])
        snippet = json.loads(json.dumps(encode(mat)))
        assert decode(snippet) == mat
        del snippet["entries"]["is_array"]
        assert decode(snippet) == mat

    def test_sparse_family_survives_serialisation(self):
        entries = [[1, 2], [3, 4]]
        array = pybamm.Matrix(csr_array(entries))
        matrix = pybamm.Matrix(csr_matrix(entries))
        assert array != matrix
        exponent = pybamm.InputParameter("exponent")
        for base, expected in [
            (array, [[1, 4], [9, 16]]),
            (matrix, [[7, 10], [15, 22]]),
        ]:
            power = pybamm.Power(base, exponent)
            restored = decode(json.loads(json.dumps(encode(power))))
            assert restored == power
            for expression in (power, restored):
                result = expression.evaluate(inputs={"exponent": 2})
                np.testing.assert_array_equal(result.toarray(), expected)

    def test_sparse_to_equation(self):
        mat = pybamm.Matrix(csr_matrix([[1.0, 0.0], [0.0, 2.0]]))
        assert mat.to_equation() == sympy.Array([[1.0, 0.0], [0.0, 2.0]])

    def test_matrix_evaluate(self):
        np.testing.assert_array_equal(self.mat.evaluate(), self.A)

    def test_matrix_operations(self):
        np.testing.assert_array_equal((self.mat + self.mat).evaluate(), 2 * self.A)
        np.testing.assert_array_equal(
            (self.mat - self.mat).evaluate().toarray(), 0 * self.A
        )
        np.testing.assert_array_equal(
            (self.mat @ self.vect).evaluate(), np.array([[5], [2], [3]])
        )

    def test_to_from_json(self, mocker):
        arr = pybamm.Matrix(csr_matrix([[0, 1, 0, 0], [0, 0, 0, 1]]))
        json_dict = {
            "name": "Sparse Matrix (2, 4)",
            "domains": {
                "primary": [],
                "secondary": [],
                "tertiary": [],
                "quaternary": [],
            },
            "entries": {
                "column_pointers": [0, 1, 2],
                "data": [1.0, 1.0],
                "row_indices": [1, 3],
                "shape": (2, 4),
            },
        }

        assert arr.to_json() == json_dict

        assert pybamm.Matrix._from_json(json_dict) == arr
