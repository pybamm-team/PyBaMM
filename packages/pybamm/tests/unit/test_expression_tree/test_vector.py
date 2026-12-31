#
# Tests for the Vector class
#
import pickle

import numpy as np
import pytest
from scipy.sparse import (
    bsr_matrix,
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


class TestVector:
    def setup_method(self):
        self.x = np.array([[1], [2], [3]])
        self.vect = pybamm.Vector(self.x)

    def test_array_wrapper(self):
        assert self.vect.ndim == 2
        assert self.vect.shape == (3, 1)
        assert self.vect.size == 3

    def test_column_reshape(self):
        vect1d = pybamm.Vector(np.array([1, 2, 3]))
        np.testing.assert_array_equal(self.vect.entries, vect1d.entries)

    def test_list_entries(self):
        vect = pybamm.Vector([1, 2, 3])
        np.testing.assert_array_equal(vect.entries, np.array([[1], [2], [3]]))
        vect = pybamm.Vector([[1], [2], [3]])
        np.testing.assert_array_equal(vect.entries, np.array([[1], [2], [3]]))

    def test_vector_evaluate(self):
        np.testing.assert_array_equal(self.vect.evaluate(), self.x)

    def test_vector_operations(self):
        np.testing.assert_array_equal((self.vect + self.vect).evaluate(), 2 * self.x)
        np.testing.assert_array_equal((self.vect - self.vect).evaluate(), 0 * self.x)
        np.testing.assert_array_equal(
            (self.vect * self.vect).evaluate(), np.array([[1], [4], [9]])
        )

    def test_wrong_size_entries(self):
        with pytest.raises(
            ValueError, match=r"Entries must have 1 dimension or be column vector"
        ):
            pybamm.Vector(np.ones((4, 5)))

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
        entries = [[1.0], [0.0], [2.0]]
        vect = pybamm.Vector(sparse_format(entries))
        expected = csr_array if issubclass(sparse_format, sparray) else csr_matrix
        assert isinstance(vect.entries, expected)
        np.testing.assert_array_equal(vect.entries.toarray(), entries)

    def test_one_dimensional_sparse_vector(self):
        vector = pybamm.Vector(csr_array([1.0, 0.0, 2.0]))
        assert isinstance(vector.entries, csr_array)
        np.testing.assert_array_equal(vector.entries.toarray(), [[1.0], [0.0], [2.0]])

    def test_folded_constants_hold_csr(self):
        left = pybamm.Matrix(csr_matrix(np.array([[2.0]])))
        product = pybamm.kronecker_product(left, pybamm.Vector(np.array([1.0, 3.0])))
        assert isinstance(product, pybamm.Vector)
        assert isinstance(product.entries, csr_matrix)
        np.testing.assert_array_equal(product.evaluate().toarray(), [[2.0], [6.0]])

        single = pybamm.kronecker_product(left, pybamm.Vector(np.array([3.0])))
        assert single.entries[0, 0] == pytest.approx(6.0)

    def test_unpickle_sparse_entries_of_another_format(self, monkeypatch):
        vect = pybamm.Vector(csr_matrix(np.array([[1.0], [0.0], [2.0]])))
        # A Vector pickled when it kept the sparse format it was given
        old = pybamm.Vector(np.zeros(3))
        monkeypatch.setattr(old, "_entries", bsr_matrix(vect.entries))
        monkeypatch.setattr(old, "_entries_string", ("stale",))
        loaded = pickle.loads(pickle.dumps(old))
        assert isinstance(loaded.entries, csr_matrix)
        np.testing.assert_array_equal(loaded.entries.toarray(), [[1.0], [0.0], [2.0]])
        assert loaded == vect

    def test_unpickle_sparse_array_keeps_family(self, monkeypatch):
        vect = pybamm.Vector(csr_array(np.array([[1.0], [0.0], [2.0]])))
        old = pybamm.Vector(np.zeros(3))
        monkeypatch.setattr(old, "_entries", coo_array(vect.entries))
        monkeypatch.setattr(old, "_entries_string", ("stale",))
        loaded = pickle.loads(pickle.dumps(old))
        assert isinstance(loaded.entries, csr_array)
        np.testing.assert_array_equal(loaded.entries.toarray(), [[1.0], [0.0], [2.0]])
        assert loaded == vect
