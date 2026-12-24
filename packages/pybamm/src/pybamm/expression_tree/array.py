#
# NumpyArray class
#
from __future__ import annotations

from typing import Any, Self

import casadi
import numpy as np
import numpy.typing as npt
from pybammsolvers import idaklu
from scipy.sparse import csc_matrix, csr_array, csr_matrix, sparray

import pybamm
from pybamm.type_definitions import (
    AuxiliaryDomainType,
    ChildValue,
    DomainsType,
    DomainType,
    RustSymbols,
    SparseMatrix,
    SympyExpression,
)
from pybamm.util import is_sparse


class Array(pybamm.Symbol):
    """
    Node in the expression tree that holds an tensor type variable
    (e.g. :class:`numpy.array`)

    Parameters
    ----------

    entries : numpy.array or list
        the array associated with the node. If a list is provided, it is converted to a
        numpy array
    name : str, optional
        the name of the node
    domain : iterable of str, optional
        list of domains the parameter is valid over, defaults to empty list
    auxiliary_domains : dict, optional
        dictionary of auxiliary domains, defaults to empty dict
    domains : dict
        A dictionary equivalent to {'primary': domain, auxiliary_domains}. Either
        'domain' and 'auxiliary_domains', or just 'domains', should be provided
        (not both). In future, the 'domain' and 'auxiliary_domains' arguments may be
        deprecated.
    entries_string : tuple, optional
        Hashable form of the entries (slow to recalculate when copying)
    """

    __slots__ = ("_entries", "_entries_string")
    # the entries are identified through their (cheap) string form
    _id_excluded_fields = ("_entries",)

    # entries_string is a derived hash cache of entries, which to_json emits.
    _serialise_derived_params = frozenset({"entries_string"})

    def __init__(
        self,
        entries: npt.NDArray[Any] | list[float] | SparseMatrix,
        name: str | None = None,
        domain: DomainType = None,
        auxiliary_domains: AuxiliaryDomainType = None,
        domains: DomainsType = None,
        entries_string: tuple[Any, ...] | None = None,
    ) -> None:
        # if
        if isinstance(entries, list):
            entries = np.array(entries)
        if is_sparse(entries):
            # Folding constants can give any sparse format; the rest reads CSR
            if isinstance(entries, sparray):
                if not isinstance(entries, csr_array):
                    entries = csr_array(entries)
            elif not isinstance(entries, csr_matrix):
                entries = csr_matrix(entries)
        elif entries.ndim == 1:
            entries = entries[:, np.newaxis]
        if name is None:
            name = f"Array of shape {entries.shape!s}"
        self._entries: npt.NDArray[np.float64] | csr_matrix | csr_array = (
            entries.astype(float)
        )
        # Use known entries string to avoid re-hashing, where possible
        self._entries_string: tuple[Any, ...] = self._make_entries_string(
            entries_string
        )
        super().__init__(
            name, domain=domain, auxiliary_domains=auxiliary_domains, domains=domains
        )

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        entries = snippet["entries"]
        if isinstance(entries, dict):
            # SciPy sparse matrices cannot represent a one-dimensional shape.
            is_array = entries.get("is_array") or len(entries["shape"]) == 1
            sparse_type = csr_array if is_array else csr_matrix
            matrix = sparse_type(
                (entries["data"], entries["row_indices"], entries["column_pointers"]),
                shape=entries["shape"],
            )
        else:
            matrix = entries

        return cls(
            matrix,
            name=snippet["name"],
            domains=snippet["domains"],
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        entries = self._entries
        if is_sparse(entries):
            if entries.format != "csr":
                object.__setattr__(self, "_entries", entries.tocsr())
            # Older pickles did not distinguish the sparse families in the key.
            object.__setattr__(self, "_entries_string", self._make_entries_string(None))

    @property
    def entries(self) -> npt.NDArray[np.float64] | csr_matrix | csr_array:
        return self._entries

    @property
    def ndim(self) -> int:
        """returns the number of dimensions of the tensor."""
        return self._entries.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        """returns the number of entries along each dimension."""
        return self._entries.shape

    @property
    def entries_string(self) -> tuple[Any, ...]:
        return self._entries_string

    def _make_entries_string(self, value: tuple[Any, ...] | None) -> tuple[Any, ...]:
        """The hashable form of the entries: ``value`` if given, else computed."""
        # We must include the entries in the hash, since different arrays can be
        # indistinguishable by class, name and domain alone
        if value is not None:
            return value
        entries = self._entries
        if isinstance(entries, csr_array | csr_matrix):
            indices, indptr = entries.indices, entries.indptr
            if isinstance(entries, csr_array):
                # JSON restores sparse array indices as int64, even for int32 input.
                indices = indices.astype(np.int64, copy=False)
                indptr = indptr.astype(np.int64, copy=False)
            return (
                isinstance(entries, csr_array),
                entries.shape,
                entries.data.tobytes(),
                indices.tobytes(),
                indptr.tobytes(),
            )
        return (entries.tobytes(),)

    def _to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[pybamm.Symbol, casadi.MX],
    ) -> casadi.MX:
        """See :meth:`pybamm.Symbol._to_casadi()`."""
        return casadi.MX(to_casadi_dm(self._entries))

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        entries = self.evaluate()
        # The Rust sparse node is only valid as a matmul's left operand, so a sparse
        # column goes dense; a matrix would cost rows * cols and cannot compile
        if is_sparse(entries):
            if entries.ndim == 2 and entries.shape[1] > 1:
                rows, columns = entries.shape
                raise NotImplementedError(
                    f"Rust conversion keeps a sparse matrix only as the left operand "
                    f"of a matrix product, so the {rows}x{columns} sparse matrix "
                    f"'{self.name}' cannot be lowered here. {self._RUST_FALLBACK_HINT}"
                )
            entries = entries.toarray()
        entries = np.asarray(entries, dtype=float)
        if entries.ndim == 2 and entries.shape[1] > 1:
            return graph.dense_matrix(
                np.ascontiguousarray(entries).ravel(),
                entries.shape[0],
                entries.shape[1],
            )
        return graph.array(entries.flatten())

    def _to_rust_matmul_left(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        entries = self.evaluate()
        if not is_sparse(entries):
            return self._to_rust_inner(graph, rust_symbols)
        # Keyed apart from the dense value of the same symbol
        key = (self.id, "matmul left")
        cached = rust_symbols.get(key)
        if cached is None:
            cached = self._rust_sparse_matrix(graph, entries)
            rust_symbols[key] = cached
        return cached

    @staticmethod
    def _rust_sparse_matrix(
        graph: pybamm.rust.ExprGraph, entries: SparseMatrix
    ) -> pybamm.rust.Expr:
        """
        Allocate a sparse matrix node, each row stored in ascending column order.

        Parameters
        ----------
        graph : :class:`pybamm.rust.ExprGraph`
            The graph to allocate the node in.
        entries : :class:`scipy.sparse.csr_matrix`
            The matrix, in any stored order.

        Returns
        -------
        :class:`pybamm.rust.Expr`
            The sparse matrix node.
        """
        # Rows sum in stored order; in column order a stencil's rounding telescopes
        csr = csr_matrix(entries, copy=True)
        csr.sum_duplicates()
        return graph.sparse_matrix(
            csr.indptr,
            csr.indices,
            csr.data,
            csr.shape[0],
            csr.shape[1],
        )

    def _jac(self, variable: pybamm.Symbol) -> pybamm.Matrix:
        """See :meth:`pybamm.Symbol._jac()`."""
        # Return zeros of correct size
        jac = csr_matrix((self.size, variable.size))
        return pybamm.Matrix(jac)

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> Self:
        """See :meth:`pybamm.Symbol.create_copy()`."""
        return self.__class__(
            self.entries,
            self.name,
            domains=self._domains,
            entries_string=self.entries_string,
        )

    def _base_evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[Any] | None = None,
        y_dot: npt.NDArray[Any] | None = None,
        inputs: dict[str, Any] | str | None = None,
    ) -> ChildValue:
        """See :meth:`pybamm.Symbol._base_evaluate()`."""
        return self._entries

    def is_constant(self) -> bool:
        """See :meth:`pybamm.Symbol.is_constant()`."""
        return True

    def to_equation(self) -> SympyExpression:
        """Returns the value returned by the node when evaluated."""
        import sympy

        entries = self.entries
        if is_sparse(entries):
            entries = entries.toarray()
        return sympy.Array(entries.tolist())

    def to_json(self) -> dict[str, Any]:
        """
        Method to serialise an Array object into JSON.
        """

        if isinstance(self.entries, np.ndarray):
            matrix: Any = self.entries.tolist()
        elif isinstance(self.entries, (csr_matrix, csr_array)):
            matrix = {
                "shape": self.entries.shape,
                "data": self.entries.data.tolist(),
                "row_indices": self.entries.indices.tolist(),
                "column_pointers": self.entries.indptr.tolist(),
            }
            if isinstance(self.entries, csr_array):
                matrix["is_array"] = True

        json_dict: dict[str, Any] = {
            "name": self.name,
            "domains": self.domains,
            "entries": matrix,
        }

        return json_dict


def linspace(
    start: float, stop: float, num: int = 50, **kwargs: object
) -> pybamm.Array:
    """
    Creates a linearly spaced array by calling `numpy.linspace` with keyword
    arguments 'kwargs'. For a list of 'kwargs' see the
    `numpy linspace documentation
    <https://numpy.org/doc/stable/reference/generated/numpy.linspace.html>`_
    """
    return pybamm.Array(np.linspace(start, stop, num, **kwargs))


def meshgrid(
    x: pybamm.Array, y: pybamm.Array, **kwargs: object
) -> tuple[pybamm.Array, pybamm.Array]:
    """
    Return coordinate matrices as from coordinate vectors by calling
    `numpy.meshgrid` with keyword arguments 'kwargs'. For a list of 'kwargs'
    see the `numpy meshgrid documentation
    <https://numpy.org/doc/stable/reference/generated/numpy.meshgrid.html>`_
    """
    [x_grid, y_grid] = np.meshgrid(x.entries, y.entries)
    return pybamm.Array(x_grid), pybamm.Array(y_grid)


def to_casadi_dm(entries: float | npt.NDArray[Any] | SparseMatrix) -> casadi.DM:
    """
    Convert a numpy array or scipy sparse matrix to a casadi.DM.

    When pybammsolvers links the Python casadi library, the buffers are copied
    once in C++; casadi's own conversion copies element by element.

    Parameters
    ----------
    entries : numpy.ndarray or scipy.sparse matrix
        The values, at most two-dimensional; a 1D array becomes a column.

    Returns
    -------
    casadi.DM
        The values, sparse if ``entries`` is sparse.
    """
    if is_sparse(entries):
        if entries.ndim == 1:
            entries = entries.reshape((-1, 1))
        compressed_rows = entries.format == "csr"
        # Converting shares the arrays of one already in the format
        compressed = csr_matrix(entries) if compressed_rows else csc_matrix(entries)
        # casadi aborts the process on unsorted or duplicate entries
        if not compressed.has_canonical_format:
            compressed = compressed.copy()
            compressed.sum_duplicates()
        if not idaklu.shares_python_casadi:
            return casadi.DM(csc_matrix(compressed))
        matrix = casadi.DM()
        idaklu.fill_casadi_dm_sparse(
            # SWIG's address attribute is not in casadi's stubs
            # pyrefly: ignore[missing-attribute]
            int(matrix.this),
            compressed.shape[0],
            compressed.shape[1],
            compressed.indptr.astype(np.int64),
            compressed.indices.astype(np.int64),
            compressed.data.astype(np.float64),
            compressed_rows=compressed_rows,
        )
    else:
        if not idaklu.shares_python_casadi:
            return casadi.DM(entries)
        matrix = casadi.DM()
        values = np.asarray(entries, dtype=np.float64)
        if values.ndim < 2:
            values = values.reshape(-1, 1)
        idaklu.fill_casadi_dm_dense(
            # pyrefly: ignore[missing-attribute]
            int(matrix.this),
            values.shape[0],
            values.shape[1],
            values.ravel(order="F"),
        )
    return matrix
