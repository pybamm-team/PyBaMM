#
# Vector class
#
from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

import pybamm
from pybamm.type_definitions import (
    AuxiliaryDomainType,
    DomainsType,
    DomainType,
    SparseMatrix,
)
from pybamm.util import is_sparse


class Vector(pybamm.Array):
    """
    node in the expression tree that holds a vector type (e.g. :class:`numpy.array`)
    """

    __slots__ = ()

    def __init__(
        self,
        entries: npt.NDArray[Any] | list[float] | np.matrix | SparseMatrix,
        name: str | None = None,
        domain: DomainType = None,
        auxiliary_domains: AuxiliaryDomainType = None,
        domains: DomainsType = None,
        entries_string: tuple[Any, ...] | None = None,
    ) -> None:
        if isinstance(entries, (list, np.matrix)):
            entries = np.array(entries)
        # make sure that entries are a vector (can be a column vector)
        if not is_sparse(entries) and entries.ndim == 1:
            entries = entries[:, np.newaxis]
        if entries.shape[1] != 1:
            raise ValueError(
                f"Entries must have 1 dimension or be column vector, not have shape {entries.shape}"
            )
        if name is None:
            name = f"Column vector of length {entries.shape[0]!s}"

        super().__init__(
            entries, name, domain, auxiliary_domains, domains, entries_string
        )
