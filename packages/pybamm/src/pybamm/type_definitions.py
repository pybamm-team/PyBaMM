from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt

import pybamm

if TYPE_CHECKING:
    from scipy.sparse._base import _spbase

# numbers.Number should not be used for type hints
Numeric: TypeAlias = int | float | np.number

# expression tree
ChildValue: TypeAlias = float | npt.NDArray[Any]
ChildSymbol: TypeAlias = float | npt.NDArray[Any] | pybamm.Symbol

DomainType: TypeAlias = list[str] | str | None
AuxiliaryDomainType: TypeAlias = dict[str, str] | None
DomainsType: TypeAlias = dict[str, list[str] | str] | None

# Any SciPy sparse array or matrix: SciPy's stubs keep their shared methods on
# the private _spbase, and use it the same way
SparseMatrix: TypeAlias = "_spbase[Any, Any]"
