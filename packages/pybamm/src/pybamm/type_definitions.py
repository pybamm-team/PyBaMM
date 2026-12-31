from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, runtime_checkable

import numpy as np
import numpy.typing as npt

import pybamm

if TYPE_CHECKING:
    import sympy
    from scipy.sparse._base import _spbase

    from pybamm.models.full_battery_models.battery_model_options import (
        BatteryModelDomainOptions,
    )

# numbers.Number should not be used for type hints
Numeric: TypeAlias = int | float | np.number
# Anything that becomes a Symbol in an expression
SymbolInput: TypeAlias = "pybamm.Symbol | Numeric"

# Any SciPy sparse array or matrix: SciPy's stubs keep their shared methods on
# the private _spbase, and use it the same way
SparseMatrix: TypeAlias = "_spbase[Any, Any]"

# Quoted: this module is imported before the pybamm classes exist
# A spatial variable's limits, or a tab's positions; "tabs" maps each tab to its own
GeometryLimit: TypeAlias = "Numeric | npt.NDArray[Any] | pybamm.Symbol"
GeometryLimits: TypeAlias = "dict[str, GeometryLimit]"
DomainGeometry: TypeAlias = (
    "dict[str | pybamm.SpatialVariable, dict[str, GeometryLimit | GeometryLimits]]"
)
# A domain, or a group of domains combined into one submesh
SubMeshName: TypeAlias = str | tuple[str, ...]
MeshKey: TypeAlias = tuple[SubMeshName, ...]
SubmeshType: TypeAlias = (
    "type[pybamm.SubMesh] | pybamm.MeshGenerator | pybamm.UnstructuredSubMesh"
)
SubmeshTypes: TypeAlias = dict[str, SubmeshType]
# None for a 3D finite-element domain, whose mesh size sets its points
VarPts: TypeAlias = "dict[str | pybamm.SpatialVariable, int | None]"
SubMeshPointCounts: TypeAlias = int | Mapping[str, int | None] | None
SubMeshPts: TypeAlias = dict[str, int | dict[str, int | None]]

# expression tree
ChildValue: TypeAlias = "int | float | npt.NDArray[Any] | SparseMatrix"
ChildSymbol: TypeAlias = Numeric | npt.NDArray[Any] | pybamm.Symbol

# A SymPy expression, or a plain scalar (an unnamed value), from ``to_equation``
SympyExpression: TypeAlias = "sympy.Basic | float"

# Rust expressions already built, by symbol id (and a tag for a second form)
RustSymbols: TypeAlias = "dict[int | tuple[int, str], pybamm.rust.Expr]"

DomainType: TypeAlias = Sequence[str] | str | None
AuxiliaryDomainType: TypeAlias = dict[str, str | Sequence[str]] | None
DomainsType: TypeAlias = Mapping[str, Sequence[str] | str] | None
IntegrationDimension: TypeAlias = Literal[
    "primary", "secondary", "tertiary", "quaternary"
]

# The type of a boundary condition: a name, or ("Flux", symbol) for a flux one
BoundaryConditionType: TypeAlias = "str | tuple[str, pybamm.Symbol]"
BoundaryCondition: TypeAlias = "tuple[pybamm.Symbol, BoundaryConditionType]"
# Reading a side that is not given gives (None, None)
MissingBoundaryCondition: TypeAlias = tuple[None, None]
BoundaryConditionsOf: TypeAlias = "dict[str, BoundaryCondition]"
BoundaryConditions: TypeAlias = "dict[pybamm.Symbol, BoundaryConditionsOf]"
IntegrationDirection: TypeAlias = Literal["forward", "backward"]
SymbolDomains: TypeAlias = Mapping[str, Sequence[str] | str]


class OptionValues(Protocol):
    """Option values by name, such as a model's options or one electrode's."""

    def __getitem__(self, key: str, /) -> Any: ...


@runtime_checkable
class BatteryModelOptionsLike(OptionValues, Protocol):
    """
    Battery model options: :class:`pybamm.BatteryModelOptions`, or a custom class that
    provides the same views of the options. Option values are not yet typed.
    """

    def get(self, key: str, default: object = None, /) -> Any: ...

    @property
    def negative(self) -> BatteryModelDomainOptions: ...

    @property
    def positive(self) -> BatteryModelDomainOptions: ...

    @property
    def phases(self) -> dict[str, list[str]]: ...

    @property
    def electrode_types(self) -> dict[str, str]: ...

    @property
    def whole_cell_domains(self) -> list[str]: ...


# scikit-fem hands its forms its own objects, which it does not type
FormArgument: TypeAlias = Any
