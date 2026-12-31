from __future__ import annotations

import copy
import json
import numbers
from collections import OrderedDict
from collections.abc import (
    Callable,
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from enum import StrEnum
from itertools import chain
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NoReturn,
    Self,
    TypeAlias,
    TypeVar,
    overload,
)

import casadi
import numpy as np
import numpy.typing as npt
import scipy

import pybamm
from pybamm.expression_tree.binary_operators import _Heaviside
from pybamm.expression_tree.operations.serialise import Serialise
from pybamm.models.event import EventType
from pybamm.models.symbol_processor import SymbolProcessor
from pybamm.type_definitions import (
    BoundaryConditions,
    BoundaryConditionsOf,
    BoundaryConditionType,
    DomainGeometry,
    Numeric,
    SubmeshTypes,
    SymbolInput,
    SympyExpression,
    VarPts,
)
from pybamm.util import _is_flux_boundary_condition, is_sparse

if TYPE_CHECKING:
    from _typeshed import SupportsKeysAndGetItem

    from pybamm.models.submodels.base_submodel import BaseSubModel
    from pybamm.solvers.observation import ObserverCache
    from pybamm.solvers.rust_lowering import RustModelLowering

_SymbolT = TypeVar("_SymbolT", bound="pybamm.Symbol")
_KeyT = TypeVar("_KeyT", bound=pybamm.Symbol)
_ValueT = TypeVar("_ValueT")
_MappingKeyT = TypeVar("_MappingKeyT")

# A model's initial conditions, keyed by the state variable they start
InitialConditions: TypeAlias = "dict[pybamm.Symbol, pybamm.Symbol]"

# A boundary condition before conversion, whose equation may still be a number
RawBoundaryCondition: TypeAlias = tuple[SymbolInput, BoundaryConditionType]
RawBoundaryConditionsOf: TypeAlias = Mapping[str, RawBoundaryCondition]
RawBoundaryConditions: TypeAlias = "Mapping[pybamm.Symbol, RawBoundaryConditionsOf]"

# One variable's parameter info, then all variables' (by submodel for the nested form)
ParameterInfo: TypeAlias = "dict[str, tuple[pybamm.Symbol, str]]"
ParameterInfoBySubmodel: TypeAlias = "dict[str, ParameterInfo]"


def _prefer_restored(override: property, attribute: str) -> property:
    """Wrap ``override`` so it returns ``attribute`` on the instance when set."""
    fget = override.fget
    if fget is None:
        return override

    def getter(self: BaseModel) -> object:
        return getattr(self, attribute, None) or fget(self)

    return property(getter, override.fset, override.fdel, override.__doc__)


class ModelSolutionObservability(StrEnum):
    """
    Enum to specify the observability states for a PyBaMM model's solution.

    This enum tracks why a solution may or may not be observable via
    ``solution.observe(symbol)``.
    """

    ENABLED = "solution is observable"
    DISABLED = "`disable_solution_observability()` was called on the model"
    SOLVER_OUTPUT_VARIABLES = "the solver includes `output_variables`"
    MISSING_INPUT_PARAMETERS = "some input parameters were not provided to the solver"
    REPARAMETERISED_MODEL = (
        "the model was re-parameterised with `ParameterValues.process_model()`"
    )
    REDISCRETISED_MODEL = (
        "the model was re-discretised with `Discretisation.process_model()`"
    )
    LOADED_MODEL = "the model was loaded with `Serialise.load_custom_model()`"

    def __bool__(self) -> bool:
        return bool(self == ModelSolutionObservability.ENABLED)


_BUILTIN_MODULE_NAMES = (
    "lithium_ion",
    "lead_acid",
    "equivalent_circuit",
    "sodium_ion",
)

# Public names that became properties reading a private field
_RENAMED_STATE = {
    "bounds": "_bounds",
    "bcs": "_bcs",
    "len_rhs": "_len_rhs",
    "len_alg": "_len_alg",
    "len_rhs_and_alg": "_len_rhs_and_alg",
    "schema_version": "_schema_version",
    "y0_list": "_y0_list",
}


def _mutable(
    mapping: Mapping[_MappingKeyT, _ValueT],
) -> MutableMapping[_MappingKeyT, _ValueT]:
    """Return ``mapping`` if it can be updated in place, else a dict copy of it."""
    return mapping if isinstance(mapping, MutableMapping) else dict(mapping)


def _switch_row_jacobian(
    expression: casadi.MX,
    y: casadi.MX,
    switch_rows: list[int],
    switch_columns: dict[int, set[int]],
) -> casadi.MX:
    """Jacobian of a model's switching-control rows.

    Differentiate those rows on their own -- which keeps the ``Switch`` out of the
    physics sweep, where CasADi reverse-AD would otherwise inflate it -- and restrict them
    to the state columns the branches reference. The projection turns CasADi's dense
    ``Switch`` row into its true sparse pattern; it is lossless because the dropped entries
    are structural zeros.
    """
    jacobian = casadi.jacobian(expression[switch_rows, :], y)
    rows, cols = jacobian.sparsity().get_triplet()
    kept = [
        (row, col)
        for row, col in zip(rows, cols, strict=True)
        if col in switch_columns[switch_rows[row]]
    ]
    pattern = casadi.Sparsity.triplet(
        len(switch_rows), jacobian.shape[1], [r for r, _ in kept], [c for _, c in kept]
    )
    return casadi.project(jacobian, pattern)


class BaseModel:
    """
    Base model class for other models to extend.

    Attributes
    ----------
    name: str
        A string representing the name of the model.
    submodels: dict
        A dictionary of submodels that the model is composed of.
    use_jacobian: bool
        Whether to use the Jacobian when solving the model (default is True).
    is_discretised: bool
        Indicates whether the model has been discretised (default is False).
    y_slices: None or list
        Slices of the concatenated state vector after discretisation, used to track
        different submodels in the full concatenated solution vector.
    state_scales: dict
        The discretised ``(scale, reference)`` of each state variable, set on
        discretisation.
    """

    _DEFAULT_CONVERT_TO_FORMAT = "casadi"
    _VALID_CONVERT_TO_FORMATS = ("python", "casadi", "jax", "rust")

    # Class-level defaults, so models pickled before a later step set them read as unset
    _y0_list: list[Any] | None = None
    _len_rhs: int | None = None
    _len_alg: int | None = None
    _len_rhs_and_alg: int | None = None
    _schema_version: str | None = None
    _bounds: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None
    _bcs: BoundaryConditions | None = None
    _variables_and_events: dict[str, pybamm.Symbol] | None = None
    _convert_to_format: str = _DEFAULT_CONVERT_TO_FORMAT
    # Each model family sets its own parameters object, with no common interface
    _param: Any = None
    _jacobian_rhs: pybamm.Symbol | None = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        # Serialise restores a saved discretisation onto ``_default_*`` when the
        # saved class can't be imported; it must win over an ancestor's override
        for name in (
            "default_geometry",
            "default_var_pts",
            "default_submesh_types",
            "default_spatial_methods",
        ):
            override = cls.__dict__.get(name)
            if isinstance(override, property):
                setattr(cls, name, _prefer_restored(override, f"_{name}"))

    # Set by discretisation, deserialisation and BaseSolver.set_up. Evaluators are CasADi
    # functions, pybamm.EvaluatorPython/EvaluatorJax or RustEvaluators, by convert_to_format.
    y0S_list: list[Any] | None = None
    initial_conditions_eval: Callable[..., Any] | None = None
    jacp_initial_conditions_eval: Callable[..., Any] | None = None
    rhs_eval: Callable[..., Any] | None = None
    algebraic_eval: Callable[..., Any] | None = None
    rhs_algebraic_eval: Callable[..., Any] | None = None
    jac_rhs_eval: Callable[..., Any] | None = None
    jac_rhs_action_eval: Callable[..., Any] | None = None
    jacp_rhs_eval: Callable[..., Any] | None = None
    jac_algebraic_eval: Callable[..., Any] | None = None
    jac_algebraic_action_eval: Callable[..., Any] | None = None
    jacp_algebraic_eval: Callable[..., Any] | None = None
    jac_rhs_algebraic_eval: Callable[..., Any] | None = None
    jac_rhs_algebraic_action_eval: Callable[..., Any] | None = None
    jacp_rhs_algebraic_eval: Callable[..., Any] | None = None
    terminate_events_eval: list[Callable[..., Any]] | None = None
    interpolant_extrapolation_events_eval: list[Callable[..., Any]] | None = None
    discontinuity_events_eval: (
        list[tuple[_Heaviside | None, Callable[..., Any]]] | None
    ) = None
    discontinuity_periods_eval: (
        list[tuple[pybamm.Symbol, Callable[..., Any]]] | None
    ) = None
    t_discon_constant_symbols: list[tuple[pybamm.Symbol, pybamm.Symbol]] | None = None
    casadi_rhs: casadi.Function | None = None
    casadi_switch_events: list[casadi.Function] | None = None
    casadi_algebraic: casadi.Function | None = None
    casadi_sensitivities: casadi.Function | None = None
    casadi_sensitivities_rhs: casadi.Function | None = None
    casadi_sensitivities_algebraic: casadi.Function | None = None

    def __init__(self, name: str = "Unnamed model"):
        self._name: str = name
        # Each model family sets its own options object, with no common interface
        self._options: Any = dict[str, Any]()
        self._built: bool = False
        self._built_fundamental: bool = False
        self.calculate_sensitivities: list[str] = []

        # Initialise empty model
        self.submodels: dict[str, BaseSubModel] = {}
        self._rhs: dict[pybamm.Symbol, pybamm.Symbol] = {}
        self._algebraic: dict[pybamm.Symbol, pybamm.Symbol] = {}
        self._initial_conditions: InitialConditions = {}
        self._boundary_conditions: BoundaryConditions = {}
        self._variables_by_submodel: dict[str, dict[str, pybamm.Symbol]] = {}
        self._variables: dict[str, pybamm.Symbol] = pybamm.FuzzyDict({})
        self._variables_processed: dict[str, pybamm.Symbol] = {}
        self._coupled_variables: dict[str, pybamm.Symbol] = {}
        self._summary_variables: list[str] = []
        self._events: list[pybamm.Event] = []
        self._events_dict: dict[str, pybamm.Symbol] | None = None
        self._concatenated_rhs: pybamm.Symbol | None = None
        self._concatenated_algebraic: pybamm.Symbol | None = None
        self._concatenated_initial_conditions: pybamm.Symbol | None = None
        self._mass_matrix: pybamm.Matrix | None = None
        self._mass_matrix_inv: pybamm.Matrix | None = None
        self._jacobian: pybamm.Symbol | None = None
        self._jacobian_algebraic: pybamm.Symbol | None = None
        self._parameters: list[pybamm.Symbol] | None = None
        self._input_parameters: list[pybamm.InputParameter] | None = None
        self._required_input_parameters: list[pybamm.InputParameter] | None = None
        self._fixed_input_parameters: set[pybamm.InputParameter] = set()
        self._parameter_info: dict[str, Any] | None = None
        self._is_standard_form_dae: bool | None = None
        # Built on first read by pybamm.solvers.observation.ObserverCache
        self._observer_cache: ObserverCache | None = None
        self._rust_lowering: RustModelLowering | None = None
        self._geometry: dict[str, DomainGeometry] | None = pybamm.Geometry({})
        self._symbol_processor: SymbolProcessor = SymbolProcessor()
        self._solution_observable: ModelSolutionObservability = (
            ModelSolutionObservability.ENABLED
        )

        # Default behaviour is to use the jacobian
        self.use_jacobian: bool = True
        self.convert_to_format = self._DEFAULT_CONVERT_TO_FORMAT

        # Model is not initially discretised or parameterised
        self.is_discretised: bool = False
        self.is_parameterised: bool = False
        self.y_slices: dict[pybamm.Symbol, list[slice]] | None = None
        self.state_scales: dict[pybamm.Symbol, tuple[pybamm.Symbol, pybamm.Symbol]] = {}
        self._len_rhs_and_alg: int | None = None

        # Names of variables whose algebraic equation is a switching control residual --
        # a pybamm.Conditional over per-step control laws, set by the unified-experiment
        # setup. A structural attribute (like y_slices) that build_casadi_jacobian
        # consumes to give those rows a sparse treatment; empty for ordinary models.
        self.switching_control_variables: set[str] = set()

        # Non-lithium ion models shouldn't calculate eSOH parameters
        self._calc_esoh: bool = False

        # Root solver
        # A CasADi rootfinder or a solver-owned Newton setup, with no common type
        self._algebraic_root_solver: Any | None = None

    @classmethod
    def deserialise(cls, properties: dict[str, Any]) -> Self:
        """
        Create a model instance from a serialised object.
        """

        # append the model name with _saved to differentiate
        instance = cls(name=properties["name"] + "_saved")

        instance.options = properties["options"]

        return cls.generic_deserialise(instance, properties)

    @classmethod
    def generic_deserialise(cls, instance: Self, properties: dict[str, Any]) -> Self:
        # Initialise model with stored variables that have already been discretised
        convert_to_format = properties.get(
            "convert_to_format", instance.convert_to_format
        )
        # Files saved with the removed None format meant "python"
        instance.convert_to_format = (
            "python" if convert_to_format is None else convert_to_format
        )
        instance._concatenated_rhs = properties["concatenated_rhs"]
        instance._concatenated_algebraic = properties["concatenated_algebraic"]
        instance._concatenated_initial_conditions = properties[
            "concatenated_initial_conditions"
        ]
        instance.len_rhs = instance.concatenated_rhs.size
        instance.len_alg = instance.concatenated_algebraic.size
        instance.len_rhs_and_alg = instance.len_rhs + instance.len_alg
        instance.bounds = properties["bounds"]
        instance.events = properties["events"]
        instance.mass_matrix = properties["mass_matrix"]
        instance._variables_processed = dict(properties.get("_variables_processed", {}))

        def assign_meshes_to_variables(
            variables_dict: dict[str, pybamm.Symbol], mesh: pybamm.Mesh | None
        ) -> dict[str, pybamm.Symbol]:
            if not mesh:
                return variables_dict
            return {name: var.with_meshes(mesh) for name, var in variables_dict.items()}

        # add optional properties not required for model to solve
        _variables = properties.get("variables") or {}
        instance._variables = pybamm.FuzzyDict(
            assign_meshes_to_variables(_variables, properties.get("mesh"))
        )
        if properties["geometry"]:
            instance._geometry = pybamm.Geometry(properties["geometry"])

        # Also assign meshes to _variables_processed
        instance._variables_processed = assign_meshes_to_variables(
            instance._variables_processed, properties.get("mesh")
        )
        # Model has already been discretised and parameterised
        instance.is_discretised = True
        instance.is_parameterised = True
        # Processing outputs erases the distinction between explicit and optional inputs.
        if optional := properties.get("optional_input_parameters"):
            instance.fixed_input_parameters = set(optional)
            optional_names = {parameter.name for parameter in optional}
            instance._required_input_parameters = [
                parameter
                for parameter in instance.input_parameters
                if parameter.name not in optional_names
            ]
        instance._solution_observable = ModelSolutionObservability[
            properties.get(
                "_solution_observable", ModelSolutionObservability.DISABLED.value
            )
        ]
        return instance

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        self._name = value

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # A copy or unpickled model lowers to a graph of its own on first use
        state["_rust_lowering"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Pickles from before convert_to_format was a property hold it under the
        # public name, which the property shadows; copy rather than mutate state.
        if "convert_to_format" in state:
            state = dict(state)
            state["_convert_to_format"] = state.pop("convert_to_format")
        if "_convert_to_format" in state and state["_convert_to_format"] is None:
            state = {**state, "_convert_to_format": "python"}
        # Models pickled before a solver recorded sensitivities had none
        state = {"calculate_sensitivities": [], **state}
        # A loaded custom model pickled before LOADED_MODEL existed stored False
        if state.get("_solution_observable") is False:
            state = {
                **state,
                "_solution_observable": ModelSolutionObservability.LOADED_MODEL,
            }
        # State now behind a property: earlier versions pickled the public name
        state = {_RENAMED_STATE.get(key, key): value for key, value in state.items()}
        # Older pickles carry no observer cache or Rust lowering
        self._observer_cache = None
        self._rust_lowering = None
        self.__dict__.update(state)

    @property
    def convert_to_format(self) -> str:
        """
        The format the solver converts the RHS, algebraic equations, Jacobian and
        events to. Options are:

            - "python": convert to Python code for evaluating `evaluate(t, y)` on expressions.
            - "casadi": convert to CasADi expression tree for Jacobian calculation.
            - "jax": convert to JAX expression tree.
            - "rust": convert to a compiled Rust expression graph.

        Default is "casadi".
        """
        return self._convert_to_format

    @convert_to_format.setter
    def convert_to_format(self, value: str) -> None:
        if value not in self._VALID_CONVERT_TO_FORMATS:
            valid = ", ".join(repr(v) for v in self._VALID_CONVERT_TO_FORMATS)
            raise pybamm.OptionError(
                f"convert_to_format must be one of {valid}, got {value!r}"
            )
        self._convert_to_format = value

    @property
    def uses_stacked_inputs(self) -> bool:
        """Whether the converted evaluators take the inputs stacked into one
        vector (a CasADi column, or a flat array for "rust") rather than as a dict."""
        return self._convert_to_format in ("casadi", "rust")

    @property
    def len_rhs(self) -> int:
        """
        The number of differential states.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the model has not been discretised.
        """
        if self._len_rhs is None:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no len_rhs until it is discretised"
            )
        return self._len_rhs

    @len_rhs.setter
    def len_rhs(self, value: int) -> None:
        self._len_rhs = value

    @property
    def len_alg(self) -> int:
        """
        The number of algebraic states.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the model has not been discretised.
        """
        if self._len_alg is None:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no len_alg until it is discretised"
            )
        return self._len_alg

    @len_alg.setter
    def len_alg(self, value: int) -> None:
        self._len_alg = value

    @property
    def len_rhs_and_alg(self) -> int:
        """
        The total number of states, differential and algebraic.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the model has not been discretised.
        """
        if self._len_rhs_and_alg is None:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no len_rhs_and_alg until it is discretised"
            )
        return self._len_rhs_and_alg

    @len_rhs_and_alg.setter
    def len_rhs_and_alg(self, value: int) -> None:
        self._len_rhs_and_alg = value

    @property
    def schema_version(self) -> str:
        """
        The schema version of the file the model was loaded from.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If serialisation did not set it.
        """
        if self._schema_version is None:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no schema_version: only a serialised "
                "model has one"
            )
        return self._schema_version

    @schema_version.setter
    def schema_version(self, value: str) -> None:
        self._schema_version = value

    @property
    def bounds(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        The lower and upper bounds of the state vector, set on discretisation.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the model has not been discretised.
        """
        if self._bounds is None:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no bounds until it is discretised"
            )
        return self._bounds

    @bounds.setter
    def bounds(
        self, value: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
    ) -> None:
        self._bounds = value

    @property
    def bcs(self) -> BoundaryConditions:
        """
        The discretised boundary conditions, set on discretisation.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the model has not been discretised.
        """
        if self._bcs is None:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no bcs until it is discretised"
            )
        return self._bcs

    @bcs.setter
    def bcs(self, value: BoundaryConditions) -> None:
        self._bcs = value

    @property
    def rhs(self) -> dict[pybamm.Symbol, pybamm.Symbol]:
        """Returns a dictionary mapping expressions (variables) to expressions that represent
        the right-hand side (RHS) of the model's differential equations."""
        return self._rhs

    @rhs.setter
    def rhs(self, rhs: Mapping[pybamm.Symbol, SymbolInput]) -> None:
        self._rhs = EquationDict("rhs", _mutable(rhs))

    @property
    def algebraic(self) -> dict[pybamm.Symbol, pybamm.Symbol]:
        """Returns a dictionary mapping expressions (variables) to expressions that represent
        the algebraic equations of the model."""
        return self._algebraic

    @algebraic.setter
    def algebraic(self, algebraic: Mapping[pybamm.Symbol, SymbolInput]) -> None:
        self._algebraic = EquationDict("algebraic", _mutable(algebraic))

    @property
    def initial_conditions(self) -> InitialConditions:
        """Returns a dictionary mapping expressions (variables) to expressions that represent
        the initial conditions for the state variables."""
        return self._initial_conditions

    @initial_conditions.setter
    def initial_conditions(
        self, initial_conditions: Mapping[pybamm.Symbol, SymbolInput]
    ) -> None:
        self._initial_conditions = EquationDict(
            "initial_conditions", _mutable(initial_conditions)
        )

    @property
    def boundary_conditions(self) -> BoundaryConditions:
        """Returns a dictionary mapping expressions (variables) to expressions representing
        the boundary conditions of the model."""
        return self._boundary_conditions

    @boundary_conditions.setter
    def boundary_conditions(
        self,
        boundary_conditions: RawBoundaryConditions,
    ) -> None:
        # Keep each side's dict mutable: converting numbers updates it in place
        mutable_bcs = {var: _mutable(bcs) for var, bcs in boundary_conditions.items()}
        self._boundary_conditions = BoundaryConditionsDict(mutable_bcs)

    @property
    def coupled_variables(self) -> dict[str, pybamm.Symbol]:
        """Returns a dictionary mapping strings to expressions representing variables needed by the model but whose equations were set by other models."""
        return self._coupled_variables

    @coupled_variables.setter
    def coupled_variables(self, coupled_variables: dict[str, pybamm.Symbol]) -> None:
        for name, var in coupled_variables.items():
            if (
                isinstance(var, pybamm.CoupledVariable)
                and var.name != name
                # Exception if the variable is also there under its own name
                and not (
                    var.name in coupled_variables and coupled_variables[var.name] == var
                )
            ):
                raise ValueError(
                    f"Coupled variable with name '{var.name}' is in coupled variables dictionary with "
                    f"name '{name}'. Names must match."
                )
        self._coupled_variables = coupled_variables

    def list_coupled_variables(self) -> list[str]:
        return list(self._coupled_variables.keys())

    @property
    def variables(self) -> dict[str, pybamm.Symbol]:
        """Returns a dictionary mapping strings to expressions representing the model's useful variables."""
        return self._variables

    @variables.setter
    def variables(self, variables: dict[str, pybamm.Symbol]) -> None:
        for name, var in variables.items():
            if (
                isinstance(var, pybamm.Variable)
                and var.name != name
                # Exception if the variable is also there under its own name
                and not (var.name in variables and variables[var.name] == var)
            ):
                raise ValueError(
                    f"Variable with name '{var.name}' is in variables dictionary with "
                    f"name '{name}'. Names must match."
                )
        self._variables = pybamm.FuzzyDict(variables)

    @property
    def summary_variables(self) -> list[str]:
        """Names of the variables to summarise per cycle when solving an experiment."""
        return self._summary_variables

    @summary_variables.setter
    def summary_variables(self, value: list[str]) -> None:
        for var in value:
            if var not in self.variables:
                raise KeyError(
                    f"No cycling variable defined for summary variable '{var}'"
                )
        self._summary_variables = value

    def get_processed_variables_dict(self) -> dict[str, pybamm.Symbol]:
        """
        Get a dictionary of processed variables.
        """
        return dict(self._variables_processed)

    def get_processed_variable(self, name: str) -> pybamm.Symbol:
        """
        Get a processed variable by name.

        Parameters
        ----------
        name : str
            The name of the variable to get.

        Returns
        -------
        pybamm.Symbol
            The processed variable.

        Raises
        ------
        KeyError
            If the variable is not found.
        """
        value = self._variables_processed.get(name)
        if value is not None:
            return value

        value = self._variables[name]
        self.process_and_register_variable(name, value)
        return self._variables_processed[name]

    def is_algebraic_state(self, symbol: pybamm.Symbol) -> bool:
        """Whether ``symbol`` is one of the model's algebraic state variables.

        Matched by name, since a model copy keeps a state's name but not its id.
        """
        return isinstance(symbol, pybamm.Variable) and symbol.name in {
            state.name for state in self.algebraic
        }

    def get_processed_variable_or_event(self, name: str) -> pybamm.Symbol:
        """
        Get a processed variable or event by name.

        Parameters
        ----------
        name : str
            The name of the variable or event to get.

        Returns
        -------
        pybamm.Symbol
            The processed variable or event expression.

        Raises
        ------
        KeyError
            If the variable or event is not found.
        """
        value = self._variables_processed.get(name)
        if value is not None:
            return value

        value = self._variables.get(name)
        if value is not None:
            self.process_and_register_variable(name, value)
            return self._variables_processed[name]

        value = self.events_dict.get(name)
        if value is not None:
            return value

        # Raise a more helpful error message from the fuzzy dict
        return self.variables_and_events[name]

    def process_and_register_variable(self, name: str, symbol: pybamm.Symbol) -> None:
        """
        Process a variable and store it in _variables_processed.

        This method does NOT modify self.variables - the original variable
        expression is preserved. The processed variable is stored separately
        in _variables_processed.

        CoupledVariables in the symbol are resolved by recursively getting
        the processed version of the referenced variable.

        Parameters
        ----------
        name : str
            The name of the variable.
        symbol : pybamm.Symbol
            The unprocessed variable symbol.
        """
        if name in self._variables_processed:
            return
        pybamm.logger.info(f"Processing variable '{name}' for model '{self.name}'")

        if not self.symbol_processor:
            raise ValueError(
                f"Cannot process variable '{name}' without a `symbol_processor`."
            )

        symbol = self._resolve_coupled_variables(symbol)
        value = self.symbol_processor(name=name, symbol=symbol)
        self._variables_processed[name] = value

    def _resolve_coupled_variables(
        self,
        symbol: pybamm.Symbol,
        cache: dict[pybamm.Symbol, pybamm.Symbol] | None = None,
    ) -> pybamm.Symbol:
        """
        Resolve CoupledVariables by looking up their targets in self._variables.

        Parameters
        ----------
        symbol : :class:`pybamm.Symbol`
            The expression to resolve.
        cache : dict, optional
            Memo of ``{original node: resolved node}``. Pass the same dict across
            calls to resolve shared subtrees only once.

        Returns
        -------
        :class:`pybamm.Symbol`
            The resolved expression.
        """
        if cache is None:
            cache = {}

        def resolve(
            node: pybamm.Symbol, new_leaves: tuple[pybamm.Symbol, ...]
        ) -> pybamm.Symbol:
            if not isinstance(node, pybamm.CoupledVariable):
                return pybamm.rebuild(node, new_leaves)
            if isinstance(node, pybamm.CoupledVariableDot):
                return resolve(node.get_coupled_variable(), new_leaves).diff(pybamm.t)
            if node.name not in self._variables:
                raise ValueError(
                    f"CoupledVariable '{node.name}' not found in model.variables"
                )
            return self._resolve_coupled_variables(self._variables[node.name], cache)

        return pybamm.tree_map(resolve, symbol, cache=cache)

    def update_processed_variables(
        self, processed_vars: dict[str, pybamm.Symbol]
    ) -> None:
        """
        Update the _variables_processed dict with new processed variables.

        Parameters
        ----------
        processed_vars : dict or list
            Either a dictionary of {name: processed_symbol} pairs, or a list of
            names (for backward compatibility, where the processed symbol is
            taken from self.variables).
        """
        if not processed_vars:
            return

        self._variables_processed.update(processed_vars)

    def variable_names(self) -> list[str]:
        return list(self._variables.keys())

    @property
    def variables_and_events(self) -> dict[str, pybamm.Symbol]:
        """Returns a dictionary containing both models variables and events."""
        if self._variables_and_events is None:
            self._variables_and_events = pybamm.FuzzyDict(self.variables)
            self._variables_and_events.update(self.events_dict)
        return self._variables_and_events

    @property
    def symbol_processor(self) -> SymbolProcessor:
        return self._symbol_processor

    @property
    def events(self) -> list[pybamm.Event]:
        """Returns a dictionary mapping expressions (variables) to expressions that represent
        the initial conditions for the state variables."""
        return self._events

    @events.setter
    def events(self, events: list[pybamm.Event]) -> None:
        self._events = events

    @property
    def events_dict(self) -> dict[str, pybamm.Symbol]:
        if self._events_dict is None:
            self._events_dict = {
                f"Event: {event.name}": event.expression for event in self.events
            }
        return self._events_dict

    @property
    def concatenated_rhs(self) -> pybamm.Symbol:
        """
        The concatenated right-hand side (RHS) after discretisation.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the model has not been discretised.
        """
        if self._concatenated_rhs is None:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no concatenated_rhs until it is discretised"
            )
        return self._concatenated_rhs

    @concatenated_rhs.setter
    def concatenated_rhs(self, concatenated_rhs: pybamm.Symbol | None) -> None:
        self._concatenated_rhs = concatenated_rhs

    @property
    def concatenated_algebraic(self) -> pybamm.Symbol:
        """
        The concatenated algebraic equations after discretisation.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the model has not been discretised.
        """
        if self._concatenated_algebraic is None:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no concatenated_algebraic until it is "
                "discretised"
            )
        return self._concatenated_algebraic

    @concatenated_algebraic.setter
    def concatenated_algebraic(
        self, concatenated_algebraic: pybamm.Symbol | None
    ) -> None:
        self._concatenated_algebraic = concatenated_algebraic

    @property
    def concatenated_initial_conditions(self) -> pybamm.Symbol:
        """
        The initial conditions for all variables after discretisation.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the model has not been discretised.
        """
        if self._concatenated_initial_conditions is None:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no concatenated_initial_conditions until "
                "it is discretised"
            )
        return self._concatenated_initial_conditions

    @concatenated_initial_conditions.setter
    def concatenated_initial_conditions(
        self, concatenated_initial_conditions: pybamm.Symbol | None
    ) -> None:
        self._concatenated_initial_conditions = concatenated_initial_conditions

    @property
    def built(self) -> bool:
        "Returns a boolean for the model built status."
        return self._built

    @property
    def mass_matrix(self) -> pybamm.Matrix | None:
        """Returns the mass matrix for the system of differential equations after discretisation."""
        return self._mass_matrix

    @mass_matrix.setter
    def mass_matrix(self, mass_matrix: pybamm.Matrix | None) -> None:
        self._mass_matrix = mass_matrix

    @property
    def jacobian(self) -> pybamm.Symbol | None:
        """Returns the Jacobian matrix for the model, computed automatically if `use_jacobian` is True."""
        return self._jacobian

    @jacobian.setter
    def jacobian(self, jacobian: pybamm.Symbol | None) -> None:
        self._jacobian = jacobian

    @property
    def jacobian_rhs(self) -> pybamm.Symbol | None:
        """
        The Jacobian matrix for the right-hand side (RHS) part of the model.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If no Jacobian has been set.
        """
        if "_jacobian_rhs" not in self.__dict__:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no jacobian_rhs until it is set"
            )
        return self._jacobian_rhs

    @jacobian_rhs.setter
    def jacobian_rhs(self, jacobian_rhs: pybamm.Symbol | None) -> None:
        self._jacobian_rhs = jacobian_rhs

    @property
    def jacobian_algebraic(self) -> pybamm.Symbol | None:
        """Returns the Jacobian matrix for the algebraic part of the model, computed automatically
        during solver setup if `use_jacobian` is True."""
        return self._jacobian_algebraic

    @jacobian_algebraic.setter
    def jacobian_algebraic(self, jacobian_algebraic: pybamm.Symbol | None) -> None:
        self._jacobian_algebraic = jacobian_algebraic

    def build_casadi_jacobian(self, expression: casadi.MX, y: casadi.MX) -> casadi.MX:
        """Build the CasADi jacobian of a converted model ``expression`` w.r.t. ``y``.

        The solver calls this for every model in place of a bare ``casadi.jacobian``. It
        is plain AD, except for the full rhs+algebraic jacobian of a model that has a
        *switching control* equation -- a :class:`pybamm.Conditional` over per-step
        control laws, recorded in :attr:`switching_control_variables` by the unified
        experiment setup. CasADi turns that ``Conditional`` into a ``Switch`` and
        differentiates it as a dense, full-bandwidth row inside the combined sweep.

        Such a control residual is written against state variables (the current, and --
        with "voltage as a state" -- the voltage), so its jacobian can only be nonzero in
        those state columns. We differentiate those rows on their own and restrict them to
        exactly those columns, and differentiate the physics block-wise (rhs and algebraic
        separately, which CasADi handles efficiently). The result is identical to plain
        AD -- only sparse on the control rows and cheaper to evaluate.
        """
        if (
            not self.switching_control_variables
            or expression.shape[0] != self.len_rhs_and_alg
        ):
            return casadi.jacobian(expression, y)

        switch_columns = self._switching_control_columns()
        switch_rows = sorted(switch_columns)
        physics_rhs_rows = [r for r in range(self.len_rhs) if r not in switch_columns]
        physics_alg_rows = [
            r
            for r in range(self.len_rhs, self.len_rhs_and_alg)
            if r not in switch_columns
        ]
        physics = casadi.vertcat(
            casadi.jacobian(expression[physics_rhs_rows, :], y),
            casadi.jacobian(expression[physics_alg_rows, :], y),
        )
        switch = _switch_row_jacobian(expression, y, switch_rows, switch_columns)

        # Reassemble the row-blocks (physics rhs, physics algebraic, switch) into the
        # original state ordering.
        stacked = casadi.vertcat(physics, switch)
        stacked_order = physics_rhs_rows + physics_alg_rows + switch_rows
        position = {row: i for i, row in enumerate(stacked_order)}
        return stacked[[position[row] for row in range(self.len_rhs_and_alg)], :]

    def _switching_control_columns(self) -> dict[int, set[int]]:
        """Map each row of a switching control equation (named in
        :attr:`switching_control_variables`) to the state columns its branches reference
        -- the only columns its jacobian can be nonzero in.

        Read structurally from the ``StateVector`` slices in the equation (no
        differentiation, so drive-cycle interpolants are safe); the rows come from the
        discretised state slices, which is robust to the ordering of ``algebraic``.
        """
        switch_columns = {}
        for variable, equation in self.algebraic.items():
            if variable.name not in self.switching_control_variables:
                continue
            referenced = set()
            for node in equation.pre_order():
                if isinstance(node, pybamm.StateVector):
                    for state_slice in node.y_slices:
                        referenced.update(range(state_slice.start, state_slice.stop))
            for row_slice in self.y_slices[variable]:
                for row in range(row_slice.start, row_slice.stop):
                    switch_columns[row] = referenced
        return switch_columns

    @property
    def param(self) -> Any:
        """
        The parameters object of the model.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If the model family has not set its parameters.
        """
        # Each family sets its own class, with no common interface
        if "_param" not in self.__dict__:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no param until its model family sets it"
            )
        return self._param

    @param.setter
    def param(self, values: Any) -> None:
        self._param = values

    def _rebuild_param(self) -> None:
        """Rebuild ``param`` from ``self.options``; no-op unless ``param`` is
        options-derived. Called by the ``options`` setter whenever options are
        (re)assigned, so subclasses keep ``param`` in sync automatically.
        """

    @property
    def options(self) -> Any:
        """Returns the model options dictionary that allows customization of the model's behavior."""
        # A plain dict, or a model family's own options object
        return self._options

    @options.setter
    def options(self, options: Any) -> None:
        self._options = options

    @property
    def timescale(self) -> NoReturn:
        raise NotImplementedError(
            "timescale has been removed since models are now dimensional"
        )

    @timescale.setter
    def timescale(self, value: object) -> None:
        raise NotImplementedError(
            "timescale has been removed since models are now dimensional"
        )

    @property
    def length_scales(self) -> NoReturn:
        raise NotImplementedError(
            "length_scales has been removed since models are now dimensional"
        )

    @length_scales.setter
    def length_scales(self, values: object) -> None:
        raise NotImplementedError(
            "length_scales has been removed since models are now dimensional"
        )

    @property
    def geometry(self) -> dict[str, DomainGeometry] | None:
        """Returns the geometry of the model."""
        return self._geometry

    @property
    def default_var_pts(self) -> VarPts:
        """Returns a dictionary of the default variable points for the model, which is empty by default."""
        return getattr(self, "_default_var_pts", None) or {}

    @property
    def default_geometry(self) -> dict[str, DomainGeometry]:
        """Returns a  dictionary of the default geometry for the model, which is empty by default."""
        return getattr(self, "_default_geometry", None) or {}

    @property
    def default_submesh_types(self) -> SubmeshTypes:
        """Returns a dictionary of the default submesh types for the model, which is empty by default."""
        return getattr(self, "_default_submesh_types", None) or {}

    @property
    def default_spatial_methods(self) -> dict[str, pybamm.SpatialMethod]:
        """Returns a dictionary of the default spatial methods for the model, which is empty by default."""
        return getattr(self, "_default_spatial_methods", None) or {}

    @property
    def default_solver(self) -> pybamm.BaseSolver:
        """Returns the default solver for the model, based on whether it is an ODE/DAE or algebraic model."""
        if len(self.rhs) == 0 and len(self.algebraic) != 0:
            return pybamm.NonlinearSolver()
        else:
            return pybamm.IDAKLUSolver()

    @property
    def default_quick_plot_variables(self) -> list[str] | None:
        """Returns the default variables for quick plotting (None by default)."""
        return None

    @property
    def default_parameter_values(self) -> pybamm.ParameterValues:
        """Returns the default parameter values for the model (an empty set of parameters by default)."""
        return pybamm.ParameterValues({})

    @property
    def fixed_input_parameters(self) -> set[pybamm.InputParameter]:
        """Returns a set of all fixed input parameter symbols used in the parameter values."""
        return self._fixed_input_parameters

    @fixed_input_parameters.setter
    def fixed_input_parameters(
        self, fixed_input_parameters: set[pybamm.InputParameter]
    ) -> None:
        self._fixed_input_parameters = fixed_input_parameters

    @property
    def parameters(self) -> list[pybamm.Symbol]:
        """Returns a  list of all parameter symbols used in the model."""
        self._parameters = self._find_symbols(
            (pybamm.Parameter, pybamm.InputParameter, pybamm.FunctionParameter)
        )
        return self._parameters

    @property
    def input_parameters(self) -> list[pybamm.InputParameter]:
        """Returns a list of all input parameter symbols used in the model."""
        if self._input_parameters is None:
            self._input_parameters = self._find_symbols(
                pybamm.InputParameter, processed_variables=True
            )
        return self._input_parameters

    @property
    def required_input_parameters(self) -> list[pybamm.InputParameter]:
        """Returns a list of all input parameter symbols used in the model."""
        if self._required_input_parameters is None:
            self._required_input_parameters = self._find_symbols(
                pybamm.InputParameter, fixed_input_parameters=set()
            )
        return self._required_input_parameters

    @property
    def is_standard_form_dae(self) -> bool:
        """
        Check if the model is a DAE in standard form with a mass matrix that is all
        zeros except for along the diagonal, which is either ones or zeros.
        """
        if self._is_standard_form_dae is None:
            self._is_standard_form_dae = self._check_standard_form_dae()
        return self._is_standard_form_dae

    @property
    def is_processed(self) -> bool:
        """
        Returns True if the model is processed by `Discretisation.process_model` or `ParameterValues.process_model`.
        """
        return bool(
            self._variables_processed or self.is_discretised or self.is_parameterised
        )

    def disable_symbol_processing(self, reason: ModelSolutionObservability) -> None:
        """
        Disable custom symbol processing by the model.

        Parameters
        ----------
        reason : ModelSolutionObservability, optional
            The reason why symbol processing is being disabled.
            Defaults to ModelSolutionObservability.DISABLED.
        """
        self.disable_solution_observability(reason)
        self.symbol_processor.disable()

    @property
    def can_process_symbols(self) -> bool:
        """
        Returns ``True`` if the model has a symbol processor that is
        capable of processing symbols.
        """
        return bool(self.symbol_processor.can_process_symbols)

    @property
    def solution_observable(self) -> bool:
        """
        Returns the observability state for ``solution.observe(symbol)``.

        Returns ``ModelSolutionObservability.ENABLED`` if observable, otherwise
        returns a reason why the solution is not observable.
        """
        return self.can_process_symbols and bool(self._solution_observable)

    @property
    def solution_observable_status(self) -> ModelSolutionObservability:
        """
        Returns the status of the solution observability as a string.
        """
        return self._solution_observable

    def disable_solution_observability(
        self, reason: ModelSolutionObservability
    ) -> None:
        """
        Disable observing the solution with ``solution.observe(symbol)``.

        Parameters
        ----------
        reason : ModelSolutionObservability
            The reason why the solution is or is not observable.
        """
        if not isinstance(reason, ModelSolutionObservability):
            raise ValueError(
                f"Invalid reason: {reason}. Must be a ModelSolutionObservability enum value."
            )
        if reason:
            raise ValueError(
                "Cannot re-enable solution observability after it has been disabled."
            )
        self._solution_observable = reason

    @property
    def calc_esoh(self) -> bool:
        """Whether to include eSOH variables in the summary variables."""
        return self._calc_esoh

    @property
    def algebraic_root_solver(self) -> Any | None:
        return self._algebraic_root_solver

    @algebraic_root_solver.setter
    def algebraic_root_solver(self, algebraic_root_solver: Any | None) -> None:
        self._algebraic_root_solver = algebraic_root_solver

    @property
    def y0_list(self) -> list[Any]:
        """
        The initial state for each set of inputs, in the solver's format.

        Raises
        ------
        :class:`pybamm.NotSetUpError`
            If no solver has set the initial states.
        """
        if self._y0_list is None:
            raise pybamm.NotSetUpError(
                f"Model '{self.name}' has no y0_list until a solver sets it up"
            )
        return self._y0_list

    @y0_list.setter
    def y0_list(self, y0_list: list[Any]) -> None:
        self._y0_list = y0_list

    @property
    def y0(self) -> Any:
        try:
            y0_list = self.y0_list
        except pybamm.NotSetUpError:
            return None
        if len(y0_list) == 1:
            return y0_list[0]
        else:
            raise ValueError(
                "Model contains multiple initial states. Access using y0_list instead."
            )

    @overload
    def get_parameter_info(
        self, by_submodel: Literal[False] = False
    ) -> ParameterInfo: ...

    @overload
    def get_parameter_info(
        self, by_submodel: Literal[True]
    ) -> ParameterInfoBySubmodel: ...

    @overload
    def get_parameter_info(
        self, by_submodel: bool
    ) -> ParameterInfo | ParameterInfoBySubmodel: ...

    def get_parameter_info(
        self, by_submodel: bool = False
    ) -> ParameterInfo | ParameterInfoBySubmodel:
        """
        Extracts the parameter information and returns it as a dictionary.
        To get a list of all parameter-like objects without extra information,
        use :py:attr:`model.parameters`.

        Parameters
        ----------
        by_submodel : bool, optional
            Whether to return the parameter info sub-model wise or not (default False)
        """
        if by_submodel:
            parameter_info_by_submodel: ParameterInfoBySubmodel = {}
            for submodel_name, submodel_vars in self._variables_by_submodel.items():
                submodel_info: ParameterInfo = {}
                for var_name, var_symbol in submodel_vars.items():
                    if isinstance(var_symbol, pybamm.Parameter):
                        submodel_info[var_name] = (var_symbol, "Parameter")
                    elif isinstance(var_symbol, pybamm.InputParameter):
                        if not var_symbol.domain:
                            submodel_info[var_name] = (var_symbol, "InputParameter")
                        else:
                            submodel_info[var_name] = (
                                var_symbol,
                                f"InputParameter in {var_symbol.domain}",
                            )
                    elif isinstance(var_symbol, pybamm.FunctionParameter):
                        input_names = "', '".join(var_symbol.input_names)
                        submodel_info[var_name] = (
                            var_symbol,
                            f"FunctionParameter with inputs(s) '{input_names}'",
                        )
                    else:
                        submodel_info[var_name] = (var_symbol, "Unknown Type")

                parameters = self._find_symbols_by_submodel(
                    pybamm.Parameter, submodel_name
                )
                for param in parameters:
                    submodel_info[param.name] = (param, "Parameter")

                input_parameters = self._find_symbols_by_submodel(
                    pybamm.InputParameter, submodel_name
                )
                for input_param in input_parameters:
                    if not input_param.domain:
                        submodel_info[input_param.name] = (
                            input_param,
                            "InputParameter",
                        )
                    else:
                        submodel_info[input_param.name] = (
                            input_param,
                            f"InputParameter in {input_param.domain}",
                        )

                function_parameters = self._find_symbols_by_submodel(
                    pybamm.FunctionParameter, submodel_name
                )
                for func_param in function_parameters:
                    if func_param.name not in submodel_info:
                        input_names = "', '".join(func_param.input_names)
                        submodel_info[func_param.name] = (
                            func_param,
                            f"FunctionParameter with inputs(s) '{input_names}'",
                        )

                parameter_info_by_submodel[submodel_name] = submodel_info
            return parameter_info_by_submodel

        parameter_info: ParameterInfo = {}
        parameters = self._find_symbols(pybamm.Parameter, include_geometry=True)
        for param in parameters:
            parameter_info[param.name] = (param, "Parameter")

        input_parameters = self._find_symbols(
            pybamm.InputParameter, include_geometry=True
        )
        for input_param in input_parameters:
            if not input_param.domain:
                parameter_info[input_param.name] = (input_param, "InputParameter")
            else:
                parameter_info[input_param.name] = (
                    input_param,
                    f"InputParameter in {input_param.domain}",
                )

        function_parameters = self._find_symbols(
            pybamm.FunctionParameter, include_geometry=True
        )
        for func_param in function_parameters:
            if func_param.name not in parameter_info:
                input_names = "', '".join(func_param.input_names)
                parameter_info[func_param.name] = (
                    func_param,
                    f"FunctionParameter with inputs(s) '{input_names}'",
                )

        return parameter_info

    def _calculate_max_lengths(self, parameter_dict: ParameterInfo) -> tuple[int, int]:
        """
        Calculate the maximum length of parameters and parameter type in a dictionary

        Parameters
        ----------
        parameter_dict : dict
            The dict from which maximum lengths are calculated
        """
        max_name_length = max(
            len(getattr(parameter, "name", str(parameter)))
            for parameter, _ in parameter_dict.values()
        )
        max_type_length = max(
            len(parameter_type) for _, parameter_type in parameter_dict.values()
        )

        return max_name_length, max_type_length

    def _check_standard_form_dae(self) -> bool:
        """
        Check if the model is a DAE in standard form with a mass matrix that is all
        zeros except for along the diagonal, which is either ones or zeros.

        For example, the following is standard form:
        M*y' = f(y, y', t)

        M = [I 0
             0 0]

        The following explicit ODE is also a standard form DAE:
        M = I

        The following is not standard form:
        M = [2I 0
             0 0]
        """
        mass_matrix = self.mass_matrix
        if mass_matrix is None:
            return False
        n_rhs = self.len_rhs
        if n_rhs == 0:
            return False
        mass = mass_matrix.entries
        M_ode = mass[:n_rhs, :n_rhs]
        if is_sparse(M_ode):
            identity = scipy.sparse.identity(n_rhs, format="csr")
            return (M_ode - identity).nnz == 0
        else:
            return np.allclose(M_ode, np.eye(n_rhs))

    def _format_table_row(
        self,
        param_name: str,
        param_type: str,
        max_name_length: int,
        max_type_length: int,
    ) -> list[str]:
        """
        Format the parameter information in a formatted table

        Parameters
        ----------
        param_name : str
            The name of the parameter
        param_type : str
            The type of the parameter
        max_name_length : int
            The maximum length of the parameter in the dictionary
        max_type_length : int
            The maximum length of the parameter type in the dictionary
        """
        param_name_lines = [
            param_name[i : i + max_name_length]
            for i in range(0, len(param_name), max_name_length)
        ]
        param_type_lines = [
            param_type[i : i + max_type_length]
            for i in range(0, len(param_type), max_type_length)
        ]
        max_lines = max(len(param_name_lines), len(param_type_lines))

        return [
            f"│ {param_name_lines[i]:<{max_name_length}} │ {param_type_lines[i]:<{max_type_length}} │"
            for i in range(max_lines)
        ]

    def print_parameter_info(self, by_submodel: bool = False) -> None:
        """
        Print parameter information in a formatted table from a dictionary of parameters

        Parameters
        ----------
        by_submodel : bool, optional
            Whether to print the parameter info sub-model wise or not (default False)
        """

        if by_submodel:
            parameter_info = self.get_parameter_info(by_submodel=True)
            for submodel_name, submodel_vars in parameter_info.items():
                if not submodel_vars:
                    print(f"'{submodel_name}' submodel parameters: \nNo parameters\n")
                else:
                    print(f"'{submodel_name}' submodel parameters:")
                    (
                        max_param_name_length,
                        max_param_type_length,
                    ) = self._calculate_max_lengths(submodel_vars)

                    table = [
                        f"┌─{'─' * max_param_name_length}─┬─{'─' * max_param_type_length}─┐",
                        f"│ {'Parameter':<{max_param_name_length}} │ {'Type of parameter':<{max_param_type_length}} │",
                        f"├─{'─' * max_param_name_length}─┼─{'─' * max_param_type_length}─┤",
                    ]

                    for param, param_type in submodel_vars.values():
                        param_name = getattr(param, "name", str(param))
                        table.extend(
                            self._format_table_row(
                                param_name,
                                param_type,
                                max_param_name_length,
                                max_param_type_length,
                            )
                        )
                    table.extend(
                        [
                            f"└─{'─' * max_param_name_length}─┴─{'─' * max_param_type_length}─┘",
                        ]
                    )
                    table = "\n".join(table) + "\n"
                    table.encode("utf-8")
                    print(table)

        else:
            info = self.get_parameter_info()
            max_param_name_length, max_param_type_length = self._calculate_max_lengths(
                info
            )

            table = [
                f"┌─{'─' * max_param_name_length}─┬─{'─' * max_param_type_length}─┐",
                f"│ {'Parameter':<{max_param_name_length}} │ {'Type of parameter':<{max_param_type_length}} │",
                f"├─{'─' * max_param_name_length}─┼─{'─' * max_param_type_length}─┤",
            ]

            for param, param_type in info.values():
                param_name = getattr(param, "name", str(param))
                table.extend(
                    self._format_table_row(
                        param_name,
                        param_type,
                        max_param_name_length,
                        max_param_type_length,
                    )
                )

            table.extend(
                [
                    f"└─{'─' * max_param_name_length}─┴─{'─' * max_param_type_length}─┘",
                ]
            )

            table = "\n".join(table) + "\n"
            table.encode("utf-8")
            print(table)

    def _find_symbols(
        self,
        typ: type[_SymbolT] | tuple[type[_SymbolT], ...],
        fixed_input_parameters: AbstractSet[pybamm.Symbol] | None = None,
        include_geometry: bool = False,
        processed_variables: bool = False,
    ) -> list[_SymbolT]:
        """Find all the instances of `typ` in the model (and, optionally, in its
        default geometry or its processed variables)"""
        if fixed_input_parameters is None:
            fixed_input_parameters = self.fixed_input_parameters
        all_items = chain(
            self.rhs.keys(),
            self.rhs.values(),
            self.algebraic.keys(),
            self.algebraic.values(),
            self.initial_conditions.keys(),
            self.initial_conditions.values(),
            self.boundary_conditions.keys(),
            (x[side][0] for x in self.boundary_conditions.values() for side in x),
            self.variables.values(),
            # A variable removed from rhs keeps its initial condition's inputs here
            self._variables_processed.values() if processed_variables else (),
            fixed_input_parameters,
            (event.expression for event in self.events),
        )
        if self.is_discretised and self.y_slices is None:
            # Loaded models retain the concatenated equations and processed outputs only.
            all_items = chain(
                all_items,
                (
                    self.concatenated_rhs,
                    self.concatenated_algebraic,
                    self.concatenated_initial_conditions,
                ),
                self._variables_processed.values(),
            )
        if include_geometry:
            all_items = chain(
                all_items, pybamm.Geometry(self.default_geometry).parameters
            )
        symbols = pybamm.SymbolUnpacker(typ).unpack_list_of_symbols(all_items)
        return list(symbols)

    def _find_symbols_by_submodel(
        self,
        typ: type[_SymbolT] | tuple[type[_SymbolT], ...],
        submodel: str,
        fixed_input_parameters: AbstractSet[pybamm.Symbol] | None = None,
    ) -> list[_SymbolT]:
        """Find all the instances of `typ` in the submodel"""
        if fixed_input_parameters is None:
            fixed_input_parameters = self.submodels[submodel].fixed_input_parameters
        all_items = chain(
            self.submodels[submodel].rhs.keys(),
            self.submodels[submodel].rhs.values(),
            self.submodels[submodel].algebraic.keys(),
            self.submodels[submodel].algebraic.values(),
            self.submodels[submodel].initial_conditions.keys(),
            self.submodels[submodel].initial_conditions.values(),
            self.submodels[submodel].boundary_conditions.keys(),
            (
                x[side][0]
                for x in self.submodels[submodel].boundary_conditions.values()
                for side in x
            ),
            self._variables_by_submodel[submodel].values(),
            fixed_input_parameters,
            (event.expression for event in self.submodels[submodel].events),
        )
        symbols = pybamm.SymbolUnpacker(typ).unpack_list_of_symbols(all_items)
        return list(symbols)

    def scale_and_reference(
        self, var: pybamm.Symbol
    ) -> tuple[pybamm.Symbol, pybamm.Symbol]:
        """
        The scale and reference of a state variable, discretised if the model is.

        Parameters
        ----------
        var : :class:`pybamm.Variable` or :class:`pybamm.ConcatenationVariable`
            The state variable.

        Returns
        -------
        tuple of :class:`pybamm.Symbol`
            The scale and the reference.
        """
        return self.state_scales.get(var, (var.scale, var.reference))

    def new_copy(self) -> Self:
        """
        Creates a copy of the model, explicitly copying all the mutable attributes
        to avoid issues with shared objects.
        """
        new_model = copy.copy(self)
        new_model.calculate_sensitivities = self.calculate_sensitivities.copy()
        new_model._rhs = self.rhs.copy()
        new_model._algebraic = self.algebraic.copy()
        new_model._initial_conditions = self.initial_conditions.copy()
        new_model._boundary_conditions = self.boundary_conditions.copy()
        new_model._variables = self.variables.copy()
        new_model._variables_processed = self._variables_processed.copy()
        new_model._events = self.events.copy()
        if self._observer_cache is not None:
            new_model._observer_cache = self._observer_cache.copy()
        new_model._symbol_processor = self.symbol_processor.copy()
        new_model._solution_observable = self._solution_observable
        new_model.switching_control_variables = self.switching_control_variables.copy()
        return new_model

    def update(self, *submodels: BaseSubModel) -> None:
        """
        Update model to add new physics from submodels

        Parameters
        ----------
        submodel : iterable of :class:`pybamm.BaseModel`
            The submodels from which to create new model
        """
        for submodel in submodels:
            # check and then update dicts
            self.check_and_combine_dict(self._rhs, submodel.rhs)
            self.check_and_combine_dict(self._algebraic, submodel.algebraic)
            self.check_and_combine_dict(
                self._initial_conditions, submodel.initial_conditions
            )
            self.check_and_combine_dict(
                self._boundary_conditions, submodel.boundary_conditions
            )
            self.variables.update(submodel.variables)  # keys are strings so no check
            self._events += submodel.events

    def build_fundamental(self) -> None:
        # Get the fundamental variables
        self._variables_by_submodel = {submodel: {} for submodel in self.submodels}
        for submodel_name, submodel in self.submodels.items():
            pybamm.logger.debug(
                f"Getting fundamental variables for {submodel_name} submodel ({self.name})"
            )
            submodel_fundamental_variables = submodel.get_fundamental_variables()
            self._variables_by_submodel[submodel_name].update(
                submodel_fundamental_variables
            )
            self.variables.update(submodel_fundamental_variables)

        self._built_fundamental = True

    def build_coupled_variables(self) -> None:
        # Note: pybamm will try to get the coupled variables for the submodels in the
        # order they are set by the user. If this fails for a particular submodel,
        # return to it later and try again. If setting coupled variables fails and
        # there are no more submodels to try, raise an error.
        submodels = list(self.submodels.keys())
        count = 0
        # For this part the FuzzyDict of variables is briefly converted back into a
        # normal dictionary for speed with KeyErrors
        self._variables = dict(self._variables)
        while len(submodels) > 0:
            count += 1
            for submodel_name, submodel in self.submodels.items():
                if submodel_name in submodels:
                    pybamm.logger.debug(
                        f"Getting coupled variables for {submodel_name} submodel ({self.name})"
                    )
                    try:
                        model_var_copy = self.variables.copy()
                        updated_variables = submodel.get_coupled_variables(
                            self.variables
                        )
                        self._variables_by_submodel[submodel_name].update(
                            {
                                key: updated_variables[key]
                                for key in updated_variables
                                if key not in model_var_copy
                            }
                        )
                        self.variables.update(updated_variables)
                        submodels.remove(submodel_name)
                    except KeyError as key:
                        if len(submodels) == 1 or count == 100:
                            # no more submodels to try
                            raise pybamm.ModelError(
                                f"Missing variable for submodel '{submodel_name}': {key}.\n"
                                + "Check the selected "
                                "submodels provide all of the required variables."
                            ) from key
                        else:
                            # try setting coupled variables on next loop through
                            pybamm.logger.debug(
                                f"Can't find {key}, trying other submodels first"
                            )
        # Convert variables back into FuzzyDict
        self.variables = pybamm.FuzzyDict(self._variables)

    def build_model_equations(self) -> None:
        # Set model equations
        for submodel_name, submodel in self.submodels.items():
            pybamm.logger.verbose(
                f"Setting rhs for {submodel_name} submodel ({self.name})"
            )

            submodel.set_rhs(self.variables)
            pybamm.logger.verbose(
                f"Setting algebraic for {submodel_name} submodel ({self.name})"
            )

            submodel.set_algebraic(self.variables)
            pybamm.logger.verbose(
                f"Setting boundary conditions for {submodel_name} submodel ({self.name})"
            )

            submodel.set_boundary_conditions(self.variables)
            pybamm.logger.verbose(
                f"Setting initial conditions for {submodel_name} submodel ({self.name})"
            )
            submodel.set_initial_conditions(self.variables)
            submodel.add_events_from(self.variables)
            pybamm.logger.verbose(f"Updating {submodel_name} submodel ({self.name})")
            self.update(submodel)
            self.check_no_repeated_keys()

    def build_model(self) -> None:
        self._build_model()
        self._built = True
        pybamm.logger.info(f"Finish building {self.name}")

    def _build_model(self) -> None:
        # Check if already built
        if self._built:
            raise pybamm.ModelError(
                """Model already built. If you are adding a new submodel, try using
                `model.update` instead."""
            )

        pybamm.logger.info(f"Start building {self.name}")

        if self._built_fundamental is False:
            self.build_fundamental()

        self.build_coupled_variables()

        self.build_model_equations()

    @overload
    def set_initial_conditions_from(
        self,
        solution: pybamm.Solution | dict[str, Any],
        inputs: dict[str, Any] | None = None,
        inplace: bool = True,
        return_type: Literal["model"] = "model",
        mesh: pybamm.Mesh | None = None,
    ) -> Self: ...

    @overload
    def set_initial_conditions_from(
        self,
        solution: pybamm.Solution | dict[str, Any],
        inputs: dict[str, Any] | None = None,
        inplace: bool = True,
        *,
        return_type: Literal["ics"],
        mesh: pybamm.Mesh | None = None,
    ) -> tuple[InitialConditions, pybamm.Symbol | None]: ...

    @overload
    def set_initial_conditions_from(
        self,
        solution: pybamm.Solution | dict[str, Any],
        inputs: dict[str, Any] | None,
        inplace: bool,
        return_type: Literal["ics"],
        /,
        mesh: pybamm.Mesh | None = None,
    ) -> tuple[InitialConditions, pybamm.Symbol | None]: ...

    def set_initial_conditions_from(
        self,
        solution: pybamm.Solution | dict[str, Any],
        inputs: dict[str, Any] | None = None,
        inplace: bool = True,
        return_type: str = "model",
        mesh: pybamm.Mesh | None = None,
    ) -> Self | tuple[InitialConditions, pybamm.Symbol | None]:
        """
        Update initial conditions with the final states from a Solution object or from
        a dictionary.
        This assumes that, for each variable in self.initial_conditions, there is a
        corresponding variable in the solution with the same name and size.

        Parameters
        ----------
        solution : :class:`pybamm.Solution`, or dict
            The solution to use to initialize the model
        inputs : dict
            The dictionary of model input parameters.
        inplace : bool, optional
            Whether to modify the model inplace or create a new model (default True)
        return_type : str, optional
            Whether to return the model (default) or initial conditions ("ics")
        mesh : :class:`pybamm.Mesh`, optional
            The mesh to use to initialize the model

        Raises
        ------
        :class:`pybamm.ModelError`
            If ``return_type`` is neither "model" nor "ics", or a discretised
            model has no variable slices.
        """
        initial_conditions: InitialConditions = {}
        is_dict_input = isinstance(solution, dict)
        if isinstance(solution, pybamm.Solution):
            solution = solution.last_state

        def _find_matching_variable(
            var: pybamm.Symbol, solution_model: BaseModel
        ) -> tuple[pybamm.Symbol, slice] | None:
            y_slices = solution_model.y_slices
            if not solution_model.is_discretised or y_slices is None:
                return None
            var_id = var.id
            for sol_var, sol_slices in y_slices.items():
                if sol_var.id == var_id:
                    return sol_var, sol_slices[0]
            return None

        def _extract_from_y_slices(
            solution_var: pybamm.Symbol,
            solution_y_slice: slice,
            solution_model: BaseModel,
            solution: pybamm.Solution,
        ) -> npt.NDArray[np.float64] | None:
            y = np.asarray(solution.all_ys[-1])
            y_last = y[:, -1] if y.ndim > 1 else y

            # Validate slice bounds
            slice_stop = (
                solution_y_slice.stop
                if solution_y_slice.stop is not None
                else len(y_last)
            )
            slice_start = (
                solution_y_slice.start if solution_y_slice.start is not None else 0
            )
            if slice_start < 0 or slice_stop > len(y_last):
                return None

            # Extract scaled state vector values
            y_scaled = np.array(y_last[solution_y_slice])

            # Convert from scaled state vector to physical values
            # physical = reference + scale * y_scaled
            scale, reference = solution_model.scale_and_reference(solution_var)
            try:
                solution_scale = np.asarray(scale.evaluate()).reshape(-1)
                solution_reference = np.asarray(reference.evaluate()).reshape(-1)
                return solution_reference + solution_scale * y_scaled
            except (TypeError, ValueError, AttributeError):
                # Fall back to dict lookup
                return None

        def _extract_final_time_step(
            var_data: Any,
        ) -> npt.NDArray[np.float64]:
            # Raw data from a user's dict of final states
            var_data = np.array(var_data)
            if var_data.ndim == 0:
                return var_data
            elif var_data.ndim == 1:
                return np.array(var_data[-1:])
            elif var_data.ndim == 2:
                return np.array(var_data[:, -1])
            elif var_data.ndim == 3:
                return var_data[:, :, -1].flatten(order="F")
            elif var_data.ndim == 4:
                return var_data[:, :, :, -1].flatten(order="F")
            else:
                raise NotImplementedError("Variable must be 0D, 1D, 2D, 3D, or 4D")

        def get_final_state_eval(
            final_state: Any,
        ) -> npt.NDArray[np.float64]:
            # A ProcessedVariable from a Solution, or raw data from a dict
            # If it's a ProcessedVariable, extract .data first
            if isinstance(solution, pybamm.Solution) and hasattr(final_state, "data"):
                final_state = final_state.data

            final_state = np.array(final_state)

            # Extract final state from time series
            if final_state.ndim == 0:
                return np.array([final_state])
            elif final_state.ndim == 1:
                # 1D arrays are already final state (from y_slices or processed from dict)
                return np.array(final_state)
            elif final_state.ndim == 2:
                return np.array(final_state[:, -1])
            elif final_state.ndim == 3:
                return final_state[:, :, -1].flatten(order="F")
            elif final_state.ndim == 4:
                return final_state[:, :, :, -1].flatten(order="F")
            else:
                raise NotImplementedError("Variable must be 0D, 1D, 2D, 3D, or 4D")

        def get_variable_state(var: pybamm.Symbol) -> Any:
            var_name = var.name

            # Try y_slices for discretised models
            y_slices = self.y_slices
            if (
                self.is_discretised
                and y_slices is not None
                and var in y_slices
                and isinstance(solution, pybamm.Solution)
                and len(solution.all_models) > 0
            ):
                try:
                    solution_model = solution.all_models[-1]
                    match = _find_matching_variable(var, solution_model)
                    if match is not None:
                        final_state = _extract_from_y_slices(
                            *match, solution_model, solution
                        )
                        if final_state is not None:
                            return final_state
                except (KeyError, AttributeError, IndexError, TypeError):
                    pass

            # Fall back to solution[var_name] lookup
            try:
                var_data = solution[var_name]
                # For dict inputs, extract final time step here
                if is_dict_input:
                    return _extract_final_time_step(var_data)
                else:
                    return var_data
            except KeyError as e:
                raise pybamm.ModelError(
                    "To update a model from a solution, each variable in "
                    "model.initial_conditions must appear in the solution with "
                    "the same key as the variable name. In the solution provided, "
                    f"'{e.args[0]}' was not found."
                ) from e

        for var in self.initial_conditions:
            if isinstance(var, (pybamm.Variable, pybamm.Concatenation)):
                try:
                    final_state = get_variable_state(var)
                    final_state_eval = get_final_state_eval(final_state)
                except pybamm.ModelError:
                    if isinstance(var, pybamm.Concatenation):
                        children = []
                        for child in var.orphans:
                            final_state = get_variable_state(child)
                            final_state_eval = get_final_state_eval(final_state)
                            children.append(final_state_eval)
                        final_state_eval = np.concatenate(children)
                    else:
                        raise
            else:
                raise NotImplementedError(
                    "Variable must have type 'Variable' or 'Concatenation'"
                )

            # If the model is already discretised, then the initial conditions must
            # be scaled and offset (otherwise, this is done when the model is
            # discretised)
            if self.is_discretised:
                scale, reference = self.scale_and_reference(var)
            else:
                scale, reference = pybamm.Scalar(1), pybamm.Scalar(0)
            scale_value = np.asarray(scale.evaluate(inputs=inputs))
            if scale_value.size > 1:
                scale_value = pybamm.Vector(scale_value)
            else:
                scale_value = scale_value.item()
            initial_conditions[var] = (
                pybamm.Vector(final_state_eval) - reference
            ) / scale_value

        # Also update the concatenated initial conditions if the model is already
        # discretised
        if self.is_discretised:
            y_slices = self.y_slices
            if y_slices is None:
                raise pybamm.ModelError(
                    "A discretised model must define y_slices to update its initial conditions."
                )
            slices: list[slice] = []
            for symbol in self.initial_conditions:
                if isinstance(symbol, pybamm.Concatenation):
                    # must append the slice for the whole concatenation, so that
                    # equations get sorted correctly
                    slices.append(
                        slice(
                            y_slices[symbol.children[0]][0].start,
                            y_slices[symbol.children[-1]][0].stop,
                        )
                    )
                else:
                    slices.append(y_slices[symbol][0])
            equations = list(initial_conditions.values())
            # sort equations according to slices
            sorted_equations = [
                eq for _, eq in sorted(zip(slices, equations, strict=False))
            ]
            concatenated_initial_conditions: pybamm.Symbol | None = (
                pybamm.NumpyConcatenation(*sorted_equations)
            )
        else:
            concatenated_initial_conditions = None

        if return_type == "model":
            if inplace is True:
                model = self
            else:
                model = self.new_copy()

            model.initial_conditions = initial_conditions
            model.concatenated_initial_conditions = concatenated_initial_conditions
            return model
        elif return_type == "ics":
            return initial_conditions, concatenated_initial_conditions
        raise pybamm.ModelError(
            f"return_type must be 'model' or 'ics', not '{return_type}'"
        )

    def build_initial_state_mapper(self, from_model: BaseModel) -> pybamm.Symbol:
        """
        Build a mapper that maps a final state vector from a discretised model to
        this model's discretised initial conditions.

        Parameters
        ----------
        from_model : :class:`pybamm.BaseModel`
            The discretised model that provides the final state vector.
        """
        if not self.is_discretised or not from_model.is_discretised:
            raise pybamm.ModelError(
                "Both models must be discretised to build an initial state mapper."
            )
        y_slices = self.y_slices
        from_y_slices = from_model.y_slices
        if y_slices is None or from_y_slices is None:
            raise pybamm.ModelError(
                "Both models must define y_slices to build an initial state mapper."
            )

        entries: list[
            tuple[slice, pybamm.Symbol, tuple[pybamm.Symbol, slice] | None]
        ] = []
        for var in self.initial_conditions:
            if var in y_slices:
                target_slice = y_slices[var][0]
            elif isinstance(var, pybamm.Concatenation):
                # Fallback for concatenations that don't have an explicit key in y_slices
                target_slice = slice(
                    y_slices[var.children[0]][0].start,
                    y_slices[var.children[-1]][0].stop,
                )
            else:
                raise pybamm.ModelError(
                    "Could not find a y-slice for an initial condition variable."
                )

            source: tuple[pybamm.Symbol, slice] | None = None
            if var in from_y_slices:
                from_slice = from_y_slices[var][0]
                target_len = target_slice.stop - target_slice.start
                from_len = from_slice.stop - from_slice.start
                if from_len != target_len:
                    raise pybamm.ModelError(
                        "Mapped variable slice length mismatch between models: "
                        f"'{var.name}' has source length {from_len} and target length {target_len}."
                    )
                source = (var, from_slice)

            entries.append((target_slice, var, source))
        # sort entries according to target slices
        entries.sort(key=lambda x: x[0].start)

        # create a pybamm expression tree that maps from the final state vector of the from_model to the initial conditions of this model
        equations: list[pybamm.Symbol] = []
        for _target_slice, target_var, source in entries:
            if source is None:
                # If the variable is not a state variable of the previous model,
                # query it by name. See #5449 for more details
                try:
                    physical = from_model.get_processed_variable(target_var.name)
                except KeyError as e:
                    raise pybamm.ModelError(
                        f"Cannot build initial state mapper: variable "
                        f"'{target_var.name}' is not a state in the previous "
                        f"model and has no matching named variable to reuse."
                    ) from e
            else:
                from_var, from_slice = source
                from_scale, from_reference = from_model.scale_and_reference(from_var)
                physical = from_reference + from_scale * pybamm.StateVector(from_slice)

            scale, reference = self.scale_and_reference(target_var)
            mapped = (physical - reference) / scale
            equations.append(mapped)

        mapper = pybamm.NumpyConcatenation(*equations)

        return mapper

    def check_and_combine_dict(
        self, dict1: dict[_KeyT, _ValueT], dict2: dict[_KeyT, _ValueT]
    ) -> None:
        # check that the key ids are distinct
        ids1 = set(dict1.keys())
        ids2 = set(dict2.keys())
        if len(ids1.intersection(ids2)) != 0:
            variables = ids1.intersection(ids2)
            raise pybamm.ModelError(
                f"Submodel incompatible: duplicate variables '{variables}'"
            )
        dict1.update(dict2)

    def check_well_posedness(self, post_discretisation: bool = False) -> None:
        """
        Check that the model is well-posed by executing the following tests:
        - Model is not over- or underdetermined, by comparing keys and equations in rhs
        and algebraic. Overdetermined if more equations than variables, underdetermined
        if more variables than equations.
        - There is an initial condition in self.initial_conditions for each
        variable/equation pair in self.rhs
        - There are appropriate boundary conditions in self.boundary_conditions for each
        variable/equation pair in self.rhs and self.algebraic

        Parameters
        ----------
        post_discretisation : boolean
            A flag indicating tests to be skipped after discretisation
        """
        self.check_for_time_derivatives()
        self.check_well_determined(post_discretisation)
        self.check_algebraic_equations(post_discretisation)
        self.check_ics_bcs()
        self.check_no_repeated_keys()
        # Can't check variables after discretising, since Variable objects get replaced
        # by StateVector objects
        # Checking variables is slow, so only do it in debug mode
        if pybamm.settings.debug_mode is True and post_discretisation is False:
            self.check_variables()

    def check_for_time_derivatives(self) -> None:
        # Check that no variable time derivatives exist in the rhs equations
        for key, eq in self.rhs.items():
            for node in eq.pre_order(unique=True):
                if isinstance(node, pybamm.VariableDot):
                    raise pybamm.ModelError(
                        "time derivative of variable found "
                        f"({node}) in rhs equation {key}"
                    )
                if isinstance(node, pybamm.StateVectorDot):
                    raise pybamm.ModelError(
                        "time derivative of state vector found "
                        f"({node}) in rhs equation {key}"
                    )

        # Check that no variable time derivatives exist in the algebraic equations
        for key, eq in self.algebraic.items():
            for node in eq.pre_order(unique=True):
                if isinstance(node, pybamm.VariableDot):
                    raise pybamm.ModelError(
                        f"time derivative of variable found ({node}) in algebraic"
                        f"equation {key}"
                    )
                if isinstance(node, pybamm.StateVectorDot):
                    raise pybamm.ModelError(
                        f"time derivative of state vector found ({node}) in algebraic"
                        f"equation {key}"
                    )

    def check_well_determined(self, post_discretisation: bool) -> None:
        """Check that the model is not under- or over-determined."""
        # Equations (differential and algebraic)
        # Get all the variables from differential and algebraic equations
        all_vars_in_rhs_keys = set()
        all_vars_in_algebraic_keys = set()
        all_vars_in_eqns = set()
        # Get all variables ids from rhs and algebraic keys and equations, and
        # from boundary conditions
        # For equations we look through the whole expression tree.
        # "Variables" can be Concatenations so we also have to look in the whole
        # expression tree
        unpacker = pybamm.SymbolUnpacker((pybamm.Variable, pybamm.VariableDot))

        for var, eqn in self.rhs.items():
            # Find all variables and variabledot objects
            vars_in_rhs_keys = unpacker.unpack_symbol(var)
            vars_in_eqns = unpacker.unpack_symbol(eqn)

            # Look only for Variable (not VariableDot) in rhs keys
            all_vars_in_rhs_keys.update(
                [var for var in vars_in_rhs_keys if isinstance(var, pybamm.Variable)]
            )
            all_vars_in_eqns.update(vars_in_eqns)
        for var, eqn in self.algebraic.items():
            # Find all variables and variabledot objects
            vars_in_algebraic_keys = unpacker.unpack_symbol(var)
            vars_in_eqns = unpacker.unpack_symbol(eqn)

            # Store ids only
            # Look only for Variable (not VariableDot) in algebraic keys
            all_vars_in_algebraic_keys.update(
                [
                    var
                    for var in vars_in_algebraic_keys
                    if isinstance(var, pybamm.Variable)
                ]
            )
            all_vars_in_eqns.update(vars_in_eqns)
        for side_eqn in self.boundary_conditions.values():
            for eqn, _ in side_eqn.values():
                vars_in_eqns = unpacker.unpack_symbol(eqn)
                all_vars_in_eqns.update(vars_in_eqns)

        # If any keys are repeated between rhs and algebraic then the model is
        # overdetermined
        if not set(all_vars_in_rhs_keys).isdisjoint(all_vars_in_algebraic_keys):
            raise pybamm.ModelError("model is overdetermined (repeated keys)")
        # If any algebraic keys don't appear in the eqns (or bcs) then the model is
        # overdetermined (but rhs keys can be absent from the eqns, e.g. dcdt = -1 is
        # fine)
        # Skip this step after discretisation, as any variables in the equations will
        # have been discretised to slices but keys will still be variables
        extra_algebraic_keys = all_vars_in_algebraic_keys.difference(all_vars_in_eqns)
        if extra_algebraic_keys and not post_discretisation:
            raise pybamm.ModelError("model is overdetermined (extra algebraic keys)")
        # If any variables in the equations don't appear in the keys then the model is
        # underdetermined
        all_vars_in_keys = all_vars_in_rhs_keys.union(all_vars_in_algebraic_keys)
        extra_variables_in_equations = all_vars_in_eqns.difference(all_vars_in_keys)

        if extra_variables_in_equations:
            raise pybamm.ModelError("model is underdetermined (too many variables)")

    def check_algebraic_equations(self, post_discretisation: bool) -> None:
        """
        Check that the algebraic equations are well-posed. After discretisation,
        there must be at least one StateVector in each algebraic equation.
        """
        if post_discretisation:
            # Check that each algebraic equation contains some StateVector
            for eqn in self.algebraic.values():
                if not eqn.has_symbol_of_classes(pybamm.StateVector):
                    raise pybamm.ModelError(
                        "each algebraic equation must contain at least one StateVector"
                    )
        else:
            # We do not perfom any checks before discretisation (most problematic
            # cases should be caught by `check_well_determined`)
            pass

    def check_ics_bcs(self) -> None:
        """Check that the initial and boundary conditions are well-posed."""
        # Initial conditions
        for var in self.rhs:
            if var not in self.initial_conditions:
                raise pybamm.ModelError(
                    f"no initial condition given for variable '{var}'"
                )

    def variables_matching_keys(self) -> dict[str, pybamm.Symbol]:
        """
        Variable expressions at the same processing stage as the equation keys.

        Before parameters are set this is ``variables``. Afterwards the rhs and
        algebraic keys are processed symbols, so only the processed variables are
        comparable to them by identity; variables not yet processed (delayed
        processing) are omitted.
        """
        if self.is_parameterised or self._variables_processed:
            return dict(self._variables_processed)
        return dict(self._variables)

    def check_variables(self) -> None:
        # Create list of all Variable nodes that appear in the model's list of variables
        unpacker = pybamm.SymbolUnpacker(pybamm.Variable)
        all_vars = unpacker.unpack_list_of_symbols(
            self.variables_matching_keys().values()
        )

        # Every Variable appearing in the variables must be a key (or a child of a
        # concatenation key) of rhs or algebraic, compared by symbol identity
        keyed_vars = set()
        for var in chain(self.rhs, self.algebraic):
            if isinstance(var, pybamm.Variable):
                keyed_vars.add(var)
            # Key can be a concatenation
            elif isinstance(var, pybamm.Concatenation):
                keyed_vars.update(
                    child
                    for child in var.children
                    if isinstance(child, pybamm.Variable)
                )

        for var in all_vars:
            if var not in keyed_vars:
                raise pybamm.ModelError(
                    f"No key set for variable '{var}'. Make sure it is included in either "
                    "model.rhs or model.algebraic, in an unmodified form "
                    "(e.g. not Broadcasted)"
                )

    def check_no_repeated_keys(self) -> None:
        """Check that no equation keys are repeated."""
        rhs_keys = set(self.rhs.keys())
        alg_keys = set(self.algebraic.keys())

        if not rhs_keys.isdisjoint(alg_keys):
            raise pybamm.ModelError(
                f"Multiple equations specified for variables {rhs_keys.intersection(alg_keys)}"
            )

    def info(self, symbol_name: str) -> None:
        """
        Provides helpful summary information for a symbol.

        Parameters
        ----------
        symbol_name : str
        """
        # Should we deprecate this? Not really sure how it's used?

        div = "-----------------------------------------"
        symbol = find_symbol_in_model(self, symbol_name)

        if symbol is None:
            return

        print(div)
        print(symbol_name, "\n")
        print(type(symbol))

        if isinstance(symbol, pybamm.FunctionParameter):
            print()
            print("Inputs:")
            symbol.print_input_names()

        print(div)

    def check_discretised_or_discretise_inplace_if_0D(self) -> None:
        """
        Discretise model if it isn't already discretised
        This only works with purely 0D models, as otherwise the mesh and spatial
        method should be specified by the user
        """
        if self.is_discretised is False:
            try:
                disc = pybamm.Discretisation()
                disc.process_model(self)
            except pybamm.DiscretisationError as e:
                raise pybamm.DiscretisationError(
                    "Cannot automatically discretise model, model should be "
                    f"discretised before exporting casadi functions ({e})"
                ) from e

    def export_casadi_objects(
        self,
        variable_names: list[str],
        input_parameter_order: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Export the constituent parts of the model (rhs, algebraic, initial conditions,
        etc) as casadi objects.

        Parameters
        ----------
        variable_names : list
            Variables to be exported alongside the model structure
        input_parameter_order : list, optional
            Order in which the input parameters should be stacked.
            If input_parameter_order=None and len(self.input_parameters) > 1, a
            ValueError is raised (this helps to avoid accidentally using the wrong
            order)

        Returns
        -------
        casadi_dict : dict
            Dictionary of {str: casadi object} pairs representing the model in casadi
            format
        """
        self.check_discretised_or_discretise_inplace_if_0D()

        # Create casadi functions for the model
        t_casadi = casadi.MX.sym("t")
        y_diff = casadi.MX.sym("y_diff", self.concatenated_rhs.size)
        y_alg = casadi.MX.sym("y_alg", self.concatenated_algebraic.size)
        y_casadi = casadi.vertcat(y_diff, y_alg)

        # Read inputs
        inputs_wrong_order: dict[str, casadi.MX] = {}
        for input_param in self.input_parameters:
            name = input_param.name
            inputs_wrong_order[name] = casadi.MX.sym(name, input_param._expected_size)
        # Sort according to input_parameter_order
        if input_parameter_order is None:
            if len(inputs_wrong_order) > 1:
                raise ValueError(
                    "input_parameter_order must be specified if there is more than one "
                    "input parameter"
                )
            inputs = inputs_wrong_order
        else:
            inputs = {name: inputs_wrong_order[name] for name in input_parameter_order}
        # Set up inputs
        inputs_stacked = casadi.vertcat(*[p for p in inputs.values()])

        # Shared cache so that subgraph nodes (state vectors, time, inputs) that
        # appear in multiple expressions are only converted once.
        casadi_cache: dict[pybamm.Symbol, casadi.MX] = {}

        # Convert initial conditions to casadi form
        y0 = self.concatenated_initial_conditions.to_casadi(
            t_casadi, y_casadi, inputs=inputs, casadi_symbols=casadi_cache
        )
        x0 = y0[: self.concatenated_rhs.size]
        z0 = y0[self.concatenated_rhs.size :]

        # Convert rhs and algebraic to casadi form and calculate jacobians
        rhs = self.concatenated_rhs.to_casadi(
            t_casadi, y_casadi, inputs=inputs, casadi_symbols=casadi_cache
        )
        jac_rhs = casadi.jacobian(rhs, y_casadi)
        algebraic = self.concatenated_algebraic.to_casadi(
            t_casadi, y_casadi, inputs=inputs, casadi_symbols=casadi_cache
        )
        jac_algebraic = casadi.jacobian(algebraic, y_casadi)

        # For specified variables, convert to casadi
        variables: OrderedDict[str, casadi.MX] = OrderedDict()
        for name in variable_names:
            var = self.get_processed_variable(name)
            variables[name] = var.to_casadi(
                t_casadi, y_casadi, inputs=inputs, casadi_symbols=casadi_cache
            )

        casadi_dict = {
            "t": t_casadi,
            "x": y_diff,
            "z": y_alg,
            "inputs": inputs_stacked,
            "rhs": rhs,
            "algebraic": algebraic,
            "jac_rhs": jac_rhs,
            "jac_algebraic": jac_algebraic,
            "variables": variables,
            "x0": x0,
            "z0": z0,
        }

        return casadi_dict

    def generate(
        self,
        filename: str,
        variable_names: list[str],
        input_parameter_order: list[str] | None = None,
        cg_options: dict[str, Any] | None = None,
    ) -> None:
        """
        Generate the model in C, using CasADi.

        Parameters
        ----------
        filename : str
            Name of the file to which to save the code
        variable_names : list
            Variables to be exported alongside the model structure
        input_parameter_order : list, optional
            Order in which the input parameters should be stacked.
            If input_parameter_order=None and len(self.input_parameters) > 1, a
            ValueError is raised (this helps to avoid accidentally using the wrong
            order)
        cg_options : dict
            Options to pass to the code generator.
            See https://web.casadi.org/docs/#generating-c-code
        """
        model = self.export_casadi_objects(variable_names, input_parameter_order)

        # Read the exported objects
        t, x, z, p = model["t"], model["x"], model["z"], model["inputs"]
        x0, z0 = model["x0"], model["z0"]
        rhs, alg = model["rhs"], model["algebraic"]
        variables = model["variables"]
        jac_rhs, jac_alg = model["jac_rhs"], model["jac_algebraic"]

        # Create functions
        rhs_fn = casadi.Function("rhs_", [t, x, z, p], [rhs])
        alg_fn = casadi.Function("alg_", [t, x, z, p], [alg])
        jac_rhs_fn = casadi.Function("jac_rhs", [t, x, z, p], [jac_rhs])
        jac_alg_fn = casadi.Function("jac_alg", [t, x, z, p], [jac_alg])
        # Call these functions to initialize initial conditions
        # (initial conditions are not yet consistent at this stage)
        x0_fn = casadi.Function("x0", [p], [x0])
        z0_fn = casadi.Function("z0", [p], [z0])
        # Variables
        variables_stacked = casadi.vertcat(*variables.values())
        variables_fn = casadi.Function("variables", [t, x, z, p], [variables_stacked])

        # Write C files
        cg_options = cg_options or {}
        C = casadi.CodeGenerator(filename, cg_options)
        C.add(rhs_fn)
        C.add(alg_fn)
        C.add(jac_rhs_fn)
        C.add(jac_alg_fn)
        C.add(x0_fn)
        C.add(z0_fn)
        C.add(variables_fn)
        C.generate()

    def latexify(
        self,
        filename: str | None = None,
        newline: bool = True,
        output_variables: Sequence[str] | None = None,
    ) -> SympyExpression | list[SympyExpression] | None:
        """
        Converts all model equations in latex.

        Parameters
        ----------
        filename: str (optional)
            Accepted file formats - any image format, pdf and tex
            Default is None, When None returns all model equations in latex
            If not None, returns all model equations in given file format.

        newline: bool (optional)
            Default is True, If True, returns every equation in a new line.
            If False, returns the list of all the equations.

        Load model
        >>> model = pybamm.lithium_ion.SPM()

        This will returns all model equations in png
        >>> model.latexify("equations.png") # doctest: +SKIP

        This will return all the model equations in latex
        >>> model.latexify() # doctest: +SKIP

        This will return the list of all the model equations
        >>> model.latexify(newline=False) # doctest: +SKIP

        This will return first five model equations
        >>> model.latexify(newline=False)[1:5] # doctest: +SKIP
        """
        from pybamm.expression_tree.operations.latexify import Latexify

        return Latexify(self, filename, newline).latexify(
            output_variables=output_variables
        )

    def process_symbol(self, symbol: pybamm.Symbol) -> pybamm.Symbol:
        if not self.can_process_symbols:
            raise ValueError(
                "Cannot use `process_symbol`. This may be because the model has been "
                "re-processed with `ParameterValues.process_model`, or the "
                "`parameter_values` or `discretisation` in `model.symbol_processor` "
                "have been reset."
            )
        symbol = pybamm.convert_to_symbol(symbol)
        return self.symbol_processor(name=str(symbol.id), symbol=symbol)

    def save_model(
        self,
        filename: str | None = None,
        mesh: pybamm.Mesh | None = None,
        variables: object | None = None,
    ) -> None:
        """
        Write out a discretised model to a JSON file

        Parameters
        ----------
        filename: str, optional
            The desired name of the JSON file. If no name is provided, one will be
            created based on the model name, and the current datetime.
        mesh: :class:`pybamm.Mesh`, optional
            The mesh the model was discretised on, needed to plot the loaded model.
        variables: optional
            Deprecated and ignored: processed variables are always saved.
        """
        if variables is not None:
            pybamm.expression_tree.operations.serialise.warn_save_model_variables()
        Serialise().save_model(self, filename=filename, mesh=mesh)

    def to_json(
        self, filename: str | Path | None = None, compress: bool = False
    ) -> dict[str, Any]:
        """
        Convert the model to a JSON-serialisable dictionary (raw format).

        Optionally saves to a file. Works for custom (non-discretised) models
        that are subclasses of BaseModel. Use :meth:`save_model` for discretised
        models. For a wrapped config format (``type`` + ``model``), use
        :meth:`to_config` instead.

        Parameters
        ----------
        filename : str or pathlib.Path, optional
            The filename to save the JSON file to. If not provided, the
            dictionary is not saved. Must end with ``.json`` if provided.
        compress : bool, optional
            If True, the model data will be compressed (zlib + base64) in the
            returned dict and in the file if filename is set. Default is False.

        Returns
        -------
        dict
            The JSON-serialisable dictionary (optionally compressed).

        Examples
        --------
        >>> model = pybamm.lithium_ion.SPM()
        >>> param_dict = model.to_json()  # Get dictionary only
        >>> isinstance(param_dict, dict)
        True
        >>> model.to_json("model.json")  # Save and return dict
        {'schema_version': '2.0', ...}
        """
        model_json = Serialise.serialise_custom_model(self, compress=compress)
        if filename is not None:
            self._write_json_to_file(model_json, filename, label="model JSON")
        return model_json

    @staticmethod
    def _write_json_to_file(
        data: dict[str, Any], filename: str | Path, label: str
    ) -> None:
        """Write *data* to *filename* as JSON, raising clear errors on failure."""
        filename = Path(filename)
        if not filename.name.endswith(".json"):
            raise ValueError(f"Filename '{filename}' must end with '.json' extension.")
        try:
            with open(filename, "w") as f:
                # compact, like Serialise.save_custom_model
                json.dump(
                    data, f, separators=(",", ":"), default=Serialise._json_encoder
                )
        except OSError as file_err:
            file_err.add_note(f"Failed to write {label} to file '{filename}'")
            raise

    @staticmethod
    def _find_builtin_module(model_class: type[BaseModel]) -> str | None:
        """Return the pybamm sub-module name if *model_class* is a built-in model
        class, else ``None``.

        A class is "built-in" when ``getattr(pybamm.<mod>, model_class.__name__)``
        returns the exact same class object (identity check).
        """
        for mod_name in _BUILTIN_MODULE_NAMES:
            mod = getattr(pybamm, mod_name, None)
            if mod is not None:
                candidate = getattr(mod, model_class.__name__, None)
                if candidate is model_class:
                    return mod_name
        return None

    def serialise_builtin_overrides(self, model_config: dict[str, Any]) -> None:
        """Detect and serialise user modifications to a built-in model.

        Compares the current model's ``variables`` keys and ``events``
        against a freshly-constructed reference model (same class and
        options).  Any differences are written into *model_config* using
        the following optional keys:

        ``custom_variables``
            ``dict[str, json]`` – variables the user *added* (keys not
            present in the reference model).  Each value is the symbolic
            expression serialised via
            :func:`convert_symbol_to_json`.
        ``removed_variables``
            ``list[str]`` – variable names that exist in the reference
            model but have been deleted by the user.
        ``events``
            ``list[dict]`` – full serialised events list, included
            **only** when the events differ from the reference model
            (by count or by name set).

        If the model is unmodified, no extra keys are added and the
        config stays identical to the previous compact format.

        .. note::

           Only added/removed variable *keys* are tracked.  Overwriting
           an existing variable's expression with a new one is **not**
           detected in this version.

        Parameters
        ----------
        model_config : dict
            The compact config dict (mutated in-place).
        """
        from pybamm.expression_tree.operations.serialise import (
            convert_symbol_to_json,
        )

        # Build a pristine reference with the same options.
        model_cls = type(self)
        options = model_config.get("options", {})
        if model_config.get("options_format") == "legacy":
            from pybamm.models.full_battery_models.battery_model_options import (
                LegacyOptions,
            )

            options = LegacyOptions(options)
        # Only models whose constructor takes options have them in their config
        ref = model_cls(options=options) if options else model_cls()  # pyrefly: ignore[unexpected-keyword]

        # --- Variables diff (added / removed keys only) ---
        current_keys = set(self.variables.keys())
        ref_keys = set(ref.variables.keys())

        added = current_keys - ref_keys
        removed = ref_keys - current_keys

        if added:
            model_config["custom_variables"] = {
                name: convert_symbol_to_json(self.variables[name])
                for name in sorted(added)
            }
        if removed:
            model_config["removed_variables"] = sorted(removed)

        # --- Events diff (full replacement when different) ---
        current_event_names = {e.name for e in self.events}
        ref_event_names = {e.name for e in ref.events}

        if (
            len(self.events) != len(ref.events)
            or current_event_names != ref_event_names
        ):
            model_config["events"] = [
                {
                    "name": event.name,
                    "expression": convert_symbol_to_json(event.expression),
                    "event_type": event.event_type.value,
                }
                for event in self.events
            ]

    def to_config(
        self,
        filename: str | Path | None = None,
        compress: bool = False,
    ) -> dict[str, Any]:
        """
        Convert the model to a config dictionary.

        Built-in models (those found in ``pybamm.lithium_ion``,
        ``pybamm.lead_acid``, etc.) produce a compact format::

            {"type": "SPM", "module": "lithium_ion", "options": {...}}

        Custom or user-defined models produce the full serialised format::

            {"type": "custom", "model": ..., "geometry": ..., ...}

        Parameters
        ----------
        filename : str or pathlib.Path, optional
            If provided, save the config dict to this file. Must end with
            ``.json``.
        compress : bool, optional
            If True, the inner model data is compressed (zlib + base64).
            Default is False.

        Returns
        -------
        dict
            Config dictionary.
        """
        mod_name = self._find_builtin_module(type(self))
        model_config: dict[str, Any]

        if mod_name is not None:
            # Built-in model — compact format
            model_config = {
                "type": type(self).__name__,
                "module": mod_name,
                "pybamm_version": pybamm.__version__,
            }
            if hasattr(self, "options"):
                model_config["options"] = dict(self.options)
                if isinstance(self, pybamm.BaseBatteryModel):
                    from pybamm.models.full_battery_models.battery_model_options import (
                        saved_options_format,
                    )

                    model_config["options_format"] = saved_options_format(self.options)

            # Detect user modifications to variables and events.
            # A fresh reference model is instantiated with the same options
            # so we can diff against it. Only added/removed variable *keys*
            # are tracked; overwriting an existing variable's expression is
            # NOT detected (out of scope for v1).
            self.serialise_builtin_overrides(model_config)
        else:
            # Custom / user-defined model — full serialised format
            model_config = {
                "type": "custom",
                "model": Serialise.serialise_custom_model(self, compress=compress),
            }
            # Attach defaults when available
            if hasattr(self, "default_geometry"):
                try:
                    model_config["geometry"] = Serialise.serialise_custom_geometry(
                        self.default_geometry
                    )
                except (pybamm.SerialisationError, ValueError) as err:
                    pybamm.logger.debug(f"Could not serialise default geometry: {err}")
            if hasattr(self, "default_var_pts"):
                try:
                    model_config["var_pts"] = Serialise.serialise_var_pts(
                        self.default_var_pts
                    )
                except (pybamm.SerialisationError, ValueError) as err:
                    pybamm.logger.debug(f"Could not serialise default var_pts: {err}")
            if hasattr(self, "default_spatial_methods"):
                try:
                    model_config["spatial_methods"] = (
                        Serialise.serialise_spatial_methods(
                            self.default_spatial_methods
                        )
                    )
                except (pybamm.SerialisationError, ValueError) as err:
                    pybamm.logger.debug(
                        f"Could not serialise default spatial methods: {err}"
                    )
            if hasattr(self, "default_submesh_types"):
                try:
                    model_config["submesh_types"] = Serialise.serialise_submesh_types(
                        self.default_submesh_types
                    )
                except (pybamm.SerialisationError, ValueError) as err:
                    pybamm.logger.debug(
                        f"Could not serialise default submesh types: {err}"
                    )

        if filename is not None:
            self._write_json_to_file(model_config, filename, label="model config")
        return model_config

    @staticmethod
    def from_json(filename: str | dict[str, Any]) -> BaseModel:
        """
        Load a custom (symbolic) model from a JSON file or dictionary.

        Use this for models saved with :meth:`to_json`. For discretised models
        saved with :meth:`save_model`, use :func:`pybamm.load_model` instead.
        For the wrapped config format (from :meth:`to_config`), use
        :meth:`from_config` instead.

        Parameters
        ----------
        filename : str or dict
            Path to a JSON file containing the saved model, or a dictionary
            (e.g. from :meth:`to_json`).

        Returns
        -------
        :class:`pybamm.BaseModel` or subclass
            The reconstructed symbolic model.

        Examples
        --------
        >>> model = pybamm.lithium_ion.SPM()
        >>> loaded = pybamm.BaseModel.from_json(model.to_json())
        >>> loaded = pybamm.BaseModel.from_json("model.json")  # doctest: +SKIP
        """
        return Serialise.load_custom_model(filename)

    @staticmethod
    def from_config(config: str | dict[str, Any]) -> BaseModel:
        """
        Load a model from a config dict, raw model dict, or file path.

        Accepts:

        1. Built-in config: ``{"type": "SPM", "module": "lithium_ion"}``
        2. Custom config: ``{"type": "custom", "model": ...}``
        3. Raw model dict from :meth:`to_json`
        4. A path to a JSON file in any of the above formats

        Parameters
        ----------
        config : str or dict
            Config or model dictionary, or path to a JSON file.

        Returns
        -------
        :class:`pybamm.BaseModel` or subclass
            The reconstructed symbolic model.
        """
        data: dict[str, Any]
        if isinstance(config, dict):
            data = config
        else:
            try:
                with open(config) as f:
                    data = json.load(f)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"Model config file not found: {config}"
                ) from None
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON in model config file '{config}': {e}"
                ) from e

        type_name = data.get("type")

        # Custom / full serialised model
        if type_name == "custom" and "model" in data:
            return Serialise.load_custom_model(data["model"])

        # Built-in model (e.g. {"type": "SPM", "module": "lithium_ion"})
        if type_name is not None and type_name != "custom":
            mod_name = data.get("module", "lithium_ion")
            # Both names come from the config, so only look in the model modules
            if mod_name not in _BUILTIN_MODULE_NAMES:
                raise ValueError(f"Unknown pybamm module: {mod_name}")
            mod = getattr(pybamm, mod_name)
            model_cls = getattr(mod, type_name, None)
            if not (isinstance(model_cls, type) and issubclass(model_cls, BaseModel)):
                raise ValueError(f"Model '{type_name}' not found in pybamm.{mod_name}")
            # JSON has no tuples; convert (nested) lists back to tuples
            options = Serialise._convert_options(data.get("options", {}))
            if options and issubclass(model_cls, pybamm.BaseBatteryModel):
                from pybamm.models.full_battery_models.battery_model_options import (
                    UNVERSIONED_CONFIG_OPTIONS,
                    restore_saved_options,
                )

                version = data.get("pybamm_version")
                # without a version, only a full to_config dump is a saved config;
                # a partial one is hand-written and checked as given
                options_format = data.get("options_format")
                if (
                    options_format is not None
                    or version is not None
                    or UNVERSIONED_CONFIG_OPTIONS <= set(options)
                ):
                    options = restore_saved_options(options, version, options_format)
            model = model_cls(options=options) if options else model_cls()  # pyrefly: ignore[unexpected-keyword]
            BaseModel.apply_builtin_overrides(model, data)
            return model

        # Fallback: raw to_json dict (no "type" key)
        return Serialise.load_custom_model(data)

    @staticmethod
    def apply_builtin_overrides(model: BaseModel, data: dict[str, Any]) -> None:
        """Apply variable and event overrides from a built-in config.

        This is the inverse of
        :meth:`serialise_builtin_overrides`.  It mutates *model*
        in-place.

        Parameters
        ----------
        model : BaseModel
            A freshly-constructed built-in model.
        data : dict
            The config dictionary, which may contain
            ``custom_variables``, ``removed_variables``, and/or
            ``events``.
        """
        from pybamm.expression_tree.operations.serialise import _require_symbol

        # --- Custom variables ---
        extra = data.get("custom_variables")
        if extra:
            for name, expr_json in extra.items():
                model.variables[name] = _require_symbol(expr_json)

        # --- Removed variables ---
        removed = data.get("removed_variables")
        if removed:
            for name in removed:
                model.variables.pop(name, None)

        # --- Events override ---
        events_data = data.get("events")
        if events_data is not None:
            model.events = [
                pybamm.Event(
                    e["name"],
                    _require_symbol(e["expression"]),
                    EventType(e["event_type"])
                    if isinstance(e["event_type"], int)
                    else e["event_type"],
                )
                for e in events_data
            ]


def load_model(filename: str, battery_model: BaseModel | None = None) -> BaseModel:
    """
    Load in a saved model from a JSON file

    Parameters
    ----------
    filename: str
        Path to the JSON file containing the serialised model file
    battery_model: :class: pybamm.BaseBatteryModel, optional
            PyBaMM model to be created (e.g. pybamm.lithium_ion.SPM), which will
            override any model names within the file. If None, the function will look
            for the saved object path, present if the original model came from PyBaMM.
    """
    return Serialise().load_model(filename, battery_model)


# helper functions for finding symbols
def find_symbol_in_tree(tree: pybamm.Symbol, name: str) -> pybamm.Symbol | None:
    if name == tree.name:
        return tree
    elif len(tree.children) > 0:
        for child in tree.children:
            child_return = find_symbol_in_tree(child, name)
            if child_return is not None:
                return child_return
    return None


def find_symbol_in_dict(
    dic: Mapping[Any, pybamm.Symbol], name: str
) -> pybamm.Symbol | None:
    for tree in dic.values():
        tree_return = find_symbol_in_tree(tree, name)
        if tree_return is not None:
            return tree_return
    return None


def find_symbol_in_model(model: BaseModel, name: str) -> pybamm.Symbol | None:
    dics = [model.rhs, model.algebraic, model.variables]
    for dic in dics:
        dic_return = find_symbol_in_dict(dic, name)
        if dic_return is not None:
            return dic_return
    return None


def _equation_symbol(equation: SymbolInput) -> pybamm.Symbol:
    """Convert a numeric equation to a scalar symbol."""
    if isinstance(equation, Numeric | numbers.Number):
        return pybamm.Scalar(np.asarray(equation).item())
    return equation


class EquationDict(dict[_KeyT, pybamm.Symbol]):
    name: str

    def __init__(self, name: str, equations: Mapping[_KeyT, SymbolInput]) -> None:
        self.name = name
        super().__init__(self.check_and_convert_equations(equations))

    def __setitem__(self, key: _KeyT, value: SymbolInput) -> None:
        """Call the update functionality when doing a setitem."""
        self.update({key: value})

    def update(
        self,
        equations: SupportsKeysAndGetItem[_KeyT, SymbolInput]
        | Iterable[tuple[_KeyT, SymbolInput]] = (),
        /,
        **kwargs: object,
    ) -> None:
        if kwargs:
            raise TypeError(
                "EquationDict.update does not accept keyword arguments because "
                "equation keys must be pybamm.Symbol objects"
            )
        super().update(self.check_and_convert_equations(dict(equations)))

    def check_and_convert_equations(
        self, equations: Mapping[_KeyT, SymbolInput]
    ) -> dict[_KeyT, pybamm.Symbol]:
        """
        Convert any scalar equations in dict to 'pybamm.Scalar'
        and check that domains are consistent
        """
        converted: dict[_KeyT, pybamm.Symbol] = {}
        equations = _mutable(equations)
        # Convert any numbers to a pybamm.Scalar
        for var, eqn in equations.items():
            symbol = _equation_symbol(eqn)
            equations[var] = symbol
            converted[var] = symbol
            if not (
                var.domain == symbol.domain or var.domain == [] or symbol.domain == []
            ):
                raise pybamm.DomainError(
                    f"variable and equation in '{self.name}' must have the same domain"
                )

        # For initial conditions, check that the equation doesn't contain any
        # Variable objects
        # skip this if the dictionary has no "name" attribute (which will be the case
        # after pickling)
        if hasattr(self, "name") and self.name == "initial_conditions":
            for var, eqn in converted.items():
                if eqn.has_symbol_of_classes(pybamm.Variable):
                    unpacker = pybamm.SymbolUnpacker(pybamm.Variable)
                    variable_in_equation = next(iter(unpacker.unpack_symbol(eqn)))
                    raise TypeError(
                        "Initial conditions cannot contain 'Variable' objects, "
                        f"but '{variable_in_equation!r}' found in initial conditions for '{var}'"
                    )

        return converted


class BoundaryConditionsDict(dict[pybamm.Symbol, BoundaryConditionsOf]):
    def __init__(self, bcs: RawBoundaryConditions) -> None:
        super().__init__(self.check_and_convert_bcs(bcs))

    def __setitem__(self, key: pybamm.Symbol, value: RawBoundaryConditionsOf) -> None:
        """Call the update functionality when doing a setitem."""
        self.update({key: value})

    def update(
        self,
        bcs: SupportsKeysAndGetItem[pybamm.Symbol, RawBoundaryConditionsOf]
        | Iterable[tuple[pybamm.Symbol, RawBoundaryConditionsOf]] = (),
        /,
        **kwargs: RawBoundaryConditionsOf,
    ) -> None:
        super().update(self.check_and_convert_bcs(dict(bcs, **kwargs)))

    def check_and_convert_bcs(
        self, boundary_conditions: RawBoundaryConditions
    ) -> BoundaryConditions:
        """Convert any scalar bcs in dict to 'pybamm.Scalar', and check types."""
        # Convert any numbers to a pybamm.Scalar, updating the input as before
        converted: BoundaryConditions = {}
        for var, bcs in boundary_conditions.items():
            bcs = _mutable(bcs)
            converted_bcs: BoundaryConditionsOf = {}
            for side, bc in bcs.items():
                eqn, typ = bc
                symbol = _equation_symbol(eqn)
                # Check types
                if typ not in [
                    "Dirichlet",
                    "Neumann",
                ] and not _is_flux_boundary_condition(typ):
                    raise pybamm.ModelError(
                        f"boundary condition types must be Dirichlet, Neumann or ('Flux', pybamm.Symbol), not '{typ}'"
                    )
                bcs[side] = (symbol, typ)
                converted_bcs[side] = (symbol, typ)
            converted[var] = converted_bcs

        return converted
