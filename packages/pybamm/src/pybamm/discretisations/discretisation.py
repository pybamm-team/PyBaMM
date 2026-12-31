#
# Interface for discretisation
#
from __future__ import annotations

import functools
import itertools
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Container, Iterable, Mapping
from typing import (
    Any,
    ClassVar,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
    runtime_checkable,
)

import numpy as np
import numpy.typing as npt
from scipy.sparse import block_diag, csr_matrix

import pybamm
from pybamm.models.base_model import ModelSolutionObservability
from pybamm.type_definitions import (
    BoundaryConditions,
    BoundaryConditionsOf,
    ChildValue,
)
from pybamm.util import _is_flux_boundary_condition

_SymbolT = TypeVar("_SymbolT", bound="pybamm.Symbol")
DiscretisationHandler: TypeAlias = Callable[
    ["Discretisation", _SymbolT, tuple[pybamm.Symbol, ...]], pybamm.Symbol
]

# A processed equation's key: a state variable, or a name in a variables dict
_KeyT = TypeVar("_KeyT", "pybamm.Symbol", str)


def has_bc_of_form(
    symbol: pybamm.Symbol, side: str, bcs: BoundaryConditions, form: str
) -> bool:
    return (symbol in bcs) and (bcs[symbol][side][1] == form)


def _evaluate_bound(bound: pybamm.Symbol, unbounded: float) -> ChildValue:
    """The value of a variable bound, or ``unbounded`` if it depends on inputs."""
    if bound.has_symbol_of_classes(pybamm.InputParameter):
        return unbounded
    return bound.evaluate()


# legacy current-collector tab BC side names, converted to left/right for
# 1D meshes by Discretisation.check_tab_conditions
LEGACY_TAB_SIDES = frozenset({"negative tab", "positive tab", "no tab"})


@runtime_checkable
class _TwoDimensionalSubMesh(Protocol):
    npts_lr: int
    npts_tb: int


@runtime_checkable
class _HasCoordSys(Protocol):
    coord_sys: str | None


class Discretisation:
    """The discretisation class, with methods to process a model and replace
    Spatial Operators with Matrices and Variables with StateVectors

    Parameters
    ----------
    mesh : pybamm.Mesh
        contains all submeshes to be used on each domain
    spatial_methods : dict
        a dictionary of the spatial methods to be used on each
        domain. The keys correspond to the model domains and the
        values to the spatial method.
    check_model : bool, optional
            If True, model checks are performed after discretisation. For large
            systems these checks can be slow, so can be skipped by setting this
            option to False. When developing, testing or debugging it is recommended
            to leave this option as True as it may help to identify any errors.
            Default is True.
    remove_independent_variables_from_rhs : bool, optional
        If True, model checks to see whether any variables from the RHS are used
        in any other equation. If a variable meets all of the following criteria
        (not used anywhere in the model, len(rhs)>1), then the variable
        is moved to be explicitly integrated when called by the solution object.
        Default is False.
    resolve_coupled_variables : bool, optional
        If True, resolve CoupledVariables in rhs, algebraic, initial_conditions,
        boundary_conditions and events before processing. Default is True.
    """

    # Set by set_variable_slices, not the constructor
    _bounds: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None
    _y_slices_explicit: dict[pybamm.Symbol, list[slice]] | None = None

    def __init__(
        self,
        mesh: pybamm.Mesh | None = None,
        spatial_methods: dict[str, pybamm.SpatialMethod] | None = None,
        check_model: bool = True,
        remove_independent_variables_from_rhs: bool = False,
        resolve_coupled_variables: bool = True,
    ) -> None:
        self._mesh: pybamm.Mesh | None = mesh
        if mesh is None:
            self._spatial_methods: dict[str, pybamm.SpatialMethod] = {}
        else:
            if spatial_methods is None:
                raise pybamm.DiscretisationError(
                    "spatial_methods must be given with a mesh, not None"
                )
            # Unpack macroscale to the constituent subdomains
            if "macroscale" in spatial_methods:
                method = spatial_methods["macroscale"]
                spatial_methods["negative electrode"] = method
                spatial_methods["separator"] = method
                spatial_methods["positive electrode"] = method

            self._spatial_methods = spatial_methods
            for domain, method in self._spatial_methods.items():
                method.build(mesh)
                submesh = mesh.get((domain,))
                if (
                    isinstance(method, pybamm.FiniteVolume)
                    and submesh is not None
                    and submesh.n_edges != submesh.npts + 1
                ):
                    raise pybamm.DiscretisationError(
                        f"{type(method).__name__} needs a submesh with an edge "
                        f"between each pair of nodes, but '{domain}' has a "
                        f"{type(submesh).__name__} with {submesh.npts} nodes and "
                        f"{submesh.n_edges} edges. Set submesh_types for '{domain}' too, "
                        "for example to Uniform1DSubMesh."
                    )
                # The 3D finite-volume and scikit-fem methods each need their own submesh
                pairs = {
                    pybamm.FiniteVolumeUnstructured: pybamm.ScikitFemSubMesh3D,
                    pybamm.ScikitFiniteElement3D: pybamm.UnstructuredSubMesh,
                }
                for method_type, wrong_submesh in pairs.items():
                    if isinstance(method, method_type) and isinstance(
                        submesh, wrong_submesh
                    ):
                        raise pybamm.DiscretisationError(
                            f"{type(method).__name__} cannot discretise the "
                            f"{type(submesh).__name__} of '{domain}'. Set "
                            f"submesh_types and spatial_methods for '{domain}' "
                            "together: UnstructuredMeshGenerator with "
                            "FiniteVolumeUnstructured(), or ScikitFemGenerator3D "
                            "with ScikitFiniteElement3D()."
                        )
                # Check zero-dimensional methods are only applied to zero-dimensional
                # meshes
                if isinstance(
                    method, pybamm.ZeroDimensionalSpatialMethod
                ) and not isinstance(mesh[domain], pybamm.SubMesh0D):
                    raise pybamm.DiscretisationError(
                        "Zero-dimensional spatial method for the "
                        f"{domain} domain requires a zero-dimensional submesh"
                    )

        self._bcs: BoundaryConditions = {}
        self._y_slices: dict[pybamm.Symbol, list[slice]] = {}
        self._discretised_symbols: dict[pybamm.Symbol, pybamm.Symbol] = {}
        self._check_model_flag: bool = check_model
        self._remove_independent_variables_from_rhs_flag: bool = (
            remove_independent_variables_from_rhs
        )
        self._resolve_coupled_variables: bool = resolve_coupled_variables

    @property
    def mesh(self) -> pybamm.Mesh | None:
        return self._mesh

    def _require_mesh(self) -> pybamm.Mesh:
        """The mesh this discretisation needs for the operation."""
        if self._mesh is None:
            raise pybamm.DiscretisationError(
                "This discretisation has no mesh, but the operation needs one"
            )
        return self._mesh

    @property
    def y_slices(self) -> dict[pybamm.Symbol, list[slice]]:
        return self._y_slices

    @y_slices.setter
    def y_slices(self, value: dict[pybamm.Symbol, list[slice]]) -> None:
        if not isinstance(value, dict):
            raise TypeError(f"y_slices should be dict, not {type(value)}")

        self._y_slices = value

    @property
    def y_slices_explicit(self) -> dict[pybamm.Symbol, list[slice]]:
        """The explicit y slices, which set_variable_slices sets."""
        if self._y_slices_explicit is None:
            raise pybamm.NotSetUpError(
                "This discretisation has no explicit y slices until "
                "set_variable_slices is called"
            )
        return self._y_slices_explicit

    @property
    def bounds(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The variable bounds, which set_variable_slices sets."""
        if self._bounds is None:
            raise pybamm.NotSetUpError(
                "This discretisation has no bounds until set_variable_slices is called"
            )
        return self._bounds

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Discretisations pickled before these were properties hold them under their
        # own names
        state = dict(state)
        for name in ("bounds", "y_slices_explicit"):
            if name in state:
                state[f"_{name}"] = state.pop(name)
        vars(self).update(state)

    @property
    def spatial_methods(self) -> dict[str, pybamm.SpatialMethod]:
        return self._spatial_methods

    @property
    def bcs(self) -> BoundaryConditions:
        return self._bcs

    @bcs.setter
    def bcs(self, value: BoundaryConditions) -> None:
        self._bcs = value
        # reset discretised_symbols
        self._discretised_symbols = {}

    def process_model(
        self,
        model: pybamm.BaseModel,
        inplace: bool = True,
        delayed_variable_processing: bool | None = None,
    ) -> pybamm.BaseModel:
        """
        Discretise a model. Currently inplace, could be changed to return a new model.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            Model to dicretise. Must have attributes rhs, initial_conditions and
            boundary_conditions (all dicts of {variable: equation})
        inplace : bool, optional
            If True, discretise the model in place. Otherwise, return a new
            discretised model. Default is True.
        delayed_variable_processing: bool, optional
            If True, make variable processing a post-processing step.
            Default is False.

        Returns
        -------
        model_disc : :class:`pybamm.BaseModel`
            The discretised model. Note that if ``inplace`` is True, model will
            have also been discretised in place so model == model_disc. If
            ``inplace`` is False, model != model_disc

        Raises
        ------
        :class:`pybamm.ModelError`
            If an empty model is passed (`model.rhs = {}` and `model.algebraic = {}` and
            `model.variables = {}`)

        """
        if model.is_discretised is True:
            raise pybamm.ModelError(
                "Cannot re-discretise a model. "
                "Set 'inplace=False' when first discretising a model to then be able "
                "to discretise it more times (e.g. for convergence studies)."
            )
        if delayed_variable_processing is None:
            delayed_variable_processing = False

        pybamm.logger.info(f"Start discretising {model.name}")

        # Make sure model isn't empty
        if (
            len(model.rhs) == 0
            and len(model.algebraic) == 0
            and len(model.variables) == 0
        ):
            raise pybamm.ModelError("Cannot discretise empty model")
        # Check well-posedness to avoid obscure errors
        model.check_well_posedness()

        # Prepare discretisation
        # set variables (we require the full variable not just id)

        # Search Equations for Independence
        if self._remove_independent_variables_from_rhs_flag:
            model = self.remove_independent_variables_from_rhs(model)
        # Find those RHS's that are constant
        if self.spatial_methods == {}:
            for var in itertools.chain(model.rhs, model.algebraic):
                if var.domain != []:
                    raise pybamm.DiscretisationError(
                        "Spatial method has not been given "
                        f"for variable {var.name} with domain {var.domain}"
                    )

        # resolve before boundary conditions are discretised below
        if self._resolve_coupled_variables:
            model = self._resolve_coupled_variables_in_model(model, inplace)

        # Set the y split for variables
        pybamm.logger.verbose(f"Set variable slices for {model.name}")
        self.set_variable_slices(itertools.chain(model.rhs, model.algebraic))

        # set boundary conditions (only need key ids for boundary_conditions)
        pybamm.logger.verbose(f"Discretise boundary conditions for {model.name}")
        self._bcs = self.process_boundary_conditions(model)
        pybamm.logger.verbose(f"Set internal boundary conditions for {model.name}")
        self.set_internal_boundary_conditions(model)

        # set up inplace vs not inplace
        if inplace:
            # any changes to model_disc attributes will change model attributes
            # since they point to the same object
            model_disc = model
        else:
            # create a copy of the original model
            model_disc = model.new_copy()

        # Keep a record of y_slices in the model
        model_disc.y_slices = self.y_slices_explicit
        # Keep a record of the bounds in the model
        model_disc.bounds = self.bounds
        # Discretised scale and reference of each state variable, which may vary in
        # space and so cannot be evaluated undiscretised
        model_disc.state_scales = {
            var: (self.process_symbol(var.scale), self.process_symbol(var.reference))
            for var in self.y_slices_explicit
        }

        model_disc.bcs = self.bcs

        pybamm.logger.verbose(f"Discretise initial conditions for {model.name}")
        ics, concat_ics = self.process_initial_conditions(model)
        model_disc.initial_conditions = ics
        model_disc.concatenated_initial_conditions = concat_ics

        # Discretise variables (applying boundary conditions)
        # Note that we **do not** discretise the keys of model.rhs,
        # model.initial_conditions and model.boundary_conditions
        pybamm.logger.verbose(f"Discretise variables for {model.name}")

        # pre-process variables so that all state variables are included
        # This is the ONLY place where model.variables should be modified
        pre_processed_variables = self._pre_process_variables(
            model.variables,
            model.initial_conditions,
            comparable_variables=model.variables_matching_keys(),
        )
        model_disc.variables = pybamm.FuzzyDict(pre_processed_variables)

        if not delayed_variable_processing:
            # Process variables and store in _variables_processed
            variables_to_process = model.get_processed_variables_dict()
            for name, var in pre_processed_variables.items():
                if name not in variables_to_process:
                    # New variable (e.g., added by _pre_process_variables)
                    variables_to_process[name] = var
            processed_variables = self.process_dict(variables_to_process)
            model_disc.update_processed_variables(processed_variables)

        # Process parabolic and elliptic equations
        pybamm.logger.verbose(f"Discretise model equations for {model.name}")
        rhs, concat_rhs, alg, concat_alg = self.process_rhs_and_algebraic(model)
        model_disc.rhs, model_disc.concatenated_rhs = rhs, concat_rhs
        model_disc.algebraic, model_disc.concatenated_algebraic = alg, concat_alg

        # Save length of rhs and algebraic
        model_disc.len_rhs = model_disc.concatenated_rhs.size
        model_disc.len_alg = model_disc.concatenated_algebraic.size
        model_disc.len_rhs_and_alg = model_disc.len_rhs + model_disc.len_alg

        # Process events
        processed_events = []
        pybamm.logger.verbose(f"Discretise events for {model.name}")
        for event in model.events:
            pybamm.logger.debug(f"Discretise event '{event.name}'")
            processed_event = pybamm.Event(
                event.name, self.process_symbol(event.expression), event.event_type
            )
            processed_events.append(processed_event)
        model_disc.events = processed_events

        # Create mass matrix
        pybamm.logger.verbose(f"Create mass matrix for {model.name}")
        model_disc.mass_matrix = self.create_mass_matrix(model_disc)

        # Save geometry
        pybamm.logger.verbose(f"Save geometry for {model.name}")
        model_disc._geometry = getattr(self.mesh, "_geometry", None)

        # Check that resulting model makes sense
        if self._check_model_flag:
            pybamm.logger.verbose(f"Performing model checks for {model.name}")
            self.check_model(model_disc)

        pybamm.logger.info(f"Finish discretising {model.name}")

        # Re-discretising the model means it can no longer safely process symbols.
        # Not currently reachable, but keeping the check for safety
        if model.is_discretised:
            pybamm.logger.debug(
                f"Model '{model.name}' is being re-discretised, "
                "which makes it unable to process symbols using `model.process_symbol`"
            )  # pragma: no cover
            model_disc.disable_symbol_processing(
                ModelSolutionObservability.REDISCRETISED_MODEL
            )  # pragma: no cover

        pybamm.logger.debug("Attaching the `discretisation` to the `symbol_processor`")
        model_disc.symbol_processor.discretisation = self

        model_disc.is_discretised = True
        return model_disc

    def _resolve_coupled_variables_in_model(
        self, model: pybamm.BaseModel, inplace: bool
    ) -> pybamm.BaseModel:
        """
        Resolve CoupledVariables in rhs, algebraic, initial_conditions,
        boundary_conditions and events.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            The model whose equations are resolved.
        inplace : bool
            If False, resolve into a copy of ``model`` and leave ``model`` unchanged.

        Returns
        -------
        :class:`pybamm.BaseModel`
            The model with resolved equations: ``model`` itself if nothing needed
            resolving or ``inplace`` is True, otherwise a copy.
        """
        cache: dict[pybamm.Symbol, pybamm.Symbol] = {}

        def resolve(expr: pybamm.Symbol) -> pybamm.Symbol:
            return model._resolve_coupled_variables(expr, cache)

        rhs = {var: resolve(expr) for var, expr in model.rhs.items()}
        algebraic = {var: resolve(expr) for var, expr in model.algebraic.items()}
        initial_conditions = {
            var: resolve(expr) for var, expr in model.initial_conditions.items()
        }
        boundary_conditions = {
            var: {
                side: (resolve(expr), bc_type) for side, (expr, bc_type) in bcs.items()
            }
            for var, bcs in model.boundary_conditions.items()
        }
        events = [
            pybamm.Event(event.name, resolve(event.expression), event.event_type)
            for event in model.events
        ]

        # the shared cache may return an equal node from another equation, so
        # compare by equality rather than identity
        unchanged = (
            all(rhs[var] == expr for var, expr in model.rhs.items())
            and all(algebraic[var] == expr for var, expr in model.algebraic.items())
            and all(
                initial_conditions[var] == expr
                for var, expr in model.initial_conditions.items()
            )
            and all(
                boundary_conditions[var][side][0] == expr
                for var, bcs in model.boundary_conditions.items()
                for side, (expr, _) in bcs.items()
            )
            and all(
                new.expression == event.expression
                for new, event in zip(events, model.events, strict=True)
            )
        )
        if unchanged:
            return model

        if not inplace:
            model = model.new_copy()
        # assign new dicts: the inner boundary condition dicts may be shared with
        # the model this one was copied from
        model.rhs = rhs
        model.algebraic = algebraic
        model.initial_conditions = initial_conditions
        model.boundary_conditions = boundary_conditions
        model.events = events
        return model

    def set_variable_slices(self, variables: Iterable[pybamm.Symbol]) -> None:
        """
        Sets the slicing for variables.

        Parameters
        ----------
        variables : iterable of :class:`pybamm.Variables`
            The variables for which to set slices
        """
        # Set up y_slices and bounds
        y_slices = defaultdict(list)
        y_slices_explicit = defaultdict(list)
        start = 0
        end = 0
        lower_bounds = []
        upper_bounds = []

        # Iterate through unpacked variables, adding appropriate slices to y_slices
        for variable in variables:
            if variable in y_slices:
                continue
            # Add up the size of all the domains in variable.domain
            if isinstance(variable, pybamm.ConcatenationVariable):
                spatial_method = self.spatial_methods[variable.domain[0]]
                dimension = spatial_method.mesh[variable.domain[0]].dimension
                start_ = start
                children = variable.children
                meshes = OrderedDict()
                lr_points = OrderedDict()
                tb_points = OrderedDict()
                for child in children:
                    meshes[child] = [spatial_method.mesh[dom] for dom in child.domain]
                    if dimension == 2:
                        lr_points[child] = 0
                        tb_points[child] = 0
                        for domain, submesh in zip(
                            child.domain, meshes[child], strict=True
                        ):
                            if not isinstance(submesh, _TwoDimensionalSubMesh):
                                raise pybamm.DiscretisationError(
                                    "A ConcatenationVariable needs a 2D submesh "
                                    f"with npts_lr and npts_tb, but '{domain}' has "
                                    f"a {type(submesh).__name__}"
                                )
                            lr_points[child] += submesh.npts_lr
                            tb_points[child] += submesh.npts_tb
                sec_points = spatial_method._get_auxiliary_domain_repeats(
                    variable.domains
                )
                for _ in range(sec_points):
                    start_this_child = start_
                    for child, mesh in meshes.items():
                        for domain_mesh in mesh:
                            end += domain_mesh.npts_for_broadcast_to_nodes
                        # Add to slices
                        if dimension == 2:
                            other_children = set(meshes.keys()) - {child}
                            num_pts_to_skip = sum(
                                lr_points[other_child] for other_child in other_children
                            )
                            for row in range(tb_points[child]):
                                start_this_row = (
                                    start_this_child
                                    + (lr_points[child] + num_pts_to_skip) * row
                                )
                                end_this_row = start_this_row + lr_points[child]
                                y_slices[child].append(
                                    slice(start_this_row, end_this_row)
                                )
                                y_slices_explicit[child].append(
                                    slice(start_this_row, end_this_row)
                                )
                            start_this_child += lr_points[child]
                        else:
                            y_slices[child].append(slice(start_, end))
                            y_slices_explicit[child].append(slice(start_, end))
                        # Increment start_
                        start_ = end
            else:
                end += self._get_variable_size(variable)

            # Add to slices
            y_slices[variable].append(slice(start, end))
            y_slices_explicit[variable].append(slice(start, end))

            # Add to bounds
            # symbols without physical bounds (e.g. constants) are unbounded
            bounds = getattr(variable, "bounds", None)
            if bounds is None:
                lower, upper = -np.inf, np.inf
            else:
                lower = _evaluate_bound(bounds[0], -np.inf)
                upper = _evaluate_bound(bounds[1], np.inf)
            lower_bounds.extend([lower] * (end - start))
            upper_bounds.extend([upper] * (end - start))
            # Increment start
            start = end

        # Convert y_slices back to normal dictionary
        self.y_slices = dict(y_slices)
        # Also keep a record of what the y_slices are, to be stored in the model
        self._y_slices_explicit = dict(y_slices_explicit)

        # Also keep a record of bounds
        self._bounds = (np.array(lower_bounds), np.array(upper_bounds))

        # reset discretised_symbols
        self._discretised_symbols = {}

    def _get_variable_size(self, variable: pybamm.Symbol) -> int:
        """Helper function to determine what size a variable should be"""
        # If domain is empty then variable has size 1
        if variable.domain == []:
            return 1
        else:
            size = 0
            spatial_method = self.spatial_methods[variable.domain[0]]
            repeats = spatial_method._get_auxiliary_domain_repeats(variable.domains)
            for dom in variable.domain:
                size += spatial_method.mesh[dom].npts_for_broadcast_to_nodes * repeats
            return size

    def set_internal_boundary_conditions(self, model: pybamm.BaseModel) -> None:
        """
        A method to set the internal boundary conditions for the submodel.
        These are required to properly calculate the gradient.
        Note: this method modifies the state of self.boundary_conditions.
        """

        def boundary_gradient(
            left_symbol: pybamm.Symbol, right_symbol: pybamm.Symbol
        ) -> pybamm.Symbol:
            pybamm.logger.debug(
                f"Calculate boundary gradient ({left_symbol} and {right_symbol})"
            )
            left_domain = left_symbol.domain[0]
            right_domain = right_symbol.domain[0]

            left_mesh = self.spatial_methods[left_domain].mesh[left_domain]
            right_mesh = self.spatial_methods[right_domain].mesh[right_domain]

            left_symbol_disc = self.process_symbol(left_symbol)
            right_symbol_disc = self.process_symbol(right_symbol)

            return self.spatial_methods[left_domain].internal_neumann_condition(
                left_symbol_disc, right_symbol_disc, left_mesh, right_mesh
            )

        # ``self.bcs`` is only extended after this loop, so read it live.
        bc_keys = self.bcs

        internal_bcs = {}
        for var in model.boundary_conditions:
            if not isinstance(var, pybamm.Concatenation):
                continue
            children = list(var.orphans)

            # Dispatch hook: a spatial method may own its own internal-BC
            # logic (e.g. graph-traversal for arbitrary topology); a non-None
            # return replaces the default 1D-stack pairwise routine.
            primary_method = self.spatial_methods.get(children[0].domain[0])
            if primary_method is not None:
                handled = primary_method.set_internal_bcs_for_concat(
                    self, var, children, self.bcs[var]
                )
                if handled is not None:
                    # Only adopt entries for children not already user-supplied.
                    for child, child_bcs in handled.items():
                        if child in bc_keys:
                            continue
                        if not child_bcs:
                            # adopting an empty dict would strip the child of
                            # BCs entirely; surface it instead
                            pybamm.logger.warning(
                                f"No internal or external boundary conditions "
                                f"were found for {child.name!r} in domain "
                                f"{child.domain}; it will be discretised "
                                "without boundary conditions."
                            )
                            continue
                        internal_bcs[child] = child_bcs
                    continue
                # else fall through to legacy 1D-stack pairwise logic

            first_child = children[0]
            next_child = children[1]

            if "left" not in self.bcs[var] or "right" not in self.bcs[var]:
                raise pybamm.DiscretisationError(
                    f"Boundary conditions for the concatenated variable "
                    f"{var.name!r} must include 'left' and 'right' entries "
                    f"(got {sorted(self.bcs[var])}); other sides are not "
                    "supported by the 1D-stack internal-BC routine."
                )
            lbc = self.bcs[var]["left"]
            rbc = (boundary_gradient(first_child, next_child), "Neumann")

            if first_child not in bc_keys:
                internal_bcs.update({first_child: {"left": lbc, "right": rbc}})

            for current_child, next_child in itertools.pairwise(children[1:]):
                lbc = rbc
                rbc = (boundary_gradient(current_child, next_child), "Neumann")
                if current_child not in bc_keys:
                    internal_bcs.update({current_child: {"left": lbc, "right": rbc}})

            lbc = rbc
            rbc = self.bcs[var]["right"]
            if children[-1] not in bc_keys:
                internal_bcs.update({children[-1]: {"left": lbc, "right": rbc}})

        self.bcs.update(internal_bcs)

    def process_initial_conditions(
        self, model: pybamm.BaseModel
    ) -> tuple[dict[pybamm.Symbol, pybamm.Symbol], pybamm.Symbol]:
        """Discretise model initial_conditions.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            Model to dicretise. Must have attributes rhs, initial_conditions and
            boundary_conditions (all dicts of {variable: equation})

        Returns
        -------
        tuple
            Tuple of processed_initial_conditions (dict of initial conditions) and
            concatenated_initial_conditions (numpy array of concatenated initial
            conditions)

        """
        # Discretise initial conditions
        processed_initial_conditions = self.process_dict(
            model.initial_conditions, ics=True
        )

        # Concatenate initial conditions into a single vector
        # check that all initial conditions are set
        processed_concatenated_initial_conditions = self._concatenate_in_order(
            processed_initial_conditions, check_complete=True
        )

        return processed_initial_conditions, processed_concatenated_initial_conditions

    def _check_valid_flux_bcs(self, model: pybamm.BaseModel) -> None:
        """Check that all flux boundary conditions have a matching div(flux) expression in the model.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            Model to check. Must have attributes rhs, algebraic and
            boundary_conditions (all dicts of {variable: equation})

        Raises
        ------
        :class:`pybamm.ModelError`
            If a flux boundary condition does not have a matching div(flux) expression in the model.
        """
        div_children = []
        for equation in itertools.chain(model.rhs.values(), model.algebraic.values()):
            for symbol in equation.pre_order(unique=True):
                if isinstance(symbol, pybamm.Divergence):
                    div_children.append(symbol.child)

        for key, bcs in model.boundary_conditions.items():
            for side, bc in bcs.items():
                if _is_flux_boundary_condition(bc[1]) and bc[1][1] not in div_children:
                    raise pybamm.ModelError(
                        f"There is no matching flux for the flux boundary condition for"
                        f" '{key.name}' with boundary '{side}'. The boundary condition cannot be applied."
                        " Check the flux symbol and use div(flux, no_simplification=True)."
                    )

    def process_boundary_conditions(
        self, model: pybamm.BaseModel
    ) -> BoundaryConditions:
        """Discretise model boundary_conditions, also converting keys to ids

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            Model to dicretise. Must have attributes rhs, initial_conditions and
            boundary_conditions (all dicts of {variable: equation})

        Returns
        -------
        dict
            Dictionary of processed boundary conditions

        """
        self._check_valid_flux_bcs(model)
        processed_bcs: dict[pybamm.Symbol, BoundaryConditionsOf] = {}

        # process and set pybamm.variables first incase required
        # in discrisation of other boundary conditions
        for key, bcs in model.boundary_conditions.items():
            processed_bcs[key] = {}

            # check if the boundary condition at the origin for sphere domains is other
            # than no flux
            for subdomain in key.domain:
                mesh = self._require_mesh()
                submesh = mesh[subdomain]
                if not isinstance(submesh, _HasCoordSys):
                    raise AttributeError(
                        f"{type(submesh).__name__!r} object has no attribute "
                        "'coord_sys'"
                    )
                coord_sys = submesh.coord_sys
                if (
                    coord_sys in ["spherical polar", "cylindrical polar"]
                    and next(iter(mesh.geometry[subdomain].values()))["min"] == 0
                ):
                    left_value, left_type = bcs["left"]
                    is_zero = (
                        isinstance(left_value, pybamm.Scalar) and left_value.value == 0
                    )
                    if not is_zero or left_type != "Neumann":
                        raise pybamm.ModelError(
                            "Boundary condition at r = 0 must be a homogeneous "
                            f"Neumann condition for {coord_sys} coordinates"
                        )

            # Handle legacy tab boundary conditions ("negative tab", etc.)
            if LEGACY_TAB_SIDES & set(bcs.keys()):
                bcs = self.check_tab_conditions(key, bcs)

            # Process boundary conditions
            for side, bc in bcs.items():
                eqn, typ = bc
                pybamm.logger.debug(f"Discretise {key} ({side} bc)")
                processed_eqn = self.process_symbol(eqn)
                processed_bcs[key][side] = (processed_eqn, typ)

        return processed_bcs

    def check_tab_conditions(
        self, symbol: pybamm.Symbol, bcs: BoundaryConditionsOf
    ) -> BoundaryConditionsOf:
        """
        Check any boundary conditions applied on "negative tab", "positive tab"
        and "no tab". For 1D current collector meshes, these conditions are
        converted into boundary conditions on "left" (tab at z=0) or "right"
        (tab at z=l_z) depending on the tab location stored in the mesh. For 2D
        current collector meshes, the boundary conditions can be applied on the
        tabs directly.

        Parameters
        ----------
        symbol : :class:`pybamm.expression_tree.symbol.Symbol`
            The symbol on which the boundary conditions are applied.
        bcs : dict
            The dictionary of boundary conditions (a dict of {side: equation}).

        Returns
        -------
        dict
            The dictionary of boundary conditions, with the keys changed to
            "left" and "right" where necessary.

        """
        # Check symbol domain
        domain = symbol.domain[0]
        mesh = self._require_mesh()[domain]

        if domain != "current collector":
            raise pybamm.ModelError(
                "Boundary conditions can only be applied on the tabs in the domain "
                f"'current collector', but {symbol} has domain {domain}"
            )
        # Replace keys with "left" and "right" as appropriate for 1D meshes
        if isinstance(mesh, pybamm.SubMesh1D):
            # send boundary conditions applied on the tabs to "left" or "right"
            # depending on the tab location stored in the mesh
            for tab in ["negative tab", "positive tab"]:
                if any(tab in side for side in bcs):
                    bcs[mesh.tabs[tab]] = bcs.pop(tab)
            # if there was a tab at either end, then the boundary conditions
            # have now been set on "left" and "right" as required by the spatial
            # method, so there is no need to further modify the bcs dict
            if "left" in bcs and "right" in bcs:
                pass
            # if both tabs are located at z=0 then the "right" boundary condition
            # (at z=1) is the condition for "no tab"
            elif "left" in bcs:
                bcs["right"] = bcs.pop("no tab")
            # else if both tabs are located at z=1, the "left" boundary condition
            # (at z=0) is the condition for "no tab"
            else:
                bcs["left"] = bcs.pop("no tab")

        return bcs

    def process_rhs_and_algebraic(
        self, model: pybamm.BaseModel
    ) -> tuple[
        dict[pybamm.Symbol, pybamm.Symbol],
        pybamm.Symbol,
        dict[pybamm.Symbol, pybamm.Symbol],
        pybamm.Symbol,
    ]:
        """Discretise model equations - differential ('rhs') and algebraic.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            Model to dicretise. Must have attributes rhs, initial_conditions and
            boundary_conditions (all dicts of {variable: equation})

        Returns
        -------
        tuple
            Tuple of processed_rhs (dict of processed differential equations),
            processed_concatenated_rhs, processed_algebraic (dict of processed algebraic
            equations) and processed_concatenated_algebraic

        """

        # Discretise right-hand sides, passing domain from variable
        processed_rhs = self.process_dict(model.rhs)

        # Concatenate rhs into a single state vector
        # Need to concatenate in order as the ordering of equations could be different
        # in processed_rhs and model.rhs
        processed_concatenated_rhs = self._concatenate_in_order(processed_rhs)

        # Discretise and concatenate algebraic equations
        processed_algebraic = self.process_dict(model.algebraic)

        # Concatenate algebraic into a single state vector
        # Need to concatenate in order as the ordering of equations could be different
        # in processed_algebraic and model.algebraic
        processed_concatenated_algebraic = self._concatenate_in_order(
            processed_algebraic
        )

        return (
            processed_rhs,
            processed_concatenated_rhs,
            processed_algebraic,
            processed_concatenated_algebraic,
        )

    def create_mass_matrix(self, model: pybamm.BaseModel) -> pybamm.Matrix | None:
        """Creates mass matrix of the discretised model.
        Note that the model is assumed to be of the form M*y_dot = f(t,y), where
        M is the (possibly singular) mass matrix.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            Discretised model. Must have attributes rhs, initial_conditions and
            boundary_conditions (all dicts of {variable: equation})

        Returns
        -------
        :class:`pybamm.Matrix`
            The mass matrix
        """
        mass_list = []

        # get a list of model rhs variables that are sorted according to
        # where they are in the state vector
        rhs_variables: list[pybamm.Symbol] = list(model.rhs)

        def slice_start(var: pybamm.Symbol) -> slice:
            return self.y_slices[var][0]

        sorted_model_variables = sorted(rhs_variables, key=slice_start)

        # Process mass matrices for the differential equations
        for var in sorted_model_variables:
            if var.domain == []:
                mass = 1.0
            else:
                mass = (
                    self.spatial_methods[var.domain[0]]
                    .mass_matrix(var, self.bcs)
                    .entries
                )
            mass_list.append(mass)

        # Create lumped mass matrix (of zeros) of the correct shape for the
        # discretised algebraic equations
        if model.algebraic.keys():
            mass_algebraic_size = model.concatenated_algebraic.shape[0]
            mass_algebraic = csr_matrix((mass_algebraic_size, mass_algebraic_size))
            mass_list.append(mass_algebraic)

        # Create block diagonal (sparse) mass matrix (if model is not empty)
        N_rhs = len(model.rhs)
        N_alg = len(model.algebraic)

        if N_rhs > 0 or N_alg > 0:
            # If every block were dense, block_diag would return a sparse array,
            # not a matrix, and a 0D domain's mass matrix is dense
            blocks = [csr_matrix(mass) for mass in mass_list]
            mass_matrix = pybamm.Matrix(block_diag(blocks, format="csr"))
        else:
            mass_matrix = None

        return mass_matrix

    def _pre_process_variables(
        self,
        variables: dict[str, pybamm.Symbol],
        initial_conditions: Mapping[pybamm.Symbol, pybamm.Symbol],
        comparable_variables: dict[str, pybamm.Symbol] | None = None,
    ) -> dict[str, pybamm.Symbol]:
        """
        Pre-process variables before discretisation. This involves:
        - ensuring that all the state variables are included in the variables,
          any missing are added
        - checking, by symbol identity, that state variables already present are
          the state variables themselves. ``comparable_variables`` holds the
          expressions at the same processing stage as the keys (default:
          ``variables``).

        Parameters
        ----------
        variables : dict
            Dictionary of variables to pre-process
        initial_conditions : dict
            Dictionary of initial conditions

        Returns
        -------
        dict
            Pre-processed variables (copy of input variables with any missing state)

        Raises
        ------
        :class:`pybamm.ModelError`
            If any state variable names are already included but with
            incorrect expressions
        """
        if comparable_variables is None:
            comparable_variables = variables
        new_variables = dict(variables)
        for var in initial_conditions:
            if var.name not in new_variables:
                new_variables[var.name] = var
            elif var.name in comparable_variables:
                existing_var = comparable_variables[var.name]
                if existing_var != var:
                    raise pybamm.ModelError(
                        f"Variable '{var.name}' should have expression "
                        f"'{var}', but has expression '{existing_var}'"
                    )
        return new_variables

    def process_dict(
        self, var_eqn_dict: Mapping[_KeyT, pybamm.Symbol], ics: bool = False
    ) -> dict[_KeyT, pybamm.Symbol]:
        """Discretise a dictionary of {variable: equation}, broadcasting if necessary
        (can be model.rhs, model.algebraic, model.initial_conditions or
        model.variables).

        Parameters
        ----------
        var_eqn_dict : dict
            Equations ({variable: equation} dict) to dicretise
            (can be model.rhs, model.algebraic, model.initial_conditions or
            model.variables)
        ics : bool, optional
            Whether the equations are initial conditions. If True, the equations are
            scaled by the reference value of the variable, if given

        Returns
        -------
        new_var_eqn_dict : dict
            Discretised equations

        """
        return {
            k: self.process_equation(k, v, ics=ics) for k, v in var_eqn_dict.items()
        }

    def process_equation(
        self, name: pybamm.Symbol | str, eqn: pybamm.Symbol, ics: bool = False
    ) -> pybamm.Symbol:
        """Discretise a dictionary of {variable: equation}, broadcasting if necessary
        (can be model.rhs, model.algebraic, model.initial_conditions or
        model.variables).

        Parameters
        ----------
        var_eqn_dict : dict
            Equations ({variable: equation} dict) to dicretise
            (can be model.rhs, model.algebraic, model.initial_conditions or
            model.variables)
        ics : bool, optional
            Whether the equations are initial conditions. If True, the equations are
            scaled by the reference value of the variable, if given

        Returns
        -------
        processed_eqn
            Discretised equation

        """
        # Broadcast if the equation evaluates to a number (e.g. Scalar)
        if np.prod(eqn.shape_for_testing) == 1 and not isinstance(name, str):
            if name.domain == []:
                eqn = eqn * pybamm.Vector([1])
            else:
                eqn = pybamm.FullBroadcast(eqn, broadcast_domains=name.domains)

        pybamm.logger.debug(f"Discretise {name!r}")

        processed_eqn = self.process_symbol(eqn)
        reference = getattr(name, "reference", 0)
        if ics and reference != 0:
            processed_eqn = processed_eqn - self.process_symbol(
                pybamm.convert_to_symbol(reference)
            )

        # Calculate scale if the key has a scale
        scale = getattr(name, "scale", 1)
        if scale != 1:
            processed_eqn = processed_eqn / self.process_symbol(
                pybamm.convert_to_symbol(scale)
            )

        return processed_eqn

    def process_symbol(self, symbol: pybamm.Symbol) -> pybamm.Symbol:
        """Discretise operators in model equations.
        If a symbol has already been discretised, the stored value is returned.

        Parameters
        ----------
        symbol : :class:`pybamm.expression_tree.symbol.Symbol`
            Symbol to discretise

        Returns
        -------
        :class:`pybamm.expression_tree.symbol.Symbol`
            Discretised symbol

        """
        return pybamm.tree_map(
            self._discretise_node,
            symbol,
            cache=self._discretised_symbols,
            is_leaf=self._discretises_own_children,
        )

    # classes whose handler discretises what it needs itself (see is_leaf)
    _self_discretising: ClassVar[tuple[type[pybamm.Symbol], ...]] = ()
    # Each entry has a different symbol type, checked by _register_handler.
    _handlers: ClassVar[dict[type[pybamm.Symbol], DiscretisationHandler[Any]]] = {}

    @classmethod
    def _handler_for(
        cls, symbol_class: type[_SymbolT]
    ) -> DiscretisationHandler[_SymbolT]:
        return cls._handlers[cls._registered_base(symbol_class)]

    @classmethod
    @functools.cache
    def _registered_base(cls, symbol_class: type[pybamm.Symbol]) -> type[pybamm.Symbol]:
        for klass in symbol_class.__mro__:
            if klass in cls._handlers:
                return klass
        raise pybamm.DiscretisationError(  # pragma: no cover
            f"No discretisation handler registered for {symbol_class.__name__}"
        )

    @classmethod
    def _discretises_own_children(cls, symbol: pybamm.Symbol) -> bool:
        """Symbols whose handler builds and discretises its own expressions rather
        than receiving discretised children (the ``is_leaf`` of the tree map)."""
        return isinstance(symbol, cls._self_discretising)

    def _discretise_node(
        self, symbol: pybamm.Symbol, new_leaves: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        """Discretise one node given its discretised children; the callback for
        :func:`pybamm.tree_map`."""
        if symbol._domains["primary"] and self.bcs:
            # If boundary conditions are provided, need to check for BCs on tabs
            key_id = next(iter(self.bcs.keys()))
            if LEGACY_TAB_SIDES & set(self.bcs[key_id].keys()):
                self.bcs[key_id] = self.check_tab_conditions(symbol, self.bcs[key_id])
        handler = self._handler_for(type(symbol))
        if isinstance(symbol, pybamm.Variable | pybamm.VariableDot):
            disc_children = new_leaves
        else:
            disc_children = new_leaves[: len(symbol._children)]
        discretised_symbol = handler(self, symbol, disc_children)
        discretised_symbol.test_shape()
        # a discretised node keeps its symbol's domains, and processed variables read
        # the meshes of those domains off the result
        discretised_symbol = discretised_symbol.with_domains(symbol)
        if not any(symbol._domains.values()):
            return discretised_symbol
        return discretised_symbol.with_meshes(self._require_mesh(), symbol._domains)

    def _spatial_method_of(self, symbol: pybamm.Symbol) -> pybamm.SpatialMethod | None:
        """The spatial method of a symbol's primary domain (None if it has none)."""
        domain = symbol._domains["primary"]
        if not domain:
            return None
        return self.spatial_methods[domain[0]]

    def _require_spatial_method(self, symbol: pybamm.Symbol) -> pybamm.SpatialMethod:
        """The spatial method of the symbol's primary domain, which must exist."""
        spatial_method = self._spatial_method_of(symbol)
        if spatial_method is None:
            raise pybamm.DiscretisationError(
                f"No spatial method for {symbol.name!r}, which has no primary domain"
            )
        return spatial_method

    # -- handlers ---------------------------------------------------------

    def _disc_default(
        self, symbol: pybamm.Symbol, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        # leaves such as scalars, arrays and state vectors are already discrete
        return symbol

    def _disc_children_copy(
        self, symbol: pybamm.Symbol, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        return symbol.create_copy(list(disc_children))

    def _disc_binary(
        self, symbol: pybamm.BinaryOperator, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        spatial_method = self._spatial_method_of(symbol)
        left, right = symbol._children
        disc_left, disc_right = disc_children
        # A scalar diffusion coefficient becomes an identity-like vector field
        if isinstance(spatial_method, pybamm.FiniteVolume2D):
            n_components = 2
        elif isinstance(spatial_method, pybamm.FiniteVolumeUnstructured):
            n_components = self._require_mesh()[symbol.domain[0]].dimension
        else:
            n_components = None
        if n_components is not None:
            if isinstance(left, pybamm.Scalar) and isinstance(
                right, pybamm.VectorField | pybamm.Gradient
            ):
                left = pybamm.VectorField(*[left] * n_components)
                disc_left = pybamm.VectorField(*[disc_left] * n_components)
            elif isinstance(right, pybamm.Scalar) and isinstance(
                left, pybamm.VectorField | pybamm.Gradient
            ):
                right = pybamm.VectorField(*[right] * n_components)
                disc_right = pybamm.VectorField(*[disc_right] * n_components)
        if symbol.domain == []:
            if isinstance(disc_left, pybamm.VectorField) or isinstance(
                disc_right, pybamm.VectorField
            ):
                return self._process_vector_field_binary(symbol, disc_left, disc_right)
            return pybamm.simplify_if_constant(
                symbol.create_copy(new_children=[disc_left, disc_right])
            )
        return self._require_spatial_method(symbol).process_binary_operators(
            symbol, left, right, disc_left, disc_right
        )

    def _disc_average(
        self, symbol: pybamm._BaseAverage, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        # Create a new Integral operator and process it
        child = symbol.orphans[0]
        if isinstance(symbol, pybamm.SizeAverage):
            R = symbol.integration_variable[0]
            f_a_dist = symbol.f_a_dist
            # take average using Integral and distribution f_a_dist
            average = pybamm.Integral(f_a_dist * child, R) / pybamm.Integral(
                f_a_dist, R
            )
        else:
            x = symbol.integration_variable
            v = pybamm.ones_like(child)
            average = pybamm.Integral(child, x) / pybamm.Integral(v, x)
        return self.process_symbol(average)

    def _disc_unary_default(
        self, symbol: pybamm.UnaryOperator, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        (disc_child,) = disc_children
        if isinstance(disc_child, pybamm.VectorField):
            new_comps = [
                symbol.create_copy(new_children=[c]) for c in disc_child.components
            ]
            return pybamm.VectorField(
                *new_comps, disc_state_vector=disc_child.disc_state_vector
            )
        return symbol.create_copy(new_children=[disc_child])

    def _child_spatial_method(
        self, symbol: pybamm.UnaryOperator
    ) -> pybamm.SpatialMethod:
        return self.spatial_methods[symbol.child.domain[0]]

    def _disc_gradient(
        self, symbol: pybamm.Gradient, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        return self._child_spatial_method(symbol).gradient(
            symbol.child, disc_children[0], self.bcs
        )

    def _disc_divergence(
        self, symbol: pybamm.Divergence, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        child = symbol.child
        if child.domain != []:
            child_spatial_method = self.spatial_methods[child.domain[0]]
            # Intercept div(grad(u)) and div(D*grad(u)) before processing
            # children, to avoid the expensive Green-Gauss gradient assembly.
            if isinstance(child_spatial_method, pybamm.FiniteVolumeUnstructured):
                grad_sym = None
                coeff_sym = None
                if isinstance(child, pybamm.Gradient):
                    grad_sym = child
                    coeff_sym = pybamm.Scalar(1)
                elif isinstance(child, pybamm.Multiplication):
                    left_c, right_c = child.children
                    if isinstance(right_c, pybamm.Gradient):
                        grad_sym, coeff_sym = right_c, left_c
                    elif isinstance(left_c, pybamm.Gradient):
                        grad_sym, coeff_sym = left_c, right_c
                if grad_sym is not None and coeff_sym is not None:
                    return child_spatial_method.div_D_grad(
                        symbol,
                        grad_sym.child,
                        self.process_symbol(coeff_sym),
                        self.process_symbol(grad_sym.child),
                        self.bcs,
                    )
        return self._child_spatial_method(symbol).divergence(
            child, self.process_symbol(child), self.bcs
        )

    def _disc_laplacian(
        self, symbol: pybamm.Laplacian, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        return self._child_spatial_method(symbol).laplacian(
            symbol.child, disc_children[0], self.bcs
        )

    def _disc_gradient_squared(
        self, symbol: pybamm.GradientSquared, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        return self._child_spatial_method(symbol).gradient_squared(
            symbol.child, disc_children[0], self.bcs
        )

    def _disc_mass(
        self, symbol: pybamm.Mass, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        return self._child_spatial_method(symbol).mass_matrix(symbol.child, self.bcs)

    def _disc_boundary_mass(
        self, symbol: pybamm.BoundaryMass, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        spatial_method = self._child_spatial_method(symbol)
        if (
            type(spatial_method).boundary_mass_matrix
            is pybamm.SpatialMethod.boundary_mass_matrix
        ):
            raise pybamm.DiscretisationError(
                f"{type(spatial_method).__name__} does not implement "
                f"boundary_mass_matrix, which {symbol.name!r} needs"
            )
        return spatial_method.boundary_mass_matrix(symbol.child, self.bcs)

    def _disc_indefinite_integral(
        self,
        symbol: pybamm.IndefiniteIntegral,
        disc_children: tuple[pybamm.Symbol, ...],
    ) -> pybamm.Symbol:
        return self._child_spatial_method(symbol).indefinite_integral(
            symbol.child, disc_children[0], "forward"
        )

    def _disc_backward_indefinite_integral(
        self,
        symbol: pybamm.BackwardIndefiniteIntegral,
        disc_children: tuple[pybamm.Symbol, ...],
    ) -> pybamm.Symbol:
        return self._child_spatial_method(symbol).indefinite_integral(
            symbol.child, disc_children[0], "backward"
        )

    def _disc_integral(
        self, symbol: pybamm.Integral, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        integral_spatial_method = self.spatial_methods[
            symbol.integration_variable[0].domain[0]
        ]
        out = integral_spatial_method.integral(
            symbol.child,
            disc_children[0],
            symbol._integration_dimension,
            symbol.integration_variable,
        )
        return out.with_domains(symbol)

    def _disc_definite_integral_vector(
        self,
        symbol: pybamm.DefiniteIntegralVector,
        disc_children: tuple[pybamm.Symbol, ...],
    ) -> pybamm.Symbol:
        spatial_method = self._child_spatial_method(symbol)
        if (
            type(spatial_method).definite_integral_matrix
            is pybamm.SpatialMethod.definite_integral_matrix
        ):
            raise pybamm.DiscretisationError(
                f"{type(spatial_method).__name__} does not implement "
                f"definite_integral_matrix, which {symbol.name!r} needs"
            )
        return spatial_method.definite_integral_matrix(
            symbol.child, vector_type=symbol.vector_type
        )

    def _disc_one_dimensional_integral(
        self,
        symbol: pybamm.OneDimensionalIntegral,
        disc_children: tuple[pybamm.Symbol, ...],
    ) -> pybamm.Symbol:
        spatial_method = self.spatial_methods[symbol.integration_domain[0]]
        if (
            type(spatial_method).one_dimensional_integral
            is pybamm.SpatialMethod.one_dimensional_integral
        ):
            raise pybamm.DiscretisationError(
                f"{type(spatial_method).__name__} does not implement "
                f"one_dimensional_integral, which {symbol.name!r} needs"
            )
        return spatial_method.one_dimensional_integral(
            symbol,
            symbol.child,
            disc_children[0],
            symbol.integration_domain,
            symbol.direction,
        )

    def _disc_boundary_integral(
        self, symbol: pybamm.BoundaryIntegral, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        return self._child_spatial_method(symbol).boundary_integral(
            symbol.child, disc_children[0], symbol.region
        )

    def _disc_broadcast(
        self, symbol: pybamm.Broadcast, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        # Broadcast new_child to the domain specified by symbol.domain
        # Different discretisations may broadcast differently
        return self._require_spatial_method(symbol).broadcast(
            disc_children[0], symbol.domains, symbol.broadcast_type
        )

    def _disc_delta_function(
        self, symbol: pybamm.DeltaFunction, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        return self._require_spatial_method(symbol).delta_function(
            symbol, disc_children[0]
        )

    def _disc_boundary_operator(
        self, symbol: pybamm.BoundaryOperator, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        # if boundary operator applied on "negative tab" or "positive tab" *and*
        # the mesh is 1D then change side to "left" or "right" as appropriate
        if symbol.side in ["negative tab", "positive tab"]:
            mesh = self._require_mesh()[symbol.children[0].domain[0]]
            if isinstance(mesh, pybamm.SubMesh1D):
                symbol = symbol._replace(side=mesh.tabs[symbol.side])
        spatial_method = self._child_spatial_method(symbol)
        use_bcs = spatial_method.options["extrapolation"]["use bcs"]
        # Boundary conditions are keyed by variable, so a time derivative has none
        if use_bcs and symbol.child.has_symbol_of_classes(pybamm.VariableDot):
            raise NotImplementedError(
                "Boundary values and fluxes of time derivatives are not implemented "
                "with the 'use bcs' extrapolation option"
            )
        return spatial_method.boundary_value_or_flux(symbol, disc_children[0], self.bcs)

    def _disc_evaluate_at(
        self, symbol: pybamm.EvaluateAt, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        position = symbol.position
        if not isinstance(position, pybamm.Scalar):
            raise pybamm.DiscretisationError(
                f"EvaluateAt needs a number for its position, not {position!r}"
            )
        return self._child_spatial_method(symbol).evaluate_at(
            symbol, disc_children[0], position
        )

    def _disc_upwind_downwind_2d(
        self, symbol: pybamm.UpwindDownwind2D, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        spatial_method = self._require_spatial_method(symbol)
        method = type(spatial_method).upwind_or_downwind
        # FiniteVolume implements only the 1D operator.
        if (
            method is pybamm.SpatialMethod.upwind_or_downwind
            or method is pybamm.FiniteVolume.upwind_or_downwind
        ):
            raise pybamm.DiscretisationError(
                f"{type(spatial_method).__name__} does not implement "
                f"upwind_or_downwind for two dimensions, which {symbol.name!r} needs"
            )
        return spatial_method.upwind_or_downwind(
            symbol.child,
            disc_children[0],
            self.bcs,
            symbol.lr_direction,
            symbol.tb_direction,
        )

    def _disc_node_to_edge_2d(
        self, symbol: pybamm.NodeToEdge2D, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        spatial_method = self._require_spatial_method(symbol)
        method = type(spatial_method).node_to_edge
        # FiniteVolume implements only the 1D operator.
        if (
            method is pybamm.SpatialMethod.node_to_edge
            or method is pybamm.FiniteVolume.node_to_edge
        ):
            raise pybamm.DiscretisationError(
                f"{type(spatial_method).__name__} does not implement "
                f"node_to_edge, which {symbol.name!r} needs"
            )
        return spatial_method.node_to_edge(
            disc_children[0], method="arithmetic", direction=symbol.direction
        )

    def _disc_upwind_downwind(
        self, symbol: pybamm.UpwindDownwind, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        direction: Literal["upwind", "downwind"]
        if symbol.name == "upwind":
            direction = "upwind"
        elif symbol.name == "downwind":
            direction = "downwind"
        else:
            raise pybamm.DiscretisationError(
                f"Cannot discretise {symbol.name!r}: upwinding goes 'upwind' or "
                "'downwind'"
            )
        spatial_method = self._require_spatial_method(symbol)
        method = type(spatial_method).upwind_or_downwind
        # FiniteVolume2D implements only the 2D operator.
        if (
            method is pybamm.SpatialMethod.upwind_or_downwind
            or method is pybamm.FiniteVolume2D.upwind_or_downwind
        ):
            raise pybamm.DiscretisationError(
                f"{type(spatial_method).__name__} does not implement "
                f"upwind_or_downwind, which {symbol.name!r} needs"
            )
        return spatial_method.upwind_or_downwind(
            symbol.child, disc_children[0], self.bcs, direction
        )

    def _disc_not_constant(
        self, symbol: pybamm.NotConstant, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        # After discretisation, we can make the symbol constant
        return disc_children[0]

    def _disc_component(
        self, symbol: pybamm.Component, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        (disc_child,) = disc_children
        if not isinstance(disc_child, pybamm.VectorField):
            raise pybamm.DiscretisationError(
                "Component can only be applied to a VectorField"
            )
        if not 0 <= symbol.index < disc_child.n_components:
            raise pybamm.DiscretisationError(
                f"Component index {symbol.index} is out of range for a "
                f"VectorField with {disc_child.n_components} components"
            )
        return disc_child.components[symbol.index]

    def _disc_norm(
        self, symbol: pybamm.Norm, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        (disc_child,) = disc_children
        if not isinstance(disc_child, pybamm.VectorField):
            raise pybamm.DiscretisationError(
                "Norm can only be applied to a VectorField"
            )
        return sum(c**2 for c in disc_child.components) ** 0.5

    def _disc_magnitude(
        self, symbol: pybamm.Magnitude, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        (disc_child,) = disc_children
        if not isinstance(disc_child, pybamm.VectorField):
            raise pybamm.DiscretisationError(
                "Magnitude can only be applied to a vector field"
            )
        direction = symbol.direction
        if direction == "lr":
            return disc_child.lr_field
        elif direction == "tb":
            return disc_child.tb_field
        else:
            raise pybamm.DiscretisationError("Invalid direction")

    def _disc_variable_dot(
        self, symbol: pybamm.VariableDot, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        scale, *_ = disc_children
        # Multiply by the symbol's scale so that the state vector is of order 1;
        # the constant reference drops out of the time derivative
        return scale * pybamm.StateVectorDot(
            *self.y_slices[symbol.get_variable()],
            domains=symbol.domains,
        )

    def _disc_variable(
        self, symbol: pybamm.Variable, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        scale, reference, *_ = disc_children
        # check_well_posedness usually catches this, but not without debug_mode
        try:
            y_slices = self.y_slices[symbol]
        except KeyError as error:
            raise pybamm.ModelError(
                f"No key set for variable '{symbol.name}'. Make sure it is included in either "
                "model.rhs or model.algebraic in an unmodified form "
                "(e.g. not Broadcasted)"
            ) from error
        # Add symbol's reference and multiply by the symbol's scale
        # so that the state vector is of order 1
        return reference + scale * pybamm.StateVector(*y_slices, domains=symbol.domains)

    def _disc_spatial_variable(
        self, symbol: pybamm.SpatialVariable, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        return self._require_spatial_method(symbol).spatial_variable(symbol)

    def _disc_concatenation_variable(
        self,
        symbol: pybamm.ConcatenationVariable,
        disc_children: tuple[pybamm.Symbol, ...],
    ) -> pybamm.Symbol:
        # create new children without scale and reference
        # the scale and reference will be applied to the concatenation instead
        new_children = []
        old_y_slices = self.y_slices.copy()
        for child in symbol.children:
            child_no_scale = child.create_copy(scale=1, reference=0)
            self.y_slices[child_no_scale] = self.y_slices[child]
            new_children.append(self.process_symbol(child_no_scale))
        self.y_slices = old_y_slices
        new_symbol = self._require_spatial_method(symbol).concatenation(new_children)
        # apply scale to the whole concatenation
        return self.process_symbol(symbol.reference) + (
            self.process_symbol(symbol.scale) * new_symbol
        )

    def _disc_concatenation(
        self, symbol: pybamm.Concatenation, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        spatial_method = self._spatial_method_of(symbol)
        if spatial_method is None:
            # A concatenation without a domain, as a NumpyConcatenation always is, needs no
            # mesh: its discretised children join as they are
            return self._disc_children_copy(symbol, disc_children)
        return spatial_method.concatenation(list(disc_children))

    def _disc_input_parameter(
        self, symbol: pybamm.InputParameter, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        if symbol.domain != []:
            expected_size = self._get_variable_size(symbol)
        else:
            expected_size = None
        if symbol._expected_size is not None:
            expected_size = symbol._expected_size
        return pybamm.InputParameter(
            symbol.name, symbol.domain, expected_size=expected_size
        )

    def _disc_coupled_variable(
        self, symbol: pybamm.CoupledVariable, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        raise pybamm.DiscretisationError(
            f"CoupledVariable '{symbol.name}' was not resolved before discretisation. "
            "Ensure the variable exists in model.variables."
        )

    def _disc_constant(
        self, symbol: pybamm.Constant, disc_children: tuple[pybamm.Symbol, ...]
    ) -> pybamm.Symbol:
        # after discretisation we just care about the value, not the name
        return self.process_symbol(pybamm.Scalar(symbol.value))

    def _process_vector_field_binary(
        self,
        symbol: pybamm.BinaryOperator,
        disc_left: pybamm.Symbol,
        disc_right: pybamm.Symbol,
    ) -> pybamm.Symbol:
        """Broadcast a scalar side, then apply ``symbol`` component-wise."""
        if isinstance(disc_left, pybamm.VectorField) and isinstance(
            disc_right, pybamm.VectorField
        ):
            if disc_left.n_components != disc_right.n_components:
                raise pybamm.DiscretisationError(
                    f"Cannot combine VectorFields with {disc_left.n_components} and "
                    f"{disc_right.n_components} components"
                )
            n = disc_left.n_components
        elif isinstance(disc_left, pybamm.VectorField):
            n = disc_left.n_components
            disc_right = pybamm.VectorField(*[disc_right] * n)
        elif isinstance(disc_right, pybamm.VectorField):
            n = disc_right.n_components
            disc_left = pybamm.VectorField(*[disc_left] * n)
        else:
            raise pybamm.DiscretisationError(
                "A vector field binary needs at least one VectorField side"
            )
        new_comps = [
            pybamm.simplify_if_constant(
                symbol.create_copy(
                    new_children=[disc_left.components[k], disc_right.components[k]]
                )
            )
            for k in range(n)
        ]
        if disc_left.disc_state_vector is not None:
            disc_state_vector = disc_left.disc_state_vector
        else:
            disc_state_vector = disc_right.disc_state_vector
        return pybamm.VectorField(*new_comps, disc_state_vector=disc_state_vector)

    def concatenate(
        self, *symbols: pybamm.Symbol, sparse: bool = False
    ) -> pybamm.Symbol:
        if sparse:
            return pybamm.SparseStack(*symbols)
        else:
            return pybamm.numpy_concatenation(*symbols)

    def _concatenate_in_order(
        self,
        var_eqn_dict: dict[pybamm.Symbol, pybamm.Symbol],
        check_complete: bool = False,
        sparse: bool = False,
    ) -> pybamm.Symbol:
        """
        Concatenate a dictionary of {variable: equation} using self.y_slices

        The keys/variables in `var_eqn_dict` must be the same as the ids in
        `self.y_slices`.
        The resultant concatenation is ordered according to the ordering of the slice
        values in `self.y_slices`

        Parameters
        ----------
        var_eqn_dict : dict
            Equations ({variable: equation} dict) to dicretise
        check_complete : bool, optional
            Whether to check keys in var_eqn_dict against self.y_slices. Default
            is False
        sparse : bool, optional
            If True the concatenation will be a :class:`pybamm.SparseStack`. If
            False the concatenation will be a :class:`pybamm.NumpyConcatenation`.
            Default is False

        Returns
        -------
        var_eqn_dict : dict
            Discretised right-hand side equations

        """
        # Unpack symbols in variables that are concatenations of variables
        unpacked_variables = set()
        for symbol in var_eqn_dict:
            unpacked_variables.add(symbol)
            if isinstance(symbol, pybamm.ConcatenationVariable):
                unpacked_variables.update(symbol.children)

        # Check keys from the given var_eqn_dict against self.y_slices
        if check_complete and unpacked_variables != self.y_slices.keys():
            given_variable_names = [v.name for v in var_eqn_dict]
            raise pybamm.ModelError(
                "Initial conditions are insufficient. Only "
                f"provided for {given_variable_names} "
            )

        # sort equations according to slices
        def slice_start(item: tuple[pybamm.Symbol, pybamm.Symbol]) -> slice:
            return self.y_slices[item[0]][0]

        return self.concatenate(
            *(eq for _, eq in sorted(var_eqn_dict.items(), key=slice_start)),
            sparse=sparse,
        )

    def check_model(self, model: pybamm.BaseModel) -> None:
        """Perform some basic checks to make sure the discretised model makes sense."""
        self.check_initial_conditions(model)

    def check_initial_conditions(self, model: pybamm.BaseModel) -> None:
        # Check initial conditions are a numpy array
        # Individual
        for var, eqn in model.initial_conditions.items():
            ic_eval = eqn.evaluate(t=0, inputs="shape test")
            if not isinstance(ic_eval, np.ndarray):
                raise pybamm.ModelError(
                    "initial conditions must be numpy array after discretisation but "
                    f"they are {type(ic_eval)} for variable '{var}'."
                )

            # Initial conditions and bounds that depend on inputs are not known yet
            if eqn.has_symbol_of_classes(pybamm.InputParameter):
                continue
            if not isinstance(var, (pybamm.Variable, pybamm.ConcatenationVariable)):
                raise pybamm.ModelError(
                    "initial condition key must be a Variable or "
                    f"ConcatenationVariable to check its bounds, not {type(var)}"
                )
            lower = _evaluate_bound(var.bounds[0], -np.inf)
            upper = _evaluate_bound(var.bounds[1], np.inf)
            if not (np.all(lower <= ic_eval) and np.all(ic_eval <= upper)):
                raise pybamm.ModelError(
                    "initial condition is outside of variable bounds "
                    f"{var.bounds} for variable '{var}'."
                )

        # Check initial conditions and model equations have the same shape
        # Individual
        for var in model.rhs:
            if model.rhs[var].shape != model.initial_conditions[var].shape:
                raise pybamm.ModelError(
                    "rhs and initial conditions must have the same shape after "
                    "discretisation but rhs.shape = "
                    f"{model.rhs[var].shape} and initial_conditions.shape = {model.initial_conditions[var].shape} for variable '{var}'."
                )
        for var in model.algebraic:
            if model.algebraic[var].shape != model.initial_conditions[var].shape:
                raise pybamm.ModelError(
                    "algebraic and initial conditions must have the same shape after "
                    "discretisation but algebraic.shape = "
                    f"{model.algebraic[var].shape} and initial_conditions.shape = {model.initial_conditions[var].shape} for variable '{var}'."
                )

    def is_variable_independent(
        self, var: pybamm.Symbol, all_vars_in_eqns: Container[pybamm.Variable]
    ) -> bool:
        pybamm.logger.verbose("Removing independent blocks.")
        if not isinstance(var, pybamm.Variable):
            return False

        this_var_is_independent = var not in all_vars_in_eqns
        not_in_y_slices = var not in self.y_slices
        not_in_discretised = var not in self._discretised_symbols
        is_0D = len(var.domain) == 0
        this_var_is_independent = (
            this_var_is_independent and not_in_y_slices and not_in_discretised and is_0D
        )
        return this_var_is_independent

    def remove_independent_variables_from_rhs(
        self, model: pybamm.BaseModel
    ) -> pybamm.BaseModel:
        unpacker = pybamm.SymbolUnpacker(pybamm.Variable)
        eqns_to_check = itertools.chain(
            model.rhs.values(),
            model.algebraic.values(),
            (x[side][0] for x in model.boundary_conditions.values() for side in x),
            # only check children of variables, this will skip the variable itself
            # and catch any other cases
            (
                child
                for var in model.variables_matching_keys().values()
                for child in var.children
            ),
            (event.expression for event in model.events),
        )
        all_vars_in_eqns = unpacker.unpack_list_of_symbols(eqns_to_check)

        vars_to_update: dict[str, pybamm.Symbol] = {}
        for var in list(model.rhs.keys()):
            # a model needs at least one differential equation to solve
            if len(model.rhs) <= 1:
                break
            if not self.is_variable_independent(var, all_vars_in_eqns):
                continue
            pybamm.logger.info(f"removing variable {var} from rhs")
            _rhs = model.rhs.pop(var)
            _initial_condition = model.initial_conditions.pop(var)
            explicit_integral = pybamm.ExplicitTimeIntegral(_rhs, _initial_condition)
            # Collect variables to update in _variables_processed
            # Do NOT modify model.variables - only update _variables_processed
            vars_to_update[var.name] = explicit_integral
            # edge case where a variable appears
            # in variables twice under different names
            vars_to_update.update(
                {
                    key: explicit_integral
                    for key, value in model.variables_matching_keys().items()
                    if value == var
                }
            )

        model.update_processed_variables(vars_to_update)
        return model


def _register_handler(
    symbol_class: type[_SymbolT], handler: DiscretisationHandler[_SymbolT]
) -> None:
    """Register a handler for a symbol class and its subclasses."""
    Discretisation._handlers[symbol_class] = handler


_register_handler(pybamm.Symbol, Discretisation._disc_default)
_register_handler(pybamm.BinaryOperator, Discretisation._disc_binary)
_register_handler(pybamm._BaseAverage, Discretisation._disc_average)
_register_handler(pybamm.UnaryOperator, Discretisation._disc_unary_default)
_register_handler(pybamm.Gradient, Discretisation._disc_gradient)
_register_handler(pybamm.Divergence, Discretisation._disc_divergence)
_register_handler(pybamm.Laplacian, Discretisation._disc_laplacian)
_register_handler(pybamm.GradientSquared, Discretisation._disc_gradient_squared)
_register_handler(pybamm.Mass, Discretisation._disc_mass)
_register_handler(pybamm.BoundaryMass, Discretisation._disc_boundary_mass)
_register_handler(pybamm.IndefiniteIntegral, Discretisation._disc_indefinite_integral)
_register_handler(
    pybamm.BackwardIndefiniteIntegral, Discretisation._disc_backward_indefinite_integral
)
_register_handler(pybamm.Integral, Discretisation._disc_integral)
_register_handler(
    pybamm.DefiniteIntegralVector, Discretisation._disc_definite_integral_vector
)
_register_handler(
    pybamm.OneDimensionalIntegral, Discretisation._disc_one_dimensional_integral
)
_register_handler(pybamm.BoundaryIntegral, Discretisation._disc_boundary_integral)
_register_handler(pybamm.Broadcast, Discretisation._disc_broadcast)
_register_handler(pybamm.DeltaFunction, Discretisation._disc_delta_function)
_register_handler(pybamm.BoundaryOperator, Discretisation._disc_boundary_operator)
_register_handler(pybamm.EvaluateAt, Discretisation._disc_evaluate_at)
_register_handler(pybamm.UpwindDownwind2D, Discretisation._disc_upwind_downwind_2d)
_register_handler(pybamm.NodeToEdge2D, Discretisation._disc_node_to_edge_2d)
_register_handler(pybamm.UpwindDownwind, Discretisation._disc_upwind_downwind)
_register_handler(pybamm.NotConstant, Discretisation._disc_not_constant)
_register_handler(pybamm.Component, Discretisation._disc_component)
_register_handler(pybamm.Norm, Discretisation._disc_norm)
_register_handler(pybamm.Magnitude, Discretisation._disc_magnitude)
_register_handler(pybamm.Function, Discretisation._disc_children_copy)
_register_handler(pybamm.Conditional, Discretisation._disc_children_copy)
_register_handler(pybamm.VariableDot, Discretisation._disc_variable_dot)
_register_handler(pybamm.Variable, Discretisation._disc_variable)
_register_handler(pybamm.SpatialVariable, Discretisation._disc_spatial_variable)
_register_handler(
    pybamm.ConcatenationVariable, Discretisation._disc_concatenation_variable
)
_register_handler(pybamm.Concatenation, Discretisation._disc_concatenation)
_register_handler(pybamm.InputParameter, Discretisation._disc_input_parameter)
_register_handler(pybamm.CoupledVariable, Discretisation._disc_coupled_variable)
_register_handler(pybamm.TensorField, Discretisation._disc_children_copy)
_register_handler(pybamm.Constant, Discretisation._disc_constant)

Discretisation._self_discretising = (
    pybamm._BaseAverage,
    pybamm.ConcatenationVariable,
    pybamm.Constant,
    pybamm.Divergence,
)
