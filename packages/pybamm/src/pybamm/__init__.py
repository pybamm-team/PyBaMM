from pybamm.version import __version__

# Utility classes and methods
from .util import root_dir
from .util import Timer, TimerTime, FuzzyDict
from .util import (
    root_dir,
    load,
    is_constant_and_can_evaluate,
)
from .util import (
    get_parameters_filepath,
    has_jax,
    raise_jax_not_found,
    import_optional_dependency,
)
from .logger import logger, set_logging_level, get_new_logger
from .settings import settings
from .citations import Citations, citations, print_citations
from . import config

# Classes for the Expression Tree
from .expression_tree.tree_util import (
    TreeDef,
    rebuild,
    replace,
    tree_flatten,
    tree_map,
    tree_unflatten,
)
from .expression_tree.symbol import *
from .expression_tree.binary_operators import *
from .expression_tree.tracing import is_tracing, tracing
from .expression_tree.concatenations import *
from .expression_tree.array import Array, linspace, meshgrid
from .expression_tree.matrix import Matrix
from .expression_tree.unary_operators import *
from .expression_tree.averages import *
from .expression_tree.averages import _BaseAverage
from .expression_tree.broadcasts import *
from .expression_tree.functions import *
from .expression_tree.conditional import Conditional
from .expression_tree.interpolant import Interpolant
from .expression_tree.discrete_time_sum import *
from .expression_tree.input_parameter import InputParameter
from .expression_tree.parameter import Parameter, FunctionParameter
from .expression_tree.scalar import Scalar, Constant
from .expression_tree.variable import *
from .expression_tree.coupled_variable import *
from .expression_tree.independent_variable import *
from .expression_tree.independent_variable import t
from .expression_tree.vector import Vector
from .expression_tree.tensor_field import TensorField
from .expression_tree.vector_field import VectorField
from .expression_tree.state_vector import StateVectorBase, StateVector, StateVectorDot

from .expression_tree.exceptions import *

# Operations
from .expression_tree.operations.evaluate_python import (
    find_symbols,
    id_to_python_variable,
    to_python,
    EvaluatorPython,
)

from .expression_tree.operations.evaluate_python import EvaluatorJax
from .expression_tree.operations.evaluate_python import JaxCooMatrix

from .expression_tree.operations.jacobian import Jacobian
from .expression_tree.operations.unpack_symbols import SymbolUnpacker
from .expression_tree.operations.serialise import Serialise,ExpressionFunctionParameter
from .expression_tree.operations.regularise import RegulariseSqrtAndPower

# Model classes
from .models.base_model import BaseModel, ModelSolutionObservability
from .models.symbol_processor import SymbolProcessor
from .models.event import Event
from .models.event import EventType

# DiffSL export
from .expression_tree.operations.diffsl import DiffSLExport

# Battery models
from .models.full_battery_models.battery_model_options import BatteryModelOptions
from .models.full_battery_models.base_battery_model import BaseBatteryModel
from .models.full_battery_models import lead_acid
from .models.full_battery_models import lithium_ion
from .models.full_battery_models import equivalent_circuit
from .models.full_battery_models import sodium_ion

# Submodel classes
from .models.submodels.base_submodel import BaseSubModel

from .models.submodels import (
    active_material,
    convection,
    current_collector,
    electrolyte_conductivity,
    electrolyte_diffusion,
    electrode,
    external_circuit,
    interface,
    oxygen_diffusion,
    particle,
    porosity,
    thermal,
    transport_efficiency,
    particle_mechanics,
    equivalent_circuit_elements,
)
from .models.submodels.interface import kinetics
from .models.submodels.interface import sei
from .models.submodels.interface import lithium_plating
from .models.submodels.interface import interface_utilisation
from .models.submodels.interface import open_circuit_potential

# Geometry
from .geometry.geometry import Geometry
from .geometry.battery_geometry import battery_geometry

from .expression_tree.independent_variable import KNOWN_COORD_SYS
from .geometry import standard_spatial_vars

# Parameter classes and methods
from .parameters.parameter_values import (
    ParameterValues,
    scalarize_dict,
    arrayize_dict,
    serialize_parameter_value,
    deserialize_parameter_value,
)
from .parameters import constants
from .parameters.geometric_parameters import geometric_parameters, GeometricParameters
from .parameters.electrical_parameters import (
    electrical_parameters,
    ElectricalParameters,
)
from .parameters.thermal_parameters import thermal_parameters, ThermalParameters
from .parameters.lithium_ion_parameters import LithiumIonParameters
from .parameters.lead_acid_parameters import LeadAcidParameters
from .parameters.ecm_parameters import EcmParameters
from .parameters.size_distribution_parameters import *

# Mesh and Discretisation classes
from .discretisations.discretisation import Discretisation
from .discretisations.discretisation import has_bc_of_form
from .meshes.meshes import Mesh, SubMesh, MeshGenerator
from .meshes.zero_dimensional_submesh import SubMesh0D
from .meshes.one_dimensional_submeshes import (
    SubMesh1D,
    Uniform1DSubMesh,
    Exponential1DSubMesh,
    Chebyshev1DSubMesh,
    UserSupplied1DSubMesh,
    SpectralVolume1DSubMesh,
    SymmetricPolynomialGalerkin1DSubMesh,
    SymbolicUniform1DSubMesh,
)
from .meshes.two_dimensional_submeshes import (
    SubMesh2D,
    Uniform2DSubMesh,
)
from .meshes.scikit_fem_submeshes import (
    ScikitSubMesh2D,
    ScikitUniform2DSubMesh,
    ScikitExponential2DSubMesh,
    ScikitChebyshev2DSubMesh,
    UserSupplied2DSubMesh,
)

from .meshes.scikit_fem_submeshes_3d import (
    ScikitFemSubMesh3D,
    ScikitFemGenerator3D,
    UserSuppliedSubmesh3D,
)


from .meshes.unstructured_submesh import (
    UnstructuredSubMesh,
    UnstructuredMeshGenerator,
    UserSuppliedUnstructuredMesh,
    TaggedSubMeshGenerator,
    compute_interface_data,
)

# Serialisation
from .models.base_model import load_model

# Must stay after the Symbol/Event/Mesh/SubMesh imports above: serialise_kernel
# evaluates _KNOWN_BASES = (pybamm.Symbol, ...) at module import time.
from .expression_tree.operations.serialise_kernel import SerialisationError

# Spatial Methods
from .spatial_methods.spatial_method import SpatialMethod
from .spatial_methods.zero_dimensional_method import ZeroDimensionalSpatialMethod
from .spatial_methods.finite_volume import FiniteVolume
from .spatial_methods.finite_volume_2d import FiniteVolume2D
from .spatial_methods.spectral_volume import SpectralVolume
from .spatial_methods.symmetric_polynomial_galerkin import SymmetricPolynomialGalerkin
from .spatial_methods.scikit_finite_element import ScikitFiniteElement
from .spatial_methods.scikit_finite_element_3d import ScikitFiniteElement3D
from .spatial_methods.finite_volume_unstructured import FiniteVolumeUnstructured

# Solver classes
from .solvers.solution import (
    SolverStatistics,
    SolutionBase,
    Solution,
    EISSolution,
    EmptySolution,
    make_cycle_solution,
)
from .solvers.processed_variable_time_integral import ProcessedVariableTimeIntegral
from .solvers.processed_variable import ProcessedVariable, ProcessedVariable2DFVM, ProcessedVariableUnstructuredFVM, ProcessedVariableSecondaryUnstructuredFVM, ProcessedVariableVectorFieldUnstructuredFVM, process_variable
from .solvers.processed_variable_computed import ProcessedVariableComputed
from .solvers.processed_variable import ProcessedVariableUnstructured
from .solvers.summary_variable import SummaryVariables
from .solvers.base_solver import BaseSolver
from .solvers.dummy_solver import DummySolver
from .solvers.algebraic_solver import AlgebraicSolver
from .solvers.casadi_solver import CasadiSolver
from .solvers.casadi_algebraic_solver import CasadiAlgebraicSolver
from .solvers.scipy_solver import ScipySolver
from .solvers.composite_solver import CompositeSolver

from .solvers.jax_solver import JaxSolver
from .solvers.jax_bdf_solver import jax_bdf_integrate

from .solvers.idaklu_jax import IDAKLUJax
from .solvers.idaklu_solver import IDAKLUSolver
from .solvers.diffsol_solver import DiffsolSolver
from .solvers.nonlinear_solver import NonlinearSolver

# Private solver names used by BaseSolver.from_config
from .models.full_battery_models.lithium_ion.electrode_soh_algebraic_solver import (
    _ElectrodeSOHAlgebraicSolver as _ElectrodeSOHAlgebraicSolver,
    _ElectrodeSOHSimulationSolver as _ElectrodeSOHSimulationSolver,
)

# Experiments
from .experiment.experiment import Experiment
from . import experiment
from .experiment import step

# Plotting
from .plotting.quick_plot import QuickPlot, close_plots, QuickPlotAxes
from .plotting.plot import plot
from .plotting.plot2D import plot2D
from .plotting.plot_voltage_components import plot_voltage_components
from .plotting.plot_thermal_components import plot_thermal_components
from .plotting.plot_summary_variables import plot_summary_variables
from .plotting.dynamic_plot import dynamic_plot
from .plotting.plot_3d_cross_section import plot_3d_cross_section
from .plotting.plot_3d_heatmap import plot_3d_heatmap
from .plotting.plot_vtk import VTKQuickPlot
from .plotting.nyquist_plot import nyquist_plot
from .plotting.bode_plot import bode_plot
from .plotting.eis_plot import eis_plot

# Simulation
from .simulation import BaseSimulation, Simulation, EISSimulation, load_sim, is_notebook

# Batch Study
from .batch_study import BatchStudy

# Callbacks, telemetry, config
from . import callbacks, telemetry, config

# Pybamm Data manager using pooch
from .pybamm_data import DataLoader

from .dispatch import parameter_sets, Model

# Fix Casadi import
import os
import pathlib
import sysconfig

import casadi

os.environ["CASADIPATH"] = str(pathlib.Path(sysconfig.get_path("purelib")) / "casadi")

# CasADi 3.8 changed the result type of numpy functions applied to CasADi values
# (casadi#2959). Function nodes rely on the legacy types, so keep them.
try:
    casadi.GlobalOptions.setNumpyMode(-1)
except AttributeError:
    pass

__all__ = [
    "batch_study",
    "callbacks",
    "citations",
    "config",
    "discretisations",
    "experiment",
    "expression_tree",
    "geometry",
    "input",
    "logger",
    "meshes",
    "models",
    "parameters",
    "plotting",
    "settings",
    "simulation",
    "solvers",
    "spatial_methods",
    "telemetry",
    "type_definitions",
    "util",
    "version",
    "pybamm_data",
    "dispatch",
]

config.generate()
