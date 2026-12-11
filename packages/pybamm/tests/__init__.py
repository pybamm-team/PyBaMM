#
# Root of the tests module.
# Provides access to all shared functionality
#
from .integration.test_models.standard_model_tests import (
    StandardModelTest,
    OptimisationsTest,
)
from .integration.test_models.standard_output_tests import StandardOutputTests
from .integration.test_models.standard_output_comparison import StandardOutputComparison

from .unit.test_models.test_full_battery_models.test_lithium_ion.base_lithium_ion_tests import (
    BaseUnitTestLithiumIon,
)
from .unit.test_models.test_full_battery_models.test_lithium_ion.base_lithium_ion_half_cell_tests import (
    BaseUnitTestLithiumIonHalfCell,
)
from .integration.test_models.test_full_battery_models.test_lithium_ion.base_lithium_ion_tests import (
    BaseIntegrationTestLithiumIon,
)
from .integration.test_models.test_full_battery_models.test_lithium_ion.base_lithium_ion_half_cell_tests import (
    BaseIntegrationTestLithiumIonHalfCell,
)

from .shared import (
    assert_sub_solutions_meet,
    concatenated_states,
    DummyDiscretisationClass,
    get_mesh_for_testing,
    get_3d_mesh_for_testing,
    get_unit_3d_mesh_for_testing,
    get_mesh_for_testing_symbolic,
    get_mesh_for_testing_symbolic_concatenation,
    get_p2d_mesh_for_testing,
    get_size_distribution_mesh_for_testing,
    get_1p1d_mesh_for_testing,
    get_2p1d_mesh_for_testing,
    get_cylindrical_mesh_for_testing,
    get_spherical_mesh_for_testing_symbolic,
    get_cylindrical_mesh_for_testing_symbolic,
    get_discretisation_for_testing,
    get_p2d_discretisation_for_testing,
    get_size_distribution_disc_for_testing,
    function_test,
    multi_var_function_test,
    multi_var_function_cube_test,
    get_1p1d_discretisation_for_testing,
    get_2p1d_discretisation_for_testing,
    get_unit_2p1D_mesh_for_testing,
    get_cylindrical_discretisation_for_testing,
    get_base_model_with_battery_geometry,
    get_broken_input_model,
    get_secondary_unstructured_solution_for_testing,
    get_required_distribution_deps,
    get_optional_distribution_deps,
    get_present_optional_import_deps,
    no_internet_connection,
    assert_domain_equal,
    pickle_with_state,
    get_symbolic_length_discretisation_for_testing,
    assert_constant_matrix_factors,
    assert_symbolic_mesh_matches_numeric,
)
