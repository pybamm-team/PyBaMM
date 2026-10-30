#include <vector>
#include <iostream>
#include <functional>
#include <optional>

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#include "idaklu_source/idaklu_solver.hpp"
#include "idaklu_source/BlockPreconditioner.hpp"
#include "idaklu_source/observe.hpp"
#include "idaklu_source/IDAKLUSolverGroup.hpp"
#include "idaklu_source/IdakluJax.hpp"
#include "idaklu_source/common.hpp"
#include "idaklu_source/Expressions/Casadi/CasadiFunctions.hpp"
#include "idaklu_source/Expressions/Rust/RustFunctions.hpp"
#include "idaklu_source/sundials_error_handler.hpp"
#include "idaklu_source/reduce.hpp"
#include "idaklu_source/StandaloneNewtonSolver.hpp"


casadi::Function generate_casadi_function(const std::string &data)
{
  return casadi::Function::deserialize(data);
}

namespace py = pybind11;

#ifdef PYBAMM_SHARED_CASADI
// The C++ object behind a Python casadi object, given int(obj.this); Python only
// exposes it as an integer, so the cast cannot be avoided
template <class T>
T *python_casadi_object(std::uintptr_t address)
{
  return reinterpret_cast<T *>(address);  // NOLINT(performance-no-int-to-ptr)
}

// address is the casadi::Function behind a Python casadi.Function (int(f.this)),
// from the same casadi library this extension links; the copy shares its node
casadi::Function shared_casadi_function(std::uintptr_t address)
{
  return *python_casadi_object<const casadi::Function>(address);
}

// Fill the casadi::DM behind a Python casadi.DM (int(dm.this)) with a CSC or CSR
// matrix, copying the buffers once instead of element by element through SWIG
void fill_casadi_dm_sparse(
  std::uintptr_t address, casadi_int nrow, casadi_int ncol,
  const py::array_t<casadi_int, py::array::c_style | py::array::forcecast> &indptr,
  const py::array_t<casadi_int, py::array::c_style | py::array::forcecast> &indices,
  const py::array_t<double, py::array::c_style | py::array::forcecast> &data,
  bool compressed_rows)
{
  const casadi_int *pointers = indptr.data();
  const casadi_int *index = indices.data();
  const double *values = data.data();
  const auto nnz = static_cast<std::size_t>(data.size());
  std::vector<casadi_int> colind, row;
  std::vector<double> nonzeros;
  if (compressed_rows) {
    // Transpose by counting sort; rows come out sorted within each column
    colind.assign(ncol + 1, 0);
    for (std::size_t k = 0; k < nnz; k++) {
      colind[index[k] + 1]++;
    }
    for (casadi_int j = 0; j < ncol; j++) {
      colind[j + 1] += colind[j];
    }
    std::vector<casadi_int> next(colind.begin(), colind.end() - 1);
    row.resize(nnz);
    nonzeros.resize(nnz);
    for (casadi_int i = 0; i < nrow; i++) {
      for (casadi_int k = pointers[i]; k < pointers[i + 1]; k++) {
        const casadi_int position = next[index[k]]++;
        row[position] = i;
        nonzeros[position] = values[k];
      }
    }
  } else {
    colind.assign(pointers, pointers + indptr.size());
    row.assign(index, index + nnz);
    nonzeros.assign(values, values + nnz);
  }
  *python_casadi_object<casadi::DM>(address) =
    casadi::DM(casadi::Sparsity(nrow, ncol, colind, row), nonzeros);
}

// As fill_casadi_dm_sparse, for a dense matrix given in column-major order
void fill_casadi_dm_dense(
  std::uintptr_t address, casadi_int nrow, casadi_int ncol,
  const py::array_t<double, py::array::c_style | py::array::forcecast> &data)
{
  std::vector<double> nonzeros(data.data(), data.data() + data.size());
  *python_casadi_object<casadi::DM>(address) =
    casadi::DM(casadi::Sparsity::dense(nrow, ncol), nonzeros);
}
#endif
namespace {

// Example block solver plugin (Jacobi) written against pybamm_block_solver.h,
// used to test the plugin interface
struct ExampleBlockSolver {
  std::vector<int64_t> diagonal;
  std::vector<double> inverse;
};

void *example_create(int64_t size, const int64_t *indptr, const int64_t *indices,
                     const char *) {
  auto *solver = new ExampleBlockSolver;
  solver->diagonal.assign(size, -1);
  solver->inverse.assign(size, 0.0);
  for (int64_t c = 0; c < size; c++) {
    for (int64_t e = indptr[c]; e < indptr[c + 1]; e++) {
      if (indices[e] == c) solver->diagonal[c] = e;
    }
  }
  return solver;
}

int example_setup(void *context, const double *values) {
  auto *solver = static_cast<ExampleBlockSolver *>(context);
  for (size_t i = 0; i < solver->inverse.size(); i++) {
    const int64_t e = solver->diagonal[i];
    if (e < 0 || values[e] == 0.0) return 1;
    solver->inverse[i] = 1.0 / values[e];
  }
  return 0;
}

void example_solve(void *context, double *x) {
  const auto *solver = static_cast<ExampleBlockSolver *>(context);
  for (size_t i = 0; i < solver->inverse.size(); i++) x[i] *= solver->inverse[i];
}

void example_destroy(void *context) { delete static_cast<ExampleBlockSolver *>(context); }

pybamm_block_solver example_block_solver = {
  PYBAMM_BLOCK_SOLVER_ABI_VERSION, example_create, example_setup, example_solve,
  example_destroy};

}  // namespace

IDAKLUSolverGroup *create_casadi_solver_group(
  int number_of_states,
  int number_of_parameters,
  const CasadiFunctions::BaseFunctionType &rhs_alg,
  const CasadiFunctions::BaseFunctionType &jac_times_cjmass,
  const np_array_int &jac_times_cjmass_colptrs,
  const np_array_int &jac_times_cjmass_rowvals,
  const int jac_times_cjmass_nnz,
  const int jac_bandwidth_lower,
  const int jac_bandwidth_upper,
  const CasadiFunctions::BaseFunctionType &jac_action,
  const CasadiFunctions::BaseFunctionType &mass_action,
  const CasadiFunctions::BaseFunctionType &sens,
  const CasadiFunctions::BaseFunctionType &events,
  const int number_of_events,
  const np_array &rhs_alg_id,
  const np_array &atol_np,
  double rel_tol,
  int inputs_length,
  const std::vector<CasadiFunctions::BaseFunctionType*>& var_fcns,
  const std::vector<CasadiFunctions::BaseFunctionType*>& dvar_dy_fcns,
  const std::vector<CasadiFunctions::BaseFunctionType*>& dvar_dp_fcns,
  py::dict py_opts,
  const CasadiFunctions::BaseFunctionType &alg_res,
  const CasadiFunctions::BaseFunctionType &alg_jac,
  const CasadiFunctions::BaseFunctionType &upsampling_fcn,
  const std::vector<bool> &events_read_yp,
  const py::object &precompute)
{
  // Optional: from the stacked inputs to values fixed for a solve
  const auto precompute_fn = precompute.is_none()
    ? CasadiFunctions::BaseFunctionType()
    : precompute.cast<CasadiFunctions::BaseFunctionType>();
  auto setup_opts = SetupOptions(py_opts);
  auto solver_opts = SolverOptions(py_opts);

  std::optional<SerializedCasadiFunctions> serialized_fcns;
  if (setup_opts.num_solvers > 1) {
    serialized_fcns = serialize_casadi_functions(
      rhs_alg,
      jac_times_cjmass,
      jac_action,
      mass_action,
      sens,
      events,
      alg_res,
      alg_jac,
      upsampling_fcn,
      var_fcns,
      dvar_dy_fcns,
      dvar_dp_fcns);
  }

  std::vector<std::unique_ptr<IDAKLUSolver>> solvers;
  solvers.reserve(setup_opts.num_solvers);
  for (int i = 0; i < setup_opts.num_solvers; i++) {
    auto functions = std::make_unique<CasadiFunctions>(
      rhs_alg,
      jac_times_cjmass,
      jac_times_cjmass_nnz,
      jac_bandwidth_lower,
      jac_bandwidth_upper,
      jac_times_cjmass_rowvals,
      jac_times_cjmass_colptrs,
      inputs_length,
      jac_action,
      mass_action,
      sens,
      events,
      number_of_states,
      number_of_events,
      number_of_parameters,
      var_fcns,
      dvar_dy_fcns,
      dvar_dp_fcns,
      setup_opts,
      serialized_fcns ? &*serialized_fcns : nullptr,
      alg_res,
      alg_jac,
      upsampling_fcn,
      events_read_yp,
      precompute_fn
    );
    solvers.emplace_back(
      std::unique_ptr<IDAKLUSolver>(
        create_idaklu_solver(
          std::move(functions),
          number_of_parameters,
          jac_times_cjmass_colptrs,
          jac_times_cjmass_rowvals,
          jac_times_cjmass_nnz,
          jac_bandwidth_lower,
          jac_bandwidth_upper,
          number_of_events,
          rhs_alg_id,
          atol_np,
          rel_tol,
          inputs_length,
          solver_opts,
          setup_opts
        )
      )
    );
  }

  return new IDAKLUSolverGroup(
    std::move(solvers), number_of_states, number_of_parameters, inputs_length);
}

// One IDAKLU solver per Rust evaluator, each sized from its evaluator's own function table.
// A scalar leads: without pybind11 headers, CodeQL parses a leading `py::object` as a variable initialiser
IDAKLUSolverGroup *create_rust_solver_group(
    double rel_tol,
    const py::sequence &rust_evaluators,
    const np_array &atol_np,
    py::dict py_opts,
    bool algebraic_subblock
) {
    auto setup_opts = SetupOptions(py_opts);
    auto solver_opts = SolverOptions(py_opts);

    const int num_solvers = setup_opts.num_solvers;
    const int n_evaluators = static_cast<int>(py::len(rust_evaluators));
    if (n_evaluators != num_solvers) {
        throw std::invalid_argument(
            "rust_evaluators holds " + std::to_string(n_evaluators) +
            " evaluator(s) but num_solvers is " + std::to_string(num_solvers) +
            "; each solver needs its own evaluator.");
    }

    std::vector<std::unique_ptr<IDAKLUSolver>> solvers;
    solvers.reserve(num_solvers);
    int number_of_states = 0;
    int number_of_sens_params = 0;
    int number_of_inputs = 0;
    for (int i = 0; i < num_solvers; i++) {
        // One evaluator per solver: they share the compiled tape but not their scratch.
        auto functions = std::make_unique<RustFunctions>(
            pybamm_rust_detail::claim_evaluator(rust_evaluators[i]), setup_opts,
            algebraic_subblock);
        const int n_states = functions->number_of_states;
        const int n_sens_params = functions->number_of_parameters;
        const int n_inputs = static_cast<int>(functions->inputs.size());
        if (i == 0) {
            number_of_states = n_states;
            number_of_sens_params = n_sens_params;
            number_of_inputs = n_inputs;
            // IDA reads one tolerance per state.
            if (atol_np.size() != n_states) {
                throw std::invalid_argument(
                    "atol has length " + std::to_string(atol_np.size()) +
                    " but the Rust model has " + std::to_string(n_states) + " states.");
            }
        } else if (n_states != number_of_states || n_sens_params != number_of_sens_params ||
                   n_inputs != number_of_inputs) {
            // The group sizes every solver's results from the first evaluator's counts.
            throw std::invalid_argument(
                "rust_evaluators must share one model's state, input and sensitivity counts, "
                "but evaluator " + std::to_string(i) + " differs from evaluator 0.");
        }

        // Read before `functions` moves into the solver.
        const np_array_int colptrs(
            static_cast<py::ssize_t>(functions->jac_times_cjmass_colptrs.size()),
            functions->jac_times_cjmass_colptrs.data());
        const np_array_int rowvals(
            static_cast<py::ssize_t>(functions->jac_times_cjmass_rowvals.size()),
            functions->jac_times_cjmass_rowvals.data());
        const np_array ids(static_cast<py::ssize_t>(n_states), functions->state_ids().data());
        const int nnz = functions->number_of_nnz;
        const int bandwidth_lower = functions->jac_bandwidth_lower;
        const int bandwidth_upper = functions->jac_bandwidth_upper;
        const int n_events = functions->number_of_events;

        solvers.emplace_back(
            std::unique_ptr<IDAKLUSolver>(
                create_idaklu_solver(
                    std::move(functions),
                    n_sens_params,
                    colptrs, rowvals, nnz,
                    bandwidth_lower, bandwidth_upper,
                    n_events,
                    ids, atol_np, rel_tol,
                    n_inputs,
                    solver_opts, setup_opts
                )
            )
        );
    }

    return new IDAKLUSolverGroup(
        std::move(solvers), number_of_states, number_of_sens_params, number_of_inputs);
}

PYBIND11_MAKE_OPAQUE(std::vector<np_array>);
PYBIND11_MAKE_OPAQUE(std::vector<np_array_realtype>);
PYBIND11_MAKE_OPAQUE(std::vector<Solution>);

PYBIND11_MODULE(idaklu, m)
{
  m.doc() = "sundials solvers"; // optional module docstring

  py::bind_vector<std::vector<np_array>>(m, "VectorNdArray");
  py::bind_vector<std::vector<np_array_realtype>>(m, "VectorRealtypeNdArray");
  py::bind_vector<std::vector<Solution>>(m, "VectorSolution");

  py::class_<IDAKLUSolverGroup>(m, "IDAKLUSolverGroup")
  .def("solve", &IDAKLUSolverGroup::solve,
    "perform a solve",
    py::arg("t_eval"),
    py::arg("t_interp"),
    py::arg("y0"),
    py::arg("yp0"),
    py::arg("inputs"),
    py::arg("logger") = py::none(),
    py::kw_only(),
    py::arg("pbar") = np_array(),
    py::return_value_policy::take_ownership);

  m.def("example_block_solver", []() {
    return py::capsule(static_cast<void *>(&example_block_solver),
                       PYBAMM_BLOCK_SOLVER_CAPSULE);
  }, "Capsule of an example block solver plugin (Jacobi), for tests");

  py::class_<BlockAnalysis, std::shared_ptr<BlockAnalysis>>(m, "BlockAnalysis")
    .def(py::init([](const py::dict &tree,
                     py::array_t<int64_t, py::array::c_style | py::array::forcecast> indptr,
                     py::array_t<int64_t, py::array::c_style | py::array::forcecast> indices) {
      return std::make_shared<BlockAnalysis>(
        tree, IndexVector(indptr.data(), indptr.data() + indptr.size()),
        IndexVector(indices.data(), indices.data() + indices.size()));
    }), "Analyse a preconditioner tree against the iteration matrix's CSC pattern",
       py::arg("tree"), py::arg("indptr"), py::arg("indices"))
    .def_property_readonly("exact", &BlockAnalysis::exact,
       "Whether applying the tree solves the linear system exactly")
    .def_property_readonly("read_entries", [](const BlockAnalysis &self) {
      return py::array_t<int64_t>(self.read_entries.size(), self.read_entries.data());
    }, "Sorted positions of the iteration matrix's CSC data that the tree reads")
    .def_readonly("size", &BlockAnalysis::size);

  py::class_<BlockPreconditioner>(m, "BlockPreconditioner")
    .def(py::init([](std::shared_ptr<BlockAnalysis> analysis) {
      return std::make_unique<BlockPreconditioner>(analysis);
    }), py::arg("analysis"))
    .def("setup", [](BlockPreconditioner &self, np_array matrix_data) {
      return self.setup(matrix_data.data());
    }, "Set up from the iteration matrix's CSC data; 0 on success",
       py::arg("matrix_data"))
    .def("solve", [](BlockPreconditioner &self, np_array r) {
      np_array z(r.size());
      self.solve(r.data(), z.mutable_data());
      return z;
    }, "Apply the preconditioner: z = P^-1 r", py::arg("r"));

  m.def("create_casadi_solver_group", &create_casadi_solver_group,
    "Create a group of casadi idaklu solver objects",
    py::arg("number_of_states"),
    py::arg("number_of_parameters"),
    py::arg("rhs_alg"),
    py::arg("jac_times_cjmass"),
    py::arg("jac_times_cjmass_colptrs"),
    py::arg("jac_times_cjmass_rowvals"),
    py::arg("jac_times_cjmass_nnz"),
    py::arg("jac_bandwidth_lower"),
    py::arg("jac_bandwidth_upper"),
    py::arg("jac_action"),
    py::arg("mass_action"),
    py::arg("sens"),
    py::arg("events"),
    py::arg("number_of_events"),
    py::arg("rhs_alg_id"),
    py::arg("atol"),
    py::arg("rtol"),
    py::arg("inputs"),
    py::arg("var_fcns"),
    py::arg("dvar_dy_fcns"),
    py::arg("dvar_dp_fcns"),
    py::arg("options"),
    py::arg("alg_res"),
    py::arg("alg_jac"),
    py::arg("upsampling_fcn"),
    py::arg("events_read_yp") = std::vector<bool>{},
    py::arg("precompute") = py::none(),
    py::return_value_policy::take_ownership);

  m.def("create_rust_solver_group", &create_rust_solver_group,
      "Create a Rust-backed IDAKLU solver group",
      py::arg("rtol"),
      py::arg("rust_evaluators"),
      py::arg("atol"),
      py::arg("options"),
      py::arg("algebraic_subblock"),
      py::return_value_policy::take_ownership);

  m.def("observe", &observe,
    "Observe variables",
    py::arg("ts"),
    py::arg("ys"),
    py::arg("inputs"),
    py::arg("funcs"),
    py::arg("is_f_contiguous"),
    py::arg("shape"),
    py::return_value_policy::take_ownership);

  m.def("observe_hermite_interp", &observe_hermite_interp,
    "Observe and Hermite interpolate variables",
    py::arg("t_interp"),
    py::arg("ts"),
    py::arg("ys"),
    py::arg("yps"),
    py::arg("inputs"),
    py::arg("funcs"),
    py::arg("shape"),
    py::return_value_policy::take_ownership);

  m.def("generate_function", &generate_casadi_function,
    "Generate a casadi function",
    py::arg("string"),
    py::return_value_policy::take_ownership);

#ifdef PYBAMM_SHARED_CASADI
  m.attr("shares_python_casadi") = true;
  m.def("shared_function", &shared_casadi_function,
    "Share a Python casadi.Function, given int(f.this), without serialising it",
    py::arg("address"),
    py::return_value_policy::take_ownership);
  m.def("fill_casadi_dm_sparse", &fill_casadi_dm_sparse,
    "Fill a Python casadi.DM, given int(dm.this), with a CSC or CSR matrix",
    py::arg("address"), py::arg("nrow"), py::arg("ncol"),
    py::arg("indptr"), py::arg("indices"), py::arg("data"),
    py::arg("compressed_rows") = false);
  m.def("fill_casadi_dm_dense", &fill_casadi_dm_dense,
    "Fill a Python casadi.DM, given int(dm.this), with a column-major dense matrix",
    py::arg("address"), py::arg("nrow"), py::arg("ncol"), py::arg("data"));
#else
  m.attr("shares_python_casadi") = false;
#endif
  // The Rust evaluator ABI version this build reads, for diagnosing a refused evaluator.
  m.attr("rust_abi_version") = PYBAMM_RUST_ABI_VERSION;

  m.def("sundials_error_message", &sundials_error_message,
    "Get a human-readable message for a SUNDIALS error code",
    py::arg("flag"),
    py::return_value_policy::copy);

  // IdakluJax interface routines
  py::class_<IdakluJax>(m, "IdakluJax")
    .def(
      "register_callback_eval",
      &IdakluJax::register_callback_eval,
      "Register a callback for function evaluation",
      py::arg("callback")
    )
    .def(
      "register_callback_jvp",
      &IdakluJax::register_callback_jvp,
      "Register a callback for JVP evaluation",
      py::arg("callback")
    )
    .def(
      "register_callback_vjp",
      &IdakluJax::register_callback_vjp,
      "Register a callback for the VJP evaluation",
      py::arg("callback")
    )
    .def(
      "register_callbacks",
      &IdakluJax::register_callbacks,
      "Register callbacks for function evaluation, JVP evaluation, and VJP evaluation",
      py::arg("callback_eval"),
      py::arg("callback_jvp"),
      py::arg("callback_vjp")
    )
    .def(
      "get_index",
      &IdakluJax::get_index,
      "Get the index of the JAXified instance"
    );
  m.def(
    "create_idaklu_jax",
    &create_idaklu_jax,
    "Create an idaklu jax object"
  );
  m.def(
    "registrations",
    &Registrations
  );

  m.def("reduce_knots", &reduce_knots,
    "Streaming knot reduction on multi-segment solution data",
    py::arg("ts"), py::arg("ys"), py::arg("yps"),
    py::arg("atols"), py::arg("t_evals"),
    py::arg("rtol"),
    py::arg("hermite_reduction_factor"));

  py::class_<StandaloneNewtonSolver>(m, "StandaloneNewtonSolver")
    .def(py::init<casadi::Function, casadi::Function,
                  std::vector<sunrealtype>, sunrealtype, sunrealtype,
                  int, int, sunrealtype, bool, sunrealtype>(),
         py::arg("residual"), py::arg("jacobian"),
         py::arg("atol"), py::arg("rtol"), py::arg("step_tol"),
         py::arg("max_iter"), py::arg("max_backtracks"),
         py::arg("eps_newt"), py::arg("use_sparse"),
         py::arg("klu_pivot_tolerance") = 0.1)
    .def(py::init<py::object, std::vector<sunrealtype>, sunrealtype, sunrealtype,
                  int, int, sunrealtype, bool, sunrealtype>(),
         py::arg("rust_evaluator"),
         py::arg("atol"), py::arg("rtol"), py::arg("step_tol"),
         py::arg("max_iter"), py::arg("max_backtracks"),
         py::arg("eps_newt"), py::arg("use_sparse"),
         py::arg("klu_pivot_tolerance") = 0.1)
    .def("solve", &StandaloneNewtonSolver::solve,
         py::arg("t"), py::arg("y0"), py::arg("inputs"),
         py::arg("logger") = py::none(),
         py::return_value_policy::move)
    .def("solve_batch", &StandaloneNewtonSolver::solve_batch,
         py::arg("t_eval"), py::arg("y0_alg"), py::arg("inputs"),
         py::arg("logger") = py::none(),
         py::return_value_policy::move);

  // Registering the type is the whole job of this temporary
  (void)py::class_<casadi::Function>(m, "Function");

  py::class_<IDAKLUStats>(m, "SolverStats")
    .def_readonly("number_of_steps", &IDAKLUStats::nsteps)
    .def_readonly("number_of_residual_evaluations", &IDAKLUStats::nrevals)
    .def_readonly("number_of_linear_solver_setups", &IDAKLUStats::nlinsetups)
    .def_readonly("number_of_error_test_failures", &IDAKLUStats::netfails)
    .def_readonly("number_of_nonlinear_solver_iterations", &IDAKLUStats::nniters)
    .def_readonly("number_of_nonlinear_solver_fails", &IDAKLUStats::nncfails)
    .def_readonly("number_of_jacobian_evaluations", &IDAKLUStats::njevals)
    .def_readonly("number_of_linear_iterations", &IDAKLUStats::nliters)
    .def_readonly("number_of_linear_convergence_failures", &IDAKLUStats::nlcfails);

  py::class_<Solution>(m, "solution")
    .def_readwrite("t", &Solution::t)
    .def_readwrite("y", &Solution::y)
    .def_readwrite("yp", &Solution::yp)
    .def_readwrite("t_additive", &Solution::t_additive)
    .def_readwrite("yS", &Solution::yS)
    .def_readwrite("ypS", &Solution::ypS)
    .def_readwrite("y_init", &Solution::y_init)
    .def_readwrite("y_term", &Solution::y_term)
    .def_readwrite("yp_term", &Solution::yp_term)
    .def_readwrite("yS_init", &Solution::yS_init)
    .def_readwrite("yS_term", &Solution::yS_term)
    .def_readwrite("flag", &Solution::flag)
    .def_readonly("stats", &Solution::stats);

}
