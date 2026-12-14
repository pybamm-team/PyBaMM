#ifndef PYBAMM_IDAKLU_PRECONDITIONER_HPP
#define PYBAMM_IDAKLU_PRECONDITIONER_HPP

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include <pybind11/critical_section.h>
#include <pybind11/pybind11.h>

#include <sundials/sundials_context.h>
#include <sundials/sundials_linearsolver.h>

namespace py = pybind11;

/* Major ABI version: must equal PRECONDITIONER_ABI_VERSION in pybamm-core's preconditioner/ffi.rs. */
#define PYBAMM_RUST_PRECONDITIONER_ABI_VERSION 1

/* A capsule holding a block analysis nothing has claimed, and the name its owner renames it to. */
#define PYBAMM_RUST_ANALYSIS_CAPSULE "pybamm.rust.block_analysis"
#define PYBAMM_RUST_CLAIMED_ANALYSIS_CAPSULE "pybamm.rust.block_analysis.claimed"

extern "C" {

struct PybammRustAnalysisHandle;

/* Mirrors `PreconditionerTable` in ffi.rs; entries are only appended within a version. */
typedef struct PybammRustPreconditionerTable {
  uint32_t abi_version;
  uint32_t size;
  void (*release)(PybammRustAnalysisHandle *);
  int64_t (*n_states)(const void *);
  void *(*create)(const void *);
  void (*destroy)(void *);
  /* 0 on success, 1 on a singular block, negative on an error */
  int (*setup)(void *, const double *, int64_t);
  int (*solve)(void *, const double *, double *);
} PybammRustPreconditionerTable;

/* Mirrors `BlockAnalysisHandle` in ffi.rs. */
struct PybammRustAnalysisHandle {
  const PybammRustPreconditionerTable *table;
  void *analysis;
};

}  // extern "C"

/**
 * @brief A preconditioner for the iteration matrix dF/dy - cj M, from pybamm's Rust core
 * block analysis and applied through its C table
 */
class Preconditioner {
public:
  explicit Preconditioner(std::shared_ptr<PybammRustAnalysisHandle> analysis)
      : analysis_(std::move(analysis)) {
    preconditioner_ = analysis_->table->create(analysis_->analysis);
    if (preconditioner_ == nullptr) {
      throw std::runtime_error("the block preconditioner could not be created");
    }
  }

  ~Preconditioner() { analysis_->table->destroy(preconditioner_); }
  Preconditioner(const Preconditioner &) = delete;
  Preconditioner &operator=(const Preconditioner &) = delete;

  // Called from SUNDIALS' C frames, so failures are return codes, not exceptions.
  // Setup: 0 on success, 1 on a singular block, negative on an error
  int setup(const double *matrix_data, int64_t n) {
    return analysis_->table->setup(preconditioner_, matrix_data, n);
  }

  // z = P^-1 r (z and r may not alias); 0 on success
  int solve(const double *r, double *z) {
    return analysis_->table->solve(preconditioner_, r, z);
  }

private:
  std::shared_ptr<PybammRustAnalysisHandle> analysis_;
  void *preconditioner_ = nullptr;
};

/**
 * @brief Own the analysis in `capsule`, renaming it so the capsule no longer frees it; GIL held
 */
inline std::shared_ptr<PybammRustAnalysisHandle> claim_block_analysis(py::handle capsule) {
  PyObject *object = capsule.ptr();
  // Check and rename as one step, so two free-threaded callers cannot both claim it
  py::scoped_critical_section guard(capsule);
  if (!PyCapsule_IsValid(object, PYBAMM_RUST_ANALYSIS_CAPSULE)) {
    throw std::invalid_argument(
        std::string("pybammsolvers: the block preconditioner needs a '") +
        PYBAMM_RUST_ANALYSIS_CAPSULE + "' capsule, from pybamm.rust.BlockAnalysis.capsule(), "
        "got " + Py_TYPE(object)->tp_name + ".");
  }
  auto *handle = static_cast<PybammRustAnalysisHandle *>(
      PyCapsule_GetPointer(object, PYBAMM_RUST_ANALYSIS_CAPSULE));
  // Unclaimed until renamed, so a refused analysis is still freed by its capsule
  if (handle->table->abi_version != PYBAMM_RUST_PRECONDITIONER_ABI_VERSION ||
      handle->table->size < sizeof(PybammRustPreconditionerTable)) {
    throw std::invalid_argument(
        "pybammsolvers: the block preconditioner comes from a pybamm built for another "
        "pybammsolvers; reinstall matching versions.");
  }
  if (PyCapsule_SetName(object, PYBAMM_RUST_CLAIMED_ANALYSIS_CAPSULE) != 0) {
    throw py::error_already_set();
  }
  return std::shared_ptr<PybammRustAnalysisHandle>(
      handle, [](PybammRustAnalysisHandle *h) { h->table->release(h); });
}

/**
 * @brief A SUNDIALS direct linear solver that factors IDA's sparse (CSC)
 * iteration matrix with a preconditioner and applies it, so it is exact when
 * the preconditioner is.
 *
 * @param preconditioner Not owned; must outlive the linear solver
 */
SUNLinearSolver SUNLinSol_Preconditioner(Preconditioner *preconditioner, SUNContext sunctx);

#endif // PYBAMM_IDAKLU_PRECONDITIONER_HPP
