#ifndef PYBAMM_IDAKLU_PRECONDITIONER_HPP
#define PYBAMM_IDAKLU_PRECONDITIONER_HPP

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include <pybind11/pybind11.h>

#include <sundials/sundials_context.h>
#include <sundials/sundials_linearsolver.h>

namespace py = pybind11;

/* Major ABI version: must equal PRECONDITIONER_ABI_VERSION in pybamm-core's preconditioner/ffi.rs. */
#define PYBAMM_RUST_PRECONDITIONER_ABI_VERSION 1

/* The name of a capsule holding a block analysis handle, which the capsule owns. */
#define PYBAMM_RUST_ANALYSIS_CAPSULE "pybamm.rust.block_analysis"

extern "C" {

struct PybammRustAnalysisHandle;

/* Mirrors `PreconditionerTable` in ffi.rs; entries are only appended within a version. */
typedef struct PybammRustPreconditionerTable {
  uint32_t abi_version;
  uint32_t size;
  /* A new handle sharing the analysis, released with `release` */
  PybammRustAnalysisHandle *(*share)(const PybammRustAnalysisHandle *);
  void (*release)(PybammRustAnalysisHandle *);
  void *(*create)(const PybammRustAnalysisHandle *);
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
    preconditioner_ = analysis_->table->create(analysis_.get());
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
 * @brief A share of the analysis in `capsule`, which keeps its own; GIL held
 */
inline std::shared_ptr<PybammRustAnalysisHandle> share_block_analysis(py::handle capsule) {
  PyObject *object = capsule.ptr();
  if (!PyCapsule_IsValid(object, PYBAMM_RUST_ANALYSIS_CAPSULE)) {
    throw std::invalid_argument(
        std::string("pybammsolvers: the block preconditioner needs a '") +
        PYBAMM_RUST_ANALYSIS_CAPSULE + "' capsule, from pybamm.rust.BlockAnalysis.capsule(), "
        "got " + Py_TYPE(object)->tp_name + ".");
  }
  auto *handle = static_cast<const PybammRustAnalysisHandle *>(
      PyCapsule_GetPointer(object, PYBAMM_RUST_ANALYSIS_CAPSULE));
  if (handle->table->abi_version != PYBAMM_RUST_PRECONDITIONER_ABI_VERSION ||
      handle->table->size < sizeof(PybammRustPreconditionerTable)) {
    throw std::invalid_argument(
        "pybammsolvers: the block preconditioner comes from a pybamm built for another "
        "pybammsolvers; reinstall matching versions.");
  }
  return std::shared_ptr<PybammRustAnalysisHandle>(
      handle->table->share(handle), [](PybammRustAnalysisHandle *h) { h->table->release(h); });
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
