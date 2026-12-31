#ifndef PYBAMM_IDAKLU_PRECONDITIONER_HPP
#define PYBAMM_IDAKLU_PRECONDITIONER_HPP

#include "common.hpp"
#include "Expressions/Rust/pybamm_rust_ffi.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

/**
 * @brief One solver's preconditioner for the iteration matrix dF/dy - cj M, in pybamm's
 * Rust core. A failed call into Rust throws.
 */
class Preconditioner {
public:
  /**
   * @param capsule From pybamm.rust.BlockAnalysis.preconditioner(), for this solver alone
   */
  explicit Preconditioner(py::object capsule) : capsule_(std::move(capsule)) {
    PyObject *object = capsule_.ptr();
    if (!PyCapsule_IsValid(object, PYBAMM_RUST_PRECONDITIONER_CAPSULE)) {
      throw std::invalid_argument(
          std::string("pybammsolvers: expected a '") + PYBAMM_RUST_PRECONDITIONER_CAPSULE +
          "' capsule, got " + Py_TYPE(object)->tp_name + ".");
    }
    void *handle = PyCapsule_GetPointer(object, PYBAMM_RUST_PRECONDITIONER_CAPSULE);
    pybamm_rust_detail::check_abi(handle, sizeof(PybammRustFfi));
    handle_ = static_cast<PybammRustPreconditioner *>(handle);
  }

  // The matrix's CSC data, for the caller to fill before setup
  double *matrix(int nnz) {
    return PYBAMM_RUST_BUFFER(*handle_, preconditioner_matrix, handle_, nnz);
  }

  // 0 on success, or 1, SUNDIALS' recoverable failure, if a block is singular
  int setup() { return PYBAMM_RUST_VALUE(*handle_, preconditioner_setup, handle_); }

  // z = P^-1 r
  void solve(N_Vector r, N_Vector z) {
    const int n = static_cast<int>(N_VGetLength(r));
    std::copy_n(N_VGetArrayPointer(r), n, vector(n));
    PYBAMM_RUST_CALL(*handle_, preconditioner_solve, handle_);
    std::copy_n(vector(n), n, N_VGetArrayPointer(z));
  }

private:
  double *vector(int n) {
    return PYBAMM_RUST_BUFFER(*handle_, preconditioner_vector, handle_, n);
  }

  py::object capsule_;  // owns the handle
  PybammRustPreconditioner *handle_;
};

#endif // PYBAMM_IDAKLU_PRECONDITIONER_HPP
