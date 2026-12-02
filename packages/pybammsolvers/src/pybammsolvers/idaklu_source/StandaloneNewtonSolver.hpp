#ifndef PYBAMM_STANDALONE_NEWTON_SOLVER_HPP
#define PYBAMM_STANDALONE_NEWTON_SOLVER_HPP

#include "NonlinearSolver.hpp"
#include "Expressions/Casadi/CasadiFunctions.hpp"
#include "Expressions/Rust/pybamm_rust_ffi.h"
#include "common.hpp"
#include <cstdint>
#include <memory>
#include <utility>

/**
 * @brief NonlinearSystem backed by standalone Expression functions + SUNLinSol.
 *
 * Self-contained: no dependency on IDAKLUSolverOpenMP or IDA memory.
 * Residual signature: F(t, y_alg, inputs) -> res   (n_vars outputs)
 * Jacobian signature: J(t, y_alg, inputs) -> data   (COO or dense)
 */
class StandaloneAlgebraicSystem : public NonlinearSystem {
public:
  /**
   * @brief Construct from residual and Jacobian Expressions.
   * @param res_fn   Residual function F(t, y, inputs) -> res
   * @param jac_fn   Jacobian function J(t, y, inputs) -> data (COO)
   * @param n_vars   Number of algebraic variables (residual output length)
   * @param use_sparse Whether to use a sparse (KLU) linear solver
   * @param klu_pivot_tolerance KLU threshold partial pivoting tolerance
   */
  StandaloneAlgebraicSystem(
    std::unique_ptr<Expression> res_fn,
    std::unique_ptr<Expression> jac_fn,
    int n_vars,
    bool use_sparse,
    sunrealtype klu_pivot_tolerance);

  /**
   * @brief Casadi convenience constructor; delegates to the Expression ctor.
   */
  StandaloneAlgebraicSystem(
    const casadi::Function &res_fn,
    const casadi::Function &jac_fn,
    bool use_sparse,
    sunrealtype klu_pivot_tolerance);

  ~StandaloneAlgebraicSystem();

  int n_vars() const { return n_vars_; }

  void set_inputs(const sunrealtype* inputs_data, int inputs_len) {
    inputs_.assign(inputs_data, inputs_data + inputs_len);
  }

  void eval_residual(sunrealtype t, const sunrealtype* y,
                     sunrealtype* res) override;

  int solve_linear(sunrealtype t, const sunrealtype* y,
                   sunrealtype* res, sunrealtype* delta) override;

private:
  void BuildSparseResources(int jac_nnz);
  void BuildDenseResources();

  std::unique_ptr<Expression> res_;
  std::unique_ptr<Expression> jac_;
  int n_vars_;
  bool use_sparse_;
  sunrealtype klu_pivot_tolerance_;

  SUNContext sunctx_;
  SUNMatrix J_;
  SUNLinearSolver LS_;
  N_Vector res_nvec_;
  N_Vector delta_nvec_;

  int nnz_ = 0;
  std::vector<sunindextype> colptrs_;
  std::vector<sunindextype> rowvals_;
  std::vector<int> data_indices_;
  std::vector<sunrealtype> jac_buf_;
  std::vector<sunrealtype> inputs_;
};

/**
 * @brief Standalone Newton solver exposed to Python via pybind11.
 *
 * Owns a StandaloneAlgebraicSystem and NonlinearSolver. No IDA dependency.
 * Solves F(t, y, inputs) = 0 for y given an initial guess.
 */
class StandaloneNewtonSolver {
public:
  StandaloneNewtonSolver(
    const casadi::Function &residual_fn,
    const casadi::Function &jacobian_fn,
    const std::vector<sunrealtype>& atol,
    sunrealtype rtol,
    sunrealtype step_tol,
    int max_iter,
    int max_backtracks,
    sunrealtype epsNewt,
    bool use_sparse,
    sunrealtype klu_pivot_tolerance);

  /** @brief Rust-backed constructor, owning the evaluator `rust_evaluator` holds. */
  StandaloneNewtonSolver(
    const py::object& rust_evaluator,
    int n_rhs,
    int n_alg,
    const std::vector<expr_int>& jac_rows,
    const std::vector<expr_int>& jac_cols,
    const std::vector<sunrealtype>& atol,
    sunrealtype rtol,
    sunrealtype step_tol,
    int max_iter,
    int max_backtracks,
    sunrealtype epsNewt,
    bool use_sparse,
    sunrealtype klu_pivot_tolerance);

  /**
   * @brief Solve F(t, y, inputs) = 0 starting from y0.
   * @return (success, y_solution) with zero-copy numpy output.
   */
  std::pair<bool, np_array> solve(
    sunrealtype t,
    const np_array& y0_np,
    const np_array& inputs_np,
    py::object logger = py::none());

  /**
   * @brief Batch solve over multiple time points in a single C++ call.
   *
   * Each solve reuses the previous solution as the initial guess.
   * Stops at the first failure, whose column holds the failed iterate; the
   * later columns are NaN.
   *
   * @return (all_success, y_matrix) where y_matrix has shape (n_vars, n_times).
   */
  std::pair<bool, py::array_t<sunrealtype, py::array::f_style>> solve_batch(
    const np_array& t_eval_np,
    const np_array& y0_alg_np,
    const np_array& inputs_np,
    py::object logger = py::none());

private:
  // Declared first, so it outlives the expressions that borrow it.
  RustEvaluatorPtr rust_evaluator_;
  SolverLog log_;
  StandaloneAlgebraicSystem system_;
  NonlinearSolver solver_;
  int n_vars_;
  std::vector<sunrealtype> y_work_;
};

#endif // PYBAMM_STANDALONE_NEWTON_SOLVER_HPP
