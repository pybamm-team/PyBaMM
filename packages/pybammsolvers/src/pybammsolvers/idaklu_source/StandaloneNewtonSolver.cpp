#include "StandaloneNewtonSolver.hpp"

#include "Expressions/Rust/RustFunctions.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

// ────────────────────── StandaloneAlgebraicSystem ──────────────────────

StandaloneAlgebraicSystem::StandaloneAlgebraicSystem(
  std::unique_ptr<Expression> res_fn,
  std::unique_ptr<Expression> jac_fn,
  int n_vars,
  bool use_sparse,
  sunrealtype klu_pivot_tolerance)
  : res_(std::move(res_fn)),
    jac_(std::move(jac_fn)),
    n_vars_(n_vars),
    use_sparse_(use_sparse),
    klu_pivot_tolerance_(klu_pivot_tolerance),
    sunctx_(nullptr), J_(nullptr), LS_(nullptr),
    res_nvec_(nullptr), delta_nvec_(nullptr)
{
  SUNContext_Create(SUN_COMM_NULL, &sunctx_);

  res_nvec_ = N_VNew_Serial(n_vars_, sunctx_);
  delta_nvec_ = N_VNew_Serial(n_vars_, sunctx_);

  int jac_nnz = static_cast<int>(jac_->nnz_out());
  jac_buf_.resize(jac_nnz > 0 ? jac_nnz : n_vars_ * n_vars_);

  if (use_sparse_ && jac_nnz > 0) {
    BuildSparseResources(jac_nnz);
  } else {
    use_sparse_ = false;
    BuildDenseResources();
  }
}

StandaloneAlgebraicSystem::StandaloneAlgebraicSystem(
  const casadi::Function &res_fn,
  const casadi::Function &jac_fn,
  bool use_sparse,
  sunrealtype klu_pivot_tolerance)
  : StandaloneAlgebraicSystem(
      std::make_unique<CasadiFunction>(res_fn),
      std::make_unique<CasadiFunction>(jac_fn),
      static_cast<int>(res_fn.nnz_out(0)),
      use_sparse,
      klu_pivot_tolerance)
{}

StandaloneAlgebraicSystem::~StandaloneAlgebraicSystem() {
  if (res_nvec_) N_VDestroy(res_nvec_);
  if (delta_nvec_) N_VDestroy(delta_nvec_);
  if (LS_) SUNLinSolFree(LS_);
  if (J_) SUNMatDestroy(J_);
  if (sunctx_) SUNContext_Free(&sunctx_);
}

void StandaloneAlgebraicSystem::eval_residual(
  sunrealtype t, const sunrealtype* y, sunrealtype* res)
{
  res_->m_arg[0] = &t;
  res_->m_arg[1] = y;
  res_->m_arg[2] = inputs_.data();
  res_->m_res[0] = res;
  (*res_)();
}

int StandaloneAlgebraicSystem::solve_linear(
  sunrealtype t, const sunrealtype* y,
  sunrealtype* res, sunrealtype* delta)
{
  jac_->m_arg[0] = &t;
  jac_->m_arg[1] = y;
  jac_->m_arg[2] = inputs_.data();
  jac_->m_res[0] = jac_buf_.data();
  (*jac_)();

  if (use_sparse_) {
    sunrealtype* mat_data = SUNSparseMatrix_Data(J_);
    for (int i = 0; i < nnz_; i++)
      mat_data[i] = jac_buf_[data_indices_[i]];
  } else {
    sunrealtype* dense = SUNDenseMatrix_Data(J_);
    std::memset(dense, 0, n_vars_ * n_vars_ * sizeof(sunrealtype));
    for (int col = 0; col < n_vars_; col++) {
      for (auto k = colptrs_[col]; k < colptrs_[col + 1]; k++) {
        int row = rowvals_[k];
        dense[col * n_vars_ + row] = jac_buf_[data_indices_[k]];
      }
    }
  }

  int flag = SUNLinSolSetup(LS_, J_);
  if (flag != 0) return 1;

  sunrealtype* res_data = N_VGetArrayPointer(res_nvec_);
  sunrealtype* delta_data = N_VGetArrayPointer(delta_nvec_);
  std::memcpy(res_data, res, n_vars_ * sizeof(sunrealtype));

  flag = SUNLinSolSolve(LS_, J_, delta_nvec_, res_nvec_, SUN_RCONST(0.0));

  std::memcpy(delta, delta_data, n_vars_ * sizeof(sunrealtype));
  return flag;
}

void StandaloneAlgebraicSystem::BuildSparseResources(int jac_nnz) {
  const auto& rows = jac_->get_row();
  const auto& cols = jac_->get_col();
  int nnz_total = jac_nnz;

  // Build CSC from COO (same O(nnz) algorithm as AlgebraicICBuilder)
  std::vector<int> col_count(n_vars_ + 1, 0);
  for (int k = 0; k < nnz_total; k++)
    col_count[static_cast<int>(cols[k]) + 1]++;

  for (int c = 1; c <= n_vars_; c++)
    col_count[c] += col_count[c - 1];

  std::vector<int> sorted_row(nnz_total);
  std::vector<int> sorted_orig_idx(nnz_total);
  std::vector<int> pos(col_count);
  for (int k = 0; k < nnz_total; k++) {
    int c = static_cast<int>(cols[k]);
    int dest = pos[c]++;
    sorted_row[dest] = static_cast<int>(rows[k]);
    sorted_orig_idx[dest] = k;
  }

  colptrs_.resize(n_vars_ + 1);
  for (int c = 0; c <= n_vars_; c++)
    colptrs_[c] = static_cast<sunindextype>(col_count[c]);

  rowvals_.resize(nnz_total);
  data_indices_.resize(nnz_total);
  for (int i = 0; i < nnz_total; i++) {
    rowvals_[i] = static_cast<sunindextype>(sorted_row[i]);
    data_indices_[i] = sorted_orig_idx[i];
  }
  nnz_ = nnz_total;

  J_ = SUNSparseMatrix(n_vars_, n_vars_, nnz_, CSC_MAT, sunctx_);
  sunindextype* jp = SUNSparseMatrix_IndexPointers(J_);
  sunindextype* jr = SUNSparseMatrix_IndexValues(J_);
  for (int i = 0; i <= n_vars_; i++) jp[i] = colptrs_[i];
  for (int i = 0; i < nnz_; i++) jr[i] = rowvals_[i];

  LS_ = SUNLinSol_KLU(delta_nvec_, J_, sunctx_);
  configure_klu(LS_, klu_pivot_tolerance_);
}

void StandaloneAlgebraicSystem::BuildDenseResources() {
  const auto& rows = jac_->get_row();
  const auto& cols = jac_->get_col();
  int nnz_total = static_cast<int>(jac_->nnz_out());

  // Build CSC structure for dense scatter
  std::vector<int> col_count(n_vars_ + 1, 0);
  for (int k = 0; k < nnz_total; k++)
    col_count[static_cast<int>(cols[k]) + 1]++;
  for (int c = 1; c <= n_vars_; c++)
    col_count[c] += col_count[c - 1];

  std::vector<int> sorted_row(nnz_total);
  std::vector<int> sorted_orig_idx(nnz_total);
  std::vector<int> pos(col_count);
  for (int k = 0; k < nnz_total; k++) {
    int c = static_cast<int>(cols[k]);
    int dest = pos[c]++;
    sorted_row[dest] = static_cast<int>(rows[k]);
    sorted_orig_idx[dest] = k;
  }

  colptrs_.resize(n_vars_ + 1);
  for (int c = 0; c <= n_vars_; c++)
    colptrs_[c] = static_cast<sunindextype>(col_count[c]);

  rowvals_.resize(nnz_total);
  data_indices_.resize(nnz_total);
  for (int i = 0; i < nnz_total; i++) {
    rowvals_[i] = static_cast<sunindextype>(sorted_row[i]);
    data_indices_[i] = sorted_orig_idx[i];
  }
  nnz_ = nnz_total;

  J_ = SUNDenseMatrix(n_vars_, n_vars_, sunctx_);
  LS_ = SUNLinSol_Dense(delta_nvec_, J_, sunctx_);
}

// ────────────────────── StandaloneNewtonSolver ──────────────────────

StandaloneNewtonSolver::StandaloneNewtonSolver(
  const casadi::Function &residual_fn,
  const casadi::Function &jacobian_fn,
  const std::vector<sunrealtype>& atol,
  sunrealtype rtol,
  sunrealtype step_tol,
  int max_iter,
  int max_backtracks,
  sunrealtype epsNewt,
  bool use_sparse,
  sunrealtype klu_pivot_tolerance)
  : system_(residual_fn, jacobian_fn, use_sparse, klu_pivot_tolerance),
    solver_(system_, system_.n_vars(), atol.data(), rtol, step_tol,
            max_iter, max_backtracks, epsNewt),
    n_vars_(system_.n_vars()),
    y_work_(n_vars_)
{
  solver_.set_log(&log_);
}

namespace {

// `solver_` reads one tolerance per algebraic variable as it initialises.
int checked_atol_width(const std::vector<sunrealtype>& atol, int n_alg) {
  if (atol.size() != static_cast<size_t>(n_alg)) {
    throw std::invalid_argument(
      "pybammsolvers: atol has length " + std::to_string(atol.size()) +
      " but n_alg is " + std::to_string(n_alg) + ".");
  }
  return n_alg;
}

}  // namespace

StandaloneNewtonSolver::StandaloneNewtonSolver(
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
  sunrealtype klu_pivot_tolerance)
  : rust_evaluator_(pybamm_rust_detail::claim_evaluator(rust_evaluator)),
    system_(
      std::make_unique<RustNewtonResExpression>(borrow(rust_evaluator_), n_rhs, n_alg),
      std::make_unique<RustNewtonJacExpression>(
        borrow(rust_evaluator_), n_rhs, n_alg,
        static_cast<int>(jac_rows.size()), jac_rows, jac_cols),
      checked_atol_width(atol, n_alg),
      use_sparse,
      klu_pivot_tolerance),
    solver_(system_, system_.n_vars(), atol.data(), rtol, step_tol,
            max_iter, max_backtracks, epsNewt),
    n_vars_(system_.n_vars()),
    y_work_(n_vars_)
{
  solver_.set_log(&log_);
}

std::pair<bool, np_array> StandaloneNewtonSolver::solve(
  sunrealtype t,
  const np_array& y0_np,
  const np_array& inputs_np,
  py::object logger)
{
  log_.set_logger(std::move(logger));
  auto y0 = y0_np.unchecked<1>();
  auto inp = inputs_np.unchecked<1>();
  system_.set_inputs(inp.data(0), static_cast<int>(inp.size()));
  std::memcpy(y_work_.data(), y0.data(0), n_vars_ * sizeof(sunrealtype));

  NonlinearResult result = solver_.solve_single(t, y_work_.data());

  np_array out({n_vars_});
  std::memcpy(out.mutable_data(), y_work_.data(),
              n_vars_ * sizeof(sunrealtype));
  return {nonlinear_success(result), std::move(out)};
}

std::pair<bool, py::array_t<sunrealtype, py::array::f_style>>
StandaloneNewtonSolver::solve_batch(
  const np_array& t_eval_np,
  const np_array& y0_alg_np,
  const np_array& inputs_np,
  py::object logger)
{
  log_.set_logger(std::move(logger));
  auto t_eval = t_eval_np.unchecked<1>();
  auto y0 = y0_alg_np.unchecked<1>();
  auto inp = inputs_np.unchecked<1>();

  int n_times = static_cast<int>(t_eval.size());
  system_.set_inputs(inp.data(0), static_cast<int>(inp.size()));
  std::memcpy(y_work_.data(), y0.data(0), n_vars_ * sizeof(sunrealtype));

  py::array_t<sunrealtype, py::array::f_style> out({n_vars_, n_times});
  sunrealtype* out_data = out.mutable_data();

  for (int i = 0; i < n_times; i++) {
    NonlinearResult result = solver_.solve_single(t_eval(i), y_work_.data());
    std::memcpy(out_data + i * n_vars_, y_work_.data(),
                n_vars_ * sizeof(sunrealtype));
    if (!nonlinear_success(result)) {
      // The batch stops here, so the later times have no solution
      std::fill(out_data + (i + 1) * n_vars_, out_data + n_times * n_vars_,
                std::numeric_limits<sunrealtype>::quiet_NaN());
      return {false, std::move(out)};
    }
  }

  return {true, std::move(out)};
}
