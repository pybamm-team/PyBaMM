#include "sundials_functions.hpp"
#include "Expressions/Expressions.hpp"
#include "common.hpp"
#include <type_traits>

#define NV_DATA NV_DATA_OMP  // Serial: NV_DATA_S

template<class T>
int residual_eval(sunrealtype tres, N_Vector yy, N_Vector yp, N_Vector rr, void *user_data)
{
  DEBUG("residual_eval");
  auto *p_python_functions = static_cast<ExpressionSet<T> *>(user_data);

  DEBUG_VECTORn(yy, 100);
  DEBUG_VECTORn(yp, 100);

  p_python_functions->rhs_alg->m_arg[0] = &tres;
  p_python_functions->rhs_alg->m_arg[1] = NV_DATA(yy);
  p_python_functions->rhs_alg->m_arg[2] = p_python_functions->inputs.data();
  p_python_functions->rhs_alg->m_res[0] = NV_DATA(rr);
  (*p_python_functions->rhs_alg)();

  DEBUG_VECTORn(rr, 100);

  sunrealtype *tmp = p_python_functions->get_tmp_state_vector();
  p_python_functions->mass_action->m_arg[0] = NV_DATA(yp);
  p_python_functions->mass_action->m_res[0] = tmp;
  (*p_python_functions->mass_action)();

  // AXPY: y <- a*x + y
  const int ns = p_python_functions->number_of_states;
  axpy(ns, -1., tmp, NV_DATA(rr));

  DEBUG("mass - rhs");
  DEBUG_VECTORn(rr, 100);

  // now rr has rhs_alg(t, y) - mass_matrix * yp
  return 0;
}

// This Gres function computes G(t, y, yp). It loads the vector gval as a
// function of tt, yy, and yp.
//
// Arguments:
// Nlocal – is the local vector length.
//
// tt – is the value of the independent variable.
//
// yy – is the dependent variable.
//
// yp – is the derivative of the dependent variable.
//
// gval – is the output vector.
//
// user_data – is a pointer to user data, the same as the user_data parameter
// passed to IDASetUserData().
//
// Return value:
//
// An IDABBDLocalFn function type should return 0 to indicate success, 1 for a
// recoverable error, or -1 for a non-recoverable error.
//
// Notes:
//
// This function must assume that all inter-processor communication of data
// needed to calculate gval has already been done, and this data is accessible
// within user_data.
//
// The case where G is mathematically identical to F is allowed.
template<class T>
int residual_eval_approx(sunindextype Nlocal, sunrealtype tt, N_Vector yy,
                           N_Vector yp, N_Vector gval, void *user_data)
{
  DEBUG("residual_eval_approx");

  // Just use true residual for now
  return residual_eval<T>(tt, yy, yp, gval, user_data);
}

// Purpose This function computes the product Jv of the DAE system Jacobian J
// (or an approximation to it) and a given vector v, where J is defined by Eq.
// (2.6).
//    J = ∂F/∂y + cj ∂F/∂y˙
// Arguments tt is the current value of the independent variable.
//     yy is the current value of the dependent variable vector, y(t).
//     yp is the current value of ˙y(t).
//     rr is the current value of the residual vector F(t, y, y˙).
//     v is the vector by which the Jacobian must be multiplied to the right.
//     Jv is the computed output vector.
//     cj is the scalar in the system Jacobian, proportional to the inverse of
//     the step
//        size (α in Eq. (2.6) ).
//     user data is a pointer to user data, the same as the user data parameter
//     passed to
//        IDASetUserData.
//     tmp1
//     tmp2 are pointers to memory allocated for variables of type N Vector
//     which can
//        be used by IDALsJacTimesVecFn as temporary storage or work space.
// Jv[i] = v[i] for the differential rows of an algebraic-only linearisation
inline void set_identity_rows(int n, const sunrealtype *id, const sunrealtype *v,
                              sunrealtype *jv)
{
  for (int i = 0; i < n; i++) {
    if (is_differential(id[i])) jv[i] = v[i];
  }
}

// Replace the differential rows of a CSC matrix's data with identity rows
template<class Index>
void set_identity_rows_csc(Index n, const sunrealtype *id, const Index *colptrs,
                           const Index *rowvals, sunrealtype *data)
{
  for (Index col = 0; col < n; col++) {
    for (Index k = colptrs[col]; k < colptrs[col + 1]; k++) {
      if (is_differential(id[rowvals[k]])) {
        data[k] = rowvals[k] == col ? 1.0 : 0.0;
      }
    }
  }
}

// The state to linearise about: IDA's, or the one set while its linear solver
// is driven outside IDA (where IDA's yy is unset), with its t and cj
template<class T>
const sunrealtype *linearisation_point(T *f, N_Vector yy, sunrealtype &tt,
                                       sunrealtype &cj)
{
  if (f->linearisation_y == nullptr) return NV_DATA(yy);
  tt = f->linearisation_t;
  cj = f->linearisation_cj;
  return f->linearisation_y;
}

template<class T>
int jtimes_eval(sunrealtype tt, N_Vector yy, N_Vector yp, N_Vector rr,
                  N_Vector v, N_Vector Jv, sunrealtype cj, void *user_data,
                  N_Vector tmp1, N_Vector tmp2)
{
  DEBUG("jtimes_eval");
  auto *p_python_functions = static_cast<T *>(user_data);
  const sunrealtype *y = linearisation_point(p_python_functions, yy, tt, cj);

  const int ns = p_python_functions->number_of_states;
  const sunrealtype *identity_rows = p_python_functions->linearisation_id;

  // Jv has ∂F/∂y v
  p_python_functions->jac_action->m_arg[0] = &tt;
  p_python_functions->jac_action->m_arg[1] = y;
  p_python_functions->jac_action->m_arg[2] = p_python_functions->inputs.data();
  p_python_functions->jac_action->m_arg[3] = NV_DATA(v);
  p_python_functions->jac_action->m_res[0] = NV_DATA(Jv);
  (*p_python_functions->jac_action)();

  // tmp has -∂F/∂y˙ v
  sunrealtype *tmp = p_python_functions->get_tmp_state_vector();
  p_python_functions->mass_action->m_arg[0] = NV_DATA(v);
  p_python_functions->mass_action->m_res[0] = tmp;
  (*p_python_functions->mass_action)();

  // AXPY: y <- a*x + y
  // Jv has ∂F/∂y v + cj ∂F/∂y˙ v
  axpy(ns, -cj, tmp, NV_DATA(Jv));
  if (identity_rows != nullptr) {
    set_identity_rows(ns, identity_rows, NV_DATA(v), NV_DATA(Jv));
  }

  DEBUG_VECTORn(Jv, 10);

  return 0;
}

// Arguments tt is the current value of the independent variable t.
//   cj is the scalar in the system Jacobian, proportional to the inverse of the
//   step
//     size (α in Eq. (2.6) ).
//   yy is the current value of the dependent variable vector, y(t).
//   yp is the current value of ˙y(t).
//   rr is the current value of the residual vector F(t, y, y˙).
//   Jac is the output (approximate) Jacobian matrix (of type SUNMatrix), J =
//     ∂F/∂y + cj ∂F/∂y˙.
//   user data is a pointer to user data, the same as the user data parameter
//   passed to
//     IDASetUserData.
//   tmp1
//   tmp2
//   tmp3 are pointers to memory allocated for variables of type N Vector which
//   can
//     be used by IDALsJacFn function as temporary storage or work space.
template<class T>
int jacobian_eval(sunrealtype tt, sunrealtype cj, N_Vector yy, N_Vector yp,
                    N_Vector resvec, SUNMatrix JJ, void *user_data,
                    N_Vector tempv1, N_Vector tempv2, N_Vector tempv3)
{
  DEBUG("jacobian_eval");

  auto *p_python_functions = static_cast<T *>(user_data);

  // create pointer to jac data, column pointers, and row values
  sunrealtype *jac_data;
  // Dense SUNMatrix with a sparse-emitting (Rust) expression: eval to tmp, then scatter below.
  bool dense_needs_scatter = false;
  if (p_python_functions->setup_opts.using_sparse_matrix)
  {
    jac_data = SUNSparseMatrix_Data(JJ);
  }
  else if (p_python_functions->setup_opts.using_banded_matrix) {
    jac_data = p_python_functions->get_tmp_sparse_jacobian_data();
  }
  else
  {
    const sunindextype n_dense = SUNDenseMatrix_Rows(JJ) * SUNDenseMatrix_Columns(JJ);
    dense_needs_scatter = p_python_functions->jac_times_cjmass->nnz_out() < n_dense;
    jac_data = dense_needs_scatter
        ? p_python_functions->get_tmp_sparse_jacobian_data()
        : SUNDenseMatrix_Data(JJ);
  }

  DEBUG_VECTORn(yy, 100);

  // args are t, y, cj, put result in jacobian data matrix
  p_python_functions->jac_times_cjmass->m_arg[0] = &tt;
  p_python_functions->jac_times_cjmass->m_arg[1] = NV_DATA(yy);
  p_python_functions->jac_times_cjmass->m_arg[2] =
      p_python_functions->inputs.data();
  p_python_functions->jac_times_cjmass->m_arg[3] = &cj;
  p_python_functions->jac_times_cjmass->m_res[0] = jac_data;
  (*p_python_functions->jac_times_cjmass)();

  DEBUG("jac_times_cjmass [" << sizeof(jac_data) << "]");
  DEBUG("t = " << tt);
  DEBUG_VECTORn(yy, 100);
  DEBUG("inputs = " << p_python_functions->inputs);
  DEBUG("cj = " << cj);
  DEBUG_v(jac_data, 100);

  if (p_python_functions->setup_opts.using_banded_matrix)
  {
    // copy data from temporary matrix to the banded matrix
    auto jac_colptrs = p_python_functions->jac_times_cjmass_colptrs.data();
    auto jac_rowvals = p_python_functions->jac_times_cjmass_rowvals.data();
    int ncols = p_python_functions->number_of_states;
    for (int col_ij = 0; col_ij < ncols; col_ij++) {
      sunrealtype *banded_col = SM_COLUMN_B(JJ, col_ij);
      for (auto data_i = jac_colptrs[col_ij]; data_i < jac_colptrs[col_ij+1]; data_i++) {
        auto row_ij = jac_rowvals[data_i];
        const sunrealtype value_ij = jac_data[data_i];
        DEBUG("(" << row_ij << ", " << col_ij << ") = " << value_ij);
        SM_COLUMN_ELEMENT_B(banded_col, row_ij, col_ij) = value_ij;
      }
    }
  }
  else if (p_python_functions->setup_opts.using_sparse_matrix)
  {
    // Re-copied every call: the KLU linear solver resets the matrix index
    // arrays during setup, so a one-time copy in Initialize does not survive
    if (SUNSparseMatrix_SparseType(JJ) == CSC_MAT)
    {
      sunindextype *jac_colptrs = SUNSparseMatrix_IndexPointers(JJ);
      sunindextype *jac_rowvals = SUNSparseMatrix_IndexValues(JJ);
      // row vals and col ptrs
      const int n_row_vals = p_python_functions->jac_times_cjmass_rowvals.size();
      auto p_jac_times_cjmass_rowvals =
          p_python_functions->jac_times_cjmass_rowvals.data();

      // just copy across row vals
      for (int i = 0; i < n_row_vals; i++)
      {
        jac_rowvals[i] = p_jac_times_cjmass_rowvals[i];
      }

      const int n_col_ptrs = p_python_functions->jac_times_cjmass_colptrs.size();
      auto p_jac_times_cjmass_colptrs =
          p_python_functions->jac_times_cjmass_colptrs.data();

      // just copy across col ptrs
      for (int i = 0; i < n_col_ptrs; i++)
      {
        jac_colptrs[i] = p_jac_times_cjmass_colptrs[i];
      }
    } else if (SUNSparseMatrix_SparseType(JJ) == CSR_MAT) {
      // make a copy so that we can overwrite jac_data as CSR
      std::vector<sunrealtype> newjac(&jac_data[0], &jac_data[SUNSparseMatrix_NNZ(JJ)]);
      sunindextype *jac_ptrs = SUNSparseMatrix_IndexPointers(JJ);
      sunindextype *jac_vals = SUNSparseMatrix_IndexValues(JJ);

      // convert CSC format to CSR
      csc_csr<
          std::remove_pointer_t<decltype(p_python_functions->jac_times_cjmass_rowvals.data())>,
          std::remove_pointer_t<decltype(jac_vals)>
      >(
        newjac.data(),
        p_python_functions->jac_times_cjmass_rowvals.data(),
        p_python_functions->jac_times_cjmass_colptrs.data(),
        jac_data,
        jac_ptrs,
        jac_vals,
        SUNSparseMatrix_NNZ(JJ),
        SUNSparseMatrix_NP(JJ)
      );
    } else
      throw std::runtime_error("Unknown matrix format detected (Expected CSC or CSR)");
  }
  else if (dense_needs_scatter)
  {
    auto jac_colptrs = p_python_functions->jac_times_cjmass_colptrs.data();
    auto jac_rowvals = p_python_functions->jac_times_cjmass_rowvals.data();
    sunrealtype *dense = SUNDenseMatrix_Data(JJ);
    const sunindextype n_rows = SUNDenseMatrix_Rows(JJ);
    const sunindextype n_cols = SUNDenseMatrix_Columns(JJ);
    std::memset(dense, 0, static_cast<size_t>(n_rows) * n_cols * sizeof(sunrealtype));
    for (sunindextype col_ij = 0; col_ij < n_cols; col_ij++) {
      for (auto data_i = jac_colptrs[col_ij]; data_i < jac_colptrs[col_ij + 1]; data_i++) {
        const auto row_ij = jac_rowvals[data_i];
        dense[static_cast<size_t>(col_ij) * n_rows + row_ij] = jac_data[data_i];
      }
    }
  }

  return (0);
}

template<class T>
int events_eval(sunrealtype t, N_Vector yy, N_Vector yp, sunrealtype *events_ptr,
                  void *user_data)
{
  DEBUG("events_eval");
  auto *p_python_functions = static_cast<T*>(user_data);

  // args are t, y, inputs and, if read, yp (CasADi takes a null input as zero),
  // put result in events_ptr
  p_python_functions->events->m_arg[0] = &t;
  p_python_functions->events->m_arg[1] = NV_DATA(yy);
  p_python_functions->events->m_arg[2] = p_python_functions->inputs.data();
  if (!p_python_functions->events_read_yp.empty()) {
    p_python_functions->events->m_arg[3] = NV_DATA(yp);
  }
  p_python_functions->events->m_res[0] = events_ptr;
  (*p_python_functions->events)();

  return (0);
}

template<class T>
int events_with_derivatives_eval(sunrealtype t, N_Vector yy, N_Vector yp,
                                   sunrealtype *events_ptr, void *user_data)
{
  DEBUG("events_with_derivatives_eval");
  auto *p_python_functions = static_cast<T*>(user_data);
  events_eval<T>(t, yy, yp, events_ptr, user_data);

  // IDA checks events at a (re)initialization with yp from before its first
  // step, unset for algebraic states: zeros make IDA skip those reading it
  long int number_of_steps = 0;
  IDAGetNumSteps(p_python_functions->ida_mem, &number_of_steps);
  if (number_of_steps == 0) {
    const auto &reads_yp = p_python_functions->events_read_yp;
    for (size_t i = 0; i < reads_yp.size(); i++) {
      if (reads_yp[i]) {
        events_ptr[i] = 0.0;
      }
    }
  }
  return (0);
}

// This function computes the sensitivity residual for all sensitivity
// equations. It must compute the vectors
// (∂F/∂y)s i (t)+(∂F/∂ ẏ) ṡ i (t)+(∂F/∂p i ) and store them in resvalS[i].
// Ns is the number of sensitivities.
// t is the current value of the independent variable.
// yy is the current value of the state vector, y(t).
// yp is the current value of ẏ(t).
// resval contains the current value F of the original DAE residual.
// yS contains the current values of the sensitivities s i .
// ypS contains the current values of the sensitivity derivatives ṡ i .
// resvalS contains the output sensitivity residual vectors.
// Memory allocation for resvalS is handled within idas.
// user data is a pointer to user data.
// tmp1, tmp2, tmp3 are N Vectors of length N which can be used as
// temporary storage.
//
// Return value An IDASensResFn should return 0 if successful,
// a positive value if a recoverable error
// occurred (in which case idas will attempt to correct),
// or a negative value if it failed unrecoverably (in which case the integration
// is halted and IDA SRES FAIL is returned)
template<class T>
int sensitivities_eval(int Ns, sunrealtype t, N_Vector yy, N_Vector yp,
                         N_Vector resval, N_Vector *yS, N_Vector *ypS,
                         N_Vector *resvalS, void *user_data, N_Vector tmp1,
                         N_Vector tmp2, N_Vector tmp3)
{

  DEBUG("sensitivities_eval");
  auto *p_python_functions = static_cast<T*>(user_data);

  const int np = p_python_functions->number_of_parameters;

  // args are t, y put result in rr
  p_python_functions->sens->m_arg[0] = &t;
  p_python_functions->sens->m_arg[1] = NV_DATA(yy);
  p_python_functions->sens->m_arg[2] = p_python_functions->inputs.data();
  for (int i = 0; i < np; i++)
  {
    p_python_functions->sens->m_res[i] = NV_DATA(resvalS[i]);
  }
  // resvalsS now has (∂F/∂p i )
  (*p_python_functions->sens)();

  const int ns = p_python_functions->number_of_states;
  bool finite = true;
  if constexpr (T::kNativeKernels) {
    // Every (∂F/∂y)s i (t) at once, sharing one primal pass; bitwise the per-i products.
    const sunrealtype *jac_yS =
      p_python_functions->jac_action_sensitivities(t, NV_DATA(yy), yS);
    for (int i = 0; i < np; i++) {
      axpy(ns, 1., jac_yS + static_cast<size_t>(i) * ns, NV_DATA(resvalS[i]));
    }
  }

  for (int i = 0; i < np; i++)
  {
    sunrealtype *tmp = p_python_functions->get_tmp_state_vector();
    if constexpr (!T::kNativeKernels) {
      // put (∂F/∂y)s i (t) in tmp
      p_python_functions->jac_action->m_arg[0] = &t;
      p_python_functions->jac_action->m_arg[1] = NV_DATA(yy);
      p_python_functions->jac_action->m_arg[2] = p_python_functions->inputs.data();
      p_python_functions->jac_action->m_arg[3] = NV_DATA(yS[i]);
      p_python_functions->jac_action->m_res[0] = tmp;
      (*p_python_functions->jac_action)();
      axpy(ns, 1., tmp, NV_DATA(resvalS[i]));
    }

    // put -(∂F/∂ ẏ) ṡ i (t) in tmp2
    p_python_functions->mass_action->m_arg[0] = NV_DATA(ypS[i]);
    p_python_functions->mass_action->m_res[0] = tmp;
    (*p_python_functions->mass_action)();

    // (∂F/∂y)s i (t)+(∂F/∂ ẏ) ṡ i (t)+(∂F/∂p i )
    // AXPY: y <- a*x + y
    axpy(ns, -1., tmp, NV_DATA(resvalS[i]));

    if (p_python_functions->reject_nonfinite_sensitivities) {
      finite &= all_finite(ns, NV_DATA(resvalS[i]));
    }
  }

  // Recoverable, as in residual_eval: IDAS cuts the step
  return finite ? 0 : 1;
}

// IDA calls these through C frames, which a C++ exception must not unwind: the guarded
// versions store it for the solver to rethrow once IDA returns, and fail the call instead.
template<class T, class Body>
int guard_callback(void *user_data, Body &&body) noexcept
{
  try {
    return body();
  } catch (...) {
    auto &error = static_cast<T *>(user_data)->callback_error;
    if (!error) {
      error = std::current_exception();
    }
    return -1;
  }
}

template<class T>
int guarded_residual_eval(sunrealtype tres, N_Vector yy, N_Vector yp, N_Vector rr,
                          void *user_data)
{
  return guard_callback<T>(user_data, [&] {
    return residual_eval<T>(tres, yy, yp, rr, user_data);
  });
}

template<class T>
int guarded_residual_eval_approx(sunindextype Nlocal, sunrealtype tt, N_Vector yy,
                                 N_Vector yp, N_Vector gval, void *user_data)
{
  return guard_callback<T>(user_data, [&] {
    return residual_eval_approx<T>(Nlocal, tt, yy, yp, gval, user_data);
  });
}

template<class T>
int guarded_jtimes_eval(sunrealtype tt, N_Vector yy, N_Vector yp, N_Vector rr,
                        N_Vector v, N_Vector Jv, sunrealtype cj, void *user_data,
                        N_Vector tmp1, N_Vector tmp2)
{
  return guard_callback<T>(user_data, [&] {
    return jtimes_eval<T>(tt, yy, yp, rr, v, Jv, cj, user_data, tmp1, tmp2);
  });
}

template<class T>
int guarded_jacobian_eval(sunrealtype tt, sunrealtype cj, N_Vector yy, N_Vector yp,
                          N_Vector resvec, SUNMatrix JJ, void *user_data,
                          N_Vector tempv1, N_Vector tempv2, N_Vector tempv3)
{
  return guard_callback<T>(user_data, [&] {
    return jacobian_eval<T>(tt, cj, yy, yp, resvec, JJ, user_data, tempv1, tempv2, tempv3);
  });
}

template<class T>
int guarded_events_eval(sunrealtype t, N_Vector yy, N_Vector yp, sunrealtype *events_ptr,
                        void *user_data)
{
  return guard_callback<T>(user_data, [&] {
    return events_eval<T>(t, yy, yp, events_ptr, user_data);
  });
}

template<class T>
int guarded_events_with_derivatives_eval(sunrealtype t, N_Vector yy, N_Vector yp,
                                         sunrealtype *events_ptr, void *user_data)
{
  return guard_callback<T>(user_data, [&] {
    return events_with_derivatives_eval<T>(t, yy, yp, events_ptr, user_data);
  });
}

template<class T>
int guarded_sensitivities_eval(int Ns, sunrealtype t, N_Vector yy, N_Vector yp,
                               N_Vector resval, N_Vector *yS, N_Vector *ypS,
                               N_Vector *resvalS, void *user_data, N_Vector tmp1,
                               N_Vector tmp2, N_Vector tmp3)
{
  return guard_callback<T>(user_data, [&] {
    return sensitivities_eval<T>(Ns, t, yy, yp, resval, yS, ypS, resvalS, user_data,
                                 tmp1, tmp2, tmp3);
  });
}

// IDA's IDALsPrecSetupFn / IDALsPrecSolveFn for a Preconditioner. Setup
// evaluates the entries of dF/dy - cj M that the preconditioner reads and sets
// it up from them; solve applies z = P^-1 r.
template<class T>
int precon_setup_matrix(sunrealtype tt, N_Vector yy, N_Vector yp, N_Vector rr,
                        sunrealtype cj, void *user_data)
{
  DEBUG("precon_setup_matrix");
  auto *f = static_cast<T *>(user_data);
  const sunrealtype *y = linearisation_point(f, yy, tt, cj);
  sunrealtype *jac_data = f->get_tmp_sparse_jacobian_data();
  f->jac_times_cjmass->m_arg[0] = &tt;
  f->jac_times_cjmass->m_arg[1] = y;
  f->jac_times_cjmass->m_arg[2] = f->inputs.data();
  f->jac_times_cjmass->m_arg[3] = &cj;
  f->jac_times_cjmass->m_res[0] = jac_data;
  (*f->jac_times_cjmass)();
  if (f->linearisation_id != nullptr) {
    set_identity_rows_csc<int64_t>(f->number_of_states, f->linearisation_id,
                          f->jac_times_cjmass_colptrs.data(),
                          f->jac_times_cjmass_rowvals.data(), jac_data);
  }
  return f->preconditioner->setup(jac_data, f->number_of_nnz);
}

template<class T>
int precon_solve_matrix(sunrealtype tt, N_Vector yy, N_Vector yp, N_Vector rr,
                        N_Vector rvec, N_Vector zvec, sunrealtype cj,
                        sunrealtype delta, void *user_data)
{
  DEBUG("precon_solve_matrix");
  auto *f = static_cast<T *>(user_data);
  return f->preconditioner->solve(NV_DATA(rvec), NV_DATA(zvec)) == 0 ? 0 : -1;
}

template<class T>
int guarded_precon_setup_matrix(sunrealtype tt, N_Vector yy, N_Vector yp, N_Vector rr,
                                sunrealtype cj, void *user_data)
{
  return guard_callback<T>(user_data, [&] {
    return precon_setup_matrix<T>(tt, yy, yp, rr, cj, user_data);
  });
}

template<class T>
int guarded_precon_solve_matrix(sunrealtype tt, N_Vector yy, N_Vector yp, N_Vector rr,
                                N_Vector rvec, N_Vector zvec, sunrealtype cj,
                                sunrealtype delta, void *user_data)
{
  return guard_callback<T>(user_data, [&] {
    return precon_solve_matrix<T>(tt, yy, yp, rr, rvec, zvec, cj, delta, user_data);
  });
}
