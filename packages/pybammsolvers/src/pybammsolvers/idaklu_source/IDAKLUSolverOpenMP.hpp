#ifndef PYBAMM_IDAKLU_SOLVEROPENMP_HPP
#define PYBAMM_IDAKLU_SOLVEROPENMP_HPP

#include "IDAKLUSolver.hpp"
#include "common.hpp"
#include <cmath>
#include <exception>
#include <utility>
#include <vector>
#include <memory>  // For std::make_unique
using std::vector;

#include "Options.hpp"
#include "NoProgressGuard.hpp"
#include "Solution.hpp"
#include "IDAKLUStats.hpp"
#include "SolverLog.hpp"
#include "HermiteKnotReducer.hpp"
#include "NonlinearSolver.hpp"
#include <sunlinsol/sunlinsol_dense.h>
#include <sunlinsol/sunlinsol_band.h>
#include <sunlinsol/sunlinsol_klu.h>
#include <sunmatrix/sunmatrix_sparse.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <sunmatrix/sunmatrix_band.h>

/**
 * @brief A statistics snapshot, taken during solve and printed at flush
 *
 * Holds the counters alongside the point-in-time integrator values, which
 * cannot be re-read once the solve has finished.
 */
struct PendingStats {
  IDAKLUStats stats;
  int klast = 0;
  int kcur = 0;
  sunrealtype hinused = 0.0;
  sunrealtype hlast = 0.0;
  sunrealtype hcur = 0.0;
  sunrealtype tcur = 0.0;
};

/**
 * @brief Solver class based on OpenMP vectors
 *
 * This class broadly implements the following skeleton workflow:
 * (https://sundials.readthedocs.io/en/latest/ida/Usage/index.html)
 *    1. (N/A) Initialize parallel or multi-threaded environment
 *    2. Create the SUNDIALS context object
 *    3. Create the vector of initial values
 *    4. Create matrix object (if appropriate)
 *    5. Create linear solver object
 *    6. (N/A) Create nonlinear solver object
 *    7. Create IDA object
 *    8. Initialize IDA solver
 *    9. Specify integration tolerances
 *   10. Attach the linear solver
 *   11. Set linear solver optional inputs
 *   12. (N/A) Attach nonlinear solver module
 *   13. (N/A) Set nonlinear solver optional inputs
 *   14. Specify rootfinding problem (optional)
 *   15. Set optional inputs
 *   16. Correct initial values (optional)
 *   17. Advance solution in time
 *   18. Get optional outputs
 *   19. Destroy objects
 *   20. (N/A) Finalize MPI
 */
template <class ExprSet>
class IDAKLUSolverOpenMP : public IDAKLUSolver
{
public:
  void *ida_mem = nullptr;
  np_array atol_np;
  np_array rhs_alg_id;
  int const number_of_states;
  int const number_of_parameters;
  int const number_of_events;
  int number_of_timesteps;
  N_Vector yy, yyp, y_cache, yp_cache, avtol;  // y, y', their caches, and absolute tolerance
  N_Vector *yyS;
  N_Vector *yypS;
  N_Vector id;              // rhs_alg_id
  sunrealtype rtol;
  int const jac_times_cjmass_nnz;
  int const jac_bandwidth_lower;
  int const jac_bandwidth_upper;
  SUNMatrix J;
  SUNLinearSolver LS = nullptr;
  std::unique_ptr<ExprSet> functions;
  vector<sunrealtype> res;
  vector<sunrealtype> res_dvar_dy;
  vector<sunrealtype> res_dvar_dp;
  // Reused scratch for sparse->dense output sensitivity scatter (outputs-only mode)
  vector<sunrealtype> dvar_dp_dense;
  // Staged (t, y) points for batched output evaluation (Rust ExprSet only).
  vector<sunrealtype> stage_out_t_;
  vector<sunrealtype> stage_out_y_;
  size_t stage_out_first_ = 0;  // i_save_ index of the first staged point
  bool const sensitivity;
  bool const save_outputs_only;
  bool save_hermite;
  bool is_ODE;
  int length_of_return_vector;

  // Arrays are stored flat (contiguous) for cache efficiency and zero-copy
  // to numpy. Indexing uses strides:
  //   t[i]           -> t[i]
  //   y[i][j]        -> y[i * stride_y + j]      where stride_y = length_of_return_vector
  //   yp[i][j]       -> yp[i * stride_yp + j]    where stride_yp = number_of_states
  //   yS[i][p][j]    -> yS[(i * n_params + p) * stride_y + j]
  //   ypS[i][p][j]   -> ypS[(i * n_params + p) * stride_yp + j]
  vector<sunrealtype> t;   // [n_timesteps]
  vector<sunrealtype> y;   // [n_timesteps * length_of_return_vector]  (flat)
  vector<sunrealtype> yp;  // [n_timesteps * number_of_states]         (flat)
  // In save_outputs_only mode yS instead uses the final numpy layout,
  // yS[(i * stride_y + j) * n_params + p], so no transpose is needed at the end
  vector<sunrealtype> yS;  // [n_timesteps * n_params * length_of_return_vector] (flat)
  vector<sunrealtype> ypS; // [n_timesteps * n_params * number_of_states]        (flat)
  SetupOptions const setup_opts;
  SolverOptions const solver_opts;
  IDAKLUStats accumulated_stats;  // Accumulated stats across reinitializations
  PendingStats latest_stats_;  // Most recent GetStats(), for its point-in-time half
  // One entry per solve; drained by flush_log() where the GIL is held
  std::vector<PendingStats> pending_stats_;
  std::unique_ptr<HermiteKnotReducer> knot_reducer;  // Hermite knot reduction (nullptr if inactive)

  struct SubBlockResources {
    SUNContext sunctx = nullptr;
    SUNLinearSolver LS = nullptr;
    SUNMatrix J = nullptr;
    N_Vector res_nvec = nullptr;
    N_Vector delta_nvec = nullptr;
    int nnz = 0;
    std::vector<sunindextype> colptrs;
    std::vector<sunindextype> rowvals;
    std::vector<int> data_indices;
    std::vector<sunrealtype> full_jac_buf;
    bool use_sparse = false;
    // Sensitivity residuals F_y s + F_p - M s', one per parameter
    N_Vector* sens_res = nullptr;
    int number_of_sens_res = 0;

    ~SubBlockResources() {
      if (sens_res) N_VDestroyVectorArray(sens_res, number_of_sens_res);
      if (res_nvec) N_VDestroy(res_nvec);
      if (delta_nvec) N_VDestroy(delta_nvec);
      if (LS) SUNLinSolFree(LS);
      if (J) SUNMatDestroy(J);
      if (sunctx) SUNContext_Free(&sunctx);
    }
  };

  struct FullSystemResources {
    SUNLinearSolver LS = nullptr;  // Null to use IDA's, if that is direct
    sunrealtype t = SUN_RCONST(0.0);  // When LS linearises the system
    N_Vector res_nvec = nullptr;
    N_Vector delta_nvec = nullptr;

    ~FullSystemResources() {
      if (LS) SUNLinSolFree(LS);
      if (res_nvec) N_VDestroy(res_nvec);
      if (delta_nvec) N_VDestroy(delta_nvec);
    }
  };

  struct AlgSolverState {
    enum class Mode { SUBBLOCK, FULL };
    Mode mode = Mode::FULL;
    std::unique_ptr<NonlinearSystem> system;
    std::unique_ptr<NonlinearSolver> solver;
    std::vector<int> alg_idx;
    std::vector<int> diff_idx;

    // Reusable backup buffers for NonlinearSolverInitialConditions (allocated once, reused per call)
    std::vector<sunrealtype> y_backup;
    std::vector<sunrealtype> yp_backup;

    // Mode-specific resources (only one is allocated)
    std::unique_ptr<SubBlockResources> sub;
    std::unique_ptr<FullSystemResources> full;
  };
  std::unique_ptr<AlgSolverState> alg_state_;

  int len_rhs_;
  int len_alg_;
  std::vector<sunrealtype> event_values_;
  std::vector<int> rootsfound_;

  // ── Solve-duration state (valid only during solve()) ──
  bool save_hermite_sensitivities_ = false;
  bool use_knot_reduction_ = false;
  bool use_upsampling_ = false;
  // Upsampled times go to t_additive, not the states
  bool upsample_to_t_additive_ = false;
  std::vector<sunrealtype> t_additive_;
  // Knot interval whose Hermite spline EvaluateUpsampleOutputAt uses (-1: IDA's)
  int upsample_knot_ = -1;
  // An interval of the step being upsampled, ordered by its midpoint error
  struct UpsampleInterval {
    sunrealtype error, t_a, f_a, t_m, f_m, t_b, f_b;
    bool operator<(UpsampleInterval const &other) const { return error < other.error; }
  };
  std::vector<UpsampleInterval> upsample_heap_;
  std::vector<sunrealtype> upsample_times_;
  // upsampling_fcn at the previous step end, reused as the next step start
  sunrealtype upsample_f_prev_ = 0.0;
  bool upsample_f_prev_valid_ = false;
  bool save_adaptive_steps_ = false;
  bool save_interp_steps_ = false;
  int i_save_ = 0;
  sunrealtype *y_val_ = nullptr;
  sunrealtype *yp_val_ = nullptr;
  vector<sunrealtype *> yS_val_;
  vector<sunrealtype *> ypS_val_;
  // State at t0 after consistent initialization, for save_outputs_only
  std::vector<sunrealtype> y_init_;
  // Its sensitivities, (number_of_parameters, number_of_states) row-major
  std::vector<sunrealtype> yS_init_;
  // |p| per sensitivity parameter, so IDAS weights the scaled sensitivity
  // pbar*yS like a state. Empty leaves IDAS at its pbar = 1 default.
  std::vector<sunrealtype> sens_scales_;

  SUNContext sunctx;

public:
  /**
   * @brief Constructor
   */
  IDAKLUSolverOpenMP(
    const np_array &atol_np,
    double rel_tol,
    const np_array &rhs_alg_id,
    int number_of_parameters,
    int number_of_events,
    int jac_times_cjmass_nnz,
    int jac_bandwidth_lower,
    int jac_bandwidth_upper,
    std::unique_ptr<ExprSet> functions,
    const SetupOptions &setup_opts,
    const SolverOptions &solver_opts
  );

  /**
   * @brief Destructor
   */
  virtual ~IDAKLUSolverOpenMP();

  /**
   * @brief The main solve method that solves for each variable and time step
   */
  SolutionData solve(
    const std::vector<sunrealtype> &t_eval,
    const std::vector<sunrealtype> &t_interp,
    const sunrealtype *y0,
    const sunrealtype *yp0,
    const sunrealtype *inputs,
    const sunrealtype *pbar,
    bool save_adaptive_steps,
    bool save_interp_steps
  ) override;


  /**
   * @brief Take one IDASolve step towards tout, rejecting non-finite residuals
   * @param tout The time IDASolve integrates towards
   * @param t_val Set to the time reached
   * @return The IDASolve return flag
   */
  int Step(sunrealtype tout, sunrealtype &t_val);

  /**
   * @brief Take the first step after a (re)initialization at t_start
   *
   * IDA skips events that read yp in this step, whose flag is ignored. With yp
   * at t_start from it, those events are evaluated at both ends of the step.
   * One non-positive at t_start returns IDA_ROOT_RETURN there; otherwise, one
   * at the end makes IDA restart at t_start with that yp and retake the step,
   * its root search locating the crossing.
   * @param t_start The time of the (re)initialization
   * @param tout The time IDASolve integrates towards
   * @param t_val Set to the time reached
   * @return The IDASolve return flag
   */
  int FirstStep(sunrealtype t_start, sunrealtype tout, sunrealtype &t_val);

  /**
   * @brief Concrete implementation of initialization method
   */
  void Initialize() override;

  /**
   * @brief Create the linear solver that setup_opts names
   */
  SUNLinearSolver MakeLinearSolver();

  /**
   * @brief Allocate memory for OpenMP vectors
   */
  void AllocateVectors();

  /**
   * @brief Allocate memory for matrices (noting appropriate matrix format/types)
   */
  void SetMatrix();

  /**
   * @brief Get the length of the return vector
   */
  int ReturnVectorLength();

  /**
   * @brief Apply user-configurable IDA options
   */
  void SetSolverOptions();

  /**
   * @brief Check the return flag for errors
   */
  void CheckErrors(int const & flag);

  /**
   * @brief Check the return flag for errors with context
   */
  void CheckErrors(int const & flag, const char* context);

  /**
   * @brief Print the solver statistics, or buffer them until flush time
   */
  void CaptureStats();

  /**
   * @brief Print one solver statistics block (GIL held), never throwing
   */
  void PrintStats(PendingStats const& pending);

  /**
   * @brief Write one statistics block to stdout; call through PrintStats
   */
  void WriteStats(PendingStats const& pending);

  /**
   * @brief Get current statistics from IDA solver
   */
  PendingStats GetStats();

  /**
   * @brief Save current stats to accumulated_stats
   *
   * This should be called before ReinitializeIntegrator() to preserve
   * statistics that would otherwise be lost during reinitialization.
   */
  void SaveStats();

  /**
   * @brief Restart IDAS at t_val from yy, yyp, yyS and yypS
   * @param ism The sensitivity method IDAS uses from here
   */
  void ReinitializeIntegrator(const sunrealtype& t_val, int ism = IDA_STAGGERED);

  /**
   * @brief Hand IDAS the per-parameter scales held in sens_scales_.
   *
   * Must run after every IDASensInit/IDASensReInit, both of which reset pbar
   * to 1.0.
   */
  void ApplySensitivityScales();

  /**
   * @brief Make the states and sensitivities consistent at t_val, then hand
   * them to IDAS.
   * @param calc_states If false, only the sensitivities are made consistent
   */
  void ConsistentInitialization(
    const sunrealtype& t_val,
    const sunrealtype& t_next,
    const int& icopt,
    bool calc_states = true);

  /**
   * @brief Set a consistent initialization for DAEs.
   * @param with_sensitivities Whether IDACalcIC also solves the sensitivities
   */
  void ConsistentInitializationDAE(
    const sunrealtype& t_val,
    const sunrealtype& t_next,
    const int& icopt,
    bool with_sensitivities);

  /**
   * @brief Use the custom Newton IC solver; returns true on success.
   */
  bool NonlinearSolverInitialConditions(const sunrealtype& t_val);

  /**
   * @brief Rethrow, and clear, an exception a guarded IDA callback caught.
   */
  void RethrowCallbackError();

  /**
   * @brief Set a consistent initialization for ODEs
   */
  void ConsistentInitializationODE(const sunrealtype& t_val);

  /**
   * @brief Recover yp after a successful Newton IC solve.
   * Calls ConsistentInitializationODE then zeros algebraic yp components.
   */
  void RecoverYp(const sunrealtype& t_val);

  /**
   * @brief Run IDACalcIC from the current yy/yyp and copy its result back,
   * keeping the current values if it fails.
   * @param with_sensitivities Whether IDACalcIC also solves for yyS/yypS
   */
  void CalcICWithIDAS(
    const sunrealtype& t_val,
    const sunrealtype& t_next,
    int icopt,
    bool with_sensitivities);

  /**
   * @brief Make a DAE's sensitivities consistent with the current states.
   *
   * Keeps the differential sensitivities, solves the algebraic rows for the
   * algebraic ones with the algebraic sub-block, and sets yypS = F_y s + F_p,
   * exact as the sub-block is built only for M = I. Requires the sub-block.
   * @return False if its solve failed
   */
  bool SensitivityConsistentInitialization(const sunrealtype& t_val);

  /**
   * @brief Evaluate and factorise the algebraic sub-block of the Jacobian at
   * (t, yy)
   * @return Zero on success
   */
  int FactorizeAlgebraicJacobian(sunrealtype t);

  /**
   * @brief Solve with the factorised algebraic sub-block
   * @param rhs The len_alg_ right-hand side
   * @param solution The len_alg_ solution, which may alias rhs
   * @return Zero on success
   */
  int SolveAlgebraicJacobian(const sunrealtype* rhs, sunrealtype* solution);

  /**
   * @brief Build the algebraic Newton solver for consistent initial conditions.
   * Only built when mass matrix has zeros in algebraic rows (standard-form).
   * Not built for a full-system solve with an iterative linear solver without
   * the block preconditioner, which leaves the initial conditions to IDACalcIC.
   * Without calc_ic, it is built only for a standard-form DAE's sensitivities.
   */
  void BuildAlgebraicSolver(const sunrealtype* id_val);

  void PrecomputeSubBlockSparsity();

  /**
   * @brief Linear-solve helper for FULL-mode Newton IC.
   * Refills the IDA-owned Jacobian J via jacobian_eval, then runs SUNLinSolSetup /
   * SUNLinSolSolve on the IDA-owned LS, or on the helper's own if that is iterative.
   * Safe because IC is always followed by IDAReInit, which forces IDA to
   * re-run its own lsetup on the next step.
   */
  int SolveICLinearSystem(
    sunrealtype t, N_Vector yy_ptr, N_Vector yyp_ptr,
    const sunrealtype* y_in, sunrealtype* res, sunrealtype* delta);

  /**
   * @brief Create SolveICLinearSystem's iterative solver, which linearises about yy
   */
  SUNLinearSolver MakeICIterativeSolver();

  /**
   * @brief Extend the adaptive arrays by 1
   */
  void ExtendAdaptiveArrays();

  /**
   * @brief Initialize storage for the solve
   */
  void InitializeSolveStorage(int n_evals, int n_interps);

  /**
   * @brief Copy initial values into SUNDIALS vectors and configure solver
   */
  void SetupInitialState(
    const std::vector<sunrealtype> &t_eval,
    const sunrealtype *y0,
    const sunrealtype *yp0,
    const sunrealtype *inputs,
    const sunrealtype *pbar
  );

  /**
   * @brief Retrieve solution from IDA at time t.
   * @param t The time at which to retrieve the solution.
   */
  void GetSolutionFull(sunrealtype t);

  /**
   * @brief Retrieve states y from IDA at time t (dky=0).
   * @param t The time at which to retrieve the solution.
   */
  void GetSolutionStates(sunrealtype t);

  /**
   * @brief Retrieve derivatives yp from IDA at time t (dky=1).
   * @param t The time at which to retrieve the solution.
   */
  void GetSolutionDerivatives(sunrealtype t);

  /**
   * @brief Store the initial point (t0) after consistent initialization
   */
  void StoreInitialPoint(sunrealtype t0);

  /**
   * @brief Copy the current state sensitivities into out, one row per parameter
   * @param out Replaced by the (number_of_parameters, number_of_states) values,
   * or emptied without sensitivities
   */
  void CopyStateSensitivities(std::vector<sunrealtype> &out) const;

  /**
   * @brief Save a solution point (delegates to Hermite knot reduction or direct save path)
   */
  void SavePoint(sunrealtype t_val, bool extend_arrays, bool is_breakpoint);

  /**
   * @brief Add points inside the last step [t_a, t_b] until linear interpolation
   * of the upsampled output resolves it
   */
  void UpsampleStep(sunrealtype t_a, sunrealtype t_b);

  /**
   * @brief Add points between the reduced knots until linear interpolation of
   * the upsampled output on their Hermite spline resolves it
   */
  void UpsampleReducedKnots();

  /**
   * @brief Split [t_a, t_b], worst midpoint first, into upsample_times_
   */
  void RefineUpsampleInterval(
    sunrealtype t_a, sunrealtype f_a, sunrealtype t_b, sunrealtype f_b);

  /**
   * @brief Queue [t_a, t_b] for splitting if linear interpolation of the output
   * misses its midpoint by more than upsampling_tolerance
   */
  void PushUpsampleInterval(
    sunrealtype t_a, sunrealtype f_a, sunrealtype t_b, sunrealtype f_b);

  /**
   * @brief Evaluate upsampling_fcn at t from the states y
   */
  sunrealtype EvaluateUpsampleOutput(sunrealtype t, sunrealtype *y);

  /**
   * @brief Evaluate upsampling_fcn at t_query on the integrator's interpolant, or
   * on knot interval upsample_knot_'s Hermite spline, using y_cache so the
   * current state in yy is left untouched
   */
  sunrealtype EvaluateUpsampleOutputAt(sunrealtype t_query);

  /**
   * @brief Handle a breakpoint at t_eval: finalize interval, reinitialize
   */
  void HandleBreakpoint(
    sunrealtype t_val,
    const std::vector<sunrealtype> &t_eval,
    int &i_eval,
    sunrealtype &t_eval_next,
    NoProgressGuard &no_progression
  );

  /**
   * @brief Finalize output arrays and construct SolutionData
   */
  SolutionData BuildSolutionData(int retval);

  /**
   * Trims the arrays to the steps actually taken, and transposes them into the
   * numpy layout unless save_outputs_only already wrote them that way.
   * @brief Hand the sensitivity arrays over in numpy layout
   */
  void ReorderSensitivities(
    std::vector<sunrealtype> &yS_out,
    std::vector<sunrealtype> &ypS_out
  );

  /**
   * @brief Emit buffered log and statistics output (GIL held, serial section)
   */
  void flush_log() override;

  /**
   * @brief Set the step values (uses member state y_val_, yp_val_, yS_val_, ypS_val_, i_save_)
   */
  void SetStep(sunrealtype &tval);

  /**
   * @brief Save interpolated step values (uses member state for y/yp/yS/ypS/i_save)
   */
  void SaveInterpPoints(
    int &i_interp,
    sunrealtype &t_interp_next,
    const std::vector<sunrealtype> &t_interp,
    sunrealtype t_val,
    sunrealtype t_prev,
    sunrealtype t_eval_next
  );

  /**
   * @brief Save y and yS at the current time
   */
  void SetStepFull(sunrealtype &tval);

  /**
   * @brief Save yS at the current time
   */
  void SetStepFullSensitivities(sunrealtype &tval);

  /**
   * @brief Save the output function results at the requested time
   */
  void SetStepOutput(sunrealtype &tval);

  /** @brief Evaluate and store any staged batched-output points */
  void FlushOutputBatch();

  /**
   * @brief Save the output function sensitivities at the requested time
   */
  void SetStepOutputSensitivities(sunrealtype &tval);

  /** @brief Save output sensitivities via native projection, into yS's (output, param) layout */
  void NativeSetStepOutputSensitivities(sunrealtype &tval);

  // Native-projection scratch: [n_params * n_states] and [n_params * length_of_return_vector].
  std::vector<sunrealtype> yS_flat_;
  std::vector<sunrealtype> out_sens_flat_;

  /**
   * @brief Save Hermite interpolation derivatives at the requested time
   */
  void SetStepHermite(sunrealtype &tval);

  /**
   * @brief Save Hermite interpolation sensitivity derivatives at the requested time
   */
  void SetStepHermiteSensitivities(sunrealtype &tval);

};

#include "IDAKLUSolverOpenMP.inl"

#endif // PYBAMM_IDAKLU_SOLVEROPENMP_HPP
