#ifndef PYBAMM_IDAKLU_RUST_FUNCTIONS_HPP
#define PYBAMM_IDAKLU_RUST_FUNCTIONS_HPP

#include "../Base/Expression.hpp"
#include "../Base/ExpressionSet.hpp"
#include "../../Options.hpp"
#include <pybind11/critical_section.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pybamm_rust_ffi.h"

namespace pybamm_rust_detail {

/* Own the evaluator in `capsule`, renaming the capsule so it no longer frees it; GIL held. */
inline RustEvaluatorPtr claim_evaluator(py::handle capsule) {
    PyObject* object = capsule.ptr();
    // Check and rename as one step, so two free-threaded callers cannot both claim it.
    py::scoped_critical_section guard(capsule);
    if (!PyCapsule_IsValid(object, PYBAMM_RUST_EVALUATOR_CAPSULE)) {
        if (PyCapsule_IsValid(object, PYBAMM_RUST_CLAIMED_EVALUATOR_CAPSULE)) {
            throw std::invalid_argument(
                "pybammsolvers: this Rust evaluator was already claimed by a solver; give each "
                "solver a new one from CompiledModel.evaluator().");
        }
        throw std::invalid_argument(
            std::string("pybammsolvers: expected a '") + PYBAMM_RUST_EVALUATOR_CAPSULE +
            "' capsule, got " + Py_TYPE(object)->tp_name + ".");
    }
    void* handle = PyCapsule_GetPointer(object, PYBAMM_RUST_EVALUATOR_CAPSULE);
    // Unclaimed until renamed, so a refused evaluator is still freed by its capsule.
    // An older core's table, without the preconditioner entries, has all an evaluator needs.
    check_abi(handle, offsetof(PybammRustFfi, preconditioner_matrix));
    if (PyCapsule_SetName(object, PYBAMM_RUST_CLAIMED_EVALUATOR_CAPSULE) != 0) {
        throw py::error_already_set();
    }
    return RustEvaluatorPtr(static_cast<PybammRustEvaluator*>(handle));
}

/* `indices` as the Expression index type, which is not int64_t on every platform. */
inline std::vector<expr_int> to_expr_int(const std::vector<int64_t>& indices) {
    return std::vector<expr_int>(indices.begin(), indices.end());
}

/* The COO pattern `alg_jac_assemble` fills: rows index the algebraic block, columns the state. */
inline std::pair<std::vector<expr_int>, std::vector<expr_int>> read_alg_jac_pattern(
    RustModelRef rust) {
    const int nnz = PYBAMM_RUST_VALUE(rust, alg_jac_nnz, rust.model);
    std::vector<int64_t> rows(nnz);
    std::vector<int64_t> cols(nnz);
    // Rust refuses a null buffer, which an empty vector may hand it.
    if (nnz > 0) {
        PYBAMM_RUST_CALL(rust, alg_jac_pattern, rust.model, rows.data(), cols.data());
    }
    return {to_expr_int(rows), to_expr_int(cols)};
}

}  // namespace pybamm_rust_detail

/** Common base for the Rust FFI adapters; `m_rows`/`m_cols` stay empty unless emitting COO. */
class RustExpression : public Expression {
public:
    RustExpression(RustModelRef rust, int out_len, int n_args = 3, int n_res = 1)
        : m_rust(rust), m_out_len(out_len) {
        m_arg.resize(n_args);
        m_res.resize(n_res);
    }

    expr_int out_shape(int k) override { return m_out_len; }
    expr_int nnz() override { return m_out_len; }
    expr_int nnz_out() override { return m_out_len; }
    const std::vector<expr_int>& get_row() override { return m_rows; }
    const std::vector<expr_int>& get_col() override { return m_cols; }

protected:
    RustModelRef m_rust;
    int m_out_len;
    std::vector<expr_int> m_rows;
    std::vector<expr_int> m_cols;
};

/** RHS; ABI: m_arg[0]=t, m_arg[1]=y, m_arg[2]=inputs, m_res[0]=output */
class RustRhsExpression : public RustExpression {
public:
    RustRhsExpression(RustModelRef rust, int n_states)
        : RustExpression(rust, n_states) {}

    void operator()() override {
        PYBAMM_RUST_CALL(m_rust, eval_rhs, *m_arg[0], m_arg[1], m_arg[2], m_res[0], m_rust.model);
    }

    void operator()(const std::vector<sunrealtype*>& inputs,
                    const std::vector<sunrealtype*>& results) override {
        PYBAMM_RUST_CALL(m_rust, eval_rhs, *inputs[0], inputs[1], inputs[2], results[0],
                         m_rust.model);
    }
};

/** Jacobian; ABI: m_arg[0]=t, m_arg[1]=y, m_arg[2]=inputs, m_arg[3]=cj, m_res[0]=jac_data */
class RustJacExpression : public RustExpression {
public:
    RustJacExpression(RustModelRef rust, int nnz,
                      std::vector<expr_int> rows,
                      std::vector<expr_int> cols)
        : RustExpression(rust, nnz, 4) {
        m_rows = std::move(rows);
        m_cols = std::move(cols);
    }

    void operator()() override {
        PYBAMM_RUST_CALL(m_rust, jac_assemble, *m_arg[0], m_arg[1], m_arg[2], *m_arg[3], m_res[0],
                         m_rust.model);
    }

    void operator()(const std::vector<sunrealtype*>& inputs,
                    const std::vector<sunrealtype*>& results) override {
        // cj comes from the SUNDIALS callback via m_arg[3], not from `inputs`.
        PYBAMM_RUST_CALL(m_rust, jac_assemble, *inputs[0], inputs[1], inputs[2], *m_arg[3],
                         results[0], m_rust.model);
    }
};

/** Jacobian action; ABI: m_arg[0]=t, m_arg[1]=y, m_arg[2]=inputs, m_arg[3]=v, m_res[0]=Jv */
class RustJacActionExpression : public RustExpression {
public:
    RustJacActionExpression(RustModelRef rust, int n_states)
        : RustExpression(rust, n_states, 4) {}

    void operator()() override {
        PYBAMM_RUST_CALL(m_rust, jac_action, *m_arg[0], m_arg[1], m_arg[2], m_arg[3], m_res[0],
                         m_rust.model);
    }

    void operator()(const std::vector<sunrealtype*>& inputs,
                    const std::vector<sunrealtype*>& results) override {
        PYBAMM_RUST_CALL(m_rust, jac_action, *inputs[0], inputs[1], inputs[2], inputs[3],
                         results[0], m_rust.model);
    }
};

/** Mass-matrix action; ABI: m_arg[0]=v, m_res[0]=Mv */
class RustMassActionExpression : public RustExpression {
public:
    RustMassActionExpression(RustModelRef rust, int n_states)
        : RustExpression(rust, n_states, 1) {}

    void operator()() override {
        PYBAMM_RUST_CALL(m_rust, mass_action, m_arg[0], m_res[0], m_rust.model);
    }

    void operator()(const std::vector<sunrealtype*>& inputs,
                    const std::vector<sunrealtype*>& results) override {
        PYBAMM_RUST_CALL(m_rust, mass_action, inputs[0], results[0], m_rust.model);
    }
};

/**
 * Concatenated events; ABI: m_arg[0]=t, m_arg[1]=y, m_arg[2]=inputs, m_arg[3]=yp, m_res[0]=output.
 * yp stays null unless an event reads it.
 */
class RustEventsExpression : public RustExpression {
public:
    RustEventsExpression(RustModelRef rust, int total_event_len)
        : RustExpression(rust, total_event_len, 4) {}

    void operator()() override {
        if (m_out_len > 0) {
            PYBAMM_RUST_CALL(m_rust, events_eval, *m_arg[0], m_arg[1], m_arg[3], m_arg[2], m_res[0],
                             m_rust.model);
        }
    }

    void operator()(const std::vector<sunrealtype*>& inputs,
                    const std::vector<sunrealtype*>& results) override {
        if (m_out_len > 0) {
            const sunrealtype* yp = inputs.size() > 3 ? inputs[3] : nullptr;
            PYBAMM_RUST_CALL(m_rust, events_eval, *inputs[0], inputs[1], yp, inputs[2], results[0],
                             m_rust.model);
        }
    }
};

/** Upsampling output; ABI: m_arg[0]=t, m_arg[1]=y, m_arg[2]=inputs, m_res[0]=output */
class RustUpsamplingExpression : public RustExpression {
public:
    explicit RustUpsamplingExpression(RustModelRef rust)
        : RustExpression(rust, 1) {}

    void operator()() override {
        PYBAMM_RUST_CALL(m_rust, upsampling_eval, *m_arg[0], m_arg[1], m_arg[2], m_res[0],
                         m_rust.model);
    }

    void operator()(const std::vector<sunrealtype*>& inputs,
                    const std::vector<sunrealtype*>& results) override {
        PYBAMM_RUST_CALL(m_rust, upsampling_eval, *inputs[0], inputs[1], inputs[2], results[0],
                         m_rust.model);
    }
};

/** Forward sensitivities; ABI: m_arg[0]=t, m_arg[1]=y, m_arg[2]=inputs; m_res[i]=∂f/∂p_i */
class RustSensExpression : public RustExpression {
public:
    /// One result slot per parameter, repointed at the resvalS N_Vectors before each call.
    RustSensExpression(RustModelRef rust, int n_states, int n_sens_params)
        : RustExpression(rust, n_states, 3, n_sens_params),
          m_n_sens_params(n_sens_params),
          m_columns(static_cast<size_t>(n_states) * n_sens_params) {}

    void operator()() override {
        eval_columns(m_arg[0], m_arg[1], m_arg[2], m_res);
    }

    void operator()(const std::vector<sunrealtype*>& inputs,
                    const std::vector<sunrealtype*>& results) override {
        eval_columns(inputs[0], inputs[1], inputs[2], results);
    }

    // out_shape stays the per-parameter block, but without sensitivities nothing is written.
    expr_int nnz() override { return m_n_sens_params == 0 ? 0 : m_out_len; }
    expr_int nnz_out() override { return nnz(); }

private:
    // `sens_eval_all` shares one primal sweep; its contiguous columns go to separate N_Vectors.
    void eval_columns(const sunrealtype* t, const sunrealtype* y,
                      const sunrealtype* inputs,
                      const std::vector<sunrealtype*>& results) {
        if (m_n_sens_params == 0) {
            return;
        }
        PYBAMM_RUST_CALL(m_rust, sens_eval_all, *t, y, inputs, m_columns.data(), m_rust.model);
        const size_t n_states = static_cast<size_t>(m_out_len);
        for (int i = 0; i < m_n_sens_params; i++) {
            std::memcpy(results[i], m_columns.data() + i * n_states,
                        n_states * sizeof(sunrealtype));
        }
    }

    int m_n_sens_params;
    std::vector<sunrealtype> m_columns;
};

/** Size of one output variable; RustFunctions evaluates every output in one batched call. */
class RustOutputExpression : public RustExpression {
public:
    explicit RustOutputExpression(int out_len)
        : RustExpression(RustModelRef{}, out_len) {}

    void operator()() override { unreachable(); }

    void operator()(const std::vector<sunrealtype*>&,
                    const std::vector<sunrealtype*>&) override {
        unreachable();
    }

private:
    [[noreturn]] static void unreachable() {
        throw std::logic_error(
            "pybammsolvers: unreachable: Rust outputs are evaluated in batch.");
    }
};

/** Algebraic residual; with `n_alg == 0` the solver falls back to the full-system IC path. */
class RustAlgResExpression : public RustExpression {
public:
    RustAlgResExpression(RustModelRef rust, int n_alg)
        : RustExpression(rust, n_alg) {}

    void operator()() override {
        if (m_out_len > 0) {
            PYBAMM_RUST_CALL(m_rust, alg_res, *m_arg[0], m_arg[1], m_arg[2], m_res[0],
                             m_rust.model);
        }
    }

    void operator()(const std::vector<sunrealtype*>& inputs,
                    const std::vector<sunrealtype*>& results) override {
        if (m_out_len > 0) {
            PYBAMM_RUST_CALL(m_rust, alg_res, *inputs[0], inputs[1], inputs[2], results[0],
                             m_rust.model);
        }
    }
};

/** Algebraic Jacobian, in the COO order of `(rows, cols)`: rows in the block, columns in y. */
class RustAlgJacExpression : public RustExpression {
public:
    RustAlgJacExpression(RustModelRef rust, std::vector<expr_int> rows,
                         std::vector<expr_int> cols)
        : RustExpression(rust, static_cast<int>(rows.size())) {
        m_rows = std::move(rows);
        m_cols = std::move(cols);
    }

    void operator()() override {
        if (m_out_len > 0) {
            PYBAMM_RUST_CALL(m_rust, alg_jac_assemble, *m_arg[0], m_arg[1], m_arg[2], m_res[0],
                             m_rust.model);
        }
    }

    void operator()(const std::vector<sunrealtype*>& inputs,
                    const std::vector<sunrealtype*>& results) override {
        if (m_out_len > 0) {
            PYBAMM_RUST_CALL(m_rust, alg_jac_assemble, *inputs[0], inputs[1], inputs[2],
                             results[0], m_rust.model);
        }
    }
};

/**
 * Base for the Newton adapters: the solver passes `F(t, y_alg, [y_diff; inputs])` but the Rust
 * FFI expects `g(t, y_full, inputs)`, so `[y_diff; y_alg]` is gathered into a full-state buffer.
 * The algebraic states are the model's trailing `n_algebraic`.
 */
class RustNewtonExpression : public RustExpression {
public:
    RustNewtonExpression(RustModelRef rust, int out_len)
        : RustExpression(rust, out_len), m_n_alg(block_size(rust)),
          m_n_rhs(PYBAMM_RUST_VALUE(rust, n_states, rust.model) - m_n_alg),
          m_y_full(static_cast<size_t>(m_n_rhs) + m_n_alg, 0.0) {}

    /// The number of algebraic states the Newton system solves for.
    static int block_size(RustModelRef rust) {
        const int n_alg = PYBAMM_RUST_VALUE(rust, n_algebraic, rust.model);
        if (n_alg == 0) {
            throw std::invalid_argument(
                "pybammsolvers: the Rust model has no algebraic block for the Newton solver.");
        }
        return n_alg;
    }

    // Unhide the zero-argument overload the subclasses define and this one delegates to.
    using Expression::operator();

    void operator()(const std::vector<sunrealtype*>& inputs,
                    const std::vector<sunrealtype*>& results) override {
        m_arg.assign(inputs.begin(), inputs.end());
        m_res.assign(results.begin(), results.end());
        (*this)();
    }

protected:
    /// Gather [y_diff; y_alg] into m_y_full; returns the trailing inputs slice.
    const double* gather_full_state() {
        std::memcpy(m_y_full.data(), m_arg[2], m_n_rhs * sizeof(double));
        std::memcpy(m_y_full.data() + m_n_rhs, m_arg[1], m_n_alg * sizeof(double));
        return m_arg[2] + m_n_rhs;
    }

    int m_n_alg;
    int m_n_rhs;
    std::vector<double> m_y_full;
};

class RustNewtonResExpression : public RustNewtonExpression {
public:
    explicit RustNewtonResExpression(RustModelRef rust)
        : RustNewtonExpression(rust, block_size(rust)) {}

    void operator()() override {
        const double* inputs = gather_full_state();
        PYBAMM_RUST_CALL(m_rust, alg_res, *m_arg[0], m_y_full.data(), inputs, m_res[0],
                         m_rust.model);
    }
};

/** Fills the algebraic Jacobian's COO order, which BuildSparseResources consumes unchanged. */
class RustNewtonJacExpression : public RustNewtonExpression {
public:
    explicit RustNewtonJacExpression(RustModelRef rust)
        : RustNewtonExpression(rust, PYBAMM_RUST_VALUE(rust, alg_jac_nnz, rust.model)) {
        auto [rows, cols] = pybamm_rust_detail::read_alg_jac_pattern(rust);
        // The Newton matrix indexes the block, so each state column moves to the block's own.
        for (expr_int& col : cols) {
            col -= m_n_rhs;
            if (col < 0 || col >= m_n_alg) {
                throw std::invalid_argument(
                    "pybammsolvers: the Rust algebraic Jacobian reads state " +
                    std::to_string(col + m_n_rhs) + ", outside the trailing " +
                    std::to_string(m_n_alg) + " algebraic states the Newton solver gathers.");
            }
        }
        m_rows = std::move(rows);
        m_cols = std::move(cols);
    }

    void operator()() override {
        const double* inputs = gather_full_state();
        PYBAMM_RUST_CALL(m_rust, alg_jac_assemble, *m_arg[0], m_y_full.data(), inputs, m_res[0],
                         m_rust.model);
    }
};

/** What IDAKLU sizes itself from, read once through a Rust model's own table. */
struct RustLayout {
    int n_states = 0;
    int n_inputs = 0;
    int n_sens_params = 0;
    // IDA's root count: every component of every event
    int n_events = 0;
    int nnz = 0;
    int bandwidth_lower = 0;
    int bandwidth_upper = 0;
    // The CSC pattern of J - cj*M
    std::vector<int64_t> colptrs;
    std::vector<int64_t> rowvals;
    // IDA's `id`: 1 differential, 0 algebraic
    std::vector<sunrealtype> ids;
    // Empty unless an event component reads yp
    std::vector<bool> events_read_yp;
    std::vector<int> output_lens;
    // The algebraic sub-block the IC solves, or 0 and empty to solve the full system
    int n_alg = 0;
    std::vector<expr_int> alg_rows;
    std::vector<expr_int> alg_cols;

    /** `algebraic_subblock` asks for the sub-block, which only a model with one can give. */
    static RustLayout read(RustModelRef rust, bool algebraic_subblock) {
        RustLayout layout;
        layout.n_states = PYBAMM_RUST_VALUE(rust, n_states, rust.model);
        layout.n_inputs = PYBAMM_RUST_VALUE(rust, n_inputs, rust.model);
        layout.n_sens_params = PYBAMM_RUST_VALUE(rust, n_sens_params, rust.model);
        layout.n_events = PYBAMM_RUST_VALUE(rust, total_event_len, rust.model);
        layout.nnz = PYBAMM_RUST_VALUE(rust, jac_nnz, rust.model);

        // Rust refuses the null buffer an empty vector may hand it, so empty reads are skipped:
        // zeroed column pointers already describe a pattern without entries.
        layout.colptrs.assign(static_cast<size_t>(layout.n_states) + 1, 0);
        layout.rowvals.assign(layout.nnz, 0);
        if (layout.nnz > 0) {
            PYBAMM_RUST_CALL(rust, jac_pattern, rust.model, layout.colptrs.data(),
                             layout.rowvals.data());
        }
        for (int col = 0; col < layout.n_states; ++col) {
            for (int64_t k = layout.colptrs[col]; k < layout.colptrs[col + 1]; ++k) {
                const int offset = static_cast<int>(layout.rowvals[k]) - col;
                layout.bandwidth_lower = std::max(layout.bandwidth_lower, offset);
                layout.bandwidth_upper = std::max(layout.bandwidth_upper, -offset);
            }
        }

        layout.ids.assign(layout.n_states, 1.0);
        if (layout.n_states > 0) {
            PYBAMM_RUST_CALL(rust, state_ids, rust.model, layout.ids.data());
        }

        if (layout.n_events > 0) {
            std::vector<int> reads(layout.n_events);
            PYBAMM_RUST_CALL(rust, events_read_y_dot, rust.model, reads.data());
            // Kept only if one reads yp, which picks IDAKLU's derivative-aware root function
            if (std::any_of(reads.begin(), reads.end(), [](int read) { return read != 0; })) {
                layout.events_read_yp.assign(reads.begin(), reads.end());
            }
        }

        const int n_outputs = PYBAMM_RUST_VALUE(rust, n_outputs, rust.model);
        for (int i = 0; i < n_outputs; ++i) {
            layout.output_lens.push_back(PYBAMM_RUST_VALUE(rust, output_len, rust.model, i));
        }

        const int n_alg = PYBAMM_RUST_VALUE(rust, n_algebraic, rust.model);
        if (algebraic_subblock && n_alg > 0) {
            // IDAKLU sizes the sub-block from the ids, but Rust may compile a block over only
            // some of those states, which would leave residual entries unwritten.
            const auto n_alg_ids = std::count_if(
                layout.ids.begin(), layout.ids.end(), [](sunrealtype id) { return is_algebraic(id); });
            if (n_alg != n_alg_ids) {
                throw std::invalid_argument(
                    "pybammsolvers: the Rust model's algebraic block covers " +
                    std::to_string(n_alg) + " of the " + std::to_string(n_alg_ids) +
                    " states its mass matrix marks algebraic; the IC sub-block needs all of them.");
            }
            layout.n_alg = n_alg;
            std::tie(layout.alg_rows, layout.alg_cols) =
                pybamm_rust_detail::read_alg_jac_pattern(rust);
        }
        return layout;
    }
};

/**
 * ExpressionSet for Rust-backed models, sized from the evaluator's own table. Expressions are
 * direct members, not unique_ptr: their addresses are valid for the base constructor even though
 * members initialise after it.
 */
class RustFunctions : public ExpressionSet<RustRhsExpression> {
public:
    /** `algebraic_subblock` lets the IC solve the algebraic sub-block of a model with one. */
    RustFunctions(RustEvaluatorPtr evaluator, const SetupOptions& options,
                  bool algebraic_subblock)
        : RustFunctions(std::move(evaluator), options,
                        RustLayout::read(borrow(evaluator), algebraic_subblock)) {}

    sunrealtype* get_tmp_state_vector() override {
        return tmp_state_vector.data();
    }

    sunrealtype* get_tmp_sparse_jacobian_data() override {
        return tmp_sparse_jacobian_data.data();
    }

    /** IDA's `id` for each state: 1 differential, 0 algebraic. */
    const std::vector<sunrealtype>& state_ids() const { return m_state_ids; }

    static constexpr bool kNativeKernels = true;

    // J·yS_i for every sensitivity parameter in one call, which shares a single primal pass.
    const sunrealtype* jac_action_sensitivities(
        sunrealtype t, const sunrealtype* y, const N_Vector* yS) {
        const size_t n_states = static_cast<size_t>(number_of_states);
        for (int i = 0; i < m_n_sens_params; ++i) {
            const sunrealtype* direction = N_VGetArrayPointer(yS[i]);
            std::copy(direction, direction + n_states, m_sens_directions.begin() + i * n_states);
        }
        PYBAMM_RUST_CALL(m_rust, jac_action_batch, t, y, inputs.data(), m_n_sens_params,
                         m_sens_directions.data(), m_sens_jac_actions.data(), m_rust.model);
        return m_sens_jac_actions.data();
    }

    // ts: [k]; ys: [k * n_states] and out: [k * total_output_len], each point contiguous.
    void eval_outputs_batch(
        const sunrealtype* ts, const sunrealtype* ys, int k, sunrealtype* out) {
        PYBAMM_RUST_CALL(m_rust, output_eval_batch, ts, ys, k, inputs.data(), out, m_rust.model);
    }

    // yS_flat: [n_sens_params * n_states]; out: [n_sens_params * total_output_len].
    void project_output_sensitivities(
        double t, sunrealtype* y, sunrealtype* inputs,
        const sunrealtype* yS_flat, sunrealtype* out) {
        PYBAMM_RUST_CALL(m_rust, output_sens_project, t, y, inputs, yS_flat, out, m_rust.model);
    }

private:
    // `evaluator` is only bound here, so the public constructor reads it before it moves.
    RustFunctions(RustEvaluatorPtr&& evaluator, const SetupOptions& options, RustLayout layout)
        : ExpressionSet<RustRhsExpression>(
              static_cast<Expression*>(&m_rhs),
              static_cast<Expression*>(&m_jac),
              layout.nnz,
              layout.bandwidth_lower,
              layout.bandwidth_upper,
              np_array_int(),  // empty, we store directly
              np_array_int(),  // empty, we store directly
              layout.n_inputs,  // inputs_length
              static_cast<Expression*>(&m_jac_action),
              static_cast<Expression*>(&m_mass_action),
              static_cast<Expression*>(&m_sens),
              static_cast<Expression*>(&m_events),
              layout.n_states,
              layout.n_events,
              layout.n_sens_params,  // n_parameters (forward sensitivities)
              options,
              static_cast<Expression*>(&m_alg_res),
              static_cast<Expression*>(&m_alg_jac)),
          m_evaluator(std::move(evaluator)),
          m_rust(borrow(m_evaluator)),
          m_n_sens_params(layout.n_sens_params),
          m_state_ids(layout.ids),
          tmp_state_vector(layout.n_states),
          tmp_sparse_jacobian_data(layout.nnz),
          m_sens_directions(static_cast<size_t>(layout.n_states) * layout.n_sens_params),
          m_sens_jac_actions(m_sens_directions.size()),
          m_rhs(m_rust, layout.n_states),
          m_jac(m_rust, layout.nnz, pybamm_rust_detail::to_expr_int(layout.rowvals),
                coo_columns(layout.colptrs, layout.nnz)),
          m_jac_action(m_rust, layout.n_states),
          m_mass_action(m_rust, layout.n_states),
          m_events(m_rust, layout.n_events),
          m_sens(m_rust, layout.n_states, layout.n_sens_params),
          m_alg_res(m_rust, layout.n_alg),
          m_alg_jac(m_rust, layout.alg_rows, layout.alg_cols)
    {
        jac_times_cjmass_colptrs = std::move(layout.colptrs);
        jac_times_cjmass_rowvals = std::move(layout.rowvals);
        // The base ctor takes inputs_length but does not size `inputs` itself.
        inputs.resize(layout.n_inputs);
        events_read_yp = std::move(layout.events_read_yp);

        m_output_fcns.reserve(layout.output_lens.size());
        for (int len : layout.output_lens) {
            m_output_fcns.emplace_back(std::make_unique<RustOutputExpression>(len));
            var_fcns.push_back(static_cast<Expression*>(m_output_fcns.back().get()));
        }

        // Left null without one, which turns IDAKLU's upsampling off.
        if (checked_upsampling_len(m_rust) > 0) {
            m_upsampling = std::make_unique<RustUpsamplingExpression>(m_rust);
            upsampling_fcn = static_cast<Expression*>(m_upsampling.get());
        }
    }

    // Declared first, so the expressions borrowing it are destroyed before it is released.
    RustEvaluatorPtr m_evaluator;
    RustModelRef m_rust;
    int m_n_sens_params;
    std::vector<sunrealtype> m_state_ids;

    std::vector<sunrealtype> tmp_state_vector;
    std::vector<sunrealtype> tmp_sparse_jacobian_data;
    // n_sens_params contiguous n_states blocks, as jac_action_batch reads and writes them.
    std::vector<sunrealtype> m_sens_directions;
    std::vector<sunrealtype> m_sens_jac_actions;

    RustRhsExpression m_rhs;
    RustJacExpression m_jac;
    RustJacActionExpression m_jac_action;
    RustMassActionExpression m_mass_action;
    RustEventsExpression m_events;
    RustSensExpression m_sens;
    RustAlgResExpression m_alg_res;
    RustAlgJacExpression m_alg_jac;
    // unique_ptr keeps each Expression heap-stable, so the pointers in `var_fcns` stay valid.
    std::vector<std::unique_ptr<RustOutputExpression>> m_output_fcns;
    std::unique_ptr<RustUpsamplingExpression> m_upsampling;

    // IDAKLU evaluates the upsampling output into one scalar, so Rust must write at most one.
    static int checked_upsampling_len(RustModelRef rust) {
        const int len = PYBAMM_RUST_VALUE(rust, upsampling_len, rust.model);
        if (len > 1) {
            throw std::invalid_argument(
                "pybammsolvers: the Rust model's upsampling output has " + std::to_string(len) +
                " components; it must be scalar.");
        }
        return len;
    }

    // The column of each CSC entry.
    static std::vector<expr_int> coo_columns(const std::vector<int64_t>& colptrs, int nnz) {
        std::vector<expr_int> cols(nnz);
        const int n_cols = static_cast<int>(colptrs.size()) - 1;
        for (int col = 0; col < n_cols; ++col) {
            for (int64_t k = colptrs[col]; k < colptrs[col + 1]; ++k) {
                cols[k] = static_cast<expr_int>(col);
            }
        }
        return cols;
    }
};

#endif // PYBAMM_IDAKLU_RUST_FUNCTIONS_HPP
