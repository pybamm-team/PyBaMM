//! Observables of a compiled model: output variables, events and the upsampling output, and
//! their derivatives.

use std::sync::Arc;

use crate::eval::CompiledExpr;
use crate::observable::{ObservableKind, ObservableScratch, ObservableSet};
use crate::trajectory::Points;

use super::{CompiledModel, Workspace, check_len};

impl Workspace {
    /// The `kind` observables' buffers and the parameter-tangent buffer, borrowed together.
    #[inline]
    fn observable_tangent(&mut self, kind: ObservableKind) -> (&mut ObservableScratch, &mut [f64]) {
        let scratch = match kind {
            ObservableKind::Outputs => &mut self.output_scratch,
            ObservableKind::Events => &mut self.event_scratch,
            ObservableKind::Upsampling => &mut self.upsampling_scratch,
        };
        (scratch, &mut self.sens_dp_buffer)
    }

    #[inline]
    fn observable_scratch(&mut self, kind: ObservableKind) -> &mut ObservableScratch {
        self.observable_tangent(kind).0
    }
}

impl CompiledModel {
    /// The observables of `kind`: their tapes, layout and scratch sizing.
    #[inline]
    pub(crate) const fn observables(&self, kind: ObservableKind) -> &ObservableSet {
        match kind {
            ObservableKind::Outputs => &self.outputs,
            ObservableKind::Events => &self.events,
            ObservableKind::Upsampling => &self.upsampling,
        }
    }

    /// The single tape evaluating this family in declaration order, or `None` for an empty family.
    pub fn observable_tape(&self, kind: ObservableKind) -> Option<&CompiledExpr> {
        self.observables(kind).primal()
    }

    /// Each observable of `kind`'s compiled tape, in the order they were given.
    pub fn observable_exprs(
        &self,
        kind: ObservableKind,
    ) -> impl ExactSizeIterator<Item = &Arc<CompiledExpr>> {
        self.observables(kind).exprs()
    }

    #[inline]
    pub const fn n_outputs(&self) -> usize {
        self.outputs.count()
    }

    #[inline]
    pub(crate) fn output_len_at(&self, var_idx: usize) -> usize {
        self.outputs.len_at(var_idx)
    }

    /// Length of all output variables concatenated.
    #[inline]
    pub const fn total_output_len(&self) -> usize {
        self.outputs.total_len()
    }

    #[inline]
    pub const fn n_events(&self) -> usize {
        self.events.count()
    }

    /// Length of all events concatenated.
    #[inline]
    pub const fn total_event_len(&self) -> usize {
        self.events.total_len()
    }

    /// Whether each event's tape reads `y_dot`, in the order the events were given.
    #[inline]
    pub fn events_read_y_dot(&self) -> &[bool] {
        self.events.reads_y_dot()
    }

    /// Whether each event component reads `y_dot`: each event's flag once per component, so
    /// `total_event_len` flags in all.
    pub(crate) fn event_components_read_y_dot(&self) -> impl Iterator<Item = bool> + '_ {
        self.events
            .reads_y_dot()
            .iter()
            .enumerate()
            .flat_map(|(i, &reads)| std::iter::repeat_n(reads, self.events.len_at(i)))
    }

    /// Length of the upsampling output: 0 without one.
    #[inline]
    pub const fn upsampling_len(&self) -> usize {
        self.upsampling.total_len()
    }

    /// Evaluate every observable of `kind` into `output`, concatenated.
    ///
    /// `y_dot` may be empty unless an observable reads it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_observables(
        &self,
        ws: &mut Workspace,
        kind: ObservableKind,
        t: f64,
        y: &[f64],
        y_dot: &[f64],
        inputs: &[f64],
        output: &mut [f64],
    ) {
        let set = self.observables(kind);
        self.check_point(y, inputs);
        if set.reads_y_dot().contains(&true) {
            check_len("y_dot", y_dot.len(), self.n_states);
        }
        check_len("output", output.len(), set.total_len());
        set.eval_all(ws.observable_scratch(kind), t, y, y_dot, inputs, output);
    }

    /// Batch-evaluate every output at the `k` times `ts`: `y_cols` `(n_states, k)`, `out`
    /// `(total_output_len, k)`, both F-contiguous.
    pub(crate) fn eval_outputs_batch(
        &self,
        ws: &mut Workspace,
        ts: &[f64],
        y_cols: &[f64],
        inputs: &[f64],
        out: &mut [f64],
    ) {
        let k = ts.len();
        check_len("y_cols", y_cols.len(), k * self.n_states);
        check_len("inputs", inputs.len(), self.input_width.get());
        check_len("out", out.len(), k * self.total_output_len());
        self.outputs.eval_batch(
            ws.observable_scratch(ObservableKind::Outputs),
            Points::new(ts, y_cols, self.n_states),
            inputs,
            out,
        );
    }

    /// Points each walk of [`eval_outputs_batch`](Self::eval_outputs_batch) carries, so a
    /// caller staging them one at a time hands over whole walks.
    #[cfg(feature = "diffsol")]
    pub(crate) fn output_batch_lanes(&self) -> usize {
        self.outputs.batch_lanes()
    }

    /// Compute `dH/dp · v` over the outputs, where `v[i]` weighs sensitivity column `i`.
    #[cfg(test)]
    pub(crate) fn output_sens_action(
        &self,
        ws: &mut Workspace,
        t: f64,
        y: &[f64],
        inputs: &[f64],
        v: &[f64],
        output: &mut [f64],
    ) {
        self.check_point(y, inputs);
        check_len("v", v.len(), self.sens_param_indices.len());
        check_len("output", output.len(), self.total_output_len());
        let (scratch, dp) = ws.observable_tangent(ObservableKind::Outputs);
        crate::observable::seed_param_tangent(dp, &self.sens_param_indices, v);
        self.outputs.sens_action(scratch, t, y, inputs, dp, output);
    }

    /// Compute `dH/dy · v` over the outputs.
    #[cfg(test)]
    pub(crate) fn output_jac_action(
        &self,
        ws: &mut Workspace,
        t: f64,
        y: &[f64],
        inputs: &[f64],
        v: &[f64],
        output: &mut [f64],
    ) {
        self.check_point(y, inputs);
        check_len("v", v.len(), self.n_states);
        check_len("output", output.len(), self.total_output_len());
        let scratch = ws.observable_scratch(ObservableKind::Outputs);
        self.outputs.jac_action(scratch, t, y, inputs, v, output);
    }

    /// Project state sensitivities onto output sensitivities.
    ///
    /// Layouts are `y_sens[k * n_states + j]` and `out[k * total_output_len + o]`.
    pub(crate) fn output_sens_project(
        &self,
        ws: &mut Workspace,
        t: f64,
        y: &[f64],
        inputs: &[f64],
        y_sens: &[f64],
        out: &mut [f64],
    ) {
        let k = self.sens_param_indices.len();
        self.check_point(y, inputs);
        check_len("y_sens", y_sens.len(), k * self.n_states);
        check_len("out", out.len(), k * self.total_output_len());
        let (scratch, dp) = ws.observable_tangent(ObservableKind::Outputs);
        self.outputs.sens_project(
            scratch,
            dp,
            t,
            y,
            inputs,
            &self.sens_param_indices,
            y_sens,
            self.n_states,
            out,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::CompiledModelOptions;
    use super::super::test_fixtures::{
        build_trailing_param_sens_model, compile, compile_with, compile_with_sens, element,
        identity_mass_matrix, input, observing, try_compile_with,
    };
    use super::*;
    use crate::arena::{Arena, NodeId};
    use crate::error::CoreError;
    use crate::node::Node;
    use crate::params::ParamIdx;

    #[test]
    fn an_unsupported_observable_is_an_error_not_a_panic() {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let rhs = arena.alloc(Node::Neg(y));
        let unsupported = arena.alloc(Node::MatMul(y, y));
        // A valid root beside the refused one, except for the lone upsampling output.
        let mixed = [y, unsupported];

        for (kind, roots) in [
            (ObservableKind::Outputs, &mixed[..]),
            (ObservableKind::Events, &mixed[..]),
            (ObservableKind::Upsampling, &mixed[1..]),
        ] {
            let mass = identity_mass_matrix(1);
            let err = try_compile_with(&arena, rhs, mass, 1, 0, observing(kind, roots))
                .expect_err("an unsupported observable must be refused, not lowered");
            assert!(
                matches!(err, CoreError::Graph(_)),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn only_events_may_read_y_dot() {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let rhs = arena.alloc(Node::Neg(y));
        let y0 = element(&mut arena, y, 0);
        let y_dot = arena.alloc(Node::StateVectorDot { start: 0, end: 2 });
        let y_dot1 = element(&mut arena, y_dot, 1);
        let wide_y_dot = arena.alloc(Node::StateVectorDot { start: 0, end: 8 });
        let try_observe = |kind, roots: &[NodeId]| {
            let options = observing(kind, roots);
            try_compile_with(&arena, rhs, identity_mass_matrix(2), 2, 0, options)
        };

        for kind in [ObservableKind::Outputs, ObservableKind::Upsampling] {
            let err = try_observe(kind, &[y_dot1]).expect_err("only events are given y_dot");
            assert!(
                matches!(err, CoreError::StateDotRead),
                "unexpected error: {err}"
            );
        }
        let err = try_observe(ObservableKind::Events, &[wide_y_dot])
            .expect_err("an event reading y_dot past n_states must be refused");
        assert!(
            matches!(
                err,
                CoreError::StateCountTooSmall {
                    declared: 2,
                    extent: 8
                }
            ),
            "unexpected error: {err}"
        );

        let events = ObservableKind::Events;
        let model = try_observe(events, &[y0, y_dot1]).expect("events may read y_dot");
        assert_eq!(model.events_read_y_dot(), [false, true]);
        let mut ws = model.create_workspace();
        let mut out = [0.0; 2];
        model.eval_observables(
            &mut ws,
            events,
            0.0,
            &[3.0, 4.0],
            &[5.0, 6.0],
            &[],
            &mut out,
        );
        assert_eq!(out, [3.0, 6.0]);
    }

    /// An event's `y_dot` read that simplifying drops leaves a tape a solve can run.
    #[test]
    fn an_event_reads_y_dot_only_if_its_tape_does() {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 1 });
        let rhs = arena.alloc(Node::Neg(y));
        let y_dot = arena.alloc(Node::StateVectorDot { start: 0, end: 1 });
        let zero = arena.alloc(Node::Scalar(0.0));
        let dropped = arena.alloc(Node::Mul(zero, y_dot));
        let event = arena.alloc(Node::Add(y, dropped));
        let events = [event];
        let options = observing(ObservableKind::Events, &events);
        let model = try_compile_with(&arena, rhs, identity_mass_matrix(1), 1, 0, options)
            .expect("an event may read y_dot");
        assert_eq!(model.events_read_y_dot(), [false]);
    }

    #[test]
    fn an_output_past_the_declared_state_count_is_rejected() {
        let mut arena = Arena::new();
        let narrow = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let rhs = arena.alloc(Node::Neg(narrow));
        let wide = arena.alloc(Node::StateVector { start: 0, end: 8 });
        let try_observe = |kind, roots: &[NodeId]| {
            let options = observing(kind, roots);
            try_compile_with(&arena, rhs, identity_mass_matrix(2), 2, 0, options)
        };

        let err = try_observe(ObservableKind::Outputs, &[narrow, wide])
            .expect_err("an output past n_states must be refused");
        assert!(
            matches!(
                err,
                CoreError::StateCountTooSmall {
                    declared: 2,
                    extent: 8
                }
            ),
            "unexpected error: {err}"
        );
        assert!(try_observe(ObservableKind::Events, &[wide]).is_err());
        let model = try_observe(ObservableKind::Outputs, &[narrow])
            .expect("an output inside n_states is accepted");
        assert_eq!(model.n_outputs(), 1);
    }

    #[test]
    fn an_output_sens_action_seeds_its_columns_in_parameter_space() {
        // dH/dk1 = y1 = 4; a column-space read of the seed would give dH/dk0 = y0 = 3.
        let (model, y) = build_trailing_param_sens_model();
        let mut ws = model.create_workspace();
        let mut got = vec![0.0; model.total_output_len()];
        model.output_sens_action(&mut ws, 0.0, &y, &[5.0, 9.0], &[1.0], &mut got);
        assert!((got[0] - 4.0).abs() < 1e-10, "expected 4, got {}", got[0]);
    }

    #[test]
    fn output_sens_project_seeds_the_requested_parameter() {
        // dH/dk1 = y[1] = 4, while dH/dk0 = y[0] = 3.
        let (model, y) = build_trailing_param_sens_model();
        let mut ws = model.create_workspace();
        let y_sens = vec![0.0; model.n_states];
        let mut got = vec![0.0; model.total_output_len()];
        model.output_sens_project(&mut ws, 0.0, &y, &[5.0, 9.0], &y_sens, &mut got);
        assert_eq!(got.len(), 1);
        assert!((got[0] - 4.0).abs() < 1e-10, "expected 4, got {}", got[0]);
    }

    #[test]
    fn outputs_compile_and_evaluate() {
        let mut arena = Arena::new();
        let y_full = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let y0 = element(&mut arena, y_full, 0);
        let two = arena.alloc(Node::Scalar(2.0));
        let var0 = arena.alloc(Node::Mul(two, y0));

        let plain = compile(&arena, y_full, identity_mass_matrix(2), 2, 0);
        assert_eq!((plain.n_outputs(), plain.n_events()), (0, 0));
        assert_eq!((plain.total_output_len(), plain.total_event_len()), (0, 0));

        let outputs = [var0];
        let options = observing(ObservableKind::Outputs, &outputs);
        let model = compile_with(&arena, y_full, identity_mass_matrix(2), 2, 0, options);
        assert_eq!(model.n_outputs(), 1);
        assert_eq!(model.output_len_at(0), 1);

        let mut out = [0.0; 1];
        let mut ws = model.create_workspace();
        model.eval_observables(
            &mut ws,
            ObservableKind::Outputs,
            0.0,
            &[3.0, 4.0],
            &[],
            &[],
            &mut out,
        );
        assert!((out[0] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn test_outputs_compose_with_sensitivities() {
        let mut arena = Arena::new();
        let y_full = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let k = input(&mut arena, "k", 0, 0, 1);
        let rhs = arena.alloc(Node::Mul(k, y_full));
        let y0 = element(&mut arena, y_full, 0);

        let options = CompiledModelOptions {
            sensitivities: &[ParamIdx::new(0)],
            outputs: &[y0],
            ..CompiledModelOptions::default()
        };
        let model = compile_with(&arena, rhs, identity_mass_matrix(2), 2, 1, options);

        assert_eq!(model.n_sens_params(), 1);
        assert_eq!(model.n_outputs(), 1);
        assert_eq!(model.output_len_at(0), 1);

        let y_vals = [3.0, 4.0];
        let inputs = [2.0];
        let mut ws = model.create_workspace();

        let mut sens_out = [0.0; 2];
        model.eval_sens_all(&mut ws, 0.0, &y_vals, &inputs, &mut sens_out);
        assert!((sens_out[0] - 3.0).abs() < 1e-12);
        assert!((sens_out[1] - 4.0).abs() < 1e-12);

        let mut out = [0.0; 1];
        model.eval_observables(
            &mut ws,
            ObservableKind::Outputs,
            0.0,
            &y_vals,
            &[],
            &inputs,
            &mut out,
        );
        assert!((out[0] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn events_compile_and_evaluate() {
        let mut arena = Arena::new();
        let y_full = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let y0 = element(&mut arena, y_full, 0);
        let y1 = element(&mut arena, y_full, 1);
        let thresh0 = arena.alloc(Node::Scalar(0.5));
        let thresh1 = arena.alloc(Node::Scalar(1.0));
        let event0 = arena.alloc(Node::Sub(y0, thresh0));
        let event1 = arena.alloc(Node::Sub(y1, thresh1));
        let events = ObservableKind::Events;
        let observe = |roots: &[NodeId]| {
            let options = observing(events, roots);
            compile_with(&arena, y_full, identity_mass_matrix(2), 2, 0, options)
        };

        let model = observe(&[event0]);
        assert_eq!(model.n_events(), 1);
        assert_eq!(model.total_event_len(), 1);

        let mut ws = model.create_workspace();
        let mut out = [0.0; 1];
        for (y, want) in [([0.7, 1.0], 0.2), ([0.5, 1.0], 0.0), ([0.3, 1.0], -0.2)] {
            model.eval_observables(&mut ws, events, 0.0, &y, &[], &[], &mut out);
            assert!((out[0] - want).abs() < 1e-12, "{y:?}: got {}", out[0]);
        }

        let model = observe(&[event0, event1]);
        assert_eq!((model.n_events(), model.total_event_len()), (2, 2));
        let mut ws = model.create_workspace();
        let mut out = [0.0; 2];
        model.eval_observables(&mut ws, events, 0.0, &[0.7, 1.5], &[], &[], &mut out);
        assert!((out[0] - 0.2).abs() < 1e-12);
        assert!((out[1] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_events_compose_with_outputs() {
        let mut arena = Arena::new();
        let y_full = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let y0 = element(&mut arena, y_full, 0);
        let two = arena.alloc(Node::Scalar(2.0));
        let output_expr = arena.alloc(Node::Mul(two, y0));
        let thresh = arena.alloc(Node::Scalar(0.5));
        let event_expr = arena.alloc(Node::Sub(y0, thresh));

        let options = CompiledModelOptions {
            outputs: &[output_expr],
            events: &[event_expr],
            ..CompiledModelOptions::default()
        };
        let model = compile_with(&arena, y_full, identity_mass_matrix(2), 2, 0, options);

        assert_eq!(model.n_outputs(), 1);
        assert_eq!(model.n_events(), 1);

        let mut ws = model.create_workspace();
        let (mut out_val, mut event_val) = ([0.0; 1], [0.0; 1]);
        let y = [3.0, 4.0];
        model.eval_observables(
            &mut ws,
            ObservableKind::Outputs,
            0.0,
            &y,
            &[],
            &[],
            &mut out_val,
        );
        model.eval_observables(
            &mut ws,
            ObservableKind::Events,
            0.0,
            &y,
            &[],
            &[],
            &mut event_val,
        );

        assert!((out_val[0] - 6.0).abs() < 1e-12);
        assert!((event_val[0] - 2.5).abs() < 1e-12);
    }

    #[test]
    fn two_or_more_observables_fuse_bitwise_what_their_own_tapes_do() {
        // Two observables sharing the subexpression `y[0]*y[1] + y[0]`.
        let mut arena = Arena::new();
        let y_full = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let y0 = element(&mut arena, y_full, 0);
        let y1 = element(&mut arena, y_full, 1);
        let prod = arena.alloc(Node::Mul(y0, y1));
        let shared = arena.alloc(Node::Add(prod, y0));
        let half = arena.alloc(Node::Scalar(0.5));
        let first = arena.alloc(Node::Sub(shared, half));
        let two = arena.alloc(Node::Scalar(2.0));
        let second = arena.alloc(Node::Mul(shared, two));

        let options = CompiledModelOptions {
            outputs: &[first, second],
            events: &[first, second],
            ..CompiledModelOptions::default()
        };
        let model = compile_with(&arena, y_full, identity_mass_matrix(2), 2, 0, options);
        for kind in [ObservableKind::Outputs, ObservableKind::Events] {
            assert!(model.observables(kind).fused_expr().is_some());
        }
        assert_eq!(model.total_output_len(), 2);

        // (n_states, k) F-contiguous states, and the k times they pair with.
        let ts = [0.0, 0.5, 1.0];
        let y_cols = [0.7, 1.5, 0.3, -2.0, 1.25, 0.0];

        let mut expected = [0.0; 6];
        for (lane, &t) in ts.iter().enumerate() {
            let y = &y_cols[lane * 2..(lane + 1) * 2];
            for (row, expr) in model.observable_exprs(ObservableKind::Outputs).enumerate() {
                let mut scratch = vec![0.0; expr.scratch_len()];
                expected[lane * 2 + row] = expr.eval(&mut scratch, t, y, &[], &[])[0];
            }
        }

        let mut ws = model.create_workspace();
        for kind in [ObservableKind::Outputs, ObservableKind::Events] {
            for (lane, &t) in ts.iter().enumerate() {
                let mut fused = [0.0; 2];
                let y = &y_cols[lane * 2..(lane + 1) * 2];
                model.eval_observables(&mut ws, kind, t, y, &[], &[], &mut fused);
                assert_eq!(fused[0].to_bits(), expected[lane * 2].to_bits());
                assert_eq!(fused[1].to_bits(), expected[lane * 2 + 1].to_bits());
            }
        }

        let mut batched = [0.0; 6];
        model.eval_outputs_batch(&mut ws, &ts, &y_cols, &[], &mut batched);
        for (got, want) in batched.iter().zip(&expected) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    #[test]
    fn a_lone_observable_compiles_no_fused_tape() {
        let mut arena = Arena::new();
        let y_full = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let y0 = element(&mut arena, y_full, 0);
        let half = arena.alloc(Node::Scalar(0.5));
        let event0 = arena.alloc(Node::Sub(y0, half));

        let events = [event0];
        let options = observing(ObservableKind::Events, &events);
        let model = compile_with(&arena, y_full, identity_mass_matrix(2), 2, 0, options);

        assert!(
            model
                .observables(ObservableKind::Events)
                .fused_expr()
                .is_none()
        );
    }

    /// `f(y) = k * y` with `H = k * y[0]^2 - offset`, as `kind`, and sensitivities on `k`.
    fn build_test_model_with_observable_and_sens(
        kind: ObservableKind,
        offset: f64,
    ) -> CompiledModel {
        let mut arena = Arena::new();
        let y_full = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let y0 = element(&mut arena, y_full, 0);
        let k = input(&mut arena, "k", 0, 0, 1);
        let two = arena.alloc(Node::Scalar(2.0));
        let offset = arena.alloc(Node::Scalar(offset));
        let rhs = arena.alloc(Node::Mul(k, y_full));
        let y0_sq = arena.alloc(Node::Pow(y0, two));
        let ky0_sq = arena.alloc(Node::Mul(k, y0_sq));
        let observable = arena.alloc(Node::Sub(ky0_sq, offset));

        let observables = [observable];
        let options = CompiledModelOptions {
            sensitivities: &[ParamIdx::new(0)],
            ..observing(kind, &observables)
        };
        compile_with(&arena, rhs, identity_mass_matrix(2), 2, 1, options)
    }

    #[test]
    fn output_actions_match_finite_differences() {
        let kind = ObservableKind::Outputs;
        let model = build_test_model_with_observable_and_sens(kind, 1.0);
        let mut ws = model.create_workspace();
        let (t, y, inputs) = (0.3, [3.0; 2], [2.0]);
        let len = model.observables(kind).total_len();
        let h = 1e-6;
        let central = |ws: &mut Workspace, plus: (&[f64], &[f64]), minus: (&[f64], &[f64])| {
            let (mut at_plus, mut at_minus) = (vec![0.0; len], vec![0.0; len]);
            model.eval_observables(ws, kind, t, plus.0, &[], plus.1, &mut at_plus);
            model.eval_observables(ws, kind, t, minus.0, &[], minus.1, &mut at_minus);
            let quotient = |(p, m): (&f64, &f64)| (p - m) / (2.0 * h);
            at_plus
                .iter()
                .zip(&at_minus)
                .map(quotient)
                .collect::<Vec<f64>>()
        };

        let mut by_p = vec![0.0; len];
        model.output_sens_action(&mut ws, t, &y, &inputs, &[1.0], &mut by_p);
        let fd_p = central(&mut ws, (&y, &[2.0 + h]), (&y, &[2.0 - h]));

        let mut by_y = vec![0.0; len];
        model.output_jac_action(&mut ws, t, &y, &inputs, &[1.0, 0.0], &mut by_y);
        let fd_y = central(
            &mut ws,
            (&[3.0 + h, 3.0], &inputs),
            (&[3.0 - h, 3.0], &inputs),
        );

        for (got, fd) in by_p.iter().zip(&fd_p).chain(by_y.iter().zip(&fd_y)) {
            assert!((got - fd).abs() < 1e-5, "got {got}, fd {fd}");
        }
    }

    #[test]
    fn the_upsampling_output_compiles_and_evaluates() {
        let mut arena = Arena::new();
        let y_full = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let k = input(&mut arena, "k", 0, 0, 1);
        let y1 = element(&mut arena, y_full, 1);
        let scaled = arena.alloc(Node::Mul(k, y1));
        let sens = [ParamIdx::new(0)];

        let plain = compile_with_sens(&arena, y_full, identity_mass_matrix(2), 2, 1, &sens);
        assert_eq!(plain.upsampling_len(), 0);

        let options = CompiledModelOptions {
            sensitivities: &sens,
            upsampling: Some(scaled),
            ..CompiledModelOptions::default()
        };
        let model = compile_with(&arena, y_full, identity_mass_matrix(2), 2, 1, options);
        assert_eq!(model.upsampling_len(), 1);
        assert_eq!((model.n_outputs(), model.n_events()), (0, 0));

        let mut ws = model.create_workspace();
        let mut out = [0.0; 1];
        let upsampling = ObservableKind::Upsampling;
        model.eval_observables(&mut ws, upsampling, 0.0, &[3.0, 4.0], &[], &[2.5], &mut out);
        assert_eq!(out[0].to_bits(), 10.0_f64.to_bits());
    }

    #[test]
    #[should_panic(expected = "observable tangents are compiled only for outputs")]
    fn the_upsampling_output_carries_no_tangents_even_with_sensitivities() {
        let model = build_test_model_with_observable_and_sens(ObservableKind::Upsampling, 1.0);
        let mut ws = model.create_workspace();
        let mut out = [0.0; 1];
        let kind = ObservableKind::Upsampling;
        let scratch = ws.observable_scratch(kind);
        model
            .observables(kind)
            .jac_action(scratch, 0.3, &[3.0; 2], &[2.0], &[1.0, 0.0], &mut out);
    }

    #[test]
    #[should_panic(expected = "observable tangents are compiled only for outputs")]
    fn events_carry_no_tangents_even_with_sensitivities() {
        let model = build_test_model_with_observable_and_sens(ObservableKind::Events, 1.0);
        let mut ws = model.create_workspace();
        let mut out = [0.0; 1];
        let kind = ObservableKind::Events;
        let scratch = ws.observable_scratch(kind);
        model
            .observables(kind)
            .jac_action(scratch, 0.3, &[3.0; 2], &[2.0], &[1.0, 0.0], &mut out);
    }

    #[test]
    fn output_sens_project_equals_action_sum() {
        // projection[k] must equal dH/dp . e_k + dH/dy . y_sens_k
        let model = build_test_model_with_observable_and_sens(ObservableKind::Outputs, 0.0);
        let mut ws = model.create_workspace();
        let (t, y, inputs) = (0.3, [3.0; 2], [2.0]);
        let n_s = model.n_sens_params();
        let n_states = model.n_states;
        let n_out = model.total_output_len();

        let y_sens: Vec<f64> = (0..n_s * n_states)
            .map(|i| 0.1 * (i as f64 + 1.0))
            .collect();
        let mut got = vec![0.0; n_s * n_out];
        model.output_sens_project(&mut ws, t, &y, &inputs, &y_sens, &mut got);

        for k in 0..n_s {
            let mut e_k = vec![0.0; n_s];
            e_k[k] = 1.0;
            let mut sens_term = vec![0.0; n_out];
            model.output_sens_action(&mut ws, t, &y, &inputs, &e_k, &mut sens_term);
            let mut jac_term = vec![0.0; n_out];
            let direction = &y_sens[k * n_states..(k + 1) * n_states];
            model.output_jac_action(&mut ws, t, &y, &inputs, direction, &mut jac_term);
            for o in 0..n_out {
                let expected = sens_term[o] + jac_term[o];
                assert!(
                    (got[k * n_out + o] - expected).abs() < 1e-12,
                    "k={k} o={o}: got {} want {}",
                    got[k * n_out + o],
                    expected
                );
            }
        }
    }

    #[test]
    fn an_output_reading_an_input_the_rhs_does_not_is_seeded() {
        // `late` sits past every input the rhs reads, so `dp` must span the whole arena's.
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let k = input(&mut arena, "k", 0, 0, 1);
        let rhs = arena.alloc(Node::Mul(k, y));
        let late = input(&mut arena, "late", 1, 1, 1);
        let y0 = element(&mut arena, y, 0);
        let output = arena.alloc(Node::Mul(late, y0));

        let options = CompiledModelOptions {
            sensitivities: &[ParamIdx::new(0)],
            outputs: &[output],
            ..CompiledModelOptions::default()
        };
        let model = compile_with(&arena, rhs, identity_mass_matrix(2), 2, 2, options);

        let mut ws = model.create_workspace();
        let (y_vals, inputs) = ([3.0, 4.0], [2.0, 5.0]);
        let mut sens = [f64::NAN];
        model.output_sens_action(&mut ws, 0.0, &y_vals, &inputs, &[1.0], &mut sens);
        assert!(sens[0].abs() < 1e-15, "H does not read k, got {}", sens[0]);

        // dH/dk + dH/dy . s = 0 + late * s_0.
        let mut projected = [f64::NAN];
        model.output_sens_project(&mut ws, 0.0, &y_vals, &inputs, &[0.5, 0.0], &mut projected);
        assert!((projected[0] - 2.5).abs() < 1e-12, "got {}", projected[0]);
    }

    #[test]
    #[should_panic(expected = "only with sensitivities")]
    fn observables_skip_their_tangent_tapes_without_sensitivities() {
        let mut arena = Arena::new();
        let y = arena.alloc(Node::StateVector { start: 0, end: 2 });
        let outputs = [y];
        let options = observing(ObservableKind::Outputs, &outputs);
        let model = compile_with(&arena, y, identity_mass_matrix(2), 2, 0, options);

        let mut out = [0.0; 2];
        model.output_jac_action(
            &mut model.create_workspace(),
            0.0,
            &[1.0, 2.0],
            &[],
            &[1.0, 0.0],
            &mut out,
        );
    }
}
