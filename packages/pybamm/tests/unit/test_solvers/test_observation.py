"""Tests for solution observation and variable observers."""

import pickle
from itertools import pairwise
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import scipy

import pybamm
from pybamm.solvers import variable_observer
from pybamm.solvers.observation import ObserverCache
from pybamm.solvers.rust_lowering import RustModelLowering
from pybamm.solvers.variable_observer import (
    CasadiObserver,
    NativeObserver,
    SegmentSelector,
    SharedOutputLeaf,
    SharedOutputs,
    _chain_rule_sensitivities,
    _sweep_sensitivities,
    as_observer,
    pack_sensitivity_dict,
)


@pytest.fixture(scope="module")
def spm_solution():
    # CasADi whatever the default, since these tests read CasADi leaves
    model = pybamm.lithium_ion.SPM()
    model.convert_to_format = "casadi"
    return pybamm.Simulation(model).solve([0, 600])


def _split(solution, *boundaries):
    """``solution``'s trajectory as consecutive Solutions, cut at ``boundaries``."""
    model = solution.all_models[0]
    edges = [0, *boundaries, len(solution.t)]
    return [
        pybamm.Solution(
            solution.t[start:end],
            solution.all_ys[0][:, start:end],
            model,
            {},
            all_yps=solution.all_yps[0][:, start:end],
        )
        for start, end in pairwise(edges)
    ]


def _decay_model(factor):
    """A discretised model whose "w" is ``factor`` times its decaying state."""
    model = pybamm.BaseModel()
    u = pybamm.Variable("u")
    model.rhs = {u: -u}
    model.initial_conditions = {u: 1}
    model.variables = {"u": u, "w": factor * u}
    pybamm.Discretisation().process_model(model)
    return model


def _input_decay_model():
    """Discretised ``du/dt = -a u`` from ``u = 1``, with "a u" as a variable."""
    model = pybamm.BaseModel()
    u = pybamm.Variable("u")
    a = pybamm.InputParameter("a")
    model.rhs = {u: -a * u}
    model.initial_conditions = {u: 1}
    model.variables = {"u": u, "a u": a * u}
    pybamm.Discretisation().process_model(model)
    return model


def _solve_with_sensitivities(model, t0=0, n_times=11):
    """``model`` solved over ``[t0, t0 + 1]`` with ``a = 0.5``, for sensitivities."""
    return pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12).solve(
        model,
        [t0, t0 + 1],
        t_interp=np.linspace(t0, t0 + 1, n_times),
        inputs={"a": 0.5},
        calculate_sensitivities=True,
    )


def _exact_a_u_sensitivity(tau):
    """d(a u)/da at times ``tau`` after a restart from ``u = 1``, with ``a = 0.5``."""
    u = np.exp(-0.5 * tau)
    return u - 0.5 * tau * u


class TestObserverCache:
    def test_each_segment_reads_through_its_own_model(self):
        doubled, tripled = _decay_model(2), _decay_model(3)
        first = pybamm.IDAKLUSolver().solve(doubled, [0, 1])
        second = pybamm.IDAKLUSolver().solve(tripled, [1, 2])

        joined = first + second

        np.testing.assert_allclose(joined["w"](0.5), 2 * first["u"](0.5), rtol=1e-6)
        np.testing.assert_allclose(joined["w"](1.5), 3 * second["u"](1.5), rtol=1e-6)
        leaves = joined["w"]._observer.leaves
        assert leaves[0] is first["w"]._observer.leaves[0]
        assert leaves[1] is second["w"]._observer.leaves[0]
        assert leaves[0] is not leaves[1]

    def test_solving_a_model_again_reuses_its_leaves(self):
        model = _decay_model(2)
        solver = pybamm.IDAKLUSolver()
        leaf = solver.solve(model, [0, 1])["w"]._observer.leaves[0]

        assert solver.solve(model, [0, 2])["w"]._observer.leaves[0] is leaf

    def test_derived_solutions_reuse_the_models_leaves(self, spm_solution):
        name = "Voltage [V]"
        leaf = spm_solution[name]._observer.leaves[0]
        first, second = _split(spm_solution, 5)

        for derived in (
            spm_solution.first_state,
            spm_solution.last_state,
            spm_solution.copy(),
            first + second,
            pybamm.Solution.from_sub_solutions([first, second]),
        ):
            assert all(each is leaf for each in derived[name]._observer.leaves)

    def test_a_model_copy_starts_with_its_leaves_and_grows_apart(self):
        model = _decay_model(2)
        leaf = pybamm.IDAKLUSolver().solve(model, [0, 1])["w"]._observer.leaves[0]
        model_copy = model.new_copy()

        solution = pybamm.IDAKLUSolver().solve(model_copy, [0, 1])
        assert solution["w"]._observer.leaves[0] is leaf
        solution["u"]
        assert "u" in ObserverCache.of(model_copy)._casadi_leaves
        assert "u" not in ObserverCache.of(model)._casadi_leaves

    def test_a_model_pickled_before_the_cache_existed_builds_one(self):
        model = _decay_model(2)
        del model._observer_cache

        restored = pickle.loads(pickle.dumps(model))

        assert restored._observer_cache is None
        solution = pybamm.IDAKLUSolver().solve(restored, [0, 1])
        np.testing.assert_allclose(solution["w"].entries, 2 * solution["u"].entries)
        assert "w" in ObserverCache.of(restored)._casadi_leaves

    def test_pickling_a_model_drops_its_chain_rules(self):
        model = _input_decay_model()
        expected = _solve_with_sensitivities(model)["a u"].sensitivities["a"]
        assert ObserverCache.of(model).chain_rules

        restored = pickle.loads(pickle.dumps(model))  # nosec B301

        assert "a u" in restored._observer_cache._casadi_leaves
        assert "_chain_rules" not in restored._observer_cache.__dict__
        sensitivities = _solve_with_sensitivities(restored)["a u"].sensitivities
        np.testing.assert_allclose(sensitivities["a"], expected)

    def test_a_time_integral_is_converted_once_per_model(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -u}
        model.initial_conditions = {u: 1}
        model.variables = {
            "u": u,
            "Q": pybamm.ExplicitTimeIntegral(u, pybamm.Scalar(1)),
            "Q squared": pybamm.ExplicitTimeIntegral(u, pybamm.Scalar(0)) ** 2,
        }
        pybamm.Discretisation().process_model(model)
        solver = pybamm.IDAKLUSolver()
        convert = pybamm.Solution._convert_to_casadi

        with mock.patch.object(
            pybamm.Solution, "_convert_to_casadi", autospec=True, side_effect=convert
        ) as spy:
            for t_end in (1, 2):
                solution = solver.solve(model, [0, t_end])
                integral = scipy.integrate.trapezoid(solution["u"].entries, solution.t)
                np.testing.assert_allclose(solution["Q"].entries, [1 + integral])
                np.testing.assert_allclose(solution["Q squared"].entries, [integral**2])

        # u, Q and Q squared, each once across both solves
        assert spy.call_count == 3


def _rust_decay_model(factor):
    model = _decay_model(factor)
    model.convert_to_format = "rust"
    return model


def _solved_input_decay_model():
    """A Rust model whose "w" is input ``c`` times a state decaying at rate ``k``."""
    model = pybamm.BaseModel()
    u = pybamm.Variable("u")
    model.rhs = {u: -pybamm.InputParameter("k") * u}
    model.initial_conditions = {u: 1}
    model.variables = {"w": pybamm.InputParameter("c") * u}
    pybamm.Discretisation().process_model(model)
    model.convert_to_format = "rust"
    return model, pybamm.IDAKLUSolver().solve(model, [0, 1], inputs={"c": 2, "k": 1})


class TestNativeReading:
    def test_a_rust_solve_reads_through_its_model_s_graph(self):
        model = _rust_decay_model(2)
        solver = pybamm.IDAKLUSolver()
        solution = solver.solve(model, [0, 1])

        lowering = RustModelLowering.current(model)
        assert lowering.compiled is solver._setup["rust_model"]
        assert isinstance(solution["w"]._observer, NativeObserver)
        np.testing.assert_allclose(solution["w"].entries, 2 * solution["u"].entries)

    def test_derived_solutions_read_through_the_same_tapes(self):
        solution = pybamm.IDAKLUSolver().solve(_rust_decay_model(2), [0, 1])
        leaf = solution["w"]._observer.leaves[0]

        for derived in (solution.copy(), solution.first_state, solution.last_state):
            assert derived["w"]._observer.leaves == [leaf]

    def test_solutions_of_two_rust_models_join_natively(self):
        first = pybamm.IDAKLUSolver().solve(_rust_decay_model(2), [0, 1])
        second = pybamm.IDAKLUSolver().solve(_rust_decay_model(3), [1, 2])

        joined = first + second

        assert isinstance(joined["w"]._observer, NativeObserver)
        np.testing.assert_allclose(joined["w"](0.5), 2 * first["u"](0.5), rtol=1e-6)
        np.testing.assert_allclose(joined["w"](1.5), 3 * second["u"](1.5), rtol=1e-6)

    def test_a_join_with_a_casadi_segment_reads_through_casadi(self):
        casadi_model = _decay_model(3)
        casadi_model.convert_to_format = "casadi"
        first = pybamm.IDAKLUSolver().solve(_rust_decay_model(2), [0, 1])
        second = pybamm.IDAKLUSolver().solve(casadi_model, [1, 2])

        joined = first + second

        assert isinstance(joined["w"]._observer, CasadiObserver)
        np.testing.assert_allclose(joined["w"](0.5), 2 * first["u"](0.5), rtol=1e-6)
        np.testing.assert_allclose(joined["w"](1.5), 3 * second["u"](1.5), rtol=1e-6)

    def test_a_model_switched_back_to_casadi_reads_through_casadi(self):
        model = _rust_decay_model(2)
        solution = pybamm.IDAKLUSolver().solve(model, [0, 1])

        model.convert_to_format = "casadi"

        assert isinstance(solution["w"]._observer, CasadiObserver)

    def test_setting_up_again_keeps_the_graph_s_tapes(self):
        model = _rust_decay_model(2)
        leaf = pybamm.IDAKLUSolver().solve(model, [0, 1])["w"]._observer.leaves[0]

        solution = pybamm.IDAKLUSolver().solve(model, [0, 1])

        assert solution["w"]._observer.leaves[0] is leaf

    def test_setting_up_again_leaves_how_a_solution_without_yps_is_read(self):
        model = _rust_decay_model(2)
        solver = pybamm.IDAKLUSolver(options={"hermite_interpolation": False})
        solution = solver.solve(model, [0, 1])
        assert not solution.hermite_interpolation
        before = solution["w"].entries

        pybamm.IDAKLUSolver().set_up(model)
        solution.update("w")

        assert isinstance(solution["w"]._observer, NativeObserver)
        np.testing.assert_array_equal(solution["w"].entries, before)

    def test_a_variable_given_a_new_expression_is_read_afresh(self):
        model = _rust_decay_model(2)
        before = pybamm.IDAKLUSolver().solve(model, [0, 1])["w"].entries

        model.update_processed_variables({"w": model.get_processed_variable("w") * 2})
        after = pybamm.IDAKLUSolver().solve(model, [0, 1])["w"].entries

        np.testing.assert_allclose(after, 2 * before)

    def test_inputs_in_another_order_read_through_the_same_graph(self):
        model, solution = _solved_input_decay_model()
        lowering = RustModelLowering.current(model)

        reordered = pybamm.Solution(
            solution.all_ts, solution.all_ys, solution.all_models, [{"k": 1, "c": 2}]
        )

        np.testing.assert_allclose(reordered["w"].entries, solution["w"].entries)
        assert RustModelLowering.current(model) is lowering

    def test_other_inputs_read_through_a_graph_that_leaves_the_model_s(self):
        model, solution = _solved_input_decay_model()
        lowering = RustModelLowering.current(model)
        compiled = lowering.compiled

        other = pybamm.Solution(
            solution.all_ts,
            solution.all_ys,
            solution.all_models,
            [{"c": 2, "k": 1, "unused": 0.0}],
        )

        np.testing.assert_allclose(other["w"].entries, solution["w"].entries)
        assert RustModelLowering.current(model) is lowering
        assert lowering.compiled is compiled

    def test_other_inputs_lower_the_model_once_per_set_of_names(self):
        from pybamm.solvers.observation import _lowering_for

        model, _ = _solved_input_decay_model()
        first = _lowering_for(model, {"c": 2, "k": 1, "unused": 0.0})

        assert first is not RustModelLowering.current(model)
        assert _lowering_for(model, {"unused": 3.0, "k": 0, "c": 1}) is first

    def test_observing_an_input_the_model_lacks_leaves_its_graph_alone(self):
        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = "rust"
        sim = pybamm.Simulation(model)
        solution = sim.solve([0, 600])
        lowering = RustModelLowering.current(sim.built_model)

        with pytest.raises(pybamm.SolverError, match=r"'other' is not one of"):
            solution.observe(pybamm.InputParameter("other") * pybamm.t)

        assert lowering.graph.input_index("other") is None
        assert solution["Voltage [V]"].entries.size > 0
        assert RustModelLowering.current(sim.built_model) is lowering
        assert lowering.compiled is not None

    def test_a_model_copy_reads_through_a_graph_of_its_own(self):
        model = _rust_decay_model(2)
        solution = pybamm.IDAKLUSolver().solve(model, [0, 1])
        leaf = solution["w"]._observer.leaves[0]

        copy = model.new_copy()
        copied = pybamm.IDAKLUSolver().solve(copy, [0, 1])

        assert RustModelLowering.current(copy) is not RustModelLowering.current(model)
        assert copied["w"]._observer.leaves[0] is not leaf
        np.testing.assert_allclose(copied["w"].entries, solution["w"].entries)


class _Variable:
    """The slice of ProcessedVariable an observer is allowed to read."""

    def __init__(self, all_ts, all_ys, all_yps=None):
        self.all_ts = all_ts
        self._gaps = ()
        self.all_ys = all_ys
        self.all_yps = all_yps
        self.all_inputs = [{} for _ in all_ts]
        self.t_pts = np.concatenate(all_ts)

    @property
    def hermite_interpolation(self):
        return self.all_yps is not None

    def _leaf_shape(self, t):
        return [len(t)]


class _Leaf:
    """Stand-in for a compiled tape: records its calls, returns 2*y0."""

    def __init__(self):
        self.trajectory_calls = []
        self.hermite_calls = []

    def eval_trajectory(self, ts, ys, inputs):
        self.trajectory_calls.append((ts, ys))
        return np.asfortranarray(2.0 * np.asarray(ys)[:1, :])

    def eval_trajectory_hermite(self, t_query, ts, ys, yps, inputs):
        self.hermite_calls.append(t_query)
        return np.asfortranarray(np.zeros((1, len(t_query))))


class TestNativeObserverStandalone:
    def test_observe_raw_evaluates_every_segment(self):
        leaves = [_Leaf(), _Leaf()]
        observer = NativeObserver(leaves)
        variable = _Variable(
            [np.array([0.0, 1.0]), np.array([2.0])],
            [np.array([[1.0, 2.0]]), np.array([[3.0]])],
        )

        np.testing.assert_allclose(observer.observe_raw(variable), [2.0, 4.0, 6.0])
        assert observer.leaves is leaves

    def test_outputs_only_solves_evaluate_on_shaped_zeros(self):
        leaf = _Leaf()
        observer = NativeObserver([leaf], placeholder_states=[3])
        variable = _Variable([np.array([0.0, 1.0])], [np.zeros((0, 0))])

        np.testing.assert_allclose(observer.observe_raw(variable), [0.0, 0.0])
        _, ys = leaf.trajectory_calls[0]
        assert ys.shape == (3, 2)

    def test_empty_segments_are_skipped(self):
        leaves = [_Leaf(), _Leaf()]
        observer = NativeObserver(leaves)
        variable = _Variable(
            [np.array([]), np.array([0.0, 1.0])],
            [np.zeros((1, 0)), np.array([[1.0, 2.0]])],
        )

        np.testing.assert_allclose(observer.observe_raw(variable), [2.0, 4.0])
        assert leaves[0].trajectory_calls == []

    def test_the_query_times_a_leaf_is_handed_are_the_observer_s_own(self):
        # A shared tape keeps its last call, so a leaf must not see the caller's array.
        leaf = _Leaf()
        observer = NativeObserver([leaf])
        variable = _Variable(
            [np.array([0.0, 1.0])],
            [np.array([[1.0, 2.0]])],
            all_yps=[np.array([[0.0, 0.0]])],
        )

        t = np.array([0.2, 0.7])
        observer.observe_hermite(variable, t)
        t[:] = [0.9, 0.95]
        np.testing.assert_array_equal(leaf.hermite_calls[0], [0.2, 0.7])

    def test_segment_selection_is_computed_once_per_observer(self):
        observer = NativeObserver([_Leaf()])
        variable = _Variable([np.array([0.0, 1.0])], [np.array([[1.0, 2.0]])])

        observer.observe_raw(variable)
        selector = observer._selector
        observer.observe_raw(variable)
        assert observer._selector is selector


class _SharedFunction:
    """Stand-in for a multi-output CompiledFunction: records its calls."""

    output_names = ("a", "b")
    output_lens = (2, 1)
    input_names = ("p",)
    vp_len = 1

    output_len = 3

    def __init__(self):
        self.calls = []
        self.jvp_calls = []

    def eval_trajectory(self, ts, ys, inputs):
        self.calls.append(("eval_trajectory", ts))
        return np.vstack(
            [
                np.asarray(ys)[:1] * 2.0,
                np.asarray(ys)[:1] * 3.0,
                np.asarray(ys)[:1] * 5.0,
            ]
        )

    def jvp_trajectory(self, ts, ys, inputs, vy_traj, vp=None):
        self.jvp_calls.append((vy_traj, vp))
        seed = 0.0 if vp is None else float(vp[0])
        row = np.asarray(vy_traj)[:1]
        return np.vstack([row * 2.0, row * 3.0, row * 5.0]) + seed


class TestSharedOutputs:
    def _shared(self):
        function = _SharedFunction()
        shared = SharedOutputs(function)
        return (
            function,
            shared,
            SharedOutputLeaf(shared, "a"),
            SharedOutputLeaf(shared, "b"),
        )

    def test_each_leaf_sees_only_its_own_rows(self):
        _, _, leaf_a, leaf_b = self._shared()
        ys = np.array([[1.0, 2.0]])
        np.testing.assert_allclose(
            leaf_a.eval_trajectory(np.array([0.0, 1.0]), ys, {}),
            [[2.0, 4.0], [3.0, 6.0]],
        )
        np.testing.assert_allclose(
            leaf_b.eval_trajectory(np.array([0.0, 1.0]), ys, {}), [[5.0, 10.0]]
        )
        assert leaf_a.output_len == 2
        assert leaf_b.output_len == 1

    def test_one_evaluation_serves_every_leaf_of_a_call(self):
        function, _, leaf_a, leaf_b = self._shared()
        ts, ys = np.array([0.0, 1.0]), np.array([[1.0, 2.0]])
        leaf_a.eval_trajectory(ts, ys, {})
        leaf_b.eval_trajectory(ts, ys, {})
        assert len(function.calls) == 1

    def test_a_different_call_evaluates_afresh(self):
        function, _, leaf_a, leaf_b = self._shared()
        ys = np.array([[1.0, 2.0]])
        leaf_a.eval_trajectory(np.array([0.0, 1.0]), ys, {})
        leaf_b.eval_trajectory(np.array([2.0, 3.0]), ys, {})
        assert len(function.calls) == 2

    def test_equal_arrays_from_different_objects_still_share(self):
        function, _, leaf_a, leaf_b = self._shared()
        leaf_a.eval_trajectory(np.array([0.0, 1.0]), np.array([[1.0, 2.0]]), {})
        leaf_b.eval_trajectory(np.array([0.0, 1.0]), np.array([[1.0, 2.0]]), {})
        assert len(function.calls) == 1

    def test_the_held_result_is_released_once_every_leaf_has_read_it(self):
        _, shared, leaf_a, leaf_b = self._shared()
        ts, ys = np.array([0.0, 1.0]), np.array([[1.0, 2.0]])
        leaf_a.eval_trajectory(ts, ys, {})
        assert shared._result is not None
        leaf_b.eval_trajectory(ts, ys, {})
        assert shared._result is None

    @staticmethod
    def _sweep_arguments():
        """``(ts, ys, dy_dp)`` for a two-time, one-state, two-parameter sweep."""
        return (
            np.array([0.0, 1.0]),
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 0.5], [0.25, 2.0]]),
        )

    def test_one_sweep_per_parameter_serves_the_whole_set(self):
        function, _, leaf_a, leaf_b = self._shared()
        ts, ys, dy_dp = self._sweep_arguments()

        # sensitivity_names is rebuilt per variable: equal, but not the same list.
        _chain_rule_sensitivities(leaf_a, ts, ys, {}, dy_dp, ["p", "q"])
        _chain_rule_sensitivities(leaf_b, ts, ys, {}, dy_dp, ["p", "q"])
        assert len(function.jvp_calls) == 2

    def test_each_leaf_takes_its_own_rows_of_the_set_s_sweep(self):
        function, _, leaf_a, leaf_b = self._shared()
        ts, ys, dy_dp = self._sweep_arguments()
        names = ["p", "q"]

        blocks = _sweep_sensitivities(function, ts, ys, {}, dy_dp, names).reshape(
            len(ts), function.output_len, len(names)
        )
        np.testing.assert_array_equal(
            _chain_rule_sensitivities(leaf_a, ts, ys, {}, dy_dp, names),
            blocks[:, 0:2, :].reshape(2 * len(ts), len(names)),
        )
        np.testing.assert_array_equal(
            _chain_rule_sensitivities(leaf_b, ts, ys, {}, dy_dp, names),
            blocks[:, 2:3, :].reshape(len(ts), len(names)),
        )

    def test_pickling_drops_the_held_result(self):
        import pickle

        function = _SharedFunction()
        shared = SharedOutputs(function)
        leaf = SharedOutputLeaf(shared, "a")
        leaf.eval_trajectory(np.array([0.0]), np.array([[1.0]]), {})
        restored = pickle.loads(pickle.dumps(shared))
        assert restored._result is None
        assert restored.span("b") == slice(2, 3)


class TestSegmentSelector:
    def test_full_range_keeps_every_nonempty_segment(self):
        selector = SegmentSelector(
            [np.array([]), np.array([0.0, 1.0]), np.array([2.0])]
        )
        np.testing.assert_array_equal(
            selector.select(np.array([0.0]), full_range=True), [1, 2]
        )

    def test_restricted_range_keeps_only_covering_segments(self):
        selector = SegmentSelector([np.array([0.0, 1.0]), np.array([2.0, 3.0])])
        np.testing.assert_array_equal(
            selector.select(np.array([2.5]), full_range=False), [1]
        )

    def test_extrapolating_past_the_end_keeps_the_last_segment(self):
        selector = SegmentSelector([np.array([0.0, 1.0]), np.array([2.0, 3.0])])
        np.testing.assert_array_equal(
            selector.select(np.array([4.0]), full_range=False), [1]
        )

    def test_segments_that_meet_on_adjacent_floats_leave_no_gap(self):
        # As a split solve's segments meet: at t and the float after it
        after = np.nextafter(1.0, np.inf)
        selector = SegmentSelector([np.array([0.0, 1.0]), np.array([after, 2.0])])

        assert selector.in_gaps(np.array([0.5, 1.0, after, 1.5])) is None

    def test_a_time_in_a_gap_is_flagged(self):
        selector = SegmentSelector([np.array([0.0, 1.0]), np.array([2.0, 3.0])])

        in_gap = selector.in_gaps(np.array([2.5, 1.5, 0.5, 4.0, 1.0, 2.0]))

        np.testing.assert_array_equal(in_gap, [False, True, False, False] + [False] * 2)
        assert selector.in_gaps(1.5).ndim == 0
        assert selector.between_touching(np.array([1.5])) is None

    def test_only_the_given_gaps_have_no_value(self):
        # A join dropped the second segment's first time, 1, for repeating the first's
        # last; the third starts after a gap
        all_ts = [np.array([0.0, 1.0]), np.array([1.1, 2.0]), np.array([3.0, 4.0])]
        selector = SegmentSelector(all_ts, ((2.0, 3.0),))
        t = np.array([0.5, 1.05, 1.5, 2.5, 3.5])

        np.testing.assert_array_equal(selector.in_gaps(t), [0, 0, 0, 1, 0])
        np.testing.assert_array_equal(selector.between_touching(t), [0, 1, 0, 0, 0])
        assert selector.between_touching(2.5) is None
        assert selector.between_touching(1.05).ndim == 0

    def test_segments_that_all_touch_have_no_gaps(self):
        selector = SegmentSelector([np.array([0.0, 1.0]), np.array([1.1, 2.0])], ())

        assert selector.in_gaps(np.array([1.05, 1.5])) is None


class TestObserverSegments:
    def test_selection_follows_the_variable_asked_about(self):
        observer = CasadiObserver([None, None])
        early = SimpleNamespace(
            all_ts=[np.array([0.0, 1.0]), np.array([1.0, 2.0])], _gaps=()
        )
        late = SimpleNamespace(
            all_ts=[np.array([0.0, 5.0]), np.array([5.0, 9.0])], _gaps=()
        )
        t = np.array([3.0])

        np.testing.assert_array_equal(observer.segments(early, t, False), [1])
        np.testing.assert_array_equal(observer.segments(late, t, False), [0])
        np.testing.assert_array_equal(observer.segments(early, t, False), [1])

    def test_an_observer_shared_across_solutions_reads_each_correctly(
        self, spm_solution
    ):
        name = "Voltage [V]"
        early = pybamm.Solution.from_sub_solutions(_split(spm_solution, 3))
        late = pybamm.Solution.from_sub_solutions(_split(spm_solution, 12))
        t = np.array([spm_solution.t[6]])
        base = [m.get_processed_variable_or_event(name) for m in early.all_models]
        observer = early[name]._observer
        early[name](t)

        shared = pybamm.process_variable(name, base, observer, late)

        np.testing.assert_allclose(shared(t), late[name](t), rtol=1e-12)


class TestObserverCoercion:
    def test_a_bare_casadi_list_becomes_a_casadi_observer(self):
        observer = as_observer([None, None])
        assert isinstance(observer, CasadiObserver)
        assert observer.leaves == [None, None]

    def test_an_observer_is_passed_through(self):
        observer = CasadiObserver([None])
        assert as_observer(observer) is observer

    def test_a_native_observer_is_passed_through(self):
        observer = NativeObserver([_Leaf()])
        assert as_observer(observer) is observer

    def test_process_variable_accepts_either_form(self, spm_solution):
        name = "Terminal voltage [V]"
        base = [
            m.get_processed_variable_or_event(name) for m in spm_solution.all_models
        ]
        leaves = spm_solution[name]._observer.leaves

        direct = pybamm.process_variable(name, base, leaves, spm_solution)
        wrapped = pybamm.process_variable(name, base, as_observer(leaves), spm_solution)
        np.testing.assert_allclose(direct.entries, wrapped.entries)


class TestCasadiObserverCaches:
    def test_casadi_leaves_serialise_once_across_calls(self, spm_solution):
        variable = spm_solution.copy()["Terminal voltage [V]"]

        variable.entries
        serialised = dict(variable._observer._serialised)
        assert serialised
        variable(np.linspace(0, 600, 11))
        variable(np.linspace(0, 600, 7))
        for key, value in variable._observer._serialised.items():
            assert value is serialised[key]

    def test_pickling_drops_the_caches(self, spm_solution):
        variable = spm_solution.copy()["Terminal voltage [V]"]
        t = np.linspace(0, 600, 11)
        expected = variable(t)
        observer = variable._observer
        assert observer._serialised is not None
        assert observer._selector is not None

        restored = pickle.loads(pickle.dumps(observer))

        for cache in ("_selector", "_selector_ts", "_serialised", "_chain_rules"):
            assert cache not in restored.__dict__
            assert cache in observer.__dict__
        variable._observer = restored
        np.testing.assert_allclose(variable(t), expected)

    def test_serialised_leaves_shared_across_solutions_of_same_model(self):
        model = _decay_model(2)
        solver = pybamm.IDAKLUSolver()
        sol1 = solver.solve(model, [0, 1])
        sol2 = solver.solve(model, [0, 2])

        v1 = sol1["w"]
        v2 = sol2["w"]
        v1.entries
        v2.entries
        leaf_id = id(v1._observer.leaves[0])
        assert v1._observer._serialised[leaf_id] is v2._observer._serialised[leaf_id]
        assert leaf_id in ObserverCache.of(model).serialised

        restored = pickle.loads(pickle.dumps(model))  # nosec B301
        assert "_serialised" not in restored._observer_cache.__dict__

    def test_small_grid_direct_observe_matches_idaklu(self, spm_solution):
        for name in (
            "Terminal voltage [V]",
            "Negative particle surface concentration [mol.m-3]",
        ):
            for n_pts in (1, 2):
                sub = pybamm.Solution(
                    spm_solution.t[:n_pts],
                    spm_solution.all_ys[0][:, :n_pts],
                    spm_solution.all_models[0],
                    {},
                )
                var = sub[name]
                direct = var.entries
                obs = var._observer
                ts, ys, _, funcs, inputs, is_f = obs._setup(
                    var, var.t_pts, full_range=True
                )
                expected = variable_observer.idaklu.observe(
                    ts, ys, inputs, funcs, is_f, var._leaf_shape(var.t_pts)
                )
                np.testing.assert_allclose(direct, expected, rtol=0, atol=0)


class TestCasadiObserverSensitivities:
    @pytest.mark.parametrize("block_size", [4, 64])
    def test_sensitivities_over_blocks_of_times_and_segments(self, block_size):
        model = _input_decay_model()
        joined = _solve_with_sensitivities(model) + _solve_with_sensitivities(model, 1)

        with mock.patch.object(variable_observer._ChainRule, "block_size", block_size):
            sensitivities = joined["a u"].sensitivities["a"]

        t_interp = np.linspace(0, 1, 11)
        tau = np.concatenate([t_interp, t_interp[1:]])
        np.testing.assert_allclose(
            sensitivities, _exact_a_u_sensitivity(tau), rtol=1e-6, atol=1e-12
        )

    def test_segments_of_many_lengths_share_a_few_maps(self):
        model = _input_decay_model()
        lengths = range(2, 20)
        joined = pybamm.Solution.from_sub_solutions(
            [
                _solve_with_sensitivities(model, t0, n_times)
                for t0, n_times in enumerate(lengths)
            ]
        )

        sensitivities = joined["a u"].sensitivities["a"]

        # Each later segment drops its first time, which repeats the previous end
        tau = np.concatenate(
            [np.linspace(0, 1, n)[0 if i == 0 else 1 :] for i, n in enumerate(lengths)]
        )
        np.testing.assert_allclose(
            sensitivities, _exact_a_u_sensitivity(tau), rtol=1e-6, atol=1e-12
        )
        ((_, chain_rule),) = ObserverCache.of(model).chain_rules.values()
        assert {size for _, size in chain_rule._maps} <= {1, 2, 4, 8, 16, 32, 64}

    def test_later_solves_of_a_model_reuse_its_chain_rules(self):
        model = _input_decay_model()

        with mock.patch.object(
            variable_observer, "_ChainRule", wraps=variable_observer._ChainRule
        ) as spy:
            first = _solve_with_sensitivities(model)["a u"].sensitivities["a"]
            second = _solve_with_sensitivities(model)["a u"].sensitivities["a"]

        assert spy.call_count == 1
        np.testing.assert_array_equal(second, first)

    def test_a_variable_of_neither_states_nor_inputs_has_zero_sensitivities(self):
        model = pybamm.BaseModel()
        u = pybamm.Variable("u")
        model.rhs = {u: -pybamm.InputParameter("a") * u}
        model.initial_conditions = {u: 1}
        model.variables = {"two": pybamm.Scalar(2)}
        pybamm.Discretisation().process_model(model)

        # Five times evaluate as a block of four and a block of one
        solution = _solve_with_sensitivities(model, n_times=5)
        sensitivities = solution["two"].sensitivities["a"]

        np.testing.assert_array_equal(sensitivities, np.zeros(5))
        ((_, chain_rule),) = ObserverCache.of(model).chain_rules.values()
        assert {size for _, size in chain_rule._maps} == {1, 4}
        for mapped in chain_rule._maps.values():
            assert mapped.sparsity_out(0).is_dense()


class TestPackSensitivityDict:
    def test_all_block_plus_one_flat_vector_per_parameter(self):
        sensitivity_matrix = np.arange(6.0).reshape(3, 2)
        packed = pack_sensitivity_dict(sensitivity_matrix, ["a", "b"])

        assert set(packed) == {"all", "a", "b"}
        np.testing.assert_array_equal(packed["all"], sensitivity_matrix)
        np.testing.assert_array_equal(packed["a"], [0.0, 2.0, 4.0])
        np.testing.assert_array_equal(packed["b"], [1.0, 3.0, 5.0])
