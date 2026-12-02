from __future__ import annotations

import re

import casadi
import numpy as np
import pytest

import pybamm


class TestProcessedVariableTimeIntegral:
    @staticmethod
    def _discrete_sum(discrete_times):
        data = pybamm.DiscreteTimeData(
            discrete_times, np.zeros_like(discrete_times), "data"
        )
        return pybamm.ProcessedVariableTimeIntegral.from_pybamm_var(
            pybamm.DiscreteTimeSum(pybamm.Scalar(1) + data), 1
        )

    @staticmethod
    def _integral():
        return pybamm.ProcessedVariableTimeIntegral(
            method="continuous",
            sum_node=pybamm.Scalar(0),
            initial_condition=0.0,
            discrete_times=None,
        )

    def test_post_sum_is_deprecated_and_ignored(self):
        node = pybamm.StateVector(slice(0, 1))
        y = casadi.MX.sym("y")
        unused = casadi.Function("unused", [y], [10 * y])

        with pytest.warns(DeprecationWarning, match=r"`post_sum` argument"):
            time_integral = pybamm.ProcessedVariableTimeIntegral(
                method="continuous",
                sum_node=node,
                initial_condition=0.0,
                discrete_times=None,
                post_sum_node=2 * node,
                post_sum=unused,
            )

        # post_sum_node gives the value: twice the integral of 1 over [0, 1]
        value = time_integral.postfix(np.ones(2), np.array([0.0, 1.0]), {})
        np.testing.assert_allclose(value, [2.0])

    def test_methods_replaced_by_terms_are_deprecated(self):
        time_integral = self._discrete_sum(np.array([0.0, 1.0]))
        entries = np.array([[1.0], [2.0]])
        t = np.array([0.0, 1.0])

        with pytest.warns(DeprecationWarning, match=r"\.sum_over_time` is deprecated"):
            np.testing.assert_allclose(time_integral.sum_over_time(entries, t), [[3.0]])
        with pytest.warns(DeprecationWarning, match=r"\.postfix_sum` is deprecated"):
            np.testing.assert_allclose(time_integral.postfix_sum(entries, t), [3.0])
        with pytest.warns(DeprecationWarning, match=r"postfix_sensitivities` is"):
            sensitivities = time_integral.postfix_sensitivities(
                "sum", entries, t, {"a": 1.0}, ["a"], np.ones((2, 1))
            )
        np.testing.assert_allclose(sensitivities, [[2.0]])
        with pytest.warns(DeprecationWarning, match=r"check_discrete_times` is"):
            time_integral.check_discrete_times("sum", t)
        with (
            pytest.warns(DeprecationWarning, match=r"check_discrete_times` is"),
            pytest.raises(pybamm.SolverError, match=r"are not equal"),
        ):
            time_integral.check_discrete_times(
                "sum", np.array([0.0, np.nextafter(1.0, np.inf)])
            )

    def test_a_discrete_time_matches_only_an_equal_solution_time(self):
        # 1 ms apart, which a relative tolerance of 1e-9 at t = 1e6 s would merge
        time_integral = self._discrete_sum(np.array([1e6, 1e6 + 1e-3]))
        t_pts = np.array([0.0, 1e6, 2e6])

        assert time_integral.sample_indices(t_pts) is None
        with pytest.raises(pybamm.SolverError, match=r"1 of its discrete times"):
            time_integral.check_output_times("sum", t_pts[[0, 2]], t_pts[[1]])

    def test_a_discrete_time_at_a_split_takes_the_segment_holding_it(self):
        # Segments of a split solve meet at 2.5 and the float after it
        after = np.nextafter(2.5, np.inf)
        t_pts = np.array([0.0, 2.5, after, 5.0])

        indices = self._discrete_sum(np.array([2.5, after])).sample_indices(t_pts)

        np.testing.assert_array_equal(indices, [1, 2])

    def test_a_missing_time_is_reported_at_full_precision(self):
        time_integral = self._discrete_sum(np.array([1.5000000000000002]))

        message = time_integral.missing_times_message("sum", np.array([0.0, 1.5, 3.0]))

        assert "[1.5000000000000002]" in message

    def test_a_continuous_integral_keeps_one_term_per_segment(self):
        time_integral = pybamm.ProcessedVariableTimeIntegral.from_pybamm_var(
            pybamm.ExplicitTimeIntegral(pybamm.StateVector(slice(0, 1)), 1.0), 1
        )
        t = np.array([0.0, 1.0, 3.0])
        entries = np.array([[1.0], [3.0], [3.0]])
        sensitivities = np.array([[[1.0]], [[1.0]], [[2.0]]])

        terms = time_integral.terms(entries, t, sensitivities, ["a"])
        joined = time_integral.join_terms("integral", terms, terms)

        # Trapezoids of 2 and 6 for the value, and 1 and 3 for the sensitivity
        np.testing.assert_allclose(terms.values, [[8.0]])
        np.testing.assert_allclose(terms.sensitivities, [[[4.0]]])
        assert terms.times.size == 0
        # The initial condition is counted once
        np.testing.assert_allclose(time_integral.value_from_terms(joined, {}), [17.0])

    def test_a_join_counts_a_discrete_time_both_segments_hold_once(self):
        time_integral = self._discrete_sum(np.array([0.0, 1.0, 2.0]))
        first = time_integral.terms(np.array([[1.0], [2.0]]), np.array([0.0, 1.0]))
        later = time_integral.terms(np.array([[5.0], [3.0]]), np.array([1.0, 2.0]))

        joined = time_integral.join_terms("sum", first, later)

        np.testing.assert_array_equal(joined.times, [0.0, 1.0, 2.0])
        # The earlier segment's term at t = 1 is kept
        np.testing.assert_allclose(joined.values, [[1.0], [2.0], [3.0]])
        np.testing.assert_allclose(time_integral.value_from_terms(joined, {}), [6.0])
        time_integral.check_no_gaps("sum", joined, np.array([0.0, 1.0, 2.0]))

    @pytest.mark.parametrize(
        ("first_names", "later_names", "kept"),
        [
            (("a",), ("a",), True),
            (("a",), ("b",), False),
            (("a",), None, False),
            (None, ("a",), False),
        ],
        ids=["same", "different", "later missing", "first missing"],
    )
    def test_a_join_keeps_sensitivities_only_for_the_same_inputs(
        self, first_names, later_names, kept
    ):
        time_integral = self._discrete_sum(np.array([0.0, 1.0]))

        def terms(t, names):
            sensitivities = None if names is None else np.ones((1, 1, 1))
            return time_integral.terms(
                np.ones((1, 1)), np.array([t]), sensitivities, names or ()
            )

        joined = time_integral.join_terms(
            "sum", terms(0.0, first_names), terms(1.0, later_names)
        )

        assert (joined.sensitivities is not None) == kept
        assert joined.sensitivity_names == (first_names if kept else ())
        assert (joined.sensitivity_error is None) == kept
        if not kept:
            with pytest.raises(pybamm.SolverError, match=r'"sum" has no sensitiv'):
                time_integral.sensitivities_from_terms("sum", joined, {})

    def test_a_join_of_terms_solved_without_sensitivities_has_none_to_miss(self):
        time_integral = self._discrete_sum(np.array([0.0, 1.0]))
        first = time_integral.terms(np.ones((1, 1)), np.array([0.0]))
        later = time_integral.terms(np.ones((1, 1)), np.array([1.0]))

        joined = time_integral.join_terms("sum", first, later)

        assert joined.sensitivities is None
        assert joined.sensitivity_error is None

    def test_a_join_keeps_why_a_segment_has_no_sensitivities(self):
        time_integral = self._discrete_sum(np.array([0.0, 1.0]))
        first = time_integral.terms(np.ones((1, 1)), np.array([0.0]))
        first.sensitivity_error = "the first segment's reason"
        later = time_integral.terms(
            np.ones((1, 1)), np.array([1.0]), np.ones((1, 1, 1)), ["a"]
        )

        joined = time_integral.join_terms("sum", first, later)

        with pytest.raises(pybamm.SolverError, match=r"the first segment's reason"):
            time_integral.sensitivities_from_terms("sum", joined, {})

    @pytest.mark.parametrize(
        ("first_t", "later_t", "discrete_times", "skipped"),
        [
            ([0.0], [3.0], [0.0, 1.0, 2.0, 3.0], "[1.0, 2.0]"),
            ([0.0, 1.0], [3.0, 4.0], [2.0, 3.5], "[2.0]"),
            ([0.0, 1.0], [3.0, 4.0], [0.5, 2.0], "[2.0]"),
        ],
        ids=["between terms", "before the only terms", "after the only terms"],
    )
    def test_a_discrete_time_without_a_term_in_the_span_raises(
        self, first_t, later_t, discrete_times, skipped
    ):
        time_integral = self._discrete_sum(np.array(discrete_times))

        def terms(t):
            times = time_integral.sample_times(np.array(t))
            return time_integral.terms(np.ones((len(times), 1)), times)

        joined = time_integral.join_terms("sum", terms(first_t), terms(later_t))

        with pytest.raises(pybamm.SolverError, match=re.escape(f"(first: {skipped})")):
            time_integral.check_no_gaps("sum", joined, np.array(first_t + later_t))

    def test_boundary_sensitivities_add_to_a_continuous_term(self):
        t = np.array([0.0, 1.0, 2.0])
        sensitivities = np.tile([1.0, 2.0], (3, 1, 1))

        terms = self._integral().terms(
            np.ones((3, 1)),
            t,
            sensitivities,
            ["a", "b"],
            boundary_sensitivities=np.array([[0.5, -0.5]]),
        )

        np.testing.assert_allclose(terms.sensitivities, [[[2.5, 3.5]]])

    def test_boundary_sensitivities_of_the_wrong_size_raise(self):
        t = np.array([0.0, 1.0, 2.0])
        with pytest.raises(pybamm.ShapeError, match="boundary sensitivities"):
            self._integral().terms(
                np.ones((3, 1)),
                t,
                np.ones((3, 1, 2)),
                ["a", "b"],
                boundary_sensitivities=np.zeros((1, 1)),
            )

    def test_boundary_sensitivities_count_once_across_a_gap(self):
        terms = self._integral().terms(
            np.ones((4, 1)),
            np.array([0.0, 1.0, 4.0, 6.0]),
            np.ones((4, 1, 1)),
            ["a"],
            breaks=np.array([2]),
            boundary_sensitivities=np.array([[0.5]]),
        )
        np.testing.assert_allclose(terms.sensitivities.sum(axis=0), [[3.5]])
