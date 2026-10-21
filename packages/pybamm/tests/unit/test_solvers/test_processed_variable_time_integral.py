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

    def test_a_discrete_time_between_two_equally_close_times_takes_the_earlier(self):
        # A discontinuity stops one ulp before 2.5 and restarts one ulp after it
        t_pts = np.array(
            [0.0, np.nextafter(2.5, -np.inf), np.nextafter(2.5, np.inf), 5.0]
        )

        indices = self._discrete_sum(np.array([2.5])).sample_indices(t_pts)

        np.testing.assert_array_equal(indices, [1])

    def test_a_continuous_integral_keeps_one_term_per_segment(self):
        time_integral = pybamm.ProcessedVariableTimeIntegral.from_pybamm_var(
            pybamm.ExplicitTimeIntegral(pybamm.StateVector(slice(0, 1)), 1.0), 1
        )
        t = np.array([0.0, 1.0, 3.0])
        entries = np.array([[1.0], [3.0], [3.0]])
        sensitivities = np.array([[[1.0]], [[1.0]], [[2.0]]])

        terms = time_integral.terms(entries, t, sensitivities, ["a"])
        joined = time_integral.join_terms(terms, terms)

        # Trapezoids of 2 and 6 for the value, and 1 and 3 for the sensitivity
        np.testing.assert_allclose(terms.values, [[8.0]])
        np.testing.assert_allclose(terms.sensitivities, [[[4.0]]])
        assert terms.positions.size == 0
        # The initial condition is counted once
        np.testing.assert_allclose(time_integral.value_from_terms(joined, {}), [17.0])

    def test_a_join_counts_a_discrete_time_both_segments_hold_once(self):
        time_integral = self._discrete_sum(np.array([0.0, 1.0, 2.0]))
        first = time_integral.terms(
            np.array([[1.0], [2.0]]), np.array([0.0, 1.0]), positions=[0, 1]
        )
        later = time_integral.terms(
            np.array([[5.0], [3.0]]), np.array([1.0, 2.0]), positions=[1, 2]
        )

        joined = time_integral.join_terms(first, later)

        np.testing.assert_array_equal(joined.positions, [0, 1, 2])
        # The earlier segment's term at t = 1 is kept
        np.testing.assert_allclose(joined.values, [[1.0], [2.0], [3.0]])
        np.testing.assert_allclose(time_integral.value_from_terms(joined, {}), [6.0])
        time_integral.check_no_gaps("sum", joined)

    @pytest.mark.parametrize(
        ("first_names", "later_names", "kept"),
        [(("a",), ("a",), True), (("a",), ("b",), False), (("a",), None, False)],
        ids=["same", "different", "missing"],
    )
    def test_a_join_keeps_sensitivities_only_for_the_same_inputs(
        self, first_names, later_names, kept
    ):
        time_integral = self._discrete_sum(np.array([0.0, 1.0]))

        def terms(t, names):
            sensitivities = None if names is None else np.ones((1, 1, 1))
            return time_integral.terms(
                np.ones((1, 1)), np.array([t]), sensitivities, names or (), [int(t)]
            )

        joined = time_integral.join_terms(
            terms(0.0, first_names), terms(1.0, later_names)
        )

        assert (joined.sensitivities is not None) == kept
        assert joined.sensitivity_names == (first_names if kept else ())
        if not kept:
            with pytest.raises(pybamm.SolverError, match=r'"sum" has no sensitiv'):
                time_integral.sensitivities_from_terms("sum", joined, {})

    def test_terms_that_skip_a_discrete_time_raise(self):
        time_integral = self._discrete_sum(np.array([0.0, 1.0, 2.0, 3.0]))
        first = time_integral.terms(np.ones((1, 1)), np.array([0.0]), positions=[0])
        later = time_integral.terms(np.ones((1, 1)), np.array([3.0]), positions=[3])

        joined = time_integral.join_terms(first, later)

        with pytest.raises(pybamm.SolverError, match=r"2 of its discrete times"):
            time_integral.check_no_gaps("sum", joined)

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
