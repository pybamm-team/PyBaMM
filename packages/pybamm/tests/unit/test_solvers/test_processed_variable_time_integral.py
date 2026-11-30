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

    def test_start_term_mask_marks_the_first_time_of_a_joinable_discrete_sum(self):
        time_integral = self._discrete_sum(np.array([0.0, 1.0]))
        t = np.array([0.0, 1.0])

        np.testing.assert_array_equal(
            time_integral.start_term_mask(t, 0.0), [True, False]
        )
        np.testing.assert_array_equal(
            time_integral.start_term_mask(t, 0.5), [False, False]
        )
        time_integral.post_sum_node = 2 * pybamm.StateVector(slice(0, 1))
        assert time_integral.start_term_mask(t, 0.0) is None
