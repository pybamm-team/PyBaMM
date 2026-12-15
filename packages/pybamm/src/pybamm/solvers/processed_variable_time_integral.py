from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import casadi
import numpy as np
import numpy.typing as npt

import pybamm


@dataclass
class ProcessedVariableTimeIntegral:
    method: Literal["discrete", "continuous"]
    sum_node: pybamm.ExplicitTimeIntegral | pybamm.DiscreteTimeSum
    initial_condition: npt.NDArray[np.float64] | float
    discrete_times: npt.NDArray[np.float64] | None
    post_sum_node: pybamm.Symbol | None = None
    post_sum: casadi.Function | None = None

    def sum_over_time(self, entries, t_pts) -> np.ndarray:
        """Sum or integrate the entries over the time points."""
        from scipy.integrate import trapezoid

        if self.method == "discrete":
            return np.sum(entries, axis=0, keepdims=True)
        else:
            return np.array([trapezoid(entries, t_pts, axis=0)])

    def postfix_sum(self, entries, t_pts) -> np.ndarray:
        return self.sum_over_time(entries, t_pts) + float(self.initial_condition)

    def postfix(self, entries, t_pts, inputs) -> np.ndarray:
        """
        Compute the postfix sum or integral of the entries over time points,
        """
        the_integral = self.postfix_sum(entries, t_pts)
        if self.post_sum_node is None:
            ret = the_integral
        elif self.post_sum is None:
            ret = np.asarray(
                self.post_sum_node.evaluate(0.0, the_integral, None, inputs)
            ).reshape(-1)
        else:
            ret = self.post_sum(0.0, the_integral, inputs).full().reshape(-1)
        return ret

    def check_discrete_times(self, var_name, t_pts) -> None:
        """Raise if a discrete-time sum's ``t_pts`` are not its discrete times."""
        if self.method != "discrete":
            return
        discrete_times = self.discrete_times
        if (
            discrete_times is not None
            and len(t_pts) == len(discrete_times)
            and np.allclose(t_pts, discrete_times, atol=1e-10)
        ):
            return
        raise pybamm.SolverError(
            f'Processing discrete-time-sum variable "{var_name}": solution times '
            "and discrete times of the time integral are not equal. Set 't_interp=discrete_sum_times' to "
            f"ensure the correct times are used.\nSolution times: {t_pts}\nDiscrete Sum times: {self.discrete_times}"
        )

    def postfix_sensitivities(
        self,
        var_name,
        entries,
        t_pts,
        inputs,
        sensitivity_names,
        sensitivities,
    ) -> np.ndarray:
        """
        Compute the sensitivities of the postfix sum or integral.

        Parameters
        ----------
        var_name : str
            The name of the variable, for error messages.
        entries : np.ndarray
            The summed variable at each time point, as passed to ``postfix``.
        t_pts : np.ndarray
            The time points.
        inputs : dict
            The input parameters.
        sensitivity_names : list of str
            The inputs the sensitivities are with respect to, in column order.
        sensitivities : np.ndarray
            The sensitivities of the summed variable at each time point.

        Returns
        -------
        np.ndarray
            The sensitivities of the postfix value.
        """
        self.check_discrete_times(var_name, t_pts)

        # The initial condition is a constant, so it adds nothing to a sensitivity
        integral_sensitivities = self.sum_over_time(sensitivities, t_pts)
        if self.post_sum_node is None:
            return integral_sensitivities

        # The chain rule needs the post-sum expression's derivative at the integral
        integral = self.postfix_sum(entries, t_pts)
        y_casadi = casadi.MX.sym("y", integral.shape[0])
        sens_casadi = casadi.MX.sym("s_var", integral_sensitivities.shape)
        t_casadi = casadi.MX.sym("t")
        # Symbolic for the sensitivity inputs only; the others keep their values
        p_casadi = {}
        for name in sensitivity_names:
            value = inputs[name]
            size = 1 if not isinstance(value, np.ndarray) else value.shape[0]
            p_casadi[name] = casadi.MX.sym(name, size)
        p_casadi_stacked = casadi.vertcat(*[p for p in p_casadi.values()])
        inputs_stacked = casadi.vertcat(*[inputs[name] for name in sensitivity_names])
        post_sum_casadi = self.post_sum_node.to_casadi(
            t_casadi, y_casadi, inputs={**inputs, **p_casadi}
        )

        dpost_dy = casadi.jacobian(post_sum_casadi, y_casadi)
        dpost_dp = casadi.jacobian(post_sum_casadi, p_casadi_stacked)
        sens = dpost_dy @ sens_casadi + dpost_dp
        sens_fun = casadi.Function(
            "sens_fun",
            [t_casadi, y_casadi, p_casadi_stacked, sens_casadi],
            [sens],
        )
        sens_values = sens_fun(0.0, integral, inputs_stacked, integral_sensitivities)
        return sens_values.full()

    @staticmethod
    def to_post_sum_expr(
        var: pybamm.Symbol,
        integral_node: pybamm.ExplicitTimeIntegral | pybamm.DiscreteTimeSum,
        nstates: int,
    ) -> pybamm.Symbol:
        if var == integral_node:
            # If the variable is the integral node itself, return a state vector
            return pybamm.StateVector(slice(0, nstates))

        # Should not be any time or state vector nodes in the children
        if any(isinstance(c, pybamm.Time | pybamm.StateVector) for c in var.children):
            raise ValueError(
                "For expressions containing time integrals, "
                "time or state vector nodes should only appear within the "
                "time integral node. "
            )
        new_children = [
            ProcessedVariableTimeIntegral.to_post_sum_expr(c, integral_node, nstates)
            for c in var.children
        ]
        return var.create_copy(new_children)

    @staticmethod
    def from_pybamm_var(
        var: pybamm.Symbol,
        nstates: int,
    ) -> ProcessedVariableTimeIntegral | None:
        integral_types = (pybamm.ExplicitTimeIntegral, pybamm.DiscreteTimeSum)
        if not var.has_symbol_of_classes(integral_types):
            return None

        sum_node = None
        for node in var.pre_order():
            if isinstance(node, integral_types):
                if sum_node is None:
                    sum_node = node
                else:
                    raise ValueError(
                        "More than one time integral node found in the variable"
                        f" {var.name}. Only one time integral node is allowed."
                    )
        if sum_node is None:
            return None
        if sum_node == var:
            post_sum_node = None
        else:
            sum_y_len = np.size(sum_node.evaluate_for_shape())
            post_sum_node = ProcessedVariableTimeIntegral.to_post_sum_expr(
                var, sum_node, sum_y_len
            )
        if isinstance(sum_node, pybamm.DiscreteTimeSum):
            return ProcessedVariableTimeIntegral(
                method="discrete",
                post_sum_node=post_sum_node,
                sum_node=sum_node,
                initial_condition=0.0,
                discrete_times=sum_node.sum_times,
            )
        elif isinstance(sum_node, pybamm.ExplicitTimeIntegral):
            if isinstance(sum_node.initial_condition, pybamm.Symbol):
                initial_condition = sum_node.initial_condition.evaluate()
            else:
                initial_condition = sum_node.initial_condition
            return ProcessedVariableTimeIntegral(
                method="continuous",
                post_sum_node=post_sum_node,
                sum_node=sum_node,
                initial_condition=initial_condition,
                discrete_times=None,
            )
        else:
            raise ValueError("Unsupported variable type")  # pragma: no cover
