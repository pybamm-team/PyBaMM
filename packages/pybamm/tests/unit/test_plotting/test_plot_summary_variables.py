import numpy as np
import pytest

import pybamm


class TestPlotSummaryVariables:
    def test_plot(self):
        model = pybamm.lithium_ion.SPM({"SEI": "ec reaction limited"})
        parameter_values = pybamm.ParameterValues("Mohtat2020")
        experiment = pybamm.Experiment(
            [
                (
                    "Discharge at C/10 for 10 hours or until 3.3 V",
                    "Rest for 1 hour",
                    "Charge at 1 A until 4.1 V",
                    "Hold at 4.1 V until 50 mA",
                    "Rest for 1 hour",
                )
            ]
            * 3,
        )
        output_variables = [
            "Capacity [A.h]",
            "Loss of lithium inventory [%]",
            "Total capacity lost to side reactions [A.h]",
            "Loss of active material in negative electrode [%]",
            "Loss of active material in positive electrode [%]",
            "x_100",
            "x_0",
            "y_100",
            "y_0",
        ]
        sim = pybamm.Simulation(
            model, experiment=experiment, parameter_values=parameter_values
        )
        sol = sim.solve(initial_soc=1)

        axes = pybamm.plot_summary_variables(sol, show_plot=False)

        axes = axes.flatten()
        assert len(axes) == 9

        for output_var, ax in zip(output_variables, axes, strict=False):
            assert ax.get_xlabel() == "Cycle number"
            assert ax.get_ylabel() == output_var

            cycle_number, var = ax.get_lines()[0].get_data()
            np.testing.assert_array_equal(
                cycle_number, sol.summary_variables.cycle_number
            )
            np.testing.assert_allclose(sol.summary_variables[output_var], var)

        axes = pybamm.plot_summary_variables(
            [sol, sol], labels=["SPM", "SPM"], show_plot=False
        )

        axes = axes.flatten()
        assert len(axes) == 9

        for output_var, ax in zip(output_variables, axes, strict=False):
            assert ax.get_xlabel() == "Cycle number"
            assert ax.get_ylabel() == output_var

            cycle_number, var = ax.get_lines()[0].get_data()
            np.testing.assert_array_equal(
                cycle_number, sol.summary_variables.cycle_number
            )
            np.testing.assert_allclose(sol.summary_variables[output_var], var)

            cycle_number, var = ax.get_lines()[1].get_data()
            np.testing.assert_array_equal(
                cycle_number, sol.summary_variables.cycle_number
            )
            np.testing.assert_allclose(sol.summary_variables[output_var], var)

    def test_solution_without_summary_variables(self):
        # Used to fail with AttributeError: 'NoneType' has no 'cycle_number'
        solution = pybamm.Simulation(pybamm.lithium_ion.SPM()).solve([0, 10])
        with pytest.raises(ValueError, match=r"only calculated for a solution"):
            pybamm.plot_summary_variables(solution, show_plot=False)
