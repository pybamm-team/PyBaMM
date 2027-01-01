import numpy as np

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

    def test_different_number_of_cycles(self):
        long, short = [
            pybamm.Simulation(
                pybamm.lithium_ion.SPM(),
                experiment=pybamm.Experiment(
                    ["Discharge at C/10 for 10 seconds"] * number_of_cycles
                ),
            ).solve(calc_esoh=False)
            for number_of_cycles in [4, 2]
        ]

        for solutions in [[long, short], [short, long]]:
            axes = pybamm.plot_summary_variables(
                solutions,
                output_variables=[
                    "Throughput capacity [A.h]",
                    "Loss of lithium inventory [%]",
                ],
                show_plot=False,
            )
            for ax in axes.flat:
                assert ax.get_xlim() == (1, 4)
