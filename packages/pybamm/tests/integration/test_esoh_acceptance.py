import numpy as np
import pytest

import pybamm


@pytest.fixture
def infeasible_esoh_parameters():
    parameters = pybamm.ParameterValues("Ai2020")
    # Ai2020 cannot reach 6 V; unchecked least squares reports about 2.23 Ah.
    parameters.update(
        {
            "Lower voltage cut-off [V]": 0,
            "Upper voltage cut-off [V]": 6,
            "Open-circuit voltage at 0% SOC [V]": 0,
            "Open-circuit voltage at 100% SOC [V]": 6,
        }
    )
    return parameters


class TestESOHAcceptance:
    def test_feasible_capacity_termination_keeps_both_cycles(self):
        # The unmodified voltage window gives a true capacity above the stop limit.
        parameters = pybamm.ParameterValues("Ai2020")
        experiment = pybamm.Experiment(
            [("Rest for 10 seconds",)] * 2, termination="2.3Ah capacity"
        )
        simulation = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), parameter_values=parameters, experiment=experiment
        )

        solution = simulation.solve()

        assert len(solution.cycles) == 2
        capacities = np.asarray(solution.summary_variables["Capacity [A.h]"])
        assert np.isfinite(capacities).all()
        assert (capacities > 2.3).all()

    def test_capacity_termination_rejects_infeasible_esoh(
        self, infeasible_esoh_parameters
    ):
        # A false 2.23 Ah capacity would stop this experiment after one cycle.
        experiment = pybamm.Experiment(
            [("Rest for 10 seconds",)] * 2, termination="2.3Ah capacity"
        )
        simulation = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            parameter_values=infeasible_esoh_parameters,
            experiment=experiment,
        )

        with pytest.raises(
            ValueError, match=r"upper bound of the voltage.*less than.*6\.0000V"
        ):
            simulation.solve()

    def test_infeasible_esoh_does_not_block_ordinary_results(
        self, infeasible_esoh_parameters
    ):
        experiment = pybamm.Experiment([("Rest for 10 seconds",)] * 2)
        simulation = pybamm.Simulation(
            pybamm.lithium_ion.SPM(),
            parameter_values=infeasible_esoh_parameters,
            experiment=experiment,
        )

        solution = simulation.solve()

        assert len(solution.cycles) == 2
        assert np.isfinite(solution["Voltage [V]"](solution.t)).all()
        np.testing.assert_array_equal(
            solution.summary_variables["Cycle number"], [1, 2]
        )
        # ESOH is evaluated lazily; its failure must not discard ordinary results.
        with pytest.raises(
            ValueError, match=r"upper bound of the voltage.*less than.*6\.0000V"
        ):
            solution.summary_variables["Capacity [A.h]"]
