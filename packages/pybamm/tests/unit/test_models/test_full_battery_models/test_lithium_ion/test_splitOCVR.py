#
# Test for the ecm split-OCV model
#
import numpy as np
import pytest

import pybamm


def _negative_ocp(theta_n):
    return 0.2 + 0.8 * np.exp(-20 * theta_n) - 0.1 * theta_n


def _positive_ocp(theta_p):
    return 4.4 - 1.4 * theta_p**2


def _parameter_values():
    return pybamm.ParameterValues(
        {
            "Negative electrode capacity [A.h]": 5.8,
            "Positive electrode capacity [A.h]": 8.7,
            "Negative electrode initial stoichiometry": 0.8,
            "Positive electrode initial stoichiometry": 0.4,
            "Lower voltage cut-off [V]": 2.8,
            "Upper voltage cut-off [V]": 4.2,
            "Ohmic resistance [Ohm]": 0.001,
            "Current function [A]": 0,
            "Negative electrode OCP [V]": _negative_ocp,
            "Positive electrode OCP [V]": _positive_ocp,
        }
    )


def _ocv(parameter_values):
    theta_n = parameter_values["Negative electrode initial stoichiometry"]
    theta_p = parameter_values["Positive electrode initial stoichiometry"]
    return _positive_ocp(theta_p) - _negative_ocp(theta_n)


def _cyclable_lithium(parameter_values):
    return (
        parameter_values["Negative electrode initial stoichiometry"]
        * parameter_values["Negative electrode capacity [A.h]"]
        + parameter_values["Positive electrode initial stoichiometry"]
        * parameter_values["Positive electrode capacity [A.h]"]
    )


class TestSplitOCVR:
    def test_ecmsplitocv_well_posed(self):
        model = pybamm.lithium_ion.SplitOCVR()
        model.check_well_posedness()

    def test_get_default_quick_plot_variables(self):
        model = pybamm.lithium_ion.SplitOCVR()
        variables = model.default_quick_plot_variables
        assert "Current [A]" in variables

    def test_set_initial_state(self):
        model = pybamm.lithium_ion.SplitOCVR()
        parameter_values = _parameter_values()
        lithium = _cyclable_lithium(parameter_values)

        # an SOC of 1 or 0 starts at the upper or lower cut-off
        full = model.set_initial_state(1, parameter_values, inplace=False)
        empty = model.set_initial_state(0, parameter_values, inplace=False)
        assert _ocv(full) == pytest.approx(4.2, abs=1e-8)
        assert _ocv(empty) == pytest.approx(2.8, abs=1e-8)

        # an SOC in between moves lithium linearly between the electrodes
        half = model.set_initial_state(0.5, parameter_values, inplace=False)
        key = "Negative electrode initial stoichiometry"
        assert half[key] == pytest.approx((full[key] + empty[key]) / 2)

        voltage = model.set_initial_state("3.7 V", parameter_values, inplace=False)
        assert _ocv(voltage) == pytest.approx(3.7, abs=1e-8)

        for result in [full, empty, half, voltage]:
            assert _cyclable_lithium(result) == pytest.approx(lithium)

        model.set_initial_state(0.5, parameter_values)
        assert parameter_values[key] == pytest.approx(half[key])

    def test_set_initial_state_errors(self):
        model = pybamm.lithium_ion.SplitOCVR()
        parameter_values = _parameter_values()
        with pytest.raises(ValueError, match=r"between 0 and 1"):
            model.set_initial_state(1.5, parameter_values)
        with pytest.raises(ValueError, match=r"outside the voltage limits"):
            model.set_initial_state("4.5 V", parameter_values)
        with pytest.raises(ValueError, match=r"must be a float"):
            model.set_initial_state("5 A", parameter_values)
        with pytest.raises(pybamm.ModelError, match=r"inputs \['a'\]"):
            model.set_initial_state(0.5, parameter_values, differentiable=["a"])

        # with this little cyclable lithium the electrodes cannot reach the lower
        # cut-off
        parameter_values["Negative electrode initial stoichiometry"] = 0.01
        parameter_values["Positive electrode initial stoichiometry"] = 0.2
        with pytest.raises(ValueError, match=r"open-circuit voltage of 2.8V"):
            model.set_initial_state(1, parameter_values)

    def test_get_initial_state_input_names(self):
        model = pybamm.lithium_ion.SplitOCVR()
        parameter_values = _parameter_values()
        parameter_values.update(
            {
                "Negative electrode capacity [A.h]": "[input]",
                "Current function [A]": "[input]",
            }
        )
        names = model.get_initial_state_input_names(0.5, parameter_values)
        assert names == {"Negative electrode capacity [A.h]"}

    def test_simulation_initial_soc(self):
        model = pybamm.lithium_ion.SplitOCVR()
        sim = pybamm.Simulation(model, parameter_values=_parameter_values())
        solution = sim.solve([0, 60], initial_soc="3.7 V")
        assert solution["Voltage [V]"](0) == pytest.approx(3.7, abs=1e-6)
