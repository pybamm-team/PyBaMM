#
# Tests for equivalent circuit model (ECM) initial states
#

import pytest

import pybamm


class TestSetInitialSOC:
    def test_initial_soc(self):
        parameter_values = pybamm.ParameterValues("ECM_Example")
        V_min = parameter_values["Lower voltage cut-off [V]"]
        V_max = parameter_values["Upper voltage cut-off [V]"]

        param_0 = pybamm.equivalent_circuit.set_initial_state(
            0, parameter_values, inplace=False
        )
        param_100 = pybamm.equivalent_circuit.set_initial_state(
            1, parameter_values, inplace=False
        )
        assert param_0["Initial SoC"] == 0
        assert param_100["Initial SoC"] == 1

        param_0 = pybamm.equivalent_circuit.set_initial_state(
            f"{V_min} V", parameter_values, inplace=False
        )
        param_100 = pybamm.equivalent_circuit.set_initial_state(
            f"{V_max} V", parameter_values, inplace=False
        )
        assert param_0["Initial SoC"] == pytest.approx(0)
        assert param_100["Initial SoC"] == pytest.approx(1)

    def test_error(self):
        parameter_values = pybamm.ParameterValues("ECM_Example")

        with pytest.raises(ValueError, match=r"Initial SOC should be between 0 and 1"):
            pybamm.equivalent_circuit.set_initial_state(2, parameter_values)

        with pytest.raises(ValueError, match=r"outside the voltage limits"):
            pybamm.equivalent_circuit.set_initial_state("1 V", parameter_values)

        with pytest.raises(ValueError, match=r"must be a float"):
            pybamm.equivalent_circuit.set_initial_state("5 A", parameter_values)
