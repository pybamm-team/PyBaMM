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

        param_0 = parameter_values.set_initial_state(0, inplace=False)
        param_100 = parameter_values.set_initial_state(1, inplace=False)
        assert param_0["Initial SoC"] == 0
        assert param_100["Initial SoC"] == 1

        param_0 = parameter_values.set_initial_state(f"{V_min} V", inplace=False)
        param_100 = parameter_values.set_initial_state(f"{V_max} V", inplace=False)
        assert param_0["Initial SoC"] == pytest.approx(0)
        assert param_100["Initial SoC"] == pytest.approx(1)

    def test_error(self):
        parameter_values = pybamm.ParameterValues("ECM_Example")

        with pytest.raises(ValueError, match=r"Initial SOC should be between 0 and 1"):
            parameter_values.set_initial_state(2)

        with pytest.raises(ValueError, match=r"outside the voltage limits"):
            parameter_values.set_initial_state("1 V")

        with pytest.raises(ValueError, match=r"must be a float"):
            parameter_values.set_initial_state("5 A")

    @pytest.mark.parametrize("h_init, shift", [(1, 0), (0, -0.075), (-1, -0.15)])
    def test_initial_voltage_with_hysteresis(self, h_init, shift):
        # With hysteresis, the initial voltage is matched against the OCV blended
        # at the initial hysteresis state
        options = pybamm.equivalent_circuit.Thevenin(
            options={"open-circuit voltage": "one-state hysteresis"}
        ).options
        parameter_values = pybamm.ParameterValues("ECM_Example")
        ocv = parameter_values["Open-circuit voltage [V]"]
        parameter_values.update(
            {
                "Initial hysteresis state": h_init,
                "Open-circuit voltage charge [V]": ocv,
                "Open-circuit voltage discharge [V]": lambda T_cell, soc: (
                    ocv(T_cell, soc) - 0.15
                ),
            },
        )

        param = parameter_values.set_initial_state(
            "3.6 V", options=options, inplace=False
        )
        reference = pybamm.ParameterValues("ECM_Example").set_initial_state(
            f"{3.6 - shift} V", inplace=False
        )
        assert param["Initial SoC"] == pytest.approx(reference["Initial SoC"])
