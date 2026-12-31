#
# Test the experiment steps
#
import warnings
from datetime import datetime
from functools import partial

import numpy as np
import pytest

import pybamm


class TestExperimentSteps:
    def test_step(self):
        step = pybamm.step.current(1, duration=3600)
        assert step.value == 1
        assert step.duration == 3600
        assert step.termination == []
        assert step.period is None
        assert step.temperature is None
        assert step.tags == []
        assert step.start_time is None
        assert step.end_time is None
        assert step.next_start_time is None

        step = pybamm.step.voltage(
            1,
            duration="1h",
            termination="2.5V",
            period="1 minute",
            temperature=298.15,
            tags="test",
            start_time=datetime(2020, 1, 1, 0, 0, 0),
        )
        assert step.value == 1
        assert step.duration == 3600
        assert step.termination == [pybamm.step.VoltageTermination(2.5)]
        assert step.period == 60
        assert step.temperature == 298.15
        assert step.tags == ["test"]
        assert step.start_time == datetime(2020, 1, 1, 0, 0, 0)

        step = pybamm.step.current(1, temperature="298K")
        assert step.temperature == 298

        with pytest.raises(ValueError, match=r"temperature units"):
            step = pybamm.step.current(1, temperature="298T")

        with pytest.raises(ValueError, match=r"time must be positive"):
            pybamm.step.current(1, duration=0)

    def test_specific_steps(self):
        current = pybamm.step.current(1)
        assert isinstance(current, pybamm.step.Current)
        assert current.value == 1
        assert str(current) == repr(current)
        assert current.duration == 24 * 3600

        c_rate = pybamm.step.c_rate(1)
        assert isinstance(c_rate, pybamm.step.CRate)
        assert c_rate.value == 1
        assert c_rate.duration == 3600 * 2

        voltage = pybamm.step.voltage(1)
        assert isinstance(voltage, pybamm.step.Voltage)
        assert voltage.value == 1

        rest = pybamm.step.rest()
        assert isinstance(rest, pybamm.step.Rest)
        assert rest.value == 0

        power = pybamm.step.power(1)
        assert isinstance(power, pybamm.step.Power)
        assert power.value == 1

        resistance = pybamm.step.resistance(1)
        assert isinstance(resistance, pybamm.step.Resistance)
        assert resistance.value == 1

    def test_rest_step_requires_zero_current(self):
        with pytest.raises(
            ValueError, match=r"Rest steps must have a current value of 0"
        ):
            pybamm.step.Rest(1)

    def test_step_string(self):
        steps = [
            "Discharge at 1C for 0.5 hours",
            "Discharge at C/20 for 1h (2 minute period)",
            "Charge at 0.5 C for 45 minutes",
            "Discharge at 1 A for 0.5 hours",
            "Charge at 200 mA for 45 minutes",
            "Discharge at 1W for 0.5 hours",
            "Charge at 200mW for 45 minutes",
            "Rest for 10 minutes",
            "Hold at 1V for 20 seconds",
            "Charge at 1 C until 4.1V",
            "Hold at 4.1 V until 50mA",
            "Hold at 3V until C/50",
            "Discharge at C/3 for 2 hours or until 2.5 V",
        ]

        expected_result = [
            {
                "type": "CRate",
                "value": 1.0,
                "duration": 1800.0,
                "termination": [],
            },
            {
                "type": "CRate",
                "value": 0.05,
                "duration": 3600.0,
                "termination": [],
                "period": 120,
            },
            {
                "type": "CRate",
                "value": -0.5,
                "duration": 2700.0,
                "termination": [],
            },
            {
                "value": 1.0,
                "type": "Current",
                "duration": 1800.0,
                "termination": [],
            },
            {
                "value": -0.2,
                "type": "Current",
                "duration": 2700.0,
                "termination": [],
            },
            {
                "value": 1.0,
                "type": "Power",
                "duration": 1800.0,
                "termination": [],
            },
            {
                "value": -0.2,
                "type": "Power",
                "duration": 2700.0,
                "termination": [],
            },
            {
                "value": 0,
                "type": "Rest",
                "duration": 600.0,
                "termination": [],
            },
            {
                "value": 1,
                "type": "Voltage",
                "duration": 20.0,
                "termination": [],
            },
            {
                "type": "CRate",
                "value": -1,
                "duration": 7200,
                "termination": [pybamm.step.VoltageTermination(4.1)],
            },
            {
                "value": 4.1,
                "type": "Voltage",
                "duration": 3600 * 24,
                "termination": [pybamm.step.CurrentTermination(0.05)],
            },
            {
                "value": 3,
                "type": "Voltage",
                "duration": 3600 * 24,
                "termination": [pybamm.step.CRateTermination(0.02)],
            },
            {
                "type": "CRate",
                "value": 1 / 3,
                "duration": 7200.0,
                "termination": [pybamm.step.VoltageTermination(2.5)],
            },
        ]

        for step, expected in zip(steps, expected_result, strict=False):
            actual = pybamm.step.string(step).to_dict()
            for k in expected:
                # useful form for debugging
                assert [k, expected[k]] == [k, actual[k]]

        with pytest.raises(ValueError, match=r"Period cannot be"):
            pybamm.step.string(
                "Discharge at 1C for 1 hour (1 minute period)", period=60
            )

        with pytest.raises(ValueError, match=r"Temperature must be"):
            pybamm.step.string("Discharge at 1C for 1 hour at 298.15oC")

    @pytest.mark.parametrize(
        "text", ["Charge at 4 V until 5 mA", "Discharge at 4 V for 1 hour"]
    )
    def test_step_string_voltage_ignores_direction(self, text):
        # A voltage has no direction, so "Charge at" must not negate it
        step = pybamm.step.string(text)
        assert isinstance(step, pybamm.step.Voltage)
        assert step.value == pybamm.step.string("Hold at 4 V until 5 mA").value

    def test_drive_cycle(self):
        # Import drive cycle from file
        drive_cycle = np.array([np.arange(10), np.arange(10)]).T

        # Create steps
        drive_cycle_step = pybamm.step.current(drive_cycle, temperature="-5oC")
        # Check drive cycle operating conditions
        assert drive_cycle_step.duration == 9
        assert drive_cycle_step.period is None
        assert drive_cycle_step.temperature == 273.15 - 5

        bad_drive_cycle = np.ones((10, 3))
        with pytest.raises(ValueError, match=r"Drive cycle must be a 2-column array"):
            pybamm.step.current(bad_drive_cycle)

    def test_drive_cycle_duration(self):
        # Import drive cycle from file
        drive_cycle = np.array([np.arange(10), np.arange(10)]).T

        # Check duration longer than drive cycle data
        # Create steps
        drive_cycle_step = pybamm.step.current(
            drive_cycle, duration=20, temperature="-5oC"
        )
        # Check drive cycle operating conditions
        assert drive_cycle_step.duration == 20
        assert drive_cycle_step.period is None
        assert drive_cycle_step.temperature == 273.15 - 5

        # Check duration shorter than drive cycle data
        # Create steps
        drive_cycle_step = pybamm.step.current(
            drive_cycle, duration=5, temperature="-5oC"
        )
        # Check drive cycle operating conditions
        assert drive_cycle_step.duration == 5
        assert drive_cycle_step.period is None
        assert drive_cycle_step.temperature == 273.15 - 5

        # Check that the default c_rate duration is the length of the drive cycle
        drive_cycle_step_c_rate = pybamm.step.c_rate(drive_cycle)
        assert drive_cycle_step_c_rate.duration == 9

    def test_drive_cycle_period(self):
        # Import drive cycle from file
        drive_cycle = np.array([np.arange(10), np.arange(10)]).T

        drive_cycle_step = pybamm.step.current(drive_cycle, period=0.01)
        assert drive_cycle_step.period == 0.01

        drive_cycle_step_no_period = pybamm.step.current(drive_cycle)
        assert drive_cycle_step_no_period.period is None

    def test_bad_strings(self):
        with pytest.raises(TypeError, match=r"Input to step.string"):
            pybamm.step.string(1)
        with pytest.raises(TypeError, match=r"Input to step.string"):
            pybamm.step.string((1, 2, 3))
        with pytest.raises(ValueError, match=r"Operating conditions must"):
            pybamm.step.string("Discharge at 1 A at 2 hours")
        with pytest.raises(ValueError, match=r"Instruction must be"):
            pybamm.step.string("Play at 1 A for 2 hours")
        with pytest.raises(ValueError, match=r"Operating conditions must"):
            pybamm.step.string("Do at 1 A")
        with pytest.raises(ValueError, match=r"Instruction"):
            pybamm.step.string("Cell Charge at 1 A for 2 hours")
        with pytest.raises(ValueError, match=r"units must be"):
            pybamm.step.string("Discharge at 1 B for 2 hours")
        with pytest.raises(ValueError, match=r"time units must be"):
            pybamm.step.string("Discharge at 1 A for 2 years")
        # used to fail with "not enough values to unpack"
        with pytest.raises(ValueError, match=r"Instruction must be"):
            pybamm.step.string("Charge 1 A for 2 hours")
        with pytest.raises(ValueError, match=r"Instruction must be"):
            pybamm.step.string("rest for 2 hours")
        # used to fail with "too many values to unpack"
        with pytest.raises(ValueError, match=r"'until' once"):
            pybamm.step.string("Charge at 1 C until 4.1 V or until 1 hour")
        with pytest.raises(ValueError, match=r"'for' once"):
            pybamm.step.string("Discharge at 1 A for 1 hour for 2 hours")
        # used to complain about the units
        with pytest.raises(ValueError, match=r"duration must come before 'until'"):
            pybamm.step.string("Charge at 1 C until 4.2 V for 1 hour")

    @pytest.mark.parametrize(
        "text",
        [
            # used to fail with "too many values to unpack"
            "Charge at 1 C for 1 hour (1 minute period) (2 minute period)",
            # used to complain about the time units
            "Charge at 1 C for 1 hour (1 minute period",
            # used to drop the text after the period without an error
            "Charge at 1 C for 1 hour (1 minute period) and more",
            # used to drop the 'until' cut-off without an error
            "Charge at 1 C for 1 hour (1 minute period) or until 4.2 V",
            # used to drop the duration and say there is no 'for'
            "Charge at 1 C (1 minute period) for 1 hour",
        ],
    )
    def test_step_string_bad_period(self, text):
        with pytest.raises(ValueError, match=r"period must be given once"):
            pybamm.step.string(text)

    @pytest.mark.parametrize(
        ("text", "keyword"),
        [
            # used to say the string must contain 'for' or 'until', although it does
            ("Charge at 1 A for", "for"),
            ("Charge at 1 A until", "until"),
            # used to fail while parsing "1 C for" as the value
            ("Charge at 1 C for until 4.2 V", "for"),
            ("Charge at 1 C for or until 4.2 V", "for"),
        ],
    )
    def test_step_string_nothing_after_keyword(self, text, keyword):
        with pytest.raises(ValueError, match=rf"'{keyword}' must be followed by"):
            pybamm.step.string(text)

    def test_step_string_bad_period_with_period_kwarg(self):
        # the malformed period is the error to report, not the kwarg conflict
        with pytest.raises(ValueError, match=r"period must be given once"):
            pybamm.step.string("Charge at 1 C for 1 hour (1 minute period", period=60)

    @pytest.mark.parametrize(
        "text",
        [
            "Charge at 1 C for 1 hour (1 minute period )",
            "Charge at 1 C for 1 hour ( 1 minute period)",
            "Charge at 1 C for 1 hour(1 minute period)",
            "Charge at 1 C for 1 hour (1 minute Period)",
        ],
    )
    def test_step_string_period_spacing(self, text):
        step = pybamm.step.string(text)
        assert step.duration == pytest.approx(3600)
        assert step.period == pytest.approx(60)

    @pytest.mark.parametrize(
        ("text", "value"),
        [
            ("Discharge at 1 A for 1 hour  ", 1),
            ("  Discharge at 1 A for 1 hour", 1),
            ("Discharge at 1 A  for 1 hour", 1),
            ("Discharge at 1 A for 1 hour\n", 1),
            ("  Rest for 1 hour", 0),
        ],
    )
    def test_step_string_extra_whitespace(self, text, value):
        step = pybamm.step.string(text)
        assert step.value == value
        assert step.duration == 3600
        assert step.description == text

    def test_start_times(self):
        # Test start_times
        step = pybamm.step.current(
            1, duration=3600, start_time=datetime(2020, 1, 1, 0, 0, 0)
        )
        assert step.start_time == datetime(2020, 1, 1, 0, 0, 0)

        # Test bad start_times
        with pytest.raises(TypeError, match=r"`start_time` should be"):
            pybamm.step.current(1, duration=3600, start_time="bad start_time")

    def test_custom_termination(self):
        def neg_stoich_cutoff(variables):
            return variables["Negative electrode stoichiometry"] - 1

        neg_stoich_termination = pybamm.step.CustomTermination(
            name="Negative stoichiometry cut-off", event_function=neg_stoich_cutoff
        )
        variables = {"Negative electrode stoichiometry": 3}
        event = neg_stoich_termination.get_event(variables, None)
        assert event.name == "Negative stoichiometry cut-off [experiment]"
        assert event.expression == 2

    def test_drive_cycle_start_time(self):
        # An example where start_time t>0
        t = np.array([[1, 1], [2, 2], [3, 3]])

        with pytest.raises(ValueError, match=r"Drive cycle must start at t=0"):
            pybamm.step.current(t)

    def test_base_custom_steps(self):
        with pytest.raises(NotImplementedError):
            pybamm.step.BaseStepExplicit(None).current_value(None)
        with pytest.raises(NotImplementedError):
            pybamm.step.BaseStepImplicit(None).get_submodel(None)

    def test_custom_steps(self):
        def custom_step_constant(variables):
            return 1

        custom_constant = pybamm.step.CustomStepExplicit(custom_step_constant)

        assert custom_constant.current_value_function({}) == 1

        def custom_step_voltage(variables):
            return variables["Voltage [V]"] - 4.1

        custom_step_alg = pybamm.step.CustomStepImplicit(custom_step_voltage)

        assert custom_step_alg.control == "algebraic"
        assert custom_step_alg.current_rhs_function(
            {"Voltage [V]": 4.2}
        ) == pytest.approx(0.1)

        custom_step_diff = pybamm.step.CustomStepImplicit(
            custom_step_voltage, control="differential"
        )
        assert custom_step_diff.control == "differential"

        with pytest.raises(ValueError, match=r"control must be"):
            pybamm.step.CustomStepImplicit(custom_step_voltage, control="bla")

    def test_custom_step_identity(self):
        def function_1(variables):
            return variables["Voltage [V]"] - 4.1

        def function_2(variables):
            return variables["Voltage [V]"] - 4.0

        for step_class in [
            pybamm.step.CustomStepExplicit,
            pybamm.step.CustomStepImplicit,
        ]:
            step = step_class(function_1, duration=1)
            assert step == step_class(function_1, duration=1)
            assert step == step.copy()
            assert step != step_class(function_2, duration=1)

        # numpy shortens long arrays, so these two partials have the same text
        def function_of_array(values, variables):
            return variables["Voltage [V]"] - values[500]

        values_1 = np.full(1001, 4.1)
        values_2 = values_1.copy()
        values_2[500] = 4.0
        partial_1 = partial(function_of_array, values_1)
        partial_2 = partial(function_of_array, values_2)
        assert str(partial_1) == str(partial_2)
        for step_class in [
            pybamm.step.CustomStepExplicit,
            pybamm.step.CustomStepImplicit,
        ]:
            step = step_class(partial_1, duration=1)
            assert step == step.copy()
            assert step != step_class(partial_2, duration=1)

        algebraic = pybamm.step.CustomStepImplicit(function_1, control="algebraic")
        differential = pybamm.step.CustomStepImplicit(
            function_1, control="differential"
        )
        assert algebraic != differential

    def test_bad_direction(self):
        with pytest.raises(ValueError, match=r"Invalid direction"):
            pybamm.step.Voltage(4.1, direction="foo")

    def test_steps_with_operators(self):
        # voltage
        step = pybamm.step.voltage(1, duration=3600)
        termination_lt_4_1 = pybamm.step.VoltageTermination(4.1, operator="<")
        termination_gt_4_1 = pybamm.step.VoltageTermination(4.1, operator=">")
        variables = {"Battery voltage [V]": 4.2}
        event_lt_4_1 = termination_lt_4_1.get_event(variables, step)
        np.testing.assert_allclose(event_lt_4_1.expression, 4.2 - 4.1)
        event_gt_4_1 = termination_gt_4_1.get_event(variables, step)
        np.testing.assert_allclose(event_gt_4_1.expression, 4.1 - 4.2)

        # current
        step = pybamm.step.current(1, duration=3600)
        termination_lt_0_05 = pybamm.step.CurrentTermination(0.05, operator="<")
        termination_gt_0_05 = pybamm.step.CurrentTermination(0.05, operator=">")
        variables = {"Current [A]": 0.06}
        event_lt_0_05 = termination_lt_0_05.get_event(variables, step)
        np.testing.assert_allclose(event_lt_0_05.expression, 0.06 - 0.05)
        event_gt_0_05 = termination_gt_0_05.get_event(variables, step)
        np.testing.assert_allclose(event_gt_0_05.expression, 0.05 - 0.06)

        # error
        with pytest.raises(ValueError, match=r"Invalid operator"):
            pybamm.step.CurrentTermination(0.05, operator="=")

        # operator overloading
        termination_lt_0_05_oo = pybamm.step.step_termination.Current() < 0.05
        termination_gt_0_05_oo = pybamm.step.step_termination.Current() > 0.05
        assert termination_lt_0_05_oo == termination_lt_0_05
        assert termination_gt_0_05_oo == termination_gt_0_05
        termination_lt_4_1_oo = pybamm.step.step_termination.Voltage() < 4.1
        termination_gt_4_1_oo = pybamm.step.step_termination.Voltage() > 4.1
        assert termination_lt_4_1_oo == termination_lt_4_1
        assert termination_gt_4_1_oo == termination_gt_4_1

    def test_voltage_termination_without_direction_warns(self):
        variables = {"Battery voltage [V]": 4.0}

        # Rest and voltage-controlled steps have no charge or discharge direction, so
        # a voltage termination without an operator gives no event
        for step_string in [
            "Rest for 1 hour or until 3.5 V",
            "Hold at 4.1 V until 4.2 V",
        ]:
            with pytest.warns(UserWarning, match=r"voltage termination at .* ignored"):
                step = pybamm.step.string(step_string)
            assert step.get_termination_events(variables) == []

        # The warning points at the caller, not at PyBaMM's step classes
        with pytest.warns(UserWarning, match=r"voltage termination") as record:
            step = pybamm.step.rest(3600, termination="3.5V")
        assert record[0].filename == __file__

        # Copying the step for an experiment does not warn a second time
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pybamm.Experiment([step])

        # An operator, or a charge or discharge direction, gives the event its sign
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for step in [
                pybamm.step.string("Rest for 1 hour or until > 3.5 V"),
                pybamm.step.string("Hold at 4.1 V until < 4.2 V"),
                pybamm.step.string("Discharge at 1 A until 3 V"),
                pybamm.step.string("Charge at 1 A until 4.2 V"),
                pybamm.step.voltage(4.1, termination="4.2V", direction="charge"),
            ]:
                assert len(step.get_termination_events(variables)) == 1

    def test_symbolic_termination_expression_helpers(self):
        single_termination_step = pybamm.step.current(
            1, duration=3600, termination="2.5V"
        )
        single_termination_variables = {
            "Battery voltage [V]": 3.0,
            "Current [A]": 0.2,
            "C-rate": 0.1,
        }
        np.testing.assert_allclose(
            single_termination_step.get_combined_termination_expression(
                single_termination_variables
            ),
            3.0 - 2.5,
        )

        step = pybamm.step.current(1, duration=3600, termination=["2.5V", "0.05A"])
        variables = {
            "Battery voltage [V]": 3.0,
            "Current [A]": 0.2,
            "C-rate": 0.1,
        }

        events = step.get_termination_events(variables)
        assert [event.name for event in events] == [
            "Voltage < 2.5 [V] [experiment]",
            "abs(Current [A]) < 0.05 [A] [experiment]",
        ]
        np.testing.assert_allclose(
            step.get_combined_termination_expression(variables).evaluate(),
            min(3.0 - 2.5, 0.2 - 0.05),
        )

        no_termination_step = pybamm.step.current(1, duration=3600)
        np.testing.assert_allclose(
            no_termination_step.get_combined_termination_expression(
                variables
            ).evaluate(),
            1,
        )

    def test_symbolic_control_residual_helpers(self):
        current_step = pybamm.step.current(1, duration=10)
        np.testing.assert_allclose(
            current_step.get_control_residual({"Current [A]": 1.2}),
            0.2,
        )

        voltage_step = pybamm.step.voltage(4.1, duration=10)
        np.testing.assert_allclose(
            voltage_step.get_control_residual({"Voltage [V]": 4.2}),
            0.1,
        )

        power_step = pybamm.step.power(2, duration=10)
        np.testing.assert_allclose(
            power_step.get_control_residual({"Power [W]": 2.4}),
            0.4,
        )

        resistance_step = pybamm.step.resistance(4, duration=10)
        np.testing.assert_allclose(
            resistance_step.get_control_residual(
                {"Voltage [V]": 4.3, "Current [A]": 1}
            ),
            0.3,
        )

        custom_explicit = pybamm.step.CustomStepExplicit(
            lambda variables: 0.5, duration=1
        )
        np.testing.assert_allclose(
            custom_explicit.get_control_residual({"Current [A]": 0.7}),
            0.2,
        )

        custom_algebraic = pybamm.step.CustomStepImplicit(
            lambda variables: variables["Voltage [V]"] - 4.2,
            duration=1,
        )
        np.testing.assert_allclose(
            custom_algebraic.get_control_residual({"Voltage [V]": 4.3}),
            0.1,
        )

        custom_differential = pybamm.step.CustomStepImplicit(
            lambda variables: variables["Voltage [V]"] - 4.2,
            control="differential",
            duration=1,
        )
        with pytest.raises(NotImplementedError):
            custom_differential.get_control_residual({"Voltage [V]": 4.3})

    def test_basic_repr_includes_class_name(self):
        # Regression: basic_repr used to hardcode "Step(...)".
        current = pybamm.step.Current(4.2)
        voltage = pybamm.step.Voltage(4.2)
        c_rate = pybamm.step.CRate(4.2)

        assert current.basic_repr() == "Current(4.2)"
        assert voltage.basic_repr() == "Voltage(4.2)"
        assert c_rate.basic_repr() == "CRate(4.2)"

        assert repr(current).startswith("Current(")
        assert repr(voltage).startswith("Voltage(")
        assert repr(c_rate).startswith("CRate(")

    def test_steps_with_same_value_different_type_not_equal(self):
        # Regression: __eq__ used to ignore class type.
        current = pybamm.step.Current(4.2)
        voltage = pybamm.step.Voltage(4.2)
        c_rate = pybamm.step.CRate(4.2)
        power = pybamm.step.Power(4.2)

        assert current != voltage
        assert current != c_rate
        assert current != power
        assert voltage != c_rate
        assert voltage != power
        assert c_rate != power

        assert hash(current) != hash(voltage)
        assert hash(current) != hash(c_rate)
        assert hash(voltage) != hash(c_rate)
        assert hash(power) != hash(current)

        assert len({current, voltage, c_rate, power}) == 4

    def test_drive_cycles_differing_in_the_middle_not_equal(self):
        # Regression: numpy shortens the repr of large arrays to their ends
        time = np.linspace(0, 1000, 2001)
        drive_cycle = np.column_stack([time, np.ones_like(time)])
        changed = drive_cycle.copy()
        changed[1000, 1] = 5

        step = pybamm.step.current(drive_cycle)
        same = pybamm.step.current(drive_cycle.copy())
        different = pybamm.step.current(changed)

        assert step == same
        assert hash(step) == hash(same)
        assert step != different
        assert step.basic_repr() != different.basic_repr()
        assert len({step, same, different}) == 2

    def test_steps_with_same_value_same_type_equal(self):
        a = pybamm.step.Current(4.2)
        b = pybamm.step.Current(4.2)
        assert a == b
        assert hash(a) == hash(b)
        assert len({a, b}) == 1

    def test_battery_steps_drive_the_current(self):
        step = pybamm.step.current(2)
        assert step.controls == ("Current function [A]",)
        parameter_values = pybamm.ParameterValues({})
        assert step.control_target_values(parameter_values) == {
            "Current function [A]": 2
        }

    def test_control_step(self):
        def residual(variables, target):
            return variables["Net power [W]"] - target

        step = pybamm.step.control(
            explicit={"Coolant temperature [K]": 290},
            implicit={"Heating power [W]": (residual, 50)},
            duration=60,
        )
        assert step.controls == ("Coolant temperature [K]", "Heating power [W]")
        assert step.is_implicit()
        assert step.direction is None
        assert step.duration == 60
        assert step.targets == {
            "Coolant temperature [K]": 290,
            "Heating power [W]": 50,
        }
        parameter_values = pybamm.ParameterValues({})
        assert step.control_target_values(parameter_values) == step.targets
        assert step.to_dict()["explicit"] == {"Coolant temperature [K]": 290}
        assert "value" not in step.to_dict()

        variables = {
            "Coolant temperature [K]": pybamm.Variable("Coolant temperature [K]"),
            "Net power [W]": pybamm.Variable("Net power [W]"),
        }
        residuals = step.get_control_residuals(variables)
        assert residuals["Coolant temperature [K]"] == (
            variables["Coolant temperature [K]"] - pybamm.Scalar(290)
        )
        assert residuals["Heating power [W]"] == (
            variables["Net power [W]"] - pybamm.Scalar(50)
        )
        target = pybamm.InputParameter("target")
        residuals = step.get_control_residuals(variables, {"Heating power [W]": target})
        assert residuals["Heating power [W]"] == variables["Net power [W]"] - target

        # Explicit only, with a function of time and a time series
        step = pybamm.step.ControlStep(
            {"A": lambda t: 2 * t, "B": np.array([[0, 1], [10, 2]])}
        )
        assert not step.is_implicit()
        assert step.duration == 10
        assert not step.uses_default_duration
        assert step.control_target_values(parameter_values) == {"A": None, "B": None}

        step = pybamm.step.ControlStep({"A": 1})
        assert step.duration == 24 * 3600
        assert step.uses_default_duration

    def test_control_step_equality_and_copy(self):
        def residual(variables):
            return variables["Power [W]"]

        a = pybamm.step.ControlStep({"A": 1}, {"B": residual}, duration=10)
        assert a == pybamm.step.ControlStep({"A": 1}, {"B": residual}, duration=10)
        assert a != pybamm.step.ControlStep({"A": 2}, {"B": residual}, duration=10)
        assert a != pybamm.step.ControlStep({"B": 1}, {"A": residual}, duration=10)
        assert "explicit={'A': 1}" in repr(a)

        copied = a.copy()
        assert copied == a
        assert copied is not a
        assert copied.controls == a.controls
        # Copies do not share their dicts
        copied.input_explicit["A"] = 3
        copied.targets["A"] = 3
        assert a.input_explicit == {"A": 1}
        assert a.targets == {"A": 1}

        # Steps that only differ in their targets share a control structure
        b = pybamm.step.ControlStep({"A": 2}, {"B": residual}, duration=20)
        assert a.unified_branch_repr() == b.unified_branch_repr()

    def test_control_steps_with_time_series_differing_in_the_middle(self):
        # numpy shortens the repr of large arrays to their ends
        time = np.linspace(0, 1000, 2001)
        series = np.column_stack([time, np.ones_like(time)])
        changed = series.copy()
        changed[1000, 1] = 5

        def residual(variables, target):
            return variables["Net power [W]"] - target

        def step(value, target):
            return pybamm.step.control(
                explicit={"Coolant temperature [K]": value},
                implicit={"Heating power [W]": (residual, target)},
            )

        base = step(series, series)
        same = step(series.copy(), series.copy())
        assert base == same
        assert hash(base) == hash(same)
        assert repr(base) == repr(step(changed, changed))
        assert base != step(changed, series)
        assert base != step(series, changed)

        experiment = pybamm.Experiment([base, step(changed, series)])
        assert len(experiment.unique_steps) == 2
        np.testing.assert_array_equal(
            experiment.steps[1].input_explicit["Coolant temperature [K]"], changed
        )

    def test_control_step_errors(self):
        with pytest.raises(ValueError, match=r"at least one control"):
            pybamm.step.ControlStep()
        with pytest.raises(ValueError, match=r"Controls \['A'\] cannot be both"):
            pybamm.step.ControlStep({"A": 1}, {"A": lambda variables: 0})
        with pytest.raises(TypeError, match=r"residual of 'A' must be a function"):
            pybamm.step.ControlStep(implicit={"A": (1, 2)})
        with pytest.raises(ValueError, match=r"Drive cycle must start at t=0"):
            pybamm.step.ControlStep({"A": np.array([[1, 1], [2, 2]])})
        with pytest.raises(TypeError, match=r"only 1 positional argument"):
            pybamm.step.ControlStep({"A": lambda t, y: t})
        with pytest.raises(
            ValueError, match=r"'Ambient temperature \[K\]' cannot be a"
        ):
            pybamm.step.ControlStep({"Ambient temperature [K]": 300})
        with pytest.raises(
            ValueError, match=r"'Ambient temperature \[K\]' cannot be a"
        ):
            pybamm.step.ControlStep(
                implicit={"Ambient temperature [K]": lambda variables: 0}
            )
