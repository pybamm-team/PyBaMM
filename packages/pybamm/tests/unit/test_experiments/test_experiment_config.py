import json
from datetime import datetime

import numpy as np
import pytest

import pybamm

SEVEN_STEP_CYCLE = (
    "Discharge at 1C until 2.5 V",
    "Rest for 30 minutes",
    "Charge at 0.5C until 4.2 V",
    "Hold at 4.2 V until C/50",
    "Rest for 30 minutes",
    "Discharge at C/3 for 10 minutes",
    "Rest for 1 hour",
)


def _value_state(step):
    if step.is_drive_cycle:
        return step.input_value.tolist()
    if isinstance(step.value, pybamm.InputParameter):
        return step.value.name
    return repr(step.value)


def _step_state(step):
    termination = [
        (type(term).__name__, term.value, term.operator) for term in step.termination
    ]
    return (
        type(step).__name__,
        _value_state(step),
        step.duration,
        step.input_duration,
        termination,
        step.tags,
        step.description,
        step.temperature,
        step.period,
        step.direction,
        step.start_time,
        step.end_time,
        step.next_start_time,
        step.skip_ok,
    )


def _assert_same_experiment(experiment, loaded):
    assert loaded.cycle_lengths == experiment.cycle_lengths
    assert [_step_state(s) for s in loaded.steps] == [
        _step_state(s) for s in experiment.steps
    ]
    assert loaded.period == experiment.period
    assert loaded.temperature == experiment.temperature
    assert loaded.termination == experiment.termination
    # Repeated steps are distinct objects, as when built directly
    assert len({id(s) for s in loaded.steps}) == len(loaded.steps)


def _round_trip(experiment):
    config = json.loads(json.dumps(experiment.to_config(compact=True)))
    loaded = pybamm.Experiment.from_config(config)
    _assert_same_experiment(experiment, loaded)
    return config


class TestTimeDependentStepConfig:
    @pytest.mark.parametrize(
        ("factory", "initial"),
        [
            (pybamm.step.current, 0.1),
            (pybamm.step.voltage, 3.8),
            (pybamm.step.power, 1.2),
            (pybamm.step.resistance, 10),
            (pybamm.step.c_rate, 0.5),
        ],
    )
    def test_step_time(self, factory, initial):
        step = factory(lambda t: initial + 0.005 * t, duration=30)
        experiment = pybamm.Experiment([step])
        for _ in range(2):
            config = json.loads(json.dumps(experiment.to_config()))
            experiment = pybamm.Experiment.from_config(config)
            value = experiment.steps[0].value.evaluate(t=25, inputs={"start time": 15})
            np.testing.assert_allclose(value, initial + 0.05, rtol=1e-12, atol=1e-12)

    def test_repeated_ramps(self):
        up = pybamm.step.current(lambda t: 0.1 + 0.005 * t, duration=30)
        down = pybamm.step.current(lambda t: 0.25 - 0.005 * t, duration=30)
        experiment = pybamm.Experiment([(up, down)] * 2)
        config = json.loads(json.dumps(experiment.to_config(compact=True)))
        assert config["cycles"][0]["repeat"] == 2
        loaded = pybamm.Experiment.from_config(config)
        solution = pybamm.Simulation(pybamm.lithium_ion.SPM(), experiment=loaded).solve(
            calc_esoh=False
        )
        np.testing.assert_allclose(
            solution["Current [A]"](np.array([0, 10, 40, 70, 100, 120])),
            [0.1, 0.15, 0.2, 0.15, 0.2, 0.1],
            rtol=1e-6,
            atol=1e-8,
        )
        assert solution.t[-1] == pytest.approx(120)


class TestCompactExperimentConfig:
    def test_default_is_not_compact(self):
        experiment = pybamm.Experiment([SEVEN_STEP_CYCLE] * 3)
        config = experiment.to_config()
        assert len(config["cycles"]) == 3
        assert all(isinstance(cycle, list) for cycle in config["cycles"])

    def test_pure_repeat(self):
        experiment = pybamm.Experiment(
            [SEVEN_STEP_CYCLE] * 5, termination="80% capacity"
        )
        config = _round_trip(experiment)
        assert config["cycles"] == [
            {"cycle": experiment.to_config()["cycles"][0], "repeat": 5}
        ]

    def test_mixed_runs(self):
        check_up = ("Discharge at C/20 until 2.5 V", "Charge at C/20 until 4.2 V")
        tagged = (
            pybamm.step.c_rate(1.0, duration=600, tags=["fast"], period=10),
            pybamm.step.rest(60, temperature="35oC"),
        )
        experiment = pybamm.Experiment(
            [check_up]
            + [SEVEN_STEP_CYCLE] * 4
            + [tagged]
            + [check_up] * 2
            + [SEVEN_STEP_CYCLE] * 3
            + [check_up],
            period="30 s",
            temperature="25oC",
        )
        config = _round_trip(experiment)
        assert [
            entry["repeat"] if isinstance(entry, dict) else 1
            for entry in config["cycles"]
        ] == [1, 4, 1, 2, 3, 1]

    def test_drive_cycle_and_input_parameter_runs(self):
        time = np.linspace(0, 100, 11)
        drive_cycle = np.column_stack([time, np.sin(time / 10)])
        drive_step = pybamm.step.current(drive_cycle, tags=["drive"])
        input_step = pybamm.step.c_rate(pybamm.InputParameter("C-rate"), duration=60)
        experiment = pybamm.Experiment(
            [(drive_step, "Rest for 1 minute")] * 3 + [(input_step,)] * 2
        )
        config = _round_trip(experiment)
        assert [entry["repeat"] for entry in config["cycles"]] == [3, 2]

    def test_runs_split_on_any_difference(self):
        steps = [
            pybamm.step.rest(60, start_time=datetime(2024, 1, 1, hour))
            for hour in range(3)
        ]
        experiment = pybamm.Experiment([(step,) for step in steps])
        config = _round_trip(experiment)
        assert all(isinstance(cycle, list) for cycle in config["cycles"])

    def test_single_cycle(self):
        experiment = pybamm.Experiment([SEVEN_STEP_CYCLE])
        config = _round_trip(experiment)
        assert config == experiment.to_config()

    def test_legacy_formats(self):
        experiment = pybamm.Experiment([SEVEN_STEP_CYCLE] * 2 + ["Rest for 1 hour"])
        loaded = pybamm.Experiment.from_config(experiment.to_config())
        _assert_same_experiment(experiment, loaded)

        steps = experiment.to_config()["cycles"][0]
        loaded = pybamm.Experiment.from_config({"steps": steps})
        assert loaded.cycle_lengths == [1] * len(steps)
        assert [_step_state(s) for s in loaded.steps] == [
            _step_state(s) for s in experiment.steps[: len(steps)]
        ]

    def test_compact_size(self):
        experiment = pybamm.Experiment([SEVEN_STEP_CYCLE] * 1000)
        one_cycle = len(json.dumps(pybamm.Experiment([SEVEN_STEP_CYCLE]).to_config()))
        compact = len(json.dumps(experiment.to_config(compact=True)))
        full = len(json.dumps(experiment.to_config()))
        assert compact < one_cycle + 50
        assert full > 900 * one_cycle

    @pytest.mark.parametrize(
        "entry",
        [
            {"cycle": [{"type": "rest", "duration": 60}]},
            {"cycle": [{"type": "rest", "duration": 60}], "repeat": 0},
            {"cycle": [{"type": "rest", "duration": 60}], "repeat": 2.0},
            {"cycle": [{"type": "rest", "duration": 60}], "repeat": True},
            {"cycle": {"type": "rest", "duration": 60}, "repeat": 2},
            {"cycle": [{"type": "rest", "duration": 60}], "repeat": 2, "x": 1},
        ],
    )
    def test_malformed_repeat(self, entry):
        with pytest.raises(ValueError, match=r"A repeated cycle must be"):
            pybamm.Experiment.from_config({"cycles": [entry]})
