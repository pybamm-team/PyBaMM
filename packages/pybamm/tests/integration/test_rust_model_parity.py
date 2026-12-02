"""CasADi parity of full battery models' compiled expressions and solves."""

import functools
from typing import NamedTuple

import casadi
import numpy as np
import pytest

import pybamm
from pybamm.rust import ExprGraph
from tests.conftest_rust import jacobian_entries

_INPUTS = {
    "Current function [A]": 5.0,
    "Negative particle diffusivity [m2.s-1]": 3.3e-14,
}


def _drive_cycle():
    parameter_values = pybamm.ParameterValues("Chen2020")
    times = np.linspace(0.0, 3600.0, 50)
    # Discharge, then charge, so the last state meets |I| with I negative
    parameter_values["Current function [A]"] = pybamm.Interpolant(
        times, 1.5 * np.cos(np.pi * times / 3000.0), pybamm.t
    )
    return parameter_values


def _with_inputs():
    parameter_values = pybamm.ParameterValues("Chen2020")
    parameter_values.update(dict.fromkeys(_INPUTS, "[input]"))
    return parameter_values


def _cubic_ocp():
    parameter_values = pybamm.ParameterValues("Chen2020")
    sto = np.linspace(0.0, 1.0, 200)
    for electrode in ("Negative", "Positive"):
        name = f"{electrode} electrode OCP [V]"
        ocp = parameter_values[name]
        values = [float(ocp(pybamm.Scalar(x)).evaluate()) for x in sto]
        # CasADi names its spline after the interpolant, and takes only identifiers
        parameter_values[name] = functools.partial(
            pybamm.Interpolant,
            sto,
            np.array(values),
            name=f"U_{electrode[0].lower()}",
            interpolator="cubic",
        )
    return parameter_values


def _marcus_hush_chidsey():
    parameter_values = pybamm.ParameterValues("Chen2020")
    parameter_values.update(
        {
            f"{electrode} electrode reorganization energy [eV]": 0.35
            for electrode in ("Negative", "Positive")
        },
        check_already_exists=False,
    )
    return parameter_values


# Model class, options, parameter values and inputs; each adds submodels or nodes
_MODELS = {
    "SPM": (pybamm.lithium_ion.SPM, {}, None, {}),
    "SPMe": (pybamm.lithium_ion.SPMe, {}, None, {}),
    "DFN": (pybamm.lithium_ion.DFN, {}, None, {}),
    "DFN x-full thermal": (pybamm.lithium_ion.DFN, {"thermal": "x-full"}, None, {}),
    "DFN SEI and plating": (
        pybamm.lithium_ion.DFN,
        {"SEI": "solvent-diffusion limited", "lithium plating": "irreversible"},
        lambda: pybamm.ParameterValues("OKane2022"),
        {},
    ),
    "SPM 1+1D": (
        pybamm.lithium_ion.SPM,
        {"current collector": "potential pair", "dimensionality": 1},
        None,
        {},
    ),
    "MPM": (pybamm.lithium_ion.MPM, {}, None, {}),
    "lead-acid Full": (pybamm.lead_acid.Full, {}, None, {}),
    "SPM drive cycle": (pybamm.lithium_ion.SPM, {}, _drive_cycle, {}),
    "SPM with inputs": (pybamm.lithium_ion.SPM, {}, _with_inputs, _INPUTS),
    "SPM cubic OCP": (pybamm.lithium_ion.SPM, {}, _cubic_ocp, {}),
    "SPM Marcus-Hush-Chidsey": (
        pybamm.lithium_ion.SPM,
        {"intercalation kinetics": "Marcus-Hush-Chidsey"},
        _marcus_hush_chidsey,
        {},
    ),
    "Thevenin": (pybamm.equivalent_circuit.Thevenin, {}, None, {}),
}

# The solve's own tolerances, tight so the backends agree to well within the asserts
_SOLVER_TOLERANCES = {"rtol": 1e-8, "atol": 1e-10}
_T_INTERP = np.linspace(0, 3600, 61)
_CASES_WITH_INPUTS = [name for name, (*_, inputs) in _MODELS.items() if inputs]
# The cases whose discharge ends on a termination event
_EVENT_CASES = {
    "DFN SEI and plating",
    "MPM",
    "SPM drive cycle",
    "SPM with inputs",
    "SPM cubic OCP",
    "SPM Marcus-Hush-Chidsey",
    "Thevenin",
}


def _solve(name, convert_to_format, *, output_variables=None, **kwargs):
    """Solve case ``name`` in ``convert_to_format`` to its end or its event."""
    model_class, options, parameter_values, inputs = _MODELS[name]
    model = model_class(options)
    model.convert_to_format = convert_to_format
    simulation = pybamm.Simulation(
        model,
        parameter_values=None if parameter_values is None else parameter_values(),
        solver=pybamm.IDAKLUSolver(
            output_variables=output_variables, **_SOLVER_TOLERANCES
        ),
    )
    solution = simulation.solve([0, 3600], inputs=inputs, t_interp=_T_INTERP, **kwargs)
    return simulation, solution


def _states(solution):
    """The solution's states, one column per time."""
    return np.hstack(solution.all_ys)


class _Case(NamedTuple):
    name: str
    model: pybamm.BaseModel
    inputs: dict
    points: list
    solution: pybamm.Solution


def _casadi_functions(exprs, n, input_names):
    """CasADi functions of ``(t, y, p)`` for the values of ``exprs`` and, when
    there is one expression, its jacobians with respect to ``y`` and ``p``."""
    t = casadi.MX.sym("t")
    y = casadi.MX.sym("y", n)
    inputs = {name: casadi.MX.sym(name) for name in input_names}
    p = casadi.vertcat(*inputs.values()) if inputs else casadi.MX.sym("p", 0)
    values = [expr.to_casadi(t, y, inputs=inputs) for expr in exprs]
    functions = {"value": casadi.Function("value", [t, y, p], values)}
    if len(values) == 1:
        for name, wrt in (("jac_y", y), ("jac_p", p)):
            jacobian = casadi.jacobian(values[0], wrt)
            functions[name] = casadi.Function(name, [t, y, p], [jacobian])
    return functions


def _assert_close(actual, expected, scale, message):
    """Assert each entry agrees to 1e-9 of the larger of its value and ``scale``,
    and each non-finite entry exactly."""
    # An infinite derivative makes the scale non-finite, and bounds nothing
    scale = np.where(np.isfinite(scale), scale, 0.0)
    tolerance = 1e-12 + 1e-9 * np.maximum(np.abs(expected), scale)
    with np.errstate(invalid="ignore"):
        within = (np.abs(actual - expected) <= tolerance) & np.isfinite(expected)
    close = within | (actual == expected) | (np.isnan(actual) & np.isnan(expected))
    entries = np.argwhere(~close)[:5]
    assert not entries.size, (
        f"{message}: entries {entries.tolist()} give {actual[~close][:5]}, CasADi "
        f"{expected[~close][:5]}, within {tolerance[~close][:5]}"
    )


@pytest.fixture(scope="module", params=list(_MODELS))
def case(request):
    """A built model and its CasADi solve, with states along it and their times."""
    name = request.param
    # The reference comes from CasADi, whatever the default format
    simulation, solution = _solve(name, "casadi")
    # Start, middle and end: states that start at zero move, and late branches open
    indices = (0, len(solution.t) // 2, -1)
    states = _states(solution)
    points = [(solution.t[i], states[:, i]) for i in indices]
    return _Case(name, simulation.built_model, _MODELS[name][3], points, solution)


def _assert_states_close(actual, expected):
    """Assert each state agrees to 1e-5 of its largest magnitude along the solve,
    plus 1e-8, as a state near zero is held only to the solver's atol."""
    assert actual.shape == expected.shape
    scale = np.max(np.abs(expected), axis=1, keepdims=True) + 1e-3
    np.testing.assert_allclose(actual / scale, expected / scale, rtol=0, atol=1e-5)


class TestModelParity:
    def test_equations_match_casadi(self, case):
        model, inputs, points = case.model, case.inputs, case.points
        # The solver evaluates each equation against the full state vector
        n = model.concatenated_initial_conditions.size
        equations = {
            "rhs": model.concatenated_rhs,
            "algebraic": model.concatenated_algebraic,
        }
        for name, expr in equations.items():
            if expr.size == 0:
                continue
            graph = ExprGraph()
            compiled = graph.compile(expr.to_rust(graph, {}), name=name, n_states=n)
            names = compiled.input_names
            reference = _casadi_functions([expr], n, names)
            p = {key: inputs[key] for key in names}
            p_stacked = [inputs[key] for key in names]
            jacobians = {"y": compiled.jacobian("y")}
            # Rust takes df/dp as dense, since each input is a sweep of its own
            if names:
                jacobians["p"] = compiled.jacobian("p")
            pattern = reference["jac_y"].sparsity_out(0)
            extra = jacobian_entries(*jacobians["y"].sparsity()) - jacobian_entries(
                pattern.colind(), pattern.row()
            )
            assert not extra, f"{name} df/dy entries CasADi's pattern lacks: {extra}"
            for t, y in points:
                expected = {
                    wrt: np.asarray(reference[f"jac_{wrt}"](t, y, p_stacked))
                    for wrt in ("y", "p")
                }
                # A residual cancels terms far larger than itself; scale by those
                terms = np.abs(expected["y"]) @ np.abs(y)
                terms += np.abs(expected["p"]) @ np.abs(p_stacked)
                _assert_close(
                    compiled(t, y, p),
                    np.asarray(reference["value"](t, y, p_stacked)).ravel(),
                    terms,
                    f"{name} value at t={t}",
                )
                for wrt, jacobian in jacobians.items():
                    x = np.abs(y if wrt == "y" else p_stacked)
                    # An entry's error times its variable gets the residual's
                    # tolerance; a zero variable bounds nothing, so the flat one stays
                    scale = np.divide(
                        terms[:, None],
                        x,
                        out=np.zeros(expected[wrt].shape),
                        where=x > 0,
                    )
                    _assert_close(
                        jacobian(t, y, p).toarray(),
                        expected[wrt],
                        scale,
                        f"{name} d/d{wrt} at t={t}",
                    )

    def test_variables_and_events_match_casadi(self, case):
        model, inputs, points = case.model, case.inputs, case.points
        n = model.concatenated_initial_conditions.size
        outputs = {name: model.get_processed_variable(name) for name in model.variables}
        outputs.update(
            {f"Event: {event.name}": event.expression for event in model.events}
        )
        graph, symbols = ExprGraph(), {}
        compiled = graph.compile_outputs(
            {name: expr.to_rust(graph, symbols) for name, expr in outputs.items()},
            n_states=n,
        )
        names = compiled.input_names
        reference = _casadi_functions(
            [outputs[name] for name in compiled.output_names], n, names
        )["value"]
        p = {key: inputs[key] for key in names}
        p_stacked = [inputs[key] for key in names]

        @functools.cache
        def output_jacobians(name):
            return _casadi_functions([outputs[name]], n, names)

        for t, y in points:
            values = compiled.split(compiled(t, y, p))
            expected = reference.call([t, y, p_stacked])
            for name, value, reference_value in zip(
                compiled.output_names, values, expected, strict=True
            ):
                actual = np.ravel(value)
                desired = np.asarray(reference_value).ravel()
                # A variable can cancel terms far larger than itself. They only widen the
                # flat rule, and every output's jacobian is slow, so find them where it fails
                terms = 0.0
                if not np.allclose(
                    actual, desired, rtol=1e-9, atol=1e-12, equal_nan=True
                ):
                    jacobians = output_jacobians(name)
                    terms = sum(
                        abs(jacobians[f"jac_{wrt}"](t, y, p_stacked).sparse())
                        @ np.abs(x)
                        for wrt, x in (("y", y), ("p", p_stacked))
                    )
                _assert_close(actual, desired, terms, f"{name} at t={t}")

    def test_the_dfn_reads_reg_power(self):
        # Guards that the cases still reach the Rust RegPower lowering
        model_class, options, _, _ = _MODELS["DFN"]
        simulation = pybamm.Simulation(model_class(options))
        simulation.build()
        model = simulation.built_model
        equations = (model.concatenated_rhs, model.concatenated_algebraic)
        assert any(
            equation.has_symbol_of_classes(pybamm.expression_tree.functions.RegPower)
            for equation in equations
        )


class TestSolveParity:
    def test_the_cases_end_where_expected(self, case):
        # Guards that the solves still compare termination events
        ends_on_an_event = case.solution.termination.startswith("event")
        assert ends_on_an_event == (case.name in _EVENT_CASES)

    def test_solve_matches_casadi(self, case):
        _, solution = _solve(case.name, "rust")
        reference = case.solution
        assert solution.termination == reference.termination
        # A 1% change in the solve's rtol moves the drive cycle's event by 1.4e-7 of its
        # time, so the backends' rounding differences can move it as far
        np.testing.assert_allclose(solution.t[-1], reference.t[-1], rtol=1e-6)
        _assert_states_close(_states(solution), _states(reference))
        np.testing.assert_allclose(
            solution["Voltage [V]"](reference.t[:-1]),
            reference["Voltage [V]"](reference.t[:-1]),
            rtol=0,
            atol=1e-7,
        )

    def test_output_variables_match_casadi(self, case):
        # Rust evaluates these in the solver; CasADi's come from its full states
        names = ["Voltage [V]", "Current [A]"]
        _, solution = _solve(case.name, "rust", output_variables=names)
        reference = case.solution
        assert solution.termination == reference.termination
        for name in names:
            np.testing.assert_allclose(
                solution[name](reference.t[:-1]),
                reference[name](reference.t[:-1]),
                rtol=1e-7,
                atol=1e-9,
                err_msg=name,
            )

    @pytest.mark.parametrize("name", _CASES_WITH_INPUTS)
    def test_sensitivities_match_casadi(self, name):
        sensitivities = {
            convert_to_format: _solve(
                name, convert_to_format, calculate_sensitivities=True
            )[1].sensitivities
            for convert_to_format in ("casadi", "rust")
        }
        for input_name in _MODELS[name][3]:
            reference = np.asarray(sensitivities["casadi"][input_name])
            scale = np.max(np.abs(reference)) + 1e-12
            np.testing.assert_allclose(
                np.asarray(sensitivities["rust"][input_name]) / scale,
                reference / scale,
                rtol=0,
                atol=1e-5,
                err_msg=input_name,
            )


class TestSPMParity:
    @pytest.fixture(scope="class")
    def spm(self):
        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
        sim.build()
        return sim.built_model

    def test_named_outputs_trajectory(self, spm):
        rust_symbols = {}
        g = ExprGraph()
        names = ["Voltage [V]", "Current [A]"]
        # Raw variables_and_events hold nodes that can't be lowered.
        exprs = {name: spm.get_processed_variable_or_event(name) for name in names}
        # y0_list only exists after a solver set_up runs.
        y0 = np.asarray(
            spm.concatenated_initial_conditions.evaluate(), dtype=np.float64
        ).ravel()
        # Outputs reference the algebraic voltage state.
        n = y0.shape[0]
        fn = g.compile_outputs(
            {name: e.to_rust(g, rust_symbols) for name, e in exprs.items()},
            n_states=n,
        )
        n_t = 25
        ts = np.linspace(0.0, 3600.0, n_t)
        Y = np.tile(y0[:, None], (1, n_t)) * np.linspace(1.0, 1.05, n_t)
        p = np.array([])
        results = fn.split(fn.eval_trajectory(ts, Y, p))
        for name, out in zip(fn.output_names, results, strict=True):
            cf = _casadi_functions([exprs[name]], n, ())["value"]
            ref = np.column_stack(
                [np.asarray(cf(tj, Y[:, j], [])).ravel() for j, tj in enumerate(ts)]
            )
            np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-12)
