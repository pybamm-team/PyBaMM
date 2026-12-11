import pickle

import numpy as np
import pytest

import pybamm


class TestEISSimulationClassHierarchy:
    """Tests for EISSimulation class hierarchy and instantiation."""

    @pytest.mark.parametrize(
        "model_class", [pybamm.lithium_ion.SPM, pybamm.lithium_ion.DFN]
    )
    def test_setup_preserves_initial_values_and_current_scaling(self, model_class):
        model = model_class(options={"surface form": "differential"})
        original_current = model.variables["Current [A]"]
        original_variables = dict(model.variables)
        original_algebraic = dict(model.algebraic)
        original_initial_conditions = dict(model.initial_conditions)

        simulation = pybamm.EISSimulation(model)
        simulation._set_parameters()
        result = simulation.model_with_set_params

        parameters = simulation.parameter_values
        current = parameters.process_symbol(result.variables["Current variable [A]"])
        assert current.scale == parameters.evaluate(model.param.Q)
        assert parameters.process_symbol(result.variables["Current [A]"]) == current
        assert parameters.process_symbol(
            result.variables["Total current density [A.m-2]"]
        ) == current / parameters.evaluate(model.param.A_cc)
        assert parameters.process_symbol(
            result.variables["C-rate"]
        ) == current / parameters.evaluate(model.param.Q)
        assert result.algebraic[current] == current
        assert result.initial_conditions[current] == pybamm.Scalar(0)
        assert "Voltage variable [V]" not in result.variables
        assert original_current == model.variables["Current [A]"]
        assert model.variables == original_variables
        assert model.algebraic == original_algebraic
        assert model.initial_conditions == original_initial_conditions

    def test_setup_copies_model_when_current_is_already_a_state(self):
        model = pybamm.lithium_ion.SPM(
            options={"surface form": "differential", "operating mode": "voltage"}
        )
        original_algebraic = dict(model.algebraic)
        simulation = pybamm.EISSimulation(model)
        simulation._set_parameters()
        result = simulation.model_with_set_params
        assert result is not model
        assert model.algebraic == original_algebraic
        assert "Voltage variable [V]" not in model.variables

    def test_eis_instantiation(self):
        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        eis_sim = pybamm.EISSimulation(model)
        assert isinstance(eis_sim, pybamm.BaseSimulation)
        assert isinstance(eis_sim, pybamm.EISSimulation)
        assert eis_sim.solution is None

    def test_eis_not_simulation(self):
        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        eis_sim = pybamm.EISSimulation(model)
        assert not isinstance(eis_sim, pybamm.Simulation)

    def test_skip_surface_form_check(self):
        # default SPM lacks surface form: raises unless check is skipped
        model = pybamm.lithium_ion.SPM()
        with pytest.raises(ValueError, match="surface form"):
            pybamm.EISSimulation._validate_model_for_eis(model)
        pybamm.EISSimulation._validate_model_for_eis(
            model, skip_surface_form_check=True
        )


class TestEISSolution:
    """Tests for the EISSolution class."""

    def test_eis_solution_construction(self):
        freqs = np.logspace(-2, 2, 10)
        z = np.random.randn(10) + 1j * np.random.randn(10)
        sol = pybamm.EISSolution(freqs, z)

        np.testing.assert_array_equal(sol.frequencies, freqs)
        np.testing.assert_array_equal(sol.impedance, z)
        assert sol.impedance.dtype == complex

    def test_eis_solution_isinstance(self):
        sol = pybamm.EISSolution(np.array([1.0]), np.array([1 + 1j]))
        assert isinstance(sol, pybamm.SolutionBase)
        assert isinstance(sol, pybamm.EISSolution)
        assert not isinstance(sol, pybamm.Solution)

    def test_time_series_solution_isinstance(self):
        t = np.linspace(0, 1)
        y = np.tile(t, (20, 1))
        sol = pybamm.Solution(t, y, pybamm.BaseModel(), {})
        assert isinstance(sol, pybamm.SolutionBase)
        assert isinstance(sol, pybamm.Solution)
        assert not isinstance(sol, pybamm.EISSolution)

    def test_eis_solution_timing(self):
        sol = pybamm.EISSolution(np.array([1.0]), np.array([1 + 1j]))
        sol.set_up_time = 0.5
        sol.solve_time = 1.5
        assert sol.total_time == 2.0

    def test_eis_solution_get_data_dict(self):
        freqs = np.array([1.0, 10.0, 100.0])
        z = np.array([1 + 0.5j, 2 + 1j, 3 + 1.5j])
        sol = pybamm.EISSolution(freqs, z)
        data = sol.get_data_dict()

        np.testing.assert_array_equal(data["Frequency [Hz]"], freqs)
        np.testing.assert_array_equal(data["Z_re [Ohm]"], z.real)
        np.testing.assert_array_equal(data["Z_im [Ohm]"], z.imag)

    def test_eis_solution_save_data_csv(self, tmp_path):
        freqs = np.array([1.0, 10.0])
        z = np.array([1 + 0.5j, 2 + 1j])
        sol = pybamm.EISSolution(freqs, z)
        filepath = tmp_path / "eis_data.csv"
        sol.save_data(str(filepath), to_format="csv")
        assert filepath.exists()

    def test_eis_solution_save_data_json(self, tmp_path):
        import json

        freqs = np.array([1.0, 10.0])
        z = np.array([1 + 0.5j, 2 + 1j])
        sol = pybamm.EISSolution(freqs, z)
        filepath = tmp_path / "eis_data.json"
        sol.save_data(str(filepath), to_format="json")
        assert filepath.exists()
        with open(filepath) as f:
            data = json.load(f)
        assert "Frequency [Hz]" in data

    def test_eis_solution_save_pickle(self, tmp_path):
        freqs = np.array([1.0, 10.0])
        z = np.array([1 + 0.5j, 2 + 1j])
        sol = pybamm.EISSolution(freqs, z)
        filepath = tmp_path / "eis_sol.pkl"
        sol.save(str(filepath))
        assert filepath.exists()
        loaded = pybamm.load(str(filepath))
        np.testing.assert_array_equal(loaded.impedance, z)

    def test_eis_solution_pickled_before_slots_loads(self):
        freqs = np.array([1.0, 10.0])
        z = np.array([1 + 0.5j, 2 + 1j])
        data = pybamm.EISSolution(freqs, z).data
        # A solution pickled before solutions had slots holds one dict
        state = {"_data": data, "set_up_time": 0.5, "solve_time": 1.5}

        class PreSlotsPickle:
            def __reduce__(self):
                return object.__new__, (pybamm.EISSolution,), state

        loaded = pickle.loads(pickle.dumps(PreSlotsPickle()))
        np.testing.assert_array_equal(loaded.impedance, z)
        np.testing.assert_array_equal(loaded.frequencies, freqs)
        assert loaded.data.keys() == data.keys()
        assert loaded.total_time == pytest.approx(2.0)

    def test_eis_solution_save_data_invalid_format(self, tmp_path):
        sol = pybamm.EISSolution(np.array([1.0]), np.array([1 + 1j]))
        with pytest.raises(ValueError, match="Unrecognised format"):
            sol.save_data(str(tmp_path / "bad.xyz"), to_format="xyz")

    def test_eis_solution_getitem(self):
        freqs = np.array([1.0, 10.0, 100.0])
        z = np.array([1 + 0.5j, 2 + 1j, 3 + 1.5j])
        sol = pybamm.EISSolution(freqs, z)

        np.testing.assert_array_equal(sol["Frequency [Hz]"], freqs)
        np.testing.assert_array_equal(sol["Impedance [Ohm]"], z)
        np.testing.assert_array_equal(sol["Z_re [Ohm]"], z.real)
        np.testing.assert_array_equal(sol["Z_im [Ohm]"], z.imag)

    def test_eis_solution_data_property(self):
        freqs = np.array([1.0, 10.0])
        z = np.array([1 + 0.5j, 2 + 1j])
        sol = pybamm.EISSolution(freqs, z)
        data = sol.data
        assert "Frequency [Hz]" in data
        assert "Impedance [Ohm]" in data
        assert "Z_re [Ohm]" in data
        assert "Z_im [Ohm]" in data


class TestEISSimulationSolve:
    """Tests for EIS frequency-domain solving."""

    def test_solve_with_reordered_and_extra_inputs(self):
        model = pybamm.lithium_ion.SPM({"surface form": "differential"})
        values = {
            "Negative electrode double-layer capacity [F.m-2]": 0.1,
            "Positive electrode double-layer capacity [F.m-2]": 0.4,
        }
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.update(values)
        frequencies = np.logspace(-2, 2, 5)
        reference = (
            pybamm.EISSimulation(model, parameter_values=parameter_values)
            .solve(frequencies)
            .impedance
        )
        parameter_values.update({name: "[input]" for name in values})
        simulation = pybamm.EISSimulation(model, parameter_values=parameter_values)
        reordered = dict(reversed(list(values.items())))
        # an inputs dict shared across simulations can hold keys this model does not use
        with_unused = {"Unused input": 1.0, **values}
        for inputs in (values, reordered, with_unused):
            result = simulation.solve(frequencies, inputs=inputs)
            np.testing.assert_allclose(
                result.impedance, reference, rtol=1e-10, atol=1e-12
            )

    def test_solve_without_input_only_used_in_output_variable(self):
        frequencies = np.logspace(-2, 2, 5)
        model = pybamm.lithium_ion.SPM({"surface form": "differential"})
        reference = pybamm.EISSimulation(model).solve(frequencies).impedance
        model = pybamm.lithium_ion.SPM({"surface form": "differential"})
        model.variables["Step capacity [A.h]"] = model.variables[
            "Discharge capacity [A.h]"
        ] - pybamm.InputParameter("Start capacity [A.h]")
        result = pybamm.EISSimulation(model).solve(frequencies)
        np.testing.assert_allclose(result.impedance, reference, rtol=1e-10, atol=1e-12)

    def test_output_only_inputs_do_not_shift_used_inputs(self):
        frequencies = np.logspace(-2, 2, 5)
        capacity = "Negative electrode double-layer capacity [F.m-2]"
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.update({capacity: 0.2})
        model = pybamm.lithium_ion.SPM({"surface form": "differential"})
        reference = (
            pybamm.EISSimulation(model, parameter_values=parameter_values)
            .solve(frequencies)
            .impedance
        )
        parameter_values.update({capacity: "[input]"})
        model = pybamm.lithium_ion.SPM({"surface form": "differential"})
        # vector inputs named to sort either side of the capacity
        for name in ("A diagnostic", "Z diagnostic"):
            model.variables[name] = pybamm.InputParameter(name, expected_size=2)
        model.variables["Sample"] = pybamm.InputParameter("Sample (0)")
        simulation = pybamm.EISSimulation(model, parameter_values=parameter_values)
        for inputs in (
            {capacity: 0.2, "A diagnostic": np.array([1.0, 2.0])},
            {capacity: 0.2, "Z diagnostic": np.array([4.0, 5.0])},
            {capacity: 0.2, "Sample": [1.0]},
            pybamm.ParameterValues({capacity: 0.2, "Sample (0)": 1.0}),
            {capacity: 0.2},
        ):
            result = simulation.solve(frequencies, inputs=inputs)
            np.testing.assert_allclose(
                result.impedance, reference, rtol=1e-10, atol=1e-12
            )
        with pytest.raises(pybamm.SolverError, match=r"No value provided for input"):
            simulation.solve(frequencies)
        with pytest.raises(pybamm.SolverError, match=r"No value provided for input"):
            simulation.solve(frequencies, inputs={capacity: None})

    @staticmethod
    def _scale_initial_concentration(model, factor):
        variable = model.variables[
            "X-averaged negative particle concentration [mol.m-3]"
        ]
        model.initial_conditions[variable] = factor * model.initial_conditions[variable]

    @staticmethod
    def _add_event(model, cut_off):
        voltage = model.variables["Voltage [V]"]
        model.events.append(pybamm.Event("Extra cut-off", voltage - cut_off))

    @staticmethod
    def _add_voltage_resistance(model, resistance):
        model.variables["Voltage [V]"] = (
            model.variables["Voltage [V]"] - resistance * model.variables["Current [A]"]
        )

    @pytest.mark.parametrize(
        ("add_symbol", "value"),
        [
            (_scale_initial_concentration, 0.9),
            (_add_event, 2.0),
            (_add_voltage_resistance, 0.05),
        ],
        ids=["initial-condition", "event", "voltage"],
    )
    def test_solve_with_input_outside_rhs_and_algebraic(self, add_symbol, value):
        frequencies = np.logspace(-2, 2, 5)
        model = pybamm.lithium_ion.SPM({"surface form": "differential"})
        add_symbol(model, pybamm.Scalar(value))
        reference = pybamm.EISSimulation(model).solve(frequencies).impedance
        model = pybamm.lithium_ion.SPM({"surface form": "differential"})
        add_symbol(model, pybamm.InputParameter("Extra input"))
        simulation = pybamm.EISSimulation(model)
        with pytest.raises(pybamm.SolverError, match=r"No value provided for input"):
            simulation.solve(frequencies)
        result = simulation.solve(frequencies, inputs={"Extra input": value})
        np.testing.assert_allclose(result.impedance, reference, rtol=1e-10, atol=1e-12)

    def test_impedance_is_independent_of_algebraic_state_order(self):
        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        frequencies = np.logspace(-2, 4, 12)
        reference = pybamm.EISSimulation(model).solve(frequencies).impedance
        simulation = pybamm.EISSimulation(model)
        simulation._set_parameters()
        simulation._model.algebraic = dict(
            reversed(list(simulation._model.algebraic.items()))
        )
        extra = pybamm.Variable("unrelated algebraic state")
        simulation._model.algebraic[extra] = extra
        simulation._model.initial_conditions[extra] = 0
        result = simulation.solve(frequencies)
        np.testing.assert_allclose(result.impedance, reference, rtol=1e-10, atol=1e-12)

    def test_solve_direct(self):
        model = pybamm.lithium_ion.SPM(
            options={"surface form": "differential"}, name="SPM"
        )
        eis_sim = pybamm.EISSimulation(model)
        frequencies = np.logspace(-2, 2, 10)
        result = eis_sim.solve(frequencies)

        assert isinstance(result, pybamm.EISSolution)
        assert isinstance(result, pybamm.SolutionBase)
        assert result.impedance.shape == (10,)
        assert result.frequencies.shape == (10,)
        assert np.iscomplexobj(result.impedance)
        assert eis_sim.solution is not None
        assert eis_sim.solve_time is not None

    def test_solve_with_inputs(self):
        model = pybamm.lithium_ion.DFN(
            options={"working electrode": "positive", "surface form": "differential"}
        )
        parameter_values = pybamm.ParameterValues("OKane2022_graphite_SiOx_halfcell")
        parameter_values.update(
            {
                "Positive electrode double-layer capacity [F.m-2]": pybamm.InputParameter(
                    "C_dl"
                ),
            },
        )
        eis_sim = pybamm.EISSimulation(model, parameter_values=parameter_values)
        frequencies = np.logspace(-2, 2, 10)
        result = eis_sim.solve(frequencies, inputs={"C_dl": 0.1})
        assert result.impedance.shape == (10,)

    def test_solve_with_initial_soc(self):
        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        parameter_values = pybamm.ParameterValues("Chen2020")
        eis_sim = pybamm.EISSimulation(model, parameter_values=parameter_values)
        frequencies = np.logspace(-2, 2, 10)

        z_05 = eis_sim.solve(frequencies, initial_soc=0.5)
        z_09 = eis_sim.solve(frequencies, initial_soc=0.9)

        assert z_05.impedance.shape == (10,)
        assert not np.allclose(z_05.impedance, z_09.impedance)

    def test_initial_soc_via_build_matches_solve(self):
        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        parameter_values = pybamm.ParameterValues("Chen2020")
        frequencies = np.logspace(-2, 2, 10)

        eis_sim1 = pybamm.EISSimulation(model, parameter_values=parameter_values)
        eis_sim1.build(initial_soc=0.5)
        z1 = eis_sim1.solve(frequencies)

        eis_sim2 = pybamm.EISSimulation(model, parameter_values=parameter_values)
        z2 = eis_sim2.solve(frequencies, initial_soc=0.5)

        np.testing.assert_allclose(z1.impedance, z2.impedance)

    def test_initial_soc_voltage_string(self):
        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        parameter_values = pybamm.ParameterValues("Chen2020")
        eis_sim = pybamm.EISSimulation(model, parameter_values=parameter_values)
        frequencies = np.logspace(-2, 2, 10)

        result = eis_sim.solve(frequencies, initial_soc="3.8 V")
        assert result.impedance.shape == (10,)

    def test_initial_soc_forwards_inputs(self):
        """``solve(initial_soc=..., inputs=...)`` must forward ``inputs`` to
        ``build``. Without it, the ``set_initial_state`` path evaluates
        symbols (e.g. ``Q_init`` on the half-cell) without inputs and raises
        ``"symbol must evaluate to a constant scalar or array"`` whenever a
        parameter value is a symbolic expression that references an
        :class:`InputParameter`.
        """
        model = pybamm.lithium_ion.SPM(
            options={
                "working electrode": "positive",
                "surface form": "differential",
            }
        )
        parameter_values = pybamm.ParameterValues("OKane2022_graphite_SiOx_halfcell")
        # Active material volume fraction depends on an InputParameter, so
        # ``Q_init`` (which depends on it) is non-constant and must be
        # evaluated with the corresponding input supplied.
        eps = parameter_values["Positive electrode porosity"]
        parameter_values.update(
            {
                "Positive electrode active material volume fraction": (
                    (1 - eps) * pybamm.InputParameter("vf_solid")
                ),
            },
        )
        eis_sim = pybamm.EISSimulation(model, parameter_values=parameter_values)
        frequencies = np.logspace(-2, 2, 5)

        # Both numeric SOC and voltage-string SOC paths must work.
        z_soc = eis_sim.solve(frequencies, inputs={"vf_solid": 0.94}, initial_soc=0.5)
        assert z_soc.impedance.shape == (5,)

        z_v = eis_sim.solve(frequencies, inputs={"vf_solid": 0.94}, initial_soc="0.5 V")
        assert z_v.impedance.shape == (5,)

    def test_eis_rust_backend_matches_casadi(self):
        def impedance(fmt):
            model = pybamm.lithium_ion.SPM(
                options={"surface form": "differential"}, name="SPM"
            )
            model.convert_to_format = fmt
            eis_sim = pybamm.EISSimulation(model)
            frequencies = np.logspace(-2, 2, 10)
            return eis_sim.solve(frequencies).impedance

        np.testing.assert_allclose(impedance("rust"), impedance("casadi"), rtol=1e-6)

    def test_eis_inputs_match_across_backends_and_orders(self):
        frequencies = np.logspace(-2, 2, 10)
        inputs = {"R_contact": 0.01, "C_dl_n": 0.3}
        reordered = dict(reversed(inputs.items()))

        def impedances(fmt):
            model = pybamm.lithium_ion.SPM(
                options={"surface form": "differential", "contact resistance": "true"},
                name="SPM",
            )
            model.convert_to_format = fmt
            parameter_values = model.default_parameter_values
            parameter_values.update(
                {
                    "Contact resistance [Ohm]": pybamm.InputParameter("R_contact"),
                    "Negative electrode double-layer capacity [F.m-2]": (
                        pybamm.InputParameter("C_dl_n")
                    ),
                }
            )
            eis_sim = pybamm.EISSimulation(model, parameter_values=parameter_values)
            return [
                eis_sim.solve(frequencies, inputs=given).impedance
                for given in (inputs, reordered)
            ]

        casadi_z, casadi_z_reordered = impedances("casadi")
        rust_z, rust_z_reordered = impedances("rust")
        # Stacking follows the model's input order, not the caller's dict order
        np.testing.assert_allclose(casadi_z_reordered, casadi_z, rtol=1e-12)
        np.testing.assert_allclose(rust_z_reordered, rust_z, rtol=1e-12)
        np.testing.assert_allclose(rust_z, casadi_z, rtol=1e-6)

    def test_high_freq_intercept_matches_contact_resistance(self):
        model = pybamm.lithium_ion.SPM(
            options={"surface form": "differential", "contact resistance": "true"}
        )
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.update({"Contact resistance [Ohm]": 1.0})

        eis_sim = pybamm.EISSimulation(model, parameter_values=parameter_values)
        frequencies = np.logspace(-4, 4, 30)
        result = eis_sim.solve(frequencies)

        high_freq_z = result.impedance[-1]
        assert high_freq_z.real == pytest.approx(1.0, abs=1e-3)
        assert abs(high_freq_z.imag) < 1e-3


class TestNyquistPlot:
    """Tests for Nyquist plotting."""

    def test_nyquist_plot_returns_fig_and_axes(self):
        import matplotlib

        matplotlib.use("Agg")

        data = np.array([1 + 0.5j, 2 + 1j, 3 + 1.5j])
        fig, ax = pybamm.nyquist_plot(data)
        assert fig is not None
        assert ax is not None

    def test_nyquist_plot_with_existing_axes(self):
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        _, ax = plt.subplots()
        data = np.array([1 + 0.5j, 2 + 1j, 3 + 1.5j])
        fig, returned_ax = pybamm.nyquist_plot(data, ax=ax)
        assert fig is None
        assert returned_ax is ax
        plt.close("all")

    def test_eis_nyquist_plot(self):
        import matplotlib

        matplotlib.use("Agg")

        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        eis_sim = pybamm.EISSimulation(model)
        eis_sim.solve(np.logspace(-2, 2, 5))
        fig, ax = eis_sim.nyquist_plot()
        assert fig is not None
        assert ax is not None

    def test_nyquist_plot_before_solve_raises(self):
        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        eis_sim = pybamm.EISSimulation(model)
        with pytest.raises(ValueError, match="has not been solved"):
            eis_sim.nyquist_plot()

    def test_nyquist_plot_overlay_rescales_axes(self):
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        _, ax = plt.subplots()
        pybamm.nyquist_plot(np.array([1 + 1j, 2 + 2j]), ax=ax)
        pybamm.nyquist_plot(np.array([10 + 5j, 20 + 10j]), ax=ax)
        assert ax.get_xlim()[1] >= 20
        assert ax.get_xlim() == ax.get_ylim()
        plt.close("all")


class TestBodePlot:
    """Tests for Bode and combined EIS plotting."""

    def test_bode_plot_data(self):
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        frequencies = np.array([1.0, 10.0])
        impedance = np.array([1 - 1j, 2 + 0j])
        fig, (ax_magnitude, ax_phase) = pybamm.bode_plot(frequencies, impedance)
        assert fig is not None
        np.testing.assert_allclose(ax_magnitude.lines[0].get_ydata(), [np.sqrt(2), 2.0])
        np.testing.assert_allclose(ax_phase.lines[0].get_ydata(), [45.0, 0.0])
        assert ax_magnitude.get_xscale() == "log"
        assert ax_magnitude.get_yscale() == "log"
        plt.close("all")

    def test_bode_plot_with_existing_axes(self):
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        _, axes = plt.subplots(2, 1)
        fig, returned_axes = pybamm.bode_plot([1.0], [1 - 1j], ax=axes)
        assert fig is None
        assert returned_axes == tuple(axes)
        plt.close("all")

    def test_eis_simulation_plot(self):
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        eis_sim = pybamm.EISSimulation(model)
        eis_sim.solve(np.logspace(-2, 2, 5))
        _, axes = eis_sim.plot(show_plot=False)
        assert len(axes) == 3
        _, (ax_magnitude, _) = eis_sim.bode_plot(show_plot=False)
        assert len(ax_magnitude.lines) == 1
        plt.close("all")

    def test_eis_plot_overlays_labelled_spectra(self):
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        frequencies = [1.0, 10.0]
        solutions = [
            pybamm.EISSolution(frequencies, [1 - 1j, 2 - 0.5j]),
            pybamm.EISSolution(frequencies, [3 - 2j, 4 - 1j]),
        ]
        _, (ax_nyquist, ax_magnitude, ax_phase) = pybamm.eis_plot(
            solutions, labels=["a", "b"], show_plot=False
        )
        for ax in (ax_nyquist, ax_magnitude, ax_phase):
            assert len(ax.lines) == 2
        assert [t.get_text() for t in ax_nyquist.get_legend().get_texts()] == [
            "a",
            "b",
        ]
        plt.close("all")

    def test_eis_plot_errors(self):
        import matplotlib.pyplot as plt

        plt.close("all")
        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        eis_sim = pybamm.EISSimulation(model)
        with pytest.raises(ValueError, match="has not been solved"):
            eis_sim.plot()
        with pytest.raises(ValueError, match="has not been solved"):
            pybamm.eis_plot(eis_sim, show_plot=False)
        solution = pybamm.EISSolution([1.0], [1 - 1j])
        with pytest.raises(ValueError, match="same length"):
            pybamm.eis_plot([solution], labels=["a", "b"], show_plot=False)
        assert not plt.get_fignums()


class TestReplaceOnModels:
    """Symbol replacement through :func:`pybamm.replace`."""

    def test_symbol_replacements(self):
        a = pybamm.Parameter("a")
        b = pybamm.Parameter("b")
        c = pybamm.Parameter("c")
        d = pybamm.Parameter("d")
        mapping = {a: b, c: d}

        for symbol_in, symbol_out in [
            (a, b),
            (a + a, b + b),
            (2 * pybamm.sin(a), 2 * pybamm.sin(b)),
            (3 * b, 3 * b),
            (a + c, b + d),
        ]:
            assert pybamm.replace(symbol_in, mapping) == symbol_out

    def test_concatenation_replacement(self):
        var1 = pybamm.Variable("var 1", domain="dom 1")
        var2 = pybamm.Variable("var 2", domain="dom 2")
        var3 = pybamm.Variable("var 3", domain="dom 1")
        conc = pybamm.concatenation(var1, var2)

        result = pybamm.replace(conc, {var1: var3})
        assert result == pybamm.concatenation(var3, var2)

    def test_process_model(self):
        model = pybamm.BaseModel()
        a = pybamm.Parameter("a")
        b = pybamm.Parameter("b")
        c = pybamm.Parameter("c")
        d = pybamm.Parameter("d")
        var1 = pybamm.Variable("var1", domain="test")
        var2 = pybamm.Variable("var2", domain="test")
        model.rhs = {var1: a * pybamm.grad(var1)}
        model.algebraic = {var2: c * var2}
        model.initial_conditions = {var1: b, var2: d}
        model.boundary_conditions = {
            var1: {"left": (c, "Dirichlet"), "right": (d, "Neumann")}
        }
        model.variables = {
            "var1": var1,
            "var2": var2,
            "grad_var1": pybamm.grad(var1),
            "d_var1": d * var1,
        }

        model = pybamm.ParameterValues({"a": 4, "b": 2, "c": 3, "d": 42}).process_model(
            model, inplace=False
        )

        var1 = model.variables["var1"]
        assert isinstance(model.rhs[var1], pybamm.Multiplication)
        assert model.rhs[var1].children[0].value == 4

        var2 = model.variables["var2"]
        assert isinstance(model.algebraic[var2], pybamm.Multiplication)
        assert model.algebraic[var2].children[0].value == 3

        assert isinstance(model.initial_conditions[var1], pybamm.Scalar)
        assert model.initial_conditions[var1].value == 2

        bc_value = next(iter(model.boundary_conditions.values()))
        assert bc_value["left"][0].value == 3
        assert bc_value["right"][0].value == 42


class TestThreeElectrodeEIS:
    """Tests for per-electrode impedance via an inserted reference electrode."""

    @staticmethod
    def _three_electrode_model(options=None):
        model = pybamm.lithium_ion.SPM(
            options={"surface form": "differential", **(options or {})}
        )
        model.insert_reference_electrode()
        return model

    def test_no_reference_electrode_gives_only_cell_impedance(self):
        model = pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        solution = pybamm.EISSimulation(model).solve(np.logspace(-2, 2, 5))

        assert "Positive electrode impedance [Ohm]" not in solution._data
        assert "Negative electrode impedance [Ohm]" not in solution._data

    @pytest.mark.parametrize(
        "model_class, rtol",
        [
            (pybamm.lithium_ion.SPM, 1e-10),
            (pybamm.lithium_ion.SPMe, 1e-5),
            (pybamm.lithium_ion.DFN, 1e-10),
        ],
    )
    def test_impedances_sum_to_cell_impedance(self, model_class, rtol):
        model = model_class(options={"surface form": "differential"})
        model.insert_reference_electrode()
        solution = pybamm.EISSimulation(model).solve(np.logspace(-2, 2, 5))

        z_pos = solution["Positive electrode impedance [Ohm]"]
        z_neg = solution["Negative electrode impedance [Ohm]"]

        # SPMe's explicit potential expressions make the split approximate, so the
        # tolerance is looser than the exact split SPM and DFN give.
        np.testing.assert_allclose(z_pos + z_neg, solution.impedance, rtol=rtol)

    def test_cell_impedance_matches_two_electrode_simulation(self):
        frequencies = np.logspace(-2, 2, 5)
        two_electrode = pybamm.EISSimulation(
            pybamm.lithium_ion.SPM(options={"surface form": "differential"})
        ).solve(frequencies)
        three_electrode = pybamm.EISSimulation(self._three_electrode_model()).solve(
            frequencies
        )

        np.testing.assert_allclose(
            three_electrode.impedance, two_electrode.impedance, rtol=1e-8
        )

    def test_reference_position_changes_split_not_cell(self):
        # DFN, not SPM: SPM has no electrolyte potential gradient, so the reference
        # position cannot change where the cell impedance is split.
        frequencies = np.logspace(-2, 2, 5)
        solutions = []
        for fraction in (0.25, 0.75):
            model = pybamm.lithium_ion.DFN(options={"surface form": "differential"})
            model.insert_reference_electrode(
                position=model.param.n.L + fraction * model.param.s.L
            )
            solutions.append(pybamm.EISSimulation(model).solve(frequencies))

        np.testing.assert_allclose(
            solutions[0].impedance,
            solutions[1].impedance,
            rtol=1e-8,
        )
        assert not np.allclose(
            solutions[0]["Positive electrode impedance [Ohm]"],
            solutions[1]["Positive electrode impedance [Ohm]"],
        )

    def test_half_cell_gives_only_positive_component(self):
        model = self._three_electrode_model({"working electrode": "positive"})
        solution = pybamm.EISSimulation(model).solve(np.logspace(-2, 2, 5))

        assert "Positive electrode impedance [Ohm]" in solution._data
        assert "Negative electrode impedance [Ohm]" not in solution._data

    def test_nyquist_plot_labels_each_component(self):
        import matplotlib

        matplotlib.use("Agg")

        solution = pybamm.EISSimulation(self._three_electrode_model()).solve(
            np.logspace(-2, 2, 5)
        )
        _, ax = solution.nyquist_plot(show_plot=False)

        assert [line.get_label() for line in ax.get_lines()] == [
            "Cell",
            "Positive electrode",
            "Negative electrode",
        ]

    def test_nyquist_plot_labels_half_cell_components(self):
        import matplotlib

        matplotlib.use("Agg")

        model = self._three_electrode_model({"working electrode": "positive"})
        solution = pybamm.EISSimulation(model).solve(np.logspace(-2, 2, 5))
        _, ax = solution.nyquist_plot(show_plot=False)

        assert [line.get_label() for line in ax.get_lines()] == [
            "Cell",
            "Positive electrode",
        ]


class TestImpedanceModelHierarchy:
    @staticmethod
    def _impedance(model_class, frequencies):
        model = model_class(options={"surface form": "differential"})
        simulation = pybamm.EISSimulation(
            model, parameter_values=pybamm.ParameterValues("Chen2020")
        )
        return np.asarray(simulation.solve(frequencies).impedance)

    def test_spme_matches_dfn_below_10_hz(self):
        frequencies = np.logspace(-4, 1, 11)
        dfn = self._impedance(pybamm.lithium_ion.DFN, frequencies)
        spme = self._impedance(pybamm.lithium_ion.SPMe, frequencies)

        # Measured error is 0.3%; the SPMe is only a first-order DFN reduction
        np.testing.assert_allclose(spme, dfn, rtol=1e-2)

    def test_spm_has_lower_resistance_than_dfn(self):
        frequencies = np.logspace(-4, 1, 11)
        dfn = self._impedance(pybamm.lithium_ion.DFN, frequencies)
        spm = self._impedance(pybamm.lithium_ion.SPM, frequencies)

        # The SPM omits the electrolyte and solid ohmic and diffusion losses
        assert np.all(spm.real < dfn.real)
