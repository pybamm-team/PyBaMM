#
# Tests for the lithium-ion DFN model
#
import numpy as np
import pytest

import pybamm
import tests
from tests import BaseIntegrationTestLithiumIon


class TestDFN(BaseIntegrationTestLithiumIon):
    @pytest.fixture(autouse=True)
    def setup(self):
        self.model = pybamm.lithium_ion.DFN

    def test_particle_distribution_in_x(self):
        model = pybamm.lithium_ion.DFN()
        param = model.default_parameter_values
        L_n = model.param.n.L
        L_p = model.param.p.L
        L = model.param.L_x

        def negative_radius(x):
            return (1 + x / L_n) * 1e-5

        def positive_radius(x):
            return (1 + (x - L_p) / (L - L_p)) * 1e-5

        param["Negative particle radius [m]"] = negative_radius
        param["Positive particle radius [m]"] = positive_radius
        # Only get 3dp of accuracy in some tests at 1C with particle distribution
        # TODO: investigate if there is a bug or some way to improve the
        # implementation
        param["Current function [A]"] = 0.5 * param["Nominal cell capacity [A.h]"]
        self.run_basic_processing_test({}, parameter_values=param)

    def test_lithium_conserved_with_graded_active_material(self):
        model = pybamm.lithium_ion.DFN()
        param = pybamm.ParameterValues("Chen2020")
        L_n = param["Negative electrode thickness [m]"]
        param["Negative electrode active material volume fraction"] = lambda x, y, z: (
            0.60 + 0.15 * x / L_n
        )
        sim = pybamm.Simulation(model, parameter_values=param)
        sol = sim.solve([0, 3600])
        # nothing consumes lithium, so LLI must stay at zero
        np.testing.assert_allclose(sol["LLI [%]"](sol.t), 0, atol=1e-8)

    def test_experiment_continues_with_graded_active_material(self):
        param = pybamm.ParameterValues("OKane2022")
        L_n = param["Negative electrode thickness [m]"]
        param["Negative electrode active material volume fraction"] = lambda x, y, z: (
            0.60 + 0.15 * x / L_n
        )
        options = {"SEI": "solvent-diffusion limited"}
        steps = ["Discharge at 1C for 5 minutes", "Rest for 5 minutes"]

        def solve(experiment_steps, starting_solution=None):
            sim = pybamm.Simulation(
                pybamm.lithium_ion.DFN(options),
                parameter_values=param,
                experiment=pybamm.Experiment(experiment_steps),
            )
            return sim.solve(starting_solution=starting_solution)

        full = solve(steps * 2)
        continued = solve(steps, starting_solution=solve(steps))
        for name in ["Voltage [V]", "Negative SEI thickness [m]"]:
            np.testing.assert_allclose(
                continued[name](continued.t[-1]), full[name](full.t[-1]), rtol=1e-6
            )

    def test_quartic_profile_particle_stoichiometry_bounded(self):
        model = pybamm.lithium_ion.DFN({"particle": "quartic profile"})
        param = pybamm.ParameterValues("Chen2020")
        param["Current function [A]"] = -1
        sim = pybamm.Simulation(model, parameter_values=param)
        sol = sim.solve([0, 60], initial_soc=0.5)
        t = np.linspace(0, 60, 7)
        for domain in ["negative", "positive"]:
            stoichiometry = sol[f"{domain.capitalize()} particle stoichiometry"](
                t=t,
                x=sim.mesh[f"{domain} electrode"].nodes,
                r=sim.mesh[f"{domain} particle"].nodes,
            )
            assert np.all((stoichiometry >= 0) & (stoichiometry <= 1))

    def test_cycling_extreme_conditions(self):
        # test cycling with difficult conditions: full discharge and very low
        # current cutoff. This exercises the regularised expressions (RegPower,
        # Arcsinh2) and OCP asymptotes at extreme stoichiometries.
        model = pybamm.lithium_ion.DFN()
        param = pybamm.ParameterValues("Chen2020")
        experiment = pybamm.Experiment(
            [
                "Discharge at 1C for 100 hours or until 2.5 V",
                "Rest for 1 hour",
                # extreme C-rate charge and low C-rate cutoff
                "Hold at 4.2 V until C/10000",
                "Rest for 1 hour",
            ]
            * 2
        )
        sim = pybamm.Simulation(
            model,
            experiment=experiment,
            parameter_values=param,
        )
        sol = sim.solve()

        assert sol.termination == "final time"

    def test_time_dependent_ambient_temperature_with_nonlinear_electrolyte_parameters(
        self,
    ):
        times = np.arange(0, 1810, 10)
        final_time = times[-1]
        ambient_temperature = pybamm.Interpolant(
            times, 298.15 + 20 * times / final_time, pybamm.t
        )

        def cation_transference_number(c_e, T):
            return 0.25 + 1e-10 * c_e * T

        def thermodynamic_factor(c_e, T):
            return 1 + 1e-10 * c_e * T

        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.update(
            {
                "Ambient temperature [K]": ambient_temperature,
                "Cation transference number": cation_transference_number,
                "Initial temperature [K]": 298.15,
                "Thermodynamic factor": thermodynamic_factor,
            }
        )

        # outputs that a mutated broadcast child corrupted; they are only built
        # when every output is processed, which Simulation defers
        affected = [
            "X-averaged concentration overpotential [V]",
            "X-averaged electrolyte ohmic losses [V]",
        ]

        def process_all_outputs(affected_first):
            model = pybamm.lithium_ion.DFN()
            rest = [name for name in model.variables if name not in affected]
            order = affected + rest if affected_first else rest + affected
            model.variables = pybamm.FuzzyDict(
                {name: model.variables[name] for name in order}
            )
            parameter_values.process_model(model)
            geometry = model.default_geometry
            parameter_values.process_geometry(geometry)
            mesh = pybamm.Mesh(
                geometry, model.default_submesh_types, model.default_var_pts
            )
            disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
            disc.process_model(model)
            return model

        # discretisation must not depend on the order outputs are processed in
        discretised = [
            process_all_outputs(first).get_processed_variables_dict()
            for first in (True, False)
        ]
        for name in affected:
            first, last = discretised[0][name], discretised[1][name]
            assert first.shape_for_testing == (1, 1)
            assert first.id == last.id

        simulation = pybamm.Simulation(
            pybamm.lithium_ion.DFN(),
            experiment=pybamm.Experiment([f"Discharge at 1C for {final_time} s"]),
            parameter_values=parameter_values,
        )

        solution = simulation.solve()

        assert np.isfinite(solution["Voltage [V]"](final_time)).all()
        for name in affected:
            assert np.isfinite(solution[name](final_time)).all()
        np.testing.assert_allclose(
            solution["Ambient temperature [K]"]([0, final_time]),
            [298.15, 318.15],
            rtol=1e-10,
            atol=1e-10,
        )

    @pytest.mark.parametrize("resistance", ["average", "distributed"])
    def test_disabled_sei_film_drop_keeps_current_collector(self, resistance):
        model = pybamm.lithium_ion.DFN(
            {
                "current collector": "potential pair",
                "dimensionality": 1,
                "SEI": ("constant", "none"),
                "SEI film resistance": resistance,
            }
        )
        solution = pybamm.Simulation(
            model, parameter_values=pybamm.ParameterValues("Marquis2019")
        ).solve([0, 60])
        name = "X-averaged positive electrode SEI film overpotential [V]"
        assert solution[name](60, z=0.05) == pytest.approx(0)


class TestDFNWithSizeDistribution:
    @pytest.fixture(autouse=True)
    def setup(self):
        params = pybamm.ParameterValues("Marquis2019")
        self.params = pybamm.get_size_distribution_parameters(params)

        self.var_pts = {
            "x_n": 5,
            "x_s": 5,
            "x_p": 5,
            "r_n": 5,
            "r_p": 5,
            "R_n": 3,
            "R_p": 3,
            "y": 5,
            "z": 5,
            "R_n_prim": 3,
            "R_n_sec": 3,
            "R_p_prim": 3,
            "R_p_sec": 3,
            "r_n_prim": 5,
            "r_n_sec": 5,
            "r_p_prim": 5,
            "r_p_sec": 5,
        }

    def test_basic_processing(self):
        options = {"particle size": "distribution"}
        model = pybamm.lithium_ion.DFN(options)
        modeltest = tests.StandardModelTest(
            model, parameter_values=self.params, var_pts=self.var_pts
        )
        modeltest.test_all()

    def test_average_sei_film_drop_across_particle_sizes(self):
        model = pybamm.lithium_ion.DFN(
            {
                "particle size": "distribution",
                "SEI": ("constant", "none"),
                "SEI film resistance": "average",
            }
        )
        solution = pybamm.Simulation(
            model, parameter_values=self.params, var_pts=self.var_pts
        ).solve([0, 60])

        prefix = "X-averaged negative electrode "
        delta_phi = solution[prefix + "surface potential difference [V]"](60)
        ocp = solution[prefix + "open-circuit potential distribution [V]"](60)
        eta = solution[prefix + "reaction overpotential distribution [V]"](60)
        current = solution[prefix + "total interfacial current density [A.m-2]"](60)
        thickness = solution["X-averaged negative SEI thickness [m]"](60)
        film_drop = current * thickness * self.params["SEI resistivity [Ohm.m]"]
        np.testing.assert_allclose(
            eta, delta_phi - ocp - film_drop, rtol=1e-7, atol=1e-12
        )

    @pytest.mark.parametrize("resistance", ["average", "distributed"])
    @pytest.mark.parametrize("secondary_sei", ["constant", "none"])
    def test_disabled_sei_needs_no_resistivity(self, resistance, secondary_sei):
        model = pybamm.lithium_ion.DFN(
            {
                "particle phases": ("2", "1"),
                "particle size": "distribution",
                "SEI": (("constant", secondary_sei), "none"),
                "SEI film resistance": resistance,
            }
        )
        # Bonkile2024 supplies resistivity only for the two negative phases.
        params = pybamm.get_size_distribution_parameters(
            pybamm.ParameterValues("Bonkile2024"), composite="negative"
        )
        if secondary_sei == "none":
            del params["Secondary: SEI resistivity [Ohm.m]"]
        solution = pybamm.Simulation(
            model, parameter_values=params, var_pts=self.var_pts
        ).solve([0, 60])
        eta = solution["X-averaged positive electrode SEI film overpotential [V]"](60)
        assert eta == pytest.approx(0)
        if secondary_sei == "none":
            name = "X-averaged negative electrode secondary SEI film overpotential [V]"
            assert solution[name](60) == pytest.approx(0)

    @staticmethod
    def _composite_model_and_parameters():
        options = {
            "particle phases": ("2", "1"),
            "open-circuit potential": (("single", "current sigmoid"), "single"),
            "particle size": "distribution",
        }
        parameter_values = pybamm.ParameterValues("Chen2020_composite")
        name = "Negative electrode active material volume fraction"
        x = 0.1
        parameter_values.update(
            {f"Primary: {name}": (1 - x) * 0.75, f"Secondary: {name}": x * 0.75}
        )
        parameter_values = pybamm.get_size_distribution_parameters(
            parameter_values,
            composite="negative",
            R_min_n_prim=0.9,
            R_min_n_sec=0.9,
            R_max_n_prim=1.1,
            R_max_n_sec=1.1,
        )
        # self.run_basic_processing_test(options, parameter_values=parameter_values)
        return pybamm.lithium_ion.DFN(options), parameter_values

    def test_composite(self):
        model, parameter_values = self._composite_model_and_parameters()
        # Coarse particle and size meshes keep the model small, but electrolyte
        # conservation needs the default x mesh to stay within tolerance
        particle_pts = {
            key: value
            for key, value in self.var_pts.items()
            if key.startswith(("r_", "R_"))
        }
        modeltest = tests.StandardModelTest(
            model,
            parameter_values=parameter_values,
            var_pts={**model.default_var_pts, **particle_pts},
        )
        modeltest.test_all()

    def test_composite_default_mesh(self):
        # Solves and checks the outputs at full resolution, for regressions the
        # coarse mesh above could hide; serialisation is mesh-independent, so skipped
        model, parameter_values = self._composite_model_and_parameters()
        modeltest = tests.StandardModelTest(model, parameter_values=parameter_values)
        modeltest.test_processing_parameters()
        modeltest.test_processing_disc()
        modeltest.test_solving()
        modeltest.test_outputs()

    def test_basic_processing_tuple(self):
        options = {"particle size": ("single", "distribution")}
        model = pybamm.lithium_ion.DFN(options)
        modeltest = tests.StandardModelTest(
            model, parameter_values=self.params, var_pts=self.var_pts
        )
        modeltest.test_all()

    def test_uniform_profile(self):
        options = {"particle size": "distribution", "particle": "uniform profile"}
        model = pybamm.lithium_ion.DFN(options)
        modeltest = tests.StandardModelTest(
            model, parameter_values=self.params, var_pts=self.var_pts
        )
        modeltest.test_all()

    def test_basic_processing_4D(self):
        # 4 dimensions: particle, particle size, electrode, current collector
        options = {
            "particle size": "distribution",
            "current collector": "potential pair",
            "dimensionality": 1,
        }
        model = pybamm.lithium_ion.DFN(options)
        modeltest = tests.StandardModelTest(
            model, parameter_values=self.params, var_pts=self.var_pts
        )
        modeltest.test_all(skip_output_tests=True)

    def test_conservation_each_electrode(self):
        # Test that surface areas are being calculated from the distribution correctly
        # for any discretization in the size domain.
        # We test that the amount of lithium removed or added to each electrode
        # is the same as for the standard DFN with the same parameters
        models = [
            pybamm.lithium_ion.DFN(),
            pybamm.lithium_ion.DFN(options={"particle size": "distribution"}),
        ]

        # reduce number of particle sizes, for a crude discretization
        var_pts = {"R_n": 3, "R_p": 3}

        # solve
        neg_Li = []
        pos_Li = []
        t_eval = [0, 3500]
        t_interp = np.linspace(t_eval[0], t_eval[-1], 100)
        for model in models:
            sim = pybamm.Simulation(
                model, parameter_values=self.params, var_pts=self.var_pts
            )
            sim.var_pts.update(var_pts)
            solution = sim.solve(t_eval, t_interp=t_interp)
            neg = solution["Total lithium in negative electrode [mol]"].entries[-1]
            pos = solution["Total lithium in positive electrode [mol]"].entries[-1]
            neg_Li.append(neg)
            pos_Li.append(pos)

        # compare
        np.testing.assert_allclose(neg_Li[0], neg_Li[1], rtol=1e-13, atol=1e-12)
        np.testing.assert_allclose(pos_Li[0], pos_Li[1], rtol=1e-13, atol=1e-12)

    def test_basic_processing_nonlinear_diffusion(self):
        options = {
            "particle size": "distribution",
        }
        model = pybamm.lithium_ion.DFN(options)
        # Ecker2015 has a nonlinear diffusion coefficient
        parameter_values = pybamm.ParameterValues("Ecker2015")
        parameter_values = pybamm.get_size_distribution_parameters(parameter_values)
        modeltest = tests.StandardModelTest(
            model, parameter_values=parameter_values, var_pts=self.var_pts
        )
        modeltest.test_all(skip_output_tests=True)

    @pytest.mark.parametrize(
        ("model_class", "particle_size", "extra_options"),
        [
            (
                pybamm.lithium_ion.DFN,
                ("single", "distribution"),
                {"SEI porosity change": "true"},
            ),
            (
                pybamm.lithium_ion.DFN,
                ("single", "distribution"),
                {"lithium plating porosity change": "true"},
            ),
            (
                pybamm.lithium_ion.DFN,
                ("distribution", "single"),
                {
                    "SEI porosity change": "true",
                    "lithium plating porosity change": "true",
                },
            ),
            (
                pybamm.lithium_ion.DFN,
                "distribution",
                {
                    "SEI porosity change": "true",
                    "lithium plating porosity change": "true",
                },
            ),
            (
                pybamm.lithium_ion.SPMe,
                "distribution",
                {
                    "SEI porosity change": "true",
                    "lithium plating porosity change": "true",
                },
            ),
            (
                pybamm.lithium_ion.SPM,
                "distribution",
                {
                    "SEI porosity change": "true",
                    "lithium plating porosity change": "true",
                },
            ),
            (
                pybamm.lithium_ion.SPM,
                ("single", "distribution"),
                {
                    "SEI porosity change": "true",
                    "lithium plating porosity change": "true",
                },
            ),
            (
                pybamm.lithium_ion.MPM,
                "distribution",
                {
                    "SEI porosity change": "true",
                    "lithium plating porosity change": "true",
                },
            ),
            (
                pybamm.lithium_ion.DFN,
                "distribution",
                {
                    "SEI porosity change": "true",
                    "lithium plating porosity change": "true",
                    "x-average side reactions": "true",
                },
            ),
        ],
    )
    def test_reaction_driven_porosity(self, model_class, particle_size, extra_options):
        options = {
            "particle size": particle_size,
            "SEI": "solvent-diffusion limited",
            "lithium plating": "irreversible",
            **extra_options,
        }
        model = model_class(options)
        parameter_values = pybamm.get_size_distribution_parameters(
            pybamm.ParameterValues("OKane2022")
        )
        sim = pybamm.Simulation(
            model, parameter_values=parameter_values, var_pts=self.var_pts
        )
        solution = sim.solve([0, 3600])

        t = solution.t
        eps_n_init = parameter_values["Negative electrode porosity"]
        eps_n = solution["X-averaged negative electrode porosity"](t)
        np.testing.assert_allclose(eps_n[0], eps_n_init, rtol=1e-12)
        assert np.all(eps_n[1:] < eps_n_init)
        np.testing.assert_allclose(
            solution["X-averaged negative SEI thickness [m]"](0.0),
            parameter_values["Initial SEI thickness [m]"],
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            solution["X-averaged positive electrode porosity"](t),
            parameter_values["Positive electrode porosity"],
            rtol=1e-12,
        )

    def test_initial_sei_thickness_with_graded_active_material(self):
        options = {
            "particle size": "distribution",
            "SEI": "solvent-diffusion limited",
            "SEI porosity change": "true",
        }
        parameter_values = pybamm.get_size_distribution_parameters(
            pybamm.ParameterValues("OKane2022")
        )
        L_n = parameter_values["Negative electrode thickness [m]"]
        parameter_values["Negative electrode active material volume fraction"] = (
            lambda x, y, z: 0.60 + 0.15 * x / L_n
        )
        sim = pybamm.Simulation(
            pybamm.lithium_ion.DFN(options),
            parameter_values=parameter_values,
            var_pts=self.var_pts,
        )
        solution = sim.solve([0, 3600])

        np.testing.assert_allclose(
            solution["Negative SEI thickness [m]"](0.0),
            parameter_values["Initial SEI thickness [m]"],
            rtol=1e-12,
        )
