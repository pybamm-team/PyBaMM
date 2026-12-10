from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.sparse import csc_matrix

import pybamm
from pybamm.solvers.base_solver import stack_inputs
from pybamm.solvers.rust_lowering import RustModelLowering

from .base_simulation import BaseSimulation


class EISSimulation(BaseSimulation):
    """Frequency-domain EIS simulation built on :class:`BaseSimulation`.

    Parameters
    ----------
    model : :class:`pybamm.BaseModel`
        The model to be simulated.
    parameter_values : :class:`pybamm.ParameterValues`, optional
        Parameters and their corresponding numerical values.
    geometry : :class:`pybamm.Geometry`, optional
        The geometry upon which to solve the model.
    submesh_types : dict, optional
        A dictionary of the types of submesh to use on each subdomain.
    var_pts : dict, optional
        A dictionary of the number of points used by each spatial variable.
    spatial_methods : dict, optional
        A dictionary of the types of spatial method to use on each domain.
    skip_surface_form_check : bool, optional
        If True, skip the 'surface form' model option validation. Defaults to False.

    Notes
    -----
    If the model has a reference electrode inserted with
    :meth:`pybamm.lithium_ion.BaseModel.insert_reference_electrode`, the solution
    additionally carries the impedance of each electrode present, named
    ``"Positive electrode impedance [Ohm]"`` and
    ``"Negative electrode impedance [Ohm]"``, alongside ``solution.impedance``.
    """

    # None until solve sets them; class-level so simulations unpickled from older
    # versions get them too. The cached matrices belong to _matrix_model.
    solve_time: pybamm.TimerTime | None = None
    _matrix_model: pybamm.BaseModel | None = None
    _input_names: list[str] | None = None
    _cached_M: csc_matrix | None = None
    _cached_b: npt.NDArray[np.float64] | None = None

    def __init__(
        self,
        model,
        parameter_values=None,
        geometry=None,
        submesh_types=None,
        var_pts=None,
        spatial_methods=None,
        skip_surface_form_check=False,
    ):
        timer = pybamm.Timer()

        # Validate required variables and surface form before any processing
        self._validate_model_for_eis(model, skip_surface_form_check)

        self._components = self._find_impedance_components(model)

        model_name = model.name

        parameter_values = parameter_values or model.default_parameter_values
        parameter_values = parameter_values.copy()

        pybamm.logger.info(f"Setting up {model_name} for EIS")
        # set current to zero as an algebraic state
        step = pybamm.step.CustomStepImplicit(lambda v: v["Current [A]"] - 0)
        model, parameter_values = step.set_up(model.new_copy(), parameter_values)
        model.initial_conditions[model.variables["Current [A]"]] = pybamm.Scalar(0)

        super().__init__(
            model,
            parameter_values=parameter_values,
            geometry=geometry,
            submesh_types=submesh_types,
            var_pts=var_pts,
            spatial_methods=spatial_methods,
        )

        self.set_up_time = timer.time()
        pybamm.logger.info(
            f"Finished setting up {model_name} for EIS "
            f"(set-up time: {self.set_up_time})"
        )
        pybamm.citations.register("Hallemans2025")

    @staticmethod
    def _validate_model_for_eis(model, skip_surface_form_check=False):
        """Validate that a model is suitable for frequency-domain EIS.

        Raises
        ------
        ValueError
            If the model is missing required variables or options.
        """
        required_vars = ["Voltage [V]", "Current [A]"]
        for var in required_vars:
            if var not in model.variables:
                raise ValueError(
                    f"Model must contain variable '{var}' for EIS simulation"
                )

        if skip_surface_form_check:
            return
        surface_form = model.options.get("surface form", "false")
        if surface_form not in ("differential", "algebraic"):
            raise ValueError(
                f"EIS simulation requires 'surface form' model option to be "
                f"'differential' or 'algebraic', got '{surface_form}'. "
                f"Use e.g. pybamm.lithium_ion.SPM("
                f'options={{"surface form": "differential"}})'
            )

    @staticmethod
    def _find_impedance_components(model):
        """Find which impedance components the model can report.

        Parameters
        ----------
        model : :class:`pybamm.BaseModel`
            Model to inspect. A reference electrode inserted with
            :meth:`pybamm.lithium_ion.BaseModel.insert_reference_electrode`
            exposes the three-electrode potentials this looks for.

        Returns
        -------
        dict
            Maps component label to model variable name, cell first.
        """
        components = {"Cell": "Voltage [V]"}
        for label, name in (
            ("Positive electrode", "Positive electrode 3E potential [V]"),
            ("Negative electrode", "Negative electrode 3E potential [V]"),
        ):
            if name in model.variables:
                components[label] = name
        return components

    def _build_matrix_problem(self, inputs_dict=None):
        """Build the mass matrix, Jacobian, forcing vector and output Jacobian.

        The mass matrix ``M`` and forcing vector ``b`` are cached after the
        first call because they do not depend on the operating point.  Only
        the Jacobian is re-evaluated when initial conditions change (e.g.
        different SOC).

        Parameters
        ----------
        inputs_dict : dict, optional
            Input parameters to pass to the model.

        Returns
        -------
        M : scipy.sparse.csc_matrix
            Mass matrix in CSC format.
        neg_J : scipy.sparse.csc_matrix
            Negated Jacobian in CSC format (pre-negated for the solve loop).
        b : np.ndarray
            Forcing vector with unit perturbation on the current variable.
        output_jacobian : scipy.sparse matrix
            Jacobian of the component potentials and the current with respect to
            the states.
        """
        model = self._built_model
        potentials = [
            model.get_processed_variable(name) for name in self._components.values()
        ]
        outputs = pybamm.numpy_concatenation(
            *potentials, model.get_processed_variable("Current [A]")
        )
        # Input names, state ordering and matrices are fixed until the model is rebuilt
        if self._matrix_model is not model:
            # Compile against only the inputs the compiled functions read, so
            # inputs used elsewhere (e.g. other output variables) never shift them
            unpacker = pybamm.SymbolUnpacker(pybamm.InputParameter)
            symbols = unpacker.unpack_list_of_symbols(
                [
                    model.concatenated_rhs,
                    model.concatenated_algebraic,
                    model.concatenated_initial_conditions,
                    outputs,
                    *(event.expression for event in model.events),
                ]
            )
            self._input_names = sorted({symbol.name for symbol in symbols})
            indices = {
                var.name: slices[0].start for var, slices in model.y_slices.items()
            }
            self._cached_M = csc_matrix(model.mass_matrix.entries)
            cached_b = np.zeros(model.len_rhs_and_alg)
            cached_b[indices["Current variable [A]"]] = -1
            self._cached_b = cached_b
            self._matrix_model = model
        inputs = pybamm.ParameterValues.check_parameter_values(inputs_dict or {})
        missing = [name for name in self._input_names if inputs.get(name) is None]
        if missing:
            missing_str = ", ".join(f"'{name}'" for name in missing)
            raise pybamm.SolverError(f"No value provided for input: [{missing_str}].")
        inputs_dict = {name: inputs[name] for name in self._input_names}

        # Inputs in the format the compiled Jacobian expects
        eval_inputs = (
            stack_inputs(inputs_dict, model.convert_to_format)
            if model.uses_stacked_inputs
            else inputs_dict
        )

        # Only compile Jacobian/model functions on first call; the compiled
        # functions persist on the model and work with any inputs/y0 values.
        if model.jac_rhs_algebraic_eval is None:
            solver = pybamm.BaseSolver()
            solver.set_up(model, inputs=inputs_dict)

        y0 = model.concatenated_initial_conditions.evaluate(0, inputs=inputs_dict)
        if model.convert_to_format == "rust":
            lowering = RustModelLowering.of(model, inputs_dict)
            output_function = lowering.cached(
                ("eis outputs", outputs.id),
                lambda: lowering.function(outputs, "eis_outputs"),
            )
            output_jacobian = output_function.jacobian("y")(
                0.0, np.ravel(y0), eval_inputs
            )
        else:
            from casadi import MX, Function, jacobian

            y = MX.sym("y", y0.size)
            output_expression = outputs.to_casadi(t=0, y=y, inputs=inputs_dict)
            output_jacobian = Function(
                "eis_outputs", [y], [jacobian(output_expression, y)]
            )(y0).sparse()
        J = model.jac_rhs_algebraic_eval(0, y0, eval_inputs)
        if model.convert_to_format == "casadi":
            J = J.sparse()
        neg_J = -csc_matrix(J)

        return self._cached_M, neg_J, self._cached_b, output_jacobian

    def _calculate_impedance(self, frequency, M, neg_J, b, output_jacobian):
        """Calculate impedance at a single frequency.

        Parameters
        ----------
        frequency : float
            Frequency in Hz.
        M : scipy.sparse.csc_matrix
            Mass matrix.
        neg_J : scipy.sparse.csc_matrix
            Negated Jacobian.
        b : np.ndarray
            Forcing vector.
        output_jacobian : scipy.sparse matrix
            Jacobian of the component potentials and the current with respect to
            the states.

        Returns
        -------
        z : np.ndarray
            Complex impedance in Ohms, one entry per component of
            ``self._components``.
        """
        from scipy.sparse.linalg import spsolve

        A = (1.0j * 2 * np.pi * frequency) * M + neg_J
        x = spsolve(A, b)
        *potentials, current = output_jacobian @ x
        return -np.asarray(potentials) / current

    # EIS solves in the frequency domain, so it takes frequencies, not t_eval
    # pyrefly: ignore[bad-override]
    def solve(self, frequencies, inputs=None, initial_soc=None):
        """Compute impedance at the given frequencies.

        Solves the linear system ``(i*omega*M - J) x = b`` at each frequency
        using a direct sparse solver.

        Parameters
        ----------
        frequencies : array-like
            Frequencies in Hz at which to compute impedance.
        inputs : dict, optional
            Input parameters to pass to the model.
        initial_soc : float or str, optional
            Initial State of Charge. If given, the model is rebuilt with the
            new SOC before solving.

        Returns
        -------
        :class:`pybamm.EISSolution`
            Solution containing frequencies and complex impedance values.
        """
        model_name = self._model.name
        pybamm.logger.info(f"Start calculating impedance for {model_name}")
        timer = pybamm.Timer()

        self.build(initial_soc=initial_soc, inputs=inputs)

        M, neg_J, b, output_jacobian = self._build_matrix_problem(inputs_dict=inputs)

        zs = np.array(
            [
                self._calculate_impedance(f, M, neg_J, b, output_jacobian)
                for f in frequencies
            ]
        )
        impedance = zs[:, 0]

        components = {}
        for index, label in enumerate(self._components):
            if label == "Cell":
                continue
            # The cell voltage is the positive minus the negative 3E potential, so
            # flipping the negative component makes the two components sum to the cell.
            sign = -1 if label == "Negative electrode" else 1
            components[f"{label} impedance [Ohm]"] = sign * zs[:, index]

        self._solution = pybamm.EISSolution(
            frequencies,
            impedance,
            components=components or None,
        )
        self._solution.set_up_time = self.set_up_time

        self.solve_time = timer.time()
        self._solution.solve_time = self.solve_time
        pybamm.logger.info(
            f"Finished calculating impedance for {model_name} "
            f"(solve time: {self.solve_time})"
        )

        return self._solution

    def nyquist_plot(self, **kwargs):
        """Generate a Nyquist plot from the most recent solution.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to :func:`pybamm.nyquist_plot`.

        Returns
        -------
        fig : matplotlib.figure.Figure or None
        ax : matplotlib.axes.Axes
        """
        return self._solved_solution().nyquist_plot(**kwargs)

    def bode_plot(self, **kwargs):
        """Generate a Bode plot from the most recent solution.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to :func:`pybamm.bode_plot`.

        Returns
        -------
        fig : matplotlib.figure.Figure or None
        ax : tuple of matplotlib.axes.Axes
        """
        return self._solved_solution().bode_plot(**kwargs)

    # pyrefly: ignore[bad-override]
    def plot(self, **kwargs):
        """Plot Nyquist and Bode plots of the most recent solution side by side.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to :func:`pybamm.eis_plot`.

        Returns
        -------
        fig : matplotlib.figure.Figure
        axes : tuple of matplotlib.axes.Axes
        """
        return self._solved_solution().plot(**kwargs)

    def _solved_solution(self):
        if self._solution is None:
            raise ValueError(
                "EIS simulation has not been solved yet. Call solve() before plotting."
            )
        return self._solution
