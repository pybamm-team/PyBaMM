from pybamm.simulation import BaseSimulation
from pybamm.solvers.solution import Solution


def get_solution(input_data):
    """
    Return the :class:`pybamm.Solution` held by ``input_data``.

    Parameters
    ----------
    input_data : :class:`pybamm.Solution` or :class:`pybamm.Simulation`
        A solution, or a simulation that has been solved.

    Raises
    ------
    ValueError
        If ``input_data`` is a simulation that has not been solved.
    TypeError
        If ``input_data`` is neither a solution nor a simulation.
    """
    if isinstance(input_data, BaseSimulation):
        if input_data.solution is None:
            raise ValueError("The simulation has not been solved yet.")
        return input_data.solution
    if isinstance(input_data, Solution):
        return input_data
    raise TypeError(
        "input_data must be a pybamm.Solution or pybamm.Simulation, "
        f"not {type(input_data).__name__}"
    )
