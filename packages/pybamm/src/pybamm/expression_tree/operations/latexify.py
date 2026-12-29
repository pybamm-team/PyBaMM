#
# Latexify class
#
from __future__ import annotations

import copy
import functools
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, TypeAlias

import sympy

import pybamm
from pybamm.expression_tree.printing.sympy_overrides import custom_print_func

if TYPE_CHECKING:
    from pybamm.type_definitions import (
        BoundaryConditionsOf,
        DomainGeometry,
        GeometryLimit,
        GeometryLimits,
        SympyExpression,
    )

    # A geometry range such as {"min": 0, "max": L_n}; entries like "tabs" nest.
    GeometryValue: TypeAlias = GeometryLimit | GeometryLimits | str
    GeometryRange: TypeAlias = Mapping[str, GeometryValue]


def get_rng_min_max_name(rng: GeometryRange, min_or_max: str) -> GeometryValue:
    value = rng[min_or_max]
    if isinstance(value, pybamm.Symbol) and value.print_name is not None:
        return value.print_name
    return value


class Latexify:
    """
    Converts all model equations in latex.

    Parameters
    ----------
    filename: str (optional)
        Accepted file formats - any image format, pdf and tex
        Default is None, When None returns all model equations in latex
        If not None, returns all model equations in given file format.

    newline: bool (optional)
        Default is True, If True, returns every equation in a new line.
        If False, returns the list of all the equations.

    Load model
    >>> model = pybamm.lithium_ion.SPM()

    This will returns all model equations in png
    >>> model.latexify("equations.png") # doctest: +SKIP

    This will return all the model equations in latex
    >>> model.latexify() # doctest: +SKIP

    This will return the list of all the model equations
    >>> model.latexify(newline=False) # doctest: +SKIP

    This will return first five model equations
    >>> model.latexify(newline=False)[1:5] # doctest: +SKIP
    """

    model: pybamm.BaseModel
    filename: str | None
    newline: bool

    def __init__(
        self, model: pybamm.BaseModel, filename: str | None = None, newline: bool = True
    ) -> None:
        self.model = model
        self.filename = filename
        self.newline = newline

    @functools.cached_property
    def _geometry(self) -> dict[str, DomainGeometry]:
        """The default geometry of the model, which a battery model rebuilds on access."""
        return self.model.default_geometry

    def _spans_a_range(self, var: pybamm.Symbol) -> bool:
        """
        Whether any domain of a variable spans a range of a spatial variable.

        Parameters
        ----------
        var : pybamm.Variable
            The variable to check.

        Returns
        -------
        bool
            ``False`` if every domain is a point, such as a 0D current collector.
        """
        return any(
            "min" in rng
            for domain in var.domain
            for rng in self._geometry[domain].values()
        )

    def _get_geometry_displays(self, var: pybamm.Symbol) -> list[str]:
        """
        Returns min range from the first domain and max range from the last domain of
        all nodes in latex.
        """
        geo: list[str] = []

        if not self._spans_a_range(var):
            return geo

        rng_min: GeometryValue | None = None
        rng_max: GeometryValue | None = None
        name: str | None = None

        # Take range minimum from the first domain
        for var_name, rng in self._geometry[var.domain[0]].items():
            # Entries without a range, such as the tabs, do not name the variable
            if "min" in rng:
                # Trim name (r_n --> r)
                name = re.findall(r"(.)_*.*", str(var_name))[0]
                rng_min = get_rng_min_max_name(rng, "min")

        # Take range maximum from the last domain
        for rng in self._geometry[var.domain[-1]].values():
            if "max" in rng:
                rng_max = get_rng_min_max_name(rng, "max")

        geo_latex = rf"\quad {rng_min} < {name} < {rng_max}"
        geo.append(geo_latex)

        return geo

    def _get_bcs_displays(self, var: pybamm.Symbol) -> list[SympyExpression]:
        """
        Returns a list of boundary condition equations with ranges in front of
        the equations.
        """
        bcs_eqn_list: list[SympyExpression] = []
        bcs: BoundaryConditionsOf | None = self.model.boundary_conditions.get(var, None)

        if bcs:
            # Take range minimum from the first domain
            var_name = next(iter(self._geometry[var.domain[0]].keys()))
            rng_left = next(iter(self._geometry[var.domain[0]].values()))
            rng_right = next(iter(self._geometry[var.domain[-1]].values()))

            # Trim name (r_n --> r)
            var_name = re.findall(r"(.)_*.*", str(var_name))[0]

            rng_min = get_rng_min_max_name(rng_left, "min")
            rng_max = get_rng_min_max_name(rng_right, "max")

            for side, rng in [("left", rng_min), ("right", rng_max)]:
                bc_value, bc_type = bcs[side]
                bcs_side: str = sympy.latex(bc_value.to_equation())
                bcs_side_latex = bcs_side + f"\\quad  \\text{{at }} {var_name} = {rng}"
                var_print_name = var.print_name or var.name
                if bc_type == "Dirichlet":
                    lhs = sympy.Symbol(var_print_name)
                else:
                    lhs = sympy.Symbol(r"\nabla " + var_print_name)
                bcs_eqn = sympy.Eq(lhs, sympy.Symbol(bcs_side_latex), evaluate=False)
                bcs_eqn_list.append(bcs_eqn)

        return bcs_eqn_list

    def _get_param_var(
        self, node: pybamm.Symbol
    ) -> tuple[list[SympyExpression], list[SympyExpression]]:
        """Returns a list of parameters and a list of variables."""
        param_list: list[SympyExpression] = []
        var_list: list[SympyExpression] = []
        dfs_nodes: list[pybamm.Symbol] = [node]

        while dfs_nodes:
            node = dfs_nodes.pop()
            if getattr(node, "print_name", None) is not None:
                # Make a copy of node
                node_copy = copy.copy(node)
                node_copy.print_name = None

                # Add spaces between words
                node_copy_eqn = node_copy.to_equation()
                # Typical current [A] --> \text{Typical current [A]}
                if re.search(r"(^[0-9a-zA-Z-\s.-\[\]()]*$)", str(node_copy_eqn)):
                    node_copy_latex = r"\text{" + str(node_copy_eqn) + "}"
                else:
                    node_copy_latex = sympy.latex(node_copy_eqn)

                # lhs = rhs
                node_latex = sympy.Eq(
                    sympy.Symbol(node.print_name), sympy.Symbol(node_copy_latex)
                )
                # If it contains name, append it to var_list
                if isinstance(
                    node_copy,
                    pybamm.Parameter
                    | pybamm.Variable
                    | pybamm.FunctionParameter
                    | pybamm.Scalar,
                ):
                    var_list.append(node_latex)
                # Else append parameters to param_list
                else:
                    param_list.append(node_latex)
            dfs_nodes.extend(node.children)

        return param_list, var_list

    def latexify(
        self, output_variables: Sequence[str] | None = None
    ) -> SympyExpression | list[SympyExpression] | None:
        # Voltage is the default output variable if it exists
        if output_variables is None:
            if "Voltage [V]" in self.model.variables:
                output_variables = ["Voltage [V]"]
            else:
                output_variables = []

        eqn_list: list[SympyExpression] = []
        param_list: list[SympyExpression] = []
        var_list: list[SympyExpression] = []

        # Add model name to the list
        eqn_list.append(
            sympy.Symbol(
                r"\large{\underline{\textbf{" + self.model.name + " Equations}}}"
            )
        )

        for eqn_type in ["rhs", "algebraic"]:
            equations: dict[pybamm.Symbol, pybamm.Symbol] = (
                self.model.rhs if eqn_type == "rhs" else self.model.algebraic
            )
            for var, eqn in equations.items():
                var_symbol = sympy.Symbol(var.print_name or var.name)

                # Add equation name to the list
                eqn_list.append(sympy.Symbol(r"\\ \textbf{" + str(var) + "}"))

                # Set lhs derivative, overridden for algebraic
                lhs: SympyExpression
                if eqn_type == "rhs":
                    lhs = sympy.Derivative(var_symbol, "t")
                    # Override derivative to partial derivative
                    if self._spans_a_range(var):
                        lhs.force_partial = True
                else:
                    lhs = 0

                # Boundary conditions equations
                bcs = self._get_bcs_displays(var)

                # Add ranges from geometry in rhs
                geo = self._get_geometry_displays(var)
                if geo:
                    rhs = sympy.latex(sympy.nsimplify(eqn.to_equation()))
                    rhs = sympy.Symbol(rhs + ",".join(geo))
                else:
                    rhs = sympy.nsimplify(eqn.to_equation())

                # Initial conditions equations
                init_eqns: list[SympyExpression] = []
                if eqn_type != "algebraic":
                    init = self.model.initial_conditions.get(var, None)
                    if init is None:
                        raise pybamm.ModelError(
                            f"Cannot latexify the model: variable '{var}' has an rhs "
                            "equation but no initial condition"
                        )
                    init_eqn = sympy.Eq(var_symbol, init.to_equation(), evaluate=False)
                    init_eqns.append(
                        sympy.Symbol(sympy.latex(init_eqn) + r"\quad \text{at}\; t=0")
                    )

                # Make equation from lhs and rhs
                lhs_rhs = sympy.Eq(lhs, rhs, evaluate=False)

                # Set SymPy's init printing to use CustomPrint from sympy_overrides.py
                sympy.init_printing(
                    use_latex=True,
                    latex_mode="plain",
                    latex_printer=custom_print_func,
                    use_unicode="True",
                )

                # Add model equations to the list
                eqn_list.append(lhs_rhs)

                # Add initial conditions to the list
                eqn_list.extend(init_eqns)

                # Add boundary condition equations to the list
                eqn_list.extend(bcs)

                # Add parameters and variables to the list
                list1, list2 = self._get_param_var(eqn)
                param_list.extend(list1)
                var_list.extend(list2)

        # Add output variables to the list
        for var_name in output_variables:
            var = self.model.variables[var_name].to_equation()
            var_eqn = sympy.Eq(sympy.Symbol("V"), var, evaluate=False)
            # Add var to the list
            eqn_list.append(sympy.Symbol(r"\\ \textbf{" + var_name + "}"))
            eqn_list.extend([var_eqn])

        # Remove duplicates from the list whilst preserving order
        param_list = list(dict.fromkeys(param_list))
        var_list = list(dict.fromkeys(var_list))
        # Add Parameters and Variables to the list
        eqn_list.append(sympy.Symbol(r"\\ \textbf{Parameters and Variables}"))
        eqn_list.extend(var_list)
        eqn_list.extend(param_list)

        # Split list with new lines
        eqn_new_line: SympyExpression = sympy.Symbol(
            r"\\\\".join(map(custom_print_func, eqn_list))
        )

        if self.filename is None:
            if self.newline is True:
                return eqn_new_line
            else:
                return eqn_list

        elif self.filename.endswith(".tex"):
            return sympy.preview(eqn_new_line, outputTexFile=self.filename)

        elif self.filename is not None:
            # Formats - pdf
            if self.filename.endswith(".pdf"):
                return sympy.preview(
                    eqn_new_line,
                    output="pdf",
                    viewer="file",
                    filename=self.filename,
                    euler=False,
                )

            else:
                try:
                    return sympy.preview(
                        eqn_new_line,
                        viewer="file",
                        filename=self.filename,
                        dvioptions=["-D", "900"],
                        euler=False,
                    )

                # When equations are too huge, set output resolution to default
                except RuntimeError:
                    warnings.warn(
                        "The equations are too large to render at 900 dpi; "
                        "rendering at the default resolution instead.",
                        stacklevel=2,
                    )
                    return sympy.preview(
                        eqn_new_line,
                        viewer="file",
                        filename=self.filename,
                        euler=False,
                    )
