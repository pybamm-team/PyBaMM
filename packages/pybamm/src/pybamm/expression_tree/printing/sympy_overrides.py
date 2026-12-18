#
# SymPy overrides
#
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from sympy.printing.latex import LatexPrinter

if TYPE_CHECKING:
    from pybamm.type_definitions import SympyExpression


class CustomPrint(LatexPrinter):
    """Override SymPy methods to match PyBaMM's requirements"""

    def _print_Derivative(self, expr: SympyExpression) -> str:
        """Override :meth:`sympy.printing.latex.LatexPrinter._print_Derivative`"""
        eqn: str = super()._print_Derivative(expr)
        if getattr(expr, "force_partial", False) and "partial" not in eqn:
            var1, var2 = re.findall(r"^\\frac{(\w+)}{(\w+) .+", eqn)[0]
            eqn = eqn.replace(var1, r"\partial").replace(var2, r"\partial")

        return eqn


def custom_print_func(expr: SympyExpression, **settings: object) -> str:
    return CustomPrint().doprint(expr)
