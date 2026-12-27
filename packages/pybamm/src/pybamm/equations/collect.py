"""Collect the contents of the page that shows a model's equations."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, TypeVar

import pybamm
from pybamm.equations.fold import (
    Folded,
    Folder,
    Note,
    is_leaf,
    leaf_label,
)
from pybamm.equations.names import (
    SymbolNames,
    maths_text,
    split_units,
    strip_broadcasts,
)
from pybamm.equations.typeset import to_latex

ParameterKind: TypeAlias = Literal["constant", "function", "input", "fixed"]
PARAMETERS = (
    pybamm.Parameter,
    pybamm.FunctionParameter,
    pybamm.InputParameter,
    pybamm.Constant,
)
STATES = (pybamm.VariableBase, pybamm.ConcatenationVariable, pybamm.CoupledVariable)
# The operators whose operand needs boundary conditions
NEED_CONDITIONS = (
    pybamm.Gradient,
    pybamm.Laplacian,
    pybamm.GradientSquared,
    pybamm.UpwindDownwind,
)
PHYSICAL_CONSTANTS = {
    "F": ("Faraday constant", "C.mol-1"),
    "R": ("Ideal gas constant", "J.K-1.mol-1"),
    "k_b": ("Boltzmann constant", "J.K-1"),
    "q_e": ("Elementary charge", "C"),
}


@dataclass(frozen=True)
class Condition:
    """
    A boundary or initial condition.

    Parameters
    ----------
    lhs : str
        The LaTeX of the left-hand side.
    rhs : Folded
        The right-hand side.
    location : str
        The LaTeX of where the condition applies.
    kind : str
        The kind of condition.
    """

    lhs: str
    rhs: Folded
    location: str
    kind: Literal["boundary", "initial", "initial guess"]


@dataclass(frozen=True)
class Definition:
    """
    A quantity and the expression that defines it.

    Parameters
    ----------
    symbol : str
        The LaTeX of the quantity.
    name : str or None
        The name of the quantity in PyBaMM, if it has one.
    rhs : Folded
        The expression.
    conditions : tuple of Condition, optional
        The boundary conditions that the expression needs.
    """

    symbol: str
    name: str | None
    rhs: Folded
    conditions: tuple[Condition, ...] = ()


@dataclass(frozen=True)
class Equation:
    """
    A differential or algebraic equation, with its conditions.

    Parameters
    ----------
    state : pybamm.Symbol
        The variable that the equation determines.
    lhs : str
        The LaTeX of the time derivative, or "0".
    rhs : Folded
        The right-hand side.
    region : str or None
        The LaTeX of where the equation applies, if it varies in space.
    conditions : tuple of Condition
        The boundary and initial conditions.
    """

    state: pybamm.Symbol
    lhs: str
    rhs: Folded
    region: str | None
    conditions: tuple[Condition, ...]


@dataclass(frozen=True)
class Block:
    """
    The equations of one submodel.

    Parameters
    ----------
    title : str
        The name of the submodel, or of the state if it has no submodel.
    submodel : str or None
        The class name of the submodel.
    equations : tuple of Equation
        The equations.
    definitions : tuple of Definition
        The quantities that only this block uses.
    """

    title: str
    submodel: str | None
    equations: tuple[Equation, ...]
    definitions: tuple[Definition, ...]


@dataclass(frozen=True)
class VariableRow:
    """The LaTeX symbol, PyBaMM name and units of a variable."""

    symbol: str
    name: str
    units: str


@dataclass(frozen=True)
class ParameterRow:
    """
    A parameter.

    Parameters
    ----------
    symbol : str
        The LaTeX of the parameter.
    name : str
        The name of the parameter in PyBaMM.
    units : str
        The units.
    kind : str
        How the parameter gets its value.
    dependencies : tuple
        For each distinct use of a function, the LaTeX and name of each input. The
        LaTeX is empty for an unnamed input of a function that is not on the page.
    used_on_page : bool
        Whether the parameter appears in anything on the page.
    value : float or None
        The value of a fixed physical constant.
    """

    symbol: str
    name: str
    units: str
    kind: ParameterKind
    dependencies: tuple[tuple[tuple[str, str], ...], ...]
    used_on_page: bool
    value: float | None = None


@dataclass(frozen=True)
class Page:
    """
    Everything needed to display a model's equations.

    Parameters
    ----------
    name : str
        The name of the model.
    options : dict
        The options that differ from their defaults.
    blocks : tuple of Block
        The equations, grouped by submodel.
    shared : tuple of Definition
        The quantities that more than one block uses.
    outputs : tuple of Definition
        The output variables.
    output_definitions : tuple of Definition
        The quantities that only the output variables use.
    notes : tuple of Note
        The differences between the displayed equations and those solved.
    variables : tuple of VariableRow
        The states and the named quantities on the page.
    parameters : tuple of ParameterRow
        Every parameter in the model, with those on the page first.
    """

    name: str
    options: dict[str, Any]
    blocks: tuple[Block, ...]
    shared: tuple[Definition, ...]
    outputs: tuple[Definition, ...]
    output_definitions: tuple[Definition, ...]
    notes: tuple[Note, ...]
    variables: tuple[VariableRow, ...]
    parameters: tuple[ParameterRow, ...]


def _operands(symbol: pybamm.Symbol) -> Iterator[pybamm.Symbol]:
    """The operands in an expression that need boundary conditions."""
    for node in symbol.pre_order():
        if isinstance(node, NEED_CONDITIONS):
            yield node.child


def _unique(symbols: Iterable[pybamm.Symbol]) -> list[pybamm.Symbol]:
    return list(dict.fromkeys(symbols))


def _check(model: pybamm.BaseModel) -> None:
    """Raise an error if the model's equations cannot be displayed."""
    if model.is_parameterised or model.is_discretised:
        raise pybamm.ModelError(
            "Cannot show the equations of a processed model. Call `equations` before "
            "applying parameter values or discretising"
        )
    if not model.rhs and not model.algebraic:
        raise pybamm.ModelError(
            "Cannot show the model's equations: it has no equations"
        )
    for state in model.rhs:
        if state not in model.initial_conditions:
            raise pybamm.ModelError(
                f"Cannot show the model's equations: variable '{state}' has an rhs "
                "equation but no initial condition"
            )


_Key = TypeVar("_Key")


def _convert(expressions: Mapping[_Key, Any]) -> dict[_Key, pybamm.Symbol]:
    """Convert any plain numbers among some expressions to symbols."""
    return {key: pybamm.convert_to_symbol(value) for key, value in expressions.items()}


class _Domains:
    """The coordinates and ranges of a model's domains."""

    def __init__(self, geometry: Mapping[Any, Any]) -> None:
        self._geometry = geometry

    def _ranges(self, domain: str) -> dict[str, dict[str, Any]]:
        ranges = self._geometry.get(domain, {})
        return {
            str(getattr(coordinate, "name", coordinate)): limits
            for coordinate, limits in ranges.items()
            if isinstance(limits, dict) and "min" in limits
        }

    def ranges(
        self, domains: Sequence[str]
    ) -> list[tuple[str, pybamm.Symbol, pybamm.Symbol]]:
        """The coordinates of adjacent domains, each with its limits."""
        if not domains:
            return []
        first, last = self._ranges(domains[0]), self._ranges(domains[-1])
        return [
            (
                leaf_label(pybamm.SpatialVariable(coordinate, domain=domains)) or "",
                pybamm.convert_to_symbol(start["min"]),
                pybamm.convert_to_symbol(end["max"]),
            )
            for (coordinate, start), end in zip(
                first.items(), last.values(), strict=False
            )
        ]

    def is_point(self, domains: Sequence[str]) -> bool:
        """Whether the domains are known to have no extent."""
        return all(
            domain in self._geometry and not self._ranges(domain) for domain in domains
        )


class _Collector:
    def __init__(
        self,
        model: pybamm.BaseModel,
        output_variables: Sequence[str] | None,
        symbols: Mapping[str, str] | None,
    ) -> None:
        _check(model)
        self.model = model
        # These can hold plain numbers, which a model accepts
        self.rhs = _convert(model.rhs)
        self.algebraic = _convert(model.algebraic)
        self.initial_conditions = _convert(model.initial_conditions)
        if isinstance(output_variables, str):
            raise TypeError("`output_variables` must be a sequence of names")
        if output_variables is None:
            voltage = "Voltage [V]"
            output_variables = [voltage] if voltage in model.variables else []
        variables = _convert(model.variables)
        # Look in the model, whose error for an unknown name suggests others
        self.outputs = {
            name: pybamm.convert_to_symbol(model.variables[name])
            for name in output_variables
        }
        self._check_symbols(symbols or {})
        self.domains = _Domains(model.default_geometry)
        self.names = SymbolNames(symbols or {}, model.default_latex_symbols)
        # The user asked for the outputs by name, so prefer those names
        variables = {**self.outputs, **variables}
        self.folder = Folder(variables, self.names, self._roots())
        for state in [*self.rhs, *self.algebraic]:
            self.names.latex(state)
        # A parameter must not take the symbol of a quantity with the same name
        for symbol, name in self.folder.named.items():
            if self.folder.is_used(symbol):
                self.names.latex(symbol, name)

        self._conditions_shown: set[pybamm.Symbol] = set()
        # What each holder of conditions displays besides its right-hand side
        self._limits: list[Folded] = []

    def _check_symbols(self, symbols: Mapping[str, str]) -> None:
        """Raise an error if the user gives a symbol for something not in the model."""
        if not symbols:
            return
        model = self.model
        known = {
            *model.variables,
            *model.get_parameter_info(),
            *(state.name for state in [*self.rhs, *self.algebraic]),
        }
        for name in symbols:
            if name not in known:
                raise pybamm.ModelError(
                    f"Cannot use a symbol for '{name}', because the model has no "
                    "variable or parameter with that name"
                )

    def _roots(self) -> list[pybamm.Symbol]:
        """Every expression that the page displays or that defines what it does."""
        model = self.model
        states = [*self.rhs, *self.algebraic]
        roots = [
            *self.rhs.values(),
            *self.algebraic.values(),
            *self.outputs.values(),
            *(
                self.initial_conditions[state]
                for state in states
                if state in self.initial_conditions
            ),
        ]
        roots += [limit for state in states for limit in self._limits_of(state)]
        seen: set[pybamm.Symbol] = set()
        # Conditions can contain gradients that need conditions of their own
        for root in roots:
            for operand in _operands(root):
                key = self._condition_key(operand)
                if key is None or key in seen:
                    continue
                seen.add(key)
                roots += [operand, *self._limits_of(operand)]
                for value, kind in model.boundary_conditions[key].values():
                    roots.append(pybamm.convert_to_symbol(value))
                    if isinstance(kind, tuple):
                        roots.append(kind[1])
        return roots

    def _limits_of(self, symbol: pybamm.Symbol) -> list[pybamm.Symbol]:
        """The limits of the domain of a symbol."""
        return [
            limit
            for domains in symbol.domains.values()
            for _, *limits in self.domains.ranges(domains)
            for limit in limits
        ]

    def _condition_key(self, operand: pybamm.Symbol) -> pybamm.Symbol | None:
        """The key of an operand's boundary conditions, if it has any."""
        for key in (operand, strip_broadcasts(operand)):
            if key in self.model.boundary_conditions:
                return key
        return None

    def collect(self) -> Page:
        blocks = self._blocks()
        outputs = self._outputs()
        contents = self._definitions()
        shown_as_output = {strip_broadcasts(symbol) for symbol in self.outputs.values()}

        # The groups of quantities that the blocks and the outputs each lead to
        groups = [self._reach(equations, contents) for _, _, equations in blocks]
        groups.append(self._reach(outputs, contents))
        order = [s for s in self._order(blocks, outputs, contents)]
        order = [s for s in order if s not in shown_as_output]
        only_in: dict[pybamm.Symbol, int | None] = {}
        for symbol in order:
            users = [i for i, group in enumerate(groups) if symbol in group]
            only_in[symbol] = users[0] if len(users) == 1 else None

        def definitions(group: int | None) -> tuple[Definition, ...]:
            return tuple(contents[s] for s in order if only_in[s] == group)

        page_blocks = tuple(
            Block(title, submodel, equations, definitions(index))
            for index, (title, submodel, equations) in enumerate(blocks)
        )
        shared = definitions(None)
        output_definitions = definitions(len(blocks))
        displayed = self._displayed(
            [equation for block in page_blocks for equation in block.equations],
            [definition for block in page_blocks for definition in block.definitions],
            shared,
            outputs,
            output_definitions,
        )
        return Page(
            name=self.model.name,
            options=self._changed_options(),
            blocks=page_blocks,
            shared=shared,
            outputs=outputs,
            output_definitions=output_definitions,
            notes=tuple(self.folder.notes),
            variables=self._variables(displayed),
            parameters=self._parameters(displayed),
        )

    def _changed_options(self) -> dict[str, Any]:
        options = self.model.options
        if not isinstance(options, pybamm.BatteryModelOptions):
            return {key: value for key, value in options.items() if value is not None}
        defaults = pybamm.BatteryModelOptions({})
        return {
            key: value for key, value in options.items() if defaults.get(key) != value
        }

    def _blocks(self) -> list[tuple[str, str | None, tuple[Equation, ...]]]:
        """The title, submodel and equations of each block."""
        model = self.model
        folded = {}
        for state, expression in self.rhs.items():
            folded[state] = self.folder.fold(expression, self.names.latex(state))
        for state, expression in self.algebraic.items():
            within = self.names.latex(state)
            folded[state] = self.folder.fold_algebraic(expression, within)

        # Put a condition beside the equation of the state that it constrains
        conditions: dict[pybamm.Symbol, list[Condition]] = {}
        for state, expression in [*self.rhs.items(), *self.algebraic.items()]:
            operands = [
                operand
                for operand in _unique(_operands(expression))
                if any(node == state for node in operand.pre_order())
            ]
            conditions[state] = self._boundary_conditions(operands)
        for state, rhs in folded.items():
            conditions[state] += self._conditions_needed_by(rhs)

        owners = {
            state: (name, submodel)
            for name, submodel in model.submodels.items()
            for state in [*submodel.rhs, *submodel.algebraic]
        }
        groups: dict[Any, tuple[str, str | None, list[Equation]]] = {}
        for state, rhs in folded.items():
            if state in owners:
                name, submodel = owners[state]
                key: Any = name
                words = re.sub(r"\bsei\b", "SEI", name)
                title: str = words[:1].upper() + words[1:]
                class_name: str | None = type(submodel).__name__
            else:
                key, class_name = state, None
                title = split_units(state.name)[0]
            equation = Equation(
                state,
                self._time_derivative(state) if state in self.rhs else "0",
                rhs,
                self._region(state),
                (*conditions[state], *self._initial_condition(state)),
            )
            groups.setdefault(key, (title, class_name, []))[2].append(equation)
        return [(title, name, tuple(eqns)) for title, name, eqns in groups.values()]

    def _outputs(self) -> tuple[Definition, ...]:
        definitions = []
        seen = set()
        for name, expression in self.outputs.items():
            symbol = strip_broadcasts(expression)
            if is_leaf(symbol) or symbol in seen:
                # The quantity already has a symbol, so give the name in words
                latex = maths_text(split_units(name)[0])
                rhs = self.folder.fold_part(symbol)
            else:
                latex = self.names.latex(symbol, name)
                rhs = self.folder.fold(symbol, latex)
            seen.add(symbol)
            conditions = tuple(self._conditions_needed_by(rhs))
            definitions.append(Definition(latex, name, rhs, conditions))
        return tuple(definitions)

    def _definitions(self) -> dict[pybamm.Symbol, Definition]:
        """Every definition, including those that only conditions need."""
        folded = self.folder.definitions
        definitions: dict[pybamm.Symbol, Definition] = {}
        while len(definitions) < len(folded):
            for symbol, rhs in list(folded.items())[len(definitions) :]:
                conditions = tuple(self._conditions_needed_by(rhs))
                name = self.folder.named.get(symbol)
                if isinstance(symbol, pybamm.FunctionParameter):
                    name = symbol.name
                    # A derivative has a different label from its function
                    latex = rhs.label or ""
                else:
                    latex = self.names.latex(symbol)
                definitions[symbol] = Definition(latex, name, rhs, conditions)
        return definitions

    def _conditions_needed_by(self, folded: Folded) -> list[Condition]:
        """The conditions of the gradients in an expression, if not yet shown."""
        operands = [
            node.symbol.child
            for node in folded.pre_order()
            if isinstance(node.symbol, NEED_CONDITIONS) and node.label is None
        ]
        return self._boundary_conditions(operands)

    def _boundary_conditions(self, operands: list[pybamm.Symbol]) -> list[Condition]:
        conditions = []
        for operand in operands:
            key = self._condition_key(operand)
            if key is None or key in self._conditions_shown:
                continue
            self._conditions_shown.add(key)
            for side, condition in self.model.boundary_conditions[key].items():
                conditions.append(self._boundary_condition(operand, side, *condition))
        return conditions

    def _boundary_condition(
        self,
        operand: pybamm.Symbol,
        side: str,
        value: pybamm.Symbol,
        kind: str | tuple[str, pybamm.Symbol],
    ) -> Condition:
        ranges = self.domains.ranges(operand.domain)
        location = maths_text(side)
        coordinate = None
        if side in ("left", "right") and ranges:
            coordinate, start, end = ranges[0]
            limit = self._fold_limit(start if side == "left" else end)
            location = f"{coordinate} = {to_latex(limit)}"

        if isinstance(kind, tuple):
            flux = self.folder.fold_part(kind[1])
            self._limits.append(flux)
            lhs = to_latex(flux)
        else:
            quantity = self.folder.fold_part(operand)
            self._limits.append(quantity)
            lhs = to_latex(quantity)
            if quantity.label is None and kind != "Dirichlet":
                lhs = rf"\left({lhs}\right)"
            if kind == "Neumann":
                if coordinate is not None:
                    lhs = rf"\frac{{\partial {lhs}}}{{\partial {coordinate}}}"
                elif side in ("left", "right"):
                    lhs = rf"\nabla {lhs}"
                else:
                    lhs = rf"\nabla {lhs} \cdot \mathbf{{n}}"
        return Condition(
            lhs,
            self.folder.fold_part(pybamm.convert_to_symbol(value)),
            location,
            "boundary",
        )

    def _initial_condition(self, state: pybamm.Symbol) -> list[Condition]:
        value = self.initial_conditions.get(state)
        if value is None:
            return []
        kind = "initial" if state in self.rhs else "initial guess"
        rhs = self.folder.fold_part(value)
        return [Condition(self.names.latex(state), rhs, "t = 0", kind)]

    def _time_derivative(self, state: pybamm.Symbol) -> str:
        d = r"\mathrm{d}" if self.domains.is_point(state.domain) else r"\partial"
        return rf"\frac{{{d} {self.names.latex(state)}}}{{{d} t}}"

    def _region(self, state: pybamm.Symbol) -> str | None:
        if self.domains.is_point(state.domain):
            return None
        if not self.domains.ranges(state.domain):
            return maths_text(f"in {', '.join(state.domain)}")
        return r",\; ".join(
            f"{to_latex(self._fold_limit(start))} < {coordinate} < "
            f"{to_latex(self._fold_limit(end))}"
            for domains in state.domains.values()
            for coordinate, start, end in self.domains.ranges(domains)
        )

    def _fold_limit(self, limit: pybamm.Symbol) -> Folded:
        folded = self.folder.fold_part(limit)
        self._limits.append(folded)
        return folded

    @staticmethod
    def _displayed(*holders: Sequence[Equation | Definition]) -> list[Folded]:
        """The expressions of some equations or definitions and their conditions."""
        return [
            expression
            for group in holders
            for holder in group
            for expression in (holder.rhs, *(c.rhs for c in holder.conditions))
        ]

    def _reach(
        self,
        holders: Sequence[Equation | Definition],
        contents: Mapping[pybamm.Symbol, Definition],
    ) -> dict[pybamm.Symbol, None]:
        """
        The quantities that some equations lead to, each before those that it uses.
        """
        finished: list[pybamm.Symbol] = []
        seen: set[pybamm.Symbol] = set()

        def visit(expressions: list[Folded]) -> None:
            for expression in reversed(expressions):
                for node in reversed(list(expression.pre_order())):
                    symbol = node.symbol
                    if node.label is None or symbol not in contents or symbol in seen:
                        continue
                    seen.add(symbol)
                    visit(self._displayed([contents[symbol]]))
                    finished.append(symbol)

        visit(self._displayed(holders))
        return dict.fromkeys(reversed(finished))

    def _order(
        self,
        blocks: list[tuple[str, str | None, tuple[Equation, ...]]],
        outputs: tuple[Definition, ...],
        contents: Mapping[pybamm.Symbol, Definition],
    ) -> list[pybamm.Symbol]:
        """All quantities, each before those that it uses."""
        holders: list[Equation | Definition] = [
            equation for _, _, equations in blocks for equation in equations
        ]
        # Quantities that are only in notes, limits or regions come last
        return list(
            {
                **self._reach([*holders, *outputs], contents),
                **self._reach(list(contents.values()), contents),
                **dict.fromkeys(contents),
            }
        )

    def _variables(self, displayed: list[Folded]) -> tuple[VariableRow, ...]:
        rows: dict[pybamm.Symbol, VariableRow] = {}

        def add(symbol: pybamm.Symbol, name: str) -> None:
            latex = self.names.latex(symbol)
            rows.setdefault(symbol, VariableRow(latex, name, split_units(name)[1]))

        for state in [*self.rhs, *self.algebraic]:
            add(state, state.name)
        for node in self._nodes(displayed):
            symbol = node.symbol
            if isinstance(symbol, STATES):
                add(symbol, symbol.name)
            elif node.label is not None and symbol in self.folder.named:
                add(symbol, self.folder.named[symbol])
        return tuple(rows.values())

    def _nodes(self, displayed: list[Folded]) -> Iterator[Folded]:
        """Everything displayed on the page."""
        notes = [e for note in self.folder.notes for e in (note.shown, note.exact)]
        for expression in [*displayed, *self._limits, *notes]:
            yield from expression.pre_order()

    def _parameters(self, displayed: list[Folded]) -> tuple[ParameterRow, ...]:
        uses: dict[tuple[type, str], list[pybamm.Symbol]] = {}

        def add(symbol: pybamm.Symbol) -> None:
            key = (type(symbol), symbol.name)
            uses.setdefault(key, []).append(symbol)

        for node in self._nodes(displayed):
            if isinstance(node.symbol, PARAMETERS):
                add(node.symbol)
        on_page = len(uses)
        # The model does not list its parameters in a fixed order
        for _, (symbol, _) in sorted(self.model.get_parameter_info().items()):
            add(symbol)
        return tuple(
            self._parameter(_unique(symbols), used_on_page=index < on_page)
            for index, symbols in enumerate(uses.values())
        )

    def _parameter(
        self, symbols: list[pybamm.Symbol], used_on_page: bool
    ) -> ParameterRow:
        symbol = symbols[0]
        latex = self.names.latex(symbol)
        name, units = symbol.name, split_units(symbol.name)[1]
        if isinstance(symbol, pybamm.Constant):
            name, units = PHYSICAL_CONSTANTS.get(name, (name, ""))
            return ParameterRow(
                latex, name, units, "fixed", (), used_on_page, float(symbol.value)
            )
        kind: ParameterKind = "constant"
        if isinstance(symbol, pybamm.InputParameter):
            kind = "input"
        elif isinstance(symbol, pybamm.FunctionParameter):
            kind = "function"
        calls = [
            self._inputs(use)
            for use in symbols
            if isinstance(use, pybamm.FunctionParameter)
            and (use in self.folder.calls or not used_on_page)
        ]
        dependencies = tuple(dict.fromkeys(calls))
        return ParameterRow(latex, name, units, kind, dependencies, used_on_page)

    def _inputs(self, symbol: pybamm.FunctionParameter) -> tuple[tuple[str, str], ...]:
        """The LaTeX and the name of each input of a parameter function."""
        if symbol in self.folder.calls:
            latex = [to_latex(child) for child in self.folder.calls[symbol].children]
        else:
            latex = [self._known_symbol(child) for child in symbol.children]
        return tuple(zip(latex, symbol.input_names, strict=True))

    def _known_symbol(self, symbol: pybamm.Symbol) -> str:
        """The LaTeX of a quantity, or an empty string if it is not on the page."""
        symbol = strip_broadcasts(symbol)
        if is_leaf(symbol) or symbol in self.folder.definitions:
            return to_latex(self.folder.fold_part(symbol))
        return ""


def collect_page(
    model: pybamm.BaseModel,
    output_variables: Sequence[str] | None = None,
    symbols: Mapping[str, str] | None = None,
) -> Page:
    """
    Collect the contents of the page that shows a model's equations.

    Parameters
    ----------
    model : pybamm.BaseModel
        The model, before parameter values are applied to it.
    output_variables : sequence of str, optional
        The names of the output variables to show. By default, the voltage if the
        model has it.
    symbols : Mapping[str, str], optional
        LaTeX symbols to use, keyed by the name of the quantity.

    Returns
    -------
    Page
        The contents of the page.

    Raises
    ------
    pybamm.ModelError
        If the model has no equations, lacks an initial condition or has been
        processed.
    """
    return _Collector(model, output_variables, symbols).collect()
