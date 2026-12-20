#
# Parameter classes
#
from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from typing import Any, Literal, Self

import numpy as np

import pybamm
from pybamm.expression_tree.symbol import _ImmutableSequence
from pybamm.type_definitions import ChildValue, Numeric, SympyExpression


class InputNames(_ImmutableSequence):
    """An immutable list of a function parameter's input names."""

    __slots__ = ()
    _immutable_message = (
        "Function parameter input names are immutable; construct a new "
        "FunctionParameter with the desired inputs"
    )


class Parameter(pybamm.Symbol):
    """
    A node in the expression tree representing a parameter.

    This node will be replaced by a :class:`pybamm.Scalar` node

    Parameters
    ----------

    name : str
        name of the node
    """

    __slots__ = ()

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> pybamm.Parameter:
        """See :meth:`pybamm.Symbol.create_copy()`."""
        return Parameter(self.name)

    def _evaluate_for_shape(self) -> float:
        """
        Returns the scalar 'NaN' to represent the shape of a parameter.
        See :meth:`pybamm.Symbol.evaluate_for_shape()`
        """
        return np.nan

    def is_constant(self) -> Literal[False]:
        """See :meth:`pybamm.Symbol.is_constant()`."""
        # Parameter is not constant since it can become an InputParameter
        return False

    def to_equation(self) -> SympyExpression:
        """Convert the node and its subtree into a SymPy equation."""
        import sympy

        if self.print_name is not None:
            return sympy.Symbol(self.print_name)
        else:
            return sympy.Symbol(self.name)

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "domains": self.domains}

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        return cls(snippet["name"])


PostProcessorKey = Callable[..., "pybamm.Symbol"] | tuple[type[object], int] | None


def _post_processor_identity(
    post_processor: Callable[..., pybamm.Symbol] | None,
) -> PostProcessorKey:
    """
    Return ``post_processor``, or ``(type, id)`` of it if it cannot be hashed.
    """
    try:
        hash(post_processor)
    except TypeError:
        return (type(post_processor), id(post_processor))
    return post_processor


class FunctionParameter(pybamm.Symbol):
    """
    A node in the expression tree representing a function parameter.

    This node will be replaced by a :class:`pybamm.Function` node if a callable function
    is passed to the parameter values, and otherwise (in some rarer cases, such as
    constant current) a :class:`pybamm.Scalar` node.

    Parameters
    ----------

    name : str
        name of the node
    inputs : dict
        A dictionary with string keys and :class:`pybamm.Symbol` values representing
        the function inputs. The string keys should provide a reasonable description
        of what the input to the function is
        (e.g. "Electrolyte concentration [mol.m-3]")
    diff_variable : :class:`pybamm.Symbol`, optional
        if diff_variable is specified, the FunctionParameter node will be replaced by a
        :class:`pybamm.Function` and then differentiated with respect to diff_variable.
        Default is None.
    print_name : str, optional
        The name to show when printing. Default is 'calculate', in which case the name
        is calculated using sys._getframe().
    post_processor : callable, optional
        A callable that takes a pybamm.Symbol and returns a pybamm.Symbol. If provided,
        it will be applied to the function output after the function is evaluated during
        parameter processing. This can be used to apply regularisation or other
        transformations. The post-processor is part of the parameter's identity, so
        parameters that differ only in their post-processor have different ids. To
        give equal parameters equal ids, it should define value equality
        (``__eq__`` and ``__hash__``); an unhashable post-processor is identified
        by the object itself. Default is None.
    """

    __slots__ = (
        "_input_names",
        "_post_processor_key",
        "diff_variable",
        "post_processor",
    )
    print_name: str | None
    _leaf_fields = ("diff_variable",)
    # the post-processor takes part in the id through _post_processor_key
    _id_excluded_fields = ("post_processor",)

    def __init__(
        self,
        name: str,
        inputs: Mapping[str, pybamm.Symbol | Numeric],
        diff_variable: pybamm.Symbol | None = None,
        print_name: str | None = "calculate",
        post_processor: Callable[..., pybamm.Symbol] | None = None,
    ) -> None:
        # assign diff variable
        self.diff_variable: pybamm.Symbol | None = diff_variable
        self.post_processor: Callable[..., pybamm.Symbol] | None = post_processor
        self._post_processor_key: PostProcessorKey = _post_processor_identity(
            post_processor
        )
        # Turn numbers into scalars
        children_list: list[pybamm.Symbol] = [
            pybamm.Scalar(child)
            if isinstance(child, float | int | np.number)
            else child
            for child in inputs.values()
        ]

        domains = self._combine_children_domains(children_list)
        super().__init__(name, children=children_list, domains=domains)

        self._input_names = InputNames(self._check_input_names(list(inputs.keys())))

        # Use the inspect module to find the function's "short name" from the
        # Parameters module that called it
        if print_name != "calculate":
            self.print_name = print_name
        else:
            frame = sys._getframe().f_back
            if frame is not None:
                print_name = frame.f_code.co_name
                if print_name.startswith("_"):
                    self.print_name = None
                else:
                    try:
                        parent_param = frame.f_locals["self"]
                    except KeyError:
                        parent_param = None
                    if (
                        hasattr(parent_param, "domain")
                        and parent_param.domain is not None
                    ):
                        # add "_n" or "_s" or "_p" if this comes from a Parameter class with
                        # a domain
                        d = parent_param.domain[0]
                        print_name += f"_{d}"
                    self.print_name = print_name

    def print_input_names(self) -> None:
        if self._input_names:
            for inp in self._input_names:
                print(inp)

    @property
    def input_names(self) -> InputNames:
        """The names of the function's inputs, as an immutable list."""
        return self._input_names

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        names = state.get("_input_names")
        if names is not None and type(names) is not InputNames:
            # pickled when input names were stored as plain lists
            object.__setattr__(self, "_input_names", InputNames(names))
        # an unpickled post-processor is a new object, and older pickles have no
        # key, so it is rebuilt
        post_processor = getattr(self, "post_processor", None)
        object.__setattr__(
            self, "_post_processor_key", _post_processor_identity(post_processor)
        )

    @staticmethod
    def _check_input_names(inp: list[str]) -> list[str]:
        if inp:
            if inp.__class__ is list:
                for i in inp:
                    if i.__class__ is not str:
                        raise TypeError(
                            "Inputs must be a provided as"
                            + "a dictionary of the form:"
                            + "{{str: :class:`pybamm.Symbol`}}"
                        )
            else:
                raise TypeError(
                    "Inputs must be a provided as"
                    + " a dictionary of the form:"
                    + "{{str: :class:`pybamm.Symbol`}}"
                )

        return inp

    def diff(self, variable: pybamm.Symbol) -> pybamm.FunctionParameter:
        """See :meth:`pybamm.Symbol.diff()`."""
        # return a new FunctionParameter, that knows it will need to be differentiated
        # when the parameters are set
        children_list = self._children
        input_names = self._input_names

        input_dict = {input_names[i]: children_list[i] for i in range(len(input_names))}

        return FunctionParameter(
            self.name,
            input_dict,
            diff_variable=variable,
            # A parameter without a print name (e.g. one made inside a private
            # helper) stays without one; to_equation falls back to the name
            print_name=None if self.print_name is None else self.print_name + "'",
            post_processor=self.post_processor,
        )

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> FunctionParameter:
        """See :meth:`pybamm.Symbol.create_copy()`."""

        children = self._children_for_copying(new_children)
        input_dict = dict(zip(self._input_names, children, strict=True))

        return FunctionParameter(
            self.name,
            input_dict,
            diff_variable=self.diff_variable,
            print_name=self.print_name,
            post_processor=self.post_processor,
        )

    def _evaluate_for_shape(self) -> ChildValue:
        """
        Returns the sum of the evaluated children
        See :meth:`pybamm.Symbol.evaluate_for_shape()`
        """
        # add 1e-300 to avoid division by zero
        return sum(child.evaluate_for_shape() for child in self._children) + 1e-300

    def to_equation(self) -> SympyExpression:
        """Convert the node and its subtree into a SymPy equation."""
        import sympy

        if self.print_name is not None:
            return sympy.Symbol(self.print_name)
        elif self.diff_variable is not None:
            return sympy.Symbol(self.name + "'")
        else:
            return sympy.Symbol(self.name)

    # inputs -> children + input_names; diff_variable, post_processor -> trailing
    # children flagged by has_diff_variable / has_post_processor.
    _serialise_derived_params = frozenset({"inputs", "diff_variable", "post_processor"})

    def to_json(self) -> dict[str, Any]:
        children = list(self._children)
        if self.diff_variable is not None:
            children.append(self.diff_variable)
        node: dict[str, Any] = {
            "name": self.name,
            "domains": self.domains,
            "input_names": list(self.input_names),
            "print_name": self.print_name,
            "has_diff_variable": self.diff_variable is not None,
            "children": children,
        }
        if self.post_processor is not None:
            children.append(self.post_processor)
            node["has_post_processor"] = True
        return node

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        if "input_names" in snippet:
            # Kernel-era shape: inputs carried as children keyed by input_names;
            # diff_variable is the trailing child when present.
            names = snippet["input_names"]
            children = snippet["children"]
            inputs = {names[i]: children[i] for i in range(len(names))}
            extra = iter(children[len(names) :])
            diff_variable = next(extra) if snippet["has_diff_variable"] else None
            post_processor = (
                next(extra) if snippet.get("has_post_processor", False) else None
            )
            print_name = snippet["print_name"]
        else:
            # Legacy compact shape: inputs is a name->node dict and diff_variable a
            # node (or None), both undecoded since they are not in "children".
            from pybamm.expression_tree.operations.serialise_kernel import decode

            inputs = {k: decode(v) for k, v in snippet["inputs"].items()}
            diff_variable = snippet.get("diff_variable")
            if diff_variable is not None:
                diff_variable = decode(diff_variable)
            post_processor = None
            # Legacy reused the parameter name as print_name to avoid leaking the
            # serialiser frame name into displays.
            print_name = snippet["name"]
        return cls(
            snippet["name"],
            inputs,
            diff_variable=diff_variable,
            print_name=print_name,
            post_processor=post_processor,
        )
