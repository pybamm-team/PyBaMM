#
# Concatenation classes
#
from __future__ import annotations

import copy
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Self, TypeVar

import casadi
import numpy as np
import numpy.typing as npt
from scipy.sparse import vstack

import pybamm
from pybamm.util import is_sparse

if TYPE_CHECKING:  # pragma: no cover
    from pybamm.type_definitions import ChildValue, RustSymbols, SympyExpression

# private: ``concatenations`` is star-imported into pybamm
_Converted = TypeVar("_Converted")


class Concatenation(pybamm.Symbol):
    """
    A node in the expression tree representing a concatenation of symbols.

    Parameters
    ----------
    children : iterable of :class:`pybamm.Symbol`
        The symbols to concatenate
    """

    __slots__ = ("concatenation_function",)
    # np.concatenate, np.vstack or scipy vstack, chosen by the subclass
    concatenation_function: Callable[..., Any] | None
    _id_excluded_fields = ("concatenation_function",)

    # concat_fun is a numpy callable (np.concatenate / vstack), check_domain a
    # constructor flag -- both re-derived on construction, never serialised.
    _serialise_derived_params = frozenset({"concat_fun", "check_domain"})

    def __init__(
        self,
        *children: pybamm.Symbol,
        name: str | None = None,
        check_domain: bool = True,
        concat_fun: Callable[..., Any] | None = None,
    ) -> None:
        # The second condition checks whether this is the base Concatenation class
        # or a subclass of Concatenation
        # (ConcatenationVariable, NumpyConcatenation, ...)
        if all(isinstance(child, pybamm.Variable) for child in children) and issubclass(
            Concatenation, type(self)
        ):
            raise TypeError(
                "'ConcatenationVariable' should be used for concatenating 'Variable' "
                "objects. We recommend using the 'concatenation' function, which will "
                "automatically choose the best form."
            )
        if name is None:
            name = "concatenation"
        domains: dict[str, Sequence[str]]
        if check_domain:
            domains = self._combine_children_domains(children)
        else:
            domains = {"primary": []}
        self.concatenation_function = concat_fun

        super().__init__(name, children, domains=domains)

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """Creates a new Concatenation instance from a json object"""
        instance = cls.__new__(cls)

        # .get: base Concatenation and ConcatenationVariable default to None; Numpy/Domain
        # Concatenation still inject a value before calling super(), so unchanged.
        instance.concatenation_function = snippet.get("concat_fun")

        super(Concatenation, instance).__init__(
            snippet["name"], tuple(snippet["children"]), domains=snippet["domains"]
        )

        return instance

    def __str__(self) -> str:
        """See :meth:`pybamm.Symbol.__str__()`."""
        out = self.name + "("
        for child in self._children:
            out += f"{child!s}, "
        out = out[:-2] + ")"
        return out

    def _diff(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol._diff()`."""
        children_diffs = [child.diff(variable) for child in self._children]
        if len(children_diffs) == 1:
            diff = children_diffs[0]
        else:
            diff = self.__class__(*children_diffs)

        return diff

    def _combine_children_domains(
        self, children: Sequence[pybamm.Symbol]
    ) -> dict[str, Sequence[str]]:
        # combine domains from children
        domain: list[str] = []
        for child in children:
            if not isinstance(child, pybamm.Symbol):
                raise TypeError(f"{child} is not a pybamm symbol")
            child_domain = child._domains["primary"]
            if child_domain == []:
                raise pybamm.DomainError(
                    f"Cannot concatenate child '{child}' with empty domain"
                )
            if set(domain).isdisjoint(child_domain):
                domain += child_domain
            else:
                raise pybamm.DomainError("domain of children must be disjoint")

        auxiliary_domains = children[0]._domains
        for level, dom in auxiliary_domains.items():
            if level != "primary" and dom != []:
                for child in children[1:]:
                    if child._domains[level] not in [dom, []]:
                        raise pybamm.DomainError(
                            "children must have same or empty auxiliary domains"
                        )

        domains: dict[str, Sequence[str]] = {**auxiliary_domains, "primary": domain}

        return domains

    def _concatenation_evaluate(self, children_eval: list[ChildValue]) -> ChildValue:
        """See :meth:`Concatenation._concatenation_evaluate()`."""
        if len(children_eval) == 0:
            return np.array([])
        if self.concatenation_function is None:
            # Like an undiscretised Variable, so evaluate_ignoring_errors returns None
            raise NotImplementedError(
                f"{type(self).__name__} has no concatenation function until it is "
                "discretised"
            )
        return self.concatenation_function(children_eval)

    def evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict[str, Any] | str | None = None,
    ) -> ChildValue:
        """See :meth:`pybamm.Symbol.evaluate()`."""
        children_eval = [
            child.evaluate(t, y, y_dot, inputs) for child in self._children
        ]
        return self._concatenation_evaluate(children_eval)

    def create_copy(
        self,
        new_children: list[pybamm.Symbol] | None = None,
        perform_simplifications: bool = True,
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol.create_copy()`."""
        children = self._children_for_copying(new_children)

        return self._concatenation_new_copy(children, perform_simplifications)

    def _concatenation_new_copy(
        self, children: list[pybamm.Symbol], perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        """
        Creates a copy for the current concatenation class using the convenience
        function :meth:`concatenation` to perform simplifications based on the new
        children before creating the new copy.
        """
        if perform_simplifications:
            return concatenation(*children, name=self.name)
        else:
            return self.__class__(*children, name=self.name)

    def _concatenation_jac(
        self, children_jacs: Sequence[pybamm.Symbol]
    ) -> pybamm.Symbol:
        """Calculate the Jacobian of a concatenation."""
        raise NotImplementedError

    def _evaluate_for_shape(self) -> ChildValue:
        """See :meth:`pybamm.Symbol.evaluate_for_shape`"""
        if len(self._children) == 0:
            return np.array([])
        else:
            # Default: use np.concatenate
            concatenation_function = self.concatenation_function or np.concatenate
            return concatenation_function(
                [child.evaluate_for_shape() for child in self._children]
            )

    def is_constant(self) -> bool:
        """See :meth:`pybamm.Symbol.is_constant()`."""
        return all(child.is_constant() for child in self._children)

    def _sympy_operator(self, *children: SympyExpression) -> SympyExpression:
        """Apply appropriate SymPy operators."""
        import sympy

        concat_latex = tuple(map(sympy.latex, children))

        if self.print_name is not None:
            return sympy.Symbol(self.print_name)
        else:
            concat_str = r"\\".join(concat_latex)
            concat_sym = sympy.Symbol(r"\begin{cases}" + concat_str + r"\end{cases}")
            return concat_sym

    def to_equation(self) -> SympyExpression:
        """Convert the node and its subtree into a SymPy equation."""
        eq_list = []
        for child in self._children:
            eq = child.to_equation()
            eq_list.append(eq)
        return self._sympy_operator(*eq_list)


class NumpyConcatenation(Concatenation):
    """
    A node in the expression tree representing a concatenation of equations, when we
    *don't* care about domains. The class :class:`pybamm.DomainConcatenation`, which
    *is* careful about domains and uses broadcasting where appropriate, should be used
    whenever possible instead.

    Upon evaluation, equations are concatenated using numpy concatenation.

    Parameters
    ----------
    children : iterable of :class:`pybamm.Symbol`
        The equations to concatenate
    """

    __slots__ = ()

    def __init__(self, *children: pybamm.Symbol) -> None:
        # Turn objects that evaluate to scalars to objects that evaluate to vectors,
        # so that we can concatenate them
        vector_children = [
            child * pybamm.Vector([1]) if child.evaluates_to_number() else child
            for child in children
        ]
        super().__init__(
            *vector_children,
            name="numpy_concatenation",
            check_domain=False,
            concat_fun=np.concatenate,
        )

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.Concatenation._from_json()`."""

        snippet["name"] = "numpy_concatenation"
        snippet["concat_fun"] = np.concatenate

        instance = super()._from_json(snippet)

        return instance

    def _to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[pybamm.Symbol, casadi.MX],
    ) -> casadi.MX:
        """See :meth:`pybamm.Symbol._to_casadi()`."""
        converted_children = self._children_to_casadi(
            t, y, y_dot, inputs, casadi_symbols
        )
        return casadi.vertcat(*converted_children)

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        converted_children = [
            self._child_to_rust(child, graph, rust_symbols) for child in self.children
        ]
        return graph.concat(converted_children)

    @staticmethod
    def _child_to_rust(
        child: pybamm.Symbol,
        graph: pybamm.rust.ExprGraph,
        rust_symbols: RustSymbols,
    ) -> pybamm.rust.Expr:
        """
        Allocate ``child`` into a Rust graph, without the column that holds a scalar.

        Rust has no column shape, so ``Vector([c])`` lowers as the scalar ``c`` and
        ``Vector([1]) * value`` as ``value``.
        """
        if isinstance(child, pybamm.Vector) and child.size == 1:
            return graph.scalar(float(child.entries[0, 0]))
        if isinstance(child, pybamm.Multiplication):
            one, value = child.children
            if (
                isinstance(one, pybamm.Vector)
                and one.size == 1
                and one.entries[0, 0] == 1
                and value.evaluates_to_number()
            ):
                return value._to_rust_inner(graph, rust_symbols)
        return child._to_rust_inner(graph, rust_symbols)

    def _concatenation_jac(
        self, children_jacs: Sequence[pybamm.Symbol]
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Concatenation.concatenation_jac()`."""
        children = self._children
        if len(children) == 0:
            return pybamm.Scalar(0)
        else:
            return SparseStack(*children_jacs)

    def _concatenation_new_copy(
        self,
        children: list[pybamm.Symbol],
        perform_simplifications: bool = True,
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Concatenation._concatenation_new_copy()`."""
        if perform_simplifications:
            return numpy_concatenation(*children)
        else:
            raise NotImplementedError(
                f"{self.__class__.__name__} should always be copied using "
                "simplification checks"
            )


class DomainConcatenation(Concatenation):
    """
    A node in the expression tree representing a concatenation of symbols, being
    careful about domains.

    It is assumed that each child has a domain, and the final concatenated vector will
    respect the sizes and ordering of domains established in mesh keys

    Parameters
    ----------

    children : iterable of :class:`pybamm.Symbol`
        The symbols to concatenate

    full_mesh : :class:`pybamm.Mesh`
        The underlying mesh for discretisation, used to obtain the number of mesh points
        in each domain.

    copy_this : :class:`pybamm.DomainConcatenation` (optional)
        if provided, this class is initialised by copying everything except the children
        from `copy_this`. `mesh` is not used in this case
    """

    __slots__ = (
        "_children_slices",
        "_full_mesh",
        "_size",
        "_slices",
        "secondary_dimensions_npts",
    )
    _full_mesh: pybamm.Mesh
    _size: int
    _slices: defaultdict[str, list[slice]]
    _children_slices: list[defaultdict[str, list[slice]]]
    secondary_dimensions_npts: int
    # the slices and sizes are derived from the children and the mesh
    _id_excluded_fields = (
        "_full_mesh",
        "_slices",
        "_children_slices",
        "_size",
        "secondary_dimensions_npts",
    )

    # full_mesh is a construction input used only to derive slices/size; those are
    # serialised directly and _from_json never re-stores the mesh, so it is not
    # itself serialised (copy_this is defaulted-and-unstored, covered by the guard
    # grace).
    _serialise_derived_params = Concatenation._serialise_derived_params | frozenset(
        {"full_mesh"}
    )

    def __init__(
        self,
        children: Sequence[pybamm.Symbol],
        full_mesh: pybamm.Mesh,
        copy_this: pybamm.DomainConcatenation | None = None,
    ) -> None:
        # Convert any constant symbols in children to a Vector of the right size for
        # concatenation
        children = list(children)

        # Allow the base class to sort the domains into the correct order
        super().__init__(*children, name="domain_concatenation")

        if copy_this is None:
            # store mesh
            self._full_mesh = full_mesh

            # create dict of domain => slice of final vector
            self.secondary_dimensions_npts = self._get_auxiliary_domain_repeats(
                self._domains
            )
            self._slices = self.create_slices(self)

            # store size of final vector
            self._size = self._slices[self._domains["primary"][-1]][-1].stop

            # create disc of domain => slice for each child
            self._children_slices = [
                self.create_slices(child) for child in self._children
            ]
        else:
            self._full_mesh = copy.copy(copy_this._full_mesh)
            self._slices = copy.copy(copy_this._slices)
            self._size = copy.copy(copy_this._size)
            self._children_slices = copy.copy(copy_this._children_slices)
            self.secondary_dimensions_npts = copy_this.secondary_dimensions_npts

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """See :meth:`pybamm.Concatenation._from_json()`."""

        snippet["name"] = "domain_concatenation"
        snippet["concat_fun"] = None

        instance = super()._from_json(snippet)

        def repack_defaultDict(
            slices: dict[str, list[dict[str, int | None]]],
        ) -> defaultdict[str, list[slice]]:
            packed: defaultdict[str, list[slice]] = defaultdict(list)
            for domain, sls in slices.items():
                packed[domain] = [slice(s["start"], s["stop"], s["step"]) for s in sls]
            return packed

        return instance._replace(
            _size=snippet["size"],
            _slices=repack_defaultDict(snippet["slices"]),
            _children_slices=[
                repack_defaultDict(s) for s in snippet["children_slices"]
            ],
            secondary_dimensions_npts=snippet["secondary_dimensions_npts"],
        )

    def _get_auxiliary_domain_repeats(
        self, auxiliary_domains: Mapping[str, Sequence[str]]
    ) -> int:
        """Helper method to read the 'auxiliary_domain' meshes."""
        mesh_pts = 1
        for level, dom in auxiliary_domains.items():
            if level != "primary" and dom != []:
                mesh_pts *= self.full_mesh[dom].npts
        return mesh_pts

    @property
    def full_mesh(self) -> pybamm.Mesh:
        return self._full_mesh

    def create_slices(self, node: pybamm.Symbol) -> defaultdict[str, list[slice]]:
        slices: defaultdict[str, list[slice]] = defaultdict(list)
        start = 0
        end = 0
        second_pts = self._get_auxiliary_domain_repeats(self._domains)
        if second_pts != self.secondary_dimensions_npts:
            raise ValueError(
                """Concatenation and children must have the same number of
                points in secondary dimensions"""
            )
        for _ in range(second_pts):
            for dom in node._domains["primary"]:
                end += self.full_mesh[dom].npts
                slices[dom].append(slice(start, end))
                start = end
        return slices

    def _concatenation_evaluate(self, children_eval: list[ChildValue]) -> ChildValue:
        """See :meth:`Concatenation._concatenation_evaluate()`."""
        # preallocate vector
        vector = np.empty((self._size, 1))

        # loop through domains of children writing subvectors to final vector
        for child_vector, slices in zip(
            children_eval, self._children_slices, strict=True
        ):
            if not isinstance(child_vector, np.ndarray):
                message = (
                    "a domain concatenation only concatenates arrays, not "
                    f"{type(child_vector).__name__}"
                )
                try:
                    child_vector = np.asarray(child_vector, dtype=float)
                except (TypeError, ValueError) as error:
                    raise pybamm.ModelError(message) from error
                if child_vector.ndim == 0:
                    raise pybamm.ModelError(message)
            for child_dom, child_slice in slices.items():
                for i, _slice in enumerate(child_slice):
                    vector[self._slices[child_dom][i]] = child_vector[_slice]

        return vector

    def _ordered_child_pieces(
        self,
        children: Sequence[_Converted],
        take: Callable[[_Converted, int, int], _Converted],
    ) -> list[_Converted]:
        """
        Cut the converted children into the pieces this concatenation interleaves.

        Parameters
        ----------
        children : sequence
            The converted children, in the order of :attr:`children`.
        take : callable
            ``take(child, start, stop)`` returns entries ``start`` to ``stop`` of a
            converted child.

        Returns
        -------
        list
            The pieces, in the order they appear in the concatenated vector.
        """
        pieces: list[_Converted] = []
        for i in range(self.secondary_dimensions_npts):
            row: list[tuple[int, _Converted]] = []
            for child, slices in zip(children, self._children_slices, strict=True):
                for child_dom, child_slice in slices.items():
                    piece = take(child, child_slice[i].start, child_slice[i].stop)
                    row.append((self._slices[child_dom][i].start, piece))
            row.sort(key=itemgetter(0))
            pieces.extend(piece for _, piece in row)
        return pieces

    def _to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[pybamm.Symbol, casadi.MX],
    ) -> casadi.MX:
        """See :meth:`pybamm.Symbol._to_casadi()`."""
        converted_children = self._children_to_casadi(
            t, y, y_dot, inputs, casadi_symbols
        )
        pieces = self._ordered_child_pieces(
            converted_children, lambda child, start, stop: child[start:stop]
        )
        return casadi.vertcat(*pieces)

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        converted_children = self._children_to_rust(graph, rust_symbols)
        return graph.concat(self._ordered_child_pieces(converted_children, graph.index))

    def _concatenation_jac(
        self, children_jacs: Sequence[pybamm.Symbol]
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Concatenation.concatenation_jac()`."""
        # note that this assumes that the children are in the right order and only have
        # one domain each
        jacs = []
        for i in range(self.secondary_dimensions_npts):
            for child_jac, slices in zip(
                children_jacs, self._children_slices, strict=True
            ):
                if len(slices) > 1:
                    raise NotImplementedError(
                        """jacobian only implemented for when each child has
                        a single domain"""
                    )
                child_slice = next(iter(slices.values()))
                jacs.append(pybamm.Index(child_jac, child_slice[i]))
        return SparseStack(*jacs)

    def _concatenation_new_copy(
        self, children: list[pybamm.Symbol], perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Concatenation._concatenation_new_copy()`."""
        if perform_simplifications:
            return simplified_domain_concatenation(
                children, self.full_mesh, copy_this=self
            )
        else:
            return DomainConcatenation(children, self.full_mesh, copy_this=self)

    def to_json(self) -> dict[str, Any]:
        """
        Method to serialise a DomainConcatenation object into JSON.
        """

        def unpack_defaultDict(
            slices: Mapping[str, Sequence[slice]],
        ) -> dict[str, list[dict[str, int | None]]]:
            unpacked: dict[str, list[dict[str, int | None]]] = {}
            for domain, sls in slices.items():
                unpacked[domain] = [
                    {"start": s.start, "stop": s.stop, "step": s.step} for s in sls
                ]
            return unpacked

        json_dict = {
            "name": self.name,
            "domains": self.domains,
            "slices": unpack_defaultDict(self._slices),
            "size": self._size,
            "children_slices": [
                unpack_defaultDict(child_slice) for child_slice in self._children_slices
            ],
            "secondary_dimensions_npts": self.secondary_dimensions_npts,
        }

        return json_dict


class SparseStack(Concatenation):
    """
    A node in the expression tree representing a concatenation of sparse
    matrices. As with NumpyConcatenation, we *don't* care about domains.
    The class :class:`pybamm.DomainConcatenation`, which *is* careful about
    domains and uses broadcasting where appropriate, should be used whenever
    possible instead.

    Parameters
    ----------
    children : iterable of :class:`Concatenation`
        The equations to concatenate
    """

    __slots__ = ()

    def __init__(self, *children: pybamm.Symbol, name: str = "sparse_stack") -> None:
        symbols = list(children)
        if not any(is_sparse(child.evaluate_for_shape()) for child in symbols):
            concatenation_function = np.vstack
        else:
            concatenation_function = vstack
        super().__init__(
            *symbols,
            name=name,
            check_domain=False,
            concat_fun=concatenation_function,
        )

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        # Route through __init__ so concatenation_function (np.vstack / scipy vstack)
        # is re-derived from the children; the tolerant base would set it to None.
        return cls(*snippet["children"])

    def _to_casadi(
        self,
        t: casadi.MX | float | None,
        y: casadi.MX | None,
        y_dot: casadi.MX | None,
        inputs: dict[str, Any],
        casadi_symbols: dict[pybamm.Symbol, casadi.MX],
    ) -> casadi.MX:
        """See :meth:`pybamm.Symbol._to_casadi()`."""
        converted_children = self._children_to_casadi(
            t, y, y_dot, inputs, casadi_symbols
        )
        return casadi.vertcat(*converted_children)

    def _to_rust(
        self, graph: pybamm.rust.ExprGraph, rust_symbols: RustSymbols
    ) -> pybamm.rust.Expr:
        converted_children = self._children_to_rust(graph, rust_symbols)
        return graph.concat(converted_children)

    def _concatenation_new_copy(
        self, children: list[pybamm.Symbol], perform_simplifications: bool = True
    ) -> pybamm.Symbol:
        """See :meth:`pybamm.Concatenation._concatenation_new_copy()`."""
        return SparseStack(*children)


class ConcatenationVariable(Concatenation):
    """A Variable representing a concatenation of variables."""

    # scale, reference and bounds are derived from the children, not inputs
    __slots__ = ("_bounds", "_reference", "_scale")
    _bounds: tuple[pybamm.Symbol, pybamm.Symbol]
    _reference: pybamm.Symbol
    _scale: pybamm.Symbol
    print_name: str | None

    @property
    def scale(self) -> pybamm.Symbol:
        """The scale of the concatenated variable."""
        return self._scale

    @property
    def reference(self) -> pybamm.Symbol:
        """The reference value of the concatenated variable."""
        return self._reference

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        # go through the constructor so scale, reference and bounds are derived
        return cls(*snippet["children"], name=snippet["name"])

    def __init__(self, *children: pybamm.Variable, name: str | None = None) -> None:
        # The name and print name start from the first two children's
        if len(children) < 2:
            raise TypeError(
                "ConcatenationVariable requires at least two children, but got "
                f"{len(children)}"
            )
        if name is None:
            # Name is the intersection of the children names (should usually make sense
            # if the children have been named consistently)
            name = intersect(children[0].name, children[1].name)
            for child in children[2:]:
                name = intersect(name, child.name)
            if len(name) == 0:
                name = None
            # name is unchanged if its length is 1
            elif len(name) > 1:
                name = name[0].capitalize() + name[1:]

        if all(child.scale == children[0].scale for child in children):
            self._scale = children[0].scale
        else:
            raise ValueError("Cannot concatenate symbols with different scales")
        if all(child.reference == children[0].reference for child in children):
            self._reference = children[0].reference
        else:
            raise ValueError("Cannot concatenate symbols with different references")
        if all(child.bounds[0] == children[0].bounds[0] for child in children) and all(
            child.bounds[1] == children[0].bounds[1] for child in children
        ):
            self._bounds = children[0].bounds
        else:
            raise ValueError("Cannot concatenate symbols with different bounds")
        super().__init__(*children, name=name)

        raw_print_names = [child._raw_print_name for child in children]
        print_names = [name for name in raw_print_names if name is not None]
        if len(print_names) < len(raw_print_names):
            # A child without a print name has nothing to share
            print_name = None
        else:
            print_name = intersect(print_names[0], print_names[1])
            for child_print_name in print_names[2:]:
                print_name = intersect(print_name, child_print_name)
            print_name = print_name.removesuffix("_")

        self.print_name = print_name

    def _diff(self, variable: pybamm.Symbol) -> pybamm.Symbol:
        """See :meth:`pybamm.Symbol._diff()`."""
        # The derivatives are not variables, so they make a plain concatenation
        return concatenation(*[child.diff(variable) for child in self.children])

    @property
    def bounds(self) -> tuple[pybamm.Symbol, pybamm.Symbol]:
        """Physical bounds on the variable."""
        return self._bounds


def substrings(s: str) -> Iterator[str]:
    for i in range(len(s)):
        for j in range(i, len(s)):
            yield s[i : j + 1]


def intersect(s1: str, s2: str) -> str:
    # find all the common strings between two strings
    all_intersects = set(substrings(s1)) & set(substrings(s2))
    # intersect is the longest such intercept
    if len(all_intersects) == 0:
        return ""
    intersect: str = max(all_intersects, key=len)
    # remove leading and trailing white space
    return intersect.lstrip().rstrip()


def simplified_concatenation(
    *children: pybamm.Symbol | None, name: str | None = None
) -> pybamm.Symbol:
    """Perform simplifications on a concatenation."""
    # remove children that are None
    present = [child for child in children if child is not None]
    # Simplify concatenation of broadcasts all with the same child to a single
    # broadcast across all domains
    if len(present) == 0:
        raise ValueError("Cannot create empty concatenation")
    elif len(present) == 1:
        return present[0]
    elif all(isinstance(child, pybamm.Variable) for child in present):
        variables = [child for child in present if isinstance(child, pybamm.Variable)]
        return pybamm.ConcatenationVariable(*variables, name=name)
    else:
        # Create Concatenation to easily read domains
        concat = Concatenation(*present, name=name)
        first = present[0]
        if isinstance(first, pybamm.Broadcast) and all(
            isinstance(child, pybamm.Broadcast) and child.child == first.child
            for child in present
        ):
            unique_child = first.orphans[0]
            if isinstance(first, pybamm.PrimaryBroadcast):
                return pybamm.PrimaryBroadcast(
                    unique_child, concat._domains["primary"], name=name
                )
            else:
                return pybamm.FullBroadcast(
                    unique_child, broadcast_domains=concat._domains, name=name
                )
        else:
            return concat


def concatenation(
    *children: pybamm.Symbol | None, name: str | None = None
) -> pybamm.Symbol:
    """Helper function to create concatenations."""
    # TODO: add option to turn off simplifications
    return simplified_concatenation(*children, name=name)


def simplified_numpy_concatenation(*children: pybamm.Symbol) -> pybamm.Symbol:
    """Perform simplifications on a numpy concatenation."""
    # Turn a concatenation of concatenations into a single concatenation
    new_children: list[pybamm.Symbol] = []
    for child in children:
        # extract any children from numpy concatenation
        if isinstance(child, NumpyConcatenation):
            new_children.extend(child.orphans)
        else:
            new_children.append(child)
    return pybamm.simplify_if_constant(NumpyConcatenation(*new_children))


def numpy_concatenation(*children: pybamm.Symbol) -> pybamm.Symbol:
    """Helper function to create numpy concatenations."""
    # TODO: add option to turn off simplifications
    return simplified_numpy_concatenation(*children)


def simplified_domain_concatenation(
    children: list[pybamm.Symbol],
    mesh: pybamm.Mesh,
    copy_this: DomainConcatenation | None = None,
) -> pybamm.Symbol:
    """Perform simplifications on a domain concatenation."""
    # Create the DomainConcatenation to read domain and child domain
    concat = DomainConcatenation(children, mesh, copy_this=copy_this)
    # Simplify Concatenation of StateVectors to a single StateVector
    # The StateVectors must cover their combined span exactly once
    sv_children = [child for child in children if isinstance(child, pybamm.StateVector)]
    if len(sv_children) == len(children):
        first_start = sv_children[0].y_slices[0].start
        last_stop = sv_children[-1].y_slices[-1].stop
        ranges = sorted(
            (y_slice.start or 0, y_slice.stop)
            for child in sv_children
            for y_slice in child.y_slices
        )
        if pybamm.expression_tree.state_vector.ranges_tile(
            ranges, first_start, last_stop
        ):
            return pybamm.StateVector(
                slice(first_start, last_stop), domains=concat._domains
            )

    return pybamm.simplify_if_constant(concat)


def domain_concatenation(
    children: list[pybamm.Symbol], mesh: pybamm.Mesh
) -> pybamm.Symbol:
    """Helper function to create domain concatenations."""
    # TODO: add option to turn off simplifications
    return simplified_domain_concatenation(children, mesh)
