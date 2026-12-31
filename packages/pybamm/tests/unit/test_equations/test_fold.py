"""Tests for folding expression trees."""

import numpy as np
import pytest

import pybamm
from pybamm.equations.fold import MAX_SIZE, Folder
from pybamm.equations.names import SymbolNames
from pybamm.equations.typeset import to_latex
from pybamm.parameters.lithium_ion_parameters import U_asymptotes

from .shared import assert_lossless, folded_size


def make_folder(*roots, variables=None):
    return Folder(variables or {}, SymbolNames({}, {}), roots)


def model_roots(model):
    return [*model.rhs.values(), *model.algebraic.values()]


class TestFolder:
    def test_named_quantity_becomes_definition(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        root = 2 * a + b
        folder = make_folder(root, variables={"Flux [A]": 2 * a})
        assert to_latex(folder.fold(root)) == r"\text{Flux} + b"
        assert list(folder.definitions) == [2 * a]
        assert to_latex(folder.definitions[2 * a]) == "2 a"

    def test_named_quantity_is_not_defined_as_itself(self):
        a = pybamm.Variable("a")
        folder = make_folder(2 * a, variables={"Flux [A]": 2 * a})
        assert to_latex(folder.fold(2 * a)) == "2 a"

    def test_name_with_units_is_preferred(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        names = {"Plain": 2 * a, "With units [A]": 2 * a}
        folder = make_folder(2 * a + b, variables=names)
        assert "With units" in to_latex(folder.fold(2 * a + b))

    def test_print_name_does_not_hide_contents(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        flux = a * b
        flux.print_name = "j"
        root = flux + a
        folder = make_folder(root)
        assert "j" in to_latex(folder.fold(root))
        assert to_latex(folder.definitions[flux]) == "a b"

    def test_function_argument_limit_is_a_note(self):
        c, a = pybamm.Variable("c"), pybamm.Variable("a")
        limited = pybamm.maximum(c, 10)
        root = a * pybamm.FunctionParameter("D", {"c": limited}, print_name="D")
        folder = make_folder(root)
        folder.fold(root)
        assert [(n.kind, n.solved) for n in folder.notes] == [("limit", limited)]
        assert to_latex(folder.notes[0].shown) == "c"
        assert "max" in to_latex(folder.notes[0].exact)

    def test_limits_say_where_they_apply(self):
        c = pybamm.Variable("c")

        def function(name, limit):
            inputs = {"c": pybamm.maximum(c, limit)}
            return pybamm.FunctionParameter(name, inputs, print_name=name)

        root = function("D", 10) * function("K", 20)
        folder = make_folder(root)
        folder.fold(root)
        assert {note.within for note in folder.notes} == {"D", "K"}

    def test_gradient_is_not_given_a_name(self):
        c = pybamm.Variable("c", domain="separator")
        root = 2 * pybamm.grad(c)
        folder = make_folder(root, variables={"Gradient of c [m-1]": pybamm.grad(c)})
        assert to_latex(folder.fold(root)) == r"2 \nabla c"

    def test_two_sided_limit_is_one_note(self):
        c, a = pybamm.Variable("c"), pybamm.Variable("a")
        limited = pybamm.maximum(pybamm.minimum(c, 0.9), 0.1)
        root = a * pybamm.FunctionParameter("D", {"c": limited}, print_name="D")
        folder = make_folder(root)
        folder.fold(root)
        assert [note.solved for note in folder.notes] == [limited]

    def test_tolerance_limit_is_a_note(self):
        c = pybamm.Variable("c")
        limited = pybamm.maximum(c, pybamm.settings.tolerances["chi__c_e"])
        root = 1 / limited
        folder = make_folder(root)
        assert to_latex(folder.fold(root)) == r"\frac{1}{c}"
        assert [note.kind for note in folder.notes] == ["limit"]

    def test_limits_in_the_model_stay(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        root = b * pybamm.maximum(a, 10) + pybamm.minimum(a, 0.01)
        folder = make_folder(root)
        latex = to_latex(folder.fold(root))
        assert "max" in latex
        assert "min" in latex
        assert folder.notes == []

    def test_interpolants_are_told_apart(self):
        a = pybamm.Variable("a")
        x = np.linspace(0, 1, 5)
        first = pybamm.Interpolant(x, 1 + x, a)
        second = pybamm.Interpolant(x, 2 + x**2, a)
        root = first / second
        assert to_latex(make_folder(root).fold(root)) == (
            r"\frac{\text{interpolant}_{1}\left(a\right)}"
            r"{\text{interpolant}_{2}\left(a\right)}"
        )

    def test_interpolant_keeps_its_name(self):
        x = np.linspace(0, 1, 5)
        root = 2 * pybamm.Interpolant(x, x, pybamm.Variable("a"), name="100% data")
        latex = to_latex(make_folder(root).fold(root))
        assert r"\text{100}\%\text{ data}" in latex
        assert latex.endswith(r"\left(a\right)")

    def test_physical_maximum_stays(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        root = b * pybamm.maximum(a, 0)
        folder = make_folder(root)
        assert "max" in to_latex(folder.fold(root))
        assert folder.notes == []

    def test_scaling(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        root = pybamm.Parameter("L") ** 2 * (a - b)
        folder = make_folder(root)
        assert to_latex(folder.fold_algebraic(root)) == "a - b"
        assert [(n.kind, n.solved) for n in folder.notes] == [("scaling", root)]

        folder = make_folder(root)
        assert "L^{2}" in to_latex(folder.fold(root))
        assert folder.notes == []

    def test_scaling_on_the_right(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        root = (a - b) * pybamm.Parameter("L")
        folder = make_folder(root)
        assert to_latex(folder.fold_algebraic(root)) == "a - b"
        (note,) = folder.notes
        assert [child.symbol for child in note.exact.children] == root.children

    def test_arcsinh2(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        root = pybamm.arcsinh2(a, b)
        folder = make_folder(root)
        latex = to_latex(folder.fold(root))
        assert "asinh" in latex and "10^{" not in latex
        assert [note.kind for note in folder.notes] == ["smoothing"]
        assert "10^{" in to_latex(folder.notes[0].exact)

    def test_reg_power(self):
        a = pybamm.Variable("a")
        root = pybamm.RegPower(a, 0.5)
        folder = make_folder(root)
        assert "10^{" not in to_latex(folder.fold(root))
        assert [note.kind for note in folder.notes] == ["smoothing"]

    @pytest.mark.parametrize("boundary", [False, True])
    def test_mass_matrix(self, boundary):
        a = pybamm.Variable("a", domain="current collector")
        phi = pybamm.Variable("phi", domain="current collector")
        root = pybamm.source(2 * a, phi, boundary=boundary)
        folder = make_folder(root)
        assert to_latex(folder.fold(root)) == "2 a"
        assert [note.kind for note in folder.notes] == ["mass matrix"]
        assert "M" in to_latex(folder.notes[0].exact)

    def test_note_follows_a_part_that_is_split_off(self):
        phi = pybamm.Variable("phi", domain="current collector")
        letters = [pybamm.Variable(x, domain="current collector") for x in "abcdefgh"]
        source = sum(pybamm.exp(x) * x for x in letters)
        root = pybamm.source(source, phi) * letters[0]
        folder = make_folder(root)
        folded = folder.fold(root)
        assert [note.kind for note in folder.notes] == ["mass matrix"]
        assert_lossless(folded, root, folder)

    def test_function_with_one_argument_set_is_defined(self):
        x, a = pybamm.Variable("x"), pybamm.Variable("a")
        u = pybamm.FunctionParameter("U", {"x": x}, print_name="U")
        folder = make_folder(a * u)
        assert to_latex(folder.fold(a * u)) == "U a"
        assert to_latex(folder.definitions[u]) == r"U\left(x\right)"

    def test_function_with_two_argument_sets(self):
        x, y = pybamm.Variable("x"), pybamm.Variable("y")

        def ocp(sto):
            return pybamm.FunctionParameter("U", {"sto": sto}, print_name="U")

        root = ocp(x) - ocp(y)
        latex = to_latex(make_folder(root).fold(root))
        assert r"U\left(x\right)" in latex
        assert r"U\left(y\right)" in latex

    def test_derivative_of_a_function_has_its_own_symbol(self):
        x, a = pybamm.Variable("x"), pybamm.Variable("a")
        u = pybamm.FunctionParameter("U", {"x": x}, print_name="U")
        root = u + a * u.diff(x)
        folder = make_folder(root)
        assert r"\partial_{x} U" in to_latex(folder.fold(root))
        assert len(folder.definitions) == 2

    @pytest.mark.parametrize("derivative_first", [True, False])
    def test_derivative_does_not_rename_its_function(self, derivative_first):
        x = pybamm.Variable("x")
        u = pybamm.FunctionParameter("U [V]", {"x": x}, print_name="U")
        roots = [u.diff(x), u] if derivative_first else [u, u.diff(x)]
        folder = make_folder(*roots)
        shown = {to_latex(folder.fold(root)) for root in roots}
        assert shown == {r"U\left(x\right)", r"\partial_{x} U\left(x\right)"}

    def test_derivative_by_an_unnamed_argument_gives_its_place(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        u = pybamm.FunctionParameter("U [V]", {"x": b, "y": 2 * a}, print_name="U")
        root = u.diff(2 * a)
        latex = to_latex(make_folder(root).fold(root))
        assert latex == r"\partial_{2} U\left(b, 2 a\right)"

    def test_function_of_position_is_bare(self):
        x = pybamm.SpatialVariable("x_n", domain="negative electrode")
        a = pybamm.Variable("a", domain="negative electrode")
        eps = pybamm.FunctionParameter("eps", {"x": x}, print_name="eps_n")
        folder = make_folder(a * eps)
        assert r"\left(x" not in to_latex(folder.fold(a * eps))
        assert folder.definitions == {}

    def test_repeated_expression_is_defined_once(self):
        a, b = pybamm.Variable("a"), pybamm.Variable("b")
        shared = pybamm.exp(a * b + a / b + 3 * a)
        root = pybamm.sinh(shared) + pybamm.tanh(shared)
        folder = make_folder(root)
        assert to_latex(folder.fold(root)).count("q_{1}") == 2
        assert list(folder.definitions) == [shared]

    @pytest.mark.parametrize("name", ["BasicDFN", "DFN", "SPMe"])
    def test_large_expressions_are_split(self, name):
        roots = model_roots(getattr(pybamm.lithium_ion, name)())
        folder = make_folder(*roots)
        shown = [folder.fold(root) for root in roots]
        assert max(map(folded_size, [*shown, *folder.definitions.values()])) <= 60

    @pytest.mark.parametrize("name", ["SPM", "SPMe", "DFN", "BasicDFN"])
    def test_nothing_is_lost(self, name):
        model = getattr(pybamm.lithium_ion, name)()
        roots = [*model_roots(model), model.variables["Voltage [V]"]]
        folder = make_folder(*roots, variables=model.variables)
        shown = [folder.fold(root) for root in roots]
        for folded, root in zip(shown, roots, strict=True):
            assert_lossless(folded, root, folder)

    def test_long_sum_of_small_terms_is_not_split(self):
        root = sum(pybamm.Variable(f"v_{i}") for i in range(1, MAX_SIZE + 1))
        folder = make_folder(root)
        assert to_latex(folder.fold(root)).count("v_") == MAX_SIZE
        assert folder.definitions == {}

    def test_large_argument_is_split_off(self):
        argument = sum(pybamm.Variable(f"v_{i}") for i in range(1, MAX_SIZE + 1))
        root = pybamm.exp(argument)
        folder = make_folder(root)
        assert to_latex(folder.fold(root)) == "e^{q_{1}}"
        assert list(folder.definitions) == [argument]

    def test_lossless_check_finds_a_missing_term(self):
        a, b, c = (pybamm.Variable(name) for name in "abc")
        folder = make_folder(a + b)
        with pytest.raises(AssertionError):
            assert_lossless(folder.fold(a + b), a + c, folder)

    def test_asymptotes_are_a_note(self):
        param = pybamm.LithiumIonParameters()
        sto, temperature = pybamm.Variable("sto"), pybamm.Variable("T")
        root = param.n.prim.U(sto, temperature)
        folder = make_folder(root)
        latex = to_latex(folder.fold(root))
        assert "asym" in latex
        assert [n.kind for n in folder.notes].count("asymptote") == 1
        assert not any("10^{" in to_latex(d) for d in folder.definitions.values())

    def test_asymptote_name_does_not_change_ids(self):
        sto = pybamm.Variable("sto")
        named, plain = U_asymptotes(sto), U_asymptotes(sto)
        named.print_name = "U"
        assert named.id == plain.id
        potential = pybamm.LithiumIonParameters().n.prim.U(sto, pybamm.Variable("T"))
        assert any(node.id == plain.id for node in potential.pre_order())
