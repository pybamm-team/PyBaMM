"""Checks on folded equations that do not rely on how they were folded."""

import pybamm
from pybamm.equations.fold import displayed_children


def strip(symbol):
    while isinstance(symbol, pybamm.Broadcast):
        symbol = symbol.child
    return symbol


def folded_size(folded):
    return 1 + sum(map(folded_size, folded.children))


def assert_lossless(folded, symbol, folder):
    """
    Check that a displayed expression, its definitions and its notes together hold
    every node of the original expression, except for broadcasts.
    """
    notes = {}
    for note in folder.notes:
        notes.setdefault(note.solved, []).append(note)
    checked = set()

    def check_contents(folded, symbol):
        symbol = strip(symbol)
        assert folded.symbol == symbol
        if isinstance(symbol, pybamm.ConcatenationVariable):
            return
        children = displayed_children(symbol)
        assert len(folded.children) == len(children)
        for folded_child, child in zip(folded.children, children, strict=True):
            check(folded_child, child)

    def check_root(folded, symbol):
        """Check an equation or definition, which a note can apply to as a whole."""
        symbol = strip(symbol)
        for note in notes.get(symbol, []):
            if note.shown == folded:
                folded = note.exact
                break
        check_contents(folded, symbol)

    def check(folded, symbol):
        symbol = strip(symbol)
        matching = [note for note in notes.get(symbol, []) if note.shown == folded]
        if matching:
            if symbol not in checked:
                checked.add(symbol)
                check_contents(matching[0].exact, symbol)
            return
        assert folded.symbol == symbol, f"{symbol} is not shown or explained"
        is_bare_label = folded.label is not None and not folded.children
        if is_bare_label and symbol.children:
            if isinstance(symbol, pybamm.ConcatenationVariable):
                return
            if symbol in folder.definitions:
                if symbol not in checked:
                    checked.add(symbol)
                    check_root(folder.definitions[symbol], symbol)
                return
            # A bare function may only hide arguments that are not states
            assert isinstance(symbol, pybamm.FunctionParameter), f"{symbol} is hidden"
            states = (pybamm.Variable, pybamm.ConcatenationVariable)
            assert not any(isinstance(node, states) for node in symbol.pre_order())
            return
        check_contents(folded, symbol)

    check_root(folded, symbol)


def page_definitions(page):
    """Every definition on a page, in order."""
    definitions = [d for block in page.blocks for d in block.definitions]
    return [*definitions, *page.shared, *page.outputs, *page.output_definitions]


def page_expressions(page):
    """Every folded expression on a page."""
    holders = [e for block in page.blocks for e in block.equations]
    holders += page_definitions(page)
    expressions = [holder.rhs for holder in holders]
    expressions += [c.rhs for holder in holders for c in holder.conditions]
    for note in page.notes:
        expressions += [note.shown, note.exact]
    return expressions
