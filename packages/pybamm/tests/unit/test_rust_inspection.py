"""Unit tests for graph inspection: ExprGraph.view, DagView and pybamm.rust.inspection."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

import pybamm
from pybamm.rust import ExprGraph
from pybamm.rust.inspection import (
    GraphNode,
    GraphView,
    TapeInstruction,
    TapeView,
    model_views,
    show_model_explorer,
    write_model_explorer,
)
from tests import get_discretisation_for_testing


def _sample_graph():
    """``exp(y[0:2]) * 2 + A @ y[0:2]``, with ``A`` a 1x2 sparse matrix."""
    graph = ExprGraph()
    y = graph.state_vector(0, 2)
    scaled = graph.mul(graph.exp(y), graph.scalar(2.0))
    matrix = graph.sparse_matrix(np.array([0, 2]), np.array([0, 1]), [1.0, 1.0], 1, 2)
    root = graph.add(scaled, graph.matmul(matrix, y))
    return graph, root


def _input_model():
    """``du/dt = -k u`` and ``dw/dt = -w`` on three cells, with ``k`` an input."""
    model = pybamm.BaseModel()
    u = pybamm.Variable("u", domain="negative electrode")
    w = pybamm.Variable("w", domain="negative electrode")
    model.rhs = {u: -pybamm.InputParameter("k") * u, w: -w}
    model.initial_conditions = {u: 1, w: 1}
    geometry = {"negative electrode": {"x_n": {"min": 0, "max": 1}}}
    mesh = pybamm.Mesh(
        geometry, {"negative electrode": pybamm.Uniform1DSubMesh}, {"x_n": 3}
    )
    disc = pybamm.Discretisation(mesh, {"negative electrode": pybamm.FiniteVolume()})
    disc.process_model(model)
    return model


def _reloaded(model, path):
    """``model`` saved to ``path`` and loaded back."""
    model.save_model(str(path))
    return pybamm.load_model(f"{path}.json")


def _binary_nodes():
    """``2 / y``, ``y / 2``, ``y * 2``, ``y - y`` and ``y == 2`` over one state, as graph
    nodes."""
    return [
        GraphNode(0, "StateVector", "y[0:1]", 1, ()),
        GraphNode(1, "Scalar", "2", 1, ()),
        GraphNode(2, "Div", "", 1, (1, 0)),
        GraphNode(3, "Div", "", 1, (0, 1)),
        GraphNode(4, "Mul", "", 1, (0, 1)),
        GraphNode(5, "Sub", "", 1, (0, 0)),
        GraphNode(6, "Equality", "", 1, (0, 1)),
    ]


def _by_kind(view, values):
    return {row[1]: value for row, value in zip(view.nodes(), values, strict=True)}


@pytest.fixture(scope="module")
def spm_views():
    sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
    sim.build()
    return model_views(sim.built_model)


class TestDagView:
    def test_lists_children_before_parents(self):
        graph, root = _sample_graph()
        view = graph.view([root])
        rows = view.nodes()
        ids = [row[0] for row in rows]
        for node_id, _, _, _, children in rows:
            for child in children:
                assert ids.index(child) < ids.index(node_id)
        assert ids[-1] == view.roots[0]
        assert rows[-1][1] == "Add"
        assert view.stage == "built"

    def test_describes_payloads_and_widths(self):
        graph, root = _sample_graph()
        rows = {
            kind: (detail, width)
            for _, kind, detail, width, _ in graph.view([root]).nodes()
        }
        assert rows["StateVector"] == ("y[0:2]", 2)
        assert rows["SparseMatrix"][0] == "1x2, 2 nnz"
        assert rows["Scalar"] == ("2", 1)
        assert rows["Add"] == ("", 2)

    def test_refuses_bad_arguments(self):
        graph, root = _sample_graph()
        with pytest.raises(pybamm.rust.InvalidInputError, match="at least one root"):
            graph.view([])
        with pytest.raises(pybamm.rust.InvalidInputError, match="different ExprGraph"):
            ExprGraph().view([root])
        with pytest.raises(pybamm.rust.InvalidInputError, match="unknown stage"):
            graph.view([root], "lowered")

    def test_values_follow_node_order(self):
        graph, root = _sample_graph()
        view = graph.view([root])
        y = np.array([0.0, 1.0])
        by_kind = _by_kind(view, view.node_values(0.0, y, np.zeros(2), np.zeros(0)))
        np.testing.assert_allclose(by_kind["StateVector"], y)
        np.testing.assert_allclose(by_kind["Exp"], np.exp(y), rtol=1e-14)
        assert by_kind["SparseMatrix"] is None
        np.testing.assert_allclose(
            by_kind["Add"],
            graph.eval_to_array(root, 0.0, y, np.zeros(2), np.zeros(0)),
            rtol=1e-15,
        )

    def test_an_empty_vector_has_an_empty_value(self):
        graph = ExprGraph()
        y = graph.state_vector(0, 2)
        empty = graph.index(y, 1, 1)
        root = graph.concat([graph.sin(y), empty])
        view = graph.view([root])
        by_kind = _by_kind(
            view, view.node_values(0.0, np.ones(2), np.zeros(2), np.zeros(0))
        )
        assert by_kind["Index"] is not None
        assert by_kind["Index"].size == 0

    def test_gathered_values_must_fit_the_tape(self):
        graph = ExprGraph()
        wide = graph.scalar(1.0)
        for _ in range(31):
            wide = graph.concat([wide, wide])
        view = graph.view([graph.index(wide, 0, 1)])
        with pytest.raises(pybamm.rust.InvalidInputError, match="u32 index range"):
            view.node_values(0.0, [], [], [])

    def test_tracked_aliases_do_not_add_to_the_output_width(self):
        graph = ExprGraph()
        y = graph.state_vector(0, 2**31)
        for stage in ("built", "simplified", "jvp_y"):
            view = graph.view([y], stage, [y, y])
            assert view.tracked[0] == view.tracked[1]
            assert view.tape()["output"][1] == 2**31

    def test_individually_valid_nodes_can_exhaust_tape_offsets(self):
        graph = ExprGraph()
        y = graph.state_vector(0, 2**31)
        root = graph.index(graph.add(graph.exp(y), y), 0, 1)
        with pytest.raises(
            pybamm.rust.InvalidInputError, match=r"buffer.*u32 index range"
        ):
            graph.view([root]).tape()

    @pytest.mark.parametrize(
        "op, identity", [("min_reduce", np.inf), ("max_reduce", -np.inf)]
    )
    def test_empty_extremum_is_constant(self, op, identity):
        graph = ExprGraph()
        y = graph.state_vector(0, 1)
        root = getattr(graph, op)(graph.index(y, 1, 1))
        for stage, value in [
            ("built", identity),
            ("simplified", identity),
            ("jvp_y", 0.0),
        ]:
            view = graph.view([root], stage)
            values = view.node_values(0.0, [2.0], [], [], vy=[1.0])
            np.testing.assert_array_equal(values[-1], [value])
        compiled = graph.compile(root)
        np.testing.assert_array_equal(compiled(0.0, [2.0], []), [identity])
        np.testing.assert_array_equal(compiled.jvp(0.0, [2.0], [], [1.0]), [0.0])
        np.testing.assert_array_equal(
            compiled.jacobian()(0.0, [2.0], []).toarray(), [[0.0]]
        )

    def test_repr_counts_the_nodes_it_lists(self):
        graph, root = _sample_graph()
        # Tracked, but out of the root's reach, so the view lists it nowhere
        tracked = graph.exp(graph.state_vector(1, 2))
        view = graph.view([root], "simplified", [tracked])
        assert f"nodes={len(view.nodes())})" in repr(view)

    def test_refuses_a_short_state(self):
        graph, root = _sample_graph()
        view = graph.view([root])
        with pytest.raises(pybamm.rust.InvalidInputError, match="2 value"):
            view.node_values(0.0, np.zeros(1), np.zeros(1), np.zeros(0))

    def test_simplified_view_folds_identities_and_tracks_nodes(self):
        graph = ExprGraph()
        y = graph.state_vector(0, 1)
        square = graph.mul(graph.mul(y, graph.scalar(1.0)), y)
        root = graph.add(square, graph.scalar(0.0))
        built = graph.view([root], "built", [square])
        simplified = graph.view([root], "simplified", [square])
        assert len(simplified.nodes()) < len(built.nodes())
        assert [row[1] for row in simplified.nodes()] == ["StateVector", "Mul"]
        assert simplified.tracked == simplified.roots
        assert simplified.tracked_tangents == []

    def test_jvp_y_seeds_the_states(self):
        graph, root = _sample_graph()
        view = graph.view([root], "jvp_y")
        y, vy = np.array([0.3, -1.2]), np.array([0.5, 2.0])
        with pytest.raises(pybamm.rust.InvalidInputError, match="vy"):
            view.node_values(0.0, y, np.zeros(2), np.zeros(0))
        values = view.node_values(0.0, y, np.zeros(2), np.zeros(0), vy=vy)
        np.testing.assert_allclose(
            values[-1], 2 * np.exp(y) * vy + vy.sum(), rtol=1e-14
        )

    def test_jvp_p_seeds_the_parameters(self):
        graph = ExprGraph()
        p = graph.input_parameter("p")
        y = graph.state_vector(0, 2)
        root = graph.mul(p, y)
        view = graph.view([root], "jvp_p", [root])
        y_values = np.array([1.0, 3.0])
        values = view.node_values(
            0.0, y_values, np.zeros(2), np.array([5.0]), vp=np.array([2.0])
        )
        at = [row[0] for row in view.nodes()].index(view.roots[0])
        np.testing.assert_allclose(values[at], 2 * y_values)
        assert view.tracked_tangents == view.roots

    def test_jvp_p_uses_one_seed_per_registered_input(self):
        graph = ExprGraph()
        p = graph.input_parameter("p", 2)
        root = graph.mul(p, graph.state_vector(0, 2))
        view = graph.view([root], "jvp_p")
        compiled = graph.compile(root)
        graph.input_parameter("registered later")
        y, inputs = [1.0, 3.0], [4.0, 5.0]
        with pytest.raises(pybamm.rust.InvalidInputError, match="vp of length 1"):
            view.node_values(0.0, y, [], inputs, vp=[1.0, 0.0])
        values = view.node_values(0.0, y, [], inputs, vp=[2.0])
        np.testing.assert_array_equal(
            values[-1], compiled.jvp(0.0, y, inputs, [0.0, 0.0], [2.0])
        )

    def test_tape_dependencies_point_at_earlier_writers(self):
        graph, root = _sample_graph()
        tape = graph.view([root]).tape()
        for index, (_, _, _, _, deps, node) in enumerate(tape["instructions"]):
            assert all(dep < index for dep in deps)
            assert node is not None
        op, _, writes, _, _, _ = tape["instructions"][-1]
        assert op == "Add"
        assert writes == tape["output"]
        assert tape["tangent_start"] is None

    def test_jvp_tape_is_split(self):
        graph, root = _sample_graph()
        tape = graph.view([root], "jvp_y").tape()
        ops = [row[0] for row in tape["instructions"]]
        start = tape["tangent_start"]
        assert "LoadTangentState" in ops[start:]
        assert "LoadTangentState" not in ops[:start]


class TestGraphView:
    def test_name_iterators_label_both_primal_and_tangent(self):
        graph = ExprGraph()
        y = graph.state_vector(0, 1)
        view = GraphView.from_graph(
            graph, {"root": graph.exp(y)}, stage="jvp_y", names=[(y, iter(["x"]))]
        )
        names = {node.kind: node.names for node in view.nodes.values()}
        assert names["StateVector"] == ("x",)
        assert names["TangentStateVector"] == ("∂ x",)

    def test_equations_with_the_same_name_keep_separate_roots(self):
        model = pybamm.BaseModel()
        negative = pybamm.Variable("x", domain="negative electrode")
        positive = pybamm.Variable("x", domain="positive electrode")
        numbered = pybamm.Variable("x (1)", domain="separator")
        model.rhs = {negative: -negative, positive: -2 * positive}
        model.algebraic = {numbered: numbered - 3}
        model.initial_conditions = {negative: 1, positive: 2, numbered: 3}
        get_discretisation_for_testing(xpts=3).process_model(model)
        view = model_views(model, stages=("built",))["built"]
        states = {
            node.name: node.values
            for node in view.nodes.values()
            if node.kind == "StateVector"
        }
        for block, name, initial, expected in [
            ("algebraic", "x (1)", 3.0, 0.0),
            ("rhs", "x (2)", 1.0, -1.0),
            ("rhs", "x (3)", 2.0, -4.0),
        ]:
            np.testing.assert_array_equal(states[name], [initial] * 3)
            np.testing.assert_array_equal(
                view.nodes[view.roots[f"{block}: {name}"]].values, [expected] * 3
            )

    def test_one_root_per_equation(self, spm_views):
        view = spm_views["built"]
        labels = " | ".join(view.roots)
        assert "rhs: X-averaged negative particle concentration [mol.m-3]" in labels
        assert "rhs: X-averaged positive particle concentration [mol.m-3]" in labels
        for node_id in view.roots.values():
            assert node_id in view.nodes

    def test_equations_sharing_a_node_share_a_namespace(self, spm_views):
        shared = [
            namespace[0]
            for namespace in spm_views["built"].namespaces.values()
            if namespace and " & " in namespace[0]
        ]
        assert any("Discharge capacity" in label for label in shared)

    def test_states_are_named_from_the_model(self, spm_views):
        names = {
            node.name
            for node in spm_views["built"].nodes.values()
            if node.kind == "StateVector"
        }
        assert "X-averaged negative particle concentration [mol.m-3]" in names

    def test_values_are_read_at_the_initial_state(self, spm_views):
        for node in spm_views["built"].nodes.values():
            if node.kind == "StateVector":
                assert node.values.size == node.width
                assert np.all(np.isfinite(node.values))

    def test_values_are_read_at_a_given_state(self):
        model = _input_model()
        state = np.arange(6.0)
        view = model_views(model, {"k": 2.0}, y=state, stages=("built",))["built"]
        values = {
            node.detail: node.values
            for node in view.nodes.values()
            if node.kind == "StateVector"
        }
        np.testing.assert_array_equal(values["y[0:3]"], state[:3])
        np.testing.assert_array_equal(values["y[3:6]"], state[3:])

    def test_tangent_nodes_are_named_after_their_primal(self, spm_views):
        view = spm_views["jvp_y"]
        seeds = [n for n in view.nodes.values() if n.kind == "TangentStateVector"]
        assert seeds
        assert all(node.name.startswith("∂ ") for node in seeds)
        np.testing.assert_array_equal(seeds[0].values, np.ones(seeds[0].width))

    def test_every_node_sharing_a_name_is_numbered(self):
        model = pybamm.BaseModel()
        x = pybamm.Variable("x")
        knots = np.linspace(0, 1, 5)

        def table(child):
            return pybamm.Interpolant(knots, knots**2, child, name="table")

        model.rhs = {x: table(x) + table(2 * x)}
        model.initial_conditions = {x: pybamm.Scalar(0.1)}
        pybamm.Discretisation().process_model(model)

        view = model_views(model, stages=("built",))["built"]

        names = sorted(
            name
            for node in view.nodes.values()
            for name in node.names
            if "table" in name
        )
        assert names == ["table (1)", "table (2)"]

    def test_nodes_with_one_name_get_their_own_groups(self):
        nodes = [
            GraphNode(0, "StateVector", "y[0:1]", 1, ()),
            GraphNode(1, "Exp", "", 1, (0,), names=("f",)),
            GraphNode(2, "Log", "", 1, (0,), names=("f",)),
            GraphNode(3, "Add", "", 1, (1, 2)),
        ]
        view = GraphView(nodes, {"eq": 3})
        assert view.namespaces[1] != view.namespaces[2]
        assert {view.namespaces[1][0], view.namespaces[2][0]} == {"eq"}

    def test_subgraph_keeps_only_reached_nodes(self, spm_views):
        view = spm_views["built"]
        label = next(r for r in view.roots if "negative particle" in r)
        sub = view.subgraph([label])
        assert set(sub.nodes) < set(view.nodes)
        assert sub.namespaces[sub.roots[label]][0] == label
        with pytest.raises(KeyError, match="Unknown roots"):
            view.subgraph(["no such equation"])

    def test_dot_overview_collapses_equations(self, spm_views):
        source = spm_views["built"].to_dot(collapse_depth=0)
        assert source.startswith("digraph G {")
        assert '"group/rhs: X-averaged negative particle concentration' in source
        assert "cluster" not in source

    def test_dot_full_graph_nests_clusters(self, spm_views):
        source = spm_views["built"].to_dot(show_values=True)
        assert 'subgraph "cluster/rhs: X-averaged negative particle' in source
        assert "‖v‖∞" in source

    def test_constants_fold_into_every_parent(self, spm_views):
        view = spm_views["jvp_y"]
        source = view.to_dot()
        for node_id, node in view.nodes.items():
            if node.category == "constant" and node_id not in view.roots.values():
                assert f'"node/{node_id}"' not in source

    @pytest.mark.skipif(shutil.which("dot") is None, reason="Graphviz not installed")
    def test_render_writes_the_suffix_format(self, spm_views, tmp_path):
        path = spm_views["built"].render(tmp_path / "spm.svg", collapse_depth=0)
        assert path.read_text().lstrip().startswith("<?xml")

    def test_refuses_an_undiscretised_model(self):
        with pytest.raises(pybamm.ModelError, match="discretised"):
            model_views(pybamm.lithium_ion.SPM())

    def test_checks_inputs_against_the_model(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values["Current function [A]"] = "[input]"
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM(), parameter_values=parameter_values
        )
        sim.build(inputs={"Current function [A]": 1.0})
        model = sim.built_model
        with pytest.raises(pybamm.SolverError, match="No value"):
            model_views(model)
        with pytest.raises(pybamm.SolverError, match="No value"):
            model_views(model, inputs={"Current function [A]": None})
        for invalid in (np.array([1j]), [[1], [2, 3]]):
            with pytest.raises(
                pybamm.SolverError, match=r"Current function.*real numbers"
            ):
                model_views(model, inputs={"Current function [A]": invalid})
        with pytest.raises(pybamm.SolverError, match="no input parameters"):
            model_views(model, inputs={"Current function [A]": 1.0, "extra": 1.0})
        with pytest.raises(pybamm.SolverError, match="expects 1"):
            model_views(model, inputs={"Current function [A]": [1.0, 2.0]})
        views = model_views(
            model, inputs={"Current function [A]": 2.0}, stages=("built", "jvp_p")
        )
        inputs = [
            n for n in views["built"].nodes.values() if n.kind == "InputParameter"
        ]
        assert [n.detail for n in inputs] == ["Current function [A]"]
        np.testing.assert_array_equal(inputs[0].values, [2.0])
        assert any(n.kind == "TangentParameter" for n in views["jvp_p"].nodes.values())

    def test_views_read_the_graph_the_solver_compiled(self):
        from pybamm.solvers.rust_lowering import RustModelLowering

        model = pybamm.lithium_ion.SPM()
        model.convert_to_format = "rust"
        sim = pybamm.Simulation(model)
        sim.solve([0, 600])
        model = sim.built_model
        lowering = RustModelLowering.current(model)
        assert lowering is not None

        model_views(model, stages=("built",))

        assert RustModelLowering.current(model) is lowering

    def test_a_constant_variable_names_no_node(self):
        # A constant is a node other expressions share, so it names none of them
        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
        sim.solve([0, 60])
        model = sim.built_model
        variable = model.get_processed_variable_or_event("Discharge energy [W.h]")
        assert variable.is_constant()

        views = model_views(model, stages=("built",))

        assert all(
            node.name != "Discharge energy [W.h]"
            for node in views["built"].nodes.values()
        )

    def test_a_casadi_model_keeps_no_rust_graph(self):
        from pybamm.solvers.rust_lowering import RustModelLowering

        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
        sim.build()
        model = sim.built_model
        model.convert_to_format = "casadi"

        model_views(model, stages=("built",))

        assert RustModelLowering.current(model) is None

    def test_kind_counts_cover_every_node(self, spm_views):
        view = spm_views["built"]
        counts = view.kind_counts()
        assert sum(counts.values()) == len(view.nodes)
        assert list(counts.values()) == sorted(counts.values(), reverse=True)

    def test_an_input_no_variable_names_is_labelled_by_its_own_name(self):
        view = model_views(_input_model(), inputs={"k": 2.0}, stages=("built",))
        (node,) = [
            node
            for node in view["built"].nodes.values()
            if node.kind == "InputParameter"
        ]
        assert node.name is None
        assert view["built"].label(node) == "k"

    def test_a_zero_derivative_folds_into_its_parent_as_zeros(self):
        view = model_views(_input_model(), inputs={"k": 2.0}, stages=("jvp_p",))
        assert "zeros[3]" in view["jvp_p"].folded_constants().values()
        assert "zeros[3]" in view["jvp_p"].to_dot()

    def test_vector_input_has_one_direction_across_all_cells(self):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y", domain="negative electrode")
        rate = pybamm.InputParameter("rate", domain="negative electrode")
        model.rhs = {y: -rate * y}
        model.initial_conditions = {y: 2}
        get_discretisation_for_testing(xpts=3).process_model(model)
        inputs = {"rate": [1.0, 2.0, 3.0]}
        with pytest.raises(pybamm.rust.InvalidInputError, match="vp of length 1"):
            model_views(model, inputs, stages=("jvp_p",), vp=[1.0, 0.0, 0.0])
        view = model_views(model, inputs, stages=("jvp_p",), vp=[3.0])["jvp_p"]
        np.testing.assert_array_equal(
            view.nodes[view.roots["rhs: y"]].values, [-6.0] * 3
        )

    @pytest.mark.parametrize("initial", [[3.0], np.array(3.0)])
    def test_loaded_model_reads_inputs_in_equations_and_initial_conditions(
        self, tmp_path, initial
    ):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        model.rhs = {y: -pybamm.InputParameter("rate") * y}
        model.initial_conditions = {y: pybamm.InputParameter("initial")}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        loaded = _reloaded(model, tmp_path / "decay")
        views = model_views(
            loaded,
            inputs={"rate": 2.0, "initial": initial},
            stages=("built", "jvp_p"),
            vp=[0.0, 4.0],
        )
        for stage, expected in [("built", -6.0), ("jvp_p", -12.0)]:
            view = views[stage]
            np.testing.assert_array_equal(
                view.nodes[view.roots["residual"]].values, [expected]
            )

    def test_a_loaded_model_is_viewed_on_its_residual(self, tmp_path):
        model = pybamm.BaseModel()
        y = pybamm.Variable("y")
        model.rhs = {y: -2 * y}
        model.initial_conditions = {y: 1}
        model.variables = {"y": y, "rate": -2 * y}
        model.convert_to_format = "rust"
        pybamm.Discretisation().process_model(model)
        loaded = _reloaded(model, tmp_path / "decay")

        for name_variables in (True, False):
            views = model_views(
                loaded, stages=("built", "jvp_y"), name_variables=name_variables
            )
            for view in views.values():
                assert list(view.roots) == ["residual"]
            built = views["built"]
            np.testing.assert_array_equal(
                built.nodes[built.roots["residual"]].values, [-2.0]
            )

    def test_a_loaded_model_names_the_variables_it_was_saved_with(self, tmp_path):
        sim = pybamm.Simulation(pybamm.lithium_ion.SPM())
        sim.build()
        in_memory = model_views(sim.built_model, stages=("built",))["built"]
        loaded = model_views(
            _reloaded(sim.built_model, tmp_path / "spm"), stages=("built",)
        )["built"]

        assert list(loaded.roots) == ["residual"]
        np.testing.assert_array_equal(
            loaded.nodes[loaded.roots["residual"]].values,
            in_memory.nodes[in_memory.roots["residual"]].values,
        )

        def names(view):
            return {name for node in view.nodes.values() for name in node.names}

        # A loaded model keeps no state slices, so only its variables are named.
        states = {variable.name for variable in sim.built_model.y_slices}
        assert names(loaded)
        assert names(loaded) == names(in_memory) - states

    def test_dot_numbers_the_operands_of_an_ordered_node(self):
        roots = {"2/y": 2, "y/2": 3, "y*2": 4, "y-y": 5, "y==2": 6}
        view = GraphView(_binary_nodes(), roots)
        source = view.to_dot()
        labels = {
            node_id: line
            for node_id in (2, 3, 4)
            for line in source.splitlines()
            if line.lstrip().startswith(f'"node/{node_id}" [')
        }
        assert "0: 2" in labels[2]
        assert "1: 2" in labels[3]
        assert ">2<" in labels[4]
        assert '"node/0" -> "node/2" [headlabel="1"];' in source
        assert '"node/0" -> "node/3" [headlabel="0"];' in source
        assert '"node/0" -> "node/4";' in source
        assert '"node/0" -> "node/5" [headlabel="0,1"];' in source
        assert '"node/0" -> "node/6";' in source

    def test_a_collapsed_node_numbers_no_edge(self):
        view = GraphView(_binary_nodes()[:4], {"2/y": 2, "y/2": 3})
        source = view.to_dot(collapse_depth=0)
        assert '"group/2|y"' in source
        assert "headlabel" not in source

    def test_render_needs_graphviz(self, spm_views, monkeypatch, tmp_path):
        monkeypatch.setattr(shutil, "which", lambda name: None)
        with pytest.raises(FileNotFoundError, match="Graphviz"):
            spm_views["built"].render(tmp_path / "spm.svg")


class TestGraphNode:
    def test_split_operands_keeps_each_operand_position(self):
        node = GraphNode(4, "Concat", "", 3, (1, 0, 1, 2))
        constants, others = node.split_operands({1: "zeros[1]"})
        assert constants == {0: "zeros[1]", 2: "zeros[1]"}
        assert others == [(1, 0), (3, 2)]

    @pytest.mark.parametrize("values", [None, np.empty(0)], ids=["none", "empty"])
    def test_a_node_without_values_has_no_value_summary(self, values):
        node = GraphNode(
            id=0, kind="Array", detail="[]", width=0, children=(), values=values
        )
        assert node.value_summary == {}


class TestTapeView:
    @pytest.fixture
    def pyplot(self):
        pybamm.import_optional_dependency("matplotlib").use("Agg")
        return pybamm.import_optional_dependency("matplotlib.pyplot")

    def test_summary_counts_the_instructions_and_sections(self, spm_views):
        tape = spm_views["jvp_y"].tape()
        counts = tape.op_counts()
        assert sum(counts.values()) == len(tape.instructions)
        assert list(counts.values()) == sorted(counts.values(), reverse=True)
        n_tangent = len(tape.instructions) - tape.tangent_start
        assert tape.summary() == (
            f"{len(tape.instructions)} instructions, "
            f"buffer of {tape.buffer_size} values, "
            f"{tape.tangent_start} primal, {n_tangent} tangent"
        )
        plain = spm_views["simplified"].tape()
        assert plain.summary() == (
            f"{len(plain.instructions)} instructions, "
            f"buffer of {plain.buffer_size} values"
        )

    def test_a_tape_without_its_graph_names_nothing(self, spm_views):
        tape = spm_views["built"].tape()
        bare = TapeView(tape.instructions, tape.buffer_size, tape.output)
        instruction = tape.instructions[0]
        assert tape.node(instruction) is not None
        assert bare.node(instruction) is None
        assert bare.namespace(instruction) == ()

    def test_plot_buffer_draws_no_window_for_an_empty_write(self, pyplot):
        instructions = [
            TapeInstruction(0, "LoadStateVector", "y[0:2]", (0, 2), (), (), None),
            TapeInstruction(1, "Dispatch", "", None, ((0, 2),), (0,), None),
            TapeInstruction(2, "LoadArray", "[]", (2, 0), (), (), None),
        ]
        ax = TapeView(instructions, 2, (0, 2)).plot_buffer()
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert labels == ["state"]
        assert [len(c.get_paths()) for c in ax.collections] == [1]
        pyplot.close(ax.figure)

    def test_each_stage_has_a_tape_of_its_nodes(self, spm_views):
        for stage, view in spm_views.items():
            tape = view.tape()
            assert tape.instructions
            for instruction in tape.instructions:
                assert instruction.node in view.nodes
                assert all(dep < instruction.index for dep in instruction.deps)
            assert (tape.tangent_start is not None) == (stage == "jvp_y")

    def test_simplifying_never_adds_nodes(self, spm_views):
        assert len(spm_views["simplified"].nodes) <= len(spm_views["built"].nodes)

    def test_listing_marks_the_tangent_section(self, spm_views):
        text = spm_views["jvp_y"].tape().to_text()
        assert "-- tangent section --" in text
        assert "LoadTangentState" in text

    def test_live_ranges_end_at_the_last_read(self, spm_views):
        tape = spm_views["simplified"].tape()
        live_until = tape.live_until()
        for instruction in tape.instructions:
            for dep in instruction.deps:
                assert live_until[dep] >= instruction.index
        assert live_until[-1] == len(tape.instructions)

    def test_plot_buffer_shows_each_category_present(self, spm_views, pyplot):
        ax = spm_views["jvp_y"].tape().plot_buffer()
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert "state" in labels
        assert ax.collections
        pyplot.close(ax.figure)

    def test_a_subgraph_has_no_tape(self, spm_views):
        view = spm_views["built"]
        sub = view.subgraph(list(view.roots)[:1])
        with pytest.raises(pybamm.ModelError, match="DagView"):
            sub.tape()


class TestModelExplorer:
    @pytest.fixture
    def model_explorer(self):
        if importlib.util.find_spec("model_explorer") is None:
            pytest.skip("Model Explorer is not installed")
        return pybamm.import_optional_dependency("model_explorer")

    def test_refuses_empty_collection_before_writing(self, tmp_path):
        directory = tmp_path / "empty"
        with pytest.raises(pybamm.ModelError, match="at least one view"):
            write_model_explorer({}, directory)
        assert not directory.exists()

    def test_writes_every_view_as_one_collection(self, spm_views, tmp_path):
        views = dict(spm_views) | {"tape: jvp_y": spm_views["jvp_y"].tape()}
        graph_path, data_paths = write_model_explorer(views, tmp_path, "SPM")
        collection = json.loads(graph_path.read_text())
        graphs = {graph["id"]: graph["nodes"] for graph in collection["graphs"]}
        assert [graph_id.split(" ", 1)[1] for graph_id in sorted(graphs)] == list(views)
        assert collection["graphSorting"] == "name_asc"
        for nodes in graphs.values():
            ids = {node["id"] for node in nodes}
            for node in nodes:
                for edge in node["incomingEdges"]:
                    assert edge["sourceNodeId"] in ids
        # Model Explorer colours by the last file loaded.
        assert data_paths[-1].name.endswith("log10-max-value.data.json")
        for path in data_paths:
            for graph_id, data in json.loads(path.read_text()).items():
                ids = {node["id"] for node in graphs[graph_id]}
                assert set(data["results"]) <= ids

    def test_tape_edges_preserve_read_positions_and_repeated_writers(self, tmp_path):
        graph = ExprGraph()
        y = graph.state_vector(0, 1)
        roots = {
            "reversed": graph.sub(graph.exp(y), y),
            "repeated": graph.sub(y, y),
            "empty": graph.concat([y, graph.index(y, 0, 0), y]),
        }
        tapes = {
            name: GraphView.from_graph(graph, {name: root}).tape()
            for name, root in roots.items()
        }
        path, _ = write_model_explorer(tapes, tmp_path)
        operands = {}
        for exported in json.loads(path.read_text())["graphs"]:
            nodes = {node["id"]: node for node in exported["nodes"]}
            root = exported["nodes"][-1]
            operands[exported["id"].split(" ", 1)[1]] = [
                (edge["targetNodeInputId"], nodes[edge["sourceNodeId"]]["label"])
                for edge in root["incomingEdges"]
            ]
        assert operands == {
            "reversed": [("0", "Exp"), ("1", "LoadStateVector")],
            "repeated": [("0", "LoadStateVector"), ("1", "LoadStateVector")],
            "empty": [("0", "LoadStateVector"), ("2", "LoadStateVector")],
        }

    def test_edges_keep_their_operand_positions(self, tmp_path):
        view = GraphView(_binary_nodes(), {"2/y": 2, "y/2": 3})
        graph_path, _ = write_model_explorer({"divisions": view}, tmp_path)
        (graph,) = json.loads(graph_path.read_text())["graphs"]
        nodes = {node["id"]: node for node in graph["nodes"]}

        def operands(node_id):
            node = nodes[node_id]
            folded = {
                attr["key"]: attr["value"]
                for attr in node["attrs"]
                if attr["key"].startswith("operand")
            }
            edges = {
                edge["targetNodeInputId"]: edge["sourceNodeId"]
                for edge in node["incomingEdges"]
            }
            return folded, edges

        assert operands("2") == ({"operand 0": "2"}, {"1": "0"})
        assert operands("3") == ({"operand 1": "2"}, {"0": "0"})

    @pytest.mark.parametrize("compare", [False, True], ids=["single", "side-by-side"])
    def test_startup_configuration(self, model_explorer, spm_views, tmp_path, compare):
        from pybamm.rust.inspection.model_explorer import _configure_model_explorer

        dacite = pybamm.import_optional_dependency("dacite")
        views = {"built": spm_views["built"]}
        if compare:
            views["tape"] = spm_views["built"].tape()
            views["simplified"] = spm_views["simplified"]

        config = model_explorer.config()
        _configure_model_explorer(config, views, tmp_path, "SPM")
        startup = config.to_startup_configuration()

        (model,) = startup["models"]
        strict = dacite.Config(strict=True)
        collection = dacite.from_dict(
            model_explorer.graph_builder.GraphCollection,
            json.loads(Path(model["url"]).read_text()),
            config=strict,
        )
        panes = startup["uiState"]["paneStates"]
        assert [pane["selectedGraphId"] for pane in panes] == [
            graph.id for graph in collection.graphs[:2]
        ]
        assert all(
            pane["selectedCollectionLabel"] == collection.label for pane in panes
        )
        for pane in panes:
            assert pane["widthFraction"] == pytest.approx(1 / len(panes))

        paths = [Path(item["source"]) for item in startup["nodeData"]]
        assert set(paths) == set(tmp_path.glob("*.data.json"))
        assert paths[-1].name == "spm.log10-max-value.data.json"
        for path in paths:
            dacite.from_dict(
                model_explorer.node_data_builder.ModelNodeData,
                {"graphsData": json.loads(path.read_text())},
                config=strict,
            )

    def test_show_keeps_files_available_to_a_background_server(
        self, model_explorer, spm_views, tmp_path, mocker
    ):
        launch = mocker.patch.object(
            model_explorer, "visualize_from_config", autospec=True
        )
        views = {"built": spm_views["built"]}
        show_model_explorer(views, port=8123, open_browser=False)
        assert launch.call_args.kwargs == {"port": 8123, "no_open_in_browser": True}
        (config,) = launch.call_args.args
        (model,) = config.to_startup_configuration()["models"]
        assert Path(model["url"]).is_file()

        show_model_explorer(views, directory=tmp_path)
        assert (tmp_path / "graph.json").is_file()
        assert not launch.call_args.kwargs["no_open_in_browser"]

    def test_show_names_the_package_to_install(self, spm_views, monkeypatch):
        monkeypatch.setitem(sys.modules, "model_explorer", None)
        with pytest.raises(ModuleNotFoundError, match="ai-edge-model-explorer"):
            show_model_explorer({"built": spm_views["built"]})

    def test_show_requires_startup_support_before_writing(
        self, model_explorer, spm_views, tmp_path, monkeypatch
    ):
        monkeypatch.delattr(type(model_explorer.config()), "set_ui_state")
        with pytest.raises(ImportError, match=r"ai-edge-model-explorer>=0\.2\.0"):
            show_model_explorer(spm_views, directory=tmp_path)
        assert not any(tmp_path.iterdir())
