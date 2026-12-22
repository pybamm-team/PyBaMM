"""Exercise a real, independently linked graph alongside PyBaMM's own extension."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_type

import lowering_example as extension
import numpy as np
import pytest

import pybamm
import pybamm.rust
from pybamm.solvers.rust_lowering import RustModelLowering

if TYPE_CHECKING:

    def _check_lowering_types(model: pybamm.BaseModel, symbol: pybamm.Symbol) -> None:
        local = RustModelLowering(model, [], graph_type=extension.ExprGraph)
        assert_type(local.graph, extension.ExprGraph)
        assert_type(local.lower(symbol), extension.Expr)
        assert_type(local.lowered(symbol), extension.Expr | None)
        assert_type(local.function(symbol, "ic"), extension.CompiledFunction)
        assert_type(local.outputs_function({"x": symbol}), extension.CompiledFunction)
        assert_type(local.compile_model(), extension.CompiledModel)
        assert_type(local.compiled, extension.CompiledModel | None)

        shared = RustModelLowering.of(model, [])
        assert_type(shared.graph, pybamm.rust.ExprGraph)
        assert_type(shared.lower(symbol), pybamm.rust.Expr)
        assert_type(shared.function(symbol, "ic"), pybamm.rust.CompiledFunction)
        assert_type(shared.compile_model(), pybamm.rust.CompiledModel)


class DiagonalSolver(pybamm.preconditioners.BlockSolver):
    """The extension's block solver."""

    def specification(self):
        return {"solver": extension.diagonal_solver()}


class TestExtension:
    def test_model_and_initial_conditions_stay_on_their_graph(self):
        simulation = pybamm.Simulation(pybamm.lithium_ion.SPM())
        simulation.build()
        model = simulation.built_model
        shared = RustModelLowering.of(model, [])
        original = shared.compile_model()

        local = RustModelLowering(model, [], graph_type=extension.ExprGraph)
        compiled = local.compile_model(output_variables=["Voltage [V]"])
        assert type(compiled) is extension.CompiledModel
        assert not isinstance(compiled, pybamm.rust.CompiledModel)
        assert compiled.graph is local.graph
        assert extension.n_states(compiled) == model.len_rhs_and_alg
        assert type(compiled.jacobian) is extension.CompiledJacobian
        root = local.lower(model.concatenated_rhs)
        assert type(local.graph.view([root])) is extension.DagView
        assert compiled.outputs[0].output_len == 1
        initial = local.function(model.concatenated_initial_conditions, "ic")
        assert type(initial) is extension.CompiledFunction
        assert not isinstance(initial, pybamm.rust.CompiledFunction)
        state = model.concatenated_initial_conditions.evaluate().ravel()
        np.testing.assert_allclose(
            initial(0.0, state, []), state, rtol=1e-13, atol=1e-14
        )
        assert RustModelLowering.of(model, []) is shared
        assert shared.compiled is original

    def test_block_solver_from_the_extension(self):
        def voltage(block_solver):
            simulation = pybamm.Simulation(
                pybamm.lithium_ion.SPMe(),
                solver=pybamm.IDAKLUSolver(
                    options={"linear_solver": "SUNLinSol_SPGMR"}
                ),
                preconditioner={"Porosity times concentration [mol.m-3]": block_solver},
            )
            return simulation.solve([0, 600])["Voltage [V]"](np.linspace(0, 600, 20))

        np.testing.assert_allclose(
            voltage(DiagonalSolver()),
            voltage(pybamm.preconditioners.Jacobi()),
            rtol=1e-10,
        )

    def test_extension_rejects_an_expression_from_the_builtin_module(self):
        expression = pybamm.rust.ExprGraph().scalar(1.0)
        with pytest.raises(TypeError, match="Expr"):
            extension.ExprGraph().compile_model(expression, [1.0], [0, 1], [0])

    @pytest.mark.parametrize("bindings", [pybamm.rust, extension])
    def test_invalid_table_becomes_a_model_error(self, bindings):
        assert extension.InvalidInputError is not pybamm.rust.InvalidInputError
        graph = bindings.ExprGraph()
        assert graph.InvalidInputError is bindings.InvalidInputError
        x = np.arange(5.0)
        table = pybamm.Interpolant(x, x**2, pybamm.t, interpolator="cubic")
        with pytest.raises(pybamm.ModelError, match=r"(?i)casadi") as caught:
            table._rust_table(
                graph,
                graph.interpolant_1d_cubic,
                [0.0, np.nan],
                np.zeros(4),
                graph.time(),
            )
        assert isinstance(caught.value.__cause__, bindings.InvalidInputError)

    @pytest.mark.parametrize("bindings", [pybamm.rust, extension])
    def test_unrelated_conversion_error_propagates(self, bindings):
        class InvalidOrder:
            def __index__(self):
                raise ValueError("order conversion failed")

        graph = bindings.ExprGraph()
        x = np.arange(2.0)
        table = pybamm.Interpolant(x, x, pybamm.t)
        with pytest.raises(ValueError, match="order conversion failed"):
            table._rust_table(
                graph,
                graph.interpolant_nd,
                [x, x],
                np.zeros(4),
                InvalidOrder(),
                [graph.time(), graph.time()],
            )
