#
# Tests for preconditioner block solvers, model defaults and compiled stages
#
import dataclasses
import json
from types import SimpleNamespace

import pytest

import pybamm
import pybamm.rust
from pybamm.expression_tree.operations.serialise_kernel import decode, encode

P = pybamm.preconditioners
GAUSS_SEIDEL = P.Stage(None, composition="multiplicative")


class ExternalAnalysis:
    """The analysis class of another Rust extension."""

    def __init__(self, stages, indptr, indices):
        self.stages = stages


@dataclasses.dataclass(frozen=True)
class ExternalSolver(P.BlockSolver):
    """A block solver from another Rust extension."""

    label: str = "example"

    def specification(self):
        return {"solver": SimpleNamespace(BlockAnalysis=ExternalAnalysis)}


class ModelWithDefault(pybamm.BaseModel):
    """Uncoupled states a, b, c and d, in that order."""

    def __init__(self):
        super().__init__("model")
        states = [pybamm.Variable(name) for name in "abcd"]
        self.rhs = {state: -state for state in states}
        self.initial_conditions = {state: pybamm.Scalar(1) for state in states}

    @property
    def default_preconditioner(self):
        diagonal = P.Stage(0, schur_complement="diagonal")
        return {"a": P.Tridiagonal(stage=diagonal), "b": ExternalSolver()}


class ChildModel(ModelWithDefault):
    @property
    def default_preconditioner(self):
        return {"c": ExternalSolver(label="child", stage=GAUSS_SEIDEL)}


def compiled(preconditioner):
    return (
        pybamm.Discretisation(preconditioner=preconditioner)
        .process_model(ModelWithDefault())
        .preconditioner
    )


def stage(*blocks, index=None, composition="additive", schur_complement="exact"):
    """A compiled stage of blocks, each a solver and the states it solves."""
    return {
        "index": index,
        "composition": composition,
        "schur_complement": schur_complement,
        "blocks": [
            {"solver": solver, "states": [[i, i + 1] for i in states]}
            for solver, *states in blocks
        ],
    }


class TestBlockSolvers:
    @pytest.mark.parametrize(
        ("make", "match"),
        [
            (lambda: P.LU(stage=1.5), r"stage must be an integer"),
            (lambda: P.Jacobi(stage=True), r"stage must be an integer"),
            (lambda: P.ILU(fill=-1), r"must be a non-negative integer"),
            (lambda: P.ILU(fill=0.5), r"must be a non-negative integer"),
            (lambda: P.Stage(composition="sideways"), r"Unknown stage composition"),
            (lambda: P.Stage(schur_complement="rough"), r"Unknown stage schur_compl"),
        ],
    )
    def test_invalid(self, make, match):
        with pytest.raises(pybamm.OptionError, match=match):
            make()

    @pytest.mark.parametrize(
        "solver",
        [
            P.LU(),
            P.ILU(fill=2, stage=1),
            P.Jacobi(stage=P.Stage(0, composition="multiplicative")),
            ExternalSolver(label="custom", stage=3),
        ],
    )
    def test_serialisation_round_trip(self, solver):
        assert decode(json.loads(json.dumps(encode(solver)))) == solver


class TestDefaultPreconditioner:
    def test_empty_unless_overridden(self):
        assert pybamm.lithium_ion.SPM().default_preconditioner == {}
        assert compiled({}) == [stage((P.LU(), 0, 1, 2, 3))]

    def test_used_unless_a_preconditioner_is_given(self):
        a, b = ModelWithDefault().default_preconditioner.values()
        default = [
            stage((a, 0), index=0, schur_complement="diagonal"),
            stage((b, 1), (P.LU(), 2, 3)),
        ]
        assert compiled(None) == default
        jacobi = {"d": P.Jacobi()}
        for kwargs, expected in [
            ({}, default),
            ({"preconditioner": {}}, compiled({})),
            ({"preconditioner": jacobi}, compiled(jacobi)),
            ({"discretisation_kwargs": {"preconditioner": jacobi}}, compiled(jacobi)),
        ]:
            sim = pybamm.Simulation(ModelWithDefault(), **kwargs)
            sim.build()
            assert sim.built_model.preconditioner == expected

    def test_used_by_older_pickles(self):
        sim = pybamm.Simulation(ModelWithDefault())
        del sim._discretisation_kwargs["preconditioner"]
        sim.build()
        assert sim.built_model.preconditioner == compiled(None)
        del sim._disc._preconditioner
        built_model = sim._disc.process_model(ModelWithDefault())
        assert built_model.preconditioner == compiled(None)

    def test_loaded_instead_of_an_ancestors(self):
        from pybamm.expression_tree.operations.serialise import Serialise

        data = Serialise.serialise_custom_model(ChildModel())
        data["model"]["base_class"] = "nonexistent_module.ChildModel"
        data["model"]["base_class_mro"][0] = "nonexistent_module.ChildModel"
        with pytest.warns(UserWarning, match=r"Falling back to ancestor"):
            loaded = Serialise.load_custom_model(json.loads(json.dumps(data)))
        assert type(loaded) is ModelWithDefault
        assert loaded.default_preconditioner == ChildModel().default_preconditioner


class TestCompileStages:
    def test_stages_are_ordered(self):
        first, second = P.LU(stage=-1), P.LU(stage=2)
        assert compiled({"d": second, "c": P.ILU(), "b": first, "a": second}) == [
            stage((first, 1), index=-1),
            stage((second, 3), (second, 0), index=2),
            stage((P.ILU(), 2)),
        ]

    def test_blocks_follow_the_order_they_are_listed_in(self):
        c, a = P.ILU(stage=GAUSS_SEIDEL), P.ILU()
        assert compiled({"c": c, "a": a}) == [
            stage((c, 2), (a, 0), (P.LU(), 1, 3), composition="multiplicative")
        ]

    def test_errors(self):
        with pytest.raises(pybamm.ModelError, match=r"'aa' .* Close matches: \['a'\]"):
            compiled({"aa": P.LU()})
        with pytest.raises(pybamm.OptionError, match=r"of 'a' must be a block solver"):
            compiled({"a": P.LU})
        conflict = {"a": P.LU(stage=GAUSS_SEIDEL), "b": P.LU(stage=P.Stage())}
        with pytest.raises(pybamm.ModelError, match=r"conflicting settings"):
            compiled(conflict)


class TestAnalyse:
    # A bidiagonal pattern, each state coupled to the one before it
    PATTERN = ([0, 2, 4, 6, 7], [0, 1, 1, 2, 2, 3, 3])

    @pytest.mark.parametrize(
        ("preconditioner", "exact"),
        [
            ({}, True),
            ({"a": P.LU(stage=0), "c": P.LU(stage=1)}, True),
            # One state is solved exactly, but not the couplings of a stage's blocks
            ({"b": P.Jacobi(stage=0)}, True),
            ({"b": P.Jacobi()}, False),
            ({"a": P.Jacobi(stage=GAUSS_SEIDEL)}, True),
            ({"d": P.Jacobi(stage=GAUSS_SEIDEL)}, False),
            ({"b": P.LU(stage=P.Stage(0, schur_complement="none"))}, False),
        ],
    )
    def test_exact(self, preconditioner, exact):
        analysis = P.analyse(compiled(preconditioner), *self.PATTERN)
        assert analysis.exact is exact

    @pytest.mark.parametrize(
        ("solver", "exact"),
        [(P.Jacobi(), False), (P.Tridiagonal(), True), (P.ILU(fill=3), False)],
    )
    def test_exact_on_a_block(self, solver, exact):
        analysis = P.analyse([stage((solver, 0, 1, 2, 3))], *self.PATTERN)
        assert analysis.exact is exact

    def test_external_solver_is_analysed_by_its_own_extension(self):
        analysis = P.analyse(compiled(None), *self.PATTERN)
        assert isinstance(analysis, ExternalAnalysis)
        with pytest.raises(
            pybamm.rust.InvalidInputError, match=r"BlockAnalysis of its own extension"
        ):
            pybamm.rust.BlockAnalysis(analysis.stages, *self.PATTERN)

    @pytest.mark.parametrize(
        ("stage_changes", "block_changes", "match"),
        [
            ({}, {"states": [[0, 3]]}, r"cover each of the 4 states exactly once"),
            ({}, {"solver": "magic"}, r"unknown block solver \"magic\""),
            ({"schur_complement": "rough"}, {}, r"unknown Schur complement \"rough\""),
            ({"composition": "sideways"}, {}, r"unknown composition \"sideways\""),
        ],
    )
    def test_refused_stages(self, stage_changes, block_changes, match):
        block = {"solver": "lu", "states": [[0, 4]], **block_changes}
        stages = [{**stage(), "blocks": [block], **stage_changes}]
        with pytest.raises(pybamm.rust.InvalidInputError, match=match):
            pybamm.rust.BlockAnalysis(stages, *self.PATTERN)
