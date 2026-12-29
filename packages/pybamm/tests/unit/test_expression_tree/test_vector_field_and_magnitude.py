import warnings

import pytest

import pybamm


class TestVectorFieldAndMagnitude:
    def test_vector_field_and_component(self, mesh_2d):
        mesh = mesh_2d
        spatial_methods = {
            "macroscale": pybamm.FiniteVolume2D(),
        }
        disc = pybamm.Discretisation(mesh, spatial_methods)
        symbol_lr = pybamm.Scalar(1)
        symbol_tb = pybamm.Scalar(2)
        vector_field = pybamm.VectorField(symbol_lr, symbol_tb)
        # using constant increases coverage due to non-simplification of constants
        one = pybamm.Constant(1, "one")
        vf_plus_one = vector_field + one
        one_plus_vf = one + vector_field
        component_lr = pybamm.Component(vector_field, 0)
        component_tb = pybamm.Component(vector_field, 1)
        negative_vf = -vector_field
        vf_processed = disc.process_symbol(vector_field)
        vf_plus_one_processed = disc.process_symbol(vf_plus_one)
        one_plus_vf_processed = disc.process_symbol(one_plus_vf)
        component_lr_processed = disc.process_symbol(component_lr)
        component_tb_processed = disc.process_symbol(component_tb)
        negative_vf_processed = disc.process_symbol(negative_vf)

        assert component_lr_processed.evaluate() == 1
        assert component_tb_processed.evaluate() == 2
        assert vf_plus_one_processed == pybamm.VectorField(
            pybamm.Scalar(2), pybamm.Scalar(3)
        )
        assert vector_field.create_copy() == vector_field

        assert one_plus_vf_processed == pybamm.VectorField(
            pybamm.Scalar(2), pybamm.Scalar(3)
        )
        assert vf_plus_one_processed == pybamm.VectorField(
            pybamm.Scalar(2), pybamm.Scalar(3)
        )
        assert vf_processed == pybamm.VectorField(pybamm.Scalar(1), pybamm.Scalar(2))

        with pytest.raises(
            pybamm.DiscretisationError, match=r"Component can only be applied"
        ):
            disc.process_symbol(pybamm.Component(pybamm.Scalar(1), 0))

        assert negative_vf_processed == pybamm.VectorField(
            pybamm.Scalar(-1), pybamm.Scalar(-2)
        )

        thing_lr = pybamm.PrimaryBroadcast(pybamm.Scalar(1), "domain_1")
        thing_tb = pybamm.PrimaryBroadcast(pybamm.Scalar(2), "domain_2")
        with pytest.raises(ValueError, match=r"same domain"):
            pybamm.VectorField(thing_lr, thing_tb)

        vf_evaluates_on_edges = pybamm.VectorField(pybamm.Scalar(1), pybamm.Scalar(2))
        vf_evaluates_on_edges.lr_field._saved_evaluates_on_edges = dict.fromkeys(
            pybamm.expression_tree.symbol.DOMAIN_LEVELS, True
        )
        vf_evaluates_on_edges.tb_field._saved_evaluates_on_edges = dict.fromkeys(
            pybamm.expression_tree.symbol.DOMAIN_LEVELS, False
        )
        with pytest.raises(ValueError, match=r"must either"):
            vf_evaluates_on_edges.evaluates_on_edges("primary")

        assert component_lr.create_copy([vector_field]) == component_lr

    def test_magnitude_is_deprecated(self, mesh_2d):
        mesh = mesh_2d
        disc = pybamm.Discretisation(mesh, {"macroscale": pybamm.FiniteVolume2D()})
        vector_field = pybamm.VectorField(pybamm.Scalar(1), pybamm.Scalar(2))

        with pytest.warns(DeprecationWarning, match="Magnitude is deprecated"):
            magnitude_lr = pybamm.Magnitude(vector_field, "lr")
        with pytest.warns(DeprecationWarning, match="Magnitude is deprecated"):
            magnitude_tb = pybamm.Magnitude(vector_field, "tb")

        assert disc.process_symbol(magnitude_lr).evaluate() == 1
        assert disc.process_symbol(magnitude_tb).evaluate() == 2

        with (
            pytest.raises(
                pybamm.DiscretisationError, match=r"applied to a vector field"
            ),
            pytest.warns(DeprecationWarning, match="Magnitude is deprecated"),
        ):
            disc.process_symbol(pybamm.Magnitude(pybamm.Scalar(1), "lr"))

        with pytest.raises(
            pybamm.ModelError, match=r"must be 'lr' or 'tb', not 'asdf'"
        ):
            pybamm.Magnitude(vector_field, "asdf")

    def test_magnitude_internal_copies_do_not_warn(self):
        from pybamm.expression_tree.operations.serialise_kernel import decode, encode

        vector_field = pybamm.VectorField(pybamm.Scalar(1), pybamm.Scalar(2))
        with pytest.warns(DeprecationWarning, match="Magnitude is deprecated"):
            magnitude = pybamm.Magnitude(vector_field, "tb")

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            copied = magnitude.create_copy()
            rebuilt = decode(encode(magnitude))
        assert copied == magnitude
        assert rebuilt == magnitude
        assert rebuilt.direction == "tb"

    def test_component_and_norm_discretisation(self, mesh_2d):
        spatial_methods = {"macroscale": pybamm.FiniteVolume2D()}
        disc = pybamm.Discretisation(mesh_2d, spatial_methods)
        vector_field = pybamm.VectorField(pybamm.Scalar(3), pybamm.Scalar(4))

        comp_0 = disc.process_symbol(pybamm.Component(vector_field, 0))
        comp_1 = disc.process_symbol(pybamm.Component(vector_field, 1))
        assert comp_0.evaluate() == 3
        assert comp_1.evaluate() == 4

        norm = disc.process_symbol(pybamm.Norm(vector_field))
        assert norm.evaluate() == pytest.approx(5.0)

        with pytest.raises(
            pybamm.DiscretisationError, match=r"Component can only be applied"
        ):
            disc.process_symbol(pybamm.Component(pybamm.Scalar(1), 0))

        with pytest.raises(
            pybamm.DiscretisationError, match=r"Norm can only be applied"
        ):
            disc.process_symbol(pybamm.Norm(pybamm.Scalar(1)))

        with pytest.raises(pybamm.DiscretisationError, match=r"out of range"):
            disc.process_symbol(pybamm.Component(vector_field, -1))

    def test_mismatched_vector_field_components(self, mesh_2d):
        spatial_methods = {"macroscale": pybamm.FiniteVolume2D()}
        disc = pybamm.Discretisation(mesh_2d, spatial_methods)
        vf2 = pybamm.VectorField(pybamm.Scalar(1), pybamm.Scalar(2))
        vf3 = pybamm.VectorField(pybamm.Scalar(1), pybamm.Scalar(2), pybamm.Scalar(3))
        with pytest.raises(
            pybamm.DiscretisationError, match=r"Cannot combine VectorFields"
        ):
            disc.process_symbol(vf2 + vf3)
        one = pybamm.Scalar(1)
        with pytest.raises(pybamm.DiscretisationError, match=r"at least one"):
            disc._process_vector_field_binary(pybamm.Addition(one, one), one, one)

    def test_json_round_trip_preserves_all_components(self):
        # A 3-component field must survive serialisation; a two-component
        # _from_json would silently drop the third and later IndexError.
        from pybamm.expression_tree.operations.serialise_kernel import decode, encode

        vf = pybamm.VectorField(pybamm.Scalar(1), pybamm.Scalar(2), pybamm.Scalar(3))
        rebuilt = decode(encode(vf))
        assert rebuilt.n_components == 3
        assert rebuilt == vf

    def test_disc_state_vector_propagation(self, mesh_2d):
        # binary and unary operators on a discretised VectorField must carry
        # the _disc_state_vector attribute over to the result
        spatial_methods = {"macroscale": pybamm.FiniteVolume2D()}
        disc = pybamm.Discretisation(mesh_2d, spatial_methods)
        vector_field = pybamm.VectorField(pybamm.Scalar(1), pybamm.Scalar(2))
        disc_vf = disc.process_symbol(vector_field)
        marker = pybamm.StateVector(slice(0, 1))
        disc_vf = pybamm.VectorField(*disc_vf.components, disc_state_vector=marker)
        disc._discretised_symbols[vector_field] = disc_vf

        one = pybamm.Constant(1, "one")
        disc_sum = disc.process_symbol(vector_field + one)
        assert disc_sum.disc_state_vector is marker

        disc_neg = disc.process_symbol(-vector_field)
        assert disc_neg.disc_state_vector is marker

    def test_tensor_field_slicing_returns_lists(self):
        components = [pybamm.Scalar(1), pybamm.Scalar(2), pybamm.Scalar(3)]
        tensor_field = pybamm.TensorField(components)
        vector_field = pybamm.VectorField(*components)
        for field in (tensor_field, vector_field):
            sliced = field[:2]
            assert isinstance(sliced, list)
            assert [component.evaluate() for component in sliced] == [1.0, 2.0]
            assert field[1].evaluate() == 2.0
            assert field[(1,)].evaluate() == 2.0
            assert field[-1].evaluate() == 3.0

        rank2 = pybamm.TensorField(
            [
                [pybamm.Scalar(1), pybamm.Scalar(2)],
                [pybamm.Scalar(3), pybamm.Scalar(4)],
            ]
        )
        assert isinstance(rank2[0], list)
        assert [component.evaluate() for component in rank2[0]] == [1.0, 2.0]
        assert rank2[0, 1].evaluate() == 2.0

    def test_tensor_field_indexing_uses_components(self):
        class ReversedTensorField(pybamm.TensorField):
            @property
            def components(self):
                return list(reversed(self._children))

        field = ReversedTensorField(
            [pybamm.Scalar(1), pybamm.Scalar(2), pybamm.Scalar(3)]
        )
        sliced = field[:2]
        assert isinstance(sliced, list)
        assert [component.evaluate() for component in sliced] == [3.0, 2.0]
        assert field[0].evaluate() == 3.0
        assert field[(1,)].evaluate() == 2.0
