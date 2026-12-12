import pytest

import pybamm


class TestSubMesh0D:
    def test_exceptions(self):
        position = {"x": {"position": 0}, "y": {"position": 0}}
        with pytest.raises(pybamm.GeometryError):
            pybamm.SubMesh0D(position)

    def test_dimension(self):
        submesh = pybamm.SubMesh0D({"x": {"position": 1}})
        assert submesh.dimension == 0
        assert pybamm.SubMesh0D._from_json(submesh.to_json()).dimension == 0

    def test_init(self):
        position = {"x": {"position": 1}}
        generator = pybamm.SubMesh0D
        mesh = generator(position, None)
        mesh.add_ghost_meshes()
