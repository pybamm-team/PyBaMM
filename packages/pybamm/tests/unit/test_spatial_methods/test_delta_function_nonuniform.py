import numpy as np
import pytest

import pybamm


@pytest.mark.parametrize(
    "submesh_class", [pybamm.Uniform1DSubMesh, pybamm.Chebyshev1DSubMesh]
)
@pytest.mark.parametrize("npts", [20, 40])
@pytest.mark.parametrize("side", ["left", "right"])
def test_delta_function_integral_nonuniform(submesh_class, npts, side):
    """The integral of a delta function must equal value * domain length,
    independent of the mesh spacing."""
    domain = "negative electrode"
    length, value = 0.8, 3.0

    x = pybamm.SpatialVariable("x", domain=[domain], coord_sys="cartesian")
    geometry = {domain: {x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(length)}}}
    submesh_types = {domain: pybamm.MeshGenerator(submesh_class)}
    mesh = pybamm.Mesh(geometry, submesh_types, {x: npts})
    disc = pybamm.Discretisation(mesh, {domain: pybamm.FiniteVolume()})

    delta = pybamm.DeltaFunction(pybamm.Scalar(value), side, domain)
    vec = np.asarray(disc.process_symbol(delta).evaluate()).flatten()

    # integral = sum(value_i * cell_width_i)
    integral = np.sum(vec * mesh[domain].d_edges)
    np.testing.assert_allclose(integral, value * length)
