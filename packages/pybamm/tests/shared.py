#
# Shared methods and classes for testing
#
import importlib.metadata as importlib_metadata
import itertools
import pickle
import re
import socket

import casadi
import numpy as np
from scipy.sparse import eye

import pybamm


class DummyDiscretisationClass:
    boundary_conditions = None
    rhs = {}
    algebraic = {}


class SpatialMethodForTesting(pybamm.SpatialMethod):
    """Identity operators, no boundary conditions."""

    def __init__(self, options=None):
        super().__init__(options)

    def build(self, mesh):
        super().build(mesh)

    def gradient(self, symbol, discretised_symbol, boundary_conditions):
        n = 0
        for domain in symbol.domain:
            n += self.mesh[domain].npts
        gradient_matrix = pybamm.Matrix(eye(n))
        return gradient_matrix @ discretised_symbol

    def divergence(self, symbol, discretised_symbol, boundary_conditions):
        n = 0
        for domain in symbol.domain:
            n += self.mesh[domain].npts
        divergence_matrix = pybamm.Matrix(eye(n))
        return divergence_matrix @ discretised_symbol

    def internal_neumann_condition(
        self, left_symbol_disc, right_symbol_disc, left_mesh, right_mesh
    ):
        return pybamm.Scalar(0)

    def mass_matrix(self, symbol, boundary_conditions):
        n = 0
        for domain in symbol.domain:
            n += self.mesh[domain].npts
        mass_matrix = pybamm.Matrix(eye(n))
        return mass_matrix


def get_mesh_for_testing(
    xpts=None,
    rpts=10,
    Rpts=10,
    ypts=15,
    zpts=15,
    rcellpts=15,
    geometry=None,
    cc_submesh=None,
):
    param = pybamm.ParameterValues(
        values={
            "Electrode width [m]": 0.4,
            "Electrode height [m]": 0.5,
            "Negative tab width [m]": 0.1,
            "Negative tab centre y-coordinate [m]": 0.1,
            "Negative tab centre z-coordinate [m]": 0.0,
            "Positive tab width [m]": 0.1,
            "Positive tab centre y-coordinate [m]": 0.3,
            "Positive tab centre z-coordinate [m]": 0.5,
            "Negative electrode thickness [m]": 1 / 3,
            "Separator thickness [m]": 1 / 3,
            "Positive electrode thickness [m]": 1 / 3,
            "Negative particle radius [m]": 0.5,
            "Positive particle radius [m]": 0.5,
            "Inner cell radius [m]": 0.2,
            "Outer cell radius [m]": 1.0,
            "Negative minimum particle radius [m]": 0.0,
            "Negative maximum particle radius [m]": 1.0,
            "Positive minimum particle radius [m]": 0.0,
            "Positive maximum particle radius [m]": 1.0,
        }
    )

    if geometry is None:
        geometry = pybamm.battery_geometry(options={"particle size": "distribution"})
    param.process_geometry(geometry)

    submesh_types = {
        "negative electrode": pybamm.Uniform1DSubMesh,
        "separator": pybamm.Uniform1DSubMesh,
        "positive electrode": pybamm.Uniform1DSubMesh,
        "negative particle": pybamm.Uniform1DSubMesh,
        "positive particle": pybamm.Uniform1DSubMesh,
        "negative particle size": pybamm.Uniform1DSubMesh,
        "positive particle size": pybamm.Uniform1DSubMesh,
        "current collector": pybamm.SubMesh0D,
    }
    if cc_submesh:
        submesh_types["current collector"] = cc_submesh

    if xpts is None:
        xn_pts, xs_pts, xp_pts = 40, 25, 35
    else:
        xn_pts, xs_pts, xp_pts = xpts, xpts, xpts
    var_pts = {
        "x_n": xn_pts,
        "x_s": xs_pts,
        "x_p": xp_pts,
        "r_n": rpts,
        "r_p": rpts,
        "y": ypts,
        "z": zpts,
        "r_macro": rcellpts,
        "R_n": Rpts,
        "R_p": Rpts,
    }
    return pybamm.Mesh(geometry, submesh_types, var_pts)


def get_unit_3d_mesh_for_testing(geom_type="pouch", **geom_params):
    if geom_type == "pouch":
        x = pybamm.SpatialVariable("x", ["current collector"])
        y = pybamm.SpatialVariable("y", ["current collector"])
        z = pybamm.SpatialVariable("z", ["current collector"])
        x_max = geom_params.get("x_max", 1.0)
        y_max = geom_params.get("y_max", 2.0)
        z_max = geom_params.get("z_max", 3.0)
        geometry = {
            "current collector": {
                x: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(x_max)},
                y: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(y_max)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(z_max)},
            }
        }
        var_pts = {x: 5, y: 5, z: 5}
    elif geom_type == "cylinder":
        r = pybamm.SpatialVariable(
            "r", ["current collector"], coord_sys="cylindrical polar"
        )
        z = pybamm.SpatialVariable(
            "z", ["current collector"], coord_sys="cylindrical polar"
        )
        radius = geom_params.get("radius", 1.0)
        height = geom_params.get("height", 1.0)
        r_inner = geom_params.get("r_inner", 0.0)
        geometry = {
            "current collector": {
                r: {"min": pybamm.Scalar(r_inner), "max": pybamm.Scalar(radius)},
                z: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(height)},
            }
        }
        var_pts = {r: 5, z: 5}
    else:
        raise ValueError(f"geom_type '{geom_type}' not recognised")

    generator_params = {"h": 0.2}
    generator_params.update(geom_params)
    generator = pybamm.ScikitFemGenerator3D(geom_type, **generator_params)
    submesh_types = {"current collector": generator}
    return pybamm.Mesh(geometry, submesh_types, var_pts)


def get_3d_mesh_for_testing(
    xpts=5, ypts=5, zpts=5, geom_type="pouch", include_particles=False, **geom_params
):
    param = pybamm.ParameterValues(
        {
            "Electrode width [m]": 1.0,
            "Electrode height [m]": 1.0,
            "Electrode depth [m]": 1.0,
            "Negative electrode thickness [m]": 1 / 3,
            "Separator thickness [m]": 1 / 3,
            "Positive electrode thickness [m]": 1 / 3,
        }
    )

    x = pybamm.SpatialVariable(
        "x", ["negative electrode", "separator", "positive electrode"]
    )
    y = pybamm.SpatialVariable(
        "y", ["negative electrode", "separator", "positive electrode"]
    )
    z = pybamm.SpatialVariable(
        "z", ["negative electrode", "separator", "positive electrode"]
    )

    geometry = {
        "negative electrode": {
            x: {
                "min": pybamm.Scalar(0),
                "max": pybamm.Parameter("Negative electrode thickness [m]"),
            },
            y: {
                "min": pybamm.Scalar(0),
                "max": pybamm.Parameter("Electrode width [m]"),
            },
            z: {
                "min": pybamm.Scalar(0),
                "max": pybamm.Parameter("Electrode height [m]"),
            },
        },
        "separator": {
            x: {
                "min": pybamm.Parameter("Negative electrode thickness [m]"),
                "max": pybamm.Parameter("Separator thickness [m]")
                + pybamm.Parameter("Negative electrode thickness [m]"),
            },
            y: {
                "min": pybamm.Scalar(0),
                "max": pybamm.Parameter("Electrode width [m]"),
            },
            z: {
                "min": pybamm.Scalar(0),
                "max": pybamm.Parameter("Electrode height [m]"),
            },
        },
        "positive electrode": {
            x: {
                "min": pybamm.Parameter("Separator thickness [m]")
                + pybamm.Parameter("Negative electrode thickness [m]"),
                "max": pybamm.Parameter("Positive electrode thickness [m]")
                + pybamm.Parameter("Separator thickness [m]")
                + pybamm.Parameter("Negative electrode thickness [m]"),
            },
            y: {
                "min": pybamm.Scalar(0),
                "max": pybamm.Parameter("Electrode width [m]"),
            },
            z: {
                "min": pybamm.Scalar(0),
                "max": pybamm.Parameter("Electrode height [m]"),
            },
        },
    }
    param.process_geometry(geometry)

    # Create generator with parameters
    generator_params = {"h": 0.2}
    generator_params.update(geom_params)

    generator = pybamm.ScikitFemGenerator3D(geom_type, **generator_params)

    submesh_types = {
        "negative electrode": generator,
        "separator": generator,
        "positive electrode": generator,
    }

    var_pts = {x: xpts, y: ypts, z: zpts}

    return pybamm.Mesh(geometry, submesh_types, var_pts)


def get_p2d_mesh_for_testing(xpts=None, rpts=10):
    geometry = pybamm.battery_geometry()
    return get_mesh_for_testing(xpts=xpts, rpts=rpts, geometry=geometry)


def get_size_distribution_mesh_for_testing(
    xpts=None,
    rpts=10,
    Rpts=10,
    zpts=15,
    cc_submesh=pybamm.Uniform1DSubMesh,
):
    options = {"particle size": "distribution", "dimensionality": 1}
    geometry = pybamm.battery_geometry(options=options)
    return get_mesh_for_testing(
        xpts=xpts,
        rpts=rpts,
        Rpts=Rpts,
        zpts=zpts,
        geometry=geometry,
        cc_submesh=cc_submesh,
    )


def get_1p1d_mesh_for_testing(
    xpts=None,
    rpts=10,
    zpts=15,
    cc_submesh=pybamm.Uniform1DSubMesh,
):
    geometry = pybamm.battery_geometry(options={"dimensionality": 1})
    return get_mesh_for_testing(
        xpts=xpts, rpts=rpts, zpts=zpts, geometry=geometry, cc_submesh=cc_submesh
    )


def get_2p1d_mesh_for_testing(
    xpts=None,
    rpts=10,
    ypts=15,
    zpts=15,
    include_particles=True,
    cc_submesh=None,
):
    if cc_submesh is None:
        cc_submesh = pybamm.MeshGenerator(pybamm.ScikitUniform2DSubMesh)
    geometry = pybamm.battery_geometry(
        include_particles=include_particles, options={"dimensionality": 2}
    )
    return get_mesh_for_testing(
        xpts=xpts,
        rpts=rpts,
        ypts=ypts,
        zpts=zpts,
        geometry=geometry,
        cc_submesh=cc_submesh,
    )


def get_unit_2p1D_mesh_for_testing(ypts=15, zpts=15, include_particles=True):
    param = pybamm.ParameterValues(
        values={
            "Electrode width [m]": 1,
            "Electrode height [m]": 1,
            "Negative tab width [m]": 1,
            "Negative tab centre y-coordinate [m]": 0.5,
            "Negative tab centre z-coordinate [m]": 0,
            "Positive tab width [m]": 1,
            "Positive tab centre y-coordinate [m]": 0.5,
            "Positive tab centre z-coordinate [m]": 1,
            "Negative electrode thickness [m]": 0.3,
            "Separator thickness [m]": 0.3,
            "Positive electrode thickness [m]": 0.3,
        }
    )

    geometry = pybamm.battery_geometry(
        include_particles=include_particles, options={"dimensionality": 2}
    )
    param.process_geometry(geometry)

    var_pts = {"x_n": 3, "x_s": 3, "x_p": 3, "y": ypts, "z": zpts}

    submesh_types = {
        "negative electrode": pybamm.Uniform1DSubMesh,
        "separator": pybamm.Uniform1DSubMesh,
        "positive electrode": pybamm.Uniform1DSubMesh,
        "current collector": pybamm.MeshGenerator(pybamm.ScikitUniform2DSubMesh),
    }

    return pybamm.Mesh(geometry, submesh_types, var_pts)


def get_cylindrical_mesh_for_testing(
    xpts=10, rpts=10, rcellpts=15, include_particles=False
):
    geometry = pybamm.battery_geometry(
        include_particles=include_particles,
        options={"dimensionality": 1},
        form_factor="cylindrical",
    )
    return get_mesh_for_testing(
        xpts=xpts,
        rpts=rpts,
        rcellpts=rcellpts,
        geometry=geometry,
        cc_submesh=pybamm.MeshGenerator(pybamm.Uniform1DSubMesh),
    )


def get_discretisation_for_testing(
    xpts=None, rpts=10, mesh=None, cc_method=SpatialMethodForTesting
):
    if mesh is None:
        mesh = get_mesh_for_testing(xpts=xpts, rpts=rpts)
    spatial_methods = {
        "macroscale": SpatialMethodForTesting(),
        "negative particle": SpatialMethodForTesting(),
        "positive particle": SpatialMethodForTesting(),
        "negative particle size": SpatialMethodForTesting(),
        "positive particle size": SpatialMethodForTesting(),
        "current collector": cc_method(),
    }
    return pybamm.Discretisation(mesh, spatial_methods)


def get_p2d_discretisation_for_testing(xpts=None, rpts=10):
    return get_discretisation_for_testing(mesh=get_p2d_mesh_for_testing(xpts, rpts))


def get_size_distribution_disc_for_testing(xpts=None, rpts=10, Rpts=10, zpts=15):
    return get_discretisation_for_testing(
        mesh=get_size_distribution_mesh_for_testing(xpts, rpts, Rpts, zpts)
    )


def function_test(arg):
    return arg + arg


def multi_var_function_test(arg1, arg2):
    return arg1 + arg2


def multi_var_function_cube_test(arg1, arg2):
    return arg1 + arg2**3


def get_1p1d_discretisation_for_testing(xpts=None, rpts=10, zpts=15):
    return get_discretisation_for_testing(
        mesh=get_1p1d_mesh_for_testing(xpts, rpts, zpts),
        cc_method=pybamm.FiniteVolume,
    )


def get_2p1d_discretisation_for_testing(
    xpts=None, rpts=10, ypts=15, zpts=15, include_particles=True
):
    return get_discretisation_for_testing(
        mesh=get_2p1d_mesh_for_testing(xpts, rpts, ypts, zpts, include_particles),
        cc_method=pybamm.ScikitFiniteElement,
    )


def get_cylindrical_discretisation_for_testing(
    xpts=10, rpts=10, rcellpts=15, include_particles=False
):
    return get_discretisation_for_testing(
        mesh=get_cylindrical_mesh_for_testing(xpts, rpts, rcellpts, include_particles),
        cc_method=pybamm.FiniteVolume,
    )


def get_base_model_with_battery_geometry(**kwargs):
    model = pybamm.BaseModel()
    model._geometry = pybamm.battery_geometry(**kwargs)
    return model


def get_secondary_unstructured_solution_for_testing():
    """A solution holding ``"field"``, on a 1D x mesh by a y-z quad mesh."""
    from pybamm.meshes.unstructured_submesh import _make_quad_grid

    nodes, elements = _make_quad_grid(np.linspace(0, 2, 9), np.linspace(0, 1, 5))
    mesh = pybamm.UnstructuredSubMesh(nodes, elements, axis_names=["y", "z"])
    mesh.detect_box_boundaries()
    line_mesh = pybamm.SubMesh1D(np.array([0.0, 0.5, 1.0]), "cartesian")
    field = pybamm.StateVector(
        slice(0, 2 * mesh.npts),
        domains={"primary": ["line"], "secondary": ["current collector"]},
    ).with_mesh(line_mesh, secondary_mesh=mesh)
    model = pybamm.BaseModel()
    model._geometry = {"line": {"x": {}}, "current collector": {"y": {}, "z": {}}}
    model.variables = {"field": field}
    model.update_processed_variables(model.variables)
    return pybamm.Solution(np.array([0.0, 1.0]), np.ones((2 * mesh.npts, 2)), model, {})


def get_broken_input_model(convert_to_format=None):
    """Return the discretised model ``dv/dt = -sqrt(k) * v``.

    Its residual is NaN for any input ``k < 0``, whatever the state. Without
    ``convert_to_format`` it keeps the model's default format.
    """
    model = pybamm.BaseModel()
    v = pybamm.Variable("v")
    model.rhs = {v: -pybamm.sqrt(pybamm.InputParameter("k")) * v}
    model.initial_conditions = {v: 1.0}
    model.variables = {"v": v}
    if convert_to_format is not None:
        model.convert_to_format = convert_to_format
    pybamm.Discretisation().process_model(model)
    return model


def get_required_distribution_deps(package_name):
    pattern = re.compile(r"(?!.*extra\b)^([^<>=;\[]+)\b.*$")
    if json_deps := importlib_metadata.metadata(package_name).json.get("requires_dist"):
        return {m.group(1) for dep_name in json_deps if (m := pattern.match(dep_name))}
    return set()


def get_optional_distribution_deps(package_name):
    pattern = re.compile(rf"(?!.*{package_name}\b|.*docs\b|.*dev\b)^([^<>=;\[]+)\b.*$")
    if json_deps := importlib_metadata.metadata(package_name).json.get("requires_dist"):
        return {
            m.group(1)
            for dep_name in json_deps
            if (m := pattern.match(dep_name)) and "extra" in m.group(0)
        }
    return set()


def get_present_optional_import_deps(package_name, optional_distribution_deps=None):
    if optional_distribution_deps is None:
        optional_distribution_deps = get_optional_distribution_deps(package_name)

    present_optional_import_deps = set()
    for (
        import_pkg,
        distribution_pkgs,
    ) in importlib_metadata.packages_distributions().items():
        if any(dep in optional_distribution_deps for dep in distribution_pkgs):
            present_optional_import_deps.add(import_pkg)
    return present_optional_import_deps


def no_internet_connection():
    try:
        host = socket.gethostbyname("www.github.com")
        conn = socket.create_connection((host, 80), 2)
        conn.close()
        return False
    except (socket.gaierror, TimeoutError):
        return True


def assert_domain_equal(a, b):
    """Check that two domains are equal, ignoring empty domains"""
    a_dict = {k: v for k, v in a.items() if v != []}
    b_dict = {k: v for k, v in b.items() if v != []}
    assert a_dict == b_dict


def pickle_with_state(cls, state):
    """
    A pickle of an instance of ``cls`` with ``state``, as an earlier version that
    held that state wrote it.
    """
    instance = object.__new__(cls)
    vars(instance).update(state)
    return pickle.dumps(instance)


def get_mesh_for_testing_symbolic():
    submesh_types = {"domain": pybamm.SymbolicUniform1DSubMesh}
    geometry = {
        "domain": {"x": {"min": pybamm.Scalar(0), "max": pybamm.Scalar(2)}},
    }
    var_pts = {"x": 15}
    mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
    return mesh


def get_mesh_for_testing_symbolic_concatenation():
    submesh_types = {
        "domain 1": pybamm.SymbolicUniform1DSubMesh,
        "domain 2": pybamm.SymbolicUniform1DSubMesh,
    }
    geometry = {
        "domain 1": {"x": {"min": pybamm.Scalar(0), "max": pybamm.Scalar(2)}},
        "domain 2": {"x": {"min": pybamm.Scalar(2), "max": pybamm.Scalar(4)}},
    }
    var_pts = {"x": 15}
    mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
    return mesh


def get_spherical_mesh_for_testing_symbolic():
    submesh_types = {"spherical domain": pybamm.SymbolicUniform1DSubMesh}
    geometry = {
        "spherical domain": {"r_n": {"min": pybamm.Scalar(0), "max": pybamm.Scalar(2)}},
    }
    var_pts = {"r_n": 15}
    mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
    return mesh


def get_cylindrical_mesh_for_testing_symbolic():
    submesh_types = {"cylindrical domain": pybamm.SymbolicUniform1DSubMesh}
    cylindrical_r = pybamm.SpatialVariable(
        "r", ["cylindrical domain"], coord_sys="cylindrical polar"
    )
    geometry = {
        "cylindrical domain": {
            cylindrical_r: {"min": pybamm.Scalar(0), "max": pybamm.Scalar(2)}
        },
    }
    var_pts = {cylindrical_r: 15}
    mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
    return mesh


def get_symbolic_length_discretisation_for_testing(
    radius, electrode_length=None, coord_sys="spherical polar", spatial_method=None
):
    """
    A "particle" domain with an "electrode" secondary domain, where a length that is
    not a :class:`pybamm.Scalar` is meshed with a symbolic uniform submesh.
    ``spatial_method`` discretises the particle, and defaults to finite volumes.
    """
    if electrode_length is None:
        electrode_length = pybamm.Scalar(1)
    if spatial_method is None:
        spatial_method = pybamm.FiniteVolume()
    r = pybamm.SpatialVariable(
        "r",
        ["particle"],
        auxiliary_domains={"secondary": "electrode"},
        coord_sys=coord_sys,
    )
    x = pybamm.SpatialVariable("x", ["electrode"], coord_sys="cartesian")
    geometry = {
        "particle": {r: {"min": pybamm.Scalar(0), "max": radius}},
        "electrode": {x: {"min": pybamm.Scalar(0), "max": electrode_length}},
    }

    def submesh_type(length):
        if isinstance(length, pybamm.Scalar):
            return pybamm.Uniform1DSubMesh
        return pybamm.SymbolicUniform1DSubMesh

    submesh_types = {
        "particle": submesh_type(radius),
        "electrode": submesh_type(electrode_length),
    }
    mesh = pybamm.Mesh(geometry, submesh_types, {r: 6, x: 3})
    spatial_methods = {"particle": spatial_method, "electrode": pybamm.FiniteVolume()}
    return pybamm.Discretisation(mesh, spatial_methods)


def assert_constant_matrix_factors(symbol):
    """
    Check that every Kronecker product, and the left side of every matrix product,
    in ``symbol`` is constant.
    """
    for node in symbol.pre_order():
        if isinstance(node, pybamm.KroneckerProduct):
            assert node.is_constant(), node
        if isinstance(node, pybamm.MatrixMultiplication):
            assert node.left.is_constant(), node


def assert_symbolic_mesh_matches_numeric(
    symbolic, numeric, y, inputs, check_jacobian=True
):
    """
    Check that ``symbolic``, discretised on a mesh with a symbolic length, keeps its
    matrix factors constant and agrees with ``numeric``, discretised on the equivalent
    fixed mesh, in value, through the Python evaluator and (if ``check_jacobian``) in
    its Jacobian.
    """
    assert_constant_matrix_factors(symbolic)
    expected = numeric.evaluate(0, y)
    tolerance = {"rtol": 1e-12, "atol": 1e-12}
    np.testing.assert_allclose(
        symbolic.evaluate(0, y, inputs=inputs), expected, **tolerance
    )
    np.testing.assert_allclose(
        pybamm.EvaluatorPython(symbolic)(0, y, inputs), expected, **tolerance
    )
    if not check_jacobian:
        return
    state = pybamm.StateVector(slice(0, y.shape[0]))
    np.testing.assert_allclose(
        symbolic.jac(state).evaluate(0, y, inputs=inputs).toarray(),
        numeric.jac(state).evaluate(0, y).toarray(),
        **tolerance,
    )


def concatenated_states(states):
    """Join a solution's per-segment ``all_ys`` or ``all_yps`` along time."""
    if isinstance(states[0], casadi.DM | casadi.MX):
        return casadi.horzcat(*states)
    return np.hstack(states)


def assert_sub_solutions_meet(solution):
    """Assert each sub-solution starts at the float after the previous one ends.

    Parameters
    ----------
    solution : :class:`pybamm.Solution`
        The solution whose sub-solutions to check.
    """
    sub_solutions = [sub for sub in solution.sub_solutions if len(sub.t)]
    for before, after in itertools.pairwise(sub_solutions):
        end = before.t[-1]
        np.testing.assert_array_equal(
            after.t[0],
            np.nextafter(end, np.inf),
            err_msg=f"a sub-solution ends at {end!r} but the next starts at "
            f"{after.t[0]!r}",
        )


POUCH_OPTIONS = {"current collector": "potential pair", "dimensionality": 2}
POUCH_PTS = {"x_n": 4, "x_s": 4, "x_p": 4, "r_n": 4, "r_p": 4, "y": 8, "z": 8}


def build_rust_model(model, var_pts=None):
    """Set up `model` on the Rust backend, returning its built model and core."""
    model.convert_to_format = "rust"
    sim = pybamm.Simulation(model, var_pts=var_pts)
    sim.build()
    sim.solver.set_up(sim.built_model, inputs=[{}])
    return sim.built_model, sim.solver._setup["rust_model"]


def dense_rust_jacobian(built_model, rust_model):
    """Assemble the Rust merged CSC at `y0` and scatter it dense."""
    import numpy as np
    from scipy import sparse

    n = built_model.len_rhs_and_alg
    y = np.ascontiguousarray(np.asarray(built_model.y0_list[0]).flatten().astype(float))
    jac_data = np.zeros(rust_model.nnz)
    rust_model.assemble_jacobian_csc_into(0.0, y, 0.0, np.array([]), jac_data)
    colptr, rowind = rust_model.csc_sparsity_pattern()
    dense = sparse.csc_matrix(
        (jac_data, np.asarray(rowind), np.asarray(colptr)), shape=(n, n)
    ).toarray()
    return y, dense


def dense_casadi_jacobian(model, y, var_pts=None):
    """The same Jacobian off the CasADi backend, for a value comparison."""
    import casadi
    import numpy as np

    model.convert_to_format = "casadi"
    sim = pybamm.Simulation(model, var_pts=var_pts)
    sim.build()
    sim.solver.set_up(sim.built_model, inputs=[{}])
    return np.array(
        sim.built_model.jac_rhs_algebraic_eval(
            casadi.DM(0.0), casadi.DM(y), casadi.DM(np.zeros((0, 1)))
        )
    )
