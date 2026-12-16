"""3D meshes of femwavemesh in spyro: axes, damping layer and material.

femwavemesh writes 3D meshes in ``(x, y, z)``; spyro reads them in
``(z, x, y)`` (:mod:`spyro.adaptivity.axes`). The damping layer in 3D is the
one of the article's code (``fem3d.py``), and the pilot samples a 3D model
node by node or element by element, with the jump of a faceted sea floor
kept exact element by element.
"""

import numpy as np
import pytest

import firedrake as fire

femwavemesh = pytest.importorskip("femwavemesh")
from femwavemesh import (  # noqa: E402
    BoxDomain,
    FacetedSurface,
    UniformSize,
    VelocityGrid3D,
    count_kmv_dofs,
    generate_mesh_3d,
    read_tetrahedra,
)

import spyro  # noqa: E402
from spyro.adaptivity.axes import (  # noqa: E402
    read_mesh,
    spyro_velocity,
    to_femwavemesh_axes,
    to_spyro_axes,
)
from spyro.adaptivity.pilot import broken_velocity, nodal_velocity  # noqa: E402
from spyro.solvers.damping_layer import damping_profile  # noqa: E402

BOX = BoxDomain(0.0, 1.0, 0.0, 0.8, -0.6, pad=0.15)


@pytest.fixture(scope="module")
def box_mesh(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A small tetrahedral mesh of :data:`BOX`.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory.

    Returns
    -------
    str
        Path of the mesh file.
    """
    path = tmp_path_factory.mktemp("meshes") / "box.msh"
    generate_mesh_3d(path, BOX, UniformSize(0.2))
    return str(path)


def wave_3d(mesh: fire.MeshGeometry, damping: bool = True) -> spyro.AcousticWave:
    """KMV3 acoustic wave on a mesh of :data:`BOX`, at 1.5 km/s.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        Mesh in spyro's ``(z, x, y)``.
    damping : bool, optional
        Add the damping layer in the pad of :data:`BOX`.

    Returns
    -------
    spyro.AcousticWave
        Wave with its mesh and velocity set.
    """
    dictionary = {
        "options": {"cell_type": "T", "variant": "lumped", "degree": 3, "dimension": 3},
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": 0.6,
            "length_x": 1.0,
            "length_y": 0.8,
            "mesh_type": "user_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.1, 0.5, 0.4)],
            "frequency": 5.0,
            "delay": 1.5,
            "delay_type": "multiples_of_minimum",
            "receiver_locations": [(-0.1, 0.3, 0.4), (-0.1, 0.7, 0.4)],
            "use_vertex_only_mesh": True,
        },
        "absorving_boundary_conditions": {
            "status": True,
            "abc_type": "nrbc",
            "free_surface": True,
            "damping_layer": (
                {"pad_length": BOX.pad, "reflection": 1e-3} if damping else None
            ),
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.05,
            "dt": 1e-3,
            "amplitude": 1,
            "output_frequency": 10**9,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "forward_output_filename": None,
            "fwi_velocity_model_output": False,
            "velocity_model_filename": None,
            "gradient_output": False,
            "gradient_filename": None,
            "adjoint_output": False,
            "adjoint_filename": None,
            "debug_output": False,
        },
    }
    wave = spyro.AcousticWave(dictionary=dictionary)
    wave.set_mesh(user_mesh=mesh)
    wave.set_initial_velocity_model(constant=1.5)
    return wave


def test_axes_round_trip() -> None:
    """The two permutations are inverse and cyclic (orientation kept)."""
    points = np.random.default_rng(0).standard_normal((5, 3))
    assert np.array_equal(to_femwavemesh_axes(to_spyro_axes(points)), points)
    assert np.array_equal(to_spyro_axes(points)[:, 0], points[:, 2])
    assert np.linalg.det(np.eye(3)[[2, 0, 1]]) == pytest.approx(1.0)
    grid = VelocityGrid3D(
        np.arange(8.0).reshape(2, 2, 2),
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
    )
    model = spyro_velocity(grid)
    x, y, z = np.array([0.3]), np.array([0.6]), np.array([-0.2])
    assert model(z, x, y) == grid(x, y, z)


def test_read_mesh_permutes_3d_coordinates(box_mesh: str) -> None:
    """A 3D femwavemesh mesh is read in ``(z, x, y)``: same volume, the same
    faces under each marker, the same KMV3 count as femwavemesh's, and the
    same as permuting the coordinates of the mesh Firedrake reads directly.

    Parameters
    ----------
    box_mesh : str
        Mesh fixture.
    """
    mesh = read_mesh(box_mesh, fire.COMM_WORLD)
    direct = fire.Mesh(box_mesh)
    direct.coordinates.dat.data[:] = to_spyro_axes(direct.coordinates.dat.data_ro)
    for m in (mesh, direct):
        lower = m.coordinates.dat.data_ro.min(axis=0)
        upper = m.coordinates.dat.data_ro.max(axis=0)
        assert np.allclose(lower, [BOX.z_min, BOX.x_min, BOX.y_min])
        assert np.allclose(upper, [BOX.z_max, BOX.x_max, BOX.y_max])
    one = fire.Constant(1.0)
    assert fire.assemble(one * fire.dx(domain=mesh)) == pytest.approx(0.48)
    # Top and bottom: x by y; sides x = const: y by z; sides y = const: x by z.
    areas = {1: 0.8, 2: 0.8, 3: 0.48, 4: 0.48, 5: 0.6, 6: 0.6}
    for marker, area in areas.items():
        assert fire.assemble(one * fire.ds(marker, domain=mesh)) == pytest.approx(area)
        assert fire.assemble(one * fire.ds(marker, domain=direct)) == pytest.approx(
            area
        )
    _, tetrahedra = read_tetrahedra(box_mesh)
    dofs = fire.FunctionSpace(mesh, "KMV", 3).dim()
    assert dofs == count_kmv_dofs(tetrahedra, 3)
    assert dofs == fire.FunctionSpace(direct, "KMV", 3).dim()
    # The refinement of a hierarchy inherits the permutation.
    fine = fire.MeshHierarchy(mesh, 1)[1]
    assert fire.assemble(one * fire.ds(5, domain=fine)) == pytest.approx(0.6)


def test_damping_profile_3d_is_the_articles(box_mesh: str) -> None:
    """In 3D the layer is :math:`\\gamma_{\\max} (\\max(d_x, d_y, d_z)/L)^2` at
    the nodes, as ``fem3d.py`` writes it in ``(x, y, z)``.

    Parameters
    ----------
    box_mesh : str
        Mesh fixture.
    """
    wave = wave_3d(read_mesh(box_mesh, fire.COMM_WORLD))
    wave.forward_solve()
    gamma = damping_profile(wave)
    space = gamma.function_space()
    nodes = (
        fire.Function(fire.VectorFunctionSpace(wave.mesh, space.ufl_element()))
        .interpolate(wave.mesh.coordinates)
        .dat.data_ro
    )
    x, y, z = to_femwavemesh_axes(nodes).T
    pad = BOX.pad
    x0, x1 = BOX.x_min + pad, BOX.x_max - pad
    y0, y1 = BOX.y_min + pad, BOX.y_max - pad
    distance = np.maximum(
        np.maximum(np.maximum(x0 - x, x - x1), np.maximum(y0 - y, y - y1)),
        BOX.z_min + pad - z,
    )
    distance = np.maximum(distance, 0.0) / pad
    article = 3 * 1.5 * np.log(1 / 1e-3) / (2 * pad) * distance * distance
    assert np.allclose(
        gamma.dat.data_ro, article, rtol=1e-12, atol=1e-12 * article.max()
    )
    # The y sides are damped: zero only in the interior.
    inside = (x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1) & (z >= BOX.z_min + pad)
    assert np.all(gamma.dat.data_ro[inside] == 0.0)
    assert np.all(gamma.dat.data_ro[~inside] > 0.0)


def test_damping_profile_2d_unchanged() -> None:
    """The 2D layer is bit for bit the one before the 3D extension."""
    from tests.on_one_core.test_damping_layer import PAD, build_wave

    wave = build_wave(damping=True)
    wave.forward_solve()
    mesh = wave.mesh
    coordinates = mesh.coordinates.dat.data_ro
    z_min = float(coordinates[:, 0].min())
    x_min, x_max = float(coordinates[:, 1].min()), float(coordinates[:, 1].max())
    gamma_max = 3.0 * 1.5 * np.log(1.0 / 1e-3) / (2.0 * PAD)
    z, x = fire.SpatialCoordinate(mesh)[0], fire.SpatialCoordinate(mesh)[1]
    d_x = fire.max_value(fire.max_value(x_min + PAD - x, x - (x_max - PAD)), 0.0)
    d_z = fire.max_value(z_min + PAD - z, 0.0)
    d = fire.max_value(d_x, d_z) / PAD
    space = damping_profile(wave).function_space()
    before = fire.Function(space).interpolate(gamma_max * d * d)
    assert np.array_equal(damping_profile(wave).dat.data_ro, before.dat.data_ro)


def smooth_model() -> VelocityGrid3D:
    """A smooth 3D model on a 0.05 km grid covering :data:`BOX`.

    Returns
    -------
    femwavemesh.VelocityGrid3D
        :math:`v = 1.5 + 0.5 x + 0.3 y - 0.4 z` (km/s), exact under the
        trilinear interpolation.
    """
    x = np.arange(0.0, 1.0001, 0.05)
    y = np.arange(0.0, 0.8001, 0.05)
    depth = np.arange(0.0, 0.6001, 0.05)
    D, Y, X = np.meshgrid(depth, y, x, indexing="ij")
    return VelocityGrid3D(1.5 + 0.5 * X + 0.3 * Y + 0.4 * D, x, y, depth)


def test_3d_velocity_nodal_and_broken_agree_on_a_smooth_model(box_mesh: str) -> None:
    """Node by node and element by element give the same smooth model, and
    the 2D call ``velocity(z, x)`` becomes ``velocity(z, x, y)`` in 3D.

    Parameters
    ----------
    box_mesh : str
        Mesh fixture.
    """
    mesh = read_mesh(box_mesh, fire.COMM_WORLD)
    space = fire.FunctionSpace(mesh, "KMV", 3)
    model = spyro_velocity(smooth_model())
    nodal = nodal_velocity(space, model)
    broken = broken_velocity(space, model)
    z, x, y = fire.SpatialCoordinate(mesh)
    exact = 1.5 + 0.5 * x + 0.3 * y - 0.4 * z
    assert fire.errornorm(exact, nodal) < 1e-12
    # Element by element the values sit 1e-6 of the way to the centres.
    assert fire.assemble((broken - nodal) ** 2 * fire.dx) ** 0.5 < 1e-5


def test_3d_broken_velocity_jumps_on_the_sea_floor(tmp_path) -> None:
    """With a mesh conforming to a faceted sea floor (marker 7), sampling
    element by element keeps water above and rock below exactly.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory of the mesh.
    """
    depth = np.array([[0.25, 0.3, 0.35], [0.3, 0.35, 0.4], [0.35, 0.4, 0.3]])
    floor = FacetedSurface(np.linspace(0.0, 1.0, 3), np.linspace(0.0, 0.8, 3), depth)
    path = generate_mesh_3d(
        tmp_path / "floor.msh", BOX, UniformSize(0.15), seafloor=floor
    )
    grid = smooth_model()
    layered = VelocityGrid3D(
        grid.values + 1.0, grid.x, grid.y, grid.depth, fixed_layer=(floor, 1.5)
    )
    mesh = read_mesh(path, fire.COMM_WORLD)
    assert fire.assemble(fire.Constant(1.0) * fire.dS(7, domain=mesh)) > 0.8
    space = fire.FunctionSpace(mesh, "KMV", 3)
    c = broken_velocity(space, spyro_velocity(layered))
    centres = to_femwavemesh_axes(
        fire.Function(fire.VectorFunctionSpace(mesh, "DG", 0))
        .interpolate(fire.SpatialCoordinate(mesh))
        .dat.data_ro
    )
    values = c.dat.data_ro.reshape(len(centres), -1)
    water = floor.side(centres) < 0
    assert water.any() and (~water).any()
    assert np.all(values[water] == 1.5)
    assert np.all(values[~water] > 2.0)


def test_loop_3d_meshes_and_budget(tmp_path) -> None:
    """The 3D loop's CPW mesh is femwavemesh's, and an adaptive mesh meets
    its budget within the loop's DOF tolerance.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    import hashlib

    from femwavemesh import CPWSize

    from spyro.adaptivity.automatic_loop import (
        AutomaticMeshAdaptation3D,
        LoopParameters,
    )

    grid = smooth_model()
    parameters = LoopParameters(tolerance=0.05, dof_tolerance=0.03, smoothing=0.1)
    loop = AutomaticMeshAdaptation3D(
        "adjoint", None, grid, BOX, 5.0, 3, tmp_path, parameters
    )
    path, dofs = loop.cpw_mesh(2.5)
    direct = generate_mesh_3d(tmp_path / "direct.msh", BOX, CPWSize(grid, 2.5, 5.0))
    assert (
        hashlib.sha256(path.read_bytes()).digest()
        == hashlib.sha256(direct.read_bytes()).digest()
    )
    assert dofs == count_kmv_dofs(read_tetrahedra(path)[1], 3)
    D, Y, X = np.meshgrid(grid.depth, grid.y, grid.x, indexing="ij")
    density = np.exp(-((X - 0.5) ** 2 + (Y - 0.4) ** 2 + (D - 0.3) ** 2) / 0.02)
    target = int(1.5 * dofs)
    adaptive, obtained = loop.adaptive_mesh(
        "adaptive", density, path, target, 2.5 * 1.5 ** (1 / 3)
    )
    assert abs(obtained / target - 1) <= 0.03
    assert loop.report["mesh_attempts"]["adaptive.msh"]["dofs"][-1] == obtained
    assert obtained == count_kmv_dofs(read_tetrahedra(adaptive)[1], 3)
    # Never coarser than the mesh it refines.
    assert np.all(
        loop.requested_size[str(adaptive)] <= loop.requested_size[str(path)] + 1e-12
    )
