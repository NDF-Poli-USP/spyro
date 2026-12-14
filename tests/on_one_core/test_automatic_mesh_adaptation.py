"""Automatic mesh adaptation: meshes, size law, adjoint pilot and loop.

The pilot test checks the dual-weighted-residual identity of the adjoint
indicator, which is exact for the linear scheme and the quadratic trace
functional: the localized residual of the prolonged coarse trajectory,
weighted by the automated adjoint of the refined scheme, sums to
``-2 J`` of the refined solution.
"""

import os

import numpy as np
import pytest

import firedrake as fire
from checkpoint_schedules import StorageType

femwavemesh = pytest.importorskip("femwavemesh")
from femwavemesh import (  # noqa: E402
    AdaptiveSizeField,
    RectangularDomain,
    VelocityGrid,
    count_kmv_dofs,
    generate_mesh,
    local_mesh_size,
    mean_edge_lengths,
    read_triangulation,
)

import spyro.adaptivity.automatic_loop as automatic_loop  # noqa: E402
from spyro.adaptivity import TwoLevelPilot, gradient_density  # noqa: E402
from spyro.adaptivity.pilot import InterpolationError  # noqa: E402
from spyro.adaptivity.automatic_loop import (  # noqa: E402
    AutomaticMeshAdaptation,
    LoopParameters,
)

INTERFACE = -0.3
# The pilot and loop tests take minutes (several refined adjoint solves);
# they run only when SPYRO_HEAVY_TESTS=1.
heavy = pytest.mark.skipif(os.environ.get("SPYRO_HEAVY_TESTS") != "1",
                           reason="heavy test: set SPYRO_HEAVY_TESTS=1 to run")
DOMAIN = RectangularDomain(z_min=-1.0, x_min=0.0, x_max=1.2, pad=0.2)
RECEIVERS = [(-0.1, x) for x in np.linspace(0.2, 1.0, 9)]


def two_layer(z: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Water over a faster layer, with the jump at ``INTERFACE``.

    Parameters
    ----------
    z : numpy.ndarray
        Depths.
    x : numpy.ndarray
        Horizontal positions.

    Returns
    -------
    numpy.ndarray
        Velocity (km/s).
    """
    return np.where(np.asarray(z) > INTERFACE, 1.5, 2.5) + 0.0 * np.asarray(x)


def velocity_grid(spacing: float = 0.01) -> VelocityGrid:
    """The two-layer model on a grid covering the domain.

    Parameters
    ----------
    spacing : float, optional
        Grid spacing (km).

    Returns
    -------
    VelocityGrid
        The model, sampled at the cell centres of the grid rows so that the
        jump stays between two rows.
    """
    z = np.arange(DOMAIN.z_min, DOMAIN.z_max + spacing / 2, spacing)
    x = np.arange(DOMAIN.x_min, DOMAIN.x_max + spacing / 2, spacing)
    Z, X = np.meshgrid(z, x, indexing="ij")
    return VelocityGrid(two_layer(Z - 1e-9, X), z[0], x[0], spacing, spacing)


def dictionary(n_shots: int = 1, final_time: float = 0.6,
               free_surface: bool = True, damping: bool = False) -> dict:
    """spyro dictionary of the small test problem.

    Parameters
    ----------
    n_shots : int, optional
        Number of sources.
    final_time : float, optional
        Duration (s).
    free_surface : bool, optional
        Pressure-free top surface; ``False`` keeps the natural (rigid) top.
    damping : bool, optional
        Quadratic damping layer in the pad.

    Returns
    -------
    dict
        Model dictionary with KMV2 triangles and non-reflecting boundaries.
    """
    sources = [(-0.05, 0.4), (-0.05, 0.8)][:n_shots]
    return {
        "options": {"cell_type": "T", "variant": "lumped", "degree": 2,
                    "dimension": 2},
        "parallelism": {"type": "spatial"},
        "mesh": {"length_z": 1.0, "length_x": 1.2, "length_y": 0.0,
                 "mesh_type": "user_mesh"},
        "acquisition": {"source_type": "ricker", "source_locations": sources,
                        "frequency": 5.0, "delay": 1.5,
                        "delay_type": "multiples_of_minimum",
                        "receiver_locations": RECEIVERS},
        "absorving_boundary_conditions": {
            "status": True, "abc_type": "nrbc", "free_surface": free_surface,
            "damping_layer": ({"pad_length": DOMAIN.pad, "reflection": 1e-3}
                              if damping else None)},
        "time_axis": {"initial_time": 0.0, "final_time": final_time,
                      "dt": 1e-3, "amplitude": 1, "output_frequency": 10**9,
                      "gradient_sampling_frequency": 1},
        "visualization": {"forward_output": False, "forward_output_filename": None,
                          "fwi_velocity_model_output": False,
                          "velocity_model_filename": None, "gradient_output": False,
                          "gradient_filename": None, "adjoint_output": False,
                          "adjoint_filename": None, "debug_output": False},
    }


def late_window(times: np.ndarray, shot: int) -> np.ndarray:
    """Window that drops the first 0.25 s of every trace.

    Parameters
    ----------
    times : numpy.ndarray
        Sample times.
    shot : int
        Source index (unused: the window is the same for every shot).

    Returns
    -------
    numpy.ndarray
        Boolean ``(n_times, n_receivers)``.
    """
    return np.broadcast_to(times[:, None] > 0.25, (len(times), len(RECEIVERS)))


def cpw_size(cpw: float, frequency: float = 5.0) -> VelocityGrid:
    """Uniform-CPW target size of the two-layer model.

    Parameters
    ----------
    cpw : float
        Cells per wavelength.
    frequency : float, optional
        Peak frequency (Hz).

    Returns
    -------
    VelocityGrid
        Target edge length :math:`v_p / (C f)` on a grid.
    """
    return velocity_grid().scaled(1.0 / (cpw * frequency))


@pytest.fixture(scope="module")
def cpw_mesh(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A coarse CPW mesh conforming to the interface.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory.

    Returns
    -------
    str
        Path of the mesh file.
    """
    path = tmp_path_factory.mktemp("meshes") / "cpw3.msh"
    generate_mesh(path, DOMAIN, cpw_size(3.0), conforming_depths=[INTERFACE])
    return str(path)


def test_loop_meshes_come_from_femwavemesh(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop builds its meshes with femwavemesh, from spyro's size law.

    A uniform-CPW mesh of the loop is the mesh :func:`femwavemesh.generate_mesh`
    writes for the size :math:`v/(C f)` of the loop's velocity, and its DOFs
    are those of the KMV space Firedrake builds on it.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    monkeypatch : pytest.MonkeyPatch
        Records the calls of the loop to the mesh generator.
    """
    calls = []

    def recorded(*args: object, **kwargs: object) -> object:
        """Record a call and generate the mesh.

        Parameters
        ----------
        *args : object
            Positional arguments of :func:`femwavemesh.generate_mesh`.
        **kwargs : object
            Keyword arguments of :func:`femwavemesh.generate_mesh`.

        Returns
        -------
        object
            What the generator returns.
        """
        calls.append((args, kwargs))
        return femwavemesh.generate_mesh(*args, **kwargs)

    monkeypatch.setattr(automatic_loop, "generate_mesh", recorded)
    pilot = TwoLevelPilot(dictionary(), two_layer)
    parameters = LoopParameters(tolerance=0.05, grid_spacing=0.01)
    loop = AutomaticMeshAdaptation(
        "cpw",
        pilot,
        velocity_grid(),
        DOMAIN,
        frequency=5.0,
        degree=2,
        output_dir=tmp_path,
        parameters=parameters,
        conforming_depths=[INTERFACE],
    )
    path, dofs = loop.cpw_mesh(3.0)
    if fire.COMM_WORLD.rank == 0:
        ((args, kwargs),) = calls
        assert args[0] == path and args[1] is DOMAIN
        z, x = DOMAIN.grid(parameters.grid_spacing)
        Z, X = np.meshgrid(z, x, indexing="ij")
        expected = femwavemesh.cpw_size(
            velocity_grid()(Z, X) * loop.size_factor, 3.0, 5.0
        )
        assert np.array_equal(args[2].values, expected)
        assert args[3] == (INTERFACE,)
    assert dofs == fire.FunctionSpace(fire.Mesh(str(path)), "KMV", 2).dim()


def test_mesh_markers_interface_and_dofs(cpw_mesh: str) -> None:
    """Markers follow spyro's convention, the interface is a mesh line and
    the DOF count matches Firedrake's.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    """
    mesh = fire.Mesh(cpw_mesh)
    one = fire.Constant(1.0)
    lengths = [fire.assemble(one * fire.ds(k, domain=mesh)) for k in (1, 2, 3, 4)]
    width = DOMAIN.x_max - DOMAIN.x_min
    height = DOMAIN.z_max - DOMAIN.z_min
    assert np.allclose(lengths, [width, width, height, height])
    z = mesh.coordinates.dat.data_ro[:, 0]
    assert z.min() == pytest.approx(DOMAIN.z_min)
    assert np.sum(np.isclose(z, INTERFACE)) >= 5

    points, triangles = read_triangulation(cpw_mesh)
    # The structured size field is honoured: median edge close to v / (C f).
    lengths = mean_edge_lengths(points, triangles)
    above = points[triangles][:, :, 0].mean(axis=1) > INTERFACE
    assert np.median(lengths[above]) == pytest.approx(1.5 / 15.0, rel=0.15)
    assert np.median(lengths[~above]) == pytest.approx(2.5 / 15.0, rel=0.15)
    for degree in (2, 4):
        V = fire.FunctionSpace(mesh, "KMV", degree)
        assert count_kmv_dofs(triangles, degree) == V.dim()
    edges = points[triangles[:, 1:]] - points[triangles[:, :1]]
    areas = 0.5 * np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0])
    assert areas.sum() == pytest.approx(width * height)


def test_size_law_budget_and_bounds(cpw_mesh: str) -> None:
    """The size law meets a budget, stays within its bounds and refines where
    the density is large.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    """
    spacing = 0.01
    z, x = DOMAIN.grid(spacing)
    points, triangles = read_triangulation(cpw_mesh)
    current = local_mesh_size(points, triangles, z, x)
    Z, X = np.meshgrid(z, x, indexing="ij")
    density = gradient_density(velocity_grid()(Z, X), spacing, 0.03,
                               DOMAIN.in_interior(Z, X))
    assert np.all(density[~DOMAIN.in_interior(Z, X)] == 0.0)

    field = AdaptiveSizeField(density, current, z, x)
    field.set_floor(velocity_grid()(Z, X), 5.0, equivalent_cpw=6.0)
    base = float((current ** -2).sum() * spacing**2)
    scale = field.scale_for(1.3 * base)
    field.set_scale(scale)
    assert field.relative_cost(scale) == pytest.approx(1.3 * base, rel=1e-3)
    assert np.all(field.h <= current + 1e-12)
    assert np.all(field.h >= field.h_min - 1e-12)
    near = np.abs(Z - INTERFACE) < 0.02
    far = DOMAIN.in_interior(Z, X) & (np.abs(Z - INTERFACE) > 0.3)
    assert np.median(field.h[near] / current[near]) < np.median(field.h[far] / current[far])


@pytest.mark.parametrize("damping", [False, True])
def test_pilot_adjoint_identity_quick(cpw_mesh: str, damping: bool) -> None:
    """The adjoint indicator closes the dual-weighted-residual identity on a
    short propagation, quick enough to run by default.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    damping : bool
        Damping layer in the pad.
    """
    pilot = TwoLevelPilot(dictionary(final_time=0.35, damping=damping), two_layer)
    result = pilot.run(cpw_mesh, compute_indicator=True)
    assert result.adjoint_shots == [0]
    assert result.identity_ratios[0] == pytest.approx(-1.0, abs=1e-8)
    if fire.COMM_WORLD.rank == 0:
        assert result.indicators.shape == (1, result.centroids.shape[0])


def test_full_localization_is_the_default(cpw_mesh: str) -> None:
    """``adjoint_localization="full"`` is the default indicator, bit for bit.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    """
    case = dictionary(final_time=0.35)
    default = TwoLevelPilot(case, two_layer).run(cpw_mesh, compute_indicator=True)
    full = TwoLevelPilot(case, two_layer, adjoint_localization="full").run(
        cpw_mesh, compute_indicator=True
    )
    assert full.identity_ratios == default.identity_ratios
    assert full.localization_ratios == default.localization_ratios
    assert full.identity_ratios[0] == pytest.approx(-1.0, abs=1e-8)
    if fire.COMM_WORLD.rank == 0:
        assert np.array_equal(full.indicators, default.indicators)


def test_unknown_localization_is_refused() -> None:
    """An unknown localization raises."""
    with pytest.raises(ValueError, match="localization"):
        TwoLevelPilot(dictionary(), two_layer, adjoint_localization="half")


def test_interpolation_error_vanishes_on_coarse_functions(cpw_mesh: str) -> None:
    """The weight of the interpolant localization vanishes on a prolonged
    coarse function, and the localized residual with it.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    """
    pilot = TwoLevelPilot(dictionary(), two_layer)
    coarse_mesh, fine_mesh = pilot.load_meshes(cpw_mesh, levels=1)
    degree = pilot.dictionary["options"]["degree"]
    V_c = fire.FunctionSpace(coarse_mesh, "KMV", degree)
    V_f = fire.FunctionSpace(fine_mesh, "KMV", degree)
    z, x = fire.SpatialCoordinate(coarse_mesh)
    coarse = fire.Function(V_c).interpolate(fire.sin(3.0 * z) * fire.cos(2.0 * x))
    lam = fire.Function(V_f)
    fire.prolong(coarse, lam)
    error = InterpolationError(lam, V_c).update()
    assert np.abs(error.dat.data_ro).max() <= 1e-10 * np.abs(lam.dat.data_ro).max()
    # A residual weighted by it is zero cell by cell.
    zf, xf = fire.SpatialCoordinate(fine_mesh)
    u = fire.Function(V_f).interpolate(zf**2 + xf)
    psi = fire.TestFunction(fire.FunctionSpace(fine_mesh, "DG", 0))
    eta = fire.assemble(fire.inner(fire.grad(u), fire.grad(error)) * psi * fire.dx)
    assert np.abs(eta.dat.data_ro).max() <= 1e-10
    # A field that is not a coarse function keeps a nonzero error.
    lam.interpolate(fire.sin(40.0 * zf) * fire.cos(30.0 * xf))
    error = InterpolationError(lam, V_c).update()
    assert np.abs(error.dat.data_ro).max() > 1e-3


def test_interpolant_localization_records_its_ratio(cpw_mesh: str) -> None:
    """The interpolant indicator is finite and its sum is recorded.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    """
    pilot = TwoLevelPilot(
        dictionary(final_time=0.35), two_layer, adjoint_localization="interpolant"
    )
    result = pilot.run(cpw_mesh, compute_indicator=True)
    assert result.adjoint_shots == [0]
    assert np.isfinite(result.localization_ratios[0])
    assert result.localization_ratios[0] != 0.0
    if fire.COMM_WORLD.rank == 0:
        assert np.all(np.isfinite(result.indicators))
        assert result.indicators.shape == (1, result.centroids.shape[0])


@pytest.mark.parametrize(
    "snapshots, storage", [(20, StorageType.RAM), (7, StorageType.DISK)]
)
def test_checkpointed_pilot_matches_stored(
    cpw_mesh: str, snapshots: int, storage: StorageType
) -> None:
    """A checkpointed coarse forward gives the indicator of the stored one.

    The reverse sweep recomputes the coarse states between checkpoints and
    hands the refined adjoint the same three states per step, so the trace
    error, the indicator, the identity and the source term are those of the
    path that stores every state.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    snapshots : int
        Checkpoints kept by the schedule.
    storage : checkpoint_schedules.StorageType
        Where they are kept.
    """
    case = dictionary(final_time=0.35, damping=True)
    stored = TwoLevelPilot(case, two_layer, window=late_window).run(
        cpw_mesh, compute_indicator=True
    )
    pilot = TwoLevelPilot(
        case,
        two_layer,
        window=late_window,
        checkpoint_snapshots=snapshots,
        checkpoint_storage=storage,
    )
    checkpointed = pilot.run(cpw_mesh, compute_indicator=True)
    assert checkpointed.trace_errors[0] == pytest.approx(
        stored.trace_errors[0], rel=1e-12
    )
    assert checkpointed.identity_ratios[0] == pytest.approx(
        stored.identity_ratios[0], rel=1e-12
    )
    assert checkpointed.source_terms[0] == pytest.approx(
        stored.source_terms[0], rel=1e-12
    )
    counters = checkpointed.checkpointing[0]
    assert counters["recomputed_steps"] > 0 and counters["peak_saved_bytes"] > 0
    assert (
        counters["forward_steps"] == checkpointed.steps + counters["recomputed_steps"]
    )
    assert stored.checkpointing == {}
    if fire.COMM_WORLD.rank == 0:
        difference = np.abs(checkpointed.indicators - stored.indicators).max()
        assert difference <= 1e-12 * np.abs(stored.indicators).max()


def test_shot_records_reproduce_pilot_error(cpw_mesh: str) -> None:
    """Records taken mesh by mesh give the pilot's two-level trace error.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    """
    pilot = TwoLevelPilot(dictionary(final_time=0.35), two_layer)
    result = pilot.run(cpw_mesh)
    coarse_mesh, fine_mesh = pilot.load_meshes(cpw_mesh, levels=1)
    assert result.dt == pytest.approx(
        pilot.dt_fraction * pilot.critical_time_step(fine_mesh), rel=1e-6)
    coarse = pilot.shot_record(0, coarse_mesh, result.dt)
    fine = pilot.shot_record(0, fine_mesh, result.dt)
    assert coarse.shape == fine.shape == (result.steps, len(RECEIVERS))
    error = np.linalg.norm(coarse - fine) / np.linalg.norm(fine)
    assert error == pytest.approx(result.trace_errors[0], rel=1e-10)


def elastic_dictionary(final_time: float = 0.35, damping: bool = False) -> dict:
    """The small test problem with the isotropic elastic wave.

    Vertical point force, traction-free top and Stacey conditions on the
    bottom and sides; the material placeholders are replaced by the pilot.

    Parameters
    ----------
    final_time : float, optional
        Duration (s).
    damping : bool, optional
        Quadratic damping layer in the pad.

    Returns
    -------
    dict
        Model dictionary for :class:`spyro.IsotropicWave`.
    """
    case = dictionary(final_time=final_time, damping=damping)
    case["acquisition"]["amplitude"] = np.array([1.0, 0.0])
    case["synthetic_data"] = {"type": "object", "density": 1.0,
                              "p_wave_velocity": 2.0, "s_wave_velocity": 1.0,
                              "real_velocity_file": None}
    case["absorving_boundary_conditions"] = {
        "status": True, "abc_type": "nrbc", "absorb_top": False,
        "nrbc": {"type": "Stacey", "dt_scheme": "backward"},
        "damping_layer": ({"pad_length": DOMAIN.pad, "reflection": 1e-3}
                          if damping else None)}
    return case


def elastic_material() -> dict:
    """Two-layer elastic material, :math:`v_s = v_p/2` and unit density.

    Returns
    -------
    dict
        Callables of ``(z, x)`` keyed by material parameter.
    """
    return {"density": lambda z, x: np.ones_like(np.asarray(z, dtype=float)),
            "p_wave_velocity": two_layer,
            "s_wave_velocity": lambda z, x: 0.5 * two_layer(z, x)}


@pytest.mark.parametrize("damping", [False, True])
def test_elastic_pilot_adjoint_identity_quick(cpw_mesh: str, damping: bool) -> None:
    """The elastic adjoint indicator closes the same identity.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    damping : bool
        Damping layer in the pad.
    """
    pilot = TwoLevelPilot(elastic_dictionary(damping=damping), elastic_material())
    result = pilot.run(cpw_mesh, compute_indicator=True)
    assert result.adjoint_shots == [0]
    assert result.identity_ratios[0] == pytest.approx(-1.0, abs=1e-8)
    if fire.COMM_WORLD.rank == 0:
        assert result.indicators.shape == (1, result.centroids.shape[0])


def test_elastic_shot_records_reproduce_pilot_error(cpw_mesh: str) -> None:
    """Displacement records, both components, give the pilot's trace error.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    """
    pilot = TwoLevelPilot(elastic_dictionary(), elastic_material())
    result = pilot.run(cpw_mesh)
    coarse_mesh, fine_mesh = pilot.load_meshes(cpw_mesh, levels=1)
    coarse = pilot.shot_record(0, coarse_mesh, result.dt)
    fine = pilot.shot_record(0, fine_mesh, result.dt)
    assert coarse.shape == fine.shape == (result.steps, len(RECEIVERS), 2)
    error = np.linalg.norm(coarse - fine) / np.linalg.norm(fine)
    assert error == pytest.approx(result.trace_errors[0], rel=1e-10)


@pytest.mark.slow
@heavy
@pytest.mark.parametrize("free_surface", [True, False])
def test_pilot_adjoint_identity(cpw_mesh: str, free_surface: bool) -> None:
    """The adjoint indicator closes the dual-weighted-residual identity, and
    accumulating every few steps keeps the indicator close.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    free_surface : bool
        Pressure-free or rigid top.
    """
    case = dictionary(free_surface=free_surface)
    pilot = TwoLevelPilot(case, two_layer, window=late_window)
    forward_only = pilot.run(cpw_mesh)
    with_adjoint = pilot.run(cpw_mesh, compute_indicator=True)
    sampled = TwoLevelPilot(case, two_layer, window=late_window,
                            accumulate_every=4).run(cpw_mesh, compute_indicator=True)

    assert forward_only.dofs_fine > 3 * forward_only.dofs_coarse
    assert 0.0 < forward_only.trace_errors[0] < 1.0
    assert with_adjoint.trace_errors[0] == pytest.approx(forward_only.trace_errors[0])
    assert with_adjoint.identity_ratios[0] == pytest.approx(-1.0, abs=1e-8)
    if fire.COMM_WORLD.rank == 0:
        n_cells = with_adjoint.centroids.shape[0]
        assert with_adjoint.indicators.shape == (1, n_cells)
        assert np.abs(with_adjoint.indicators).sum() > 0.0
        exact = np.abs(with_adjoint.indicators[0])
        approximate = np.abs(sampled.indicators[0])
        assert np.corrcoef(exact, approximate)[0, 1] > 0.9


@pytest.mark.slow
@heavy
def test_pilot_skips_adjoint_of_accepted_mesh(cpw_mesh: str) -> None:
    """The adjoint is skipped when the mesh is accepted and completed when
    only some shots are below the threshold.

    Parameters
    ----------
    cpw_mesh : str
        Mesh fixture.
    """
    pilot = TwoLevelPilot(dictionary(n_shots=2), two_layer, window=late_window)
    full = pilot.run(cpw_mesh, compute_indicator=True)
    low, high = sorted(full.trace_errors.values())
    assert low < high

    accepted = pilot.run(cpw_mesh, compute_indicator=True,
                         skip_indicator_below=1.01 * high)
    assert accepted.adjoint_shots == []
    assert accepted.indicators is None
    assert accepted.trace_errors == pytest.approx(full.trace_errors)

    mixed = pilot.run(cpw_mesh, compute_indicator=True,
                      skip_indicator_below=0.5 * (low + high))
    assert len(mixed.repeated_shots) == 1
    assert sorted(mixed.adjoint_shots) == [0, 1]
    if fire.COMM_WORLD.rank == 0:
        assert np.allclose(mixed.indicators, full.indicators,
                           rtol=1e-8, atol=1e-12 * np.abs(full.indicators).max())


@pytest.mark.slow
@heavy
@pytest.mark.parametrize("strategy", ["cpw", "gradient", "adjoint"])
def test_automatic_loop(strategy: str, tmp_path: pytest.TempPathFactory) -> None:
    """Each strategy refines from the same initial mesh until it accepts.

    Parameters
    ----------
    strategy : str
        Strategy of the loop.
    tmp_path : pathlib.Path
        Output directory.
    """
    pilot = TwoLevelPilot(dictionary(), two_layer, window=late_window)
    parameters = LoopParameters(tolerance=0.05, initial_cpw=2.5,
                                max_iterations=3, grid_spacing=0.01)
    loop = AutomaticMeshAdaptation(strategy, pilot, velocity_grid(), DOMAIN,
                                   frequency=5.0, degree=2, output_dir=tmp_path,
                                   parameters=parameters,
                                   conforming_depths=[INTERFACE])
    report = loop.run()

    iterations = report["iterations"]
    assert len(iterations) >= 2
    assert iterations[0]["mesh"] == "cpw_C2p5_s0.msh"
    dofs = [it["dofs"] for it in iterations]
    assert all(b > a for a, b in zip(dofs, dofs[1:]))
    assert iterations[-1]["eta_worst"] < iterations[0]["eta_worst"]
    if report["accepted"]:
        assert iterations[-1]["eta_worst"] <= parameters.theta * parameters.tolerance
    if strategy == "adjoint":
        assert iterations[0]["identity_ratios"][0] == pytest.approx(-1.0, abs=1e-8)
    assert (tmp_path / f"report_{strategy}.json").exists()
