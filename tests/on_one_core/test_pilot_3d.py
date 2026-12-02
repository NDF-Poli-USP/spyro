"""Two-level pilot and UFL-derived adjoint on tetrahedral KMV3 meshes.

The pilot of :mod:`spyro.adaptivity.pilot` runs unchanged in 3D: the coarse
mesh is a femwavemesh box read in spyro's ``(z, x, y)``, the refined one its
uniform refinement, and on KMV3 tetrahedra :func:`firedrake.prolong` is nodal
interpolation rather than an inclusion, which leaves the dual-weighted
residual identity exact. The window drops the receivers closer than 0.25 km
to the source, as the article's acquisition does.
"""

import numpy as np
import pytest

import firedrake as fire
from pyadjoint import taylor_test

femwavemesh = pytest.importorskip("femwavemesh")
from femwavemesh import (  # noqa: E402
    BoxDomain,
    UniformSize,
    VelocityGrid3D,
    generate_mesh_3d,
)

import spyro  # noqa: E402
from spyro.adaptivity import TwoLevelPilot  # noqa: E402
from spyro.adaptivity.axes import read_mesh, spyro_velocity  # noqa: E402
from spyro.utils.typing import AdjointType  # noqa: E402

BOX = BoxDomain(0.0, 1.0, 0.0, 0.8, -0.6, pad=0.15)
SOURCES = [(-0.02, 0.4, 0.4), (-0.02, 0.6, 0.4)]
RECEIVERS = [(-0.04, x, y) for x in (0.3, 0.5, 0.7) for y in (0.3, 0.5)]


def offset_window(times: np.ndarray, shot: int) -> np.ndarray:
    """Whole traces of the receivers 0.25 km or more from the source.

    Parameters
    ----------
    times : numpy.ndarray
        Sample times.
    shot : int
        Source index.

    Returns
    -------
    numpy.ndarray
        Boolean ``(n_times, n_receivers)``.
    """
    source = np.asarray(SOURCES[shot])
    receivers = np.asarray(RECEIVERS)
    offset = np.hypot(receivers[:, 1] - source[1], receivers[:, 2] - source[2])
    return np.broadcast_to(offset >= 0.25, (len(times), len(receivers)))


def model() -> VelocityGrid3D:
    """Velocity increasing with depth and laterally, on a 0.05 km grid.

    Returns
    -------
    femwavemesh.VelocityGrid3D
        :math:`v = 1.5 + 0.5 x + 0.3 y + 0.8\\,\\mathrm{depth}` (km/s).
    """
    x = np.arange(0.0, 1.0001, 0.05)
    y = np.arange(0.0, 0.8001, 0.05)
    depth = np.arange(0.0, 0.6001, 0.05)
    D, Y, X = np.meshgrid(depth, y, x, indexing="ij")
    return VelocityGrid3D(1.5 + 0.5 * X + 0.3 * Y + 0.8 * D, x, y, depth)


def dictionary(n_shots: int = 1, final_time: float = 0.15) -> dict:
    """Model dictionary of the 3D pilot problem, for spyro.

    Parameters
    ----------
    n_shots : int, optional
        Number of sources.
    final_time : float, optional
        Duration (s).

    Returns
    -------
    dict
        KMV3 tetrahedra, free surface, non-reflecting boundaries and a
        damping layer in the pad.
    """
    return {
        "options": {"cell_type": "T", "variant": "lumped", "degree": 3, "dimension": 3},
        "parallelism": {"type": "spatial"},
        "mesh": {
            "length_z": 0.6,
            "length_x": 1.0,
            "length_y": 0.8,
            "mesh_type": "user_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": SOURCES[:n_shots],
            "frequency": 5.0,
            "delay": 1.5,
            "delay_type": "multiples_of_minimum",
            "receiver_locations": RECEIVERS,
        },
        "absorving_boundary_conditions": {
            "status": True,
            "abc_type": "nrbc",
            "free_surface": True,
            "damping_layer": {
                "pad_length": BOX.pad,
                "reflection": 1e-3,
                "reference_velocity": 3.0,
            },
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": final_time,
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


@pytest.fixture(scope="module")
def box_mesh(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A coarse tetrahedral mesh of :data:`BOX`.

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
    generate_mesh_3d(path, BOX, UniformSize(0.25))
    return str(path)


def test_pilot_3d_identity_and_checkpointing(box_mesh: str) -> None:
    """The 3D indicator closes the identity, and a checkpointed coarse
    forward gives the indicator of the stored one.

    Parameters
    ----------
    box_mesh : str
        Mesh fixture.
    """
    velocity = spyro_velocity(model())
    stored = TwoLevelPilot(dictionary(), velocity, window=offset_window).run(
        box_mesh, compute_indicator=True
    )
    assert stored.dofs_fine > 6 * stored.dofs_coarse
    assert stored.identity_ratios[0] == pytest.approx(-1.0, abs=1e-8)
    checkpointed = TwoLevelPilot(
        dictionary(), velocity, window=offset_window, checkpoint_snapshots=10
    ).run(box_mesh, compute_indicator=True)
    assert checkpointed.checkpointing[0]["recomputed_steps"] > 0
    assert checkpointed.trace_errors[0] == pytest.approx(
        stored.trace_errors[0], rel=1e-12
    )
    assert checkpointed.identity_ratios[0] == pytest.approx(
        stored.identity_ratios[0], rel=1e-12
    )
    if fire.COMM_WORLD.rank == 0:
        assert stored.centroids.shape[1] == 3
        assert stored.indicators.shape == (1, stored.centroids.shape[0])
        difference = np.abs(checkpointed.indicators - stored.indicators).max()
        assert difference <= 1e-12 * np.abs(stored.indicators).max()


def test_ufl_adjoint_taylor_3d(box_mesh: str) -> None:
    """The UFL-derived derivative of the FWI misfit on KMV3 tetrahedra has a
    second-order Taylor remainder.

    Parameters
    ----------
    box_mesh : str
        Mesh fixture.
    """
    case = dictionary()
    case["acquisition"]["use_vertex_only_mesh"] = True
    case["visualization"] = {
        "forward_output": False,
        "gradient_output": False,
        "adjoint_output": False,
        "debug_output": False,
    }
    fwi = spyro.FullWaveformInversion(dictionary=case)
    fwi.set_real_mesh(user_mesh=read_mesh(box_mesh, fire.COMM_WORLD))
    fwi.set_real_model(3.0)
    fwi.generate_real_shot_record(save_shot_record=False)
    fwi.set_guess_mesh(user_mesh=read_mesh(box_mesh, fire.COMM_WORLD))
    fwi.set_guess_velocity_model(constant=2.5)
    functional = fwi.reduced_functional(adjoint_type=AdjointType.UFL_DERIVED_ADJOINT)
    point = functional.controls[0].tape_value().copy(deepcopy=True)
    direction = fire.Function(point.function_space())
    rng = np.random.default_rng(7)
    direction.dat.data_wo[:] = (
        0.1 * point.dat.data_ro * rng.random(point.dat.data_ro.shape)
    )
    assert taylor_test(functional, point, direction) > 1.9
