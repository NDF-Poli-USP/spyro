"""The 3D pilot gives the same result with its shots on an ensemble.

Run on two or four processes::

    mpiexec -n 2 python -m pytest tests/parallel/test_pilot_ensemble_3d.py
    mpiexec -n 4 python -m pytest tests/parallel/test_pilot_ensemble_3d.py

Without an ensemble both shots run, one after the other, on all the
processes; with two ensemble members each runs one shot on half of them, one
process or two. The partitions differ, so the indicators are matched cell by
cell through the refined-cell centroids. The indicator tests fix the time
step, so that they compare the indicators alone; the time step estimated
from the critical one is tested on its own, the same on every member and
without an ensemble.

Each member distributes its own copy of the mesh. spyro gives every member
the same partition, but the pilot does not rely on it: it puts every
member's indicator in the first member's cell order, which the test of a
member that numbers the cells differently checks.
"""

import firedrake as fire
import numpy as np
import pytest
from firedrake import COMM_SELF, COMM_WORLD, Ensemble
from scipy.spatial import cKDTree

femwavemesh = pytest.importorskip("femwavemesh")

from spyro.adaptivity import TwoLevelPilot  # noqa: E402
from spyro.adaptivity.axes import read_mesh, spyro_velocity  # noqa: E402
from tests.on_one_core.test_pilot_3d import (  # noqa: E402
    BOX,
    dictionary,
    model,
    offset_window,
)


def box_mesh(tmp_path_factory) -> str:
    """Write the box mesh on rank 0 and return its path on every rank.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory.

    Returns
    -------
    str
        Path of the gmsh file.
    """
    path = None
    if COMM_WORLD.rank == 0:
        path = str(tmp_path_factory.mktemp("meshes") / "box.msh")
        femwavemesh.generate_mesh_3d(path, BOX, femwavemesh.UniformSize(0.25))
    return COMM_WORLD.bcast(path, root=0)


def two_members() -> Ensemble:
    """The ensemble of two members, on half of the processes each.

    Returns
    -------
    firedrake.Ensemble
        One or two processes per member.
    """
    return Ensemble(COMM_WORLD, COMM_WORLD.size // 2)


def fixed_step(critical: float) -> float:
    """A stable time step that does not depend on the partition.

    Parameters
    ----------
    critical : float
        Estimated critical step of the refined mesh (s).

    Returns
    -------
    float
        6e-4 s.
    """
    assert critical > 1e-3
    return 6e-4


def cell_centroids(mesh: fire.MeshGeometry) -> np.ndarray:
    """Centroids of the locally owned cells, in the mesh's cell order.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        Mesh.

    Returns
    -------
    numpy.ndarray
        ``(n_cells, dim)``.
    """
    space = fire.VectorFunctionSpace(mesh, "DG", 0)
    centroids = fire.Function(space).interpolate(fire.SpatialCoordinate(mesh))
    return centroids.dat.data_ro.copy()


def assert_same_indicators(spatial, shared) -> None:
    """Assert that two pilots' indicators agree cell by cell, on rank 0.

    Parameters
    ----------
    spatial, shared : spyro.adaptivity.PilotResult
        Results of the same pilot, possibly in different cell orders.
    """
    if COMM_WORLD.rank == 0:
        distance, match = cKDTree(spatial.centroids).query(shared.centroids)
        assert distance.max() < 1e-12 and len(set(match)) == len(match)
        reference = spatial.indicators[:, match]
        difference = np.abs(shared.indicators - reference).max()
        assert difference <= 1e-12 * np.abs(reference).max()


@pytest.mark.skipif(COMM_WORLD.size not in (2, 4), reason="needs 2 or 4 processes")
def test_pilot_ensemble_matches_spatial(tmp_path_factory) -> None:
    """Trace errors, identities and indicators agree to round-off.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory (the mesh is written on rank 0).
    """
    path = box_mesh(tmp_path_factory)
    case = dictionary(n_shots=2)
    velocity = spyro_velocity(model())

    spatial = TwoLevelPilot(
        case, velocity, window=offset_window, dt_rule=fixed_step
    ).run(path, compute_indicator=True)
    shared = TwoLevelPilot(
        case,
        velocity,
        window=offset_window,
        ensemble=two_members(),
        dt_rule=fixed_step,
    ).run(path, compute_indicator=True)
    assert spatial.dt == shared.dt == 6e-4
    assert sorted(shared.trace_errors) == [0, 1]
    for shot in (0, 1):
        assert shared.trace_errors[shot] == pytest.approx(
            spatial.trace_errors[shot], rel=1e-12
        )
        assert shared.identity_ratios[shot] == pytest.approx(
            spatial.identity_ratios[shot], rel=1e-12
        )
    assert_same_indicators(spatial, shared)


@pytest.mark.skipif(COMM_WORLD.size not in (2, 4), reason="needs 2 or 4 processes")
def test_pilot_ensemble_members_numbered_differently(
    tmp_path_factory, monkeypatch
) -> None:
    """A member that numbers the cells differently gets its indicator aligned.

    The second member refines the mesh without Firedrake's reordering, so its
    refined cells come in another order than the first member's: the same
    situation as two members partitioned differently.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory (the mesh is written on rank 0).
    monkeypatch : pytest.MonkeyPatch
        Replaces ``firedrake.MeshHierarchy`` for the pilots.
    """
    path = box_mesh(tmp_path_factory)
    hierarchy = fire.MeshHierarchy
    coarse = read_mesh(path, COMM_SELF)
    reordered, natural = (
        cell_centroids(hierarchy(coarse, 1, reorder=reorder)[1])
        for reorder in (True, False)
    )
    assert reordered.shape == natural.shape
    assert not np.allclose(reordered, natural)

    def member_hierarchy(mesh, *args, **kwargs):
        """Refine without reordering on every member but the first.

        Parameters
        ----------
        mesh : firedrake.MeshGeometry
            Coarse mesh, on one member's communicator.
        *args, **kwargs
            Passed to :func:`firedrake.MeshHierarchy`.

        Returns
        -------
        firedrake.HierarchyBase
            The hierarchy.
        """
        member = COMM_WORLD.rank // mesh.comm.size
        return hierarchy(mesh, *args, reorder=member == 0, **kwargs)

    monkeypatch.setattr(fire, "MeshHierarchy", member_hierarchy)
    case = dictionary(n_shots=2)
    velocity = spyro_velocity(model())
    spatial = TwoLevelPilot(
        case, velocity, window=offset_window, dt_rule=fixed_step
    ).run(path, compute_indicator=True)
    shared = TwoLevelPilot(
        case,
        velocity,
        window=offset_window,
        ensemble=two_members(),
        dt_rule=fixed_step,
    ).run(path, compute_indicator=True)
    assert_same_indicators(spatial, shared)


@pytest.mark.skipif(COMM_WORLD.size not in (2, 4), reason="needs 2 or 4 processes")
def test_estimated_time_step_is_common(tmp_path_factory) -> None:
    """The estimated critical step is the same on every member and without one.

    The power iteration that estimates the critical step of the refined mesh
    (the one :meth:`TwoLevelPilot.run` takes its time step from) starts from
    the same field whatever the partition, and the members take the smallest
    of their estimates; without an ensemble the mesh is partitioned over all
    the processes, otherwise than on any member.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory (the mesh is written on rank 0).
    """
    path = box_mesh(tmp_path_factory)
    case = dictionary(n_shots=2)
    velocity = spyro_velocity(model())
    spatial = TwoLevelPilot(case, velocity)
    expected = spatial.critical_time_step(spatial.load_meshes(path, 1)[-1])
    pilot = TwoLevelPilot(case, velocity, ensemble=two_members())
    step = pilot.critical_time_step(pilot.load_meshes(path, 1)[-1])
    steps = pilot.ensemble.ensemble_comm.allgather(step)
    assert steps == [step] * len(steps)
    assert step == pytest.approx(expected, rel=1e-6)
