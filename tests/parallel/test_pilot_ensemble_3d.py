"""The 3D pilot gives the same result with its shots on an ensemble.

Run with ``mpiexec -n 2 pytest tests/parallel/test_pilot_ensemble_3d.py``.
Without an ensemble both shots run, one after the other, on the two
processes; with ``Ensemble(COMM_WORLD, 1)`` each of the two members runs one
shot on its own process. The partitions differ, so the indicators are
matched cell by cell through the refined-cell centroids, and the time step is
fixed: the power iteration that estimates the critical step starts from a
random vector of each process, which depends on the partition.
"""

import numpy as np
import pytest
from firedrake import COMM_WORLD, Ensemble
from scipy.spatial import cKDTree

femwavemesh = pytest.importorskip("femwavemesh")

from spyro.adaptivity import TwoLevelPilot  # noqa: E402
from spyro.adaptivity.axes import spyro_velocity  # noqa: E402
from tests.on_one_core.test_pilot_3d import (  # noqa: E402
    BOX,
    dictionary,
    model,
    offset_window,
)


@pytest.mark.skipif(COMM_WORLD.size != 2, reason="needs two processes")
def test_pilot_ensemble_matches_spatial(tmp_path_factory) -> None:
    """Trace errors, identities and indicators agree to round-off.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory (the mesh is written on rank 0).
    """
    path = None
    if COMM_WORLD.rank == 0:
        path = str(tmp_path_factory.mktemp("meshes") / "box.msh")
        femwavemesh.generate_mesh_3d(path, BOX, femwavemesh.UniformSize(0.25))
    path = COMM_WORLD.bcast(path, root=0)
    case = dictionary(n_shots=2)
    velocity = spyro_velocity(model())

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

    spatial = TwoLevelPilot(
        case, velocity, window=offset_window, dt_rule=fixed_step
    ).run(path, compute_indicator=True)
    shared = TwoLevelPilot(
        case,
        velocity,
        window=offset_window,
        ensemble=Ensemble(COMM_WORLD, 1),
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
    if COMM_WORLD.rank == 0:
        distance, match = cKDTree(spatial.centroids).query(shared.centroids)
        assert distance.max() < 1e-12 and len(set(match)) == len(match)
        reference = spatial.indicators[:, match]
        difference = np.abs(shared.indicators - reference).max()
        assert difference <= 1e-12 * np.abs(reference).max()
