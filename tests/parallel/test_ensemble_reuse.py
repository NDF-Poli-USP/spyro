"""The spyro ensemble is kept while waves ask for the same split.

Run with ``mpiexec -n 2 pytest tests/parallel/test_ensemble_reuse.py``.
Splitting ``COMM_WORLD`` is collective over every process, so a member that
builds a wave the others do not build (one wave per shot of its own) would
hang if every wave split it again. A wave with the same split reuses the
ensemble; a wave with another split builds a new one.
"""

import pytest
from firedrake import COMM_WORLD

from spyro.mpi.spyro_mpi import (
    CustomParallelism,
    SpatialParallelism,
    SpyroEnsemble,
)


@pytest.mark.skipif(COMM_WORLD.size != 2, reason="needs two processes")
def test_same_split_keeps_the_ensemble() -> None:
    """Initializing twice with the same split keeps the first ensemble."""
    one_per_member = CustomParallelism(number_of_sources=2, custom_shot_ids=[[0], [1]])
    SpyroEnsemble.initialize(one_per_member)
    first = SpyroEnsemble.ensemble
    assert first.comm.size == 1 and first.ensemble_comm.size == 2
    # Only the first member builds the next wave: no collective split.
    if first.ensemble_comm.rank == 0:
        SpyroEnsemble.initialize(
            CustomParallelism(number_of_sources=4, custom_shot_ids=[[0], [2]])
        )
        assert SpyroEnsemble.ensemble is first
    COMM_WORLD.barrier()
    # Another split is collective, and builds a new ensemble.
    SpyroEnsemble.initialize(SpatialParallelism(number_of_sources=1))
    assert SpyroEnsemble.ensemble is not first
    assert SpyroEnsemble.ensemble.comm.size == 2
