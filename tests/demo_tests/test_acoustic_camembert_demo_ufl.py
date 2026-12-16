"""Run the camembert FWI demo with the UFL-derived adjoint, briefly.

Run it with one process per shot, as the demo asks for::

    mpiexec -n 6 pytest tests/demo_tests/test_acoustic_camembert_demo_ufl.py

The demo is run for a few TAO iterations with the automated adjoint and with
the UFL-derived one. Both differentiate the same discrete forward, so the
functional must come down the same way.
"""

import firedrake as fire
import numpy as np
import pytest

import spyro
from spyro.utils.typing import AdjointType


class DummyModel:
    """Stand-in for a model, to set up the demo's ensemble."""

    def __init__(self) -> None:
        self.parallelism_type = "automatic"
        self.number_of_sources = 6


@pytest.mark.newer_firedrake
@pytest.mark.parallel(6)
def test_acoustic_camembert_fwi_ufl_derived_adjoint(tmp_path, monkeypatch):
    """The UFL-derived adjoint runs the demo along the automated one's path.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Rank 0's directory, shared with the others.
    monkeypatch : pytest.MonkeyPatch
        Changes into it.
    """
    from demos.acoustic_camembert_fwi import run_fwi

    monkeypatch.chdir(fire.COMM_WORLD.bcast(str(tmp_path), root=0))
    spyro.utils.mpi_init(DummyModel())

    histories = {}
    for load_real_shot, adjoint_type in (
        (False, AdjointType.AUTOMATED_ADJOINT),
        (True, AdjointType.UFL_DERIVED_ADJOINT),
    ):
        fwi = run_fwi(
            load_real_shot=load_real_shot, adjoint_type=adjoint_type, maxiter=2
        )
        histories[adjoint_type] = np.array(fwi.functional_history)

    automated = histories[AdjointType.AUTOMATED_ADJOINT]
    ufl = histories[AdjointType.UFL_DERIVED_ADJOINT]
    assert ufl[-1] < ufl[0]
    assert len(ufl) == len(automated)
    np.testing.assert_allclose(ufl, automated, rtol=1e-8)
