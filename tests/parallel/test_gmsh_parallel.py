"""Gmsh mesh generation under MPI. Run with ``mpiexec -n 2``."""

from pathlib import Path

import firedrake as fire
import pytest

import spyro.meshing.meshing_2d as meshing_2d
from spyro.meshing.meshing_functions import AutomaticMesh
from spyro.meshing.meshing_parameters import MeshingParameters

from ..on_one_core.test_gmsh2d import (
    LENGTH_X,
    LENGTH_Z,
    STRUCTURED_EXPECTED_CELLS,
    _base_gmsh2d_parameters,
)


def test_gmsh2d_generated_once_per_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One ensemble member spread over every rank runs Gmsh on global rank 0 only.

    With a single source, every rank is ensemble rank 0, so a check on the
    ensemble rank alone would make each rank run Gmsh and write the same file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Per-rank temporary directory; rank 0's is shared with the others.
    monkeypatch : pytest.MonkeyPatch
        Fixture used to count the calls to ``gmsh.initialize``.
    """
    comm = fire.COMM_WORLD
    ensemble = fire.Ensemble(comm, comm.size)
    msh_file = comm.bcast(str(tmp_path / "mesh.msh"), root=0)

    calls = []
    initialize = meshing_2d.gmsh.initialize

    def counted_initialize(*args, **kwargs):
        calls.append(1)
        return initialize(*args, **kwargs)

    monkeypatch.setattr(meshing_2d.gmsh, "initialize", counted_initialize)

    parameters = _base_gmsh2d_parameters(msh_file)
    parameters.update(
        {
            "padding_type": None,
            "water_interface": False,
            "structured_mesh": True,
            "apply_winslow": False,
            "extend_segy": False,
        }
    )
    mesh_parameters = MeshingParameters(input_mesh_dictionary=parameters, comm=ensemble)
    mesh = AutomaticMesh(mesh_parameters=mesh_parameters).create_mesh()

    assert comm.allreduce(len(calls)) == 1
    assert (
        comm.allreduce(mesh.cell_set.size) == STRUCTURED_EXPECTED_CELLS[(False, None)]
    )
    area = fire.assemble(fire.Constant(1.0) * fire.dx(domain=mesh))
    assert abs(area - LENGTH_Z * LENGTH_X) <= 1e-8 * LENGTH_Z * LENGTH_X
