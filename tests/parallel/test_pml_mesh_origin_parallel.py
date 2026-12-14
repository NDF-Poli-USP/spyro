"""Padded (PML) Firedrake meshes distributed over two ranks keep their geometry.

Run with ``mpiexec -n 2 pytest tests/parallel/test_pml_mesh_origin_parallel.py``.
``AutomaticMesh.ensure_common_origin`` must shift every rank by the same amount.
With a rank-local minimum, the ranks that do not touch the ``x = -pad`` boundary
moved their part of the mesh, and a later forward solve hung.
"""

import numpy as np
import pytest
from firedrake import COMM_WORLD, SpatialCoordinate, assemble, dx
from mpi4py import MPI

from spyro.solvers.acoustic_wave import AcousticWave

PAD = 0.25
LENGTH = 1.0


def _padded_wave(dimension: int) -> AcousticWave:
    """Return an acoustic wave on a unit square or cube with a PML pad.

    Parameters
    ----------
    dimension : int
        2 or 3.

    Returns
    -------
    spyro.solvers.acoustic_wave.AcousticWave
        The wave, with its mesh built.
    """
    centre = (-0.5, 0.5, 0.5)[:dimension]
    model = {
        "options": {
            "cell_type": "T",
            "variant": "lumped",
            "degree": 1,
            "dimension": dimension,
        },
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": LENGTH,
            "length_x": LENGTH,
            "length_y": LENGTH if dimension == 3 else 0.0,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [centre],
            "frequency": 5.0,
            "delay": 1.0,
            "receiver_locations": [centre],
        },
        "absorving_boundary_conditions": {
            "status": True,
            "abc_type": "PML",
            "exponent": 2,
            "cmax": 4.5,
            "R": 1e-6,
            "pad_length": PAD,
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.01,
            "dt": 0.001,
            "output_frequency": 100,
            "gradient_sampling_frequency": 100,
        },
        "visualization": {
            "forward_output": False,
            "gradient_output": False,
            "adjoint_output": False,
            "debug_output": False,
        },
    }
    wave = AcousticWave(model)
    wave.set_mesh(
        input_mesh_parameters={"edge_length": 0.25 if dimension == 3 else 0.05}
    )
    return wave


@pytest.mark.parallel(2)
@pytest.mark.parametrize("dimension", [2, 3])
def test_padded_mesh_is_not_moved_per_rank(dimension: int) -> None:
    """Every rank keeps the coordinates of the whole padded box.

    Parameters
    ----------
    dimension : int
        2 or 3.
    """
    assert COMM_WORLD.size == 2
    mesh = _padded_wave(dimension).mesh
    coordinates = mesh.coordinates.dat.data_ro
    lateral = range(1, dimension)  # x, and y in 3D; z is not adjusted
    # If every rank's part reached x = -pad, the test would check nothing
    local_min_x = coordinates[:, 1].min() if len(coordinates) else np.inf
    assert mesh.comm.allreduce(local_min_x > -PAD, op=MPI.LOR)

    width = LENGTH + 2 * PAD
    volume = (LENGTH + PAD) * width ** (dimension - 1)
    np.testing.assert_allclose(assemble(1.0 * dx(domain=mesh)), volume)
    position = SpatialCoordinate(mesh)
    for axis in lateral:
        # First moment over [-pad, length + pad]: moving any part changes it
        moment = assemble(position[axis] * dx(domain=mesh))
        np.testing.assert_allclose(moment, volume * LENGTH / 2, rtol=1e-12)
