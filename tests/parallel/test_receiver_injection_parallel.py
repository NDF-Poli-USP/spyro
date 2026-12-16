"""Array receiver misfits injected on the vertex-only mesh under spatial parallelism.

Run with ``mpiexec -n 2 pytest tests/parallel/test_receiver_injection_parallel.py``:
the single shot is decomposed over both ranks, so each rank owns only the
receivers inside its mesh partition and writes only their misfit. The array
injection must still equal the injection of the same values interpolated
from the input ordering to a vertex-only mesh. The serial counterpart is
``tests/on_one_core/test_receiver_injection.py``.
"""

import firedrake as fire
import numpy as np
import pytest
from mpi4py import MPI

import spyro

# Scattered on purpose: for a transect the vertex-only-mesh order matches
# the input order, which would hide an ordering bug.
RECEIVERS = [
    (-0.2, 0.8),
    (-0.5, 0.2),
    (-0.3, 0.6),
    (-0.6, 0.9),
    (-0.15, 0.3),
    (-0.45, 0.5),
]


def build_wave(elastic: bool) -> spyro.AcousticWave | spyro.IsotropicWave:
    """Return a small wave that has propagated once.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.

    Returns
    -------
    spyro.AcousticWave or spyro.IsotropicWave
        Wave with its mesh, space and receivers built.
    """
    dictionary = {
        "options": {"cell_type": "T", "variant": "lumped", "degree": 2, "dimension": 2},
        "parallelism": {"type": "spatial"},
        "mesh": {
            "length_z": 1.0,
            "length_x": 1.0,
            "length_y": 0.0,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.3, 0.5)],
            "frequency": 8.0,
            "delay": 1.5,
            "delay_type": "multiples_of_minimum",
            "receiver_locations": RECEIVERS,
            "use_vertex_only_mesh": True,
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.01,
            "dt": 0.001,
            "amplitude": 1,
            "output_frequency": 100,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "fwi_velocity_model_output": False,
            "gradient_output": False,
            "adjoint_output": False,
            "debug_output": False,
        },
    }
    if elastic:
        dictionary["acquisition"]["amplitude"] = np.array([0.0, 1.0])
        dictionary["time_axis"].pop("amplitude")
        dictionary["synthetic_data"] = {
            "type": "object",
            "density": 2.0,
            "p_wave_velocity": 2.5,
            "s_wave_velocity": 1.2,
            "real_velocity_file": None,
        }
        wave = spyro.IsotropicWave(dictionary=dictionary)
        wave.set_mesh(input_mesh_parameters={"edge_length": 0.1})
        wave.use_vertex_only_mesh = True
    else:
        wave = spyro.AcousticWave(dictionary=dictionary)
        wave.set_mesh(input_mesh_parameters={"edge_length": 0.1})
        wave.set_initial_velocity_model(constant=1.5)
    wave.forward_solve()
    return wave


@pytest.mark.parallel(2)
@pytest.mark.parametrize("elastic", [False, True], ids=["acoustic", "elastic"])
def test_array_injection_spatial_parallel(elastic: bool) -> None:
    """Inject the same receiver values as an array and as a receiver function.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    """
    wave = build_wave(elastic)
    space = wave.get_adjoint_receiver_source_space()
    comm = space.mesh().comm
    receivers = wave.receivers
    # Every receiver is owned by exactly one rank.
    owned = np.concatenate(comm.allgather(np.asarray(receivers.vom_input_indices)))
    assert sorted(owned.tolist()) == list(range(len(RECEIVERS)))

    shape = (len(RECEIVERS), 2) if elastic else (len(RECEIVERS),)
    # The same values on every rank, as a gathered record row is.
    values = np.random.default_rng(11).standard_normal(shape)
    vom = fire.VertexOnlyMesh(space.mesh(), np.asarray(RECEIVERS))
    if elastic:
        input_space = fire.VectorFunctionSpace(vom.input_ordering, "DG", 0)
        vom_space = fire.VectorFunctionSpace(vom, "DG", 0)
    else:
        input_space = fire.FunctionSpace(vom.input_ordering, "DG", 0)
        vom_space = fire.FunctionSpace(vom, "DG", 0)
    in_input_order = fire.Function(input_space)
    local = in_input_order.dat.data_wo
    # The input ordering holds every receiver on rank 0 and none elsewhere.
    local[:] = values[: local.shape[0]]
    on_vom = fire.Function(vom_space).interpolate(in_input_order)

    expected = receivers.apply_receivers_as_source_vertex_only_mesh(on_vom, space)
    injected = receivers.apply_receivers_as_source_vertex_only_mesh(values, space)
    local_max = np.abs(expected.dat.data_ro).max(initial=0.0)
    reference = comm.allreduce(local_max, op=MPI.MAX)
    assert reference > 0.0
    assert np.allclose(
        injected.dat.data_ro, expected.dat.data_ro, rtol=0.0, atol=1e-14 * reference
    )
    assert len(receivers._vertex_only_meshes) == 1
