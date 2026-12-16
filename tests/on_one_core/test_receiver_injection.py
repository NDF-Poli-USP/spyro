"""Receiver misfits given as arrays are injected like receiver functions.

The UFL-derived adjoint injects the misfit of each time step at the
receivers. A misfit computed from whole records (a filtered one, or the
functional evaluated after the solve) arrives as an array in the receivers'
input order. Each rank writes the receivers it owns on the vertex-only mesh of
the forward and injects them; this must give the source the interpolation of
the same values on the vertex-only mesh gives, without building another
vertex-only mesh. The parallel counterpart, where each rank owns some of the
receivers, is ``tests/parallel/test_receiver_injection_parallel.py``.
"""

import firedrake as fire
import numpy as np
import pytest
from mpi4py import MPI

import spyro

RECEIVERS = [(-0.2, 0.8), (-0.5, 0.2), (-0.3, 0.6), (-0.6, 0.9), (-0.15, 0.3)]


def build_wave(elastic: bool = False) -> spyro.AcousticWave | spyro.IsotropicWave:
    """Return a small wave that has propagated once.

    Parameters
    ----------
    elastic : bool, optional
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


@pytest.mark.parametrize("elastic", [False, True], ids=["acoustic", "elastic"])
def test_array_injection_matches_interpolated_function(elastic: bool) -> None:
    """Inject the same receiver values as an array and as a receiver function.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    """
    wave = build_wave(elastic)
    space = wave.get_adjoint_receiver_source_space()
    shape = (len(RECEIVERS), 2) if elastic else (len(RECEIVERS),)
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
    receivers = wave.receivers
    meshes = len(receivers._vertex_only_meshes)
    expected = receivers.apply_receivers_as_source_vertex_only_mesh(on_vom, space)
    injected = receivers.apply_receivers_as_source_vertex_only_mesh(values, space)
    reference = np.abs(expected.dat.data_ro).max()
    reference = space.mesh().comm.allreduce(reference, op=MPI.MAX)
    assert reference > 0.0
    assert np.allclose(
        injected.dat.data_ro, expected.dat.data_ro, rtol=0.0, atol=1e-14 * reference
    )
    # The next time step reuses the forward's vertex-only mesh and the form.
    again = receivers.apply_receivers_as_source_vertex_only_mesh(2.0 * values, space)
    assert len(receivers._vertex_only_meshes) == meshes == 1
    assert len(receivers._array_misfit_forms) == 1
    assert np.allclose(again.dat.data_ro, 2.0 * injected.dat.data_ro)
    assert not np.shares_memory(again.dat.data_ro, injected.dat.data_ro)


def test_array_injection_needs_one_row_per_receiver() -> None:
    """An array with the wrong number of receivers is refused."""
    wave = build_wave()
    with pytest.raises(ValueError, match="receivers"):
        wave.receivers.apply_receivers_as_source_vertex_only_mesh(
            np.zeros(len(RECEIVERS) - 1), wave.function_space
        )
