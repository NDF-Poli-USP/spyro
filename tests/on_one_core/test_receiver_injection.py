"""Receiver misfits given as arrays are injected like receiver functions.

The UFL-derived adjoint injects the misfit of each time step at the
receivers. A misfit computed from whole records (a filtered one) arrives as
an array in the receivers' input order and is injected by a matrix built
once; it must give the source the interpolation of the same values on the
vertex-only mesh gives. It also runs under ``mpiexec -n 2``, where each rank
owns some of the receivers.
"""

import firedrake as fire
import numpy as np

import spyro

RECEIVERS = [(-0.2, 0.8), (-0.5, 0.2), (-0.3, 0.6), (-0.6, 0.9), (-0.15, 0.3)]


def build_wave() -> spyro.AcousticWave:
    """Return a small acoustic wave that has propagated once.

    Returns
    -------
    spyro.AcousticWave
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
    wave = spyro.AcousticWave(dictionary=dictionary)
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.1})
    wave.set_initial_velocity_model(constant=1.5)
    wave.forward_solve()
    return wave


def test_array_injection_matches_interpolated_function() -> None:
    """Inject the same receiver values as an array and as a receiver function."""
    wave = build_wave()
    space = wave.function_space
    values = np.random.default_rng(11).standard_normal(len(RECEIVERS))
    vom = fire.VertexOnlyMesh(space.mesh(), np.asarray(RECEIVERS))
    in_input_order = fire.Function(fire.FunctionSpace(vom.input_ordering, "DG", 0))
    local = in_input_order.dat.data_wo
    # The input ordering holds every receiver on rank 0 and none elsewhere.
    local[:] = values[: local.shape[0]]
    on_vom = fire.Function(fire.FunctionSpace(vom, "DG", 0)).interpolate(in_input_order)
    receivers = wave.receivers
    expected = receivers.apply_receivers_as_source_vertex_only_mesh(on_vom, space)
    injected = receivers.apply_receivers_as_source_vertex_only_mesh(values, space)
    reference = np.abs(expected.dat.data_ro).max()
    assert reference > 0.0
    assert np.allclose(
        injected.dat.data_ro, expected.dat.data_ro, rtol=0.0, atol=1e-14 * reference
    )
    # The matrix is built once and reused for the next time step.
    again = receivers.apply_receivers_as_source_vertex_only_mesh(2.0 * values, space)
    assert len(receivers._injection_matrices) == 1
    assert np.allclose(again.dat.data_ro, 2.0 * injected.dat.data_ro)
