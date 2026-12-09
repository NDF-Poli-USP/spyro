"""Tests for the ``device`` option, which runs the forward solve on a GPU."""

from importlib.util import find_spec

import numpy as np
import pydantic
import pytest

from spyro.io.dictionaryio import Read_options
from spyro.solvers.acoustic_elastic_wave import AcousticElasticWave
from spyro.version_control import HOST_DEVICE, get_compute_device, is_firedrake_pyop3


def _has_gpu_backend() -> bool:
    """Check whether Firedrake can compile kernels for a GPU that is present.

    Returns
    -------
    bool
        True when the pyop3 MLIR backend is installed and CuPy sees a GPU.
    """
    if not is_firedrake_pyop3() or find_spec("pyop3.compile.mlir") is None:
        return False
    try:
        import cupy
    except ImportError:
        return False
    return cupy.cuda.is_available()


requires_gpu = pytest.mark.skipif(
    not _has_gpu_backend(), reason="needs a GPU and Firedrake with the MLIR backend"
)


def _coupled_dictionary(dimension: int, device: str) -> dict:
    """Build a small acoustic-elastic dictionary with a flat interface.

    Parameters
    ----------
    dimension : int
        Spatial dimension, 2 or 3.
    device : str
        ``"cpu"`` or ``"gpu"``.

    Returns
    -------
    dict
        Spyro input dictionary.
    """
    if dimension == 2:
        options = {"cell_type": "Q", "variant": "lumped", "degree": 2}
        length_y, centre = 0.0, (0.5,)
    else:
        options = {"cell_type": "T", "variant": "lumped", "degree": 2}
        length_y, centre = 1.0, (0.5, 0.5)
    return {
        "options": {**options, "dimension": dimension, "device": device},
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": 1.0,
            "length_x": 1.0,
            "length_y": length_y,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
            "edge_length": 0.1,
            "interface_z": -0.5,
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.4, *centre)],
            "frequency": 10.0,
            "delay": 0.1,
            "delay_type": "time",
            "amplitude": 1.0,
            "receiver_locations": [(-0.3, *centre)],
            "solid_receiver_locations": [(-0.6, *centre)],
            "use_vertex_only_mesh": False,
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.1,
            "dt": 0.001,
            "output_frequency": 1000,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "fwi_velocity_model_output": False,
            "velocity_model_filename": None,
            "debug_output": False,
        },
        "synthetic_data": {
            "type": "object",
            "bulk_modulus": 2.25,
            "density_fluid": 1.0,
            "density_solid": 2.0,
            "p_wave_velocity": 2.0,
            "s_wave_velocity": 1.2,
        },
    }


def _coupled_receivers(dimension: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Run a short coupled forward solve and return the receiver records.

    Parameters
    ----------
    dimension : int
        Spatial dimension, 2 or 3.
    device : str
        ``"cpu"`` or ``"gpu"``.

    Returns
    -------
    numpy.ndarray
        Pressure at the fluid receivers for every time step.
    numpy.ndarray
        Displacement at the solid receivers for every time step.
    """
    wave = AcousticElasticWave(_coupled_dictionary(dimension, device))
    wave.forward_solve()
    return (
        np.asarray(wave.forward_solution_receivers),
        np.asarray(wave.solid_receiver_history),
    )


def test_device_defaults_to_cpu():
    """Without a ``device`` entry, the forward solve runs on the host."""
    options = Read_options(degree=2, dimension=2, cell_type="Q", variant="lumped")
    assert options.device == "cpu"
    assert get_compute_device(options.device) is HOST_DEVICE


def test_invalid_device_is_rejected():
    """Only ``"cpu"`` and ``"gpu"`` are valid devices."""
    with pytest.raises(pydantic.ValidationError):
        Read_options(
            degree=2, dimension=2, cell_type="Q", variant="lumped", device="tpu"
        )


@pytest.mark.skipif(
    _has_gpu_backend(), reason="the installed Firedrake has a GPU backend"
)
def test_gpu_without_backend_raises():
    """Asking for a GPU without the MLIR backend gives a clear error."""
    with pytest.raises(ValueError, match="device='gpu'"):
        get_compute_device("gpu")


@pytest.mark.parametrize("dimension", [2, 3])
def test_coupled_receivers_on_cpu_are_finite(dimension):
    """The vectorized receiver sampling gives one finite value per receiver."""
    fluid, solid = _coupled_receivers(dimension, "cpu")
    nt = solid.shape[0]
    assert fluid.shape == (nt + 1, 1)
    assert solid.shape == (nt, 1, dimension)
    assert np.all(np.isfinite(fluid)) and np.abs(fluid).max() > 0
    assert np.all(np.isfinite(solid)) and np.abs(solid).max() > 0


@requires_gpu
@pytest.mark.parametrize("dimension", [2, 3])
def test_coupled_gpu_matches_cpu(dimension):
    """The coupled forward solve gives the same receivers on the GPU and the CPU."""
    fluid_cpu, solid_cpu = _coupled_receivers(dimension, "cpu")
    fluid_gpu, solid_gpu = _coupled_receivers(dimension, "gpu")
    assert np.allclose(
        fluid_gpu, fluid_cpu, rtol=1e-8, atol=1e-12 * np.abs(fluid_cpu).max()
    )
    assert np.allclose(
        solid_gpu, solid_cpu, rtol=1e-8, atol=1e-12 * np.abs(solid_cpu).max()
    )
