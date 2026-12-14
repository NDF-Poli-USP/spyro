"""The isotropic elastic forward solve on the GPU matches the one on the CPU.

Runs only on the Firedrake fork with the pyop3 MLIR GPU backend and a CUDA device.
"""

import numpy as np
import pytest

from spyro.solvers.elastic_wave.isotropic_wave import IsotropicWave

from .test_sources import _base_mesh, _base_visualization
from .test_version_control import _HAS_MLIR, _cuda_available

pytestmark = pytest.mark.skipif(
    not _HAS_MLIR, reason="pyop3 MLIR GPU backend is not installed"
)


def _elastic_record(device: str, absorbing: dict | None = None) -> np.ndarray:
    """Solve a small 2D isotropic elastic shot and return its receiver record.

    Parameters
    ----------
    device : str
        ``"cpu"`` or ``"gpu"``.
    absorbing : dict, optional
        ``absorving_boundary_conditions`` entry of the model. The default,
        ``None``, leaves every face traction-free.

    Returns
    -------
    numpy.ndarray
        The receiver record, of shape ``(steps, receivers, 2)``.
    """
    model = {
        "options": {
            "cell_type": "T",
            "variant": "lumped",
            "degree": 2,
            "dimension": 2,
            "device": device,
        },
        "parallelism": {"type": "automatic"},
        "mesh": _base_mesh(2),
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.5, 0.5)],
            "frequency": 5.0,
            "delay": 1.5,
            "amplitude": np.array([1.0, 0.0]),
            "receiver_locations": [(-0.2, x) for x in (0.2, 0.5, 0.8)],
            "use_vertex_only_mesh": False,
        },
        "synthetic_data": {
            "type": "object",
            "density": 1.0,
            "lambda": 1.0,
            "mu": 1.0,
            "real_velocity_file": None,
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.4,
            "dt": 0.001,
            "output_frequency": 100,
            "gradient_sampling_frequency": 100,
        },
        "visualization": _base_visualization(),
    }
    if absorbing is not None:
        model["absorving_boundary_conditions"] = absorbing
    wave = IsotropicWave(model)
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.05})
    wave.forward_solve()
    return np.asarray(wave.forward_solution_receivers, dtype=float)


def test_elastic_gpu_matches_cpu() -> None:
    """The GPU receiver record equals the CPU one up to round-off.

    Without GPU kernels for the elastic solver, or with a power of the time step
    in its form (the MLIR backend has no handler for one), the GPU solve fails.
    """
    if not _cuda_available():
        pytest.skip("no CUDA device is available")
    cpu = _elastic_record("cpu")
    gpu = _elastic_record("gpu")
    assert np.abs(cpu).max() > 0.0
    assert gpu.shape == cpu.shape
    assert np.linalg.norm(gpu - cpu) <= 1e-10 * np.linalg.norm(cpu)
