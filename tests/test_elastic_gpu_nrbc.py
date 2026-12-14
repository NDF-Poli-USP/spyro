"""The isotropic elastic forward solve with a local NRBC, on the GPU and the CPU.

The model is the one of ``on_one_core/test_elastic_gpu.py``, with a Stacey
non-reflecting boundary condition on every face. Runs only on the Firedrake fork
with the pyop3 MLIR GPU backend and a CUDA device.
"""

import numpy as np
import pytest

from .on_one_core.test_elastic_gpu import _elastic_record
from .on_one_core.test_version_control import _HAS_MLIR, _cuda_available

pytestmark = pytest.mark.skipif(
    not _HAS_MLIR, reason="pyop3 MLIR GPU backend is not installed"
)

STACEY = {
    "status": True,
    "abc_type": "nrbc",
    "nrbc": {"type": "Stacey", "dt_scheme": "backward"},
}


def test_elastic_nrbc_gpu_matches_cpu() -> None:
    """The GPU record with a Stacey NRBC equals the CPU one up to round-off."""
    if not _cuda_available():
        pytest.skip("no CUDA device is available")
    cpu = _elastic_record("cpu", absorbing=STACEY)
    gpu = _elastic_record("gpu", absorbing=STACEY)
    assert np.abs(cpu).max() > 0.0
    assert gpu.shape == cpu.shape
    assert np.linalg.norm(gpu - cpu) <= 1e-10 * np.linalg.norm(cpu)
