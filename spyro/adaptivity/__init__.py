"""Automatic mesh adaptation driven by a two-level trace-error pilot.

Three strategies choose the next mesh of the loop: uniform cells per
wavelength (``cpw``), the smoothed velocity gradient (``gradient``) and the
dual-weighted residual of the trace error computed with spyro's UFL-derived
adjoint (``adjoint``). See :mod:`spyro.adaptivity.automatic_loop`.

:mod:`spyro.adaptivity.fwi_loop` uses the same pilot to update the wave mesh
during an acoustic or elastic FWI whose controls live on a fixed parameter
grid, minimizing spyro's
:class:`~spyro.reduced_functionals.FWIReducedFunctional`.

The meshes, their size laws and their KMV counts come from the femwavemesh
library, imported from it directly.
"""

from .automatic_loop import (
    AdaptationStrategy,
    AutomaticMeshAdaptation,
    AutomaticMeshAdaptation3D,
    LoopParameters,
)
from .fwi_loop import MeshAdaptiveFWI, MeshPolicy, Stage
from .pilot import PilotResult, TwoLevelPilot
from .size_fields import adjoint_density, gradient_density, volume_density

__all__ = [
    "AdaptationStrategy",
    "AutomaticMeshAdaptation",
    "AutomaticMeshAdaptation3D",
    "LoopParameters",
    "MeshAdaptiveFWI",
    "MeshPolicy",
    "PilotResult",
    "Stage",
    "TwoLevelPilot",
    "adjoint_density",
    "gradient_density",
    "volume_density",
]
