"""Expose the public spyro API.
This module re-exports the most commonly used classes, functions, and
subpackages so users can access them directly from :mod:`spyro`.
Notes
-----
The symbols listed in ``__all__`` define the supported public interface for
``from spyro import *`` and are intended to remain stable for users.
"""

from .utils.kmv3_tetrahedron import install as _install_kmv3_tetrahedron

# Before any element is created: FIAT's KMV3 tetrahedron is not invariant
# under permutations of its vertices (see spyro.utils.kmv3_tetrahedron).
_install_kmv3_tetrahedron()

from . import plots
from . import domains
from . import pml
from .receivers.Receivers import Receivers
from .sources.Sources import Sources, ricker_wavelet, full_ricker_wavelet
from .solvers.wave import Wave
from .solvers.acoustic_wave import AcousticWave
from .solvers.elastic_wave.isotropic_wave import IsotropicWave
from .solvers.inversion import FullWaveformInversion
from .utils.typing import (AcousticMaterialParameter,
                           ElasticMaterialParameter,
                           ElasticMaterialParameterization, WaveType)
from .utils.physical_parameters import PhysicalParameters

# from .solvers.dg_wave import DG_Wave
from .solvers.mms_acoustic import AcousticWaveMMS
from .utils.geometry_creation import create_transect, create_2d_grid
from .utils.geometry_creation import insert_fixed_value, create_3d_grid
from . import utils
from . import io
from . import solvers
from . import tools
from . import examples
from . import sources
from .meshing import (
    rectangle_mesh,
    periodic_rectangle_mesh,
    box_mesh,
)

__all__ = [
    "io",
    "utils",
    "domains",
    "pml",
    "Receivers",
    "create_transect",
    "create_2d_grid",
    "create_3d_grid",
    "generate_ufl_functions",
    "insert_fixed_value",
    "ricker_wavelet",
    "full_ricker_wavelet",
    "Sources",
    "solvers",
    "plots",
    "tools",
    "Wave",
    "examples",
    "sources",
    "AcousticWave",
    "FullWaveformInversion",
    "AcousticMaterialParameter",
    "ElasticMaterialParameter",
    "PhysicalParameters",
    "ElasticMaterialParameterization",
    "WaveType",
    "AcousticWaveMMS",
    "rectangle_mesh",
    "periodic_rectangle_mesh",
    "box_mesh",
    "IsotropicWave",
]
