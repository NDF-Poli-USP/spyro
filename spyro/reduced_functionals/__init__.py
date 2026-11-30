"""Reduced functionals that wrap a pyadjoint reduced functional."""

from .control_map import (
    GridProjection,
    GridReducedFunctional,
    ParameterGrid,
)
from .data_operators import ObservedData, TraceOperator
from .fwi import FWIReducedFunctional
from .lumped_l2 import LumpedL2ReducedFunctional


__all__ = [
    "FWIReducedFunctional",
    "GridProjection",
    "GridReducedFunctional",
    "LumpedL2ReducedFunctional",
    "ObservedData",
    "ParameterGrid",
    "TraceOperator",
]
