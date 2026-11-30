"""Reduced functionals that wrap a pyadjoint reduced functional."""

from .fwi import FWIReducedFunctional
from .lumped_l2 import LumpedL2ReducedFunctional


__all__ = [
    "FWIReducedFunctional",
    "LumpedL2ReducedFunctional",
]
