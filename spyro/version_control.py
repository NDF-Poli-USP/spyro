"""Detect the installed Firedrake variant and hide the differences between them.

spyro supports three Firedrake variants: the PyOP2 releases (such as ``2026.10``),
Firedrake ``main`` (built on pyop3), and the pyop3 fork with the MLIR GPU backend.
This is the only spyro module that imports ``pyop3``; the rest of spyro imports
:data:`HOST_DEVICE`, :func:`offloading` and :func:`get_compute_device` from here.
"""

import contextlib
from functools import cache
from importlib.metadata import version
from importlib.util import find_spec
from typing import Any

import numpy as np
from packaging.version import Version
import firedrake  # noqa: F401
import ufl


def is_firedrake_new(print_version=False, comm=None):
    """Check whether the installed Firedrake version is recent enough.

    Parameters
    ----------
    print_version : bool, optional
        If True, print the installed Firedrake version before returning.
        Default is False.

    Returns
    -------
    bool
        True when the installed Firedrake version is greater than or equal
        to ``2026.4``.
    """
    return Version(version("firedrake")) >= Version("2026.4")


@cache
def is_firedrake_pyop3() -> bool:
    """Check whether the installed Firedrake is built on pyop3.

    Firedrake ``main`` replaced pyop2 with pyop3, which changed several mesh
    and function space APIs. The released ``2026.4`` series still uses
    pyop2, so this cannot be decided from the version number alone.

    Returns
    -------
    bool
        True when the ``pyop3`` package is importable.
    """
    return find_spec("pyop3") is not None


def boundary_facet_markers(mesh: firedrake.MeshGeometry) -> np.ndarray:
    """Return the facet markers that ``ds`` integrals can use on a mesh.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        The mesh, or submesh, to inspect.

    Returns
    -------
    numpy.ndarray
        The sorted, unique markers, gathered over all ranks.

    Notes
    -----
    Firedrake built on pyop2 gives the exterior facet markers. Firedrake built on
    pyop3 has no per-exterior-facet query and gives every marker of the
    ``"Face Sets"`` label, so it also includes markers that only appear on
    interior facets.
    """
    if is_firedrake_pyop3():
        return np.asarray(mesh.facet_markers)
    return np.asarray(mesh.exterior_facets.unique_markers)


def topological_dimension(mesh: firedrake.MeshGeometry | ufl.Cell) -> int:
    """Return the topological dimension of a mesh or of a UFL cell.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry or ufl.Cell
        The mesh, or the cell of a mesh, to inspect.

    Returns
    -------
    int
        The topological dimension of ``mesh``.

    Notes
    -----
    ``topological_dimension`` is an attribute from Firedrake ``2026.10`` on
    and a method in earlier versions, on meshes and on UFL cells alike.
    """
    dim = mesh.topological_dimension
    return dim() if callable(dim) else dim


class _NumpyHostDevice:
    """Stand-in for ``pyop3.HOST_DEVICE`` on Firedrake built on PyOP2.

    PyOP2 keeps all data in NumPy arrays on the host, so the only device method
    that spyro uses, :meth:`asarray`, returns a NumPy array.
    """

    def asarray(self, arr: Any) -> np.ndarray:
        """Return the input as a NumPy array on the host.

        Parameters
        ----------
        arr : array_like
            The data to convert.

        Returns
        -------
        numpy.ndarray
            ``arr`` as a NumPy array, without a copy if it already is one.
        """
        return np.asarray(arr)


if is_firedrake_pyop3():
    from pyop3 import HOST_DEVICE, offloading
    from pyop3.device import Device as ComputeDevice
else:
    ComputeDevice = _NumpyHostDevice
    HOST_DEVICE = _NumpyHostDevice()
    # PyOP2 always runs on the host, so offloading to a device does nothing.
    offloading = contextlib.nullcontext


def get_compute_device(device: str) -> ComputeDevice:
    """Return the device object that runs the forward solve.

    Parameters
    ----------
    device : str
        ``"cpu"`` or ``"gpu"``, as validated by ``Read_options``.

    Returns
    -------
    ComputeDevice
        :data:`HOST_DEVICE` for ``"cpu"``, and a ``pyop3.CUDAGPU`` for ``"gpu"``.

    Raises
    ------
    ValueError
        If ``device`` is ``"gpu"`` and the installed Firedrake has no GPU backend.

    Notes
    -----
    Firedrake ``main`` has the pyop3 offloading API but cannot compile kernels
    for a GPU. Only the pyop3 fork with the MLIR backend can, and it is
    recognised by its ``pyop3.compile.mlir`` module.
    """
    if device == "cpu":
        return HOST_DEVICE
    if not is_firedrake_pyop3() or find_spec("pyop3.compile.mlir") is None:
        variant = "pyop3" if is_firedrake_pyop3() else "PyOP2"
        raise ValueError(
            f"device='gpu' needs Firedrake with the pyop3 MLIR GPU backend, but "
            f"the installed Firedrake {version('firedrake')} is built on "
            f"{variant} without it. Use device='cpu', or the GPU image in "
            f"docker/gpu."
        )
    from pyop3 import CUDAGPU

    return CUDAGPU()
