"""Detect the installed Firedrake variant and hide the differences between them.

spyro supports three Firedrake variants: the PyOP2 releases (such as ``2026.10``),
Firedrake ``main`` (built on pyop3), and the pyop3 fork with the MLIR GPU backend.
This is the only spyro module that imports ``pyop3``; the rest of spyro imports
:data:`HOST_DEVICE`, :func:`offloading` and :func:`get_compute_device` from here.
"""

import contextlib
from collections.abc import Iterator
from functools import cache
from importlib.metadata import version
from importlib.util import find_spec
from typing import Any

import numpy as np
from packaging.version import Version
import firedrake  # noqa: F401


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


@cache
def has_firedrake_gpu_backend() -> bool:
    """Check whether the installed Firedrake can compile forms to CUDA kernels.

    Firedrake ``main`` has the pyop3 offloading API but cannot compile kernels
    for a GPU. Only the pyop3 fork with the MLIR backend can, and it is
    recognised by its ``pyop3.compile.mlir`` module.

    Returns
    -------
    bool
        True when Firedrake is built on pyop3 and has the MLIR GPU backend.
    """
    return is_firedrake_pyop3() and find_spec("pyop3.compile.mlir") is not None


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

    @contextlib.contextmanager
    def offloading(device: _NumpyHostDevice) -> Iterator[None]:
        """Do nothing: Firedrake built on PyOP2 always runs on the host.

        Parameters
        ----------
        device : _NumpyHostDevice
            The device to run on; with PyOP2 it is always :data:`HOST_DEVICE`.

        Yields
        ------
        None
            Control returns to the caller, which runs on the host.
        """
        yield


def get_compute_device(device: str) -> ComputeDevice:
    """Return the device object that runs the forward solve.

    Parameters
    ----------
    device : str
        ``"cpu"`` or ``"gpu"``.

    Returns
    -------
    ComputeDevice
        :data:`HOST_DEVICE` for ``"cpu"``, and a ``pyop3.CUDAGPU`` for ``"gpu"``.

    Raises
    ------
    ValueError
        If ``device`` is not ``"cpu"`` or ``"gpu"``, or if it is ``"gpu"`` and
        the installed Firedrake has no GPU backend.
    """
    if device == "cpu":
        return HOST_DEVICE
    if device != "gpu":
        raise ValueError(f"device must be 'cpu' or 'gpu', not {device!r}.")
    if not has_firedrake_gpu_backend():
        variant = "pyop3" if is_firedrake_pyop3() else "PyOP2"
        raise ValueError(
            f"device='gpu' needs Firedrake with the pyop3 MLIR GPU backend, but "
            f"the installed Firedrake {version('firedrake')} is built on "
            f"{variant} without it. Use device='cpu', or the GPU image in "
            f"docker/gpu."
        )
    from pyop3 import CUDAGPU

    return CUDAGPU()
