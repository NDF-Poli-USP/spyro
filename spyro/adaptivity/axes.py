r"""Meshes and models of femwavemesh in spyro's coordinates.

spyro orders the coordinates depth first: ``(z, x)`` in 2D and ``(z, x, y)``
in 3D, with ``z`` negative downwards. femwavemesh writes its 2D meshes in the
same ``(z, x)``, but its 3D meshes, and samples its 3D models
(:class:`femwavemesh.VelocityGrid3D`), in ``(x, y, z)``. A 3D mesh is brought
into spyro's convention when it is read, by the cyclic permutation

.. math::

    (x, y, z) \mapsto (z, x, y),

whose determinant is :math:`+1`: it keeps the orientation of the cells, and
the volume, the faces and their boundary markers (``1`` top, ``2`` bottom,
``3`` to ``6`` the sides, ``7`` the faces of a conforming sea floor) are
those of the file. The permutation is applied to the DMPlex before the mesh
is built, so the refinements of a :func:`firedrake.MeshHierarchy` inherit it.
"""

from __future__ import annotations

from collections.abc import Callable
from os import PathLike

import firedrake as fire
import numpy as np
from mpi4py import MPI

from ..utils.partition import same_partition

__all__ = ["read_mesh", "to_femwavemesh_axes", "to_spyro_axes", "spyro_velocity"]

#: Column of femwavemesh's ``(x, y, z)`` that each of spyro's ``(z, x, y)``
#: coordinates takes.
SPYRO_FROM_FEMWAVEMESH = (2, 0, 1)
#: Column of spyro's ``(z, x, y)`` that each of femwavemesh's ``(x, y, z)``
#: coordinates takes.
FEMWAVEMESH_FROM_SPYRO = (1, 2, 0)


def to_spyro_axes(points: np.ndarray) -> np.ndarray:
    """Reorder 3D points from femwavemesh's ``(x, y, z)`` to spyro's.

    Parameters
    ----------
    points : array_like
        Points ``(x, y, z)``, shape ``(..., 3)``.

    Returns
    -------
    numpy.ndarray
        The points ``(z, x, y)``.
    """
    return np.asarray(points, dtype=float)[..., list(SPYRO_FROM_FEMWAVEMESH)]


def to_femwavemesh_axes(points: np.ndarray) -> np.ndarray:
    """Reorder 3D points from spyro's ``(z, x, y)`` to femwavemesh's.

    Parameters
    ----------
    points : array_like
        Points ``(z, x, y)``, shape ``(..., 3)``.

    Returns
    -------
    numpy.ndarray
        The points ``(x, y, z)``.
    """
    return np.asarray(points, dtype=float)[..., list(FEMWAVEMESH_FROM_SPYRO)]


def read_mesh(path: str | PathLike, comm: MPI.Comm) -> fire.MeshGeometry:
    """Read a femwavemesh mesh in spyro's coordinates.

    A 2D mesh is read as it is; a 3D mesh has its coordinates permuted from
    ``(x, y, z)`` to ``(z, x, y)`` (see the module docstring). The mesh is
    distributed with :func:`~spyro.utils.partition.same_partition`, so that
    every ensemble member reading the same file on the same number of
    processes holds the same partition.

    Parameters
    ----------
    path : str or os.PathLike
        Gmsh file written by femwavemesh.
    comm : mpi4py.MPI.Comm
        Communicator of the mesh.

    Returns
    -------
    firedrake.MeshGeometry
        The mesh.
    """
    plex = fire.PETSc.DMPlex().createFromFile(str(path), comm=comm)
    if plex.getCoordinateDim() == 3:
        coordinates = plex.getCoordinates()
        values = coordinates.array.reshape(-1, 3)
        values[:] = values[:, list(SPYRO_FROM_FEMWAVEMESH)]
        # Also drops the local coordinates, rebuilt from these.
        plex.setCoordinates(coordinates)
    # The name firedrake.Mesh gives the topology of a mesh read from a file.
    plex.setName(f"{fire.mesh.DEFAULT_MESH_NAME}_topology")
    return fire.Mesh(plex, comm=comm, **same_partition(plex))


def spyro_velocity(
    velocity: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Call a 3D model sampled in ``(x, y, z)`` with spyro's coordinates.

    Parameters
    ----------
    velocity : callable
        ``velocity(x, y, z)``, such as a :class:`femwavemesh.VelocityGrid3D`.

    Returns
    -------
    callable
        ``model(z, x, y)``, the same values, as
        :class:`~spyro.adaptivity.TwoLevelPilot` calls it in 3D.
    """

    def model(z: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Sample the model at points given in spyro's coordinates.

        Parameters
        ----------
        z : numpy.ndarray
            Depth coordinate (negative downwards).
        x : numpy.ndarray
            First horizontal coordinate.
        y : numpy.ndarray
            Second horizontal coordinate.

        Returns
        -------
        numpy.ndarray
            ``velocity(x, y, z)``.
        """
        return velocity(x, y, z)

    return model
