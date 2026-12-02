"""The same partition of a mesh on every member of an ensemble.

Each member of a :class:`firedrake.Ensemble` distributes its own copy of a
mesh over its spatial communicator. Firedrake's default partitioner (ParMETIS
or PT-Scotch, whichever PETSc was built with) need not give every copy the
same partition: with PT-Scotch the members of one run, and the same member
from one run to the next, were seen to receive different partitions and
different cell orders. :meth:`firedrake.Ensemble.allreduce`, which sums the
derivatives of the shots of an ``EnsembleReducedFunctional``, adds the local
arrays of the processes of the same spatial rank entry by entry, and so
assumes the same partition, in the same order, on every member.

:func:`same_partition` partitions a mesh that is not distributed yet by a
recursive coordinate bisection of its cell centroids
(:func:`coordinate_bisection`), on the process that holds the mesh, and hands
the partition to Firedrake as a shell partition. The partition only depends
on the mesh and on the number of processes, so the members of an ensemble,
and successive runs, distribute a mesh file alike. :func:`mesh_from_file`
reads a mesh file that way. The meshes Firedrake builds itself
(:func:`firedrake.RectangleMesh` and the like) keep Firedrake's partitioner:
their serial plex is built inside Firedrake, out of spyro's reach.

:func:`check_same_partition` checks, once per mesh, that every member holds
the same partition, before the ensemble sums fields over its members.
"""

from __future__ import annotations

import hashlib
import weakref
from os import PathLike

import firedrake as fire
import numpy as np
from firedrake.petsc import PETSc
from mpi4py import MPI

__all__ = [
    "check_same_partition",
    "coordinate_bisection",
    "mesh_from_file",
    "same_partition",
]

#: Meshes whose partition :func:`check_same_partition` has checked, by
#: ``id``. A mesh compares equal to any mesh with the same UFL id, and
#: Firedrake numbers meshes per communicator, so the meshes of two ensembles
#: can compare equal: they are told apart by identity.
_CHECKED: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def coordinate_bisection(
    points: np.ndarray, parts: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split points into parts by recursive coordinate bisection.

    A set of points to be split into :math:`k` parts is sorted along the axis
    of its largest extent and cut so that the first :math:`\\lfloor k/2
    \\rfloor` parts get their share, :math:`\\lfloor n \\lfloor k/2 \\rfloor /
    k \\rfloor` of its :math:`n` points; each side is split again into its
    parts. The sort is stable, so the result only depends on the points and
    on their order.

    Parameters
    ----------
    points : numpy.ndarray
        Coordinates, ``(n, dim)``.
    parts : int
        Number of parts, at least 1.

    Returns
    -------
    sizes : numpy.ndarray
        Number of points of each part, ``(parts,)``.
    order : numpy.ndarray
        Indices of the points, those of part 0 first, then those of part 1,
        and so on, ``(n,)``.

    Raises
    ------
    ValueError
        If ``parts`` is smaller than 1.
    """
    if parts < 1:
        raise ValueError(f"Cannot split points into {parts} parts.")
    points = np.asarray(points, dtype=float)
    pieces = []
    stack = [(np.arange(len(points)), parts)]
    while stack:
        index, count = stack.pop()
        if count == 1:
            pieces.append(index)
            continue
        subset = points[index]
        axis = int(np.argmax(np.ptp(subset, axis=0))) if len(index) else 0
        index = index[np.argsort(subset[:, axis], kind="stable")]
        left = count // 2
        cut = len(index) * left // count
        # Last in, first out: the left half is split first.
        stack.append((index[cut:], count - left))
        stack.append((index[:cut], left))
    sizes = np.array([len(piece) for piece in pieces])
    return sizes, np.concatenate(pieces)


def _cell_centroids(plex: PETSc.DMPlex) -> np.ndarray:
    """Mean of the vertex coordinates of each cell of a DMPlex.

    Collective over the communicator of ``plex``: the local coordinates are
    set up first if they are not (after
    :meth:`petsc4py.PETSc.DM.setCoordinates`, for one).

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        Mesh topology with its coordinates.

    Returns
    -------
    numpy.ndarray
        ``(n_cells, dim)``, in the order of the cells of ``plex``.
    """
    start, end = plex.getHeightStratum(0)
    dim = plex.getCoordinateDim()
    section = plex.getCoordinateSection()
    coordinates = plex.getCoordinatesLocal()
    closures = [
        plex.vecGetClosure(section, coordinates, cell) for cell in range(start, end)
    ]
    if not closures:
        return np.zeros((0, dim))
    counts = np.array([len(closure) // dim for closure in closures])
    vertices = np.concatenate(closures).reshape(-1, dim)
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
    return np.add.reduceat(vertices, offsets, axis=0) / counts[:, None]


def same_partition(
    plex: PETSc.DMPlex,
    overlap_type: tuple[fire.DistributedMeshOverlapType, int] | None = None,
) -> dict:
    """Keyword arguments of :func:`firedrake.Mesh` for a reproducible partition.

    The process that holds the cells of ``plex`` partitions them by
    :func:`coordinate_bisection` of their centroids into one part per
    process, and Firedrake distributes ``plex`` with that shell partition.
    Collective over the communicator of ``plex``.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        Mesh topology, not distributed yet: all its cells on one process, as
        :meth:`petsc4py.PETSc.DMPlex.createFromFile` reads a mesh file.
    overlap_type : tuple, optional
        ``(firedrake.DistributedMeshOverlapType, depth)`` of the halo.
        ``None`` (the default) keeps Firedrake's.

    Returns
    -------
    dict
        ``distribution_parameters`` and ``distribution_name`` to pass to
        :func:`firedrake.Mesh` with ``plex``; only the overlap on a single
        process.

    Raises
    ------
    ValueError
        If ``plex`` is already distributed, so that the partition of the
        whole mesh cannot be computed.
    """
    parameters = {} if overlap_type is None else {"overlap_type": overlap_type}
    comm = plex.comm.tompi4py()
    if comm.size == 1:
        return {"distribution_parameters": parameters}
    if plex.isDistributed():
        raise ValueError(
            "The mesh is already distributed: the same partition on every "
            "ensemble member is computed from the mesh as it is read, on one "
            "process."
        )
    centroids = _cell_centroids(plex)
    if len(centroids):
        sizes, order = coordinate_bisection(centroids, comm.size)
    else:
        sizes, order = np.zeros(comm.size), np.zeros(0)
    overlap, depth = overlap_type or (fire.DistributedMeshOverlapType.FACET, 1)
    return {
        "distribution_parameters": {
            **parameters,
            "partition": (sizes.astype(PETSc.IntType), order.astype(PETSc.IntType)),
        },
        # Firedrake names the distribution after the partition, which differs
        # from one process to another: a name of its own keeps it collective.
        "distribution_name": (
            f"spyro_coordinate_bisection_{comm.size}_({overlap.name},{depth})"
        ),
    }


def mesh_from_file(
    path: str | PathLike,
    comm: MPI.Comm = fire.COMM_WORLD,
    overlap_type: tuple[fire.DistributedMeshOverlapType, int] | None = None,
) -> fire.MeshGeometry:
    """Read a mesh file and distribute it with :func:`same_partition`.

    Parameters
    ----------
    path : str or os.PathLike
        Mesh file that PETSc reads (gmsh, Exodus II, CGNS, ...).
    comm : mpi4py.MPI.Comm, optional
        Communicator of the mesh. Default ``firedrake.COMM_WORLD``.
    overlap_type : tuple, optional
        ``(firedrake.DistributedMeshOverlapType, depth)`` of the halo.
        ``None`` (the default) keeps Firedrake's.

    Returns
    -------
    firedrake.MeshGeometry
        The mesh, as :func:`firedrake.Mesh` builds it from the file, with
        the same partition in every ensemble member and every run.
    """
    plex = PETSc.DMPlex().createFromFile(str(path), comm=comm)
    # The name firedrake.Mesh gives the topology of a mesh read from a file.
    plex.setName(f"{fire.mesh.DEFAULT_MESH_NAME}_topology")
    return fire.Mesh(plex, comm=comm, **same_partition(plex, overlap_type))


def check_same_partition(mesh: fire.MeshGeometry, ensemble: fire.Ensemble) -> None:
    """Check that every ensemble member holds the same partition of a mesh.

    Process :math:`r` of every member must own the same number of cells,
    with the same centroids in the same order; the centroids are compared
    by a hash. A mesh is checked once. Collective over the ensemble.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        This member's copy of the mesh.
    ensemble : firedrake.Ensemble
        Ensemble whose members hold the copies, ``mesh`` on ``ensemble.comm``.

    Raises
    ------
    RuntimeError
        On every process, if two members hold different partitions.
    """
    if ensemble.ensemble_comm.size == 1:
        return
    # The processes decide together whether to skip, so that a process whose
    # record differs (a mesh freed later there) cannot leave the others
    # waiting in the collectives below.
    checked = _CHECKED.get(id(mesh)) is mesh
    checked = ensemble.comm.allreduce(checked, op=MPI.LAND)
    if ensemble.ensemble_comm.allreduce(checked, op=MPI.LAND):
        return
    space = fire.VectorFunctionSpace(mesh, "DG", 0)
    centroids = fire.Function(space).interpolate(fire.SpatialCoordinate(mesh))
    values = np.ascontiguousarray(centroids.dat.data_ro)
    signature = (values.shape, hashlib.sha256(values.tobytes()).hexdigest())
    signatures = ensemble.ensemble_comm.allgather(signature)
    differ = ensemble.comm.allreduce(len(set(signatures)) > 1, op=MPI.LOR)
    if differ:
        raise RuntimeError(
            "The ensemble members hold different partitions of the mesh, so "
            "the ensemble cannot sum their fields: distribute the mesh with "
            "spyro.utils.partition.same_partition (or read it with "
            "spyro.utils.partition.mesh_from_file)."
        )
    _CHECKED[id(mesh)] = mesh
