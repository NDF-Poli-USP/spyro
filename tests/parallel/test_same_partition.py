"""Every ensemble member holds the same partition of a mesh read from a file.

The members of an ensemble distribute their own copies of a mesh, and
:meth:`firedrake.Ensemble.allreduce` sums their fields entry by entry, so
process :math:`r` of every member must own the same cells in the same order.
spyro reads mesh files with :func:`spyro.utils.partition.same_partition`,
whose partition only depends on the mesh and the number of processes, and
checks the partition with :func:`spyro.utils.partition.check_same_partition`
before the ensemble sums fields. Run on four processes (two members of two)
and on six (three members of two)::

    mpiexec -n 4 python -m pytest -m "parallel[4]" tests/parallel/test_same_partition.py
    mpiexec -n 6 python -m pytest -m "parallel[6]" tests/parallel/test_same_partition.py

Firedrake's own partitioners do not always differ from one member to the next:
PT-Scotch gave the members different partitions on the cluster (Firedrake
2026.4.0 container) but the same ones on a laptop. The test that forces
PT-Scotch therefore checks that the difference is caught when there is one,
and is skipped otherwise; the test that gives one member the parts in the
opposite order catches a difference on any machine.
"""

import firedrake as fire
import numpy as np
import pytest
from firedrake import COMM_WORLD
from mpi4py import MPI

from spyro.adaptivity.axes import read_mesh
from spyro.utils.partition import check_same_partition, mesh_from_file, same_partition
from tests.on_one_core.test_partition import rectangle_file

femwavemesh = pytest.importorskip("femwavemesh")

from tests.on_one_core.test_pilot_3d import BOX  # noqa: E402

#: Processes of each ensemble member.
SPATIAL = 2


def mesh_file(tmp_path_factory, dimension: int) -> str:
    """Write a mesh on rank 0 and return its path on every rank.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory.
    dimension : int
        2 for a square of triangles, 3 for a box of tetrahedra.

    Returns
    -------
    str
        Path of the gmsh file.
    """
    path = None
    if COMM_WORLD.rank == 0:
        directory = tmp_path_factory.mktemp("meshes")
        if dimension == 2:
            path = rectangle_file(directory)
        else:
            path = str(directory / "box.msh")
            femwavemesh.generate_mesh_3d(path, BOX, femwavemesh.UniformSize(0.15))
    return COMM_WORLD.bcast(path, root=0)


def member_cells(mesh: fire.MeshGeometry, ensemble: fire.Ensemble) -> list:
    """Owned-cell centroids of this spatial rank on every member.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        This member's mesh.
    ensemble : firedrake.Ensemble
        The ensemble.

    Returns
    -------
    list of numpy.ndarray
        ``(n_cells, dim)`` centroids, in cell order, of each member.
    """
    space = fire.VectorFunctionSpace(mesh, "DG", 0)
    centroids = fire.Function(space).interpolate(fire.SpatialCoordinate(mesh))
    return ensemble.ensemble_comm.allgather(centroids.dat.data_ro.copy())


def overlap_none(path: str, comm: MPI.Comm) -> fire.MeshGeometry:
    """Read a mesh file without a halo, as spyro reads triangle meshes.

    Parameters
    ----------
    path : str
        Mesh file.
    comm : mpi4py.MPI.Comm
        Communicator of the mesh.

    Returns
    -------
    firedrake.MeshGeometry
        The mesh.
    """
    return mesh_from_file(
        path, comm, overlap_type=(fire.DistributedMeshOverlapType.NONE, 0)
    )


@pytest.mark.parallel([4, 6])
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("reader", [read_mesh, overlap_none], ids=["axes", "none"])
def test_members_hold_the_same_partition(
    tmp_path_factory, dimension: int, reader
) -> None:
    """Rank r of every member owns the same cells in the same order, every time.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory.
    dimension : int
        Dimension of the mesh.
    reader : callable
        ``reader(path, comm)`` reads the mesh.
    """
    ensemble = fire.Ensemble(COMM_WORLD, SPATIAL)
    path = mesh_file(tmp_path_factory, dimension)
    first = member_cells(reader(path, ensemble.comm), ensemble)
    again = member_cells(reader(path, ensemble.comm), ensemble)
    assert len(first[0]) > 0
    for cells in first + again:
        assert np.array_equal(cells, first[0])
    sizes = ensemble.comm.allgather(len(first[0]))
    assert max(sizes) - min(sizes) <= 1
    check_same_partition(reader(path, ensemble.comm), ensemble)


def reversed_partition_mesh(path: str, ensemble: fire.Ensemble) -> fire.MeshGeometry:
    """Read a mesh with the parts in the opposite order on the second member.

    Process r of the second member gets the cells of process SPATIAL - 1 - r
    of the others.

    Parameters
    ----------
    path : str
        Mesh file.
    ensemble : firedrake.Ensemble
        The ensemble.

    Returns
    -------
    firedrake.MeshGeometry
        This member's mesh.
    """
    plex = fire.PETSc.DMPlex().createFromFile(path, comm=ensemble.comm)
    arguments = same_partition(plex)
    if ensemble.ensemble_comm.rank == 1:
        parameters = arguments["distribution_parameters"]
        sizes, points = parameters["partition"]
        parts = np.split(points, np.cumsum(sizes)[:-1])
        parameters["partition"] = (sizes[::-1].copy(), np.concatenate(parts[::-1]))
    return fire.Mesh(plex, comm=ensemble.comm, **arguments)


@pytest.mark.parallel([4, 6])
def test_different_partitions_are_caught(tmp_path_factory) -> None:
    """A member with the parts in the opposite order fails the check.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory.
    """
    ensemble = fire.Ensemble(COMM_WORLD, SPATIAL)
    mesh = reversed_partition_mesh(mesh_file(tmp_path_factory, 2), ensemble)
    with pytest.raises(RuntimeError, match="different partitions"):
        check_same_partition(mesh, ensemble)


@pytest.mark.parallel([4, 6])
def test_meshes_of_two_ensembles_are_checked_apart(tmp_path_factory) -> None:
    """A mesh that compares equal to a mesh already checked is checked too.

    Firedrake numbers the meshes of each communicator from zero, and a mesh
    compares equal to any mesh with the same number, so the first mesh of a
    new ensemble compares equal to the first mesh of an earlier one. Keyed by
    equality, the record of checked meshes skipped the new mesh, on the
    processes where the earlier one was still alive: there the check
    returned while the other processes waited in its collectives.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory.
    """
    path = mesh_file(tmp_path_factory, 2)
    earlier = fire.Ensemble(COMM_WORLD, SPATIAL)
    checked = mesh_from_file(path, earlier.comm)
    check_same_partition(checked, earlier)
    ensemble = fire.Ensemble(COMM_WORLD, SPATIAL)
    mesh = reversed_partition_mesh(path, ensemble)
    with pytest.raises(RuntimeError, match="different partitions"):
        check_same_partition(mesh, ensemble)
    assert checked is not mesh


@pytest.mark.parallel([4, 6])
def test_ptscotch_differences_are_caught(tmp_path_factory) -> None:
    """With PT-Scotch forced, members partitioned differently fail the check.

    Skipped when PETSc has no PT-Scotch, or when PT-Scotch gives every member
    the same partition, as it does on some machines.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory.
    """
    ensemble = fire.Ensemble(COMM_WORLD, SPATIAL)
    path = mesh_file(tmp_path_factory, 3)
    try:
        mesh = fire.Mesh(
            path,
            comm=ensemble.comm,
            distribution_parameters={"partitioner_type": "ptscotch"},
        )
    except ValueError as error:
        pytest.skip(str(error))
    cells = member_cells(mesh, ensemble)
    same = all(np.array_equal(member, cells[0]) for member in cells)
    if ensemble.comm.allreduce(same, op=MPI.LAND):
        pytest.skip("PT-Scotch gave every member the same partition here.")
    with pytest.raises(RuntimeError, match="different partitions"):
        check_same_partition(mesh, ensemble)
