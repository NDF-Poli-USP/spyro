"""Recursive coordinate bisection, the partition of every ensemble member.

The parallel side, that the members of an ensemble hold the same partition, is
tested in ``tests/parallel/test_same_partition.py``.
"""

import firedrake as fire
import numpy as np
import pytest

from spyro.utils.partition import coordinate_bisection, mesh_from_file, same_partition


def rectangle_file(directory) -> str:
    """Write an unstructured mesh of a 1 km square and return its path.

    The test is skipped without femwavemesh.

    Parameters
    ----------
    directory : pathlib.Path
        Where to write it.

    Returns
    -------
    str
        Path of the gmsh file.
    """
    femwavemesh = pytest.importorskip("femwavemesh")
    domain = femwavemesh.RectangularDomain(z_min=-1.0, x_min=0.0, x_max=1.0)
    z, x = domain.grid(0.1)
    size = femwavemesh.VelocityGrid(
        np.full((len(z), len(x)), 0.1), z[0], x[0], 0.1, 0.1
    )
    return str(femwavemesh.generate_mesh(directory / "square.msh", domain, size))


@pytest.mark.parametrize("parts", [1, 2, 3, 5, 7, 12])
def test_parts_are_balanced_and_cover_the_points(parts: int) -> None:
    """Every point is in one part, and the parts differ by one point at most.

    Parameters
    ----------
    parts : int
        Number of parts.
    """
    points = np.random.default_rng(3).random((1000, 3))
    sizes, order = coordinate_bisection(points, parts)
    assert sizes.shape == (parts,) and sizes.sum() == len(points)
    assert sizes.max() - sizes.min() <= 1
    assert np.array_equal(np.sort(order), np.arange(len(points)))
    again = coordinate_bisection(points.copy(), parts)
    assert np.array_equal(again[0], sizes) and np.array_equal(again[1], order)


def test_parts_are_slabs_across_the_longest_axis() -> None:
    """Points of a long strip are cut into slabs, in order along the strip."""
    points = np.random.default_rng(5).random((400, 2)) * [1.0, 8.0]
    sizes, order = coordinate_bisection(points, 4)
    parts = np.split(order, np.cumsum(sizes)[:-1])
    ranges = [(points[part, 1].min(), points[part, 1].max()) for part in parts]
    assert all(high < low for (_, high), (low, _) in zip(ranges, ranges[1:]))


def test_points_need_a_part() -> None:
    """Zero parts is an error."""
    with pytest.raises(ValueError, match="0 parts"):
        coordinate_bisection(np.zeros((3, 2)), 0)


def test_one_process_keeps_the_mesh(tmp_path) -> None:
    """On one process no partition is set, only the overlap asked for.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory of the mesh file.
    """
    path = rectangle_file(tmp_path)
    plex = fire.PETSc.DMPlex().createFromFile(path, comm=fire.COMM_SELF)
    overlap = (fire.DistributedMeshOverlapType.NONE, 0)
    assert same_partition(plex) == {"distribution_parameters": {}}
    assert same_partition(plex, overlap) == {
        "distribution_parameters": {"overlap_type": overlap}
    }
    read = mesh_from_file(path, fire.COMM_SELF)
    reference = fire.Mesh(path, comm=fire.COMM_SELF)
    assert (
        fire.FunctionSpace(read, "DG", 0).dim()
        == fire.FunctionSpace(reference, "DG", 0).dim()
    )
