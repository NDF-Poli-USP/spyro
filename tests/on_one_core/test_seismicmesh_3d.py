"""3D tetrahedral meshes of spyro's automatic ``SeismicMesh`` mesh type."""

import numpy as np
import pytest

import spyro

try:
    import SeismicMesh  # noqa: F401
except ImportError:
    SeismicMesh = None

pytestmark = pytest.mark.skipif(
    SeismicMesh is None, reason="SeismicMesh is not installed"
)

LENGTH = 1.0
PAD = 0.2
FREQUENCY = 5.0
CPW = 3.0


def seismicmesh_3d(
    tmp_path, grid_velocity_data: dict | None = None, minimum_velocity: float = 3.0
) -> np.ndarray:
    """Create a 3D SeismicMesh mesh of the padded unit cube.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    grid_velocity_data : dict, optional
        Gridded velocity data that grade the mesh; ``None`` (default) for a
        uniform mesh.
    minimum_velocity : float, optional
        Velocity of the uniform mesh in km/s. Default is 3.0.

    Returns
    -------
    numpy.ndarray
        Vertex coordinates of each tetrahedron, of shape ``(cells, 4, 3)``.
    """
    mesh_parameters = spyro.meshing.MeshingParameters(
        input_mesh_dictionary={
            "dimension": 3,
            "mesh_type": "SeismicMesh",
            "length_z": LENGTH,
            "length_x": LENGTH,
            "length_y": LENGTH,
            "abc_pad_length": PAD,
            "cells_per_wavelength": CPW,
            "source_frequency": FREQUENCY,
            "minimum_velocity": minimum_velocity,
            "output_filename": str(tmp_path / "seismicmesh_3d.msh"),
        }
    )
    mesh_parameters.grid_velocity_data = grid_velocity_data
    mesh = spyro.meshing.AutomaticMesh(mesh_parameters).create_mesh()

    coordinates = mesh.coordinates.dat.data_ro
    return coordinates[mesh.coordinates.cell_node_map().values]


def mean_edge_lengths(cells: np.ndarray) -> np.ndarray:
    """Mean edge length of each tetrahedron.

    Parameters
    ----------
    cells : numpy.ndarray
        Vertex coordinates of each tetrahedron, of shape ``(cells, 4, 3)``.

    Returns
    -------
    numpy.ndarray
        The mean of the six edge lengths of each tetrahedron.
    """
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    lengths = [np.linalg.norm(cells[:, a] - cells[:, b], axis=1) for a, b in edges]
    return np.mean(lengths, axis=0)


def check_padded_box(cells: np.ndarray) -> None:
    """Check that the mesh fills the padded box ``[-1.2, 0] x [-0.2, 1.2]**2``.

    The bounds must be those of the box, and the volumes must add up to its
    volume with no degenerate tetrahedron.

    Parameters
    ----------
    cells : numpy.ndarray
        Vertex coordinates of each tetrahedron, of shape ``(cells, 4, 3)``.
    """
    points = cells.reshape(-1, 3)
    assert np.allclose(points.min(axis=0), [-LENGTH - PAD, -PAD, -PAD])
    assert np.allclose(points.max(axis=0), [0.0, LENGTH + PAD, LENGTH + PAD])
    edges = cells[:, 1:] - cells[:, :1]
    volumes = np.abs(np.linalg.det(edges)) / 6.0
    assert np.isclose(volumes.sum(), (LENGTH + PAD) * (LENGTH + 2 * PAD) ** 2)
    assert volumes.min() > 1e-3 * volumes.mean()


def test_seismicmesh_3d_homogeneous(tmp_path) -> None:
    """A uniform 3D mesh fills the padded box with the cells-per-wavelength size.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    """
    cells = seismicmesh_3d(tmp_path)

    check_padded_box(cells)
    target = 3.0 / (FREQUENCY * CPW)
    mean_edge = mean_edge_lengths(cells).mean()
    assert 0.7 * target < mean_edge < 1.5 * target


def test_seismicmesh_3d_graded_by_grid_velocity_data(tmp_path) -> None:
    """Gridded velocity data grade a 3D mesh by the cells per wavelength.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    """
    n = 41
    z = np.linspace(-LENGTH, 0.0, n)  # index 0 at the bottom
    vp = np.where(z < -0.5, 3.0, 1.5)[:, None, None] * np.ones((n, n, n))
    grid_velocity_data = {"vp_values": vp, "grid_spacing": LENGTH / (n - 1)}

    cells = seismicmesh_3d(tmp_path, grid_velocity_data, minimum_velocity=1.5)

    check_padded_box(cells)
    centroids = cells.mean(axis=1)
    inside = np.all(
        (centroids > [-LENGTH, 0.0, 0.0]) & (centroids < [0.0, LENGTH, LENGTH]),
        axis=1,
    )
    mean_edge = mean_edge_lengths(cells)
    slow = mean_edge[inside & (centroids[:, 0] > -0.4)].mean()
    fast = mean_edge[inside & (centroids[:, 0] < -0.6)].mean()
    target_slow = 1.5 / (FREQUENCY * CPW)
    assert 0.7 * target_slow < slow < 1.5 * target_slow
    assert slow < 0.85 * fast


def test_seismicmesh_3d_rejects_velocity_model_file(tmp_path) -> None:
    """A SEG-Y velocity model file is not used to grade a 3D mesh.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    """
    mesh_parameters = spyro.meshing.MeshingParameters(
        input_mesh_dictionary={
            "dimension": 3,
            "mesh_type": "SeismicMesh",
            "length_z": LENGTH,
            "length_x": LENGTH,
            "length_y": LENGTH,
            "cells_per_wavelength": CPW,
            "source_frequency": FREQUENCY,
            "velocity_model": "model.segy",
            "output_filename": str(tmp_path / "seismicmesh_3d.msh"),
        }
    )
    with pytest.raises(NotImplementedError, match="grid_velocity_data"):
        spyro.meshing.AutomaticMesh(mesh_parameters).create_mesh()
