"""3D tetrahedral ``spyro_mesh`` meshes conforming to the PML interface."""

import firedrake as fire
import numpy as np
import pytest

import spyro
from spyro.meshing.gmsh_based_methods import gmsh

pytestmark = pytest.mark.skipif(gmsh is None, reason="gmsh is not installed")

LENGTH_Z, LENGTH_X, LENGTH_Y = 1.0, 1.2, 0.8
PAD = 0.2
FREQUENCY = 5.0
CPW = 3.0


def spyro_mesh_3d(
    tmp_path, pad: float | None = PAD, grid_velocity_data: dict | None = None
) -> fire.MeshGeometry:
    """Create a 3D ``spyro_mesh`` mesh of the box.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    pad : float or None, optional
        Width of the absorbing layer; ``None`` for no layer. Default is ``PAD``.
    grid_velocity_data : dict, optional
        Gridded velocity data that grade the mesh; ``None`` (default) for a
        uniform mesh sized for 3 km/s.

    Returns
    -------
    firedrake.MeshGeometry
        The mesh.
    """
    mesh_parameters = spyro.meshing.MeshingParameters(
        input_mesh_dictionary={
            "dimension": 3,
            "mesh_type": "spyro_mesh",
            "length_z": LENGTH_Z,
            "length_x": LENGTH_X,
            "length_y": LENGTH_Y,
            "abc_pad_length": pad,
            "cells_per_wavelength": CPW,
            "source_frequency": FREQUENCY,
            "minimum_velocity": 3.0,
            "output_filename": str(tmp_path / "spyro_mesh_3d.msh"),
        }
    )
    mesh_parameters.grid_velocity_data = grid_velocity_data
    return spyro.meshing.AutomaticMesh(mesh_parameters).create_mesh()


def cell_vertices(mesh: fire.MeshGeometry) -> np.ndarray:
    """Vertex coordinates of each tetrahedron.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        A tetrahedral mesh with linear coordinates.

    Returns
    -------
    numpy.ndarray
        Coordinates of shape ``(cells, 4, 3)``.
    """
    coordinates = mesh.coordinates.dat.data_ro
    return coordinates[mesh.coordinates.cell_node_map().values]


def measure(integrand_measure: fire.Measure) -> float:
    """Volume or area of a measure.

    Parameters
    ----------
    integrand_measure : firedrake.Measure
        Measure, with its domain, to integrate 1 over.

    Returns
    -------
    float
        The integral of 1.
    """
    return fire.assemble(fire.Constant(1.0) * integrand_measure)


def test_no_cell_crosses_the_pml_interface(tmp_path) -> None:
    """Every PML plane is made of cell faces.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    """
    cells = cell_vertices(spyro_mesh_3d(tmp_path))

    planes = [(0, -LENGTH_Z), (1, 0.0), (1, LENGTH_X), (2, 0.0), (2, LENGTH_Y)]
    for axis, value in planes:
        distance = cells[..., axis] - value
        crossing = np.any(distance < -1e-9, axis=1) & np.any(distance > 1e-9, axis=1)
        assert not crossing.any(), f"cells cross the plane {axis=} at {value}"


def test_region_and_boundary_tags(tmp_path) -> None:
    """``dx(1)`` is the PML, ``dx(2)`` the domain, ``ds(1..6)`` the box faces.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    """
    mesh = spyro_mesh_3d(tmp_path)

    total_z, total_x, total_y = LENGTH_Z + PAD, LENGTH_X + 2 * PAD, LENGTH_Y + 2 * PAD
    domain = LENGTH_Z * LENGTH_X * LENGTH_Y
    assert np.isclose(measure(fire.dx(2, domain=mesh)), domain)
    assert np.isclose(
        measure(fire.dx(1, domain=mesh)), total_z * total_x * total_y - domain
    )

    areas = {
        1: total_x * total_y,
        2: total_x * total_y,
        3: total_z * total_y,
        4: total_z * total_y,
        5: total_z * total_x,
        6: total_z * total_x,
    }
    for boundary_id, area in areas.items():
        assert np.isclose(measure(fire.ds(boundary_id, domain=mesh)), area)

    points = mesh.coordinates.dat.data_ro
    assert np.allclose(points.min(axis=0), [-total_z, -PAD, -PAD])
    assert np.allclose(points.max(axis=0), [0.0, LENGTH_X + PAD, LENGTH_Y + PAD])


def test_mesh_without_pad(tmp_path) -> None:
    """Without a pad the mesh is the physical box, all in ``dx(2)``.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    """
    mesh = spyro_mesh_3d(tmp_path, pad=None)

    assert np.isclose(measure(fire.dx(2, domain=mesh)), LENGTH_Z * LENGTH_X * LENGTH_Y)
    assert np.isclose(measure(fire.ds(1, domain=mesh)), LENGTH_X * LENGTH_Y)


def test_grid_velocity_data_grade_the_mesh(tmp_path) -> None:
    """Cells are smaller in the slow layer, near ``v / (f * cpw)``.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    """
    n = 21
    z = np.linspace(-LENGTH_Z, 0.0, n)  # index 0 at the bottom
    vp = np.where(z < -0.5, 3.0, 1.5)[:, None, None] * np.ones((n, n, n))
    grid_velocity_data = {"vp_values": vp, "grid_spacing": LENGTH_Z / (n - 1)}

    cells = cell_vertices(
        spyro_mesh_3d(tmp_path, grid_velocity_data=grid_velocity_data)
    )

    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    mean_edge = np.mean(
        [np.linalg.norm(cells[:, a] - cells[:, b], axis=1) for a, b in edges], axis=0
    )
    centroids = cells.mean(axis=1)
    inside = np.all(
        (centroids > [-LENGTH_Z, 0.0, 0.0]) & (centroids < [0.0, LENGTH_X, LENGTH_Y]),
        axis=1,
    )
    slow = mean_edge[inside & (centroids[:, 0] > -0.4)].mean()
    fast = mean_edge[inside & (centroids[:, 0] < -0.6)].mean()
    target_slow = 1.5 / (FREQUENCY * CPW)
    assert 0.7 * target_slow < slow < 1.5 * target_slow
    assert slow < 0.8 * fast
