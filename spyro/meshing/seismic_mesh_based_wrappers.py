from typing import TYPE_CHECKING

import meshio
import numpy as np
from mpi4py import MPI
from .meshing_utils import check_seismicmesh
from ..mpi.spyro_mpi import SpyroEnsemble
from firedrake import Mesh as FireMeshReader
from firedrake import DistributedMeshOverlapType


try:
    import SeismicMesh
except ImportError:
    SeismicMesh = None

if TYPE_CHECKING:
    from firedrake.mesh import MeshGeometry

    from .meshing_functions import AutomaticMesh


@check_seismicmesh
def create_seismicmesh_2D_mesh_with_velocity_model(mesh_parameters):
    """
    Creates a 2D mesh with velocity-based refinement using SeismicMesh.

    Returns
    -------
    mesh : Firedrake Mesh
        The generated 2D mesh with velocity-based sizing.

    Notes
    -----
    This method uses the velocity model to determine the mesh element sizes,
    ensuring appropriate resolution for wave propagation. The sizing function
    is derived from the velocity model SEGY file. Only the ensemble rank 0
    performs the mesh generation, and the mesh is then distributed across
    all processes.
    """
    if mesh_parameters.comm.ensemble_comm.rank == 0:
        v_min = mesh_parameters.minimum_velocity
        frequency = mesh_parameters.source_frequency

        C = mesh_parameters.cpw

        length_z = mesh_parameters.length_z
        length_x = mesh_parameters.length_x
        domain_pad = mesh_parameters.abc_pad
        lbda_min = v_min / frequency

        bbox = (-length_z, 0.0, 0.0, length_x)
        domain = SeismicMesh.Rectangle(bbox)

        hmin = lbda_min / C
        mesh_parameters.comm.comm.barrier()

        ef = SeismicMesh.get_sizing_function_from_segy(
            mesh_parameters.velocity_model,
            bbox,
            hmin=hmin,
            wl=C,
            freq=frequency,
            grade=0.15,
            domain_pad=domain_pad,
            pad_style="edge",
            units='km/s',
            comm=mesh_parameters.comm.comm,
        )
        mesh_parameters.comm.comm.barrier()

        # Creating rectangular mesh
        points, cells = SeismicMesh.generate_mesh(
            domain=domain,
            edge_length=ef,
            verbose=0,
            mesh_improvement=False,
            comm=mesh_parameters.comm.comm,
        )
        mesh_parameters.comm.comm.barrier()

        print('entering spatial rank 0 after mesh generation')
        if mesh_parameters.comm.comm.rank == 0:
            meshio.write_points_cells(
                "automatic_mesh.msh",
                points,
                [("triangle", cells)],
                file_format="gmsh22",
                binary=False
            )

            meshio.write_points_cells(
                "automatic_mesh.vtk",
                points,
                [("triangle", cells)],
                file_format="vtk"
            )

    mesh_parameters.comm.comm.barrier()
    mesh = FireMeshReader(
        'automatic_mesh.msh',
        distribution_parameters={
            "overlap_type": (DistributedMeshOverlapType.NONE, 0)
        },
        comm=mesh_parameters.comm.comm,
    )

    return mesh


def create_seismicmesh_2D_mesh_homogeneous(mesh_parameters):
    """
    Creates a 2D mesh based on SeismicMesh meshing utilities, with homogeneous velocity model.

    Returns
    -------
    mesh : `Firedrake.Mesh`
        The generated 2D mesh with uniform element sizes.

    Notes
    -----
    This method creates a rectangular mesh with uniform element sizing.
    The edge length is either user-specified or calculated based on the
    minimum velocity, source frequency, and cells per wavelength.
    Boundary entities with low quality are removed to improve mesh quality.
    Only ensemble rank 0 generates the mesh, in parallel over its spatial
    communicator, and every ensemble member reads the written file. Without
    an initialized ensemble, the mesh is built serially on ``COMM_WORLD``.
    """
    length_z = mesh_parameters.length_z
    length_x = mesh_parameters.length_x
    pad = mesh_parameters.abc_pad

    if pad is not None:
        real_lz = length_z + pad
        real_lx = length_x + 2 * pad
    else:
        real_lz = length_z
        real_lx = length_x
        pad = 0.0

    edge_length = mesh_parameters.edge_length
    if edge_length is None:
        edge_length = mesh_parameters.minimum_velocity / (mesh_parameters.source_frequency * mesh_parameters.cpw)

    bbox = (-real_lz, 0.0, -pad, real_lx - pad)
    rectangle = SeismicMesh.Rectangle(bbox)

    if SpyroEnsemble.ensemble is None:
        if MPI.COMM_WORLD.rank == 0:
            _generate_and_write_homogeneous_mesh(
                rectangle, edge_length,
                mesh_parameters.output_file_name,
                comm=MPI.COMM_SELF,
            )
        MPI.COMM_WORLD.barrier()
        return FireMeshReader(mesh_parameters.output_file_name)

    spatial_comm = SpyroEnsemble.ensemble.comm
    if SpyroEnsemble.get_ensemble_rank() == 0:
        # Every ensemble member reads the same file, so only ensemble rank 0
        # generates it, in parallel over its spatial communicator.
        _generate_and_write_homogeneous_mesh(
            rectangle, edge_length, mesh_parameters.output_file_name,
            comm=spatial_comm,
        )
    SpyroEnsemble.ensemble.ensemble_comm.barrier()
    SpyroEnsemble.barrier()
    return FireMeshReader(mesh_parameters.output_file_name, comm=spatial_comm)


def _generate_and_write_homogeneous_mesh(
    rectangle: "SeismicMesh.Rectangle",
    edge_length: float,
    output_file_name: str,
    comm: MPI.Comm | None = None,
) -> None:
    """Generate a uniform SeismicMesh triangle mesh and write it to disk.

    Parameters
    ----------
    rectangle : SeismicMesh.Rectangle
        Domain to mesh.
    edge_length : float
        Uniform target edge length.
    output_file_name : str
        Name of the gmsh file to write. A ``.vtk`` copy is written next to it.
    comm : mpi4py.MPI.Comm, optional
        Communicator SeismicMesh generates the mesh over. SeismicMesh gathers
        the mesh onto its rank 0, which alone writes the files. The default,
        None, is SeismicMesh's own default, ``MPI.COMM_WORLD``.

    Returns
    -------
    None
    """
    points, cells = SeismicMesh.generate_mesh(
        domain=rectangle,
        edge_length=edge_length,
        verbose=0,
        comm=comm,
    )
    if comm is not None and comm.rank != 0:
        return

    points, cells = SeismicMesh.geometry.delete_boundary_entities(
        points, cells, min_qual=0.6
    )

    meshio.write_points_cells(
        output_file_name,
        points,
        [("triangle", cells)],
        file_format="gmsh22",
        binary=False,
    )
    meshio.write_points_cells(
        output_file_name + ".vtk",
        points,
        [("triangle", cells)],
        file_format="vtk",
    )


@check_seismicmesh
def create_seismicmesh_3D_mesh(automatic_mesh: "AutomaticMesh") -> "MeshGeometry":
    """Create a 3D tetrahedral mesh with SeismicMesh, graded by a velocity model.

    Parameters
    ----------
    automatic_mesh : AutomaticMesh
        The automatic mesh object; it gives the lengths, the pad, the cells per
        wavelength, the source frequency, the minimum velocity or edge length, the
        output file name and the meshing parameters.

    Returns
    -------
    firedrake.MeshGeometry
        The mesh of the box ``[-(length_z + pad), 0] x [-pad, length_x + pad] x
        [-pad, length_y + pad]``.

    Raises
    ------
    NotImplementedError
        If a SEG-Y velocity model file is given instead of gridded velocity data.
    ValueError
        If the gridded velocity data are not three-dimensional.

    Notes
    -----
    With ``mesh_parameters.grid_velocity_data``, the target edge length is
    ``vp / (source_frequency * cells_per_wavelength)``, evaluated on the grid
    (index 0 at ``z = -length_z``) and edge-extended into the pad, with a
    gradation of 0.15 as in the 2D SeismicMesh mesh. Otherwise the edge length is
    ``edge_length``, or ``minimum_velocity / (source_frequency *
    cells_per_wavelength)`` if that is not set. The mesh is generated and its
    slivers are removed on a single rank (rank 0 of the first ensemble member);
    every rank then reads the written file. SeismicMesh leaves the boundary
    vertices slightly off the faces of the box; they are moved onto them.
    """
    mesh_parameters = automatic_mesh.mesh_parameters
    grid_velocity_data = mesh_parameters.grid_velocity_data
    if grid_velocity_data is None and automatic_mesh.velocity_model is not None:
        raise NotImplementedError(
            "3D SeismicMesh meshes are graded by grid_velocity_data, not by a "
            "velocity model file."
        )

    length_z = automatic_mesh.length_z
    length_x = automatic_mesh.length_x
    length_y = automatic_mesh.length_y
    pad = automatic_mesh.abc_pad if automatic_mesh.abc_pad is not None else 0.0
    padded_bbox = (
        -(length_z + pad),
        0.0,
        -pad,
        length_x + pad,
        -pad,
        length_y + pad,
    )

    if SpyroEnsemble.ensemble is None:
        comm = MPI.COMM_WORLD
        generates = comm.rank == 0
    else:
        comm = SpyroEnsemble.ensemble.comm
        generates = SpyroEnsemble.get_ensemble_rank() == 0 and comm.rank == 0

    if generates:
        cube = SeismicMesh.Cube(padded_bbox)
        if grid_velocity_data is None:
            edge_length = automatic_mesh.edge_length
            if edge_length is None:
                edge_length = automatic_mesh.minimum_velocity / (
                    automatic_mesh.source_frequency * automatic_mesh.cpw
                )
        else:
            edge_length = _velocity_graded_3D_sizing(
                grid_velocity_data,
                (-length_z, 0.0, 0.0, length_x, 0.0, length_y),
                pad,
                automatic_mesh.cpw,
                automatic_mesh.source_frequency,
            )
        _generate_and_write_3D_mesh(
            cube, edge_length, padded_bbox, automatic_mesh.output_file_name
        )

    if SpyroEnsemble.ensemble is None:
        comm.barrier()
        return FireMeshReader(automatic_mesh.output_file_name)
    SpyroEnsemble.ensemble.ensemble_comm.barrier()
    SpyroEnsemble.barrier()
    return FireMeshReader(automatic_mesh.output_file_name, comm=comm)


def _velocity_graded_3D_sizing(
    grid_velocity_data: dict,
    bbox: tuple,
    pad: float,
    cpw: float,
    frequency: float,
) -> "SeismicMesh.SizeFunction":
    """Build the SeismicMesh size function of a 3D gridded velocity model.

    Parameters
    ----------
    grid_velocity_data : dict
        Gridded velocity data; ``vp_values`` has shape ``(nz, nx, ny)``, with
        index 0 at the bottom of the domain.
    bbox : tuple
        Domain without the pad, ``(z_min, z_max, x_min, x_max, y_min, y_max)``.
    pad : float
        Width of the pad added on the -z, -x, +x, -y and +y sides.
    cpw : float
        Cells per wavelength.
    frequency : float
        Source frequency.

    Returns
    -------
    SeismicMesh.SizeFunction
        Target edge length ``vp / (frequency * cpw)`` over the padded domain.

    Raises
    ------
    ValueError
        If ``vp_values`` is not three-dimensional.

    Notes
    -----
    SeismicMesh converts velocities only for ``units`` ``"km-s"`` and ``"ft-s"``;
    with its default the velocities and lengths are used as given, in km/s and km.
    """
    vp = np.asarray(grid_velocity_data["vp_values"], dtype=float)
    if vp.ndim != 3:
        raise ValueError(
            f"3D SeismicMesh meshes need 3D vp_values, got {vp.ndim} dimensions."
        )
    nz, nx, ny = vp.shape
    return SeismicMesh.get_sizing_function_from_segy(
        "",
        bbox,
        comm=MPI.COMM_SELF,
        velocity_data=vp,
        nz=nz,
        nx=nx,
        ny=ny,
        hmin=float(vp.min()) / (frequency * cpw),
        wl=cpw,
        freq=frequency,
        grade=0.15,
        domain_pad=pad,
        pad_style="edge",
    )


def _generate_and_write_3D_mesh(
    cube: "SeismicMesh.Cube",
    edge_length: "float | SeismicMesh.SizeFunction",
    bbox: tuple,
    output_file_name: str,
) -> None:
    """Generate a SeismicMesh tetrahedral mesh on one rank and write it to disk.

    Parameters
    ----------
    cube : SeismicMesh.Cube
        Domain to mesh.
    edge_length : float or SeismicMesh.SizeFunction
        Uniform or variable target edge length.
    bbox : tuple
        Bounds of ``cube``, ``(z_min, z_max, x_min, x_max, y_min, y_max)``. The
        boundary vertices are moved onto its faces.
    output_file_name : str
        Name of the gmsh file to write. A ``.vtk`` copy is written next to it.

    Returns
    -------
    None
    """
    points, cells = SeismicMesh.generate_mesh(
        domain=cube, edge_length=edge_length, verbose=0, comm=MPI.COMM_SELF
    )
    points, cells = SeismicMesh.sliver_removal(
        points=points,
        domain=cube,
        edge_length=edge_length,
        verbose=0,
        comm=MPI.COMM_SELF,
    )
    points = _snap_boundary_to_box(points, cells, bbox)
    meshio.write_points_cells(
        output_file_name,
        points,
        [("tetra", cells)],
        file_format="gmsh22",
        binary=False,
    )
    meshio.write_points_cells(
        output_file_name + ".vtk",
        points,
        [("tetra", cells)],
        file_format="vtk",
    )


def _snap_boundary_to_box(
    points: np.ndarray, cells: np.ndarray, bbox: tuple
) -> np.ndarray:
    """Move the boundary vertices of a tetrahedral mesh of a box onto its faces.

    Parameters
    ----------
    points : numpy.ndarray
        Vertex coordinates, of shape ``(vertices, 3)``.
    cells : numpy.ndarray
        Vertex indices of each tetrahedron, of shape ``(cells, 4)``.
    bbox : tuple
        Bounds of the box, ``(z_min, z_max, x_min, x_max, y_min, y_max)``.

    Returns
    -------
    numpy.ndarray
        The vertex coordinates with the boundary vertices on the faces of the box.

    Notes
    -----
    Each boundary facet (a triangle of only one tetrahedron) belongs to the face of
    the box nearest to its centroid, and that coordinate of its three vertices is
    set to the face's. Vertices on an edge or a corner of the box get two or three
    coordinates set.
    """
    triangles = np.sort(
        cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1
    )
    unique, counts = np.unique(triangles, axis=0, return_counts=True)
    boundary = unique[counts == 1]

    bounds = np.asarray(bbox, dtype=float)
    centroids = points[boundary].mean(axis=1)
    distances = np.abs(np.repeat(centroids, 2, axis=1) - bounds)
    face = np.argmin(distances, axis=1)  # index into bbox: 2 * axis + (0 min, 1 max)

    snapped = points.copy()
    for vertex in range(3):
        snapped[boundary[:, vertex], face // 2] = bounds[face]
    return snapped
