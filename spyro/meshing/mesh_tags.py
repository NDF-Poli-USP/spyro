"""Cell tags of spyro meshes.

The PML solver integrates the stiffness of the absorbing layer (PML) of 3D KMV meshes
with the mass rule, and finds these cells by their tags: ``dx(PML_CELL_TAG)`` and
``dx(DOMAIN_CELL_TAG)``; see
:func:`~spyro.solvers.acoustic_solver_construction_with_pml.stiffness_form`. The 3D
``spyro_mesh`` meshes are tagged by gmsh; :func:`tag_pml_cells` tags any other mesh by
the position of its cells.
"""

from typing import TYPE_CHECKING

import firedrake as fire
import numpy as np
from firedrake.cython import dmcommon
from pyadjoint import stop_annotating
from ufl import tetrahedron

if TYPE_CHECKING:
    from .meshing_parameters import MeshingParameters

# Cell tags of spyro meshes: 1 is water, where the gradient is not integrated, 2 the
# physical domain without water, where it is, and 3 the pad (absorbing layer).
DOMAIN_CELL_TAG = 2
PML_CELL_TAG = 3


def tag_pml_cells(
    mesh: fire.MeshGeometry,
    length_z: float,
    length_x: float,
    length_y: float | None = None,
) -> fire.MeshGeometry:
    """Tag the cells of a mesh as absorbing layer (PML) or physical domain.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        Mesh of the physical domain and its absorbing layer, not extruded.
    length_z : float
        Length of the physical domain, ``-length_z <= z <= 0``.
    length_x : float
        Length of the physical domain, ``0 <= x <= length_x``.
    length_y : float or None, optional
        Length of the physical domain, ``0 <= y <= length_y``; ``None`` (default) in
        2D.

    Returns
    -------
    firedrake.MeshGeometry
        A new mesh with the cells tagged ``PML_CELL_TAG`` or ``DOMAIN_CELL_TAG`` and
        the boundary tags of ``mesh``, or ``mesh`` itself if it already has these cell
        tags.

    Raises
    ------
    ValueError
        If the cells of ``mesh`` have other tags, which would be lost.

    Notes
    -----
    A cell with any vertex outside the physical domain is in the PML, so every cell
    with damping is tagged PML, also if it crosses the interface. Tag the mesh before
    defining functions on it: a function on ``mesh`` is not a function on the new mesh.
    """
    lengths = (length_z, length_x, length_y)
    if _cell_tags(mesh):
        if has_pml_cell_tags(mesh, *lengths):
            return mesh
        raise ValueError(
            f"The mesh has cell tags other than {PML_CELL_TAG} for the cells of the "
            f"PML and {DOMAIN_CELL_TAG} for those of the physical domain. Remove "
            "them, or tag the cells this way."
        )
    with stop_annotating():
        # Both indicators are DG0: one value per cell.
        pml = _pml_indicator(mesh, *lengths)
        domain = fire.Function(pml.function_space()).interpolate(1.0 - pml)
        return fire.RelabeledMesh(mesh, [pml, domain], [PML_CELL_TAG, DOMAIN_CELL_TAG])


def tag_automatic_mesh(
    mesh: fire.MeshGeometry, mesh_parameters: "MeshingParameters"
) -> fire.MeshGeometry:
    """Tag a mesh that spyro has just created or read, if it has a pad and no tags.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        The mesh, on which no function is defined yet.
    mesh_parameters : MeshingParameters
        Meshing parameters. Used: the lengths and ``abc_pad_length``.

    Returns
    -------
    firedrake.MeshGeometry
        The mesh of :func:`tag_pml_cells` for untagged tetrahedra with an absorbing
        layer; otherwise ``mesh``.

    Notes
    -----
    Without a pad nothing is built on the mesh. The pad can be a PML or another
    absorbing layer, such as that of the HABC. A mesh with other cell tags is returned
    as it is, because only the PML solver needs these tags; it checks them with
    :func:`has_pml_cell_tags`.
    """
    if not mesh_parameters.abc_pad_length:
        return mesh
    lengths = (
        mesh_parameters.length_z,
        mesh_parameters.length_x,
        mesh_parameters.length_y,
    )
    if None in lengths or mesh.ufl_cell() != tetrahedron or _cell_tags(mesh):
        return mesh
    return tag_pml_cells(mesh, *lengths)


def has_pml_cell_tags(
    mesh: fire.MeshGeometry,
    length_z: float,
    length_x: float,
    length_y: float | None = None,
) -> bool:
    """Return whether the cell tags mark the PML and the physical domain.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        Mesh of the physical domain and its absorbing layer.
    length_z : float
        Length of the physical domain, ``-length_z <= z <= 0``.
    length_x : float
        Length of the physical domain, ``0 <= x <= length_x``.
    length_y : float or None, optional
        Length of the physical domain, ``0 <= y <= length_y``; ``None`` (default) in
        2D.

    Returns
    -------
    bool
        `True` if the cells with a vertex outside the physical domain are exactly
        those tagged ``PML_CELL_TAG`` and the others are tagged ``DOMAIN_CELL_TAG``.
    """
    if not {PML_CELL_TAG, DOMAIN_CELL_TAG} <= _cell_tags(mesh):
        return False
    with stop_annotating():
        pml = _pml_indicator(mesh, length_z, length_x, length_y)
        volume = fire.assemble(fire.Constant(1.0) * fire.dx(domain=mesh))
        matching = fire.assemble(
            pml * fire.dx(PML_CELL_TAG) + (1.0 - pml) * fire.dx(DOMAIN_CELL_TAG)
        )
    return bool(np.isclose(matching, volume, rtol=1e-10, atol=0.0))


def _cell_tags(mesh: fire.MeshGeometry) -> set[int]:
    """Collect the nonzero cell tags of the mesh from all ranks.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        The mesh.

    Returns
    -------
    set of int
        The tags. Empty for mesh files without physical groups, whose cells have no
        tag or the tag 0.
    """
    dm = mesh.topology_dm
    tags = set()
    if dm.hasLabel(dmcommon.CELL_SETS_LABEL):
        tags.update(dm.getLabelIdIS(dmcommon.CELL_SETS_LABEL).indices.tolist())
    return set().union(*mesh.comm.allgather(tags)) - {0}


def _pml_indicator(
    mesh: fire.MeshGeometry,
    length_z: float,
    length_x: float,
    length_y: float | None,
) -> fire.Function:
    """Mark the cells with a vertex outside the physical domain.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        The mesh, with coordinates ``z, x`` or ``z, x, y``.
    length_z : float
        Length of the physical domain in z.
    length_x : float
        Length of the physical domain in x.
    length_y : float or None
        Length of the physical domain in y; ``None`` in 2D.

    Returns
    -------
    firedrake.Function
        Piecewise constant function, 1 in the marked cells and 0 in the others.
    """
    lower = np.array([-length_z, 0.0] + ([] if length_y is None else [0.0]))
    upper = np.array([0.0, length_x] + ([] if length_y is None else [length_y]))
    tolerance = 1e-6 * max(upper.max(), length_z)

    coordinates = mesh.coordinates
    vertices = coordinates.dat.data_ro_with_halos[
        coordinates.cell_node_map().values_with_halo
    ]
    outside = (vertices < lower - tolerance) | (vertices > upper + tolerance)

    indicator = fire.Function(fire.FunctionSpace(mesh, "DG", 0))
    cells = indicator.cell_node_map().values_with_halo[:, 0]
    indicator.dat.data_with_halos[cells] = outside.any(axis=(1, 2))
    return indicator
