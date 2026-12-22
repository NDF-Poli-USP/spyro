"""PML and physical domain cell tags of 3D meshes without gmsh volume tags."""

import firedrake as fire
import numpy as np
import pytest
from pyadjoint import Tape, continue_annotation, pause_annotation, set_working_tape

import spyro
from spyro.meshing import mesh_tags
from spyro.meshing.mesh_tags import (
    _cell_tags,
    DOMAIN_CELL_TAG,
    has_pml_cell_tags,
    PML_CELL_TAG,
    tag_pml_cells,
)

try:
    import SeismicMesh
except ImportError:
    SeismicMesh = None

LENGTH = 0.6
PAD = 0.2
LENGTHS = (LENGTH, LENGTH, LENGTH)


def padded_box(cells_z: int) -> fire.MeshGeometry:
    """Create an untagged tetrahedral mesh of the padded cube.

    Parameters
    ----------
    cells_z : int
        Cells in z; the interface is on cell faces for multiples of 4.

    Returns
    -------
    firedrake.MeshGeometry
        Mesh of ``[-(LENGTH + PAD), 0] x [-PAD, LENGTH + PAD]**2``.
    """
    depth, width = LENGTH + PAD, LENGTH + 2 * PAD
    cells = round(cells_z * width / depth)
    mesh = fire.BoxMesh(cells_z, cells, cells, depth, width, width)
    mesh.coordinates.dat.data[:] -= np.array([depth, PAD, PAD])
    return mesh


def automatic_mesh(
    tmp_path, mesh_type: str, pad: float | None = PAD
) -> fire.MeshGeometry:
    """Create an automatic mesh of the cube.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    mesh_type : str
        ``"firedrake_mesh"`` or ``"SeismicMesh"``.
    pad : float or None, optional
        Width of the absorbing layer; ``None`` for no layer. Default is ``PAD``.

    Returns
    -------
    firedrake.MeshGeometry
        The mesh.
    """
    return spyro.meshing.AutomaticMesh(
        spyro.meshing.MeshingParameters(
            input_mesh_dictionary={
                "dimension": 3,
                "mesh_type": mesh_type,
                "length_z": LENGTH,
                "length_x": LENGTH,
                "length_y": LENGTH,
                "abc_pad_length": pad,
                "edge_length": 0.2,
                "output_filename": str(tmp_path / "cube.msh"),
            }
        )
    ).create_mesh()


def cell_volume(mesh: fire.MeshGeometry, tag: int) -> float:
    """Volume of the cells with a tag.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        The mesh.
    tag : int
        Cell tag.

    Returns
    -------
    float
        The volume; 0 if no cell has the tag.
    """
    return fire.assemble(fire.Constant(1.0) * fire.dx(tag, domain=mesh))


def boundary_areas(mesh: fire.MeshGeometry) -> list[float]:
    """Area of each of the six tagged faces of a box.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        The mesh.

    Returns
    -------
    list of float
        The areas for ``ds(1)`` to ``ds(6)``.
    """
    one = fire.Constant(1.0)
    return [fire.assemble(one * fire.ds(i, domain=mesh)) for i in range(1, 7)]


def test_tags_on_a_mesh_aligned_with_the_interface() -> None:
    """The tagged volumes are those of the domain and the PML; ``ds`` tags are kept."""
    mesh = padded_box(4)

    tagged = tag_pml_cells(mesh, *LENGTHS)

    assert not has_pml_cell_tags(mesh, *LENGTHS)
    assert has_pml_cell_tags(tagged, *LENGTHS)
    assert np.isclose(cell_volume(tagged, DOMAIN_CELL_TAG), LENGTH**3)
    assert np.isclose(cell_volume(tagged, PML_CELL_TAG), 0.8 - LENGTH**3)
    assert np.allclose(boundary_areas(tagged), boundary_areas(mesh))


def test_cells_crossing_the_interface_are_pml() -> None:
    """No cell tagged as physical domain has a vertex in the PML."""
    tagged = tag_pml_cells(padded_box(7), *LENGTHS)

    z, x, y = fire.SpatialCoordinate(tagged)
    beyond = fire.max_value(-LENGTH - z, 0.0)
    for coordinate in (x, y):
        beyond += fire.max_value(-coordinate, 0.0)
        beyond += fire.max_value(coordinate - LENGTH, 0.0)
    beyond = fire.Function(fire.FunctionSpace(tagged, "CG", 1)).interpolate(beyond)
    assert fire.assemble(beyond * fire.dx(DOMAIN_CELL_TAG)) < 1e-12
    assert 0.0 < cell_volume(tagged, DOMAIN_CELL_TAG) < LENGTH**3
    total = sum(cell_volume(tagged, tag) for tag in (PML_CELL_TAG, DOMAIN_CELL_TAG))
    assert np.isclose(total, 0.8)


@pytest.mark.parametrize(
    "mesh_type",
    [
        "firedrake_mesh",
        pytest.param(
            "SeismicMesh",
            marks=pytest.mark.skipif(
                SeismicMesh is None, reason="SeismicMesh is not installed"
            ),
        ),
    ],
)
def test_automatic_meshes_are_tagged(tmp_path, monkeypatch, mesh_type: str) -> None:
    """A 3D automatic mesh is tagged if, and only if, it has an absorbing layer."""
    tagged = automatic_mesh(tmp_path, mesh_type)
    # Without a pad no cell indicator, and so no function space, may be built.
    monkeypatch.setattr(mesh_tags, "_pml_indicator", None)
    monkeypatch.setattr(mesh_tags, "_cell_tags", None)
    without_pad = automatic_mesh(tmp_path, mesh_type, pad=None)

    monkeypatch.undo()

    assert has_pml_cell_tags(tagged, *LENGTHS)
    assert not _cell_tags(without_pad)


@pytest.mark.skipif(SeismicMesh is None, reason="SeismicMesh is not installed")
def test_mesh_file_is_tagged(tmp_path) -> None:
    """A mesh file without cell tags is tagged when the wave reads it."""
    automatic_mesh(tmp_path, "SeismicMesh")
    dictionary = {
        "options": {
            "cell_type": "T",
            "variant": "lumped",
            "degree": 3,
            "dimension": 3,
        },
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": LENGTH,
            "length_x": LENGTH,
            "length_y": LENGTH,
            "mesh_file": str(tmp_path / "cube.msh"),
            "mesh_type": "file",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.15, 0.3, 0.3)],
            "frequency": 5.0,
            "receiver_locations": [(-0.1, 0.35, 0.3)],
        },
        "time_axis": {"initial_time": 0.0, "final_time": 0.01, "dt": 0.001},
        "absorving_boundary_conditions": {
            "status": True,
            "abc_type": "PML",
            "exponent": 2,
            "cmax": 4.5,
            "R": 1e-6,
            "pad_length": PAD,
        },
    }

    wave = spyro.AcousticWave(dictionary=dictionary)

    assert has_pml_cell_tags(wave.mesh, *LENGTHS)


def test_existing_tags_are_never_overwritten() -> None:
    """Right tags are kept with the same mesh object; other tags raise."""
    mesh = padded_box(4)
    tagged = tag_pml_cells(mesh, *LENGTHS)
    everywhere = fire.Function(fire.FunctionSpace(mesh, "DG", 0)).assign(1.0)
    one_group = fire.RelabeledMesh(mesh, [everywhere], [PML_CELL_TAG])

    assert tag_pml_cells(tagged, *LENGTHS) is tagged
    assert not has_pml_cell_tags(one_group, *LENGTHS)
    with pytest.raises(ValueError, match="other than"):
        tag_pml_cells(one_group, *LENGTHS)


def test_tagging_leaves_the_adjoint_tape_empty() -> None:
    """Tagging and checking the tags record nothing on the adjoint tape."""
    mesh = padded_box(4)
    tape = Tape()
    set_working_tape(tape)
    continue_annotation()
    try:
        assert has_pml_cell_tags(tag_pml_cells(mesh, *LENGTHS), *LENGTHS)
        assert not tape.get_blocks()
    finally:
        pause_annotation()
        set_working_tape(Tape())
