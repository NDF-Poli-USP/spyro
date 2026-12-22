"""Quadrature of the acoustic PML on 3D KMV tetrahedra.

The PML cells integrate every term with the mass rule of the KMV element; only the
physical domain keeps the stiffness rule. Which cells are PML comes from the volume
tags of the ``spyro_mesh`` meshes.
"""

import firedrake as fire
import numpy as np
import pytest

import spyro
from spyro.meshing.gmsh_based_methods import gmsh
from spyro.solvers.acoustic_solver_construction_with_pml import uses_split_quadrature

LENGTH = 0.6
PAD = 0.2
FREQUENCY = 5.0


def layered_pml_wave(
    variant: str, final_time: float, dt: float = 0.00066, pad: float = PAD
) -> spyro.AcousticWave:
    """Create the wave of a layered cube with a PML, before its mesh is set.

    Parameters
    ----------
    variant : str
        Element variant: ``"lumped"`` for KMV, ``"equispaced"`` for CG.
    final_time : float
        Final time of the run in seconds.
    dt : float, optional
        Time step in seconds. Default is 0.66 ms, stable for the meshes of
        :func:`spyro_mesh_cube` with up to 3 cells per wavelength.
    pad : float, optional
        Width of the absorbing layer in km. Default is ``PAD``.

    Returns
    -------
    spyro.AcousticWave
        The wave, without mesh.
    """
    dictionary = {
        "options": {
            "cell_type": "T",
            "variant": variant,
            "degree": 3,
            "dimension": 3,
        },
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": LENGTH,
            "length_x": LENGTH,
            "length_y": LENGTH,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.15, 0.3, 0.3)],
            "frequency": FREQUENCY,
            "delay": 0.3,
            "delay_type": "time",
            "receiver_locations": [(-0.1, 0.35, 0.3)],
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": final_time,
            "dt": dt,
            "amplitude": 1.0,
            "output_frequency": 100,
            "gradient_sampling_frequency": 100,
        },
        "absorving_boundary_conditions": {
            "status": True,
            "abc_type": "PML",
            "exponent": 2,
            "cmax": 4.5,
            "R": 1e-6,
            "pad_length": pad,
        },
        "visualization": {
            "forward_output": False,
            "fwi_velocity_model_output": False,
            "gradient_output": False,
        },
    }
    return spyro.AcousticWave(dictionary=dictionary)


def spyro_mesh_cube(tmp_path, cells_per_wavelength: float) -> fire.MeshGeometry:
    """Create the ``spyro_mesh`` mesh of the cube, graded by the layered velocity.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    cells_per_wavelength : float
        Cells per wavelength of the mesh.

    Returns
    -------
    firedrake.MeshGeometry
        The mesh, with its cells tagged as PML or physical domain.
    """
    n = 61
    z = np.linspace(-LENGTH, 0.0, n)
    vp = np.where(z < -LENGTH / 2, 3.0, 1.5)[:, None, None] * np.ones((n, n, n))
    mesh_parameters = spyro.meshing.MeshingParameters(
        input_mesh_dictionary={
            "dimension": 3,
            "mesh_type": "spyro_mesh",
            "length_z": LENGTH,
            "length_x": LENGTH,
            "length_y": LENGTH,
            "abc_pad_length": PAD,
            "cells_per_wavelength": cells_per_wavelength,
            "source_frequency": FREQUENCY,
            "minimum_velocity": 1.5,
            "output_filename": str(tmp_path / "layered_cube.msh"),
        }
    )
    mesh_parameters.grid_velocity_data = {
        "vp_values": vp,
        "grid_spacing": LENGTH / (n - 1),
    }
    return spyro.meshing.AutomaticMesh(mesh_parameters).create_mesh()


def set_layered_velocity(wave: spyro.AcousticWave) -> None:
    """Set 1.5 km/s above ``z = -LENGTH / 2`` and 3 km/s below.

    Parameters
    ----------
    wave : spyro.AcousticWave
        The wave, with its mesh set.
    """
    z = fire.SpatialCoordinate(wave.mesh)[0]
    wave.set_initial_velocity_model(
        conditional=fire.conditional(z < -LENGTH / 2, 3.0, 1.5)
    )


def test_untagged_user_mesh_raises() -> None:
    """A 3D KMV PML on a user mesh without PML and domain tags raises a ValueError.

    On such a mesh ``dx(tag)`` is zero, so the stiffness of the split quadrature
    would silently vanish. The mesh of ``tag_pml_cells`` is accepted.
    """
    depth, width = LENGTH + PAD, LENGTH + 2 * PAD
    mesh = fire.BoxMesh(4, 5, 5, depth, width, width)
    mesh.coordinates.dat.data[:] -= np.array([depth, PAD, PAD])
    wave = layered_pml_wave("lumped", final_time=0.01)
    wave.set_mesh(user_mesh=mesh)
    set_layered_velocity(wave)

    with pytest.raises(ValueError, match="tag_pml_cells"):
        wave.forward_solve()

    tagged = spyro.meshing.tag_pml_cells(mesh, LENGTH, LENGTH, LENGTH)
    wave = layered_pml_wave("lumped", final_time=0.01)
    wave.set_mesh(user_mesh=tagged)
    set_layered_velocity(wave)
    wave.forward_solve()


def test_cg_tetrahedra_do_not_split() -> None:
    """With CG tetrahedra the mass and stiffness rules coincide: no tags needed."""
    wave = layered_pml_wave("equispaced", final_time=0.01)
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.25})
    set_layered_velocity(wave)

    assert not uses_split_quadrature(wave)


@pytest.mark.skipif(gmsh is None, reason="gmsh is not installed")
def test_kmv3_pml_decays(tmp_path) -> None:
    """The 3D KMV3 PML decays after the wave has left the domain.

    With the stiffness rule in the PML cells, this run grows exponentially and
    exceeds the norm check of the time loop before 0.9 s. With the mass rule in the
    PML cells, the field peaks at about 9e-2 near 0.5 s and is below 1.7e-2
    by 1.2 s.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the mesh file.
    """
    wave = layered_pml_wave("lumped", final_time=1.2)
    wave.set_mesh(user_mesh=spyro_mesh_cube(tmp_path, cells_per_wavelength=2.0))
    set_layered_velocity(wave)
    assert uses_split_quadrature(wave)

    wave.forward_solve()

    assert fire.norm(wave.get_function()) < 3e-2


def test_kmv3_pml_decays_on_a_mesh_tagged_by_spyro() -> None:
    """The 3D KMV3 PML decays on a ``firedrake_mesh`` whose cells cross the PML.

    With the stiffness rule in the PML cells, this run exceeds the norm check of the
    time loop before 1.5 s; with the mass rule, the field decays to about 1.3e-2. The
    layer is more than two cells thick: on layers of about one cell the PML grows
    slowly with any quadrature.
    """
    wave = layered_pml_wave("lumped", final_time=1.5, dt=0.0008, pad=0.4)
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.17})
    set_layered_velocity(wave)
    assert uses_split_quadrature(wave)

    wave.forward_solve()

    assert fire.norm(wave.get_function()) < 3e-2
