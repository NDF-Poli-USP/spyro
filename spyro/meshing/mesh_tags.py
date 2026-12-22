"""Cell tags of spyro meshes.

The 3D ``spyro_mesh`` meshes (see
:func:`~spyro.meshing.gmsh_based_methods.build_3d_box_with_pml_groups`) tag each cell
as absorbing layer or physical domain, for ``dx(PML_CELL_TAG)`` and
``dx(DOMAIN_CELL_TAG)``. The PML solver integrates the stiffness of the PML cells with
the mass rule; see
:func:`~spyro.solvers.acoustic_solver_construction_with_pml.stiffness_form`.
"""

# Cells of the absorbing layer (PML).
PML_CELL_TAG = 1
# Cells of the physical domain.
DOMAIN_CELL_TAG = 2
