"""PML and physical domain cell tags of a distributed mesh.

Run with ``mpiexec -n 2 pytest tests/parallel/test_mesh_tags_parallel.py``.
"""

import firedrake as fire
import numpy as np
import pytest

from spyro.meshing.mesh_tags import (
    DOMAIN_CELL_TAG,
    has_pml_cell_tags,
    PML_CELL_TAG,
    tag_pml_cells,
)


@pytest.mark.parallel(2)
def test_tags_of_a_distributed_mesh() -> None:
    """The tagged volumes are those of the domain and the PML over all ranks."""
    length, pad = 0.6, 0.2
    depth, width = length + pad, length + 2 * pad
    mesh = fire.BoxMesh(4, 5, 5, depth, width, width)
    mesh.coordinates.dat.data[:] -= np.array([depth, pad, pad])
    lengths = (length, length, length)

    tagged = tag_pml_cells(mesh, *lengths)

    one = fire.Constant(1.0)
    domain = fire.assemble(one * fire.dx(DOMAIN_CELL_TAG, domain=tagged))
    pml = fire.assemble(one * fire.dx(PML_CELL_TAG, domain=tagged))
    assert np.isclose(domain, length**3)
    assert np.isclose(pml, depth * width**2 - length**3)
    assert has_pml_cell_tags(tagged, *lengths)
    assert not has_pml_cell_tags(mesh, *lengths)
    assert tag_pml_cells(tagged, *lengths) is tagged
