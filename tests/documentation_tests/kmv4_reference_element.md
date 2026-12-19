# Complete documentation of `test_kmv4_triangle_reference_element`

Source: [`tests/on_one_core/test_kmv4_triangle_element.py`](../on_one_core/test_kmv4_triangle_element.py) (function `test_kmv4_triangle_reference_element`, line 239).

This is the complete, unabridged docstring. The test file keeps a reduced version that points here.

```text
Check the degree 4 KMV triangle on the reference element.

Builds the element and its "KMV" quadrature with FIAT and FInAT only, and
the mass and stiffness matrices with that quadrature. Checks the
properties of any correct degree 4 KMV triangle: 18 nodes, quadrature
points on the nodes, diagonal mass equal to the weights, nodal basis,
exact interpolation of every polynomial of degree 4 or less, and a basis
and mass matrix invariant under the 6 symmetries of the triangle (the
stiffness only under the swap of the axes, the one isometry among them).
Then compares the stiffness diagonal, node by node, with the values
recorded with Firedrake 2025.4.1 (printed with ``pytest -s``).

Returns
-------
None

Notes
-----
Purpose. The lumped degree 4 triangle is the element of the automated
adjoint Taylor test (tests/parallel/test_gradient_auto_adjoint.py) and of
the 2D triangular cases of spyro. Its functional and gradient differ
between Firedrake 2025.4.1 and 2026.10.0. This test isolates the element
from spyro, as test_kmv3_tetrahedron_reference_stiffness does for the
degree 3 tetrahedron (branch ruben/verif_inf_model), so that a change of
the element shows here first.

Element. The element is of degree 4: it contains every polynomial of
degree 4 or less. To have positive quadrature weights at its nodes (mass
lumping), it adds bubble functions, so FIAT reports ``degree() == 5``.
Its 18 nodes are 3 at the vertices, 3 on each edge (the midpoint and two
points at 0.2113 and 0.7887 of the edge) and 6 inside. The "KMV"
quadrature has its 18 points on the nodes, so the mass matrix is diagonal
with the quadrature weights on its diagonal (sum 0.5, the area of the
reference triangle).

Checks that do not depend on the version:
- 18 nodes, quadrature points on the nodes, lumped mass equal to the
  weights, nodal basis (identity at the nodes);
- interpolation of the 15 monomials z^a x^b with a + b <= 4 from their
  nodal values, exact at 36 points of a lattice inside the cell;
- symmetry of the basis: a permutation P of the vertices maps the cell and
  the nodes onto themselves, so phi_i(P x) = phi_j(x) with
  node_i = P node_j, for all 6 permutations;
- invariance of the mass matrix under the 6 permutations (affine maps
  with unit Jacobian determinant), and of the stiffness matrix under the
  swap of the axes, the only isometry among them; the other 4
  non-trivial permutations change the stiffness by up to 3.61, as they
  should, since they are not isometries of the UFC reference triangle.

Recorded stiffness diagonal (Firedrake 2025.4.1, "KMV" quadrature):

Node                 Entity     2025.4.1
(0.000000, 0.000000) vertex     0.672487
(1.000000, 0.000000) vertex     0.370106
(0.000000, 1.000000) vertex     0.370106
(0.500000, 0.500000) edge       6.315344
(0.000000, 0.500000) edge       4.791534
(0.500000, 0.000000) edge       4.791534
(0.788675, 0.211325) edge       6.214286
(0.211325, 0.788675) edge       6.214286
(0.000000, 0.788675) edge       4.463654
(0.000000, 0.211325) edge       4.686346
(0.211325, 0.000000) edge       4.686346
(0.788675, 0.000000) edge       4.463654
(0.424764, 0.424764) interior  11.596615
(0.150472, 0.424764) interior  10.236238
(0.424764, 0.150472) interior  10.236238
(0.130792, 0.130792) interior  13.462040
(0.738417, 0.130792) interior  12.817995
(0.130792, 0.738417) interior  12.817995
Sum                            119.206803

The nodes exchanged by the swap of the axes have equal entries (for
example vertices 1 and 2, 0.370106 each). Vertex 0, at the right angle,
is not exchanged with them by an isometry and has 0.672487. The full
precision values are in KMV4_STIFFNESS_DIAGONAL; the comparison pairs the
nodes by their coordinates (KMV4_NODES), so a different numbering of the
nodes in another version does not matter.

Default quadrature. Firedrake estimates the quadrature degree of
``inner(u, v) * dx`` from ``embedded_superdegree``, which is 4 for this
element although its bubbles reach degree 5. The resulting degree 8 rule
has 16 points for the 18 basis functions, so the element mass matrix
with that rule has rank 16 of 18; a degree 10 rule (25 points) gives
rank 18. The "KMV" quadrature of this test is not affected. See
test_kmv4_triangle_l2_riesz_round_trip (kmv4_l2_riesz.md) for the
consequence on the L2 Riesz map.

Results with Firedrake 2025.4.1 (0.02 s): all checks pass; the
stiffness diagonal matches the recorded values to 0; the 15 monomials
are reproduced to 4.4e-16; the basis is invariant under the 6
permutations to 7.8e-16 (vertex 9.7e-17, edge 7.5e-16, interior
7.8e-16).

Results with Firedrake 2026.10.0: all checks pass; the stiffness
diagonal matches the 2025.4.1 values to 1.2e-14 (same sum, 119.206803);
the 15 monomials are reproduced to 4.4e-16; the basis is invariant under
the 6 permutations to 8.1e-16 (vertex 4.1e-16, edge 8.1e-16, interior
7.8e-16). Unlike the degree 3 KMV tetrahedron, whose basis changed in
2026.10.0 (test_kmv3_tetrahedron_reference_stiffness, branch
ruben/verif_inf_model), this element is the same in both versions. Only
its ``embedded_superdegree`` changed, from 4 to 5 (see
test_kmv4_triangle_l2_riesz_round_trip).

Comparison with other versions. Run
``pytest -s tests/on_one_core/test_kmv4_triangle_element.py`` with each
version: the table prints the current diagonal next to the recorded one.
Not measured with Firedrake 2026.4.0.
```
