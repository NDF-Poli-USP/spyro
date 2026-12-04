# Complete documentation of `test_kmv4_triangle_l2_riesz_round_trip`

Source: [`tests/on_one_core/test_kmv4_triangle_element.py`](../on_one_core/test_kmv4_triangle_element.py) (function `test_kmv4_triangle_l2_riesz_round_trip`, line 425).

This is the complete, unabridged docstring. The test file keeps a reduced version that points here.

```text
Check the L2 Riesz map of the KMV4 space on the mesh of the Taylor test.

For a cofunction b and a function h, the Riesz representer g of b must
satisfy ``assemble(inner(g, h) * dx) == b(h)``; pyadjoint's Taylor test
relies on it when it pairs a gradient with a direction. Firedrake's L2
Riesz map solves with the mass matrix of the default ``dx``. The test
prints the quadrature degree of that ``dx``, the rank and condition number
of its mass matrix, and the error of the round trip, and requires the round
trip to be exact.

Returns
-------
None

Notes
-----
Round trip. The L2 Riesz map returns g = M^-1 b, with M the mass matrix of
``inner(u, v) * dx``, and the L2 pairing gives <g, h> = g^T M h = b(h)
only if M is invertible and the solve is exact. With the mesh of the
Taylor test (2281 dofs) and seeded random b and h, the test compares both
sides.

Measured with Firedrake 2025.4.1:
- the default ``dx`` has degree 8 (``embedded_superdegree`` is 4, the
  bubbles reach degree 5): 16 points per cell for 18 dofs;
- its mass matrix has rank 2279 of 2281 and condition number 1.25e+17;
  with the "KMV" quadrature it is diagonal and well conditioned (on a 4 x 4
  unit square mesh: rank 385 of 385, condition number 24.8, against rank
  383 and 3.76e+17 with the default ``dx``);
- the round trip gives <g, h> = 22.804 for b(h) = -12.607, a relative
  error of 2.81; on a 4 x 4 unit square mesh it errs by 23 % for KMV4 and
  by 1.7e-15 for CG4, whose default ``dx`` is exact.

Consequence for tests/parallel/test_gradient_auto_adjoint.py. With
Firedrake 2025.4.1, pyadjoint's ``taylor_test`` takes the derivative as
an L2 Riesz representer (a Function) and pairs it with the direction in
L2 (``Function._ad_dot``), so it goes through this round trip. On the
model of that test (first source, serial), the adjoint directional
derivative paired this way is -1.0517e-04, while central finite
differences of the replayed tape and of fresh forward solves both give
-1.0328e-04, and the raw derivative paired as a vector gives
-1.03275098e-04 (8 digits). The Taylor rates fall to 1.968, 1.938 and
1.885, and to 1.07 with smaller perturbations: the error is in the
pairing, not in the gradient. Paired exactly, the four-core test (both
sources) converges at rate 1.9995 with and without checkpointing. The
receivers sampled before the solve (PR #480) changed the shape of the
gradient, which made this pairing error large enough to fail the test;
they did not change the consistency of the adjoint.

Measured with Firedrake 2026.10.0: ``embedded_superdegree`` is 5, so the
default ``dx`` has degree 10, the mass matrix has rank 2281 of 2281 and
condition number 58, and the round trip gives <g, h> = b(h) = -12.607 to
7.1e-16. The test passes.

Measured with Firedrake 2026.4.0: the same as 2026.10.0, so the test
passes with both supported versions.

Version   superdegree   dx degree   mass rank     condition   round trip
2025.4.1  4             8           2279 / 2281   1.25e+17    2.81
2026.4.0  5             10          2281 / 2281   5.80e+01    7.1e-16
2026.10.0 5             10          2281 / 2281   5.80e+01    7.1e-16

Newer versions. With Firedrake 2026.4 and later, ``taylor_test`` pairs
the raw derivative (a Cofunction) with the direction through
``assemble(action(dJ, h))``, which does not use the Riesz map. With
Firedrake 2026.10.0, the four-core Taylor test passes, and its L2 Riesz
gradient paired in L2 matches the finite differences to 3.4e-07. The
test had a strict expected-failure mark for Firedrake 2025.4.1, which is
no longer supported; it was removed when the older supported version
became 2026.4.0, where the round trip is exact. The four-core Taylor test
was not measured with Firedrake 2026.4.0, where it fails in CI (rate
1.654) for a reason not yet identified.
```
