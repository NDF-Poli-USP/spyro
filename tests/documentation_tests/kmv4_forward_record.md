# Complete documentation of `test_kmv4_triangle_forward_record`

Source: [`tests/on_one_core/test_kmv4_triangle_element.py`](../on_one_core/test_kmv4_triangle_element.py) (function `test_kmv4_triangle_forward_record`, line 526).

This is the complete, unabridged docstring. The test file keeps a reduced version that points here.

```text
Compare a forward solve on the Taylor-test setup with recorded values.

Runs, in serial and with the first source only, the setup of the Taylor
test with a smooth step as exact velocity, c = 2.5 - tanh((z + 0.5) /
0.05) (1.5 km/s above z = -0.5, 3.5 km/s below), and its constant guess,
and compares the norms of both receiver records, the largest sample of
the exact one and the functional of the guess with the values recorded
with Firedrake 2025.4.1.

Returns
-------
None

Notes
-----
Setup. The dictionary of tests/parallel/test_gradient_auto_adjoint.py:
unit square, lumped degree 4 triangles, edge length 0.1 km (200 cells,
2281 dofs), Ricker source of 5 Hz at (-0.1, 0.3) km (the first of the two
sources of the Taylor test), 10 receivers from (-0.8, 0.2) to (-0.8, 0.8)
km, dt = 0.5 ms and final time 0.6 s (1201 time steps). The exact model
has the two layers of the Taylor test joined by a smooth step,
c = 2.5 - tanh((z + 0.5) / 0.05): 2.5 km/s at z = -0.5, 1.738 and
3.262 km/s at 0.05 km from it, 1.536 and 3.464 km/s at 0.1 km, and 1.5007
and 3.4993 km/s at 0.2 km (nodal values from 1.5000000041 to
3.4999999959 km/s). The guess model has 2.0 km/s. The guess is run with
the automated adjoint enabled, which evaluates the functional time step
by time step, as in the Taylor test.

Recorded values (Firedrake 2025.4.1, 9 s), compared with a relative
tolerance of 1e-8:

Quantity               2025.4.1
exact record norm      1.191979168976313
exact record max       0.043008750042529 (step 1051, t = 0.5255 s, receiver 0)
guess record norm      1.1615236193664198
functional             3.139678581583232e-05

With Firedrake 2026.10.0 the test passes (15 s for the file):

Quantity               2026.10.0               rel. diff to 2025.4.1
exact record norm      1.191979168976301       1.01e-14
exact record max       0.04300875004252805     2.21e-14
guess record norm      1.161523619366444       2.08e-14
functional             3.139678581583885e-05   2.08e-13

Why a smooth velocity. The Taylor test uses the two-layer velocity
conditional(z > -0.5, 1.5, 3.5), interpolated at the KMV4 nodes. With an
edge length of 0.1 km the interface z = -0.5 is a mesh line, and 41 nodes
lie on it. There the strict condition z > -0.5 depends on the last bit of
the interpolated z coordinate:

Version     z == -0.5   z > -0.5                  velocity at the 41 nodes
2025.4.1    41          0                         3.5 at 41
2026.10.0   21          20 (by 5.6e-17, 1.1e-16)  3.5 at 21, 1.5 at 20

Off the interface both versions give 1120 nodes at 1.5 km/s and 1120 at
3.5 km/s. With the two-layer velocity this test gave (serial, first
source):

Quantity               2025.4.1                2026.10.0               rel. diff
exact record norm      1.126819331733647       1.125356483608405       1.30e-03
exact record max       0.04151000669387911     0.04154816523960810     9.19e-04
guess record norm      1.1615236193664198      1.161523619366444       2.08e-14
functional             5.146431068349873e-06   4.543393706907168e-06   1.17e-01

The constant guess is identical, and so are the element, the matrices on
the mesh, the point source and the receivers (the other tests of this
file); only the exact model changes, through these 20 nodes. The
four-core Taylor test (both sources) changes in the same way:

Quantity                       2025.4.1        2026.10.0
functional                     1.0312e-05      9.0672e-06
dJ/dm in the test direction    -2.1111e-04     +1.1481e-04
Taylor rate, exact pairing     1.9995          1.9979

Both versions differentiate their own functional correctly; they solve
different exact models. This is the round-off on an interface described
for the cell centroids on x = 0.5 in test_eikonal_new.py,
test_modal_solvers.py and test_modal_analytical_solver.py, and avoided
with a smooth velocity in test_eikonal_parallel.py. The smooth step keeps
the two layers of the Taylor test, and its slope is largest at the
interface, 20 km/s per km: a node coordinate 1.1e-16 off (the largest
offset seen with 2026.10.0) changes the velocity there by about 2e-15
km/s, far below the tolerance of the test. The 41 interface nodes take
2.5 km/s up to the last bit.
```
