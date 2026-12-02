# Complete documentation of `test_infinite_model_abc`

Source: [`tests/on_one_core/test_reference_model_abc.py`](../on_one_core/test_reference_model_abc.py) (function `test_infinite_model_abc`).

This is the complete, unabridged docstring. The test file keeps a reduced version that points here.

```text
Check the reference model of the ABCs for 2D and 3D cases.

The reference model is the one of Fig. 8 of Salas et al (2022): the
original domain extended at the bottom and on the lateral boundaries, far
enough that no reflection reaches the receivers before the final time. It
is built and solved with the hybrid and with the PML scheme, which must
give the same receiver signals and energies, since the extension has no
damping: their errors must be zero up to ``ROUND_OFF_TOL``, the machine
epsilon of 32-bit floats (round-off of runs on different partitions).

See Salas et al (2022): Hybrid absorbing scheme based on hyperelliptical
layers with non-reflecting boundary conditions in scalar wave equations.
doi: https://doi.org/10.1016/j.apm.2022.09.014

Parameters
----------
request : `pytest.FixtureRequest`
    Fixture that marks the T-3D cases as expected failures with newer
    Firedrake (KMV3_TETRAHEDRON_XFAIL).
element_geometry : `str`
    Geometry of the finite element. Options: "T" for triangles/tetrahedra or
    "Q" for quadrilaterals/hexahedra.
dimension : `int`
    Dimension of the problem. 2 for 2D and 3 for 3D.
calc_eik : `bool`
    If `True`, eikonal analysis is performed; otherwise, it is skipped.
timestep_method : `str`
    Method of `Modal_Solver` for the stable time step: "ANALYTICAL" (largest
    ratio of the stiffness and mass diagonals) or "ARNOLDI" (exact largest
    eigenvalue).

Returns
-------
None

Notes
-----
Stages. Each case runs four stages, and the test checks each of them:

1. Eikonal analysis (``calc_eik``): the minimum Eikonal on the absorbing
   boundaries, with the settings of ``test_eikonal`` (degree 2, consistent
   element, 'nearest_node' source condition). Its theoretical value is
   83.333 ms (see the Notes of ``test_eikonal``).
2. Time step (``check_timestep_abc``): the stable time step
   ``2 / sqrt(lambda_max)`` of the forms of the wave physics, and then the
   divisor of the final time selected by ``max_divisor_tf``. The selected
   time step must be the one of REFERENCE_CONFIG["dt"].
3. Extension (``layer_infinite_model``): its size must be the one of
   REFERENCE_CONFIG["pad_length"].
4. Forward solve with both schemes: the integral and peak errors between
   their receiver signals must be zero, and so must the difference of their
   final energies.

Selection of f_est. As in ``test_eikonal``, the marked value (*) is the
f_est with the smallest relative error abs(eik_min - 83.333) / 83.333
among the values for which the nonlinear solver converges, and is the one
used by the test. --/--: the nonlinear solver stalls at this f_est (it
then retries with f_est + 0.01). In 2D Q, f_est = 0.02 converges to 27.174 ms,
a spurious solution far below the theoretical value. These meshes are coarse
(the 0.25 km from the source to x = 0 are one element in 2D and half an element
in 3D), so the errors are larger than in ``test_eikonal``; for T-3D the best
value is 33 % below the theoretical one. Values with Firedrake 2025.4.1.

==============================
Eikonal for 2D model Δx = 250m
==============================
eik_min = 83.333 ms

f_est  T-ele   Q-ele
 0.01  --/--   --/--
 0.02  --/--  27.174
 0.03 84.586*  --/--
 0.04 87.945   --/--
 0.05 90.748  93.368*
 0.06 93.078  97.456
 0.07 95.040 100.718

==============================
Eikonal for 3D model Δx = 500m
==============================
eik_min = 83.333 ms

f_est  T-ele f_est   Q-ele
 0.62 55.721  0.05  48.938
 0.64 55.839  0.06  63.319
 0.66 55.909  0.07  78.381*
 0.67 55.927  0.08  93.750
 0.68 55.934* 0.09 109.148
 0.70 55.919  0.10 124.374

Size of the extension. A wave that first reaches the original boundary at
``t_bnd`` returns there, after a reflection at the boundary of the
extension, at ``t_bnd + 2 * pad / c_bnd_max``. The extension is therefore
``c_bnd_max * (final_time - t_bnd) / 2``, rounded up to a multiple of
``lmin``, with ``t_bnd`` the minimum Eikonal or, without Eikonal analysis,
the distance from the source to the nearest boundary (0.25 km, on x = 0)
over ``c_bnd_max`` (3.0 km/s). Both give 3.0 km in 2D and 2.5 km in 3D,
for every f_est of the tables.

Time step. The final time is a multiple of the time step, so the time step
is a divisor of the final time, taken below the estimated stable time step
(``fraction = 1``); ``max_divisor_tf`` selects the divisor, largest first.
'ANALYTICAL' takes the largest eigenvalue as the largest ratio of the
stiffness and mass diagonals. Each ratio is the Rayleigh quotient of a unit
vector, so it never exceeds the largest eigenvalue, and the estimated time
step is never below the stable one: here it is 14 to 50 % above it.
'ARNOLDI' computes the largest eigenvalue, and the largest divisor below
its estimate is stable, so it uses the first divisor. 'ANALYTICAL' uses the
first divisor that is not above the exact stable time step, so both methods
select the same time step: the third divisor for T-2D, the first for Q-2D,
the fourth for T-3D and the second for Q-3D.
The time steps (in ms) were computed with the forms of the wave physics,
on the original mesh (where ``check_timestep_abc`` computes them) and on
the mesh of the infinite model (exact value only); the last two columns
are the selected time steps and their ratio to the exact stable time step
of the infinite model. The last table gives the time to estimate the stable
time step as ``check_timestep_abc`` does (original mesh, ``fraction = 1``),
in s: the first call with empty compilation caches, each method in its own
process, and the median of three further calls ("warm"). The first call is
mostly the compilation of the forms, the same for both methods. Afterwards,
'ARNOLDI' takes 2 to 3 times as long as 'ANALYTICAL', but both take less
than 0.02 s, against 9 to 46 s for the forward solves of a case.
``check_timestep_abc`` prints the method, the estimate and the time of its
own call, the divisors from the largest down to the selected one, and the
ratio of the selected time step to the estimate. Its call is the first of
the process, which loads the compiled kernels: 0.07 to 0.09 s for Q-2D
with filled caches.

===================================
Time step for 2D model Δx = 250m
===================================
final_time = 2.0 s

Case  ANALYTICAL  Exact (orig.)  Exact (inf.)  Divisors <= ANALYTICAL
T-2D     6.921        4.614          4.603     6.25  5.00  4.00  3.20
Q-2D     9.960        8.725          8.704     8.00  6.25  5.00  4.00

Case  'ANALYTICAL'                'ARNOLDI' (1st divisor)
T-2D  3rd divisor  4.00  0.87           4.00  0.87
Q-2D  1st divisor  8.00  0.92           8.00  0.92

Case  ndof  'ANALYTICAL' first  warm  'ARNOLDI' first  warm
T-2D   385              0.763  0.004            0.768  0.010
Q-2D   289              1.101  0.005            1.068  0.013

===================================
Time step for 3D model Δx = 500m
===================================
final_time = 1.5 s

Case  ANALYTICAL  Exact (orig.)  Exact (inf.)  Divisors <= ANALYTICAL
T-3D    15.945       11.197         11.137    15.0  12.5  12.0  10.0
Q-3D    26.688       22.640         22.335    25.0  20.0  15.0  12.5

Case  'ANALYTICAL'                'ARNOLDI' (1st divisor)
T-3D  4th divisor 10.00  0.90          10.00  0.90
Q-3D  2nd divisor 20.00  0.90          20.00  0.90

Case  ndof  'ANALYTICAL' first  warm  'ARNOLDI' first  warm
T-3D   775              1.024  0.007            0.994  0.018
Q-3D   343              2.948  0.007            3.077  0.014

With 'ANALYTICAL', every divisor above the exact stable time step would be
unstable: 6.25 and 5.00 ms for T-2D, and 15.0, 12.5 and 12.0 ms for T-3D.
The deprecated forms of ``estimate_timestep``, with the
velocity in the stiffness, gave the same estimates except for Q-3D (26.752
ms), with the same divisors.

Time. Here, with Firedrake 2025.4.1 on one core, a 2D case takes 9 to 31 s
and a 3D case 13 to 46 s; the 3D cases are slow tests.

====================================
Firedrake 2026.10.0 against 2025.4.1
====================================
2D and Q-3D. The estimated time steps, the divisors and the selected time
steps are the same, and the cases pass. The minimum Eikonal agrees within
0.05 ms: T-2D 84.544 ms (84.586), Q-2D 93.368 ms, Q-3D 78.383 ms (78.381).

T-3D. On the same mesh (48 tetrahedra), the stable time step is about 11
times smaller, so the largest eigenvalue is about 123 times larger, and the
four T-3D cases fail:

Version   ANALYTICAL  Exact (orig.)  Divisors <= ANALYTICAL  'ANA'  'ARN'
2025.4.1    15.945       11.197      15.0  12.5  12.0  10.0  10.0   10.0
2026.10.0    1.885        1.010      1.50  1.25  1.20  1.00   1.0    1.0

Both methods select the fourth divisor (1.0 ms), just below the exact
stable time step of the original mesh (1.010 ms), and the forward solves
stop after 0.1 s of simulation. The minimum Eikonal at f_est = 0.68 is
56.779 ms (55.934), also the largest from f_est = 0.66 to 0.70 with
2026.10.0. The cause is the degree 3 KMV tetrahedron of FIAT.
With both versions the T-3D space has 775 dofs and the same diagonal mass
matrix (1.908e-05 to 1.190e-03), but the stiffness diagonal differs: at
the node (0, 0.157, 0.157) it is 47.2 with 2026.10.0 and 0.508 with
2025.4.1 (whose largest entry is 3.05). Over all 775 dofs, paired by
their coordinates (the numbering differs between the versions), the mass
diagonal is identical, and the stiffness diagonal is unchanged only at the
192 dofs inside the cells (4 per cell); at the 583 vertex, edge and face
dofs it is 6 to 132 times larger (median 12 to 47 per kind of dof), both
on the boundary of the domain and inside it, and its sum grows from 1257.4
to 17267.7. On the reference element, both
versions have the same 32 nodes, the same quadrature and the same lumped
mass, and the basis is nodal, but the stiffness diagonal sums to 865.8
with 2026.10.0 against 52.4 with 2025.4.1; only the four interior nodes
agree. The 2026.10.0 basis is also not symmetric: vertices 1, 2 and 3,
which a permutation of the axes exchanges, give 1.48, 2.03 and 3.93,
against 0.0374 for each with 2025.4.1. The basis functions therefore
differ between the nodes, which points to an error in the element of
2026.10.0. The T-3D parameters hold for 2025.4.1.

Elements involved. Of the elements of this test, only the degree 3 KMV
tetrahedron (T-3D) changed: the degree 4 KMV triangle (T-2D) and the
spectral (Gauss-Lobatto-Legendre) quadrilateral and hexahedron of degrees
4 and 3 (Q-2D, Q-3D) give the same time steps with both versions
(test_spectral_element_reference_stiffness in test_firedrake_elements
shows that the latter two are also identical on the reference cell). Other
degrees of the KMV tetrahedron were not checked. Every spyro simulation
with lumped degree 3 tetrahedra is affected with 2026.10.0, not only this
test. With newer Firedrake (``is_firedrake_new()``, version 2026.4 or later;
only 2026.10.0 was checked), the four T-3D cases are therefore expected
failures (KMV3_TETRAHEDRON_XFAIL, strict): they still run, and are reported
as soon as they pass, for example once the element is corrected upstream.
With the mark, 2026.10.0 reports the four T-3D cases as xfailed: their
forward solves stop after 0.1 s of simulation.
test_kmv3_tetrahedron_reference_stiffness in test_firedrake_elements
reproduces the difference of the element itself, with FIAT and FInAT only.

The time printed by ``check_timestep_abc`` with 2026.10.0 is 2.6 to 10.6 s
for the first estimate of a geometry and dimension (compilation), and then
0.05 to 0.12 s for 'ANALYTICAL' and 0.07 to 0.15 s for 'ARNOLDI'.
```
