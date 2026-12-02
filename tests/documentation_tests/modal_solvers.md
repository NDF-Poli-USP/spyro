# Complete documentation of `test_modal`

Source: [`tests/on_one_core/test_modal_solvers.py`](../on_one_core/test_modal_solvers.py) (function `test_modal`).

This is the complete, unabridged docstring. The test file keeps a reduced version that points here.

```text
Testing modal solvers for 2D and 3D case in Fig. 8 of Salas et al (2022).

See Salas et al (2022): Hybrid absorbing scheme based on hyperelliptical
layers with non-reflecting boundary conditions in scalar wave equations.
doi: https://doi.org/10.1016/j.apm.2022.09.014

Parameters
----------
wave_instance : acoustic_wave.AcousticWave
    An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
element_geometry : `str`
    Geometry of the finite element. Options: "T" for triangles/tetrahedra or
    "Q" for quadrilaterals/hexahedra.
dimension : `int`
    Dimension of the problem. 2 for 2D and 3 for 3D.
layer_shape : `str`
    Shape of the absorbing layer. Options: "rectangular" or "hypershape".
    The hypershape degree is set in MODAL_CONFIG. Q elements are only
    tested with rectangular layers.
homogeneous : `bool`
    If `True`, the velocity model is homogeneous. If `False`, it is heterogeneous.

Returns
-------
None

Notes
-----
Theoretical value. eik_min is the first-arrival time on the absorbing
boundaries: z = -1, x = 0, x = 1 and, in 3D, y = 0 and y = 1 (z = 0 is
the free surface). The source is at (z, x) = (-0.5, 0.25) km in 2D and
(z, x, y) = (-0.5, 0.25, 0.5) km in 3D. The velocity is 1.5 km/s in the
homogeneous model. In the heterogeneous one it is 3.0 km/s for x < 0.5
and 1.5 km/s for x >= 0.5. The first arrival on a boundary follows the
straight ray to its nearest point:

Boundary   Nearest point (z, x)   Homogeneous [ms]   Heterogeneous [ms]
x = 0      (-0.5, 0.0)                     166.667               83.333
z = -1     (-1.0, 0.25)                    333.333              166.667
y = 0, 1   3D: (-0.5, 0.25, 0|1)           333.333              166.667
x = 1      (-0.5, 1.0)                     500.000              416.667

eik_min is on x = 0 at (-0.5, 0.0) km (at (-0.5, 0.0, 0.5) km in 3D):
0.25 km / 1.5 km/s = 166.667 ms in the homogeneous model and
0.25 km / 3.0 km/s = 83.333 ms in the heterogeneous one.

Selection of the parameters. The Eikonal is solved as in test_eikonal.py
for the source condition 'nearest_node' and consistent elements with
p = 2. The meshes, edge_length = 1/10 km in 2D and 1/7 km in 3D, have
the same 10 and 7 cells per side as the 100 m and 150 m meshes of
test_eikonal.py. N = 1 / edge_length is the coarsest number of cells for
which the Eikonal of every case is within 3 % of its theoretical value,
the layered hypershape mesh is conforming, and the analytical
approximation stays within the test tolerance for the homogeneous model
with fitting_c = (0, 0, 0, 0), its default. The marked
f_est (*) is the
value with the smallest relative error abs(eik_min - eik_thr) / eik_thr,
where eik_thr is the theoretical value, and is the one used by the test.
In every table eik_min increases with f_est, so the smallest error is at
one of the two listed values around eik_thr. For the heterogeneous model
the marked f_est is that of test_eikonal.py. Every marked f_est
converges, without retries, with Firedrake 2025.4.1 and 2026.10.0. The
expected values are the fundamental frequencies of the continuous model
(exp_value in MODAL_CONFIG): exact for the rectangular layers
(rectangular_layer_frequency) and converged on refined meshes for the
hypershape layers. The tolerances are 5 % for the FEM solvers, which
share the discretization error of the test mesh (at most +4.40 %, in
T-3D N6.0), and 9 % for ANALYTICAL and RAYLEIGH.

Every case runs the nine solvers of MODAL_CONFIG. The 3D cases are
marked slow, so the CI runs them with the slow tests. In the
heterogeneous rectangular case, T-3D has 192964 dofs (KMV degree 3, six
tetrahedra per cube) against 71944 for Q-3D (spectral degree 3) on the
same grid of cubes, and the T-3D case takes about 150 s here.

texe and pmem are the runtime and the peak memory traced by Python for
each solver, measured serially on one core with Firedrake 2025.4.1 and
the compilation caches already filled. PETSc allocates its memory outside
Python, so pmem leaves out the MUMPS factorization of ARNOLDI and
LANCZOS, the GAMG preconditioner of LOBPCG and the SLEPc solves of the
KRYLOVSCH methods. With empty compilation caches, as in the CI, the
Q-3D heterogeneous case took 109 s here (setup included), against
about 27 s with filled caches: compiling the forms costs more than the
solvers.

Calibration of fitting_c. The ANALYTICAL solver needs the equivalent
velocity c_eq of a static problem with Neumann conditions on the whole
boundary, loaded at the source. `Modal_Analytical_Solver.c_equivalent`
removes the mean of the load, since such a problem only has a solution
for a zero-mean load, and solves it with linear elements on the mesh of
the modal problem, which makes the ANALYTICAL solver much cheaper than
the FEM solvers (its Notes explain both). A constant velocity needs no
static solve, so the homogeneous model keeps c_eq = c and passes
fitting_c = (0, 0, 0, 0), the default of the analytical solver.

c_eq depends on the static problem, so the heterogeneous fitting_c is
calibrated for it, separately for 2D and 3D. The values fitted to the
zero-mean solve in the space of the modal problem, (-0.9, 0.3, -2.6, -1.4)
in 2D and (-0.8, 0.3, -2.4, -1.7) in 3D, give errors of about -9 % in 2D
and -11 % in 3D with linear elements. fitting_c only enters the
regression of the equivalent velocity, after the static solves, so a
grid with step 0.1 (fc1 and fc2 from -1 to 1, fp1 and fp2 from -5 to 3)
was searched for the smallest maximum relative error
abs(fana - fnum) / fnum over the three heterogeneous cases of each
dimension. fc2 has no effect on these cases: in
c_ref = max(c_eq * f3**fc1, c_eqref * f3**fc2), where f3 is the ratio
of the rectangular to the elliptical frequency factor, the first term is
the larger one, so fc2 keeps the value 0.3.

Dim   fitting_c                 Max error   Max error, one parameter +-0.1
2D    (-0.5, 0.3, -1.5, -0.9)      0.95 %         3.97 %
3D    (-0.9, 0.3, -2.1, -1.5)      0.73 %         3.61 %

Heterogeneous results with Firedrake 2025.4.1 (frequencies in Hz). All the
FEM solvers give fnum. fana is ANALYTICAL with the calibrated fitting_c and
fray is RAYLEIGH.

Case        f_est   fnum      fana      fray
T-2D N2.0   0.06    0.50230   0.49753   0.52536
T-2D REC    0.06    0.45539   0.45256   0.47634
Q-2D REC    0.05    0.45542   0.45832   0.47619
T-3D N2.4   0.05    0.51202   0.51162   0.53675
T-3D REC    0.05    0.42207   0.42106   0.43878
Q-3D REC    0.08    0.41127   0.41427   0.42935

Both approaches for the heterogeneous models: the calibrated fitting_c
of this test, used without optimization, and the fitting_c optimized
for each model separately by test_modal_analytical_solver.py, with SLSQP
from (0, 0, 0, 0). fana in Hz and its error against the expected value
(the calibration above used fnum, the optimization uses the expected
value):

Case       Approach    fitting_c                           fana    Error
T-2D N2.0  calibrated  (-0.500,  0.300, -1.500, -0.900)  0.49753  -0.88 %
           optimized   ( 0.245,  0.038,  0.000, -0.551)  0.50225  +0.06 %
T-2D REC   calibrated  (-0.500,  0.300, -1.500, -0.900)  0.45256  -0.78 %
           optimized   ( 0.561,  0.172, -0.631,  0.000)  0.45644  +0.07 %
Q-2D REC   calibrated  (-0.500,  0.300, -1.500, -0.900)  0.45832  +0.48 %
           optimized   ( 0.056,  0.963, -0.877,  0.000)  0.45694  +0.18 %
T-3D N2.4  calibrated  (-0.900,  0.300, -2.100, -1.500)  0.51162  +0.65 %
           optimized   ( 0.158,  0.662, -0.170, -0.998)  0.50852  +0.04 %
T-3D REC   calibrated  (-0.900,  0.300, -2.100, -1.500)  0.42106  -1.09 %
           optimized   ( 0.162,  0.837, -1.002, -0.001)  0.42590  +0.04 %
Q-3D REC   calibrated  (-0.900,  0.300, -2.100, -1.500)  0.41427  -2.69 %
           optimized   ( 0.163,  0.777, -0.943, -0.001)  0.42592  +0.05 %

The homogeneous models pass (0, 0, 0, 0). The optimization keeps
(0, 0, 0, 0) for the rectangular layers, where fana is within 0.03 % of
the expected value. For the hypershape layers it moves fitting_c: T-2D
N2.5 to (0.011, 0.010, -0.025, -0.130), which moves fana from 0.52430 Hz
(+3.10 %) to 0.50854 Hz (+0.00 %), and T-3D N6.0 to
(0.010, 0.012, -0.101, -0.047), from 0.51628 Hz (+2.97 %) to 0.50130 Hz
(-0.02 %). With Firedrake 2026.10.0 the optimized values of the 2D
heterogeneous models are identical, those of the 3D heterogeneous models
differ, since the velocity of the cells with a centroid on x = 0.5
depends on round-off, and those of the homogeneous hypershape models
differ slightly (see test_modal_analytical_solver.py).

Theoretical Eikonal values. eik_min is the first-arrival time on the
absorbing boundaries (z = -1, x = 0, x = 1 and, in 3D, y = 0 and y = 1).
The source is at (z, x) = (-0.5, 0.25) km ((-0.5, 0.25, 0.5) km in 3D),
so the nearest absorbing boundary is x = 0, 0.25 km away, and the
straight ray to it stays in the medium around the source. Hence
eik_min = 0.25 / 1.5 = 166.667 ms in the homogeneous model (1.5 km/s) and
eik_min = 0.25 / 3.0 = 83.333 ms in the heterogeneous one (3.0 km/s for
x < 0.5).
Every other absorbing boundary is at least 0.5 km away in the same
medium, so its first arrival is at least twice as late.

=======================================================
Natural Frequency for 2D model Δx = 1000/10 m - Ele = T
=======================================================

*EIKONAL HOMOGENEOUS
eik_min = 166.667 ms (Theoretical value)
f_est  eik[ms]
 0.05  163.373
 0.06  166.193*
 0.07  168.555

*RESULTS HOMOGENEOUS
Frequency[Hz]    N2.5      (texe/pmem)     REC      (texe/pmem)
ANALYTICAL    0.52430 (0.197s/1.313MB) 0.46875 (0.158s/0.433MB)
ARNOLDI       0.51046 (0.105s/5.540MB) 0.46875 (0.105s/5.979MB)
LANCZOS       0.51046 (0.037s/5.189MB) 0.46875 (0.048s/5.629MB)
LOBPCG        0.51046 (0.159s/6.656MB) 0.46875 (0.190s/7.220MB)
KRYLOVSCH_CH  0.51046 (0.046s/0.140MB) 0.46875 (0.052s/0.110MB)
KRYLOVSCH_CG  0.51046 (0.043s/0.095MB) 0.46875 (0.092s/0.120MB)
KRYLOVSCH_GH  0.51046 (0.044s/0.136MB) 0.46875 (0.045s/0.123MB)
KRYLOVSCH_GG  0.51046 (0.050s/0.140MB) 0.46875 (0.068s/0.129MB)
RAYLEIGH      0.51084 (0.208s/1.145MB) 0.46875 (0.262s/1.276MB)

*ANALYTICAL
   Case      N2.5*     REC*
fnum[Hz]   0.51046  0.46875
fana[Hz]   0.52430  0.46875
fray[Hz]   0.51084  0.46875

*EIKONAL HETEROGENEOUS
eik_min = 83.333 ms (Theoretical value)
f_est  eik[ms]
 0.05  81.498
 0.06  82.942*
 0.07  84.160

*RESULTS HETEROGENEOUS - fitting_c = (-0.5, 0.3, -1.5, -0.9)
Frequency[Hz]    N2.0       (texe/pmem)     REC       (texe/pmem)
ANALYTICAL    0.49753 (0.380s/ 1.834MB) 0.45256 (0.381s/ 1.762MB)
ARNOLDI       0.50230 (0.085s/ 7.650MB) 0.45539 (0.117s/ 8.440MB)
LANCZOS       0.50230 (0.060s/ 7.573MB) 0.45539 (0.052s/ 8.082MB)
LOBPCG        0.50230 (0.217s/ 9.731MB) 0.45539 (0.270s/10.373MB)
KRYLOVSCH_CH  0.50230 (0.063s/ 0.141MB) 0.45539 (0.062s/ 0.114MB)
KRYLOVSCH_CG  0.50230 (0.058s/ 0.123MB) 0.45539 (0.078s/ 0.135MB)
KRYLOVSCH_GH  0.50230 (0.060s/ 0.131MB) 0.45539 (0.107s/ 0.116MB)
KRYLOVSCH_GG  0.50230 (0.062s/ 0.125MB) 0.45539 (0.087s/ 0.122MB)
RAYLEIGH      0.52536 (0.186s/ 1.162MB) 0.47634 (0.314s/ 1.504MB)

*ANALYTICAL
   Case      N2.0*     REC*
fnum[Hz]   0.50230  0.45539
fana[Hz]   0.49753  0.45256
fray[Hz]   0.52536  0.47634

*RAYLEIGH N2.0
n_eigfunc        2      *4       6       8
freq[Hz]   0.65200 0.52536 0.51468 0.51121
texe[s]      0.118   0.181   0.375   0.659
mem[MB]      0.783   1.091   2.288   4.019

=======================================================
Natural Frequency for 2D model Δx = 1000/10 m - Ele = Q
=======================================================

*EIKONAL HOMOGENEOUS
eik_min = 166.667 ms (Theoretical value)
f_est  eik[ms]
 0.04  164.457
 0.05  167.703*
 0.06  170.399

*RESULTS HOMOGENEOUS
Frequency[Hz]     REC      (texe/pmem)
ANALYTICAL    0.46875 (0.130s/0.453MB)
ARNOLDI       0.46875 (0.095s/6.081MB)
LANCZOS       0.46875 (0.040s/5.643MB)
LOBPCG        0.46875 (0.082s/5.837MB)
KRYLOVSCH_CH  0.46875 (0.058s/0.141MB)
KRYLOVSCH_CG  0.46875 (0.052s/0.103MB)
KRYLOVSCH_GH  0.46875 (0.046s/0.171MB)
KRYLOVSCH_GG  0.46875 (0.052s/0.117MB)
RAYLEIGH      0.46875 (0.198s/1.325MB)

*ANALYTICAL
   Case       REC*
fnum[Hz]   0.46875
fana[Hz]   0.46875
fray[Hz]   0.46875

*EIKONAL HETEROGENEOUS
eik_min = 83.333 ms (Theoretical value)
f_est  eik[ms]
 0.04  82.101
 0.05  83.744*
 0.06  85.118

*RESULTS HETEROGENEOUS - fitting_c = (-0.5, 0.3, -1.5, -0.9)
Frequency[Hz]     REC      (texe/pmem)
ANALYTICAL    0.45832 (0.367s/2.488MB)
ARNOLDI       0.45542 (0.109s/8.555MB)
LANCZOS       0.45542 (0.049s/8.098MB)
LOBPCG        0.45542 (0.088s/8.377MB)
KRYLOVSCH_CH  0.45542 (0.087s/0.115MB)
KRYLOVSCH_CG  0.45542 (0.061s/0.127MB)
KRYLOVSCH_GH  0.45542 (0.061s/0.121MB)
KRYLOVSCH_GG  0.45542 (0.062s/0.103MB)
RAYLEIGH      0.47619 (0.201s/1.538MB)

*ANALYTICAL
   Case       REC*
fnum[Hz]   0.45542
fana[Hz]   0.45832
fray[Hz]   0.47619

======================================================
Natural Frequency for 3D model Δx = 1000/7 m - Ele = T
======================================================

*EIKONAL HOMOGENEOUS
eik_min = 166.667 ms (Theoretical value)
f_est  eik[ms]
 0.04  159.016
 0.05  164.698*
 0.06  170.789

*RESULTS HOMOGENEOUS
Frequency[Hz]    N6.0        (texe/pmem)     REC        (texe/pmem)
ANALYTICAL    0.51628 (0.594s/  4.691MB) 0.47741 (0.479s/  2.475MB)
ARNOLDI       0.52345 (4.491s/193.117MB) 0.47727 (4.761s/232.054MB)
LANCZOS       0.52345 (3.132s/191.812MB) 0.47727 (3.859s/230.596MB)
LOBPCG        0.52345 (4.642s/242.748MB) 0.47727 (5.222s/291.834MB)
KRYLOVSCH_CH  0.52345 (2.824s/  0.114MB) 0.47727 (4.321s/  0.113MB)
KRYLOVSCH_CG  0.52345 (3.261s/  0.124MB) 0.47727 (4.245s/  0.142MB)
KRYLOVSCH_GH  0.52345 (2.909s/  0.136MB) 0.47727 (4.097s/  0.136MB)
KRYLOVSCH_GG  0.52345 (2.946s/  0.106MB) 0.47727 (3.954s/  0.105MB)
RAYLEIGH      0.52678 (2.074s/ 36.177MB) 0.47727 (2.109s/ 43.242MB)

*ANALYTICAL
   Case      N6.0*     REC*
fnum[Hz]   0.52345  0.47727
fana[Hz]   0.51628  0.47741
fray[Hz]   0.52678  0.47727

*EIKONAL HETEROGENEOUS
eik_min = 83.333 ms (Theoretical value)
f_est  eik[ms]
 0.04  78.971
 0.05  82.070*
 0.06  85.267

*RESULTS HETEROGENEOUS - fitting_c = (-0.9, 0.3, -2.1, -1.5)
Frequency[Hz]    N2.4         (texe/pmem)     REC         (texe/pmem)
ANALYTICAL    0.51162 ( 1.016s/  3.703MB) 0.42106 ( 0.781s/  4.647MB)
ARNOLDI       0.51202 ( 6.465s/331.676MB) 0.42207 (14.186s/524.757MB)
LANCZOS       0.51202 ( 4.557s/330.270MB) 0.42207 ( 8.520s/522.047MB)
LOBPCG        0.51202 (12.024s/417.985MB) 0.42207 (22.738s/660.654MB)
KRYLOVSCH_CH  0.51202 ( 5.877s/  0.126MB) 0.42207 (10.009s/  0.127MB)
KRYLOVSCH_CG  0.51202 ( 5.828s/  0.121MB) 0.42207 (10.312s/  0.122MB)
KRYLOVSCH_GH  0.51202 ( 5.927s/  0.130MB) 0.42207 (10.709s/  0.105MB)
KRYLOVSCH_GG  0.51202 ( 5.763s/  0.123MB) 0.42207 (10.451s/  0.134MB)
RAYLEIGH      0.53675 ( 2.888s/ 60.829MB) 0.43878 ( 4.197s/ 95.368MB)

*ANALYTICAL
   Case      N2.4*     REC*
fnum[Hz]   0.51202  0.42207
fana[Hz]   0.51162  0.42106
fray[Hz]   0.53675  0.43878

*RAYLEIGH N2.4
n_eigfunc        2      *4       6
freq[Hz]   0.61336 0.53675 0.52566
texe[s]      2.213   3.268  10.941
mem[MB]     10.345  63.585 216.969

======================================================
Natural Frequency for 3D model Δx = 1000/7 m - Ele = Q
======================================================

*EIKONAL HOMOGENEOUS
eik_min = 166.667 ms (Theoretical value)
f_est  eik[ms]
 0.07  162.852
 0.08  168.726*
 0.09  174.708

*RESULTS HOMOGENEOUS
Frequency[Hz]     REC        (texe/pmem)
ANALYTICAL    0.47741 (0.594s/  3.243MB)
ARNOLDI       0.47727 (2.192s/174.038MB)
LANCZOS       0.47727 (1.543s/172.121MB)
LOBPCG        0.47727 (0.545s/174.172MB)
KRYLOVSCH_CH  0.47727 (1.576s/  0.144MB)
KRYLOVSCH_CG  0.47727 (1.496s/  0.119MB)
KRYLOVSCH_GH  0.47727 (1.519s/  0.123MB)
KRYLOVSCH_GG  0.47727 (1.478s/  0.130MB)
RAYLEIGH      0.47727 (1.869s/ 19.131MB)

*ANALYTICAL
   Case       REC*
fnum[Hz]   0.47727
fana[Hz]   0.47741
fray[Hz]   0.47727

*EIKONAL HETEROGENEOUS
eik_min = 83.333 ms (Theoretical value)
f_est  eik[ms]
 0.07  81.431
 0.08  84.377*
 0.09  87.376

*RESULTS HETEROGENEOUS - fitting_c = (-0.9, 0.3, -2.1, -1.5)
Frequency[Hz]     REC        (texe/pmem)
ANALYTICAL    0.41427 (1.495s/  8.085MB)
ARNOLDI       0.41127 (6.749s/391.791MB)
LANCZOS       0.41127 (3.792s/389.292MB)
LOBPCG        0.41127 (1.311s/393.902MB)
KRYLOVSCH_CH  0.41127 (4.825s/  0.124MB)
KRYLOVSCH_CG  0.41127 (4.803s/  0.111MB)
KRYLOVSCH_GH  0.41127 (4.702s/  0.124MB)
KRYLOVSCH_GG  0.41127 (4.660s/  0.143MB)
RAYLEIGH      0.42935 (2.902s/ 38.513MB)

*ANALYTICAL
   Case       REC*
fnum[Hz]   0.41127
fana[Hz]   0.41427
fray[Hz]   0.42935

*RAYLEIGH REC
n_eigfunc        2      *4       6
freq[Hz]   0.46713 0.42935 0.42125
texe[s]      2.073   3.150  11.544
mem[MB]      7.528  36.147 123.922

The tables were computed with Firedrake 2025.4.1. With Firedrake
2026.10.0, all cases pass (16 passed, 4 skipped, in 433 s). eik_min
agrees within 0.02 ms (in ms, 2026.10.0 vs 2025.4.1):

Case     Homogeneous         Heterogeneous
T-2D     166.187  166.193    82.949  82.942
Q-2D     167.703  167.703    83.744  83.744
T-3D     164.686  164.698    82.065  82.070
Q-3D     168.744  168.726    84.375  84.377

In the homogeneous model every solver gives the same frequency with both
versions. In the heterogeneous model the frequencies differ as follows
(in Hz, 2026.10.0 vs 2025.4.1; FEM is the value of all the FEM solvers,
which agree with each other):

Case          FEM              RAYLEIGH
T-2D N2.0     0.50230 0.50230  0.52536 0.52536
T-2D REC      0.45539 0.45539  0.47634 0.47634
Q-2D REC      0.45542 0.45542  0.47619 0.47619
T-3D N2.4     0.52573 0.51202  0.55169 0.53675
T-3D REC      0.43493 0.42207  0.45261 0.43878
Q-3D REC      0.42883 0.41127  0.44576 0.42935

The velocity has one value per cell, evaluated at the cell centroid,
and on the 1/7 km meshes some centroids lie exactly on the interface
x = 0.5. Whether such a cell takes the fast or the slow velocity depends
on round-off, which differs between the versions. In 2D (1/10 km) no
centroid lies on x = 0.5, and the values are identical.

Deviation from the expected value with 2026.10.0 (2025.4.1) and the
tolerance of the test:

Case          FEM (5 %)           RAYLEIGH (9 %)
T-2D N2.0     +0.07 % (+0.07 %)   +4.67 % (+4.67 %)
T-2D REC      -0.16 % (-0.16 %)   +4.43 % (+4.43 %)
Q-2D REC      -0.16 % (-0.16 %)   +4.40 % (+4.40 %)
T-3D N2.4     +3.43 % (+0.73 %)   +8.53 % (+5.60 %)
T-3D REC      +2.16 % (-0.86 %)   +6.32 % (+3.07 %)
Q-3D REC      +0.73 % (-3.39 %)   +4.71 % (+0.85 %)

The tolerances cover both versions. The smallest margins are 0.60 % for
FEM, in the homogeneous T-3D N6.0 case (+4.40 % with both versions), and
0.47 % for RAYLEIGH, in T-3D N2.4 with 2026.10.0.

The ANALYTICAL frequencies of the homogeneous models and of the 2D
heterogeneous models are identical with both versions. In 3D the
heterogeneous c_eq changes with the velocity of the cells on x = 0.5, as
FEM does (in Hz, 2026.10.0 vs 2025.4.1, and deviation from the expected
value, tolerance 9 %):

Case          ANALYTICAL       Deviation
T-3D N2.4     0.52895 0.51162  +4.06 % (+0.65 %)
T-3D REC      0.43428 0.42106  +2.01 % (-1.09 %)
Q-3D REC      0.42305 0.41427  -0.63 % (-2.69 %)

Against the FEM frequency of its own version, ANALYTICAL is within
1.35 % with 2026.10.0 and 0.95 % with 2025.4.1.

With 2026.10.0, LOBPCG reached its tolerance in every case.
```
