# Complete documentation of `test_modal`

Source: [`tests/on_one_core/test_modal_analytical_solver.py`](../on_one_core/test_modal_analytical_solver.py) (function `test_modal`).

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
Theoretical eik_min: 166.667 ms in the homogeneous model and 83.333 ms in
the heterogeneous one, on x = 0 (see test_modal_solvers.py). Every listed
f_est converges without retries with Firedrake 2025.4.1. The marked f_est
(*) is the one used by the fixture: the value with the smallest relative
error abs(eik_min - eik_thr) / eik_thr among those that converge without
retries with every supported Firedrake version (2025.4.1 and 2026.10.0), as
in test_eikonal.py. It equals the f_est of test_modal_solvers.py, whose
meshes are the same. #: converges with 2025.4.1 but not with 2026.10.0, where
the solver retries with the next f_est.

In the RESULTS tables, the first ANALYTICAL row is the result of the
test: fitting_c is optimized with SLSQP from (0, 0, 0, 0), iter is the
number of evaluations of the objective, and texe/pmem cover the whole
optimization. The equivalent velocities are computed once per model (see
run_modal). The second ANALYTICAL row (usr) uses the fitting_c of the
fixture, without optimization ((0, 0, 0, 0) for the homogeneous
models). The KRYLOVSCH and RAYLEIGH rows are references, which the test
does not run (n/a: no optimization). fnum, fana and fray are the FEM,
optimized ANALYTICAL and RAYLEIGH frequencies. texe and pmem are the
runtime and the peak memory traced by Python, measured serially on one
core with Firedrake 2025.4.1 and the compilation caches already filled.


The fitting_c of the fixture, used without optimization in the usr rows,
are those calibrated in test_modal_solvers.py, (-0.5, 0.3, -1.5, -0.9)
in 2D and (-0.9, 0.3, -2.1, -1.5) in 3D. The heterogeneous models of
both tests are the same, and the heterogeneous usr rows are within
0.95 % of fnum. The homogeneous models use (0, 0, 0, 0), the default of
the analytical solver. The optimized fitting_c, found for each model
separately, give fana within 0.18 % of fexp, the expected value of the
test, in the heterogeneous models. They
differ from the calibrated ones, since four parameters are fitted to a
single frequency and many values do so. The objective
(f - 0.95 fexp) (f - 1.05 fexp) is smallest at f = fexp, and SLSQP stops
at the first values that reach it within its tolerance.

Heterogeneous results with Firedrake 2025.4.1 (frequencies in Hz):

Case        fnum      fana (optimized)   fana (usr)
T-2D N2.0   0.50230   0.50225            0.49753
T-2D REC    0.45539   0.45644            0.45256
Q-2D REC    0.45542   0.45694            0.45832
T-3D N2.4   0.51202   0.50852            0.51162
T-3D REC    0.42207   0.42590            0.42106
Q-3D REC    0.41127   0.42592            0.41427

Of the homogeneous models, the hypershape layers move away from
(0, 0, 0, 0): T-2D N2.5 to (0.011, 0.010, -0.025, -0.130), which takes
fana from 0.52430 Hz to 0.50854 Hz (fexp = 0.50853 Hz), and T-3D N6.0 to
(0.010, 0.012, -0.101, -0.047), which takes fana from 0.51628 Hz to
0.50130 Hz (fexp = 0.50139 Hz). The rectangular layers stop after the
first gradient (iter = 5: one evaluation and four finite differences):
with an identity initial Hessian the first step of SLSQP is -g, and
SLSQP takes the start as converged when the predicted change |g|^2 is
below ftol = 1e-5. In the rectangular layers, (0, 0, 0, 0) already gives
fexp within 0.03 %, so the gradient is nearly zero (|g|^2 <= 1.6e-9).

===================================================
Natural Frequency for 2D model Δx = 100m - Ele = T
===================================================

*EIKONAL HOMOGENEOUS
eik_min = 166.667 ms (Theoretical value)
f_est  eik[ms]
 0.01  128.447
 0.02  145.478
 0.03  154.439
 0.04  159.731
 0.05  163.373
 0.06  166.193*
 0.07  168.555

*RESULTS HOMOGENEOUS (usr: without optimization)
Frequency[Hz]    N2.5 iter      (texe/pmem)     REC iter      (texe/pmem)
ANALYTICAL    0.50854   20 (0.429s/1.462MB) 0.46875    5 (0.227s/0.629MB)
ANALYTICAL    0.52430  usr (0.197s/1.313MB) 0.46875  usr (0.158s/0.433MB)
KRYLOVSCH_CG  0.51046  n/a (0.043s/0.095MB) 0.46875  n/a (0.092s/0.120MB)
RAYLEIGH      0.51084  n/a (0.208s/1.145MB) 0.46875  n/a (0.262s/1.276MB)

*ANALYTICAL
   Case     N2.5*     REC*
fnum[Hz]  0.51046  0.46875
fana[Hz]  0.50854  0.46875
fray[Hz]  0.51084  0.46875

*FITTING_C (optimized: SLSQP from (0, 0, 0, 0); usr: fixture)
Case  Approach      fc1     fc2     fp1     fp2
N2.5  optimized   0.011   0.010  -0.025  -0.130
N2.5  usr         0.000   0.000   0.000   0.000
REC   optimized   0.000   0.000   0.000   0.000
REC   usr         0.000   0.000   0.000   0.000

*EIKONAL HETEROGENEOUS
eik_min = 83.333 ms (Theoretical value)
f_est  eik[ms]
 0.01   66.836
 0.02   73.308
 0.03   77.178
 0.04   79.680
 0.05   81.498
 0.06   82.942*
 0.07   84.160
 0.08   85.233

*RESULTS HETEROGENEOUS (usr: without optimization)
Frequency[Hz]    N2.0 iter      (texe/pmem)     REC iter      (texe/pmem)
ANALYTICAL    0.50225   30 (0.776s/2.693MB) 0.45644   35 (0.762s/2.395MB)
ANALYTICAL    0.49753  usr (0.380s/1.834MB) 0.45256  usr (0.381s/1.762MB)
KRYLOVSCH_CG  0.50230  n/a (0.058s/0.123MB) 0.45539  n/a (0.078s/0.135MB)
RAYLEIGH      0.52536  n/a (0.186s/1.162MB) 0.47634  n/a (0.314s/1.504MB)

*ANALYTICAL
   Case     N2.0*     REC*
fnum[Hz]  0.50230  0.45539
fana[Hz]  0.50225  0.45644
fray[Hz]  0.52536  0.47634

*FITTING_C (optimized: SLSQP from (0, 0, 0, 0); usr: fixture)
Case  Approach      fc1     fc2     fp1     fp2
N2.0  optimized   0.245   0.038   0.000  -0.551
N2.0  usr        -0.500   0.300  -1.500  -0.900
REC   optimized   0.561   0.172  -0.631   0.000
REC   usr        -0.500   0.300  -1.500  -0.900

===================================================
Natural Frequency for 2D model Δx = 100m - Ele = Q
===================================================

*EIKONAL HOMOGENEOUS
eik_min = 166.667 ms (Theoretical value)
f_est  eik[ms]
 0.01  129.509
 0.02  151.709
 0.03  159.931
 0.04  164.457
 0.05  167.703*
 0.06  170.399
 0.07  172.805

*RESULTS HOMOGENEOUS (usr: without optimization)
Frequency[Hz]     REC iter      (texe/pmem)
ANALYTICAL    0.46875    5 (0.203s/0.623MB)
ANALYTICAL    0.46875  usr (0.130s/0.453MB)
KRYLOVSCH_CG  0.46875  n/a (0.052s/0.103MB)
RAYLEIGH      0.46875  n/a (0.198s/1.325MB)

*ANALYTICAL
   Case      REC*
fnum[Hz]  0.46875
fana[Hz]  0.46875
fray[Hz]  0.46875

*FITTING_C (optimized: SLSQP from (0, 0, 0, 0); usr: fixture)
Case  Approach      fc1     fc2     fp1     fp2
REC   optimized   0.000   0.000   0.000   0.000
REC   usr         0.000   0.000   0.000   0.000

*EIKONAL HETEROGENEOUS
eik_min = 83.333 ms (Theoretical value)
f_est  eik[ms]
 0.01   65.002
 0.02   75.811
 0.03   79.845
 0.04   82.101
 0.05   83.744*
 0.06   85.118
 0.07   86.345
 0.08   87.480

*RESULTS HETEROGENEOUS (usr: without optimization)
Frequency[Hz]     REC iter      (texe/pmem)
ANALYTICAL    0.45694   35 (0.910s/3.252MB)
ANALYTICAL    0.45832  usr (0.367s/2.488MB)
KRYLOVSCH_CG  0.45542  n/a (0.061s/0.127MB)
RAYLEIGH      0.47619  n/a (0.201s/1.538MB)

*ANALYTICAL
   Case      REC*
fnum[Hz]  0.45542
fana[Hz]  0.45694
fray[Hz]  0.47619

*FITTING_C (optimized: SLSQP from (0, 0, 0, 0); usr: fixture)
Case  Approach      fc1     fc2     fp1     fp2
REC   optimized   0.056   0.963  -0.877   0.000
REC   usr        -0.500   0.300  -1.500  -0.900

===================================================
Natural Frequency for 3D model Δx = 150m - Ele = T
===================================================

*EIKONAL HOMOGENEOUS
eik_min = 166.667 ms (Theoretical value)
f_est  eik[ms]
 0.02  146.002
 0.03  153.839
 0.04  159.016
 0.05  164.698*
 0.06  170.789

*RESULTS HOMOGENEOUS (usr: without optimization)
Frequency[Hz]    N6.0 iter       (texe/pmem)     REC iter       (texe/pmem)
ANALYTICAL    0.50130   21 (0.912s/ 4.669MB) 0.47741    5 (0.565s/ 2.399MB)
ANALYTICAL    0.51628  usr (0.594s/ 4.691MB) 0.47741  usr (0.479s/ 2.475MB)
KRYLOVSCH_CH  0.52345  n/a (2.824s/ 0.114MB) 0.47727  n/a (4.321s/ 0.113MB)
RAYLEIGH      0.52678  n/a (2.074s/36.177MB) 0.47727  n/a (2.109s/43.242MB)

*ANALYTICAL
   Case     N6.0*     REC*
fnum[Hz]  0.52345  0.47727
fana[Hz]  0.50130  0.47741
fray[Hz]  0.52678  0.47727

*FITTING_C (optimized: SLSQP from (0, 0, 0, 0); usr: fixture)
Case  Approach      fc1     fc2     fp1     fp2
N6.0  optimized   0.010   0.012  -0.101  -0.047
N6.0  usr         0.000   0.000   0.000   0.000
REC   optimized   0.000   0.000   0.000   0.000
REC   usr         0.000   0.000   0.000   0.000

*EIKONAL HETEROGENEOUS
eik_min = 83.333 ms (Theoretical value)
f_est  eik[ms]
 0.03   75.962
 0.04   78.971
 0.05   82.070*
 0.06   85.267

*RESULTS HETEROGENEOUS (usr: without optimization)
Frequency[Hz]    N2.4 iter        (texe/pmem)     REC iter        (texe/pmem)
ANALYTICAL    0.50852   35 ( 1.410s/ 4.770MB) 0.42590   35 ( 1.380s/ 5.092MB)
ANALYTICAL    0.51162  usr ( 1.016s/ 3.703MB) 0.42106  usr ( 0.781s/ 4.647MB)
KRYLOVSCH_GH  0.51202  n/a ( 5.927s/ 0.130MB) 0.42207  n/a (10.709s/ 0.105MB)
RAYLEIGH      0.53675  n/a ( 2.888s/60.829MB) 0.43878  n/a ( 4.197s/95.368MB)

*ANALYTICAL
   Case     N2.4*     REC*
fnum[Hz]  0.51202  0.42207
fana[Hz]  0.50852  0.42590
fray[Hz]  0.53675  0.43878

*FITTING_C (optimized: SLSQP from (0, 0, 0, 0); usr: fixture)
Case  Approach      fc1     fc2     fp1     fp2
N2.4  optimized   0.158   0.662  -0.170  -0.998
N2.4  usr        -0.900   0.300  -2.100  -1.500
REC   optimized   0.162   0.837  -1.002  -0.001
REC   usr        -0.900   0.300  -2.100  -1.500

===================================================
Natural Frequency for 3D model Δx = 150m - Ele = Q
===================================================

*EIKONAL HOMOGENEOUS
eik_min = 166.667 ms (Theoretical value)
f_est  eik[ms]
 0.02  138.931#
 0.03  142.020
 0.04  146.427
 0.05  151.578
 0.06  157.112
 0.07  162.852
 0.08  168.726*
 0.09  174.708

*RESULTS HOMOGENEOUS (usr: without optimization)
Frequency[Hz]     REC iter       (texe/pmem)
ANALYTICAL    0.47741    5 (0.671s/ 3.347MB)
ANALYTICAL    0.47741  usr (0.594s/ 3.243MB)
KRYLOVSCH_GG  0.47727  n/a (1.478s/ 0.130MB)
RAYLEIGH      0.47727  n/a (1.869s/19.131MB)

*ANALYTICAL
   Case      REC*
fnum[Hz]  0.47727
fana[Hz]  0.47741
fray[Hz]  0.47727

*FITTING_C (optimized: SLSQP from (0, 0, 0, 0); usr: fixture)
Case  Approach      fc1     fc2     fp1     fp2
REC   optimized   0.000   0.000   0.000   0.000
REC   usr         0.000   0.000   0.000   0.000

*EIKONAL HETEROGENEOUS
eik_min = 83.333 ms (Theoretical value)
f_est  eik[ms]
 0.02   69.442
 0.03   70.974
 0.04   73.179
 0.05   75.766
 0.06   78.548
 0.07   81.431
 0.08   84.377*
 0.09   87.376

*RESULTS HETEROGENEOUS (usr: without optimization)
Frequency[Hz]     REC iter       (texe/pmem)
ANALYTICAL    0.42592   35 (1.496s/ 8.576MB)
ANALYTICAL    0.41427  usr (1.495s/ 8.085MB)
KRYLOVSCH_GG  0.41127  n/a (4.660s/ 0.143MB)
RAYLEIGH      0.42935  n/a (2.902s/38.513MB)

*ANALYTICAL
   Case      REC*
fnum[Hz]  0.41127
fana[Hz]  0.42592
fray[Hz]  0.42935

*FITTING_C (optimized: SLSQP from (0, 0, 0, 0); usr: fixture)
Case  Approach      fc1     fc2     fp1     fp2
REC   optimized   0.163   0.777  -0.943  -0.001
REC   usr        -0.900   0.300  -2.100  -1.500

The tables were computed with Firedrake 2025.4.1. With Firedrake
2026.10.0 all 12 cases pass (12 passed, 4 skipped, in 48 s), and every
marked f_est converges without retries. eik_min agrees within 0.02 ms (in
ms, 2026.10.0 vs 2025.4.1):

Case     Homogeneous         Heterogeneous
T-2D     166.187  166.193    82.949  82.942
Q-2D     167.703  167.703    83.744  83.744
T-3D     164.686  164.698    82.065  82.070
Q-3D     168.744  168.726    84.375  84.377

With 2026.10.0, f_est = 0.02 does not converge for Q-3D homogeneous
(marked # in its Eikonal table).

Optimized ANALYTICAL with 2026.10.0 vs 2025.4.1 (fitting_c; fana in Hz):

Case       Version    fitting_c                          fana
T-2D N2.5  2026.10.0  ( 0.011,  0.004, -0.025, -0.128)  0.50928
           2025.4.1   ( 0.011,  0.010, -0.025, -0.130)  0.50854
T-2D N2.0  2026.10.0  ( 0.245,  0.038,  0.000, -0.551)  0.50225
           2025.4.1   ( 0.245,  0.038,  0.000, -0.551)  0.50225
T-2D REC   2026.10.0  ( 0.561,  0.172, -0.631,  0.000)  0.45644
           2025.4.1   ( 0.561,  0.172, -0.631,  0.000)  0.45644
Q-2D REC   2026.10.0  ( 0.056,  0.963, -0.877,  0.000)  0.45694
           2025.4.1   ( 0.056,  0.963, -0.877,  0.000)  0.45694
T-3D N6.0  2026.10.0  ( 0.010,  0.020, -0.102, -0.048)  0.50116
           2025.4.1   ( 0.010,  0.012, -0.101, -0.047)  0.50130
T-3D N2.4  2026.10.0  ( 0.181,  0.706, -0.185, -1.078)  0.50865
           2025.4.1   ( 0.158,  0.662, -0.170, -0.998)  0.50852
T-3D REC   2026.10.0  ( 0.180,  0.910, -1.093, -0.001)  0.42600
           2025.4.1   ( 0.162,  0.837, -1.002, -0.001)  0.42590
Q-3D REC   2026.10.0  ( 0.174,  0.829, -1.006, -0.001)  0.42598
           2025.4.1   ( 0.163,  0.777, -0.943, -0.001)  0.42592

The homogeneous rectangular layers keep (0, 0, 0, 0) and the same
frequency with both versions. The 2D heterogeneous results are
identical. In 3D the velocity of the cells whose centroid lies on
x = 0.5 depends on round-off (see test_modal_solvers.py), so c_eq and the
optimized fitting_c differ, and both fits end within 0.10 % of the
expected values. In the homogeneous hypershape layers (T-2D N2.5 and
T-3D N6.0), c_eq = c_eqref at (0, 0, 0, 0), so both terms of the max in
c_ref are equal and the finite-difference gradient depends on round-off:
SLSQP takes a slightly different path, and both results are within
0.15 % of the expected value.
```
