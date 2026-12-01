# Automatic mesh adaptation to a trace-error tolerance

`marmousi_automatic_loop.py` builds a sequence of KMV meshes until the
estimated relative trace error of the worst shot falls below
`theta * tol`. The estimate is a two-level pilot: the forward problem is
solved on the mesh and on its uniform refinement with the same time step,
and the receiver traces are compared in a time window.

Three strategies choose the next mesh (module `spyro.adaptivity`):

| strategy   | next mesh                                                                 |
|------------|---------------------------------------------------------------------------|
| `cpw`      | uniform cells per wavelength, raised by the predicted budget growth       |
| `gradient` | budget redistributed by the smoothed squared velocity gradient            |
| `adjoint`  | budget redistributed by the dual-weighted residual of the trace error     |

The adjoint indicator uses spyro's UFL-derived implemented adjoint: the
residual of one refined time step is differentiated with respect to its
three states and the exact discrete adjoint is integrated backwards, with the
windowed trace misfit at the receivers. The residual of the prolonged coarse
trajectory, weighted by those adjoints, is localized on the refined cells.
The pilot reports the identity `sum(eta_K) - sum(f(lambda)) = -2 J`, exact to
round-off.

## Running

The velocity window is the `.npz` of the KMV4 calibration study
(`vp[ix, idepth]` in km/s, `x_origin`, `h`):

```bash
mpiexec -n 4 python marmousi_automatic_loop.py --model marmousi_window.npz \
    --strategy adjoint --tol 0.05 --output results/adjoint_tol0p05
```

`--strategy cpw` and `--strategy gradient` run the same loop. The report
`report_<strategy>.json` lists every pilot (mesh, DOFs, error per shot,
growth, cost in DOF-steps and wall time) and the accepted mesh.

### Elastic wave

`--wave elastic` uses spyro's isotropic elastic solver on a land window (the
water removed, the sea floor as the traction-free top), with `vp` and `vs` as
the material parameters and the density fixed. The window comes from
`make_elastic_window.py` of the calibration study (`vp`, `vs`, `rho`,
`z_top_km`). Sources are vertical point forces, the traces are both
displacement components, the error uses the full traces and the meshes are
sized by `vs`:

```bash
mpiexec -n 4 python marmousi_automatic_loop.py --wave elastic \
    --model marmousi_window_elastic_s250.npz --frequency 3.5 \
    --damping-reflection 1e-3 --strategy adjoint --tol 0.05 \
    --output results/elastic_s250_3p5hz
```

With the slow shear velocity under the sea floor (about 0.3 km/s) an
elastic mesh has about ten times the degrees of freedom of the acoustic one
at the same cells per wavelength, and a time step about four times smaller.

### Real error against a reference

The loop accepts a mesh on the two-level estimate. `validate_against_reference.py`
measures the real trace error of the accepted meshes against an independent
reference. Without a reference from another code (the acoustic case has the
calibration study's U5m), `make_reference.py` builds one with spyro on a fine
uniform-CPW mesh. Two references bound the error of the finer one:

```bash
for C in 4 6; do
  mpiexec -n 4 python make_reference.py --wave elastic \
      --model marmousi_window_elastic_s250.npz --frequency 3.5 \
      --damping-reflection 1e-3 --cpw $C --output references/elastic_C$C.npz
done
mpiexec -n 4 python validate_against_reference.py --wave elastic \
    --model marmousi_window_elastic_s250.npz --frequency 3.5 \
    --damping-reflection 1e-3 --reference references/elastic_C6.npz \
    --cases production --meshes references/elastic_C4.msh results/*/meshes/*.msh \
    --report results/validation_elastic.json
```

### 3D: the SEG/EAGE Salt window

`salt3d_automatic_loop.py` runs the 3D acoustic cases of the article's matrix
in spyro: KMV3 tetrahedra (with the permutation-invariant basis of
`spyro.utils.kmv3_tetrahedron`), the two-level pilot and the loop of
`AutomaticMeshAdaptation3D` with the rules of the v4 loop in `d = 3`. The
meshes come from femwavemesh in `(x, y, z)` and are read in spyro's
`(z, x, y)` (`spyro.adaptivity.axes`). The two Salt models
(`salt_s250_x6p9_y4p4_d2p4.npz` and `salt_true_x6p6_y4p1_d2p7.npz`) are read
from `--model-dir`; they are not part of spyro. Nine sources on a 3 x 3 grid,
225 receivers, whole traces of the receivers 250 m or more from the source:

```bash
mpiexec -n 36 python salt3d_automatic_loop.py --model-dir data \
    --case suavizado --frequency 5 --final-time 2.5 --strategy adjoint \
    --tol 0.05 --spatial 12 --checkpoint-snapshots 300 \
    --output results/s250_5hz_adjoint
```

`--checkpoint-snapshots` checkpoints each coarse forward (a mixed schedule
of `checkpoint_schedules`) instead of keeping all its states, which at about
640 000 DOFs and 15 000 steps would take some 75 GB per shot.
`--article-v4` repeats the decisions of the article's phase 5 (nodal
velocity, no choice of `q`, no correction refinement). The script keeps the
TSFC kernels in a cache of its own (`--kernel-cache`): a KMV3 tetrahedral
kernel compiled without the corrected basis would otherwise be reused.

## Notes

- Positions are local: `x` starts at the left end of the absorbing pad,
  because spyro requires `0 <= x <= length_x`.
- The top is a pressure-free surface (`u = 0`), as in the calibration study;
  `--rigid-top` uses the natural (Neumann) condition. The bottom and sides
  carry spyro's first-order non-reflecting conditions;
  `--damping-reflection 1e-3` adds the calibration study's quadratic damping
  layer in the pad.
- The adjoint is computed only when a new mesh will be built: it is skipped
  when the pilot accepts the mesh and on the last allowed iteration. The
  forward-only pilot of the initial phase is reused by the first iteration
  when no indicator is needed.
- The adjoint is spyro's implemented adjoint: the refined solver run
  backwards with the misfit injected at the receivers, without a gradient.
  The indicator is accumulated as it runs, so no adjoint trajectory and no
  refined forward state are kept; the coarse states, which the indicator needs
  at every step, are all kept in memory, unless the pilot checkpoints them
  (`checkpoint_snapshots` of `TwoLevelPilot`; the 3D demo's
  `--checkpoint-snapshots`). `--no-progress-bar` hides its progress bar.
- `--accumulate-every k` accumulates the indicator every `k` steps (cheaper,
  approximate); the default `1` is exact.

AI assistance: implemented with Claude (Anthropic).
