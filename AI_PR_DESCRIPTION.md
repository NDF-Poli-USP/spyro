# AI_PR_DESCRIPTION — PR 469 unified (draft, not for commit)

> Temporary, untracked file for the author's review. AI assistance: prepared with
> Claude Code (Anthropic, model Claude Opus 5.5) following the plan of 30/11/2026.
> Nothing was committed, pushed or posted. Work stopped at gate G3b, as the plan
> asks (the time axis of #480 changes the loop's results, section 4.3); **on
> 30/11/2026 the author decided to accept the #480 time axis**, and the work
> went on from there.

## 1. Proposed PR description

**Automatic mesh adaptation and mesh-adaptive FWI on spyro's reduced functional**

This PR adds `spyro.adaptivity`: a two-level pilot that estimates the trace
error of a mesh and localizes it with the UFL-derived adjoint, an automatic
mesh loop (cpw, gradient and adjoint strategies), and a mesh-adaptive FWI
whose controls live on a fixed parameter grid. Every mesh comes from the
`femwavemesh` library, an optional dependency (`spyro[adaptivity]`).

The FWI has no functional of its own. On each mesh the misfit is
`spyro.reduced_functionals.FWIReducedFunctional` (#490) with
`AdjointType.UFL_DERIVED_ADJOINT`, extended with:

- `data_operator`: a linear processing `B_s` of the computed and observed
  traces (zero-phase low-pass filter, then window: `TraceOperator`), applied
  to whole records after the forward, with the adjoint source
  `-B^T W B (d - d_obs) / w`. It generalizes the wave's `misfit_window`, and
  the case without an operator is unchanged;
- the per-shot records of the last evaluation and counters of the forward and
  reverse propagations (audits and cost of the loop).

A new generic control map, `GridReducedFunctional` with `ParameterGrid` and
`GridProjection` (lumped L2 projection, `c_h = A_h m`, `DJ = A_h^T dJ/dc_h`),
composes any reduced functional of the fields with a fixed grid, whichever
adjoint differentiates it. `MeshAdaptiveFWI` drives TAO (`minimize_with_tao`)
on that composition, for the acoustic wave (control `v_p`) and the isotropic
elastic wave (controls `v_s`, optionally `v_p`; density fixed; damping layer,
no PML).

Smaller changes it needs: the pilot builds one wave with every shot; a damping
layer can take a `reference_velocity`, so that its strength does not follow the
model (a dependence on the controls the derivative lacks); `SpyroEnsemble`
keeps an ensemble with the same split (members build different numbers of
waves); array misfits are injected at the receivers by a matrix built once; a
KMV edge quadrature for the centred NRBC.

AI assistance: Claude Code (Anthropic) was used to port and unify the code and
to write tests, under the author's plan; the author reviewed every change.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

## 2. Working copy

- Worktree `.claude/worktrees/pr-469-unified-agent-code-c58b51`, branch
  `claude/pr-469-unified-agent-code-c58b51`, moved (with the author's OK) from
  `main` to `e5dec352` (= `dolci/kmvmesh-adaptive-fwi`, whose ancestor is the PR
  head `origin/dolci/automatic-mesh-adaptation` `0d5d4604`, so a commit here
  fast-forwards the PR).
- The 14 staged files of `fwi-reduced-functional-ufl-27a98a` were applied here
  with `git apply --index` (that worktree untouched); the untracked modules and
  tests were **copied** from the main worktree (`dolci/kmvmesh`, untouched).
- Environment: `~/dev_code/venv-firedrake`, Firedrake 2026.11.0.dev0,
  petsc4py 3.27.0.dev0, pyadjoint-ad 2026.11.0.dev0, femwavemesh 0.2.0
  (`~/dev_code/femwavemesh`, `5c9aff0`). spyro is installed editable from
  `~/dev_code/spyro_public`, so every run here sets `PYTHONPATH` to this
  worktree. **`slepc4py` is not installed** and the new `main` imports it
  (`spyro/solvers/modal/modal_sol.py`); the runs here put a stub `slepc4py`
  (in the session scratchpad, not in the repository) at the end of
  `PYTHONPATH`. The modal solver is not exercised by anything below.

## 3. Changes by phase

### Phase 1 — results out of git
- `git rm -r demos/automatic_mesh_adaptation/results/` (20 files, 11 MB).
- `.gitignore`: `demos/*/results/` and `demos/automatic_mesh_adaptation/references/`
  (the plan's third entry, `demos/mesh_adaptive_fwi/results/`, is covered by the first).
- The demo README cites `results/` only as output paths of its commands; unchanged.

### Phase 2 — meshes only from femwavemesh
- Removed `spyro/adaptivity/mesh_generation.py` (re-exports only).
- `size_fields.py` keeps only `gradient_density` and `adjoint_density`.
- `spyro.adaptivity.__all__`: `AdaptationStrategy`, `AutomaticMeshAdaptation`,
  `LoopParameters`, `MeshAdaptiveFWI`, `MeshPolicy`, `PilotResult`, `Stage`,
  `TwoLevelPilot`, `adjoint_density`, `gradient_density`.
- Demos (`marmousi_automatic_loop.py`, `make_reference.py`) and tests import the
  mesh names from `femwavemesh`; `local_abc.py` docstring updated.
- `test_mesh_names_come_from_femwavemesh` replaced by
  `test_loop_meshes_come_from_femwavemesh` (the loop calls
  `femwavemesh.generate_mesh` with spyro's size `v/(C f)` and counts the DOFs
  Firedrake builds). The mesh tests of the PR stay (they check spyro's boundary
  markers and the KMV count against Firedrake).
- `pyproject.toml`: femwavemesh moved from the mandatory dependencies to the
  extra `adaptivity`, pinned to `git+https://github.com/Ig-dolci/femwavemesh.git@5c9aff0…`;
  `.github/workflows/python-tests.yml` installs it in the three test jobs.
  Adaptivity tests use `pytest.importorskip("femwavemesh")`. `spyro/__init__.py`
  still does not import `spyro.adaptivity`.

Names that no longer exist in `spyro.adaptivity`, with their replacement:

| Removed from `spyro.adaptivity` | Use instead |
|---|---|
| `RectangularDomain`, `generate_mesh`, `read_triangulation`, `local_mesh_size`, `count_kmv_dofs`, `VelocityGrid`, `AdaptiveSizeField`, `size_perturbation`, `mesh_generation.{TOP,BOTTOM,X_MIN,X_MAX,mean_edge_lengths}` | the same names from `femwavemesh` |
| `ParameterGrid`, `GridProjection`, `TraceOperator`, `ObservedData` | `spyro.reduced_functionals` (same behaviour; time axis of #480, see 4.3) |
| `FWIFunctional`, `EnsembleFWIFunctional` | `FWIReducedFunctional` (UFL-derived, `data_operator`) + `GridReducedFunctional`; per mesh, `spyro.adaptivity.fwi_loop.mesh_misfit` |
| `synthesize_observations` | test helper `synthesize` in `tests/on_one_core/test_mesh_adaptive_fwi.py` |
| `paraview.write_vti`, `write_pvd` | `firedrake.VTKFile` (`models.pvd`, iteration as time) |
| `_firedrake_workarounds.speed_up_unique_names` | not needed (see 4.4) |
| `pilot.cell_averaged_velocity`, `TwoLevelPilot(cell_average=…)`, `PilotResult.cell_average_counts`, `--cell-average` | removed (D4) |
| transfer `"sampling"` of `FWIFunctional` | removed; the projection is the only transfer the loop used |

Search before removing (`grep -rn` over `spyro/`, `demos/automatic_mesh_adaptation/`, `tests/`):
`cell_average|GridSampling|FWIFunctional|EnsembleFWIFunctional|synthesize_observations|write_vti|write_pvd|speed_up_unique_names|mesh_generation`
— no remaining use after the changes (only an unrelated, commented-out
`mesh_generation` in `spyro/tools/grid_point_calculator.py` and a test name in
`test_tools.py`). The campaign code in `experiments/` was not searched or edited.

### Phase 3 — pilot and loop on the time axis of #480
The five adaptations of the 27a98a worktree were checked:
- `pilot.py`: `round` for the step count (as `time_io` does) and the record of
  the prolonged coarse states `prolong(n - 1)` for row `n` (row `n` is now the
  state at `n·dt`, computed by forward step `n − 1`). See 4.2 for the evidence.
- `spyro_mpi.py`: the staged change is the reuse of an ensemble with the same
  split (`run_on_master` with `bcast` and the `**kwargs` fix are already on
  `main`). New test `tests/parallel/test_ensemble_reuse.py`.
- `Receivers.py`: injection of array misfits by a matrix built once (and
  `is_local[rid] is not None`). New test `tests/on_one_core/test_receiver_injection.py`.
- `acoustic_solver_construction_no_pml.py` (centred NRBC) and `quadrature.py`
  (KMV edge rule): kept; covered by `test_acoustic_nrbc_nodal.py`.
- `optimization.py`: the staged change is the `record` callback that can stop
  TAO (used by the loop), now called with a fourth argument, TAO's projected
  gradient norm. That broke `run_fwi`'s TAO path (8 tests of
  `test_fwi_reduced_functional.py`: `record() takes 3 positional arguments
  but 4 were given`); `FullWaveformInversion._record_iterate` and the stage
  callback of `_run_fwi_tao` (`spyro/solvers/inversion.py`) now take it and
  ignore it. The `PETSc.TAO.Reason` workaround is **already on
  `main`** (#465), so it was left as is (the installed pyadjoint already reads
  `ConvergedReason`; whether `main` still needs it is outside this PR).
- `cell_average` removed (D4).

### Phase 4 — one FWI, on the #490 functional, acoustic and elastic
- `spyro/reduced_functionals/data_operators.py` (new): `TraceOperator`
  (`apply`, `transpose`, `norm`, `misfit`, vector records), `ObservedData`
  (resampling on a solver's time axis), `time_weights`.
- `spyro/reduced_functionals/control_map.py` (new): `ParameterGrid` (moved),
  `GridProjection` (moved), `ControlMap` protocol, `GridReducedFunctional`.
- `spyro/reduced_functionals/fwi.py`: `_UFLMisfit(data_operator=…)`,
  `records`, `forwards`, `adjoints`; `FWIReducedFunctional.misfit`.
- `spyro/adaptivity/pilot.py`: `_wave(None, mesh)` builds one wave with every
  shot, one per propagation, distributed like `local_shots`.
- `spyro/adaptivity/fwi_loop.py`: `grid_material`, `mesh_misfit`, `MeshMisfit`;
  `MeshAdaptiveFWI(material=…)` for the elastic wave (`initial_model` and
  `bounds` keyed by control), model as `dict` of controls, saved as
  `model_iter<k>.npz` and `models.pvd`; DOF budgets count vector DOFs for the
  elastic wave; the audits use `[::2]` (row `2k` at `dt/2` is `k·dt`) instead
  of `[1::2]`; a damping layer gets the largest upper bound of `v_p` as
  `reference_velocity`. Each TAO block is `minimize_with_tao` on the
  `GridReducedFunctional` of the current mesh (D2, the "or" form): `run_fwi`
  is not changed.
- `spyro/solvers/damping_layer.py`, `spyro/io/boundary_layer_io.py`: optional
  `damping_layer["reference_velocity"]` (default: the model's largest velocity,
  as before). Test in `test_damping_layer.py`.
- Time step stable along the line search: the functional does not set it; the
  wave of each mesh is built at `dt_fraction` of the critical step **at the
  upper bounds** (`mesh_misfit`), as before.
- Tests ported: `test_mesh_adaptive_fwi.py`, `test_fwi_unified_rule.py`,
  `test_acoustic_nrbc_nodal.py` (assertions kept; changes: model as `dict`,
  `[::2]` and `round` for the #480 axis, `.npz`/`models.pvd` for the outputs).
  Removed with the removed code: the `"sampling"` case of the Taylor test, the
  VTI layout test and the two unique-name workaround tests. Added: vector
  `TraceOperator` transpose, `TraceOperator.misfit`, elastic Taylor (`v_s`;
  `v_s` and `v_p`), UFL-derived vs automated gradient on the grid, elastic
  `MeshAdaptiveFWI` smoke (heavy).
- Demo (D7): `demos/mesh_adaptive_fwi/marmousi_fwi.py`, rewritten on the new
  API with `--wave acoustic|elastic`, and `demos/mesh_adaptive_fwi/README.md`.
  Acoustic: as before (fixed water layer, element-wise velocity, audit window
  after the sea floor). Elastic: land window `marmousi_window_elastic_s250.npz`,
  control `v_s` on the grid, `rho` and `v_p` fixed, vertical forces, both
  components, traction-free boundaries inside the damping layer, full traces
  (the elastic setting of the automatic loop). Records follow the #480 axis
  (row `k` at `k·dt`). Dropped from the old demo: `--initial-model`,
  `--convergence-size`, `--reference-mesh` (options of the comparison
  protocol, D7) and the VTI files (`models.pvd` through `VTKFile`). The other
  scripts of `demos/mesh_adaptive_fwi/` stay untracked in `dolci/kmvmesh`.

## 4. Gates and baselines (numbers)

Baselines ran on a snapshot of the `dolci/kmvmesh` working tree (`0c3aa813` +
its uncommitted changes) in the session scratchpad.

### 4.1 B1 — baseline tests (old code)
`pytest test_automatic_mesh_adaptation.py test_mesh_adaptive_fwi.py
test_fwi_unified_rule.py test_acoustic_nrbc_nodal.py`: **64 passed, 7 skipped**
(4 min 40 s). Heavy tests not run on the baseline.

### 4.2 G3a — adjoint identity (`sum eta - sum f(lambda) = -2J`), |ratio + 1|
| Case | Baseline | New |
|---|---|---|
| B2 acoustic, cpw_C2, 3 shots | 1.9e-13, 2.8e-14, 2.1e-13 | 7.8e-14, 8.5e-14, 2.6e-14 |
| B2 elastic, cpw_C2, 3 shots | 1.3e-15, 1.3e-14, 4.4e-14 | 1.1e-15, 2.2e-16, 3.1e-14 |
| quick pilot, acoustic, no/with damping | – | 1.8e-15 / 0.0 |
| quick pilot, elastic, no/with damping | – | 5.6e-16 / 5.3e-15 |

Pairing of the coarse record under #480 (quick pilot cases, same code
otherwise): `prolong(n − 1)` (this branch) closes the identity to ≤ 5.3e-15;
`prolong(n)` (the `dolci/kmvmesh` pairing) misses it by 0.21 (acoustic) and
0.16 (elastic). **G3a passes with `prolong(n − 1)`.**

### 4.3 G2 / G3b — the B2 loop against the baseline (acoustic)
`marmousi_automatic_loop.py --sea-floor-step --discontinuous-velocity
--frequency 3.5 --final-time 1.0 --strategy adjoint --tol 0.05
--max-iterations 2`, 2 MPI processes, model `marmousi_window_s250.npz`.

| | Baseline | New |
|---|---|---|
| initial mesh `cpw_C2_s0.msh` | SHA-256 4b090463907b7978… | **identical** |
| Ê on cpw_C2 (worst shot) | 0.107506408142021 | 0.106757098255631 (−0.70 %) |
| Ê per shot | 0.079674, 0.074584, 0.107506 | 0.079010, 0.078179, 0.106757 |
| adjoint mesh `adjoint_it1_s0.msh` | 6910 DOFs, 1503 steps, Ê 1.204e-3 | **different**: 6844 DOFs, 1432 steps, Ê 1.377e-3 |
| accepted | yes | yes |

**G3b fails** (1e-10 asked). Attribution: running the new code on the old
sample set (final time `N·dt`, row 0 dropped, the window at `(n+1)·dt`)
reproduces the baseline Ê per shot to **5.6e-13, 5.6e-13 and 1.8e-13
relative**. The forward is the same; the whole difference is the time axis of
#480: the record now holds the states at `0, dt, …, (N−1)dt` instead of
`dt, …, N·dt`, and the window is evaluated one step earlier. Different trace
errors and indicators give a different density, hence a different adjoint
mesh. This changes results of the article. **Decision of the author
(30/11/2026): accept the #480 time axis**; the loop's results are to be
regenerated with it.

### 4.4 Firedrake workaround (`speed_up_unique_names`)
Creating 10 000 assembled cofunctions and 10 000 functions with the current
Firedrake, without the patch: 1000 more objects cost 1.85 s after 9000, against
2.23 s for the first 1000 (with the patch: 1.73 s and 2.11 s). The cost no
longer grows with the number of objects, so the linear name search the patch
avoided is not triggered any more, and the workaround was dropped with its
tests. The benchmark creates the objects directly, not through a long reverse
sweep; the heavy loop tests below are the end-to-end check.

### 4.5 B3 — old `FWIFunctional` vs the new chain (acoustic)
Same tree (new `main`), same mesh (cpw 3), same `dt` (0.7 of the critical step
at the upper bound, 3.5201e-3 s, 171 steps), same observed data synthesized on
that mesh at that `dt` (so the old `(n+1)·dt` resampling is the identity):

| Case | J relative | gradient on grid, relative |
|---|---|---|
| no filter, projection | 4.1e-16 | 3.5e-15 |
| 6 Hz filter, projection | 3.2e-15 | 9.7e-15 |
| no filter, nodal sampling | 3.0e-16 | 3.4e-15 |

(asked: 1e-12 and 1e-10). Against the old code on the **old** `main` the
comparison has the same time-axis difference as 4.3; it was not repeated.

### 4.6 B2 elastic
`--wave elastic --abc none --damping-reflection 1e-3`, the other options as in
4.3, 3 processes:

| | Baseline | New |
|---|---|---|
| initial mesh `cpw_C2_s0.msh` (18 992 DOFs) | SHA-256 66d8eb60eeb5ddce… | **identical** |
| Ê on cpw_C2 (worst shot) | 0.0444715446793 | 0.0444642747924 (−1.6e-4 relative) |
| adjoint mesh `adjoint_it1_s0.msh` | 21 928 DOFs, 2687 steps, Ê 0.0153320 | 21 928 DOFs, 2688 steps (`round` instead of `int`), Ê 0.0153327; different coordinates |
| accepted | yes | yes |

The elastic error uses the full traces, so only the ends of the record move
with the #480 axis, hence the smaller difference than in the acoustic case.

## 5. Tests run (new code, this worktree)

| Command | Result |
|---|---|
| `pytest tests/on_one_core/test_automatic_mesh_adaptation.py` (after phase 2) | 9 passed, 6 skipped (heavy) |
| `pytest test_acoustic_nrbc_nodal.py test_fwi_unified_rule.py test_automatic_mesh_adaptation.py test_damping_layer.py` | 44 passed, 6 skipped |
| `pytest tests/on_one_core/test_mesh_adaptive_fwi.py` (fast set) | 26 passed in two runs (17 + the 9 after fixing the UFL-vs-automated test to one source) |
| `pytest tests/on_one_core/test_damping_layer.py` | 3 passed |
| `pytest tests/on_one_core/test_receiver_injection.py`, serial and `mpiexec -n 2` | 1 passed each |
| `mpiexec -n 2 pytest tests/parallel/test_ensemble_reuse.py` | 1 passed |
| `pytest test_free_surface.py test_misfit_window.py test_gradient_2d.py` | 8 passed, **2 failed**: `test_gradient_2d.py::test_gradient[IMPLEMENTED_ADJOINT, UFL_DERIVED_ADJOINT]`, `TypeError` in `spyro/plots/general_plots.py:171`; **the same 2 fail on a clean `git archive` of `e5dec352`**: pre-existing, not touched here |
| `pytest test_fwi_reduced_functional.py test_ufl_checkpointing.py` | 109 passed, **8 failed** (`run_fwi` callbacks with three arguments, see Phase 3); after the fix in `inversion.py`, the 8 rerun: **8 passed** (26 min) |
| `SPYRO_HEAVY_TESTS=1 pytest -k test_mesh_adaptive_fwi_reduces_misfit` | 1 passed (15 min 32 s) |
| `SPYRO_HEAVY_TESTS=1 pytest -k test_elastic_mesh_adaptive_fwi` (two stages, a mesh change) | 1 passed (13 min 35 s) |
| after formatting: `pytest test_mesh_adaptive_fwi.py test_fwi_unified_rule.py test_acoustic_nrbc_nodal.py test_automatic_mesh_adaptation.py test_damping_layer.py test_receiver_injection.py` | 69 passed, 8 skipped (heavy) |
| after formatting: `mpiexec -n 2 pytest tests/parallel/test_ensemble_reuse.py tests/on_one_core/test_receiver_injection.py` | 2 passed |
| `python -m flake8 spyro tests test_integration` (`make lint`), also on both demo folders | clean |
| demo, reduced acoustic (`--sources 2 --receivers 21 --frequency 3 --final-time 1.6 --degree 2 --grid-spacing 0.1`, 2 processes): `--prepare`, then `--strategy adjoint --iterations 3` | ran: starting model accepted (largest shift 11 ms); 3 iterations on an adapted mesh of 6141 DOFs, J 1.84e-4 → 1.46e-4, RMS error of `v_p` 0.081 → 0.068. A first try at 0.8 s stopped at the check of the noise level: the audit window (after the sea-floor reflection plus 0.12 s) starts after 0.8 s, so the level was zero |
| demo, reduced elastic (`--wave elastic --sources 2 --receivers 21 --frequency 3 --final-time 0.8 --degree 2 --grid-spacing 0.1`, 2 processes): `--prepare`, then `--strategy adjoint --iterations 3` | ran: prepare 14 998 DOFs, starting model accepted (largest shift 18 ms); 3 iterations on an adapted mesh of 6106 DOFs, J 4.17e-4 → 3.59e-4, RMS error of `v_s` 0.0597 → 0.0589 |

Taylor rates (all > 1.9 asserted): acoustic Q1 without filter and DG0 with a
6 Hz filter; fixed water layer, continuous and broken velocity; centred NRBC,
continuous and broken; elastic `v_s` and `v_s`+`v_p` with window and filter.
UFL-derived vs automated adjoint on the grid: J to 1e-12, gradient to 1e-8
(asserted, one shot).

## 6. Pending and concerns

1. G3b: the author accepted the #480 time axis; the loop's (and the FWI's)
   results of the article must be regenerated with this code.
2. The acoustic demo was not compared with a run of the old code (accepted
   meshes and misfit history at 1e-6): with the #480 axis accepted, the two
   differ by construction, as in 4.3. The elastic demo makes two choices the
   plan left open: the starting `v_s` is the Gaussian smoothing of the true
   slowness (`--sigma`), and the lower bound is `--lower-factor` (0.9) of the
   smallest true `v_s`.
   The two heavy loop tests ran before a last change to `MeshAdaptiveFWI._audit`
   that only counts the construction forward in the audit's work.
3. Formatting (with the author's OK, `black` 26.10.1, `ruff` 0.17.6 and
   `pydocstringformatter` 1.0.0 in a scratch venv; the pipeline of
   `make format FILE=...` on copies with `pyproject.toml`):
   - files new to the PR (`control_map.py`, `data_operators.py`,
     `fwi_loop.py`, the new and ported tests, `marmousi_fwi.py`) are entirely
     `make format` output, with `ruff` clean; the docstrings `ruff` flagged
     (D301, D401, D205) were fixed by hand, the D301 ones made raw with the
     same string value;
   - in the files that already existed, only the hunks touching lines changed
     since `e5dec352` were taken from the formatted copy (that includes the
     staged lines brought from `dolci/kmvmesh`); a second pass changes
     nothing; `ruff` finds nothing on those lines;
   - two slices were written as named `slice` objects, because `black`'s
     `a[i + 1 :]` fails the repository's flake8 (E203 is not ignored).
4. **CI**: the femwavemesh repository must be reachable from CI for the pinned
   install; not checked from here. `slepc4py` is missing in the local venv.
5. The construction of `FWIReducedFunctional` evaluates it once; the loop
   reuses that evaluation (`MeshMisfit.evaluate` skips a model it has already
   evaluated) and counts it in the audit's work. A functional first built in a
   TAO block (not after an audit) has its construction forward outside the
   block's work; in the loop the coarse functional is normally built by the
   audit that precedes the block. Work figures were not compared with the old
   loop.
6. Elastic + automated adjoint: the tape records a spatially parallel
   multi-source wave as one propagation (all sources together), unlike the
   UFL-derived path; the comparison test uses one shot. Not investigated
   further (outside this PR).
7. `test_gradient_2d.py` fails on the PR head with this Firedrake
   (`general_plots.py`), unrelated to this work.
