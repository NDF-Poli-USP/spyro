# run_fwi with the UFL-derived adjoint: one FWIReducedFunctional for both adjoints, with checkpointing

> Temporary, untracked file (AGENTS.md "Required deliverables"). Proposed PR
> description, prepared with AI assistance (Claude Code, model Claude Opus 5.5)
> at the researcher's request; to be reviewed, edited and submitted by a human.
> Nothing was committed, pushed or opened on GitHub.

**Base:** stacked on #346 (`dolci/implemented_adj`, f7b7f0e0), which is not in
`main` yet. Local branch: `dolci/fwi-reduced-functional` (uncommitted changes).

## Summary

`run_fwi` now runs the acoustic and the isotropic elastic FWI with the adjoint
derived by UFL differentiation of the forward residual
(`AdjointType.UFL_DERIVED_ADJOINT`), on the same PETSc TAO path as the
automated adjoint. Both adjoints differentiate one new reduced functional,
`spyro.reduced_functionals.FWIReducedFunctional`, so the optimizer, the bounds,
the stages, the ensemble (shot) reduction, the record of the iterates and the
checkpointing settings are the same code for both. Checkpointing works for both
adjoints, including with stages and with shots in parallel.

```python
rf = fwi.reduced_functional(adjoint_type=AdjointType.UFL_DERIVED_ADJOINT,
                            checkpointing=True, snapshots=20)
rf_vs = rf.partial([ElasticMaterialParameter.S_WAVE_VELOCITY])     # one stage
solution = minimize_with_tao(rf_vs, bounds=..., comm=fwi.comm.comm,
                             options={"tao_max_it": 10})
rate = taylor_test(rf, m, h)

fwi.run_fwi(adjoint_type=AdjointType.UFL_DERIVED_ADJOINT,
            adjoint_options={"checkpointing": True, "snapshots": 20},
            stages=[...], vmin=[...], vmax=[...], maxiter=20)
```

### Support table

| `adjoint_type` | optimizer | media | stages | checkpointing |
|---|---|---|---|---|
| `IMPLEMENTED_ADJOINT` (hand-derived) | scipy L-BFGS-B (unchanged) | acoustic | no | no |
| `AUTOMATED_ADJOINT` | TAO / BQNLS | acoustic, isotropic elastic | yes | tape schedule: `snapshots=None` single memory, `N` Mixed |
| `UFL_DERIVED_ADJOINT` | TAO / BQNLS | acoustic, isotropic elastic, **no PML** | yes | forward replay, same rule; also `storage` RAM/DISK, `scratch`, `store_forward` |

## Changes

- **`spyro/reduced_functionals/fwi.py` (new)** — `FWIReducedFunctional(AbstractReducedFunctional)`:
  - `AUTOMATED_ADJOINT`: delegates to the tape's `EnsembleReducedFunctional`
    (`create_reduced_functional`, or `create_partial_reduced_functional` for a
    partial); no behaviour change.
  - `UFL_DERIVED_ADJOINT`: no tape. An evaluation writes the controls into the
    wave and runs the forward of each propagation this ensemble member owns;
    J is the same trapezoidal rule the tape records. The derivative runs the
    UFL-derived reverse sweep per propagation and returns `Cofunction`s
    (`apply_riesz=True` applies the control's L² Riesz map, as pyadjoint does).
    Summed over the ensemble by an `EnsembleReducedFunctional` subclass that is
    given the local functional (the `EnsembleFWIFunctional` pattern).
  - `partial(active)`, `label(values)`, `value`, `settings(adjoint_type)`,
    `from_wave(...)`; `tlm`/`hessian` raise `NotImplementedError`.
  - Controls of the UFL backend are copies of the wave's fields behind
    pyadjoint `Control`s, so `Control.update` moves them as it moves a tape's;
    a functional and its partials share them and the stored forward, as the
    tape is shared.
  - `store_forward=False` keeps nothing at evaluation and re-runs each
    propagation's forward right before its reverse sweep (one propagation held
    at a time, one more forward per propagation).
- **`spyro/solvers/inversion.py`**
  - new public `FullWaveformInversion.reduced_functional(adjoint_type=None, active=None, **adjoint_options)`;
  - `run_fwi`: `AUTOMATED_ADJOINT` and `UFL_DERIVED_ADJOINT` go to `_run_fwi_tao`;
    `IMPLEMENTED_ADJOINT` stays on L-BFGS-B; `stages` accepted with both TAO
    adjoints; `adjoint_options` valid for both, checked against the adjoint;
    elastic with the hand-derived adjoint refused with a message pointing at
    `UFL_DERIVED_ADJOINT` / `AUTOMATED_ADJOINT`;
  - `_run_fwi_tao` rewritten on `FWIReducedFunctional`: nothing in the TAO,
    stage, ensemble or logging code asks which adjoint is in use;
  - `get_gradient` passes `adjoint_type=self.adjoint_type` to `gradient_solve`
    (the acoustic solver silently used the hand-derived adjoint before);
  - docstrings (class, `run_fwi`) with the support table.
- **Checkpointing of the UFL adjoint** — ported from the E0 work
  (`patches_r5`, sha256 d7788154/401d1c5a/a5fc1d30; identical in releases
  r5–r9 and in clone commit 46045712), core of 0001 and the solver parts of
  0003; the `spyro/adaptivity/pilot.py` parts are not included:
  - `spyro/solvers/checkpointing.py` (new): `CheckpointManager` executing
    `checkpoint_schedules` actions with `singledispatchmethod`, no tape;
    `checkpoint_schedule(total_steps, snapshots, storage)` — the one rule
    (`None` → `SingleMemoryStorageSchedule`, `N` → `MixedCheckpointSchedule`)
    now also used by `AutomatedAdjoint._build_schedule`. Change from E0:
    consecutive pairs share the state between them, so single-memory storage
    holds n + 2 states instead of 2n + 1 (same as the list of states).
  - `spyro/solvers/ufl_adjoint_stepper.py` (new): one reverse step with its
    own registers. The adaptivity-only `step_callback`/`compute_gradient`
    arguments of E0 are not ported.
  - `time_integration_central_difference.py`: `CentralDifferenceStep`
    (source, solve, rotation) replayable from a pair; `Wave.enable_checkpointing`
    also accepts a factory `nt -> schedule`, so each propagation gets a fresh
    schedule.
  - `backward_wave_propagator(..., riesz_map, checkpoint_manager)`: replay
    branch, and the raw derivative output `RieszMapType.l2` for the UFL path
    (no mass solve). `l2` is `M_L` times the `L2` gradient (tested).
- **Smaller changes needed by the above**
  - `Wave.prepare_forward_solve()` extracted from `forward_solve` (same code);
    `ensemble_propagator` honours an explicit `source_nums` (its docstring
    already promised it; the only caller passes none); new helper
    `local_propagations(wave)`.
  - `Wave.bcs` declared in `Wave.__init__` (was read with `getattr`).
  - `compute_functional` (after-solve rule) integrates in time along axis 0,
    so an elastic record gives a number, not an array.
  - **Bug fix in the PR #346 base** (`time_integration_central_difference.py`):
    with `delay=0` the Ricker wavelet is exactly 1.0 at step 0, UFL reduces
    `1.0 * source_cof` to `source_cof`, and `fire.assemble` hands that same
    object back; the reused `source_buffer` then aliased the source
    cofunction, and every later step scaled it in place, so the injected source
    was the running product of the wavelet (≈1e-100 at the end of a 101-step
    run). Checkpoint replay from step 0 exposed it. `main` no longer has this
    code (#436). The buffer now has its own tensor. This changes the forward of
    `delay=0` configurations (several tests use one).
- Demos: `acoustic_camembert_fwi.run_fwi(adjoint_type=..., maxiter=...)`;
  a note in the elastic demo on running it with `UFL_DERIVED_ADJOINT`.

## Tests executed (local, macOS, Firedrake 2026.11.0.dev0, pyadjoint 2026.11.0.dev0, checkpoint_schedules 1.0.4)

RESULTS_PLACEHOLDER

## Concerns / for the reviewer

CONCERNS_PLACEHOLDER

🤖 Generated with [Claude Code](https://claude.com/claude-code)
