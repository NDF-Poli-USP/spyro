# Firedrake 2025.4.2: local CI-equivalent run

- Commit: `74885bce` (ver4.2), container built from `docker/Dockerfile` with `FIREDRAKE_VERSION=2025.4.2`
- Machine: dev container, 16 cores. Date: 2026-11-26
- Suites: `python-tests.yml` jobs `fast-tests` and `slow-tests` (serial with `--skip-newer-firedrake`,
  plus the 14 MPI files), run with `-p no:sugar -rA --tb=short --color=no`. No coverage.
- Environment: `pip_list.txt`

## Results

| Log | Result | Time |
|---|---|---|
| serial_fast | 630 passed, 12 skipped, 1 xfailed, 1 xpassed | 4 min 57 s |
| serial_slow | 32 passed, 5 skipped | 27 min 29 s |
| 14 MPI files | 26 passed, 1 skipped; no FAILED/ERROR on any rank | ~12 min total |
| **Total** | **688 passed, 0 failed, 0 errors, 18 skipped, 1 xfail, 1 xpass** | |

## Notes

- All 18 skips are hard-coded `skip` markers ("no way of currently testing this",
  "PML formulation subject to another PR", "ROL is not working", unconditional skip in
  `tests/parallel/test_fwi.py:137`). None depend on the Firedrake version.
- XFAIL: `tests/on_one_core/test_model_parameters.py::test_method_reader`.
- XPASS: `tests/on_one_core/test_seismicmesh_integration.py::test_spyro_seimicmesh_2d_homogeneous_generation`
  (marked "Waiting for seismicmesh update"). If this also passes on 2025.4.1, the marker is stale.
- Warning to watch on newer versions: islpy `BasicSet.dim_min/dim_max with implicit conversion
  ... will stop working in 2026` (from the loopy stack used by Firedrake).
- Spyro's own deprecations (`set_real_velocity_model`, `estimate_timestep` without forms)
  and a NumPy "array with ndim > 0 to scalar" warning also appear. These are not Firedrake changes.
- Run issue: `--color=no` and stdin redirection for `mpiexec` were added after the first
  attempt (only 1 MPI file had run). The serial logs come from that first attempt and the MPI
  logs from the corrected script. Same commit and flags otherwise.
