# Firedrake version comparison (temporary, untracked)

Per-test comparison of spyro's CI test suite across Firedrake versions, run locally.

## Steps per version

1. Set `ARG FIREDRAKE_VERSION=<version>` in `docker/Dockerfile` and rebuild the dev container.
2. Check: `pip show firedrake | head -2`
3. Run (about 45 min): `fd_compare/run_all.sh <version>` (optional 2nd arg: `serial` or `parallel`).
   Logs go to `fd_compare/<version>/`. A temporary git worktree of HEAD is used and removed.
4. Compare: `python3 fd_compare/compare.py fd_compare/<old> fd_compare/<new>`

## Plan

- Reference: 2025.4.1 (what main's CI uses). Intermediate: 2025.4.2. Target: 2025.4.3.
- Main result: 2025.4.1 -> 2025.4.3. Also compare 4.1 -> 4.2 and 4.2 -> 4.3 to find which
  release introduced each change.

## Status

- [x] 2025.4.2: done, see `2025.4.2/SUMMARY.md` (688 passed, 0 failed)
- [ ] 2025.4.1
- [ ] 2025.4.3
