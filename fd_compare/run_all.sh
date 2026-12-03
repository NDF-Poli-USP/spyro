#!/bin/bash
# Run the CI fast-tests + slow-tests suites (python-tests.yml) on a clean worktree
# of HEAD, never stopping on failure. Usage: run_all.sh <label> [serial|parallel|all]
# Logs go to fd_compare/<label>/.
LABEL=${1:?usage: run_all.sh <label> [serial|parallel|all]}; PART=${2:-all}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
OUT=$REPO/fd_compare/$LABEL; mkdir -p "$OUT"
WT=$(mktemp -d)/wt; git -C "$REPO" worktree add --detach "$WT" HEAD >/dev/null
trap 'git -C "$REPO" worktree remove --force "$WT"' EXIT
cd "$WT"
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMP_NUM_THREADS=1
rm -rf ~/.cache/loopy ~/.loopy_kernel_cache ~/.cache/pyop2 ~/.cache/tsfc .pytest_cache
PO="-p no:sugar -rA --tb=short --color=no"
run() { name=$1; shift; echo "### $name: $*"; ( time "$@" $PO ) > "$OUT/$name.log" 2>&1 < /dev/null; echo "### $name exit=$?"; }
{ git -C "$REPO" log --oneline -1; pip list; } > "$OUT/pip_list.txt" 2>/dev/null
if [[ $PART != parallel ]]; then
  run serial_fast python3 -m pytest -n 8 tests/on_one_core/ --skip-slow --skip-newer-firedrake --durations=10
  run serial_slow python3 -m pytest -n 8 tests/on_one_core/ --only-slow --skip-newer-firedrake --durations=15
fi
if [[ $PART != serial ]]; then
  while read -r n f; do
    run "par_$(basename "$f" .py)" mpiexec -n "$n" python3 -m pytest "$f"
  done <<'L'
6 tests/three_dimension/test_hexahedral_convergence.py
6 tests/parallel/test_forward.py
6 tests/parallel/test_forward_supershot.py
2 tests/parallel/test_parallel_io.py
2 tests/parallel/test_forward_multiple_serial_shots.py
2 tests/parallel/test_vom_receivers.py
2 tests/parallel/test_simulation_logger_parallel.py
2 tests/parallel/test_modal_matrices_parallel.py
2 tests/parallel/test_extreme_coordinates_parallel.py
2 tests/parallel/test_seismicmesh_homogeneous_parallel.py
6 tests/parallel/test_fwi.py
3 tests/parallel/test_supershot_grad.py
2 tests/parallel/test_gradient_serialshots.py
6 tests/parallel/test_simple_fwi_with_segy_output.py
L
fi
echo "### ALL DONE"
