#!/bin/bash
set -euo pipefail

usage() {
    echo "usage: $0 [--dry-run TASK_ID] [TASK_ID]" >&2
}

dry_run=false
if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=true
    shift
fi
if $dry_run; then
    [[ $# -eq 1 ]] || { usage; exit 2; }
    task_id="$1"
elif [[ $# -eq 0 ]]; then
    : "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required for an array job}"
    task_id="$SLURM_ARRAY_TASK_ID"
elif [[ $# -eq 1 ]]; then
    task_id="$1"
else
    usage
    exit 2
fi
[[ "$task_id" =~ ^([0-9]|[1-9][0-9]|1[0-6][0-9])$ ]] || {
    echo "TASK_ID must be an integer from 0 through 169" >&2
    exit 2
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
RUNNER="$REPO_ROOT/experiments/aligned-oob-17/oob_pilot_runner.py"

: "${PYTHON_BIN:?set PYTHON_BIN to an absolute executable Python path}"
: "${DATA_ROOT:?set DATA_ROOT to the absolute PCS regression data directory}"
: "${RESULTS_ROOT:?set RESULTS_ROOT to an existing absolute shared output directory}"
for value in "$PYTHON_BIN" "$DATA_ROOT" "$RESULTS_ROOT"; do
    [[ "$value" == /* ]] || { echo "path must be absolute: $value" >&2; exit 2; }
done
[[ -x "$PYTHON_BIN" ]] || { echo "Python is not executable: $PYTHON_BIN" >&2; exit 2; }
[[ -d "$DATA_ROOT" ]] || { echo "data root is not a directory: $DATA_ROOT" >&2; exit 2; }
[[ -f "$RUNNER" && -r "$RUNNER" ]] || { echo "runner is missing: $RUNNER" >&2; exit 2; }
[[ -d "$RESULTS_ROOT" && -w "$RESULTS_ROOT" ]] || {
    echo "results root must be an existing writable directory: $RESULTS_ROOT" >&2
    exit 2
}

mapping="$("$PYTHON_BIN" - "$RUNNER" "$task_id" <<'PY'
import runpy
import sys

datasets = tuple(runpy.run_path(sys.argv[1])["DATASETS"])
task_id = int(sys.argv[2])
if len(datasets) != 17:
    raise SystemExit(f"canonical runner declares {len(datasets)} datasets, expected 17")
print(f"{datasets[task_id // 10]}\t{777 + task_id % 10}")
PY
)"
IFS=$'\t' read -r dataset seed <<< "$mapping"

cpus="${SLURM_CPUS_PER_TASK:-8}"
[[ "$cpus" =~ ^[1-9][0-9]*$ ]] || {
    echo "SLURM_CPUS_PER_TASK must be a positive integer" >&2
    exit 2
}
((cpus > 8)) && cpus=8

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
export PYTHONHASHSEED=0

command=(
    "$PYTHON_BIN" "$RUNNER"
    --dataset "$dataset"
    --seed "$seed"
    --data-root "$DATA_ROOT"
    --out-dir "$RESULTS_ROOT"
    --b-ep 1000
    --b-al 100
    --n-jobs "$cpus"
    --feature-policy all_x_csv_columns
)

if $dry_run; then
    printf 'task_id=%s dataset=%s seed=%s n_jobs=%s\n' \
        "$task_id" "$dataset" "$seed" "$cpus"
    printf 'DRY RUN:'
    printf ' %q' "${command[@]}"
    printf '\n'
    exit 0
fi

exec "${command[@]}"
