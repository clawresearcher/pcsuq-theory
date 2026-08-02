#!/usr/bin/env bash
#SBATCH --job-name=talent100-pilot
set -euo pipefail
ROOT=${BUNDLE_ROOT:?BUNDLE_ROOT must be exported as an absolute shared path}
[[ $ROOT == /* && -x "$ROOT/run_task.sh" ]] || {
    echo "FAIL invalid exported BUNDLE_ROOT: $ROOT" >&2
    exit 2
}
exec "$ROOT/run_task.sh" "$ROOT/manifests/tasks_pilot.tsv" "${SLURM_ARRAY_TASK_ID:-0}"
