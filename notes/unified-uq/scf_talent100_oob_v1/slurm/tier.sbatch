#!/usr/bin/env bash
#SBATCH --job-name=talent100-oob
set -euo pipefail
ROOT=${BUNDLE_ROOT:?BUNDLE_ROOT must be exported as an absolute shared path}
[[ $ROOT == /* && -x "$ROOT/run_task.sh" ]] || {
    echo "FAIL invalid exported BUNDLE_ROOT: $ROOT" >&2
    exit 2
}
[[ ${TASK_MANIFEST:-} == /* && -f $TASK_MANIFEST ]] || {
    echo "FAIL TASK_MANIFEST must be an absolute existing path" >&2
    exit 2
}
exec "$ROOT/run_task.sh" "$TASK_MANIFEST" "${SLURM_ARRAY_TASK_ID:?}"
