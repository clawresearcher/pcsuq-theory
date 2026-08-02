#!/usr/bin/env bash
# Login-node-safe status: manifest + stat(2) only, never opens artifact contents.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
PYTHON=$(<"$ROOT/.python_path")

"$PYTHON" "$ROOT/status_quick.py" \
    --bundle-root "$ROOT" --results-base "$RESULTS_BASE" "$@"

ids=$(
    for env_file in "$ROOT/job_ids/production.env" "$ROOT/job_ids/retry.env"; do
        [[ -f $env_file ]] || continue
        awk -F= '$1 ~ /_JOB_ID$/ && $2 ~ /^[0-9]+$/ {print $2}' "$env_file"
    done | sort -u | paste -sd, -
)
if [[ -n $ids ]] && command -v squeue >/dev/null 2>&1; then
    states=$(squeue -h -r -j "$ids" -o '%T' 2>/dev/null || true)
    if [[ -z $states ]]; then
        echo 'SLURM active_tasks=0'
    else
        awk '{count[$1]++} END {for (state in count) print "SLURM " state "=" count[state]}' \
            <<<"$states" | sort
    fi
fi

echo 'NOTE completion here means nonempty rows/audit/arrays plus done marker; contents are not validated.'
