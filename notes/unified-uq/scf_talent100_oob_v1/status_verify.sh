#!/usr/bin/env bash
# Full scientific artifact reconstruction and accounting. Run as a batch job,
# not interactively on an SCF login node.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
PYTHON=$(<"$ROOT/.python_path")
status_code=0
"$PYTHON" "$ROOT/bundle_cli.py" status --results-base "$RESULTS_BASE" --scope main || status_code=$?
"$PYTHON" "$ROOT/bundle_cli.py" status --results-base "$RESULTS_BASE" --scope official_sensitivity || status_code=$?
for env_file in "$ROOT/job_ids/production.env" "$ROOT/job_ids/retry.env"; do
    [[ -f $env_file ]] || continue
    ids=$(awk -F= '$1 ~ /_JOB_ID$/ && $2 ~ /^[0-9]+$/ {print $2}' "$env_file" | paste -sd, -)
    if [[ -n $ids && -n $(command -v squeue 2>/dev/null) ]]; then
        squeue -h -j "$ids" -o '%A|%a|%T|%P|%M|%l|%R' | \
            awk -F'|' '{count[$3]++} END {for (state in count) print "SLURM " state "=" count[state]}' | sort
    fi
done
if command -v sacct >/dev/null 2>&1 && [[ -f "$ROOT/job_ids/production.env" ]]; then
    "$ROOT/collect_accounting.sh" "$ROOT/job_ids/production.env" "$RESULTS_BASE/accounting/production_sacct.psv"
fi
exit "$status_code"
