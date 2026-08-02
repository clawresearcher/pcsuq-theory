#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
PYTHON=$(<"$ROOT/.python_path")
status_code=0
"$PYTHON" "$ROOT/bundle_cli.py" status --results-base "$RESULTS_BASE" --scope pilot || status_code=$?
if [[ -f "$ROOT/job_ids/pilot.env" ]]; then
    if command -v squeue >/dev/null 2>&1; then
        job_id=$(awk -F= '$1=="PILOT_JOB_ID" {print $2}' "$ROOT/job_ids/pilot.env")
        [[ -z $job_id ]] || squeue -j "$job_id" -o '%.18i %.12P %.24j %.10T %.10M %.10l %.6D %R' || true
    fi
    if command -v sacct >/dev/null 2>&1; then
        "$ROOT/collect_accounting.sh" "$ROOT/job_ids/pilot.env" "$RESULTS_BASE/accounting/pilot_sacct.psv"
    else
        echo "ACCOUNTING_UNAVAILABLE supply a measured accounting file to approve_pilot.sh after manual review"
    fi
fi
exit "$status_code"
