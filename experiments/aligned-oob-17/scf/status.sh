#!/bin/bash
set -euo pipefail

: "${RESULTS_ROOT:?set RESULTS_ROOT to the absolute shared output directory}"
[[ "$RESULTS_ROOT" == /* && -d "$RESULTS_ROOT" ]] || {
    echo "RESULTS_ROOT must be an existing absolute directory" >&2
    exit 2
}

ids_file="$RESULTS_ROOT/scf/job_ids.env"
job_ids=()
if [[ -f "$ids_file" ]]; then
    # shellcheck disable=SC1090
    source "$ids_file"
    for job_id in "${ORDINARY_JOB_ID:-}" "${CAUTIOUS_JOB_ID:-}" "${PROTEIN_JOB_ID:-}"; do
        [[ -n "$job_id" ]] && job_ids+=("$job_id")
    done
    echo "persisted job IDs: ${job_ids[*]:-none}"
else
    echo "persisted job IDs: none ($ids_file not found)"
fi

if command -v squeue >/dev/null 2>&1; then
    if ((${#job_ids[@]})); then
        joined="$(IFS=,; echo "${job_ids[*]}")"
        squeue -j "$joined"
    else
        echo "squeue: no persisted job IDs to query"
    fi
else
    echo "squeue: unavailable"
fi

jobs_root="$RESULTS_ROOT/jobs"
completed=0
failed=0
if [[ -d "$jobs_root" ]]; then
    completed="$(find "$jobs_root" -type f -name aligned_oob_rows.csv | wc -l)"
    failed="$(find "$jobs_root" -type f -name aligned_oob_failure.json | wc -l)"
fi
echo "file-level completed CSV count (existence only, not scientific validation): $completed"
echo "file-level failure marker count (existence only): $failed"
