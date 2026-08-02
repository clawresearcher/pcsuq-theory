#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
JOB_IDS_DIR=${JOB_IDS_DIR:-"$ROOT/job_ids"}

count_glob() {
    local directory=$1 pattern=$2
    local -a matches=()
    [[ -d $directory ]] || { printf '0'; return; }
    shopt -s nullglob
    matches=("$directory"/$pattern)
    shopt -u nullglob
    printf '%s' "${#matches[@]}"
}

print_marker_status() {
    local scope=$1 expected=$2 directory="$RESULTS_BASE/state/$1"
    local done failed running accounted pending
    done=$(count_glob "$directory" '*.done.json')
    failed=$(count_glob "$directory" '*.failed.json')
    running=$(count_glob "$directory" '*.running.json')
    accounted=$((done + failed + running))
    pending=$((expected - accounted))
    (( pending >= 0 )) || pending=0
    printf 'FAST %-20s expected=%d done=%d failed=%d running=%d not_started=%d\n' \
        "$scope" "$expected" "$done" "$failed" "$running" "$pending"
}

print_marker_status main 1000
print_marker_status official_sensitivity 100

ids=$(
    for env_file in "$JOB_IDS_DIR/production.env" "$JOB_IDS_DIR/retry.env"; do
        [[ -f $env_file ]] || continue
        awk -F= '$1 ~ /_JOB_ID$/ && $2 ~ /^[0-9]+$/ {print $2}' "$env_file"
    done | sort -u | paste -sd, -
)

if [[ -z $ids ]]; then
    echo 'SLURM unavailable=no_recorded_job_ids'
elif ! command -v squeue >/dev/null 2>&1; then
    echo 'SLURM unavailable=squeue_not_found'
else
    # --array/--array-unique behaviour varies by Slurm release. -r explicitly
    # expands array elements so these are task counts, not compressed job lines.
    states=$(squeue -h -r -j "$ids" -o '%T' 2>/dev/null || true)
    if [[ -z $states ]]; then
        echo 'SLURM active_tasks=0'
    else
        awk '{count[$1]++} END {for (state in count) print "SLURM " state "=" count[state]}' \
            <<<"$states" | sort
    fi
fi

echo 'NOTE marker/queue status only; run ./status.sh for full artifact validation and accounting.'
