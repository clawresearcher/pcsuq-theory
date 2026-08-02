#!/bin/bash
set -euo pipefail

usage() {
    echo "usage: $0 [--dry-run] [--force]" >&2
}

dry_run=false
force=false
while (($#)); do
    case "$1" in
        --dry-run) dry_run=true ;;
        --force) force=true ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
RUNNER="$REPO_ROOT/experiments/aligned-oob-17/oob_pilot_runner.py"
RUN_TASK="$SCRIPT_DIR/run_task.sh"

: "${PYTHON_BIN:?set PYTHON_BIN to an absolute executable Python path}"
: "${DATA_ROOT:?set DATA_ROOT to the absolute PCS regression data directory}"
: "${RESULTS_ROOT:?set RESULTS_ROOT to an existing absolute shared output directory}"

for value in "$PYTHON_BIN" "$DATA_ROOT" "$RESULTS_ROOT"; do
    [[ "$value" == /* ]] || { echo "path must be absolute: $value" >&2; exit 2; }
    [[ "$value" != *,* ]] || { echo "path must not contain a comma: $value" >&2; exit 2; }
done
[[ -x "$PYTHON_BIN" ]] || { echo "Python is not executable: $PYTHON_BIN" >&2; exit 2; }
[[ -d "$DATA_ROOT" ]] || { echo "data root is not a directory: $DATA_ROOT" >&2; exit 2; }
[[ -f "$RUNNER" && -r "$RUNNER" ]] || { echo "runner is missing: $RUNNER" >&2; exit 2; }
[[ -x "$RUN_TASK" ]] || { echo "task script is not executable: $RUN_TASK" >&2; exit 2; }
[[ -d "$RESULTS_ROOT" && -w "$RESULTS_ROOT" ]] || {
    echo "results root must be an existing writable directory: $RESULTS_ROOT" >&2
    exit 2
}

partition="${SCF_PARTITION:-jsteinhardt}"
max_concurrency="${SCF_MAX_CONCURRENCY:-16}"
ordinary_mem="${SCF_ORDINARY_MEM:-32G}"
ordinary_time="${SCF_ORDINARY_TIME:-24:00:00}"
cautious_mem="${SCF_CAUTIOUS_MEM:-64G}"
cautious_time="${SCF_CAUTIOUS_TIME:-24:00:00}"
protein_mem="${SCF_PROTEIN_MEM:-80G}"
protein_time="${SCF_PROTEIN_TIME:-36:00:00}"
[[ "$max_concurrency" =~ ^[1-9][0-9]*$ ]] || {
    echo "SCF_MAX_CONCURRENCY must be a positive integer" >&2
    exit 2
}

state_dir="$RESULTS_ROOT/scf"
ids_file="$state_dir/job_ids.env"
if ! $dry_run && [[ -f "$ids_file" ]] && ! $force; then
    # shellcheck disable=SC1090
    source "$ids_file"
    prior_ids=()
    for job_id in "${ORDINARY_JOB_ID:-}" "${CAUTIOUS_JOB_ID:-}" "${PROTEIN_JOB_ID:-}"; do
        [[ -z "$job_id" ]] && continue
        [[ "$job_id" =~ ^[0-9]+$ ]] || { echo "invalid persisted job ID: $job_id" >&2; exit 1; }
        prior_ids+=("$job_id")
    done
    if ! command -v squeue >/dev/null 2>&1; then
        echo "cannot check prior job IDs without squeue; use --force to bypass" >&2
        exit 1
    fi
    if ((${#prior_ids[@]})); then
        joined_ids="$(IFS=,; echo "${prior_ids[*]}")"
        if ! active_jobs="$(squeue -h -j "$joined_ids")"; then
            echo "failed to query prior job IDs; use --force only after manual review" >&2
            exit 1
        fi
        if [[ -n "$active_jobs" ]]; then
            echo "prior aligned-OOB array jobs are still active; use --force to bypass" >&2
            exit 1
        fi
    fi
fi

submit_tier() {
    local name="$1" array="$2" memory="$3" walltime="$4"
    local command=(
        sbatch --parsable
        "--job-name=aligned-oob-$name"
        "--array=$array%$max_concurrency"
        "--partition=$partition"
        --cpus-per-task=8
        "--mem=$memory"
        "--time=$walltime"
        --nice=10000
        --requeue
        "--output=$RESULTS_ROOT/logs/%x_%A_%a.out"
        "--error=$RESULTS_ROOT/logs/%x_%A_%a.err"
        "--export=ALL,PYTHON_BIN=$PYTHON_BIN,DATA_ROOT=$DATA_ROOT,RESULTS_ROOT=$RESULTS_ROOT"
        "$RUN_TASK"
    )
    if $dry_run; then
        printf 'DRY RUN:'
        printf ' %q' "${command[@]}"
        printf '\n'
    else
        local raw job_id
        raw="$("${command[@]}")"
        job_id="${raw%%;*}"
        [[ "$job_id" =~ ^[0-9]+$ ]] || {
            echo "unexpected sbatch --parsable output: $raw" >&2
            return 1
        }
        printf '%s\n' "$job_id"
    fi
}

if $dry_run; then
    submit_tier ordinary "0-19,30-109,120-159" "$ordinary_mem" "$ordinary_time"
    submit_tier cautious "20-29,110-119" "$cautious_mem" "$cautious_time"
    submit_tier protein "160-169" "$protein_mem" "$protein_time"
    exit 0
fi

command -v sbatch >/dev/null 2>&1 || { echo "sbatch is unavailable" >&2; exit 1; }
mkdir -p "$RESULTS_ROOT/logs" "$state_dir"
temporary_ids="$state_dir/.job_ids.$$.tmp"
: > "$temporary_ids"
trap 'status=$?; if [[ -s "$temporary_ids" ]]; then mv "$temporary_ids" "$ids_file"; else rm -f "$temporary_ids"; fi; exit "$status"' EXIT
ordinary_id="$(submit_tier ordinary "0-19,30-109,120-159" "$ordinary_mem" "$ordinary_time")"
printf 'ORDINARY_JOB_ID=%q\n' "$ordinary_id" >> "$temporary_ids"
cautious_id="$(submit_tier cautious "20-29,110-119" "$cautious_mem" "$cautious_time")"
printf 'CAUTIOUS_JOB_ID=%q\n' "$cautious_id" >> "$temporary_ids"
protein_id="$(submit_tier protein "160-169" "$protein_mem" "$protein_time")"
printf 'PROTEIN_JOB_ID=%q\n' "$protein_id" >> "$temporary_ids"
mv "$temporary_ids" "$ids_file"
trap - EXIT
printf 'submitted ordinary=%s cautious=%s protein=%s\n' \
    "$ordinary_id" "$cautious_id" "$protein_id"
