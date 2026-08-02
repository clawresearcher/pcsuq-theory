#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ALLOW_PARTIAL=0
if [[ ${1:-} == --allow-partial ]]; then ALLOW_PARTIAL=1; shift; fi
(( $# == 0 )) || { echo "usage: ./submit_finalize.sh [--allow-partial]" >&2; exit 2; }
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
LOG_ROOT=${LOG_ROOT:-"$ROOT/logs"}
PYTHON=$(<"$ROOT/.python_path")
command -v sbatch >/dev/null 2>&1 || { echo "FAIL sbatch is unavailable" >&2; exit 1; }
[[ $RESULTS_BASE == /scratch/users/ozerov/* && -d $RESULTS_BASE ]] || {
    echo "FAIL RESULTS_BASE must be an existing path below /scratch/users/ozerov/" >&2
    exit 1
}
if (( ALLOW_PARTIAL )); then
    "$PYTHON" "$ROOT/status_quick.py" --bundle-root "$ROOT" \
        --results-base "$RESULTS_BASE"
else
    "$PYTHON" "$ROOT/status_quick.py" --bundle-root "$ROOT" \
        --results-base "$RESULTS_BASE" --require-complete >/dev/null
fi

mkdir -p "$ROOT/job_ids" "$LOG_ROOT"
if (( ALLOW_PARTIAL )); then
    env_file="$ROOT/job_ids/finalize_partial.env"
    env_key=TALENT_FINALIZE_PARTIAL_JOB_ID
    job_name=talent-finalize-partial
else
    env_file="$ROOT/job_ids/finalize.env"
    env_key=TALENT_FINALIZE_JOB_ID
    job_name=talent-finalize
fi
if [[ -f $env_file ]] && command -v squeue >/dev/null 2>&1; then
    old_id=$(awk -F= -v key="$env_key" '$1==key {print $2}' "$env_file")
    if [[ $old_id =~ ^[0-9]+$ ]] && [[ -n $(squeue -h -j "$old_id" 2>/dev/null) ]]; then
        echo "FAIL active finalizer already recorded: $old_id" >&2
        exit 1
    fi
fi

partition=${FINALIZE_PARTITION:-jsteinhardt}
cpus=${FINALIZE_CPUS:-1}
memory=${FINALIZE_MEM:-16G}
walltime=${FINALIZE_TIME:-12:00:00}
job_id=$(sbatch --parsable \
    --job-name="$job_name" --partition="$partition" --cpus-per-task="$cpus" \
    --mem="$memory" --time="$walltime" --nice=10000 --requeue \
    --output="$LOG_ROOT/${job_name}_%j.out" \
    --error="$LOG_ROOT/${job_name}_%j.err" \
    --export="ALL,BUNDLE_ROOT=$ROOT,RESULTS_BASE=$RESULTS_BASE,FINALIZE_ALLOW_PARTIAL=$ALLOW_PARTIAL" \
    "$ROOT/slurm/finalize.sbatch")
job_id=${job_id%%;*}
[[ $job_id =~ ^[0-9]+$ ]] || { echo "FAIL invalid parsable job ID: $job_id" >&2; exit 1; }
printf '%s=%s\n' "$env_key" "$job_id" > "$env_file.tmp"
mv "$env_file.tmp" "$env_file"
echo "FINALIZER_SUBMITTED job_id=$job_id partition=$partition cpus=$cpus mem=$memory time=$walltime"
if (( ALLOW_PARTIAL )); then
    echo "OUTPUT_GLOB $RESULTS_BASE/archive/talent100_oob_partial_snapshot_*.tar.gz"
else
    echo "OUTPUT $RESULTS_BASE/archive/talent100_oob_compact_results_v1.tar.gz"
fi
