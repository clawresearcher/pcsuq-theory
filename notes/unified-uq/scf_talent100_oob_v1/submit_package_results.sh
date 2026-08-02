#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REQUIRE_COMPLETE=0
if [[ ${1:-} == --require-complete ]]; then REQUIRE_COMPLETE=1; shift; fi
(( $# == 0 )) || { echo "usage: ./submit_package_results.sh [--require-complete]" >&2; exit 2; }
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
LOG_ROOT=${LOG_ROOT:-"$ROOT/logs"}
command -v sbatch >/dev/null 2>&1 || { echo "FAIL sbatch is unavailable" >&2; exit 1; }
[[ $RESULTS_BASE == /scratch/users/ozerov/* && -d $RESULTS_BASE ]] || {
    echo "FAIL RESULTS_BASE must be an existing path below /scratch/users/ozerov/" >&2
    exit 1
}
[[ -f "$ROOT/package_results.py" && -f "$ROOT/status_quick.py" ]] || {
    echo "FAIL package scripts are missing" >&2
    exit 1
}
PYTHON=$(<"$ROOT/.python_path")
if (( REQUIRE_COMPLETE )); then
    "$PYTHON" "$ROOT/status_quick.py" --bundle-root "$ROOT" \
        --results-base "$RESULTS_BASE" --require-complete >/dev/null
    kind=complete
    env_key=TALENT_PACKAGE_COMPLETE_JOB_ID
else
    kind=partial
    env_key=TALENT_PACKAGE_PARTIAL_JOB_ID
fi

mkdir -p "$ROOT/job_ids" "$LOG_ROOT"
env_file="$ROOT/job_ids/package_${kind}.env"
if [[ -f $env_file ]] && command -v squeue >/dev/null 2>&1; then
    old_id=$(awk -F= -v key="$env_key" '$1==key {print $2}' "$env_file")
    if [[ $old_id =~ ^[0-9]+$ ]] && [[ -n $(squeue -h -j "$old_id" 2>/dev/null) ]]; then
        echo "FAIL active $kind package job already recorded: $old_id" >&2
        exit 1
    fi
fi

partition=${PACKAGE_PARTITION:-jsteinhardt}
cpus=${PACKAGE_CPUS:-1}
memory=${PACKAGE_MEM:-4G}
walltime=${PACKAGE_TIME:-02:00:00}
job_name="talent-package-$kind"
job_id=$(sbatch --parsable \
    --job-name="$job_name" --partition="$partition" --cpus-per-task="$cpus" \
    --mem="$memory" --time="$walltime" --nice=10000 --requeue \
    --output="$LOG_ROOT/${job_name}_%j.out" \
    --error="$LOG_ROOT/${job_name}_%j.err" \
    --export="ALL,BUNDLE_ROOT=$ROOT,RESULTS_BASE=$RESULTS_BASE,PACKAGE_REQUIRE_COMPLETE=$REQUIRE_COMPLETE" \
    "$ROOT/slurm/package_results.sbatch")
job_id=${job_id%%;*}
[[ $job_id =~ ^[0-9]+$ ]] || { echo "FAIL invalid parsable job ID: $job_id" >&2; exit 1; }
printf '%s=%s\n' "$env_key" "$job_id" > "$env_file.tmp"
mv "$env_file.tmp" "$env_file"
echo "PACKAGE_SUBMITTED kind=$kind job_id=$job_id partition=$partition cpus=$cpus mem=$memory time=$walltime"
echo "OUTPUT_GLOB $RESULTS_BASE/archive/talent100_oob_quick_${kind}_*.tar"
