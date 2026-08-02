#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FORCE=0
if [[ ${1:-} == --force ]]; then FORCE=1; shift; fi
(( $# == 0 )) || { echo "usage: ./submit_pilot.sh [--force]" >&2; exit 2; }
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
LOG_ROOT=${LOG_ROOT:-"$ROOT/logs"}
export ROOT RESULTS_BASE LOG_ROOT
source "$ROOT/slurm/submission_common.sh"
require_submission_environment
pilot_ids="$ROOT/job_ids/pilot.env"
pilot_ids_tmp="$pilot_ids.tmp"
active_submission_guard "$pilot_ids" "$FORCE"
active_submission_guard "$pilot_ids_tmp" "$FORCE"
configure_qos_args
PILOT_PARTITION=${PILOT_PARTITION:-jsteinhardt}
PILOT_CPUS=${PILOT_CPUS:-8}
PILOT_MEM=${PILOT_MEM:-64G}
PILOT_TIME=${PILOT_TIME:-08:00:00}
tmp="$pilot_ids_tmp"
: > "$tmp"
trap 'persist_partial_job_ids_on_exit "$?" "$tmp" "$pilot_ids"' EXIT
job_id=$(sbatch --parsable --job-name=talent100-pilot \
    --partition="$PILOT_PARTITION" --cpus-per-task="$PILOT_CPUS" \
    --mem="$PILOT_MEM" --time="$PILOT_TIME" --array=0 \
    --nice=10000 --requeue "${QOS_ARGS[@]}" \
    --output="$LOG_ROOT/pilot_%A_%a.out" --error="$LOG_ROOT/pilot_%A_%a.err" \
    --export="ALL,BUNDLE_ROOT=$ROOT,TALENT_DATA_ROOT=$TALENT_DATA_ROOT,RESULTS_BASE=$RESULTS_BASE,SCF_BUNDLE_TEST_MODE=0" \
    "$ROOT/slurm/pilot.sbatch")
job_id=${job_id%%;*}
[[ $job_id =~ ^[0-9]+$ ]] || { echo "FAIL invalid parsable pilot job ID: $job_id" >&2; exit 1; }
printf 'PILOT_JOB_ID=%s\n' "$job_id" > "$tmp"
mv "$tmp" "$pilot_ids"
trap - EXIT
echo "PILOT_SUBMITTED job_id=$job_id B_ep=1000 B_al=100 dataset=cpu_act seed=777"
echo "NEXT ./pilot_status.sh"
