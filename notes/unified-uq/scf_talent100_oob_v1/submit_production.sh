#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FORCE=0
if [[ ${1:-} == --force ]]; then FORCE=1; shift; fi
(( $# == 0 )) || { echo "usage: ./submit_production.sh [--force]" >&2; exit 2; }
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
LOG_ROOT=${LOG_ROOT:-"$ROOT/logs"}
export ROOT RESULTS_BASE LOG_ROOT
source "$ROOT/slurm/submission_common.sh"
require_submission_environment
PYTHON=$(<"$ROOT/.python_path")
"$PYTHON" "$ROOT/bundle_cli.py" check-approval --results-base "$RESULTS_BASE"
production_ids="$ROOT/job_ids/production.env"
production_ids_tmp="$production_ids.tmp"
active_submission_guard "$ROOT/job_ids/pilot.env" "$FORCE"
active_submission_guard "$production_ids" "$FORCE"
active_submission_guard "$production_ids_tmp" "$FORCE"
active_submission_guard "$ROOT/job_ids/retry.env" "$FORCE"
active_submission_guard "$ROOT/job_ids/retry.env.tmp" "$FORCE"
configure_qos_args

STANDARD_PARTITION=${STANDARD_PARTITION:-low,high,epurdom,jsteinhardt}
STANDARD_CPUS=${STANDARD_CPUS:-8}
STANDARD_MEM=${STANDARD_MEM:-64G}
STANDARD_TIME=${STANDARD_TIME:-24:00:00}
LARGE_PARTITION=${LARGE_PARTITION:-low,high,epurdom,jsteinhardt}
LARGE_CPUS=${LARGE_CPUS:-8}
LARGE_MEM=${LARGE_MEM:-96G}
LARGE_TIME=${LARGE_TIME:-36:00:00}
XLARGE_PARTITION=${XLARGE_PARTITION:-high,epurdom,jsteinhardt,low}
XLARGE_CPUS=${XLARGE_CPUS:-8}
XLARGE_MEM=${XLARGE_MEM:-96G}
XLARGE_TIME=${XLARGE_TIME:-48:00:00}

tmp="$production_ids_tmp"
: > "$tmp"
trap 'persist_partial_job_ids_on_exit "$?" "$tmp" "$production_ids"' EXIT
submit_array talent-main-standard "$ROOT/manifests/tasks_main_standard.tsv" \
    "$STANDARD_PARTITION" "$STANDARD_CPUS" "$STANDARD_MEM" "$STANDARD_TIME" "$tmp"
submit_array talent-main-large "$ROOT/manifests/tasks_main_large.tsv" \
    "$LARGE_PARTITION" "$LARGE_CPUS" "$LARGE_MEM" "$LARGE_TIME" "$tmp"
submit_array talent-main-xlarge "$ROOT/manifests/tasks_main_xlarge.tsv" \
    "$XLARGE_PARTITION" "$XLARGE_CPUS" "$XLARGE_MEM" "$XLARGE_TIME" "$tmp"
submit_array talent-sens-standard "$ROOT/manifests/tasks_official_sensitivity_standard.tsv" \
    "$STANDARD_PARTITION" "$STANDARD_CPUS" "$STANDARD_MEM" "$STANDARD_TIME" "$tmp"
submit_array talent-sens-large "$ROOT/manifests/tasks_official_sensitivity_large.tsv" \
    "$LARGE_PARTITION" "$LARGE_CPUS" "$LARGE_MEM" "$LARGE_TIME" "$tmp"
submit_array talent-sens-xlarge "$ROOT/manifests/tasks_official_sensitivity_xlarge.tsv" \
    "$XLARGE_PARTITION" "$XLARGE_CPUS" "$XLARGE_MEM" "$XLARGE_TIME" "$tmp"
mv "$tmp" "$production_ids"
trap - EXIT
echo "PRODUCTION_SUBMITTED main=1000 sensitivity=100 throttle=none nice=10000 requeue=true"
echo "NEXT ./status.sh"
