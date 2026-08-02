#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FORCE=0
if [[ ${1:-} == --force ]]; then FORCE=1; shift; fi
(( $# == 0 )) || { echo "usage: ./retry_failed.sh [--force]" >&2; exit 2; }
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
LOG_ROOT=${LOG_ROOT:-"$ROOT/logs"}
export ROOT RESULTS_BASE LOG_ROOT
source "$ROOT/slurm/submission_common.sh"
require_submission_environment
PYTHON=$(<"$ROOT/.python_path")
"$PYTHON" "$ROOT/bundle_cli.py" check-approval --results-base "$RESULTS_BASE"
retry_ids="$ROOT/job_ids/retry.env"
retry_ids_tmp="$retry_ids.tmp"
active_submission_guard "$ROOT/job_ids/production.env" "$FORCE"
active_submission_guard "$ROOT/job_ids/production.env.tmp" "$FORCE"
active_submission_guard "$retry_ids" "$FORCE"
active_submission_guard "$retry_ids_tmp" "$FORCE"
configure_qos_args
retry_dir="$ROOT/retry_manifests"
rm -rf -- "$retry_dir"
"$PYTHON" "$ROOT/bundle_cli.py" write-retry --results-base "$RESULTS_BASE" --destination "$retry_dir"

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
SUBMISSION_RETRY_INVALID=1
export SUBMISSION_RETRY_INVALID
tmp="$retry_ids_tmp"
: > "$tmp"
trap 'persist_partial_job_ids_on_exit "$?" "$tmp" "$retry_ids"' EXIT
for family in main official_sensitivity; do
    submit_array "retry-$family-standard" "$retry_dir/tasks_retry_${family}_standard.tsv" \
        "$STANDARD_PARTITION" "$STANDARD_CPUS" "$STANDARD_MEM" "$STANDARD_TIME" "$tmp"
    submit_array "retry-$family-large" "$retry_dir/tasks_retry_${family}_large.tsv" \
        "$LARGE_PARTITION" "$LARGE_CPUS" "$LARGE_MEM" "$LARGE_TIME" "$tmp"
    submit_array "retry-$family-xlarge" "$retry_dir/tasks_retry_${family}_xlarge.tsv" \
        "$XLARGE_PARTITION" "$XLARGE_CPUS" "$XLARGE_MEM" "$XLARGE_TIME" "$tmp"
done
mv "$tmp" "$retry_ids"
trap - EXIT
if [[ ! -s "$retry_ids" ]]; then
    echo "RETRY_NOT_NEEDED all production artifacts are valid"
else
    echo "RETRY_SUBMITTED overwrite_invalid=true"
fi
