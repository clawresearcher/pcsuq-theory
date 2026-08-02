#!/usr/bin/env bash
#SBATCH --job-name=talent-finalize
set -euo pipefail
ROOT=${BUNDLE_ROOT:?BUNDLE_ROOT must be exported as an absolute shared path}
RESULTS_BASE=${RESULTS_BASE:?RESULTS_BASE must be exported as an absolute shared path}
[[ $ROOT == /* && -x "$ROOT/archive_results.sh" ]] || {
    echo "FAIL invalid exported BUNDLE_ROOT: $ROOT" >&2
    exit 2
}
[[ $RESULTS_BASE == /* && -d $RESULTS_BASE ]] || {
    echo "FAIL invalid exported RESULTS_BASE: $RESULTS_BASE" >&2
    exit 2
}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case ${FINALIZE_ALLOW_PARTIAL:-0} in
    0) exec "$ROOT/archive_results.sh" ;;
    1) exec "$ROOT/archive_results.sh" --allow-partial ;;
    *) echo "FAIL FINALIZE_ALLOW_PARTIAL must be 0 or 1" >&2; exit 2 ;;
esac
