#!/usr/bin/env bash
#SBATCH --job-name=talent-package
set -euo pipefail
ROOT=${BUNDLE_ROOT:?BUNDLE_ROOT must be exported as an absolute shared path}
RESULTS_BASE=${RESULTS_BASE:?RESULTS_BASE must be exported as an absolute shared path}
[[ $ROOT == /* && -f "$ROOT/package_results.py" && -f "$ROOT/.python_path" ]] || {
    echo "FAIL invalid exported BUNDLE_ROOT: $ROOT" >&2
    exit 2
}
[[ $RESULTS_BASE == /* && -d $RESULTS_BASE ]] || {
    echo "FAIL invalid exported RESULTS_BASE: $RESULTS_BASE" >&2
    exit 2
}
PYTHON=$(<"$ROOT/.python_path")
args=()
case ${PACKAGE_REQUIRE_COMPLETE:-0} in
    0) ;;
    1) args+=(--require-complete) ;;
    *) echo "FAIL PACKAGE_REQUIRE_COMPLETE must be 0 or 1" >&2; exit 2 ;;
esac
exec "$PYTHON" "$ROOT/package_results.py" \
    --bundle-root "$ROOT" --results-base "$RESULTS_BASE" "${args[@]}"
