#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ALLOW_PARTIAL=()
if [[ ${1:-} == --allow-partial ]]; then ALLOW_PARTIAL=(--allow-partial); shift; fi
(( $# == 0 )) || { echo "usage: ./archive_results.sh [--allow-partial]" >&2; exit 2; }
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
if (( ${#ALLOW_PARTIAL[@]} == 0 )); then
    "$ROOT/collect.sh" --require-complete
else
    "$ROOT/collect.sh"
fi
PYTHON=$(<"$ROOT/.python_path")
exec "$PYTHON" "$ROOT/archive_results.py" --bundle-root "$ROOT" \
    --results-base "$RESULTS_BASE" "${ALLOW_PARTIAL[@]}"
