#!/bin/bash
set -euo pipefail

usage() {
    echo "usage: $0 [--allow-partial]" >&2
}

allow_partial=()
case "${1:-}" in
    "") ;;
    --allow-partial) allow_partial=(--allow-partial) ;;
    -h|--help) usage; exit 0 ;;
    *) usage; exit 2 ;;
esac
[[ $# -le 1 ]] || { usage; exit 2; }

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COLLECTOR="$SCRIPT_DIR/../collect.py"
: "${PYTHON_BIN:?set PYTHON_BIN to an absolute executable Python path}"
: "${RESULTS_ROOT:?set RESULTS_ROOT to the absolute shared output directory}"
[[ "$PYTHON_BIN" == /* && -x "$PYTHON_BIN" ]] || {
    echo "PYTHON_BIN must be an absolute executable path" >&2
    exit 2
}
[[ "$RESULTS_ROOT" == /* && -d "$RESULTS_ROOT" ]] || {
    echo "RESULTS_ROOT must be an existing absolute directory" >&2
    exit 2
}
[[ -f "$COLLECTOR" && -r "$COLLECTOR" ]] || {
    echo "collector is missing: $COLLECTOR" >&2
    exit 2
}

exec "$PYTHON_BIN" "$COLLECTOR" \
    --jobs-root "$RESULTS_ROOT/jobs" \
    --output-dir "$RESULTS_ROOT/aggregate" \
    "${allow_partial[@]}"
