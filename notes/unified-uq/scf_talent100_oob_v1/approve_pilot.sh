#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
ACCOUNTING_FILE="$RESULTS_BASE/accounting/pilot_sacct.psv"
REVIEWED_BY=
NOTES=
while (( $# )); do
    case $1 in
        --accounting-file) ACCOUNTING_FILE=${2:?}; shift 2 ;;
        --reviewed-by) REVIEWED_BY=${2:?}; shift 2 ;;
        --notes) NOTES=${2:?}; shift 2 ;;
        *) echo "usage: ./approve_pilot.sh --reviewed-by NAME --notes TEXT [--accounting-file FILE]" >&2; exit 2 ;;
    esac
done
[[ -n $REVIEWED_BY && -n $NOTES ]] || {
    echo "FAIL explicit --reviewed-by and --notes are required after manual pilot/accounting review" >&2
    exit 2
}
PYTHON=$(<"$ROOT/.python_path")
exec "$PYTHON" "$ROOT/bundle_cli.py" approve --results-base "$RESULTS_BASE" \
    --accounting-file "$ACCOUNTING_FILE" --reviewed-by "$REVIEWED_BY" --notes "$NOTES"
