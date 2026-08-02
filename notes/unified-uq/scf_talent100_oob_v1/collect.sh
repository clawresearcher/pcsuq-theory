#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REQUIRE_COMPLETE=0
if [[ ${1:-} == --require-complete ]]; then REQUIRE_COMPLETE=1; shift; fi
(( $# == 0 )) || { echo "usage: ./collect.sh [--require-complete]" >&2; exit 2; }
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
PYTHON=$(<"$ROOT/.python_path")
export PYTHONPATH="$ROOT/src:$ROOT/src/notes/unified-uq${PYTHONPATH:+:$PYTHONPATH}"
RUNNER="$ROOT/src/notes/unified-uq/talent100/talent_oob_benchmark_runner.py"
INVENTORY="$ROOT/manifests/talent_regression_inventory.json"
"$PYTHON" "$RUNNER" --aggregate-only --output-root "$RESULTS_BASE/production_main" \
    --prefix talent_aligned_oob_v1 --protocol-family main --inventory-json "$INVENTORY"
"$PYTHON" "$RUNNER" --aggregate-only --output-root "$RESULTS_BASE/production_official_sensitivity" \
    --prefix talent_aligned_oob_v1 --protocol-family official_sensitivity --inventory-json "$INVENTORY"
"$PYTHON" - "$RESULTS_BASE" "$REQUIRE_COMPLETE" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
require = bool(int(sys.argv[2]))
paths = {
    "main": root / "production_main/main/talent_aligned_oob_v1_incremental_aggregate.json",
    "official_sensitivity": root / "production_official_sensitivity/official_sensitivity/talent_aligned_oob_v1_incremental_aggregate.json",
}
reports = {name: json.loads(path.read_text()) for name, path in paths.items()}
for name, report in reports.items():
    expected_jobs = 1000 if name == "main" else 100
    expected_rows = 7000 if name == "main" else 700
    print(
        f"COLLECT {name} jobs={report['valid_job_count']}/{expected_jobs} "
        f"rows={report['method_row_count']}/{expected_rows} "
        f"complete={report['full_suite_complete']} invalid={len(report['invalid_artifacts'])}"
    )
if require and not all(report["full_suite_complete"] for report in reports.values()):
    raise SystemExit("FAIL exact final gates are not satisfied")
PY
if command -v sacct >/dev/null 2>&1 && [[ -f "$ROOT/job_ids/production.env" ]]; then
    "$ROOT/collect_accounting.sh" "$ROOT/job_ids/production.env" "$RESULTS_BASE/accounting/production_sacct.psv"
fi
