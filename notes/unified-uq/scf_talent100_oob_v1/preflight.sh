#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
LOCAL=0
if [[ ${1:-} == --local-skip-scf ]]; then LOCAL=1; shift; fi
(( $# == 0 )) || { echo "usage: ./preflight.sh [--local-skip-scf]" >&2; exit 2; }
[[ -f "$ROOT/.setup.ok" && -f "$ROOT/.python_path" ]] || {
    echo "FAIL run ./setup.sh first" >&2
    exit 1
}
PYTHON=$(<"$ROOT/.python_path")
[[ -x $PYTHON ]] || { echo "FAIL setup Python is not executable" >&2; exit 1; }
[[ -n ${TALENT_DATA_ROOT:-} ]] || {
    echo 'FAIL set TALENT_DATA_ROOT=$TALENT_REPO/full_benchmark_download/dataset-latest/data' >&2
    exit 1
}

echo "PREFLIGHT_STAGE bundle_checksums"
"$PYTHON" "$ROOT/verify_bundle.py"
export PYTHONPATH="$ROOT/src:$ROOT/src/notes/unified-uq${PYTHONPATH:+:$PYTHONPATH}"
echo "PREFLIGHT_STAGE manifests_and_imports"
"$PYTHON" "$ROOT/bundle_cli.py" validate-manifests
"$PYTHON" - <<'PY'
import importlib.metadata as m
expected = {
    "numpy": "2.4.3", "pandas": "3.0.3", "scikit-learn": "1.9.0",
    "scipy": "1.16.3", "xgboost": "3.2.0", "quantile-forest": "1.4.2",
    "pygam": "0.12.0", "joblib": "1.5.3", "pytest": "9.1.1",
}
actual = {name: m.version(name) for name in expected}
if actual != expected:
    raise SystemExit(f"FAIL package versions: expected={expected}, actual={actual}")
print("IMPORTS_OK " + " ".join(f"{k}={v}" for k, v in actual.items()))
PY

echo "PREFLIGHT_STAGE exact_dataset_hashes"
"$PYTHON" "$ROOT/bundle_cli.py" validate-data --data-root "$TALENT_DATA_ROOT"

RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
LOG_ROOT=${LOG_ROOT:-"$ROOT/logs"}
mkdir -p "$RESULTS_BASE" "$LOG_ROOT"
[[ -w $RESULTS_BASE && -w $LOG_ROOT ]] || {
    echo "FAIL result/log locations are not writable" >&2
    exit 1
}
free_kib=$(df -Pk "$RESULTS_BASE" | awk 'NR==2 {print $4}')
min_free_kib=$(( ${MIN_FREE_GIB:-8} * 1024 * 1024 ))
if (( free_kib < min_free_kib )); then
    echo "FAIL insufficient free space at $RESULTS_BASE: ${free_kib}KiB < ${min_free_kib}KiB" >&2
    exit 1
fi
echo "SPACE_OK path=$RESULTS_BASE free_kib=$free_kib projected_compact_bytes=2171266812"

if (( LOCAL )); then
    echo "SCF_CHECKS_SKIPPED_EXPLICITLY local_mode=true"
else
    [[ $ROOT == /scratch/users/ozerov/* ]] || {
        echo "FAIL bundle must be extracted below /scratch/users/ozerov/ on SCF" >&2
        exit 1
    }
    [[ $RESULTS_BASE == /scratch/users/ozerov/* ]] || {
        echo "FAIL RESULTS_BASE must be below /scratch/users/ozerov/" >&2
        exit 1
    }
    command -v sbatch >/dev/null 2>&1 || { echo "FAIL sbatch is unavailable" >&2; exit 1; }
    if command -v sinfo >/dev/null 2>&1; then
        partitions=$(sinfo -h -o '%P' | tr ',' '\n' | sed 's/[* ]//g' | sort -u)
        for partition in low high epurdom jsteinhardt; do
            grep -qx "$partition" <<<"$partitions" || {
                echo "FAIL expected SCF partition is absent: $partition" >&2
                exit 1
            }
        done
    fi
    if command -v squeue >/dev/null 2>&1; then
        for file in "$ROOT/job_ids/pilot.env" "$ROOT/job_ids/pilot.env.tmp" \
                    "$ROOT/job_ids/production.env" "$ROOT/job_ids/production.env.tmp" \
                    "$ROOT/job_ids/retry.env" "$ROOT/job_ids/retry.env.tmp"; do
            [[ -f $file ]] || continue
            while IFS='=' read -r key value; do
                [[ $key == *_JOB_ID && $value =~ ^[0-9]+$ ]] || continue
                if [[ -n $(squeue -h -j "$value" 2>/dev/null) ]]; then
                    echo "FAIL active duplicate submission recorded: $key=$value" >&2
                    exit 1
                fi
            done < "$file"
        done
    fi
fi
printf '{"status":"ok","scf_ready":%s,"bundle_root":"%s","data_root":"%s","results_base":"%s"}\n' \
    "$([[ $LOCAL == 0 ]] && echo true || echo false)" "$ROOT" "$TALENT_DATA_ROOT" "$RESULTS_BASE" \
    > "$ROOT/.preflight.ok.tmp"
mv "$ROOT/.preflight.ok.tmp" "$ROOT/.preflight.ok"
echo "PREFLIGHT_OK bundle=$ROOT data=$TALENT_DATA_ROOT results=$RESULTS_BASE logs=$LOG_ROOT"
