#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
VENV_DIR=${VENV_DIR:-"$ROOT/.venv"}
REQ="$ROOT/requirements.txt"
CONSTRAINTS="$ROOT/constraints.txt"
REQ_HASH=$(
    cd -- "$ROOT"
    sha256sum requirements.txt constraints.txt | sha256sum | awk '{print $1}'
)
TEST_MODE=${SCF_BUNDLE_TEST_MODE:-0}

if [[ $TEST_MODE == 1 ]]; then
    [[ -n ${SCF_TEST_EXTERNAL_PYTHON:-} ]] || {
        echo "FAIL test setup requires SCF_TEST_EXTERNAL_PYTHON" >&2
        exit 2
    }
    PYTHON=$SCF_TEST_EXTERNAL_PYTHON
    [[ -x $PYTHON ]] || { echo "FAIL test Python is not executable: $PYTHON" >&2; exit 2; }
    SETUP_KIND=test_external_python
else
    [[ -z ${SCF_TEST_EXTERNAL_PYTHON:-} ]] || {
        echo "FAIL SCF_TEST_EXTERNAL_PYTHON is forbidden outside test mode" >&2
        exit 2
    }
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        if command -v uv >/dev/null 2>&1; then
            uv venv --python 3.11 "$VENV_DIR"
        else
            python3 - <<'PY'
import sys
if sys.version_info[:2] != (3, 11):
    raise SystemExit(
        "Python 3.11 is required. Load a Python 3.11 module or install uv."
    )
PY
            python3 -m venv "$VENV_DIR"
        fi
    fi
    PYTHON="$VENV_DIR/bin/python"
    SETUP_KIND=bundle_local_venv
    if [[ ! -f "$ROOT/.setup.requirements.sha256" ]] || \
       [[ $(<"$ROOT/.setup.requirements.sha256") != "$REQ_HASH" ]]; then
        if command -v uv >/dev/null 2>&1; then
            uv pip install --python "$PYTHON" -r "$REQ" -c "$CONSTRAINTS"
        else
            "$PYTHON" -m pip install --upgrade pip
            "$PYTHON" -m pip install -r "$REQ" -c "$CONSTRAINTS"
        fi
    fi
fi

"$PYTHON" - "$ROOT" "$REQ_HASH" "$SETUP_KIND" <<'PY'
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
requirements_hash = sys.argv[2]
setup_kind = sys.argv[3]
if sys.version_info[:2] != (3, 11):
    raise SystemExit(f"Python 3.11 is required; found {sys.version.split()[0]}")
expected = {
    "numpy": "2.4.3",
    "pandas": "3.0.3",
    "scikit-learn": "1.9.0",
    "scipy": "1.16.3",
    "xgboost": "3.2.0",
    "quantile-forest": "1.4.2",
    "pygam": "0.12.0",
    "joblib": "1.5.3",
    "pytest": "9.1.1",
}
actual = {name: importlib.metadata.version(name) for name in expected}
if actual != expected:
    raise SystemExit(f"dependency mismatch: expected={expected}, actual={actual}")
for module in (
    "numpy", "pandas", "sklearn", "scipy", "xgboost", "quantile_forest",
    "pygam", "joblib", "pytest",
):
    importlib.import_module(module)
marker = {
    "status": "ok",
    "python": sys.executable,
    "python_version": sys.version.split()[0],
    "setup_kind": setup_kind,
    "requirements_hash": requirements_hash,
    "versions": actual,
}
temporary = root / ".setup.ok.tmp"
temporary.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
temporary.replace(root / ".setup.ok")
PY

printf '%s\n' "$PYTHON" > "$ROOT/.python_path.tmp"
mv "$ROOT/.python_path.tmp" "$ROOT/.python_path"
printf '%s\n' "$REQ_HASH" > "$ROOT/.setup.requirements.sha256.tmp"
mv "$ROOT/.setup.requirements.sha256.tmp" "$ROOT/.setup.requirements.sha256"
export PYTHONPATH="$ROOT/src:$ROOT/src/notes/unified-uq${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" "$ROOT/bundle_cli.py" validate-manifests
echo "SETUP_OK kind=$SETUP_KIND python=$PYTHON requirements_sha256=$REQ_HASH"
