#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
PYTHON=$(<"$ROOT/.python_path")
exec "$PYTHON" "$ROOT/bundle_cli.py" validate-one \
    --manifest "$ROOT/manifests/tasks_pilot.tsv" --task-id 0 \
    --results-base "$RESULTS_BASE" --b-ep 1000 --b-al 100
