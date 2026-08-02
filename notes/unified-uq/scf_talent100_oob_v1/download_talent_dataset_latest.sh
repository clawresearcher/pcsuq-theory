#!/usr/bin/env bash
set -euo pipefail

# Download the updated TALENT basic benchmark (300 datasets: 100 regression,
# 120 binary classification, 80 multiclass) from the official Hugging Face repo.
#
# Usage:
#   bash scripts/download_talent_dataset_latest.sh
#
# Optional override:
#   TALENT_DATA_BASE=/scratch/users/$USER/TALENT-data \
#     bash scripts/download_talent_dataset_latest.sh

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
BASE=${TALENT_DATA_BASE:-"$REPO_ROOT/full_benchmark_download"}
URL='https://huggingface.co/datasets/LAMDA-Tabular/TALENT/resolve/main/dataset-latest.zip?download=true'
EXPECTED_SHA256='4c8481107153593eb98ef5bb677b00dedfa04cd4c31441babf696a8d100f207c'
ZIP="$BASE/dataset-latest.zip"
PART="$ZIP.part"
DEST="$BASE/dataset-latest"
TMP="$BASE/dataset-latest.extracting.$$"

verify_tree() {
    python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
if not root.is_dir():
    raise SystemExit(f"FAIL data directory does not exist: {root}")

metadata = 0
regression = 0
bad = []
for directory in sorted(root.iterdir()):
    info_path = directory / "info.json"
    if not info_path.is_file():
        continue
    metadata += 1
    try:
        info = json.loads(info_path.read_text())
    except Exception as exc:
        bad.append(f"{directory.name}: {type(exc).__name__}: {exc}")
        continue
    task = str(info.get("task_type", info.get("Task", ""))).lower()
    regression += task == "regression"

if bad:
    raise SystemExit("FAIL malformed metadata:\n" + "\n".join(bad[:20]))
if metadata != 300 or regression != 100:
    raise SystemExit(
        f"FAIL benchmark count mismatch: metadata={metadata}, regression={regression}; "
        "expected 300 and 100"
    )
print(f"VERIFIED data_root={root} metadata={metadata} regression={regression}")
PY
}

mkdir -p "$BASE"

if [[ -d "$DEST/data" ]]; then
    verify_tree "$DEST/data"
    printf 'ALREADY_PRESENT %s\n' "$DEST/data"
    exit 0
fi
if [[ -e "$DEST" ]]; then
    printf 'FAIL destination exists but is incomplete: %s\n' "$DEST" >&2
    exit 1
fi

cleanup() {
    rm -rf -- "$TMP"
}
trap cleanup EXIT

printf 'Downloading official TALENT dataset to %s\n' "$PART"
curl -fL --retry 5 --retry-delay 2 -C - -o "$PART" "$URL"

ACTUAL_SHA256=$(sha256sum "$PART" | awk '{print $1}')
if [[ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]]; then
    printf 'FAIL SHA256 mismatch: expected %s, got %s\n' \
        "$EXPECTED_SHA256" "$ACTUAL_SHA256" >&2
    exit 1
fi
mv -- "$PART" "$ZIP"

mkdir -p "$TMP"
python3 - "$ZIP" "$TMP" <<'PY'
import sys
import zipfile
from pathlib import Path

archive_path = Path(sys.argv[1]).resolve()
destination = Path(sys.argv[2]).resolve()

with zipfile.ZipFile(archive_path) as archive:
    corrupt = archive.testzip()
    if corrupt is not None:
        raise SystemExit(f"FAIL corrupt zip member: {corrupt}")
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if target != destination and destination not in target.parents:
            raise SystemExit(f"FAIL unsafe archive path: {member.filename}")
    archive.extractall(destination)
    print(
        f"EXTRACTED members={len(archive.infolist())} "
        f"bytes={sum(member.file_size for member in archive.infolist())}"
    )
PY

verify_tree "$TMP/data"
mv -- "$TMP" "$DEST"
trap - EXIT
printf 'DONE data_root=%s archive_sha256=%s\n' "$DEST/data" "$EXPECTED_SHA256"
