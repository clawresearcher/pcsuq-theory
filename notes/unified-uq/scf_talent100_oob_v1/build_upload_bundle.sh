#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
export TZ=UTC

(( $# == 0 )) || { echo "usage: ./build_upload_bundle.sh" >&2; exit 2; }

BUNDLE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUTPUT_DIR=${TALENT_BUNDLE_OUTPUT_DIR:-"$BUNDLE_DIR/../talent100/bundles"}
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(cd -- "$OUTPUT_DIR" && pwd)
ARCHIVE_ROOT=scf_talent100_oob_v1_1
ARCHIVE_NAME="$ARCHIVE_ROOT.tar.gz"
OUTPUT="$OUTPUT_DIR/$ARCHIVE_NAME"
CHECKSUM="$OUTPUT.sha256"
EXPECTED_TASK_SET_SHA256=a5f8dc221ad750bf01a8485e7b032eb7538b58411327b5daaa27abced7fdce9a
EXPECTED_RESOURCE_TIERS_SHA256=a26633f8c59a31af8157c5faa5a965fc6024b0a137b83b357b8134add3bd3b62
EXPECTED_TASK_SCHEMA_SHA256=22dba8a77996d4c52625811e9e0929cb7eefbc39db5bd525b8ab6bdf7b22912f

generated_manifests=(
    manifests/tasks_main.tsv
    manifests/tasks_main_large.tsv
    manifests/tasks_main_standard.tsv
    manifests/tasks_main_xlarge.tsv
    manifests/tasks_official_sensitivity.tsv
    manifests/tasks_official_sensitivity_large.tsv
    manifests/tasks_official_sensitivity_standard.tsv
    manifests/tasks_official_sensitivity_xlarge.tsv
    manifests/tasks_pilot.tsv
    manifests/resource_tiers.json
    manifests/task_schema.json
)

task_set_sha256() {
    local root=$1
    (
        cd -- "$root"
        find manifests -maxdepth 1 -type f -name 'tasks_*.tsv' -print0 | \
            sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
    )
}

verify_frozen_generated_manifests() {
    local root=$1
    [[ $(task_set_sha256 "$root") == "$EXPECTED_TASK_SET_SHA256" ]] || {
        echo "FAIL frozen scientific task manifest set changed" >&2
        return 1
    }
    [[ $(sha256sum "$root/manifests/resource_tiers.json" | awk '{print $1}') == \
       "$EXPECTED_RESOURCE_TIERS_SHA256" ]] || {
        echo "FAIL frozen resource tiers/budgets changed" >&2
        return 1
    }
    [[ $(sha256sum "$root/manifests/task_schema.json" | awk '{print $1}') == \
       "$EXPECTED_TASK_SCHEMA_SHA256" ]] || {
        echo "FAIL frozen task schema changed" >&2
        return 1
    }
}

clean_runtime() {
    local root=$1
    find "$root" -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) \
        -prune -exec rm -rf -- {} +
    find "$root" -type f -name '*.pyc' -delete
    rm -rf -- "$root/.venv" "$root/logs" "$root/job_ids" "$root/retry_manifests"
    rm -f -- "$root/.setup.ok" "$root/.setup.ok.tmp" \
        "$root/.setup.requirements.sha256" \
        "$root/.setup.requirements.sha256.tmp" \
        "$root/.python_path" "$root/.python_path.tmp" \
        "$root/.preflight.ok" "$root/.preflight.ok.tmp"
}

mkdir -p "$OUTPUT_DIR"
temporary_root=$(mktemp -d "$OUTPUT_DIR/.${ARCHIVE_ROOT}.build.XXXXXX")
trap 'rm -rf -- "$temporary_root"' EXIT
staged_bundle="$temporary_root/$ARCHIVE_ROOT"
extracted_parent="$temporary_root/extracted"

# The live repository and external TALENT checkout are deliberately never read.
# Only the already-frozen bundle can enter staging.
"$BUNDLE_DIR/verify_bundle.py" --science-only
clean_runtime "$BUNDLE_DIR"
verify_frozen_generated_manifests "$BUNDLE_DIR"

mkdir -p "$staged_bundle"
(
    cd -- "$BUNDLE_DIR"
    tar \
        --exclude='./.venv' \
        --exclude='./logs' \
        --exclude='./job_ids' \
        --exclude='./retry_manifests' \
        --exclude='./.pytest_cache' \
        --exclude='*/.pytest_cache' \
        --exclude='./.ruff_cache' \
        --exclude='*/.ruff_cache' \
        --exclude='./.setup.ok' \
        --exclude='./.setup.ok.tmp' \
        --exclude='./.setup.requirements.sha256' \
        --exclude='./.setup.requirements.sha256.tmp' \
        --exclude='./.python_path' \
        --exclude='./.python_path.tmp' \
        --exclude='./.preflight.ok' \
        --exclude='./.preflight.ok.tmp' \
        --exclude='__pycache__' \
        --exclude='*.pyc' \
        -cf - .
) | tar -C "$staged_bundle" -xf -
clean_runtime "$staged_bundle"
rm -f -- "$staged_bundle/manifests/bundle_files.sha256"

"$staged_bundle/verify_bundle.py" --science-only
python3 "$staged_bundle/generate_manifests.py"
verify_frozen_generated_manifests "$staged_bundle"
for relative in "${generated_manifests[@]}"; do
    cmp --silent "$BUNDLE_DIR/$relative" "$staged_bundle/$relative" || {
        echo "FAIL deterministic regeneration changed frozen $relative" >&2
        exit 1
    }
done

"$staged_bundle/verify_bundle.py" --write-manifest
"$staged_bundle/verify_bundle.py"
install -m 0644 "$staged_bundle/manifests/bundle_files.sha256" \
    "$BUNDLE_DIR/manifests/bundle_files.sha256"
"$BUNDLE_DIR/verify_bundle.py"

archive_tmp="$OUTPUT.tmp"
checksum_tmp="$CHECKSUM.tmp"
rm -f -- "$archive_tmp" "$checksum_tmp"
tar --sort=name --format=gnu --mtime='2026-07-14 00:00:00Z' \
    --owner=0 --group=0 --numeric-owner \
    -C "$temporary_root" -cf - "$ARCHIVE_ROOT" | gzip -n -9 > "$archive_tmp"
mv -- "$archive_tmp" "$OUTPUT"
(
    cd -- "$OUTPUT_DIR"
    sha256sum "$ARCHIVE_NAME"
) > "$checksum_tmp"
mv -- "$checksum_tmp" "$CHECKSUM"

mkdir -p "$extracted_parent"
tar -xzf "$OUTPUT" -C "$extracted_parent"
[[ -d "$extracted_parent/$ARCHIVE_ROOT" ]] || {
    echo "FAIL archive root is not $ARCHIVE_ROOT/" >&2
    exit 1
}
[[ $(find "$extracted_parent" -mindepth 1 -maxdepth 1 -printf '%f\n') == \
   "$ARCHIVE_ROOT" ]] || {
    echo "FAIL archive contains more than the required root directory" >&2
    exit 1
}
"$extracted_parent/$ARCHIVE_ROOT/verify_bundle.py"
(
    cd -- "$OUTPUT_DIR"
    sha256sum -c "$ARCHIVE_NAME.sha256" >/dev/null
)

echo "BUNDLE_OK path=$OUTPUT bytes=$(stat -c %s "$OUTPUT") sha256=$(awk '{print $1}' "$CHECKSUM") root=$ARCHIVE_ROOT/"
