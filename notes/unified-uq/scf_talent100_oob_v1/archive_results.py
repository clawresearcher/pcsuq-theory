#!/usr/bin/env python3
"""Create a deterministic compact result archive without logs or transient state."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile


def add_tree(archive, root: Path, path: Path, arc_prefix: str) -> None:
    if not path.exists():
        return
    for item in sorted(path.rglob("*")):
        if not item.is_file() or ".inprogress-" in str(item):
            continue
        if item.suffix not in {".csv", ".json", ".npz", ".psv", ".tsv"}:
            continue
        archive.add(item, arcname=f"{arc_prefix}/{item.relative_to(path)}", recursive=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--results-base", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle_root.resolve()
    results = args.results_base.resolve()
    reports = [
        results / "production_main/main/talent_aligned_oob_v1_incremental_aggregate.json",
        results / "production_official_sensitivity/official_sensitivity/talent_aligned_oob_v1_incremental_aggregate.json",
    ]
    if not args.allow_partial:
        for path in reports:
            report = json.loads(path.read_text())
            if report.get("full_suite_complete") is not True:
                raise SystemExit(f"FAIL incomplete production gate: {path}")
    destination = results / "archive"
    destination.mkdir(parents=True, exist_ok=True)
    if args.allow_partial:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = destination / f"talent100_oob_partial_snapshot_{timestamp}.tar.gz"
    else:
        target = destination / "talent100_oob_compact_results_v1.tar.gz"
    temporary = target.with_suffix(target.suffix + ".tmp")
    with tarfile.open(temporary, "w:gz") as archive:
        add_tree(archive, bundle, bundle / "manifests", "bundle_manifests")
        add_tree(archive, results, results / "approval", "approval")
        add_tree(archive, results, results / "accounting", "accounting")
        add_tree(archive, results, results / "production_main", "production_main")
        add_tree(
            archive,
            results,
            results / "production_official_sensitivity",
            "production_official_sensitivity",
        )
    temporary.replace(target)
    digest_state = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest_state.update(block)
    digest = digest_state.hexdigest()
    checksum = target.with_suffix(target.suffix + ".sha256")
    checksum.write_text(f"{digest}  {target.name}\n")
    print(f"ARCHIVE_OK path={target} sha256={digest} bytes={target.stat().st_size}")


if __name__ == "__main__":
    main()
