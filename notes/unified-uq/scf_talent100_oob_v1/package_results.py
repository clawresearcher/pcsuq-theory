#!/usr/bin/env python3
"""Quickly package atomically completed TALENT jobs without opening artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
from typing import BinaryIO, cast

from status_quick import PREFIX, SCOPES, classify, quick_status, read_manifest


class HashingWriter:
    """Write-through wrapper that hashes the tar stream without a second read."""

    def __init__(self, raw, digest):
        self.raw = raw
        self.digest = digest

    def write(self, data):
        self.digest.update(data)
        return self.raw.write(data)

    def tell(self):
        return self.raw.tell()

    def flush(self):
        return self.raw.flush()


def add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mode = 0o644
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    archive.addfile(info, io.BytesIO(payload))


def add_file(archive: tarfile.TarFile, path: Path, arcname: str) -> None:
    archive.add(path, arcname=arcname, recursive=False)


def selected_task_files(row: dict[str, str], results_base: Path) -> list[tuple[Path, str]]:
    family = row["protocol_family"]
    output_root = row["output_root"]
    task_id = row["global_task_id"]
    job_dir = (
        results_base
        / output_root
        / family
        / "jobs"
        / row["dataset"]
        / f"seed_{row['seed']}"
    )
    files = [
        job_dir / f"{PREFIX}_rows.csv",
        job_dir / f"{PREFIX}_audit.json",
        job_dir / f"{PREFIX}_arrays.npz",
        results_base / "state" / output_root / f"{family}_task{task_id}.done.json",
    ]
    return [(path, f"results/{path.relative_to(results_base)}") for path in files]


def auxiliary_files(bundle_root: Path, results_base: Path) -> list[tuple[Path, str]]:
    selected = []
    allowed = {".csv", ".json", ".psv", ".tsv", ".sha256", ".env"}
    for root, prefix in (
        (bundle_root / "manifests", "bundle/manifests"),
        (bundle_root / "job_ids", "bundle/job_ids"),
        (results_base / "approval", "results/approval"),
        (results_base / "accounting", "results/accounting"),
    ):
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in allowed:
                selected.append((path, f"{prefix}/{path.relative_to(root)}"))
    return selected


def package(bundle_root: Path, results_base: Path, require_complete: bool) -> Path:
    report = quick_status(bundle_root, results_base)
    selected_rows = []
    family_counts = Counter()
    for family, (manifest_name, _) in SCOPES.items():
        for row in read_manifest(bundle_root / "manifests" / manifest_name):
            status, _ = classify(row, results_base)
            if status == "complete":
                selected_rows.append(row)
                family_counts[family] += 1

    if not selected_rows:
        raise SystemExit("FAIL no atomically completed tasks are available to package")
    full = family_counts["main"] == 1000 and family_counts["official_sensitivity"] == 100
    if require_complete and not full:
        raise SystemExit(
            "FAIL complete package requires main=1000 and official_sensitivity=100; "
            f"found main={family_counts['main']} sensitivity={family_counts['official_sensitivity']}"
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    kind = "complete" if require_complete else "partial"
    destination = results_base / "archive"
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"talent100_oob_quick_{kind}_{timestamp}.tar"
    temporary = destination / f".{target.name}.tmp-{os.getpid()}"
    metadata = {
        "schema": "talent100_quick_package_v1",
        "created_utc": timestamp,
        "package_kind": kind,
        "require_complete": require_complete,
        "selection_semantics": (
            "atomic done marker plus nonempty rows CSV, audit JSON, and arrays NPZ; "
            "artifact contents not opened or validated"
        ),
        "selected_counts": {
            "main": family_counts["main"],
            "official_sensitivity": family_counts["official_sensitivity"],
            "total": len(selected_rows),
        },
        "full_sweep_selected": full,
    }
    status_payload = json.dumps(report, indent=2, sort_keys=True).encode() + b"\n"
    metadata_payload = json.dumps(metadata, indent=2, sort_keys=True).encode() + b"\n"

    digest = hashlib.sha256()
    try:
        with temporary.open("wb") as raw:
            writer = HashingWriter(raw, digest)
            with tarfile.open(
                fileobj=cast(BinaryIO, writer), mode="w|", format=tarfile.PAX_FORMAT
            ) as archive:
                add_bytes(archive, "package/package_metadata.json", metadata_payload)
                add_bytes(archive, "package/quick_status.json", status_payload)
                seen = set()
                members = auxiliary_files(bundle_root, results_base)
                for row in selected_rows:
                    members.extend(selected_task_files(row, results_base))
                for path, arcname in sorted(members, key=lambda item: item[1]):
                    if arcname in seen:
                        raise RuntimeError(f"duplicate archive member: {arcname}")
                    seen.add(arcname)
                    add_file(archive, path, arcname)
            writer.flush()
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    checksum = target.with_suffix(target.suffix + ".sha256")
    checksum.write_text(f"{digest.hexdigest()}  {target.name}\n")
    print(
        f"PACKAGE_OK path={target} sha256={digest.hexdigest()} bytes={target.stat().st_size} "
        f"main={family_counts['main']} sensitivity={family_counts['official_sensitivity']}"
    )
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--results-base", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    package(args.bundle_root.resolve(), args.results_base.resolve(), args.require_complete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
