#!/usr/bin/env python3
"""Verify the frozen science and exact operational bundle payload."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys


ROOT = Path(__file__).resolve().parent
CHECKSUM_RELATIVE_PATH = "manifests/bundle_files.sha256"
SOURCE_SNAPSHOT_RELATIVE_PATH = "manifests/source_snapshot.json"
INVENTORY_RELATIVE_PATH = "manifests/talent_regression_inventory.json"

EXPECTED_SOURCE_SNAPSHOT_SHA256 = (
    "99eabf1361de335096d7f92fa2100fa0a83e045f49d409a37906d444eb1efeab"
)
EXPECTED_SOURCE_COUNT = 8
EXPECTED_INVENTORY_FILE_SHA256 = (
    "9d5acecf4473ddf9b74a55c382c937bf144a83724defda7fed1900539fcfae1d"
)
EXPECTED_INVENTORY_SCIENTIFIC_HASH = (
    "sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c"
)

# These are the only paths omitted from the packaged-file manifest. They are
# created locally by setup, preflight, tests, status, retry, or Slurm jobs.
RUNTIME_ROOT_DIRECTORIES = frozenset(
    {".venv", "logs", "job_ids", "retry_manifests"}
)
RUNTIME_DIRECTORY_NAMES = frozenset(
    {".pytest_cache", ".ruff_cache", "__pycache__"}
)
RUNTIME_ROOT_FILES = frozenset(
    {
        ".python_path",
        ".python_path.tmp",
        ".setup.ok",
        ".setup.ok.tmp",
        ".setup.requirements.sha256",
        ".setup.requirements.sha256.tmp",
        ".preflight.ok",
        ".preflight.ok.tmp",
    }
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class VerificationError(RuntimeError):
    """Raised when frozen or packaged content has drifted."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise VerificationError(f"unsafe manifest path: {value!r}")
    return path.as_posix()


def is_runtime_exclusion(relative_path: str) -> bool:
    parts = PurePosixPath(relative_path).parts
    if not parts:
        return False
    if parts[0] in RUNTIME_ROOT_DIRECTORIES:
        return True
    if any(part in RUNTIME_DIRECTORY_NAMES for part in parts):
        return True
    if len(parts) == 1 and parts[0] in RUNTIME_ROOT_FILES:
        return True
    return relative_path.endswith(".pyc")


def verify_science(root: Path) -> dict[str, str | int]:
    snapshot_path = root / SOURCE_SNAPSHOT_RELATIVE_PATH
    if not snapshot_path.is_file() or snapshot_path.is_symlink():
        raise VerificationError("frozen source snapshot is missing or is not a regular file")
    snapshot_file_hash = sha256_file(snapshot_path)
    if snapshot_file_hash != EXPECTED_SOURCE_SNAPSHOT_SHA256:
        raise VerificationError(
            "source snapshot file hash mismatch: "
            f"expected={EXPECTED_SOURCE_SNAPSHOT_SHA256} actual={snapshot_file_hash}"
        )
    try:
        snapshot = json.loads(snapshot_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise VerificationError(f"cannot parse source snapshot: {exc}") from exc
    files = snapshot.get("files")
    if (
        snapshot.get("schema") != "talent100_source_snapshot_v1"
        or snapshot.get("source_count") != EXPECTED_SOURCE_COUNT
        or not isinstance(files, dict)
        or len(files) != EXPECTED_SOURCE_COUNT
    ):
        raise VerificationError("source snapshot schema/count mismatch")
    for raw_relative, expected_hash in sorted(files.items()):
        relative = _safe_relative_path(raw_relative)
        if not isinstance(expected_hash, str) or not SHA256_RE.fullmatch(expected_hash):
            raise VerificationError(f"invalid source hash for {relative}")
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise VerificationError(f"frozen source is missing or is not regular: {relative}")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise VerificationError(
                f"source snapshot mismatch: {relative} "
                f"expected={expected_hash} actual={actual_hash}"
            )

    inventory_path = root / INVENTORY_RELATIVE_PATH
    if not inventory_path.is_file() or inventory_path.is_symlink():
        raise VerificationError("frozen inventory JSON is missing or is not a regular file")
    inventory_file_hash = sha256_file(inventory_path)
    if inventory_file_hash != EXPECTED_INVENTORY_FILE_SHA256:
        raise VerificationError(
            "inventory JSON file hash mismatch: "
            f"expected={EXPECTED_INVENTORY_FILE_SHA256} actual={inventory_file_hash}"
        )
    try:
        inventory = json.loads(inventory_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise VerificationError(f"cannot parse frozen inventory JSON: {exc}") from exc
    inventory_scientific_hash = inventory.get("inventory_hash")
    if inventory_scientific_hash != EXPECTED_INVENTORY_SCIENTIFIC_HASH:
        raise VerificationError(
            "inventory scientific hash mismatch: "
            f"expected={EXPECTED_INVENTORY_SCIENTIFIC_HASH} "
            f"actual={inventory_scientific_hash}"
        )
    return {
        "source_count": EXPECTED_SOURCE_COUNT,
        "source_snapshot_sha256": snapshot_file_hash,
        "inventory_file_sha256": inventory_file_hash,
        "inventory_scientific_hash": inventory_scientific_hash,
    }


def payload_files(root: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for directory, directory_names, file_names in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        relative_directory = directory_path.relative_to(root)
        kept_directories = []
        for name in sorted(directory_names):
            path = directory_path / name
            relative = (relative_directory / name).as_posix()
            if is_runtime_exclusion(relative):
                continue
            if path.is_symlink():
                raise VerificationError(f"unlisted payload symlink: {relative}")
            kept_directories.append(name)
        directory_names[:] = kept_directories
        for name in sorted(file_names):
            path = directory_path / name
            relative = (relative_directory / name).as_posix()
            if relative.startswith("./"):
                relative = relative[2:]
            if relative == CHECKSUM_RELATIVE_PATH or is_runtime_exclusion(relative):
                continue
            if path.is_symlink() or not path.is_file():
                raise VerificationError(f"payload path is not a regular file: {relative}")
            files[relative] = path
    return dict(sorted(files.items()))


def parse_checksum_manifest(path: Path) -> dict[str, str]:
    if not path.is_file() or path.is_symlink():
        raise VerificationError("bundle checksum manifest is missing or is not a regular file")
    entries: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if "  " not in line:
            raise VerificationError(f"invalid checksum line {line_number}")
        expected_hash, raw_path = line.split("  ", 1)
        if not SHA256_RE.fullmatch(expected_hash) or not raw_path.startswith("./"):
            raise VerificationError(f"invalid checksum line {line_number}")
        relative = _safe_relative_path(raw_path[2:])
        if relative == CHECKSUM_RELATIVE_PATH or is_runtime_exclusion(relative):
            raise VerificationError(f"checksum manifest lists an excluded path: {relative}")
        if relative in entries:
            raise VerificationError(f"duplicate checksum path: {relative}")
        entries[relative] = expected_hash
    if not entries:
        raise VerificationError("bundle checksum manifest is empty")
    return entries


def write_checksum_manifest(root: Path) -> int:
    files = payload_files(root)
    lines = [f"{sha256_file(path)}  ./{relative}\n" for relative, path in files.items()]
    destination = root / CHECKSUM_RELATIVE_PATH
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text("".join(lines))
    temporary.replace(destination)
    return len(files)


def verify_payload(root: Path) -> dict[str, str | int]:
    checksum_path = root / CHECKSUM_RELATIVE_PATH
    entries = parse_checksum_manifest(checksum_path)
    files = payload_files(root)
    listed = set(entries)
    actual = set(files)
    missing = sorted(listed - actual)
    unlisted = sorted(actual - listed)
    if missing:
        raise VerificationError(f"missing listed files: {', '.join(missing[:10])}")
    if unlisted:
        raise VerificationError(f"unlisted payload files: {', '.join(unlisted[:10])}")
    for relative, expected_hash in entries.items():
        actual_hash = sha256_file(files[relative])
        if actual_hash != expected_hash:
            raise VerificationError(
                f"payload checksum mismatch: {relative} "
                f"expected={expected_hash} actual={actual_hash}"
            )
    return {
        "payload_files": len(files),
        "manifest_identity": "sha256:" + sha256_file(checksum_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--science-only",
        action="store_true",
        help="verify frozen source and inventory before safe staging",
    )
    modes.add_argument(
        "--write-manifest",
        action="store_true",
        help="regenerate the exact packaged-file checksum manifest",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    science = verify_science(ROOT)
    if args.science_only:
        print(
            "BUNDLE_SCIENCE_OK "
            f"sources={science['source_count']} "
            f"source_snapshot_sha256={science['source_snapshot_sha256']} "
            f"inventory_file_sha256={science['inventory_file_sha256']} "
            f"inventory_scientific_hash={science['inventory_scientific_hash']}"
        )
        return 0
    if args.write_manifest:
        count = write_checksum_manifest(ROOT)
        print(f"BUNDLE_MANIFEST_WRITTEN payload_files={count}")
    payload = verify_payload(ROOT)
    print(
        "BUNDLE_VERIFY_OK "
        f"sources={science['source_count']} payload_files={payload['payload_files']} "
        f"inventory_file_sha256={science['inventory_file_sha256']} "
        f"inventory_scientific_hash={science['inventory_scientific_hash']} "
        f"manifest_identity={payload['manifest_identity']}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except VerificationError as exc:
        print(f"BUNDLE_VERIFY_FAIL {exc}", file=sys.stderr)
        raise SystemExit(1)
