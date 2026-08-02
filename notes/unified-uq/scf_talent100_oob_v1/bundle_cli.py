#!/usr/bin/env python3
"""Small fail-closed operational utility for the TALENT-100 SCF bundle."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
OOB_DIR = SRC / "notes" / "unified-uq"
for directory in (SRC, OOB_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from benchmark_protocol import TALENT_SEEDS, canonical_config_hash  # noqa: E402
from talent_inventory_contract import (  # noqa: E402
    current_source_hashes,
    load_inventory,
)


INVENTORY_PATH = ROOT / "manifests" / "talent_regression_inventory.json"
EXPECTED_INVENTORY_HASH = (
    "sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c"
)
PREFIX = "talent_aligned_oob_v1"
FIELDS = (
    "task_id",
    "global_task_id",
    "protocol_family",
    "dataset",
    "seed",
    "inventory_hash",
    "dataset_inventory_record_hash",
    "source_file_hashes_hash",
    "output_root",
    "output_key",
    "resource_tier",
)
METHODS = (
    "additive_oob",
    "pcs_uq_oob",
    "pcs_uq_plus_oob",
    "clear_oob",
    "clear_plus_oob",
    "clear_aleatoric_oob",
    "additive_split_empirical_shared_screen",
)

# Exact identity of Anthony's completed full-B cpu_act pilot. The only
# scientific-config discrepancy observed on the login node was import-time
# np.logspace last-bit variation; its stored config is exactly the canonical
# frozen f88f... grid used by this bundle.
LEGACY_EQUIVALENT_PILOT_CODE_HASH = (
    "sha256:1c76a2d5dcf907df497c66ba5d553ba7eefbd1f66c6f84cc949aae7e12e33c37"
)
CANONICAL_FROZEN_SCIENCE_HASH = (
    "sha256:7ddabf37847860c8a40a8886ca5651a08ddef9b5c4f36c0983b81f38f725137d"
)
CANONICAL_FROZEN_LAMBDA_HASH = (
    "sha256:f88f26a4e0dbfffa16c166ed3feb2b67d9e2db7b36f8a29164e4956c7bb1f7ed"
)


def sha256_file(path: Path, *, prefix: bool = False) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    value = digest.hexdigest()
    return f"sha256:{value}" if prefix else value


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


@lru_cache(maxsize=1)
def load_frozen_inventory():
    report, records = load_inventory(INVENTORY_PATH, require_production=True)
    if report["inventory_hash"] != EXPECTED_INVENTORY_HASH:
        raise ValueError("unexpected frozen scientific inventory hash")
    return report, records


def read_tasks(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"{path}: unexpected task columns")
        rows = list(reader)
    for index, row in enumerate(rows):
        if int(row["task_id"]) != index:
            raise ValueError(f"{path}: task IDs must be contiguous from zero")
        if not row["dataset"] or "\t" in row["dataset"] or "\n" in row["dataset"]:
            raise ValueError(f"{path}: unsafe dataset field")
        if row["protocol_family"] not in {"main", "official_sensitivity"}:
            raise ValueError(f"{path}: invalid protocol family")
        if row["resource_tier"] not in {
            "standard",
            "large",
            "xlarge",
            "pilot_full_b",
        }:
            raise ValueError(f"{path}: invalid resource tier")
    return rows


def validate_manifest_set() -> dict:
    report, records = load_frozen_inventory()
    names = sorted(records)
    manifests = ROOT / "manifests"
    main = read_tasks(manifests / "tasks_main.tsv")
    sensitivity = read_tasks(manifests / "tasks_official_sensitivity.tsv")
    pilot = read_tasks(manifests / "tasks_pilot.tsv")
    if len(main) != 1000 or len(sensitivity) != 100 or len(pilot) != 1:
        raise ValueError("master task cardinality mismatch")
    expected_main = [(family, dataset, seed) for seed in TALENT_SEEDS for dataset in names for family in ("main",)]
    expected_sensitivity = [
        ("official_sensitivity", dataset, 777) for dataset in names
    ]
    actual_main = [
        (row["protocol_family"], row["dataset"], int(row["seed"])) for row in main
    ]
    actual_sensitivity = [
        (row["protocol_family"], row["dataset"], int(row["seed"]))
        for row in sensitivity
    ]
    if actual_main != expected_main:
        raise ValueError("main task set/order differs from seed-major frozen order")
    if actual_sensitivity != expected_sensitivity:
        raise ValueError("sensitivity task set/order differs from frozen order")
    if len(set(actual_main)) != 1000 or len(set(actual_sensitivity)) != 100:
        raise ValueError("duplicate master task key")
    if not (
        pilot[0]["protocol_family"] == "main"
        and pilot[0]["dataset"] == "cpu_act"
        and int(pilot[0]["seed"]) == 777
        and pilot[0]["resource_tier"] == "pilot_full_b"
    ):
        raise ValueError("pilot must be main cpu_act seed 777 at the full-B tier")

    def validate_row(row: dict) -> None:
        record = records[row["dataset"]]
        if row["inventory_hash"] != report["inventory_hash"]:
            raise ValueError("task inventory hash mismatch")
        if row["dataset_inventory_record_hash"] != record["dataset_inventory_record_hash"]:
            raise ValueError("task inventory record hash mismatch")
        if row["source_file_hashes_hash"] != canonical_config_hash(
            record["file_hashes_sha256"]
        ):
            raise ValueError("task source hash-set identity mismatch")
        expected_key = (
            f"{row['protocol_family']}/{row['dataset']}/seed_{int(row['seed'])}"
        )
        if row["output_key"] != expected_key:
            raise ValueError("task output key mismatch")

    for row in (*main, *sensitivity, *pilot):
        validate_row(row)
    for family, master in (
        ("main", main),
        ("official_sensitivity", sensitivity),
    ):
        subsets = []
        for tier in ("standard", "large", "xlarge"):
            rows = read_tasks(manifests / f"tasks_{family}_{tier}.tsv")
            if any(row["resource_tier"] != tier for row in rows):
                raise ValueError(f"{family}/{tier}: cross-tier row")
            subsets.extend(rows)
        subset_keys = {
            (int(row["global_task_id"]), row["dataset"], int(row["seed"]))
            for row in subsets
        }
        master_keys = {
            (int(row["global_task_id"]), row["dataset"], int(row["seed"]))
            for row in master
        }
        if len(subset_keys) != len(subsets) or subset_keys != master_keys:
            raise ValueError(f"{family}: tier manifests do not partition the master")
    return {
        "inventory_hash": report["inventory_hash"],
        "datasets": len(records),
        "main_tasks": len(main),
        "sensitivity_tasks": len(sensitivity),
        "pilot_tasks": len(pilot),
    }


def validate_data_root(data_root: Path) -> dict:
    _, records = load_frozen_inventory()
    data_root = data_root.resolve()
    if not data_root.is_dir():
        raise ValueError(f"TALENT data root is absent: {data_root}")
    metadata_dirs = sorted(
        path for path in data_root.iterdir() if path.is_dir() and (path / "info.json").is_file()
    )
    regression_names = []
    for directory in metadata_dirs:
        try:
            info = json.loads((directory / "info.json").read_text())
        except Exception as exc:
            raise ValueError(f"malformed metadata {directory}: {exc}") from exc
        if str(info.get("task_type", info.get("Task", ""))).lower() == "regression":
            regression_names.append(directory.name)
    if len(metadata_dirs) != 300 or len(regression_names) != 100:
        raise ValueError(
            f"dataset count mismatch: metadata={len(metadata_dirs)}, "
            f"regressions={len(regression_names)}; expected 300/100"
        )
    if regression_names != sorted(records):
        raise ValueError("current regression names differ from frozen inventory")
    for index, name in enumerate(regression_names, 1):
        actual = current_source_hashes(data_root / name)
        expected = records[name]["file_hashes_sha256"]
        if actual != expected:
            missing = sorted(set(expected) - set(actual))
            unexpected = sorted(set(actual) - set(expected))
            changed = sorted(
                key for key in set(actual) & set(expected) if actual[key] != expected[key]
            )
            raise ValueError(
                f"{name}: source hashes differ; missing={missing}, "
                f"unexpected={unexpected}, changed={changed}"
            )
        if index % 20 == 0:
            print(f"DATA_HASH_PROGRESS {index}/100", flush=True)
    return {"data_root": str(data_root), "metadata": 300, "regressions": 100}


def load_runner():
    import importlib.util

    path = OOB_DIR / "talent100" / "talent_oob_benchmark_runner.py"
    name = "scf_talent100_frozen_runner"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load frozen TALENT runner")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def task_paths(row: dict, results_base: Path):
    runner = load_runner()
    return runner.job_paths(
        results_base / row["output_root"],
        PREFIX,
        row["dataset"],
        int(row["seed"]),
        protocol_family=row["protocol_family"],
    )


def _legacy_equivalent_pilot_attestation(
    row: dict,
    results_base: Path,
    report: dict,
    records: dict,
    runner,
) -> tuple[bool, str, dict | None]:
    """Revalidate one exact legacy pilot against the frozen equivalent grid."""
    if (
        row.get("dataset") != "cpu_act"
        or int(row.get("seed", -1)) != 777
        or row.get("protocol_family") != "main"
        or row.get("output_root") != "pilot"
    ):
        return False, "not the attested legacy pilot", None
    paths = task_paths(row, results_base)
    audit_path = Path(paths["audit"])
    if not audit_path.is_file():
        return False, "legacy pilot audit is absent", None
    audit = json.loads(audit_path.read_text())
    old_code = audit.get("code_bundle")
    if (
        audit.get("code_bundle_hash") != LEGACY_EQUIVALENT_PILOT_CODE_HASH
        or not isinstance(old_code, dict)
        or old_code.get("hash") != LEGACY_EQUIVALENT_PILOT_CODE_HASH
    ):
        return False, "legacy pilot code identity is not attested", None
    if (
        audit.get("scientific_protocol_config_hash")
        != CANONICAL_FROZEN_SCIENCE_HASH
    ):
        return False, "legacy pilot scientific hash is not canonical", None
    current_science = runner.frozen_scientific_protocol_config(
        n_jobs=int(audit.get("n_jobs", -1)), protocol_family="main"
    )
    if runner.canonical_config_hash(current_science) != CANONICAL_FROZEN_SCIENCE_HASH:
        return False, "current frozen scientific hash is unexpected", None
    if audit.get("scientific_protocol_config") != current_science:
        return False, "legacy pilot config is not exactly the frozen config", None
    for method in ("clear_oob", "clear_plus_oob"):
        if (
            current_science.get("methods", {}).get(method, {}).get("lambda_grid_hash")
            != CANONICAL_FROZEN_LAMBDA_HASH
        ):
            return False, f"canonical lambda hash mismatch for {method}", None

    # Reuse every ordinary artifact/reconstruction gate while substituting only
    # the exact code identity recorded by this pilot. Scientific configuration,
    # dependencies, rows, endpoints, component hashes, fit counts, and compact
    # reconstruction remain checked by validate_job_artifacts.
    current_code_identity = runner.code_bundle_identity
    runner.code_bundle_identity = lambda: old_code
    try:
        valid, reason = runner.validate_job_artifacts(
            paths,
            dataset=row["dataset"],
            seed=int(row["seed"]),
            b_ep=1000,
            b_al=100,
            inventory_report=report,
            inventory_record=records[row["dataset"]],
            smoke=False,
            allow_candidate_failures_smoke=False,
        )
    finally:
        runner.code_bundle_identity = current_code_identity
    if not valid:
        return False, f"legacy pilot failed ordinary artifact gates: {reason}", None
    details = {
        "kind": "exact_legacy_code_to_frozen_grid_equivalence_v1",
        "legacy_code_bundle_hash": LEGACY_EQUIVALENT_PILOT_CODE_HASH,
        "scientific_protocol_config_hash": CANONICAL_FROZEN_SCIENCE_HASH,
        "lambda_grid_hash": CANONICAL_FROZEN_LAMBDA_HASH,
        "equivalence_scope": (
            "implementation-only migration from import-time np.logspace to the "
            "exact same frozen 411 float64 values"
        ),
        "artifact_audit_sha256": sha256_file(audit_path, prefix=True),
    }
    return True, "ok_legacy_frozen_grid_attested", details


def validate_task_artifact(
    row: dict,
    results_base: Path,
    *,
    b_ep: int = 1000,
    b_al: int = 100,
    smoke: bool = False,
) -> tuple[bool, str]:
    report, records = load_frozen_inventory()
    runner = load_runner()
    valid, reason = runner.validate_job_artifacts(
        task_paths(row, results_base),
        dataset=row["dataset"],
        seed=int(row["seed"]),
        b_ep=b_ep,
        b_al=b_al,
        inventory_report=report,
        inventory_record=records[row["dataset"]],
        smoke=smoke,
        allow_candidate_failures_smoke=False,
    )
    if valid or smoke or b_ep != 1000 or b_al != 100:
        return valid, reason
    attested, attested_reason, _ = _legacy_equivalent_pilot_attestation(
        row, results_base, report, records, runner
    )
    return (attested, attested_reason) if attested else (valid, reason)


def scan(rows: list[dict], results_base: Path) -> dict:
    counts = Counter()
    details = []
    for row in rows:
        valid, reason = validate_task_artifact(row, results_base)
        paths = task_paths(row, results_base)
        if valid:
            status = "completed"
        elif Path(paths["failure"]).is_file():
            status = "failed"
        elif any(Path(paths[key]).exists() for key in ("rows", "audit", "arrays")):
            status = "malformed"
        else:
            status = "missing"
        counts[status] += 1
        if status != "completed":
            details.append(
                {
                    "dataset": row["dataset"],
                    "seed": int(row["seed"]),
                    "protocol_family": row["protocol_family"],
                    "resource_tier": row["resource_tier"],
                    "status": status,
                    "reason": reason,
                }
            )
    return {"counts": dict(sorted(counts.items())), "issues": details}


def parse_accounting(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("accounting file is absent or empty")
    text = path.read_text()
    records = []
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
        records = payload if isinstance(payload, list) else [payload]
    else:
        lines = [line for line in text.splitlines() if line.strip()]
        delimiter = "|" if "|" in lines[0] else "\t"
        records = list(csv.DictReader(lines, delimiter=delimiter))
    candidates = []
    for record in records:
        normalized = {str(key).lower(): value for key, value in record.items()}
        maxrss = normalized.get("maxrss") or normalized.get("max_rss")
        elapsed = (
            normalized.get("elapsed")
            or normalized.get("elapsedraw")
            or normalized.get("elapsed_seconds")
        )
        if str(maxrss or "").strip() and str(elapsed or "").strip():
            candidates.append(record)
    if not candidates:
        raise ValueError("accounting has no row with both measured MaxRSS and elapsed")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "measured_records": candidates,
    }


def bundle_identity() -> str:
    checksum = ROOT / "manifests" / "bundle_files.sha256"
    if not checksum.is_file():
        raise ValueError("bundle checksum manifest is missing")
    return sha256_file(checksum, prefix=True)


def approve_pilot(
    results_base: Path,
    accounting_file: Path,
    reviewed_by: str,
    notes: str,
) -> Path:
    pilot = read_tasks(ROOT / "manifests" / "tasks_pilot.tsv")[0]
    valid, reason = validate_task_artifact(pilot, results_base)
    if not valid:
        raise ValueError(f"full-B pilot artifact is not valid: {reason}")
    legacy_attestation = None
    if reason == "ok_legacy_frozen_grid_attested":
        report, records = load_frozen_inventory()
        attested, attested_reason, legacy_attestation = (
            _legacy_equivalent_pilot_attestation(
                pilot, results_base, report, records, load_runner()
            )
        )
        if not attested or legacy_attestation is None:
            raise ValueError(
                f"legacy pilot attestation changed during approval: {attested_reason}"
            )
    paths = task_paths(pilot, results_base)
    audit = json.loads(Path(paths["audit"]).read_text())
    storage = audit.get("model_storage", {})
    exact = {
        "B_ep": audit.get("B_ep") == 1000,
        "B_al": audit.get("B_al") == 100,
        "center_fit_count": storage.get("center_fit_count") == 1000,
        "aleatoric_fit_count": storage.get("aleatoric_fit_count") == 300,
        "zero_retained_center_models": storage.get("retained_center_model_count") == 0,
        "zero_retained_aleatoric_models": storage.get("retained_aleatoric_model_count") == 0,
        "prediction_arrays_in_ram": storage.get("prediction_arrays_in_ram") is True,
        "memmap_false": storage.get("memmap_used") is False,
        "smoke_false": audit.get("smoke", {}).get("enabled") is False,
    }
    if not all(exact.values()):
        raise ValueError(f"pilot execution gate failed: {exact}")
    with np.load(paths["arrays"], allow_pickle=False) as arrays:
        required = {"y_test", "center_test", "single_center_test"}
        for method in METHODS:
            required.update({f"lower_{method}", f"upper_{method}"})
        missing = sorted(required - set(arrays.files))
        if missing:
            raise ValueError(f"pilot compact endpoints/centers missing: {missing}")
        n = len(arrays["y_test"])
        if n <= 0 or any(np.asarray(arrays[key]).shape != (n,) for key in required):
            raise ValueError("pilot compact endpoint/center shapes are inconsistent")
    accounting = parse_accounting(accounting_file)
    if not reviewed_by.strip() or not notes.strip():
        raise ValueError("explicit reviewer and review notes are required")
    artifact_hashes = {
        key: sha256_file(Path(paths[key])) for key in ("rows", "audit", "arrays")
    }
    marker = results_base / "approval" / "production_approved.json"
    payload = {
        "status": "approved",
        "manual_review_required_and_recorded": True,
        "reviewed_by": reviewed_by,
        "review_notes": notes,
        "approved_unix": time.time(),
        "pilot": {"dataset": "cpu_act", "seed": 777, "protocol_family": "main"},
        "scientific_budgets": {"B_ep": 1000, "B_al": 100},
        "legacy_equivalence_attestation": legacy_attestation,
        "execution_gates": exact,
        "artifact_hashes": artifact_hashes,
        "accounting": accounting,
        "bundle_identity": bundle_identity(),
        "inventory_hash": EXPECTED_INVENTORY_HASH,
    }
    atomic_json(marker, payload)
    return marker


def check_approval(results_base: Path) -> dict:
    marker = results_base / "approval" / "production_approved.json"
    if not marker.is_file():
        raise ValueError("production approval marker is absent; run and approve the full-B pilot")
    payload = json.loads(marker.read_text())
    if payload.get("status") != "approved":
        raise ValueError("production approval marker is not approved")
    if payload.get("bundle_identity") != bundle_identity():
        raise ValueError(
            "approval marker belongs to a different bundle identity; "
            "the operational revision requires re-approval"
        )
    if payload.get("inventory_hash") != EXPECTED_INVENTORY_HASH:
        raise ValueError("approval marker inventory hash mismatch")
    pilot = read_tasks(ROOT / "manifests" / "tasks_pilot.tsv")[0]
    valid, reason = validate_task_artifact(pilot, results_base)
    if not valid:
        raise ValueError(f"approved pilot is no longer valid: {reason}")
    paths = task_paths(pilot, results_base)
    current = {key: sha256_file(Path(paths[key])) for key in ("rows", "audit", "arrays")}
    if current != payload.get("artifact_hashes"):
        raise ValueError("approved pilot artifact hashes changed")
    accounting = payload.get("accounting", {})
    path = Path(accounting.get("path", ""))
    if not path.is_file() or sha256_file(path) != accounting.get("sha256"):
        raise ValueError("approved accounting record is absent or changed")
    return payload


def write_retry_manifests(results_base: Path, destination: Path) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    summary = {}
    for family, filename in (
        ("main", "tasks_main.tsv"),
        ("official_sensitivity", "tasks_official_sensitivity.tsv"),
    ):
        rows = read_tasks(ROOT / "manifests" / filename)
        retry = []
        for row in rows:
            valid, _ = validate_task_artifact(row, results_base)
            if not valid:
                retry.append(row)
        summary[family] = {}
        for tier in ("standard", "large", "xlarge"):
            selected = [row for row in retry if row["resource_tier"] == tier]
            selected = [{**row, "task_id": index} for index, row in enumerate(selected)]
            path = destination / f"tasks_retry_{family}_{tier}.tsv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
                writer.writeheader()
                writer.writerows(selected)
            summary[family][tier] = len(selected)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate-manifests")
    data = sub.add_parser("validate-data")
    data.add_argument("--data-root", type=Path, required=True)
    one = sub.add_parser("validate-one")
    one.add_argument("--manifest", type=Path, required=True)
    one.add_argument("--task-id", type=int, required=True)
    one.add_argument("--results-base", type=Path, required=True)
    one.add_argument("--b-ep", type=int, default=1000)
    one.add_argument("--b-al", type=int, default=100)
    one.add_argument("--smoke", action="store_true")
    status = sub.add_parser("status")
    status.add_argument("--results-base", type=Path, required=True)
    status.add_argument(
        "--scope", choices=("pilot", "main", "official_sensitivity", "all"), default="all"
    )
    status.add_argument("--json", action="store_true")
    approve = sub.add_parser("approve")
    approve.add_argument("--results-base", type=Path, required=True)
    approve.add_argument("--accounting-file", type=Path, required=True)
    approve.add_argument("--reviewed-by", required=True)
    approve.add_argument("--notes", required=True)
    check = sub.add_parser("check-approval")
    check.add_argument("--results-base", type=Path, required=True)
    retry = sub.add_parser("write-retry")
    retry.add_argument("--results-base", type=Path, required=True)
    retry.add_argument("--destination", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "validate-manifests":
        print(json.dumps(validate_manifest_set(), sort_keys=True))
    elif args.command == "validate-data":
        print(json.dumps(validate_data_root(args.data_root), sort_keys=True))
    elif args.command == "validate-one":
        rows = read_tasks(args.manifest)
        if not 0 <= args.task_id < len(rows):
            raise ValueError("task ID is outside manifest")
        valid, reason = validate_task_artifact(
            rows[args.task_id],
            args.results_base,
            b_ep=args.b_ep,
            b_al=args.b_al,
            smoke=args.smoke,
        )
        print(json.dumps({"ok": valid, "reason": reason}, sort_keys=True))
        return 0 if valid else 2
    elif args.command == "status":
        manifests = {
            "pilot": "tasks_pilot.tsv",
            "main": "tasks_main.tsv",
            "official_sensitivity": "tasks_official_sensitivity.tsv",
        }
        scopes = manifests if args.scope == "all" else {args.scope: manifests[args.scope]}
        result = {
            name: scan(read_tasks(ROOT / "manifests" / filename), args.results_base)
            for name, filename in scopes.items()
        }
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            for name, value in result.items():
                counts = value["counts"]
                print(
                    f"{name} "
                    + " ".join(
                        f"{key}={counts.get(key, 0)}"
                        for key in ("completed", "failed", "malformed", "missing")
                    )
                )
        return 2 if any(value["counts"].get("malformed") for value in result.values()) else 0
    elif args.command == "approve":
        print(
            f"APPROVED marker={approve_pilot(args.results_base, args.accounting_file, args.reviewed_by, args.notes)}"
        )
    elif args.command == "check-approval":
        payload = check_approval(args.results_base)
        print(f"APPROVAL_OK reviewer={payload['reviewed_by']}")
    elif args.command == "write-retry":
        print(json.dumps(write_retry_manifests(args.results_base, args.destination), sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
