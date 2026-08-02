"""Fail-closed TALENT inventory identity shared by inventory and execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from benchmark_protocol import TALENT_SEEDS, canonical_config_hash
from talent_dataset_adapter import PREPROCESSING_POLICY_ID


INVENTORY_SCHEMA_VERSION = "talent_regression_inventory_v3"
INVENTORY_ALPHA = "0.1"
PRODUCTION_DATASET_COUNT = 100


def _jsonable(value: Any):
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def dataset_inventory_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact path-independent scientific payload for one regression."""
    excluded = {
        "dataset_inventory_record_hash",
        "dataset_directory",
        "error",
    }
    return {
        str(key): _jsonable(value)
        for key, value in sorted(record.items())
        if key not in excluded
    }


def dataset_inventory_record_hash(record: Mapping[str, Any]) -> str:
    return canonical_config_hash(dataset_inventory_payload(record))


def inventory_scientific_payload(report: Mapping[str, Any]) -> dict[str, Any]:
    regressions = [
        dataset_inventory_payload(record)
        for record in report.get("datasets", ())
        if record.get("task_type") == "regression"
    ]
    regressions.sort(key=lambda record: record["dataset_name"])
    policy_id = report.get("preprocessing_policy_id")
    if policy_id is None:
        inferred = {
            record.get("preprocessing_provenance", {}).get("policy_id")
            for record in regressions
        }
        if len(inferred) == 1:
            policy_id = inferred.pop()
        else:
            policy_id = PREPROCESSING_POLICY_ID
    payload = {
        "schema_version": report.get("schema_version"),
        "mode": report.get("mode"),
        "production_claim": report.get("production_claim"),
        "expected_regression_count": report.get("expected_regression_count"),
        "preprocessing_policy_id": policy_id,
        "alpha": INVENTORY_ALPHA,
        "seeds": list(TALENT_SEEDS),
        "regression_datasets": regressions,
    }
    if report.get("schema_version") == INVENTORY_SCHEMA_VERSION:
        payload["protocol_families"] = {
            "main": list(TALENT_SEEDS),
            "official_sensitivity": [777],
        }
    return payload


def inventory_hash(report: Mapping[str, Any]) -> str:
    return canonical_config_hash(inventory_scientific_payload(report))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def current_source_hashes(directory: str | Path) -> dict[str, str]:
    directory = Path(directory).resolve()
    paths = sorted([directory / "info.json", *directory.glob("*.npy")], key=lambda p: p.name)
    return {path.name: _sha256_file(path) for path in paths if path.is_file()}


def validate_inventory_report(report: Mapping[str, Any], *, require_production=False):
    """Recompute every inventory identity and return records keyed by dataset."""
    if not isinstance(report, Mapping):
        raise ValueError("inventory JSON must contain an object")
    schema_version = report.get("schema_version")
    if schema_version not in {INVENTORY_SCHEMA_VERSION, "talent_regression_inventory_v2"}:
        raise ValueError(f"inventory schema must be {INVENTORY_SCHEMA_VERSION}")
    if require_production and schema_version != INVENTORY_SCHEMA_VERSION:
        raise ValueError("production execution requires the v3 protocol-family inventory")
    if report.get("mode") not in {"production", "local-development"}:
        raise ValueError("inventory mode is invalid")
    if report.get("success") is not True:
        raise ValueError("inventory success must be true")
    records = [record for record in report.get("datasets", ()) if record.get("task_type") == "regression"]
    names = [record.get("dataset_name") for record in records]
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("inventory regression dataset names must be nonempty strings")
    if len(names) != len(set(names)):
        raise ValueError("inventory contains duplicate regression dataset names")
    if any(record.get("status") != "ok" for record in records):
        bad = [f"{record.get('dataset_name')}: {record.get('error')}" for record in records if record.get("status") != "ok"]
        raise ValueError(f"inventory contains invalid regression records: {bad}")
    if int(report.get("discovered_regression_count", -1)) != len(records):
        raise ValueError("inventory discovered regression count mismatch")
    if int(report.get("valid_regression_count", -1)) != len(records):
        raise ValueError("inventory valid regression count mismatch")
    if report.get("metadata_errors") or report.get("invalid_regression_datasets") or report.get("duplicate_metadata_names"):
        raise ValueError("inventory records metadata, invalid-regression, or duplicate errors")
    for record in records:
        expected = dataset_inventory_record_hash(record)
        if record.get("dataset_inventory_record_hash") != expected:
            raise ValueError(f"{record['dataset_name']}: dataset inventory record hash mismatch")
        if min(int(record.get(f"{part}_rows", 0)) for part in ("train", "val", "test")) <= 0:
            raise ValueError(f"{record['dataset_name']}: required partition is empty")
        if int(record.get("encoded_features", 0)) <= 0:
            raise ValueError(f"{record['dataset_name']}: encoded feature count is not positive")
        feasibility = record.get("frozen_seed_feasibility")
        if not isinstance(feasibility, Mapping) or set(feasibility) != {str(seed) for seed in TALENT_SEEDS}:
            raise ValueError(f"{record['dataset_name']}: incomplete frozen-seed feasibility")
        bad = [seed for seed, value in feasibility.items() if not isinstance(value, Mapping) or value.get("status") != "ok"]
        if bad:
            raise ValueError(f"{record['dataset_name']}: invalid frozen seeds {bad}")
        if schema_version == "talent_regression_inventory_v2":
            continue
        protocol_feasibility = record.get("protocol_feasibility")
        if not isinstance(protocol_feasibility, Mapping) or set(protocol_feasibility) != {
            "main", "official_sensitivity"
        }:
            raise ValueError(
                f"{record['dataset_name']}: incomplete protocol-family feasibility"
            )
        expected_protocol_seeds = {
            "main": {str(seed) for seed in TALENT_SEEDS},
            "official_sensitivity": {"777"},
        }
        for family, expected_seeds in expected_protocol_seeds.items():
            roles = protocol_feasibility[family]
            if not isinstance(roles, Mapping) or set(roles) != expected_seeds:
                raise ValueError(
                    f"{record['dataset_name']}: incomplete {family} feasibility"
                )
            invalid = [
                seed for seed, value in roles.items()
                if not isinstance(value, Mapping) or value.get("status") != "ok"
            ]
            if invalid:
                raise ValueError(
                    f"{record['dataset_name']}: invalid {family} roles {invalid}"
                )
        main_hashes = {
            value.get("test_row_hash")
            for value in protocol_feasibility["main"].values()
        }
        if len(main_hashes) != len(TALENT_SEEDS):
            raise ValueError(
                f"{record['dataset_name']}: main test-row hashes must differ by seed"
            )
        if any(
            value.get("numeric_imputation_fit_scope") != "main_outer_80_percent"
            for value in protocol_feasibility["main"].values()
        ):
            raise ValueError(f"{record['dataset_name']}: wrong main imputation fit scope")
        sensitivity = protocol_feasibility["official_sensitivity"]["777"]
        if sensitivity.get("numeric_imputation_fit_scope") != "official_train_sensitivity":
            raise ValueError(
                f"{record['dataset_name']}: wrong sensitivity imputation fit scope"
            )
    expected_hash = inventory_hash(report)
    if report.get("inventory_hash") != expected_hash:
        raise ValueError("inventory hash mismatch")
    if require_production:
        if report.get("mode") != "production" or report.get("production_claim") is not True:
            raise ValueError("production execution requires a production inventory claim")
        if int(report.get("expected_regression_count", -1)) != PRODUCTION_DATASET_COUNT or len(records) != PRODUCTION_DATASET_COUNT:
            raise ValueError("production inventory requires exactly 100 regression records")
        if inventory_scientific_payload(report)["preprocessing_policy_id"] != PREPROCESSING_POLICY_ID:
            raise ValueError(
                f"production inventory requires preprocessing policy {PREPROCESSING_POLICY_ID}"
            )
    return {record["dataset_name"]: record for record in records}


def load_inventory(path: str | Path, *, require_production=False):
    path = Path(path).resolve()
    try:
        report = json.loads(path.read_text())
    except Exception as exc:
        raise ValueError(f"cannot read inventory JSON {path}: {type(exc).__name__}: {exc}") from exc
    records = validate_inventory_report(report, require_production=require_production)
    return report, records


def bind_dataset_to_inventory(
    directory: str | Path,
    report,
    records,
    *,
    source_root: str | Path | None = None,
):
    """Bind one dataset to the frozen inventory, allowing an explicit root relocation.

    ``data_root`` is operational provenance and is deliberately excluded from the
    scientific inventory hash.  Production bundles may therefore name the stable
    SCF data root explicitly while retaining the dataset-relative-directory and
    exact per-file hash checks.
    """
    directory = Path(directory).resolve()
    name = directory.name
    if name not in records:
        raise ValueError(f"dataset {name!r} is not present in the inventory")
    root = Path(report["data_root"] if source_root is None else source_root).resolve()
    expected_directory = (
        root / records[name].get("dataset_relative_directory", name)
    ).resolve()
    if directory != expected_directory:
        raise ValueError(
            f"{name}: directory identity mismatch; expected {expected_directory}, got {directory}"
        )
    actual_hashes = current_source_hashes(directory)
    expected_hashes = records[name].get("file_hashes_sha256")
    if actual_hashes != expected_hashes:
        missing = sorted(set(expected_hashes or {}) - set(actual_hashes))
        unexpected = sorted(set(actual_hashes) - set(expected_hashes or {}))
        changed = sorted(
            key for key in set(actual_hashes) & set(expected_hashes or {})
            if actual_hashes[key] != expected_hashes[key]
        )
        raise ValueError(
            f"{name}: source hashes differ from inventory; missing={missing}, "
            f"unexpected={unexpected}, changed={changed}"
        )
    return records[name]


__all__ = [
    "INVENTORY_ALPHA",
    "INVENTORY_SCHEMA_VERSION",
    "PRODUCTION_DATASET_COUNT",
    "bind_dataset_to_inventory",
    "current_source_hashes",
    "dataset_inventory_record_hash",
    "inventory_hash",
    "inventory_scientific_payload",
    "load_inventory",
    "validate_inventory_report",
]
