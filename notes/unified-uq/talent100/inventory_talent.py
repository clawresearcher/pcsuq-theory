#!/usr/bin/env python3
"""Inventory TALENT metadata directories and validate every regression dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from talent_dataset_adapter import (  # noqa: E402
    PARTITIONS,
    PREPROCESSING_POLICY_ID,
    TalentDatasetError,
    categorical_missing_count,
    load_talent_regression_dataset,
    transform_talent_regression_dataset,
)
from benchmark_protocol import (  # noqa: E402
    TALENT_SEEDS,
    canonical_config_hash,
    hash_row_ids,
    talent_main_outer_split_positions,
    talent_screen_split_positions,
)
from talent_inventory_contract import (  # noqa: E402
    INVENTORY_SCHEMA_VERSION,
    dataset_inventory_record_hash,
    inventory_hash,
)
from unified_uq import exact_conformal_order  # noqa: E402


SCHEMA_VERSION = INVENTORY_SCHEMA_VERSION
KNOWN_TASK_TYPES = {"regression", "binclass", "multiclass"}
FINAL_METHOD_COUNT = 7
FINAL_CENTER_COUNT = 2
FINAL_POINTWISE_RATIO_COUNT = 7
FINAL_PARAMETER_COUNT = 4 * FINAL_METHOD_COUNT
FINAL_HASH_SCALAR_COUNT = 16
SHA256_CANONICAL_UNICODE_CODEPOINTS = len("sha256:") + 64
CSV_FIELDS = (
    "dataset_name",
    "metadata_name",
    "task_type",
    "status",
    "error",
    "source",
    "openml_id",
    "train_rows",
    "val_rows",
    "test_rows",
    "non_test_rows",
    "total_rows",
    "raw_numeric_features",
    "raw_categorical_features",
    "raw_total_features",
    "encoded_features",
    "raw_feature_dense_bytes_estimate",
    "encoded_float64_dense_bytes_estimate",
    "source_array_file_bytes",
    "projected_compact_output_bytes",
    "target_min",
    "target_max",
    "target_mean",
    "target_std",
    "target_quantiles_json",
    "target_partition_shapes_json",
    "target_partition_raw_contract_json",
    "target_partition_canonical_contract_json",
    "target_canonical_sha256",
    "source_dtypes_json",
    "raw_numeric_feature_names_json",
    "raw_categorical_feature_names_json",
    "encoded_feature_names_json",
    "category_cardinalities_json",
    "category_config_hash",
    "feature_name_provenance_json",
    "encoded_feature_names_sha256",
    "preprocessing_provenance_json",
    "preprocessing_identity_hash",
    "frozen_seed_feasibility_json",
    "protocol_feasibility_json",
    "dataset_inventory_record_hash",
    "dataset_relative_directory",
    "numeric_object_coerced_count",
    "target_object_coerced_count",
    "numeric_nan_raw_count",
    "numeric_nan_imputed_count",
    "categorical_missing_raw_count",
    "categorical_missing_replaced_count",
    "numeric_nonfinite_count",
    "target_nonfinite_count",
    "categorical_missing_count",
    "missing_required_files_json",
    "file_hashes_sha256_json",
    "file_sizes_bytes_json",
    "transductive_category_level_discovery",
    "metadata_json",
)


def _jsonable(value: Any):
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _sha256_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    if array.dtype.kind == "O":
        payload = [
            {
                "type": f"{type(value).__module__}.{type(value).__qualname__}",
                "value": repr(value),
            }
            for value in array.ravel(order="C")
        ]
        digest.update(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        )
    else:
        digest.update(array.tobytes())
    return "sha256:" + digest.hexdigest()


def _sha256_strings(values: tuple[str, ...]) -> str:
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _source_files(directory: Path) -> list[Path]:
    return sorted(
        [directory / "info.json", *directory.glob("*.npy")],
        key=lambda path: path.name,
    )


def _file_evidence(directory: Path) -> tuple[dict[str, str], dict[str, int]]:
    hashes = {}
    sizes = {}
    for path in _source_files(directory):
        if path.is_file():
            hashes[path.name] = _sha256_file(path)
            sizes[path.name] = path.stat().st_size
    return hashes, sizes


def _required_files(info: Mapping[str, Any]) -> tuple[str, ...]:
    names = [f"y_{part}.npy" for part in PARTITIONS]
    if isinstance(info.get("n_num_features"), int) and info["n_num_features"] > 0:
        names.extend(f"N_{part}.npy" for part in PARTITIONS)
    if isinstance(info.get("n_cat_features"), int) and info["n_cat_features"] > 0:
        names.extend(f"C_{part}.npy" for part in PARTITIONS)
    return tuple(names)


def _empty_record(directory: Path, info: Mapping[str, Any]) -> dict[str, Any]:
    hashes, sizes = _file_evidence(directory)
    missing = [name for name in _required_files(info) if not (directory / name).is_file()]
    source_dtypes = {}
    target_shapes = {}
    numeric_nonfinite = 0
    target_nonfinite = 0
    categorical_missing = 0
    target_numeric = True
    for path in sorted(directory.glob("*.npy"), key=lambda item: item.name):
        try:
            # Trusted, SHA-verified TALENT arrays can be numeric-but-object.
            values = np.load(path, allow_pickle=True)
        except Exception:
            continue
        source_dtypes[path.name] = str(values.dtype)
        if path.name.startswith("y_"):
            target_shapes[path.stem.removeprefix("y_")] = list(values.shape)
            try:
                target_nonfinite += int(
                    np.count_nonzero(~np.isfinite(np.asarray(values, dtype=float)))
                )
            except (TypeError, ValueError):
                target_numeric = False
        elif path.name.startswith("N_"):
            try:
                numeric_nonfinite += int(
                    np.count_nonzero(~np.isfinite(np.asarray(values, dtype=float)))
                )
            except (TypeError, ValueError):
                numeric_nonfinite = None
        elif path.name.startswith("C_"):
            categorical_missing += categorical_missing_count(values)
    raw_numeric = info.get("n_num_features")
    raw_categorical = info.get("n_cat_features")
    raw_total = (
        raw_numeric + raw_categorical
        if isinstance(raw_numeric, int)
        and not isinstance(raw_numeric, bool)
        and isinstance(raw_categorical, int)
        and not isinstance(raw_categorical, bool)
        else None
    )
    train_rows = info.get("train_size")
    val_rows = info.get("val_size")
    test_rows = info.get("test_size")
    sizes_are_int = all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in (train_rows, val_rows, test_rows)
    )
    return {
        "dataset_name": directory.name,
        "metadata_name": info.get("name", directory.name),
        "task_type": info.get("task_type"),
        "status": "not_validated",
        "error": None,
        "source": info.get("source"),
        "openml_id": info.get("openml_id"),
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "non_test_rows": train_rows + val_rows if sizes_are_int else None,
        "total_rows": train_rows + val_rows + test_rows if sizes_are_int else None,
        "raw_numeric_features": raw_numeric,
        "raw_categorical_features": raw_categorical,
        "raw_total_features": raw_total,
        "encoded_features": None,
        "raw_feature_dense_bytes_estimate": None,
        "encoded_float64_dense_bytes_estimate": None,
        "source_array_file_bytes": sum(
            size for name, size in sizes.items() if name.endswith(".npy")
        ),
        "projected_compact_output_bytes": None,
        "target_min": None,
        "target_max": None,
        "target_mean": None,
        "target_std": None,
        "target_quantiles": None,
        "target_partition_shapes": target_shapes,
        "target_partition_raw_contract": None,
        "target_partition_canonical_contract": None,
        "target_canonical_sha256": None,
        "source_dtypes": source_dtypes,
        "raw_numeric_feature_names": None,
        "raw_categorical_feature_names": None,
        "encoded_feature_names": None,
        "category_cardinalities": None,
        "category_config_hash": None,
        "feature_name_provenance": None,
        "encoded_feature_names_sha256": None,
        "preprocessing_provenance": None,
        "preprocessing_identity_hash": None,
        "frozen_seed_feasibility": None,
        "protocol_feasibility": None,
        "dataset_inventory_record_hash": None,
        "dataset_relative_directory": directory.name,
        "numeric_object_coerced_count": None,
        "target_object_coerced_count": None,
        "numeric_nan_raw_count": None,
        "numeric_nan_imputed_count": None,
        "categorical_missing_raw_count": None,
        "categorical_missing_replaced_count": None,
        "numeric_nonfinite_count": numeric_nonfinite,
        "target_nonfinite_count": target_nonfinite if target_numeric else None,
        "categorical_missing_count": categorical_missing,
        "missing_required_files": missing,
        "file_hashes_sha256": hashes,
        "file_sizes_bytes": sizes,
        "transductive_category_level_discovery": None,
        "metadata": dict(info),
    }


def inventory_regression_directory(directory: Path, info: Mapping[str, Any]):
    record = _empty_record(directory, info)
    try:
        data = load_talent_regression_dataset(directory, materialize_encoded=False)
    except Exception as exc:
        record["status"] = "invalid_regression"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    y = np.concatenate([data.train.y, data.val.y, data.test.y])
    quantile_probabilities = (0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0)
    quantiles = np.quantile(y, quantile_probabilities)
    raw_contract = {}
    canonical_contract = {}
    for part in PARTITIONS:
        raw = np.load(directory / f"y_{part}.npy", allow_pickle=True)
        canonical = np.asarray(getattr(data, part).y, dtype=np.float64)
        raw_contract[part] = {
            "shape": list(raw.shape), "dtype": str(raw.dtype), "hash": _sha256_array(raw)
        }
        canonical_contract[part] = {
            "shape": list(canonical.shape), "dtype": str(canonical.dtype),
            "hash": _sha256_array(canonical),
        }
    shapes = {part: raw_contract[part]["shape"] for part in PARTITIONS}
    all_y = y
    all_row_ids = data.train.row_ids + data.val.row_ids + data.test.row_ids

    def assess_roles(seed, fit_positions, test_positions, imputation_fit_ids, scope):
        try:
            transformed = transform_talent_regression_dataset(
                data,
                numeric_imputation_fit_row_ids=imputation_fit_ids,
                imputation_scope=scope,
                materialize_encoded=False,
            )
            fit_positions = np.asarray(fit_positions, dtype=np.int64)
            test_positions = np.asarray(test_positions, dtype=np.int64)
            pool_y = all_y[fit_positions]
            train_pos, validation_pos = talent_screen_split_positions(
                len(fit_positions), seed
            )
            order = exact_conformal_order(len(validation_pos), "0.1")
            reasons = []
            if len(train_pos) < 5:
                reasons.append("screen_train_has_fewer_than_5_rows")
            if len(validation_pos) < 2:
                reasons.append("screen_validation_has_fewer_than_2_rows")
            if not order.attainable:
                reasons.append("additive_exact_rank_unattainable")
            if len(validation_pos) and float(np.ptp(pool_y[validation_pos])) <= 0:
                reasons.append("screen_validation_target_has_no_positive_variation")
            if len(train_pos) and float(np.ptp(pool_y[train_pos])) <= 0:
                reasons.append("screen_train_target_has_no_positive_variation")
            return {
                "status": "ok" if not reasons else "invalid",
                "reasons": reasons,
                "fit_pool_count": len(fit_positions),
                "test_count": len(test_positions),
                "fit_pool_row_hash": hash_row_ids(
                    tuple(all_row_ids[index] for index in fit_positions)
                ),
                "test_row_hash": hash_row_ids(
                    tuple(all_row_ids[index] for index in test_positions)
                ),
                "numeric_imputation_fit_row_hash": hash_row_ids(
                    tuple(imputation_fit_ids)
                ),
                "numeric_imputation_fit_scope": scope,
                "role_transform_hash": transformed.preprocessing_provenance[
                    "role_transform_hash"
                ],
                "numeric_imputation": transformed.preprocessing_provenance[
                    "numeric_imputation"
                ],
                "screen_train_count": len(train_pos),
                "screen_validation_count": len(validation_pos),
                "additive_calibration_count": order.count,
                "additive_calibration_rank": order.rank,
                "additive_calibration_attainable": order.attainable,
                "screen_train_target_range": float(np.ptp(pool_y[train_pos])) if len(train_pos) else None,
                "screen_validation_target_range": float(np.ptp(pool_y[validation_pos])) if len(validation_pos) else None,
            }
        except Exception as exc:
            return {"status": "invalid", "reasons": [f"{type(exc).__name__}: {exc}"]}

    main_feasibility = {}
    for seed in TALENT_SEEDS:
        fit_positions, test_positions = talent_main_outer_split_positions(
            len(all_y), seed
        )
        imputation_fit_ids = tuple(all_row_ids[index] for index in fit_positions)
        main_feasibility[str(seed)] = assess_roles(
            seed,
            fit_positions,
            test_positions,
            imputation_fit_ids,
            "main_outer_80_percent",
        )
    non_test_count = data.non_test.n_rows
    sensitivity_feasibility = {
        "777": assess_roles(
            777,
            np.arange(non_test_count, dtype=np.int64),
            np.arange(non_test_count, data.n_rows, dtype=np.int64),
            data.train.row_ids,
            "official_train_sensitivity",
        )
    }
    protocol_feasibility = {
        "main": main_feasibility,
        "official_sensitivity": sensitivity_feasibility,
    }
    preprocessing_identity = {
        "policy": data.preprocessing_provenance,
        "category_config_hash": data.category_config_hash,
        "raw_numeric_feature_names": data.raw_numeric_feature_names,
        "raw_categorical_feature_names": data.raw_categorical_feature_names,
        "encoded_feature_names": data.encoded_feature_names,
        "source_dtypes": data.source_dtypes,
    }
    preprocessing = dict(data.preprocessing_provenance)
    numeric_coercion = preprocessing.get("numeric_object_coercion", {})
    target_coercion = preprocessing.get("target_object_coercion", {})
    numeric_imputation = preprocessing.get("numeric_imputation", {})
    categorical_imputation = preprocessing.get("categorical_imputation", {})
    numeric_nan_raw = sum(
        int(value.get("total", 0))
        for value in numeric_imputation.get("raw_counts", {}).values()
    )
    numeric_nan_imputed = sum(
        int(value.get("total", 0))
        for value in numeric_imputation.get("imputed_counts", {}).values()
    )
    categorical_missing_raw = sum(
        int(value.get("total", 0))
        for value in categorical_imputation.get("raw_counts", {}).values()
    )
    categorical_missing_replaced = sum(
        int(value.get("total", 0))
        for value in categorical_imputation.get("replaced_counts", {}).values()
    )
    record.update(
        {
            "status": "ok",
            "error": None,
            "train_rows": data.train.n_rows,
            "val_rows": data.val.n_rows,
            "test_rows": data.test.n_rows,
            "non_test_rows": data.non_test.n_rows,
            "total_rows": data.n_rows,
            "raw_numeric_features": data.n_raw_numeric_features,
            "raw_categorical_features": data.n_raw_categorical_features,
            "raw_total_features": data.n_raw_features,
            "encoded_features": data.n_encoded_features,
            "raw_feature_dense_bytes_estimate": data.raw_feature_dense_bytes_estimate,
            "encoded_float64_dense_bytes_estimate": (
                data.encoded_float64_dense_bytes_estimate
            ),
            # Uncompressed NumPy payload estimate for the reconstructible
            # compact artifact: y; two centers; fourteen bounds; seven
            # pointwise ratio arrays; Unicode row IDs; and q/gamma/lambda/beta
            # scalars plus active flags for all seven methods.  Compression and
            # ZIP/header overhead are intentionally not guessed.
            "projected_compact_output_bytes": (
                data.test.n_rows
                * np.dtype(np.float64).itemsize
                * (
                    1
                    + FINAL_CENTER_COUNT
                    + 2 * FINAL_METHOD_COUNT
                    + FINAL_POINTWISE_RATIO_COUNT
                )
                + np.asarray(data.test.row_ids, dtype="U").nbytes
                + np.asarray(data.non_test.row_ids, dtype="U").nbytes
                + main_feasibility["777"].get("screen_validation_count", 0)
                * 3 * np.dtype(np.float64).itemsize
                + data.non_test.n_rows * FINAL_METHOD_COUNT * np.dtype(bool).itemsize
                + FINAL_PARAMETER_COUNT
                * (np.dtype(np.float64).itemsize + np.dtype(bool).itemsize)
                + FINAL_HASH_SCALAR_COUNT
                * SHA256_CANONICAL_UNICODE_CODEPOINTS
                * np.dtype("U1").itemsize
            ),
            "target_min": float(np.min(y)),
            "target_max": float(np.max(y)),
            "target_mean": float(np.mean(y)),
            "target_std": float(np.std(y)),
            "target_quantiles": {
                str(probability): float(value)
                for probability, value in zip(quantile_probabilities, quantiles)
            },
            "target_partition_shapes": shapes,
            "target_partition_raw_contract": raw_contract,
            "target_partition_canonical_contract": canonical_contract,
            "target_canonical_sha256": _sha256_array(y),
            "source_dtypes": dict(data.source_dtypes),
            "raw_numeric_feature_names": list(data.raw_numeric_feature_names),
            "raw_categorical_feature_names": list(
                data.raw_categorical_feature_names
            ),
            "encoded_feature_names": list(data.encoded_feature_names),
            "category_cardinalities": dict(data.category_cardinalities),
            "category_config_hash": data.category_config_hash,
            "feature_name_provenance": dict(data.feature_name_provenance),
            "encoded_feature_names_sha256": _sha256_strings(
                data.encoded_feature_names
            ),
            "numeric_object_coerced_count": sum(
                int(value.get("coerced_value_count", 0))
                for value in numeric_coercion.values()
            ),
            "target_object_coerced_count": sum(
                int(value.get("coerced_value_count", 0))
                for value in target_coercion.values()
            ),
            "numeric_nan_raw_count": numeric_nan_raw,
            "numeric_nan_imputed_count": numeric_nan_raw,
            "categorical_missing_raw_count": categorical_missing_raw,
            "categorical_missing_replaced_count": categorical_missing_replaced,
            "numeric_nonfinite_count": 0,
            "target_nonfinite_count": 0,
            "categorical_missing_count": 0,
            "missing_required_files": [],
            "transductive_category_level_discovery": True,
            "preprocessing_provenance": preprocessing,
            "preprocessing_identity_hash": canonical_config_hash(preprocessing_identity),
            "frozen_seed_feasibility": main_feasibility,
            "protocol_feasibility": protocol_feasibility,
        }
    )
    bad_protocol_roles = {
        family: [seed for seed, value in roles.items() if value["status"] != "ok"]
        for family, roles in protocol_feasibility.items()
        if any(value["status"] != "ok" for value in roles.values())
    }
    if min(data.train.n_rows, data.val.n_rows, data.test.n_rows) <= 0:
        record["status"] = "invalid_regression"
        record["error"] = "required train/val/test partitions must all be nonempty"
    elif bad_protocol_roles:
        reasons = {
            family: {seed: protocol_feasibility[family][seed]["reasons"] for seed in seeds}
            for family, seeds in bad_protocol_roles.items()
        }
        record["status"] = "invalid_regression"
        record["error"] = f"protocol/seed feasibility failed: {reasons}"
    record["dataset_inventory_record_hash"] = dataset_inventory_record_hash(record)
    return record


def build_inventory(data_root: Path, *, mode: str, expected_regression_count: int):
    data_root = data_root.resolve()
    directories = sorted(
        [path for path in data_root.iterdir() if path.is_dir() and (path / "info.json").is_file()],
        key=lambda path: path.name,
    )
    records = []
    metadata_errors = []
    metadata_names = []
    for directory in directories:
        try:
            info = json.loads((directory / "info.json").read_text())
            if not isinstance(info, dict):
                raise ValueError("info.json is not an object")
        except Exception as exc:
            info = {}
            record = _empty_record(directory, info)
            record["status"] = "invalid_metadata"
            record["error"] = f"{type(exc).__name__}: {exc}"
            records.append(record)
            metadata_errors.append(directory.name)
            continue
        task_type = info.get("task_type")
        metadata_name = info.get("name", directory.name)
        if not isinstance(metadata_name, str) or not metadata_name.strip():
            record = _empty_record(directory, info)
            record["status"] = "invalid_metadata"
            record["error"] = (
                "ValueError: info.json name must be a nonempty scalar string "
                "identifier"
            )
            records.append(record)
            metadata_errors.append(directory.name)
            continue
        if task_type == "regression":
            # Metadata display names may intentionally recur across separate
            # classification/regression variants.  Uniqueness is required
            # within the 100-regression estimand, not across all 300 tasks.
            metadata_names.append(metadata_name)
            records.append(inventory_regression_directory(directory, info))
        elif task_type in KNOWN_TASK_TYPES:
            record = _empty_record(directory, info)
            record["status"] = "not_regression"
            records.append(record)
        else:
            record = _empty_record(directory, info)
            record["status"] = "ambiguous_task_type"
            record["error"] = f"Unknown task_type {task_type!r}"
            records.append(record)
            metadata_errors.append(directory.name)

    duplicate_metadata_names = sorted(
        {name for name in metadata_names if metadata_names.count(name) > 1}
    )
    regression = [record for record in records if record["task_type"] == "regression"]
    invalid_regression = [
        record["dataset_name"] for record in regression if record["status"] != "ok"
    ]
    valid_regression = [record for record in regression if record["status"] == "ok"]
    count_matches = len(regression) == expected_regression_count
    success = (
        count_matches
        and not invalid_regression
        and not metadata_errors
        and not duplicate_metadata_names
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "production_claim": mode == "production" and success,
        "preprocessing_policy_id": PREPROCESSING_POLICY_ID,
        "data_root": str(data_root),
        "expected_regression_count": expected_regression_count,
        "discovered_metadata_directory_count": len(directories),
        "discovered_regression_count": len(regression),
        "valid_regression_count": len(valid_regression),
        "expected_count_matches": count_matches,
        "invalid_regression_datasets": invalid_regression,
        "metadata_errors": metadata_errors,
        "duplicate_metadata_names": duplicate_metadata_names,
        "success": success,
        "compact_output_projection_formula": (
            "test_rows * 8 bytes * (y + 2 centers + 2 bounds * 7 methods + "
            "7 pointwise width-ratio arrays) + NumPy Unicode test and fit-pool row-ID bytes + "
            "3 float64 empirical calibration evidence arrays + 7 full-pool covered-bit vectors + "
            "7 * 4 parameter float64 scalars and active bool flags + nine "
            "canonical SHA256 Unicode scalars; uncompressed array payload excludes "
            "compression and container/header overhead"
        ),
        "totals": {
            "regression_rows": sum(record["total_rows"] or 0 for record in valid_regression),
            "encoded_float64_dense_bytes_estimate": sum(
                record["encoded_float64_dense_bytes_estimate"] or 0
                for record in valid_regression
            ),
            "projected_compact_output_bytes": sum(
                record["projected_compact_output_bytes"] or 0
                for record in valid_regression
            ),
            "source_array_file_bytes": sum(
                record["source_array_file_bytes"] or 0 for record in valid_regression
            ),
        },
        "datasets": records,
    }
    report["inventory_hash"] = inventory_hash(report)
    return report


def _csv_value(record: Mapping[str, Any], field: str):
    source = field.removesuffix("_json") if field.endswith("_json") else field
    value = record.get(source)
    if field.endswith("_json"):
        return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"))
    return value


def write_inventory(report: Mapping[str, Any], csv_path: Path, json_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in report["datasets"]:
            writer.writerow({field: _csv_value(record, field) for field in CSV_FIELDS})
    json_path.write_text(json.dumps(_jsonable(report), indent=2, sort_keys=True) + "\n")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--expected-regression-count", type=int)
    parser.add_argument(
        "--local-development",
        action="store_true",
        help="Label a bounded local inventory as non-production; requires an explicit count.",
    )
    args = parser.parse_args(argv)
    if args.expected_regression_count is not None and args.expected_regression_count < 0:
        parser.error("--expected-regression-count must be nonnegative")
    if args.local_development:
        if args.expected_regression_count is None:
            parser.error(
                "--local-development requires --expected-regression-count explicitly"
            )
    else:
        if args.expected_regression_count is None:
            args.expected_regression_count = 100
        elif args.expected_regression_count != 100:
            parser.error("production mode requires --expected-regression-count 100")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.data_root.is_dir():
        print(f"FATAL: data root is not a directory: {args.data_root}", file=sys.stderr)
        return 2
    try:
        report = build_inventory(
            args.data_root,
            mode="local-development" if args.local_development else "production",
            expected_regression_count=args.expected_regression_count,
        )
        write_inventory(report, args.output_csv, args.output_json)
    except (OSError, TalentDatasetError, ValueError) as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(
        f"mode={report['mode']} metadata={report['discovered_metadata_directory_count']} "
        f"regression={report['discovered_regression_count']} "
        f"valid={report['valid_regression_count']} success={report['success']}"
    )
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
