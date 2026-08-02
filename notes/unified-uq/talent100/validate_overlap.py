#!/usr/bin/env python3
"""Validate target and row identity for known TALENT/PCS dataset overlaps."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from talent_dataset_adapter import load_talent_regression_dataset  # noqa: E402


SCHEMA_VERSION = "talent_pcs_overlap_validation_v1"


@dataclass(frozen=True)
class OverlapSpec:
    talent_name: str
    pcs_name: str


# These are candidates for validation when present, not a claim about the SCF
# inventory.  Missing local candidates are emitted as explicitly unavailable.
OVERLAP_SPECS = (
    OverlapSpec("cpu_act", "data_computer"),
    OverlapSpec("airfoil_self_noise", "data_airfoil"),
    OverlapSpec("concrete_compressive_strength", "data_concrete"),
    OverlapSpec("debutanizer", "data_debutanizer"),
    OverlapSpec("elevators", "data_elevator"),
    OverlapSpec("kin8nm", "data_kin8nm"),
    OverlapSpec("combined_cycle_power_plant", "data_powerplant"),
    OverlapSpec("Diamonds", "data_diamond"),
    OverlapSpec("MiamiHousing2016", "data_miami_housing"),
    OverlapSpec("Parkinsons_Telemonitoring", "data_parkinsons"),
    OverlapSpec("Superconductivty", "data_superconductor"),
)


def _array_hash(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return "sha256:" + digest.hexdigest()


def _sorted_rows(values: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"row-set matrix must be two-dimensional; got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("row-set matrix contains nonfinite values")
    if len(array) == 0:
        return array
    order = np.lexsort(tuple(array[:, column] for column in range(array.shape[1] - 1, -1, -1)))
    return np.ascontiguousarray(array[order])


def row_multiset_hash(values: np.ndarray) -> str:
    """Hash an exact float64 row multiset, preserving duplicate multiplicity."""
    return _array_hash(_sorted_rows(values))


def _target_summary(values: np.ndarray) -> dict[str, Any]:
    probabilities = (0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0)
    quantiles = np.quantile(values, probabilities)
    return {
        "count": len(values),
        "shape": list(values.shape),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "quantiles": {
            str(probability): float(value)
            for probability, value in zip(probabilities, quantiles)
        },
        "ordered_sha256": _array_hash(values),
        "multiset_sha256": _array_hash(np.sort(values)),
    }


def _raw_talent_features(data) -> np.ndarray:
    blocks = []
    for partition in (data.train, data.val, data.test):
        columns = []
        if partition.numeric is not None:
            columns.append(np.asarray(partition.numeric, dtype=np.float64))
        if partition.categorical is not None:
            try:
                columns.append(np.asarray(partition.categorical, dtype=np.float64))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "categorical overlap rows cannot be compared numerically to PCS CSV"
                ) from exc
        blocks.append(np.column_stack(columns))
    return np.concatenate(blocks, axis=0)


def _load_pcs(directory: Path):
    frame = pd.read_csv(directory / "X.csv")
    target_frame = pd.read_csv(directory / "y.csv", header=None)
    if target_frame.ndim != 2 or target_frame.shape[1] != 1:
        raise ValueError(
            f"{directory.name}: PCS y.csv must contain exactly one target column; "
            f"got shape {target_frame.shape}"
        )
    try:
        X = frame.to_numpy(dtype=np.float64)
        y = target_frame.iloc[:, 0].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{directory.name}: PCS overlap arrays must be numeric") from exc
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{directory.name}: PCS overlap arrays contain nonfinite values")
    return X, y, tuple(map(str, frame.columns))


def validate_overlap(spec: OverlapSpec, talent_root: Path, pcs_root: Path):
    talent_directory = talent_root / spec.talent_name
    pcs_directory = pcs_root / spec.pcs_name
    base = {
        "talent_name": spec.talent_name,
        "pcs_name": spec.pcs_name,
        "talent_available": talent_directory.is_dir(),
        "pcs_available": pcs_directory.is_dir(),
    }
    if not talent_directory.is_dir() or not pcs_directory.is_dir():
        return {
            **base,
            "status": "unavailable",
            "fatal": False,
            "error": None,
        }
    try:
        data = load_talent_regression_dataset(talent_directory)
        X_talent = _raw_talent_features(data)
        y_talent = np.concatenate([data.train.y, data.val.y, data.test.y])
        X_pcs, y_pcs, pcs_features = _load_pcs(pcs_directory)
        talent_features = (
            data.raw_numeric_feature_names + data.raw_categorical_feature_names
        )
        if y_talent.ndim != 1 or y_pcs.ndim != 1:
            raise ValueError("overlap targets must both be canonical scalar vectors")
        if spec.talent_name == "cpu_act" and data.n_raw_features != 21:
            raise ValueError(
                f"cpu_act feature-scope failure: expected 21 raw features, got {data.n_raw_features}"
            )

        same_row_count = len(y_talent) == len(y_pcs)
        same_feature_count = X_talent.shape[1] == X_pcs.shape[1]
        same_feature_order = talent_features == pcs_features
        target_multiset_equal = (
            same_row_count and np.array_equal(np.sort(y_talent), np.sort(y_pcs))
        )
        feature_multiset_equal = (
            same_row_count
            and same_feature_count
            and row_multiset_hash(X_talent) == row_multiset_hash(X_pcs)
        )
        joint_multiset_equal = (
            same_row_count
            and same_feature_count
            and row_multiset_hash(np.column_stack([X_talent, y_talent]))
            == row_multiset_hash(np.column_stack([X_pcs, y_pcs]))
        )
        if joint_multiset_equal:
            status = "exact_row_multiset_match"
            fatal = False
        elif feature_multiset_equal:
            status = "wrong_target_failure"
            fatal = True
        else:
            status = "source_version_difference"
            fatal = False

        return {
            **base,
            "status": status,
            "fatal": fatal,
            "error": None,
            "talent_partition_rows": {
                "train": data.train.n_rows,
                "val": data.val.n_rows,
                "test": data.test.n_rows,
                "concatenated": data.n_rows,
                "non_test_train_plus_val": data.non_test.n_rows,
            },
            "talent_raw_feature_count": data.n_raw_features,
            "pcs_raw_feature_count": X_pcs.shape[1],
            "talent_feature_names": list(talent_features),
            "pcs_feature_names": list(pcs_features),
            "same_feature_order": same_feature_order,
            "same_row_count": same_row_count,
            "same_feature_count": same_feature_count,
            "target_multiset_equal": target_multiset_equal,
            "feature_row_multiset_equal": feature_multiset_equal,
            "feature_target_row_multiset_equal": joint_multiset_equal,
            "talent_feature_row_multiset_sha256": row_multiset_hash(X_talent),
            "pcs_feature_row_multiset_sha256": row_multiset_hash(X_pcs),
            "talent_joint_row_multiset_sha256": row_multiset_hash(
                np.column_stack([X_talent, y_talent])
            ),
            "pcs_joint_row_multiset_sha256": row_multiset_hash(
                np.column_stack([X_pcs, y_pcs])
            ),
            "talent_target": _target_summary(y_talent),
            "pcs_target": _target_summary(y_pcs),
        }
    except Exception as exc:
        return {
            **base,
            "status": "validation_failure",
            "fatal": True,
            "error": f"{type(exc).__name__}: {exc}",
        }


def build_report(talent_root: Path, pcs_root: Path):
    results = [
        validate_overlap(spec, talent_root, pcs_root) for spec in OVERLAP_SPECS
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "talent_root": str(talent_root.resolve()),
        "pcs_root": str(pcs_root.resolve()),
        "mapping": [asdict(spec) for spec in OVERLAP_SPECS],
        "results": results,
        "summary": {
            "mapped": len(results),
            "available": sum(result["status"] != "unavailable" for result in results),
            "unavailable": sum(result["status"] == "unavailable" for result in results),
            "exact_matches": sum(
                result["status"] == "exact_row_multiset_match" for result in results
            ),
            "source_version_differences": sum(
                result["status"] == "source_version_difference" for result in results
            ),
            "fatal_failures": sum(bool(result["fatal"]) for result in results),
        },
    }


def _markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# TALENT/PCS overlap validation",
        "",
        "This report validates only locally available mapped datasets. Missing TALENT "
        "directories are recorded as unavailable and are not inferred.",
        "",
        f"- TALENT root: `{report['talent_root']}`",
        f"- PCS root: `{report['pcs_root']}`",
        f"- Available mappings: {summary['available']} of {summary['mapped']}",
        f"- Exact feature+target row-multiset matches: {summary['exact_matches']}",
        f"- Fatal target/contract failures: {summary['fatal_failures']}",
        "",
        "| TALENT | PCS | Status | TALENT rows/features | Evidence |",
        "|---|---|---|---:|---|",
    ]
    for result in report["results"]:
        if result["status"] == "unavailable":
            shape = "unavailable"
            evidence = "not evaluated"
        elif result["status"] == "validation_failure":
            shape = "failure"
            evidence = result["error"]
        else:
            shape = (
                f"{result['talent_partition_rows']['concatenated']} / "
                f"{result['talent_raw_feature_count']}"
            )
            evidence = (
                f"target multiset={result['target_multiset_equal']}; "
                f"joint row multiset={result['feature_target_row_multiset_equal']}"
            )
        lines.append(
            f"| {result['talent_name']} | {result['pcs_name']} | "
            f"{result['status']} | {shape} | {evidence} |"
        )
    lines.extend(
        [
            "",
            "`source_version_difference` means the artifacts do not expose a common "
            "exact row set sufficient to diagnose target identity. "
            "`wrong_target_failure` is reserved for equal feature row multisets paired "
            "with different targets. Vector or ambiguous targets are fatal validation failures.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--talent-root", type=Path, required=True)
    parser.add_argument("--pcs-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.talent_root.is_dir() or not args.pcs_root.is_dir():
        print("FATAL: both --talent-root and --pcs-root must be directories", file=sys.stderr)
        return 2
    report = build_report(args.talent_root, args.pcs_root)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.output_markdown.write_text(_markdown(report))
    print(json.dumps(report["summary"], sort_keys=True))
    return 1 if report["summary"]["fatal_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
