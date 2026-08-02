#!/usr/bin/env python3
"""Descriptive test metrics by predicted-scale quintile for a fixed candidate.

These diagnostics assess local allocation; they do not claim conditional coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "studentized17_runner_for_quintile_analysis", HERE / "run.py"
)
if SPEC is None or SPEC.loader is None:
    raise ImportError(HERE / "run.py")
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)

ALPHA = 0.1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def interval_score(y: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    lower, upper = intervals[:, 0], intervals[:, 1]
    return (
        upper
        - lower
        + (2 / ALPHA) * (lower - y) * (y < lower)
        + (2 / ALPHA) * (y - upper) * (y > upper)
    )


def scale_quintiles(scale: np.ndarray) -> np.ndarray:
    order = np.argsort(np.asarray(scale), kind="mergesort")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order), dtype=np.int64)
    return np.minimum(4, (5 * rank) // len(rank))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-jobs", type=int, required=True)
    parser.add_argument("--expected-seeds", type=int, nargs="+", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files = sorted(path for root in args.input_root for path in root.rglob("components.npz"))
    expected_pairs = {
        (dataset, seed) for dataset in runner.DATASETS for seed in args.expected_seeds
    }
    if args.expected_jobs != len(expected_pairs):
        raise ValueError(
            f"expected-jobs={args.expected_jobs} differs from registry {len(expected_pairs)}"
        )
    if len(files) != args.expected_jobs:
        raise ValueError(f"found {len(files)} component files, expected {args.expected_jobs}")
    prefix = f"{args.candidate}__"
    rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    sources: list[dict[str, str]] = []
    observed_pairs: set[tuple[str, int]] = set()
    for path in files:
        dataset = path.parent.parent.name
        if not path.parent.name.startswith("seed_"):
            raise ValueError(f"{path}: invalid seed directory")
        seed = int(path.parent.name.removeprefix("seed_"))
        pair = (dataset, seed)
        if pair in observed_pairs:
            raise ValueError(f"duplicate component job {pair}")
        observed_pairs.add(pair)
        audit_path = path.with_name("audit.json")
        rows_path = path.with_name("rows.csv")
        if not audit_path.is_file() or not rows_path.is_file():
            raise FileNotFoundError(f"{path}: missing audit or metric rows")
        audit = json.loads(audit_path.read_text())
        metric_rows = pd.read_csv(rows_path)
        audit_hash = str(audit.get("job_identity_hash"))
        if (
            audit.get("status") != "ok"
            or audit.get("dataset") != dataset
            or int(audit.get("seed", -1)) != seed
            or audit.get("job_identity", {}).get("dataset") != dataset
            or int(audit.get("job_identity", {}).get("seed", -1)) != seed
            or set(metric_rows["dataset"]) != {dataset}
            or set(map(int, metric_rows["seed"])) != {seed}
            or runner.canonical_hash(audit["job_identity"]) != audit_hash
            or set(metric_rows["job_identity_hash"]) != {audit_hash}
        ):
            raise ValueError(f"{path}: audit/row identity mismatch")
        candidate_rows = metric_rows[metric_rows["candidate"] == args.candidate]
        if len(candidate_rows) != 2:
            raise ValueError(f"{path}: candidate metric rows missing")
        candidate_audits = [
            item for item in audit["protocol_audit"]
            if item["candidate"] == args.candidate
        ]
        if len(candidate_audits) != 1:
            raise ValueError(f"{path}: candidate audit missing")
        with np.load(path, allow_pickle=False) as arrays:
            if str(arrays["job_identity_hash"].item()) != audit_hash:
                raise ValueError(f"{path}: NPZ job identity mismatch")
            if str(arrays["dataset_hash"].item()) != audit["job_identity"]["dataset_hash"]:
                raise ValueError(f"{path}: NPZ dataset identity mismatch")
            stored_test_ids = np.asarray(arrays[prefix + "test_row_ids"], dtype=np.int64)
            test_hash = runner.row_hash(stored_test_ids)
            if (
                set(candidate_rows["test_row_hash"]) != {test_hash}
                or candidate_audits[0]["row_hashes"]["test_row_hash"] != test_hash
            ):
                raise ValueError(f"{path}: candidate test-row identity mismatch")
            y = np.asarray(arrays[prefix + "y_test"], dtype=float)
            center = np.asarray(arrays[prefix + "center_test"], dtype=float)
            scale = np.asarray(arrays[prefix + "processed_scale_test"], dtype=float)
            test_ids = np.asarray(arrays[prefix + "test_row_ids"], dtype=np.int64)
            intervals = {
                "paired_additive": np.asarray(
                    arrays[prefix + "interval_additive"], dtype=float
                ),
                "studentized": np.asarray(
                    arrays[prefix + "interval_studentized"], dtype=float
                ),
            }
        if not (
            len(y) == len(center) == len(scale) == len(test_ids)
            and np.isfinite(y).all()
            and np.isfinite(center).all()
            and np.isfinite(scale).all()
            and np.all(scale >= 0)
        ):
            raise ValueError(f"{path}: invalid test components")
        response_range = float(np.ptp(y))
        if response_range <= 0:
            raise ValueError(f"{path}: nonpositive test response range")
        quintile = scale_quintiles(scale)
        absolute_residual = np.abs(y - center)
        rank_scale = pd.Series(scale).rank(method="average").to_numpy()
        rank_residual = pd.Series(absolute_residual).rank(method="average").to_numpy()
        diagnostics.append(
            {
                "dataset": dataset,
                "seed": seed,
                "n_test": len(y),
                "scale_q90_q10_ratio": float(np.quantile(scale, 0.9) / np.quantile(scale, 0.1)),
                "spearman_scale_absolute_residual": float(
                    np.corrcoef(rank_scale, rank_residual)[0, 1]
                ),
            }
        )
        for method, bounds in intervals.items():
            if bounds.shape != (len(y), 2) or not np.isfinite(bounds).all():
                raise ValueError(f"{path}: invalid {method} intervals")
            scores = interval_score(y, bounds)
            widths = bounds[:, 1] - bounds[:, 0]
            for bin_id in range(5):
                selected = quintile == bin_id
                rows.append(
                    {
                        "development_role": "descriptive_scale_quintile_not_conditional_validity",
                        "dataset": dataset,
                        "seed": seed,
                        "candidate": args.candidate,
                        "method": method,
                        "scale_quintile": bin_id + 1,
                        "n": int(selected.sum()),
                        "coverage": float(
                            np.mean(
                                (bounds[selected, 0] <= y[selected])
                                & (y[selected] <= bounds[selected, 1])
                            )
                        ),
                        "mean_width_scaled": float(
                            np.mean(widths[selected]) / response_range
                        ),
                        "mean_interval_score_scaled": float(
                            np.mean(scores[selected]) / response_range
                        ),
                        "mean_scale": float(np.mean(scale[selected])),
                        "mean_absolute_center_residual_scaled": float(
                            np.mean(absolute_residual[selected]) / response_range
                        ),
                    }
                )
        for source in (path, audit_path, rows_path):
            sources.append({"path": str(source), "sha256": sha256_file(source)})

    if observed_pairs != expected_pairs:
        missing = sorted(expected_pairs - observed_pairs)
        extra = sorted(observed_pairs - expected_pairs)
        raise ValueError(f"job registry mismatch: missing={missing}, extra={extra}")
    frame = pd.DataFrame(rows).sort_values(
        ["dataset", "seed", "method", "scale_quintile"]
    )
    dataset_means = (
        frame.groupby(["method", "scale_quintile", "dataset"], sort=True)
        .mean(numeric_only=True)
        .reset_index()
    )
    summary = (
        dataset_means.groupby(["method", "scale_quintile"], sort=True)
        .agg(
            datasets=("dataset", "count"),
            mean_coverage=("coverage", "mean"),
            mean_width_scaled=("mean_width_scaled", "mean"),
            mean_interval_score_scaled=("mean_interval_score_scaled", "mean"),
            mean_scale=("mean_scale", "mean"),
            mean_absolute_center_residual_scaled=(
                "mean_absolute_center_residual_scaled",
                "mean",
            ),
        )
        .reset_index()
    )
    diagnostic_frame = pd.DataFrame(diagnostics).sort_values(["dataset", "seed"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "job_quintiles.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    diagnostic_frame.to_csv(args.output_dir / "scale_diagnostics.csv", index=False)
    audit = {
        "status": "ok",
        "claim": "descriptive_scale_quintile_not_conditional_validity",
        "candidate": args.candidate,
        "jobs": len(files),
        "rows": len(frame),
        "expected_seeds": args.expected_seeds,
        "analyzer_sha256": sha256_file(Path(__file__)),
        "source_digest": hashlib.sha256(
            json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    (args.output_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"COMPLETE candidate={args.candidate} jobs={len(files)} rows={len(frame)} "
        f"source_digest={audit['source_digest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
