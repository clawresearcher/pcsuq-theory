#!/usr/bin/env python3
"""Aggregate frozen-center direct OOB scale pilot rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-jobs", type=int, required=True)
    parser.add_argument("--expected-datasets", nargs="+", required=True)
    parser.add_argument("--expected-seeds", type=int, nargs="+", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files = sorted(args.input_root.rglob("rows.csv"))
    expected_pairs = {
        (dataset, seed)
        for dataset in args.expected_datasets
        for seed in args.expected_seeds
    }
    if args.expected_jobs != len(expected_pairs):
        raise ValueError("expected job count differs from dataset x seed registry")
    if len(files) != args.expected_jobs:
        raise ValueError(f"found {len(files)} job files, expected {args.expected_jobs}")
    frames: list[pd.DataFrame] = []
    sources: list[dict[str, str]] = []
    observed_pairs: set[tuple[str, int]] = set()
    for path in files:
        dataset = path.parent.parent.name
        seed = int(path.parent.name.removeprefix("seed_"))
        pair = (dataset, seed)
        if pair in observed_pairs:
            raise ValueError(f"duplicate job path for {pair}")
        observed_pairs.add(pair)
        audit_path = path.with_name("audit.json")
        audit = json.loads(audit_path.read_text())
        frame = pd.read_csv(path)
        if (
            audit.get("status") != "ok"
            or audit.get("dataset") != dataset
            or int(audit.get("seed", -1)) != seed
            or set(frame["dataset"]) != {dataset}
            or set(map(int, frame["seed"])) != {seed}
        ):
            raise ValueError(f"{audit_path}: audit/path/row identity mismatch")
        frames.append(frame)
        for source in (path, audit_path):
            sources.append({"path": str(source), "sha256": sha256_file(source)})
    if observed_pairs != expected_pairs:
        raise ValueError(
            f"job registry mismatch: missing={sorted(expected_pairs-observed_pairs)}, "
            f"extra={sorted(observed_pairs-expected_pairs)}"
        )
    rows = pd.concat(frames, ignore_index=True).sort_values(
        ["dataset", "seed", "candidate"]
    )
    expected_candidates = {"bagged_rf_mad", "bagged_qrf_q90", "bagged_qxgb_q90"}
    if len(rows) != args.expected_jobs * 3 or set(rows["candidate"]) != expected_candidates:
        raise ValueError("candidate row count or labels differ")
    if rows.duplicated(["dataset", "seed", "candidate"]).any():
        raise ValueError("duplicate candidate job rows")
    required = [
        "coverage",
        "mean_width_scaled",
        "interval_score",
        "score_ratio_to_additive",
        "score_ratio_to_combined_finalist",
        "q",
        "fit_seconds",
    ]
    if not np.isfinite(rows[required].to_numpy()).all():
        raise ValueError("nonfinite pilot metrics")
    dataset_rows = (
        rows.groupby(["candidate", "dataset"], sort=True)
        .mean(numeric_only=True)
        .reset_index()
    )
    summary_rows = []
    for candidate, group in rows.groupby("candidate", sort=True):
        per_dataset = dataset_rows[dataset_rows["candidate"] == candidate]
        summary_rows.append(
            {
                "candidate": candidate,
                "jobs": len(group),
                "datasets": group["dataset"].nunique(),
                "mean_coverage": group["coverage"].mean(),
                "mean_dataset_score_ratio_to_additive": per_dataset[
                    "score_ratio_to_additive"
                ].mean(),
                "mean_dataset_score_ratio_to_combined_finalist": per_dataset[
                    "score_ratio_to_combined_finalist"
                ].mean(),
                "score_wins_vs_combined_finalist": int(
                    (group["score_ratio_to_combined_finalist"] < 1).sum()
                ),
                "mean_dataset_width_ratio_to_additive": per_dataset[
                    "width_ratio_to_additive"
                ].mean(),
                "median_q": group["q"].median(),
                "mean_B_scale_effective": group["B_scale_effective"].mean(),
                "total_fit_seconds": group["fit_seconds"].sum(),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["mean_dataset_score_ratio_to_combined_finalist", "candidate"]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output_dir / "candidate_rows.csv", index=False)
    dataset_rows.to_csv(args.output_dir / "by_dataset.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    audit = {
        "status": "ok",
        "development_role": "bounded_frozen_center_scale_pilot",
        "jobs": args.expected_jobs,
        "rows": len(rows),
        "expected_datasets": args.expected_datasets,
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
        f"COMPLETE jobs={args.expected_jobs} rows={len(rows)} "
        f"source_digest={audit['source_digest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
