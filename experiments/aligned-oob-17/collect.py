#!/usr/bin/env python3
"""Collect completed aligned OOB job CSVs into one paired result CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from oob_pilot_runner import DATASETS, METHODS, ROW_COLUMNS  # noqa: E402

SEEDS = tuple(range(777, 787))
METHOD_NAMES = tuple(method.value for method in METHODS)


def collect(jobs_root, output_dir, *, allow_partial=False):
    frames = []
    problems = []
    counts = []
    jobs_root, output_dir = Path(jobs_root), Path(output_dir)
    for dataset in DATASETS:
        for seed in SEEDS:
            path = jobs_root / dataset / f"seed_{seed}" / "aligned_oob_rows.csv"
            if not path.is_file():
                problems.append({"dataset": dataset, "seed": seed, "problem": "missing"})
                counts.append({"dataset": dataset, "seed": seed, "method_rows": 0})
                continue
            try:
                frame = pd.read_csv(path)
                valid = (
                    len(frame) == len(METHOD_NAMES)
                    and tuple(frame.columns) == ROW_COLUMNS
                    and set(frame["method"]) == set(METHOD_NAMES)
                    and set(frame["dataset"]) == {dataset}
                    and set(frame["seed"].astype(int)) == {seed}
                    and frame["test_row_hash"].nunique() == 1
                    and frame["n_test_expected"].equals(frame["n_test_evaluated"])
                )
            except (OSError, KeyError, TypeError, ValueError) as exc:
                valid = False
                problem = f"{type(exc).__name__}: {exc}"
            else:
                problem = "invalid or unpaired six-method CSV"
            if not valid:
                problems.append({"dataset": dataset, "seed": seed, "problem": problem})
                counts.append({"dataset": dataset, "seed": seed, "method_rows": 0})
                continue
            frames.append(frame)
            counts.append({"dataset": dataset, "seed": seed, "method_rows": len(frame)})

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(problems, columns=["dataset", "seed", "problem"]).to_csv(
        output_dir / "failures_missing.csv", index=False
    )
    pd.DataFrame(counts).to_csv(output_dir / "seed_completeness.csv", index=False)
    if problems and not allow_partial:
        raise RuntimeError(
            f"{len(problems)} of {len(DATASETS) * len(SEEDS)} jobs are missing or invalid"
        )
    if not frames:
        raise RuntimeError("no valid jobs found")

    order = {name: index for index, name in enumerate(DATASETS)}
    combined = pd.concat(frames, ignore_index=True)
    combined["_dataset_order"] = combined["dataset"].map(order)
    combined["_method_order"] = combined["method"].map(
        {name: index for index, name in enumerate(METHOD_NAMES)}
    )
    combined = combined.sort_values(
        ["_dataset_order", "seed", "_method_order"]
    ).drop(columns=["_dataset_order", "_method_order"])
    combined.to_csv(output_dir / "combined_rows.csv", index=False)
    summary = (
        combined.groupby(["dataset", "method"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            coverage=("coverage", "mean"),
            mean_width=("mean_width", "mean"),
            mean_width_scaled=("mean_width_scaled", "mean"),
            two_sided_pinball_loss=("two_sided_pinball_loss", "mean"),
            interval_score=("interval_score", "mean"),
        )
    )
    summary.to_csv(output_dir / "dataset_method_summary.csv", index=False)
    return combined


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    combined = collect(args.jobs_root, args.output_dir, allow_partial=args.allow_partial)
    print(f"collected rows={len(combined)} jobs={len(combined) // len(METHODS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
