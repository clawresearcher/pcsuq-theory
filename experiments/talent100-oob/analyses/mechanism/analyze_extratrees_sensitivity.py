#!/usr/bin/env python3
"""Deletion sensitivities for ExtraTrees selections in the TALENT snapshot."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

METHODS = [
    "additive_oob",
    "additive_split_empirical_shared_screen",
    "pcs_uq_oob",
    "pcs_uq_plus_oob",
    "clear_oob",
    "clear_plus_oob",
]
EXCLUSIONS = ["mv", "Brazilian_houses_reproduced"]


def summarize(rows: pd.DataFrame, variant: str) -> list[dict[str, object]]:
    dataset_method = (
        rows.groupby(["dataset", "method"], as_index=False)
        .agg(
            coverage=("coverage", "mean"),
            width=("mean_width_scaled", "mean"),
            score=("interval_score", "mean"),
            seeds=("seed", "nunique"),
        )
    )
    paired = dataset_method.pivot(
        index="dataset", columns="method", values=["coverage", "width", "score"]
    ).dropna()
    kept = dataset_method.loc[dataset_method["dataset"].isin(paired.index)]
    output = []
    for method in METHODS:
        output.append(
            {
                "variant": variant,
                "method": method,
                "datasets": len(paired),
                "min_seeds": int(kept["seeds"].min()),
                "coverage": paired["coverage", method].mean(),
                "scaled_width": paired["width", method].mean(),
                "ratio_macro_width": paired["width", method].mean()
                / paired["width", "pcs_uq_oob"].mean(),
                "mean_dataset_width_ratio": (
                    paired["width", method] / paired["width", "pcs_uq_oob"]
                ).mean(),
                "median_score_ratio": (
                    paired["score", method] / paired["score", "pcs_uq_oob"]
                ).median(),
                "score_wins_vs_pcs": (
                    int((paired["score", method] < paired["score", "pcs_uq_oob"]).sum())
                    if method != "pcs_uq_oob"
                    else None
                ),
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = pd.read_csv(args.rows)
    rows = rows.loc[
        rows["method"].isin(METHODS) & ~rows["dataset"].isin(EXCLUSIONS)
    ].copy()
    keys = rows[["dataset", "seed", "selected_center"]].drop_duplicates(
        ["dataset", "seed"]
    )
    extra_keys = keys.loc[keys["selected_center"].eq("ExtraTrees"), ["dataset", "seed"]]
    extra_datasets = sorted(extra_keys["dataset"].unique())

    dropped_jobs = (
        rows.merge(extra_keys.assign(drop=True), on=["dataset", "seed"], how="left")
        .loc[lambda table: table["drop"].isna()]
        .drop(columns="drop")
    )
    variants = {
        "all_available": rows,
        "drop_extratrees_jobs": dropped_jobs,
        "drop_extratrees_datasets": rows.loc[~rows["dataset"].isin(extra_datasets)],
    }
    summary = pd.DataFrame(
        row
        for name, table in variants.items()
        for row in summarize(table, name)
    )
    summary.to_csv(args.out_dir / "extratrees_sensitivity.csv", index=False)
    pd.DataFrame({"dataset": extra_datasets}).to_csv(
        args.out_dir / "extratrees_datasets.csv", index=False
    )
    print(
        f"extratrees_jobs={len(extra_keys)} "
        f"extratrees_datasets={len(extra_datasets)} outputs={args.out_dir}"
    )


if __name__ == "__main__":
    main()
