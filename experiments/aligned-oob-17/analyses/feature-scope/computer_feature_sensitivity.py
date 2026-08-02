#!/usr/bin/env python3
"""Sensitivity of aligned-17 width ratios to the old Computer feature mismatch."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oob-rows", type=Path, required=True)
    parser.add_argument("--split-rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    oob = pd.read_csv(args.oob_rows)
    split = pd.read_csv(args.split_rows).rename(
        columns={"marginal_mean_width_scaled": "mean_width_scaled"}
    )
    rows = pd.concat(
        [
            oob[["dataset", "seed", "method", "mean_width_scaled"]],
            split[["dataset", "seed", "method", "mean_width_scaled"]],
        ],
        ignore_index=True,
    )

    output = []
    for variant, exclusions in [
        ("all17", []),
        ("exclude_computer", ["data_computer"]),
    ]:
        dataset = (
            rows.loc[~rows["dataset"].isin(exclusions)]
            .groupby(["dataset", "method"], as_index=False)["mean_width_scaled"]
            .mean()
        )
        paired = dataset.pivot(
            index="dataset", columns="method", values="mean_width_scaled"
        ).dropna()
        for method in paired.columns:
            output.append(
                {
                    "variant": variant,
                    "method": method,
                    "datasets": len(paired),
                    "ratio_macro": paired[method].mean()
                    / paired["pcs_uq_oob"].mean(),
                    "mean_dataset_ratio": (
                        paired[method] / paired["pcs_uq_oob"]
                    ).mean(),
                }
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output).to_csv(args.out, index=False)
    print(args.out)


if __name__ == "__main__":
    main()
