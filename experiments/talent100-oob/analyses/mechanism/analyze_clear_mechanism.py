#!/usr/bin/env python3
"""Explore whether CLEAR gains track heterogeneous PCS interval geometry."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METHODS = ["pcs_uq_oob", "clear_oob", "clear_plus_oob"]
EXCLUSIONS = ["mv", "Brazilian_houses_reproduced"]
METRICS = [
    "interval_score",
    "mean_width",
    "median_width",
    "std_width",
    "coverage",
    "lambda",
    "gamma",
    "beta",
]


def analyze(rows: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    rows = rows.loc[
        rows["method"].isin(METHODS) & ~rows["dataset"].isin(EXCLUSIONS)
    ].copy()
    pivot = rows.pivot(
        index=["dataset", "seed"], columns="method", values=METRICS
    ).dropna(subset=[("interval_score", method) for method in METHODS])

    seed = pd.DataFrame(index=pivot.index)
    pcs = "pcs_uq_oob"
    seed["clear_score_ratio"] = (
        pivot["interval_score", "clear_oob"] / pivot["interval_score", pcs]
    )
    seed["clear_plus_score_ratio"] = (
        pivot["interval_score", "clear_plus_oob"] / pivot["interval_score", pcs]
    )
    seed["clear_width_ratio"] = (
        pivot["mean_width", "clear_oob"] / pivot["mean_width", pcs]
    )
    seed["clear_plus_width_ratio"] = (
        pivot["mean_width", "clear_plus_oob"] / pivot["mean_width", pcs]
    )
    seed["clear_coverage_delta"] = (
        pivot["coverage", "clear_oob"] - pivot["coverage", pcs]
    )
    seed["pcs_pointwise_width_cv"] = (
        pivot["std_width", pcs] / pivot["mean_width", pcs]
    )
    seed["pcs_mean_median_ratio"] = (
        pivot["mean_width", pcs] / pivot["median_width", pcs]
    )
    seed["clear_lambda"] = pivot["lambda", "clear_oob"]
    seed["clear_gamma"] = pivot["gamma", "clear_oob"]
    seed["clear_plus_beta"] = pivot["beta", "clear_plus_oob"]

    dataset = seed.groupby("dataset").mean().reset_index()
    dataset["clear_score_gain"] = 1 - dataset["clear_score_ratio"]
    dataset["clear_plus_score_gain"] = 1 - dataset["clear_plus_score_ratio"]
    dataset["clear_width_reduction"] = 1 - dataset["clear_width_ratio"]
    dataset["clear_plus_width_reduction"] = 1 - dataset["clear_plus_width_ratio"]

    mode = lambda values: values.mode().iat[0] if not values.mode().empty else ""
    metadata = (
        rows.groupby("dataset")
        .agg(
            selected_aleatoric=("selected_aleatoric", mode),
            selected_center=("selected_center", mode),
            seed_rows=("seed", "nunique"),
        )
        .reset_index()
    )
    dataset = dataset.merge(metadata, on="dataset", how="left")

    correlations = []
    for proxy in ["pcs_pointwise_width_cv", "pcs_mean_median_ratio"]:
        for outcome in [
            "clear_score_gain",
            "clear_plus_score_gain",
            "clear_width_reduction",
            "clear_plus_width_reduction",
            "clear_coverage_delta",
        ]:
            x, y = dataset[proxy].to_numpy(), dataset[outcome].to_numpy()
            valid = np.isfinite(x) & np.isfinite(y)
            rho, p_value = spearmanr(x[valid], y[valid])
            correlations.append(
                {
                    "proxy": proxy,
                    "outcome": outcome,
                    "n": int(valid.sum()),
                    "spearman_rho": rho,
                    "p_value_descriptive": p_value,
                }
            )

    dataset["pcs_cv_quartile"] = pd.qcut(
        dataset["pcs_pointwise_width_cv"],
        4,
        labels=["Q1 low", "Q2", "Q3", "Q4 high"],
    )
    quartiles = (
        dataset.groupby("pcs_cv_quartile", observed=True)
        .agg(
            datasets=("dataset", "count"),
            pcs_cv_median=("pcs_pointwise_width_cv", "median"),
            clear_score_gain_mean=("clear_score_gain", "mean"),
            clear_score_gain_median=("clear_score_gain", "median"),
            clear_width_reduction_mean=("clear_width_reduction", "mean"),
            clear_coverage_delta_mean=("clear_coverage_delta", "mean"),
        )
        .reset_index()
    )
    aleatoric = (
        dataset.groupby("selected_aleatoric")
        .agg(
            datasets=("dataset", "count"),
            clear_score_gain_mean=("clear_score_gain", "mean"),
            clear_score_gain_median=("clear_score_gain", "median"),
            clear_width_reduction_mean=("clear_width_reduction", "mean"),
            pcs_cv_median=("pcs_pointwise_width_cv", "median"),
        )
        .reset_index()
        .sort_values("datasets", ascending=False)
    )
    return dataset, pd.DataFrame(correlations), quartiles, aleatoric


def analyze_clear_plus(rows: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Quantify how concentrated CLEAR+ gains are relative to CLEAR."""

    subset = rows.loc[
        rows["method"].isin(["clear_oob", "clear_plus_oob"])
        & ~rows["dataset"].isin(EXCLUSIONS)
    ].copy()
    metrics = subset.pivot(
        index=["dataset", "seed"],
        columns="method",
        values=["mean_width_scaled", "interval_score", "coverage"],
    ).dropna()
    beta = subset.loc[subset["method"].eq("clear_plus_oob")].set_index(
        ["dataset", "seed"]
    )["beta"]
    seed = pd.DataFrame(index=metrics.index)
    seed["width_gain"] = (
        metrics["mean_width_scaled", "clear_oob"]
        - metrics["mean_width_scaled", "clear_plus_oob"]
    )
    seed["clear_score"] = metrics["interval_score", "clear_oob"]
    seed["clear_plus_score"] = metrics["interval_score", "clear_plus_oob"]
    seed["coverage_delta"] = (
        metrics["coverage", "clear_plus_oob"] - metrics["coverage", "clear_oob"]
    )
    seed["beta"] = beta.reindex(seed.index)
    seed["exact_tie"] = (
        seed["width_gain"].abs().lt(1e-14)
        & (seed["clear_score"] - seed["clear_plus_score"]).abs().lt(1e-12)
    )

    dataset = (
        seed.groupby("dataset")
        .agg(
            seeds=("beta", "size"),
            beta_positive_jobs=("beta", lambda values: int((values > 0).sum())),
            beta_mean=("beta", "mean"),
            width_gain=("width_gain", "mean"),
            clear_score=("clear_score", "mean"),
            clear_plus_score=("clear_plus_score", "mean"),
            coverage_delta=("coverage_delta", "mean"),
            tie_jobs=("exact_tie", "sum"),
        )
        .reset_index()
    )
    dataset["score_ratio"] = dataset["clear_plus_score"] / dataset["clear_score"]
    dataset["score_better"] = dataset["score_ratio"] < 1 - 1e-12
    dataset["width_better"] = dataset["width_gain"] > 1e-14
    dataset["beta_positive_fraction"] = (
        dataset["beta_positive_jobs"] / dataset["seeds"]
    )

    positive = dataset.loc[dataset["width_gain"] > 0].sort_values(
        "width_gain", ascending=False
    ).copy()
    total_gain = float(positive["width_gain"].sum())
    positive["share_positive_width_gain"] = positive["width_gain"] / total_gain
    positive["cumulative_share"] = positive["share_positive_width_gain"].cumsum()
    summary = pd.DataFrame(
        [
            {
                "seed_jobs": len(seed),
                "exact_tie_jobs": int(seed["exact_tie"].sum()),
                "beta_positive_jobs": int((seed["beta"] > 0).sum()),
                "datasets": len(dataset),
                "beta_active_datasets": int((dataset["beta_positive_jobs"] > 0).sum()),
                "width_better_datasets": int(dataset["width_better"].sum()),
                "score_better_datasets": int(dataset["score_better"].sum()),
                "mean_scaled_width_gain": dataset["width_gain"].mean(),
                "mean_score_ratio": dataset["score_ratio"].mean(),
                "median_score_ratio": dataset["score_ratio"].median(),
                "mean_coverage_delta": dataset["coverage_delta"].mean(),
                "top1_width_gain_share": positive.head(1)["width_gain"].sum()
                / total_gain,
                "top5_width_gain_share": positive.head(5)["width_gain"].sum()
                / total_gain,
                "top10_width_gain_share": positive.head(10)["width_gain"].sum()
                / total_gain,
            }
        ]
    )
    return dataset, positive, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(args.rows)
    outputs = analyze(rows)
    names = ["dataset_mechanism", "correlations", "quartiles", "aleatoric_groups"]
    for name, table in zip(names, outputs):
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
    plus_outputs = analyze_clear_plus(rows)
    plus_names = [
        "clear_plus_by_dataset",
        "clear_plus_positive_concentration",
        "clear_plus_summary",
    ]
    for name, table in zip(plus_names, plus_outputs):
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
    print(f"datasets={len(outputs[0])} outputs={args.out_dir}")


if __name__ == "__main__":
    main()
