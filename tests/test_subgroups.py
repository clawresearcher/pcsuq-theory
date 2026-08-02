from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import subgroup_analysis as subgroup

ROOT = Path(__file__).resolve().parents[1]


def test_promoted_subgroup_outputs_are_complete_and_paired() -> None:
    full = pd.read_csv(ROOT / "results/subgroups/all_top5_subgroups.csv")
    headline = pd.read_csv(ROOT / "results/subgroups/paper_headline_subgroups.csv")
    summary = pd.read_csv(ROOT / "results/subgroups/method_summary.csv")
    jobs = pd.read_csv(ROOT / "results/subgroups/current_oob_job_subgroups.csv")
    manifest = json.loads((ROOT / "results/subgroups/manifest.json").read_text())

    assert set(full["method"]) == set(subgroup.METHOD_ORDER)
    assert full["dataset"].nunique() == 17
    assert len(summary) == len(subgroup.METHOD_ORDER)
    assert set(summary["n_dataset_feature_subgroups"]) == {289}
    assert headline["dataset"].nunique() == 7
    assert set(headline["method"]) == set(subgroup.METHOD_ORDER)
    assert len(headline) == 7 * 2 * len(subgroup.METHOD_ORDER)
    assert set(headline.groupby("dataset")["subgroup"].nunique()) == {2}

    current = full[full["protocol_family"] == "current_aligned_oob"]
    assert set(current["n_seeds"]) == {10}
    assert len(current) == 3 * 289
    assert len(jobs) == 10 * 3 * 289

    keys = ["dataset", "seed", "feature", "subgroup"]
    counts = jobs.groupby(keys)["method"].nunique()
    assert set(counts) == {3}
    row_counts = jobs.pivot(index=keys, columns="method", values="n_subgroup")
    assert row_counts.nunique(axis=1).eq(1).all()
    assert manifest["source_sets"]["aligned_oob_arrays"]["file_count"] == 170
    assert manifest["source_sets"]["screened_studentized_arrays"]["file_count"] == 170
    assert manifest["source_sets"]["subgroup_definitions_and_responses"]["file_count"] == 34


def test_aggregate_rows_uses_population_sd_and_seed_means() -> None:
    jobs = pd.DataFrame(
        {
            "dataset": ["d"] * 10,
            "seed": list(subgroup.SEEDS),
            "feature": ["x"] * 10,
            "subgroup": ["low"] * 10,
            "method": ["OOB PCS-UQ"] * 10,
            "protocol_family": ["current_aligned_oob"] * 10,
            "n_test": [100] * 10,
            "n_subgroup": [50] * 10,
            "coverage": np.arange(10) / 10,
            "mean_width_scaled": np.arange(10) / 100,
        }
    )
    row = subgroup.aggregate_rows(jobs).iloc[0]
    assert row["n_seeds"] == 10
    assert row["coverage_mean"] == np.mean(np.arange(10) / 10)
    assert row["coverage_std"] == np.std(np.arange(10) / 10, ddof=0)
    assert row["mean_width_scaled_mean"] == np.mean(np.arange(10) / 100)


def test_current_methods_match_subgroup_row_identity() -> None:
    jobs = pd.read_csv(ROOT / "results/subgroups/current_oob_job_subgroups.csv")
    keys = ["dataset", "seed", "feature", "subgroup"]
    for column in ("n_test", "n_subgroup"):
        spread = jobs.groupby(keys)[column].agg(lambda x: x.max() - x.min())
        assert spread.eq(0).all()
