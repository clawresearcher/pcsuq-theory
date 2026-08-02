from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import subgroup_analysis as subgroup

ROOT = Path(__file__).resolve().parents[1]


def test_promoted_subgroup_outputs_use_one_fixed_feature_per_dataset() -> None:
    fixed = pd.read_csv(ROOT / "results/subgroups/fixed_subgroups.csv")
    summary = pd.read_csv(ROOT / "results/subgroups/method_summary.csv")
    jobs = pd.read_csv(ROOT / "results/subgroups/current_oob_job_subgroups.csv")
    manifest = json.loads((ROOT / "results/subgroups/manifest.json").read_text())

    assert fixed["dataset"].nunique() == 17
    assert set(fixed["method"]) == set(subgroup.METHOD_ORDER)
    assert len(summary) == len(subgroup.METHOD_ORDER)
    assert fixed.groupby("dataset")["feature"].nunique().eq(1).all()
    assert set(fixed.groupby("dataset")["feature"].first().items()) == {
        (dataset, spec["feature"]) for dataset, spec in subgroup.GROUP_SPECS.items()
    }
    assert subgroup.GROUP_SPECS["data_naval_propulsion"]["source"] == "stored"

    current = fixed[fixed["protocol_family"] == "current_aligned_oob"]
    assert current["dataset"].nunique() == 17
    assert set(current["n_seeds"]) == {10}
    assert len(current) == 4 * 47
    assert len(jobs) == 10 * 4 * 47

    keys = ["dataset", "seed", "feature", "subgroup"]
    assert set(jobs.groupby(keys)["method"].nunique()) == {4}
    row_counts = jobs.pivot(index=keys, columns="method", values="n_subgroup")
    assert row_counts.nunique(axis=1).eq(1).all()
    assert manifest["source_sets"]["aligned_oob_arrays"]["file_count"] == 170
    assert manifest["source_sets"]["studentized_components"]["file_count"] == 170
    assert manifest["source_sets"]["grouping_inputs"]["file_count"] == 51
    assert manifest["omissions"] == {
        "rule": "fixed left-open/right-closed bins omit rows whose group label is missing",
        "test_row_appearances": 107,
        "affected_dataset_seed_jobs": 11,
    }
    unique_jobs = jobs.drop_duplicates(["dataset", "seed"])
    assert int(unique_jobs["n_omitted"].sum()) == 107
    assert int((unique_jobs["n_omitted"] > 0).sum()) == 11
    assert manifest["historical_gaps"]["naval"]
    assert manifest["historical_gaps"]["superconductor"]


def test_paper_contract_uses_displayed_naval_and_repaired_superconductor_bins() -> None:
    fixed = pd.read_csv(ROOT / "results/subgroups/fixed_subgroups.csv")
    current = fixed[fixed["protocol_family"] == "current_aligned_oob"]

    naval = current[current["dataset"] == "data_naval_propulsion"]
    assert set(naval["feature"]) == {"Gas_Turbine_rate_of_revolutions"}
    assert set(naval["subgroup"]) == {
        "(1307.674, 1386.758]",
        "(1386.758, 1924.326]",
        "(1924.326, 2678.079]",
        "(2678.079, 3560.741]",
    }

    superconductor = current[current["dataset"] == "data_superconductor"]
    assert set(superconductor["feature"]) == {"range_ThermalConductivity"}
    assert set(superconductor["subgroup"]) == {"(-0.001, 350.0]", "(350.0, 450.0]"}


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
            "mean_width_subgroup_range_scaled": np.arange(10) / 100,
            "mean_width_test_range_scaled": np.arange(10) / 200,
        }
    )
    row = subgroup.aggregate_rows(jobs).iloc[0]
    assert row["n_seeds"] == 10
    assert row["coverage_mean"] == np.mean(np.arange(10) / 10)
    assert row["coverage_std"] == np.std(np.arange(10) / 10, ddof=0)
    assert row["mean_width_subgroup_range_scaled_mean"] == np.mean(np.arange(10) / 100)
    assert row["mean_width_test_range_scaled_mean"] == np.mean(np.arange(10) / 200)
