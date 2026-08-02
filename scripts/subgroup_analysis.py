#!/usr/bin/env python3
"""Reproduce the PCS-UQ paper's regression subgroup analysis.

The paper defines subgroups from fixed bins on the five most important features
per dataset, evaluates coverage and response-range-scaled width on each seed's
held-out test rows, and averages metrics across seeds 777--786. The headline
figure uses one named feature for seven datasets; the full output includes all
17 datasets and all recorded top-five features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER_RESULTS = Path(
    "/root/repos/PCS_UQ/experiments/results/regression/aggregated_results/"
    "all_subgroup_results_train_size_0.8.pkl"
)

SEEDS = tuple(range(777, 787))
TARGET = 0.9

PAPER_METHODS = {
    ("split_conformal", "XGBoost"): "Standard additive",
    ("studentized_conformal", "RandomForest"): "Standard studentized",
    ("majority_vote", ""): "Bagged additive",
    ("pcs_oob", ""): "PCS-UQ (paper)",
}

PAPER_FEATURES = {
    "data_miami_housing": ("TOT_LVG_AREA", "House area"),
    "data_insurance": ("smoker_yes", "Smoking status"),
    "data_airfoil": ("frequency", "Frequency"),
    "data_concrete": ("Age", "Concrete age"),
    "data_powerplant": ("AT", "Ambient temperature"),
    "data_energy_efficiency": ("Roof_Area", "Roof area"),
    "data_ca_housing": ("med_income", "Median income"),
}

OOB_METHODS = {
    "pcs_uq_oob": "OOB PCS-UQ",
    "clear_oob": "OOB CLEAR",
}

METHOD_ORDER = (
    "Standard additive",
    "Standard studentized",
    "Bagged additive",
    "PCS-UQ (paper)",
    "OOB PCS-UQ",
    "OOB studentized",
    "OOB CLEAR",
)

COLORS = {
    "Standard additive": "#B86B5A",
    "Standard studentized": "#4E7193",
    "Bagged additive": "#7A9552",
    "PCS-UQ (paper)": "#D28B24",
    "OOB PCS-UQ": "#D28B24",
    "OOB studentized": "#276678",
    "OOB CLEAR": "#8A4F36",
}

MARKERS = {
    "Standard additive": "o",
    "Standard studentized": "^",
    "Bagged additive": "s",
    "PCS-UQ (paper)": "X",
    "OOB PCS-UQ": "P",
    "OOB studentized": "D",
    "OOB CLEAR": "v",
}


@dataclass(frozen=True)
class Paths:
    data_root: Path
    aligned_root: Path
    screened_root: Path
    paper_results: Path
    output_dir: Path
    figure: Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_set_digest(files: list[Path], root: Path) -> dict[str, Any]:
    records = [
        {"path": str(path.relative_to(root)), "sha256": sha256_file(path)}
        for path in sorted(files)
    ]
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return {"file_count": len(records), "sha256": hashlib.sha256(payload).hexdigest()}


def subgroup_label(value: Any) -> str:
    if isinstance(value, pd.Interval):
        return str(value)
    return str(value)


def load_dataset(data_root: Path, dataset: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    root = data_root / dataset
    X = pd.read_csv(root / "X.csv")
    y = np.loadtxt(root / "y.csv", dtype=float).ravel()
    with (root / "bin_df.pkl").open("rb") as handle:
        bins = pickle.load(handle)
    if len(X) != len(y) or len(bins) != len(y):
        raise ValueError(f"{dataset}: data lengths do not agree")
    if not X.index.equals(bins.index):
        raise ValueError(f"{dataset}: X.csv and bin_df.pkl row order differs")
    return X, y, bins


def aligned_job_root(aligned_root: Path, dataset: str, seed: int) -> Path:
    branch = "override-jobs" if dataset == "data_computer" else "jobs"
    return aligned_root / branch / dataset / f"seed_{seed}"


def aggregate_rows(job_rows: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "feature", "subgroup", "method", "protocol_family"]
    records = []
    for key, group in job_rows.groupby(keys, sort=False, observed=True):
        if set(group["seed"]) != set(SEEDS):
            raise ValueError(f"incomplete seed set for {key}")
        records.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n_seeds": len(group),
                "mean_test_rows": group["n_test"].mean(),
                "mean_subgroup_rows": group["n_subgroup"].mean(),
                "coverage_mean": group["coverage"].mean(),
                "coverage_std": group["coverage"].std(ddof=0),
                "coverage_abs_error": abs(group["coverage"].mean() - TARGET),
                "mean_width_scaled_mean": group["mean_width_scaled"].mean(),
                "mean_width_scaled_std": group["mean_width_scaled"].std(ddof=0),
            }
        )
    return pd.DataFrame(records)


def paper_rows(paper_results: Path, *, headline_only: bool) -> pd.DataFrame:
    with paper_results.open("rb") as handle:
        results = pickle.load(handle)
    rows = []
    for dataset, dataset_results in results.items():
        features = list(dataset_results[("pcs_oob", "")])
        if headline_only:
            if dataset not in PAPER_FEATURES:
                continue
            features = [PAPER_FEATURES[dataset][0]]
        for method_key, method in PAPER_METHODS.items():
            for feature in features:
                groups = list(dataset_results[method_key][feature].items())
                if headline_only:
                    # The paper notebook explicitly selected the first two
                    # California-income bins and all other headline features
                    # already have exactly two bins.
                    groups = groups[:2]
                for subgroup, metrics in groups:
                    rows.append(
                        {
                            "dataset": dataset,
                            "feature": feature,
                            "subgroup": subgroup_label(subgroup),
                            "method": method,
                            "protocol_family": "paper_historical",
                            "n_seeds": len(SEEDS),
                            "mean_test_rows": np.nan,
                            "mean_subgroup_rows": np.nan,
                            "coverage_mean": metrics["coverage_mean"],
                            "coverage_std": metrics["coverage_std"],
                            "coverage_abs_error": abs(metrics["coverage_mean"] - TARGET),
                            "mean_width_scaled_mean": metrics["mean_width_scaled_mean"],
                            "mean_width_scaled_std": metrics["mean_width_scaled_std"],
                        }
                    )
    return pd.DataFrame(rows)


def current_job_rows(
    paths: Paths,
    paper: dict[str, Any],
    *,
    headline_only: bool,
) -> pd.DataFrame:
    datasets = tuple(PAPER_FEATURES) if headline_only else tuple(
        sorted(path.name for path in paths.data_root.iterdir() if (path / "X.csv").exists())
    )
    rows = []
    for dataset in datasets:
        _, y, bins = load_dataset(paths.data_root, dataset)
        if headline_only:
            features = [PAPER_FEATURES[dataset][0]]
            headline_groups = {
                subgroup_label(value)
                for value in list(paper[dataset][("pcs_oob", "")][features[0]])[:2]
            }
        else:
            # Match the paper: use the recorded top-five feature set.
            features = list(paper[dataset][("pcs_oob", "")])
            headline_groups = None
        for seed in SEEDS:
            aligned_path = aligned_job_root(paths.aligned_root, dataset, seed)
            with np.load(aligned_path / "aligned_oob_arrays.npz", allow_pickle=False) as aligned:
                test_ids = np.asarray(aligned["test_row_ids"], dtype=np.int64)
                y_test = np.asarray(aligned["y_test"], dtype=float)
                intervals = {
                    label: np.asarray(aligned[f"interval_{name}"], dtype=float)
                    for name, label in OOB_METHODS.items()
                }
            studentized_path = paths.screened_root / dataset / f"seed_{seed}" / "components.npz"
            with np.load(studentized_path, allow_pickle=False) as studentized:
                studentized_ids = np.asarray(studentized["test_row_ids"], dtype=np.int64)
                studentized_y = np.asarray(studentized["y_test"], dtype=float)
                intervals["OOB studentized"] = np.asarray(studentized["intervals"], dtype=float)
            if not np.array_equal(test_ids, studentized_ids):
                raise ValueError(f"{dataset} seed {seed}: OOB method test rows differ")
            if not np.array_equal(y_test, studentized_y):
                raise ValueError(f"{dataset} seed {seed}: OOB method y_test differs")
            if not np.array_equal(y_test, y[test_ids]):
                raise ValueError(f"{dataset} seed {seed}: artifact/data row identity mismatch")
            response_range = float(np.ptp(y_test))
            if response_range <= 0:
                raise ValueError(f"{dataset} seed {seed}: nonpositive test response range")
            for feature in features:
                subgroup_values = bins.iloc[test_ids][feature]
                for subgroup in pd.unique(subgroup_values):
                    if pd.isna(subgroup):
                        continue
                    if headline_groups is not None and subgroup_label(subgroup) not in headline_groups:
                        continue
                    mask = np.asarray(subgroup_values == subgroup)
                    if not mask.any():
                        continue
                    for method, interval in intervals.items():
                        inside = (y_test >= interval[:, 0]) & (y_test <= interval[:, 1])
                        width = interval[:, 1] - interval[:, 0]
                        rows.append(
                            {
                                "dataset": dataset,
                                "seed": seed,
                                "feature": feature,
                                "subgroup": subgroup_label(subgroup),
                                "method": method,
                                "protocol_family": "current_aligned_oob",
                                "n_test": len(test_ids),
                                "n_subgroup": int(mask.sum()),
                                "coverage": float(inside[mask].mean()),
                                "mean_width_scaled": float(width[mask].mean() / response_range),
                            }
                        )
    return pd.DataFrame(rows)


def method_summary(aggregated: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in aggregated.groupby("method", sort=False):
        rows.append(
            {
                "method": method,
                "protocol_family": group["protocol_family"].iloc[0],
                "n_dataset_feature_subgroups": len(group),
                "n_datasets": group["dataset"].nunique(),
                "coverage_macro_mean": group["coverage_mean"].mean(),
                "coverage_macro_mean_abs_error": group["coverage_abs_error"].mean(),
                "worst_subgroup_coverage": group["coverage_mean"].min(),
                "subgroups_below_0_85": int((group["coverage_mean"] < 0.85).sum()),
                "mean_width_scaled_macro_mean": group["mean_width_scaled_mean"].mean(),
            }
        )
    frame = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate(METHOD_ORDER)}
    return frame.sort_values("method", key=lambda x: x.map(order)).reset_index(drop=True)


def plot_headline(aggregated: pd.DataFrame, output: Path) -> None:
    figure_order = tuple(PAPER_FEATURES)
    titles = {dataset: title for dataset, (_, title) in PAPER_FEATURES.items()}
    fig, axes_grid = plt.subplots(7, 2, figsize=(12, 25), constrained_layout=True)
    axes = np.asarray(axes_grid, dtype=object)
    legend_handles: dict[str, Any] = {}
    for row_index, dataset in enumerate(figure_order):
        dataset_rows = aggregated[aggregated["dataset"] == dataset]
        groups = list(dict.fromkeys(dataset_rows["subgroup"]))
        for column_index, ax in enumerate(axes[row_index]):
            if column_index >= len(groups):
                ax.axis("off")
                continue
            subgroup = groups[column_index]
            panel = dataset_rows[dataset_rows["subgroup"] == subgroup]
            for method in METHOD_ORDER:
                method_row = panel[panel["method"] == method]
                if method_row.empty:
                    continue
                value = method_row.iloc[0]
                artist = ax.scatter(
                    value["mean_width_scaled_mean"],
                    value["coverage_mean"],
                    marker=MARKERS[method],
                    s=85,
                    color=COLORS[method],
                    edgecolor="white",
                    linewidth=0.6,
                    alpha=0.95,
                    label=method,
                )
                legend_handles.setdefault(method, artist)
            ax.axhline(TARGET, color="#222222", linestyle="--", linewidth=1)
            ax.set_title(f"{titles[dataset]}: {subgroup}", loc="left", fontsize=10, fontweight="bold")
            ax.set_xlabel("Mean width / test-response range")
            ax.set_ylabel("Subgroup coverage")
            ax.grid(alpha=0.2, linestyle=":")
            ax.set_ylim(max(0.55, panel["coverage_mean"].min() - 0.04), 1.02)
    fig.legend(
        [legend_handles[name] for name in METHOD_ORDER],
        METHOD_ORDER,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle("PCS-UQ paper subgroup diagnostics with current OOB extensions", fontsize=17)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/root/repos/PCS_UQ/experiments/data/regression"))
    parser.add_argument("--aligned-root", type=Path, default=Path("/root/pcsuq-artifacts/aligned-oob-17/full-feature-merged-v2"))
    parser.add_argument("--screened-root", type=Path, default=Path("/tmp/pcsuq-screened-subgroups/studentized17-screened-native-full-v1"))
    parser.add_argument("--paper-results", type=Path, default=PAPER_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/subgroups")
    parser.add_argument("--figure", type=Path, default=ROOT / "figures/subgroups_17.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = Paths(args.data_root, args.aligned_root, args.screened_root, args.paper_results, args.output_dir, args.figure)
    paths.output_dir.mkdir(parents=True, exist_ok=True)

    with paths.paper_results.open("rb") as handle:
        paper = pickle.load(handle)
    current_full_jobs = current_job_rows(paths, paper, headline_only=False)
    current_full = aggregate_rows(current_full_jobs)
    paper_full = paper_rows(paths.paper_results, headline_only=False)
    full = pd.concat([paper_full, current_full], ignore_index=True)

    current_headline = aggregate_rows(current_job_rows(paths, paper, headline_only=True))
    paper_headline = paper_rows(paths.paper_results, headline_only=True)
    headline = pd.concat([paper_headline, current_headline], ignore_index=True)

    full.to_csv(paths.output_dir / "all_top5_subgroups.csv", index=False)
    headline.to_csv(paths.output_dir / "paper_headline_subgroups.csv", index=False)
    method_summary(full).to_csv(paths.output_dir / "method_summary.csv", index=False)
    current_full_jobs.to_csv(paths.output_dir / "current_oob_job_subgroups.csv", index=False)
    plot_headline(headline, paths.figure)

    manifest = {
        "schema_version": "pcsuq_subgroup_analysis_v1",
        "target_coverage": TARGET,
        "datasets": int(full["dataset"].nunique()),
        "seeds": list(SEEDS),
        "methods": list(METHOD_ORDER),
        "paper_contract": {
            "groups": "fixed labels from each dataset's bin_df.pkl",
            "feature_selection": "the five features stored in the paper artifact (originally chosen by the paper's feature-importance workflow)",
            "headline_group_selection": "the first two stored groups per headline feature, matching the notebook's sg_select=[0,1] for California housing",
            "metric": "seed-level subgroup coverage and mean width divided by that seed's full test-response range, then mean and population SD over seeds",
            "headline_datasets": PAPER_FEATURES,
        },
        "protocol_warning": "Historical paper methods and current aligned OOB methods are shown together but are not one common protocol. Compare subgroup behavior descriptively, not causally.",
        "current_oob_pairing": "OOB PCS-UQ, OOB studentized, and OOB CLEAR use identical test row IDs within every dataset/seed.",
        "source_sha256": {
            "paper_results": sha256_file(paths.paper_results),
        },
        "source_sets": {
            "aligned_oob_arrays": source_set_digest(
                [
                    aligned_job_root(paths.aligned_root, dataset, seed)
                    / "aligned_oob_arrays.npz"
                    for dataset in sorted(paper)
                    for seed in SEEDS
                ],
                paths.aligned_root,
            ),
            "screened_studentized_arrays": source_set_digest(
                [
                    paths.screened_root / dataset / f"seed_{seed}" / "components.npz"
                    for dataset in sorted(paper)
                    for seed in SEEDS
                ],
                paths.screened_root,
            ),
            "subgroup_definitions_and_responses": source_set_digest(
                [
                    paths.data_root / dataset / filename
                    for dataset in sorted(paper)
                    for filename in ("bin_df.pkl", "y.csv")
                ],
                paths.data_root,
            ),
        },
        "output_sha256": {
            name: sha256_file(paths.output_dir / name)
            for name in (
                "all_top5_subgroups.csv",
                "paper_headline_subgroups.csv",
                "method_summary.csv",
                "current_oob_job_subgroups.csv",
            )
        },
    }
    (paths.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(method_summary(full).to_string(index=False))
    print(f"wrote {paths.output_dir} and {paths.figure}")


if __name__ == "__main__":
    main()
