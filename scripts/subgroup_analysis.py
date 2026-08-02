#!/usr/bin/env python3
"""Run the PCS-UQ paper's fixed 17-dataset subgroup benchmark.

The paper chooses one interpretable feature per dataset, forms 2--4 fixed
subgroups, computes coverage and subgroup-response-range-scaled mean width on
each held-out split, and averages each subgroup metric over seeds 777--786.
Current rows also retain full-test-range scaling for comparison with the
17-dataset average-length overview.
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
OOB_METHODS = {
    "additive_oob": "OOB additive",
    "pcs_uq_oob": "OOB PCS-UQ",
    "clear_oob": "OOB CLEAR",
}
METHOD_ORDER = (
    "Standard additive",
    "Standard studentized",
    "Bagged additive",
    "PCS-UQ (paper)",
    "OOB additive",
    "OOB PCS-UQ",
    "OOB studentized",
    "OOB CLEAR",
)
COLORS = {
    "Standard additive": "#B86B5A",
    "Standard studentized": "#4E7193",
    "Bagged additive": "#7A9552",
    "PCS-UQ (paper)": "#D28B24",
    "OOB additive": "#B2746B",
    "OOB PCS-UQ": "#D28B24",
    "OOB studentized": "#276678",
    "OOB CLEAR": "#8A4F36",
}
MARKERS = {
    "Standard additive": "o",
    "Standard studentized": "^",
    "Bagged additive": "s",
    "PCS-UQ (paper)": "X",
    "OOB additive": "o",
    "OOB PCS-UQ": "P",
    "OOB studentized": "D",
    "OOB CLEAR": "v",
}

# One feature and fixed groups per dataset, matching Table S2 / the preprocessing
# notebook. The Superconductor override repairs a stale saved bin_df.pkl column.
GROUP_SPECS: dict[str, dict[str, Any]] = {
    "data_airfoil": {"label": "Airfoil", "feature": "frequency", "groups": [(0, 4500), (4500, 20000)]},
    "data_ca_housing": {"label": "CA Housing", "feature": "med_income", "groups": [(0, 7), (7, 9.5), (9.5, 15)]},
    "data_computer": {"label": "Computer", "feature": "freeswap", "groups": [(0, 500000), (500000, 1200000), (1200000, 3000000)]},
    "data_concrete": {"label": "Concrete", "feature": "Age", "groups": [(0, 50), (50, 400)]},
    "data_debutanizer": {"label": "Debutanizer", "feature": "u4", "groups": [(0, 0.4), (0.4, 1)]},
    "data_diamond": {"label": "Diamond", "feature": "y", "groups": [(-0.001, 5.5), (5.5, 7), (7, 7.9), (7.9, 60)]},
    "data_elevator": {"label": "Elevator", "feature": "SaTime1", "source": "stored"},
    "data_energy_efficiency": {"label": "Energy", "feature": "Roof_Area", "groups": [(0, 200), (200, 400)]},
    "data_insurance": {"label": "Insurance", "feature": "smoker_yes", "groups": [0, 1]},
    "data_kin8nm": {"label": "Kin8nm", "feature": "theta3", "source": "stored"},
    "data_miami_housing": {"label": "Miami", "feature": "TOT_LVG_AREA", "groups": [(0, 2850), (2850, 10000)]},
    "data_naval_propulsion": {"label": "Naval", "feature": "Gas_Turbine_rate_of_revolutions", "source": "stored"},
    "data_parkinsons": {"label": "Parkinsons", "feature": "age", "groups": [(0, 50), (50, 64), (64, 70), (70, 100)]},
    "data_powerplant": {"label": "Powerplant", "feature": "AT", "groups": [(0, 17), (17, 40)]},
    "data_protein_structure": {"label": "Protein", "feature": "F4_Fractional_area_of_exposed_non_polar_part_of_residue", "groups": [(0, 125), (125, 220), (220, 400)]},
    "data_qsar": {"label": "QSAR", "feature": "FCFP6_1024_652_1.0", "groups": [0, 1]},
    "data_superconductor": {"label": "Superconductor", "feature": "range_ThermalConductivity", "groups": [(-0.001, 350), (350, 450)]},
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


def source_record(path: Path, root: Path) -> dict[str, str]:
    return {"path": str(path.relative_to(root)), "sha256": sha256_file(path)}


def label(value: Any) -> str:
    return str(value)


def normalized_label(value: Any) -> str:
    if isinstance(value, pd.Interval):
        left = f"{float(value.left):g}"
        right = f"{float(value.right):g}"
        return f"({left}, {right}]"
    return str(value)


def interval_group(series: pd.Series, bounds: list[tuple[float, float]]) -> pd.Series:
    edges = [bounds[0][0], *[hi for _, hi in bounds]]
    return pd.cut(series, edges)


def subgroup_values(data_root: Path, dataset: str) -> tuple[np.ndarray, pd.Series, str]:
    root = data_root / dataset
    X = pd.read_csv(root / "X.csv")
    y = np.loadtxt(root / "y.csv", dtype=float).ravel()
    with (root / "bin_df.pkl").open("rb") as handle:
        bins = pickle.load(handle)
    if len(X) != len(y) or len(bins) != len(y) or not X.index.equals(bins.index):
        raise ValueError(f"{dataset}: data rows disagree")
    spec = GROUP_SPECS[dataset]
    feature = spec["feature"]
    groups = spec.get("groups")
    if groups is None:
        values = bins[feature]
    elif isinstance(groups[0], tuple):
        values = interval_group(X[feature], groups)
    else:
        values = X[feature]
    return y, values, feature


def expected_labels(data_root: Path, dataset: str) -> list[Any]:
    _, values, _ = subgroup_values(data_root, dataset)
    return list(pd.unique(values.dropna()))


def aligned_job_root(root: Path, dataset: str, seed: int) -> Path:
    branch = "override-jobs" if dataset == "data_computer" else "jobs"
    return root / branch / dataset / f"seed_{seed}"


def aggregate_rows(rows: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "feature", "subgroup", "method", "protocol_family"]
    records = []
    for key, group in rows.groupby(keys, sort=False, observed=True):
        if set(group.seed) != set(SEEDS):
            raise ValueError(f"incomplete seed set for {key}")
        records.append({
            **dict(zip(keys, key, strict=True)),
            "n_seeds": len(group),
            "mean_test_rows": group.n_test.mean(),
            "mean_subgroup_rows": group.n_subgroup.mean(),
            "coverage_mean": group.coverage.mean(),
            "coverage_std": group.coverage.std(ddof=0),
            "coverage_abs_error": abs(group.coverage.mean() - TARGET),
            "mean_width_subgroup_range_scaled_mean": group.mean_width_subgroup_range_scaled.mean(),
            "mean_width_subgroup_range_scaled_std": group.mean_width_subgroup_range_scaled.std(ddof=0),
            "mean_width_test_range_scaled_mean": group.mean_width_test_range_scaled.mean(),
            "mean_width_test_range_scaled_std": group.mean_width_test_range_scaled.std(ddof=0),
        })
    return pd.DataFrame(records)


def historical_rows(paths: Paths) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    with paths.paper_results.open("rb") as handle:
        results = pickle.load(handle)
    rows: list[dict[str, Any]] = []
    substitutions = []
    for dataset, spec in GROUP_SPECS.items():
        feature = spec["feature"]
        wanted = expected_labels(paths.data_root, dataset)
        available = results[dataset][("pcs_oob", "")]
        paper_feature = feature
        if feature not in available:
            substitutions.append({"dataset": dataset, "requested_feature": feature, "historical_feature": "missing"})
            continue
        for method_key, method in PAPER_METHODS.items():
            groups = results[dataset][method_key][paper_feature]
            normalized_wanted = {normalized_label(value) for value in wanted}
            for subgroup, metrics in groups.items():
                if dataset == "data_superconductor" or normalized_label(subgroup) not in normalized_wanted:
                    continue
                rows.append({
                    "dataset": dataset,
                    "feature": feature,
                    "subgroup": label(subgroup),
                    "method": method,
                    "protocol_family": "paper_historical",
                    "n_seeds": len(SEEDS),
                    "mean_test_rows": np.nan,
                    "mean_subgroup_rows": np.nan,
                    "coverage_mean": metrics["coverage_mean"],
                    "coverage_std": metrics["coverage_std"],
                    "coverage_abs_error": abs(metrics["coverage_mean"] - TARGET),
                    "mean_width_subgroup_range_scaled_mean": metrics["mean_width_scaled_mean"],
                    "mean_width_subgroup_range_scaled_std": metrics["mean_width_scaled_std"],
                    "mean_width_test_range_scaled_mean": np.nan,
                    "mean_width_test_range_scaled_std": np.nan,
                })
    return pd.DataFrame(rows), substitutions


def current_job_rows(paths: Paths) -> pd.DataFrame:
    rows = []
    for dataset in GROUP_SPECS:
        y, groups, feature = subgroup_values(paths.data_root, dataset)
        for seed in SEEDS:
            job = aligned_job_root(paths.aligned_root, dataset, seed)
            with np.load(job / "aligned_oob_arrays.npz", allow_pickle=False) as aligned:
                test_ids = np.asarray(aligned["test_row_ids"], dtype=np.int64)
                y_test = np.asarray(aligned["y_test"], dtype=float)
                intervals = {
                    method: np.asarray(aligned[f"interval_{name}"], dtype=float)
                    for name, method in OOB_METHODS.items()
                }
            with np.load(paths.screened_root / dataset / f"seed_{seed}" / "components.npz", allow_pickle=False) as studentized:
                studentized_ids = np.asarray(studentized["test_row_ids"], dtype=np.int64)
                studentized_y = np.asarray(studentized["y_test"], dtype=float)
                intervals["OOB studentized"] = np.asarray(studentized["intervals"], dtype=float)
            if not np.array_equal(test_ids, studentized_ids) or not np.array_equal(y_test, studentized_y):
                raise ValueError(f"{dataset} seed {seed}: OOB methods use different rows")
            if not np.array_equal(y_test, y[test_ids]):
                raise ValueError(f"{dataset} seed {seed}: artifact/data row mismatch")
            test_response_range = float(np.ptp(y_test))
            split_groups = groups.iloc[test_ids]
            omitted = int(split_groups.isna().sum())
            for subgroup in pd.unique(split_groups.dropna()):
                mask = np.asarray(split_groups == subgroup)
                subgroup_response_range = float(np.ptp(y_test[mask]))
                if subgroup_response_range <= 0:
                    subgroup_response_range = np.nan
                for method, interval in intervals.items():
                    inside = (y_test >= interval[:, 0]) & (y_test <= interval[:, 1])
                    width = interval[:, 1] - interval[:, 0]
                    rows.append({
                        "dataset": dataset,
                        "seed": seed,
                        "feature": feature,
                        "subgroup": label(subgroup),
                        "method": method,
                        "protocol_family": "current_aligned_oob",
                        "n_test": len(test_ids),
                        "n_omitted": omitted,
                        "n_subgroup": int(mask.sum()),
                        "width_sum": float(width[mask].sum()),
                        "y_subgroup_min": float(y_test[mask].min()),
                        "y_subgroup_max": float(y_test[mask].max()),
                        "coverage": float(inside[mask].mean()),
                        "mean_width_subgroup_range_scaled": float(width[mask].mean() / subgroup_response_range),
                        "mean_width_test_range_scaled": float(width[mask].mean() / test_response_range),
                    })
    return pd.DataFrame(rows)


def method_summary(aggregated: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in aggregated.groupby("method", sort=False):
        rows.append({
            "method": method,
            "protocol_family": group.protocol_family.iloc[0],
            "n_subgroups": len(group),
            "n_datasets": group.dataset.nunique(),
            "coverage_macro_mean": group.coverage_mean.mean(),
            "coverage_macro_mean_abs_error": group.coverage_abs_error.mean(),
            "worst_subgroup_coverage": group.coverage_mean.min(),
            "subgroups_below_0_85": int((group.coverage_mean < 0.85).sum()),
            "mean_width_subgroup_range_scaled_macro_mean": group.mean_width_subgroup_range_scaled_mean.mean(),
        })
    return pd.DataFrame(rows).set_index("method").reindex(METHOD_ORDER).reset_index()


def plot_results(aggregated: pd.DataFrame, output: Path) -> None:
    fig, axes_grid = plt.subplots(6, 3, figsize=(15, 22), constrained_layout=True)
    axes = np.asarray(axes_grid, dtype=object).ravel()
    for ax, (dataset, spec) in zip(axes, GROUP_SPECS.items(), strict=False):
        panel = aggregated[aggregated.dataset == dataset]
        for method in METHOD_ORDER:
            points = panel[panel.method == method]
            if points.empty:
                continue
            ax.errorbar(
                points.mean_width_subgroup_range_scaled_mean,
                points.coverage_mean,
                xerr=points.mean_width_subgroup_range_scaled_std,
                yerr=points.coverage_std,
                color=COLORS[method],
                marker=MARKERS[method],
                linestyle="none",
                markersize=5,
                alpha=0.82,
                capsize=2,
                label=method,
            )
        ax.axhline(TARGET, color="#222222", linestyle="--", linewidth=1)
        ax.set_title(f"{spec['label']}: {spec['feature']}", loc="left", fontweight="bold")
        ax.set_xlabel("Mean width / subgroup-response range")
        ax.set_ylabel("Subgroup coverage")
        ax.grid(alpha=0.2, linestyle=":")
        ax.set_ylim(max(0.55, panel.coverage_mean.min() - 0.04), 1.02)
    for ax in axes[len(GROUP_SPECS):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    fig.suptitle("PCS-UQ fixed subgroup benchmark across 17 datasets", fontsize=18, fontweight="bold")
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
    historical, substitutions = historical_rows(paths)
    current_jobs = current_job_rows(paths)
    current = aggregate_rows(current_jobs)
    combined = pd.concat([historical, current], ignore_index=True)
    summary = method_summary(combined)
    files = {
        "fixed_subgroups.csv": combined,
        "current_oob_job_subgroups.csv": current_jobs,
        "method_summary.csv": summary,
    }
    for name, frame in files.items():
        frame.to_csv(paths.output_dir / name, index=False)
    plot_results(combined, paths.figure)
    manifest = {
        "contract": "legacy PCS_UQ repository subgroup artifacts: one interpretable feature per dataset",
        "artifact_era": "pre-arXiv-v3 repository artifact era; current v3 section/figure numbering and baseline roster differ",
        "datasets": len(GROUP_SPECS),
        "seeds": list(SEEDS),
        "target_coverage": TARGET,
        "current_width_metrics": {
            "primary": "mean subgroup interval width divided by that seed/subgroup's held-out response range",
            "secondary": "mean subgroup interval width divided by that seed's full held-out test-response range",
        },
        "group_specs": GROUP_SPECS,
        "historical_gaps": {
            "naval": "the checked-in bin_df and historical aggregate share the four displayed Figure S2 groups, despite the preprocessing source specifying three manual cuts",
            "superconductor": "historical aggregate uses four stale quantile-like bins rather than the paper's two fixed bins; historical rows excluded",
            "computer": "historical labels differ only in numeric formatting and are normalized to the same fixed intervals",
        },
        "historical_substitutions": substitutions,
        "source_sha256": {"paper_results": sha256_file(paths.paper_results)},
        "source_sets": {
            "grouping_inputs": source_set_digest(
                [
                    paths.data_root / dataset / name
                    for dataset in GROUP_SPECS
                    for name in ("X.csv", "y.csv", "bin_df.pkl")
                ],
                paths.data_root,
            ),
            "aligned_oob_arrays": source_set_digest(
                [
                    aligned_job_root(paths.aligned_root, dataset, seed) / "aligned_oob_arrays.npz"
                    for dataset in GROUP_SPECS
                    for seed in SEEDS
                ],
                paths.aligned_root,
            ),
            "studentized_components": source_set_digest(list(paths.screened_root.rglob("components.npz")), paths.screened_root),
        },
        "omissions": {
            "rule": "fixed left-open/right-closed bins omit rows whose group label is missing",
            "test_row_appearances": int(current_jobs.drop_duplicates(["dataset", "seed"])["n_omitted"].sum()),
            "affected_dataset_seed_jobs": int((current_jobs.drop_duplicates(["dataset", "seed"])["n_omitted"] > 0).sum()),
        },
        "output_sha256": {
            **{name: sha256_file(paths.output_dir / name) for name in files},
            str(paths.figure.relative_to(ROOT)): sha256_file(paths.figure),
        },
    }
    (paths.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
