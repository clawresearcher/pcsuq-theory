#!/usr/bin/env python3
"""Render paper-style subgroup panels for current exactly paired OOB methods."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "results/subgroups/current_oob_job_subgroups.csv"
VALUES = ROOT / "results/subgroups/current_paper_style_values.csv"
MANIFEST = ROOT / "results/subgroups/current_paper_style_manifest.json"
FIGURE_DIR = ROOT / "figures/current-subgroups"
SEEDS = tuple(range(777, 787))

METHODS = {
    "OOB PCS-UQ": ("PCS-UQ", "orange", "X"),
    "OOB studentized": ("PCS-studentized", "#697fa0", "^"),
    "OOB additive": ("Additive OOB", "#B2746B", "o"),
    "OOB CLEAR": ("CLEAR", "#86a76c", "s"),
}

FIGURES = {
    "S1": {
        "dataset": "data_miami_housing",
        "stem": "current_s1_miami",
        "titles": [r"(A) House Area $\leq$ 2850 sq.ft.", r"(B) House Area $>$ 2850 sq.ft."],
        "xlim": (0.04, 0.20), "ylim": (0.60, 1.05),
    },
    "S2": {
        "dataset": "data_insurance",
        "stem": "current_s2_insurance",
        "titles": ["(A) Non-Smoker", "(B) Smoker"],
        "xlim": (0.15, 0.50), "ylim": (0.75, 1.03),
    },
    "S3": {
        "dataset": "data_energy_efficiency",
        "stem": "current_s3_energy_efficiency",
        "titles": [r"(A) Roof Area $\leq$ 200 sq.m.", r"(B) Roof Area $>$ 200 sq.m."],
        "xlim": (0.0, 0.11), "ylim": (0.80, 1.00),
    },
    "S4": {
        "dataset": "data_airfoil",
        "stem": "current_s4_airfoil",
        "titles": [r"(A) Frequency: $\leq$ 4500 Hz.", r"(B) Frequency: $>$ 4500 Hz."],
        "xlim": (0.10, 0.28), "ylim": (0.80, 1.00),
    },
    "S5": {
        "dataset": "data_concrete",
        "stem": "current_s5_concrete",
        "titles": [r"(A) Age: $\leq$ 50 days", r"(B) Age: $>$ 50 days"],
        "xlim": (0.15, 0.30), "ylim": (0.80, 1.00),
    },
    "S6": {
        "dataset": "data_ca_housing",
        "stem": "current_s6_ca_housing",
        "titles": [r"(A) Income: $\leq$ \$70K", r"(B) Income: $>$ \$70K"],
        "merge_after_first": True,
        "xlim": (0.20, 0.50), "ylim": (0.75, 1.00),
    },
    "S7": {
        "dataset": "data_powerplant",
        "stem": "current_s7_powerplant",
        "titles": [r"(A) Temperature: $\leq$ 17$^\circ$C", r"(B) Temperature: $>$ 17$^\circ$C"],
        "xlim": (0.12, 0.20), "ylim": (0.80, 1.00),
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_current_jobs(path: Path) -> pd.DataFrame:
    jobs = pd.read_csv(path)
    required = {
        "dataset", "seed", "feature", "subgroup", "method", "protocol_family",
        "n_test", "n_omitted", "n_subgroup", "width_sum", "y_subgroup_min",
        "y_subgroup_max", "coverage", "mean_width_subgroup_range_scaled",
        "mean_width_test_range_scaled",
    }
    if set(jobs.columns) != required:
        raise ValueError("current subgroup job schema differs")
    if set(jobs.method) != {"OOB additive", "OOB PCS-UQ", "OOB studentized", "OOB CLEAR"}:
        raise ValueError("current subgroup method registry differs")
    return jobs


def aggregate_job_rows(rows: pd.DataFrame) -> pd.DataFrame:
    keys = ["figure", "dataset", "feature", "panel", "panel_title", "method"]
    records: list[dict[str, object]] = []
    for key, group in rows.groupby(keys, sort=False):
        if set(group.seed) != set(SEEDS):
            raise ValueError(f"incomplete seeds for {key}")
        records.append({
            **dict(zip(keys, key, strict=True)),
            "method_label": METHODS[key[-1]][0],
            "n_seeds": len(group),
            "mean_test_rows": group.n_test.mean(),
            "mean_subgroup_rows": group.n_subgroup.mean(),
            "mean_omitted_rows": group.n_omitted.mean(),
            "coverage_mean": group.coverage.mean(),
            "coverage_std": group.coverage.std(ddof=0),
            "mean_width_scaled_mean": group.mean_width_subgroup_range_scaled.mean(),
            "mean_width_scaled_std": group.mean_width_subgroup_range_scaled.std(ddof=0),
            "mean_width_test_range_scaled_mean": group.mean_width_test_range_scaled.mean(),
        })
    return pd.DataFrame(records)


def panelize(jobs: pd.DataFrame) -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    for figure, spec in FIGURES.items():
        subset = jobs[jobs.dataset.eq(spec["dataset"])].copy()
        subgroups = list(subset.subgroup.drop_duplicates())
        if spec.get("merge_after_first"):
            if len(subgroups) != 3:
                raise ValueError("CA Housing must contain three stored bins before merging")
            mapping = {subgroups[0]: 1, subgroups[1]: 2, subgroups[2]: 2}
            subset["panel"] = subset.subgroup.map(mapping)
            group_keys = ["dataset", "seed", "feature", "panel", "method", "protocol_family"]
            merged = []
            for key, group in subset.groupby(group_keys, sort=False):
                n = group.n_subgroup.sum()
                merged_range = group.y_subgroup_max.max() - group.y_subgroup_min.min()
                if merged_range <= 0:
                    raise ValueError("CA Housing merged panel has a non-positive response range")
                merged.append({
                    **dict(zip(group_keys, key, strict=True)),
                    "n_test": group.n_test.iloc[0],
                    "n_omitted": group.n_omitted.iloc[0],
                    "n_subgroup": n,
                    "width_sum": group.width_sum.sum(),
                    "y_subgroup_min": group.y_subgroup_min.min(),
                    "y_subgroup_max": group.y_subgroup_max.max(),
                    "coverage": np.average(group.coverage, weights=group.n_subgroup),
                    "mean_width_subgroup_range_scaled": group.width_sum.sum() / n / merged_range,
                    "mean_width_test_range_scaled": np.average(
                        group.mean_width_test_range_scaled, weights=group.n_subgroup
                    ),
                })
            subset = pd.DataFrame(merged)
        else:
            if len(subgroups) != 2:
                raise ValueError(f"{figure} must have exactly two subgroups")
            subset["panel"] = subset.subgroup.map({subgroups[0]: 1, subgroups[1]: 2})
        subset["figure"] = figure
        subset["panel_title"] = subset.panel.map({1: spec["titles"][0], 2: spec["titles"][1]})
        records.append(subset)
    return pd.concat(records, ignore_index=True)


def add_additive_rows(current: pd.DataFrame) -> pd.DataFrame:
    """Add paper-style aligned additive values supplied by subgroup_analysis."""
    # subgroup_analysis now emits this fourth exactly paired arm.
    if "OOB additive" not in set(current.method):
        raise ValueError("regenerate subgroup jobs with OOB additive before plotting")
    return current


def draw_figure(values: pd.DataFrame, figure: str, output: Path) -> None:
    panel = values[values.figure.eq(figure)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for panel_id, ax in enumerate(axes, start=1):
        points = panel[panel.panel.eq(panel_id)]
        for method, (label, color, marker) in METHODS.items():
            row = points[points.method.eq(method)]
            if len(row) != 1:
                raise ValueError(f"{figure} panel {panel_id}: missing {method}")
            ax.scatter(
                row.mean_width_scaled_mean.iloc[0],
                row.coverage_mean.iloc[0],
                color=color,
                marker=marker,
                s=180,
                edgecolors="white",
                linewidths=0.8,
                alpha=0.82,
                zorder=3,
            )
        ax.set_title(points.panel_title.iloc[0], fontsize=18, fontweight="bold")
        ax.axhline(0.9, linestyle="dashed", color="black")
        ax.set_ylabel("Coverage", fontsize=20)
        ax.set_xlabel("Mean Width", fontsize=20)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.tick_params(labelsize=12)

    spec = FIGURES[figure]
    xlim = spec["xlim"]
    ylim = spec["ylim"]
    for ax in axes:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    handles = [
        Line2D([0], [0], marker=marker, color=color, label=label, markersize=9, linestyle="None")
        for label, color, marker in METHODS.values()
    ]
    fig.legend(
        handles,
        [label for label, _, _ in METHODS.values()],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.52, -0.14),
        handletextpad=0.05,
        columnspacing=0.5,
        fontsize=14,
        frameon=False,
    )
    fig.tight_layout(pad=0.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, default=JOBS)
    parser.add_argument("--values", type=Path, default=VALUES)
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()

    jobs = add_additive_rows(load_current_jobs(args.jobs))
    values = aggregate_job_rows(panelize(jobs))
    args.values.parent.mkdir(parents=True, exist_ok=True)
    values.to_csv(args.values, index=False)
    for figure, spec in FIGURES.items():
        draw_figure(values, figure, args.figure_dir / f"{spec['stem']}.png")

    manifest = {
        "schema": "pcsuq_current_paper_style_subgroups_v2",
        "description": "Paper-style S1-S7 panels remade from exactly paired current OOB artifacts.",
        "methods": {source: label for source, (label, _, _) in METHODS.items()},
        "seeds": list(SEEDS),
        "width_denominator": "seed-and-panel-specific subgroup response range, matching the paper implementation",
        "error_bars": "none, matching the paper figures; CSV retains population SD over seeds",
        "axes": {
            figure: {"xlim": list(spec["xlim"]), "ylim": list(spec["ylim"])}
            for figure, spec in FIGURES.items()
        },
        "ca_housing": "stored bins (7,9.5] and (9.5,15] are merged from raw width sums and the union response range within seed to form the displayed >7 panel; out-of-range rows remain omitted",
        "jobs": {"path": str(args.jobs.relative_to(ROOT)), "sha256": sha256(args.jobs)},
        "values": {"path": str(args.values.relative_to(ROOT)), "sha256": sha256(args.values), "rows": len(values)},
        "figures": {
            figure: {
                "path": str((args.figure_dir / f"{spec['stem']}.png").relative_to(ROOT)),
                "sha256": sha256(args.figure_dir / f"{spec['stem']}.png"),
            }
            for figure, spec in FIGURES.items()
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(values)} current paper-style subgroup values and seven figures.")


if __name__ == "__main__":
    main()
