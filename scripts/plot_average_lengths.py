#!/usr/bin/env python3
"""Regenerate the promoted 17-dataset average interval-length figure."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

VALUES_SHA256 = "9df34bbfc8e8d19f8682b046c4748301f85df025fd8a2c48312c60a1f6c9003f"
DATASET_LABELS = {
    "data_airfoil": "Airfoil",
    "data_ca_housing": "CA Housing",
    "data_computer": "Computer",
    "data_concrete": "Concrete",
    "data_debutanizer": "Debutanizer",
    "data_diamond": "Diamond",
    "data_elevator": "Elevator",
    "data_energy_efficiency": "Energy",
    "data_insurance": "Insurance",
    "data_kin8nm": "Kin8nm",
    "data_miami_housing": "Miami",
    "data_naval_propulsion": "Naval",
    "data_parkinsons": "Parkinsons",
    "data_powerplant": "Power Plant",
    "data_protein_structure": "Protein",
    "data_qsar": "QSAR",
    "data_superconductor": "Superconductor",
}
METHOD_ORDER = (
    "standard_additive",
    "standard_studentized",
    "bagged_additive",
    "oob_pcs_uq",
    "oob_studentized",
    "oob_clear",
)
METHOD_LABELS = {
    "standard_additive": "Standard additive",
    "standard_studentized": "Standard studentized",
    "bagged_additive": "Bagged additive",
    "oob_pcs_uq": "OOB PCS-UQ",
    "oob_studentized": "OOB studentized",
    "oob_clear": "OOB CLEAR",
}
COLORS = {
    "standard_additive": "#B9685A",
    "standard_studentized": "#6C829F",
    "bagged_additive": "#D2A23B",
    "oob_pcs_uq": "#0072B2",
    "oob_studentized": "#009E73",
    "oob_clear": "#665044",
}
HATCHES = {
    "standard_additive": "//",
    "standard_studentized": "\\\\",
    "bagged_additive": "..",
    "oob_pcs_uq": "",
    "oob_studentized": "",
    "oob_clear": "",
}
REQUIRED_COLUMNS = {
    "dataset",
    "method",
    "mean_length_scaled",
    "sd_length_scaled",
    "mean_coverage",
    "sd_coverage",
    "n_seeds",
    "source_role",
    "protocol_family",
    "dataset_label",
    "dataset_order",
    "method_label",
    "method_order",
}


class SourceError(ValueError):
    """The frozen plotting values no longer satisfy their scientific contract."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_values(path: Path) -> pd.DataFrame:
    """Load and fail closed on the content-preserving promoted projection."""
    if sha256(path) != VALUES_SHA256:
        raise SourceError("average-length source hash differs from the promoted table")
    values = pd.read_csv(path)
    if set(values.columns) != REQUIRED_COLUMNS or len(values) != 102:
        raise SourceError("average-length source schema or row count differs")
    if set(values["dataset"]) != set(DATASET_LABELS):
        raise SourceError("average-length dataset registry differs")
    if set(values["method"]) != set(METHOD_ORDER):
        raise SourceError("average-length method registry differs")
    if values.duplicated(["dataset", "method"]).any():
        raise SourceError("average-length source has duplicate dataset/method keys")
    if not values.groupby("dataset")["method"].nunique().eq(6).all():
        raise SourceError("each dataset must contain all six methods")
    if not values["n_seeds"].eq(10).all():
        raise SourceError("every average-length value must summarize ten seeds")
    numeric = values[
        ["mean_length_scaled", "sd_length_scaled", "mean_coverage", "sd_coverage"]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise SourceError("average-length values must be finite")
    if (values["mean_length_scaled"] <= 0).any() or (values["sd_length_scaled"] < 0).any():
        raise SourceError("average-length means and deviations are invalid")
    expected_orders = {
        method: index for index, method in enumerate(METHOD_ORDER)
    }
    if values.set_index("method")["method_order"].to_dict() != expected_orders:
        raise SourceError("method ordering differs")
    return values.sort_values(["dataset_order", "method_order"]).reset_index(drop=True)


def draw(values: pd.DataFrame) -> plt.Figure:
    datasets = (
        values[["dataset", "dataset_label", "dataset_order"]]
        .drop_duplicates()
        .sort_values("dataset_order")
    )
    x = np.arange(len(datasets), dtype=float)
    bar_width = 0.135
    cluster_width = bar_width * len(METHOD_ORDER)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "hatch.linewidth": 0.55,
        }
    )
    fig, ax = plt.subplots(figsize=(16.8, 7.0), facecolor="#FAF8F3")
    ax.set_facecolor("#FAF8F3")
    for index, method in enumerate(METHOD_ORDER):
        group = values.loc[values["method"].eq(method)].sort_values("dataset_order")
        if group["dataset"].tolist() != datasets["dataset"].tolist():
            raise SourceError(f"plot order differs for {method}")
        positions = x - cluster_width / 2 + bar_width / 2 + index * bar_width
        ax.bar(
            positions,
            group["mean_length_scaled"],
            width=bar_width,
            yerr=group["sd_length_scaled"],
            label=METHOD_LABELS[method],
            color=COLORS[method],
            edgecolor="#2E2E2E",
            linewidth=0.45,
            hatch=HATCHES[method],
            error_kw={
                "ecolor": "#2E2E2E",
                "elinewidth": 0.65,
                "capsize": 1.6,
                "capthick": 0.65,
            },
            zorder=3,
        )
    upper = float((values["mean_length_scaled"] + values["sd_length_scaled"]).max())
    y_max = max(0.8, np.ceil(upper * 10.7) / 10)
    if y_max <= upper:
        y_max = np.ceil((upper + 0.05) * 10) / 10
    ax.set(ylim=(0, y_max), xlim=(-0.58, len(datasets) - 0.42))
    ax.set_ylabel("Average interval length / response range")
    ax.set_xticks(x, datasets["dataset_label"], rotation=34, ha="right")
    ax.grid(axis="y", color="#CFCBC3", linewidth=0.65, linestyle="--", alpha=0.75, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.115),
        ncol=3,
        frameon=False,
        columnspacing=1.8,
        handlelength=2.4,
    )
    fig.text(
        0.995,
        0.012,
        "Bars: mean over seeds 777-786; error bars: +/-1 SD",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    return fig


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--values", type=Path, default=root / "results/figures/average_lengths.csv")
    parser.add_argument("--output", type=Path, default=root / "figures/average_lengths.png")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    values = load_values(args.values)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure = draw(values)
    figure.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {args.output} from {len(values)} promoted values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
