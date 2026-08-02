#!/usr/bin/env python3
"""Regenerate promoted width-ratio figures from compact tracked values."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RATIOS_SHA256 = "c1b5b733ed64bbbba0b4a3ffca13aa34aeef1bfc46374328bc10fb8a67e59e4c"
BARS_SHA256 = "c0d4edb7a613c9844ca435f071189e8afc82ca0df217ee6e471f5b70bfe4ab9e"
PCS = "pcs_uq_oob"
ORDER = (
    "additive_split",
    "additive_oob",
    PCS,
    "pcs_plus_oob",
    "clear_oob",
    "clear_plus_oob",
)
LABELS = {
    "additive_split": "Additive split",
    "additive_oob": "Additive OOB",
    PCS: "PCS-UQ",
    "pcs_plus_oob": "PCS-UQ+",
    "clear_oob": "CLEAR",
    "clear_plus_oob": "CLEAR+",
}
COLORS = {
    "additive_split": "#E69F00",
    "additive_oob": "#F3C567",
    PCS: "#0072B2",
    "pcs_plus_oob": "#56B4E9",
    "clear_oob": "#009E73",
    "clear_plus_oob": "#69C3A5",
}
PANES = {
    "ratio_of_macro_means": "Ratio of macro mean widths",
    "mean_of_dataset_ratios": "Mean of dataset width ratios",
}
Y_MAX = 1.5


class SourceError(ValueError):
    """The compact source values no longer match the promoted projection."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_values(ratios_path: Path, bars_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load exact source-value projections and independently reconstruct bars."""
    if sha256(ratios_path) != RATIOS_SHA256 or sha256(bars_path) != BARS_SHA256:
        raise SourceError("width-ratio source hash differs from the promoted tables")
    ratios = pd.read_csv(ratios_path)
    bars = pd.read_csv(bars_path)
    if list(ratios.columns) != [
        "suite",
        "dataset",
        "method",
        "dataset_width",
        "n_seeds",
        "pcs_width",
        "dataset_ratio",
    ]:
        raise SourceError("width-ratio dataset table schema differs")
    if list(bars.columns) != [
        "suite",
        "method",
        "method_label",
        "n_datasets",
        "ratio_of_macro_means",
        "mean_of_dataset_ratios",
    ]:
        raise SourceError("width-ratio bar table schema differs")
    if len(ratios) != 684 or len(bars) != 12:
        raise SourceError("width-ratio source row counts differ")
    if set(ratios["suite"]) != {"aligned-17", "talent"}:
        raise SourceError("width-ratio suite registry differs")
    if set(ratios["method"]) != set(ORDER) or set(bars["method"]) != set(ORDER):
        raise SourceError("width-ratio method registry differs")
    if ratios.duplicated(["suite", "dataset", "method"]).any():
        raise SourceError("width-ratio dataset keys are duplicated")
    expected_datasets = {"aligned-17": 17, "talent": 97}
    for suite, count in expected_datasets.items():
        selected = ratios.loc[ratios["suite"].eq(suite)]
        if selected["dataset"].nunique() != count:
            raise SourceError(f"{suite} dataset count differs")
        if not selected.groupby("dataset")["method"].nunique().eq(6).all():
            raise SourceError(f"{suite} does not contain all methods for each dataset")
    numeric = ratios[["dataset_width", "pcs_width", "dataset_ratio"]].to_numpy(float)
    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        raise SourceError("width-ratio source values must be finite and positive")
    if not ratios["n_seeds"].between(1, 10).all():
        raise SourceError("width-ratio seed counts are invalid")
    np.testing.assert_allclose(
        ratios["dataset_ratio"],
        ratios["dataset_width"] / ratios["pcs_width"],
        rtol=1e-13,
        atol=1e-13,
    )
    for row in bars.itertuples(index=False):
        selected = ratios.loc[
            ratios["suite"].eq(row.suite) & ratios["method"].eq(row.method)
        ]
        macro_ratio = selected["dataset_width"].mean() / selected["pcs_width"].mean()
        dataset_ratio = selected["dataset_ratio"].mean()
        np.testing.assert_allclose(
            [row.ratio_of_macro_means, row.mean_of_dataset_ratios],
            [macro_ratio, dataset_ratio],
            rtol=5e-15,
            atol=5e-15,
        )
        if row.method_label != LABELS[row.method] or row.n_datasets != len(selected):
            raise SourceError("width-ratio bar label or dataset count differs")
    return ratios, bars


def draw(ratios: pd.DataFrame, bars: pd.DataFrame) -> plt.Figure:
    bars = bars.set_index("method").loc[list(ORDER)].reset_index()
    methods = bars["method"].tolist()
    x = np.arange(len(methods))
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), sharex=True, sharey=True)
    for ax, (pane, title) in zip(axes, PANES.items(), strict=True):
        values = bars[pane].to_numpy()
        ax.bar(
            x,
            values,
            width=0.62,
            color=[COLORS[method] for method in methods],
            edgecolor="#555555",
            linewidth=0.7,
            zorder=2,
        )
        for position, method in enumerate(methods):
            points = ratios.loc[ratios["method"].eq(method)].sort_values("dataset")
            offsets = np.linspace(-0.17, 0.17, len(points))
            visible = points["dataset_ratio"].to_numpy() <= Y_MAX
            ax.scatter(
                position + offsets[visible],
                points["dataset_ratio"].to_numpy()[visible],
                s=9 if ratios["suite"].iloc[0] == "talent" else 12,
                color="#111111",
                alpha=0.48,
                linewidth=0,
                zorder=3,
            )
            for offset in offsets[~visible]:
                ax.annotate(
                    "",
                    xy=(position + offset, 1.485),
                    xytext=(position + offset, 1.39),
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": "#111111",
                        "lw": 0.65,
                        "mutation_scale": 9,
                    },
                    annotation_clip=False,
                    zorder=4,
                )
            value = float(values[position])
            ax.text(
                position,
                min(value + 0.025, 1.455),
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 0.4},
            )
        ax.axhline(1, color="#333333", ls="--", lw=0.9, zorder=1)
        ax.set(title=title, ylim=(0, Y_MAX), xlim=(-0.55, len(methods) - 0.45))
        ax.set_xticks(x, [LABELS[method] for method in methods], rotation=28, ha="right")
        ax.grid(axis="y", color="#D9D9D9", lw=0.55, alpha=0.7)
        ax.tick_params(direction="in", top=True, right=True)
    axes[0].set_ylabel("Width ratio to PCS-UQ")
    if (ratios["dataset_ratio"] > Y_MAX).any():
        fig.text(0.985, 0.985, "↑ dataset ratio above 1.5", ha="right", va="top", fontsize=7)
        fig.tight_layout(rect=(0, 0, 1, 0.965))
    else:
        fig.tight_layout()
    return fig


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ratios", type=Path, default=root / "results/figures/width_ratio_dataset_ratios.csv"
    )
    parser.add_argument("--bars", type=Path, default=root / "results/figures/width_ratio_bars.csv")
    parser.add_argument("--output-dir", type=Path, default=root / "figures")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ratios, bars = load_values(args.ratios, args.bars)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suite, stem in (("aligned-17", "width_ratios_17"), ("talent", "width_ratios_talent")):
        figure = draw(ratios.loc[ratios["suite"].eq(suite)], bars.loc[bars["suite"].eq(suite)])
        output = args.output_dir / f"{stem}.png"
        figure.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(figure)
        print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
