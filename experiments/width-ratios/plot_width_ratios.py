#!/usr/bin/env python3
"""Plot dataset-unweighted interval-width ratios from saved artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PCS = "pcs_uq_oob"
SPLIT = "additive_split"
OOB_METHODS = (
    "additive_oob", PCS, "pcs_plus_oob", "clear_oob", "clear_plus_oob",
    "clear_aleatoric_oob",
)
TALENT_METHODS = (SPLIT,) + OOB_METHODS
ORDER = (SPLIT,) + OOB_METHODS
ALIASES = {
    "additive_split_empirical_shared_screen": SPLIT,
    "conformal-additive": SPLIT,
    "additive_oob": "additive_oob",
    "pcs_uq_oob": PCS,
    "pcs_plus_oob": "pcs_plus_oob",
    "pcs_uq_plus_oob": "pcs_plus_oob",
    "clear_oob": "clear_oob",
    "clear_plus_oob": "clear_plus_oob",
    "clear_aleatoric_oob": "clear_aleatoric_oob",
}
LABELS = {
    SPLIT: "Additive split", "additive_oob": "Additive OOB", PCS: "PCS-UQ",
    "pcs_plus_oob": "PCS-UQ+", "clear_oob": "CLEAR",
    "clear_plus_oob": "CLEAR+", "clear_aleatoric_oob": "CLEAR-A",
}
COLORS = {
    SPLIT: "#E69F00", "additive_oob": "#F3C567", PCS: "#0072B2",
    "pcs_plus_oob": "#56B4E9", "clear_oob": "#009E73",
    "clear_plus_oob": "#69C3A5", "clear_aleatoric_oob": "#8A8A8A",
}
PANES = {
    "ratio_of_macro_means": "Ratio of macro mean widths",
    "mean_of_dataset_ratios": "Mean of dataset width ratios",
}
FORMULAS = {
    "ratio_of_macro_means": "mean_dataset(width_method) / mean_dataset(width_pcs)",
    "mean_of_dataset_ratios": "mean_dataset(width_method / width_pcs)",
    "dataset_ratio": "mean_seed(width_method) / mean_seed(width_pcs)",
}
TALENT_EXCLUSIONS = ("mv", "Brazilian_houses_reproduced")
Y_MAX = 1.5


class InputError(ValueError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _width_column(columns: pd.Index) -> str:
    for name in ("paper_scaled_width", "mean_width_scaled"):
        if name in columns:
            return name
    raise InputError("missing paper_scaled_width or mean_width_scaled")


def _normalize(frame: pd.DataFrame, expected: tuple[str, ...], width: str) -> pd.DataFrame:
    missing = {"dataset", "seed", "method", width}.difference(frame.columns)
    if missing:
        raise InputError(f"missing columns: {sorted(missing)}")
    unknown = sorted(set(frame["method"].astype(str)).difference(ALIASES))
    if unknown:
        raise InputError(f"unknown methods: {unknown}")
    seed = pd.to_numeric(frame["seed"], errors="coerce")
    values = pd.to_numeric(frame[width], errors="coerce")
    if seed.isna().any() or not np.equal(seed, np.floor(seed)).all():
        raise InputError("seeds must be finite integers")
    if (~np.isfinite(values) | (values <= 0)).any():
        raise InputError("widths must be positive and finite")
    rows = pd.DataFrame({
        "dataset": frame["dataset"].astype(str), "seed": seed.astype(int),
        "method": frame["method"].astype(str).map(ALIASES), "width": values,
    })
    if (rows["dataset"].str.strip() == "").any():
        raise InputError("dataset names must be nonblank")
    if rows.duplicated(["dataset", "seed", "method"]).any():
        raise InputError("duplicate dataset/seed/method keys")
    if set(rows["method"]) != set(expected):
        raise InputError(f"expected methods {sorted(expected)}, found {sorted(rows.method.unique())}")
    validate_paired(rows)
    return rows.sort_values(["dataset", "seed", "method"]).reset_index(drop=True)


def load_rows(path: Path, expected: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return _normalize(frame, expected, _width_column(frame.columns))


def load_split(path: Path, protocol: str = "main-50-50") -> pd.DataFrame:
    frame = pd.read_csv(path)
    if protocol == "alt-75-25":
        return _normalize(frame, (SPLIT,), "marginal_mean_width_scaled")
    if protocol != "main-50-50":
        raise InputError(f"unknown split protocol: {protocol}")
    missing = {"dataset", "seed", "mean_width_scaled"}.difference(frame.columns)
    if missing:
        raise InputError(f"missing main-split columns: {sorted(missing)}")
    main = frame.assign(method="conformal-additive")
    return _normalize(main, (SPLIT,), "mean_width_scaled")


def validate_paired(rows: pd.DataFrame) -> None:
    key_sets = {
        method: set(zip(group["dataset"], group["seed"]))
        for method, group in rows.groupby("method")
    }
    if not key_sets or any(keys != next(iter(key_sets.values())) for keys in key_sets.values()):
        raise InputError("methods do not share exact dataset/seed keys")


def validate_grid(rows: pd.DataFrame, datasets: int, seeds: int) -> None:
    if rows["dataset"].nunique() != datasets:
        raise InputError(f"expected {datasets} datasets")
    counts = rows.groupby(["method", "dataset"])["seed"].nunique()
    seed_sets = rows.groupby(["method", "dataset"])["seed"].agg(lambda x: tuple(sorted(x)))
    if not counts.eq(seeds).all() or seed_sets.nunique() != 1:
        raise InputError(f"expected one shared {seeds}-seed grid")


def combine_aligned(oob: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    oob_keys = set(zip(oob.loc[oob.method.eq(PCS), "dataset"], oob.loc[oob.method.eq(PCS), "seed"]))
    split_keys = set(zip(split["dataset"], split["seed"]))
    if oob_keys != split_keys:
        raise InputError("split and OOB dataset/seed keys differ")
    rows = pd.concat([split, oob], ignore_index=True)
    validate_paired(rows)
    return rows


def omit_clear_a(rows: pd.DataFrame) -> pd.DataFrame:
    if "clear_aleatoric_oob" not in set(rows.method):
        raise InputError("CLEAR-A must be validated before plotting")
    plotted = rows.loc[~rows.method.eq("clear_aleatoric_oob")].copy()
    validate_paired(plotted)
    return plotted


def summarize(rows: pd.DataFrame, suite: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    validate_paired(rows)
    widths = rows.groupby(["dataset", "method"], as_index=False).agg(
        dataset_width=("width", "mean"), n_seeds=("seed", "nunique")
    )
    baseline = widths.loc[widths.method.eq(PCS), ["dataset", "dataset_width"]].rename(
        columns={"dataset_width": "pcs_width"}
    )
    ratios = widths.merge(baseline, on="dataset", validate="many_to_one")
    ratios["dataset_ratio"] = ratios["dataset_width"] / ratios["pcs_width"]
    records = []
    for method in ORDER:
        group = ratios.loc[ratios.method.eq(method)]
        if group.empty:
            continue
        records.append({
            "suite": suite, "method": method, "method_label": LABELS[method],
            "n_datasets": group.dataset.nunique(),
            "ratio_of_macro_means": group.dataset_width.mean() / group.pcs_width.mean(),
            "mean_of_dataset_ratios": group.dataset_ratio.mean(),
        })
    bars = pd.DataFrame(records)
    pcs = bars.loc[bars.method.eq(PCS), list(PANES)]
    if len(pcs) != 1 or not np.array_equal(pcs.to_numpy(), np.ones((1, 2))):
        raise AssertionError("PCS-UQ must equal exactly one")
    ratios.insert(0, "suite", suite)
    order = pd.Categorical(ratios.method, ORDER, ordered=True)
    ratios = ratios.assign(_order=order).sort_values(["_order", "dataset"]).drop(columns="_order")
    return ratios.reset_index(drop=True), bars


def draw(ratios: pd.DataFrame, bars: pd.DataFrame) -> plt.Figure:
    methods = bars.method.tolist()
    x = np.arange(len(methods))
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), sharex=True, sharey=True)
    for ax, (pane, title) in zip(axes, PANES.items()):
        values = bars[pane].to_numpy()
        ax.bar(x, values, width=0.62, color=[COLORS[m] for m in methods],
               edgecolor="#555555", linewidth=0.7, zorder=2)
        for position, method in enumerate(methods):
            points = ratios.loc[ratios.method.eq(method)].sort_values("dataset")
            offsets = np.linspace(-0.17, 0.17, len(points))
            visible = points.dataset_ratio.to_numpy() <= Y_MAX
            ax.scatter(position + offsets[visible], points.dataset_ratio.to_numpy()[visible],
                       s=9 if ratios.suite.iloc[0] == "talent" else 12,
                       color="#111111", alpha=0.48, linewidth=0, zorder=3)
            for offset in offsets[~visible]:
                ax.annotate("", xy=(position + offset, 1.485), xytext=(position + offset, 1.39),
                            arrowprops={"arrowstyle": "-|>", "color": "#111111", "lw": 0.65,
                                        "mutation_scale": 9},
                            annotation_clip=False, zorder=4)
            value = float(values[position])
            ax.text(position, min(value + 0.025, 1.455), f"{value:.2f}", ha="center",
                    va="bottom", fontsize=7.5, fontweight="bold", zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 0.4})
        ax.axhline(1, color="#333333", ls="--", lw=0.9, zorder=1)
        ax.set(title=title, ylim=(0, Y_MAX), xlim=(-0.55, len(methods) - 0.45))
        ax.set_xticks(x, [LABELS[m] for m in methods], rotation=28, ha="right")
        ax.grid(axis="y", color="#D9D9D9", lw=0.55, alpha=0.7)
        ax.tick_params(direction="in", top=True, right=True)
    axes[0].set_ylabel("Width ratio to PCS-UQ")
    if (ratios["dataset_ratio"] > Y_MAX).any():
        fig.text(0.985, 0.985, "↑ dataset ratio above 1.5", ha="right", va="top", fontsize=7)
        fig.tight_layout(rect=(0, 0, 1, 0.965))
    else:
        fig.tight_layout()
    return fig


def _source(path: Path, role: str, rows: int, repo_root: Path) -> dict[str, object]:
    return {"role": role, "path": os.path.relpath(path.resolve(), repo_root),
            "sha256": sha256(path), "rows": rows}


def defaults() -> dict[str, Path]:
    area = Path(__file__).resolve().parent
    root = area.parents[1]
    return {
        "area": area, "root": root,
        "oob": root / "experiments/aligned-oob-17/results/aggregate/combined_rows.csv",
        "split": root / "experiments/aligned-oob-17/results/split-conformal-main-50-50/raw.csv",
        "talent": root / "experiments/talent100-oob/results/partial-2026-07-13/all_main_rows.csv",
    }


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = defaults()
    root, output = paths["root"], Path(args.output_dir)
    oob_path, split_path, talent_path = map(Path, (args.oob_source, args.split_source, args.talent_source))
    oob = load_rows(oob_path, OOB_METHODS)
    split = load_split(split_path, args.split_protocol)
    validate_grid(oob, 17, 10)
    validate_grid(split, 17, 10)
    aligned_all = combine_aligned(oob, split)
    if "data_computer" not in set(aligned_all.dataset):
        raise InputError("aligned Computer dataset is missing")
    talent_all = load_rows(talent_path, TALENT_METHODS)
    if not set(TALENT_EXCLUSIONS).issubset(set(talent_all.dataset)) or "BNG(mv)" not in set(talent_all.dataset):
        raise InputError("TALENT exclusions or retained BNG(mv) are missing")
    talent_kept = talent_all.loc[~talent_all.dataset.isin(TALENT_EXCLUSIONS)].copy()
    validate_paired(talent_kept)
    suites = {
        "aligned-17": summarize(omit_clear_a(aligned_all), "aligned-17"),
        "talent": summarize(omit_clear_a(talent_kept), "talent"),
    }
    ratios = pd.concat([value[0] for value in suites.values()], ignore_index=True)
    bars = pd.concat([value[1] for value in suites.values()], ignore_index=True)
    (output / "snapshots").mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    ratios.to_csv(output / "snapshots/width_ratio_dataset_ratios.csv", index=False)
    bars.to_csv(output / "snapshots/width_ratio_bars.csv", index=False)
    for suite, (suite_ratios, suite_bars) in suites.items():
        stem = "width_ratios_17" if suite == "aligned-17" else "width_ratios_talent"
        fig = draw(suite_ratios, suite_bars)
        fig.savefig(output / f"figures/{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(output / f"figures/{stem}.pdf", bbox_inches="tight")
        plt.close(fig)
    manifest = {
        "formulas": FORMULAS, "exclusions": {"talent": list(TALENT_EXCLUSIONS),
        "figure_methods": [m for m in ORDER if m != "clear_aleatoric_oob"]},
        "sources": [
            _source(oob_path, "aligned_oob", len(oob), root),
            _source(split_path, args.split_protocol, len(split), root),
            _source(talent_path, "talent_partial", len(talent_all), root),
        ],
        "rows": {"dataset_ratios": len(ratios), "bars": len(bars)},
        "datasets": {suite: int(values[0].dataset.nunique()) for suite, values in suites.items()},
        "split_protocol": args.split_protocol,
    }
    (output / "snapshots/width_ratio_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(bars.to_string(index=False))
    return ratios, bars


def parser() -> argparse.ArgumentParser:
    paths = defaults()
    result = argparse.ArgumentParser()
    result.add_argument("--oob-source", default=paths["oob"])
    result.add_argument("--split-source", default=paths["split"])
    result.add_argument("--split-protocol", choices=("main-50-50", "alt-75-25"), default="main-50-50")
    result.add_argument("--talent-source", default=paths["talent"])
    result.add_argument("--output-dir", default=paths["area"])
    return result


if __name__ == "__main__":
    run(parser().parse_args())
