"""Plot normalized average interval lengths for the 17 PCS-UQ datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
PAPER_KEYS = {
    "standard_additive": ("split_conformal", "XGBoost"),
    "standard_studentized": ("studentized_conformal", "RandomForest"),
}
OOB_KEYS = {
    "bagged_additive": "additive_oob",
    "oob_pcs_uq": "pcs_uq_oob",
    "oob_clear": "clear_oob",
}


class SourceError(ValueError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_standard_values(path: Path) -> pd.DataFrame:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if set(payload) != set(DATASET_LABELS):
        raise SourceError("historical standard-baseline dataset registry differs")

    records = []
    for dataset in sorted(DATASET_LABELS):
        methods = payload[dataset]
        for method, key in PAPER_KEYS.items():
            if key not in methods:
                raise SourceError(f"{dataset}: missing historical method {key}")
            metrics = methods[key]
            required = {
                "mean_width_scaled_mean",
                "mean_width_scaled_std",
                "coverage_mean",
                "coverage_std",
            }
            if not required.issubset(metrics):
                raise SourceError(f"{dataset} {key}: missing metrics")
            records.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "mean_length_scaled": float(metrics["mean_width_scaled_mean"]),
                    "sd_length_scaled": float(metrics["mean_width_scaled_std"]),
                    "mean_coverage": float(metrics["coverage_mean"]),
                    "sd_coverage": float(metrics["coverage_std"]),
                    "n_seeds": 10,
                    "source_role": "historical_pcsuq_repository_aggregate",
                    "protocol_family": "standard_split_50_50_historical_capped",
                }
            )
    return pd.DataFrame(records)


def validate_seed_grid(frame: pd.DataFrame, methods: set[str]) -> None:
    required = {
        "dataset",
        "seed",
        "method",
        "mean_width_scaled",
        "coverage",
        "manifest_hash",
        "test_row_hash",
    }
    if not required.issubset(frame.columns):
        raise SourceError(f"missing columns: {sorted(required.difference(frame.columns))}")
    selected = frame.loc[frame["method"].isin(methods)].copy()
    if set(selected["method"]) != methods:
        raise SourceError("current OOB method registry differs")
    if selected.duplicated(["dataset", "seed", "method"]).any():
        raise SourceError("duplicate current OOB dataset/seed/method key")
    counts = selected.groupby(["dataset", "method"])["seed"].nunique()
    if not counts.eq(10).all() or selected["dataset"].nunique() != 17:
        raise SourceError("current OOB source is not a complete 17 x 10 grid")
    grouped = selected.groupby(["dataset", "seed"])
    if not grouped["manifest_hash"].nunique().eq(1).all():
        raise SourceError("current OOB methods do not share manifests")
    if not grouped["test_row_hash"].nunique().eq(1).all():
        raise SourceError("current OOB methods do not share test rows")


def summarize_current_oob(path: Path) -> tuple[pd.DataFrame, set[tuple[str, int]]]:
    frame = pd.read_csv(path)
    methods = set(OOB_KEYS.values())
    validate_seed_grid(frame, methods)
    selected = frame.loc[frame["method"].isin(methods)].copy()
    selected["method"] = selected["method"].map({value: key for key, value in OOB_KEYS.items()})
    records = []
    for (dataset, method), group in selected.groupby(["dataset", "method"], sort=True):
        records.append(
            {
                "dataset": dataset,
                "method": method,
                "mean_length_scaled": float(group["mean_width_scaled"].mean()),
                "sd_length_scaled": float(group["mean_width_scaled"].std(ddof=0)),
                "mean_coverage": float(group["coverage"].mean()),
                "sd_coverage": float(group["coverage"].std(ddof=0)),
                "n_seeds": int(group["seed"].nunique()),
                "source_role": "current_full_feature_aligned_oob",
                "protocol_family": "aligned_two_stage_oob_v1_uncapped",
            }
        )
    keys = set(zip(selected["dataset"].astype(str), selected["seed"].astype(int)))
    return pd.DataFrame(records), keys


def summarize_oob_studentized(
    path: Path, expected_keys: set[tuple[str, int]]
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "dataset",
        "seed",
        "protocol",
        "mean_width_scaled",
        "coverage",
        "manifest_hash",
        "test_row_hash",
    }
    if not required.issubset(frame.columns):
        raise SourceError("OOB studentized source is missing required columns")
    if frame.duplicated(["dataset", "seed"]).any():
        raise SourceError("duplicate OOB studentized dataset/seed key")
    keys = set(zip(frame["dataset"].astype(str), frame["seed"].astype(int)))
    if keys != expected_keys:
        raise SourceError("OOB studentized and aligned OOB keys differ")
    if set(frame["protocol"]) != {"screened_native_forest_oob_absolute_residual_v1"}:
        raise SourceError("unexpected OOB studentized protocol")

    records = []
    for dataset, group in frame.groupby("dataset", sort=True):
        records.append(
            {
                "dataset": dataset,
                "method": "oob_studentized",
                "mean_length_scaled": float(group["mean_width_scaled"].mean()),
                "sd_length_scaled": float(group["mean_width_scaled"].std(ddof=0)),
                "mean_coverage": float(group["coverage"].mean()),
                "sd_coverage": float(group["coverage"].std(ddof=0)),
                "n_seeds": int(group["seed"].nunique()),
                "source_role": "current_screened_native_forest_oob",
                "protocol_family": "screened_native_forest_oob_absolute_residual_v1",
            }
        )
    return pd.DataFrame(records)


def combine_values(standard: pd.DataFrame, oob: pd.DataFrame, studentized: pd.DataFrame) -> pd.DataFrame:
    values = pd.concat([standard, oob, studentized], ignore_index=True)
    numeric = values[["mean_length_scaled", "sd_length_scaled", "mean_coverage", "sd_coverage"]]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise SourceError("plot values contain nonfinite numbers")
    if (values["mean_length_scaled"] <= 0).any() or (values["sd_length_scaled"] < 0).any():
        raise SourceError("plot lengths or standard deviations are invalid")
    if set(values["dataset"]) != set(DATASET_LABELS):
        raise SourceError("combined dataset registry differs")
    if set(values["method"]) != set(METHOD_ORDER):
        raise SourceError("combined method registry differs")
    if not values.groupby("dataset")["method"].nunique().eq(len(METHOD_ORDER)).all():
        raise SourceError("not every dataset has all six methods")
    if values.duplicated(["dataset", "method"]).any() or not values["n_seeds"].eq(10).all():
        raise SourceError("combined values are duplicated or do not use ten seeds")

    pcs = values.loc[values["method"].eq("oob_pcs_uq")].sort_values(
        ["mean_length_scaled", "dataset"]
    )
    dataset_order = pcs["dataset"].tolist()
    order_lookup = {dataset: order for order, dataset in enumerate(dataset_order)}
    method_lookup = {method: order for order, method in enumerate(METHOD_ORDER)}
    values["dataset_label"] = values["dataset"].map(DATASET_LABELS)
    values["dataset_order"] = values["dataset"].map(order_lookup)
    values["method_label"] = values["method"].map(METHOD_LABELS)
    values["method_order"] = values["method"].map(method_lookup)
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
            error_kw={"ecolor": "#2E2E2E", "elinewidth": 0.65, "capsize": 1.6, "capthick": 0.65},
            zorder=3,
        )

    upper = float((values["mean_length_scaled"] + values["sd_length_scaled"]).max())
    y_max = max(0.8, np.ceil(upper * 10.7) / 10)
    if y_max <= upper:
        y_max = np.ceil((upper + 0.05) * 10) / 10
    ax.set_ylim(0, y_max)
    ax.set_xlim(-0.58, len(datasets) - 0.42)
    ax.set_ylabel("Average interval length / response range")
    ax.set_xticks(x, datasets["dataset_label"], rotation=34, ha="right")
    ax.grid(axis="y", color="#CFCBC3", linewidth=0.65, linestyle="--", alpha=0.75, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4B4B4B")
    ax.spines["bottom"].set_color("#4B4B4B")
    ax.tick_params(axis="both", colors="#303030")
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
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--standard-source",
        type=Path,
        default=Path(
            "/root/repos/PCS_UQ/experiments/results/regression/aggregated_results/"
            "all_results_train_size_0.8.pkl"
        ),
    )
    parser.add_argument(
        "--oob-source",
        type=Path,
        default=Path(
            "/root/pcsuq-artifacts/aligned-oob-17/full-feature-merged-v2/aggregate/"
            "combined_rows.csv"
        ),
    )
    parser.add_argument(
        "--oob-studentized-source",
        type=Path,
        default=root
        / "experiments/studentized-17/results/screened-native-oob-full-777-786/candidate_rows.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=here)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in (args.standard_source, args.oob_source, args.oob_studentized_source):
        if not path.is_file():
            raise FileNotFoundError(path)

    standard = load_standard_values(args.standard_source)
    oob, oob_keys = summarize_current_oob(args.oob_source)
    studentized = summarize_oob_studentized(args.oob_studentized_source, oob_keys)
    values = combine_values(standard, oob, studentized)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    values_path = args.output_dir / "average_length_plot_values.csv"
    png_path = args.output_dir / "average_length_17_methods.png"
    pdf_path = args.output_dir / "average_length_17_methods.pdf"
    manifest_path = args.output_dir / "average_length_manifest.json"
    values.to_csv(values_path, index=False)
    figure = draw(values)
    figure.savefig(png_path, dpi=320, bbox_inches="tight", facecolor=figure.get_facecolor())
    figure.savefig(pdf_path, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)

    manifest = {
        "schema": "pcsuq_average_length_barplot_v1",
        "metric": (
            "For each dataset and seed, mean test interval length divided by that "
            "seed's test-response range; bars average the ten seed-level values."
        ),
        "uncertainty": "Population standard deviation across seeds 777-786 (ddof=0).",
        "dataset_order": (
            values.loc[values["method"].eq("oob_pcs_uq")]
            .sort_values("dataset_order")["dataset"]
            .tolist()
        ),
        "method_order": list(METHOD_ORDER),
        "sources": [
            {
                "role": "standard_additive_and_studentized_historical_repository_aggregate",
                "path": str(args.standard_source.resolve()),
                "sha256": sha256(args.standard_source),
            },
            {
                "role": "current_uncapped_full_feature_aligned_oob",
                "path": str(args.oob_source.resolve()),
                "sha256": sha256(args.oob_source),
            },
            {
                "role": "current_screened_native_forest_oob_studentized",
                "path": str(args.oob_studentized_source.resolve()),
                "sha256": sha256(args.oob_studentized_source),
            },
        ],
        "comparability": {
            "current_oob_arms_exactly_paired": True,
            "standard_arms_are_historical_repository_protocol": True,
            "standard_and_current_oob_claimed_exactly_paired": False,
            "note": (
                "The standard split baselines use the historical PCS_UQ repository's "
                "50/50 split and first-5000 non-test cap. Current OOB arms are uncapped, "
                "full-feature artifacts. The figure is a requested method overview, not "
                "a fully protocol-aligned causal comparison."
            ),
        },
        "outputs": {
            "values": values_path.name,
            "png": png_path.name,
            "pdf": pdf_path.name,
        },
        "script_sha256": sha256(Path(__file__)),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"COMPLETE datasets=17 methods=6 bars={len(values)}")
    print(f"PNG {png_path}")
    print(f"PDF {pdf_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
