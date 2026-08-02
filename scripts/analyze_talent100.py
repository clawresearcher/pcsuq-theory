#!/usr/bin/env python3
"""Analyze a complete TALENT-100 seven-method sweep with strict paired keys."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAIN_PROTOCOL = "aligned_talent_pcs_repeated_split_two_stage_oob_v1"
SENSITIVITY_PROTOCOL = "aligned_talent_official_split_sensitivity_two_stage_oob_v1"
METHODS = (
    "additive_oob",
    "pcs_uq_oob",
    "pcs_uq_plus_oob",
    "clear_oob",
    "clear_plus_oob",
    "clear_aleatoric_oob",
    "additive_split_empirical_shared_screen",
)
REFERENCE = "pcs_uq_oob"
SEEDS = tuple(range(777, 787))
TARGET_COVERAGE = 0.9
EXPECTED_INVENTORY_HASH = (
    "sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c"
)
PROVENANCE_COLUMNS = {
    "inventory_hash",
    "dataset_inventory_record_hash",
    "scientific_protocol_config_hash",
    "artifact_schema_id",
    "code_bundle_hash",
}


class TalentAnalysisError(ValueError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inventory(path: Path) -> tuple[dict, list[str]]:
    value = json.loads(path.read_text())
    datasets = sorted(
        row["dataset_name"]
        for row in value.get("datasets", [])
        if row.get("task_type") == "regression" and row.get("status") == "ok"
    )
    if value.get("success") is not True or len(datasets) != 100 or len(set(datasets)) != 100:
        raise TalentAnalysisError("inventory must contain exactly 100 valid regressions")
    if value.get("inventory_hash") != EXPECTED_INVENTORY_HASH:
        raise TalentAnalysisError("inventory scientific identity differs from the frozen registry")
    return value, datasets


def load_collector_report(path: Path, *, sensitivity: bool, rows_path: Path) -> dict:
    report = json.loads(path.read_text())
    expected_protocol = SENSITIVITY_PROTOCOL if sensitivity else MAIN_PROTOCOL
    expected_jobs = 100 if sensitivity else 1000
    expected_rows = expected_jobs * len(METHODS)
    required_true = (
        "production_inventory",
        "exact_expected_key_set",
        "production_artifacts_ok",
        "key_suite_complete",
        "model_discarding_equivalence_satisfied",
        "full_suite_complete",
    )
    if report.get("status") != "ok" or any(
        report.get(key) is not True for key in required_true
    ):
        raise TalentAnalysisError(f"{path}: collector completeness/identity gates failed")
    if report.get("protocol") != expected_protocol:
        raise TalentAnalysisError(f"{path}: collector protocol differs")
    if report.get("inventory_hash") != EXPECTED_INVENTORY_HASH:
        raise TalentAnalysisError(f"{path}: collector inventory identity differs")
    if report.get("valid_job_count") != expected_jobs or report.get("method_row_count") != expected_rows:
        raise TalentAnalysisError(f"{path}: collector counts differ")
    empty_fields = (
        "invalid_artifacts",
        "unexpected_keys",
        "missing_keys",
        "duplicate_audit_keys",
        "mixed_identities",
        "in_progress_directories",
        "full_suite_blockers",
    )
    for key in empty_fields:
        if report.get(key):
            raise TalentAnalysisError(f"{path}: collector reports nonempty {key}")
    reported_rows = Path(str(report.get("completed_rows_path", "")))
    if reported_rows.name != rows_path.name:
        raise TalentAnalysisError(f"{path}: report is not bound to {rows_path.name}")
    return report


def load_complete_rows(
    path: Path,
    *,
    datasets: list[str],
    sensitivity: bool,
    collector_report: dict,
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "protocol",
        "dataset",
        "seed",
        "method",
        "test_row_hash",
        "coverage",
        "mean_width",
        "mean_width_scaled",
        "two_sided_pinball_loss",
        "interval_score",
        "rmse",
        "B_ep",
        "B_al",
        "smoke_enabled",
    }
    missing = (required | PROVENANCE_COLUMNS) - set(frame.columns)
    if missing:
        raise TalentAnalysisError(f"{path}: missing columns {sorted(missing)}")
    expected_protocol = SENSITIVITY_PROTOCOL if sensitivity else MAIN_PROTOCOL
    expected_seeds = {777} if sensitivity else set(SEEDS)
    expected_jobs = 100 if sensitivity else 1000
    expected_rows = expected_jobs * len(METHODS)
    if len(frame) != expected_rows:
        raise TalentAnalysisError(f"{path}: found {len(frame)} rows, expected {expected_rows}")
    if set(frame.protocol) != {expected_protocol}:
        raise TalentAnalysisError(f"{path}: protocol differs")
    if set(frame.dataset) != set(datasets) or set(frame.seed) != expected_seeds:
        raise TalentAnalysisError(f"{path}: dataset/seed registry differs")
    if set(frame.method) != set(METHODS):
        raise TalentAnalysisError(f"{path}: method registry differs")
    if frame.duplicated(["dataset", "seed", "method"]).any():
        raise TalentAnalysisError(f"{path}: duplicate result keys")
    grouped = frame.groupby(["dataset", "seed"], sort=False)
    if len(grouped) != expected_jobs or not grouped.method.nunique().eq(len(METHODS)).all():
        raise TalentAnalysisError(f"{path}: incomplete job method rows")
    if not grouped.test_row_hash.nunique().eq(1).all():
        raise TalentAnalysisError(f"{path}: methods do not share exact test rows")
    numeric = frame[
        [
            "coverage",
            "mean_width",
            "mean_width_scaled",
            "two_sided_pinball_loss",
            "interval_score",
            "rmse",
        ]
    ]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise TalentAnalysisError(f"{path}: nonfinite essential metrics")
    if not frame.coverage.between(0, 1, inclusive="both").all():
        raise TalentAnalysisError(f"{path}: coverage outside [0,1]")
    if (numeric.drop(columns="coverage") < 0).any().any():
        raise TalentAnalysisError(f"{path}: negative width/loss/score/RMSE")
    if not frame.B_ep.eq(1000).all() or not frame.B_al.eq(100).all():
        raise TalentAnalysisError(f"{path}: production bootstrap budgets differ")
    if set(frame.inventory_hash) != {EXPECTED_INVENTORY_HASH}:
        raise TalentAnalysisError(f"{path}: row inventory identity differs")
    for column in PROVENANCE_COLUMNS - {"inventory_hash"}:
        values = frame[column].astype(str).str.strip()
        if values.eq("").any() or values.eq("nan").any():
            raise TalentAnalysisError(f"{path}: missing {column}")
    if collector_report.get("inventory_hash") != frame.inventory_hash.iloc[0]:
        raise TalentAnalysisError(f"{path}: collector/row inventory identity differs")
    smoke = frame.smoke_enabled
    if smoke.dtype == bool:
        smoke_rows = smoke
    else:
        normalized = smoke.astype(str).str.strip().str.lower()
        if not normalized.isin({"false", "true", "0", "1"}).all():
            raise TalentAnalysisError(f"{path}: malformed smoke_enabled values")
        smoke_rows = normalized.isin({"true", "1"})
    if smoke_rows.any():
        raise TalentAnalysisError(f"{path}: smoke rows cannot enter production analysis")
    return frame.sort_values(["dataset", "seed", "method"]).reset_index(drop=True)


def dataset_summary(main: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "coverage",
        "mean_width",
        "mean_width_scaled",
        "two_sided_pinball_loss",
        "interval_score",
        "rmse",
    ]
    records = []
    for (dataset, method), group in main.groupby(["dataset", "method"], sort=True):
        if set(group.seed) != set(SEEDS):
            raise TalentAnalysisError(f"{dataset}/{method}: incomplete seeds")
        record = {"dataset": dataset, "method": method, "n_seeds": len(group)}
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_std"] = float(values.std(ddof=0))
        records.append(record)
    result = pd.DataFrame(records)
    reference = result[result.method.eq(REFERENCE)].set_index("dataset")
    for metric in ("mean_width", "mean_width_scaled", "two_sided_pinball_loss", "interval_score", "rmse"):
        denominator = result.dataset.map(reference[f"{metric}_mean"])
        denominator = denominator.to_numpy(dtype=float)
        if not np.isfinite(denominator).all() or (denominator <= 0).any():
            raise TalentAnalysisError(f"PCS-UQ has nonpositive {metric} denominator")
        result[f"{metric}_ratio_to_pcs"] = result[f"{metric}_mean"] / denominator
    result["abs_coverage_error"] = (result.coverage_mean - TARGET_COVERAGE).abs()
    return result.sort_values(["dataset", "method"]).reset_index(drop=True)


def method_summary(by_dataset: pd.DataFrame) -> pd.DataFrame:
    records = []
    for method, group in by_dataset.groupby("method", sort=True):
        records.append(
            {
                "method": method,
                "datasets": group.dataset.nunique(),
                "macro_coverage": group.coverage_mean.mean(),
                "macro_abs_coverage_error": group.abs_coverage_error.mean(),
                "macro_mean_width_scaled": group.mean_width_scaled_mean.mean(),
                "mean_dataset_width_ratio_to_pcs": group.mean_width_scaled_ratio_to_pcs.mean(),
                "median_dataset_width_ratio_to_pcs": group.mean_width_scaled_ratio_to_pcs.median(),
                "narrower_dataset_count": int((group.mean_width_scaled_ratio_to_pcs < 1).sum()),
                "mean_dataset_interval_score_ratio_to_pcs": group.interval_score_ratio_to_pcs.mean(),
                "interval_score_better_dataset_count": int((group.interval_score_ratio_to_pcs < 1).sum()),
                "mean_dataset_pinball_ratio_to_pcs": group.two_sided_pinball_loss_ratio_to_pcs.mean(),
                "pinball_better_dataset_count": int((group.two_sided_pinball_loss_ratio_to_pcs < 1).sum()),
            }
        )
    return pd.DataFrame(records).sort_values("method").reset_index(drop=True)


def paired_method_differences(main: pd.DataFrame) -> pd.DataFrame:
    """Return paired job-level deltas and ratios against PCS-UQ."""
    metrics = [
        "coverage",
        "mean_width",
        "mean_width_scaled",
        "two_sided_pinball_loss",
        "interval_score",
        "rmse",
    ]
    reference = main[main.method.eq(REFERENCE)].set_index(["dataset", "seed"])
    records = []
    for _, row in main.iterrows():
        dataset = str(row["dataset"])
        seed = int(row["seed"])
        method = str(row["method"])
        base = reference.loc[(dataset, seed)]
        record = {"dataset": dataset, "seed": seed, "method": method}
        for metric in metrics:
            value = float(row[metric])
            denominator = float(base[metric])
            record[f"{metric}_minus_pcs"] = value - denominator
            record[f"{metric}_ratio_to_pcs"] = (
                np.nan if denominator == 0 else value / denominator
            )
        records.append(record)
    return pd.DataFrame(records).sort_values(["dataset", "seed", "method"]).reset_index(drop=True)


def sensitivity_summary(main: pd.DataFrame, sensitivity: pd.DataFrame) -> pd.DataFrame:
    metrics = ["coverage", "mean_width_scaled", "two_sided_pinball_loss", "interval_score", "rmse"]
    main777 = main[main.seed.eq(777)].set_index(["dataset", "method"])
    official = sensitivity.set_index(["dataset", "method"])
    if not main777.index.equals(official.index):
        raise TalentAnalysisError("main seed-777 and official sensitivity keys differ")
    records = []
    for key in main777.index:
        record = {"dataset": key[0], "method": key[1], "seed": 777}
        for metric in metrics:
            left = float(main777.loc[key, metric])
            right = float(official.loc[key, metric])
            record[f"main_{metric}"] = left
            record[f"official_{metric}"] = right
            record[f"official_minus_main_{metric}"] = right - left
            record[f"official_to_main_{metric}_ratio"] = np.nan if left == 0 else right / left
        records.append(record)
    return pd.DataFrame(records).sort_values(["dataset", "method"]).reset_index(drop=True)


def draw_width_ratios(by_dataset: pd.DataFrame, output: Path) -> None:
    methods = [method for method in METHODS if method != REFERENCE]
    data = [
        by_dataset.loc[by_dataset.method.eq(method), "mean_width_scaled_ratio_to_pcs"].to_numpy()
        for method in methods
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    positions = np.arange(len(methods))
    ax.boxplot(data, positions=positions, showfliers=False, widths=0.55)
    for position, values in zip(positions, data, strict=True):
        offsets = np.linspace(-0.16, 0.16, len(values))
        ax.scatter(position + offsets, values, s=8, alpha=0.32, color="#172121", linewidth=0)
    ax.axhline(1, color="#b4442f", linestyle="--", linewidth=1.2)
    ax.set_xticks(positions, [name.replace("_", "\n") for name in methods], fontsize=8)
    ax.set_ylabel("Dataset mean-width ratio to PCS-UQ")
    ax.set_title("TALENT-100: exactly paired repeated-split jobs")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def draw_coverage_width(by_dataset: pd.DataFrame, output: Path) -> None:
    """Plot dataset-level coverage against normalized width for every method."""
    colors = [plt.get_cmap("tab10")(index) for index in range(len(METHODS))]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for color, method in zip(colors, METHODS, strict=False):
        group = by_dataset[by_dataset.method.eq(method)]
        ax.scatter(
            group.mean_width_scaled_mean,
            group.coverage_mean,
            label=method,
            s=20,
            alpha=0.55,
            linewidth=0,
            color=color,
        )
    ax.axhline(TARGET_COVERAGE, color="#b4442f", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Dataset mean normalized width")
    ax.set_ylabel("Dataset mean coverage")
    ax.set_title("TALENT-100 coverage-width tradeoff")
    ax.grid(linestyle="--", alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-rows", type=Path, required=True)
    parser.add_argument("--main-collector-report", type=Path, required=True)
    parser.add_argument("--sensitivity-rows", type=Path, required=True)
    parser.add_argument("--sensitivity-collector-report", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--coverage-width-figure", type=Path)
    args = parser.parse_args()

    inventory, datasets = load_inventory(args.inventory)
    main_report = load_collector_report(
        args.main_collector_report, sensitivity=False, rows_path=args.main_rows
    )
    sensitivity_report = load_collector_report(
        args.sensitivity_collector_report,
        sensitivity=True,
        rows_path=args.sensitivity_rows,
    )
    main_rows = load_complete_rows(
        args.main_rows,
        datasets=datasets,
        sensitivity=False,
        collector_report=main_report,
    )
    sensitivity_rows = load_complete_rows(
        args.sensitivity_rows,
        datasets=datasets,
        sensitivity=True,
        collector_report=sensitivity_report,
    )
    by_dataset = dataset_summary(main_rows)
    by_method = method_summary(by_dataset)
    paired = paired_method_differences(main_rows)
    sensitivity = sensitivity_summary(main_rows, sensitivity_rows)

    if args.output_dir.exists():
        raise TalentAnalysisError(f"refusing to replace existing complete output: {args.output_dir}")
    staging_dir = args.output_dir.with_name(f".{args.output_dir.name}.staging")
    if staging_dir.exists():
        raise TalentAnalysisError(f"stale analysis staging directory: {staging_dir}")
    staging_dir.mkdir(parents=True)
    width_figure = staging_dir / "talent100_width_ratios.png"
    coverage_width_figure = staging_dir / "talent100_coverage_width.png"
    outputs = {
        "dataset_method_summary.csv": by_dataset,
        "method_summary.csv": by_method,
        "paired_job_differences.csv": paired,
        "official_sensitivity_vs_main_seed777.csv": sensitivity,
    }
    for name, frame in outputs.items():
        frame.to_csv(staging_dir / name, index=False)
    draw_width_ratios(by_dataset, width_figure)
    draw_coverage_width(by_dataset, coverage_width_figure)
    manifest = {
        "schema": "talent100_complete_analysis_v1",
        "status": "complete",
        "datasets": 100,
        "main_jobs": 1000,
        "main_method_rows": 7000,
        "official_sensitivity_jobs": 100,
        "official_sensitivity_method_rows": 700,
        "methods": list(METHODS),
        "seeds": list(SEEDS),
        "inventory_hash": inventory["inventory_hash"],
        "inputs": {
            "main_rows": {"path": str(args.main_rows), "sha256": sha256(args.main_rows)},
            "main_collector_report": {
                "path": str(args.main_collector_report),
                "sha256": sha256(args.main_collector_report),
            },
            "sensitivity_rows": {"path": str(args.sensitivity_rows), "sha256": sha256(args.sensitivity_rows)},
            "sensitivity_collector_report": {
                "path": str(args.sensitivity_collector_report),
                "sha256": sha256(args.sensitivity_collector_report),
            },
            "inventory": {"path": str(args.inventory), "sha256": sha256(args.inventory)},
        },
        "outputs": {
            name: {
                "path": str(args.output_dir / name),
                "sha256": sha256(staging_dir / name),
                "rows": len(frame),
            }
            for name, frame in outputs.items()
        },
        "figures": {
            "width_ratios": {"path": str(args.figure), "sha256": sha256(width_figure)},
            "coverage_width": {
                "path": str(
                    args.coverage_width_figure
                    or args.figure.with_name("talent100_coverage_width.png")
                ),
                "sha256": sha256(coverage_width_figure),
            },
        },
        "estimands": {
            "dataset": "arithmetic mean over seeds 777-786; population SD ddof=0",
            "method": "macro arithmetic mean over exactly 100 dataset-level means",
            "sensitivity": "official split minus/ratio to the same dataset/method at repeated-split seed 777",
        },
    }
    (staging_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    staging_dir.replace(args.output_dir)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "talent100_width_ratios.png").replace(args.figure)
    final_coverage_figure = args.coverage_width_figure or args.figure.with_name(
        "talent100_coverage_width.png"
    )
    final_coverage_figure.parent.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "talent100_coverage_width.png").replace(final_coverage_figure)
    print("TALENT100_ANALYSIS_OK datasets=100 main_jobs=1000 sensitivity_jobs=100")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
