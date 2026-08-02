#!/usr/bin/env python3
"""Summarize PCS-UQ Table S2 B=1000 reproduction artifacts for science reporting."""
from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

BASE = Path("experiments/table-s2")
JOBS = Path("/root/pcsuq-artifacts/table-s2/b1000-jobs")
RESULTS = BASE / "results/final"
RAW_OUT = RESULTS / "pcs_oob_table_s2_all17_seeds777_786_b1000_original.csv"
SUMMARY_OUT = RESULTS / "pcs_oob_table_s2_all17_seeds777_786_b1000_original_summary.csv"
SCIENCE_CSV = RESULTS / "b1000_results_science_summary.csv"
SCIENCE_MD = BASE / "reports/b1000_results_science_summary.md"
FAILURES_CSV = RESULTS / "b1000_failures.csv"

TARGETS = {
    "data_naval_propulsion": ("Naval", 0.905, 0.001),
    "data_energy_efficiency": ("Energy", 0.920, 0.030),
    "data_computer": ("Computer", 0.902, 0.066),
    "data_miami_housing": ("Miami", 0.903, 0.072),
    "data_diamond": ("Diamond", 0.902, 0.081),
    "data_insurance": ("Insurance", 0.910, 0.173),
    "data_elevator": ("Elevator", 0.904, 0.118),
    "data_airfoil": ("Airfoil", 0.917, 0.133),
    "data_powerplant": ("Powerplant", 0.902, 0.129),
    "data_concrete": ("Concrete", 0.918, 0.171),
    "data_debutanizer": ("Debutanizer", 0.906, 0.187),
    "data_superconductor": ("Superconductor", 0.903, 0.167),
    "data_parkinsons": ("Parkinsons", 0.905, 0.201),
    "data_ca_housing": ("CA", 0.904, 0.248),
    "data_kin8nm": ("Kin8nm", 0.905, 0.256),
    "data_qsar": ("QSAR", 0.903, 0.302),
    "data_protein_structure": ("Protein", 0.902, 0.491),
}
DATASET_ORDER = list(TARGETS)


def _read_jobs() -> pd.DataFrame:
    rows = []
    pat = re.compile(r"(.+)_seed(\d+)_b1000_original\.csv$")
    for path in sorted(JOBS.glob("*_seed*_b1000_original.csv")):
        m = pat.match(path.name)
        if not m:
            continue
        dataset, seed = m.group(1), int(m.group(2))
        try:
            df = pd.read_csv(path)
        except Exception as exc:  # noqa: BLE001 - report artifact corruption
            rows.append({"dataset": dataset, "seed": seed, "status": "read_error", "error": repr(exc)})
            continue
        if df.empty:
            rows.append({"dataset": dataset, "seed": seed, "status": "empty", "error": "empty csv"})
            continue
        row = df.iloc[0].to_dict()
        row.setdefault("dataset", dataset)
        row.setdefault("seed", seed)
        row["dataset"] = dataset
        row["seed"] = seed
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["dataset", "seed", "status"])
    out = pd.DataFrame(rows).drop_duplicates(subset=["dataset", "seed"], keep="last")
    return out.sort_values(["dataset", "seed"])


def _fmt(x, digits=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    return f"{float(x):.{digits}f}"


def main() -> int:
    raw = _read_jobs()
    RESULTS.mkdir(parents=True, exist_ok=True)
    SCIENCE_MD.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(RAW_OUT, index=False)

    ok = raw[raw.get("status", pd.Series(dtype=object)).eq("ok")].copy()
    if not ok.empty:
        summary = (
            ok.groupby(["dataset", "implementation", "n_boot"], dropna=False)
            .agg(
                seeds=("seed", "nunique"),
                selected_models=("selected_models", lambda v: ",".join(sorted(set(map(str, v))))),
                coverage_mean=("coverage", "mean"),
                coverage_std=("coverage", "std"),
                mean_width_scaled_mean=("mean_width_scaled", "mean"),
                mean_width_scaled_std=("mean_width_scaled", "std"),
                mean_width_mean=("mean_width", "mean"),
                gamma_mean=("gamma", "mean"),
                fit_seconds_mean=("fit_seconds", "mean"),
                prediction_seconds_mean=("prediction_seconds", "mean"),
            )
            .reset_index()
        )
    else:
        summary = pd.DataFrame()
    summary.to_csv(SUMMARY_OUT, index=False)

    failures = raw[~raw.get("status", pd.Series(dtype=object)).eq("ok")].copy()
    failures.to_csv(FAILURES_CSV, index=False)

    science_rows = []
    for dataset in DATASET_ORDER:
        label, target_cov, target_width = TARGETS[dataset]
        sub = raw[raw["dataset"].eq(dataset)]
        ok_sub = sub[sub["status"].eq("ok")]
        failed_sub = sub[~sub["status"].eq("ok")]
        row = {
            "dataset": dataset,
            "label": label,
            "ok_seeds": int(ok_sub["seed"].nunique()) if not ok_sub.empty else 0,
            "failed_or_missing_seeds": 10 - int(ok_sub["seed"].nunique()) if not ok_sub.empty else 10,
            "failed_rows_present": int(len(failed_sub)),
            "target_coverage": target_cov,
            "target_scaled_width": target_width,
            "coverage_mean": float(ok_sub["coverage"].mean()) if not ok_sub.empty else float("nan"),
            "coverage_std": float(ok_sub["coverage"].std()) if len(ok_sub) > 1 else float("nan"),
            "coverage_delta": float(ok_sub["coverage"].mean() - target_cov) if not ok_sub.empty else float("nan"),
            "scaled_width_mean": float(ok_sub["mean_width_scaled"].mean()) if not ok_sub.empty else float("nan"),
            "scaled_width_std": float(ok_sub["mean_width_scaled"].std()) if len(ok_sub) > 1 else float("nan"),
            "scaled_width_delta": float(ok_sub["mean_width_scaled"].mean() - target_width) if not ok_sub.empty else float("nan"),
            "gamma_mean": float(ok_sub["gamma"].mean()) if not ok_sub.empty else float("nan"),
            "selected_models": ",".join(sorted(set(map(str, ok_sub["selected_models"])))) if not ok_sub.empty and "selected_models" in ok_sub else "",
        }
        science_rows.append(row)
    science = pd.DataFrame(science_rows)
    science.to_csv(SCIENCE_CSV, index=False)

    complete = int(science["ok_seeds"].sum())
    failed_rows = int(len(failures))
    represented = int((science["ok_seeds"] > 0).sum())
    complete_datasets = int((science["ok_seeds"] == 10).sum())
    mean_abs_cov_delta = float(science.loc[science["ok_seeds"] > 0, "coverage_delta"].abs().mean())
    mean_abs_width_delta = float(science.loc[science["ok_seeds"] > 0, "scaled_width_delta"].abs().mean())

    lines = [
        "# PCS-OOB Table S2 B=1000 science summary",
        "",
        f"- OK dataset-seed jobs: {complete}/170",
        f"- Failed/non-ok rows present: {failed_rows}",
        f"- Datasets represented by at least one OK seed: {represented}/17",
        f"- Datasets with all 10 OK seeds: {complete_datasets}/17",
        f"- Mean absolute coverage delta over represented datasets: {_fmt(mean_abs_cov_delta)}",
        f"- Mean absolute scaled-width delta over represented datasets: {_fmt(mean_abs_width_delta)}",
        "",
        "Table S2 target values are the published PCS columns from the PCS-UQ appendix; width is scaled mean width.",
        "",
        "| dataset | ok seeds | failed/missing | target cov | reproduced cov | Δ cov | target width | reproduced width | Δ width | gamma | selected model(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in science.iterrows():
        lines.append(
            "| {label} | {ok} | {miss} | {tc:.3f} | {cov} | {dc} | {tw:.3f} | {wid} | {dw} | {gamma} | {models} |".format(
                label=r["label"],
                ok=int(r["ok_seeds"]),
                miss=int(r["failed_or_missing_seeds"]),
                tc=float(r["target_coverage"]),
                cov=_fmt(r["coverage_mean"]),
                dc=_fmt(r["coverage_delta"], 4),
                tw=float(r["target_scaled_width"]),
                wid=_fmt(r["scaled_width_mean"]),
                dw=_fmt(r["scaled_width_delta"], 4),
                gamma=_fmt(r["gamma_mean"], 3),
                models=str(r["selected_models"]),
            )
        )
    if not failures.empty:
        lines.extend(["", "## Non-OK rows", "", "| dataset | seed | status | error |", "|---|---:|---|---|"])
        for _, r in failures.iterrows():
            err = str(r.get("error", "")).replace("|", "\\|").replace("\n", " ")[:240]
            lines.append(f"| {r.get('dataset','')} | {int(r.get('seed', -1))} | {r.get('status','')} | {err} |")
    SCIENCE_MD.write_text("\n".join(lines) + "\n")

    print(SCIENCE_MD)
    print(SCIENCE_CSV)
    print(FAILURES_CSV)
    print(f"ok_jobs={complete}/170 failed_rows={failed_rows} complete_datasets={complete_datasets}/17")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
