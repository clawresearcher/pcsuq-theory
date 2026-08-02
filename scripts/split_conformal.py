#!/usr/bin/env python3
# ruff: noqa: E402
"""Run the fixed-XGBoost split-conformal baseline or allocation sensitivity."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

DATASETS = (
    "data_energy_efficiency", "data_concrete", "data_insurance", "data_airfoil",
    "data_debutanizer", "data_qsar", "data_parkinsons", "data_kin8nm",
    "data_computer", "data_powerplant", "data_naval_propulsion",
    "data_miami_housing", "data_elevator", "data_ca_housing",
    "data_superconductor", "data_protein_structure", "data_diamond",
)
SEEDS = tuple(range(777, 787))
ALPHA = 0.1
MAX_POOL = 5000


def _pinball(y, prediction, quantile):
    residual = y - prediction
    return np.where(
        residual >= 0, quantile * residual, (quantile - 1) * residual
    )


def run_job(task):
    data_root, dataset, seed, train_fraction = task
    started = time.perf_counter()
    directory = data_root / dataset
    X = pd.read_csv(directory / "X.csv").to_numpy(dtype=float)
    y = np.loadtxt(directory / "y.csv", dtype=float).ravel()
    pool_ids, test_ids = train_test_split(
        np.arange(len(y)), train_size=0.8, random_state=seed, shuffle=True
    )
    pool_ids = pool_ids[:MAX_POOL]
    train_ids, calibration_ids = train_test_split(
        pool_ids, train_size=train_fraction, random_state=seed, shuffle=True
    )
    model = XGBRegressor(random_state=42, n_jobs=1)
    model.fit(X[train_ids], y[train_ids])
    residuals = np.abs(y[calibration_ids] - model.predict(X[calibration_ids]))
    rank = math.ceil((len(residuals) + 1) * (1 - ALPHA))
    q = float(np.sort(residuals)[rank - 1])
    center = model.predict(X[test_ids])
    lower, upper = center - q, center + q
    y_test = y[test_ids]
    width = upper - lower
    response_range = float(np.ptp(y_test))
    lower_loss = _pinball(y_test, lower, ALPHA / 2)
    upper_loss = _pinball(y_test, upper, 1 - ALPHA / 2)
    return {
        "dataset": dataset,
        "seed": seed,
        "protocol": f"split_conformal_inner_train_{train_fraction:g}",
        "alpha": ALPHA,
        "inner_train_fraction": train_fraction,
        "n_total": len(y),
        "n_pool": len(pool_ids),
        "n_train": len(train_ids),
        "n_calib": len(calibration_ids),
        "n_test": len(test_ids),
        "max_samples": MAX_POOL,
        "model": "XGBoost",
        "model_random_state": 42,
        "coverage": float(np.mean((lower <= y_test) & (y_test <= upper))),
        "mean_width": float(np.mean(width)),
        "median_width": float(np.median(width)),
        "mean_width_scaled": float(np.mean(width) / response_range),
        "median_width_scaled": float(np.median(width) / response_range),
        "two_sided_pinball_loss": float(np.mean(lower_loss + upper_loss) / 2),
        "q": q,
        "response_range": response_range,
        "test_ids_sha256": hashlib.sha256(test_ids.tobytes()).hexdigest(),
        "job_seconds": time.perf_counter() - started,
        "status": "ok",
    }


def main(argv=None):
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inner-train-fraction", type=float, choices=(0.5, 0.75), required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=repo_root.parent / "PCS_UQ/experiments/data/regression",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args(argv)
    tasks = [
        (args.data_root, dataset, seed, args.inner_train_fraction)
        for dataset in args.datasets
        for seed in args.seeds
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_job, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f"DONE {row['dataset']} seed={row['seed']}", flush=True)
    raw = pd.DataFrame(rows).sort_values(["dataset", "seed"])
    if len(raw) != len(tasks) or raw.duplicated(["dataset", "seed"]).any():
        raise RuntimeError("split-conformal jobs are incomplete or duplicated")
    summary = raw.groupby("dataset", as_index=False).agg(
        seeds=("seed", "nunique"),
        coverage=("coverage", "mean"),
        mean_width=("mean_width", "mean"),
        mean_width_scaled=("mean_width_scaled", "mean"),
        two_sided_pinball_loss=("two_sided_pinball_loss", "mean"),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.output_dir / "raw.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "protocol": "outer 80/20, cap pool at 5000, fixed XGBoost, split conformal",
                "inner_train_fraction": args.inner_train_fraction,
                "datasets": list(args.datasets),
                "seeds": list(args.seeds),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(f"COMPLETE rows={len(raw)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
