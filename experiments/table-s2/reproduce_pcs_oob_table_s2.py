#!/usr/bin/env python3
"""Reproduce the original PCS-OOB columns of Table S2."""

from __future__ import annotations

import argparse
import copy
from collections import OrderedDict
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

DATASETS = (
    "data_naval_propulsion", "data_energy_efficiency", "data_computer",
    "data_miami_housing", "data_diamond", "data_insurance", "data_elevator",
    "data_airfoil", "data_powerplant", "data_concrete", "data_debutanizer",
    "data_superconductor", "data_parkinsons", "data_ca_housing", "data_kin8nm",
    "data_qsar", "data_protein_structure",
)
SEEDS = tuple(range(777, 787))


def model_pool(n_jobs):
    return OrderedDict(
        OLS=LinearRegression(n_jobs=n_jobs),
        Ridge=RidgeCV(),
        Lasso=LassoCV(cv=3, n_jobs=n_jobs),
        ElasticNet=ElasticNetCV(cv=3, n_jobs=n_jobs),
        RandomForest=RandomForestRegressor(
            min_samples_leaf=5, max_features=0.33, n_estimators=100,
            random_state=42, n_jobs=n_jobs,
        ),
        ExtraTrees=ExtraTreesRegressor(
            min_samples_leaf=5, max_features=0.33, n_estimators=100,
            random_state=42, n_jobs=n_jobs,
        ),
        AdaBoost=AdaBoostRegressor(random_state=42),
        XGBoost=XGBRegressor(random_state=42, n_jobs=n_jobs, verbosity=0),
        MLP=MLPRegressor(random_state=42, hidden_layer_sizes=(64,)),
    )


def load_dataset(data_root, dataset):
    directory = Path(data_root) / dataset
    X = pd.read_csv(directory / "X.csv").to_numpy(dtype=float)
    y = np.loadtxt(directory / "y.csv", dtype=float).ravel()
    if len(X) != len(y):
        raise ValueError(f"{dataset}: X/y row mismatch")
    return X, y


def metrics(y, intervals):
    widths = intervals[:, 1] - intervals[:, 0]
    response_range = float(np.ptp(y))
    return {
        "coverage": float(np.mean((intervals[:, 0] <= y) & (y <= intervals[:, 1]))),
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
        "mean_width_scaled": float(np.mean(widths) / response_range),
        "median_width_scaled": float(np.median(widths) / response_range),
        "test_y_range": response_range,
    }


def run_one(PCS_OOB, models, X, y, dataset, seed, args):
    train_ids, test_ids = train_test_split(
        np.arange(len(y)), train_size=0.8, random_state=seed, shuffle=True
    )
    uncapped = len(train_ids)
    train_ids = train_ids[: args.max_samples]
    np.random.seed(seed)
    method = PCS_OOB(
        models=copy.deepcopy(models),
        num_bootstraps=args.n_boot,
        alpha=args.alpha,
        seed=seed,
        top_k=args.top_k,
        val_size=args.val_size,
        load_models=False,
        calibration_method="multiplicative",
    )
    started = time.perf_counter()
    method.fit(X[train_ids], y[train_ids])
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    intervals = method.predict(X[test_ids])
    row = {
        "dataset": dataset,
        "seed": seed,
        "alpha": args.alpha,
        "n_boot": args.n_boot,
        "protocol": "table_s2_external_80_20_cap_after_split",
        "n_total": len(y),
        "n_train_uncapped": uncapped,
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "max_samples": args.max_samples,
        "implementation": "original_PCS_UQ.PCS_OOB",
        "selected_models": ",".join(method.top_k_models.keys()),
        "gamma": float(method.gamma),
        "fit_seconds": fit_seconds,
        "prediction_seconds": time.perf_counter() - started,
        "status": "ok",
        "error": "",
    }
    return {**row, **metrics(y[test_ids], intervals)}


def summarize(rows):
    return (
        rows.groupby(["dataset", "implementation", "n_boot"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            coverage_mean=("coverage", "mean"),
            coverage_std=("coverage", "std"),
            mean_width_scaled_mean=("mean_width_scaled", "mean"),
            mean_width_scaled_std=("mean_width_scaled", "std"),
            mean_width_mean=("mean_width", "mean"),
            gamma_mean=("gamma", "mean"),
        )
    )


def main(argv=None):
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--val-size", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--pcs-uq-root", type=Path, default=Path("/root/repos/PCS_UQ"))
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/root/repos/PCS_UQ/experiments/data/regression"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo_root / "experiments/table-s2/results/final/pcs_oob_table_s2_reproduction.csv",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.pcs_uq_root))
    from src.PCS.regression.pcs_oob import PCS_OOB

    rows = pd.read_csv(args.out) if args.resume and args.out.is_file() else pd.DataFrame()
    complete = set(zip(rows.get("dataset", []), rows.get("seed", [])))
    new_rows = []
    models = model_pool(args.n_jobs)
    for dataset in args.datasets:
        X, y = load_dataset(args.data_root, dataset)
        for seed in args.seeds:
            if (dataset, seed) in complete:
                print(f"SKIP dataset={dataset} seed={seed}", flush=True)
                continue
            print(f"RUN dataset={dataset} seed={seed} B={args.n_boot}", flush=True)
            try:
                new_rows.append(run_one(PCS_OOB, models, X, y, dataset, seed, args))
            except Exception as exc:  # preserve a failed row and continue
                new_rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "n_boot": args.n_boot,
                        "implementation": "original_PCS_UQ.PCS_OOB",
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    rows = pd.concat([rows, pd.DataFrame(new_rows)], ignore_index=True)
    rows = rows.drop_duplicates(["dataset", "seed"], keep="last").sort_values(
        ["dataset", "seed"]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)
    ok = rows.loc[rows["status"].eq("ok")]
    summary = summarize(ok) if not ok.empty else pd.DataFrame()
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.csv"), index=False)
    print(f"wrote rows={len(rows)} ok={len(ok)} to {args.out}")
    return 0 if len(ok) == len(args.datasets) * len(args.seeds) else 1


if __name__ == "__main__":
    raise SystemExit(main())
