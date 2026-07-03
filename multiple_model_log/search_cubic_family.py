"""Targeted search around smooth cubic mean functions.

The goal is to find a simple DGP where PCS with linear and quadratic base
models gives shorter in-distribution intervals than either base model alone.
"""

# ruff: noqa: E402

import itertools
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from log_mean_experiment import METHOD_ORDER, fit_pcs, interval_metrics  # noqa: E402


def mean_fn(x, a, b, center):
    return a * (x - center) ** 3 + b * x


def make_dgp(n, seed, a, b, center, x_min, x_max, noise_sd):
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_min, x_max, n)
    y = mean_fn(x, a, b, center) + noise_sd * rng.standard_normal(n)
    return x.reshape(-1, 1), y


def run_setup(setup):
    args = SimpleNamespace(
        alpha=setup["alpha"],
        n_boot=setup["n_boot"],
        match_total_models=False,
        methods=METHOD_ORDER,
    )
    rows = []
    n = setup["n_train"] + setup["n_calib"]
    for rep in range(setup["n_reps"]):
        seed = setup["seed"] + rep
        X, y = make_dgp(
            n,
            seed,
            setup["a"],
            setup["b"],
            setup["center"],
            setup["x_min"],
            setup["x_max"],
            setup["noise_sd"],
        )
        X_train = X[: setup["n_train"]]
        y_train = y[: setup["n_train"]]
        X_calib = X[setup["n_train"] :]
        y_calib = y[setup["n_train"] :]
        X_test, y_test = make_dgp(
            setup["n_test"],
            seed + 1_000_000,
            setup["a"],
            setup["b"],
            setup["center"],
            setup["x_min"],
            setup["x_max"],
            setup["noise_sd"],
        )
        true = mean_fn(X_test[:, 0], setup["a"], setup["b"], setup["center"])

        for method in METHOD_ORDER:
            pcs, n_boot, total_models = fit_pcs(
                method,
                X_train,
                y_train,
                X_calib,
                y_calib,
                args,
                seed=seed,
            )
            intervals, mid = pcs.predict(X_test, return_mid=True)
            metrics = interval_metrics(intervals, mid, X_test, y_test, setup["alpha"])
            metrics["center_rmse"] = np.sqrt(np.mean((mid - true) ** 2))
            for metric, value in metrics.items():
                rows.append({
                    **setup,
                    "rep": rep,
                    "method": method,
                    "n_boot_per_model": n_boot,
                    "total_models": total_models,
                    "gamma": pcs.gamma,
                    "metric": metric,
                    "value": value,
                })
    return rows


def summarize(df):
    summary = (
        df.groupby(["a", "b", "center", "noise_sd", "method", "metric"], as_index=False)[
            "value"
        ]
        .mean()
        .pivot_table(
            index=["a", "b", "center", "noise_sd", "method"],
            columns="metric",
            values="value",
        )
        .reset_index()
    )
    wide = summary.pivot_table(
        index=["a", "b", "center", "noise_sd"],
        columns="method",
        values=["avg_length", "coverage", "interval_score", "center_rmse"],
    )
    wide.columns = [f"{metric}_{method}" for metric, method in wide.columns]
    wide = wide.reset_index()
    wide["best_single_length"] = wide[
        ["avg_length_linear", "avg_length_quadratic"]
    ].min(axis=1)
    wide["two_vs_best_single"] = (
        wide["avg_length_linear_quadratic"] / wide["best_single_length"]
    )
    wide["two_beats_both"] = (
        wide["avg_length_linear_quadratic"] < wide["avg_length_linear"]
    ) & (
        wide["avg_length_linear_quadratic"] < wide["avg_length_quadratic"]
    )
    return wide.sort_values("two_vs_best_single")


def main():
    out_dir = os.path.join(SCRIPT_DIR, "search_results")
    os.makedirs(out_dir, exist_ok=True)

    setups = []
    for a, b, noise_sd in itertools.product(
        [0.1, 0.15, 0.2, 0.25, 0.3, 0.4],
        [0.3, 0.45, 0.6, 0.75, 0.9],
        [0.15, 0.25, 0.4],
    ):
        setups.append({
            "a": a,
            "b": b,
            "center": 2.0,
            "noise_sd": noise_sd,
            "x_min": 0.2,
            "x_max": 4.0,
            "n_train": 100,
            "n_calib": 100,
            "n_reps": 12,
            "n_test": 1000,
            "n_boot": 30,
            "alpha": 0.1,
            "seed": 20_000,
        })

    rows = []
    for i, setup in enumerate(setups, 1):
        rows.extend(run_setup(setup))
        print(f"[{i}/{len(setups)}] {setup}", flush=True)

    df = pd.DataFrame(rows)
    raw_path = os.path.join(out_dir, "cubic_family_raw.csv")
    summary_path = os.path.join(out_dir, "cubic_family_summary.csv")
    df.to_csv(raw_path, index=False)
    summary = summarize(df)
    summary.to_csv(summary_path, index=False)

    cols = [
        "a",
        "b",
        "noise_sd",
        "avg_length_linear",
        "avg_length_quadratic",
        "avg_length_linear_quadratic",
        "coverage_linear",
        "coverage_quadratic",
        "coverage_linear_quadratic",
        "interval_score_linear",
        "interval_score_quadratic",
        "interval_score_linear_quadratic",
        "two_vs_best_single",
        "two_beats_both",
    ]
    print(summary[cols].head(25).to_string(index=False))
    print(f"\nSaved {raw_path}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
