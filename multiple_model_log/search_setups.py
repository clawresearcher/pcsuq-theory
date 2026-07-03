"""Search for clean DGPs where two PCS models shorten average intervals.

This is an exploratory companion to log_mean_experiment.py. It keeps the same
linear/quadratic/two-model PCS comparison, but sweeps a small collection of
simple one-dimensional mean functions and supports.
"""

# ruff: noqa: E402

import argparse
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

from log_mean_experiment import (  # noqa: E402
    METHOD_ORDER,
    fit_pcs,
    interval_metrics,
)


def _mean_fn(name):
    if name == "log":
        return np.log
    if name == "sqrt":
        return np.sqrt
    if name == "saturating":
        return lambda x: 2.0 * (1.0 - np.exp(-x))
    if name == "softplus":
        return lambda x: np.log1p(np.exp(2.0 * (x - 2.0)))
    if name == "sinusoid":
        return lambda x: np.sin(1.4 * x)
    if name == "cubic":
        return lambda x: 0.2 * (x - 2.0) ** 3 + 0.6 * x
    if name == "log_plus_linear":
        return lambda x: np.log(x) + 0.2 * x
    raise ValueError(name)


def make_dgp(n, seed, mean_name, x_min, x_max, noise_sd):
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_min, x_max, n)
    y = _mean_fn(mean_name)(x) + noise_sd * rng.standard_normal(n)
    return x.reshape(-1, 1), y


def metrics_for_setup(setup):
    args = SimpleNamespace(
        alpha=setup["alpha"],
        n_boot=setup["n_boot"],
        match_total_models=False,
        methods=METHOD_ORDER,
    )
    rows = []
    n_train = setup["n_train"]
    n_calib = setup["n_calib"]
    n = n_train + n_calib

    for rep in range(setup["n_reps"]):
        seed = setup["seed"] + rep
        X, y = make_dgp(
            n,
            seed,
            setup["mean"],
            setup["x_min"],
            setup["x_max"],
            setup["noise_sd"],
        )
        X_train, y_train = X[:n_train], y[:n_train]
        X_calib, y_calib = X[n_train:], y[n_train:]
        X_test, y_test = make_dgp(
            setup["n_test"],
            seed + 1_000_000,
            setup["mean"],
            setup["x_min"],
            setup["x_max"],
            setup["noise_sd"],
        )
        true = _mean_fn(setup["mean"])(X_test[:, 0])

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
            # interval_metrics uses log(x) for center RMSE in the main script;
            # replace it here with the correct mean for the swept DGP.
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


def score_summary(df):
    summary = (
        df.groupby(
            [
                "mean",
                "x_min",
                "x_max",
                "noise_sd",
                "n_train",
                "n_calib",
                "method",
                "metric",
            ],
            as_index=False,
        )["value"]
        .mean()
        .pivot_table(
            index=[
                "mean",
                "x_min",
                "x_max",
                "noise_sd",
                "n_train",
                "n_calib",
                "method",
            ],
            columns="metric",
            values="value",
        )
        .reset_index()
    )
    wide = summary.pivot_table(
        index=["mean", "x_min", "x_max", "noise_sd", "n_train", "n_calib"],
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
    parser = argparse.ArgumentParser(description="Screen PCS two-model setups")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    args = parser.parse_args()

    os.makedirs(os.path.join(SCRIPT_DIR, "search_results"), exist_ok=True)
    if args.mode == "quick":
        means = ["log", "sqrt", "saturating", "softplus", "sinusoid", "cubic"]
        supports = [(0.2, 4.0), (0.2, 6.0), (1.0, 6.0)]
        noise_sds = [0.1, 0.25]
        n_pairs = [(100, 100)]
        n_reps = 8
        n_boot = 20
        n_test = 500
    else:
        means = [
            "log",
            "sqrt",
            "saturating",
            "softplus",
            "sinusoid",
            "cubic",
            "log_plus_linear",
        ]
        supports = [(0.2, 4.0), (0.5, 4.0), (0.2, 6.0), (1.0, 6.0)]
        noise_sds = [0.1, 0.25, 0.5]
        n_pairs = [(50, 50), (100, 100)]
        n_reps = 12
        n_boot = 30
        n_test = 1000

    rows = []
    setups = []
    for mean, (x_min, x_max), noise_sd, (n_train, n_calib) in itertools.product(
        means,
        supports,
        noise_sds,
        n_pairs,
    ):
        setups.append({
            "mean": mean,
            "x_min": x_min,
            "x_max": x_max,
            "noise_sd": noise_sd,
            "n_train": n_train,
            "n_calib": n_calib,
            "n_reps": n_reps,
            "n_test": n_test,
            "n_boot": n_boot,
            "alpha": 0.1,
            "seed": 10_000,
        })

    for i, setup in enumerate(setups, 1):
        rows.extend(metrics_for_setup(setup))
        print(f"[{i}/{len(setups)}] {setup}", flush=True)

    df = pd.DataFrame(rows)
    raw_path = os.path.join(SCRIPT_DIR, "search_results", "raw.csv")
    summary_path = os.path.join(SCRIPT_DIR, "search_results", "summary.csv")
    df.to_csv(raw_path, index=False)
    summary = score_summary(df)
    summary.to_csv(summary_path, index=False)

    cols = [
        "mean",
        "x_min",
        "x_max",
        "noise_sd",
        "n_train",
        "n_calib",
        "avg_length_linear",
        "avg_length_quadratic",
        "avg_length_linear_quadratic",
        "coverage_linear",
        "coverage_quadratic",
        "coverage_linear_quadratic",
        "two_vs_best_single",
        "two_beats_both",
    ]
    print(summary[cols].head(20).to_string(index=False))
    print(f"\nSaved {raw_path}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
