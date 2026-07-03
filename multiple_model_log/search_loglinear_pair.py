"""Search for clean setups using non-nested linear and log-linear PCS models."""

# ruff: noqa: E402

import itertools
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from regression import PCS_Regression  # noqa: E402


METHODS = ["linear", "log_linear", "linear_log_linear"]
METHOD_LABELS = {
    "linear": "linear only",
    "log_linear": "log-linear only",
    "linear_log_linear": "linear and log-linear",
}


def make_linear_model():
    return LinearRegression(fit_intercept=True)


def make_log_linear_model():
    return Pipeline([
        ("log", FunctionTransformer(np.log, validate=False)),
        ("lr", LinearRegression(fit_intercept=True)),
    ])


def make_base_models(method):
    if method == "linear":
        return {"linear": make_linear_model()}
    if method == "log_linear":
        return {"log_linear": make_log_linear_model()}
    if method == "linear_log_linear":
        return {
            "linear": make_linear_model(),
            "log_linear": make_log_linear_model(),
        }
    raise ValueError(method)


def mean_fn(x, name, theta):
    if name == "linear_plus_log":
        return theta["linear"] * x + theta["log"] * np.log(x)
    if name == "sqrt":
        return theta["scale"] * np.sqrt(x)
    if name == "saturating":
        return theta["scale"] * (1.0 - np.exp(-theta["rate"] * x))
    if name == "michaelis":
        return theta["scale"] * x / (theta["half"] + x)
    if name == "softplus":
        return theta["scale"] * np.log1p(np.exp(theta["rate"] * (x - theta["center"])))
    raise ValueError(name)


def make_dgp(n, seed, setup):
    rng = np.random.default_rng(seed)
    x = rng.uniform(setup["x_min"], setup["x_max"], n)
    y = mean_fn(x, setup["mean"], setup["theta"]) + setup["noise_sd"] * rng.standard_normal(n)
    return x.reshape(-1, 1), y


def interval_metrics(intervals, mid, X_test, y_test, true):
    alpha = 0.1
    lower = intervals[:, 0]
    upper = intervals[:, 1]
    widths = upper - lower
    interval_score = (
        widths
        + (2 / alpha) * (lower - y_test) * (y_test < lower)
        + (2 / alpha) * (y_test - upper) * (y_test > upper)
    )
    return {
        "coverage": np.mean((y_test >= lower) & (y_test <= upper)),
        "avg_length": np.mean(widths),
        "interval_score": np.mean(interval_score),
        "center_rmse": np.sqrt(np.mean((mid - true) ** 2)),
    }


def run_setup(setup):
    rows = []
    n_train = setup["n_train"]
    n = n_train + setup["n_calib"]
    for rep in range(setup["n_reps"]):
        seed = setup["seed"] + rep
        X, y = make_dgp(n, seed, setup)
        X_train, y_train = X[:n_train], y[:n_train]
        X_calib, y_calib = X[n_train:], y[n_train:]
        X_test, y_test = make_dgp(setup["n_test"], seed + 1_000_000, setup)
        true = mean_fn(X_test[:, 0], setup["mean"], setup["theta"])

        for method in METHODS:
            base_models = make_base_models(method)
            pcs = PCS_Regression(
                base_models=base_models,
                n_boot=setup["n_boot"],
                alpha=0.1,
                seed=seed,
                calibration_method="multiplicative",
                center="median",
            )
            pcs.train(X_train, y_train)
            pcs.calibrate(X_calib, y_calib)
            intervals, mid = pcs.predict(X_test, return_mid=True)
            metrics = interval_metrics(intervals, mid, X_test, y_test, true)
            for metric, value in metrics.items():
                rows.append({
                    "mean": setup["mean"],
                    "theta": setup["theta_name"],
                    "x_min": setup["x_min"],
                    "x_max": setup["x_max"],
                    "noise_sd": setup["noise_sd"],
                    "rep": rep,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "gamma": pcs.gamma,
                    "total_models": setup["n_boot"] * len(base_models),
                    "metric": metric,
                    "value": value,
                })
    return rows


def summarize(df):
    summary = (
        df.groupby(["mean", "theta", "x_min", "x_max", "noise_sd", "method", "metric"], as_index=False)[
            "value"
        ]
        .mean()
        .pivot_table(
            index=["mean", "theta", "x_min", "x_max", "noise_sd", "method"],
            columns="metric",
            values="value",
        )
        .reset_index()
    )
    wide = summary.pivot_table(
        index=["mean", "theta", "x_min", "x_max", "noise_sd"],
        columns="method",
        values=["avg_length", "coverage", "interval_score", "center_rmse"],
    )
    wide.columns = [f"{metric}_{method}" for metric, method in wide.columns]
    wide = wide.reset_index()
    wide["best_single_length"] = wide[["avg_length_linear", "avg_length_log_linear"]].min(axis=1)
    wide["two_vs_best_single"] = (
        wide["avg_length_linear_log_linear"] / wide["best_single_length"]
    )
    wide["two_beats_both"] = (
        wide["avg_length_linear_log_linear"] < wide["avg_length_linear"]
    ) & (
        wide["avg_length_linear_log_linear"] < wide["avg_length_log_linear"]
    )
    return wide.sort_values("two_vs_best_single")


def candidate_thetas(high_signal=False):
    cases = []
    linear_grid = [0.25, 0.5, 0.75, 1.0]
    log_grid = [0.5, 1.0, 1.5]
    saturating_scales = [1.5, 2.0, 2.5]
    michaelis_scales = [1.5, 2.0, 2.5]
    if high_signal:
        linear_grid = [1.0, 1.5, 2.0, 3.0]
        log_grid = [1.5, 2.5, 3.5, 5.0]
        saturating_scales = [3.0, 5.0, 8.0]
        michaelis_scales = [3.0, 5.0, 8.0]

    for linear, log in itertools.product(linear_grid, log_grid):
        cases.append(("linear_plus_log", f"linear={linear},log={log}", {"linear": linear, "log": log}))
    for scale in [1.0, 1.5, 2.0]:
        cases.append(("sqrt", f"scale={scale}", {"scale": scale}))
    for scale, rate in itertools.product(saturating_scales, [0.4, 0.8, 1.2]):
        cases.append(("saturating", f"scale={scale},rate={rate}", {"scale": scale, "rate": rate}))
    for scale, half in itertools.product(michaelis_scales, [0.5, 1.0, 2.0]):
        cases.append(("michaelis", f"scale={scale},half={half}", {"scale": scale, "half": half}))
    cases.append(("softplus", "scale=1,rate=2,center=2", {"scale": 1.0, "rate": 2.0, "center": 2.0}))
    return cases


def main():
    parser = argparse.ArgumentParser(description="Screen linear/log-linear PCS pairs")
    parser.add_argument("--noise-sd", type=float, default=None)
    parser.add_argument("--high-signal", action="store_true")
    parser.add_argument("--x-min", type=float, default=None)
    parser.add_argument("--x-max", type=float, default=None)
    args = parser.parse_args()

    out_dir = os.path.join(SCRIPT_DIR, "search_results")
    os.makedirs(out_dir, exist_ok=True)

    supports = [(0.2, 4.0), (1.0, 6.0)]
    if args.x_min is not None or args.x_max is not None:
        if args.x_min is None or args.x_max is None:
            raise ValueError("Provide both --x-min and --x-max.")
        supports = [(args.x_min, args.x_max)]
    noise_sds = [0.15, 0.25] if args.noise_sd is None else [args.noise_sd]

    setups = []
    for (mean, theta_name, theta), (x_min, x_max), noise_sd in itertools.product(
        candidate_thetas(args.high_signal),
        supports,
        noise_sds,
    ):
        setups.append({
            "mean": mean,
            "theta_name": theta_name,
            "theta": theta,
            "x_min": x_min,
            "x_max": x_max,
            "noise_sd": noise_sd,
            "n_train": 100,
            "n_calib": 100,
            "n_reps": 6,
            "n_test": 500,
            "n_boot": 20,
            "seed": 30_000,
        })

    rows = []
    for i, setup in enumerate(setups, 1):
        rows.extend(run_setup(setup))
        print(f"[{i}/{len(setups)}] {setup['mean']} {setup['theta_name']} "
              f"[{setup['x_min']}, {setup['x_max']}], sd={setup['noise_sd']}", flush=True)

    df = pd.DataFrame(rows)
    raw_path = os.path.join(out_dir, "loglinear_pair_raw.csv")
    summary_path = os.path.join(out_dir, "loglinear_pair_summary.csv")
    df.to_csv(raw_path, index=False)
    summary = summarize(df)
    summary.to_csv(summary_path, index=False)

    cols = [
        "mean",
        "theta",
        "x_min",
        "x_max",
        "noise_sd",
        "avg_length_linear",
        "avg_length_log_linear",
        "avg_length_linear_log_linear",
        "coverage_linear",
        "coverage_log_linear",
        "coverage_linear_log_linear",
        "interval_score_linear",
        "interval_score_log_linear",
        "interval_score_linear_log_linear",
        "two_vs_best_single",
        "two_beats_both",
    ]
    print(summary[cols].head(30).to_string(index=False))
    print(f"\nSaved {raw_path}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
