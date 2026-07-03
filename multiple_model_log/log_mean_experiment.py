"""PCS experiment for one-dimensional DGPs with linear/quadratic base models.

The default DGP is

    X ~ Uniform(x_min, x_max)
    Y = log(X) + noise_sd * N(0, 1)

The three PCS settings are:
    1. linear base model only
    2. quadratic base model only
    3. linear and quadratic base models in the same PCS ensemble

Outputs are written to results/<name>/ by default, or to --out-dir if provided:
    results.csv            tidy replicate metrics
    summary.csv            means and standard errors across replicates
    summary.png            metric comparison plot
    example_intervals.png  representative interval plot
    params.json            run parameters
    run.sh                 command used to run the script
"""

# ruff: noqa: E402

import argparse
import json
import multiprocessing
import os
import shlex
import sys
from datetime import datetime

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures

from regression import PCS_Regression

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["text.usetex"] = True
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 13
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["xtick.labelsize"] = 12
plt.rcParams["ytick.labelsize"] = 12
plt.rcParams["legend.fontsize"] = 12
plt.rcParams["axes.linewidth"] = 1.1
plt.rcParams["lines.linewidth"] = 1.6


METHOD_ORDER = ["linear", "quadratic", "linear_quadratic"]
ALL_METHODS = [
    "linear",
    "quadratic",
    "log_linear",
    "linear_quadratic",
    "linear_log_linear",
]
METHOD_LABELS = {
    "linear": "linear only",
    "quadratic": "quadratic only",
    "log_linear": "log-linear only",
    "linear_quadratic": "linear and quadratic",
    "linear_log_linear": "linear and log-linear",
}
METHOD_HATCHES = {
    "linear": "",
    "quadratic": "///",
    "log_linear": "///",
    "linear_quadratic": "xxx",
    "linear_log_linear": "xxx",
}
PCS_CENTER_LINESTYLE = "--"
MEAN_FUNCTIONS = {
    "log": np.log,
    "sqrt": np.sqrt,
    "saturating": lambda x: 2.0 * (1.0 - np.exp(-x)),
    "saturating_3_08": lambda x: 3.0 * (1.0 - np.exp(-0.8 * x)),
    "michaelis_5_2": lambda x: 5.0 * x / (2.0 + x),
    "softplus": lambda x: np.log1p(np.exp(2.0 * (x - 2.0))),
    "sinusoid": lambda x: np.sin(1.4 * x),
    "cubic": lambda x: 0.2 * (x - 2.0) ** 3 + 0.6 * x,
    "log_plus_linear": lambda x: np.log(x) + 0.2 * x,
    "linear_plus_log": lambda x: 0.75 * x + 1.5 * np.log(x),
}


def mean_function(X, mean_name):
    return MEAN_FUNCTIONS[mean_name](np.asarray(X).reshape(-1))


def make_dgp(n, seed, x_min, x_max, noise_sd, mean_name="log"):
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_min, x_max, n)
    y = mean_function(x, mean_name) + noise_sd * rng.standard_normal(n)
    return x.reshape(-1, 1), y


def make_log_dgp(n, seed, x_min, x_max, noise_sd):
    return make_dgp(n, seed, x_min, x_max, noise_sd, mean_name="log")


def true_mean(X, mean_name="log"):
    return mean_function(X, mean_name)


def make_linear_model():
    return LinearRegression(fit_intercept=True)


def make_quadratic_model():
    return Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("lr", LinearRegression(fit_intercept=True)),
    ])


def make_log_linear_model():
    return Pipeline([
        ("log", FunctionTransformer(np.log, validate=False)),
        ("lr", LinearRegression(fit_intercept=True)),
    ])


def make_base_models(method_name):
    if method_name == "linear":
        return {"linear": make_linear_model()}
    if method_name == "quadratic":
        return {"quadratic": make_quadratic_model()}
    if method_name == "log_linear":
        return {"log_linear": make_log_linear_model()}
    if method_name == "linear_quadratic":
        return {
            "linear": make_linear_model(),
            "quadratic": make_quadratic_model(),
        }
    if method_name == "linear_log_linear":
        return {
            "linear": make_linear_model(),
            "log_linear": make_log_linear_model(),
        }
    raise ValueError(f"Unknown method: {method_name}")


def parse_methods(method_string):
    methods = [m.strip() for m in method_string.split(",") if m.strip()]
    unknown = [m for m in methods if m not in ALL_METHODS]
    if unknown:
        raise ValueError(
            f"Unknown method(s): {unknown}. Valid choices are: {ALL_METHODS}"
        )
    return methods


def pcs_n_boot_for_method(method_name, args):
    n_base = len(make_base_models(method_name))
    if args.match_total_models and n_base == 1:
        two_model_methods = [
            m for m in args.methods if len(make_base_models(m)) == 2
        ]
        reference = two_model_methods[0] if two_model_methods else "linear_quadratic"
        return args.n_boot * len(make_base_models(reference))
    return args.n_boot


def fit_pcs(method_name, X_train, y_train, X_calib, y_calib, args, seed):
    base_models = make_base_models(method_name)
    n_boot = pcs_n_boot_for_method(method_name, args)
    pcs = PCS_Regression(
        base_models=base_models,
        n_boot=n_boot,
        alpha=args.alpha,
        seed=seed,
        calibration_method="multiplicative",
        center="median",
    )
    pcs.train(X_train, y_train)
    pcs.calibrate(X_calib, y_calib)
    total_models = n_boot * len(base_models)
    return pcs, n_boot, total_models


def make_test_sets(args, seed):
    specs = [("in_dist", args.x_min, args.x_max)]
    if args.eval_x_min < args.x_min:
        specs.append(("left_extrap", args.eval_x_min, args.x_min))
    if args.eval_x_max > args.x_max:
        specs.append(("right_extrap", args.x_max, args.eval_x_max))

    test_sets = []
    for offset, (name, lo, hi) in enumerate(specs):
        X_test, y_test = make_dgp(
            args.n_test,
            seed + 10_000 * (offset + 1),
            lo,
            hi,
            args.noise_sd,
            args.mean,
        )
        test_sets.append((name, X_test, y_test))
    return test_sets


def interval_metrics(intervals, mid, X_test, y_test, alpha, mean_name="log"):
    lower = intervals[:, 0]
    upper = intervals[:, 1]
    widths = upper - lower
    covers = (y_test >= lower) & (y_test <= upper)
    interval_score = (
        widths
        + (2 / alpha) * (lower - y_test) * (y_test < lower)
        + (2 / alpha) * (y_test - upper) * (y_test > upper)
    )
    center_rmse = np.sqrt(np.mean((mid - true_mean(X_test, mean_name)) ** 2))
    return {
        "coverage": np.mean(covers),
        "avg_length": np.mean(widths),
        "median_length": np.median(widths),
        "interval_score": np.mean(interval_score),
        "center_rmse": center_rmse,
    }


def _worker(task):
    rep, args = task
    seed = args.seed + rep
    X, y = make_dgp(args.n, seed, args.x_min, args.x_max, args.noise_sd, args.mean)

    n_train = int(args.n * args.train_frac)
    X_train, y_train = X[:n_train], y[:n_train]
    X_calib, y_calib = X[n_train:], y[n_train:]
    test_sets = make_test_sets(args, seed + 1_000_000)

    rows = []
    for method_name in args.methods:
        pcs, n_boot, total_models = fit_pcs(
            method_name,
            X_train,
            y_train,
            X_calib,
            y_calib,
            args,
            seed=seed,
        )
        base = {
            "rep": rep,
            "seed": seed,
            "alpha": args.alpha,
            "method": method_name,
            "method_label": METHOD_LABELS[method_name],
            "n_boot_per_model": n_boot,
            "total_models": total_models,
        }
        rows.append({
            **base,
            "test_region": "calibration",
            "metric": "gamma",
            "value": pcs.gamma,
        })

        for region_name, X_test, y_test in test_sets:
            intervals, mid = pcs.predict(X_test, return_mid=True)
            metrics = interval_metrics(
                intervals,
                mid,
                X_test,
                y_test,
                args.alpha,
                args.mean,
            )
            for metric, value in metrics.items():
                rows.append({
                    **base,
                    "test_region": region_name,
                    "metric": metric,
                    "value": value,
                })
    return rows


def run_experiment(args):
    n_jobs = multiprocessing.cpu_count() if args.n_jobs == -1 else args.n_jobs
    tasks = [(rep, args) for rep in range(args.n_reps)]
    all_rows = []

    if n_jobs == 1:
        for i, task in enumerate(tasks, 1):
            all_rows.extend(_worker(task))
            print(f"[{i}/{len(tasks)}] done", end="\r", flush=True)
    else:
        with multiprocessing.Pool(processes=n_jobs) as pool:
            for i, rows in enumerate(pool.imap_unordered(_worker, tasks), 1):
                all_rows.extend(rows)
                print(f"[{i}/{len(tasks)}] done", end="\r", flush=True)
    print()
    return pd.DataFrame(all_rows)


def summarize_results(df):
    summary = (
        df.groupby(["method", "method_label", "test_region", "metric"], as_index=False)
        .agg(
            mean=("value", "mean"),
            std=("value", "std"),
            n=("value", "count"),
            n_boot_per_model=("n_boot_per_model", "first"),
            total_models=("total_models", "first"),
        )
    )
    summary["se"] = summary["std"] / np.sqrt(summary["n"])
    return summary


def _as_axes_grid(axs, n_rows, n_cols):
    if n_rows == 1 and n_cols == 1:
        return np.array([[axs]])
    if n_rows == 1:
        return axs[np.newaxis, :]
    if n_cols == 1:
        return axs[:, np.newaxis]
    return axs


def plot_summary(summary, methods, alpha, out_path):
    metrics = ["coverage", "avg_length", "interval_score", "center_rmse"]
    metric_labels = {
        "coverage": "coverage",
        "avg_length": "avg. length",
        "interval_score": "interval score",
        "center_rmse": "center RMSE",
    }
    region_labels = {
        "in_dist": "in-distribution",
        "left_extrap": "left extrapolation",
        "right_extrap": "right extrapolation",
    }
    regions = [
        r
        for r in ["in_dist", "left_extrap", "right_extrap"]
        if r in set(summary["test_region"])
    ]
    n_rows, n_cols = len(regions), len(metrics)
    fig, axs = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.6 * n_cols, 2.3 * n_rows),
        squeeze=False,
    )
    axs = _as_axes_grid(axs, n_rows, n_cols)

    for row, region in enumerate(regions):
        for col, metric in enumerate(metrics):
            ax = axs[row, col]
            sub = (
                summary[
                    (summary["test_region"] == region)
                    & (summary["metric"] == metric)
                ]
                .set_index("method")
                .reindex(methods)
            )
            x = np.arange(len(methods))
            means = sub["mean"].to_numpy(dtype=float)
            ses = sub["se"].fillna(0).to_numpy(dtype=float)
            bars = ax.bar(
                x,
                means,
                yerr=ses,
                facecolor="white",
                edgecolor="black",
                linewidth=1.1,
                error_kw={"ecolor": "black", "elinewidth": 1.1, "capsize": 3},
            )
            for bar, method_name in zip(bars, methods):
                bar.set_hatch(METHOD_HATCHES[method_name])
            ax.set_xticks(x)
            ax.set_xticklabels([METHOD_LABELS[m] for m in methods], rotation=25, ha="right")
            ax.set_title(f"{region_labels.get(region, region)}\n{metric_labels[metric]}")
            if metric == "coverage":
                ax.axhline(1 - alpha, color="black", linestyle=":", linewidth=1)
                ax.set_ylim(0, 1.05)
            ax.tick_params(direction="in", top=True, right=True)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_example(args, out_path):
    X, y = make_dgp(
        args.n,
        args.seed,
        args.x_min,
        args.x_max,
        args.noise_sd,
        args.mean,
    )
    n_train = int(args.n * args.train_frac)
    X_train, y_train = X[:n_train], y[:n_train]
    X_calib, y_calib = X[n_train:], y[n_train:]
    X_grid = np.linspace(args.eval_x_min, args.eval_x_max, args.n_grid).reshape(-1, 1)
    y_grid = true_mean(X_grid, args.mean)

    fitted = {}
    for method_name in args.methods:
        pcs, _, _ = fit_pcs(
            method_name,
            X_train,
            y_train,
            X_calib,
            y_calib,
            args,
            seed=args.seed,
        )
        intervals, mid = pcs.predict(X_grid, return_mid=True)
        fitted[method_name] = (intervals, mid, pcs.gamma)

    y_values = [y_calib, y_grid]
    for intervals, mid, _ in fitted.values():
        y_values.extend([intervals[:, 0], intervals[:, 1], mid])
    y_all = np.concatenate(y_values)
    y_min, y_max = np.nanmin(y_all), np.nanmax(y_all)
    y_pad = 0.05 * (y_max - y_min) if y_max > y_min else 1.0
    y_lim = (y_min - y_pad, y_max + y_pad)

    n_rows = len(args.methods)
    fig, axs = plt.subplots(
        n_rows,
        1,
        figsize=(6.2, 2.35 * n_rows),
        sharex=True,
        sharey=True,
    )
    if n_rows == 1:
        axs = np.array([axs])

    for ax, method_name in zip(axs, args.methods):
        intervals, mid, gamma = fitted[method_name]
        ax.fill_between(
            X_grid[:, 0],
            intervals[:, 0],
            intervals[:, 1],
            color="0.82",
            alpha=0.8,
            linewidth=0,
            label="PCS interval",
            zorder=1,
        )
        ax.plot(
            X_grid[:, 0],
            mid,
            color="black",
            linestyle=PCS_CENTER_LINESTYLE,
            label="PCS center",
            zorder=3,
        )
        ax.plot(
            X_grid[:, 0],
            y_grid,
            color="black",
            linewidth=1.8,
            label="true mean",
            zorder=4,
        )
        ax.scatter(
            X_calib[:, 0],
            y_calib,
            s=4.5,
            facecolor="black",
            edgecolor="black",
            alpha=1.0,
            label="calib",
            zorder=5,
        )
        ax.axvline(args.x_min, color="black", linestyle=":", linewidth=0.9)
        ax.axvline(args.x_max, color="black", linestyle=":", linewidth=0.9)
        ax.set_ylabel(r"$y$")
        ax.set_title(rf"{METHOD_LABELS[method_name]} ($\gamma={gamma:.3g}$)")
        ax.set_xlim(args.eval_x_min, args.eval_x_max)
        ax.set_ylim(y_lim)
        ax.tick_params(direction="in", top=True, right=True)

    axs[-1].set_xlabel(r"$x$")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def print_compact_summary(summary):
    metrics = ["coverage", "avg_length", "interval_score", "center_rmse"]
    printable = summary[
        (summary["test_region"] != "calibration")
        & (summary["metric"].isin(metrics))
    ]
    table = printable.pivot_table(
        index=["test_region", "method_label"],
        columns="metric",
        values="mean",
    )
    table = table.reindex(columns=metrics)
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))


def validate_args(args):
    n_train = int(args.n * args.train_frac)
    n_calib = args.n - n_train
    if args.x_min <= 0 or args.x_max <= 0 or args.eval_x_min <= 0:
        raise ValueError("x_min, x_max, and eval_x_min must be positive for log(x).")
    if args.x_min >= args.x_max:
        raise ValueError("x_min must be smaller than x_max.")
    if args.eval_x_min >= args.eval_x_max:
        raise ValueError("eval_x_min must be smaller than eval_x_max.")
    if not 0 < args.train_frac < 1:
        raise ValueError("train_frac must be between 0 and 1.")
    if not 0 < args.alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    if args.n_boot < 2:
        raise ValueError("n_boot must be at least 2 for non-degenerate PCS intervals.")
    if args.noise_sd < 0:
        raise ValueError("noise_sd must be nonnegative.")
    if args.n < 2:
        raise ValueError("n must be at least 2.")
    if n_train < 1 or n_calib < 1:
        raise ValueError("train_frac leaves an empty train or calibration split.")
    if args.n_test < 1:
        raise ValueError("n_test must be positive.")
    if args.n_reps < 1:
        raise ValueError("n_reps must be positive.")
    if args.n_grid < 2:
        raise ValueError("n_grid must be at least 2.")
    if args.n_jobs == 0 or args.n_jobs < -1:
        raise ValueError("n_jobs must be -1 or a positive integer.")


def main():
    parser = argparse.ArgumentParser(description="Log-mean PCS model mix experiment")
    parser.add_argument("--n", type=int, default=1000, help="train + calibration size")
    parser.add_argument("--n-test", type=int, default=2000, help="test size per region")
    parser.add_argument("--n-reps", type=int, default=50)
    parser.add_argument("--train-frac", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--n-boot", type=int, default=100)
    parser.add_argument("--noise-sd", type=float, default=0.25)
    parser.add_argument("--mean", choices=list(MEAN_FUNCTIONS), default="log")
    parser.add_argument("--x-min", type=float, default=0.2)
    parser.add_argument("--x-max", type=float, default=4.0)
    parser.add_argument(
        "--eval-x-min",
        type=float,
        default=0.2,
        help="left edge for plots and optional left extrapolation test",
    )
    parser.add_argument(
        "--eval-x-max",
        type=float,
        default=6.0,
        help="right edge for plots and optional right extrapolation test",
    )
    parser.add_argument("--n-grid", type=int, default=400)
    parser.add_argument(
        "--methods",
        default="linear,quadratic,linear_quadratic",
        help="Comma-separated subset of linear,quadratic,linear_quadratic",
    )
    parser.add_argument(
        "--match-total-models",
        action="store_true",
        help=(
            "Give single-model baselines twice as many bootstraps, so each "
            "setting trains the same total number of fitted estimators."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=1, help="-1 uses all CPUs")
    parser.add_argument(
        "--name",
        default=None,
        help="Output directory name under results/ (default: timestamped)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Exact output directory. Overrides --name when provided.",
    )
    args = parser.parse_args()
    args.methods = parse_methods(args.methods)
    validate_args(args)

    if args.out_dir is None:
        if args.name is None:
            args.name = "log_mean_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join("results", args.name)
    else:
        out_dir = args.out_dir
        if args.name is None:
            args.name = os.path.basename(os.path.normpath(out_dir))
    os.makedirs(out_dir, exist_ok=True)

    params_path = os.path.join(out_dir, "params.json")
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)

    cmd_path = os.path.join(out_dir, "run.sh")
    with open(cmd_path, "w", encoding="utf-8") as f:
        command = ["python", *sys.argv]
        f.write(" ".join(shlex.quote(part) for part in command) + "\n")
    os.chmod(cmd_path, 0o755)

    print("=== log_mean_experiment.py ===")
    print(
        f"n={args.n}, train={int(args.n * args.train_frac)}, "
        f"calib={args.n - int(args.n * args.train_frac)}, "
        f"n_test={args.n_test}, reps={args.n_reps}"
    )
    print(f"mean: {args.mean}")
    print(f"x train support: [{args.x_min}, {args.x_max}]")
    print(f"x eval support:  [{args.eval_x_min}, {args.eval_x_max}]")
    print(f"methods: {args.methods}")
    print(f"out_dir: {out_dir}")
    print()

    df = run_experiment(args)
    results_path = os.path.join(out_dir, "results.csv")
    df.to_csv(results_path, index=False)

    summary = summarize_results(df)
    summary_path = os.path.join(out_dir, "summary.csv")
    summary.to_csv(summary_path, index=False)

    summary_plot_path = os.path.join(out_dir, "summary.png")
    plot_summary(summary, args.methods, args.alpha, summary_plot_path)

    example_plot_path = os.path.join(out_dir, "example_intervals.png")
    plot_example(args, example_plot_path)

    print_compact_summary(summary)
    print()
    print(f"Saved {results_path}")
    print(f"Saved {summary_path}")
    print(f"Saved {summary_plot_path}")
    print(f"Saved {example_plot_path}")


if __name__ == "__main__":
    main()
