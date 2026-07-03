"""
Extrapolation experiment: visualize prediction interval behavior outside training range.

Six DGPs, ten methods. One figure per DGP saved to figs/extrapolation/.
"""
import argparse
import os

import matplotlib
import numpy as np
from scipy.stats import norm as scipy_norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mfb import ModelFreeBootstrap
from regression import PCS_Regression

# -- DGPs
#
# The six DGPs form a 2×3 factorial: two mean shapes (linear x, quadratic x²)
# crossed with three noise structures (constant, shrinking, growing with |x|).
# Training X is drawn from N(0,1).


def _safe_inv_abs(x):
    # noise diverges near x=0 for shrink DGPs; clip to avoid infinite SD
    return 1.0 / np.maximum(np.abs(x), 0.0001)


def make_dgp(n, seed, mean_degree, sd_fn):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, n)
    Y = X**mean_degree + rng.normal(0, sd_fn(X), n)
    return X.reshape(-1, 1), Y


# each entry: (true_sd_fn, mean_degree)
# mean_degree determines both the DGP mean (x**d) and the WLS polynomial
DGP_REGISTRY = {
    "linear-const":  (lambda x: np.ones_like(x), 1),
    "quad-const":    (lambda x: np.ones_like(x), 2),
    "linear-shrink": (_safe_inv_abs,              1),
    "quad-shrink":   (_safe_inv_abs,              2),
    "linear-grow":   (np.abs,                     1),
    "quad-grow":     (np.abs,                     2),
}

# -- Methods
#
# All PCS-family methods share the same train/calibrate/predict pipeline via
# _make_runner. The key distinctions are:
#   - pcs (multiplicative calibration): learns a per-point scale factor gamma
#     so that intervals widen/shrink proportionally to the residual magnitude
#   - conformal (additive calibration): adds a fixed offset to all intervals,
#     ignoring heteroscedasticity (this is the standard split-conformal PI)
#   - studentized: fits a separate SD estimator on OOB residuals, then divides
#     residuals by predicted SD before calibration; should adapt to noise shape
#     if the SD estimator is well-specified
#
# n_boot is lower for RF/histgb (30 vs 100) just because those are slower
# base learners and 30 replicates is enough for stable ensemble predictions.

# model factories: each call returns a fresh instance, which matters for
# studentized methods where the mean and SD models must be independent
def _lr():   return LinearRegression(fit_intercept=True)
def _rf0():  return RandomForestRegressor(n_estimators=20, random_state=0)
def _rf1():  return RandomForestRegressor(n_estimators=20, random_state=1)  # SD estimator, different seed
def _hgb():  return HistGradientBoostingRegressor(random_state=0)
def _quad(): return Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("lr", LinearRegression(fit_intercept=True)),
])


def _run(base_model, X_train, y_train, X_calib, y_calib, X_test, alpha,
         n_boot=None, calibration="multiplicative", sd_estimator=None, seed=0):
    pcs = PCS_Regression(
        {"m": base_model},
        n_boot=n_boot, alpha=alpha, seed=seed,
        calibration_method=calibration,
        sd_estimator=sd_estimator,
    )
    pcs.train(X_train, y_train)
    pcs.calibrate(X_calib, y_calib)
    return pcs.predict(X_test)


def _make_runner(model_fn, *, n_boot=None, calibration="multiplicative", sd_fn=None):
    def run(Xtr, ytr, Xca, yca, Xte, alpha):
        return _run(model_fn(), Xtr, ytr, Xca, yca, Xte, alpha,
                    n_boot=n_boot, calibration=calibration,
                    sd_estimator=sd_fn() if sd_fn is not None else None)
    return run


def run_mfb(Xtr, ytr, Xca, yca, Xte, alpha):
    # MFB doesn't need a train/calib split; it's fully nonparametric and
    # estimates the conditional CDF directly from all available data.
    # B=50 bootstrap replicates per test point is a compromise between
    # accuracy and runtime; MFB is expensive so we keep it modest.
    X_all = np.vstack([Xtr, Xca]).ravel()
    y_all = np.concatenate([ytr, yca])
    mfb = ModelFreeBootstrap()
    mfb.fit(X_all, y_all)
    return np.array([mfb.prediction_interval(float(x[0]), alpha=alpha, B=50) for x in Xte])


def make_wls(true_sd_fn, mean_degree):
    # oracle baseline: knows the true noise SD and uses a correctly-specified
    # polynomial mean. interval formula is the classical Gaussian PI:
    #   Var(y_new) = σ²(x_new) + x_new'(X'WX)⁻¹x_new
    # the first term is irreducible noise, the second is estimation uncertainty.
    # because WLS is oracle (correct mean and SD), it shows the theoretical
    # floor for how narrow intervals can be while remaining valid.
    # built per-DGP in main (not in _METHOD_TABLE) because it needs true_sd_fn.
    poly = PolynomialFeatures(degree=mean_degree, include_bias=True)

    def run(Xtr, ytr, Xca, yca, Xte, alpha):
        Xtr_d = poly.fit_transform(Xtr)
        Xte_d = poly.transform(Xte)
        sd_train = np.maximum(true_sd_fn(Xtr[:, 0]), 1e-6)
        w = 1.0 / sd_train**2
        XWX_inv = np.linalg.inv(Xtr_d.T @ (w[:, None] * Xtr_d))
        beta = XWX_inv @ (Xtr_d.T @ (w * ytr))
        pred = Xte_d @ beta
        sd_test = np.maximum(true_sd_fn(Xte[:, 0]), 1e-6)
        pred_sd = np.sqrt(sd_test**2 + np.sum((Xte_d @ XWX_inv) * Xte_d, axis=1))
        z = scipy_norm.ppf(1 - alpha / 2)
        return np.column_stack([pred - z * pred_sd, pred + z * pred_sd])
    return run


# each row: (name, family, color, runner_kwargs)
# runner_kwargs=None for methods that don't fit the _make_runner pattern
_METHOD_TABLE = [
    ("pcs_linear",         "pcs",        "tab:blue",   dict(model_fn=_lr,   n_boot=100)),
    ("pcs_quadratic",      "pcs",        "tab:orange", dict(model_fn=_quad, n_boot=100)),
    ("pcs_rf",             "pcs",        "tab:green",  dict(model_fn=_rf0,  n_boot=30)),
    ("pcs_histgb",         "pcs",        "darkgreen",  dict(model_fn=_hgb,  n_boot=30)),
    ("conformal_linear",   "conformal",  "tab:red",    dict(model_fn=_lr,   calibration="additive")),
    ("studentized_rf",     "studentized","tab:purple",  dict(model_fn=_rf0,  sd_fn=_rf1)),
    ("studentized_linear", "studentized","tab:brown",   dict(model_fn=_lr,   sd_fn=_lr)),
    ("studentized_quad",   "studentized","tab:pink",    dict(model_fn=_quad, sd_fn=_quad)),
    ("mfb",                "mfb",        "tab:cyan",   None),
    ("wls_linear",         "wls",        "goldenrod",  None),
]

METHOD_REGISTRY = {
    name: (_make_runner(**cfg) if cfg is not None else run_mfb)
    for name, _, _, cfg in _METHOD_TABLE
    if name != "wls_linear"  # wls needs true_sd_fn, so it's built per-DGP in main
}
METHOD_FAMILIES = {name: fam   for name, fam, _,     _ in _METHOD_TABLE}
METHOD_COLORS   = {name: color for name, _,   color, _ in _METHOD_TABLE}

# -- Plotting


def plot_dgp(dgp_name, X_train, y_train, X_test, intervals_by_method, true_mean_fn, out_path):
    fig, ax = plt.subplots(figsize=(10, 6))

    # subsample training scatter to avoid overplotting at large n
    idx = np.random.default_rng(42).choice(len(X_train), min(500, len(X_train)), replace=False)
    ax.scatter(X_train[idx, 0], y_train[idx], color="lightgray", s=5, alpha=0.7, zorder=1)

    x_vals = X_test[:, 0]
    ax.plot(x_vals, true_mean_fn(x_vals), "k-", linewidth=2, label="true mean", zorder=5)

    for method, intervals in intervals_by_method.items():
        color = METHOD_COLORS.get(method)
        ax.plot(x_vals, intervals[:, 0], color=color, linewidth=1.2, alpha=0.85)
        ax.plot(x_vals, intervals[:, 1], color=color, linewidth=1.2, alpha=0.85, label=method)

    # fixed y-axis so all DGPs are visually comparable; methods that blow up
    # in extrapolation will simply clip rather than dominate the axis scale
    ax.set_ylim(-40, 40)
    ax.set_title(dgp_name)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path}")


# -- CLI


def main():
    parser = argparse.ArgumentParser(description="Extrapolation experiment")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--train-frac", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--dgps", nargs="+", default=list(DGP_REGISTRY))
    parser.add_argument("--methods", nargs="+", default=list(METHOD_REGISTRY) + ["wls_linear"])
    parser.add_argument("--out-dir", default="figs/extrapolation")
    parser.add_argument("--split-by-family", action="store_true",
                        help="Save one figure per (DGP, method family) instead of one per DGP")
    args = parser.parse_args()

    # test grid spans well beyond the N(0,1) training distribution; roughly
    # [-3, 3] is in-distribution and everything beyond that is extrapolation
    X_test = np.linspace(-10, 10, 500).reshape(-1, 1)

    for dgp_name in args.dgps:
        if dgp_name not in DGP_REGISTRY:
            print(f"Unknown DGP: {dgp_name}")
            continue
        true_sd_fn, mean_degree = DGP_REGISTRY[dgp_name]
        def true_mean_fn(x, d=mean_degree): return x**d
        print(f"\nDGP: {dgp_name}")

        X, Y = make_dgp(args.n, args.seed, mean_degree, true_sd_fn)
        n_train = int(args.n * args.train_frac)
        X_train, y_train = X[:n_train], Y[:n_train]
        X_calib, y_calib = X[n_train:], Y[n_train:]

        # wls needs the true SD from this DGP, so we build it fresh each time
        local_methods = dict(METHOD_REGISTRY)
        local_methods["wls_linear"] = make_wls(true_sd_fn, mean_degree)

        intervals_by_method = {}
        for method_name in args.methods:
            if method_name not in local_methods:
                print(f"  Unknown method: {method_name}")
                continue
            print(f"  Method: {method_name}", end="", flush=True)
            try:
                intervals_by_method[method_name] = local_methods[method_name](
                    X_train, y_train, X_calib, y_calib, X_test, args.alpha
                )
                print(" OK")
            except Exception as e:
                print(f" ERROR: {e}")

        if args.split_by_family:
            # one figure per family makes it easier to compare variants within
            # a family without the visual clutter of all ten methods at once
            families = {}
            for m, ivs in intervals_by_method.items():
                families.setdefault(METHOD_FAMILIES.get(m, "other"), {})[m] = ivs
            for fam, fam_intervals in families.items():
                out_path = os.path.join(args.out_dir, f"{dgp_name}_{fam}.png")
                plot_dgp(dgp_name, X_train, y_train, X_test, fam_intervals, true_mean_fn, out_path)
        else:
            out_path = os.path.join(args.out_dir, f"{dgp_name}.png")
            plot_dgp(dgp_name, X_train, y_train, X_test, intervals_by_method, true_mean_fn, out_path)


if __name__ == "__main__":
    main()
