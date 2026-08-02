"""Replicates simple-example plots and compares PCS/CLEAR plus variants.

Plot 1 — Conceptual: epistemic vs aleatoric uncertainty (DGP: X~t(10)).
Plot 2 — Real estimates: PCS (ensemble) and CQR on the t(15) DGP.
Plot 3 — Additive split conformal on the same t(15) DGP.
Plot 4 — PCS only on the same t(15) DGP.
Plot 5 — 2x2 PCS-UQ / PCS-UQ+ / CLEAR / CLEAR+ comparison.
Plot 6 — Overlay of those four intervals.

Output: legacy simple_example_p1.png through simple_example_p4.png, plus
figs/simple_example/pcs_clear_plus_* outputs.
"""
import csv
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t as t_dist, norm
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

from regression import PCS_Regression
from clear import CLEAR_Regression

plt.rcParams['text.usetex'] = False
plt.rcParams['font.family'] = 'serif'

# ── Aesthetics (matching first_plot_generation.R) ─────────────────────────────
C_CQR   = "#4682B4"   # steel blue
C_PCS   = "#D2691E"   # burnt orange
C_CLEAR = "#6B8E23"   # sage green
C_CONF  = "#9467bd"   # purple  (additive split conformal)
C_PCSP  = "#C44E52"   # muted red
C_CLEARP = "#4C72B0"  # muted blue

DEGREE = 4
ALPHA  = 0.1
N_BOOT = 40
N_CLEAR_BOOT = 12
N = 900
LAMBDA_GRID = [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
PCS_PLUS_BETA_GRID_SIZE = 11
CLEAR_PLUS_BETA_GRID_SIZE = 8
OUT_DIR = Path("figs/simple_example")


# ── DGP 2 ─────────────────────────────────────────────────────────────────────

def dgp2(n, seed=123):
    rng = np.random.default_rng(seed)
    X = rng.standard_t(df=15, size=n)
    Y = 5 + 3*X + np.abs(X)**1.75 + (1 + 3/(1 + X**2)) * rng.standard_normal(n)
    return X, Y


# ── Method wrappers ───────────────────────────────────────────────────────────

def _poly_pipeline():
    return Pipeline([
        ('poly', PolynomialFeatures(degree=DEGREE, include_bias=True)),
        ('lr',   LinearRegression()),
    ])


def run_pcs(
    X_tr,
    y_tr,
    X_cal,
    y_cal,
    X_te,
    calibration_method="multiplicative",
    beta_grid=None,
    beta_grid_size=PCS_PLUS_BETA_GRID_SIZE,
):
    """Bootstrap PCS via PCS_Regression with a polynomial linear model."""
    pcs = PCS_Regression(
        base_models={'m': _poly_pipeline()},
        n_boot=N_BOOT,
        alpha=ALPHA,
        calibration_method=calibration_method,
        beta_grid=beta_grid,
        beta_grid_size=beta_grid_size,
        seed=42,
    )
    pcs.train(X_tr.reshape(-1, 1), y_tr)
    pcs.calibrate(X_cal.reshape(-1, 1), y_cal)
    ivs, mid = pcs.predict(X_te.reshape(-1, 1), return_mid=True)
    return ivs[:, 0], ivs[:, 1], mid, pcs


def _dgp2_true_quantiles(X):
    """Oracle lower/upper quantiles and median from the true DGP2 distribution."""
    mean = 5 + 3*X + np.abs(X)**1.75
    sd   = 1 + 3 / (1 + X**2)
    z    = norm.ppf(1 - ALPHA / 2)
    return mean - z * sd, mean, mean + z * sd


def run_cqr_oracle(X_tr, y_tr, X_cal, y_cal, X_te):
    """CQR using oracle (true DGP) quantiles instead of fitted quantile regressors."""
    lo_cal, mid_cal, hi_cal = _dgp2_true_quantiles(X_cal)
    lo_te,  mid_te,  hi_te  = _dgp2_true_quantiles(X_te)

    scores = np.maximum(
        (mid_cal - y_cal) / np.maximum(mid_cal - lo_cal, 1e-8),
        (y_cal - mid_cal) / np.maximum(hi_cal - mid_cal, 1e-8),
    )
    gamma = np.quantile(scores, 1 - ALPHA)
    return mid_te - gamma * (mid_te - lo_te), mid_te + gamma * (hi_te - mid_te)


def run_clear_model(
    X_tr,
    y_tr,
    X_cal,
    y_cal,
    X_te,
    n_bootstraps=N_CLEAR_BOOT,
    beta_grid=None,
    beta_grid_size=1,
):
    """CLEAR with polynomial epistemic and aleatoric ensembles."""
    clear = CLEAR_Regression(
        alpha=ALPHA,
        n_bootstraps=n_bootstraps,
        model='poly',
        degree=DEGREE,
        random_state=42,
        n_jobs=1,
        lambda_grid=LAMBDA_GRID,
        beta_grid=beta_grid,
        beta_grid_size=beta_grid_size,
    )
    print("  fitting epistemic (poly) and aleatoric (poly quantile)...")
    clear.train(X_tr.reshape(-1, 1), y_tr)
    print("  calibrating...")
    clear.calibrate(X_cal.reshape(-1, 1), y_cal)
    ivs, mid = clear.predict(X_te.reshape(-1, 1), return_mid=True)
    return ivs[:, 0], ivs[:, 1], mid, clear


def run_additive_conf(X_tr, y_tr, X_cal, y_cal, X_te):
    """Additive split conformal via PCS_Regression with a single polynomial model."""
    cf = PCS_Regression(
        base_models={'m': _poly_pipeline()},
        n_boot=None,
        alpha=ALPHA,
        calibration_method='additive',
        seed=42,
    )
    cf.train(X_tr.reshape(-1, 1), y_tr, loo_idx=None)
    cf.calibrate(X_cal.reshape(-1, 1), y_cal)
    ivs, mid = cf.predict(X_te.reshape(-1, 1), return_mid=True)
    return ivs[:, 0], ivs[:, 1], mid


def _best_loss(model):
    if getattr(model, "best_pinball_loss_", None) is not None:
        return float(model.best_pinball_loss_)
    results = getattr(model, "calibration_results_", None)
    if not results:
        return None
    beta = float(getattr(model, "beta", 0.0))
    gamma = float(getattr(model, "gamma", np.nan))
    matches = [
        row for row in results
        if np.isclose(row.get("beta", np.nan), beta)
        and np.isclose(row.get("gamma", np.nan), gamma)
    ]
    row = matches[0] if matches else min(results, key=lambda r: r.get("pinball_loss", np.inf))
    loss = row.get("pinball_loss")
    return None if loss is None else float(loss)


def _method_diagnostics(method_name, family, model):
    results = getattr(model, "calibration_results_", None)
    return {
        "method": method_name,
        "family": family,
        "calibration_method": getattr(model, "calibration_method", "clear"),
        "alpha": ALPHA,
        "degree": DEGREE,
        "n_boot": getattr(model, "n_boot", ""),
        "n_bootstraps": getattr(model, "n_bootstraps", ""),
        "lambda_grid": " ".join(str(x) for x in LAMBDA_GRID) if family == "CLEAR" else "",
        "beta_grid_size": getattr(model, "beta_grid_size", ""),
        "n_calibration_candidates": "" if results is None else len(results),
        "beta": float(getattr(model, "beta", getattr(model, "optimal_beta", 0.0))),
        "gamma": float(getattr(model, "gamma", np.nan)),
        "lambda": getattr(model, "optimal_lambda", ""),
        "chosen_pinball_loss": _best_loss(model),
    }


def _write_diagnostics(rows, out_dir):
    csv_path = out_dir / "pcs_clear_plus_diagnostics.csv"
    md_path = out_dir / "pcs_clear_plus_diagnostics.md"
    fields = [
        "method", "family", "calibration_method", "alpha", "degree",
        "n_boot", "n_bootstraps", "lambda_grid", "beta_grid_size",
        "n_calibration_candidates", "beta", "gamma", "lambda",
        "chosen_pinball_loss",
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with md_path.open("w") as f:
        f.write("# PCS/CLEAR Plus Diagnostics\n\n")
        f.write(f"- DGP: simple_example.py dgp2, n={N}, alpha={ALPHA}\n")
        f.write(f"- PCS n_boot: {N_BOOT}\n")
        f.write(f"- CLEAR n_bootstraps: {N_CLEAR_BOOT}\n")
        f.write(f"- Compact CLEAR lambda grid: {LAMBDA_GRID}\n")
        f.write(f"- PCS-UQ+ beta_grid_size: {PCS_PLUS_BETA_GRID_SIZE}\n")
        f.write(f"- CLEAR+ beta_grid_size: {CLEAR_PLUS_BETA_GRID_SIZE}\n\n")
        f.write("| method | beta | gamma | lambda | loss |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for row in rows:
            lam = row["lambda"] if row["lambda"] != "" else "NA"
            loss = row["chosen_pinball_loss"]
            loss_txt = "NA" if loss is None else f"{loss:.6g}"
            f.write(
                f"| {row['method']} | {row['beta']:.6g} | "
                f"{row['gamma']:.6g} | {lam} | {loss_txt} |\n"
            )
    return csv_path, md_path


def _write_report(rows, out_dir, output_paths):
    report_path = out_dir / "pcs_clear_plus_report.md"
    with report_path.open("w") as f:
        f.write("# PCS/CLEAR Plus Simple Example Report\n\n")
        f.write("Generated by `python simple_example.py` with one-thread environment settings.\n\n")
        f.write("## Outputs\n\n")
        for path in output_paths:
            f.write(f"- `{path}`\n")
        f.write(f"- `{report_path}`\n\n")
        f.write("## Calibration Choices\n\n")
        f.write("| method | beta | gamma | lambda | loss |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for row in rows:
            lam = row["lambda"] if row["lambda"] != "" else "NA"
            loss = row["chosen_pinball_loss"]
            loss_txt = "NA" if loss is None else f"{loss:.6g}"
            f.write(
                f"| {row['method']} | {row['beta']:.6g} | "
                f"{row['gamma']:.6g} | {lam} | {loss_txt} |\n"
            )
        f.write("\n## Lightweight Settings\n\n")
        f.write(f"- n: {N}\n")
        f.write(f"- PCS n_boot: {N_BOOT}\n")
        f.write(f"- CLEAR n_bootstraps: {N_CLEAR_BOOT}\n")
        f.write(f"- CLEAR lambda grid: {LAMBDA_GRID}\n")
        f.write(f"- PCS-UQ+ beta_grid_size: {PCS_PLUS_BETA_GRID_SIZE}\n")
        f.write(f"- CLEAR+ beta_grid_size: {CLEAR_PLUS_BETA_GRID_SIZE}\n")
    return report_path


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── All plots use DGP 2 ───────────────────────────────────────────────────
    X2, Y2 = dgp2(n=N, seed=123)

    # ── Plot 1 data: conceptual uncertainty using DGP 2 ──────────────────────
    n = len(X2)
    Xd1 = np.column_stack([np.ones(n), X2, X2**2])
    coef1_ols, *_ = np.linalg.lstsq(Xd1, Y2, rcond=None)
    XtX_inv1 = np.linalg.inv(Xd1.T @ Xd1)
    resid1 = Y2 - Xd1 @ coef1_ols
    sigma_hat1 = np.sqrt((resid1 ** 2).sum() / (n - 3))

    seq1 = np.linspace(X2.min() - 5, X2.max() + 5, 500)
    Xd_seq1 = np.column_stack([np.ones(500), seq1, seq1**2])
    fit1 = Xd_seq1 @ coef1_ols

    sigma1_seq = 1 + 3 / (1 + seq1**2)  # true DGP2 noise SD
    _, mean, _ = _dgp2_true_quantiles(seq1)
    al_lo = mean - 1.645 * sigma1_seq
    al_hi = mean + 1.645 * sigma1_seq
    t_val1 = t_dist.ppf(0.9999999999999999, df=n - 3)
    se_fit1 = sigma_hat1 * np.sqrt(np.sum((Xd_seq1 @ XtX_inv1) * Xd_seq1, axis=1))
    ep_lo = fit1 - t_val1 * se_fit1
    ep_hi = fit1 + t_val1 * se_fit1

    true_mean1 = 5 + 3*seq1 + np.abs(seq1)**1.75

    # ── Plots 2-4 data ────────────────────────────────────────────────────────
    n_tr   = len(X2) // 2
    X_tr, y_tr   = X2[:n_tr], Y2[:n_tr]
    X_cal, y_cal = X2[n_tr:], Y2[n_tr:]
    X_te = np.arange(-7.0, 6.01, 0.25)
    true_mean2 = 5 + 3*X_te + np.abs(X_te)**1.75

    print("Running PCS...")
    pcs_lo, pcs_hi, pcs_f, pcs_model = run_pcs(X_tr, y_tr, X_cal, y_cal, X_te)

    print("Running PCS-UQ+...")
    pcsp_lo, pcsp_hi, pcsp_f, pcsp_model = run_pcs(
        X_tr,
        y_tr,
        X_cal,
        y_cal,
        X_te,
        calibration_method="multiplicative_plus",
        beta_grid_size=PCS_PLUS_BETA_GRID_SIZE,
    )

    print("Running CQR (oracle quantiles)...")
    cqr_lo, cqr_hi = run_cqr_oracle(X_tr, y_tr, X_cal, y_cal, X_te)

    print("Running CLEAR...")
    clear_lo, clear_hi, clear_f, clear_model = run_clear_model(
        X_tr,
        y_tr,
        X_cal,
        y_cal,
        X_te,
        beta_grid=[0],
        beta_grid_size=1,
    )

    print("Running CLEAR+...")
    clearp_lo, clearp_hi, clearp_f, clearp_model = run_clear_model(
        X_tr,
        y_tr,
        X_cal,
        y_cal,
        X_te,
        beta_grid_size=CLEAR_PLUS_BETA_GRID_SIZE,
    )

    print("Running additive split conformal...")
    conf_lo, conf_hi, conf_f = run_additive_conf(X_tr, y_tr, X_cal, y_cal, X_te)

    def _save(fig, name):
        fig.tight_layout()
        fig.savefig(f'{name}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {name}.png")

    def _style_axes(ax, title=None):
        ax.scatter(X2, Y2, color='black', alpha=0.6, s=3, zorder=1)
        ax.plot(X_te, true_mean2, color='black', linewidth=0.9, zorder=4)
        ax.set_xlim(-5, 5)
        ax.set_ylim(Y2.min() - 1, Y2.max() + 5)
        ax.set_xlabel(r'$x$')
        ax.set_ylabel(r'$y$')
        ax.set_xticks([])
        ax.set_yticks([])
        if title:
            ax.set_title(title, fontsize=11)

    # p1 – conceptual
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.scatter(X2, Y2, color='black', alpha=1, s=3, zorder=1)
    ax.fill_between(seq1, al_lo, al_hi, color=C_CQR, alpha=0.6,
                    label='Aleatoric uncertainty', zorder=2, linewidth=0)
    ax.fill_between(seq1, ep_lo, ep_hi, color=C_PCS, alpha=0.5,
                    label='Epistemic uncertainty', zorder=3, linewidth=0)
    ax.plot(seq1, true_mean1, color='black', linewidth=0.9, zorder=4)
    ax.set_xlim(-5, 5)
    ax.set_ylim(Y2.min() - 1, Y2.max() + 5)
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$y$')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc='upper center', fontsize=10, framealpha=0)
    _save(fig, 'simple_example_p1')

    # p2 – PCS + CQR + CLEAR
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.scatter(X2, Y2, color='black', alpha=1, s=3, zorder=1)
    ax.fill_between(X_te, pcs_lo, pcs_hi, color=C_PCS, alpha=0.5,
                    label='PCS-UQ', zorder=2, linewidth=0)
    ax.fill_between(X_te, clear_lo, clear_hi, color=C_CLEAR, alpha=0.3,
                    label='CLEAR', zorder=3, linewidth=0)
    ax.fill_between(X_te, cqr_lo, cqr_hi, color=C_CQR, alpha=0.6,
                    label='CQR', zorder=4, linewidth=0)
    ax.plot(X_te, true_mean2, color='black', linewidth=0.9, zorder=5)
    ax.set_xlim(-5, 5)
    ax.set_ylim(Y2.min() - 1, Y2.max() + 5)
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$y$')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc='upper center', fontsize=10, framealpha=0)
    _save(fig, 'simple_example_p2')

    # p3 – additive split conformal
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.scatter(X2, Y2, color='black', alpha=1, s=3, zorder=1)
    ax.fill_between(X_te, conf_lo, conf_hi, color=C_CONF, alpha=0.5,
                    label='Additive split conformal', zorder=2, linewidth=0)
    ax.plot(X_te, true_mean2, color='black', linewidth=0.9, zorder=3)
    ax.set_xlim(-5, 5)
    ax.set_ylim(Y2.min() - 1, Y2.max() + 5)
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$y$')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc='upper center', fontsize=10, framealpha=0)
    _save(fig, 'simple_example_p3')

    # p4 – PCS only
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.scatter(X2, Y2, color='black', alpha=1, s=3, zorder=1)
    ax.fill_between(X_te, pcs_lo, pcs_hi, color=C_PCS, alpha=0.5,
                    label='PCS-UQ', zorder=2, linewidth=0)
    ax.plot(X_te, true_mean2, color='black', linewidth=0.9, zorder=3)
    ax.set_xlim(-5, 5)
    ax.set_ylim(Y2.min() - 1, Y2.max() + 5)
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$y$')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc='upper center', fontsize=10, framealpha=0)
    _save(fig, 'simple_example_p4')

    methods = [
        ("PCS-UQ", pcs_lo, pcs_hi, C_PCS, pcs_model),
        ("PCS-UQ+", pcsp_lo, pcsp_hi, C_PCSP, pcsp_model),
        ("CLEAR", clear_lo, clear_hi, C_CLEAR, clear_model),
        ("CLEAR+", clearp_lo, clearp_hi, C_CLEARP, clearp_model),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey=True)
    for ax, (label, lo, hi, color, _) in zip(axes.ravel(), methods):
        _style_axes(ax, label)
        ax.fill_between(X_te, lo, hi, color=color, alpha=0.45, zorder=2, linewidth=0)
    fig.tight_layout()
    four_panel_path = OUT_DIR / "pcs_clear_plus_four_panel.png"
    fig.savefig(four_panel_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {four_panel_path}")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _style_axes(ax)
    for z, (label, lo, hi, color, _) in enumerate(methods, start=2):
        ax.plot(X_te, lo, color=color, linewidth=1.2, alpha=0.9, zorder=z, label=f"{label} lower")
        ax.plot(X_te, hi, color=color, linewidth=1.2, alpha=0.9, linestyle="--", zorder=z)
    ax.legend(loc='upper center', ncol=4, fontsize=8, framealpha=0.85)
    fig.tight_layout()
    overlay_path = OUT_DIR / "pcs_clear_plus_overlay.png"
    fig.savefig(overlay_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {overlay_path}")

    diag_rows = [
        _method_diagnostics("PCS-UQ", "PCS", pcs_model),
        _method_diagnostics("PCS-UQ+", "PCS", pcsp_model),
        _method_diagnostics("CLEAR", "CLEAR", clear_model),
        _method_diagnostics("CLEAR+", "CLEAR", clearp_model),
    ]
    csv_path, md_path = _write_diagnostics(diag_rows, OUT_DIR)
    report_path = _write_report(diag_rows, OUT_DIR, [four_panel_path, overlay_path, csv_path, md_path])
    print(f"Saved {csv_path}")
    print(f"Saved {md_path}")
    print(f"Saved {report_path}")


if __name__ == '__main__':
    main()
