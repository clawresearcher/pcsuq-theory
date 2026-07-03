"""Replicates the two plots from first_plot_generation.R and adds additive split conformal.

Plot 1 — Conceptual: epistemic vs aleatoric uncertainty (DGP: X~t(10)).
Plot 2 — Real estimates: PCS (ensemble) and CQR on the t(15) DGP.
Plot 3 — Additive split conformal on the same t(15) DGP.
Plot 4 — PCS only on the same t(15) DGP.

Output: simple_example_p1.png through simple_example_p4.png
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t as t_dist, norm
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

from regression import PCS_Regression
from clear import CLEAR_Regression

plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'

# ── Aesthetics (matching first_plot_generation.R) ─────────────────────────────
C_CQR   = "#4682B4"   # steel blue
C_PCS   = "#D2691E"   # burnt orange
C_CLEAR = "#6B8E23"   # sage green
C_CONF  = "#9467bd"   # purple  (additive split conformal)

DEGREE = 4
ALPHA  = 0.1
N_BOOT = 50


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


def run_pcs(X_tr, y_tr, X_cal, y_cal, X_te):
    """Bootstrap PCS via PCS_Regression with a polynomial linear model."""
    pcs = PCS_Regression(
        base_models={'m': _poly_pipeline()},
        n_boot=N_BOOT,
        alpha=ALPHA,
        calibration_method='multiplicative',
        seed=42,
    )
    pcs.train(X_tr.reshape(-1, 1), y_tr)
    pcs.calibrate(X_cal.reshape(-1, 1), y_cal)
    ivs, mid = pcs.predict(X_te.reshape(-1, 1), return_mid=True)
    return ivs[:, 0], ivs[:, 1], mid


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


def run_clear_model(X_tr, y_tr, X_cal, y_cal, X_te, n_bootstraps=30):
    """CLEAR with polynomial epistemic and aleatoric ensembles."""
    clear = CLEAR_Regression(
        alpha=ALPHA,
        n_bootstraps=n_bootstraps,
        model='poly',
        degree=DEGREE,
        random_state=42,
    )
    print("  fitting epistemic (poly) and aleatoric (poly quantile)...")
    clear.train(X_tr.reshape(-1, 1), y_tr)
    print("  calibrating...")
    clear.calibrate(X_cal.reshape(-1, 1), y_cal)
    ivs, mid = clear.predict(X_te.reshape(-1, 1), return_mid=True)
    return ivs[:, 0], ivs[:, 1], mid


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


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # ── All plots use DGP 2 ───────────────────────────────────────────────────
    X2, Y2 = dgp2(n=1000, seed=123)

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
    pcs_lo, pcs_hi, pcs_f = run_pcs(X_tr, y_tr, X_cal, y_cal, X_te)

    print("Running CQR (oracle quantiles)...")
    cqr_lo, cqr_hi = run_cqr_oracle(X_tr, y_tr, X_cal, y_cal, X_te)

    print("Running CLEAR...")
    clear_lo, clear_hi, clear_f = run_clear_model(X_tr, y_tr, X_cal, y_cal, X_te)

    print("Running additive split conformal...")
    conf_lo, conf_hi, conf_f = run_additive_conf(X_tr, y_tr, X_cal, y_cal, X_te)

    def _save(fig, name):
        fig.tight_layout()
        fig.savefig(f'{name}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {name}.png")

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


if __name__ == '__main__':
    main()
