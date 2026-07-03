# AGENTS.md

This file provides guidance to agents when working with code in this repository.

## Project Overview

Research codebase comparing **PCS/PCSI (Prediction Intervals with Subgroup Uncertainty Quantification)** against conformal prediction methods in regression settings with heteroscedastic noise (two groups with different noise levels).

## Running Scripts

No build system. Scripts are run directly:

Use `conda` with the environment `pcsuq` to run python scripts. When using ruff, no need to use the conda environment.

```bash
# Primary unified entry point (replaces twogroup-finite.py / twogroup-poisson-asymp.py)
python simulate.py [--dgp gaussian|poisson] [--n N] [--n-test N] [--n-reps N] \
    [--train-frac F] [--p-grid ...] [--tau1-grid logspace:start:stop:num] \
    [--alphas ...] [--methods pcs,conformal,studentized,studentized-linear] \
    [--no-theory] [--n-jobs N] [--name NAME] [--seed N] [--results-file FILE]
# Saves results.csv, params.yaml, run.sh, and PNG plots to results/<name>/
# Default name: results/<timestamp>/ (new timestamped folder per run)
# --train-frac splits --n into train/calib (default 0.5); --n-test is separate test set

# Extrapolation experiment: visualizes PI behavior outside training range across 6 DGPs × 8 methods
python extrapolation.py [--n N] [--train-frac F] [--seed N] [--alpha F] \
    [--dgps ...] [--methods ...] [--out-dir DIR]
# Saves one PNG per DGP to --out-dir (default: figs/extrapolation/)

# Qualitative progressive plots (slideshow-friendly, group-1 length vs tau1)
# Two sets of 5 PNGs in figs/qual/: set1_01-05 (large n) and set2_01-05 (small n)
# Caches simulation results in figs/qual/sim_large.csv and sim_small.csv
python qual_plots.py

python rel_lengths_plot.py   # relative-length analysis across datasets (requires ../PCS_UQ/experiments/data/regression/)
python snr.py                # SNR utility (requires ../PCS_UQ/experiments/data/regression/)

# Illustrative example plots (replicates first_plot_generation.R + additive conformal)
# Three side-by-side subplots saved to simple_example.pdf / simple_example.png
python simple_example.py

# Legacy scripts (still present, but superseded by simulate.py)
python twogroup-finite.py
python twogroup-poisson-asymp.py
```

Dependencies: `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`

## Checking and linting

Use `ruff check` for static code checking

## Architecture

### Core modules (new)

- **`dgp.py`** — Data-generating processes. `make_gaussian(n, p, tau0, tau1, snr, seed)` and `make_poisson(n, p, tau0, tau1, seed)`. Exposed via `DGP_REGISTRY = {'gaussian': ..., 'poisson': ...}`. Both return `(X, Y)` where `X[:, 0]` is intercept and `X[:, 1]` is group indicator.

- **`methods.py`** — All prediction-interval methods as uniform callables `(X_train, y_train, X_calib, y_calib, X_test, alpha) -> intervals`. Exposed via `METHOD_REGISTRY`. Methods: `pcs`, `conformal`, `studentized` (poly-degree-2 SD estimator), `studentized-linear` (linear SD estimator), `simple` (per-group Gaussian), `linreg`.

- **`plot.py`** — `plot_grid(df, metric, group, alphas, p_values, tau1_range, methods, theory_df, yscale, out_path)`. Plots a grid of (alpha × p) subplots vs τ₁ on a log x-axis. `METHOD_STYLES` and `THEORY_STYLES` dicts control colors/labels.

- **`simulate.py`** — Unified CLI entry point. Calls `run_simulation()` to build a tidy long-form DataFrame with columns `[alpha, p, tau1, seed, method, group, metric, value]`, then `compute_theory()` for closed-form overlays, then `plot_grid()` for each (metric, group) combo.

### Theory

- **`theory.py`** — Closed-form interval lengths and subgroup coverage. Key functions:
  - `length_pcs(alpha, p, tau0, tau1)` / `length_conformal(alpha, p, tau0, tau1)` / `length_linreg(alpha, p, tau0, tau1)` — marginal average lengths
  - `length_cov_pcs_subgroups(alpha, p, tau0, tau1)` → `(l0, l1, cov0, cov1)` — per-group lengths and coverages
  - `length_cov_conformal_subgroups(alpha, p, tau0, tau1)` → same shape
  - `relative_length()`, `length_pcs_general()`, `length_conformal_general()`, `relative_length_general()` — general (non-Gaussian) variants using arbitrary `scipy.stats.Mixture` distributions
  - `relative_length_grid(alpha, ps, tau1s, tau0=1.0)` → `(P×T)` array — vectorized relative lengths over a grid of p and τ₁ values using numpy bisection

### Method implementations

- **`regression.py`** — `PCS_Regression` class: bootstrap ensemble training with OOB indices, multiplicative or additive calibration, optional SD estimator for studentized intervals. Methods: `train()`, `calibrate()`, `predict()`.

- **`linregmulti.py`** — `LinRegMultiplicative` class: linear regression (no intercept), Gaussian prediction intervals via hat matrix, multiplicative calibration via binary search on gamma. Methods: `train()`, `calibrate()`, `predict()`.

- **`clear.py`** — Self-contained `CLEAR_Regression` class. Epistemic component: `n_bootstraps` RF models fitted on bootstrap samples, aggregated to (median, lower, upper) quantiles over the ensemble. Aleatoric component: `n_bootstraps` QRF models (via `quantile_forest.RandomForestQuantileRegressor`) for each of the three quantile levels, aggregated by median. Calibration: grid search over lambda (epistemic/aleatoric mixing weight), for each lambda computes conformal gamma, picks the (lambda, gamma) pair minimising pinball loss. Usage: `from clear import CLEAR_Regression`. API: `train(X, y)` / `calibrate(X, y)` / `predict(X, return_mid=False)`.

- **`clear-code/`** — Original full CLEAR implementation (retained for reference). Not imported by any active script.

### Illustrative example

- **`simple_example.py`** — Three-panel figure replicating `first_plot_generation.R`. Panel 1: conceptual epistemic vs aleatoric uncertainty (DGP: X~t(10)). Panel 2: PCS (via `PCS_Regression`, n_boot=50), CQR (via `run_cqr` with polynomial features), and CLEAR (via `CLEAR_Regression`) on the t(15) DGP. Panel 3: additive split conformal (via `PCS_Regression`, n_boot=None, additive calibration) on the same DGP.

- **`mfb.py`** — `ModelFreeBootstrap` class: Algorithm 2.1 from the model-free bootstrap paper, kernel density estimation for conditional CDFs. Methods: `estimate_conditional_cdf()`, `compute_ranks()`, `predict()`, `prediction_interval()`.

### Extrapolation experiment

- **`extrapolation.py`** — Standalone script visualizing PI behavior outside training range. Six DGPs (`linear-const`, `quad-const`, `linear-shrink`, `quad-shrink`, `linear-grow`, `quad-grow`) × ten methods (`pcs_linear`, `pcs_quadratic`, `pcs_rf`, `pcs_histgb`, `conformal_linear`, `studentized_rf`, `studentized_linear`, `studentized_quad`, `mfb`, `wls_linear`). Most methods wrap `PCS_Regression`; `mfb` wraps `ModelFreeBootstrap` (combines train+calib, B=50 bootstrap replicates per test point); `wls_linear` is classical WLS with a linear SD estimator and Gaussian PIs (no conformal calibration). One figure per DGP saved to `figs/extrapolation/`. Has its own `DGP_REGISTRY` and `METHOD_REGISTRY` (separate from `dgp.py`/`methods.py`).

### Analysis / legacy

- **`rel_lengths_plot.py`** — Empirical relative-length analysis on real datasets; fits RF to pick the most important feature, splits into groups by quantile, computes per-group SDs and empirical relative lengths.
- **`twogroup-finite.py`** / **`twogroup-poisson-asymp.py`** — Original monolithic experiment scripts, now superseded by `simulate.py` + the module layer.
- **`snr.py`** — SNR utility; has a known `import os` missing and out-of-order `RandomForestRegressor` import.

## Plans

- **`plan/refactor-simulation.md`** — Complete: `simulate.py`, `dgp.py`, `methods.py`, and `plot.py` all exist.
- **`plan/extrapolation-experiment.md`** — Complete: `extrapolation.py` implements all DGPs, methods, and plots described there.
