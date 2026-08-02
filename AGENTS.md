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

- **`methods.py`** — All prediction-interval methods as uniform callables `(X_train, y_train, X_calib, y_calib, X_test, alpha) -> intervals`. Exposed via `METHOD_REGISTRY`. In addition to the split methods, `clear-oob` and `clear-plus-oob` combine train and calibration rows into one non-test pool and run the standalone two-stage approximate-OOB flow; they must not be described as strict leave-one-response-out pipelines.

- **`plot.py`** — `plot_grid(df, metric, group, alphas, p_values, tau1_range, methods, theory_df, yscale, out_path)`. Plots a grid of (alpha × p) subplots vs τ₁ on a log x-axis. `METHOD_STYLES` and `THEORY_STYLES` dicts control colors/labels.

- **`simulate.py`** — Unified CLI entry point. Calls `run_simulation()` to build a tidy long-form DataFrame with columns `[alpha, p, tau1, seed, method, group, metric, value]`, then `compute_theory()` for closed-form overlays, then `plot_grid()` for each (metric, group) combo.

### TALENT benchmark data contract

- **`talent_dataset_adapter.py`** — Validates/coerces TALENT regression arrays, preserves source-partition row IDs, replaces categorical missingness with `___null___`, and globally discovers PCS drop-first one-hot levels from all feature rows without labels. Numeric NaNs remain raw until `transform_talent_regression_dataset()` fits means on the declared role: the seed-specific outer 80% for main, or official train for sensitivity; all-NaN fit columns use TALENT's zero fallback.

- **`notes/unified-uq/talent100/inventory_talent.py`** — Deterministically inventories TALENT metadata directories. Inventory schema v3 simulates all ten main 80/20 roles plus the seed-777 official sensitivity, including role-fitted imputation and split hashes. Production requires exactly 100 valid regressions; runner/aggregation paths revalidate and bind the inventory.

- **`notes/unified-uq/talent100/validate_overlap.py`** — Checks explicitly mapped TALENT/PCS overlaps using scalar-target summaries and exact feature/feature-target row-multiset hashes. Missing local candidates are reported as unavailable; equal feature rows with different targets and ambiguous/vector targets fail.

- **`notes/unified-uq/talent100/talent_oob_benchmark_runner.py`** — Atomic seven-method runner with distinct `--protocol-family main|official_sensitivity` artifact roots and completeness gates. Main pools all official rows then uses literal sklearn seeded 80/20 splits; sensitivity keeps official train+val/test at seed 777. Production uses prediction-only model-discarding center/aleatoric paths and binds role preprocessing, row identities, compact reconstruction, and inventory v3. Low-B or forced-coverage jobs remain nonproduction.

- **Historical PCS CSV feature scope** — `experiments/aligned-oob-17/oob_pilot_runner.py::load_dataset` defaults to `feature_policy="all_x_csv_columns"` for all datasets. The old five-feature computer run is available only as the explicit `legacy_computer_top5_ablation` policy and must not be used as the default benchmark feature scope.

### Theory

- **`theory.py`** — Closed-form interval lengths and subgroup coverage. Key functions:
  - `length_pcs(alpha, p, tau0, tau1)` / `length_conformal(alpha, p, tau0, tau1)` / `length_linreg(alpha, p, tau0, tau1)` — marginal average lengths
  - `length_cov_pcs_subgroups(alpha, p, tau0, tau1)` → `(l0, l1, cov0, cov1)` — per-group lengths and coverages
  - `length_cov_conformal_subgroups(alpha, p, tau0, tau1)` → same shape
  - `relative_length()`, `length_pcs_general()`, `length_conformal_general()`, `relative_length_general()` — general (non-Gaussian) variants using arbitrary `scipy.stats.Mixture` distributions
  - `relative_length_grid(alpha, ps, tau1s, tau0=1.0)` → `(P×T)` array — vectorized relative lengths over a grid of p and τ₁ values using numpy bisection

### Method implementations

- **`component_bundle.py`** — In-memory `SharedEpistemicBundle` fitter for aligned comparisons. It supports legacy retained models and `predictions_only_model_discarding`, which fits each clone, stores the same float64 pool/test predictions, and discards the model while preserving indices, OOB masks/counts, seeds, reductions, and hashes.
  `fit_shared_epistemic_oob_bundle()` is the full-pool variant: it has no calibration arrays or synthetic calibration row IDs and uses OOB pool reductions plus all-model test reductions.

- **`benchmark_protocol.py`** — Typed protocol/method/result labels, frozen validated in-memory split `BenchmarkManifest` and full-pool `OobBenchmarkManifest`, manifest-to-bundle row/config identity checks, and strict paired regression metrics. The OOB schema declares score rows equal to fit-pool rows and screening rows separately. It implements no dataset loading, benchmark execution, serialization, or cache.

- **`experiments/aligned-oob-17/oob_pilot_runner.py`** — The sole aligned practical two-stage-OOB runner. The historical filename is retained for the frozen TALENT symlink. It uses an uncapped 80/20 outer split, a temporary 75/25 learner-screening split, one shared center bundle, one shared 3×B_al aleatoric collection, and six paired policies. It writes compact reconstructable components and records `two_stage_oob=true`, `strict_response_exclusion=false`.

- **`experiments/aligned-oob-17/collect.py`** — Concise collector for the 170 dataset-seed job CSVs. `split-conformal/run.py` handles both the 50/50 primary and 75/25 sensitivity through `--inner-train-fraction`.

- **`regression.py`** — Backward-compatible `PCS_Regression` factory. Additive calls map to the exact additive `RegressionUQ` preset; explicit `legacy_additive_binary` and PCS `legacy_binary` modes retain historical behavior.

- **`linregmulti.py`** — `LinRegMultiplicative` class: linear regression (no intercept), Gaussian prediction intervals via hat matrix, multiplicative calibration via binary search on gamma. Methods: `train()`, `calibrate()`, `predict()`.

- **`unified_uq.py`** — `RegressionUQ`, the shared PCS/PCS+/CLEAR/CLEAR+ engine plus explicit `additive`, `studentized`, and `clear-aleatoric` presets. Methodological score calibration uses an exact Decimal-backed direct order statistic; `legacy_numpy_higher` preserves source CLEAR/local historical equivalence and PCS `legacy_binary` preserves paper parity. `calibrate_from_bundle()` handles split artifacts and `calibrate_oob_from_bundle()` handles full-pool OOB score rows. Bundle-native CLEAR can retain raw aleatoric OOB/test predictions; `clear-aleatoric` fixes lambda=1, beta=0 and zero epistemic-radius contribution. Standalone CLEAR split/approximate-OOB paths remain backward compatible.

- **`clear.py`** — Backward-compatible `CLEAR_Regression` factory for `RegressionUQ`. The familiar OOB flow is `CLEAR_Regression(..., calibration_mode="oob").train(X_pool, y_pool).calibrate(X_pool, y_pool)`. Split/OOB mismatches and a different calibration pool fail loudly. External `calibrate_from_components` remains the split/external component API.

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
