# Round 3 Source/Protocol Audit: CLEAR/CLEAR+

Date: 2026-07-04  
Scope: source/protocol audit only. No new benchmark fitting was run.

## Executive Conclusion

The official CLEAR code is a real Python implementation and should be the reference target for the next round, but it is not runnable in the current PCS-UQ working environment as-is. Two immediate blockers are source-path shadowing by this repo's `clear.py` and missing hard import dependencies, especially `torch`. The full official real-data rerun also requires PCS model pickles that are not present locally except for a demo Parkinsons pickle.

The width-reduction question is genuinely ambiguous. PCS_UQ and CLEAR both compute normalized widths as mean interval width divided by the test-response range, then average per-dataset/per-seed outputs with simple means. But the published percentage reductions use multiple denominators in different places. The safest reporting protocol is to show side-by-side definitions rather than one headline number.

Recommended next bounded round: build an official-equivalence harness first, using the official demo PCS pickle or fixed arrays, and only then patch any runner/benchmark path. Do not resume the large CLEAR+ benchmark until this equivalence target is settled.

## Commands Run

All commands were source/file inspection or artifact-only summaries:

- `git status --short --branch`
- `git -C /root/repos/clear-official rev-parse HEAD`
- `git -C /root/repos/PCS_UQ rev-parse HEAD`
- `rg`, `find`, `nl -ba`, and small `python`/`pandas` one-off readers over source files, TeX files, and existing CSV artifacts.
- Two import probes with `timeout 2m`, thread env vars, and `PYTHONPATH=/root/repos/clear-official/src`.
- A pickle-key probe of `/root/repos/clear-official/models/demo/data_parkinsons_pcs_results_95.pkl` with `timeout 30s`.

No all-dataset model fitting, package installation, commit, or push was performed.

## A. Official CLEAR Runnable/Portable Status

### Source-Backed Findings

- Official CLEAR repo inspected at `/root/repos/clear-official`, commit `9b3c0ea3de76358906dfc4448646b4a9c432f632`.
- Official requirements are pinned and materially different from the current local uv environment: `numpy==1.26.4`, `pandas==2.2.3`, `scikit_learn==1.6.1`, `quantile-forest==1.4.0`, `xgboost==2.1.4`, `pygam==0.9.1`, plus `torch==2.6.0`, `catboost==1.2.8`, `openml==0.15.0`, etc. See `/root/repos/clear-official/requirements.txt:1`.
- Running an official import probe from this repo failed first because local `/root/repos/pcsuq-theory-private/clear.py` shadows the official package name `clear`.
- Running the same import probe from `/tmp` with `PYTHONPATH=/root/repos/clear-official/src` failed with `ModuleNotFoundError: No module named 'torch'`. The hard path is `/root/repos/clear-official/src/clear/__init__.py:3` importing `.clear`, `/root/repos/clear-official/src/clear/clear.py:40` importing `SimultaneousQuantileRegressor`, and `/root/repos/clear-official/src/clear/models/general.py:1` importing `torch`.
- The repo contains full result CSVs under `/root/repos/clear-official/results/`, but only one demo PCS model pickle under `/root/repos/clear-official/models/demo/`. The models README says full trained PCS ensemble models are retrieved via a Google Drive link, while the repo includes only the demo Parkinsons pickle (`/root/repos/clear-official/models/README.md:1` and `:6`).

### Official Real-Data Pipeline

The official pipeline is not the same as our local approximation.

- PCS precomputation creates per-dataset pickles. Standard split is 80% train-val / 20% test, then 75% / 25% within train-val, giving 60% train / 20% val-calib / 20% test (`/root/repos/clear-official/src/pcs/train_pcs_quantile.py:96` and `:120`). Conformalized mode uses 60% train / 10% val / 10% calib / 20% test (`:99`).
- Variant A PCS quantile candidates are QRF and QXGB, with ExpectileGAM added if the GAM smoothing search converges (`/root/repos/clear-official/src/pcs/train_pcs_quantile.py:140`). Variant B is QXGB-only (`:141`). Mean-predictor PCS is in `train_pcs_mean.py`.
- PCS stores raw intervals, calibrated intervals, top model names, model performance scores, and GAM parameters in the pickle (`/root/repos/clear-official/src/pcs/train_pcs_quantile.py:257`).
- The real-data benchmark loads `models_dir / f"{dataset_key}_pcs_results_{coverage}.pkl"` (`/root/repos/clear-official/src/experiments/benchmark_real_data.py:469`) and reuses validation as calibration in standard mode (`:543`).
- Official CLEAR gets the top PCS model from the pickle (`/root/repos/clear-official/src/experiments/utils.py:120`), mapping QRF -> `rf`, QXGB -> `xgb`, ExpectileGAM -> `qgam` (`:145`).
- Official CLEAR fits aleatoric models on train data, optionally on residuals, using PCS median predictions when residual mode is active (`/root/repos/clear-official/src/experiments/benchmark_real_data.py:235`; wrapper at `:1245`).
- CLEAR calibration uses external PCS raw epistemic intervals plus the fitted aleatoric intervals (`/root/repos/clear-official/src/experiments/benchmark_real_data.py:296`), and test prediction passes external PCS and aleatoric dictionaries into `CLEAR.predict` (`:1411`).

### Official CLEAR Algorithm Details

- Lambda grid defaults to `np.concatenate((np.linspace(0, 0.09, 10), np.logspace(-1, 2, 4001)))` (`/root/repos/clear-official/src/clear/clear.py:90`).
- Residual aleatoric mode subtracts epistemic medians at fit time (`/root/repos/clear-official/src/clear/clear.py:318`) and adds epistemic predictions back at predict time (`:528`).
- Residual prediction always augments features with epistemic predictions (`/root/repos/clear-official/src/clear/clear.py:451`).
- Multiple aleatoric model types are supported and bootstrapped (`/root/repos/clear-official/src/clear/clear.py:365`; fitting loop at `:401`).
- Calibration combines deviations as aleatoric + lambda * epistemic (`/root/repos/clear-official/src/clear/clear.py:583`), computes conformal scores (`:596`), chooses gamma by the adjusted conformal quantile (`:713`), and in the default mode searches lambdas to minimize two-sided pinball loss (`:793`).
- Prediction recomputes deviations from external or fitted predictions and returns `median_epistemic +/- gamma * combined_devs` (`/root/repos/clear-official/src/clear/clear.py:943` and `:1018`).

## Local Approximation vs Official CLEAR

Equivalent or close:

- Local `clear.py` uses the same paper lambda grid (`/root/repos/pcsuq-theory-private/clear.py:30`).
- Local calibration uses the same conformal quantile adjustment formula (`/root/repos/pcsuq-theory-private/clear.py:84`) and optimizes pinball loss over lambda (`:464`).
- Local residual aleatoric mode fits on `y - fhat_train` (`/root/repos/pcsuq-theory-private/clear.py:344`).
- Local aleatoric lower/median/upper are aggregated by median across bootstraps (`/root/repos/pcsuq-theory-private/clear.py:401`).

Mismatches:

- Official CLEAR consumes external PCS raw intervals and PCS-selected top model info. Local `CLEAR_Regression` fits its own epistemic bootstrap ensemble inside the same object and does not consume official PCS pickles (`/root/repos/pcsuq-theory-private/clear.py:330`).
- Official residual prediction always augments features with epistemic predictions and adds the PCS median back to residual quantile predictions (`/root/repos/clear-official/src/clear/clear.py:451` and `:528`). Local augmentation is optional (`/root/repos/pcsuq-theory-private/clear.py:381`) and local residual quantile predictions are used as residual widths around the epistemic median rather than reconstructed raw aleatoric quantiles (`:416`).
- Official variant A can select QRF, QXGB, or ExpectileGAM from PCS. The round-2 local run used a single qrf/qrf approximation (`/root/repos/pcsuq-theory-private/notes/clear-plus/clear_plus_benchmark.py:471`).
- Local CLEAR+ adds beta into combined deviations (`/root/repos/pcsuq-theory-private/clear.py:442`), which is our extension, not official CLEAR.
- Official default dataset list includes `data_ailerons`, `data_allstate`, and `data_sulfur`, and disables `data_diamond` (`/root/repos/clear-official/src/experiments/benchmark_real_data.py:1488`). The local CLEAR+ medium run completed a different 12-dataset subset and includes `data_diamond`.

## B. Width Metrics and Aggregation

### CLEAR Source

Metric definitions:

- `MPIW` is mean interval width (`/root/repos/clear-official/src/clear/metrics.py:71`).
- `NIW` is `MPIW / (max(y_true) - min(y_true))`, falling back to raw width if the range is zero (`/root/repos/clear-official/src/clear/metrics.py:89`).
- `NCIW` is test-calibrated NIW: it finds the smallest test scaling factor reaching target coverage, then multiplies base NIW by that factor (`/root/repos/clear-official/src/clear/metrics.py:352` and `:420`).
- `evaluate_intervals` emits PICP, NIW, MPIW, QuantileLoss, ExpectileLoss, CRPS, IntervalScoreLoss, AUC, and NCIW (`/root/repos/clear-official/src/clear/metrics.py:487`).

Aggregation:

- The benchmark writes long CSV rows `Dataset, Method, Metric, Seed, Value` for each seed (`/root/repos/clear-official/src/experiments/benchmark_real_data.py:140`).
- Table generation computes simple mean and std over numeric seed values per dataset/method/metric (`/root/repos/clear-official/docs/scripts/combine_real_benchmark_results.py:398` and `:405`). It does not sample-weight across test sizes.
- The main PCS/CQR table is one row per dataset; there is no single all-dataset aggregate in those TeX tables (`/root/repos/clear-official/docs/scripts/combine_real_benchmark_results.py:489`).
- CLEAR plot normalization computes `method_mean / clear_mean` per dataset, and `relative_improvement = (method_mean - clear_mean) / clear_mean * 100` (`/root/repos/clear-official/docs/scripts/plot_real_benchmark_results.py:191`). The inset averages these per-dataset values after filtering relative improvements above 300% (`:489` and `:500`).
- Other CLEAR scripts use a different denominator. The DE/SQR percentage script computes lower-is-better improvement as `(comparator - CLEAR) / abs(comparator) * 100` per dataset-run and averages those records (`/root/repos/clear-official/docs/scripts/combine_improved_de_sqr_percentage.py:90` and `:113`). The UACQR table script computes `(baseline_mean - clear_mean) / abs(baseline_mean) * 100` after per-dataset seed means (`/root/repos/clear-official/docs/scripts/generate_tables.py:918` and `:922`).

Important ambiguity:

- The CLEAR manuscript says average NCIW relative increases of PCS, ALEATORIC, and ALEATORIC-R are 17.5%, 28.3%, and 3% (`/root/.hermes/user-files/pcsuq-clear-reference-tex/reference_tex/clear/main.tex:347`).
- Recomputing from official standard variant A NCIW CSVs gives PCS-EPISTEMIC 17.493% under the plot-script denominator `(PCS - CLEAR) / CLEAR`, but ALEATORIC is 46.161% under that same definition. ALEATORIC is 28.621% under ratio-of-means with comparator denominator `(mean(ALEATORIC) - mean(CLEAR)) / mean(ALEATORIC)`. This looks internally inconsistent or at least under-specified, so we should not report one CLEAR paper-matching percentage without naming the denominator.

### PCS_UQ Source

Metric definitions:

- `mean_width` is `mean(abs(upper - lower))`; scaled width is divided by `abs(y_true.max() - y_true.min())` (`/root/repos/PCS_UQ/src/metrics/regression_metrics.py:40`).
- `get_all_metrics` returns coverage, mean width, median width, and scaled versions (`/root/repos/PCS_UQ/src/metrics/regression_metrics.py:58`).
- Subgroup scaled widths are recomputed using the global test-response range, not each subgroup's range (`/root/repos/PCS_UQ/experiments/scripts/run_regression_exp.py:33` and `:58`).

Aggregation:

- Regression runs split 80% train / 20% test, truncate training to `max_samples=5000`, and leave test full-size (`/root/repos/PCS_UQ/experiments/scripts/run_regression_exp.py:65` and `:92`).
- Per-run metrics are evaluated on the test set and saved (`/root/repos/PCS_UQ/experiments/scripts/run_regression_exp.py:100`).
- `agg_results` computes simple mean/std over seed metrics for each dataset and method (`/root/repos/PCS_UQ/experiments/scripts/run_regression_exp.py:196`).
- The standalone aggregation script fixes seeds 777-786 and also uses column-wise simple mean/std (`/root/repos/PCS_UQ/experiments/scripts/agg_results.py:12` and `:27`).
- The paper TeX states that interval width is normalized by test-response range and results are averaged across 10 train-test splits (`/root/.hermes/user-files/pcsuq-clear-reference-tex/reference_tex/pcsuq/sections/regression_results.tex:65`).
- The PCS_UQ visualization notebook uses `mean_width_scaled_mean` and computes per-dataset improvement as `((other_value - pcs_oob_value) / other_value) * 100` (`/root/repos/PCS_UQ/experiments/notebooks/viz_reg.ipynb:943` and `:953`). That is comparator-denominator percentage reduction.

## C. Width-Reduction Definitions to Report

For any method A (baseline/comparator) and method B (candidate), with lower width better:

| Definition | Formula | Source match |
| --- | --- | --- |
| Ratio of simple means, baseline denominator | `(mean(A) - mean(B)) / mean(A)` | Useful aggregate; matches CLEAR UACQR/DE style denominator when A is baseline, but with dataset means instead of raw dataset-run records. |
| Mean of per-dataset ratios, baseline denominator | `mean_d((A_d - B_d) / A_d)` | PCS_UQ inset-style denominator when A is comparator; also robust to dataset scale after NIW/scaled width. |
| CLEAR plot denominator | `mean_d((A_d - B_d) / B_d)` if B is CLEAR | Source-backed for CLEAR PCS/CQR normalized plots. |
| Test-sample-weighted ratio of means | `(sum n_d A_d / sum n_d - sum n_d B_d / sum n_d) / (sum n_d A_d / sum n_d)` | Not identified in either paper; useful sensitivity check only. |
| Per-seed ratio then average | `mean_s((mean_d A_{d,s} - mean_d B_{d,s}) / mean_d A_{d,s})` | Not identified as paper default; useful for seed-stability. |

Recommendation: final reports should show at least denominator-baseline and denominator-candidate percentages side-by-side. If we use paper language, label it explicitly:

- PCS_UQ-style percentage reduction: comparator denominator, per-dataset ratios on `mean_width_scaled_mean`.
- CLEAR PCS/CQR plot-style relative increase over CLEAR: CLEAR denominator, per-dataset ratios on NCIW.
- CLEAR UACQR/DE-style improvement: comparator denominator.

## Artifact-Only Width-Reduction Calculations

These are calculations from existing artifacts only; no model fitting was run.

### Local CLEAR/CLEAR+ Partial Medium Run

Artifact: `notes/clear-plus/medium_all17_seed0_qrf_nboot20_raw.csv`; completed 12 datasets, one seed, marginal `group_type == all`, metric `mean_width_scaled`. B is CLEAR+ and A is CLEAR.

| Definition | CLEAR width | CLEAR+ width | Reduction |
| --- | ---: | ---: | ---: |
| Ratio of simple means, CLEAR denominator | 0.203231 | 0.201662 | 0.772% |
| Mean of per-dataset ratios, CLEAR denominator | - | - | 0.446% |
| Test-sample-weighted ratio of means | 0.131322 | 0.131090 | 0.177% |
| Per-seed ratio then average | - | - | 0.772% |
| Mean per-dataset ratios, CLEAR+ denominator | - | - | 0.471% |

Interpretation: CLEAR+ barely changes this partial approximation; only `data_airfoil` selected nonzero beta in the completed portion.

### PCS_UQ OOB Round 4 PCS+OOB vs PCS-OOB

Artifact: `notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv_raw.csv`; 17 datasets, 5 seeds, marginal rows, `mean_width_scaled`. B is PCS+OOB and A is PCS-OOB.

| Definition | PCS-OOB width | PCS+OOB width | Reduction |
| --- | ---: | ---: | ---: |
| Ratio of simple means, PCS-OOB denominator | 0.204423 | 0.190075 | 7.019% |
| Mean of dataset-seed ratios, PCS-OOB denominator | - | - | 7.286% |
| Test-sample-weighted ratio of means | 0.123381 | 0.118273 | 4.141% |
| Per-seed ratio then average | - | - | 6.985% |
| Mean dataset-seed ratios, PCS+OOB denominator | - | - | 8.403% |

Dataset-means-first variants: ratio of simple dataset means = 7.019%; mean of per-dataset ratios = 7.485%.

### PCS Split Real-All17 PCS+ vs PCS

Artifact: `notes/pcsuq-plus/real_all17_raw.csv`; 17 datasets, 5 seeds, marginal rows, `mean_width_scaled`. B is PCS+ and A is PCS.

| Definition | PCS width | PCS+ width | Reduction |
| --- | ---: | ---: | ---: |
| Ratio of simple means, PCS denominator | 0.292230 | 0.269721 | 7.702% |
| Mean of dataset-seed ratios, PCS denominator | - | - | 7.700% |
| Test-sample-weighted ratio of means | 0.209037 | 0.195435 | 6.507% |
| Per-seed ratio then average | - | - | 7.702% |
| Mean dataset-seed ratios, PCS+ denominator | - | - | 8.576% |

Dataset-means-first variants: ratio of simple dataset means = 7.702%; mean of per-dataset ratios = 7.703%.

### Official CLEAR Standard Variant A NCIW

Artifact: `/root/repos/clear-official/results/standard/qPCS_all_10seeds_all/benchmark_results_*_95.csv`; 17 datasets, 10 seeds, metric `nciw`. B is CLEAR and A is listed comparator.

| Comparator A | Ratio of simple means, A denominator | Mean per-dataset ratios, A denominator | Per-seed ratio then average, A denominator | CLEAR plot-style mean per-dataset ratios, CLEAR denominator |
| --- | ---: | ---: | ---: | ---: |
| ALEATORIC (`cqr`) | 28.621% | 20.804% | 28.602% | 46.161% |
| PCS-EPISTEMIC (`pcs`) | 14.626% | 13.336% | 14.357% | 17.493% |
| ALEATORIC-R (`cqr_residual`) | 3.626% | 2.716% | 3.588% | 2.952% |

This table explains the ambiguity: "17.5%" matches the CLEAR-denominator plot-style PCS number, while "28.3%" is much closer to a comparator-denominator aggregate for ALEATORIC.

## D. Minimal Official-Equivalence Harness Plan

Feasible harness without heavy compute:

1. Run from outside `/root/repos/pcsuq-theory-private` or import by file path to avoid local `clear.py` shadowing the official `clear` package.
2. Use a clean env matching `/root/repos/clear-official/requirements.txt`, or make a temporary local-only patch that lazy-imports `SimultaneousQuantileRegressor` so QRF/QXGB paths do not require `torch`.
3. Load `/root/repos/clear-official/models/demo/data_parkinsons_pcs_results_95.pkl`. A no-model probe confirmed it has 10 runs and `run_0` includes `x_train`, `y_train`, `x_val`, `y_val`, `x_test`, `y_test`, `val_intervals_raw`, `test_intervals_raw`, `test_intervals`, `top_model_names=['QRF']`, and `model_performances`.
4. Use `run_0`, but downsample rows before fitting aleatoric models, e.g. 50 train / 30 validation / 30 test, `n_bootstraps=2`, `n_jobs=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `timeout 2m`.
5. First harness layer should not fit models at all: pass fixed arrays directly into `official_clear.CLEAR.calibrate(...)` and `predict(..., external_epistemic=..., external_aleatoric=...)`, and compare against a local pure function implementing official formulas. This isolates lambda/gamma/interval math.
6. Second layer should fit official QRF aleatoric with the demo split and compare against a patched local wrapper. This tests residual feature augmentation and add-back behavior.

Smallest next command after env/import fix:

```bash
cd /tmp
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=/root/repos/clear-official/src \
timeout 2m /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python \
  /root/repos/pcsuq-theory-private/notes/clear-plus/<equivalence_harness>.py
```

Current blocker before that command: official `clear` import requires `torch` in the current uv environment.

## E. Recommendation for Next Round

Do not resume heavy CLEAR+ benchmarking yet.

Next bounded round should be:

1. Create `notes/clear-plus/official_equivalence_harness.py`.
2. Avoid package-name shadowing and either use an env with official pinned requirements or apply a local, non-committed lazy-import shim for SQR/torch.
3. Validate official calibration/prediction math on fixed arrays against a small local reference implementation.
4. Validate official demo-pickle QRF residual behavior on a tiny downsample with `n_bootstraps=2`, `n_jobs=1`, and strict `timeout`.
5. Only if those pass, patch the local CLEAR+ runner to optionally consume official PCS pickles and official aleatoric data flow.

After that, the cheaper benchmark variant should be official-aligned but bounded: one or two datasets, one seed, top model from the official demo or regenerated PCS pickle, and the same artifact table above as the reporting format. Only then should we consider a larger CLEAR+ run.
