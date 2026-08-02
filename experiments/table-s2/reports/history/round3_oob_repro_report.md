# Round 3 OOB PCS-UQ+ paper-style reproduction

Date: 2026-07-03 CST  
Repo: `/root/repos/pcsuq-theory-private`  
Branch: `pcsuq-plus-experiments`  
No commit or push was made.

## What was implemented

New script:

- `notes/pcsuq-plus/oob_paper_repro.py`

It reproduces the PCS-UQ regression experiment structure using this repo's `PCS_Regression`:

- External train/test split: `train_test_split(..., train_size=0.8, random_state=seed)`.
- External train pool cap: slice capped train pool to `--max-samples 5000`, matching the original runner's placement.
- Prediction-check split inside the train pool: `test_size=--val-size`, default `0.25`, `random_state=seed`.
- Model selection: validation R2, `top_k=1` by default.
- OOB PCS calibration: train bootstraps on the full capped external train pool, then call `PCS_Regression.calibrate(X_pool, y_pool, oob=True)`.
- OOB PCS+ calibration: same bootstraps and same OOB raw intervals, with `calibration_method="multiplicative_plus"`.
- Test prediction: all bootstrap models, not OOB-only predictions.
- Same selected base model and same trained bootstrap ensemble are reused for PCS-OOB and PCS+-OOB for each dataset/seed.
- Outputs are config-hash guarded and resumable after each dataset/seed job.

Default script settings are paper-like: all 17 datasets, seeds 0-9, `--n-boot 1000`, train size 0.8, max samples 5000. Pilot runs override `--n-boot`.

Output files use a prefix:

- `<prefix>_raw.csv`
- `<prefix>_diagnostics.csv`
- `<prefix>_summary.csv`
- `<prefix>_feature_summary.csv`
- `<prefix>_selection.csv`
- `<prefix>_meta.json`
- `<prefix>_smoke.json`

## Alignment and differences

Original active code checked:

- Runner: `/root/repos/PCS_UQ/experiments/scripts/run_regression_exp.py`
- Constants: `/root/repos/PCS_UQ/experiments/configs/regression_consts.py`
- Factory: `/root/repos/PCS_UQ/experiments/configs/regression_configs.py`
- OOB class: `/root/repos/PCS_UQ/src/PCS/regression/pcs_oob.py`

The train/test split and post-split cap match the original runner.

The OOB pipeline matches the code path Anthony requested: validation split for prediction-check selection, then bootstraps on the full capped external train pool, then OOB calibration on that same pool.

One paper/code discrepancy remains explicit: the TeX mentions an even split for methods requiring calibration and also says a top-three bagged ensemble is selected by a small validation set. The active `PCS_OOB` config uses `top_k=1` and `val_size=0.25`, and Anthony explicitly requested top-1 OOB PCS/PCS+ here, so the script follows that.

Candidate models included when available:

- OLS
- Ridge
- Lasso
- ElasticNet
- RandomForest
- ExtraTrees
- AdaBoost
- MLP

Dependency skips/fallbacks in this environment:

- `celer`: missing, so the script used sklearn `LassoCV` / `ElasticNetCV` fallbacks.
- `xgboost`: missing, so XGBoost was skipped.
- `lightgbm`: missing; LightGBM was not part of the original `MODELS` dict used by the runner anyway.

All sklearn estimators are forced to `n_jobs=1` where applicable.

## Commands run

Compilation:

```bash
python -m py_compile notes/pcsuq-plus/oob_paper_repro.py regression.py methods.py
```

Lint attempt:

```bash
ruff check notes/pcsuq-plus/oob_paper_repro.py regression.py methods.py
```

Result: failed because `ruff` is not installed.

Conda check:

```bash
command -v conda || echo 'conda missing'
```

Result: `conda missing`. I used the available Python interpreter. Every experiment command below was run with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

OOB beta-zero smoke check:

```bash
timeout 5m python notes/pcsuq-plus/oob_paper_repro.py \
  --smoke-check \
  --n-boot 40 \
  --out-prefix notes/pcsuq-plus/oob_paper_repro_smoke
```

One-dataset pipeline smoke:

```bash
timeout 30m python notes/pcsuq-plus/oob_paper_repro.py \
  --datasets data_energy_efficiency \
  --seeds 0 \
  --n-boot 20 \
  --out-prefix notes/pcsuq-plus/oob_paper_repro_dataset_smoke
```

QSAR timing run:

```bash
timeout 30m python notes/pcsuq-plus/oob_paper_repro.py \
  --datasets data_qsar \
  --seeds 0 \
  --n-boot 20 \
  --out-prefix notes/pcsuq-plus/oob_paper_repro_timing_qsar
```

All-17 bounded pilot:

```bash
timeout 60m python notes/pcsuq-plus/oob_paper_repro.py \
  --seeds 0 \
  --n-boot 50 \
  --out-prefix notes/pcsuq-plus/oob_paper_repro_all17_seed0_nboot50
```

## Smoke verification

Smoke output: `notes/pcsuq-plus/oob_paper_repro_smoke_smoke.json`

Result:

- Status: pass
- `n_boot`: 40
- OOB all-NaN rows: 0
- Minimum OOB predictions per row: 9
- Finite OOB interval rows: 220 / 220
- PCS gamma: 9.645122013054788
- PCS+ gamma with `beta_grid=[0]`: 9.645122013054788
- PCS+ beta with `beta_grid=[0]`: 0.0
- Max absolute interval difference: 0.0
- Max absolute gamma difference: 0.0

This verifies that OOB PCS+ exactly recovers OOB PCS when the beta grid is `[0]`.

## Pilot results

Main pilot output prefix:

- `notes/pcsuq-plus/oob_paper_repro_all17_seed0_nboot50`

Pilot config:

- 17 datasets
- seed 0 only
- 50 bootstraps
- candidate-model prediction checking enabled
- `top_k=1`
- `val_size=0.25`
- top 5 subgroup features from `importances.csv` / `bin_df.pkl`

OOB safety:

- Max all-NaN OOB rows across datasets/methods: 0
- Minimum OOB prediction count across datasets/methods: 6
- Median OOB prediction count was 18 for every dataset.

Selected model counts across 17 datasets:

| Model | Count |
|---|---:|
| RandomForest | 10 |
| ExtraTrees | 4 |
| AdaBoost | 1 |
| MLP | 1 |
| OLS | 1 |

Mean metrics across datasets:

| Method | marginal cov | marginal width scaled | subgroup avg cov | worst subgroup cov |
|---|---:|---:|---:|---:|
| PCS-OOB | 0.9403 | 0.2837 | 0.9405 | 0.9075 |
| PCS+-OOB | 0.9236 | 0.2439 | 0.9228 | 0.8805 |
| PCS+ minus PCS | -0.0167 | -0.0399 | -0.0177 | -0.0270 |

Dataset-level improvements for PCS+ minus PCS:

| Metric | improved datasets |
|---|---:|
| marginal width scaled | 17 / 17 |
| marginal coverage | 2 / 17 |
| subgroup-average coverage | 2 / 17 |
| worst-subgroup coverage | 2 / 17 |

Warning flag: PCS+ has lower marginal width but worse worst-subgroup coverage for the same dataset/seed.

- Warning flags: 15 / 17 datasets
- Warning datasets: 15 / 17

Worst worst-subgroup regressions:

| Dataset | delta worst subgroup cov | delta subgroup avg cov | delta marginal width scaled | delta marginal cov |
|---|---:|---:|---:|---:|
| data_airfoil | -0.1250 | -0.0587 | -0.0694 | -0.0532 |
| data_qsar | -0.0545 | -0.0353 | -0.0892 | -0.0296 |
| data_kin8nm | -0.0392 | -0.0262 | -0.0387 | -0.0262 |
| data_insurance | -0.0368 | -0.0271 | -0.1061 | -0.0261 |
| data_superconductor | -0.0355 | -0.0112 | -0.0443 | -0.0111 |

Interpretation: the paper-style OOB and candidate-selection pipeline did not reverse the earlier finding. PCS+ still consistently shrinks intervals, but here it usually does so by losing marginal and subgroup coverage.

## Timing

All-17 seed-0 pilot:

- Total invocation time: 1026.3 seconds = 17.1 minutes
- Mean dataset/seed job time: 60.3 seconds
- Slowest job: QSAR, 370.1 seconds

QSAR timing details:

- `data_qsar`, seed 0, 20 bootstraps: 169.7 seconds
- `data_qsar`, seed 0, 50 bootstraps: 370.1 seconds

Crude exact-run estimate:

- The all-17 seed-0 pilot at 50 bootstraps took 17.1 minutes.
- Scaling to 1000 bootstraps is roughly 20x, so one 17-dataset seed would be about 5.7 hours.
- Scaling to 10 seeds would be about 57 hours.
- QSAR alone at 50 bootstraps took 6.2 minutes, so QSAR at 1000 bootstraps is roughly 2 hours per seed.

The exact 17 datasets x 10 seeds x 1000 bootstraps paper setting is not feasible inside the current 2-hour parent timeout.

## Recommended next run

Best bounded direct comparison:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
timeout 6h python notes/pcsuq-plus/oob_paper_repro.py \
  --seeds 0 1 2 3 4 \
  --n-boot 100 \
  --out-prefix notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100
```

This would keep the paper-like candidate selection and OOB pipeline, reduce OOB sparsity risk, and provide 85 dataset/seed comparisons. It should be resumable if run in smaller `--max-jobs` batches.

Given the negative seed-0 result, I would not spend a long run on 1000 bootstraps unless Anthony specifically wants an exact reproduction artifact rather than a decision-oriented PCS+ comparison.
