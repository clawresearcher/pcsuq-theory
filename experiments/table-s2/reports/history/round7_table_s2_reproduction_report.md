# Round 7 Table S2 PCS-OOB Reproduction Report

Date: 2026-07-05

This report investigates why the local PCS-OOB real-data benchmark reports average coverage around 0.927 / 0.92, while PCS-UQ Table S2 reports per-dataset PCS coverage near 0.90. It also audits the local `conformal-additive` baseline.

Bottom line: the discrepancy is not fully closed, but the strongest evidence points to protocol mismatch plus B=100 vs B=1000 as major contributors. The previous local CLEAR benchmark was not using the PCS-UQ Table S2 protocol. Under the exact Table S2 external split/cap protocol, original `PCS_OOB` and local `PCS_Regression` OOB are close at B=100 on the bounded diagnostics, so a wholesale local OOB implementation bug is not the leading explanation. A single-seed B=1000 original run moved Airfoil/Energy much closer to Table S2 scale, showing B matters materially.

## Source Recovery

### Table S2 Targets

Source TeX: `/tmp/papers/pcsuq_tex/tables/pcs_vs_pcs13.tex:1-24`.

| Dataset | PCS coverage | PCS width label |
|---|---:|---:|
| Naval | 0.905 | 0.001 |
| Energy | 0.920 | 0.030 |
| Computer | 0.902 | 0.066 |
| Miami | 0.903 | 0.072 |
| Diamond | 0.902 | 0.081 |
| Insurance | 0.910 | 0.173 |
| Elevator | 0.904 | 0.118 |
| Airfoil | 0.917 | 0.133 |
| Powerplant | 0.902 | 0.129 |
| Concrete | 0.918 | 0.171 |
| Debutanizer | 0.906 | 0.187 |
| Superconductor | 0.903 | 0.167 |
| Parkinsons | 0.905 | 0.201 |
| CA | 0.904 | 0.248 |
| Kin8nm | 0.905 | 0.256 |
| QSAR | 0.903 | 0.302 |
| Protein | 0.902 | 0.491 |

### Original PCS-UQ Protocol

`/root/repos/PCS_UQ/experiments/scripts/run_regression_exp.py:92-99` does:

- External split: `train_test_split(..., train_size=train_size, random_state=seed)`.
- External train cap after the split: `X_train = X_train[:max_samples]`, default `max_samples=5000` from lines 65-73.
- `uq_method.fit(X_train, y_train)`, then predict on uncapped external `X_test`.

For `pcs_oob`, the script uses `get_pcs_methods("pcs_oob", args.seed)` at lines 252-254 and sets global `np.random.seed(args.seed)` at lines 256-257 before running.

The job script `/root/repos/PCS_UQ/experiments/scripts/submit_jobs.sh` shows:

- Seeds `777..786`: line 34.
- Train size `0.8`: line 36.
- 1 CPU task and 5 hour Slurm limit per job: lines 5-6.
- The exact call to `run_regression_exp.py`: line 133.

The parser default seed is 42 (`run_regression_exp.py:219-223`), but the visible submitted Table-style jobs use seeds 777-786. I treat 777-786 as the recovered experiment seeds.

### Original PCS_OOB Behavior

Original source: `/root/repos/PCS_UQ/src/PCS/regression/pcs_oob.py`.

Key details:

- `fit()` internally splits the capped external train pool into train/calib only for model selection: lines 48-57.
- It then trains top-k bootstraps on the full capped external train pool `X, y`: line 58.
- It calibrates multiplicative gamma on OOB intervals over that same capped external train pool: lines 59-61.
- Bootstrap indices are drawn by global `np.random.choice(...)`: lines 84-101. `bootstrap_seed = self.seed + i` is computed at line 85 but used only for optional save/load filenames, not to seed each bootstrap.
- Prediction uses all bootstrap model predictions and then applies multiplicative gamma: lines 179-201.

### Width Metric

`/root/repos/PCS_UQ/src/metrics/regression_metrics.py:40-65` defines:

- `mean_width`: raw interval width.
- `mean_width_scaled`: `mean_width / (y_true.max() - y_true.min())`.
- `get_all_metrics()` returns both.

The notebook path for the regression plots/tables selects `mean_width_scaled_mean`, while the plot/table label says "Mean Width":

- `/root/repos/PCS_UQ/experiments/notebooks/viz_reg.ipynb:88`, `:108`, `:906`, `:936`, `:943`, `:1044`.
- The plotted ylabel is `Mean Width` at `viz_reg.ipynb:1081`.

Therefore the Table S2 "Mean Width" column is the scaled-width metric, not raw width. The checked-out aggregate PKLs make this obvious by scale: Energy raw mean width is about 1.10 while scaled mean width is about 0.0302; Computer raw is about 6.54 while scaled is about 0.0661. The table values 0.030 and 0.066 cannot be raw widths.

Important caveat: the current checked-out aggregate PKLs are present but are not an exact match to every published TeX value. They match or nearly match many entries, but some scaled widths differ materially, for example Diamond, Superconductor, CA, Kin8nm, and Protein. I therefore use them as source artifacts, not as a bitwise final Table S2 source snapshot.

Original artifacts found:

- 17 files matching `/root/repos/PCS_UQ/experiments/results/regression/*/pcs_oob_train_size_0.8_agg_metrics.pkl`.
- `/root/repos/PCS_UQ/experiments/results/regression/aggregated_results/all_results_train_size_0.8.pkl`.

The joined audit artifact is `notes/pcsuq-plus/table_s2_reproduction/table_s2_targets_vs_original_aggregates.csv`.

### Split Conformal Uses Fixed XGBoost

`/root/repos/PCS_UQ/experiments/configs/regression_configs.py:30-32` constructs split conformal as `SplitConformal(model=MODELS[model_name], seed=seed)`, with default `model_name='XGBoost'`.

The model pool defines `XGBoost` as a fixed estimator in `/root/repos/PCS_UQ/experiments/configs/regression_consts.py:29-38`.

The notebook comparison explicitly references `split_conformal_XGBoost` / `Split Conformal (XGBoost)` at `viz_reg.ipynb:936-947` and `:1004-1013`.

Conclusion: the paper's split conformal baseline is fixed XGBoost, not the selected PCS model.

## Local Protocol Mismatch

The prior local CLEAR benchmark came from `notes/clear-plus/clear_plus_benchmark.py`. It does not match the PCS-UQ Table S2 protocol:

- `split_clear_paper()` does a 20% test split and then a 25% calibration split of the remaining 80%, so effective 60/20/20 train/calib/test: `notes/clear-plus/clear_plus_benchmark.py:157-185`.
- Local `pcs-oob` trains/calibrates on `train+calib` via `X_pool = vstack(train, calib)` and `pcs.calibrate(..., oob=True)`: lines 674-705.
- This is intentionally comparable to CLEAR, but it is not the Table S2 external 80/20 split with original `PCS_OOB.fit()` on the capped train pool.

The comparison artifact `notes/pcsuq-plus/table_s2_reproduction/clear_protocol_vs_table_s2.csv` shows the previous local CLEAR-protocol PCS-OOB run is above Table S2 by:

- Mean coverage delta: +0.02017.
- Mean scaled-width delta: +0.03030.
- Coverage deltas are positive for all 17 datasets, from +0.00866 to +0.05964.

Selected rows:

| Dataset | Table cov | Previous local cov | Delta | Table scaled width | Previous scaled width | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Energy | 0.920 | 0.9442 | +0.0242 | 0.030 | 0.0336 | +0.0036 |
| Computer | 0.902 | 0.9169 | +0.0149 | 0.066 | 0.0724 | +0.0064 |
| Airfoil | 0.917 | 0.9375 | +0.0205 | 0.133 | 0.1493 | +0.0163 |
| Protein | 0.902 | 0.9237 | +0.0217 | 0.491 | 0.6547 | +0.1637 |

This supports Anthony's concern: the earlier 0.927-ish local result is not a Table S2 reproduction number.

## Reproduction Harness

Added:

- `notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py`
- `notes/pcsuq-plus/table_s2_reproduction/export_table_s2_targets.py`
- `notes/pcsuq-plus/table_s2_reproduction/compare_clear_protocol_to_table_s2.py`

The harness imports the original `PCS_OOB` class directly (`reproduce_pcs_oob_table_s2.py:39-40`) and implements:

- External split and post-split cap: lines 121-138.
- PCS-UQ metric definitions, including scaled width: lines 141-151.
- Original `PCS_OOB` run with global `np.random.seed(seed)`: lines 218-260.
- Local `PCS_Regression` OOB comparator under the same external protocol: lines 263-314.

Environment/deviation notes from the harness JSON:

- Python 3.11.15, numpy 2.4.6, pandas 3.0.3, sklearn 1.9.0, xgboost 3.2.0, celer 0.7.4.
- Importing original `regression_consts.MODELS` fails in this environment because celer is incompatible with sklearn 1.9.0 (`n_alphas` passed to `LinearModelCV`), so the harness reconstructs the model pool with sklearn `LassoCV`/`ElasticNetCV` fallback and `n_jobs=1`.
- This is resource-safe and source-shaped, but not a bitwise original environment.

## Commands Run

All commands were run from `/root/repos/pcsuq-theory-private`.

Export targets and checked-out aggregates:

```bash
.venv-pcsuq-oob/bin/python notes/pcsuq-plus/table_s2_reproduction/export_table_s2_targets.py
```

Compare previous CLEAR-protocol local PCS-OOB against Table S2:

```bash
.venv-pcsuq-oob/bin/python notes/pcsuq-plus/table_s2_reproduction/compare_clear_protocol_to_table_s2.py
```

B=100, Airfoil/Energy, seeds 777-781, original and local:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
  timeout --kill-after=2m 30m \
  .venv-pcsuq-oob/bin/python notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py \
    --datasets data_airfoil data_energy_efficiency \
    --seeds 777 778 779 780 781 \
    --n-boot 100 \
    --implementations original local \
    --out notes/pcsuq-plus/table_s2_reproduction/pcs_oob_table_s2_airfoil_energy_seeds777_781_b100.csv
```

B=1000, Airfoil/Energy, seed 777, original only:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
  timeout --kill-after=2m 30m \
  .venv-pcsuq-oob/bin/python notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py \
    --datasets data_airfoil data_energy_efficiency \
    --seeds 777 \
    --n-boot 1000 \
    --implementations original \
    --out notes/pcsuq-plus/table_s2_reproduction/pcs_oob_table_s2_airfoil_energy_seed777_b1000_original.csv
```

B=100, Computer, seed 777, original and local:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
  timeout --kill-after=2m 30m \
  .venv-pcsuq-oob/bin/python notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py \
    --datasets data_computer \
    --seeds 777 \
    --n-boot 100 \
    --implementations original local \
    --out notes/pcsuq-plus/table_s2_reproduction/pcs_oob_table_s2_computer_seed777_b100.csv
```

Additive conformal smoke after patch:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
  timeout --kill-after=1m 10m \
  .venv-pcsuq-oob/bin/python notes/clear-plus/clear_plus_benchmark.py \
    --datasets data_energy_efficiency \
    --methods conformal-additive \
    --seed-indices 0 \
    --max-jobs 1 \
    --out-prefix notes/pcsuq-plus/table_s2_reproduction/conformal_additive_xgb_smoke
```

Validation:

```bash
.venv-pcsuq-oob/bin/python -m py_compile \
  notes/clear-plus/clear_plus_benchmark.py \
  notes/pcsuq-plus/table_s2_reproduction/export_table_s2_targets.py \
  notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py \
  notes/pcsuq-plus/table_s2_reproduction/compare_clear_protocol_to_table_s2.py
```

`ruff` could not be run in this environment: `ruff` was not on PATH, `python -m ruff` was unavailable, and `conda` was not on PATH.

## Diagnostic Results

### B=100, Table S2 Protocol, 5 Seeds

Artifact: `notes/pcsuq-plus/table_s2_reproduction/pcs_oob_table_s2_airfoil_energy_seeds777_781_b100_summary.csv`

| Dataset | Impl | B | Seeds | Coverage | Scaled width | Gamma |
|---|---|---:|---:|---:|---:|---:|
| Airfoil | original `PCS_OOB` | 100 | 5 | 0.9375 | 0.1467 | 1.4165 |
| Airfoil | local `PCS_Regression` OOB | 100 | 5 | 0.9316 | 0.1468 | 1.4204 |
| Energy | original `PCS_OOB` | 100 | 5 | 0.9455 | 0.0327 | 1.5799 |
| Energy | local `PCS_Regression` OOB | 100 | 5 | 0.9403 | 0.0329 | 1.5623 |

Table S2 targets: Airfoil 0.917 / 0.133, Energy 0.920 / 0.030.

Interpretation: at B=100, both original and local over-cover and over-width relative to Table S2. Original/local are close enough here that the local implementation is not the dominant explanation for the 0.927-ish prior result.

### B=1000, Table S2 Protocol, Single Seed

Artifact: `notes/pcsuq-plus/table_s2_reproduction/pcs_oob_table_s2_airfoil_energy_seed777_b1000_original_summary.csv`

| Dataset | Impl | B | Seeds | Coverage | Scaled width | Gamma |
|---|---|---:|---:|---:|---:|---:|
| Airfoil | original `PCS_OOB` | 1000 | 1 | 0.9003 | 0.1239 | 1.2426 |
| Energy | original `PCS_OOB` | 1000 | 1 | 0.9286 | 0.0305 | 1.3650 |

Table S2 targets: Airfoil 0.917 / 0.133, Energy 0.920 / 0.030.

Interpretation: B=1000 materially changed the result relative to B=100. For seed 777, Airfoil moved below the 10-seed table coverage target and Energy moved very close on scaled width. This is strong evidence that B=100 diagnostics cannot be used as paper reproduction numbers.

### Computer, B=100, Single Seed

Artifact: `notes/pcsuq-plus/table_s2_reproduction/pcs_oob_table_s2_computer_seed777_b100_summary.csv`

| Dataset | Impl | B | Seeds | Coverage | Scaled width | Gamma |
|---|---|---:|---:|---:|---:|---:|
| Computer | original `PCS_OOB` | 100 | 1 | 0.9128 | 0.0714 | 2.0674 |
| Computer | local `PCS_Regression` OOB | 100 | 1 | 0.9158 | 0.0715 | 2.0631 |

Table S2 target: Computer 0.902 / 0.066.

Interpretation: original/local again agree closely under the same protocol, while B=100 remains high relative to Table S2.

## Additive Split Conformal Patch

Finding: local `conformal-additive` used `selection.selected_models` as the base model. This made it a selected-PCS-model conformal baseline, not the paper's fixed XGBoost split conformal baseline.

Patched `notes/clear-plus/clear_plus_benchmark.py`:

- `run_conformal_additive()` now defaults to fixed XGBoost with `random_state=42`, `n_jobs=1`: lines 773-830.
- Added `--conformal-additive-model {XGBoost,xgb,selected}`, default `XGBoost`: lines 1754-1759.
- Preserved backward compatibility via `--conformal-additive-model selected`.
- Avoided unnecessary PCS selection for default fixed-XGBoost conformal-additive runs: lines 1160-1189.

Smoke artifact: `notes/pcsuq-plus/table_s2_reproduction/conformal_additive_xgb_smoke_raw.csv`.

Smoke result on Energy seed index 0:

- `model_label=XGBoost`
- `conformal_additive_model=XGBoost`
- `model_notes=additive split conformal; n_boot=None | fixed XGBoost model; matches PCS-UQ split_conformal baseline`
- Marginal coverage 0.9675, scaled width 0.0471. This smoke used the CLEAR benchmark default alpha 0.05; it was only a wiring test, not a Table S2 reproduction run.

## Root-Cause Assessment

Current evidence:

1. Protocol mismatch is definitely real. The previous local benchmark used a CLEAR-compatible 60/20/20 protocol and local train+calib OOB pool. Table S2 used external 80/20, cap-after-split, original `PCS_OOB.fit()` on the capped train pool.
2. B=100 vs B=1000 is materially important. B=100 over-covered in Airfoil/Energy/Computer diagnostics; B=1000 shifted Airfoil/Energy substantially.
3. Local OOB implementation mismatch is not the leading explanation based on bounded B=100 diagnostics. Original/local results were close under the same protocol for Airfoil, Energy, and Computer.
4. RNG/environment still matter. Original `PCS_OOB` uses global `np.random.choice`; local `PCS_Regression` seeds each bootstrap as `seed+b`. The current environment also differs from the likely paper environment because celer/sklearn compatibility forced a fallback model pool. This prevents a bitwise reproduction claim.
5. The split conformal baseline was wrong for paper comparability in the local CLEAR benchmark. It is now patched to fixed XGBoost by default.

Conclusion: do not claim the discrepancy is solved yet. The next decisive step is a full 17-dataset, 10-seed, B=1000 run using original `PCS_OOB` under the Table S2 protocol.

## Recommended Next Run

Use original `PCS_OOB`, not local `PCS_Regression`, for the Table S2 reproduction. Keep the local comparator only for smaller diagnostics.

Recommended full run:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
  timeout --kill-after=5m 48h \
  .venv-pcsuq-oob/bin/python notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py \
    --datasets \
      data_naval_propulsion data_energy_efficiency data_computer data_miami_housing \
      data_diamond data_insurance data_elevator data_airfoil data_powerplant \
      data_concrete data_debutanizer data_superconductor data_parkinsons \
      data_ca_housing data_kin8nm data_qsar data_protein_structure \
    --seeds 777 778 779 780 781 782 783 784 785 786 \
    --n-boot 1000 \
    --implementations original \
    --n-jobs 1 \
    --out notes/pcsuq-plus/table_s2_reproduction/pcs_oob_table_s2_all17_seeds777_786_b1000_original.csv
```

Resource/runtime expectation:

- This is 170 dataset-seed jobs, each with 1000 bootstraps.
- Airfoil/Energy B=1000 seed 777 took about 42-49 seconds each in this environment.
- Computer B=100 took about 40 seconds, so B=1000 could be several minutes per seed.
- Larger datasets may dominate. The original Slurm script budgeted 5 hours per dataset-seed job with 1 CPU. On a single sequential process, expect many hours and possibly more than a day. Prefer a per-dataset or per-seed job array if available.
- Keep `n_jobs=1` and the thread env caps above for local resource safety. For closest paper reproduction on a controlled machine, recreate the original dependency environment so celer imports and the original model pool can be used without fallback.

After the full run, compare against:

- Published TeX targets in `/tmp/papers/pcsuq_tex/tables/pcs_vs_pcs13.tex`.
- Current checked-out aggregate PKLs in `notes/pcsuq-plus/table_s2_reproduction/table_s2_targets_vs_original_aggregates.csv`.

