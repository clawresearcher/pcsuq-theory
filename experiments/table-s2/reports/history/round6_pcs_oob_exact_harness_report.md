# Round 6 PCS-OOB exact harness report

Date: 2026-07-04

Branch: `pcsuq-plus-experiments`

No commit or push was made.

## Executive answer

The harness does **not** support a local PCS-OOB interval/calibration implementation bug for fixed-model comparisons. For all fixed XGBoost and RandomForest jobs run under the original bootstrap RNG stream, original `PCS_OOB` and local `PCS_Regression` matched with `max_abs_interval_diff_original_vs_local = 0.0`.

The low-`B`/protocol hypothesis is confirmed on airfoil. With paper seeds `777..786`, fixed XGBoost, original RNG, and `B=1000`, the harness exactly reproduced the original airfoil aggregate comparator: coverage `0.922259` and scaled width `0.134421`. At lower `B`, airfoil was more conservative: `0.932226` at `B=100` and `0.928571` at `B=300`.

Naval is not explained by low `B`. Fixed XGBoost overcovered badly at `B=100`, `300`, and `1000` because raw OOB coverage was already `0.98+`, so `gamma` was pinned at the lower bound `1`. Fixed RandomForest moved near nominal by `B=300` (`0.905320`), and a current-environment source-selection smoke selected `ExtraTrees` and landed near `0.92`. This points to **model-selection/environment differences plus gamma-min raw overcoverage**, not a core OOB algorithm bug.

Recommendation: do not patch `regression.py` for PCS-OOB. If more closure is needed, run a targeted paper-seed, `B=1000`, source-selection rerun on naval and a few high-delta datasets with selected models/raw OOB coverage logged. Otherwise, the PCS-OOB discrepancy is sufficiently explained to return to the CLEAR official-style work, labeling low-bootstrap/current-env OOB results clearly.

## Deliverables

- Harness: `notes/pcsuq-plus/pcs_oob_exact_harness.py`
- Consolidated rows: `notes/pcsuq-plus/pcs_oob_exact_combined.csv`
- Summary: `notes/pcsuq-plus/pcs_oob_exact_summary.csv`
- Original comparator extract: `notes/pcsuq-plus/pcs_oob_exact_original_comparators.csv`
- Stage outputs: `notes/pcsuq-plus/pcs_oob_exact_stage*.csv` and matching `.json` metadata files

## Commands and exit codes

All expensive Python commands used `.venv-pcsuq-oob`, thread env vars set to 1, `taskset -c 0-4`, and bounded `timeout`s.

| Purpose | Command | Exit |
|---|---|---:|
| Ruff check | `ruff check notes/pcsuq-plus/pcs_oob_exact_harness.py` | 127 (`ruff` not on PATH) |
| Syntax check | `.venv-pcsuq-oob/bin/python -m py_compile notes/pcsuq-plus/pcs_oob_exact_harness.py` | 0 |
| Stage 0 first run | `... timeout 15m .venv-pcsuq-oob/bin/python notes/pcsuq-plus/pcs_oob_exact_harness.py --datasets data_airfoil --seeds 777 --n-boots 50 --model-mode fixed --model-names XGBoost --rng-modes original --implementations original local --out-csv notes/pcsuq-plus/pcs_oob_exact_stage0_airfoil_b50.csv` | 1, metadata `Path` serialization after CSV write |
| Stage 0 rerun | same as above after harness metadata fix | 0 |
| Stage 1 airfoil | `... timeout 45m ... --datasets data_airfoil --seeds 777..786 --n-boots 100 300 1000 --model-mode fixed --model-names XGBoost --rng-modes original --implementations original local --out-csv notes/pcsuq-plus/pcs_oob_exact_stage1_airfoil_xgb.csv` | 0 |
| Stage 2 naval XGB 777 | `... timeout 40m ... --datasets data_naval_propulsion --seeds 777 --n-boots 100 300 --model-mode fixed --model-names XGBoost ... --out-csv notes/pcsuq-plus/pcs_oob_exact_stage2_naval_xgb_seed777.csv` | 0 |
| Stage 2 naval RF 777 B100 | `... timeout 60m ... --datasets data_naval_propulsion --seeds 777 --n-boots 100 --model-mode fixed --model-names RandomForest ... --out-csv notes/pcsuq-plus/pcs_oob_exact_stage2_naval_rf_seed777_b100.csv` | 0 |
| Stage 2 naval RF 777 B300 | `... timeout 25m ... --datasets data_naval_propulsion --seeds 777 --n-boots 300 --model-mode fixed --model-names RandomForest ... --out-csv notes/pcsuq-plus/pcs_oob_exact_stage2_naval_rf_seed777_b300.csv` | 0 |
| Stage 2 naval XGB 777 B1000 | `... timeout 20m ... --datasets data_naval_propulsion --seeds 777 --n-boots 1000 --model-mode fixed --model-names XGBoost ... --out-csv notes/pcsuq-plus/pcs_oob_exact_stage2_naval_xgb_seed777_b1000.csv` | 0 |
| Stage 2 source-selection smoke | `... timeout 20m ... --datasets data_naval_propulsion --seeds 777 --n-boots 100 --model-mode source-selection --model-names OLS Ridge Lasso ElasticNet RandomForest ExtraTrees AdaBoost XGBoost ... --out-csv notes/pcsuq-plus/pcs_oob_exact_stage2_naval_source_seed777_b100.csv` | 0 |
| Stage 2 naval XGB 778 | `... timeout 20m ... --datasets data_naval_propulsion --seeds 778 --n-boots 100 300 --model-mode fixed --model-names XGBoost ... --out-csv notes/pcsuq-plus/pcs_oob_exact_stage2_naval_xgb_seed778.csv` | 0 |
| RNG-mode smoke | `... timeout 5m ... --datasets data_airfoil --seeds 777 --n-boots 50 --model-mode fixed --model-names XGBoost --rng-modes local-seed-plus-b --implementations local --out-csv notes/pcsuq-plus/pcs_oob_exact_stage0_airfoil_local_rng_b50.csv` | 0 |
| Consolidation | `.venv-pcsuq-oob/bin/python - <<'PY' ... write pcs_oob_exact_combined/summary/comparators ... PY` | 0 |
| CSV metadata correction | `.venv-pcsuq-oob/bin/python - <<'PY' ... correct n_total in pcs_oob_exact_stage*.csv and rebuild combined/summary ... PY` | 0 |

## Runtime and resource notes

No all-17 run was launched.

Longest command was Stage 1 airfoil all seeds and all B values: `1323.806s` under a `45m` timeout.

Naval XGBoost pair runtimes were about `29.6s` at `B=100`, `85.7s` at `B=300` averaged over seeds 777/778, and `249.1s` at `B=1000` for seed 777.

Naval RandomForest pair runtimes were `169.6s` at `B=100` and `523.5s` at `B=300`. RF `B=1000` was skipped because it projected to about 29 minutes for one seed/model pair.

Stage 3 medium-dataset diagnostics were skipped. Stage 2 was already informative and included the expensive naval stress path.

## Original artifact comparators

Loaded from `/root/repos/PCS_UQ/experiments/results/regression/aggregated_results/all_results_train_size_0.8.pkl`.

| Dataset | Original PCS-OOB coverage mean | Coverage std | Scaled width mean | Train time mean |
|---|---:|---:|---:|---:|
| `data_airfoil` | 0.922259 | 0.011039 | 0.134421 | 61.3255 |
| `data_naval_propulsion` | 0.905781 | 0.006772 | 0.001436 | 15.2964 |
| `data_parkinsons` | 0.904170 | 0.010814 | 0.201017 | 454.4614 |
| `data_qsar` | 0.900957 | 0.011406 | 0.300842 | 3113.5261 |

## Stage 0: smoke/exactness

Dataset `data_airfoil`, seed `777`, fixed XGBoost, `B=50`, original RNG, `alpha=0.1`, train size `0.8`.

| Implementation | Coverage | Gamma | Scaled width | Raw OOB coverage | Max diff |
|---|---:|---:|---:|---:|---:|
| original `PCS_OOB` | 0.936877 | 1.566654 | 0.148394 | 0.732945 | 0.0 |
| local `PCS_Regression` | 0.936877 | 1.566654 | 0.148394 | 0.732945 | 0.0 |

The acceptance criterion holds: original and local intervals were exactly identical under the matched bootstrap sequence.

The local `seed+b` smoke row also ran successfully for the same setup: coverage `0.933555`, gamma `1.548516`, scaled width `0.146768`. This verifies the harness supports both RNG modes.

## Stage 1: airfoil paper-like B

Dataset `data_airfoil`, fixed XGBoost, paper seeds `777..786`, original RNG. Original and local rows were identical for every seed/B pair (`max diff = 0.0`), so the table shows the local row aggregates.

| B | Seeds | Coverage mean | Gamma mean | Scaled width mean | Raw OOB coverage mean | Median OOB count |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 10 | 0.932226 | 1.436886 | 0.146462 | 0.779867 | 37.00 |
| 300 | 10 | 0.928571 | 1.325524 | 0.138380 | 0.805324 | 110.15 |
| 1000 | 10 | 0.922259 | 1.278037 | 0.134421 | 0.817388 | 367.80 |

The `B=1000` row matches the original artifact comparator for airfoil. This is a strong validation of the harness and confirms that low `B` materially contributes to conservative OOB coverage on this dataset.

Airfoil per-seed test coverage:

| Seed | B=100 | B=300 | B=1000 |
|---:|---:|---:|---:|
| 777 | 0.926910 | 0.933555 | 0.903654 |
| 778 | 0.950166 | 0.943522 | 0.940199 |
| 779 | 0.926910 | 0.923588 | 0.923588 |
| 780 | 0.946844 | 0.940199 | 0.936877 |
| 781 | 0.916944 | 0.916944 | 0.913621 |
| 782 | 0.933555 | 0.923588 | 0.920266 |
| 783 | 0.916944 | 0.916944 | 0.910299 |
| 784 | 0.930233 | 0.913621 | 0.916944 |
| 785 | 0.936877 | 0.940199 | 0.930233 |
| 786 | 0.936877 | 0.933555 | 0.926910 |

## Stage 2: naval stress test

Fixed-model original/local exactness held for all rows below (`max diff = 0.0`).

| Seed | Model | B | Raw OOB coverage | Gamma | Calibrated OOB coverage | Test coverage | Scaled width |
|---:|---|---:|---:|---:|---:|---:|---:|
| 777 | XGBoost | 100 | 0.9848 | 1.000001 | 0.9848 | 0.992878 | 0.002228 |
| 777 | XGBoost | 300 | 0.9914 | 1.000001 | 0.9914 | 0.992459 | 0.002272 |
| 777 | XGBoost | 1000 | 0.9938 | 1.000001 | 0.9938 | 0.994973 | 0.002296 |
| 778 | XGBoost | 100 | 0.9816 | 1.000001 | 0.9816 | 0.992878 | 0.002276 |
| 778 | XGBoost | 300 | 0.9902 | 1.000001 | 0.9902 | 0.995392 | 0.002312 |
| 777 | RandomForest | 100 | 0.6158 | 2.054654 | 0.9000 | 0.917470 | 0.001976 |
| 777 | RandomForest | 300 | 0.6412 | 1.922727 | 0.9000 | 0.905320 | 0.001901 |

Interpretation:

- Fixed XGBoost is intrinsically conservative on naval under this OOB procedure. Increasing `B` does not fix it; it slightly increases raw OOB coverage and leaves gamma at the lower bound.
- Fixed RandomForest behaves like a normal calibrating OOB method: raw OOB coverage is low, gamma expands to hit 0.90 on OOB train, and test coverage approaches the original naval artifact by `B=300`.
- Original artifact naval coverage `0.905781` is much closer to fixed RandomForest `B=300` than fixed XGBoost at any tested `B`.

Source-style selection smoke, naval seed `777`, `B=100`, non-MLP source candidate set:

| Implementation | Selected model | Raw OOB coverage | Gamma | Test coverage | Scaled width | Max diff |
|---|---|---:|---:|---:|---:|---:|
| original `PCS_OOB` | ExtraTrees | 0.5176 | 2.476956 | 0.919145 | 0.002190 | 0.006706 |
| local `PCS_Regression` | ExtraTrees | 0.5148 | 2.552534 | 0.925010 | 0.002254 | 0.006706 |

This source-selection row is exploratory. It was not treated as an exactness refutation because the harness runs local selection outside the original class, while original `PCS_OOB.fit()` runs selection internally before bootstrapping. For fixed-model jobs, where the bootstrap sequence is unambiguous, exactness was perfect.

## Interpretation

The harness gives a split answer:

- For fixed models, original and local OOB mechanics match exactly under matched RNG. This supports "not a local OOB algorithm bug."
- Airfoil confirms the `B=100` versus `B=1000` protocol mismatch can materially inflate coverage and width.
- Naval shows that low `B` is not sufficient as a global explanation. With fixed XGBoost, raw OOB intervals already overcover and gamma cannot shrink below 1. With RandomForest/ExtraTrees-style models, coverage is near the original artifact.
- The remaining discrepancy is therefore likely in model-selection/environment differences: which estimator gets selected under current libraries, plus the behavior of that estimator's raw bootstrap intervals.

## Next bounded recommendation

Do not patch PCS-OOB core code.

For PCS discrepancy closure, run a targeted paper-seed `B=1000` source-selection diagnostic on naval plus 2-3 high-delta datasets, and record selected model, all candidate validation scores, raw OOB coverage, gamma, and test coverage. If original selected-model logs cannot be recovered, treat exact reproduction of selected models as unresolved environment drift rather than a local algorithm defect.

If the project priority is now CLEAR, this round is enough to return to CLEAR official-style patching: the local PCS-OOB overcoverage can be documented as a low-bootstrap/current-library protocol variant rather than a bug in the fixed-model OOB implementation.
