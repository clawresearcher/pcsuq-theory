# Round 5 PCS coverage discrepancy report

Date: 2026-07-04

Branch: `pcsuq-plus-experiments`

No commit or push was made.

## Executive diagnosis

The immediate discrepancy is real but is not an alpha/95% issue. The PCS-UQ paper and source target 90% coverage with `alpha=0.1`. Original PCS_UQ regression artifacts under `/root/repos/PCS_UQ/experiments/results/regression` report PCS-OOB coverage near target: `0.906101` simple mean over dataset aggregates and `0.902889` sample-weighted. The local `n_boot=100` OOB artifact reports `0.925123` simple mean and `0.924033` sample-weighted.

The local split/non-OOB PCS artifact is on target: PCS `0.900043` simple mean and `0.899972` sample-weighted; PCS+ `0.901771` simple mean and `0.900527` sample-weighted.

The strongest finding is that the local OOB implementation is not obviously wrong. In a one-dataset, one-model airfoil diagnostic, local `PCS_Regression` reproduced original `PCS_OOB` intervals exactly when forced to use the original bootstrap RNG sequence (`max_abs_interval_diff_original_vs_local_seq = 0.0`). The overcoverage persisted in both original and local at low bootstrap count.

Most likely cause: the local OOB run is a protocol/parameter mismatch against the paper/source, especially `n_boot=100` versus paper/source `B=1000`, plus different seeds and current-library model selection. With only 100 bootstraps, OOB calibration uses about 37 predictions per row while test prediction uses all 100 bootstraps. The selected `gamma` can be conservative when applied to all-bootstrap test intervals. This is directly supported on airfoil: test coverage calibrated by OOB fell from `0.953488` at `B=25`, to `0.930233` at `B=50`, to `0.923588` at `B=100`, to `0.897010` at `B=300`.

Recommendation: do not patch PCS calibration yet. Next round should run a bounded exact-original comparison harness on 2-3 datasets, using paper seeds `777..786` where feasible and at least one small dataset with `n_boot=1000`, while recording selected model, gamma, raw OOB coverage, OOB prediction counts, and test coverage.

## Commands run

Key commands and exit codes:

| Purpose | Command | Exit |
|---|---|---:|
| Repo state | `pwd && git status --short --branch` | 0 |
| Requirements note | `sed -n '1,240p' notes/pcsuq-plus/coverage_discrepancy_requirements.md` | 0 |
| Round 4 report | `sed -n '1,260p' notes/pcsuq-plus/round4_oob_repro_uv_nboot100_report.md` | 0 |
| Local OOB runner | `nl -ba notes/pcsuq-plus/oob_paper_repro.py \| sed -n '220,620p'` | 0 |
| Paper regression TeX | `nl -ba /root/.hermes/user-files/pcsuq-clear-reference-tex/reference_tex/pcsuq/sections/regression_results.tex \| sed -n '53,70p;80,90p'` | 0 |
| Paper PCS procedure TeX | `nl -ba /root/.hermes/user-files/pcsuq-clear-reference-tex/reference_tex/pcsuq/sections/PCS_regression.tex \| sed -n '25,55p;107,128p'` | 0 |
| Paper coverage table | `nl -ba /root/.hermes/user-files/pcsuq-clear-reference-tex/reference_tex/pcsuq/tables/regression_coverage.tex \| sed -n '1,24p'` | 0 |
| Original runner/source | `nl -ba /root/repos/PCS_UQ/experiments/scripts/run_regression_exp.py \| sed -n '1,280p'` | 0 |
| Original aggregation | `nl -ba /root/repos/PCS_UQ/experiments/scripts/agg_results.py \| sed -n '1,320p'` | 0 |
| Original PCS config | `nl -ba /root/repos/PCS_UQ/experiments/configs/regression_configs.py \| sed -n '1,320p'` | 0 |
| Original model constants | `nl -ba /root/repos/PCS_UQ/experiments/configs/regression_consts.py \| sed -n '1,260p'` | 0 |
| Original PCS-OOB | `nl -ba /root/repos/PCS_UQ/src/PCS/regression/pcs_oob.py \| sed -n '1,340p'` | 0 |
| Original PCS calibration parent | `nl -ba /root/repos/PCS_UQ/src/PCS/regression/pcs_uq.py \| sed -n '1,380p'` | 0 |
| Local PCS class | `nl -ba regression.py \| sed -n '1,420p'` and `nl -ba regression.py \| sed -n '399,520p'` | 0 |
| Original artifact summary | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 .venv-pcsuq-oob/bin/python - <<'PY' ...load original pkl/local csv summaries... PY` | 0 |
| Airfoil bootstrap-count diagnostic | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 taskset -c 0-4 timeout 20m .venv-pcsuq-oob/bin/python - <<'PY' ...write pcs_coverage_airfoil_bootstrap_quantile_diag.csv... PY` | 0 |
| Original/local side-by-side | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 taskset -c 0-4 timeout 10m .venv-pcsuq-oob/bin/python - <<'PY' ...compare original PCS_OOB to local PCS_Regression... PY` | 0 |
| Original weighted summary | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 .venv-pcsuq-oob/bin/python - <<'PY' ...compute original weighted coverage... PY` | 0 |
| Dataset delta table, failed markdown formatting | `.venv-pcsuq-oob/bin/python - <<'PY' ...df.to_markdown()... PY` | 1, missing `tabulate` |
| Dataset delta table, plain text | `.venv-pcsuq-oob/bin/python - <<'PY' ...plain to_string delta table... PY` | 0 |

The failed `to_markdown()` command was non-blocking; it only failed because `tabulate` is not installed in `.venv-pcsuq-oob`.

## Paper/source target coverage

The paper regression setup says coverage and width are measured on the test set and "We aim for 90% coverage, i.e., we set `alpha = 0.1`" (`sections/regression_results.tex:65-68`). The same section says results are averaged across 10 train-test splits (`sections/regression_results.tex:69-70`, line 70 in the opened excerpt continues the sentence).

The paper PCS procedure uses OOB samples for calibration (`sections/PCS_regression.tex:28-30`), forms OOB quantile intervals (`sections/PCS_regression.tex:35-37`), chooses gamma to achieve at least `1 - alpha` coverage on the data (`sections/PCS_regression.tex:39-48`), and predicts test intervals using all bootstrap predictions (`sections/PCS_regression.tex:50-55`). It states the paper hyperparameters are `k=1` and `B=1000` (`sections/PCS_regression.tex:107-121`).

The executable source agrees on the main numerical target: `get_pcs_methods()` constructs both `PCS_UQ` and `PCS_OOB` with `num_bootstraps=1000`, `alpha=0.1`, `top_k=1` (`/root/repos/PCS_UQ/experiments/configs/regression_configs.py:50-56`). Original aggregation uses seeds `777..786` (`/root/repos/PCS_UQ/experiments/scripts/agg_results.py:12-20`).

One paper-text inconsistency remains: `sections/regression_results.tex:63` mentions a top-three bagged ensemble selected using a 10% validation set, while `sections/PCS_regression.tex:113-121` and the executable source use `top_k=1`, `B=1000`, and source default `val_size=0.25` for `PCS_OOB`. For this debugging round, the source/artifact behavior is the relevant comparator.

## Original artifacts versus local artifacts

Original artifacts were present under `/root/repos/PCS_UQ/experiments/results/regression`, including per-seed metric pickles and aggregate pickles. I loaded 170 seed rows per PCS method (17 datasets x 10 seeds) and 17 aggregate rows per PCS method.

Aggregate comparison:

| Source | Method | Bootstraps | Seeds | Simple coverage | Sample-weighted coverage | Simple scaled width |
|---|---|---:|---|---:|---:|---:|
| Original PCS_UQ artifacts | `pcs_oob` | 1000 | 777-786 | 0.906101 | 0.902889 | 0.179183 |
| Original PCS_UQ artifacts | `pcs_uq` | 1000 | 777-786 | 0.903194 | 0.899921 | 0.188559 |
| Original PCS_UQ artifacts | `pcs_uq_alt` | 1000 | 777-786 | 0.902381 | 0.899455 | 0.205568 |
| Local OOB artifact | `pcs-oob` | 100 | 0-4 | 0.925123 | 0.924033 | 0.204423 |
| Local OOB artifact | `pcs-plus-oob` | 100 | 0-4 | 0.919911 | 0.919677 | 0.190075 |
| Local split artifact | `pcs` | 100 | 0-4 | 0.900043 | 0.899972 | 0.292230 |
| Local split artifact | `pcs-plus` | 100 | 0-4 | 0.901771 | 0.900527 | 0.269721 |

Dataset-level original `pcs_oob` versus local `pcs-oob`:

| Dataset | Original PCS-OOB | Local PCS-OOB | Delta |
|---|---:|---:|---:|
| `data_naval_propulsion` | 0.905781 | 0.977880 | 0.072099 |
| `data_parkinsons` | 0.904170 | 0.928000 | 0.023830 |
| `data_insurance` | 0.908209 | 0.931343 | 0.023134 |
| `data_kin8nm` | 0.904515 | 0.926663 | 0.022148 |
| `data_qsar` | 0.900957 | 0.922889 | 0.021932 |
| `data_computer` | 0.899207 | 0.921049 | 0.021843 |
| `data_superconductor` | 0.899859 | 0.919445 | 0.019586 |
| `data_powerplant` | 0.903971 | 0.923406 | 0.019436 |
| `data_protein_structure` | 0.902766 | 0.922021 | 0.019254 |
| `data_elevator` | 0.901295 | 0.920060 | 0.018765 |
| `data_miami_housing` | 0.903660 | 0.921636 | 0.017976 |
| `data_diamond` | 0.902558 | 0.920004 | 0.017445 |
| `data_ca_housing` | 0.903295 | 0.918702 | 0.015407 |
| `data_concrete` | 0.915049 | 0.925243 | 0.010194 |
| `data_debutanizer` | 0.906681 | 0.911065 | 0.004384 |
| `data_energy_efficiency` | 0.919481 | 0.922078 | 0.002597 |
| `data_airfoil` | 0.922259 | 0.915615 | -0.006645 |

The discrepancy is concentrated in the local OOB path. Local split/non-OOB PCS and PCS+ are essentially nominal.

## Source comparison: original PCS-OOB versus local OOB

High-level behavior matches:

| Detail | Original source | Local source | Finding |
|---|---|---|---|
| External split/cap | `train_test_split(..., train_size=0.8, random_state=seed)`, then train pool sliced to `max_samples=5000` (`run_regression_exp.py:65-73`, `92-93`) | `split_external_pool()` uses train size and same cap; `run_one()` applies train/test indices (`oob_paper_repro.py:485-500`) | Aligned |
| Internal prediction-check split | `PCS_OOB.fit()` splits with `test_size=self.val_size`, default 0.25 (`pcs_oob.py:48-56`) | `prediction_check_select()` splits with `test_size=args.val_size`, default 0.25 (`oob_paper_repro.py:312-321`) | Aligned with source, not fully with one paper prose line |
| Selected models trained after validation | Original calls `_train_top_k(X, y)` on the whole capped external train pool (`pcs_oob.py:57-61`) | Local runner selects, then `train_pcs()` trains on full `X_pool` (`oob_paper_repro.py:503-506`, `388-402`) | Aligned |
| OOB mask construction | Original bootstrap samples `np.random.choice(..., replace=True)` and stores `set(range(n)) - set(bootstrap_indices)` (`pcs_oob.py:99-107`) | Local samples `np.random.choice(..., replace=True)` and stores `np.setdiff1d(...)` (`regression.py:353-370`) | Same mask semantics; RNG sequence differs |
| OOB interval construction | Original fills NaNs for in-bag rows and uses `np.nanquantile` (`pcs_oob.py:139-164`) | Local `_compute_intervals(..., oob=True)` uses OOB indices and nan-aware quantiles (`regression.py:374-385`) | Aligned |
| Test prediction | Original test prediction uses all bootstraps, not OOB masking (`pcs_oob.py:179-201`) | Local `predict()` uses `oob=False` and all models (`regression.py:452-479`) | Aligned |
| Gamma formula | Original binary-searches the smallest `gamma >= 1` reaching empirical `1-alpha` coverage (`pcs_uq.py:223-251`) | Local `_calibrate_multiplicative` does the same, with finite-row masking for NaNs (`regression.py:399-450`) | Aligned when no missing OOB rows |
| Finite-sample conformal correction | Original PCS multiplicative calibration does not use adjusted conformal quantiles; it binary-searches empirical coverage (`pcs_uq.py:223-251`) | Local same for PCS; finite conformal quantile appears in unrelated CQR code (`methods.py:149-151`) | Not the cause |
| Zero OOB rows | Original would leave all-NaN intervals; local masks non-finite rows | Local `n_boot=100` artifact has `oob_all_nan_rows=0` for all jobs | Not the cause here |
| Double calibration | Original calibrates raw intervals once and predicts once | Local `calibrate_method()` recomputes raw intervals for each method, then `predict()` applies current gamma/beta (`oob_paper_repro.py:405-419`, `535-539`) | No evidence of accidental double calibration |

RNG difference: original OOB bootstraps use one sequential global NumPy RNG stream after `np.random.seed(args.seed)` (`run_regression_exp.py:256-257`, `pcs_oob.py:99-101`). Local `PCS_Regression.train()` resets to `seed + b` for each bootstrap (`regression.py:353-356`). This changes the bootstraps, but it did not explain the implementation discrepancy in the direct side-by-side test below.

## Targeted diagnostics

### 1. Original/local side-by-side on airfoil

Setup: `data_airfoil`, external split seed `0`, one selected model `XGBoost(random_state=42, n_jobs=1)`, `alpha=0.1`, `n_boot=50`, same train/test split.

Result:

| Implementation | Gamma | Test coverage | Mean width |
|---|---:|---:|---:|
| Original `PCS_OOB` | 1.596910 | 0.923588 | 5.450924 |
| Local default `seed+b` bootstraps | 1.679969 | 0.930233 | 5.609197 |
| Local forced original RNG | 1.596910 | 0.923588 | 5.450924 |

Additional checks:

| Comparison | Max absolute interval diff |
|---|---:|
| Original `PCS_OOB` vs local forced original RNG | 0.0 |
| Original `PCS_OOB` vs local default RNG | 3.532971 |

Interpretation: local OOB mask construction, interval construction, and gamma application reproduce original PCS-OOB exactly when fed the same bootstrap sequence. This strongly refutes a local implementation bug in the common PCS-OOB path.

### 2. Airfoil bootstrap-count diagnostic

Generated artifact: `notes/pcsuq-plus/pcs_coverage_airfoil_bootstrap_quantile_diag.csv`.

Setup: `data_airfoil`, seed `0`, fixed `XGBoost`, local PCS OOB, `alpha=0.1`, varying `n_boot`.

Coverage:

| `n_boot` | OOB train calibrated by OOB | Test calibrated by OOB | Test calibrated by full-train gamma |
|---:|---:|---:|---:|
| 25 | 0.900166 | 0.953488 | 0.790698 |
| 50 | 0.900166 | 0.930233 | 0.810631 |
| 100 | 0.900166 | 0.923588 | 0.823920 |
| 300 | 0.900166 | 0.897010 | 0.827243 |

Width/gamma/count summary:

| `n_boot` | `gamma_oob` | `gamma_full_train` | Raw OOB width | Raw full-train width | Raw test width | Median OOB preds |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 2.081220 | 1.042602 | 2.741380 | 2.370178 | 3.138679 | 9 |
| 50 | 1.679969 | 1.000001 | 3.112570 | 2.513984 | 3.338869 | 18 |
| 100 | 1.474351 | 1.000001 | 3.358803 | 2.614093 | 3.466630 | 37 |
| 300 | 1.291518 | 1.000001 | 3.521550 | 2.685937 | 3.543077 | 111 |

Interpretation: at small `B`, the OOB-calibrated gamma is high relative to a gamma learned on full in-sample train intervals. Applying OOB gamma to all-bootstrap test intervals can be conservative. This effect weakens materially by `B=300` on airfoil. The paper/source used `B=1000`; local all-17 OOB used `B=100`.

### 3. Local OOB calibration diagnostics from existing artifact

The local all-17 `n_boot=100` artifact generally calibrates OOB training coverage to 0.90 exactly. The major exception is `data_naval_propulsion`, where raw OOB intervals already exceed target and gamma is bounded below by 1:

| Dataset | Local PCS-OOB coverage | Mean gamma | OOB calibration coverage | Selected model pattern |
|---|---:|---:|---:|---|
| `data_naval_propulsion` | 0.977880 | 1.216750 | 0.969040 | XGBoost 4 seeds, RandomForest 1 seed |
| All datasets mean | 0.925123 | 2.500162 | near 0.90 except raw-overcover cases | XGBoost 63/85 jobs |

For naval, four of five seeds had `gamma` essentially 1 and test coverage around 0.991-0.994. Since both original and local enforce `gamma_min=1`, calibration cannot shrink already conservative raw intervals.

## Protocol details

Aligned with original source:

- Dataset list/order: local `PAPER_DATASETS` matches original `DATASETS`.
- External train/test split: both use `train_test_split(..., train_size=0.8, random_state=seed)`.
- Max-sample cap: both cap the external train pool at 5000 by slicing after split.
- Candidate model family: local includes OLS, Ridge, Lasso, ElasticNet, RandomForest, ExtraTrees, AdaBoost, XGBoost, MLP; original constants list the same nine models (`regression_consts.py:29-38`, `56-66`).
- LightGBM: original imports it but does not include it in `MODELS`; local correctly excludes it.

Mismatched or unresolved:

- Bootstraps: original source/paper uses `num_bootstraps=1000`; local all-17 OOB artifact uses `n_boot=100`.
- Seeds: original aggregation uses `777..786`; local OOB artifact uses `0..4`.
- Bootstrap RNG stream: original uses a sequential global NumPy RNG after one seed call; local resets `seed+b` each bootstrap. Direct side-by-side shows this changes intervals but is not a semantic bug.
- Dependency/model-selection environment: local uv has `xgboost 3.2.0`, `sklearn 1.9.0`, and `celer 0.7.4` installed but celer CV estimators are incompatible with sklearn, so local runner falls back to sklearn Lasso/ElasticNet. Original artifacts were likely produced under a different environment. Original selected models were not saved in the artifacts I found, so model-selection parity is unresolved.
- Paper prose says "top three" and "10% validation" in one paragraph, but source and PCS hyperparameter section use `top_k=1` and source default validation split 0.25. The local OOB runner follows source behavior.

## Hypotheses

| Hypothesis | Status | Evidence |
|---|---|---|
| Alpha target was misunderstood as 95% | Refuted | Paper says 90%, `alpha=0.1`; original and local artifacts have `alpha=0.1`. |
| Local split/non-OOB PCS also under/over-covers materially | Refuted | Local split PCS: `0.900043` simple, `0.899972` weighted; PCS+: `0.901771` simple, `0.900527` weighted. |
| Local OOB mask/calibration/prediction implementation is buggy | Mostly refuted | Local forced-original-RNG intervals match original `PCS_OOB` exactly on airfoil (`max_abs_interval_diff=0.0`). Source logic aligns. |
| Local OOB is double-calibrating or calibrating already calibrated intervals | Refuted | `calibrate()` recomputes raw intervals; `predict()` applies current gamma once. Side-by-side exact match supports this. |
| Finite-sample conformal quantile correction is missing/misapplied | Refuted as paper-source mismatch | Original PCS calibration also binary-searches empirical coverage without adjusted conformal quantile. |
| Zero-OOB rows cause denominator/masking mismatch | Refuted for current artifact | Local `n_boot=100` all-17 artifact has zero all-NaN OOB rows. |
| Low `n_boot=100` makes OOB calibration conservative relative to all-bootstrap test prediction | Supported as a contributor | Airfoil diagnostic: OOB-calibrated test coverage drops from 0.953 (`B=25`) to 0.924 (`B=100`) to 0.897 (`B=300`); paper/source use `B=1000`. |
| Gamma lower bound prevents shrinkage of raw conservative OOB intervals | Supported for some datasets | Naval has OOB calibration coverage 0.969 and test coverage 0.978; gamma cannot go below 1. |
| Different seeds/model-selection/dependency environment explain remaining local-original gap | Supported but unresolved | Original uses seeds 777-786 and likely older libs; local uses seeds 0-4 and current uv. Original selected models were not present in artifacts. |
| Evaluation/aggregation mismatch is primary | Mostly refuted | Simple and sample-weighted local OOB are both high; original simple and weighted are both near target. Metrics use inclusive endpoint coverage in both. |

## Answer to the round questions

1. Target coverage is 90%, `alpha=0.1`. Verified in paper TeX and source configs.
2. Original artifacts report PCS-OOB `0.906101` simple / `0.902889` weighted; split-like `pcs_uq` `0.903194` simple / `0.899921` weighted; `pcs_uq_alt` `0.902381` simple / `0.899455` weighted.
3. Local split/non-OOB PCS is on target in the current artifact. No evidence of a split PCS coverage discrepancy.
4. Local OOB is high mainly because the local OOB protocol differs from the paper/source: `n_boot=100` rather than `1000`, seeds 0-4 rather than 777-786, and current-library model selection. Low-B OOB gamma conservatism is directly supported on airfoil.
5. Original and local OOB calibration logic match in the relevant mechanics: OOB masks, NaN OOB intervals, bootstrap quantiles, gamma score, no finite-sample conformal correction, train-on-full-pool after validation, OOB-only calibration and all-bootstrap prediction. Local RNG differs, but exact reproduction is possible when matching the original RNG sequence.
6. Protocol mismatches are real: bootstraps, seeds, and environment/model selection. Dataset list, train/test split, max-sample cap, and top-k source behavior align.
7. Tiny diagnostics were run only on airfoil plus artifact summaries. No all-17 rerun and no `n_boot=1000` full experiment were run.
8. Likely classification: protocol mismatch plus expected OOB conservatism at low bootstrap count, not a local PCS-OOB implementation bug. Exact magnitude remains unresolved until a bounded exact-original harness is run.

## Recommended next bounded round

Build a small comparison harness, not a broad patch:

1. Run 2-3 datasets only: `data_airfoil`, `data_naval_propulsion`, and one medium/high-noise dataset such as `data_qsar` or `data_parkinsons`.
2. Use original paper seeds where feasible (`777..786` for at least one small dataset; fewer seeds for larger datasets if needed).
3. Compare original `PCS_OOB` and local `PCS_Regression` with the same selected model, same bootstrap RNG sequence, same `n_boot`, same `alpha`, same split, same cap.
4. For `data_airfoil`, run `n_boot=1000` once if runtime is acceptable; otherwise run `100`, `300`, `600` and extrapolate cautiously.
5. Record selected model, raw OOB coverage before calibration, gamma, OOB prediction-count distribution, calibrated OOB coverage, test coverage, and interval width.

Patch only after that harness shows a source-inconsistent local behavior. If the harness confirms this report, PCS+ comparisons should either use paper-like `B=1000` for OOB PCS/PCS+ or be labeled explicitly as a low-bootstrap OOB variant.
