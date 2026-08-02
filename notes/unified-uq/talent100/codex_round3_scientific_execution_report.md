# TALENT-100 Round 3 scientific execution report

Date: 2026-07-13

Branch: `pcsuq-plus-experiments`

Scope: local implementation, validation, production-source inventory, and low-B compact smokes. No commit/push, SCF submission, or `/scratch` access occurred.

## Outcome

The interrupted first Codex process left useful preprocessing tests and partial center/aleatoric model-discarding edits. I preserved those edits and completed the round under Anthony's later split decision. The earlier fixed-official-test production wording in `/tmp/talent100_codex_round3_science.md` is superseded: it is not used as the main protocol.

The production source inventory is 100/100 valid under both required families. Main jobs now pool official train+validation+test rows and use the literal sklearn seed-specific 80/20 split. The official-split sensitivity is separate and fixed to seed 777. Numeric means use the main outer 80% or official train, respectively. Five low-B seven-method compact jobs passed independent reconstruction. Retained-model versus model-discarding fixtures are bitwise equal for all installed center and aleatoric families. The real full-B gate remains open; this report does not claim SCF readiness.

## Frozen protocols implemented

- Main protocol: `aligned_talent_pcs_repeated_split_two_stage_oob_v1`, result family `talent_pcs_repeated_split`, seeds 777--786. The exact call is `train_test_split(np.arange(n), test_size=0.2, random_state=seed, shuffle=True)` over pooled official train+validation+test positions.
- Sensitivity: `aligned_talent_official_split_sensitivity_two_stage_oob_v1`, result family `talent_official_split_sensitivity`, seed 777 only. Fit/OOB pool is ordered official train+validation and test is exact official test.
- Both use a literal `random_state=seed` sklearn 75/25 split within the outer fit pool for center screening and empirical additive fit/calibration roles.
- Artifacts live under distinct `main/` and `official_sensitivity/` roots. Expected key sets are 100x10 and 100x1; aggregation checks the stored protocol family and one family cannot complete the other.

Split tests prove direct sklearn row equality, changing main test hashes, exact official sensitivity test rows, fit/test disjointness, screen/additive disjointness, and shared test hashes across all seven method rows. For `cpu_act` seed 777:

| Family | fit hash | test hash | role-preprocessing hash |
|---|---|---|---|
| main | `sha256:ea89d8c360267563673446abb63e7d81dd7858d637986837fbe6293b3b318f15` | `sha256:a56cd97e698203d64ccdd30d1ca2e54bbce43a41864dbfc8496cdadf38980600` | `sha256:bfb7bf47e29542710f1d9d4a26ad22051118c33c2069ca336d4dcf356057f45a` |
| official sensitivity | `sha256:f9575d46109edf05d80f3a7932cb3d05cb1ed772318559e14961810a51ba2891` | `sha256:00411474c1670c54078534edd87241c91d7f598cc9b8f92a4489111cee5556a9` | `sha256:5efad6523fb41db920b5cc112be7c0aae4f2e5dd6f58a0062f259cf96f6c8fb5` |

## Preprocessing

`pcs_global_ohe_plus_talent_nan_v1` now has a two-stage implementation:

1. Source loading preserves official row IDs, safely coerces numeric object features and scalar numeric object targets, rejects genuinely nonnumeric values, target missingness/nonfiniteness, and feature infinities, replaces published categorical missing tokens with `___null___`, and retains numeric NaNs.
2. `transform_talent_regression_dataset()` receives ordered imputation-fit row IDs. It computes float64 column means on that role, applies TALENT's zero fallback to all-NaN fit columns, fills all feature roles, and then globally performs PCS `pd.get_dummies(..., drop_first=True, dtype=int)` using all feature rows and no labels.

The transform persists the fit scope/count/hash, all means, all-NaN columns, raw/imputed per-partition/per-column counts, category levels/config, ordered raw/encoded features, and a role-transform hash. The runner compares that hash and the fit-row hash to inventory v3 before fitting.

All 17 previously affected regressions are now valid:

| Dataset | numeric object values | object target values | numeric NaNs | categorical missing |
|---|---:|---:|---:|---:|
| 1000-Cameras-Dataset | 0 | 0 | 7 | 0 |
| Bias_correction_r | 0 | 0 | 1,170 | 0 |
| Bias_correction_r_2 | 0 | 0 | 1,170 | 0 |
| Job_Profitability | 0 | 0 | 0 | 4 |
| Laptop_Prices_Dataset | 0 | 0 | 1,432 | 0 |
| MIP-2016-regression | 155,870 | 0 | 0 | 0 |
| Mobile_Phone_Market_in_Ghana | 0 | 0 | 607 | 2,346 |
| Moneyball | 9,856 | 0 | 1,624 | 0 |
| SAT11-HAND-runtime-regression | 510,600 | 0 | 27,150 | 0 |
| Shop_Customer_Data | 0 | 2,000 | 0 | 35 |
| boston | 5,566 | 0 | 0 | 0 |
| chscase_foot | 1,578 | 0 | 0 | 0 |
| colleges | 226,016 | 0 | 87,917 | 0 |
| communities_and_crime | 0 | 0 | 1 | 0 |
| house_prices_nominal | 52,560 | 0 | 348 | 0 |
| housing_price_prediction | 0 | 545 | 0 | 0 |
| us_crime | 0 | 0 | 39,202 | 0 |

## Production source inventory

Archive verification:

```text
4c8481107153593eb98ef5bb677b00dedfa04cd4c31441babf696a8d100f207c  dataset-latest.zip
```

Command:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
/usr/bin/time -v python notes/unified-uq/talent100/inventory_talent.py \
  --data-root /root/repos/TALENT/full_benchmark_download/dataset-latest/data \
  --output-csv notes/unified-uq/talent100/talent_dataset_latest_production_inventory.csv \
  --output-json notes/unified-uq/talent100/talent_dataset_latest_production_inventory.json
```

Result: 300 metadata directories, exactly 100 regressions, 100 valid, `success=true`, all ten main role checks and every sensitivity check valid. Every dataset has ten distinct main test hashes; every sensitivity test count equals its official test count.

- Inventory scientific hash: `sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c`
- Inventory JSON file SHA256: `9d5acecf4473ddf9b74a55c382c937bf144a83724defda7fed1900539fcfae1d`
- Wall time: 270.28 s; MaxRSS: 342,824 KiB.

| Quantity across 100 regressions | minimum | median | maximum | total |
|---|---:|---:|---:|---:|
| total rows | 506 | 7,501 | 78,732 | 1,301,004 |
| raw features | 4 | 10.5 | 266 | 2,958 |
| encoded features | 4 | 14.5 | 8,725 | 13,033 |
| encoded float64 bytes | 34,944 | 1,193,176 | 492,997,400 | 795,867,536 |
| projected compact bytes | 61,608 | 987,959 | 9,767,687 | 197,387,892 |

Source NPY bytes total 240,150,284. Inventory simulation did not materialize eleven dense OHE matrices per dataset.

## Model-discarding equivalence

The center bundle has two tested modes. Production TALENT uses `predictions_only_model_discarding`: each clone receives the same bootstrap rows and estimator seed, predicts the same pool/test arrays in the same order, increments `center_fit_count`, and is deleted instead of appended. Bootstrap indices, OOB mask/counts, float64 raw arrays, medians, NumPy-higher quantiles, component hashes, and config hashes are unchanged.

The aleatoric path likewise fits lower/median/upper in the existing order for each bootstrap, stores OOB-pool and test predictions in float64 RAM arrays, applies the same crossing guards and median reductions, increments `fit_count == 3*B_al`, and retains zero models. No memmap path was added; TALENT-100 does not require it.

`tests/test_model_discarding_equivalence.py` contains eight direct comparisons:

- centers: OLS, RF, ExtraTrees, and XGBoost;
- aleatoric: QRF, QXGB, and ExpectileGAM;
- all six OOB policies, calibrated parameters, intervals, strict metrics, beta-zero identities, and pointwise ratios.

All installed comparisons were bitwise equal (`max residual = 0`); no library-specific tolerance exception was needed. Runtime audits require `center_fit_count=B_ep`, `aleatoric_fit_count=3*B_al`, empty center/aleatoric model collections, prediction arrays in RAM, and `memmap_used=false`.

## Low-B compact smokes

All commands used the production inventory, `--seed 777 --b-ep 20 --b-al 5 --n-jobs 1 --smoke --resume-policy overwrite-all`, one-thread BLAS variables, output root `notes/unified-uq/talent100/round3_scientific_low_b_smokes`, and prefix `talent_round3_low_b`. The family and dataset varied as shown:

| Family / dataset | runner seconds | process wall | MaxRSS KiB | selected center | selected aleatoric | validation |
|---|---:|---:|---:|---|---|---|
| main / cpu_act | 64.663 | 70.81 | 404,972 | XGBoost | ExpectileGAM | ok |
| official sensitivity / cpu_act | 62.188 | 68.40 | 403,900 | XGBoost | ExpectileGAM | ok |
| main / Moneyball | 49.179 | 54.29 | 369,540 | OLS | ExpectileGAM | ok |
| main / Mobile_Phone_Market_in_Ghana | 218.400 | 223.81 | 1,912,716 | XGBoost | QRF | ok |
| main / Shop_Customer_Data | 12.553 | 18.04 | 282,592 | Lasso | ExpectileGAM | ok |

Moneyball exercised object numeric values and numeric NaNs; Mobile exercised numeric and categorical missingness; Shop exercised object targets and categorical missingness. All nine center and all three aleatoric records were present and successful. The MLP screen emitted its normal max-iteration convergence warning for Moneyball/Mobile, but was not hidden or removed.

Independent validation returned `ok` for all five jobs. Across reconstructed metrics, the maximum CSV absolute discrepancy was `4.547473508864641e-13`; stored pointwise width-ratio arrays were bitwise identical, and every job's seven CSV rows shared the exact NPZ/manifest test hash. Partial aggregation found 4 main jobs/28 rows and 1 sensitivity job/7 rows; both `full_suite_complete=false` as required.

These low-B jobs are implementation evidence only. Forced aleatoric OOB coverage is recorded because B_al=5; none can become a production scientific result.

## Tests and static checks

The requested full command, with all BLAS thread variables set to one:

```bash
python -m pytest -q test_*.py tests
```

Result: **214 passed, 1 warning, 4,059 subtests passed in 365.10 s**. The warning is the established sklearn coordinate-descent convergence warning in the screening acceptance test.

Additional evidence:

- role-aware adapter/protocol targeted suite: 30 passed;
- current real compact-artifact corruption matrix: 54 passed;
- `py_compile` passed for the changed scientific modules/runners/tests;
- `git diff --check` passed;
- `ruff` is not installed in the shell or available project environments, so `ruff check` could not run;
- `conda` is not installed in this execution shell. The repository-capable Python 3.11 environment was used with one-thread BLAS; `.venv-pcsuq-oob` lacked pytest.

## Files changed or completed this round

- Role/split/scientific code: `talent_dataset_adapter.py`, `talent_inventory_contract.py`, `benchmark_protocol.py`, `component_bundle.py`, `unified_uq.py`, `notes/unified-uq/oob_pilot_runner.py`, and `notes/unified-uq/talent100/talent_oob_benchmark_runner.py`.
- Inventory: `notes/unified-uq/talent100/inventory_talent.py`, `inventory_schema.json`, and updated production inventory JSON/CSV.
- Tests: `tests/test_talent_dataset_adapter.py`, `test_talent_oob_protocol.py`, `test_talent_metrics.py`, `test_talent_round2b_adversarial.py`, `test_talent_round2b_artifacts.py`, and `test_model_discarding_equivalence.py`.
- Durable evidence/docs: the protocol-separated `round3_scientific_low_b_smokes/` artifacts, this report, and concise `AGENTS.md` contract updates.

The repository was already broadly dirty from prior rounds. No unrelated edits were reset, cleaned, reverted, committed, or pushed.

## Remaining blockers

1. No real B_ep=1000/B_al=100 compact job has run under the new main protocol. That full-B local/SCF pilot and measured MaxRSS are required before an SCF-readiness claim.
2. No Slurm bundle, CPU parallelism profile, SCF dependency check, submission, or `/scratch` artifact was produced in this round.
3. Production remains 0/1,000 main jobs and 0/100 sensitivity jobs. Low-B smoke artifacts are permanently nonproduction.

Accordingly, model-discarding equivalence is satisfied, but **SCF readiness is not claimed**.
