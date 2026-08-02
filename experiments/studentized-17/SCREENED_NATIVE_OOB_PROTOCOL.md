# Screened native-forest OOB studentized protocol

Protocol label: `screened_native_forest_oob_absolute_residual_v1`

Status: frozen before the diverse 4-dataset × 2-seed pilot and 17-dataset × 10-seed run.

## Purpose

This is the practical parity counterpart to PCS/CLEAR OOB. It retains the exact shared screened center and gives studentization one scale-family screening opportunity on the same temporary non-test split. The fixed-RF `native_rf_oob_absolute_residual_v2` remains the mechanistic ablation.

## Fixed contract

For every dataset and seed:

1. Use the corrected uncapped aligned-OOB source, exact outer 80% pool / untouched 20% test rows, literal row-OOB pool center, and literal all-bootstrap test center.
2. Fail closed unless current `X`, `y`, ordered feature names, source manifest, center hash, pool/test IDs, and recorded screening IDs match.
3. Reuse the source manifest's temporary 75% screen-train / 25% screen-validation partition of the non-test pool. Do not screen the center again.
4. Define the common scale target on pool rows:

```latex
r_i=|Y_i-\hat m_{\mathrm{OOB},i}(X_i)|.
```

5. Screen this declaration-ordered candidate registry, all with 100 trees, `random_state=42`, `n_jobs=1`, `bootstrap=True`, and `oob_score=True`:

| Order | Family | `min_samples_leaf` | `max_features` |
|---:|---|---:|---:|
| 0 | RandomForest | 5 | 0.33 |
| 1 | RandomForest | 5 | 1.0 |
| 2 | RandomForest | 10 | 0.33 |
| 3 | RandomForest | 10 | 1.0 |
| 4 | ExtraTrees | 5 | 0.33 |
| 5 | ExtraTrees | 5 | 1.0 |
| 6 | ExtraTrees | 10 | 0.33 |
| 7 | ExtraTrees | 10 | 1.0 |

6. Fit every candidate only on screen-train `(X,r)` and score it on screen-validation by RMSE in natural absolute-residual units. Select minimum RMSE; exact ties retain declaration order. Candidate failures are recorded. Outer-test features and responses are forbidden from screening.
7. Refit the selected template on the full non-test pool. For pool row `i`, compute its scale from only selected-forest trees whose bootstrap omitted `i`, and require exact agreement with sklearn's OOB regression prediction. Use the all-tree mean for test scales.
8. Require every pool/test scale to be finite and strictly positive. Apply no relative or numerical floor.
9. Calibrate `r_i/s_i` over the full pool with the direct exact finite-sample rank at `alpha=0.1`; apply the resulting multiplier to the frozen test center and selected full-fit test scale.
10. Persist candidate configs, validation predictions/RMSEs, selected template, screen rows/hashes, final OOB counts/scales, intervals, source hashes, and resume identity.

## Validity label

`two_stage_approximately_oob`, `strict_response_exclusion=false`.

The outer test set is untouched, and both center and final scale predictions directly exclude each focal pool row. This is nevertheless not strict leave-one-response-out conformal: the inherited center has indirect cross-row response paths, and temporary screening responses choose the scale template before those rows are reused in full-pool fitting/calibration.

## Pilot frozen before execution

Datasets: `data_energy_efficiency`, `data_airfoil`, `data_insurance`, `data_protein_structure`.

Seeds: 777–778.

Correctness-only gates for proceeding to the full run:

- 8/8 jobs complete with exact source/split identities;
- all stored intervals/metrics and every successful screening RMSE independently reconstruct;
- at least one successful candidate per job; all candidate failures retained;
- selected candidate is exactly the declaration-order-tied RMSE minimizer;
- selected full-pool scale is finite and positive with at least one OOB tree per row;
- no scale floor binds;
- no outer-test row or response is used in screening.

Performance is recorded but is not a pilot pass/fail criterion.

## Decision rule

The screened protocol becomes the primary practical studentized arm only if the full 17×10 run improves paired mean-dataset interval score over fixed-RF v2 without a systematic marginal-coverage loss. Fixed-RF v2 remains reported regardless. Paired uncertainty/sensitivity should aggregate seeds within dataset before treating datasets as the sampling units.

## Reproduction

Use `/root/.venvs/pcsuq-oob/bin/python` for both production fitting and aggregation. From this directory:

```bash
PY=/root/.venvs/pcsuq-oob/bin/python
$PY run_screened_native_oob.py \
  --datasets data_energy_efficiency data_concrete data_insurance data_airfoil \
    data_debutanizer data_qsar data_parkinsons data_kin8nm data_computer \
    data_powerplant data_naval_propulsion data_miami_housing data_elevator \
    data_ca_housing data_superconductor data_protein_structure data_diamond \
  --seeds 777 778 779 780 781 782 783 784 785 786 \
  --workers 6 --output-dir /tmp/studentized17-screened-native-full-v1 --no-resume
```

Aggregate with `$PY analyze_screened_native_oob.py` using the same datasets/seeds, the raw output root above, and `results/screened-native-oob-full-777-786/` as output. The analyzer independently checks candidate predictions/RMSEs, tie selection, interval reconstruction, metrics, hashes, paired references, fixed-RF comparisons, and bootstrap provenance. The OOB venv is the canonical artifact environment (Python 3.11.15, NumPy 2.4.6); run tests separately with system `python -m pytest` because the production venv intentionally does not contain pytest.

## Pilot outcome

All correctness gates passed:

- 8/8 jobs and 64/64 candidate fits completed;
- four candidate configurations were selected;
- all screening RMSEs, selections, hashes, intervals, and metrics independently reconstructed;
- no floor bound and the minimum selected-model OOB count was 18 trees;
- mean-dataset score ratio versus fixed-RF v2 was 0.998247 with 4/8 job wins; performance was not a pilot gate.

## Full 17-dataset outcome

Across seeds 777–786 (170 jobs):

- mean coverage: **0.910773**;
- macro interval score / response range: **0.226006**;
- macro width / response range: **0.156958**;
- mean-dataset score ratios: **0.803016 vs additive**, **0.961014 vs PCS**, **0.972942 vs PCS+**, **0.999751 vs CLEAR**, and **1.001237 vs CLEAR+**;
- job-level score wins: **165/170 vs additive**, **136/170 vs PCS**, **121/170 vs PCS+**, **68/170 vs CLEAR**, and **65/170 vs CLEAR+**;
- versus fixed-RF v2: score ratio **0.994557**, **91/170** wins, width ratio **1.002361**, and coverage difference **+0.000547**;
- all **1,360/1,360** candidate screens succeeded; seven of eight configurations were selected;
- held-out scale/residual Spearman was positive in **170/170** jobs, mean **0.505821**;
- minimum selected-model OOB count: **16** trees; no floor bound.

A deterministic 100,000-resample bootstrap over the 17 seed-averaged datasets gave a 95% interval **[0.989753, 0.998936]** for the screened/fixed mean score ratio and **[-0.000263, 0.001422]** for the coverage difference. These are dataset-level stability summaries, not population-generalization guarantees. The score improves on only **9/17** dataset means (two-sided sign-test `p=1.0`), so the aggregate gain is magnitude-driven rather than a universal per-dataset win. Fifteen of 17 datasets select more than one configuration across seeds, confirming that the adaptive choice is consequential but not perfectly stable.

Bootstrap provenance is checked at `results/screened-native-oob-full-777-786/fixed_native_dataset_bootstrap.json` (file SHA-256 `0711f32c625c5435176f4e766d8ddd525988a7da6fe511f69ba23a797d1f6ace`): seed `20260715`, 100,000 Python 3.11.15 / NumPy 2.4.6 PCG64 resamples under `/root/.venvs/pcsuq-oob/bin/python`, sorted dataset order, exact seed-averaged inputs, all three quantiles, and little-endian resample-index SHA-256 `97ac1dea90cc61e5a2120b125429e53098df0b2db56eb5118b7356863ed37727`. `analyze_screened_native_oob.py` regenerates this file and binds its SHA-256 in the aggregate audit.

Selection frequencies:

| Selected scale | Jobs |
|---|---:|
| RF leaf 5, features 1.0 | 71 |
| ExtraTrees leaf 5, features 1.0 | 36 |
| RF leaf 5, features 0.33 | 33 |
| RF leaf 10, features 1.0 | 18 |
| RF leaf 10, features 0.33 | 5 |
| ExtraTrees leaf 5, features 0.33 | 5 |
| ExtraTrees leaf 10, features 1.0 | 2 |

The frozen decision rule passes: screened native forest becomes the primary practical studentized arm, while fixed-RF v2 remains the required ablation. Checked results are in `results/screened-native-oob-full-777-786/`. Raw archive SHA-256: `95527875f6e48524a907bd92031efcb4aff19c46e7288b78ce67c8affcdac454`.
