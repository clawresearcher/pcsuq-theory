# Studentized conformal protocol recommendation

Date: 2026-07-15 — revised after adding parity-matched scale-family screening, removing the obsolete row cap, rejecting the combined aleatoric/epistemic scale, and correcting the `data_computer` feature-source contract.

## Verdict

Use two scientifically parallel protocols:

1. **Fixed split conformal:** XGBoost center plus a random forest trained on five-fold cross-fitted absolute residuals.
2. **Practical OOB conformal:** the literal aligned-OOB center plus a scale learner selected from a predeclared RF/ExtraTrees family on the same temporary non-test screen split used by PCS/CLEAR; native selected-forest OOB predictions provide calibration scales. Keep the one-fixed-RF version as the mechanistic ablation.

Both use the canonical studentized form

```latex
R_i=\frac{|Y_i-\hat m(X_i)|}{\hat s(X_i)},
\qquad
C(x)=\left[\hat m(x)-\gamma\hat s(x),\;\hat m(x)+\gamma\hat s(x)\right].
```

In both cases, `s(x)` estimates local conditional mean absolute prediction error, not a Gaussian standard deviation. This follows the normalized/local conformal construction much more closely than the rejected endpoint-based combined scale.

The old 5,000-row cap is gone from code, protocol identity, tests, and current results. Historical capped artifacts remain explicitly labeled for provenance.

## Scale estimand

For either protocol the scale target is an exclusion-based absolute residual. In the fixed protocol, each OOF center is fitted on 80% of construction rows and therefore supplies a proxy for the final center refit on 100% of construction; in the OOB protocol, the target uses the frozen row-OOB center directly. Schematically:

```latex
r_i=|Y_i-\hat m_{-i}(X_i)|,
```

where `-i` means five-fold exclusion in the fixed construction and row-OOB exclusion in the practical construction. A squared-error RF fitted to `(X_i,r_i)` estimates the conditional mean of that exclusion-based residual target. It should not be read as an exact Gaussian SD or, for the fixed protocol, as the exact conditional error distribution of the larger final refit.

A global rescaling of `s(x)` is absorbed by the calibrated multiplier `gamma`; the scientifically important object is the relative scale surface across `x`.

## Fixed uncapped protocol

1. Seeded outer 80% fit pool / 20% preserved test, with no cap.
2. Seeded inner 75% construction / 25% calibration.
3. Generate five-fold cross-fitted XGBoost predictions on construction rows.
4. Fit a 100-tree RF scale to the resulting absolute residuals:

```text
RandomForestRegressor(
    n_estimators=100,
    min_samples_leaf=5,
    max_features=0.33,
    random_state=42,
    n_jobs=1,
)
```

5. Refit the final XGBoost center on all construction rows.
6. Apply the declared thin positivity floor, calibrate normalized residuals by exact direct rank, and use no `gamma>=1` restriction.

All model fitting remains inside construction rows, so this retains the ordinary split-conformal marginal validity argument.

### Fixed results: 17 datasets × 10 seeds

| Quantity | Result |
|---|---:|
| Mean coverage | **0.901098** |
| Macro interval score / response range | **0.265386** |
| Mean dataset score ratio to same-center additive | **0.857881** |
| Mean dataset width ratio to additive | **0.939825** |
| Score wins versus additive | **160/170** |
| Median multiplier | **1.984742** |

Removing the cap changed 100 jobs and improved 99 of them relative to the historical capped run. The uncapped/capped mean dataset score ratio is 0.9163. Test scale/absolute-residual Spearman is positive in 170/170 jobs, mean 0.3984. Studentized coverage across scale quintiles is nearly flat at 0.899–0.907, while additive coverage falls from 0.984 to 0.748.

The uncapped run re-evaluates the previously selected RF protocol; it does not rerun the entire old capped candidate-selection tournament. See `FIXED_UNCAPPED_PROTOCOL.md`.

## Screened native-forest OOB protocol

Primary label: `screened_native_forest_oob_absolute_residual_v1`.

1. Use the complete uncapped outer fit pool and literal frozen aligned-OOB center. Fail closed unless current `(X, y, ordered feature names)`, manifest, center, pool/test rows, and recorded screening rows match. The corrected source retains 16 frozen datasets and uses a production all-21-feature `B_ep=1000`, `B_al=100` rebuild for `data_computer`.
2. Construct `r_i=|Y_i-m_oob_i(X_i)|` for every pool row.
3. Reuse the recorded temporary 75% screen-train / 25% screen-validation partition. Screen eight fixed 100-tree RF/ExtraTrees configurations spanning leaf sizes `{5,10}` and feature fractions `{0.33,1.0}` by validation RMSE on absolute OOB residuals; ties retain declaration order. Do not touch outer-test features or responses.
4. Refit the selected template on the full pool with `bootstrap=True,oob_score=True`.
5. For calibration row `i`, use the mean prediction from only selected-forest trees whose bootstrap omitted `i`; require exact agreement with sklearn's OOB prediction. For test rows, use the all-tree mean.
6. Require raw pool/test scales to be finite and positive, apply no floor, calibrate `r_i/s_oob_i` by exact rank, and predict `m_test(x) +/- gamma*s_test(x)`.
7. Persist all candidate configs, validation predictions/RMSEs, selection records, rows/hashes, final scales/OOB counts, intervals, and source identities.

Fixed-RF label `native_rf_oob_absolute_residual_v2` remains unchanged as the no-screening mechanistic ablation.

### OOB results: exact paired 17 datasets × 10 seeds

| Method | Macro interval score / range | Macro width / range | Mean coverage |
|---|---:|---:|---:|
| CLEAR+ OOB | 0.220997 | 0.164821 | 0.906155 |
| CLEAR OOB | 0.221545 | 0.165912 | 0.906409 |
| **Screened native-forest studentized OOB** | **0.226006** | **0.156958** | **0.910773** |
| Fixed-RF studentized OOB | 0.227430 | 0.156791 | 0.910226 |
| PCS+ OOB | 0.228653 | 0.159049 | 0.906240 |
| PCS OOB | 0.231012 | 0.164830 | 0.907043 |
| Additive OOB | 0.272118 | 0.177603 | 0.902734 |

Paired mean-dataset comparisons for screened studentization:

- score ratio **0.803016** versus additive; **165/170** wins;
- score ratio **0.961014** versus PCS; **136/170** wins;
- score ratio **0.972942** versus PCS+; **121/170** wins;
- score ratio **0.999751** versus CLEAR; **68/170** wins;
- score ratio **1.001237** versus CLEAR+; **65/170** wins;
- score ratio **0.994557** versus fixed RF; **91/170** wins, width ratio **1.002361**, and coverage difference **+0.000547**.

The frozen decision rule therefore promotes screened native forest to the practical headline. A 100,000-resample bootstrap over 17 seed-averaged datasets gives screened/fixed score-ratio interval **[0.989753, 0.998936]** and coverage-difference interval **[-0.000263, 0.001422]**; these are stability summaries, not population guarantees. Only **9/17** dataset means improve (two-sided sign-test `p=1.0`), so the modest aggregate gain is magnitude-driven, not universal. The deterministic procedure, seed `20260715`, exact inputs, quantiles, and resample-index hash are preserved in `results/screened-native-oob-full-777-786/fixed_native_dataset_bootstrap.json`.

All **1,360/1,360** candidate screens succeeded, and seven of eight configurations were selected. Held-out scale/absolute-residual Spearman is positive in **170/170** jobs, mean **0.505821**. Median scale q90/q10 is **3.597**, median conformal multiplier is **2.023**, and the minimum selected-model OOB tree count is **16**. No floor binds.

### Replacement of the combined scale

The former denominator `sqrt(A(x)^2+E(x)^2)` is rejected as the primary studentized protocol. It mixed residual-quantile endpoints and center-instability envelopes without directly estimating one coherent residual-scale estimand.

The historical combined-scale `data_computer` artifact used the obsolete five-feature scope, so it is not paired with the corrected 21-feature run. On the remaining 160 exactly compatible jobs, screened native forest wins 96, has mean-dataset score ratio 0.983864, essentially unchanged width (ratio 1.005720), and better coverage (0.911378 versus 0.905177). Keep the combined method only as an exploratory sensitivity, not as “studentized conformal.”

## Feature-contract correction

An independent audit found that the first native-RF full run combined a historical five-feature `data_computer` center artifact with the current 21-feature scale input. That hybrid table is superseded and its raw archive is labeled invalid in `RAW_ARTIFACTS_MANIFEST.json`. The loader now fails closed on the exact hash of `X`, `y`, and ordered feature names and independently recomputes the center-component hash.

All ten computer source jobs were rebuilt with all 21 features at the production `B_ep=1000`, `B_al=100` settings. The corrected computer studentized score improved from 12.584386 to 8.791378 (10/10 seed-level improvements), but the paired references improved similarly; this is why the corrected native/CLEAR ratio is slightly above one rather than slightly below it. The other 160 native result rows are numerically identical to the pre-correction run.

## Validity boundary

The fixed protocol is ordinary split conformal.

The practical OOB protocols are labeled `two_stage_approximately_oob`, `strict_response_exclusion=false`. The center prediction for row `i` excludes `i`, and the selected-forest scale prediction used to score `i` excludes target `r_i`. However, residual targets for other rows can retain indirect dependence on `Y_i` through the inherited multi-stage center artifact. In the screened protocol, temporary validation responses also choose the scale template before those rows are reused in the full-pool fit and calibration. The outer test remains untouched, but these dependence paths preclude a strict leave-one-response-out validity claim.

## Artifacts

- Primary screened OOB protocol: `SCREENED_NATIVE_OOB_PROTOCOL.md`
- Fixed-RF OOB ablation: `NATIVE_RF_OOB_PROTOCOL.md`
- Corrected fixed protocol: `FIXED_UNCAPPED_PROTOCOL.md`
- Screened OOB checked results: `results/screened-native-oob-full-777-786/`
- Fixed-RF OOB checked results: `results/native-rf-oob-full-777-786/`
- Corrected aligned source: `/root/pcsuq-artifacts/aligned-oob-17/full-feature-merged-v2/`
- Corrected computer-source archive: `/root/pcsuq-artifacts/aligned-oob-17/archives/data-computer-full21-bep1000-bal100-v1.tar.gz` (SHA-256 `c972c7056d5047e720fe12c4403edd65eb2c228fc734fcdcd67a32f05c331690`)
- Screened native raw archive: `/root/pcsuq-artifacts/studentized-17/raw/screened-native-oob-full-777-786-v1.tar.gz` (SHA-256 `95527875f6e48524a907bd92031efcb4aff19c46e7288b78ce67c8affcdac454`)
- Fixed-RF native raw archive: `/root/pcsuq-artifacts/studentized-17/raw/native-rf-oob-full-feature-corrected-777-786-v2.tar.gz` (SHA-256 `a614e4ba45d59972394888378ae06d261815b50ce3bccb134f07f20999114de9`)
- Fixed checked results: `results/fixed-uncapped-all-777-786/`
- Raw content-addressed archives: `RAW_ARTIFACTS_MANIFEST.json`
- Historical capped selection evidence: `FIXED_PROTOCOL_SELECTION.md`

No exact paired multiplicative artifact exists under these same center/split contracts; historical multiplicative results should remain separately labeled rather than joined into this table.
