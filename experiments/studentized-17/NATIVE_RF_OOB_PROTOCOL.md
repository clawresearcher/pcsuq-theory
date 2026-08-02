# Fixed-RF OOB studentized ablation

## Purpose

This is the no-screening mechanistic ablation for the primary screened protocol in `SCREENED_NATIVE_OOB_PROTOCOL.md`. It replaced the ad-hoc combined aleatoric/epistemic denominator during protocol development and remains the direct fixed-RF OOB analogue of the fixed RF absolute-residual scale:

```latex
\hat s(x)\approx E\left[|Y-\hat m(X)|\mid X=x\right].
```

It does not use aleatoric quantile endpoints, epistemic envelopes, a max/min rule, scale-learner screening, or a `q >= 1` restriction.

## Fixed contract

Label: `native_rf_oob_absolute_residual_v2`

For each dataset and seed:

1. Use the complete uncapped seeded outer 80% non-test pool and preserved 20% test rows from the frozen aligned-OOB artifact.
2. Require the source manifest's exact hash of `(X, y, ordered feature names)` to match the current dataset before fitting anything. The corrected source uses the original frozen jobs for 16 datasets and a production `B_ep=1000`, `B_al=100` all-21-feature rebuild for `data_computer`; the historical five-feature computer artifact is rejected by this check.
3. Use the literal frozen row-OOB center prediction `m_oob_i` for every pool row and the literal all-bootstrap center prediction `m_test(x)` for test rows. Do not refit or alter the center.
4. Construct one target per pool row:

```latex
r_i=|Y_i-\hat m_{\mathrm{OOB},i}(X_i)|.
```

5. Fit exactly one fixed scale learner to `(X_pool, r)`:

```text
RandomForestRegressor(
    n_estimators=100,
    min_samples_leaf=5,
    max_features=0.33,
    random_state=42,
    n_jobs=1,
    bootstrap=True,
    oob_score=True,
)
```

Squared-error tree fitting makes this an estimator of conditional mean absolute prediction error for the row-OOB center construction, not a Gaussian conditional standard deviation.

6. For pool row `i`, define `s_oob_i` as the mean prediction from only those RF trees whose native bootstrap omitted row `i`. The implementation reconstructs the tree masks and requires exact agreement with sklearn's `oob_prediction_`; zero-eligible-tree rows fail.
7. For test rows, define `s_test(x)` as the ordinary all-tree RF mean prediction.
8. Use the raw RF scales directly. Require them to be finite and strictly positive; apply no relative or numerical floor. All 170 full-run pool/test scale vectors satisfy this requirement. A post-hoc v1 sensitivity gave a no-floor/floored mean-dataset score ratio of 1.000003 and identical median multiplier, so removing the floor changes no conclusion while eliminating its arbitrary constant.
9. Calibrate over the full pool:

```latex
R_i=\frac{|Y_i-\hat m_{\mathrm{OOB},i}(X_i)|}{s_{\mathrm{OOB},i}}.
```

10. Use the exact direct finite-sample rank:

```latex
k=\left\lceil(n_{pool}+1)(1-\alpha)\right\rceil,
\qquad \gamma=R_{(k)},\qquad \alpha=0.1.
```

11. Predict:

```latex
\left[\hat m_{test}(x)-\gamma\hat s_{test}(x),\;\hat m_{test}(x)+\gamma\hat s_{test}(x)\right].
```

## Validity label

`two_stage_approximately_oob`, `strict_response_exclusion=false`.

The direct scale target for row `i` uses a center prediction that excludes `i`, and the scale prediction used to score row `i` uses RF trees that exclude target `r_i`. Thus both stages have direct focal-row exclusion. However, residual targets for other rows can retain indirect dependence on `Y_i` through the inherited multi-stage aligned-OOB center construction. Native RF OOB does not erase that earlier path, so this is not claimed to be strict leave-one-response-out conformal.

## Why native RF OOB instead of outer-bagging RF clones

A `RandomForestRegressor` is already a bagged ensemble. Native tree-level OOB gives the required row-excluded scale predictions with 100 trees total. Wrapping 100 separate 100-tree RF clones creates roughly 10,000 trees per job without changing the scale estimand. The native construction is the scientifically cleaner and computationally proportional default.

## Pilot gate (v1, floor nonbinding)

Four heterogeneous datasets × two seeds, fixed before the full run:

- finite results: 8/8;
- positive scale/residual Pearson correlation: 8/8, mean 0.422;
- minimum native OOB trees per row: 19;
- the now-removed v1 relative floor bound 0 rows in every pilot job;
- mean coverage: 0.924;
- mean dataset score ratio: 0.885 versus additive OOB, 0.974 versus PCS OOB, and 1.029 versus CLEAR OOB.

Checked pilot artifacts: `results/native-rf-oob-pilot/`.

## Full 17-dataset result

Across 17 datasets × seeds 777–786 (170 jobs):

- mean coverage: **0.910226**;
- macro interval score / response range: **0.227430**;
- macro width / response range: **0.156791**;
- mean dataset score ratio: **0.807606 vs additive OOB**, **0.966400 vs PCS OOB**, and **1.005404 vs CLEAR OOB**;
- score wins: **164/170 vs additive**, **126/170 vs PCS**, and **61/170 vs CLEAR**;
- held-out test scale/absolute-residual Spearman: positive in **170/170** jobs, mean **0.492148**;
- pool OOB scale/residual Pearson: positive in **170/170** jobs, mean **0.484276**;
- median scale q90/q10 ratio: **3.161**;
- median conformal multiplier: **2.020**;
- minimum native OOB trees for any calibration row: **16**.

The median multiplier near two is interpretable: the RF estimates conditional mean absolute error, while the 90% conformal radius is naturally a larger multiple of that scale. Against the rejected combined denominator, the clean comparison excludes `data_computer` because its historical combined-scale artifact used the obsolete five-feature scope. On the remaining 160 exactly compatible jobs, native RF wins 81, has mean dataset score ratio 0.989924, essentially equal width (ratio 1.003014), and higher coverage (0.910621 versus 0.905177).

Checked full artifacts: `results/native-rf-oob-full-777-786/`.
