# TALENT-100 partial benchmark: PCS-UQ-focused scientific analysis

**Snapshot:** `talent100_oob_quick_partial_20260713T104142Z.tar`  
**Archive SHA-256:** `33eb885b0dc2046baf456261a8e469de9a1893d25f6f27bae7cacf18f1310192` (verified)  
**Analysis date:** 2026-07-13

## Scope and integrity

The snapshot contains 942/1000 main jobs and 84/100 official-split sensitivity jobs. Main results represent 99 datasets; 84 have all ten seeds. `colleges` had no completed main job when the snapshot was taken. All remaining omissions were still running, not failed.

A lightweight local audit parsed all 1,026 row CSVs and audit JSONs:

- 7,182 unique dataset-seed-method rows;
- all jobs report audit status `ok`;
- all essential coverage, width, pinball, interval-score, and RMSE fields are finite;
- B_ep=1000, B_al=100, smoke=false throughout;
- one code-bundle identity and the two expected protocol identities;
- no read failures or duplicate result keys.

This is not the expensive full NPZ validator. It is sufficient for analysis because the metric code and serialization contract were already tested, while selected outlier NPZs were opened directly for diagnosis.

## Metric definitions

The PCS-UQ paper's Table S2 column labeled “Mean Width” is not raw width. For each dataset-seed it is

```text
mean_i(U_i - L_i) / [max_i(y_i) - min_i(y_i)]
```

where the denominator is the range of the **held-out test responses**. The paper then averages this scaled width over seeds. The TALENT field `mean_width_scaled` matches this definition exactly. I first average seeds within dataset, then weight datasets equally for the macro number below.

This metric is odd because its normalizer is random across test splits and uses held-out labels. That is not training leakage, but it injects avoidable variance. Within a dataset-seed, method width ratios are unaffected because the denominator cancels.

Three width-ratio summaries must be kept distinct:

1. **Ratio of macro paper widths:** `mean_d(width_method,d) / mean_d(width_PCS,d)`.
2. **Mean dataset ratio of widths:** `mean_d[width_method,d / width_PCS,d]`.
3. **Mean pointwise ratio:** first compute `mean_i[w_method,i / w_PCS,i]` within each seed, then average seeds and datasets.

The third gives enormous implicit weight to rows where PCS is extremely narrow. It is not interchangeable with either of the first two.

## Headline main-protocol results

Dataset-unweighted summaries over the 97 represented datasets after excluding `mv` and `Brazilian_houses_reproduced` from every method's paired macro average. These are the two datasets on which PCS's hard gamma >= 1 restriction prevents calibration from shrinking grossly overconservative raw intervals; their behavior is reported separately below rather than silently mixed into the headline.

| Method | Coverage | Paper-style mean scaled width | Ratio of macro widths | Mean dataset width ratio | Mean pointwise ratio | Median score ratio | Score wins vs PCS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Additive OOB | 0.9004 | 0.2775 | 1.060 | 1.172 | 7.102 | 1.140 | 18/97 |
| Empirical split additive | 0.9007 | 0.2882 | 1.101 | 1.248 | 7.352 | 1.222 | 16/97 |
| PCS-UQ OOB | 0.9042 | 0.2618 | 1.000 | 1.000 | 1.000 | 1.000 | reference |
| PCS-UQ+ OOB | 0.9033 | 0.2410 | 0.921 | 0.946 | 1.000 | 0.996 | 64/97 |
| CLEAR OOB | 0.9026 | 0.2516 | 0.961 | 0.985 | 1.032 | 0.949 | 95/97 |
| CLEAR+ OOB | 0.9024 | 0.2426 | 0.927 | 0.968 | 1.029 | 0.944 | 95/97 |
| CLEAR-A OOB | 0.9017 | 4.1758 | 15.950 | 13.687 | 9.901 | 1.018 | 45/97 |

`Median score ratio` is the median across datasets of mean interval score divided by PCS's mean interval score. At fixed alpha, the two-sided pinball and interval-score ratios coincide under the implemented definitions.

The comparison is stable on the cleaner subset of 82 fully ten-seed datasets after the same exclusions:

- PCS+: mean dataset width ratio 0.950; mean pointwise ratio 0.993.
- CLEAR: mean dataset width ratio 0.982; mean pointwise ratio 1.019.
- CLEAR+: mean dataset width ratio 0.969; mean pointwise ratio 1.016.
- CLEAR and CLEAR+ beat PCS interval score on 80/82 dataset means.

### Interpretation

- **CLEAR is the strongest main method.** It reduces the mean dataset width ratio about 1.5% and median interval score about 5.1%, with mean coverage 0.9026 instead of PCS's 0.9042. It wins score on 95/97 datasets.
- **CLEAR+ is slightly stronger but mostly dormant.** It ties CLEAR exactly in 656/942 jobs. Positive beta occurs in 286 jobs. The aggregate width gain is real but concentrated.
- **PCS+ produces a headline width reduction but modest score improvement.** It ties PCS in 334/942 available jobs and beats PCS score on 64/97 included dataset means; median score ratio is 0.996. Its macro width ratio of 0.921 looks much stronger than its mean dataset ratio of 0.946 because high-width datasets receive more influence in the former.
- **Additive intervals hit nominal coverage but are inefficient under heteroskedasticity.** Both additive variants are wider and score worse than PCS on most datasets.
- **CLEAR-A's mean is unusable.** Its median dataset width ratio is only 1.033, but a handful of explosions raise the mean ratio to 13.7 and the paper-style macro width to 4.18.

## Why the pointwise ratio tells a different story

PCS+ and CLEAR+ add a positive floor and recalibrate the global multiplier. That can shrink wide PCS intervals while expanding the narrowest PCS intervals. Mean width falls, but `mean(w_method / w_PCS)` heavily penalizes those local expansions.

Examples:

| Dataset/method | Ratio of mean widths | Mean pointwise ratio |
|---|---:|---:|
| Facebook Comment Volume, additive | 0.571 | 10.76 |
| Facebook Comment Volume, PCS+ | 0.714 | 1.484 |
| `volume`, additive | 0.595 | 14.86 |
| WLAN 3D target, additive | 7.08 | 241.17 |
| WLAN complete target, additive | 5.14 | 132.34 |

For Facebook, PCS widths go as low as 0.0077; the largest additive/PCS pointwise ratio is 1,684. For the WLAN target, PCS widths are around 0.00035 on the narrowest rows, so a modest absolute additive interval becomes a ratio in the hundreds.

Strict pointwise ratios are undefined in 16/942 dataset-seed jobs:

- `Goodreads-Computer-Books`: AdaBoost-selected PCS has 1–2 exact zero-width test intervals in eight seeds.
- `satellite_image`: the response has only six levels; RandomForest-selected PCS has 106–145 exact zero-width rows in eight seeds. The two XGBoost-selected seeds do not have this issue.

I did not insert epsilon or silently discard those rows. The macro pointwise summaries use the 926 jobs where every PCS denominator is positive.

**Scientific take:** report the pointwise average because it was requested and is diagnostically useful, but do not use it as the primary efficiency headline. It can reverse conclusions for entirely legitimate local width redistribution.

## Outlier investigations

### CLEAR-A tail-collapse failures

CLEAR-A centers intervals at the shared center learner, uses only aleatoric left/right radii, fixes beta=0 and lambda=1, then conformally scales by gamma. The aleatoric learner is selected by median-prediction RMSE—not tail loss. If one side radius is nearly zero, exact conformal scaling requires a huge gamma.

| Dataset | Target structure | Mean scaled width | Mean coverage | Worst gamma | Diagnosis |
|---|---|---:|---:|---:|---|
| CookbookReviews | 6 levels; median and 95th percentile both 5 | 309.3 | 0.857 | 823 | QRF right radius median 0.0038; huge asymmetric scaling |
| analcatdata_supreme | 10 levels; mass at 2.3 | 9.77 | 0.900 | 2,356 | QXGB median radii around 1e-5; extreme split instability |
| Laptop Prices | continuous, missing numeric values, heavy price tail | 21.77 | 0.858 | 447 | QXGB radii include near-zero floor and huge upper tail; maximum test width about 2.87 million |
| WLAN complete target | 3 response levels | 12.70 | 0.918 | 200 | QRF median radii around 4e-6, but rare radii near 0.7 |
| WLAN target | 3 response levels | 4.22 | 0.919 | 124 | same discrete-tail collapse |
| pol_reg / pole | 11 levels, mostly 0 or 100 | 3.67 / 3.59 | 0.902 / 0.903 | about 68 | median radii around 0.01, tail radii above 15 |
| volume | zero-inflated comment counts, maximum 2,412 | 0.610 | 0.907 | 54 | QXGB upper tail radius reaches 1,463 |

Calibration coverage on the OOB fit pool is correctly about 0.900 in these jobs. The artifacts are internally coherent. The failure is that a center-RMSE screening objective chooses a tail-poor aleatoric geometry, and CLEAR-A has no epistemic radius or beta floor to stabilize it. Main CLEAR/CLEAR+ do not exhibit these explosions.

This strengthens the previous 17-dataset finding from Insurance: aleatoric screening should use tail-aware cross-fitted pinball/interval score, not median RMSE alone. CLEAR-A should remain an ablation, not a competitive baseline.

### PCS gamma-floor overcoverage

PCS enforces gamma >= 1. On `mv` and `Brazilian_houses_reproduced`, the raw bootstrap envelope already covers about 99.5–99.7% of test cases. Calibration cannot shrink it:

- `mv`: mean PCS coverage 0.9966; gamma=1 for all ten seeds.
- Brazilian houses: mean PCS coverage 0.9950; gamma=1 for all ten seeds.

CLEAR selects gamma below one (and adjusts lambda) and returns near-0.90 coverage with much narrower intervals. These two datasets inflate PCS's all-included macro coverage from the typical dataset median of 0.9035 to 0.9060. After the declared paired exclusion, PCS mean coverage is 0.9042. This is policy behavior, not a computational failure.

### Low-coverage PCS datasets

The lowest mean PCS coverage is 0.886 on `housing_price_prediction` (545 total rows), followed by 0.894 on two other small datasets. These look like finite-test/split variation rather than a broad undercoverage pattern. The 5th–95th percentile of dataset-mean PCS coverage is approximately 0.898–0.916 after including the high-coverage floor cases.

## Consistency with PCS-UQ Table S2 and the previous 17-dataset run

### Dataset identity

There are 11 literal target-multiset overlaps:

Computer, Miami, Diamond, Insurance, Elevator, Airfoil, Powerplant, Concrete, Debutanizer, Kin8nm, and Protein.

Two tempting name matches are not literal:

- TALENT `Parkinsons_Telemonitoring` targets motor UPDRS; PCS-UQ `data_parkinsons` targets total UPDRS.
- TALENT `Superconductivty` has 21,197 rows and 81 features; PCS-UQ has 21,263 rows and 79 features.

TALENT's two toxicity QSAR datasets are not the paper's 5,742-row, 500-feature QSAR data. Naval, Energy, and CA Housing are absent from this TALENT-100 subset.

### PCS-UQ paper comparison on the 11 exact overlaps

- Coverage MAE: 0.00465; 8/11 within 0.005.
- Scaled-width MAE: 0.00461; 9/11 within 0.005.
- Excluding the known Kin8nm protocol-sensitive width outlier, width MAE is 0.00148.
- Mean TALENT/paper coverage across these datasets: 0.9035 / 0.9065.
- Mean TALENT/paper scaled width: 0.1676 / 0.1706.

Important rows:

| Dataset | TALENT cov/width | Paper cov/width | Previous aligned cov/width | Interpretation |
|---|---|---|---|---|
| Computer | 0.9012 / 0.0682 | 0.902 / 0.066 | 0.9032 / 0.1141 | TALENT all-21-feature result fixes the previous five-feature mistake and returns to paper/repository scale |
| Kin8nm | 0.9013 / 0.2201 | 0.905 / 0.256 | 0.9043 / 0.2201 | exactly consistent with the previous uncapped aligned run; paper/repository difference remains protocol/model-selection sensitive |
| Airfoil | 0.9027 / 0.1322 | 0.917 / 0.133 | 0.9219 / 0.1340 | width agrees; coverage differs under different test rows |
| Concrete | 0.9058 / 0.1698 | 0.918 / 0.171 | 0.9204 / 0.1753 | same pattern: close width, lower coverage on TALENT splits |
| Protein | 0.9041 / 0.4901 (9 seeds) | 0.902 / 0.491 | 0.9024 / 0.4897 | strong consistency |

The same seeds do not imply the same split here. TALENT concatenates its official train/validation/test partitions before the repeated split; the previous PCS files use repository row order. For every exact overlap, the persisted test-response arrays differ. On continuous Airfoil/Concrete/Kin8nm the overlap is roughly what one expects from two independent 20% samples. That explains why coverage can move while ten-seed widths remain close.

### All-method comparison against the previous 17-dataset run

Excluding Computer's known old five-feature bug, ten exact overlaps give:

| Method | Coverage MAE | Scaled-width MAE | Median new/old width ratio | Median new/old score ratio |
|---|---:|---:|---:|---:|
| Additive OOB | 0.00459 | 0.00178 | 0.996 | 1.006 |
| PCS-UQ | 0.00599 | 0.00193 | 0.997 | 1.004 |
| PCS-UQ+ | 0.00491 | 0.00116 | 0.998 | 1.005 |
| CLEAR | 0.00513 | 0.00252 | 0.994 | 1.006 |
| CLEAR+ | 0.00410 | 0.00201 | 0.994 | 1.006 |
| CLEAR-A | 0.00452 | 0.02527 | 0.993 | 1.002 |

CLEAR-A's width MAE is dominated by Insurance: it remains pathological but is 0.544 in TALENT versus 0.765 previously. This is expected screening/split instability, not general method inconsistency.

**Verdict:** the main PCS/CLEAR results are consistent with the previous 17-dataset benchmark once dataset identity, Computer's feature bug, and different split rows are handled. They are also remarkably close to PCS-UQ Table S2 in width. The main unresolved paper discrepancy remains Kin8nm, while Computer is now corrected.

## Official-split sensitivity snapshot

Across the 84 datasets with both sensitivity seed 777 and main seed 777, median sensitivity/main width ratios are:

- additive 0.999;
- empirical additive 1.006;
- PCS 0.999;
- PCS+ 0.996;
- CLEAR 1.008;
- CLEAR+ 1.001;
- CLEAR-A 0.996.

Mean coverage changes are between -0.0021 and +0.0012. Individual datasets can swing substantially because the test sets differ, but there is no aggregate protocol reversal.

## Bottom line

1. **CLEAR/CLEAR+ are the real positive result:** materially better interval score on 95/97 included datasets, modestly narrower mean widths, and coverage closer to 0.90 than PCS.
2. **PCS+ is weaker than its macro width headline suggests:** about 5.4% narrower by mean dataset ratio, but almost exactly tied under average pointwise ratios and median interval score.
3. **Mean pointwise width ratio is a dangerous headline:** it can be dominated by tiny PCS denominators and can reverse the ratio-of-means conclusion. Report it, but beside—not instead of—the other two summaries.
4. **CLEAR-A fails badly on discrete/zero-inflated or tail-unstable datasets:** this is an expected consequence of median-RMSE aleatoric screening plus beta=0 and no epistemic radius.
5. **Overlap consistency is good:** paper-style widths match closely on 9/11 literal overlaps; prior-run widths match to roughly 0.1–0.3 percentage points for main methods after excluding the old Computer bug.
6. **The partial snapshot is already scientifically informative:** the complete-84 subset reproduces the same conclusions. Final stragglers may adjust macro decimals but are unlikely to reverse the method ranking.

## Machine-readable outputs

All are under `/root/talent-partial-analysis/analysis/`:

- `headline_method_summary.csv`
- `dataset_method_summary.csv`
- `dataset_method_diagnostics.csv`
- `pointwise_ratio_pathologies.csv`
- `zero_pcs_width_cases.csv`
- `clearA_catastrophic_summary.csv`
- `talent_vs_pcsuq_exact_overlap.csv`
- `overlap_target_identity.csv`
- `overlap_split_identity_summary.csv`
- `talent_vs_previous17_all_methods.csv`
- `official_sensitivity_summary.csv`
- `light_integrity.json`
