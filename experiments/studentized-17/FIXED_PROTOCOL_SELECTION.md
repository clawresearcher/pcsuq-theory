# Historical capped fixed-protocol selection record

> **Superseded protocol warning:** these numerical results used the obsolete
> first-5,000 fit-pool cap. The current benchmark is uncapped. Keep this file as
> provenance for the old artifacts, not as the current fixed recommendation.

Selection date: 2026-07-14. The working session selected the method on seeds 777–781 before inspecting 782–786, but the experiment tree had no immutable pre-run commit or code snapshot. Therefore 782–786 are reported as held-out replication evidence, **not** as an independently certifiable preregistered confirmation.

## Selected protocol

Label: `fixed_studentized_xgb_rf_oof5_75_v1`  
Runner candidate: `xgb_rf_abs_oof5_75`

1. Outer split: sklearn shuffled 80% fit pool / 20% preserved test, seeded by the benchmark seed.
2. **Historical protocol only:** cap the resulting fit pool to its first 5,000 rows. This step is obsolete and is why the results below are superseded.
3. Inner split: 75% construction / 25% calibration, using the same seed.
4. Center learner: `XGBRegressor(random_state=42, n_jobs=1)` with the source/default XGBoost 3.2.0 parameters.
5. Residual labels: five-fold cross-fitted center predictions within the inner-construction rows only, using `KFold(n_splits=5, shuffle=True, random_state=seed)`. Each construction row is predicted exactly once by a center fit that excludes it.
6. Residual target: absolute cross-fitted residual `|y-m_oof(x)|`.
7. Scale learner: `RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.33, random_state=42, n_jobs=1)`.
8. Final center: refit the same XGB configuration on all inner-construction rows; use it literally for calibration and test centers.
9. Positive floor: `max(1e-12*construction_response_range, 0.05*median(positive absolute cross-fitted residual))`, applied identically to calibration/test scales.
10. Score: `|y-m(x)|/s(x)` on untouched inner-calibration rows.
11. Exact finite-sample rank: `ceil((n_cal+1)*(1-0.1))`; no PCS-style gamma>=1 restriction.
12. Interval: `m(x) +/- q*s(x)`.

All center/scale design and fitting stays inside the inner-construction rows, so this remains ordinary split conformal with a fixed predeclared training algorithm. It uses neither model screening nor OOB calibration. Cross-fitting is used only to construct less biased residual labels.

## Selection evidence

Checked artifacts: `results/fixed-development-777-781/`.

Across 17 datasets × seeds 777–781:

| Candidate | Macro mean interval score / test response range | Mean coverage | Score wins vs literal paired additive |
|---|---:|---:|---:|
| **XGB + RF MAD, OOF5** | **0.289444** | 0.902841 | 77/85 |
| XGB + QRF q90, OOF5 | 0.291150 | 0.901744 | 75/85 |
| source RF/RF, in-sample residuals | 0.310860 | 0.904477 | 85/85 |

The selected method is 0.59% better than the q90-QRF challenger and 7.40% better than source RF/RF on the macro normalized interval-score criterion. It is best on 10/17 dataset means; source RF/RF is best on seven. q90-QRF is never the best of the three at the dataset-mean level.

The source RF/RF protocol produces the largest studentization gain relative to its own additive center, but its weaker center makes its absolute normalized interval score worse. The fixed protocol is chosen on final interval quality, not on how dramatically scale normalization rescues a weak center.

## Held-out replication rule

Seeds 782–786 were excluded from method selection. Their role is to assess replication, coverage stability, and catastrophic failures. The protocol was not switched after observing them. Because the code/protocol was not committed or content-addressed before execution, this is stronger than an all-seed development analysis but weaker than a prospectively frozen confirmatory benchmark.

## Held-out replication outcome

Checked artifacts: `results/fixed-heldout-replication-782-786/`.

The selected method replicated without a ranking reversal:

- macro normalized interval score: 0.289641 (development 0.289444);
- mean coverage: 0.904051 (development 0.902841);
- paired-additive score wins: 83/85;
- q90-QRF challenger score: 0.291747;
- source RF/RF score: 0.314211.

Across all ten seeds (`results/fixed-all-777-786/`), the selected method has score 0.289543, mean coverage 0.903446, and 160/170 paired-additive score wins. The seven jobs below 0.88 coverage occur on 154–479-row test sets except one 268-row Insurance test; every dataset's ten-seed mean coverage lies between 0.8967 and 0.9186. There is no dataset-level undercoverage collapse.

## Descriptive local-allocation diagnostic

Checked artifacts: `results/fixed-all-777-786/scale-quintiles/`.

Binning each test set by the selected method's predicted scale is descriptive and does **not** claim conditional validity. It nevertheless shows the intended adaptation clearly:

| Predicted-scale quintile | Paired additive coverage | Studentized coverage | Studentized scaled width |
|---:|---:|---:|---:|
| 1 (lowest) | 0.9831 | 0.8978 | 0.1082 |
| 2 | 0.9619 | 0.9003 | 0.1535 |
| 3 | 0.9365 | 0.9039 | 0.1913 |
| 4 | 0.8833 | 0.9026 | 0.2366 |
| 5 (highest) | 0.7550 | 0.9128 | 0.3371 |

Scale and absolute test residual have positive Spearman correlation in 170/170 jobs (mean 0.388), and the median q90/q10 scale ratio is 2.80. Studentization converts the additive method's 0.983-to-0.755 coverage gradient into 0.898-to-0.913 while allocating roughly 3.1 times more width to the highest- than lowest-difficulty quintile.
