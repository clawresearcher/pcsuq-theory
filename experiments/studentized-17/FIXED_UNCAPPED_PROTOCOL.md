# Uncapped fixed studentized protocol

Date: 2026-07-14

## Contract

Current label: `fixed_uncapped_development`  
Candidate: `xgb_rf_abs_oof5_75`

1. Seeded outer 80% fit pool / 20% preserved test; **no row cap**.
2. Seeded inner 75% construction / 25% untouched conformal calibration.
3. Generate one five-fold cross-fitted XGBoost prediction for every construction row.
4. Form absolute residual targets `r_i=|y_i-m_oof_i(x_i)|`. Because each OOF center uses 80% of the construction rows while the deployed center is refit on 100%, these targets are an exclusion-safe proxy for the deployed center's local error, not exact draws from its conditional error distribution.
5. Fit `RandomForestRegressor(n_estimators=100,min_samples_leaf=5,max_features=0.33,random_state=42,n_jobs=1)` on all construction `(X_i,r_i)` pairs.
6. Refit the final XGBoost center on all construction rows.
7. Predict scale on calibration/test rows, apply the declared thin 5%-median-residual floor, calibrate `|y-m(x)|/s(x)` by exact direct rank, and return `m(x) +/- q*s(x)`. There is no `q>=1` floor.

Because center and scale design/fitting use only construction rows and calibration/test responses remain untouched, this is ordinary split conformal with the usual marginal validity argument under exchangeability.

## Corrected 17-dataset result

Across 17 datasets × seeds 777–786 (170 jobs):

- mean coverage: **0.901098**;
- macro interval score / response range: **0.265386**;
- mean dataset score ratio to literal same-center additive: **0.857881**;
- mean dataset width ratio to additive: **0.939825**;
- score wins versus additive: **160/170**;
- median multiplier: **1.984742**;
- q05–q95 multiplier: **1.815643–2.462109**.

The uncapped run changes 100/170 jobs relative to the historical capped artifacts. Its mean dataset score ratio to the capped selected protocol is 0.9163 and it improves 99/100 changed jobs, while mean coverage changes from 0.90345 to 0.90110.

## Local-allocation diagnostic

Across predicted-scale quintiles, studentized coverage is 0.8991, 0.8996, 0.9003, 0.8992, and 0.9074. The literal additive comparator declines from 0.9838 in the lowest-scale quintile to 0.7476 in the highest. Test scale/absolute-residual Spearman is positive in 170/170 jobs, mean 0.3984.

## Scope of the correction

This run re-evaluates the previously selected XGB + OOF5-RF scale protocol under the correct uncapped data contract. The earlier candidate-selection tournament used the obsolete cap, so this evidence does not independently prove that RF remains the best of every old scale learner under uncapped data. It does establish that the RF protocol itself remains strong and improves materially when given the full pool.

Checked artifacts: `results/fixed-uncapped-all-777-786/`. Historical capped evidence remains labeled as such in `FIXED_PROTOCOL_SELECTION.md`.
