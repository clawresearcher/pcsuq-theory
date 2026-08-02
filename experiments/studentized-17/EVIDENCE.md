# Studentized conformal protocol evidence — 2026-07-14

## Existing PCS source and artifacts

- Official PCS class: `/root/repos/PCS_UQ/src/conformal_methods/regression/studentized_conformal.py`.
- It fits one mean model on inner training rows, then the same-family scale model to **absolute in-sample mean-model residuals** on those rows.
- Calibration score is `abs(y-m(x))/abs(scale_prediction)` with direct rank `ceil((n_cal+1)*(1-alpha))`.
- Source primary uses inner 50/50; `_alt` uses 75/25.
- The paper notebook selects `studentized_conformal_RandomForest`, not XGBoost. Source RF is 100 trees, minimum leaf 5, maximum features 0.33, random state 42.
- The historical grid has 17 datasets × 9 same-family mean/scale learners × 2 allocations = 306 aggregate files. Superconductor/75-25/ElasticNet has 9 rather than 10 seeds; every other cell has 10.
- Macro mean scaled width / mean coverage:
  - RF/RF 50/50: 0.240994 / 0.902226.
  - RF/RF 75/25: 0.226717 / 0.903397.
  - ExtraTrees/ExtraTrees 50/50: 0.275826 / 0.899810.
  - ExtraTrees/ExtraTrees 75/25: 0.262076 / 0.901851.
  - XGB/XGB 50/50: 0.406141 / 0.900668.
  - XGB/XGB 75/25: 0.339563 / 0.904390.
- RF 75/25 is narrower than RF 50/50 on 16/17 datasets (Insurance is the exception), with mean paired width ratio about 0.925.
- These historical artifacts lack interval score and cannot select the final method alone.
- Against canonical fixed-XGB additive 50/50, RF/RF 75/25 has 3.6% lower ratio-of-macro widths, mean dataset width ratio 1.018, median dataset ratio 0.912, and wins 11/17 datasets; mean coverage difference is +0.00190. It is much wider on Airfoil, Energy, Concrete, Parkinsons, and Kin8nm.
- Prior aligned split work found XGB scale clones fitted to tiny in-sample XGB residuals can collapse and induce huge calibration q; OOB/cross-fitted residual targets address that failure mode. See `experiments/aligned-oob-17/reports/method-development/pilot-report-v2.md:252-270`.

## Literature facts

### Lei et al., *Distribution-Free Predictive Inference for Regression* (JASA 2018; arXiv:1604.04173v2)

Section 5.2 uses locally weighted residuals `|Y-m(X)| / rho(X)`, where `rho(x)` estimates conditional **mean absolute deviation**. MAD is preferred to standard deviation because it exists for some heavy-tailed distributions without finite variance. In split conformal, mean and MAD are fit on the training half, normalized residuals are ranked on the held-out half, and prediction is `m(x) +/- rho(x)*q`. Local scaling improves heteroscedastic behavior but can inflate length under homoskedasticity.

### Papadopoulos, Gammerman & Vovk (2008), normalized nonconformity for regression

This is an early normalized-nonconformity formulation. Later random-forest conformal work treats scale or difficulty estimation as the efficiency problem. The method is better understood as normalized/local adaptive conformal than as estimating a literal Gaussian SD.

### *Co-optimization for Adaptive Conformal Prediction* (arXiv:2603.01719v1)

For a fixed center, the locally shortest symmetric conditional interval radius is the conditional `(1-alpha)` quantile of the folded residual `|Y-m(X)|`, not necessarily its mean or variance. This motivates a q90 folded-residual scale candidate at alpha 0.1; final conformal calibration still globally rescales it.

### CLAPS (arXiv:2512.01384v4)

This frames local conformal normalization as predictive difficulty and combines learned heteroscedastic noise with an epistemic term. It supports testing scales that include weak-support/model-instability effects rather than pure observation variance. Our two-stage OOB construction remains approximate response exclusion and receives no elementary exact-coverage claim.

## Statistical implications

1. **Absolute residual/MAD is the default target:** robust, literature-supported, and viable under heavier tails than variance targets.
2. **Squared residual then square root is a sensitivity:** plausible for Gaussian scale families but outlier-sensitive and dependent on second moments.
3. **Log absolute residual is a robust shape sensitivity:** it changes relative scale geometry; global scale magnitude is irrelevant after calibration.
4. **Conditional q90 folded residual is a serious finalist:** it directly targets the local symmetric radius at alpha 0.1.
5. **Positive global scale multiplication is interval-invariant:** compare relative geometry, zero/floor behavior, q, and final intervals.
6. **Any positive floor must be explicit and audited:** never inherit the PCS gamma>=1 restriction.
7. **Fixed split validity:** all center/scale construction stays inside inner training; untouched held-out calibration gives ordinary split-conformal marginal validity for a predeclared protocol.
8. **Screened OOB validity:** rowwise OOB center and scale predictions give direct stagewise exclusion, but residual labels depend indirectly on center fits that can include the focal response. Label `two_stage_approximately_oob`, `strict_response_exclusion=false`.

## Candidate priorities after pruning

Fixed development emphasizes:

- RF mean / RF MAD scale, inner 75/25 (strong historical reference).
- RF/RF 50/50 source-primary reference.
- XGB mean / RF MAD scale, especially 75/25 and cross-fitted residual targets.
- XGB mean / q90 folded-residual scale via QRF and QXGB, 75/25 and cross-fitted targets.
- Squared/log targets only as bounded diagnostics.

MLP and generic linear families are dropped from new fitting. XGB/XGB mean-absolute scale is diagnostic, not a presumptive finalist.

## Historical artifact-only endpoint/envelope screen

> This screen is retained as exploratory evidence. Its combined
> aleatoric/epistemic denominator has been rejected as the primary studentized
> protocol in favor of the direct absolute-residual RF scale documented in
> `NATIVE_RF_OOB_PROTOCOL.md`.

Script: `analyze_existing_oob_artifacts.py`.

Checked outputs: `results/artifact-oob-screen/`.

The script discovers the single immutable externalized jobs tree, verifies exact reconstructed test rows and strict metric hashes, loads all 170 completed B_ep=1000/B_al=100 component artifacts, and evaluates five scale geometries × two declared floor policies. It fits no models. Two consecutive runs produced byte-identical outputs.

- Candidate rows: 1,700.
- Failures: 0.
- Source digest over 510 NPZ/audit/y records: `070040a648a48d15b494dc3963f35fb66cefa10e7c68392ce6d8f8ba20685e46`.
- Canonical reference CSV SHA-256 is recorded in `audit.json`.

Best scale:

```text
scale(x) = sqrt(
  ((aleatoric_upper(x)-aleatoric_lower(x))/2)^2
  + max(center(x)-epistemic_lower(x), epistemic_upper(x)-center(x))^2
)
```

The 5%-MAD floor bound a mean pool fraction of only 0.00000129 and caused no material aggregate change at reported precision (one job's interval score changed by about 5e-6; aggregate differences were around 1e-9). This is a combined predictive-difficulty scale, not a pure aleatoric MAD estimate.

Paired against literal OOB additive over all 170 jobs:

- mean dataset interval-score ratio: **0.815470**;
- mean dataset width ratio: **0.899551**;
- ratio of macro scaled widths: **0.882937**;
- score wins: **166/170**;
- mean coverage: **0.904930**, difference **+0.002214**;
- mean dataset score ratio to PCS: **0.975096**;
- mean dataset score ratio to CLEAR: **1.016005**.

The development/held-out-replication split is stable:

- seeds 777–781: score ratio 0.816468, 83/85 wins;
- seeds 782–786: score ratio 0.814471, 83/85 wins.

The combined candidate's q is near one: median 1.004531, 5th–95th percentile 0.766091–1.299387. Pure aleatoric half-span is conventional but weaker: score ratio 0.842613, width ratio 0.940174, and 159/170 wins versus additive; it is about 5.2% worse than CLEAR by mean dataset score.

The combined scale is no longer the recommended OOB method. The primary replacement, `screened_native_forest_oob_absolute_residual_v1`, reuses the common screened center, screens eight prespecified RF/ExtraTrees local-MAE scales by RMSE on the recorded temporary non-test split, refits the winner on the full pool, and uses selected-forest native OOB predictions for calibration scales. It fail-closes on exact data/feature/source/screen-row hashes; the corrected `data_computer` source uses all 21 features. Across 170 jobs it has coverage 0.910773 and mean-dataset score ratios 0.803016 versus additive, 0.961014 versus PCS, and 0.999751 versus CLEAR. It improves on fixed-RF v2 with ratio 0.994557 and 91/170 wins without coverage loss. Against the historical combined scale, the clean 160-job noncomputer comparison gives 96 wins and ratio 0.983864. Fixed `native_rf_oob_absolute_residual_v2` remains the no-screening ablation. See `SCREENED_NATIVE_OOB_PROTOCOL.md` and `NATIVE_RF_OOB_PROTOCOL.md`.
