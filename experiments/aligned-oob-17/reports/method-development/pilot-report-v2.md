# Faithful four-dataset aligned pilot v2

Date: 2026-07-11

Branch: `pcsuq-plus-experiments` (no commit or push)

## Decision summary

The v2 pilot completed successfully for all four datasets at seed 1729 with
`B_ep=1000`, `B_al=100`, alpha 0.1, and ten finite diagnostic rows per
dataset. The eight aligned rows pass strict paired validation on one literal
test-row set and denominator. The two paper-learner-reference rows are kept in
a separate diagnostic result family and use the same 75/25 split; they are not
exact paper reproductions.

The main scientific result is that the earlier shared-studentized narrowness
was not one phenomenon. Fixed-RF paper references largely close the v1 gaps on
airfoil, concrete, and energy, showing a strong learner-family/protocol effect.
Within the screened-XGBoost family, shared OOB residual targets are much larger
and differently shaped than single-center in-sample targets; this prevents the
extreme normalized-score multipliers seen for the single-center XGBoost scale
models on airfoil and concrete. Computer selects RandomForest, so its aligned
single-center and paper-RF studentized policies coincide and the shared/single
width difference is only 0.86%.

Coverage is not uniformly nominal in this one-seed pilot. Computer undercovers
for all eight aligned methods (0.872--0.893), and the energy fixed-RF paper
reference covers only 0.818. These are reported as scientific results, not
filtered or silently skipped.

## Exact protocol and implementation

- Outer split: full source dataset 80% non-test / 20% test with sklearn
  `train_test_split(..., random_state=1729)`. Test rows are never capped or
  resampled.
- Cap: after the outer split, only the computer non-test pool is deterministically
  subsampled to 5,000 rows. The capped non-test pool is split 75% training / 25%
  calibration. Counts are computer 3750/1250/1639, airfoil 901/301/301,
  concrete 618/206/206, and energy 460/154/154.
- Computer features, in exact recorded order: `freeswap`, `runqsz`, `freemem`,
  `vflt`, `fork` from `importances.csv`. Other datasets use all input columns in
  source order.
- Center screening: the nine PCS-UQ source candidates, validation R-squared
  descending, `top_k=1`, candidate-order tie break, `n_jobs=1`. The selected
  template is cloned for every one of the 1,000 epistemic bootstrap fits.
- Shared bundle: one manifest-attached `SharedEpistemicBundle` supplies literal
  indices, OOB masks/counts, estimator seeds, raw predictions, OOB-train center,
  all-model calibration/test centers, epistemic radii, residual targets, and
  hashes to PCS, PCS+, CLEAR, CLEAR+, and the two shared-center baselines.
- CLEAR aleatoric screening: median residual models QRF, QXGB, and Expectile
  GAM are fitted on `[X_train, center_train_oob]` with signed
  `shared_residual_train`. Selection minimizes RMSE against
  `y_calib-center_calibration` on `[X_calib, center_calibration]`. One selected
  lower/median/upper `B_al=100` collection is fitted once (300 fits total); the
  exact same calibration/test dictionaries are passed to CLEAR and CLEAR+.
- PCS/PCS+: exact score rank, `gamma_min=1`, beta grid size 21. CLEAR/CLEAR+:
  exact score rank, lambda grid `linspace(0,.09,10) + logspace(-1,2,401)`, beta
  grid size 21. All use alpha 0.1.
- `additive_shared_center`: exact absolute residual rank around the shared
  B=1000 median center.
- `studentized_shared_center`: a fresh clone of the screened winning center
  configuration is fitted once to `abs(shared_residual_train)`; calibration and
  test use the shared centers and absolute scale predictions, exact rank, and
  no gamma floor.
- `additive_single_center`: one fresh screened-template clone fitted on training
  rows, exact held-out residual rank, no residual learner.
- `studentized_single_center`: one fresh screened-template center clone and one
  fresh same-configuration scale clone; the scale target is exactly the
  absolute in-sample center residual. Exact normalized rank and no floor are
  used.
- `additive_paper_learner_reference`: fixed source-parameter XGBoost, but the
  aligned 75/25 split and seed 1729. It is a learner reference, not an exact
  paper reproduction.
- `studentized_paper_learner_reference`: fixed source-parameter RandomForest for
  both mean and scale, matching the notebook-selected published comparison,
  again on the aligned 75/25 split. Published aggregates use different seeds
  and split allocation.
- Metrics come only from `strict_paired_regression_metrics`; pinball is the
  correct two-sided definition and interval score is the standard alpha-scaled
  score. `validate_paired_metric_records` validates exactly the eight aligned
  methods. No observation is filtered.

The runner writes one atomic rows CSV, audit JSON, and compressed array archive
per dataset before aggregation. The array archive contains row IDs, all
epistemic/aleatoric bootstrap indices and seeds, test responses, and every
interval. The audit JSON records manifests, screening, configs, hashes,
diagnostics, timing, and source aggregate paths.

## Center screening

Scores are validation R-squared; bold values are winners. Lasso and ElasticNet
are retained as failed source candidates: installed `celer 0.7.4` cannot
construct them against this sklearn version (`LinearModelCV` rejects
`n_alphas`). They were recorded and excluded, never silently replaced.

| candidate | computer | airfoil | concrete | energy |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.963011 | **0.946471** | **0.905918** | **0.998217** |
| RandomForest | **0.966780** | 0.716027 | 0.794717 | 0.981592 |
| ExtraTrees | 0.781340 | 0.489353 | 0.655612 | 0.983069 |
| AdaBoost | 0.935211 | 0.670086 | 0.796627 | 0.972380 |
| OLS | 0.724188 | 0.556096 | 0.640050 | 0.919631 |
| Ridge | 0.724188 | 0.556184 | 0.640048 | 0.918376 |
| Lasso | error | error | error | error |
| ElasticNet | error | error | error | error |
| MLP | 0.147114 | -21.649177 | 0.658451 | 0.744127 |

## Aleatoric screening

Scores are median signed-residual RMSE; lower is better.

| candidate | computer | airfoil | concrete | energy |
| --- | ---: | ---: | ---: | ---: |
| QRF | 3.570136 | 1.433734 | 5.182860 | 0.407268 |
| QXGB | 3.619714 | **1.402753** | 5.144409 | **0.405382** |
| ExpectileGAM | **3.540146** | 1.442254 | **4.969765** | 0.449426 |

## Eight-method aligned results

`mean_width_scaled` and `median_width_scaled` use the one shared test-response
range per dataset. `time_s` is method calibration plus prediction only; total
dataset times including screening and component fitting were 446.18, 66.35,
121.97, and 56.12 seconds in dataset order.

| dataset | method | coverage | mean_width | median_width | mean_width_scaled | median_width_scaled | pinball | interval_score | q/gamma | lambda | beta | time_s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| computer | pcs_uq | 0.8731 | 10.7179 | 9.9666 | 0.1083 | 0.1007 | 0.3810 | 15.2413 | 5.3595 | -- | -- | 0.0725 |
| computer | pcs_uq_plus | 0.8786 | 10.5003 | 9.8476 | 0.1061 | 0.0995 | 0.3802 | 15.2077 | 4.6562 | -- | 0.1277 | 0.0834 |
| computer | clear | 0.8719 | 10.5706 | 10.5348 | 0.1068 | 0.1064 | 0.3617 | 14.4682 | 0.9221 | 1.7579 | -- | 0.2490 |
| computer | clear_plus | 0.8719 | 10.5706 | 10.5348 | 0.1068 | 0.1064 | 0.3617 | 14.4682 | 0.9221 | 1.7579 | 0.0000 | 3.6125 |
| computer | additive_shared_center | 0.8926 | 11.3312 | 11.3312 | 0.1145 | 0.1145 | 0.4122 | 16.4894 | 5.6656 | -- | -- | 0.0003 |
| computer | studentized_shared_center | 0.8774 | 9.9632 | 9.9077 | 0.1006 | 0.1001 | 0.3726 | 14.9048 | 1.7895 | -- | -- | 0.5324 |
| computer | additive_single_center | 0.8920 | 11.4222 | 11.4222 | 0.1154 | 0.1154 | 0.4115 | 16.4595 | 5.7111 | -- | -- | 0.3240 |
| computer | studentized_single_center | 0.8725 | 9.8784 | 9.8193 | 0.0998 | 0.0992 | 0.3761 | 15.0443 | 2.1973 | -- | -- | 0.6880 |
| airfoil | pcs_uq | 0.8904 | 5.2252 | 4.8811 | 0.1498 | 0.1400 | 0.1859 | 7.4366 | 1.2839 | -- | -- | 0.0223 |
| airfoil | pcs_uq_plus | 0.9037 | 5.1547 | 4.8724 | 0.1478 | 0.1397 | 0.1857 | 7.4275 | 1.0530 | -- | 0.4128 | 0.0262 |
| airfoil | clear | 0.9003 | 5.2028 | 4.9643 | 0.1492 | 0.1423 | 0.1832 | 7.3267 | 0.2837 | 3.6940 | -- | 0.1123 |
| airfoil | clear_plus | 0.8904 | 4.9200 | 4.6990 | 0.1411 | 0.1347 | 0.1828 | 7.3125 | 0.5520 | 0.9605 | 0.8474 | 2.1747 |
| airfoil | additive_shared_center | 0.8937 | 5.0287 | 5.0287 | 0.1442 | 0.1442 | 0.2032 | 8.1264 | 2.5144 | -- | -- | 0.0002 |
| airfoil | studentized_shared_center | 0.9070 | 7.3038 | 5.5898 | 0.2094 | 0.1603 | 0.2152 | 8.6067 | 2.7108 | -- | -- | 0.0704 |
| airfoil | additive_single_center | 0.9037 | 5.2974 | 5.2974 | 0.1519 | 0.1519 | 0.1968 | 7.8716 | 2.6487 | -- | -- | 0.0401 |
| airfoil | studentized_single_center | 0.9037 | 11.7952 | 10.4690 | 0.3382 | 0.3002 | 0.3572 | 14.2892 | 24.6270 | -- | -- | 0.0804 |
| concrete | pcs_uq | 0.9612 | 16.8576 | 15.1775 | 0.2261 | 0.2035 | 0.4622 | 18.4898 | 1.6723 | -- | -- | 0.0112 |
| concrete | pcs_uq_plus | 0.9320 | 15.0740 | 13.9701 | 0.2021 | 0.1873 | 0.4463 | 17.8529 | 1.0988 | -- | 1.8192 | 0.0159 |
| concrete | clear | 0.9320 | 16.3069 | 15.2028 | 0.2187 | 0.2039 | 0.4636 | 18.5437 | 0.4080 | 3.0549 | -- | 0.0916 |
| concrete | clear_plus | 0.9320 | 15.0167 | 14.2027 | 0.2014 | 0.1905 | 0.4486 | 17.9450 | 0.1957 | 5.1286 | 7.9404 | 2.1962 |
| concrete | additive_shared_center | 0.9175 | 16.9961 | 16.9961 | 0.2279 | 0.2279 | 0.5575 | 22.3007 | 8.4980 | -- | -- | 0.0003 |
| concrete | studentized_shared_center | 0.9320 | 24.7128 | 19.0751 | 0.3314 | 0.2558 | 0.6849 | 27.3957 | 3.3563 | -- | -- | 0.1301 |
| concrete | additive_single_center | 0.9175 | 16.4348 | 16.4348 | 0.2204 | 0.2204 | 0.5396 | 21.5829 | 8.2174 | -- | -- | 0.0958 |
| concrete | studentized_single_center | 0.9369 | 74.3656 | 39.5541 | 0.9973 | 0.5304 | 1.9882 | 79.5271 | 113.4827 | -- | -- | 0.2083 |
| energy | pcs_uq | 0.9026 | 1.1995 | 1.0316 | 0.0324 | 0.0279 | 0.0361 | 1.4421 | 1.2075 | -- | -- | 0.0092 |
| energy | pcs_uq_plus | 0.9156 | 1.1887 | 1.0493 | 0.0321 | 0.0283 | 0.0353 | 1.4119 | 1.0032 | -- | 0.0958 | 0.0141 |
| energy | clear | 0.9351 | 1.2556 | 1.0927 | 0.0339 | 0.0295 | 0.0353 | 1.4127 | 0.4617 | 1.8514 | -- | 0.0977 |
| energy | clear_plus | 0.9545 | 1.1862 | 1.0820 | 0.0320 | 0.0292 | 0.0346 | 1.3835 | 0.2451 | 2.3988 | 0.7881 | 2.1312 |
| energy | additive_shared_center | 0.9416 | 1.4065 | 1.4065 | 0.0380 | 0.0380 | 0.0423 | 1.6932 | 0.7032 | -- | -- | 0.0002 |
| energy | studentized_shared_center | 0.9026 | 2.6818 | 1.4680 | 0.0724 | 0.0396 | 0.0739 | 2.9543 | 3.1311 | -- | -- | 0.0602 |
| energy | additive_single_center | 0.9351 | 1.4635 | 1.4635 | 0.0395 | 0.0395 | 0.0477 | 1.9070 | 0.7317 | -- | -- | 0.0410 |
| energy | studentized_single_center | 0.8831 | 3.2469 | 2.4568 | 0.0877 | 0.0663 | 0.1010 | 4.0385 | 62.5083 | -- | -- | 0.0763 |

No PCS+ run selected beta zero. CLEAR+ selected beta zero only on computer,
where its intervals are bitwise identical to CLEAR. The other beta-zero
identity fields are correctly not applicable rather than asserted.

## Paired shared-minus-single deltas

| dataset | family | coverage delta | scaled-width delta | relative width delta |
| --- | --- | ---: | ---: | ---: |
| computer | additive | +0.0006 | -0.0009 | -0.80% |
| computer | studentized | +0.0049 | +0.0009 | +0.86% |
| airfoil | additive | -0.0100 | -0.0077 | -5.07% |
| airfoil | studentized | +0.0033 | -0.1288 | -38.08% |
| concrete | additive | 0.0000 | +0.0075 | +3.42% |
| concrete | studentized | -0.0049 | -0.6659 | -66.77% |
| energy | additive | +0.0065 | -0.0015 | -3.89% |
| energy | studentized | +0.0195 | -0.0153 | -17.40% |

The additive comparisons isolate center stabilization and are small (within
5.1% relative width). Studentized comparisons additionally change the scale
target from in-sample residuals to shared OOB-center residuals, producing the
large airfoil/concrete differences.

## Paper-learner references and published RF aggregates

| dataset | reference | coverage | mean scaled width | q | published RF 10-seed scaled width | reference delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| computer | additive XGB | 0.8926 | 0.1204 | 5.9590 | -- | -- |
| computer | studentized RF | 0.8725 | 0.0998 | 2.1973 | 0.0763 | +30.80% |
| airfoil | additive XGB | 0.9037 | 0.1519 | 2.6487 | -- | -- |
| airfoil | studentized RF | 0.8804 | 0.3192 | 2.1751 | 0.3462 | -7.80% |
| concrete | additive XGB | 0.9175 | 0.2204 | 8.2174 | -- | -- |
| concrete | studentized RF | 0.9223 | 0.3019 | 2.5694 | 0.3109 | -2.92% |
| energy | additive XGB | 0.9351 | 0.0395 | 0.7317 | -- | -- |
| energy | studentized RF | 0.8182 | 0.0844 | 1.7770 | 0.1051 | -19.72% |

The local notebook explicitly selects `studentized_conformal_RandomForest` as
the lowest-average-width studentized baseline and plots “Studentized Conformal
(Random Forest)”; it does not select XGBoost for this baseline. These rows use
that RF learner family for mean and scale. They still differ from the aggregate
pickles in train/calibration allocation and seed: v2 is aligned 60/20/20-ish at
seed 1729, while the published artifact aggregates ten other seeds under its
source protocol.

The requested v1 shared-studentized scaled-width deltas versus the ten-seed RF
aggregates were computer +49.26%, airfoil -58.54%, concrete -25.81%, and energy
-70.97%. V2 paper-reference deltas are +30.80%, -7.80%, -2.92%, and -19.72%,
closing 18.46, 50.74, 22.89, and 51.25 percentage points of absolute gap,
respectively. This is strong evidence that learner family and faithful
single-center/in-sample-residual construction explain much of the airfoil,
concrete, and energy discrepancy. The nonzero remainder is consistent with
split allocation, cap/features, and seed differences and cannot be decomposed
from one v2 seed.

## Comparison with v1

V1 was smoke evidence only. It capped the full dataset before the outer test
split, hard-coded QRF, fitted separate CLEAR and CLEAR+ aleatoric collections,
hard-coded RF as the shared studentized scale learner, computed metrics by hand
(including an incorrect-sign pinball expression), omitted manifest/strict
pairing, and had no durable scientific report. V2 corrects all of these and
does not overwrite the v1 artifacts.

For uncapped datasets, PCS, PCS+, and additive shared-center results are
numerically unchanged because their split and bundle path were already aligned.
The studentized shared scaled width changes from 0.1436 to 0.2094 on airfoil,
0.2307 to 0.3314 on concrete, and 0.0305 to 0.0724 on energy because the scale
learner is now the screened XGBoost family rather than hard-coded RF. Computer
also changes split membership because the cap moved after the outer split; its
studentized shared scaled width moves 0.1139 to 0.1006 and coverage 0.9060 to
0.8774. CLEAR/CLEAR+ changes reflect screened aleatoric family plus literal
reuse instead of two QRF refits. V1 pinball values are not directly comparable
to v2's corrected strict definition.

## Comparison with prior round-21 B=100 OOB summaries

The older artifact averages five seeds, uses B=100, OOB-labelled methods, and a
different protocol; it is contextual, not paired evidence. Its coverage / mean
scaled-width values were:

| dataset | CLEAR | CLEAR+ | additive | PCS-OOB | PCS+-OOB |
| --- | --- | --- | --- | --- | --- |
| computer | .9002 / .0665 | .8995 / .0664 | .9024 / .0782 | .9169 / .0724 | .9113 / .0677 |
| airfoil | .9256 / .1658 | .9209 / .1614 | .9130 / .1592 | .9375 / .1493 | .9309 / .1405 |
| concrete | .9233 / .2122 | .9165 / .1966 | .9078 / .1970 | .9340 / .1931 | .9272 / .1783 |
| energy | .9117 / .0316 | .9039 / .0309 | .9000 / .0316 | .9442 / .0336 | .9273 / .0295 |

V2 split PCS/CLEAR widths are generally near these values on airfoil, concrete,
and energy but computer v2 is wider and undercovers more. Because round 21 is
five-seed B=100 OOB and v2 is one-seed B=1000 split with a different computer
test set, neither width nor coverage differences should be attributed to B
alone.

## Studentized diagnosis

- Center stabilization alone is modest: additive shared/single widths differ
  by -5.07% to +3.42%, and center mean absolute differences are 0.243
  (computer), 0.562 (airfoil), 1.569 (concrete), and 0.119 (energy).
- Residual-target shape is large for XGBoost winners. Shared-OOB versus
  single-in-sample target means are 1.187 vs 0.236 on airfoil, 3.250 vs 0.371
  on concrete, and 0.301 vs 0.029 on energy. Corresponding single-center q
  values explode to 24.63, 113.48, and 62.51. The shared target is harder but
  avoids dividing calibration residuals by the extremely small in-sample-fit
  scales produced by the XGBoost clone.
- Model family matters independently. Fixed RF gives scaled widths .3192,
  .3019, and .0844 on airfoil/concrete/energy, much closer to the published RF
  aggregates than either v1's hard-coded shared RF-scale geometry or the
  selected-XGBoost single-center variants.
- Computer selects RF for the shared and single families. Its single-center
  studentized row is therefore identical to the RF paper learner reference and
  differs only 0.86% in width from the shared policy. This is the cleanest
  evidence against a universal “ensemble center causes narrowness” account.
- Split size, cap/features, and seed remain plausible for the residual gaps.
  Computer is uniquely capped with top-five features and has a different v2
  test set than v1. The paper aggregate uses ten different seeds. One v2 seed
  cannot estimate those contributions.

## Verification and failures

- Focused TDD RED: 13 tests, 12 missing-behavior errors and the pre-existing
  strict-metric test green. Initial focused GREEN was 13/13; the final focused
  suite is 14/14 after adding a real one-collection fit/reuse test.
- Full unittest discovery: 85/85 green after extending the closed method labels.
- Compile check passed for the runner, protocol/component/engine modules, and
  all focused acceptance modules.
- PCS/PCS+ harness passed with beta-zero gamma and interval differences 0.0.
- Official/local CLEAR legacy parity harness passed; gamma, lambda, lower,
  upper, and beta-zero differences were all 0.0.
- Production audit: 40/40 finite metric rows; every row has
  `n_test_expected == n_test_evaluated`; four exact test-row hashes; no filtering.
- Every bundle is attached to its `BenchmarkManifest`; every dataset has 1,000
  epistemic and 100 aleatoric bootstrap index rows, 300 aleatoric fits, and
  durable component/seed hashes.
- CLEAR and CLEAR+ share the literal aleatoric calibration/test objects and fit
  the aleatoric collection once. Computer's selected beta-zero CLEAR+ identity
  is bitwise true.
- The only optional screening failures are Lasso and ElasticNet construction
  under the installed celer/sklearn combination; all errors are recorded in
  every audit JSON. MLP emitted convergence warnings but finite scores.
- No dataset job failed or timed out. No commit or push was made.
- Scoped tracked and untracked whitespace checks produced no diagnostics.

## Durable artifacts

Canonical combined files:

- `pilot_aligned_split_b1000_v2_rows.csv`
- `pilot_aligned_split_b1000_v2_summary.json`

For each dataset, `pilot_aligned_split_b1000_v2_<dataset>_{rows.csv,audit.json,arrays.npz}`
provides resumable rows, full manifest/screening/hash diagnostics, and the
literal bootstrap/interval arrays. Historical v1 files remain unchanged.
