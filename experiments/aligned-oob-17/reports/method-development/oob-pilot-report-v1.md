# Aligned practical two-stage-OOB pilot v1

Date: 2026-07-11

Branch: `pcsuq-plus-experiments` (no commit or push)

## Decision summary

The four-dataset pilot completed at seed 1729, alpha 0.1, `B_ep=1000`, and
`B_al=100`. All 24 method rows are finite and strictly paired on each
dataset's untouched outer test set. Raw arrays independently reconstruct every
OOB center/radius, aleatoric component, selected exact rank, and test interval.

The implementation is ready for further experiments, but this one-seed result
is **not yet a sufficient scientific basis for a definitive 17-dataset SCF
run**. Full-pool OOB substantially improves computer coverage relative to the
split-v2 pilot, but all six airfoil methods cover below 0.9 and concrete CLEAR
and CLEAR+ cover 0.888. PCS+ improves interval score on computer and energy,
is identical to PCS on airfoil, and worsens interval score on concrete.
CLEAR+ selects beta zero on all four datasets and is bitwise identical to
CLEAR, so the extra search has no demonstrated benefit here. A multi-seed
four-dataset gate should precede a definitive 17-dataset run.

This benchmark deliberately implements the PI-approved practical two-stage
OOB construction. It is not strict leave-one-response-out cross-fitting:
another row's shared OOB residual target can indirectly depend on a focal
response. Every manifest therefore records `two_stage_oob=true` and
`strict_response_exclusion=false`; no finite-sample conformal-theory claim is
made.

## Frozen protocol

- Full source data are split 80% non-test / 20% test with seed 1729. Test rows
  are never capped, resampled, or filtered.
- Only the non-test pool is capped at 5,000 after the outer split. Computer is
  capped; the other three datasets use their full non-test pools.
- A temporary deterministic 75/25 partition of the capped pool selects the
  center and aleatoric families. Those rows are selection-only. All benchmark
  components are refit on the full capped pool.
- Computer uses the exact `importances.csv` top-five order: `freeswap`,
  `runqsz`, `freemem`, `vflt`, `fork`.
- The center screen uses the frozen nine-family order and validation R-squared.
  Lasso and ElasticNet are sklearn `LassoCV` and `ElasticNetCV`, not celer.
- One literal center ensemble fits exactly 1,000 selected-family clones on the
  full pool. Pool components use only models excluding each row; test
  components use all 1,000 models.
- The signed target is exactly `y_pool - center_pool_oob`. Aleatoric screening
  fits one median candidate on augmented `[X, center_pool_oob]` screen-train
  rows and minimizes signed-residual RMSE on screen-validation rows.
- One selected lower/median/upper aleatoric collection is fit once on the full
  pool: 100 shared bootstrap rows per quantile and 300 total fits. Pool
  predictions use only aleatoric fits excluding each row; test predictions use
  all fits around the shared all-center-model test center.
- PCS and PCS+ use exact direct score ranks with `gamma_min=1`. PCS+ has 21
  beta candidates including exact zero. CLEAR and CLEAR+ use exact direct
  ranks and `linspace(0,.09,10) + logspace(-1,2,401)` for lambda; CLEAR+ has 21
  beta candidates including zero. Studentized methods are absent by design.
- Metrics come only from `strict_paired_regression_metrics` and
  `validate_paired_metric_records`: inclusive coverage, mean/median widths,
  widths scaled by the common test-response range, correct two-sided pinball,
  standard interval score, and the exact full test denominator.

The dedicated `OobBenchmarkManifest` declares one `fit_pool_row_ids` set and
requires `score_row_ids` to equal it in exact order. It does not populate a
field named calibration and does not duplicate the pool into a fake disjoint
split. Temporary screening row IDs and both hashes are separate manifest/audit
fields.

## Learner screening

Center scores are screen-validation R-squared; higher is better. Every
candidate constructed and fit. The MLP emitted sklearn maximum-iteration
convergence warnings on computer, concrete, and energy, but returned finite
scores; these warnings were not converted into silent candidate failures.

| candidate | computer | airfoil | concrete | energy |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.966852 | **0.946471** | **0.905918** | **0.998217** |
| RandomForest | **0.967014** | 0.716027 | 0.794717 | 0.981592 |
| ExtraTrees | 0.754526 | 0.489353 | 0.655612 | 0.983069 |
| AdaBoost | 0.938972 | 0.670086 | 0.796627 | 0.972380 |
| OLS | 0.735443 | 0.556096 | 0.640050 | 0.919631 |
| Ridge | 0.735443 | 0.556184 | 0.640048 | 0.918376 |
| LassoCV | 0.499718 | 0.293463 | 0.639518 | 0.823237 |
| ElasticNetCV | 0.499717 | 0.285450 | 0.639371 | 0.804691 |
| MLP | 0.192794 | -21.649177 | 0.658451 | 0.744127 |

Aleatoric scores are signed shared-OOB-residual RMSE; lower is better.
ExpectileGAM wins all four screens.

| candidate | computer | airfoil | concrete | energy |
| --- | ---: | ---: | ---: | ---: |
| QRF | 3.536487 | 1.302215 | 4.740920 | 0.374922 |
| QXGB | 3.547803 | 1.364308 | 4.986985 | 0.421144 |
| ExpectileGAM | **3.512550** | **1.296683** | **4.650885** | **0.357257** |

There were no Lasso, ElasticNet, QRF, QXGB, ExpectileGAM, or other candidate
failures. Deterministic insertion order was available as the exact-tie rule
but no winner required a tie break.

## Six-method results

`time_s` is method calibration plus prediction only; the shared component fit
times are reported separately below. Blank lambda/beta fields mean the
parameter is method-inapplicable, not a generic zero default.

| dataset | method | coverage | mean width | median width | scaled mean | scaled median | pinball | interval score | q | gamma | lambda | beta | time_s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| computer | additive_oob | 0.9024 | 11.8270 | 11.8270 | 0.1195 | 0.1195 | 0.4141 | 16.5648 | 5.9135 | -- | -- | -- | 0.2143 |
| computer | pcs_uq_oob | 0.8987 | 11.2866 | 10.7267 | 0.1140 | 0.1084 | 0.3747 | 14.9885 | -- | 5.9203 | -- | -- | 0.1808 |
| computer | pcs_uq_plus_oob | 0.8987 | 11.1101 | 10.6264 | 0.1122 | 0.1073 | 0.3733 | 14.9335 | -- | 5.1138 | -- | 0.1331 | 0.1973 |
| computer | clear_oob | 0.9024 | 11.2403 | 11.3943 | 0.1135 | 0.1151 | 0.3559 | **14.2345** | -- | 0.9311 | 2.2004 | -- | 0.5780 |
| computer | clear_plus_oob | 0.9024 | 11.2403 | 11.3943 | 0.1135 | 0.1151 | 0.3559 | **14.2345** | -- | 0.9311 | 2.2004 | 0.0000 | 8.7831 |
| computer | clear_aleatoric_oob | 0.9097 | 11.7615 | 12.1880 | 0.1188 | 0.1231 | 0.3639 | 14.5564 | -- | 1.4932 | 1.0000 | -- | 0.1767 |
| airfoil | additive_oob | 0.8937 | 4.4456 | 4.4456 | 0.1275 | 0.1275 | 0.1810 | 7.2389 | 2.2228 | -- | -- | -- | 0.0598 |
| airfoil | pcs_uq_oob | 0.8804 | 4.4403 | 4.2159 | 0.1273 | 0.1209 | 0.1659 | 6.6368 | -- | 1.2442 | -- | -- | 0.0409 |
| airfoil | pcs_uq_plus_oob | 0.8804 | 4.4403 | 4.2159 | 0.1273 | 0.1209 | 0.1659 | 6.6368 | -- | 1.2442 | -- | 0.0000 | 0.0513 |
| airfoil | clear_oob | 0.8837 | 4.4107 | 4.2065 | 0.1265 | 0.1206 | 0.1599 | 6.3943 | -- | 0.3058 | 3.2174 | -- | 0.2126 |
| airfoil | clear_plus_oob | 0.8837 | 4.4107 | 4.2065 | 0.1265 | 0.1206 | 0.1599 | 6.3943 | -- | 0.3058 | 3.2174 | 0.0000 | 3.7852 |
| airfoil | clear_aleatoric_oob | 0.8870 | 4.5961 | 4.3779 | 0.1318 | 0.1255 | 0.1499 | **5.9956** | -- | 1.5626 | 1.0000 | -- | 0.0400 |
| concrete | additive_oob | 0.8981 | 13.6551 | 13.6551 | 0.1831 | 0.1831 | 0.4786 | 19.1421 | 6.8276 | -- | -- | -- | 0.1852 |
| concrete | pcs_uq_oob | 0.9320 | 13.3406 | 12.6069 | 0.1789 | 0.1691 | 0.4016 | **16.0653** | -- | 1.4689 | -- | -- | 0.0295 |
| concrete | pcs_uq_plus_oob | 0.8932 | 12.6339 | 12.1083 | 0.1694 | 0.1624 | 0.4075 | 16.2989 | -- | 1.0523 | -- | 1.4617 | 0.0340 |
| concrete | clear_oob | 0.8883 | 12.5219 | 11.9891 | 0.1679 | 0.1608 | 0.4028 | 16.1101 | -- | 0.5344 | 1.6406 | -- | 0.1557 |
| concrete | clear_plus_oob | 0.8883 | 12.5219 | 11.9891 | 0.1679 | 0.1608 | 0.4028 | 16.1101 | -- | 0.5344 | 1.6406 | 0.0000 | 2.7893 |
| concrete | clear_aleatoric_oob | 0.8981 | 14.2757 | 14.6573 | 0.1914 | 0.1966 | 0.4594 | 18.3751 | -- | 1.6736 | 1.0000 | -- | 0.0295 |
| energy | additive_oob | 0.9416 | 1.2084 | 1.2084 | 0.0326 | 0.0326 | 0.0343 | 1.3721 | 0.6042 | -- | -- | -- | 0.0279 |
| energy | pcs_uq_oob | 0.9221 | 1.1961 | 0.9805 | 0.0323 | 0.0265 | 0.0326 | 1.3051 | -- | 1.3893 | -- | -- | 0.0202 |
| energy | pcs_uq_plus_oob | 0.9416 | 1.1324 | 0.9624 | 0.0306 | 0.0260 | 0.0309 | 1.2377 | -- | 1.0955 | -- | 0.0864 | 0.0311 |
| energy | clear_oob | 0.9351 | 1.1209 | 1.0339 | 0.0303 | 0.0279 | 0.0304 | **1.2155** | -- | 0.6933 | 0.9943 | -- | 0.2580 |
| energy | clear_plus_oob | 0.9351 | 1.1209 | 1.0339 | 0.0303 | 0.0279 | 0.0304 | **1.2155** | -- | 0.6933 | 0.9943 | 0.0000 | 2.8003 |
| energy | clear_aleatoric_oob | 0.9286 | 1.1726 | 1.1606 | 0.0317 | 0.0313 | 0.0329 | 1.3166 | -- | 1.5414 | 1.0000 | -- | 0.0245 |

## Component and OOB diagnostics

| dataset | fit/score rows | test rows | ep OOB min/median/max | al OOB min/median/max | total seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| computer | 5000 | 1639 | 312 / 368 / 418 | 21 / 37 / 52 | 530.24 |
| airfoil | 1202 | 301 | 317 / 367 / 423 | 24 / 37 / 55 | 80.38 |
| concrete | 824 | 206 | 310 / 367 / 412 | 20 / 37 / 50 | 139.57 |
| energy | 614 | 154 | 313 / 367 / 415 | 20 / 37 / 53 | 87.54 |

Every row has positive epistemic and aleatoric OOB counts. The NPZ archives
retain exact bootstrap indices, masks, counts, estimator seeds, raw pool/test
predictions, reduced components, responses, and all intervals. The audit JSONs
retain all seed lists and hashes. Center fit count is exactly 1,000 and
aleatoric fit count exactly 300 for every dataset.

The independently checked exact one-based score ranks are 4501 (computer),
1083 (airfoil), 743 (concrete), and 554 (energy). Recomputed selected q/gamma
values match the persisted policy values; recomputed bounds agree within
`1e-13` under regrouped floating arithmetic. Stored raw reductions and every
applicable beta-zero identity match bitwise.

## Pairwise policy findings

PCS+ minus PCS:

| dataset | coverage delta | scaled-width delta | interval-score delta | conclusion |
| --- | ---: | ---: | ---: | --- |
| computer | +0.0000 | -0.0018 | -0.0549 | small efficiency gain |
| airfoil | +0.0000 | +0.0000 | +0.0000 | beta zero, bitwise identity |
| concrete | -0.0388 | -0.0095 | +0.2336 | narrower but worse score and coverage |
| energy | +0.0195 | -0.0017 | -0.0674 | clear improvement |

CLEAR+ selects beta zero on all four datasets and is bitwise identical to
CLEAR. Its 21-beta calibration search costs roughly 2.8--8.8 seconds versus
0.16--0.58 seconds for CLEAR without improving any interval.

Aleatoric-only CLEAR is best by interval score on airfoil, where it is wider
than CLEAR but penalized misses fall enough to reduce interval score by 0.399.
It is worse than CLEAR on computer (+0.322), concrete (+2.265), and energy
(+0.101). This is evidence that removing the epistemic term is not a generally
superior policy, even when the residual-quantile family screens well.

No selected lambda hits either boundary of the 0--100 grid. CLEAR lambdas are
2.200, 3.217, 1.641, and 0.994. PCS+ beta hits the exact-zero boundary only on
airfoil; CLEAR+ hits it everywhere. PCS gamma is above its floor on all four,
and PCS+ gamma is also above one, although concrete is close at 1.052.

## CLEAR-A is not standard CQR

`clear_aleatoric_oob` is the explicit policy named **Aleatoric-only CLEAR
(OOB)**. It shares the center and aleatoric collection with CLEAR, forms left
and right radii from the residual-quantile spread around the aleatoric median,
then re-centers those radii on the shared epistemic center. It forces
lambda=1, beta=0, and an exactly zero epistemic-radius contribution before
exact score-quantile gamma calibration.

Raw or standard CQR would use the learned lower and upper conditional quantile
bounds themselves. These bounds generally retain the residual median's shift.
CLEAR-A instead discards that shift from the final center and conformalizes the
spread around the shared center. Fixed-array tests demonstrate different
bounds whenever the residual median is nonzero, so `CQR` is not used as its
code or report label.

## Coverage and one-seed risk

Computer no longer shows the broad split-v2 undercoverage pattern. Additive,
CLEAR, CLEAR+, and CLEAR-A cover 0.902--0.910; PCS and PCS+ cover 0.8987, only
0.0013 below nominal. Relative to split v2, computer PCS/PCS+/CLEAR/CLEAR+
gain 0.020--0.031 coverage and reduce interval score by 0.234--0.274, at the
cost of 0.006--0.007 more scaled width.

The one-seed warning shifts to airfoil: all methods cover only 0.880--0.894.
Concrete is mixed: PCS covers 0.932, but CLEAR/CLEAR+ cover 0.888 and PCS+
covers 0.893. Energy covers 0.922--0.942 for every method. These movements
across one fixed test set show why no coverage conclusion should be generalized
from seed 1729.

## Comparison with split pilot v2

The OOB and split pilots share alpha, seed, outer test rows, method engine, and
`B_ep/B_al`, but they target different data-use policies. Split v2 fits
components on 75% of the capped non-test pool and calibrates on the held-out
25%; OOB v1 refits on all capped non-test rows and scores OOB on that same
pool. Computer also uses a new named SeedSequence cap substream, so its capped
fit-pool membership is not identical to v2. The uncapped datasets share the
same full outer non-test rows.

OOB interval scores are lower than split v2 for every matched method/dataset
comparison in this pilot. The reductions range from 0.137 to 3.159. This does
not mean OOB dominates: airfoil and concrete often trade away coverage. OOB
minus split coverage deltas for PCS/CLEAR are +0.026/+0.031 on computer,
-0.010/-0.017 on airfoil, -0.029/-0.044 on concrete, and +0.019/0.000 on
energy. Full-pool fitting is therefore a scientifically material protocol
change, not a storage-only refactor.

## Comparison with round-21 B=100 OOB summaries

The older five-seed summary uses B=100, older source/alignment choices, and a
different pinball-only reporting layer. It does not contain the current strict
interval score or literal two-stage shared collection, so only coverage and
scaled width are compared directly.

| dataset | old PCS-OOB cov/width | new PCS-OOB cov/width | old CLEAR cov/width | new CLEAR cov/width |
| --- | ---: | ---: | ---: | ---: |
| computer | .9169 / .0724 | .8987 / .1140 | .9002 / .0665 | .9024 / .1135 |
| airfoil | .9375 / .1493 | .8804 / .1273 | .9256 / .1658 | .8837 / .1265 |
| concrete | .9340 / .1931 | .9320 / .1789 | .9233 / .2122 | .8883 / .1679 |
| energy | .9442 / .0336 | .9221 / .0323 | .9117 / .0316 | .9351 / .0303 |

The old rows average five seeds while the new rows use seed 1729 only. Center
selection, exact-rank semantics, B, aleatoric construction, and beta/lambda
selection differ. The table is contextual evidence, not a paired estimator of
the effect of raising B.

## Comparison with PCS source artifacts

The available PCS repository `pcs_oob_train_size_0.8_agg_metrics.pkl` files
average ten source-protocol seeds 777--786. They use source learner selection,
RNG, linear ensemble quantiles, binary calibration, and source preprocessing;
they are not exact counterparts to this aligned seed-1729 run.

| dataset | new aligned PCS-OOB cov/width | PCS source 10-seed cov/width |
| --- | ---: | ---: |
| computer | .8987 / .1140 | .8992 / .0661 |
| airfoil | .8804 / .1273 | .9223 / .1344 |
| concrete | .9320 / .1789 | .9150 / .1721 |
| energy | .9221 / .0323 | .9195 / .0302 |

Coverage and width can differ materially, especially computer width and
airfoil coverage. The computer source artifact is additionally not guaranteed
to use this pilot's exact top-five-feature/cap membership. These gaps reinforce
the separation between source-paper reproduction and the aligned OOB policy.

## Verification

- RED: after the original 86/86 baseline passed, the new acceptance module
  failed at import on the missing `OobBenchmarkManifest`.
- GREEN: final unittest discovery passes 93/93 tests, including the original
  PCS beta-zero, CLEAR beta-zero, exact legacy PCS golden, and official/local
  CLEAR compatibility harnesses.
- Touched Python files compile with `.venv-pcsuq-oob/bin/python -m py_compile`.
- A constrained B=50/B=20 airfoil smoke completed with six finite rows and
  independent raw-array reconstruction before the full runs.
- Every full NPZ passes independent center/epistemic and aleatoric OOB mask,
  count, raw-prediction, reduction, exact-rank, interval, finiteness,
  denominator, and applicable bitwise beta-zero checks.
- Every dataset has exactly 1,000 center fits and 300 aleatoric fits; CLEAR,
  CLEAR+, and CLEAR-A share literal aleatoric arrays, and all six retain the
  literal shared bundle.
- Full jobs ran with all numeric thread variables set to one, `taskset -c 0-4`,
  7.8 GB address/RSS limits, and a 45-minute per-dataset timeout.
- Scoped `git diff --check` passes. No reset, checkout, stash, revert, commit,
  or push was performed.

## Readiness decision

Proceed to a **multi-seed four-dataset OOB confirmation**, not yet the full
definitive 17-dataset SCF run. A reasonable gate is at least five predeclared
seeds with the same B and manifests, followed by paired coverage/interval-score
summaries. Full SCF becomes defensible if airfoil/concrete undercoverage is not
systematic or is accepted as the empirical policy outcome, and if the PI
decides whether the consistently inactive CLEAR+ beta search should remain.
The deliberate two-stage response-dependence is fully disclosed and is not, by
itself, a blocker under the PI's stated empirical priority.

## Artifacts

- Runner: `notes/unified-uq/oob_pilot_runner.py`
- Combined rows: `notes/unified-uq/pilot_aligned_two_stage_oob_b1000_v1_rows.csv`
- Combined audits: `notes/unified-uq/pilot_aligned_two_stage_oob_b1000_v1_summary.json`
- Per dataset: `notes/unified-uq/pilot_aligned_two_stage_oob_b1000_v1_<dataset>_{rows.csv,audit.json,arrays.npz}`
- Contract: `notes/unified-uq/method-contract.yaml`
- Executable acceptance tests: `test_oob_benchmark.py`
