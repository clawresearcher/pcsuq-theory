# Studentized-17 protocol design

## Recovered source facts

The PCS source `StudentizedConformal` performs an internal seeded split, fits a
mean learner on the inner training rows, fits the scale learner to absolute
in-sample mean residuals on those same rows, normalizes held-out absolute
residuals by predicted scale, and selects the direct sorted score at
`ceil((n+1)*(1-alpha))-1`. Its prediction code takes the absolute value of the
scale prediction. The named source reference here is narrower and explicit:
RF/RF with the published 100-tree/leaf/features settings, absolute target,
inner 50/50, and a nonnegative/no-relative-floor policy. It is a source-style
candidate, not a claim that this new runner is automatically source-exact.

The current fixed benchmark semantics are: literal sklearn outer
`train_size=0.8`, original row order as identifiers, preserved test rows, **no
row cap**, then a same-seed inner split. Earlier development artifacts in this
directory used a historical first-5000 pool cap; those fixed results are
superseded and must not be presented as the current uncapped benchmark. The
existing aligned OOB runner establishes the uncapped outer split, temporary
same-seed 75/25 screening split, nine center families, single-thread
configurations, and shared bootstrap-median OOB center.

## Exact mathematical contract

For score rows, residual `r=abs(y-m)` and declared nonnegative scale `s`, the
studentized score is `r/s`. Positive residual divided by zero is positive
infinity; `0/0` is zero. The rank is
`k=ceil((n+1)*(1-alpha))`. Rank `n+1` and an infinite selected score are typed
unattainable states. Otherwise the interval is `m +/- q*s`. There is no
`gamma>=1` floor. The paired additive comparator uses the same center and score
rows with `m +/- q_add`.

The runner independently calculates the scores/rank and requires exact q/rank
agreement with `RegressionUQ.calibrate_from_center`; all final bounds come from
`RegressionUQ.predict_from_center`. Multiplying every score/test scale by one
positive global constant therefore changes q inversely and leaves bounds
unchanged to floating-point precision.

## Scale targets and positivity

- `abs`: fit to absolute residual; inverse is identity followed by clipping at
  zero.
- `squared`: fit to squared residual; inverse is `sqrt(max(prediction,0))`.
- `logabs`: fit to `log(abs(residual)+delta)`, where
  `delta=1e-6*median(positive training absolute residual)` (falling back to the
  training response range, then the smallest positive float only for a fully
  degenerate target). Inverse is `exp(prediction)-delta`, clipped at zero.

No transform silently applies `abs()` to an arbitrary negative regression
output. `source_no_relative_floor` only clips the natural-scale prediction at
zero. `median_fraction_0.05` applies
`max(raw_nonnegative_scale, 1e-12*training_response_range,
0.05*median_positive_training_absolute_residual)`.

The `qrf_q90` and `qxgb_q90` learners are restricted to the untransformed
absolute-residual target. Their output is already a natural-unit conditional
0.9 quantile estimate; it is clipped at zero before the same declared floor.

## Candidate hypotheses

- RF/RF is the recoverable source reference, while XGBoost centers may better
  align studentized performance with the fixed additive XGBoost baseline.
- RF and ExtraTrees scales may be more stable than an XGBoost scale fitted to
  very small in-sample XGBoost residuals.
- Lei et al.'s locally weighted split conformal construction estimates the
  conditional mean absolute deviation. At `alpha=.1`, a conditional 0.9
  quantile of the folded residual is instead a direct local-radius candidate;
  the two estimands are compared here using the same OOF5 residual target.
- Squared residual is a named sensitivity, not the default. It changes the
  regression problem, as does the retained log-absolute sensitivity.
- A 75/25 inner allocation may improve the center while reducing the exact-rank
  score sample; it is a sensitivity rather than a free tuning dimension.
- In the OOB track, screening the scale family against absolute shared OOB
  residuals may outperform automatically cloning the selected center family.

## Fixed OOF5 residual construction

The fixed `residual_source` field is either `in_sample` or `oof5`. For `oof5`,
`KFold(n_splits=5, shuffle=True, random_state=seed)` runs over positions in the
fixed inner-training subset. Each fold clones the candidate's exact center
template and predicts its held-out rows exactly once. The scale target is
`abs(y_train-oof_center_prediction)`. Validation/calibration and outer test rows
are never supplied to these fits. The final center used on calibration and test
rows remains the separate center fitted on all inner-training rows, preserving
ordinary split-conformal construction.

OOF predictions and residuals are cached by exact center configuration,
training-row hash, seed, and fold configuration. Components retain residual
source, fold assignment/hash, OOF center predictions/hash, and residual target;
the audit binds the same hashes and cache key.

## OOB construction and claims

The center family is screened on the temporary 75/25 split, then one shared
bootstrap center bundle is refitted on the full outer pool. Its score target is
the absolute shared rowwise OOB center residual. Scale candidates are screened
on the temporary held-out rows using original-unit absolute-residual MAE. Only
the selected template is bagged on the full pool target. A pool row's scale is
the median over scale fits whose own bootstrap omitted the row; a test row's
scale is the median over all scale fits.

Center and scale bootstrap streams are role-specific and deterministic. If the
requested low B leaves any pool row without an OOB prediction, fits are added
deterministically until every row is covered, with a hard maximum of 200 added
fits. Requested/effective B, every bootstrap index and estimator seed, OOB
counts, raw/processed aggregate scales, configs, component hashes, and all
screening successes/failures are persisted.

This remains `two_stage_approximately_oob` with
`strict_response_exclusion=false`: screening and the two learned stages do not
form a strict leave-one-response-out validity construction.

## Metrics

Rows report marginal coverage, mean/median width, both response-range-scaled
widths, halved two-sided pinball, the equivalent interval score
`(4/alpha)*halved_two_sided_pinball`, q, scale extrema/median/floor/zero counts,
fit and prediction seconds, row counts/hashes, component hashes, requested and
effective B, candidate label, and development role. The response range for
reported width scaling is the preserved test-response range.

`center_fit_seconds`, `scale_fit_seconds`, and `calibrate_predict_seconds`
provide standalone row-attribution estimates while preserving the older timing
columns. A fixed OOF5 scale fit includes its cached five-fold target-construction
elapsed time. Additive rows are charged only center construction; studentized
rows are charged center plus scale construction. The OOB analogue charges the
additive row only the shared center bundle and may charge studentized the shared
center and scale bundles. Whole-job `elapsed_seconds` is authoritative for grid
compute because cached work is deliberately attributed to every standalone
candidate that requires it.

## Unresolved scientific decisions

- Which one fixed mean/scale/target/allocation candidate should be frozen.
- Which OOB scale family and target should be frozen globally rather than
  selected per dataset/seed.
- Production `B_ep` and `B_scale`, and whether coverage completion should remain
  enabled at those B values.
- Whether the 0.05 relative floor is the final estimand or only a stability
  sensitivity, and whether the log-absolute delta multiplier should remain
  `1e-6`.
- How fixed and approximate-OOB tracks should be presented together given their
  intentionally different data use and validity claims.

## Round-1 completion evidence

Execution date: 2026-07-14. Codex initially executed through the active Hermes
Python because the prompt did not identify the existing project runtime at
`/root/.venvs/pcsuq-oob`. Final real-data smokes below were rerun through that
project runtime. It contains the model dependencies but not pytest; focused
tests therefore ran through the active Hermes Python, while Ruff used the
available standalone command.

The initial Codex brief incorrectly stated interval score as mean width plus
`(4/alpha)` times the halved pinball loss. Post-Codex review corrected the
implementation and this document: with the repository's halved two-sided
pinball convention, interval score is exactly `(4/alpha)*pinball`. A direct
formula test was added, and every corrected smoke row agrees with that identity
to at most `4.45e-15`.

Focused scientific/resume tests and lint:

```bash
ruff check experiments/studentized-17/run.py \
  experiments/studentized-17/test_studentized_runner.py
python -m pytest -q experiments/studentized-17/test_studentized_runner.py
```

Final result: Ruff `All checks passed!`; pytest `14 passed in 2.07s`. The tests
cover the ten requested evidence classes plus the independent interval-score
identity, including a capped 7001-row split-identity comparison, direct
source-style RF/RF mechanics, and a fitted OOB perturbation/mask check.

Corrected bounded fixed smoke:

```bash
/root/.venvs/pcsuq-oob/bin/python experiments/studentized-17/run.py \
  --track fixed --datasets data_energy_efficiency --seeds 777 \
  --candidates source_rf_rf_abs_50 xgb_rf_abs_50 \
  --output-dir /tmp/studentized17-smoke-corrected --workers 1 --no-resume
```

Result: `(4, 48)` rows and 0.523 s recorded job time. The four rows are the
additive/studentized pair for each candidate; all 154 preserved Energy test
rows were evaluated.

Corrected bounded OOB smoke:

```bash
/root/.venvs/pcsuq-oob/bin/python experiments/studentized-17/run.py \
  --track oob --datasets data_energy_efficiency --seeds 777 \
  --candidates oob_screened_abs --B-ep 5 --B-scale 5 \
  --output-dir /tmp/studentized17-smoke-corrected --workers 1 --no-resume
```

Result: `(2, 48)` rows and 2.937 s recorded job time. Center screening selected
XGBoost; scale screening selected `selected_center_clone` by the declared tie
order. Coverage completion changed requested center B `5 -> 17` and scale B
`5 -> 30`; both minimum rowwise OOB counts were one. Audit claims are exactly
`two_stage_approximately_oob`, `two_stage_oob=true`, and
`strict_response_exclusion=false`.

A resume rerun returned `status=resumed` in 0.013 s. Unit tests separately
verify rejection when B, candidate identity, or config version changes. All
smoke artifacts are confined to `/tmp/studentized17-smoke-corrected`. Four
repository-encoded protected experiment artifact hashes remained unchanged after
this round; additional historical checks were not self-contained in this tree.

## Round-2 completion evidence

Execution date: 2026-07-14. Ruff passed and the focused suite reported
`17 passed in 2.24s` (the Round-1 14 plus three focused Round-2 tests). The
required fixed Energy smoke used `/root/.venvs/pcsuq-oob/bin/python`, wrote only
to `/tmp/studentized17-round2-smoke`, produced all ten expected rows, and
recorded 1.083 s whole-job elapsed time.

All five candidates shared the preserved outer test hash. The four XGBoost
candidates shared one final-center component hash, while all three OOF5
candidates shared one fold assignment, OOF prediction hash, and cache key.
Every recorded raw/processed score/test scale was finite and nonnegative (global
reported range 0.00712 to 5.1014). Recomputing metrics from retained intervals
satisfied `interval_score == (4/alpha)*halved_pinball` exactly for every row;
independent CSV float round trips differed by at most `3.56e-15`. No experiment
output artifact was written inside the repository.
