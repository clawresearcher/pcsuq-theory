# Fully OOB CLEAR and CLEAR+ implementation report

## Decision and outcome

`RegressionUQ` and the `CLEAR_Regression` compatibility factory now support
explicit `calibration_mode="split"|"oob"`, with `"split"` unchanged as the
default. The OOB mode uses the combined non-test pool without introducing a
calibration split, and it prevents residual leakage by deciding the mode before
the aleatoric response is constructed.

At fixed bootstrap count `B`, both split and OOB CLEAR fit the same four model
collections: `B` epistemic models and `B` lower, `B` median, and `B` upper
aleatoric models. OOB adds masked predictions and aggregation, not extra fits or
nested bootstrap loops.

## Algorithm and leakage prevention

For an OOB training pool `(X_pool, y_pool)`:

1. Fit each epistemic bootstrap model once and retain
   `epistemic_bootstrap_indices_` and `epistemic_oob_indices_`.
2. Predict a row only with epistemic models whose OOB set contains it. Aggregate
   with the normal CLEAR median and higher-quantile convention, using nan-aware
   operations for the masked matrix. Store `oob_epistemic_center_`,
   `oob_epistemic_lower_`, and `oob_epistemic_upper_`.
3. Count finite eligible predictions in `epistemic_oob_counts_`. If any count is
   zero, raise with the number and first indices of missing rows plus guidance to
   increase `n_bootstraps` or change the seed.
4. Construct `oob_residual_targets_` exactly as
   `y_pool - oob_epistemic_center_`. When center augmentation is enabled, the
   aleatoric design is exactly `[X_pool, oob_epistemic_center_]`.
5. For each aleatoric outer replicate, draw one bootstrap index vector and use
   it for all three quantile fits. Retain `aleatoric_bootstrap_indices_` and
   `aleatoric_oob_indices_`.
6. Predict each row's three aleatoric components only with outer replicates that
   excluded it. Apply the same per-replicate monotonicity and median aggregation
   as split CLEAR, and store `oob_aleatoric_lower_`,
   `oob_aleatoric_median_`, and `oob_aleatoric_upper_`.
7. Require positive `aleatoric_oob_counts_`, build `oob_components_`, and pass
   those cached deviations to the existing `_calibrate_from_devs` lambda/beta/
   score-quantile gamma candidate engine.
8. Test prediction calls the unchanged full-ensemble component path, so every
   fitted epistemic and aleatoric model participates.

No in-sample/full-ensemble center is used as an OOB aleatoric residual label.
No row is silently dropped during OOB component construction.

## API and diagnostics

The direct flow is:

```python
model = CLEAR_Regression(..., calibration_mode="oob")
model.train(X_pool, y_pool)
model.calibrate(X_pool, y_pool)  # calibrate(..., oob=True) is also accepted
intervals = model.predict(X_test)
```

OOB calibration validates that the supplied pool and row order exactly match
training. Explicit `oob=False` on an OOB-trained model and `oob=True` on a
split-trained model raise mode-mismatch errors. Invalid mode names raise a
message listing `oob` and `split`. Training invalidates calibration state.

`training_summary_` records `calibration_mode`, finite/missing OOB rows, and the
minimum/maximum OOB counts. `calibration_summary_` records mode, component
source, finite/missing component rows, and the selected lambda, beta, and gamma.
The index lists, count arrays, OOB residual targets, and six OOB component
arrays remain available in memory for audit. Raw model-by-row prediction
matrices are not persisted.

`methods.run_clear_oob` and `methods.run_clear_plus_oob`, registered as
`clear-oob` and `clear-plus-oob`, concatenate the wrapper's train and calibration
arguments into one non-test pool. Existing `clear` and `clear-plus` wrappers
remain split.

External `calibrate_from_components` / `predict_from_components` behavior is
unchanged and remains the split/external diagnostic path.

## Strict TDD record

Tests were added before any production edit. The exact RED command was:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python -m unittest -v test_unified_uq.py
```

Exit code: `1`. It ran 28 tests and ended with `FAILED (errors=6)`. Five OOB
tests failed with:

```text
TypeError: RegressionUQ.__init__() got an unexpected keyword argument 'calibration_mode'
```

The registry test failed with:

```text
AttributeError: module 'methods' has no attribute 'run_clear_oob'
```

All pre-existing 21 tests passed in that RED run. The first full GREEN run ran
all 28 tests in 1.004 seconds and exited `0`.

## Verification commands and results

All Python commands used `.venv-pcsuq-oob/bin/python` with OMP, OpenBLAS, MKL,
and NumExpr threads capped at one.

1. Full unit suite:

   ```bash
   .venv-pcsuq-oob/bin/python -m unittest -v test_unified_uq.py
   ```

   Exit `0`; 28/28 tests passed. The suite independently reconstructs all OOB
   epistemic arrays and all OOB aleatoric arrays from only eligible models,
   checks fitted aleatoric rows/targets, exercises zero-count and mode mismatch
   failures, checks model counts, and retains the split and external goldens.

2. Compile check:

   ```bash
   .venv-pcsuq-oob/bin/python -m py_compile \
     unified_uq.py regression.py clear.py test_unified_uq.py \
     methods.py \
     notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py \
     notes/pcsuq-plus/pcs_oob_exact_harness.py \
     notes/pcsuq-plus/oob_paper_repro.py
   ```

   Exit `0`.

3. PCS/PCS+ compatibility harness:

   ```bash
   .venv-pcsuq-oob/bin/python notes/pcsuq-plus/check_pcsuq_plus.py
   ```

   Exit `0`; beta-zero gamma and interval differences were both `0.0`. The
   positive-floor case retained beta `0.005770066803851338`, gamma
   `195.23336531238803`, calibration coverage `0.91`, and pinball loss
   `0.06206315519051639`.

4. Local/official CLEAR harness:

   ```bash
   .venv-pcsuq-oob/bin/python \
     notes/clear-plus/local_official_components_harness.py --skip-demo
   ```

   Exit `0`; status `pass`. Fixed-array gamma, lambda, lower, and upper maximum
   differences were all `0.0`; CLEAR/CLEAR+ beta-zero differences were all
   `0.0`.

5. Focused split/OOB identity command:

   ```bash
   .venv-pcsuq-oob/bin/python -m unittest -v \
     test_unified_uq.UnifiedPresetTests.test_direct_clear_matches_pre_refactor_fitted_golden \
     test_unified_uq.UnifiedPresetTests.test_clear_plus_beta_zero_is_exact_clear \
     test_unified_uq.ExternalComponentTests.test_external_clear_formula_is_exact \
     test_unified_uq.OobClearTests.test_oob_clear_plus_beta_zero_is_bitwise_oob_clear
   ```

   Exit `0`; 4/4 passed.

6. Actual cheap registry and resource smoke used 24 pool rows, two predictors,
   linear or degree-one polynomial fits, lambda grid `[0, 1]`, and small `B`.
   Exit `0`. Both registry wrappers returned finite `(5, 2)` intervals:
   `clear-oob` in 0.279 seconds and `clear-plus-oob` in 0.290 seconds. Peak
   process RSS reported by `resource` was 163,804 KiB.

   The exact Python payload (run with the thread-capped prefix above) was:

   ```bash
   .venv-pcsuq-oob/bin/python - <<'PY'
   import json
   import resource
   import time
   import numpy as np

   from methods import METHOD_REGISTRY, run_clear_oob, run_clear_plus_oob
   from unified_uq import RegressionUQ

   rng = np.random.default_rng(20260711)
   X = rng.normal(size=(29, 2))
   y = 0.4 + X @ np.array([1.1, -0.6]) + rng.normal(scale=0.3, size=29)
   wrapper = {}
   for name, run in (("clear-oob", run_clear_oob),
                     ("clear-plus-oob", run_clear_plus_oob)):
       t0 = time.perf_counter()
       intervals = run(
           X[:14], y[:14], X[14:24], y[14:24], X[24:], 0.2,
           n_bootstraps=12, lambda_grid=[0.0, 1.0]
       )
       wrapper[name] = {
           "registered": METHOD_REGISTRY[name] is run,
           "shape": list(intervals.shape),
           "finite": bool(np.all(np.isfinite(intervals))),
           "seconds": time.perf_counter() - t0,
       }

   sensitivity = []
   for B in (8, 12, 16):
       model = RegressionUQ(
           method="clear", alpha=0.2, n_bootstraps=B, model="linear",
           random_state=73, n_jobs=1, lambda_grid=[0.0, 1.0],
           calibration_mode="oob",
       )
       t0 = time.perf_counter()
       model.train(X[:24], y[:24]).calibrate(X[:24], y[:24])
       sensitivity.append({
           "B": B,
           "ep_counts": [int(model.epistemic_oob_counts_.min()),
                         float(np.median(model.epistemic_oob_counts_)),
                         int(model.epistemic_oob_counts_.max())],
           "al_counts": [int(model.aleatoric_oob_counts_.min()),
                         float(np.median(model.aleatoric_oob_counts_)),
                         int(model.aleatoric_oob_counts_.max())],
           "model_counts": [len(model.ep_models_), len(model.al_lower_models_),
                            len(model.al_median_models_),
                            len(model.al_upper_models_)],
           "seconds": time.perf_counter() - t0,
           "test_finite": bool(np.all(np.isfinite(model.predict(X[24:])))),
       })

   split = RegressionUQ(
       method="clear", alpha=0.2, n_bootstraps=8, model="linear",
       random_state=73, n_jobs=1, lambda_grid=[0.0, 1.0]
   ).train(X[:24], y[:24])
   print(json.dumps({
       "wrapper_smoke": wrapper,
       "b_sensitivity": sensitivity,
       "split_model_counts": [len(split.ep_models_),
                              len(split.al_lower_models_),
                              len(split.al_median_models_),
                              len(split.al_upper_models_)],
       "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
   }, indent=2))
   PY
   ```

7. Scoped whitespace checks:

   ```bash
   git diff --check -- AGENTS.md regression.py clear.py methods.py \
     notes/pcsuq-plus/smoke_results.json \
     notes/clear-plus/local_official_components_results.json
   # Each scoped untracked file was also checked with:
   git diff --no-index --check /dev/null FILE
   ```

   Exit `0` for the tracked check. Every untracked-file diagnostic was empty;
   the expected `--no-index` content-difference exit was ignored only after
   confirming there was no whitespace diagnostic.

`ruff` was not available on `PATH` (`exit 127`); no dependency was installed.

## Exact identities and bounded B sensitivity

| Check | Result |
|---|---:|
| Split CLEAR fitted golden gamma | `1.5258485039768064` |
| Split CLEAR fitted golden interval tolerance | `1e-11` passed |
| Official fixed-array CLEAR gamma | `1.8077505419080484` |
| Official gamma/lambda/lower/upper max differences | all `0.0` |
| Split CLEAR+ beta-zero gamma/lambda/interval differences | all `0.0` |
| OOB CLEAR+ beta-zero gamma/lambda/beta differences | all `0.0` |
| OOB CLEAR+ beta-zero OOB component max differences | all `0.0` (bitwise) |
| OOB CLEAR+ beta-zero test interval max difference | `0.0` (bitwise) |
| Zero-aleatoric, lambda-one, beta-zero fixed formula | exact PCS required-score gamma |

The optional tiny sensitivity smoke reported OOB count `(min, median, max)`,
four model-collection sizes, and train-plus-calibrate time:

| B | Epistemic counts | Aleatoric counts | Model counts | Seconds |
|---:|---:|---:|---:|---:|
| 8 | `(1, 3, 5)` | `(1, 3, 6)` | `(8, 8, 8, 8)` | `0.140` |
| 12 | `(2, 4.5, 7)` | `(1, 4.5, 7)` | `(12, 12, 12, 12)` | `0.191` |
| 16 | `(2, 6, 9)` | `(2, 6, 10)` | `(16, 16, 16, 16)` | `0.263` |

Split CLEAR at `B=8` also had model counts `(8, 8, 8, 8)`. Every sensitivity
test prediction was finite.

## Risks and next benchmark step

- Small `B` can leave a row without an eligible epistemic or aleatoric outer
  replicate. This is now an explicit failure, but benchmark configuration must
  choose `B` using observed minimum-count diagnostics.
- Rows with only one or two eligible models have coarse quantile/radius
  estimates even when counts are positive. The benchmark should retain count
  summaries per dataset/seed and predeclare an acceptable minimum if stronger
  stability is required.
- OOB prediction masking adds computation and temporary `B x n` arrays, while
  fitted model memory remains dominant. Raw matrices are released after
  aggregation.
- Optional QRF/XGB/GAM paths were not exercised in this bounded round. The
  implementation uses their existing model factories and unchanged full-model
  prediction path.

The next step is one paired synthetic benchmark slice using the native non-test
pool, several predeclared practical `B` values, and identical seeds/components
where the comparability contract requires them. Record OOB count distributions,
runtime/RSS, coverage, normalized length, and component provenance before any
real-data or all-dataset run.

No commit, push, reset, checkout, stash, revert, dependency installation, or
heavy benchmark was performed.
