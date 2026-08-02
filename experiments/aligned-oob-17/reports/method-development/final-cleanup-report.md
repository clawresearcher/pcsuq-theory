# Unified RegressionUQ final bounded cleanup

## Outcome

The five verified cleanup findings were fixed without changing paper-parity
callers, data splits, finite-candidate pinball ordering, or positive-radius
numerical results.

- PCS, PCS+, CLEAR, CLEAR+, and additive PCS now start uncalibrated. Prediction
  raises `RuntimeError("Call calibrate() before predict().")` until calibration
  succeeds; training also invalidates prior calibration state.
- `predict(alpha=...)` now raises a `ValueError` explaining that the model must
  be recalibrated at the desired alpha. Historical `CLEAR.predict(X, True)`
  positional `return_mid` behavior remains exact.
- CLEAR/CLEAR+ candidate calibration now uses `_required_scale_scores`, so a
  positive distance on a required side with a nonpositive radius scores `+inf`.
  Diagnostics retain `status`, infinite gamma/loss/width for unattainable
  candidates, finite candidates keep the prior pinball-only order and tie
  behavior, and all-unattainable calibration raises instead of producing NaNs.
- Plain multiplicative PCS rejects `n_boot=None` with exactly one base model and
  no `sd_estimator`, explaining the bootstrap, multiple-model, scale-estimator,
  and additive alternatives. Additive, studentized, and PCS+ positive-beta
  paths remain available.
- `_default_pcs_beta_grid` was deleted. `_default_beta_grid` is the one canonical
  adaptive grid helper; CLEAR pre-computes its max-lambda deviations before the
  call. `_calibration_alpha` is initialized explicitly.

The two cheap gaps were also covered: a nonzero beta changes zero-radius
geometry, and returned components reconstruct both interval bounds exactly.

## Strict TDD record

Tests were edited before production code. The exact RED command was:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python -m unittest -v test_unified_uq.py
```

Exit code: `1`. It ran 21 tests and ended with:

```text
FAILED (failures=6, errors=1)
```

The expected RED evidence was:

- multiplicative and additive PCS both failed to raise before calibration;
- PCS and CLEAR both failed to reject numeric prediction alpha;
- single-model non-bootstrap multiplicative PCS failed to raise;
- all-zero CLEAR radii failed to raise as unattainable; and
- CLEAR+ diagnostics lacked `status` because epsilon-protected scoring treated
  the zero-radius candidate as finite.

No production file was edited before this RED run. The first GREEN run after
the bounded implementation and validation-order adjustment ran all 21 tests and
exited `0`.

## Verification commands and exit codes

Every Python command used `.venv-pcsuq-oob/bin/python` with numeric-library
threads capped at 1.

1. Final unit suite:

   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     .venv-pcsuq-oob/bin/python -m unittest -v test_unified_uq.py
   ```

   Exit `0`; 21 tests passed.

2. Compile check:

   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     .venv-pcsuq-oob/bin/python -m py_compile \
     unified_uq.py regression.py clear.py test_unified_uq.py methods.py \
     notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py \
     notes/pcsuq-plus/pcs_oob_exact_harness.py \
     notes/pcsuq-plus/oob_paper_repro.py
   ```

   Exit `0`.

3. PCS/PCS+ harness:

   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     .venv-pcsuq-oob/bin/python notes/pcsuq-plus/check_pcsuq_plus.py
   ```

   Exit `0`. PCS/PCS+ beta-zero gamma and interval differences were `0.0`.
   The zero-radius PCS+ case selected beta `0.005770066803851338`, gamma
   `195.23336531238803`, calibration coverage `0.91`, and finite pinball loss
   `0.06206315519051639`.

4. Local/official CLEAR components:

   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     .venv-pcsuq-oob/bin/python \
     notes/clear-plus/local_official_components_harness.py --skip-demo
   ```

   Exit `0`; the harness status was `pass`.

5. `methods.py` score and legacy smoke:

   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     .venv-pcsuq-oob/bin/python - <<'PY'
   import numpy as np
   from numpy.testing import assert_array_equal
   from sklearn.linear_model import LinearRegression

   from methods import run_pcs, run_pcs_plus
   from regression import PCS_Regression

   rng = np.random.default_rng(90210)
   X = np.column_stack([np.ones(64), rng.normal(size=64)])
   y = 0.5 + 1.2 * X[:, 1] + rng.normal(scale=0.4, size=64)
   X_train, y_train = X[:28], y[:28]
   X_calib, y_calib = X[28:48], y[28:48]
   X_test = X[48:]
   alpha = 0.2
   n_boot = 7

   score = PCS_Regression(
       base_models={"lr": LinearRegression(fit_intercept=False)},
       seed=100,
       n_boot=n_boot,
       alpha=alpha,
   ).train(X_train, y_train)
   score.calibrate(X_calib, y_calib)
   score_intervals = score.predict(X_test)
   method_score = run_pcs(
       X_train, y_train, X_calib, y_calib, X_test, alpha, n_boot=n_boot
   )
   assert_array_equal(method_score, score_intervals)

   plus = PCS_Regression(
       base_models={"lr": LinearRegression(fit_intercept=False)},
       seed=100,
       n_boot=n_boot,
       alpha=alpha,
       calibration_method="multiplicative_plus",
   ).train(X_train, y_train)
   plus.calibrate(X_calib, y_calib)
   method_plus = run_pcs_plus(
       X_train, y_train, X_calib, y_calib, X_test, alpha, n_boot=n_boot
   )
   assert_array_equal(method_plus, plus.predict(X_test))

   legacy = PCS_Regression(
       base_models={"lr": LinearRegression(fit_intercept=False)},
       seed=100,
       n_boot=n_boot,
       alpha=alpha,
       gamma_policy="legacy_binary",
   ).train(X_train, y_train)
   legacy.calibrate(X_calib, y_calib)
   legacy_intervals = legacy.predict(X_test)
   assert np.all(np.isfinite(legacy_intervals))
   assert score.gamma != legacy.gamma

   print({
       "score_gamma": score.gamma,
       "legacy_gamma": legacy.gamma,
       "gamma_delta": score.gamma - legacy.gamma,
       "methods_score_max_diff": float(
           np.max(np.abs(method_score - score_intervals))
       ),
       "methods_plus_max_diff": float(
           np.max(np.abs(method_plus - plus.predict(X_test)))
       ),
       "plus_beta": plus.beta,
   })
   PY
   ```

   Exit `0`. Score gamma was `9.10485067618978`, legacy gamma was
   `8.561108279041946`, their delta was `0.5437423971478346`, and both methods
   wrapper maximum interval differences were `0.0`. The adaptive PCS+ candidate
   selected beta `0.33035101109535364`.

6. Scoped whitespace checks:

   ```bash
   git diff --check -- unified_uq.py regression.py clear.py test_unified_uq.py \
     methods.py notes/unified-uq/refactor-report.md \
     notes/unified-uq/score-quantile-report.md \
     notes/unified-uq/benchmark-comparability-goal.md \
     notes/unified-uq/final-cleanup-report.md \
     notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py \
     notes/pcsuq-plus/pcs_oob_exact_harness.py \
     notes/pcsuq-plus/oob_paper_repro.py
   # For untracked files, also run git diff --no-index --check /dev/null FILE
   # and assert its diagnostic output is empty; exit 1 then denotes only that
   # the new file differs from /dev/null.
   ```

   Exit `0` for the scoped tracked check and empty diagnostics for each scoped
   untracked check.

## Numerical equivalence and identities

| Comparison | Result |
|---|---:|
| Legacy PCS fitted golden maximum difference | `0.0` |
| PCS+ beta-zero gamma difference from PCS | `0.0` |
| PCS+ beta-zero interval maximum difference | `0.0` |
| Fitted CLEAR golden gamma | `1.5258485039768064` |
| Fitted CLEAR golden interval tolerance | `1e-11` passed |
| Official fixed-array CLEAR gamma | `1.8077505419080484` |
| Official gamma/lambda/lower/upper differences | all `0.0` |
| CLEAR+ beta-zero gamma/lambda/beta/interval differences | all `0.0` |
| Strict zero-radius PCS and CLEAR gamma/loss | both `+inf` |
| Zero-radius CLEAR+ finite fallback beta/gamma | `1.0` / `0.5` |
| Component-to-bound reconstruction | bitwise exact |

The default PCS fitted score gamma remains `5.071563745757503`; explicit legacy
gamma remains `5.0092396307736635`. Thus the calibrated goldens and both beta=0
identities are unchanged by lifecycle handling, strict CLEAR scoring on
degenerate radii, or beta-grid helper consolidation.

## Explicitly skipped findings and residual risks

As requested, this round did not add OOB CLEAR, redesign additive/studentized
presets, redesign constructor objects/configuration, extract benchmark metric or
split/OOB-count utilities, change the three explicit paper-parity callers, run
heavy benchmarks, or run the optional QRF demo.

Residual risks are bounded:

- Strict scoring deliberately changes CLEAR/CLEAR+ behavior only when a required
  radius is nonpositive; positive-radius official arrays remain exact.
- Numeric `predict(alpha=...)` calls that were silently ignored now fail and
  require intentional recalibration.
- Plain multiplicative PCS callers using the provably zero-radius single-model
  configuration now fail during construction. PCS+ remains allowed because a
  positive beta can make its calibration geometry attainable.
- Optional QRF and other heavyweight model paths were not exercised.

No reset, checkout, stash, revert, commit, push, dependency installation, broad
refactor, new data split, or unrelated source edit was performed.
