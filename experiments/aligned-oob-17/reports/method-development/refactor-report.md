# Unified regression UQ refactor report

## Decision summary

PCS-UQ, PCS-UQ+, CLEAR, and CLEAR+ now use one public implementation class,
`RegressionUQ`, in `unified_uq.py`. A subsequent calibration-policy follow-up
made the finite-sample higher score quantile the default for PCS/PCS+ as well as
CLEAR/CLEAR+, while retaining the bounded PCS binary search as the explicit
`gamma_policy="legacy_binary"` original-paper parity mode. The original refactor
RED/equivalence record below remains historical and unchanged; current policy
verification is recorded in `notes/unified-uq/score-quantile-report.md`.

## Architecture

`RegressionUQ(method=...)` accepts the four explicit presets `pcs`, `pcs-plus`,
`clear`, and `clear-plus`.

The implementation is compositional rather than four copied method branches:

1. The PCS builder produces a center and epistemic left/right deviations from
   bootstrap ensemble quantiles. Its aleatoric deviations are zero.
2. The CLEAR builder produces the same representation from epistemic bootstrap
   bounds and fitted aleatoric quantile bounds. External official-style
   components normalize into this same representation.
3. `_combined_devs` and `_bounds` are the single candidate/prediction engine:

   ```text
   left_deviation  = aleatoric_left  + lambda * epistemic_left  + beta
   right_deviation = aleatoric_right + lambda * epistemic_right + beta
   lower = center - gamma * left_deviation
   upper = center + gamma * right_deviation
   ```

4. Calibration is an explicit policy selected by the preset:
   - PCS/PCS+ call `_pcs_gamma_for_candidate`. The default
     `gamma_policy="score_quantile"` uses the same finite-sample higher score
     quantile convention as CLEAR and applies `gamma_min` as a non-shrink floor.
     `gamma_max` and tolerance apply only to the explicit
     `gamma_policy="legacy_binary"` parity path.
   - CLEAR/CLEAR+ call `_calibrate_from_devs`, preserving the finite-sample
     conformal-score quantile and pinball-only candidate ranking.
5. Presets constrain the candidate space: PCS fixes lambda to 1 and has zero
   aleatoric deviations; PCS fixes beta to 0; CLEAR fixes beta to 0; the plus
   presets search the existing explicit/adaptive beta grids.

QRF model shortcuts remain lazy optional CLEAR component models. Direct PCS
presets reject QRF/quantile-forest model selections and do not default any
CLEAR model configuration.

## Compatibility surface

`regression.py` and `clear.py` are thin import/factory shims. Existing normal
patterns continue to work:

```python
PCS_Regression(...).train(...).calibrate(...).predict(...)
CLEAR_Regression(...).train(...).calibrate(...).predict(...)
```

The later OOB CLEAR extension adds an explicit mode while retaining split as
the default:

```python
CLEAR_Regression(..., calibration_mode="oob").train(X_pool, y_pool).calibrate(
    X_pool, y_pool
)
```

OOB intent is therefore known before residual targets are constructed. Details
and verification are in `notes/unified-uq/oob-clear-report.md`.

The shims also retain helper imports used by repository scripts, including
`two_sided_pinball_loss`, `_coverage_width`, PCS array-level calibration helpers,
`components_from_arrays`, `calibrate_from_components`, and
`predict_from_components`. CLEAR calibration diagnostics and lambda/beta/gamma
attributes remain on the returned unified object. PCS additive calibration,
density/SD adjustment, OOB, `loo_idx`, and `return_mid` remain compatibility
modes in the same engine. `PCS_Regression` accepts and forwards the explicit
PCS `gamma_policy`; its default is now `"score_quantile"`.

Compatibility compromise: `PCS_Regression` and `CLEAR_Regression` are now
factory functions returning `RegressionUQ`, not independent classes. This is
what removes the duplicate implementations and preserves ordinary construction
and method calls, but code that subclasses those legacy names or depends on
their historical class identity/MRO would need to switch to `RegressionUQ`.
Historical positional `CLEAR.predict(X, return_mid)` is handled explicitly.

## Files changed

- `unified_uq.py`: new single implementation class, component builders, shared
  bound engine, calibration policies, model factories, and compatibility helpers.
- `regression.py`: reduced to the PCS compatibility factory and re-exports.
- `clear.py`: reduced to the CLEAR compatibility factory and re-exports.
- `test_unified_uq.py`: deterministic unified API, golden, identity, formula,
  legacy, additive, OOB, validation, and QRF-isolation tests.
- `notes/unified-uq/refactor-report.md`: this report.
- Verification harnesses refreshed their existing JSON result artifacts at
  `notes/pcsuq-plus/smoke_results.json` and
  `notes/clear-plus/local_official_components_results.json`.

No commit, push, reset, checkout, stash, revert, plot regeneration, or large
benchmark was performed. Existing unrelated dirty files were not edited.

## RED-GREEN-REFACTOR record

Tests were added before production edits. The exact RED command was:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python -m unittest -v test_unified_uq.py
```

Exit code: `1`.

Expected failure summary:

```text
ImportError: Failed to import test module: test_unified_uq
ModuleNotFoundError: No module named 'unified_uq'
Ran 1 test in 0.000s
FAILED (errors=1)
```

After the minimal unified engine and shims were implemented, the final targeted
run executed 9 tests and exited `0`.

## Verification commands and results

All commands used the repository-local `.venv-pcsuq-oob` Python and capped
numeric-library threads at 1.

1. Targeted suite:

   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     .venv-pcsuq-oob/bin/python -m unittest -v test_unified_uq.py
   ```

   Exit `0`; 9 tests passed in 0.410 seconds.

2. Compile check:

   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     .venv-pcsuq-oob/bin/python -m py_compile \
     unified_uq.py regression.py clear.py test_unified_uq.py methods.py
   ```

   Exit `0`.

3. PCS-UQ+ harness:

   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     .venv-pcsuq-oob/bin/python notes/pcsuq-plus/check_pcsuq_plus.py
   ```

   Exit `0`; beta-zero interval and gamma differences were both `0.0`. The
   zero-width floor case selected beta `0.02308026721540535`, reached calibration
   coverage `0.9`, and returned finite pinball loss.

4. Local/official CLEAR component harness:

   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     .venv-pcsuq-oob/bin/python \
     notes/clear-plus/local_official_components_harness.py --skip-demo
   ```

   Exit `0`; fixed arrays, beta-zero identity, and backward fitted smoke passed.

5. `methods.py` import/execution smoke:

   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     .venv-pcsuq-oob/bin/python - <<'PY'
   # Imports METHOD_REGISTRY/run_pcs, runs n_boot=4, and asserts finite (6, 2)
   # intervals plus presence of pcs/pcs-plus/clear/clear-plus registry entries.
   PY
   ```

   Exit `0`; shape `(6, 2)`, all finite, all four unified methods present.

6. Whitespace/error diff check:

   ```bash
   git diff --check -- unified_uq.py regression.py clear.py test_unified_uq.py
   ```

   Exit `0`.

`ruff check unified_uq.py regression.py clear.py test_unified_uq.py` was also
attempted after the methods smoke. The methods smoke succeeded, but the combined
shell command exited `127` because `ruff` is not installed or available on PATH
(and it is not present in `.venv-pcsuq-oob`). No dependency was installed.

## Numerical equivalence

| Comparison | Maximum absolute difference |
|---|---:|
| Direct PCS vs captured pre-refactor fitted golden intervals | `0.0` |
| Direct PCS+ with `beta_grid=[0]` vs direct PCS intervals | `0.0` |
| PCS+ beta-zero gamma vs PCS gamma | `0.0` |
| Direct CLEAR vs captured pre-refactor fitted linear golden intervals | `0.0` |
| Direct CLEAR+ with `beta_grid=[0]` vs direct CLEAR intervals | `0.0` |
| CLEAR+ beta-zero gamma vs CLEAR gamma | `0.0` |
| CLEAR+ beta-zero lambda vs CLEAR lambda | `0.0` |
| Official fixed-component CLEAR lower bounds | `0.0` |
| Official fixed-component CLEAR upper bounds | `0.0` |
| Official fixed-component CLEAR gamma | `0.0` |
| Official fixed-component CLEAR lambda | `0.0` |

## Risks not expanded in this lightweight verification

- The optional official demo-pickle/QRF layer was intentionally skipped via the
  requested `--skip-demo`; QRF remains lazy and CLEAR-only but was not fitted in
  this run.
- Optional XGBoost/GAM/MLP/Celer model paths were preserved from current CLEAR
  code but not exercised.
- Legacy subclass/class-identity behavior is intentionally not preserved by the
  compatibility factories, as described above.
- `ruff` was unavailable; compile, focused runtime tests, harnesses, line-length
  inspection, and `git diff --check` were used instead.

## Scoped diff stat

The concise scoped source/test stat, including the two new untracked files that
plain `git diff --stat` omits, is:

```text
 clear.py           |   84 +, 221 -
 regression.py      |   69 +, 279 -
 unified_uq.py      | 1372 + (new)
 test_unified_uq.py |  272 + (new)
 4 files changed, 1797 insertions(+), 500 deletions(-)
```

The report itself is one additional new Markdown file. Harness JSON artifacts
live under the already-untracked `notes/` tree, so no meaningful baseline stat
is available for them.
