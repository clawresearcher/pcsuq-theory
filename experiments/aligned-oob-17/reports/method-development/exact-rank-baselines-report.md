# Exact score ranks and explicit additive/studentized policies

Date: 2026-07-11

Branch: `pcsuq-plus-experiments`

Environment: `.venv-pcsuq-oob/bin/python`, with OMP/OpenBLAS/MKL/NumExpr
threads capped at one for every Python verification command

## Decision and implemented policies

The methodological score policy named `score_quantile` now means the direct
finite-sample order statistic

```text
k = ceil((n + 1) * (1 - alpha))
q = sorted_scores[k - 1],  k <= n
q = +inf,                  k = n + 1.
```

Alpha is converted with `Decimal(str(alpha))` for float inputs and is retained
without a float round trip for string and `Decimal` inputs. The exact policy
rejects empty score arrays, invalid alpha, and NaN scores, while retaining
`+inf`. It never calls `np.quantile` to emulate an integer rank.

The explicit policy names are:

- `score_quantile`: exact Decimal-backed direct score rank; default for current
  PCS/CLEAR work.
- `legacy_numpy_higher`: the former adjusted probability level followed by
  NumPy `method="higher"`, including historical NaN removal and the finite
  maximum at a nominal rank of `n+1`. Source/local CLEAR equivalence callers
  request this explicitly.
- `legacy_binary`: the bounded PCS paper/source empirical-coverage search;
  unchanged.
- `legacy_additive_binary`: the former response-range-bounded additive search;
  compatibility only.

`RegressionUQ(method="additive")` uses absolute center residuals, the exact
rank, and bounds `center +/- q`. It never expands an ensemble envelope.
`RegressionUQ(method="studentized")` fits or consumes a center and nonnegative
scale, uses exact required-scale scores, applies `abs(raw scale prediction)` on
the fitted path, has no `gamma_min=1` floor or finite cap, and returns
`center +/- q*scale`. A positive residual requiring zero scale has score
`+inf`; if that score is selected, calibration raises an explicit unattainable
error. `calibrate_from_center()` and `predict_from_center()` provide the small
precomputed-array interface needed by the later shared-center layer.

The scale-model family was deliberately not selected or standardized.
`methods.run_studentized` still uses its degree-two polynomial/OLS pipeline,
and `run_studentized_linear` still uses linear OLS. Only their interval policy
changed from accidental multiplicative PCS to explicit studentized conformal.

## Strict TDD RED evidence

Tests were added before production edits. The exact RED command was:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python -m unittest -v test_unified_uq.py
```

Exit `1`; 44 tests ran in 2.056 seconds and ended with
`FAILED (failures=7, errors=4023)`. The exhaustive test reports each of the
4,000 `n=1..500`/alpha cases as a subtest, so the missing string/Decimal support
created 4,000 expected TypeErrors. The remaining evidence was:

- `_legacy_numpy_higher_quantile` did not exist;
- `additive` and `studentized` were rejected method names;
- CLEAR rejected `legacy_numpy_higher` as a policy;
- invalid alpha and empty score arrays were not rejected as specified; and
- independently derived exact CLEAR gamma `1.4421101645346945` differed from
  the old default `1.5258485039768064`.

No production file was edited before that run.

## Rank and fixed-array evidence

For ordered scores `1,...,n`:

| `n` | `alpha` | exact direct rank/value | old NumPy-higher value |
|---:|---:|---:|---:|
| 3 | 0.5 | 2 | 3 |
| 9 | 0.2 | 8 | 9 |
| 99 | 0.1 | 90 | 91 |
| 9 | 0.05 | `+inf` | 9 |

The independent fixed-array script enumerated 4,000 combinations using its own
`Decimal` ceiling and sorted indexing; it exited `0`. It also reported the
known values above. For additive calibration with residuals `1,...,10` and
`alpha=.2`, the exact policy returns `q=9`; explicit
`legacy_additive_binary` returns approximately `8`. At low alpha, additive
retains `q=+inf` and produces unambiguous `[-inf,+inf]` bounds rather than the
largest finite residual.

An exact-policy CLEAR fixed-component test injects NaN on the response-required
radius side and confirms calibration raises a NaN score error. The legacy
NumPy helper separately retains its historical NaN-removal behavior.

Studentized fixed-array tests establish:

- residuals `0.1,...,1.0`, unit scale, and `alpha=.2` give `q=.9`, proving the
  explicit policy does not impose the old floor at one;
- fitted raw scale `-2` is transformed to scale `2`;
- a positive residual over zero scale produces `+inf` and selected `+inf`
  raises an unattainable-calibration error;
- unit scale reconstructs additive bounds exactly; and
- every tested constant positive scale (`1`, `2.5`, `17`) rescales `q`
  inversely and reproduces the additive bounds to floating-point tolerance.

## Changed and preserved goldens

The fitted split CLEAR fixture has 14 calibration rows and `alpha=.2`, hence
the exact one-based rank is `ceil(15*.8)=12`. The test independently computes
required-side scores for every lambda, directly selects each 12th sorted score,
reconstructs bounds and pinball losses, and selects `lambda=0`. The new exact
golden is:

```text
gamma = 1.4421101645346945
lambda = 0.0
[[-1.8951227027726358,  -0.8755735318227066],
 [-2.3075006339763298,  -1.9652681343537952],
 [-0.11985512706068246,  1.1298785161118774],
 [-1.5712736586772615,  -0.4602082986474533],
 [-0.25145947758678977,  0.9901126361534939],
 [-0.4181023868627477,   0.5863609651030541],
 [ 0.30593108078566833,  1.4882925195260535],
 [ 0.7869612450509389,   2.4379527944070842],
 [ 0.8779969688203041,   2.3939287266423794],
 [ 2.044335368569813,    3.9406824046470335]]
```

The explicit `legacy_numpy_higher` fixture still gives gamma
`1.5258485039768064` and reproduces the complete pre-change interval golden to
`1e-11`. The PCS fitted fixture remains `5.071563745757503` because its
`n=16, alpha=.2` case selected the same rank under both score formulas. The PCS
paper `legacy_binary` fixture remains `5.0092396307736635` and its interval
golden is unchanged.

The exact split CLEAR/CLEAR+ beta-zero fixture is bitwise identical at gamma
`1.4421101645346945`, lambda `0`, beta `0`. The approximate-OOB CLEAR/CLEAR+
beta-zero fixture is bitwise identical at gamma `1.274816171558541`, lambda
`.2`, beta `0`; OOB construction and labels were not changed.

## Verification commands and exit codes

1. Final full unit suite (same capped-thread command as RED): exit `0`; 47/47
   tests passed. It includes all 4,000 independent rank subcases, fixed-array
   policies, lifecycle/validation checks, PCS+/CLEAR+ identities, and split/OOB
   tests.

2. Compile check:

   ```bash
   .venv-pcsuq-oob/bin/python -m py_compile \
     unified_uq.py regression.py clear.py methods.py test_unified_uq.py \
     notes/clear-plus/local_official_components_harness.py \
     notes/clear-plus/official_pcs_external_benchmark.py \
     notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py \
     notes/pcsuq-plus/pcs_oob_exact_harness.py \
     notes/pcsuq-plus/oob_paper_repro.py
   ```

   Exit `0`.

3. PCS/PCS+ harness:

   ```bash
   .venv-pcsuq-oob/bin/python notes/pcsuq-plus/check_pcsuq_plus.py
   ```

   Exit `0`; PCS/PCS+ beta-zero gamma and interval differences were `0.0`.
   The ordinary gamma was `7.892603852004359`; the positive-floor case retained
   beta `0.005770066803851338` and gamma `195.23336531238803`.

4. Official/local fixed-component CLEAR harness:

   ```bash
   .venv-pcsuq-oob/bin/python \
     notes/clear-plus/local_official_components_harness.py --skip-demo
   ```

   Exit `0`, status `pass`. The parity caller explicitly used
   `legacy_numpy_higher`; gamma/lambda/lower/upper differences from the source
   formula were all `0.0`, with gamma `1.8077505419080484` and lambda `1`.

5. Independent exact-rank script: exit `0`; 4,000 checks passed and it reported
   exact values `2`, `8`, `90`, and `+inf` for the four table examples.

6. Actual `methods.py` smoke for `run_conformal`, `run_studentized`,
   `run_studentized_linear`, PCS, and CLEAR: exit `0`. Every method returned a
   finite `(20,2)` interval array on ordinary synthetic data. Mean widths were
   `1.08435`, `1.13366`, `1.15718`, `1.05342`, and `1.06797`, respectively.

7. Focused exact/legacy split CLEAR, split beta-zero, official external formula,
   and approximate-OOB beta-zero identities: exit `0`; 5/5 tests passed.

8. `ruff check` was attempted on the touched Python scope and exited `127`
   because `ruff` is not installed/on `PATH`. No dependency was installed.

9. Scoped `git diff --check` and `git diff --no-index --check` for untracked
   touched files produced no whitespace diagnostics. The expected exit `1` from
   `--no-index` denotes content differing from `/dev/null`, not a check error.

## Residual risks and deferred work

- The studentized learner-family decision remains open. This round preserved
  both wrapper learners and did not tune, replace, or standardize either one.
- The shared fitted center/component bundle, center selection, split objects,
  bootstrap sharing, caches, and scientific benchmark remain later work.
  The new array interfaces are the only shared-center preparation added here.
- PCS `score_quantile` intentionally retains its existing `gamma_min` behavior;
  only the explicit studentized policy removes the accidental PCS floor.
- CLEAR source equivalence depends on callers choosing
  `legacy_numpy_higher`; current exploratory/default CLEAR is intentionally the
  exact policy and can change at off-by-one fixtures.
- Same-calibration-sample structural tuning remains unchanged and accepted.
- No real-data/heavy benchmark, dependency install, cache work, SCF/TALENT
  work, commit, or push was performed.
