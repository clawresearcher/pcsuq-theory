# PCS/PCS+ finite-sample score-quantile calibration report

## Outcome and API

PCS and PCS+ now use finite-sample scale-score calibration by default:

```python
RegressionUQ(method="pcs", ..., gamma_policy="score_quantile")
RegressionUQ(method="pcs-plus", ..., gamma_policy="score_quantile")
PCS_Regression(..., gamma_policy="score_quantile")
```

The argument defaults to `"score_quantile"` in both public constructors.
Original-paper/Table S2 parity remains available only by requesting
`gamma_policy="legacy_binary"`. Invalid names raise `ValueError`. QRF model
candidates remain rejected for PCS presets, and no extra train/tune/calibration
split was introduced.

`gamma_min` is a floor under score calibration, so the default value `1.0`
continues to prohibit shrinkage. `gamma_max` and `calibration_tol` are used only
by `"legacy_binary"`; score calibration is not capped. A deterministic smoke
returned gamma `2001.0` with `gamma_max=1000.0`.

## Score and rank convention

For center `c`, left radius `rL`, right radius `rR`, and response `y`, the score
is the smallest scale that covers the response:

```text
y < c:  (c - y) / rL
y > c:  (y - c) / rR
y == c: 0
```

For `n` non-missing scores, the quantile level is

```text
min((1 - alpha) * (1 + 1 / n), 1)
```

and NumPy's `method="higher"` order-statistic convention is used. The selected
PCS scale is `max(gamma_min, score_quantile)`. This is the existing CLEAR rank
convention. Missing (`NaN`) component rows are omitted, but `+inf` scores are
retained in both `n` and the order statistic.

PCS+ still tunes beta on the same calibration sample and ranks candidates by
two-sided pinball loss, with mean width and beta as deterministic tie-breakers.
CLEAR's later final cleanup retained pinball-only ranking and existing tie
behavior among finite lambda/beta candidates, while skipping candidates whose
strict required-side score quantile or pinball loss is infinite.

## Zero/nonpositive radius behavior

A positive required-side distance divided by a zero or negative radius yields
`+inf`; a response equal to its center yields zero regardless of the radii.
Infinite scores are not filtered from the quantile.

An infinite score quantile marks the candidate `status="unattainable"`, with
infinite gamma, width, and pinball loss in `calibration_results_`. Infinite-loss
PCS+ candidates are skipped when a finite candidate exists. The deterministic
zero-width fixture rejected beta `0`, selected beta `1`, and returned finite
gamma `1`. Plain PCS on the same geometry retained its diagnostic row and raised
a useful `RuntimeError` instead of returning gamma `1000` or NaN bounds.

Plain PCS now retains its one-row `calibration_results_` diagnostics after
multiplicative calibration; previously that attribute was `None` on success.

## Strict TDD record

Tests were edited before production code. The exact RED command was:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python -m unittest -v test_unified_uq.py
```

Exit code: `1`. It ran 16 tests and ended with:

```text
FAILED (failures=2, errors=9)
```

The expected failures were exact constructor errors
`TypeError: RegressionUQ.__init__() got an unexpected keyword argument
'gamma_policy'` and `TypeError: PCS_Regression() got an unexpected keyword
argument 'gamma_policy'`, plus the two behavioral failures:

```text
AssertionError: RuntimeError not raised
AssertionError: 1.000000930391252 != 1.0
```

The latter captured the old bounded-search PCS+ approximation. The minimal
implementation then made all 16 tests pass.

## Deterministic numerical comparisons

The primary fitted fixture uses 24 training, 16 calibration, and 8 test rows,
alpha `0.2`, seven linear-regression bootstraps, and seed `17`.

| Quantity | Score policy | Legacy binary | Score minus legacy |
|---|---:|---:|---:|
| Gamma | `5.071563745757503` | `5.0092396307736635` | `0.06232411498383961` |
| Maximum absolute test-interval difference |  |  | `0.008964662121099032` |

The legacy gamma and all legacy test bounds reproduce the captured pre-change
golden to the existing tolerances; the maximum legacy interval difference is
`0.0`. Under each policy separately, PCS+ with `beta_grid=[0]` has exactly equal
gamma and bitwise-equal intervals to PCS.

The independent `methods.py` smoke used seed `100`: score gamma was
`3.58173632860508`, the independently computed higher score quantile was the
same, legacy gamma was `3.558466235175729`, and the gamma delta was
`0.023270093429351046`. `methods.run_pcs` and `methods.run_pcs_plus` each had
maximum interval difference `0.0` from direct default score-policy fits.

## Paper-parity callers

The following explicit original-paper/Table S2 callers now pass
`gamma_policy="legacy_binary"`:

- `notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py`
  (`run_local`);
- `notes/pcsuq-plus/pcs_oob_exact_harness.py` (`fit_local`);
- `notes/pcsuq-plus/oob_paper_repro.py` (`train_pcs` and its parity smoke).

`notes/pcsuq-plus/table_s2_reproduction/run_b1000_table_s2_resumable.py` was
inspected. It invokes the Table S2 harness with `--implementations original`, so
it bypasses local `PCS_Regression`; any local harness invocation inherits the
explicit legacy policy above. Its supervisor shell wrapper only invokes this
resumable runner. Neither wrapper required a policy argument or code change.

General comparison runners (`methods.py`, PCS+ synthetic/real-data pilots, and
the PCS+ check harness) were intentionally left on the new default.

## Verification

All Python commands used `.venv-pcsuq-oob/bin/python` and
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1`.

1. `python -m unittest -v test_unified_uq.py`: exit `0`; 16 tests passed.
2. `python -m py_compile` on the touched implementation, shim, test, methods,
   required harness, parity scripts, and resumable wrapper files: exit `0`.
3. `notes/pcsuq-plus/check_pcsuq_plus.py`: exit `0`; PCS/PCS+ beta-zero gamma
   and interval differences `0.0`; zero-width PCS+ selected a finite candidate.
4. `notes/clear-plus/local_official_components_harness.py --skip-demo`: exit
   `0`; fixed-array gamma/lambda/lower/upper differences all `0.0`, and CLEAR+
   beta-zero gamma/lambda/beta/interval differences all `0.0`.
5. `methods.py` default-score plus explicit-legacy smoke: exit `0`; numerical
   results are recorded above.
6. Score gamma above the legacy cap smoke: exit `0`; gamma `2001.0`, beta `1.0`,
   candidate statuses `['unattainable', 'ok']`.
7. Scoped tracked and untracked whitespace checks: exit `0`.

`ruff check` was attempted and exited `127` because `ruff` is not installed or
available on PATH. No dependency was installed. Compilation, focused runtime
tests, harnesses, line-length inspection, and whitespace checks were used.

## CLEAR equivalence and unchanged semantics

The official fixed-component harness returned local/reference gamma
`1.8077505419080484`, lambda `1.0`, and exact `0.0` differences for gamma,
lambda, lower bounds, and upper bounds. The fixed-array CLEAR/CLEAR+ beta-zero
identity also returned exact `0.0` differences for beta, gamma, lambda, and
intervals. The optional demo-pickle QRF layer was skipped as requested.

CLEAR's later final cleanup replaced the epsilon-protected component division
with the same strict `_required_scale_scores` helper used by PCS. Positive-radius
fixed arrays remain exactly equivalent. Finite candidates still use the same
finite-sample higher quantile and pinball-only lambda/beta ranking, with existing
tie order unchanged; unattainable or infinite-loss candidates are diagnosed and
skipped, and calibration raises if none are finite.

## Risks and open issues

- Any general legacy caller that relied on the factory's implicit binary search
  now receives score calibration unless it opts into `"legacy_binary"`. This is
  the intended API change; it also covers multiplicative studentized methods
  built through the compatibility factory.
- The optional CLEAR demo-pickle/QRF layer was not run. QRF remains lazy,
  CLEAR-only, and explicitly rejected from PCS.
- PCS OOB calibration retains its historical missing-center handling. The later
  fully OOB CLEAR mode instead requires at least one finite epistemic and
  aleatoric OOB prediction for every pool row and fails loudly otherwise;
  infinite attainable-geometry scores are deliberately retained in both.
- The adaptive beta grid can choose a smaller positive beta and a larger gamma
  than the old search because only their scaled bound geometry determines loss.
  The lightweight PCS+ floor harness passed with finite bounds and coverage.
- `ruff` remains unavailable in this environment.

## Scoped diff stat

The repository already contained the unified files and all `notes/` work as
untracked authoritative research changes before this follow-up, so Git cannot
isolate a meaningful follow-up-only stat against `HEAD`. The final scoped
worktree stat/check is recorded after verification below:

```text
regression.py (tracked vs HEAD) | 73 insertions, 278 deletions
unified_uq.py (untracked full file) | 1453 lines
test_unified_uq.py (untracked full file) | 391 lines
three patched parity scripts (untracked full files) | 2424 lines
two unified-UQ reports (untracked full files) | 429 lines
```

No reset, checkout, stash, revert, commit, push, dependency install, heavy
benchmark, or plot generation was performed. Unrelated dirty work was preserved.
