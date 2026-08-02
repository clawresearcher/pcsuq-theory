# G04 protocol and paired-metrics gate report

Date: 2026-07-11

Branch: `pcsuq-plus-experiments`

Scope: typed in-memory protocol/job identity, strict finite regression metrics,
and manifest attachment to the existing in-memory shared epistemic bundle. No
serialization, cache, benchmark runner, dataset loader, real-data run, learner
selection, or scientific policy choice was implemented.

## Decision

G04 is resolved in code. The generic aligned cache **design** gate may open.
This verdict authorizes design work only; it does not assert that a cache has
been implemented and does not open scientific runs or the final native-OOB
cache schema.

`benchmark_protocol.py` now provides closed enums for the eight declared
protocols and six method names, a frozen validated `BenchmarkManifest`, typed
finite and unattainable result records, strict paired finite metrics, and a
multi-method pairing validator. `SharedEpistemicBundle` retains manifest row
IDs/hashes and relevant policy identity, and `RegressionUQ` revalidates an
attached manifest before bundle policy calibration or prediction.

## In-memory schema

The manifest contains JSON-only configuration values plus scalar identity and
row-ID tuples. It cannot contain fitted estimators or artifact arrays.

| Area | Stored identity | Enforced rule |
|---|---|---|
| Schema/protocol | schema version, typed protocol, typed result family | Unknown labels fail; aligned, native, and paper families cannot be relabeled |
| Dataset | dataset name, content hash, original row-order hash | Hashes use `sha256:` plus 64 lowercase hex digits |
| Result key | protocol, dataset, split seed, method | Split/OOB/paper keys cannot collide |
| Methods | declared tuple/subset of six typed methods | Nonempty; unknown names and duplicates fail |
| Alpha/rank | canonical decimal alpha, rank policy | Aligned requires `direct_integer_conformal_order_v1`; noncanonical decimal spellings fail |
| Rows | ordered train/calibration/test IDs; optional tune IDs | Each required split is 1-D, nonempty and unique; all are pairwise disjoint; exact order is hashed |
| Split protocol | split seed and algorithm version | Primary rejects tune; disjoint sensitivity requires tune |
| Row cap | typed policy and optional explicit cap | Primary and disjoint aligned protocols must be explicitly uncapped |
| Preprocessing | JSON config/hash and fit-row hash | Fit-row hash must identify train rows only, in order |
| Center | JSON policy config/hash | Identity is retained without selecting a learner |
| Bootstrap | explicit positive `B_ep`, optional/applicable positive `B_al`, RNG and aggregation policies | Aligned rejects global source RNG and undeclared aggregation |
| Method-specific learners | optional/applicable aleatoric and studentized policy hashes | Required when the corresponding method is declared; family/hyperparameters remain unresolved |
| Calibration/metrics | gamma policy, exact rank policy, metric policy | Legacy binary/NumPy-higher paper gamma/rank behavior cannot be labeled aligned |
| Provenance | code and config versions | Included in deterministic canonical manifest hash |
| Claims | aligned and exact-paper flags | Paper tracks cannot claim aligned; the local paper-component plus extension cannot claim exact paper parity |

`center_config` and `preprocessor_config` are recursively frozen after
canonical validation. Their hashes and the manifest hash are independent of
mapping insertion order. Row IDs are hashed with explicit integer/string type
tags and exact order.

## Bundle/manifest identity

`fit_shared_epistemic_bundle(..., manifest=manifest)` remains optional and
preserves the old API. With a manifest it:

1. uses manifest train/calibration/test IDs when explicit IDs are omitted;
2. validates exact row membership and order, alpha, `B_ep`, median center
   aggregation, and the aligned higher-quantile/OOB aggregation policy before
   fitting any center clone;
3. retains read-only row-ID arrays, canonical row hashes, manifest hash,
   center-policy hash, preprocessor-policy hash, and the manifest reference;
4. validates the completed bundle against the manifest; and
5. revalidates again in `RegressionUQ._attach_shared_bundle()` before policy
   calibration or prediction.

The integration tests replace one field at a time. Reordered test IDs report a
test-row order mismatch; different alpha reports alpha identity; different
`B_ep` reports the bootstrap-count mismatch; and a different aggregation
policy reports aggregation identity. The reordered-row failure is also
exercised through `RegressionUQ.calibrate_from_bundle()`, proving it occurs
before policy evaluation.

Existing bundles fitted without a manifest remain valid and retain their prior
behavior. Optional standalone row IDs are still retained and canonically
hashed.

## Strict metric definitions

For every declared test row `i`, width and inclusive coverage are

```text
w_i = U_i - L_i
c_i = 1[L_i <= y_i <= U_i].
```

Marginal coverage is `mean(c_i)`. Mean and median width are computed over all
declared rows. Let the one shared response denominator be

```text
R = max_i(y_i) - min_i(y_i).
```

When `R > 0`, scaled widths are `mean(w)/R` and `median(w)/R`. When `R = 0`,
raw metrics remain valid, both normalized values are `None`, and the typed
status is `undefined_zero_response_range`. Infinity and silent zero are never
used for this case.

For residual `r = y - q`, pinball loss is

```text
rho_p(r) = p*r       if r >= 0
           (p-1)*r  otherwise.
```

The reported two-sided pinball loss is exactly

```text
0.5 * mean_i(
    rho_(alpha/2)(y_i - L_i)
    + rho_(1-alpha/2)(y_i - U_i)
).
```

The reported standard interval score is exactly

```text
mean_i(
    (U_i - L_i)
    + (2/alpha) * (L_i - y_i) * 1[y_i < L_i]
    + (2/alpha) * (y_i - U_i) * 1[y_i > U_i]
).
```

The tiny independent fixture has responses `[0, 2, 4]` and intervals
`[-1,1], [1,3], [5,6]`. The test derives, without production helpers,
coverage `2/3`, widths `[2,2,1]`, mean width `5/3`, median width `2`, response
range `4`, scaled widths `5/12` and `1/2`, two-sided pinball `1/4`, and interval
score `5`.

Every successful finite record stores
`n_test_expected == n_test_evaluated`, exact test-row hash, protocol, method,
dataset, seed, alpha, manifest hash, and response-range denominator. A typed
`UnattainablePolicyResult` records exact low-alpha unattainability separately;
the finite paired validator rejects it so it cannot enter performance
summaries.

## Whole-call failures and row diagnostics

The metric function never imports the historical helpers that finite-filter
rows. It rejects the complete dataset-seed-method call for:

- response, lower bound, upper bound, or derived width nonfiniteness;
- `upper < lower`;
- response/bound/row-ID length mismatch;
- test-row membership/order hash mismatch; or
- nonfinite derived response range, pinball loss, or interval score.

Examples exercised by tests include `NaN` response at row ID `11`, `+inf`
upper bound at row ID `11`, and a crossed interval at row ID `12`. Each error
names the offending row ID and states that the whole result fails. Length
mismatches print all observed lengths and explicitly forbid a reduced
denominator.

The multi-method validator accepts the six aligned records only when test-row
hash, expected/evaluated count, dataset, seed, exact protocol, alpha, manifest
hash, normalized status, and response-range denominator agree. It rejects an
altered field, duplicate method/result key, duplicate method, missing expected
method, or any cross-dataset attempt. It does not pool observations across
datasets.

## Strict RED/GREEN evidence

The 15-test acceptance module was created before production code. Baseline
full discovery first confirmed the authoritative checkpoint: exit `0`,
`56/56` tests passed.

The strict RED command was:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
  .venv-pcsuq-oob/bin/python -m unittest discover -v
```

Exit `1`. The new acceptance module failed to import with
`ModuleNotFoundError: No module named 'benchmark_protocol'`; all existing 56
tests remained green. Discovery reported 57 entries including the import
failure.

After implementation, focused GREEN exited `0`: `15/15` protocol/metric tests
passed. Full discovery exited `0`: `71/71` tests passed, including the existing
56 tests.

## Verification commands and exit codes

All Python executions used `.venv-pcsuq-oob/bin/python` and set OMP,
OpenBLAS, MKL, NumExpr, and NumExpr maximum threads to one.

| Check | Result |
|---|---|
| Baseline full `unittest discover -v` | exit 0; 56/56 |
| Strict RED full discovery | exit 1; missing production module, prior 56 green |
| Focused `python -m unittest -v test_benchmark_protocol` | exit 0; 15/15 |
| GREEN full `python -m unittest discover -v` | exit 0; 71/71 |
| `py_compile` touched Python, tests, PCS harness, and official/local CLEAR parity callers | exit 0 |
| Exact-rank class plus shared fit-once/evaluate-six and shared identity tests | exit 0; 8/8; exhaustive rank test covers 4,000 `(n, alpha)` cases |
| `notes/pcsuq-plus/check_pcsuq_plus.py` from `/tmp` | exit 0; beta-zero gamma and maximum interval differences `0.0`; finite positive-beta case |
| `notes/clear-plus/local_official_components_harness.py --skip-demo --out-json /tmp/g04-local-official-components.json` | exit 0; status pass; fixed-array gamma/lambda/lower/upper and beta-zero differences all `0.0` |
| `ruff check benchmark_protocol.py component_bundle.py unified_uq.py test_benchmark_protocol.py` | exit 127; `ruff` unavailable; no dependency installed |
| Final scoped whitespace checks, including untracked files | tracked `git diff --check` exit 0; each untracked `--no-index --check` returned expected content-difference exit 1 with no whitespace diagnostics |

The PCS harness ran with `/tmp` as its working directory and the CLEAR harness
wrote to `/tmp`; neither overwrote the repository's existing authoritative
research artifacts.

## Changed files

- `benchmark_protocol.py`: new typed manifest/result/strict-metric layer.
- `test_benchmark_protocol.py`: new 15-test RED/GREEN acceptance suite.
- `component_bundle.py`: optional manifest attachment and retained row/config
  identity.
- `unified_uq.py`: pre-policy attached-manifest revalidation.
- `AGENTS.md`: concise architecture entry.
- `notes/unified-uq/method-contract.yaml`: objective G04 status and generic
  design-gate status only.
- `notes/unified-uq/protocol-metrics-gate-report.md`: this report.

No changes were made to `methods.py`, model factories, loaders, benchmark
runners, or historical audit evidence for this gate.

## Choices deliberately unresolved

This work does not choose center learner families, preprocessing transforms,
epistemic or aleatoric bootstrap counts, gamma policy outcomes, CLEAR
aleatoric learners, studentized scale learners, dataset row caps outside the
primary aligned prohibition, native approximate-versus-paired OOB policy,
TALENT/SCF configuration, or real-data eligibility. The manifest requires the
eventual applicable policy hashes and explicit counts without choosing their
scientific values.

Serialization format, trust boundary, corruption handling, atomic writes,
cache keys, persistent manifests, cache hit/resume behavior, and benchmark
execution all remain future work. The final native-OOB cache schema stays
closed pending its bounded policy comparison. Scientific runs stay closed
pending the declared gamma, bootstrap-count, and learner-policy decisions.

## Verdict

The typed protocol labels, canonical validated manifest, strict nonfiltering
paired metrics, and executable bundle/test-row identity checks required by
G04 are present and passing. Therefore the **generic aligned cache design gate
may now open**. This is not approval to implement scientific defaults, run
data, serialize bundles, or treat native/paper/local-extension results as one
protocol.
