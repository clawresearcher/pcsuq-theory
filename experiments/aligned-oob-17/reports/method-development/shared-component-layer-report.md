# In-memory shared center/epistemic component layer

Date: 2026-07-11

Branch: `pcsuq-plus-experiments`

Scope: numeric, aligned-split, in-memory fitting and policy reuse only. No
serialization, cache, benchmark, preprocessing/model selection, or new learner
family was introduced.

## Decision

The central fitted-component comparability blocker is resolved at the
in-memory interface. `fit_shared_epistemic_bundle()` fits one caller-selected
sklearn-compatible center template exactly `B` times and returns a frozen
`SharedEpistemicBundle`. PCS-UQ, PCS-UQ+, CLEAR, CLEAR+, additive, and
studentized policies can all calibrate and predict from that same object.

The implementation deliberately leaves the generic cache gate closed. Dataset
and protocol manifests, preprocessing identity, paired metric enforcement, and
serialization/corruption handling are separate work.

## Artifact schema and data flow

`component_bundle.py` owns the data artifact; `RegressionUQ` remains the only
public interval-method engine.

The bundle stores:

- canonical decimal alpha, manifest `B`, and root seed;
- cloned fitted center models;
- literal `(B, n_train)` bootstrap index matrix and estimator seed vector,
  preserving explicitly supplied integer dtypes and bytes;
- literal `(B, n_train)` OOB mask and per-train-row OOB counts;
- raw `(B, n)` train-all, train-OOB-masked, calibration, and test prediction
  matrices;
- OOB-only train and all-model calibration/test median centers;
- declared NumPy `method="higher"` lower/upper ensemble quantiles and
  nonnegative left/right radii at every role;
- the literal `shared_residual_train = y_train - center_train_oob` array;
- exact input-row hashes, a center hash, a full epistemic-artifact hash, a
  residual hash, and a canonical configuration hash.

All core numeric inputs and raw center predictions must be finite. A center
model returning the wrong length/shape or a nonfinite value fails with the
model, split, and row indices. Any train row with zero eligible OOB models
fails with row/count diagnostics. Derived NumPy arrays are read-only after
construction.

The RNG path uses a local `SeedSequence` with separate index and estimator-seed
substreams. It never calls `np.random.seed` or any global NumPy draw. Explicit
indices/seeds bypass generated values and are used literally. Estimator clones
receive the recorded seed through `random_state` when that direct parameter is
supported.

Data flow is:

```text
chosen center template + T/C/E + alpha/B/seed
  -> one B-model shared epistemic bundle
     -> PCS and PCS+ external epistemic calibration/prediction
     -> additive exact calibration/prediction from shared C/E center
     -> caller scale template fit once on abs(shared T residual)
        -> studentized exact calibration/prediction from shared C/E center
     -> CLEAR aleatoric-only B_al x (lower, median, upper) fitting
        on shared residuals and optional shared OOB-center feature
        -> one set of C/E aleatoric arrays reused by CLEAR and CLEAR+
```

The existing same-`C` lambda/beta/gamma selection is unchanged. PCS's existing
`gamma_min` policy is also unchanged.

## Policy adapters

`RegressionUQ.calibrate_from_components()` and
`predict_from_components()` now accept epistemic-only arrays for PCS/PCS+ as
well as the preserved epistemic-plus-aleatoric CLEAR API.

`calibrate_from_bundle()` and `predict_from_bundle()` attach the literal bundle,
record its component hashes, enforce exact alpha equality, and dispatch all six
policies without fitting a center.

`train_aleatoric_from_bundle()` is the aligned CLEAR path. It requires residual
aleatoric training, uses `shared_residual_train` as labels and
`center_train_oob` for optional feature augmentation, fits exactly the current
caller-configured three aleatoric collections, and sets the epistemic fit count
to zero. Normal `CLEAR.train()` split and approximate-OOB behavior was not
changed.

`fit_studentized_scale_from_bundle()` clones the caller-supplied scale template,
fits it once on `abs(shared_residual_train)`, records the exact targets, and
uses `abs(raw prediction)` at calibration/test. It performs no center fit and
makes no scale-family choice.

## Exact fit and reuse counts

The deterministic smoke used `B=4` and `B_al=3`:

| Work | Fits |
|---|---:|
| Shared center/epistemic collection | 4 |
| Additional center fits while evaluating six policies | 0 |
| CLEAR shared-path epistemic fits | 0 |
| CLEAR aleatoric lower/median/upper fits | 9 |
| Studentized caller-supplied scale fit | 1 |

One aleatoric calibration/test component set was passed to both CLEAR and
CLEAR+. The six policies all retained the same bundle object and hashes.

## Executable identities

`test_shared_component_layer.py` independently reconstructs every stored
reduction from raw predictions and masks. It asserts literal byte preservation,
positive OOB counts, the bitwise residual formula, row/hash identity, and model
object fit counts rather than comparing independently seeded refits.

The following identities pass from one bundle:

- PCS+ at beta zero equals PCS bitwise;
- CLEAR+ at beta zero equals CLEAR bitwise;
- CLEAR with zero aleatoric deviations, lambda one, and beta zero equals PCS
  bitwise when both use the same gamma policy and `gamma_min=0` PCS test policy;
- additive bounds reconstruct exactly as shared center plus/minus its exact
  residual rank;
- studentized unit scale and constant positive scale reproduce additive bounds;
- studentized targets equal `abs(shared_residual_train)` exactly;
- PCS, PCS+, CLEAR, and CLEAR+ retain the same calibration-center array object
  and full epistemic component hash.

The final deterministic smoke reported:

```text
center hash:    73d0c25b0c785b735ba2bd00145ab62250ad2d05aeb2db37492c8de1b126ff45
epistemic hash: 798dfcb09629909562a75f06b2d9804eaccd332ceab22551c8ef104ee33e0c2c
config hash:    07ee61dd76298af42c3c6f9cdc08e40fa3c9d46395054f3252a21ced84909bbe
PCS/PCS+ beta=0 maximum interval difference: 0.0
global NumPy RNG unchanged: true
```

The epistemic hash is computed from literal indices, masks, counts, seeds, all
raw prediction matrices, and every reduction.

## Strict TDD RED evidence

The new acceptance module was written before production edits. The exact full
RED command was:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 .venv-pcsuq-oob/bin/python -m unittest discover -v
```

Exit `1`. Discovery ran the existing 47 tests successfully and reported one
new-module import error (`48` discovered entries total):

```text
ModuleNotFoundError: No module named 'component_bundle'
Ran 48 tests in 1.153s
FAILED (errors=1)
```

Thus no production component module or adapter existed at RED, while the
authoritative checkpoint remained green.

## Verification commands and exit codes

All Python commands used the requested virtual environment and numeric thread
caps unless the command only compiled source.

1. Final full discovery: exit `0`; `56/56` tests passed in `1.282s`. This
   includes the original `47/47`, the new `9/9`, and the existing 4,000 rank
   subcases.
2. Focused new acceptance module: exit `0`; `9/9` passed.
3. Preserved authoritative suite: exit `0`; `47/47` passed.
4. `py_compile` on `component_bundle.py`, all touched production/tests, and the
   PCS/CLEAR parity callers listed in the prior exact-rank report: exit `0`.
5. Independent Decimal/sorted-index rank script over `n=1..500` and eight alpha
   values: exit `0`; 4,000 checks passed.
6. `notes/pcsuq-plus/check_pcsuq_plus.py`: exit `0`; beta-zero gamma and interval
   differences were `0.0`; the positive-beta case remained finite.
7. `notes/clear-plus/local_official_components_harness.py --skip-demo`: exit
   `0`, status `pass`; official/local legacy gamma, lambda, lower, and upper
   differences were all `0.0`.
8. Focused exact/legacy split CLEAR, PCS/CLEAR beta-zero, approximate-OOB
   identity, and split/OOB model-count tests: exit `0`; `6/6` passed.
9. Fit-once/evaluate-six plus global-RNG smoke: exit `0`; six policies, four
   center fits, zero CLEAR epistemic fits, nine aleatoric fits, and no RNG state
   mutation.
10. `ruff check component_bundle.py unified_uq.py
    test_shared_component_layer.py`: exit `127`; `ruff` is not installed/on
    `PATH`. No package was installed.
11. Final scoped `git diff --check`: exit `0`. Each untracked-file
    `git diff --no-index --check /dev/null FILE` returned the expected content
    difference exit `1` with no whitespace diagnostics.

## Changed files

- `component_bundle.py`: new in-memory artifact and fitter.
- `unified_uq.py`: PCS external epistemic adapter, bundle dispatch, CLEAR
  aleatoric-only path, and studentized shared-residual scale path.
- `test_shared_component_layer.py`: nine deterministic acceptance tests.
- `AGENTS.md`: concise architecture entry.
- `notes/unified-uq/method-contract.yaml`: objective G02/G03 implementation
  status only.
- `notes/unified-uq/shared-component-layer-report.md`: this report.

No changes were required in `regression.py`, `clear.py`, or `methods.py`; their
existing factories/wrappers remain backward compatible.

## Deferred choices and risks

This round did not select or change the center learner, studentized scale
learner, CLEAR aleatoric learner, epistemic/aleatoric bootstrap counts,
preprocessing, lambda/beta grids, or gamma policy. It did not implement
TALENT/SCF, real-data benchmarks, cache keys, serialization formats, atomic
writes, or bundle loading.

The in-memory artifact accepts numeric arrays only. The fitted model objects
remain ordinary mutable sklearn objects even though the dataclass and stored
arrays are frozen/read-only; a later persistence design must define trust and
integrity boundaries explicitly. Model-internal nondeterminism cannot be
removed for estimators that expose no usable `random_state`, although the layer
records and applies a deterministic per-fit seed whenever the parameter is
supported.

The next cache-design gate is not automatically open. G03 is resolved, but G04
still requires typed protocol labels, manifest validation, and paired
nonfinite-metric enforcement. The next round should first close those
executable protocol/metric requirements and obtain PI acceptance, then design
serialization/cache integrity around this already-tested in-memory schema.
