# Unified UQ bounded refactor report

Date: 2026-07-14

## Outcome

Round 1 extracted the external component-normalization contract from
`unified_uq.py` into one private module, `_unified_uq_components.py`. The
scientific calibration, model-fitting, score-ranking, selection, and prediction
policies remain in `unified_uq.py` and were not redesigned.

All historical component helper names remain available from `unified_uq`.
Their signatures, `__module__` spelling, and normal pickle resolution remain
the historical `unified_uq` surface. The complete pre/post machine-readable
API snapshots are byte-identical. The final repository suite passed with 201
tests and 291 subtests.

No commit, push, experiment regeneration, SCF submission, or external write
was performed.

## Problem and chosen boundary

The exact responsibility problem was not calibration policy duplication. It
was that a self-contained external-data contract was embedded in the middle of
the main scientific engine:

- legacy component-key cleanup and alias lookup;
- scalar/vector/column coercion;
- `(n, 3)` and `(3, n)` interval-array normalization;
- lower/median/upper ordering while preserving an already ordered input
  object's identity;
- paired epistemic/aleatoric input splitting; and
- the public `components_from_arrays` adapter.

Those operations depend only on NumPy and have no estimator, calibration-grid,
rank, or fitted-state dependency. They are now owned by the private component
module. A new private `_ordered_component()` primitive also removes the same
median/minimum/maximum/canonical-dict plumbing from both
`_pcs_devs_from_epistemic()` and `_component_devs_from_components()`.

The order of the surrounding class operations is preserved: both components
are still normalized before CLEAR bound ordering, length validation remains in
the same position, and deviation arrays are still calculated in the original
aleatoric-then-epistemic order.

## Files changed

| file | change |
|---|---|
| `unified_uq.py` | Imports and re-exports the component contract, preserves historical callable module paths, and delegates duplicated ordered-component plumbing. |
| `_unified_uq_components.py` | New private NumPy-only owner of external component normalization. |
| `test_unified_uq.py` | Adds one focused boundary test for aliases, both array orientations, paired inputs, preserved array identity, module spelling, and existing exception text. |
| `notes/unified-uq/UNIFIED_UQ_REFACTOR_REPORT.md` | This report. |

No consumer (`clear.py`, `regression.py`, `methods.py`, component bundle,
benchmark runner, or TALENT runner) required an edit. No result artifact or
file in the frozen SCF bundle was intentionally edited.

## Structure and line counts

| area | before | after | delta |
|---|---:|---:|---:|
| `unified_uq.py` | 2,687 | 2,557 | -130 |
| private component module | 0 | 178 | +178 |
| production total | 2,687 | 2,735 | +48 |
| `test_unified_uq.py` | 1,265 | 1,310 | +45 |
| `RegressionUQ.__init__` | 251 | 251 | 0 |

The production total grows by 48 lines because the new module has an explicit
responsibility docstring, the shared ordering primitive, imports/re-exports,
and compatibility handling for historical function module paths. The core
engine is 130 lines shorter. This is an ownership extraction rather than an
LOC-reduction exercise.

AST comparison confirmed that the alias constant and all nine moved functions
are structurally identical to their baseline definitions. The constructor AST
is also identical before and after; its signature, assignment order,
validation order, and 251-line body were untouched.

## API and compatibility evidence

The required pre-refactor snapshot was written before editing to:

```text
/tmp/unified_uq_api_pre.json
```

The post-refactor snapshot is:

```text
/tmp/unified_uq_api_post.json
```

Each snapshot records all 48 runtime top-level callable/class names, the 19
required signatures, `RegressionUQ.__init__`, and all 13 public method
signatures. It also records module-defined callable ownership. The files are
byte-identical:

```text
e87ca6036165736cebd0eaf63fc9f6ab1026ce1222b5b21627eebd4eccf31343  /tmp/unified_uq_api_pre.json
e87ca6036165736cebd0eaf63fc9f6ab1026ce1222b5b21627eebd4eccf31343  /tmp/unified_uq_api_post.json
```

The compatibility module-path handling is intentional: old function pickles
continue to resolve `unified_uq.<name>`, and new pickles retain that same public
path instead of exposing the private module. A fitted PCS model and a fitted
CLEAR model were each pickled/unpickled; both restored models returned
bitwise-identical predictions and identical selected gamma, beta, and lambda
values.

## Verification

### Test commands

Before editing, the focused baseline was established with:

```bash
python -m pytest -q test_unified_uq.py
# 47 passed, 258 subtests passed in 2.13s
```

After extraction, the focused compatibility/protocol run was:

```bash
python -m pytest -q \
  test_unified_uq.py \
  test_shared_component_layer.py \
  test_benchmark_protocol.py \
  tests/test_talent_oob_protocol.py \
  tests/test_talent_round2b_artifacts.py \
  tests/test_talent_round2b_adversarial.py \
  notes/unified-uq/scf_talent100_oob_v1/tests/test_bundle.py
# 151 passed, 291 subtests passed in 139.63s
```

After the final compatibility-module-path tightening, the focused engine suite
and final repository suite were rerun:

```bash
python -m pytest -q test_unified_uq.py
# 48 passed, 258 subtests passed in 2.14s

python -m pytest -q
# 201 passed, 291 subtests passed in 171.42s
```

The existing byte-exact canonical result test was also invoked directly:

```bash
python -m pytest -q \
  experiments/aligned-oob-17/tests/test_experiment_contracts.py::test_frozen_result_csvs_are_byte_exact_and_complete
# 1 passed in 0.36s
```

The final full suite includes the repository's canonical scientific hash and
six-policy bitwise reconstruction contracts, shared component identities,
exact-rank tests, legacy calibration modes, benchmark protocol tests, and
TALENT bundle/artifact validation.

### Static and differential checks

```bash
python -m compileall -q \
  unified_uq.py _unified_uq_components.py test_unified_uq.py

/root/.cache/uv/archive-v0/Qoqhbm6WzUx9_gPj/bin/ruff check \
  unified_uq.py _unified_uq_components.py test_unified_uq.py
# All checks passed!
```

The live files are untracked in the repository's pre-existing dirty worktree,
so a normal index-based `git diff` cannot represent their baseline. Scoped
no-index diffs against `/tmp/unified_uq.py.pre_refactor` and
`/tmp/test_unified_uq.py.pre_refactor` were reviewed line by line. A separate
trailing-whitespace scan passed. The final source hashes are:

```text
6a0eefb307dbdcbc9509de903d9ccc52090fe059f67f44c5efbef9831f3abec5  unified_uq.py
26055ce7a7da6627f6dc85c163f44f3c1c9863b93fb19ebff90da89768f4a8dd  _unified_uq_components.py
223709f4fee6c86c3f5a9952c7cfb754bc0a25da186bb2164fc3ac753a160c96  test_unified_uq.py
```

### Frozen provenance and result artifacts

The frozen source remains at the required baseline hash:

```text
480ea8eee14797fe3d3beb01e211033e4dda98c7be8ed32883287d3f9905c7a8  notes/unified-uq/scf_talent100_oob_v1/src/unified_uq.py
```

Before/final checksum manifests were compared for every file in the frozen SCF
tree (61 files). Both manifest hashes are:

```text
d91bd030d3417e00b0afd954d04c6a03ed24c077aaf89ff36d67344b1e96becb
```

Importing the frozen tests generated six `__pycache__` files under that tree.
Only those newly generated runtime files were removed after testing; the final
61-file manifest is byte-for-byte equal to the pre-run manifest.

All 501 checked-in CSV/JSON/NPZ files outside the frozen tree were hashed
before and after. The checksum-manifest hash is unchanged:

```text
0fd7f85a2160303509e8abc36806fdca2ffeae4aa7594bd27a972672566c5e4c
```

No scientific artifact was regenerated or rewritten.

## Rejected broader changes

- Splitting `RegressionUQ.__init__` was rejected for this round. Its preset
  branches encode exception ordering and conditional attribute creation; the
  component boundary offered a lower-risk improvement with direct tests.
- Moving all numerical/calibration helpers was rejected. That would relocate
  several hundred lines while obscuring the coupling among exact ranks,
  legacy NumPy-higher behavior, bounded binary search, candidate ordering, and
  fitted calibration state.
- Further consolidation of PCS/CLEAR calibration loops was rejected because
  tie ordering, mutation of active parameters, and serialization fields are
  scientific compatibility surfaces.
- Mixins, MRO changes, policy redesign, new grids, manifest changes, and runner
  changes were outside this bounded round.

## Remaining risks and environment limitation

- Direct execution now requires `_unified_uq_components.py` to be deployed
  beside `unified_uq.py`. This repository has no packaging/build system, and
  every exercised live consumer imports from the repository root, so the
  current execution paths are covered. A future packaging step must include
  the private module.
- The large constructor and calibration methods remain candidates for later,
  separately evidenced rounds. They were intentionally left unchanged here.
- No expensive scientific experiment was rerun; compatibility evidence comes
  from goldens, bitwise reconstruction, protocol/artifact validation, and
  before/final artifact hashes.
- The instructed `conda` command was unavailable: there is no `conda`
  executable or `pcsuq` environment in this workspace. Verification used the
  active Hermes Python 3.11.15 environment with NumPy 2.4.3, SciPy 1.16.3,
  scikit-learn 1.9.0, pandas 3.0.3, Matplotlib 3.11.0, pytest 9.1.1, and Ruff
  0.15.21. This limitation is environmental rather than a test failure.

The worktree was already broadly dirty/untracked before this round. Unrelated
user-owned changes were preserved. No commit or push was made.
