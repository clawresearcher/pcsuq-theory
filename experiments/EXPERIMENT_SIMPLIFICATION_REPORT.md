# Experiment simplification report

Date: 2026-07-14

## Outcome

The experiment surface was reduced from 53 Python/shell files and 18,071 LOC
to 17 files and 3,243 LOC, excluding result/data/venv/binary paths in both
counts. That is a net removal of 36 files (67.9%) and 14,828 LOC (82.1%).
The restored aligned SCF surface is four short shell scripts (313 LOC total);
no executable `retired-runners` or duplicate-pilot directory remains.

| area | retained runnable surface |
|---|---|
| aligned OOB | `aligned-oob-17/oob_pilot_runner.py` (863 lines), `collect.py` (106 lines), and four minimal `scf/*.sh` scripts (304 lines) |
| split conformal | `aligned-oob-17/split-conformal/run.py` (153 lines), with `--inner-train-fraction 0.5\|0.75` |
| Table S2 | `reproduce_pcs_oob_table_s2.py` (197 lines) and `summarize_b1000_results.py` (187 lines) |
| CLEAR history | no Python, shell, or Slurm executable; reports/results only |
| TALENT and width ratios | unchanged active/read-only analysis surface |

The historical aligned filename is the one deliberate naming compromise. The
top-level TALENT runner imports those learner helpers through the existing
`notes/unified-uq/oob_pilot_runner.py` symlink. Keeping the filename avoids a
compatibility wrapper and leaves one actual aligned command.

## Deleted code

Forty-five legacy Python/shell files were deleted during the refactor. Four
minimal aligned SCF scripts have now been restored, while the other
consolidations remain:

- Aligned OOB: `oob_benchmark_runner.py`, `pilots/pilot_runner.py`, all five
  `archive/analysis-scripts/*.py` files, the ten-file SCF management framework,
  the stale `results/audit/collect_scf_sacct.sh`, all four old experiment test
  files, and the three duplicated split-conformal runner/aggregator files.
- CLEAR history: the four root benchmark/equivalence harnesses and all six
  `archive/retired-runners` Python/shell files.
- Table S2: all six `archive/retired-runners` files, the Kin8nm one-off probe,
  the resumable subprocess orchestrator, and the compare/export one-offs.

The old aligned SCF requirements, task tables, staging manifest, retry,
accounting, packaging, and two `.sbatch` files remain deleted. They were
replaced by one concise README and four scripts for submission, task
execution, file-level status, and collection. Historical reports and result
artifacts remain; executable code was not moved to another archive.

## Retained and rewritten code

- The sole aligned runner preserves the uncapped sklearn-seeded outer 80/20
  split, selection-only 75/25 pool split, frozen center/aleatoric learner
  order, RNG substreams, B_ep/B_al controls, shared OOB components, and six
  paired policies. It defaults to all ordered `X.csv` features; the historical
  Computer top-five ablation remains explicit only.
- Compact aligned NPZs retain test responses/IDs, reduced pool/test
  epistemic and aleatoric components, OOB counts, policy parameters, and all
  six intervals. Resume validation reconstructs every interval bitwise. Full
  bootstrap matrices, fitted-model retention, and platform/package dumps were
  removed; validated compact `OobBenchmarkManifest` identity remains.
- `collect.py` accepts only complete, paired six-method job CSVs and creates
  the combined CSV, dataset/method summary, completeness CSV, and problems
  CSV. It has no scheduler or archive logic.
- `scf/submit.sh` submits exactly three dataset-major arrays with persisted job
  IDs and a prior-active-job guard. `run_task.sh` imports dataset order from
  the canonical runner and hard-codes the production B=1000/100, full-feature,
  resume-enabled protocol. `status.sh` reports scheduler state when available
  and labels row-CSV/failure-marker counts as file existence only.
  `collect.sh` is a strict-by-default wrapper around the canonical collector.
- Split conformal is one fixed-XGBoost runner for both allocation fractions.
- Table S2 retains only an original-`PCS_OOB` reproduction runner and the
  existing compact-artifact summarizer. Local implementation diagnostics and
  subprocess supervision were removed.
- The four former aligned test files (1,456 LOC) were replaced by one focused
  golden/scientific-contract file. Its seven tests lock protected CSV hashes,
  pairing, split roles, feature scope, bitwise compact reconstruction, a tiny
  full six-policy job, 1,020-row collection, and the minimal SCF dry-run
  contracts.

## Test audit and proportional simplification

- The 500 sample sizes by eight alpha forms exact-rank sweep contributed 4,000
  subtests while repeatedly checking the same arithmetic. It is now a 29 by 8
  boundary matrix (232 subtests) covering tiny samples, rank-attainability
  boundaries, neighborhoods of 10/50/100, and large samples through 500. It
  retains string, float, and `Decimal` alpha inputs and the independent
  Decimal-backed expected calculation.
- Two TALENT exact-rank tests were merged. The normal-rank arithmetic already
  covered by the root matrix and empirical-additive runner test was removed;
  the public `exact_conformal_order` boundary used by TALENT and the
  unattainable calibration metadata serialized by the TALENT runner remain.
- The frozen-lambda test was retained after tracing it. The real artifact
  validator checks the live 411-point scientific configuration, but it
  intentionally substitutes the recorded code-bundle identity; the separate
  test uniquely checks grid immutability and live code-bundle inclusion.
- No other tests were removed. Manifest/row validation, paired reductions,
  compact reconstruction, frozen artifacts and hashes, compatibility imports,
  feature scope, dataset adaptation, formulas, and scheduler contracts remain
  independently visible.

## Protected scientific artifacts

A 94-entry SHA-256 inventory was captured before editing. At Codex completion
all 94 entries were byte-identical. Independent review then intentionally
updated one stale split-snapshot README that pointed to a deleted runner; the
remaining 93 entries are unchanged. Every scientific CSV, JSON, and NPZ is
byte-identical. The inventory covers the canonical aligned CSV, both split
data snapshots, every Table-S2 `results/final` file, every frozen TALENT
snapshot file, all ten external Insurance NPZ/audit pairs, and the Insurance
response CSV.

Key byte-identical golden files:

| artifact | rows | SHA-256 |
|---|---:|---|
| aligned `combined_rows.csv` | 1,020 | `f617dbd02407f8f5c59c2a49cdf7b74c4b04e88183f835ffa1fce26593b48382` |
| split conformal 50/50 `raw.csv` | 170 | `09d037ddfd0a054870f629c5432276ef81a06943aa6e9f6b63154a2f61dcc97b` |
| split conformal 75/25 `raw.csv` | 170 | `5bb4e749a81b56db42d08409ecf3216d3ee07765333819990278b8cd86000b2e` |
| Table-S2 all-17 B=1000 compact CSV | 170 | `805a686845b05c21fb29a944ee68cbcfb0dff6b1615b960280132f53ed89921b` |

The aligned golden remains 17 datasets × 10 seeds × 6 methods, with one test
row hash and equal expected/evaluated counts per dataset-seed. The historical
five-feature Computer caveat remains attached to that frozen result.

## Insurance/CLEAR artifact diagnosis

`aligned-oob-17/analyses/insurance-clear/analyze.py` fits no models. It
reconstructs the sklearn outer split from the original response CSV, checks
the stored test IDs, permits at most `2e-12` response round-trip error, and
reconstructs both stored CLEAR and PCS intervals with maximum absolute
difference exactly zero. It writes the 20-row
`insurance_clear_metrics.csv`.

Ten-seed means independently reproduced from frozen stored parameters:

| method | coverage | mean width | two-sided pinball | interval score |
|---|---:|---:|---:|---:|
| CLEAR | 0.9067164 | 14,464.0061 | 537.9219 | 21,516.8772 |
| PCS | 0.9123134 | 9,773.9546 | 564.2653 | 22,570.6133 |

CLEAR/PCS mean width is 1.47985, while CLEAR held-out pinball/score is 4.67%
better. Calibration pinball is 546.1659 versus 587.3280 at the exact PCS
endpoint; CLEAR wins all ten calibration comparisons and 8/10 held-out
comparisons. Mean CLEAR lambda/gamma is 1.541895/0.855057 and 55.7% of its
effective width is aleatoric. CLEAR versus PCS mean left/right radii are
4,278.8/10,185.2 versus 4,126.7/5,647.3; lower/upper tail pinball is
201.0/874.9 versus 177.1/951.5. Response skew is 1.516. ExpectileGAM is
selected nine times and QXGB once.

The verdict is an objective mismatch, not a failed lambda search. CLEAR uses
`gamma * (aleatoric + lambda * epistemic)` on each side. Because gamma is
unfloored, lambda tending to infinity suppresses the rescaled aleatoric term
and approaches PCS. The finite grid ends at 100, but adding the exact PCS
endpoint would not change any Insurance calibration selection under the
pinball objective. Pinball/interval score rewards the much wider upper tail;
it does not minimize mean width or guarantee held-out dominance. A mean-width
headline needs width minimization or a loss-tolerance/Pareto rule.

The gain is concentrated in the highest response quartile. Forming quartiles
within each seed and macro-averaging metrics over seeds gives CLEAR/PCS pinball
ratios 1.600, 1.501, 1.108, and 0.719 from the lowest to highest quartile.
Thus CLEAR loses in the first three quartiles but improves the top quartile by
28%, where coverage rises from 0.742 to 0.796. It is not merely a smoker-group
effect: CLEAR improves pinball among non-smokers but worsens it among smokers.

Current source replay with the exact serialized 411-point `LAMBDA_GRID`
recovers the stored lambda/gamma choices and test intervals to `7.28e-12`;
stored parameters reconstruct bitwise. The initially reported ~311-unit drift
was caused by replaying the unrelated 4,011-point default grid and was not
source drift.

## Independent review corrections

- Delayed independent review found that Codex had also removed validated
  `OobBenchmarkManifest` binding and the two timing columns from new aligned
  jobs. A compact manifest constructor is now passed into bundle fitting, its
  hashes are retained in NPZ/audit artifacts, timing/schema checks are restored,
  resume validation checks scientific claims, and the collector rejects mixed
  schemas. The meaningless required `--uncapped` no-op was removed; uncapped is
  now the only manifest-validated protocol.
- The same review caught a prose constant error: with this report's halved
  two-sided pinball, interval score is `(4/alpha) * pinball`, not `2/alpha`.
  The endpoint prose now also states that the epistemic-only limit is
  recalibrated; on Insurance every PCS gamma exceeds its floor, so the limit
  equals the stored PCS intervals.
- A first dead-code pass removed aligned helper metadata that looked unused.
  The full suite correctly failed 73 tests because frozen TALENT imports that
  compatibility surface through the live symlink. The exact `_jsonable`,
  `_model_config`, screening-record, and shared-aleatoric contracts were
  restored from the staged TALENT source, while retaining one generalized
  screening implementation. Aligned 6/6 and focused TALENT 19/19 contracts
  then passed. After restoring the delayed-review manifest/schema contracts,
  the canonical runner is 863 lines.
- Deleted a stale SCF accounting script hidden under `results/audit/`. The
  only aligned scheduler surface now is the four-script minimal `scf/`
  directory; the old management framework remains absent.
- Final independent review caught a blocking output-layout mistake before any
  submission: the runner itself appends `jobs/`, so passing
  `$RESULTS_ROOT/jobs` would have written to `jobs/jobs/`. `run_task.sh` now
  passes `$RESULTS_ROOT`, and the SCF contract test asserts the canonical
  `job_paths()` destination consumed by `collect.sh`.
- Repaired the 50/50 snapshot README's link to the unified split runner. This
  is the sole non-byte-identical item in the 94-entry inventory; all scientific
  data artifacts remain unchanged.

## Verification

Commands and results for the restored SCF/test-simplification change:

- `bash -n experiments/aligned-oob-17/scf/*.sh`: passed.
- Local dry runs with the existing PCS data root and a temporary results root:
  task 0 mapped to `data_naval_propulsion`/777, task 169 mapped to
  `data_protein_structure`/786, and submission printed exactly three arrays
  without creating output.
- Focused aligned/root/TALENT contract suite: `32 passed, 251 subtests passed
  in 35.74s`.
- The two SCF tests pass in `7.86s`; the task-mapping test was reduced from 14
  redundant runner imports to four representative mappings plus exact 170-ID
  array coverage.
- The frozen TALENT inventory is now loaded and source-validated once per test
  process rather than once per corruption case. All 54 real-artifact corruption
  checks still pass (`68.72s` for that file).
- Final repository suite: `200 passed, 291 subtests passed in 177.25s`, versus
  `199 passed, 4059 subtests passed in 354.04s` before this bounded change.
  Most of the runtime gain comes from removing repeated inventory rehashing;
  the exact 100-dataset x 10-seed aggregation gate remains the largest test at
  `60.82s` because it exercises the real completion path.
- Ruff on all changed Python files: passed.
- `python -m py_compile` on all changed Python tests: passed.
- `git diff --check`: passed.
- The six canonical scientific hashes still pass. The broader protected
  inventory remains 93/94 byte-identical, with only the previously documented
  split-snapshot README change. No scientific CSV, JSON, or NPZ was written.

## Limitations and boundaries honored

No full benchmark or expensive learner job was run. No SCF/Slurm command was
contacted or submitted. Frozen result CSV/NPZ/JSON contents, external
artifacts, `/root/pcsuq-artifacts/`, the frozen
`notes/unified-uq/scf_talent100_oob_v1/` tree, root scientific method files,
and unrelated worktree changes were not modified by this change. No commit or
push was made. Conda was unavailable in this execution environment, so focused
verification used the active Python environment with the required
dependencies.
