# Reorganization round 1 report

Date: 2026-07-14 (Asia/Shanghai)

## Outcome

The conservative move round completed without contacting SCF and without
rerunning a learner. Completed aligned-17, Table S2, CLEAR-history, and
width-ratio work now lives under the five-area `experiments/` layout. The
TALENT area contains only the immutable partial snapshot and completed
artifact analyses; active TALENT runner/SCF paths remain frozen.

Every repository move/copy was hashed immediately before and after the file
operation. The exact 418-entry ledger is
[`REORGANIZATION_ROUND1_HASHES.csv`](REORGANIZATION_ROUND1_HASHES.csv): 380
verified moves and 38 verified copies, totaling 54,766,490 bytes. All recorded
before/after pairs are equal. A final check also rehashed 303 compact artifacts
at their current destinations; all matched. Live runner/doc path edits were
made only after the content-preserving move checks.

## Exact move groups

- `aligned-oob-17/`: 115 checked moves (3 main runners, one historical pilot,
  17 completed SCF files, 5 aggregate files, 40 audit files, 22 compact pilot
  files, 2 split-additive scripts, 3 split-additive aggregate files, 14 method
  reports/contracts, one archive checksum, 4 tests, and 3 Computer
  feature-scope analysis files).
- `talent100-oob/`: 12 checked moves for the completed mechanism/ExtraTrees
  analysis and 38 checked copies (32 partial-analysis files plus 6
  accounting/approval/package provenance files). The source under
  `/root/talent-partial-analysis/` remains unchanged.
- `table-s2/`: 77 checked moves (5 canonical runners, 3 direct reports, 26
  final compact files, 9 historical reports, 22 exact diagnostics, 6 retained
  PCS+ negative-evidence files, and 6 Kin8nm analysis files).
- `clear-history/`: 159 checked moves (4 runners, 22 reports/TeX/PDF files, 34
  final compact results, 89 source-equivalence files, and 10 provenance
  manifests/sanity files).
- `width-ratios/`: moved content-preserving, then placed the test at area root
  and derived files under `snapshots/`. The 17 ledger operations include these
  internal checked moves. Four figures and three derived snapshots remain.
  Two duplicate input copies were removed only after exact identity checks.

Compatibility symlinks remain at
`notes/unified-uq/{oob_pilot_runner.py,frozen_lambda_grid.py}` because the
frozen TALENT runner and bundle builder bind those paths. They target the moved
aligned files and reproduce the executed hashes exactly:

- `oob_pilot_runner.py`:
  `9af6e39ada7f70879c42b6fe673116e7a8a602599361f254b05d2cf7a25e76fa`
- `frozen_lambda_grid.py`:
  `53ad66aa950d7e64f9647bfa978ed734b718f1a14d8a354612a96d29dfa193b4`

## Duplicate identity checks

- Width aligned input and canonical `combined_rows.csv`:
  `f617dbd02407f8f5c59c2a49cdf7b74c4b04e88183f835ffa1fce26593b48382`.
- Width TALENT input and copied `all_main_rows.csv`:
  `43b2bb645af4b3696facdc7df2e63dc31c11e089226ef8cadd46343267386aa2`.
- Root/audit SCF accounting snapshots:
  `5053b3b349da23e12fa518046d00d721be9f370931c2289c838202f48f8f1237`.
  This last duplicate was retained in this conservative round.

## External completed aligned artifacts

The exact 521-file ledger, including source, destination, byte count, source
hash, and verified destination hash, is
[`EXTERNAL_ARTIFACTS.csv`](EXTERNAL_ARTIFACTS.csv). Each source was removed
only after destination verification.

| Family | Files | Bytes | Destination |
|---|---:|---:|---|
| Pilot NPZ arrays | 8 | 127,940,957 | `/root/pcsuq-artifacts/aligned-oob-17/pilots/` |
| Extracted job files | 340 | 142,826,053 | `/root/pcsuq-artifacts/aligned-oob-17/extracted-e23e007a/jobs/` |
| Extracted state files | 170 | 24,400 | `/root/pcsuq-artifacts/aligned-oob-17/extracted-e23e007a/state/` |
| Completed aligned tarballs | 3 | 154,218,241 | `/root/pcsuq-artifacts/archives/` |
| **Total** | **521** | **425,009,651** | |

No TALENT artifact was externalized. In particular,
`notes/unified-uq/talent100/bundles/scf_talent100_oob_v1.tar.gz` remains in its
frozen location.

## Scientific artifact checks

- Aligned aggregate: 17 datasets, seeds 777--786, six methods, 1,020 rows,
  1,020 unique `(dataset, seed, method)` keys, and blank zero-failure inventory.
- Split additive: 17 datasets, 10 seeds, 170 rows, and 170 unique
  `(dataset, seed)` keys.
- TALENT partial snapshot: 6,594 main rows plus 588 sensitivity rows = 7,182
  metric rows; 1,026 unique protocol/dataset/seed jobs; 99 represented
  datasets; one code-bundle hash; two scientific-protocol hashes; `B_ep=1000`,
  `B_al=100`; no smoke rows. The `partial-2026-07-13`, `942/1000` main, and
  `84/100` sensitivity labels remain unchanged in copied reports/provenance.
- Mechanism rerun: 97 datasets and 922 paired jobs; the regenerated CSVs were
  byte-identical. CLEAR+ counts remained 636 exact ties, 286 positive-beta
  jobs, and 44 beta-active datasets.
- ExtraTrees rerun: 80 selected jobs across 20 datasets; the deletion
  sensitivity retained 77 datasets. Outputs were byte-identical.
- Computer sensitivity rerun: 14 output rows; all-17 and exclude-Computer
  variants retained 17 and 16 datasets. Output was byte-identical.
- Width plots: both derived CSVs matched the pre-move snapshots numerically at
  absolute tolerance `1e-14`. Counts were 17 aligned and 97 TALENT datasets,
  six plotted methods, PCS-UQ bars exactly one, and identical dataset point
  ratios in both panes. Four PNG/PDF files rendered successfully from canonical
  moved inputs in a temporary verification directory; the preserved published
  figures were not overwritten.

## Code and path checks

- Relocated `.venv-pcsuq-oob` to `/root/.venvs/pcsuq-oob` and left the required
  repo-root symlink. Its Python starts and imports NumPy, pandas, and
  scikit-learn.
- Compiled 27 Python files across the moved experiment areas, plus the two
  updated root TALENT path tests. All moved shell scripts passed `bash -n`.
- Focused local-only suite: 20 passed (13 width contracts, 5 aligned SCF
  path/protocol checks, and 2 TALENT/aligned path and frozen-identity checks).
- Canonical executable/current-doc search found no stale completed-work
  `notes/pcsuq-plus`, `notes/clear-plus`, moved aligned, or former analysis
  paths. Historical reports/manifests and frozen TALENT paths were exempt.
- `SESSION_INVENTORY.csv` parsed with all 85 rows, required columns,
  nonnegative sizes/counts, valid decisions, and no missing kind/decision/reason.
- `ruff` and `conda` were unavailable on `PATH`; ruff was therefore not run.
  The relocated venv lacks pytest, so the already-installed system pytest was
  used for the focused suite.

## Removed and deliberately retained

Removed only regenerable caches and operational logs: nonfrozen
`__pycache__`/pytest/ruff caches, `.hermes`, `notes/logs`, `experiments/_logs`,
split-additive logs, CLEAR log directories and 16 stdout/stderr files, LaTeX
build cache, and transient PCS handoff/supervisor state.

Deliberately retained for later review:

- 85 split-additive per-job files and 426 Table S2 per-job fragments;
- all 35 generated CLEAR model files;
- early scientific result families and nonselected old runners;
- the duplicate root SCF accounting snapshot;
- all frozen TALENT code, SCF source/manifests/caches, external raw results,
  external bundle, and external analysis scripts.

## Frozen paths and blockers

The following were not moved, renamed, edited, deleted, queried remotely, or
used to contact SCF:

- `notes/unified-uq/scf_talent100_oob_v1/`
- `notes/unified-uq/talent100/`
- `/root/talent-partial-analysis/results/`
- `/root/talent-partial-analysis/bundle/`
- `/root/talent-partial-analysis/*.py`

Root TALENT tests remain at root because they continue to bind frozen TALENT
paths; only their completed aligned artifact reads were updated. No scientific
or hash discrepancy remains. The only unavailable verification tool was ruff,
as noted above.
