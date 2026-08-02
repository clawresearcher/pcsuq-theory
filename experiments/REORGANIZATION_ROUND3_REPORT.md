# Reorganization round 3 report

Date: 2026-07-14 (Asia/Shanghai)

## Outcome

The final conservative cleanup completed without contacting SCF, fitting a
learner, editing root method code, or touching the external TALENT result,
bundle, or analysis-script paths. `notes/pcsuq-plus` and `notes/clear-plus`
are gone. `notes/` now contains only the two frozen active TALENT directories
and the two required compatibility symlinks under `notes/unified-uq/`.

Compact historical evidence was placed in the existing aligned-OOB, Table-S2,
and CLEAR-history areas. Reproducible bulky artifacts were copied to
`/root/pcsuq-artifacts/`, hashed while source and destination both existed,
and removed from `notes/` only after equality checks. No new framework,
registry, package, or replacement wrapper was created.

## Inventory and decisions

[`ROUND3_NOTES_INVENTORY.csv`](ROUND3_NOTES_INVENTORY.csv) records every 691
pre-cleanup regular file or symlink under `notes/pcsuq-plus` and
`notes/clear-plus`, totaling 128,053,860 bytes. Each row has source, bytes,
SHA-256, kind, current consumer/reference, decision, and destination/basis.
Its SHA-256 is
`524ca745fd7d2762164624a4e31551313c56c4dc2d13baf688d2897ff4224cfc`.

| Decision | Entries | Bytes |
|---|---:|---:|
| `move_compact` | 111 | 914,364 |
| `externalize_bulk` | 578 | 127,134,908 |
| `delete_duplicate` | 1 | 375 |
| `delete_log_cache` | 1 | 4,213 |

Every inventory source is now absent. Every compact/external destination was
rehashed against the recorded source hash. There are no retained paths under
either cleaned notes directory and therefore no retained-path exception to
justify.

## Compact repository moves

- Table S2: 6 retired scripts (120,250 bytes) moved to
  `table-s2/archive/retired-runners/`; 36 compact early results (380,104
  bytes) moved to `table-s2/archive/early-results/`.
- CLEAR history: 6 retired scripts (72,842 bytes) moved to
  `clear-history/archive/retired-runners/`; 63 compact early results (341,168
  bytes) moved to `clear-history/archive/early-results/`.
- Aligned OOB: five one-off comparison/accounting scripts (28,710 bytes)
  moved from permitted root-level `notes/unified-uq` locations to
  `aligned-oob-17/archive/analysis-scripts/`.

The archived sources were not simplified or given wrappers. Their historical
paths and output names remain unchanged. During the aligned script move, an
incorrect expected hash for `merge_sacct.py` stopped the first attempt before
source removal. Its observed source hash
`a2808b4ebb16caf8ddd5c7684ded6b705cade13751b22b5b556245c538e87616`
was then verified at both ends before the source was removed.

## External artifacts

The new ledger is
[`EXTERNAL_ARTIFACTS_ROUND3.csv`](EXTERNAL_ARTIFACTS_ROUND3.csv). It has the
requested columns and 578 verified rows; all statuses are
`externalized-verified-source-removed`, and its SHA-256 is
`4b7de4f56f9cf2130d0e990fda40c3f55c10dabe5494cc462c25c8667b4fa1f7`.
The round-1 historical ledger was not modified.

| Area | Entries | Bytes | External destination |
|---|---:|---:|---|
| Aligned OOB | 85 | 1,895,829 | `/root/pcsuq-artifacts/aligned-oob-17/split-conformal-alt-75-25/jobs/` |
| Table S2 | 434 | 2,325,281 | `/root/pcsuq-artifacts/table-s2/{b1000-jobs,early-results}/` |
| CLEAR history | 59 | 122,913,798 | `/root/pcsuq-artifacts/clear-history/{generated-models,early-results}/` |
| **Total** | **578** | **127,134,908** | |

This comprises 511 retained per-job fragments (2,329,237 bytes), 22 early
row-level result files (3,789,839 bytes), 35 generated model/cache pickles
(121,015,477 bytes), and ten preserved data symlinks (355 bytes). The reusable
round-24 family accounts for five entries and 34,461,354 bytes at
`clear-history/generated-models/official_pcs_generation_round24_small_nboot100_s0to4/`.

## Checked deletions and caches

- Deleted `base_aligned_smoke_smoke.json` only after matching the canonical
  CLEAR source-equivalence copy at SHA-256
  `9fe719e8d8fd6142865ce9dbff7d13657a6dde24e13fa03872da61bea43eded3`.
- Deleted the Table-S2 Codex retry supervisor after validating the compact
  aggregate and all 426 fragments.
- Deleted the duplicate root SCF accounting snapshot only after matching the
  canonical aligned audit copy at SHA-256
  `5053b3b349da23e12fa518046d00d721be9f370931c2289c838202f48f8f1237`.
- Removed repo-local pytest, ruff, and bytecode caches plus empty directories.
  No stdout/stderr or Codex log was retained in the cleaned areas.

## Scientific artifact validation

- Aligned OOB: 1,020 rows, 17 datasets, seeds 777--786, six methods, 1,020
  unique `(dataset, seed, method)` keys, and zero failures.
- Primary 50/50 split conformal: 170 rows, 17 datasets, ten seeds, unique
  `(dataset, seed)` keys, all statuses `ok`, even train/calibration allocations,
  and summary recomputed to absolute tolerance `1e-14`.
- Alternate 75/25 split conformal: reconstructed 170 rows from 17 retained raw
  job files and matched the canonical raw, summary, and complete status.
- Table S2 B=1000: 426 fragments form 142 triplets. The compact raw has 142
  unique jobs over 15 datasets: 134 `ok`, eight documented failures, and ten
  fully complete datasets. The saved 15-row summary was recomputed from the
  fragments. All compact final CSV/JSON files parse; the three 17-row joins and
  the 142/15-row raw/summary outputs retain their expected sizes.
- TALENT partial snapshot: 6,594 main plus 588 sensitivity rows = 7,182 metric
  rows, 1,026 jobs, 99 main datasets, 84 sensitivity datasets, seven methods,
  `B_ep=1000`, `B_al=100`, and no smoke rows. All 38 partial-snapshot files
  match their round-1 ledger hashes.

## Frozen and compatibility verification

Only local read-only hashing was used; no remote inspection or SCF operation
occurred. Frozen active TALENT counts and byte totals match the round-1
inventory baseline:

- `notes/unified-uq/talent100/`: 61 regular files, 41,061,766 bytes; current
  tree digest
  `05321ee9ce04419303bcd0d43bac095f14685dd83d9bbf05eac59f859172be58`.
- `notes/unified-uq/scf_talent100_oob_v1/`: 74 regular files, 35,630,083 bytes;
  current tree digest
  `e0ee365604b1c88ca664b1c4faa6d3f34f3472fa8aa10eeb5e5a1ca3c96f83b1`.

Of all 50 round-1 TALENT-area destinations, 49 retain their move-time hashes.
The sole exception is the mechanism `README.md`, which round 1 itself updated
after its move ledger was written; it was not changed in round 3. The immutable
38-file partial snapshot is exact.

The compatibility symlinks retain their target text and target-content hashes:

- `oob_pilot_runner.py`:
  `9af6e39ada7f70879c42b6fe673116e7a8a602599361f254b05d2cf7a25e76fa`.
- `frozen_lambda_grid.py`:
  `53ad66aa950d7e64f9647bfa978ed734b718f1a14d8a354612a96d29dfa193b4`.

## Current paths and checks

Current READMEs now point to the external job/model/cache families and the new
ledger. The alternate-split runner defaults to its external artifact root, and
the Table-S2 resumable runner and summarizer read the external B=1000 job
directory. Historical reports, archived scripts, and preserved executed result
fields were not rewritten.

- Current executable/README search found no reference or import of removed
  `notes/pcsuq-plus`, `notes/clear-plus`, old split-job, or repo-local Table-S2
  job paths. `git diff --check` passed.
- Compiled 28 current experiment Python files with bytecode directed to `/tmp`.
  Parsed 11 current shell/Slurm files with `bash -n`.
- Focused local-only round-1/round-2 suite: 25 passed in 12.03 seconds (five
  width-ratio tests, ten aligned SCF/layout tests, nine TALENT artifact tests,
  and the historical Computer feature-scope test).
- The experiment venv lacks pytest, so the installed system pytest was used,
  as in round 1. Ruff remains unavailable on `PATH`.

## Before and after

Counts include regular files and symlinks; bytes sum their payload/lstat sizes
and exclude directory entries.

| Path | Before bytes | Before files | After bytes | After files |
|---|---:|---:|---:|---:|
| `notes/pcsuq-plus` | 4,725,677 | 562 | 0 | 0 |
| `notes/clear-plus` | 123,328,183 | 129 | 0 | 0 |
| `notes/unified-uq` | 76,738,651 | 143 | 76,691,955 | 137 |
| `experiments` | 40,160,913 | 438 | 41,542,558 | 556 |
| `/root/pcsuq-artifacts` | 425,009,651 | 521 | 552,144,559 | 1,099 |

## Blockers

None. No path remains under either cleaned notes directory, every external
destination exists with its ledger hash, and no requested verification remains
outstanding.
