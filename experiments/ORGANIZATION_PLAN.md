# PCS-UQ/CLEAR/TALENT organization plan

This is a read-only audit plan. No existing file was moved, edited, deleted, queried remotely, or resubmitted. The only files created in this round are this plan and `SESSION_INVENTORY.csv`; no tests or benchmarks were run.

## Decision

Keep the five shared method/data-contract modules at repository root. Put experiment runners, compact evidence, reports, and SCF operations under five scientifically named directories. Remove round-number executable clutter, generated models, caches, transcripts, duplicate source snapshots, and in-repo archives. Large job arrays get one checksum-addressed copy outside the repository, never Git.

The measured concentration is decisive:

- `.venv-pcsuq-oob`: 8,703 files, 1,071,751,996 bytes.
- `notes/logs`: 62 files, 173,916,497 bytes.
- `notes/{pcsuq-plus,clear-plus,unified-uq}`: 1,830 files, 665,795,290 bytes.
- `/root/talent-partial-analysis`: 4,180 files, 702,457,356 bytes; 648,889,181 bytes are production job payloads alone.
- A conservative, non-overlapping first cleanup removes or relocates at least 10,032 repository files and 1,849,550,416 bytes (1.723 GiB). This excludes several smaller iterative-result deletions, so it is a floor.

The scientific payload is small by comparison: aligned-17 aggregate plus audit is about 1.14 MB; Table S2 top-level artifacts are 234,504 bytes; width plot values/manifest/figures are about 1.04 MB; the partial TALENT analysis is 18.82 MB. The 33.69 MB TALENT production inventory is intentionally retained once.

## Final tree

```text
experiments/
  ORGANIZATION_PLAN.md
  SESSION_INVENTORY.csv
  aligned-oob-17/
    README.md
    oob_benchmark_runner.py
    oob_pilot_runner.py
    frozen_lambda_grid.py
    pilots/pilot_runner.py
    split-additive/{run.sh,aggregate.py}
    scf/                       # scripts/manifests only; no checked-in staged src
    tests/
    reports/method-development/
    results/{aggregate,audit,pilots,split-additive,provenance}/
  talent100-oob/
    README.md
    talent_oob_benchmark_runner.py
    inventory_talent.py
    validate_overlap.py
    inventory/{inventory_schema.json,production.csv,production.json}
    scf/                       # operations, task manifests, slurm, bundle test
    tests/
    reports/
    analyze_partial.py
    verify_snapshot.py
    results/{low-b-smoke,partial-2026-07-13,provenance}/
  table-s2/
    README.md
    reproduce_pcs_oob_table_s2.py
    run_b1000_table_s2_resumable.py
    summarize_b1000_results.py
    export_table_s2_targets.py
    compare_clear_protocol_to_table_s2.py
    reports/history/
    results/{final,exact-diagnostics,pcs-plus-negative}/
  clear-history/
    README.md
    clear_plus_benchmark.py
    local_official_components_harness.py
    official_equivalence_harness.py
    official_pcs_external_benchmark.py
    reports/
    results/{final,source-equivalence,provenance}/
  width-ratios/
    README.md
    plot_width_ratios.py
    test_plot_width_ratios.py
    snapshots/
    figures/
```

Do not create a package hierarchy, configuration framework, artifact registry, or round-number directories. The root modules `unified_uq.py`, `component_bundle.py`, `benchmark_protocol.py`, `talent_dataset_adapter.py`, and `talent_inventory_contract.py` remain where they are. Existing unrelated tracked theory/simulation files remain where they are.

## Exact move map

| Current | Destination | Notes |
|---|---|---|
| `notes/unified-uq/{oob_benchmark_runner.py,oob_pilot_runner.py,frozen_lambda_grid.py}` | `experiments/aligned-oob-17/` | Preserve filenames to minimize imports. |
| `notes/unified-uq/pilot_runner.py` | `experiments/aligned-oob-17/pilots/` | Historical split pilot, not main runner. |
| `notes/unified-uq/scf_oob_all17_v1/` excluding caches | `experiments/aligned-oob-17/scf/` | Move only after the collection freeze below. |
| `notes/unified-uq/results_for_hermes_extracted_e23e007a/aggregate/` | `experiments/aligned-oob-17/results/aggregate/` | Canonical six-method 17x10 rows. |
| `notes/unified-uq/results_for_hermes_analysis_e23e007a/` excluding `merge_sacct.py` | `experiments/aligned-oob-17/results/audit/` | Retain the Computer five-feature caveat verbatim. |
| `notes/unified-uq/pilot_*` excluding NPZ arrays | `experiments/aligned-oob-17/results/pilots/` | Compact rows/audits/summaries only. |
| `notes/pcsuq-plus/{run_split_additive_xgb_all17_parallel.sh,aggregate_split_additive_xgb.py}` | `experiments/aligned-oob-17/split-additive/{run.sh,aggregate.py}` | Keep fixed-XGBoost arm reproducible. |
| `notes/pcsuq-plus/split_additive_xgb_17_seed777_786/` three aggregate files | `experiments/aligned-oob-17/results/split-additive/` | Drop `jobs/` and `logs/` after checks. |
| `notes/unified-uq` method/protocol reports and `method-contract.yaml` | `experiments/aligned-oob-17/reports/method-development/` | Historical paths inside reports remain verbatim provenance. |
| `notes/unified-uq/talent100/{talent_oob_benchmark_runner.py,inventory_talent.py,validate_overlap.py}` | `experiments/talent100-oob/` | Active scientific TALENT workflow. |
| `notes/unified-uq/talent100/inventory_schema.json` and production inventory CSV/JSON | `experiments/talent100-oob/inventory/` | Rename inventory pair to `production.*`; retain content hashes. |
| `notes/unified-uq/scf_talent100_oob_v1/` operations, Slurm, test, and nonduplicate manifests | `experiments/talent100-oob/scf/` | No `src/` snapshot in Git after active run is frozen. |
| `notes/unified-uq/talent100/round3_scientific_low_b_smokes/` | `experiments/talent100-oob/results/low-b-smoke/` | Existing artifact-test fixture. |
| `notes/unified-uq/talent100/*.md` and overlap JSON | `experiments/talent100-oob/reports/` | Preserve failures and protocol decisions. |
| `/root/talent-partial-analysis/analysis/` | `experiments/talent100-oob/results/partial-2026-07-13/` | Immutable partial snapshot: 942/1000 main, 84/100 sensitivity. |
| external accounting/approval/package metadata | `experiments/talent100-oob/results/partial-2026-07-13/provenance/` | Records that snapshot is partial and production-approved. |
| five canonical `table_s2_reproduction/*.py` files | `experiments/table-s2/` | No new abstraction layer. |
| Table S2 top-level CSV/JSON and retained reports | `experiments/table-s2/results/final/` and `reports/` | Final B=1000 rows, targets, comparisons, diagnostics. |
| retained PCS discrepancy reports/results | `experiments/table-s2/reports/history/` and named results subdirectories | Preserve negative findings. |
| four canonical `notes/clear-plus` benchmark/equivalence Python files | `experiments/clear-history/` | Historical executable source evidence. |
| all 20 CLEAR markdown reports and TeX/PDF synthesis | `experiments/clear-history/reports/` | Reports are cheap; build byproducts are not. |
| final round21-24 and compact source-equivalence artifacts | `experiments/clear-history/results/` | No generated model pickles. |
| `notes/unified-uq/benchmark_width_plots/` retained code/docs/values/figures | `experiments/width-ratios/` | Raw input snapshots are deleted because canonical copies exist. |

Large external moves, never Git:

- aligned pilot NPZs (127,940,957 bytes) to `/root/pcsuq-artifacts/aligned-oob-17/pilots/`;
- aligned extracted jobs/state (142,850,453 bytes) to `/root/pcsuq-artifacts/aligned-oob-17/extracted-e23e007a/`;
- four tarballs (157,695,259 bytes) to `/root/pcsuq-artifacts/archives/`, with their small checksums retained in the repo;
- partial/final TALENT job payloads under `/root/pcsuq-artifacts/talent100/<snapshot>/` only after the active-run freeze. They are already outside the repo and must not be imported into it.

## Delete list

Delete only after the corresponding compact artifact/hash checks pass:

- `.venv-pcsuq-oob`, every `__pycache__`, `.pytest_cache`, `.ruff_cache`, and empty smoke directory;
- `notes/logs`, `.hermes`, supervisor states/prompts, raw stdout/stderr, LaTeX `.aux/.log/.out`;
- 426 Table S2 job fragments and 102 split-additive job/log files after aggregate completeness checks;
- 35 generated CLEAR model files (121,015,477 bytes) and 85 generation/runner logs;
- early CLEAR base/debug/pilot/medium/timing result families after reports are retained;
- superseded PCS synthetic/split/real-data runners and their nonfinal result iterations;
- the three `_compare_analysis*.py` scripts, `audit_csv_crosscheck.py`, and `merge_sacct.py`;
- eight pilot NPZs from the repo after external checksum copy;
- duplicate plot inputs: `benchmark17_oob_rows.csv` is SHA-identical to aligned `combined_rows.csv`; `talent_main_rows.csv` is SHA-identical to external `all_main_rows.csv`;
- duplicate root `scf_sacct_raw.psv.gz` (SHA-identical audit copy retained);
- SCF staged `src/` and its bytecode only after active TALENT collection is complete and an immutable executed bundle archive exists;
- duplicate SCF/external inventory pairs: all three CSV copies share SHA-256 `8fc7761f…`; all three JSON copies share `9d5acecf…`;
- round2/round2b TALENT smokes after the round3 low-B fixture moves;
- all 18 hard-coded external analysis scripts after their formulas are consolidated into the two targets below.

Do not commit venvs, caches, raw Codex logs, generated pickles, tarballs, duplicated SCF source trees, Slurm state/job IDs, or bulky extracted job arrays. Prefer deletion for regenerable material and `/root/pcsuq-artifacts/` for the one forensic copy. Add a root `.gitignore` in the execution round for `.venv*/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, local log/state directories, `*.tar*`, and experiment `raw/`/`jobs/`/`state/` paths; do not ignore compact CSV/JSON/Markdown evidence.

## Ruthless simplification

### Width plotting

`plot_width_ratios.py` is 1,093 lines and its test is 402 lines. Its scientific contracts are:

1. Explicit method aliases and required method sets; reject unknowns and duplicate `(dataset, seed, method)` keys.
2. Positive finite width from `paper_scaled_width`, falling back only to `mean_width_scaled`; split additive uses `marginal_mean_width_scaled`.
3. Exact paired dataset/seed keys; aligned source is 17 datasets × 10 seeds; TALENT can be partial but all methods must share keys.
4. Exact exclusions `mv` and `Brazilian_houses_reproduced`; retain `BNG(mv)` and Computer. Validate CLEAR-A in the input, then omit it from the figure.
5. Average seeds within `(dataset, method)` first. Plot both distinct dataset-unweighted estimands: ratio of macro means and mean of dataset ratios. PCS-UQ equals one.
6. Overlay the same dataset ratios in both panes, fixed linear `[0, 1.5]` scale, with visible above-limit markers.
7. Emit the derived values CSVs used for cheap comparison.

Everything else is ceremony: duplicated point rows for each pane, per-row formula/source strings, absolute paths, a large nested manifest, atomic figure writes, LaTeX discovery/retry, bespoke SHA plumbing, 18 helper functions, and repeated validation after each transformation. Replace it with one direct script of roughly 250–350 lines: `load -> validate -> seed means -> ratios/two summaries -> two figures -> values CSV`. Keep four focused tests: formulas/order of averaging, alias/schema/key failures, exact exclusions/method omission, and equality with existing value snapshots (absolute tolerance `1e-14`). Keep a small JSON with source SHA, exclusions, formulas, row counts, and code version—no timestamps or absolute paths.

### Other experiment code

- Replace `/root/talent-partial-analysis/*.py` with `analyze_partial.py` plus `verify_snapshot.py`. The former reads the two combined row snapshots and produces headline/dataset/sensitivity/overlap/pathology tables; the latter contains the existing exact snapshot assertions. Keep special array-based pathology logic only where it produced a retained negative result, and point it to external artifacts through one CLI option.
- Delete round supervisors and one-off comparison scripts. Reports are the durable narrative; CSV/JSON snapshots are the evidence.
- Do not simplify or rewrite `talent_oob_benchmark_runner.py`, its compact validator, or SCF collection code while runs are unfinished. Their code hashes are part of executed scientific identity. First organize them content-preserving; any later v2 simplification is a separate scientific change.
- Do not combine the root method modules during this move. `unified_uq.py` and `benchmark_protocol.py` are large, but changing method/calibration/manifest semantics in an organization round is high scientific risk and does not recover meaningful storage.

## Path updates: 44 retained files

Historical reports may retain old paths because they describe executed commands. The following retained executable/current documentation files require content edits; the other literal path-bearing scripts are deleted or replaced per the inventory.

Root/current references (11):

- `AGENTS.md`
- `test_oob_benchmark.py`
- `test_pilot_runner.py`
- `test_scf_oob_all17.py`
- `tests/test_model_discarding_equivalence.py`
- `tests/test_talent_dataset_adapter.py`
- `tests/test_talent_metrics.py`
- `tests/test_talent_oob_protocol.py`
- `tests/test_talent_overlap_contract.py`
- `tests/test_talent_round2b_adversarial.py`
- `tests/test_talent_round2b_artifacts.py`

Aligned workflow (12):

- `notes/unified-uq/oob_pilot_runner.py`
- `notes/unified-uq/pilot_runner.py`
- `notes/pcsuq-plus/run_split_additive_xgb_all17_parallel.sh`
- `notes/unified-uq/scf_oob_all17_v1/{build_upload_bundle.sh,collect.py,collect.sh,retry_failed.sh,run_task.sh,setup.sh,status.py,status.sh,README.md}`

TALENT workflow (12):

- `notes/unified-uq/talent100/{inventory_talent.py,talent_oob_benchmark_runner.py,validate_overlap.py}`
- `notes/unified-uq/scf_talent100_oob_v1/{build_upload_bundle.sh,bundle_cli.py,collect.sh,generate_manifests.py,preflight.sh,run_task.sh,setup.sh,README.md}`
- `notes/unified-uq/scf_talent100_oob_v1/tests/test_bundle.py`

Table S2, CLEAR, and plotting (9):

- `notes/pcsuq-plus/table_s2_reproduction/{compare_clear_protocol_to_table_s2.py,export_table_s2_targets.py,reproduce_pcs_oob_table_s2.py,run_b1000_table_s2_resumable.py,summarize_b1000_results.py}`
- `notes/clear-plus/clear_plus_benchmark.py`
- `notes/unified-uq/benchmark_width_plots/{plot_width_ratios.py,README.md,tests/test_plot_width_ratios.py}`

The literal-reference census found 61 executable files. Twenty-eight of those are retained above; 33 are retired/replaced. The additional retained files above were caught through constructed `Path(...)/"notes"/...` expressions or depth-dependent `parents[n]`, not one literal string. After moves, use one repo-root derivation per experiment and relative defaults; no absolute `/root/repos/pcsuq-theory-private` or `/root/talent-partial-analysis` defaults.

## Safe execution order for unfinished SCF work

1. **Freeze active paths.** Do nothing to `notes/unified-uq/scf_talent100_oob_v1/`, `/root/talent-partial-analysis/results/`, the protected Kin8nm directory, or its logs while the other process/runs are active. The saved partial status is evidence, not permission to infer current remote state.
2. **Require external confirmation.** The execution round must not query, cancel, retry, or resubmit remote jobs. Proceed only after Anthony/the run owner confirms the relevant arrays/finalizers are finished or explicitly accepts a frozen partial snapshot.
3. **Collect with old paths first.** Use the existing local collection/finalization/package commands from their current locations. Validate 1000/1000 main keys and 100/100 sensitivity keys for a final claim; otherwise label and preserve the existing 942/1000 and 84/100 snapshot as partial. This step may read local collected artifacts but must not contact the scheduler.
4. **Seal evidence.** Create one external checksum-addressed compact archive and record SHA-256, byte count, task counts, protocol hashes, and source bundle hash. Preserve current `source_snapshot.json` verbatim.
5. **Move non-SCF experiment material.** Move reports, compact aggregates, tests, Table S2, CLEAR history, and plots. Make a minimal historical-Computer audit fixture for the one test that currently scans all 170 aligned job audits; do not keep 138.9 MB of NPZs merely for that test.
6. **Move SCF directories content-preserving.** Update local collector/source lookup paths and verify `--help`/artifact reads only. Do not change the already executed bundle or remote paths.
7. **Remove local staged source copies.** Only after the archive and collection checks succeed, change future bundle building to stage canonical root/experiment sources under an ignored temporary directory, package them, then delete staging. Keep no checked-in `scf/src/` duplicate.
8. **Delete/relocate bulk last.** Recheck hashes and compact row counts, then remove caches/logs/models/job fragments and relocate the one forensic raw copy outside Git.

## Cheap acceptance checks

No broad simulation, learner fitting, remote status call, or benchmark rerun is needed.

1. Parse `SESSION_INVENTORY.csv`; require the listed columns, numeric nonnegative sizes/counts, allowed kinds/decisions, and no missing decision/reason.
2. Before/after SHA-256 must match for every moved file. Check the three known duplicate pairs before deleting their extra copies.
3. `rg` over live `.py/.sh/.sbatch/.md` must find no executable reference to `notes/pcsuq-plus`, `notes/clear-plus`, `notes/unified-uq`, or `/root/talent-partial-analysis`; exempt only immutable historical reports/manifests that record old executions.
4. Import/compile only the moved runners and focused tests, then run `ruff check` on changed Python. Use `conda run -n pcsuq` for Python commands where dependencies are needed.
5. Run focused, artifact-driven tests only: core path-loading tests, TALENT compact reconstruction/corruption tests against the moved low-B fixture, SCF bundle-layout tests using a temporary staging directory, and the four simplified width tests.
6. Aligned snapshots: assert 17 datasets, 10 seeds, six OOB methods, 1,020 unique rows, zero missing/failure rows; split additive has 170 unique dataset-seed rows. Preserve the audit's explicit Computer feature-policy caveat.
7. Table S2: compare moved final CSVs byte-for-byte, re-run only the summarizer, and require equality with `aligned_scf_vs_paper_repo_comparison.csv` and the saved final summary.
8. TALENT partial snapshot: `verify_snapshot.py` must reproduce 1,026 jobs, 7,182 metric rows, 99 represented datasets, one code-bundle hash, two protocol hashes, `B_ep=1000`, `B_al=100`, and the retained headline constants. A future final snapshot gets new expectations; never overwrite the partial directory.
9. Width plots: recompute values from canonical aligned/TALENT/split CSVs and match both existing values snapshots to absolute tolerance `1e-14`. Require PCS-UQ bars exactly one, exact exclusions, 17 aligned datasets, 97 plotted partial-TALENT datasets, six plotted methods, and identical point ratios in both panes. Figure rendering is a cheap final smoke, not a benchmark.
10. `git status --short` must show only the planned moves/deletions/path edits and must not include venvs, caches, logs, tarballs, model pickles, raw job arrays, protected Kin8nm work, or external TALENT raw results.

## Risks and stop conditions

- Moving or editing a production runner before collection changes code-bundle identity. Stop until the active-run owner confirms the freeze.
- Do not rewrite inventory/source manifests to make paths pretty. Their old path strings and hashes are executed provenance; move them byte-for-byte.
- The aligned audit is scientifically valid for 16 full-feature datasets plus the five-feature Computer ablation, not a clean full-feature all-17 claim. Preserve that negative/caveat report.
- The TALENT report is partial. Keep `partial-2026-07-13` immutable when final results arrive rather than silently replacing it.
- External raw arrays are needed for selected pathology forensics until compact claims are sealed. Relocate once, checksum, and never commit them.
- If any moved compact artifact changes hash, any expected key count changes, or a focused reconstruction test needs a missing raw field, stop deletion and retain the source family externally until the discrepancy is explained.
