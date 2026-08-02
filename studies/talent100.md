# TALENT-100 complete benchmark

## Status

This study is **registered and cluster-ready, not complete**. The historical
2026-07-13 projection in `results/talent/` remains an explicitly partial snapshot
(942/1,000 main jobs and 84/100 official-split sensitivity jobs). It is not the
source for the planned complete outputs below.

The complete run is represented in `astra.yaml` from frozen data and inventory
through cluster jobs, strict collection, paired aggregation, figure, and report.

## Scientific contract

- Dataset scope: all 100 inventory-valid TALENT regressions; no available-case
  filtering.
- Main estimand: pooled shuffled 80/20 split for each seed 777--786.
- Sensitivity: TALENT official train/validation/test roles at seed 777, kept as a
  separate descriptive family.
- Methods: `additive_oob`, `pcs_uq_oob`, `pcs_uq_plus_oob`, `clear_oob`,
  `clear_plus_oob`, `clear_aleatoric_oob`, and
  `additive_split_empirical_shared_screen`.
- Budgets: `B_ep=1000`, `B_al=100`; low-budget smoke rows are forbidden from
  production analysis.
- Data scope: all inventory-bound rows and features; no silent cap or truncation.
- Pairing: the seven methods in each dataset/seed job must share the exact
  `test_row_hash`.
- Completion: 1,000/1,000 main jobs and 100/100 official-sensitivity jobs,
  yielding exactly 7,000 and 700 method rows. Partial results cannot populate
  `results/talent100/`.

## Frozen execution bundle

The self-contained SCF bundle is at
`notes/unified-uq/scf_talent100_oob_v1/`. It includes:

- a content-bound 100-dataset inventory and exact task manifests;
- frozen scientific source and dependency pins;
- deterministic bundle construction and exact payload verification;
- data download/hash verification and preflight;
- a required full-budget pilot and manually reviewed scheduler accounting;
- standard/large/xlarge Slurm arrays, atomic state, status, and retries;
- deep collection and strict complete-result archival.

The locally rebuilt v1.1 archive is deterministic at SHA-256
`713776fab1131617e361e9da74b5c4e181e1e08ebc5718078ca9d58026080815`.
It preserves the frozen scientific source and task manifests, but its exact
payload identity differs from the older on-cluster v1 bundle. The existing
full-budget pilot may be reviewed and rebound; do not submit production by
copying an old approval marker.

Build locally with:

```bash
notes/unified-uq/scf_talent100_oob_v1/verify_bundle.py --science-only
notes/unified-uq/scf_talent100_oob_v1/build_upload_bundle.sh
```

SCF setup, approval, submission, retry, and collection commands are documented
in `notes/unified-uq/scf_talent100_oob_v1/SCF_RUNBOOK.md`.

## Complete-run analysis

After the strict finalizer produces complete main and sensitivity aggregate CSVs,
download and extract the compact SCF results archive, then run the analyzer from
this repository against the extracted CSV/report pairs. The analyzer is
intentionally not in the execution bundle; SCF only validates and packages
artifacts.

For an in-place SCF checkout the command is:

```bash
python -m scripts.analyze_talent100 \
  --main-rows /scratch/users/ozerov/scf_talent100_oob_v1_results/production_main/main/talent_aligned_oob_v1_completed_rows.csv \
  --main-collector-report /scratch/users/ozerov/scf_talent100_oob_v1_results/production_main/main/talent_aligned_oob_v1_incremental_aggregate.json \
  --sensitivity-rows /scratch/users/ozerov/scf_talent100_oob_v1_results/production_official_sensitivity/official_sensitivity/talent_aligned_oob_v1_completed_rows.csv \
  --sensitivity-collector-report /scratch/users/ozerov/scf_talent100_oob_v1_results/production_official_sensitivity/official_sensitivity/talent_aligned_oob_v1_incremental_aggregate.json \
  --inventory notes/unified-uq/scf_talent100_oob_v1/manifests/talent_regression_inventory.json \
  --output-dir results/talent100 \
  --figure figures/talent100_width_ratios.png \
  --coverage-width-figure figures/talent100_coverage_width.png
```

The analyzer fails closed unless both hash-bound deep collector reports certify
complete frozen-identity suites and all 100 datasets, required seeds, seven
methods, production budgets, metric domains, and within-job test-row pairing are
present. It writes:

- `results/talent100/dataset_method_summary.csv`;
- `results/talent100/method_summary.csv`;
- `results/talent100/paired_job_differences.csv`;
- `results/talent100/official_sensitivity_vs_main_seed777.csv`;
- `results/talent100/manifest.json`;
- `figures/talent100_width_ratios.png`;
- `figures/talent100_coverage_width.png`.

Within each dataset/method, metrics are averaged over seeds 777--786 and reported
with population SD (`ddof=0`). Method summaries are macro averages over exactly
100 dataset-level means. The official-split table compares its seed-777 result
only against the matching main-family seed-777 dataset/method key.
