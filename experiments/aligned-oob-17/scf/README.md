# Minimal SCF submission

These scripts submit the canonical aligned two-stage-OOB runner as one
dataset/seed per task. Set these absolute paths before using any command:

```bash
export PYTHON_BIN=/path/to/pcsuq/bin/python
export DATA_ROOT=/path/to/PCS_UQ/experiments/data/regression
export RESULTS_ROOT=/path/to/shared/aligned-oob-output
```

`RESULTS_ROOT` must already exist and be writable from compute nodes. The
scripts infer the repository and canonical runner from their own location.
Per-job artifacts go under `$RESULTS_ROOT/jobs`; strict aggregates go under
`$RESULTS_ROOT/aggregate`.
Jobs always use `B_ep=1000`, `B_al=100`, all `X.csv` columns, the uncapped
protocol, resume behavior, at most eight job processes, and one thread per
BLAS/OpenMP process. There is no low-budget production override.

Optional scheduler/resource variables and defaults are:

| variable | default |
|---|---|
| `SCF_PARTITION` | `jsteinhardt` |
| `SCF_MAX_CONCURRENCY` | `16` |
| `SCF_ORDINARY_MEM`, `SCF_ORDINARY_TIME` | `32G`, `24:00:00` |
| `SCF_CAUTIOUS_MEM`, `SCF_CAUTIOUS_TIME` | `64G`, `24:00:00` |
| `SCF_PROTEIN_MEM`, `SCF_PROTEIN_TIME` | `80G`, `36:00:00` |

Inspect mappings and all three submissions locally without `sbatch` or SCF:

```bash
experiments/aligned-oob-17/scf/run_task.sh --dry-run 0
experiments/aligned-oob-17/scf/run_task.sh --dry-run 169
experiments/aligned-oob-17/scf/submit.sh --dry-run
```

Submit, inspect scheduler/file-level status, and collect all 170 jobs:

```bash
experiments/aligned-oob-17/scf/submit.sh
experiments/aligned-oob-17/scf/status.sh
experiments/aligned-oob-17/scf/collect.sh
```

Submission records the three job IDs in
`$RESULTS_ROOT/scf/job_ids.env`. A prior active set blocks resubmission;
`submit.sh --force` explicitly bypasses that guard. Collection is strict by
default; use `collect.sh --allow-partial` only for an intentionally partial
aggregate.

Task IDs are dataset-major: `dataset_index * 10 + seed_offset`, using the
runner's dataset order and seeds 777--786. The three executed-accounting tiers
are ordinary (`0-19,30-109,120-159`), cautious Computer/Superconductor
(`20-29,110-119`), and Protein (`160-169`). Every array task requests eight
CPUs, uses `--nice=10000`, and is requeueable.
