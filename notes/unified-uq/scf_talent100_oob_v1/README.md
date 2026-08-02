# SCF TALENT-100 aligned OOB bundle v1, operational revision v1.1

This directory retains the frozen v1 scientific source and inventory while
packaging them under a new v1.1 operational bundle identity. The eight frozen
source files, task manifests, inventory, and scientific/resource budgets are
unchanged. The operational checksum manifest is exact, so v1.1 requires the
existing full-B pilot/accounting to be reviewed and rebound to the new bundle
identity before production or retry submission.

See [SCF_RUNBOOK.md](SCF_RUNBOOK.md) for the runnable build, upload, extract,
setup, preflight, re-approval, submission, status, retry, collect, and finalize
commands.

This is the uploadable, self-contained execution bundle for the frozen
TALENT-100 benchmark. It runs seven methods with uncapped rows/features,
`B_ep=1000`, `B_al=100`, prediction-only model-discarding, in-RAM float64
reductions, and compact pointwise artifacts. It never saves the full raw
`B_ep x n_test` prediction matrices.

The main family is exactly 100 frozen regressions x seeds 777--786 under the
pooled sklearn 80/20 protocol (1,000 jobs, 7,000 rows). The descriptive
official-split sensitivity is separate (100 jobs, 700 rows). Production is
blocked until the full-B `cpu_act`, main, seed-777 pilot is independently
validated, its measured MaxRSS/elapsed accounting is manually reviewed, and
`approve_pilot.sh` creates the bound approval marker.

## 1. Upload, extract, and check the bundle

Use your normal approved transfer mechanism to place these two files in
`/scratch/users/ozerov/`; no login hostname is assumed here:

```text
scf_talent100_oob_v1_1.tar.gz
scf_talent100_oob_v1_1.tar.gz.sha256
```

After logging into SCF, run:

```bash
cd /scratch/users/ozerov
sha256sum -c scf_talent100_oob_v1_1.tar.gz.sha256
tar -xzf scf_talent100_oob_v1_1.tar.gz
cd /scratch/users/ozerov/scf_talent100_oob_v1_1
export BUNDLE_ROOT="$PWD"
```

The checksum file is relative, so the first command works from the upload
directory. The archive contains no dataset, venv, cache, smoke result, or Codex
log.

## 2. Idempotent Python 3.11 setup

```bash
./setup.sh
```

Setup prefers `uv`, otherwise uses Python 3.11 `venv` plus pip. It creates the
bundle-local `.venv`, installs the exact pins in `requirements.txt` and
`constraints.txt`, validates all imports/versions, and publishes `.setup.ok`
only after success. Rerunning it is safe.

## 3. Set or download the stable TALENT data root

Keep the single ~647 MB extracted dataset at a stable shared path, not inside
each task or job output:

```bash
export TALENT_REPO=/scratch/users/ozerov/TALENT
export TALENT_DATA_ROOT="$TALENT_REPO/full_benchmark_download/dataset-latest/data"
```

If it is absent, use the packaged byte-identical copy of TALENT's verified
download script. It verifies archive SHA-256
`4c8481107153593eb98ef5bb677b00dedfa04cd4c31441babf696a8d100f207c`
and the 300-metadata/100-regression tree before publishing it:

```bash
mkdir -p "$TALENT_REPO"
TALENT_DATA_BASE="$TALENT_REPO/full_benchmark_download" \
  "$BUNDLE_ROOT/download_talent_dataset_latest.sh"
export TALENT_DATA_ROOT="$TALENT_REPO/full_benchmark_download/dataset-latest/data"
```

## 4. Preflight

```bash
export RESULTS_BASE=/scratch/users/ozerov/scf_talent100_oob_v1_results
export LOG_ROOT="$BUNDLE_ROOT/logs"
./preflight.sh
```

Preflight verifies the immutable bundle manifest, inventory JSON file hash and
scientific hash
`sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c`,
all 100 current source hash sets, exact task sets/order/cardinalities, package
versions, writable paths, free space, expected partitions when visible, and
recorded duplicate active jobs when checkable.

## 5. Submit the full-B pilot

```bash
./submit_pilot.sh
./pilot_status.sh
./validate_pilot.sh
```

Defaults are 8 CPUs, 64 GB, 8 hours, and the `jsteinhardt` partition. Pinning
the pilot to `jsteinhardt` makes its timing and MaxRSS evidence relevant to the
intended execution environment. This matches the standard production memory
tier while the short walltime improves backfill eligibility. The local B=20/5
smoke took about 64 seconds; scaling by the actual 35-to-1,300 fit count gives
a rough full-B compute estimate near 40 minutes. Override conservatively if
needed:

```bash
PILOT_CPUS=8 PILOT_MEM=96G PILOT_TIME=12:00:00 ./submit_pilot.sh
```

`pilot_status.sh` writes `RESULTS_BASE/accounting/pilot_sacct.psv` when `sacct`
is available. Inspect the Slurm output, candidate screens, artifact validator,
MaxRSS, and elapsed time. If `sacct` is unavailable, obtain an equivalent PSV
or JSON accounting file with nonempty measured MaxRSS and elapsed fields.

Approve only after that manual review:

```bash
./approve_pilot.sh \
  --reviewed-by 'Anthony Ozerov' \
  --notes 'Full-B artifact valid; MaxRSS and elapsed reviewed; production tier defaults accepted.'
```

If accounting came from another file:

```bash
./approve_pilot.sh --accounting-file /absolute/path/pilot_accounting.json \
  --reviewed-by 'Anthony Ozerov' --notes 'Full-B artifact and supplied accounting reviewed.'
```

Approval fails for low-B/smoke artifacts, wrong fit counts, retained models,
memmap use, missing seven rows/endpoints, missing `y_test`/both centers, missing
accounting, or absent review text. It binds hashes of the pilot, accounting,
bundle, and inventory.

## 6. Submit production only after approval

```bash
./submit_production.sh
```

This submits six unthrottled arrays: main and sensitivity x standard/large/
xlarge. There is deliberately no Slurm array `%N` concurrency cap. Every
submission uses `--nice=10000`, `--requeue`, and `--qos=low` only when the low
QOS is discoverable. No GPU partition is used. A second active submission is
refused unless `--force` is explicit.

Defaults (all environment-overridable) are:

| Tier | Dataset count | CPUs | Memory | Time |
|---|---:|---:|---:|---:|
| standard | 75 | 8 | 64G | 24:00:00 |
| large | 19 | 8 | 96G | 36:00:00 |
| xlarge | 6 | 8 | 96G | 48:00:00 |

The metadata tier rule uses rows, encoded float64 bytes/dimensions, and
categorical expansion. It is a conservative scheduling bin, not a claim that
metadata predicts fitted-model memory. The pilot remains the memory/timing
gate. One outer fit runs at a time; estimator jobs are bounded by allocated
CPUs (default max 8), while BLAS variables are fixed to one thread. No rows,
features, candidates, or bootstrap budgets are silently capped.

Example resource override:

```bash
STANDARD_MEM=80G LARGE_MEM=128G XLARGE_MEM=128G \
LARGE_TIME=48:00:00 XLARGE_TIME=60:00:00 ./submit_production.sh
```

Set `SCF_LOW_QOS_MODE=on` to require low QOS, `off` to omit it, or leave the
default `auto`.

## 7. Status, retry, collect, and archive

Routine status is login-node safe and uses only manifests, atomic state markers,
and nonempty-file `stat(2)` checks. It prints completed main seeds and the
sensitivity count for every dataset without opening CSV/JSON/NPZ contents:

```bash
./status.sh
```

Here `complete` means that the atomic done marker and all three required output
files (`rows.csv`, `audit.json`, and `arrays.npz`) exist and are nonempty. It is
an operational progress signal, not scientific validation. `status_verify.sh`
retains the old deep reconstruction behavior and must run in a Slurm allocation,
not interactively on a login node.

After arrays are no longer active, retry missing or failed keys. The existing
`retry_failed.sh` performs deep artifact validation before writing retry
manifests, so run it in a compute allocation rather than on the login node.
Retry keeps the frozen scientific configuration and original tier. Increase a
tier's environment-overridden memory/time only after reviewing the failure.
Malformed outputs use the runner's explicit overwrite-invalid path; valid jobs
remain resumable.

Once `./status.sh` reports main 1000/1000 and sensitivity 100/100, submit the
bounded strict finalizer:

```bash
./submit_finalize.sh
```

To package an incomplete sweep for immediate off-cluster analysis, use the cheap
single-pass packager:

```bash
./submit_package_results.sh
source job_ids/package_partial.env
squeue -j "$TALENT_PACKAGE_PARTIAL_JOB_ID"
```

This mode never opens artifact contents. It selects atomic done markers with
nonempty rows/audit/arrays files, writes an uncompressed timestamped tar (NPZ is
already compressed), and computes SHA-256 during the same write pass. Use
`./submit_package_results.sh --require-complete` for a cheap complete-sweep
package. Deep validation and aggregation can run after transfer.

A deeply validated incomplete snapshot remains available, when specifically
needed, with:

```bash
./submit_finalize.sh --allow-partial
source job_ids/finalize_partial.env
squeue -j "$TALENT_FINALIZE_PARTIAL_JOB_ID"
```

Partial snapshots deeply validate every currently completed artifact, exclude
in-progress directories, and use timestamped names matching
`talent100_oob_partial_snapshot_*.tar.gz`; they cannot overwrite the strict
`talent100_oob_compact_results_v1.tar.gz` deliverable.

The submission first enforces the appropriate cheap file gate, then runs full
scientific reconstruction, exact aggregation, accounting, streaming tar/gzip,
and streaming SHA-256 inside a 1-CPU, 16G, 12-hour `jsteinhardt` Slurm job. Check:

```bash
source job_ids/finalize.env
squeue -j "$TALENT_FINALIZE_JOB_ID"
tail -f "logs/talent-finalize_${TALENT_FINALIZE_JOB_ID}.out"
sha256sum -c "$RESULTS_BASE/archive/talent100_oob_compact_results_v1.tar.gz.sha256"
```

The exact final gates require main 1,000/1,000 jobs and 7,000/7,000 method rows,
plus sensitivity 100/100 and 700/700, with valid frozen identities and zero
malformed artifacts. The compact archive contains frozen manifests,
approval/accounting, CSV/JSON/NPZ artifacts, and aggregates. It excludes Slurm
logs and transient state. `./archive_results.sh --allow-partial` remains
available only for an honestly labeled diagnostic snapshot and should likewise
run in a compute allocation.

## Resource and storage notes

The frozen inventory projects about 197 MB of compact output for one full
100-dataset pass; ten main seeds plus sensitivity project about 2.17 GB before
filesystem/archive overhead. The excluded raw bootstrap-by-test predictions
would be 21.33 GiB float64 across 1,100 jobs and are not a production
requirement. Compact NPZ files preserve pointwise `y_test`, exact reduced
`center_test`, empirical `single_center_test`, and lower/upper endpoints for all
seven methods.

Task failures publish concise JSON markers and runner failure diagnostics.
Slurm logs remain under `BUNDLE_ROOT/logs`; accounting snapshots include state,
elapsed, CPU, requested memory, MaxRSS, node, partition, exit code, restarts,
and suspended time when SCF provides them.
