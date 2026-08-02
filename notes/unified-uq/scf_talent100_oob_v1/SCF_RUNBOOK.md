# TALENT-100 aligned OOB SCF runbook

## Operational revision and approval boundary

The approved scientific bundle was v1, with checksum-manifest identity
`sha256:d40cdec678edada7c78701a81c3c369de76093a8b9689325128f68c2049b2ec6`.
The uploadable operational revision is v1.1:

- archive: `scf_talent100_oob_v1_1.tar.gz`
- archive root: `scf_talent100_oob_v1_1/`
- revision schema: `talent100_scf_operational_revision_v1_1`

The eight frozen scientific source files, task manifests, inventory, and
scientific/resource budgets are unchanged. The new exact payload manifest has
a different identity. An approval marker bound to v1 is therefore rejected by
v1.1; the existing full-B pilot and accounting may be reviewed and rebound
with `approve_pilot.sh`. Do not copy an old approval marker into the bundle.

The counts 942/1000 main and 84/100 official sensitivity are only the local
July 13 snapshot. They are not a statement of current SCF state. Run
`./status.sh` in the applicable SCF bundle to obtain current status.

## Resume an already-running v1 SCF bundle

Do not overlay or extract v1.1 on top of an active v1 directory. Continue from
the existing v1 directory and its bound approval:

```bash
cd /scratch/users/ozerov/scf_talent100_oob_v1
export BUNDLE_ROOT="$PWD"
export RESULTS_BASE=/scratch/users/ozerov/scf_talent100_oob_v1_results
export TALENT_DATA_ROOT=/scratch/users/ozerov/TALENT/full_benchmark_download/dataset-latest/data
./status.sh
```

Before retrying, confirm that every recorded production/retry array is
inactive:

```bash
job_ids=$(
  for file in job_ids/production.env job_ids/retry.env; do
    [[ -f $file ]] || continue
    awk -F= '$1 ~ /_JOB_ID$/ {print $2}' "$file"
  done | paste -sd, -
)
[[ -z $job_ids ]] || squeue -j "$job_ids"
./retry_failed.sh
./status.sh
```

When status reaches 1000/1000 main and 100/100 sensitivity, use the collect
and finalize commands below from that same v1 directory. Do not switch bundle
identity midway through an active run.

## Build and verify v1.1 locally

From this repository:

```bash
cd /root/repos/pcsuq-theory-private
notes/unified-uq/scf_talent100_oob_v1/verify_bundle.py --science-only
notes/unified-uq/scf_talent100_oob_v1/build_upload_bundle.sh
cd notes/unified-uq/talent100/bundles
sha256sum -c scf_talent100_oob_v1_1.tar.gz.sha256
```

The builder reads science and inventory only from the frozen source bundle. It
does not read live repository science or an external TALENT checkout. It
regenerates task/resource manifests in temporary staging, requires them to be
byte-identical to the frozen versions, writes an exact payload checksum
manifest, creates a deterministic archive, extracts it, and runs the verifier
on the extracted copy before reporting success.

## Upload and extract v1.1

Set `SCF_LOGIN` to the approved SSH login target, then upload both files:

```bash
cd /root/repos/pcsuq-theory-private/notes/unified-uq/talent100/bundles
: "${SCF_LOGIN:?Set SCF_LOGIN to the approved SCF SSH target}"
scp scf_talent100_oob_v1_1.tar.gz \
  scf_talent100_oob_v1_1.tar.gz.sha256 \
  "$SCF_LOGIN:/scratch/users/ozerov/"
ssh "$SCF_LOGIN"
```

On SCF:

```bash
cd /scratch/users/ozerov
sha256sum -c scf_talent100_oob_v1_1.tar.gz.sha256
tar -xzf scf_talent100_oob_v1_1.tar.gz
cd scf_talent100_oob_v1_1
export BUNDLE_ROOT="$PWD"
./verify_bundle.py
./setup.sh
```

The exact verifier rejects a changed or missing listed file and any unlisted
payload file. Its only exclusions are the runtime directories `.venv/`,
`logs/`, `job_ids/`, `retry_manifests/`, `.pytest_cache/`, `.ruff_cache/`,
and `__pycache__/`; Python bytecode; and the root setup/preflight marker files
listed in `verify_bundle.py`. The checksum manifest itself is not self-listed.

## Data and preflight

Use the stable shared TALENT checkout:

```bash
export TALENT_REPO=/scratch/users/ozerov/TALENT
export TALENT_DATA_ROOT="$TALENT_REPO/full_benchmark_download/dataset-latest/data"
```

If that verified dataset is absent:

```bash
mkdir -p "$TALENT_REPO"
TALENT_DATA_BASE="$TALENT_REPO/full_benchmark_download" \
  "$BUNDLE_ROOT/download_talent_dataset_latest.sh"
export TALENT_DATA_ROOT="$TALENT_REPO/full_benchmark_download/dataset-latest/data"
```

Run preflight with the existing results root so the approved pilot artifacts
can be revalidated:

```bash
export RESULTS_BASE=/scratch/users/ozerov/scf_talent100_oob_v1_results
export LOG_ROOT="$BUNDLE_ROOT/logs"
./preflight.sh
```

Preflight verifies the exact bundle, pinned package versions, inventory and
task contracts, all dataset hashes, space, SCF paths/partitions, and recorded
active-job guards. Production and retry submission independently run
`verify_bundle.py` again; an old `.preflight.ok` cannot bypass bundle drift.

## Re-approve the existing full-B pilot

Review the existing `cpu_act`, seed-777 full-B artifact and its measured
accounting, then bind a new marker to the v1.1 manifest identity:

```bash
./approve_pilot.sh \
  --accounting-file "$RESULTS_BASE/accounting/pilot_sacct.psv" \
  --reviewed-by 'Anthony Ozerov' \
  --notes 'v1.1 operational rebind; unchanged frozen science, task manifests, inventory, budgets, full-B pilot artifact, and reviewed accounting.'
```

This command performs the artifact/accounting checks and creates the approval
marker. Local packaging does not claim approval. If the existing pilot or
accounting fails validation, stop and investigate; do not construct a marker
manually.

## Submit and monitor

```bash
./submit_production.sh
./status.sh
```

Production submits the main and sensitivity arrays for standard, large, and
xlarge tiers. Defaults are 75/19/6 datasets, 8 CPUs, 64G/96G/96G memory, and
24/36/48 hour limits. Arrays are unthrottled and use `--nice=10000` and
`--requeue`. Pilot, production, and retry submission preserve every accepted
job ID atomically: if a later `sbatch` call fails, the already-submitted IDs are
moved into the normal `.env` file before exit, so the next active-job guard
cannot duplicate those arrays.

Before retrying, wait until recorded arrays are inactive, then run:

```bash
./status.sh
./retry_failed.sh
./status.sh
```

Retry preserves the original scientific configuration and resource tier while
overwriting only invalid artifacts.

## Collect and finalize

After `./status.sh` reports main 1000/1000 and official sensitivity 100/100:

```bash
./collect.sh --require-complete
./submit_finalize.sh
source job_ids/finalize.env
squeue -j "$TALENT_FINALIZE_JOB_ID"
```

After the finalizer completes:

```bash
sha256sum -c "$RESULTS_BASE/archive/talent100_oob_compact_results_v1.tar.gz.sha256"
```

For an explicitly incomplete diagnostic archive, use
`./submit_finalize.sh --allow-partial`; it does not replace the strict final
deliverable.
