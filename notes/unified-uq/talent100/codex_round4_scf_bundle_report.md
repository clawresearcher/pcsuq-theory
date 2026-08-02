# TALENT-100 Round 4 SCF bundle report

Date: 2026-07-13  
Branch: `pcsuq-plus-experiments`

## Outcome

Built the actual self-contained SCF bundle at
`notes/unified-uq/scf_talent100_oob_v1/` and the upload pair at
`notes/unified-uq/talent100/bundles/`. No commit, push, SSH, SCF submission,
`/scratch` access, or local full-B job occurred.

The only scientific-source change needed for portability was explicit inventory
root relocation: `data_root` is operational provenance outside the scientific
inventory hash, while dataset-relative identity and every frozen source-file
SHA-256 remain mandatory. A new regression test passed for hash-identical root
relocation and refusal without the explicit relocated root.

## Frozen bundle contents

- Exact seven-file runner source snapshot under `src/`.
- Production inventory JSON/CSV, schema v3, source snapshot hashes, bundle file
  checksums, resource policy, and task schema under `manifests/`.
- Master tasks: main 1,000 unique keys in seed-major order; official sensitivity
  100 unique seed-777 keys; pilot one `main/cpu_act/777` key.
- Tier partitions: 75 standard, 19 large, 6 xlarge datasets; main arrays contain
  750/190/60 tasks and sensitivity arrays 75/19/6.
- Exact Python 3.11 pins for numpy 2.4.3, pandas 3.0.3, scikit-learn 1.9.0,
  scipy 1.16.3, xgboost 3.2.0, quantile-forest 1.4.2, pygam 0.12.0,
  joblib 1.5.3, and pytest 9.1.1.
- Setup/preflight, guarded task execution, generic tier and pilot Slurm scripts,
  pilot submission/status/validation/approval, production submission, status,
  retry, incremental collection, accounting, and compact archival.
- README copy-paste workflow and nine fake-Slurm/manifest/guard tests.
- Packaged verified TALENT download script; no dataset, venv, cache, logs, local
  smoke output, or unrelated repository content.

Scientific inventory hash:
`sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c`.
Inventory JSON file SHA-256 remains
`9d5acecf4473ddf9b74a55c382c937bf144a83724defda7fed1900539fcfae1d`.

Key frozen hashes:

| File | SHA-256 |
|---|---|
| `manifests/bundle_files.sha256` | `d40cdec678edada7c78701a81c3c369de76093a8b9689325128f68c2049b2ec6` |
| `manifests/tasks_main.tsv` | `786a4d9f738d0583ba52d7f023cd64583d738189f8f63b018d72a89d496f2a5d` |
| `manifests/tasks_official_sensitivity.tsv` | `900de0c76fb9c98f0a2484c810ab23fb2fdcacd164fc67923e5a5c2772188f95` |
| `manifests/tasks_pilot.tsv` | `35ff2aeea13994b98b9e79b1a042bf70540b1ff86c515e4cbaeed6ff4da5fa7b` |

## Upload artifact

- Tarball: `scf_talent100_oob_v1.tar.gz`
- Exact bytes: 3,477,018 (3.4 MiB on disk)
- SHA-256: `99ea03d8d4a17a77bfdb556d243149e626c3e049da3a6e83515b93930c24fcea`
- Relative checksum: `scf_talent100_oob_v1.tar.gz.sha256`
- Extracted inventory: exactly 49 files plus eight directories; exact equality
  to `bundle_files.sha256` plus that checksum manifest itself.

## Validation evidence

- `bash -n`: every `.sh` and `.sbatch` passed.
- `py_compile`: all bundle operational, scientific, and test Python passed.
- Bundle pytest: 12 passed, including seed-major cardinality/uniqueness, tier
  partitioning, frozen cross-node lambda-grid identity, exact legacy-pilot
  equivalence attestation, fake spooled batch execution, parsable IDs, no `%N`, nice/requeue,
  duplicate-active refusal, production-approval refusal, low-B isolation, and
  compatibility with SCF `sacct` installations lacking optional `Restarts` or
  `Suspended` fields.
- Root relocation regression: 1 passed (23 deselected).
- Static gates: no batch script contains `BASH_SOURCE`; no array spec contains a
  concurrency `%`; `git diff --check` passed.
- Final extracted-tarball checksum and immutable 48-file manifest passed.
- Final extracted preflight passed against
  `/root/repos/TALENT/full_benchmark_download/dataset-latest/data`: 300 metadata
  directories, exact 100 regressions, and all 100 current source hash sets.
- Final extracted `run_task.sh` smoke passed on real `cpu_act`, main seed 777,
  B_ep=20/B_al=5, one job, in 63.536 runner seconds. Independent validation
  returned `ok`: seven rows, 1,639 test points, both stored centers, 14 endpoint
  arrays, 20 center fits, 15 aleatoric fits, zero retained models, RAM arrays,
  memmap false. Audit/NPZ mark it `smoke=true`.
- The same low-B artifact was refused by approval with `B_ep mismatch`.
- Empty production collection wrote separate honest partial aggregates and
  `--require-complete` refused at main 0/1,000 and sensitivity 0/100.

The low-B escape hatch requires the named acknowledgement token, the pilot
manifest, a result path containing `test`, and no `SLURM_JOB_ID`; all submission
paths force test mode off. It cannot satisfy pilot approval or production gates.

## Resource defaults

| Work | CPUs | Memory | Time | Default partitions |
|---|---:|---:|---:|---|
| full-B pilot | 8 | 64G | 8 h | jsteinhardt |
| standard | 8 | 64G | 24 h | low, high, epurdom, jsteinhardt |
| large | 8 | 96G | 36 h | low, high, epurdom, jsteinhardt |
| xlarge | 8 | 192G | 48 h | high, epurdom, jsteinhardt, low |

These are conservative environment-overridable bins based on rows, encoded
dimensions/bytes, categorical expansion, and the observed low-B Mobile MaxRSS
near 1.9 GiB. They do not claim that metadata predicts fitted-model memory.
Every array is unthrottled, low priority (`--nice=10000`), requeueable, and uses
low QOS only if supported. One outer fit runs at a time, estimator jobs are
bounded by allocated CPUs (default maximum eight), and BLAS threads are one.

Projected compact output is about 2.17 GB for main plus sensitivity before
filesystem/archive overhead. Raw B_ep-by-test matrices remain excluded; their
21.33 GiB float64 cross-job projection is unsafe and not required.

## Independent PI review after Codex

Hermes changed the pilot request from 96G/48h to 64G/8h before handoff. This
matches the standard production tier and materially improves Slurm backfill
eligibility without changing any scientific setting. The real extracted
B=20/5 `cpu_act` smoke took 62.898 seconds for 35 fits; full production uses
1,300 fits, giving a rough linear compute estimate near 40 minutes. Eight hours
remains deliberately conservative.

After rebuilding the deterministic archive, Hermes independently verified the
external checksum, no symlinks/hardlinks/path traversal, exact 49-file internal
manifest, eleven extracted-bundle tests, exact pinned imports, all 100 source hash
sets, local preflight, a real extracted `cpu_act` B=20/5 run, and
`bundle_cli.py validate-one` returning `{"ok": true, "reason": "ok"}`.

## Exact SCF handoff

After Anthony uploads both files and is logged into SCF:

```bash
cd /scratch/users/ozerov
sha256sum -c scf_talent100_oob_v1.tar.gz.sha256
tar -xzf scf_talent100_oob_v1.tar.gz
cd /scratch/users/ozerov/scf_talent100_oob_v1
export BUNDLE_ROOT="$PWD"
./setup.sh

export TALENT_REPO=/scratch/users/ozerov/TALENT
export TALENT_DATA_ROOT="$TALENT_REPO/full_benchmark_download/dataset-latest/data"
if [[ ! -d "$TALENT_DATA_ROOT" ]]; then
  TALENT_DATA_BASE="$TALENT_REPO/full_benchmark_download" \
    "$BUNDLE_ROOT/download_talent_dataset_latest.sh"
fi

export RESULTS_BASE=/scratch/users/ozerov/scf_talent100_oob_v1_results
export LOG_ROOT="$BUNDLE_ROOT/logs"
./preflight.sh
./submit_pilot.sh
./pilot_status.sh
./validate_pilot.sh
```

After inspecting the full-B artifact plus measured MaxRSS/elapsed:

```bash
./approve_pilot.sh --reviewed-by 'Anthony Ozerov' \
  --notes 'Full-B artifact valid; MaxRSS and elapsed reviewed; production tier defaults accepted.'
./submit_production.sh
./status.sh
./collect.sh
```

After arrays stop, retry and enforce the final archive gates:

```bash
./retry_failed.sh
./status.sh
./collect.sh --require-complete
./archive_results.sh
sha256sum -c "$RESULTS_BASE/archive/talent100_oob_compact_results_v1.tar.gz.sha256"
```

## Remaining gate

Production is still correctly blocked. The next gate is the SCF full-B
`cpu_act`, main seed-777 pilot at B_ep=1000/B_al=100, followed by artifact
validation and manual MaxRSS/elapsed review. Current production completeness is
0/1,000 main jobs and 0/100 sensitivity jobs. No SCF readiness or production
completion claim is made beyond the validated upload bundle itself.
