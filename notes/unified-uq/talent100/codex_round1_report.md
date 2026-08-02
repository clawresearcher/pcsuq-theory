# TALENT 100 OOB benchmark — Codex Round 1 report

Date: 2026-07-13  
Branch: `pcsuq-plus-experiments`  
Scope: frozen-plan Tasks 1–4 only; local implementation and validation, with no commit, push, SCF submission, or `/scratch` mutation.

## Outcome

Round 1 is implemented. The historical computer feature restriction is no longer a default, the TALENT adapter implements the frozen official-partition and transductive PCS one-hot contract, inventory production/local gates are explicit, and overlap validation proves that local TALENT `cpu_act` and PCS `data_computer` are the same 8,192 feature-target rows in different order.

No old benchmark result artifact was modified. The old computer output remains evidence for a historical explicit five-feature ablation.

## Implemented contracts

### Historical feature scope

`notes/unified-uq/oob_pilot_runner.py::load_dataset` now defaults to `feature_policy="all_x_csv_columns"`. The five importance-ranked computer columns are reachable only through `feature_policy="legacy_computer_top5_ablation"`. Both the capped pilot and uncapped 17-dataset runner persist the feature policy in new manifests/audits; their default resume paths reject artifacts lacking the requested all-column policy.

The regression check covered all 17 PCS source directories. Sixteen historical seed-777 audit feature lists exactly equal their ordered `X.csv` headers. The sole historical mismatch is:

| Dataset | Source columns | Historical columns | Historical order |
|---|---:|---:|---|
| `data_computer` | 21 | 5 | `freeswap`, `runqsz`, `freemem`, `vflt`, `fork` |

The corrected default loader returns all 21 ordered computer columns. The named legacy policy returns exactly the five columns above and leaves non-computer datasets unchanged.

### TALENT adapter

`talent_dataset_adapter.py` validates `info.json` and official `N/C/y_{train,val,test}.npy` arrays, including:

- scalar `(n,)` or `(n,1)` finite float64 targets, with multi-target rejection;
- metadata feature/partition counts and feature-array dimensionality;
- finite numerical values and categorical missing/unusable-value rejection;
- metadata-derived ordered names when dictionary counts and keys are trustworthy, otherwise labeled deterministic names;
- official train/validation/test objects, ordered train+validation non-test data, stable row IDs, and exact partition slices;
- exact pre-materialization encoded column and float64 byte estimates;
- literal global `pd.get_dummies(X, columns=cat_feat, drop_first=True, dtype=int)` over train/validation/test features, followed by exact official split restoration.

The recorded provenance says category discovery is transductive, uses test features but no test labels, has no target-derived preprocessing, imputation, row cap, or feature selection, and explicitly materializes float64 only after the size gate.

### Inventory

`notes/unified-uq/talent100/inventory_talent.py` deterministically enumerates metadata directories, hashes source files, classifies task types, validates every regression directory through the adapter without materializing its full encoded matrix, and writes the schema documented in `inventory_schema.json`.

Production mode defaults to exactly 100 regressions and cannot be weakened to another expected count. Local mode requires both `--local-development` and an explicit expected count. Unknown task types, duplicate metadata names, invalid regressions, and count mismatches make the command exit nonzero.

### Overlap validation

`notes/unified-uq/talent100/validate_overlap.py` contains 11 explicit likely overlap mappings. It marks absent local TALENT directories unavailable, not matched. Present data are compared using scalar-target summaries and exact float64 feature and feature-target row-multiset hashes with duplicate multiplicity. Equal feature row multisets paired with different targets are typed `wrong_target_failure`; malformed or vector targets are fatal; non-common source rows are typed `source_version_difference` rather than guessed as target identity.

## Exact execution evidence

All commands used conservative one-thread BLAS settings.

### Local non-production inventory

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python notes/unified-uq/talent100/inventory_talent.py \
  --data-root /root/repos/TALENT/example_datasets \
  --output-csv notes/unified-uq/talent100/talent_example_inventory_local.csv \
  --output-json notes/unified-uq/talent100/talent_example_inventory_local.json \
  --local-development --expected-regression-count 1
```

Output: `mode=local-development metadata=3 regression=1 valid=1 success=True`.

The three directories are `bank` (`binclass`, not validated as regression), `cpu_act` (`regression`, valid), and `mfeat-factors` (`multiclass`, not validated as regression). The report has `production_claim=false`.

`cpu_act` evidence:

- rows: train 5,242; validation 1,311; test 1,639; non-test 6,553; total 8,192;
- features: 21 raw numeric, 0 categorical, 21 encoded;
- source array bytes: 1,385,216;
- raw/encoded float64 dense estimate: 1,376,256 bytes;
- projected seven-method compact output: 209,792 bytes;
- target: min 0, max 99, mean 83.9688720703125, standard deviation 18.400781307642372;
- target quantiles at 0/1/25/50/75/99/100%: 0, 0, 81, 89, 94, 98, 99;
- canonical concatenated target hash: `sha256:6c087607abedd779ce2973c18f1fb8d787c6142985bbbea38ae176c4a2b75fe4`;
- encoded feature-name hash: `sha256:c2c7bb8c247208d4047789e25997b09655fcc283e32b86249d26df743e872f67`.

The same checkout under the production default was intentionally tested:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python notes/unified-uq/talent100/inventory_talent.py \
  --data-root /root/repos/TALENT/example_datasets \
  --output-csv /tmp/talent_inventory_production_gate.csv \
  --output-json /tmp/talent_inventory_production_gate.json
```

It exited 1 with `mode=production metadata=3 regression=1 valid=1 success=False`, proving that the local checkout cannot be mislabeled as the 100-dataset production inventory.

### Local overlap validation

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python notes/unified-uq/talent100/validate_overlap.py \
  --talent-root /root/repos/TALENT/example_datasets \
  --pcs-root /root/repos/PCS_UQ/experiments/data/regression \
  --output-json notes/unified-uq/talent100/overlap_validation_local.json \
  --output-markdown notes/unified-uq/talent100/overlap_validation_report.md
```

Output summary: 11 mapped, 1 available, 10 unavailable, 1 exact match, 0 source-version differences, 0 fatal failures.

For `cpu_act` ↔ `data_computer`:

- TALENT concatenation is 5,242 + 1,311 + 1,639 = 8,192 rows;
- both sources expose the same ordered 21 feature names;
- target multisets are identical even though ordered target hashes differ;
- feature row multisets are identical;
- joint feature-target row multisets are identical;
- both joint hashes are `sha256:ccad5bdfc73d5a8ba6781851fa78ba780521297be3a7a3c5996641e43fa99bda`.

This establishes that TALENT's scalar y arrays are the intended `usr` regression target, not a feature inferred from a table.

### Tests and static checks

The project venv compiled the touched Python files but does not contain pytest. The available Hermes test environment contains the project dependencies, so tests were run there with one-thread settings:

```bash
.venv-pcsuq-oob/bin/python -m py_compile \
  talent_dataset_adapter.py \
  notes/unified-uq/oob_pilot_runner.py \
  notes/unified-uq/oob_benchmark_runner.py \
  notes/unified-uq/talent100/inventory_talent.py \
  notes/unified-uq/talent100/validate_overlap.py \
  tests/test_talent_dataset_adapter.py \
  tests/test_talent_overlap_contract.py

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  /usr/local/lib/hermes-agent/venv/bin/pytest -q \
  test_*.py tests
```

Result: 119 tests passed, 4,059 subtests passed, with one existing sklearn `ConvergenceWarning` from the Lasso/ElasticNet screening acceptance test.

An unqualified `pytest -q` also discovers the historical staged SCF `notes/unified-uq/scf_oob_all17_v1/smoke_test.py`; collection fails there because that standalone bundle assumes its staged `PYTHONPATH`. The canonical root tests plus `tests/` command above passed completely. Ruff is not installed in the project venv, Hermes environment, or shell, so `ruff check` could not be run; `py_compile` and `git diff --check` were used instead.

### Durable artifact hashes

| Artifact | SHA256 |
|---|---|
| `talent_example_inventory_local.csv` | `7bcaf73699f1a8a3b4edb835585dce4d7549060a18996671d842bd03daa7866e` |
| `talent_example_inventory_local.json` | `d7c1571798d8ac2c0b2573c313455d14bb272eec382f866c695ab52df4e8f4c9` |
| `overlap_validation_local.json` | `12b3343f680f744530a18bd9f367b53279c5fd688367485b239639f613d6a8db` |
| `overlap_validation_report.md` | `118a9e2e0d56472291e396c690cd7b899a1f77226265558cdd7260d75608e002` |
| `inventory_schema.json` | `66d613bfb434315117fa313bcbe4e11af58220a7d2c48a40cd56f450c39fd96c` |

## SCF-only gates still unresolved

- `/scratch/users/ozerov/TALENT` was intentionally not accessed. Its exact directory names, exact 100-regression count, array validity, categorical cardinalities, encoded widths, hashes, and RAM/output projections remain unknown.
- The ten mapped overlaps absent from the local three-example checkout remain unavailable, not validated.
- No production inventory can be frozen until the SCF tool reports exactly 100 valid regressions with no ambiguous task labels, missing arrays, nonfinite values, categorical missingness, metadata disagreement, or duplicate metadata names.
- No runner, additive method, streaming bundle, resource profiling, Slurm bundle, job, or `/scratch` artifact was created in this round.

## Recommended Round 2 scope

Implement frozen-plan Tasks 5–7 as another bounded round: add the named TALENT official-test/shared-screen protocol, prove deterministic/disjoint row roles, implement the empirical selected-split additive baseline with its exact rank, and define compact reconstructible seven-method pointwise outputs/metrics. Keep Task 8 streaming equivalence and all SCF/Slurm work for later rounds after the real production inventory is reviewed.
