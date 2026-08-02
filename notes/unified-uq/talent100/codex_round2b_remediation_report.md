# TALENT 100 OOB benchmark — Codex Round 2B remediation report

Date: 2026-07-13  
Branch: `pcsuq-plus-experiments`  
Scope: independent-review blockers 1–9. No commit, push, SCF submission, or `/scratch` access/mutation occurred. Round 3 streaming/model-discarding remains an explicit closed production gate.

## Outcome

Round 2B is implemented and locally validated. Inventory, execution, resume, compact validation, and aggregation are now bound through recomputable identities. Exact expected dataset-seed keys—not job/row counts—control suite completeness. The reviewer’s 1,000-copy low-B `cpu_act` attack cannot claim completion. The new compact artifact independently reconstructs the real validated manifest, exact empirical additive order statistic and bounds, all test metrics, seven calibration coverages, component-consumption masks, and ratio-first pointwise widths.

Production execution deliberately raises a Round 3 streaming-gate error after validating a production inventory. Aggregation exposes `round3_streaming_gate_satisfied=false`; low-B, smoke, forced-coverage, relaxed-candidate, wrong-budget, mixed-identity, incomplete, or extra artifacts cannot become a production suite.

## Files implemented or updated

- `talent_inventory_contract.py`: shared v2 inventory hashing, loader, recomputation, directory/source binding, and production validation.
- `notes/unified-uq/talent100/inventory_talent.py` and `inventory_schema.json`: per-partition raw/canonical target contracts; seed 777–786 split/rank/R² feasibility; preprocessing/source/dataset-record/inventory identities; revised compact-size projection.
- `benchmark_protocol.py`: canonical TALENT split helper, exact seeded membership validation, complete TALENT manifest identity fields, and derived-overflow rejection.
- `unified_uq.py`: public Decimal-backed `exact_conformal_order`; typed calibration count/rank/attainability retained by policies; identity-preserving ordered component normalization.
- `notes/unified-uq/talent100/talent_oob_benchmark_runner.py`: inventory-bound resume/execution, candidate failure gates, scientific/execution/dependency/code/artifact hashes, reconstructed compact validation, component masks, runtime equivalence assertions, calibration evidence, paired PCS diagnostics, exact-key aggregation, and nonmatching temp-directory publication.
- `tests/test_talent_dataset_adapter.py`, `test_talent_oob_protocol.py`, and `test_talent_metrics.py`: inventory/source/rank/feasibility/overflow regressions.
- `tests/test_talent_round2b_adversarial.py`: synthetic 100×10 exact-key and 1,000-duplicate-smoke attacks, malformed/failure/temp classification, candidate gate, and identity hash tests.
- `tests/test_talent_round2b_artifacts.py`: real compact-manifest and CSV/NPZ corruption tests, including every identity/status/count field and every active parameter family.
- `AGENTS.md`: v2 inventory, compact evidence, aggregation, and production-gate contracts.
- `codex_round2_report.md`: appended correction note; Round 2 did not persist empirical calibration evidence, and its actual JSON/CSV byte counts were 29,696/7,360.
- New durable local evidence: `talent_example_inventory_local_round2b.{json,csv}` and `round2b_cpu_act_smoke_final/`.

## Fail-closed contracts

### Inventory and binding

The path-independent `inventory_hash` covers the sorted scientific regression records and excludes timestamps/output paths. Each record has its own recomputable hash. A production inventory requires mode/claim production, exactly 100 unique valid regression records, no metadata/duplicate/invalid errors, nonempty official partitions, positive encoded width, finite source data, and valid frozen-seed roles. Every frozen seed must have nonempty screen roles, an attainable α=0.1 additive rank, positive screen-validation target variation, and minimally feasible screen-train size/variation.

Before resume validation, the runner loads and recomputes the inventory hash, requires the exact inventory-root directory identity, and rehashes every current source file. A same-basename alternate directory or changed array cannot return stale artifacts. Inventory-free smoke requires the explicit `--smoke-without-production-inventory` flag and is permanently nonproduction.

### Compact reconstruction and empirical evidence

The NPZ persists ordered fit-pool and test IDs. Validation reconstructs official train/validation roles from their counts, regenerates the exact sklearn 75/25 membership/order with the canonical seed helper, rebuilds a real `TalentOobBenchmarkManifest`, and recomputes its hash and every row hash/count.

Empirical additive now persists ordered calibration IDs, labels, single-center calibration predictions, absolute scores, rank, attainability, and the single test center. Validation recomputes the Decimal rank, selected score, calibration coverage, row hashes, fit count, deep clone/template identity, and exact bitwise `center_test ± q` bounds. The α=0.7, n=9 binary-float counterexample is covered: the canonical rank is 3 while the duplicate float expression incorrectly yields 4. At α=0.1, n=8 is typed unattainable and n=9 is attainable at rank 9.

### Scientific identity and diagnostics

The manifest/audit/CSV/NPZ bind inventory, dataset record, source/preprocessing, global scientific protocol, selected learner configs, execution/dependencies, code bundle, artifact schema, and artifact generation. Recorded dependency versions include pandas, NumPy, scikit-learn, XGBoost, quantile-forest, and pyGAM. Component hashes are normalized to `sha256:<hex>`.

Per-method masks distinguish shared center, epistemic radius, aleatoric, and empirical single-center consumption. Empirical additive has all shared hashes inactive/null. Runtime assertions restore literal shared components for the six OOB methods and bitwise PCS+/PCS or CLEAR+/CLEAR equivalence when beta is zero.

All seven methods store ordered calibration covered-bit evidence and scalar count/coverage/status. Dataset-seed CSVs include strict method-versus-PCS differences and ratios with typed zero-denominator status. The required pointwise-width-ratio-first summaries remain separately named. Incremental summaries include completed-key/seed counts, finite counts, mean, sample SD, SE, q05/q25/q50/q75/q95, and status-count JSON, while the report lists exact completed/missing/invalid/unexpected/in-progress keys.

## Adversarial evidence

- 1,000 copied low-B smoke directories with one repeated audit key: `exact_expected_key_set=false`, 1,000 missing expected keys, duplicate audit keys surfaced, `full_suite_complete=false`.
- Exact synthetic 100 datasets × 10 seeds: exact key equality is recognized without copying scientific arrays, but smoke/low-B identity and the Round 3 gate keep the full-suite claim false.
- Source mutation after inventory: binding fails with the exact changed file list; a stored inventory-hash edit is rejected after recomputation.
- Empty official validation, constant screen targets, and unattainable small calibration roles are inventory-invalid with dataset/seed reasons.
- Malformed audits, failure-only directories, noncanonical/in-progress directories, wrong directory/audit keys, failure markers beside complete triplets, and invalid extras are surfaced.
- Real compact artifact corruption tests cover row counts, RNG seed, config version, row hashes, every CSV identity/status/count class, active q/gamma/lambda/beta values, empirical rank/scores/rows/q/bounds/config, covered bits, candidate failure, and consumption masks.
- Finite input that overflows derived RMSE is rejected rather than serialized as finite performance.

## Durable local smoke evidence

Command used one-thread BLAS and the explicit local-development inventory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python \
  notes/unified-uq/talent100/talent_oob_benchmark_runner.py \
  --dataset-dir /root/repos/TALENT/example_datasets/cpu_act \
  --seed 777 \
  --output-root notes/unified-uq/talent100/round2b_cpu_act_smoke_final \
  --prefix talent_round2b_smoke \
  --b-ep 20 --b-al 10 --n-jobs 1 \
  --max-encoded-bytes 1073741824 --smoke \
  --inventory-json notes/unified-uq/talent100/talent_example_inventory_local_round2b.json \
  --resume-policy overwrite-all
```

Status: seven rows, 92.705 seconds. Phase seconds were load/split 0.053, center screen 4.894, empirical additive 0.424, shared B_ep bundle 9.702, aleatoric screen 8.185, aleatoric fit/predict 55.894, and seven policies 12.539. XGBoost won the center screen at R² 0.9842303021; ExpectileGAM won the aleatoric screen at RMSE 2.1323497632. All nine plus three candidates succeeded.

The 6,553-row pool split into 4,914 fit and 1,639 calibration rows; official test remained 1,639 rows with 21 features. Empirical additive used one clone, count 1,639, rank 1,476, q 3.7991561889648438, and calibration coverage 0.9005491153.

Independent validation returned `(True, "ok")`. Maximum reconstructed CSV metric discrepancy was `3.552713678800501e-15`; calibration-coverage discrepancy and pointwise-ratio-array discrepancy were both exactly `0.0`.

Identities:

- inventory: `sha256:8750a57f615d52439e05dd6d0ca33bc1f2a8dded93535dc09351bb59a4583a6f`
- dataset inventory record: `sha256:9aad0ab03ee328c1b9d6aa94b9ec605ec8292012652eaf193da1b074cd03e84f`
- manifest: `sha256:9a8113aa65813db7b788211d00b14990674c6e09c69e39a019f8dfec1be7411d`
- scientific config: `sha256:0e0cbeb783e5a6a7ab3e5f09cb31e55a7795b1b7049f415160f7491eb2672611`
- execution config: `sha256:16784581afc375cc0a4a55f93b753416e6df7fad0976197bf710fd6cfc252c41`
- code bundle: `sha256:7a9f62c6837122480b4426fb0fdbc9cec34ffb7d0dc580e5e5b36e1c0f742098`

Artifact bytes/SHA256:

| Artifact | Bytes | SHA256 |
|---|---:|---|
| arrays NPZ | 317,911 | `080e3a3cdeff3c19e1af92b39fcd6b7c55fc9b135313a613f7ad17e0c7573337` |
| audit JSON | 73,533 | `497cea73c1250a3d6e3a94c191ed7760583a040f9271d984675972fe6de87ac6` |
| rows CSV | 15,710 | `f9decb90eb51f3fb68f76abfe9eaf9eb6437fc854c0adc783f29621add4e51e2` |

Partial aggregation independently revalidated one completed key and seven rows, listed seeds 778–786 as missing, found no invalid/unexpected/mixed artifacts, and reported `production_inventory=false`, `production_artifacts_ok=false`, `round3_streaming_gate_satisfied=false`, and `full_suite_complete=false`. This is implementation evidence only, not low-B scientific evidence.

## Test and static-check evidence

- Targeted Round 2B and real-artifact suites passed, including 54 real compact-artifact reconstruction/corruption cases.
- Requested full command: `201 passed, 1 warning, 4,059 subtests passed in 174.29s`. The warning is the pre-existing sklearn coordinate-descent convergence warning in the screening acceptance test.
- `py_compile` passed for all changed Python modules/tests.
- `git diff --check` passed.
- `ruff` is not installed in the shell/project/Hermes environments; `ruff check` could not run.

## Remaining blockers

1. Round 3 streaming/memmap/model-discarding equivalence is not implemented. Current in-memory center and aleatoric collections remain unsafe for production scale; the runner and aggregate full-suite gates stay closed.
2. The real SCF TALENT root has not been accessed. A production v2 inventory of exactly 100 valid regressions, real resource tiers, and overlap/source evidence remain unavailable.
3. No B_ep=1000/B_al=100 production TALENT job, SCF profile, Slurm bundle, submission, or `/scratch` artifact exists.

No low-B result in this report is a scientific performance claim.
