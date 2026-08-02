# SCF all-17 aligned OOB benchmark audit

Date: 2026-07-12; updated 2026-07-13 with Slurm accounting

Archive audited: `results_for_hermes.tar.gz`

- SHA256: `e23e007a6ef070819831595c865cc89972e480e6e6bbcb0e969daf680ad9e32c`
- Archive size: 145,264,458 bytes
- Protocol: `aligned_two_stage_oob_v1`
- Jobs: 17 datasets × 10 seeds = 170
- Methods per job: 6; metric rows: 1,020
- B_ep=1000, B_al=100; uncapped; seeds 777–786

## Bottom line

These results are internally valid for the executed tasks: 16 full-feature datasets plus a five-feature computer ablation. I found no missing jobs, corruption, stale artifacts, interval crossing, nonfinite metrics, hash mismatch, compact-reconstruction failure, or evidence that a smoke/capped configuration leaked into production. However, the computer loader's five-feature restriction does not match the original PCS experiment and was not an intended benchmark decision; rerun computer with all 21 columns before calling this a clean all-17 main result.

The strongest empirical result is robust for the executed tasks: CLEAR has a better test interval score than PCS-UQ on 159/170 paired dataset-seeds and a lower dataset-mean interval score on all 17 executed tasks. Excluding the misconfigured computer task, CLEAR still wins 149/160 paired runs and all 16 dataset means, with a median paired improvement of 3.20%. Thus the computer rerun is necessary for a clean benchmark table but is unlikely to overturn the main CLEAR-vs-PCS conclusion.

The main concerns are methodological rather than computational failure:

1. Aleatoric learner screening is unstable and is optimized for median RMSE rather than calibrated tail quality. Insurance seed 780 is the clearest failure mode.
2. CLEAR+ is mostly dormant: beta=0 in 147/170 jobs. Its empirical gains are concentrated in a few datasets and generally small.
3. Seed-specific test response-range normalization is noisy on QSAR, superconductor, and insurance and should not be used as the primary cross-seed summary.
4. The computer task was accidentally restricted to the first five `importances.csv` features. The original PCS experiment uses all 21 columns; existing computer rows are a valid five-feature ablation, not the intended main benchmark.
5. Slurm accounting shows large memory overrequests and 14 cumulative preemption/requeue records; resource tiers can be tightened substantially.

## 1. Integrity and protocol audit

Independent checks:

| Check | Result |
|---|---:|
| Expected/observed metric rows | 1,020 / 1,020 |
| Unique dataset-seed-method keys | 1,020 |
| Missing or failed jobs | 0 |
| NPZ interval reconstruction max error | 0.0 |
| Manifest/test-hash mismatches | 0 |
| Nonfinite/crossed intervals | 0 |
| Package-version sets | 1 |
| Minimum epistemic OOB count over all rows/jobs | 294 |
| Minimum aleatoric OOB count over all rows/jobs | 13 |
| Metric recomputation max discrepancy | < 6e-11 |
| Collector-summary max discrepancy | < 3e-11 |
| beta=0 identity failures | 0 |

Every audit reports `row_cap=null`, `row_cap_policy=uncapped`, B_ep=1000, B_al=100, and the intended two-stage OOB claim. All 170 jobs used the same Python/package environment.

Minor schema debt: additive OOB's calibrated constant half-width is correctly reported as `q` in the CSV, but serialized under `gamma` in the compact NPZ/audit parameter map. Reconstruction is exact, so this does not affect results; rename it in a versioned future schema to avoid downstream confusion.

## 2. Statistical results

Dataset-level macro summaries (each dataset weighted equally):

| Method | Mean coverage | Mean absolute deviation from .90 | Mean interval-score rank | Best/tied datasets | Median score ratio vs PCS | Median width ratio vs PCS |
|---|---:|---:|---:|---:|---:|---:|
| Additive OOB | .9027 | .0036 | 5.88 | 0 | 1.162 | 1.021 |
| PCS-UQ OOB | .9071 | .0071 | 4.06 | 0 | 1.000 | 1.000 |
| PCS-UQ+ OOB | .9063 | .0066 | 3.18 | 1 | .992 | .955 |
| CLEAR OOB | .9064 | .0065 | 1.29 | 13 | .974 | .969 |
| CLEAR+ OOB | .9062 | .0062 | 1.06 | 16 | .974 | .969 |
| CLEAR-A OOB | .9063 | .0068 | 4.47 | 0 | 1.028 | 1.020 |

Interpretation:

- **CLEAR vs PCS-UQ:** CLEAR wins interval score on 159/170 paired seeds. Median paired relative improvement: 3.33%. Average coverage difference: -0.00070. This is not coming from one dataset.
- **CLEAR+ vs CLEAR:** 147 exact ties because beta=0. It improves score on 17/170 seeds, with positive beta in 23. Dataset-mean improvements are visible on concrete, insurance, powerplant, and QSAR; only insurance is substantial.
- **PCS-UQ+ vs PCS-UQ:** 65 exact ties; it improves score on 97/170 seeds and uses positive beta in 105. Median paired score improvement is only 0.35%, while mean coverage falls by 0.00084. Concrete loses 0.0087 coverage on average, so the tuning is trading coverage for score there.
- **Additive OOB:** best nominal calibration on average, but worst interval score on all 17 dataset means. This is coherent: constant-width intervals are inefficient under heteroskedasticity.
- **CLEAR-A:** never wins a dataset. It is a useful ablation but not competitive, and it is fragile when the selected quantile family has poor tail geometry.

No method has dataset-mean coverage below .89. Individual seeds do dip lower, mostly on small test sets: the global minima are .8495 for additive/PCS+ on concrete seed 784 (n_test=206), .8592 for PCS on the same split, and .8641 for CLEAR. This looks like split variability, not systematic all-seed undercoverage.

The earlier one-seed airfoil undercoverage did not persist: mean coverage is .9066 additive, .9219 PCS, and .9266 CLEAR across the ten paper seeds.

## 3. Suspicious behavior and diagnosis

### 3.1 Insurance CLEAR-A explosion is real, not file corruption

Insurance CLEAR-A has mean scaled width .765 and score 46,677, versus CLEAR scaled width .256 and score 21,517. The main outlier is seed 780:

- selected aleatoric learner: QXGB;
- screening median-RMSE: QXGB 4,418, ExpectileGAM 4,538, QRF 4,559;
- CLEAR-A gamma: 26.31;
- test coverage: .933;
- mean width: 3.30 times the seed-specific test response range;
- interval score: 196,104.

The QXGB aleatoric shape is extremely asymmetric on the OOB pool: median lower-side deviation is about 571 versus 6,157 on the upper side, and the 99th percentile side-ratio is 111. Calibration correctly compensates by choosing a huge gamma. Thus the giant width is an honest consequence of a tail-poor model chosen using a center-RMSE screening metric.

CLEAR avoids the explosion because its epistemic component supplies width where the lower QXGB component collapses. This is evidence for the hybrid, but also evidence that aleatoric screening should use a tail-aware loss (pinball/interval score or cross-fitted calibration performance), not only signed-residual median RMSE.

### 3.2 Screening choices are often near-ties

Examples:

- Naval center winner margins are 3e-8 to 1e-6 in validation R²; RF versus ExtraTrees switching is arbitrary at practical precision.
- Superconductor center margins are typically 3e-4 to 1e-3 and winners switch among RF, ExtraTrees, and XGBoost.
- Many aleatoric decisions differ by <0.2% RMSE, despite enormous downstream runtime differences.

Paired method comparisons remain fair because all six methods share the same selected components within each seed. However, method-selection instability increases between-seed variance and makes runtime unpredictable. For future production runs, consider a declared near-tie tolerance with a cost-aware tie-break, followed by a sensitivity check that interval quality is unchanged.

### 3.3 CLEAR+ contributes little in its current form

CLEAR+ equals CLEAR bit-for-bit in 147/170 jobs. Its nonzero-beta gains are usually tiny; the only clearly material aggregate gain is insurance (score 21,517 → 21,064). This is not a bug—the selected optimum is legitimately beta=0—but it means CLEAR+ currently adds conceptual complexity for little statistical benefit. Its search consumes 0.581 of the 0.693 total policy-calibration job-hours (median 6.45 seconds/job, maximum 60 seconds), although policy work is only about 1% of the full benchmark runtime; dropping it would simplify more than accelerate the run.

### 3.4 Test-range scaling is unstable

The response range is calculated separately on each seed’s test split. Its across-seed coefficient of variation is:

- QSAR: 49%;
- superconductor: 14%;
- insurance: 11%;
- airfoil/elevator: about 5%.

This injects artificial variance into `mean_width_scaled`. It does not affect within-seed rankings because all methods share the denominator, but it can distort averages across seeds. Prefer raw interval score, paired score ratios, or normalization by one fixed full-dataset/training-pool scale declared before test evaluation.

## 4. Comparison with pilot and original PCS artifacts

The production run broadly validates the four-dataset pilot. Computer width is almost unchanged despite removing the 5,000-row cap (pilot PCS .1140 vs production .1141), but both runs used the same unintended five-feature computer loader. The single-seed airfoil/concrete coverage swings disappear when averaged over ten seeds.

Against the old B=1000 original-PCS reconstruction:

- airfoil width ratio: 1.00;
- concrete: 1.02;
- energy: 1.00;
- debutanizer: 1.00;
- insurance: 1.01;
- parkinsons: 1.00;
- computer: **1.72**;
- naval: **0.59**, with aligned coverage .900 versus the incomplete old run’s anomalous .980;
- superconductor: .81.

The computer discrepancy is explained by preprocessing/learner selection, not SCF execution—but the preprocessing choice was wrong for the intended main benchmark. The original PCS runner loads all 21 columns (`X_df.to_numpy()`) and uses `importances.csv` as subgroup metadata. Our pilot loader instead retained the first five importance-ranked columns (`freeswap`, `runqsz`, `freemem`, `vflt`, `fork`), and production inherited that special case; RandomForest then won all ten screens instead of XGBoost. Keep the present computer results only as a labeled five-feature ablation and rerun computer with all 21 columns. The other 16 datasets use every column in their stored `X.csv` files.

The naval old comparison is not a credible parity target: it had only six completed seeds, legacy binary calibration, different selected learners, and extreme .98 coverage. The new ten-seed result near .90 is internally coherent with direct score-quantile calibration.

## 5. Runtime analysis

The 170 jobs consumed 67.85 summed wall-clock job-hours, corresponding to 542.8 nominal allocated CPU-hours at 8 CPUs/job. Phase shares:

| Phase | Job-hours | Share |
|---|---:|---:|
| Aleatoric B_al fitting/prediction | 45.28 | 66.7% |
| Shared center bundle | 20.51 | 30.2% |
| Aleatoric screening | .90 | 1.3% |
| Policy fitting/evaluation | .69 | 1.0% |
| Center screening | .33 | .5% |
| Load/split | .02 | <.1% |

Largest datasets by summed job-hours:

| Dataset | Sum hours | Median minutes/seed | Maximum hours |
|---|---:|---:|---:|
| Superconductor | 33.08 | 204.1 | 5.74 |
| Diamond | 7.19 | 41.2 | .99 |
| Naval | 6.20 | 36.8 | .73 |
| Protein | 5.53 | 31.9 | .90 |
| QSAR | 4.50 | 30.2 | .70 |
| Miami housing | 2.98 | 13.3 | .42 |
| Kin8nm | 2.02 | 10.7 | .24 |

Superconductor alone consumed 48.8% of total summed wall time. Its aleatoric QRF fitting dominates.

Selected aleatoric family totals:

| Family | Jobs | Summed wall-hours | Aleatoric-fit hours | Median total minutes |
|---|---:|---:|---:|---:|
| QRF | 57 | 46.77 | 33.42 | 15.46 |
| ExpectileGAM | 103 | 19.90 | 11.77 | 5.67 |
| QXGB | 10 | 1.18 | .09 | 10.48 |

These are workload-confounded, but QRF is plainly the main scaling bottleneck. On superconductor, where all seeds use QRF aleatoric models, matched center-family comparisons show `low` nodes are roughly 2.0–2.2× slower than `jsteinhardt` nodes:

| Center | jsteinhardt mean h | low mean h | ratio |
|---|---:|---:|---:|
| XGBoost | 1.68 | 3.75 | 2.23 |
| ExtraTrees | 1.77 | 3.52 | 1.99 |
| RandomForest | 2.37 | 5.16 | 2.17 |

This supports listing `jsteinhardt`/other preemptible group partitions before relying on old low-partition nodes.

Center-family runtime also confirms the nested-ensemble cost problem: RF is selected in 30 jobs and consumes 10.91 center-bundle hours, while XGBoost is selected in 113 jobs and consumes 4.01. The comparison is workload-confounded, but native-RF sensitivity remains worthwhile.

### Runtime optimization priorities

1. Run a QRF-vs-QXGB/Expectile sensitivity on superconductor and QSAR before changing defaults. QRF’s median-RMSE advantage is often tiny, while its bootstrap cost is huge.
2. Change aleatoric screening to a tail-aware metric; optionally use a declared near-tie tolerance and choose the cheaper candidate inside it.
3. Run the proposed native-RF sensitivity on naval/protein/superconductor, and on computer only if the corrected all-21-feature screen still selects RF.
4. Prefer fast preemptible `jsteinhardt`-class nodes; keep jobs requeue/resume-safe.
5. Only then test B_al reductions (100→50) because B_al already yields a global minimum of only 13 OOB predictions for one row.

## 6. Slurm RAM and CPU accounting

Accounting source: `scf_sacct_raw.psv.gz`, SHA256 `5053b3b349da23e12fa518046d00d721be9f370931c2289c838202f48f8f1237`. All 170 audit jobs matched one completed parent record and one `.batch` record, with consistent node/partition metadata and nonmissing MaxRSS.

Overall MaxRSS:

| Statistic | GiB |
|---|---:|
| Minimum | .23 |
| Median | 1.50 |
| 90th percentile | 17.69 |
| Maximum | 61.25 |

The memory maxima are highly concentrated:

| Dataset / selected center | Median MaxRSS | Maximum MaxRSS | Current request |
|---|---:|---:|---:|
| Protein / RandomForest | 53.47 GiB | 61.25 GiB | 96 GiB |
| Superconductor / ExtraTrees | 36.30 GiB | 36.31 GiB | 192 GiB |
| Superconductor / RandomForest | 27.38 GiB | 27.51 GiB | 192 GiB |
| Superconductor / XGBoost | 5.48 GiB | 5.65 GiB | 192 GiB |
| Naval (all centers) | 13.82 GiB | 16.62 GiB | 96 GiB |
| QSAR | 11.87 GiB | 12.53 GiB | 96 GiB |
| Diamond | 7.81 GiB | 12.35 GiB | 96 GiB |
| Computer five-feature ablation | 8.27 GiB | 8.43 GiB | 96 GiB |

No job exceeded 64 GiB; only protein exceeded 48 GiB. The existing 96/192-GiB tiers are wasteful and reduce scheduling options. For an unchanged rerun, use approximately:

- 32 GiB for all ordinary datasets except protein;
- 80 GiB for protein;
- 64 GiB for superconductor.

These recommendations retain roughly 25–75% headroom over observed maxima. MaxRSS comes from Slurm's `.batch` step and may not perfectly represent instantaneous aggregate cgroup memory on every configuration, so retain this headroom and validate the first run of each new tier. Keep the first all-21-feature computer rerun at a more conservative request (for example 64 GiB) until its selected learner and MaxRSS are measured.

CPU accounting needs a preemption caveat. Fourteen records—eight insurance, four superconductor, and two diamond, all on `mooney`/`jsteinhardt`—contain an extra 4,090–4,235 seconds of cumulative Slurm elapsed time, a pattern consistent with suspension/requeue. The audit phase timers describe the successful final attempt, while `sacct` aggregates the job record. Across all records, weighted apparent CPU efficiency is therefore only 65.9%. Restricting to the 156 clean records with <60 seconds scheduler overhead gives:

- weighted CPU efficiency: 80.8%;
- median CPU efficiency: 80.8%;
- median scheduler overhead for all jobs: 10.6 seconds.

The preemptible strategy appears to have worked as intended but had a visible cost on those 14 tasks. Among clean jobs, the weakest CPU utilization is kin8nm/MLP (~37.7%), computer/RF (~50.6%), and concrete (~58.2% mean); these deserve 4-vs-8-CPU timing tests. QSAR, parkinsons, protein, and superconductor generally use eight CPUs effectively.

## Generated audit artifacts

Directory: `notes/unified-uq/results_for_hermes_analysis_e23e007a/`

Notable files:

- `integrity_summary.json`
- `integrity_issues.csv`
- `dataset_method_recomputed.csv`
- `paired_difference_summary.csv`
- `method_rankings.csv`
- `coverage_seed_stability.csv`
- `parameter_summary.csv`
- `selection_by_dataset.csv`
- `screening_margins.csv`
- `insurance_seed_diagnostics.csv`
- `runtime_jobs.csv`
- `runtime_by_dataset.csv`
- `runtime_by_node.csv`
- `runtime_by_model.csv`
- `runtime_top30.csv`
- `accounting_summary.json`
- `accounting_jobs.csv`
- `accounting_by_dataset.csv`
- `accounting_by_node.csv`
- `accounting_by_partition.csv`
- `accounting_by_center.csv`
- `accounting_by_aleatoric.csv`
- `accounting_by_model_pair.csv`
- `accounting_top30_memory.csv`
- `accounting_bottom30_cpu_efficiency.csv`
- `merge_sacct.py`
- `collect_scf_sacct.sh`
