# Kin8nm Table S2 discrepancy forensics

Date: 2026-07-14

## Bottom line

The exact provenance of the paper's 0.256 has **not** been recovered. The evidence does, however, narrow the discrepancy substantially:

1. It is not a different Kin8nm feature set, an external-test-row mismatch in the same-seed PCS comparison, or test-response normalization. The PCS and TALENT feature rows agree exactly; the responses agree to at most `2.22e-16`; and same-seed original capped and aligned uncapped PCS artifacts use exactly the same test row IDs and responses.
2. It is not explained by using fewer bootstraps. The observed capped widths decrease as B grows: 0.3341 at B=50 (one seed), 0.2969 at B=100 (five seeds), and about 0.271 at B=1000. Lower B moves away from 0.256 and also overcovers.
3. The 0.220-to-0.271 change is not a simple increase in raw bootstrap dispersion. The capped original-class run has a **36.5% smaller** raw epistemic band than the aligned uncapped run, but a **92.5% larger** calibration multiplier. Their products make the capped final interval 22.2% wider in raw units.
4. Both the pool cap and the MLP/bootstrapping contract are numerically important. A fixed-MLP B=200 cap ladder lowers mean scaled width from 0.2819 at 5,000 rows to 0.2651 at 6,553 rows. At the paper's B=1000, changing only the same seed-777 MLP from the repository's 64 hidden units to scikit-learn's default 100 hidden units lowers width from 0.2791 to 0.2477, bracketing 0.256. Increasing `max_iter` from 200 to the historical 5,000 has exactly zero effect in the B=200 probe because all fits stop by iteration 75.
5. The paper and repository do not provide one frozen, self-consistent provenance record. The paper says default ML hyperparameters, a small 10% model-selection validation set, B=1000, and does not disclose a cap. The colocated repository source uses a 64-unit MLP, a 25% screening split, B=1000, and a post-split 5,000-row cap. Git history shows an earlier 100-unit/`max_iter=5000` MLP and that the cap implementation changed during 2025-03-06--07.

The strongest defensible conclusion is therefore that **Kin8nm is highly sensitive to undocumented protocol lineage—especially the MLP definition and bootstrap/estimator RNG contract—with the 5,000-row cap contributing a smaller but real shift**. Several plausible configurations land near 0.256, so numerical proximity alone cannot identify which produced the paper table.

Full configuration rows are in `evidence.csv`; the planned probe rows are in `probes.csv`. Two concurrently produced, self-describing supplements are `probes_default100.csv` (three-seed B=200 endpoints) and `probe_default100_b1000_seed777.csv`.

## Existing-artifact evidence

| Configuration | Cap | Seeds / B | Coverage | Raw mean width | Scaled mean width | Gamma | Mean raw band |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paper Table S2 | not disclosed | 10 unspecified / 1000 | 0.905 | unavailable | 0.2560 | unavailable | unavailable |
| Checked-in repository aggregate | 5000 | 777--786 / 1000 | 0.9045 | 0.3740 | 0.2710 | unavailable | unavailable |
| Original class, current environment | 5000 | 777--778 / 1000 | 0.9021 | 0.3713 | 0.2722 | 3.7610 | 0.0987 (inferred) |
| Aligned PCS | none (6553) | 777--786 / 1000 | 0.9043 | 0.3038 | 0.2201 | 1.9541 | 0.1555 |
| Independent TALENT ordering | none (6553) | 777--786 / 1000 | 0.9013 | 0.3042 | 0.2201 | 1.9548 | 0.1556 (inferred) |

The aligned final-width quantiles, averaged across seeds, are q05 0.2478, q25 0.2726, median 0.2975, q75 0.3271, and q95 0.3822 in raw response units. Its mean test-center RMSE is 0.09425. The two available capped B=1000 original-class rows have mean/median raw final widths 0.3713/0.3629. Their final width is exactly `gamma * raw_band`; the reported raw-band mean is inferred from that identity because the historical CSV did not retain predictions or centers.

The independent TALENT result is especially useful: despite a different source row order and hence different 80/20 rows for every same-numbered seed, it reproduces 0.2201. The test-set overlap with PCS is only 18.4%--21.2% (mean 20.0%). This makes a lucky set of PCS test rows an implausible explanation of the uncapped result.

## Dataset, feature, and split identity

- The two PCS Kin8nm copies under `experiments/data/data_kin8nm` and `experiments/data/regression/data_kin8nm` are byte-identical: X SHA-256 `a5d4e353a2153d6f52755677c792355dcb5c468cd4bf6a5d60b0e095a3ac83b5`, y SHA-256 `593c7059fc77c5143321281a8e37ee7dca6e8b8b89b25eed00d4b1718bc65da1`.
- PCS has 8,192 rows and exactly eight float64 features, `theta1` through `theta8`, with no missing or nonfinite values. No feature scaling is applied.
- TALENT and PCS have the same feature names/order and exact feature-row multiset hash `sha256:f29034df5d9ae4b510579375268cb4befd27cdc61d958e86d566ce3af5496060`. After matching by feature row, 7,529/8,192 targets are bit-identical and every target is within `2.22e-16`. Thus the canonical exact-hash validator labels the joint rows unequal, but the difference is only last-bit CSV/NPY parsing, not a scientifically different target.
- For every seed 777--786, reconstructing sklearn's PCS split and comparing against the aligned NPZ gives exact equality of `test_row_ids` and `y_test`. In particular, seed-777 and seed-778 response ranges are 1.33911805 and 1.389680737 in both capped original and uncapped aligned artifacts. Since the source caps after the external split, the cap never changes the external test rows.
- TALENT concatenates official train/validation/test partitions before applying the seeded 80/20 split. Its row order differs from the PCS CSV, so same-numbered seeds deliberately do not mean the same rows. Kin8nm has no missing cells, so TALENT's role-fitted numeric imputation performs no effective transformation.

## What changes the width

### Component decomposition

For the existing B=1000 aggregates:

| Quantity | Capped original (2 seeds) | Uncapped aligned (10 seeds) | Capped / aligned change |
|---|---:|---:|---:|
| Mean raw bootstrap band | 0.09871 | 0.15548 | -36.5% |
| Gamma | 3.7610 | 1.9541 | +92.5% |
| Mean final raw width | 0.37126 | 0.30381 | +22.2% |
| Mean final scaled width | 0.27223 | 0.22013 | +23.7% |

This comparison mixes cap and implementation contracts, but it identifies the mechanism: the original contract produces a narrower uncalibrated ensemble and then expands it much more aggressively to cover the OOB responses.

The implementations differ in more than sample count. Original `PCS_OOB` draws bootstrap indices from global `np.random.choice` after `np.random.seed(seed)`, and every cloned MLP keeps `random_state=42`. The aligned bundle uses named `SeedSequence` streams, `Generator.integers` for indices, and an independent estimator seed for every clone. Original interval quantiles use NumPy's default linear rule and gamma is found by binary search; aligned quantiles use NumPy `higher` and calibration uses an exact direct order statistic. The probes isolate cap and MLP size within the original contract, but do not claim to apportion the remaining contract difference among these RNG/quantile/calibration changes.

### Fixed 64-unit MLP cap ladder, B=200

Across seeds 777--779:

| Pool rows | Coverage | Scaled width | Raw width | Gamma | Raw band | Center RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 5000 | 0.9125 | 0.2819 | 0.3893 | 4.0017 | 0.09729 | 0.11689 |
| 5500 | 0.9087 | 0.2741 | 0.3786 | 3.9374 | 0.09616 | 0.11447 |
| 6000 | 0.9097 | 0.2704 | 0.3735 | 3.9668 | 0.09416 | 0.11267 |
| 6553 | 0.9052 | 0.2651 | 0.3663 | 3.9143 | 0.09357 | 0.11089 |

From 5,000 to 6,553 rows, raw band falls 3.8%, gamma falls 2.2%, center RMSE falls 5.1%, and final width falls 5.9%. Cap size matters, but at B=200 the three-seed mean remains above 0.256 even without a cap.

For the same seed-777 jobs at B=200, changing only the MLP gives:

| MLP | Cap | Coverage | Scaled width | Gamma | Raw band | Center RMSE | Max iterations |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 units, max_iter 200 | 5000 | 0.9140 | 0.2958 | 4.0358 | 0.09816 | 0.11885 | 104 |
| 100 units, max_iter 200 | 5000 | 0.9201 | 0.2567 | 3.5901 | 0.09577 | 0.10072 | 75 |
| 100 units, max_iter 5000 | 5000 | 0.9201 | 0.2567 | 3.5901 | 0.09577 | 0.10072 | 75 |
| 64 units, max_iter 200 | 6553 | 0.9073 | 0.2767 | 3.9442 | 0.09396 | 0.11210 | 94 |
| 100 units, max_iter 200 | 6553 | 0.9182 | 0.2436 | 3.5380 | 0.09219 | 0.09663 | 66 |
| 100 units, max_iter 5000 | 6553 | 0.9182 | 0.2436 | 3.5380 | 0.09219 | 0.09663 | 66 |

The exact 0.2567 match is a one-seed, B=200 coincidence and is not evidence that the paper used B=200. Completed default-100 rows for seeds 777--779 average 0.24788 at cap 5,000 and 0.23587 without the cap, versus 0.28186 and 0.26514 for the 64-unit MLP. Thus the MLP change lowers the three-seed means by 0.03398 and 0.02927. This is more than large enough to create the discrepancy, but it does not reproduce 0.256 as a three-seed mean.

### Bootstrap count and B=1000 discriminators

Existing capped 64-unit results move monotonically downward in the available aggregates: B=50 seed 0 is 0.3341; B=100 seeds 0--4 average 0.2969 with coverage 0.9267 and gamma 4.2421; B=1000 is about 0.271 with coverage about 0.904. Hence fewer bootstraps cannot explain why the paper is *narrower* than the capped B=1000 repository aggregate.

The planned B=1000 discriminator used seed 777, all 6,553 pool rows, the 64-unit MLP, and the original RNG/calibration contract. It produced coverage 0.8999, raw width 0.35450, scaled width **0.26473**, gamma 3.7204, raw band 0.09529, and center RMSE 0.11207.

This permits a clean same-seed decomposition. Relative to the existing capped original-class seed-777 result, removing the cap lowers width from 0.27905 to 0.26473, a change of -0.01433 (-5.1%). The aligned uncapped seed-777 width is 0.22694, leaving another 0.03778 attributable to the combined implementation contract. On this seed, the cap accounts for 27.5% of the total 0.05211 capped-original versus aligned gap; it is real but not sufficient.

A separately initiated local job was already running when discovered and was not interrupted. It held seed, test rows, cap=5,000, B=1000, and the original contract fixed, changing only to the paper-default 100-unit MLP. It produced coverage 0.9128, raw width 0.33175, scaled width **0.24774**, gamma 3.4260, raw band 0.09683, and center RMSE 0.10064. Thus same-seed B=1000 MLP definitions bracket the paper (0.24774 < 0.256 < 0.27905), and the 100-unit B=200 numerical match was indeed B-sensitive: it falls from 0.25674 to 0.24774 at B=1000. Neither current-environment MLP definition exactly reproduces the paper.

## MLP, preprocessing, versions, and source lineage

- Current repository MLP: `MLPRegressor(random_state=42, hidden_layer_sizes=(64,))`; all other parameters are sklearn defaults (`relu`, Adam, no early stopping, `max_iter=200`). It is fit directly to raw features.
- Git commit `de91a8b6` (2025-03-08) changed `MLPRegressor(max_iter=5000, random_state=42)`—100 hidden units by default—to the current 64-unit definition. The paper says the non-linear learners use default sklearn hyperparameters, which instead implies 100 units and `max_iter=200`.
- Original source screening uses an internal seeded 75/25 split and R-squared; all known Kin8nm runs select MLP. The paper describes a small 10% validation set. Fixed-MLP probes deliberately bypass model-choice ambiguity while retaining the source screening call.
- The earliest inspected regression runner already sliced the first 5,000 rows before splitting; `c74ebf98` parameterized that pre-split cap on 2025-03-06, and `d1218eb2` changed it to the current post-split cap on 2025-03-07. On Kin8nm the early form would yield only 4,000 fit rows and 1,000 external-test rows, whereas the current form yields 5,000 and 1,639. No result manifest binds Table S2 to either lineage, and the paper does not disclose a cap.
- The repository requirements pin NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.6.1, XGBoost 2.1.4, and celer 0.7.3, but requirements are not a runtime manifest. Current original-class reruns/probes use Python 3.11.15, NumPy 2.4.6, pandas 3.0.3, sklearn 1.9.0, XGBoost 3.2.0, and celer 0.7.4. Aligned runs used Python 3.12.2, NumPy 2.4.6, pandas 3.0.3, sklearn 1.9.0; TALENT used NumPy 2.4.3 with pandas 3.0.3/sklearn 1.9.0.
- On seeds 777 and 778, current-environment capped B=1000 reruns differ from checked-in widths by -0.00036 and +0.00145. This observed version/runtime drift is far smaller than the checked aggregate's 0.01497 gap from the paper, although it cannot rule out a larger shift in an unrecorded paper environment.

## Aggregation alternatives

The checked-in Kin8nm artifacts give 0.270970 under the documented metric: mean test width divided by each seed's test-response range, then averaged across seeds. Alternative calculations happen to move toward 0.256:

- mean of per-seed scaled medians: 0.264881;
- aggregate mean raw width divided by the full-dataset response range: 0.263690;
- aggregate median raw width divided by the full-dataset range: 0.257765.

The last number is close, but it is not a defensible explanation. The paper labels the statistic mean width and explicitly says test-response range. More importantly, across all 17 datasets the intended calculation has mean absolute error 0.01324 against the paper, versus 0.01791, 0.02053, and 0.03070 for the three alternatives above. The Kin8nm proximity is therefore an isolated coincidence, not evidence of a different global aggregation rule.

## Remaining uncertainty and cheapest next evidence

The missing item is provenance, not another broad simulation. The cheapest decisive evidence would be an archived paper-time Kin8nm job manifest/log or environment containing all of: source commit, seed list, cap and whether it was applied before/after splitting, B, selected model and exact MLP parameters, sklearn/NumPy versions, and bootstrap RNG implementation. Without that record, one can construct multiple numerically plausible routes to 0.256.

If no archive exists, the next compute should be narrowly chosen from the completed probe results, not another grid. A paper-era sklearn 1.6.1 rerun with the 100-unit default MLP at the documented B=1000 and the most plausible archived cap/split would test package-era reproducibility. It still could not prove that the paper used that configuration.

## Historical commands

The commands below record how the preserved CSV evidence was produced. The
one-off `probe_kin8nm.py` executable has since been removed; they are not
current reproduction instructions.

The machine had neither `conda` nor `ruff` on `PATH`; the pre-existing `.venv-pcsuq-oob` environment used for the current original-class reruns was therefore used for probes.

```bash
# Existing-artifact identity validator; outputs were temporary.
.venv-pcsuq-oob/bin/python notes/unified-uq/talent100/validate_overlap.py \
  --talent-root /root/repos/TALENT/full_benchmark_download/dataset-latest/data \
  --pcs-root /root/repos/PCS_UQ/experiments/data/regression \
  --output-json /tmp/kin-overlap-validation.json \
  --output-markdown /tmp/kin-overlap-validation.md

# Fixed current-repository MLP cap ladder.
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 .venv-pcsuq-oob/bin/python \
  experiments/table-s2/analyses/kin8nm-discrepancy/probe_kin8nm.py \
  --seeds 777 778 779 --caps 5000 5500 6000 6553 --n-boot 200 \
  --mlp-variant repo64 --workers 6 \
  --out experiments/table-s2/analyses/kin8nm-discrepancy/probes.csv

# MLP-definition endpoints; temporary files were merged into probes.csv.
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 .venv-pcsuq-oob/bin/python \
  experiments/table-s2/analyses/kin8nm-discrepancy/probe_kin8nm.py \
  --seeds 777 --caps 5000 6553 --n-boot 200 \
  --mlp-variant paper_default100 --workers 2 --out /tmp/kin_default100.csv
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 .venv-pcsuq-oob/bin/python \
  experiments/table-s2/analyses/kin8nm-discrepancy/probe_kin8nm.py \
  --seeds 777 --caps 5000 6553 --n-boot 200 \
  --mlp-variant legacy100_max5000 --workers 2 --out /tmp/kin_legacy100.csv

# The planned B=1000 probe, justified by the cap/RNG ambiguity.
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 .venv-pcsuq-oob/bin/python \
  experiments/table-s2/analyses/kin8nm-discrepancy/probe_kin8nm.py \
  --seeds 777 --caps 6553 --n-boot 1000 --mlp-variant repo64 \
  --workers 1 --append --out experiments/table-s2/analyses/kin8nm-discrepancy/probes.csv

# A separately initiated local job was discovered already running; it was not
# modified or resubmitted. This is the exact observed command.
timeout --kill-after=1m 35m taskset -c 5 \
  prlimit --as=6000000000 --rss=6000000000 -- \
  .venv-pcsuq-oob/bin/python \
  experiments/table-s2/analyses/kin8nm-discrepancy/probe_kin8nm.py \
  --seeds 777 --caps 5000 --n-boot 1000 \
  --mlp-variant paper_default100 --workers 1 \
  --out experiments/table-s2/analyses/kin8nm-discrepancy/probe_default100_b1000_seed777.csv

# Syntax and tiny B=20 smoke (temporary output removed).
.venv-pcsuq-oob/bin/python -m py_compile \
  experiments/table-s2/analyses/kin8nm-discrepancy/probe_kin8nm.py
.venv-pcsuq-oob/bin/python experiments/table-s2/analyses/kin8nm-discrepancy/probe_kin8nm.py \
  --seeds 777 --caps 100 --n-boot 20 --mlp-variant repo64 \
  --workers 1 --out /tmp/kin8nm_probe_smoke.csv
rm -f /tmp/kin8nm_probe_smoke.csv

# Attempted, but ruff was unavailable: bash: ruff: command not found
ruff check experiments/table-s2/analyses/kin8nm-discrepancy/probe_kin8nm.py
```
