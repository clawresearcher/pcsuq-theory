# CLEAR/PCS_UQ source-audit requirements for later Codex round

Date: 2026-07-04

Anthony notes two important issues that must be handled before treating CLEAR/CLEAR+ numbers as final.

## 1. Exact CLEAR implementation gap

Anthony remembers not being able to implement exactly what CLEAR did because, at the time, there was no usable Python implementation available. We now have an official-looking CLEAR Python repo cloned at:

- `/root/repos/clear-official` (commit `9b3c0ea`)

A later Codex round should explicitly try to get around the prior implementation gap rather than only using the local simplified approximation.

Required investigation:

1. Treat the official CLEAR source as executable reference if possible, not just prose:
   - `/root/repos/clear-official/src/clear/clear.py`
   - `/root/repos/clear-official/src/experiments/benchmark_real_data.py`
   - `/root/repos/clear-official/src/pcs/train_pcs_quantile.py`
   - `/root/repos/clear-official/src/pcs/train_pcs_mean.py`
   - `/root/repos/clear-official/requirements.txt`
2. Determine whether the official pipeline can be run or partially run under a pinned env on this VPS.
3. If API drift/dependencies block full execution, document exact blockers and create a minimal equivalence harness:
   - one small dataset/seed;
   - same train/val/test split;
   - same PCS median/lower/upper inputs;
   - same residual aleatoric predictions if possible;
   - compare local CLEAR intervals/lambda/gamma to official functions.
4. Distinguish clearly between:
   - exact official CLEAR reproduction;
   - local implementation faithful to the formula but not to official model-selection/pickle flow;
   - resource-safe approximation for exploratory CLEAR+ comparisons.

## 2. Ambiguity in "average reduction in interval width"

Anthony notes that average interval-width reduction is ambiguous. Before reporting final percentage reductions, Codex should inspect PCS_UQ and CLEAR source/report-generation code to determine exactly how each paper computed and aggregated width metrics.

Required source audit:

1. PCS_UQ source paths:
   - `/root/repos/PCS_UQ/experiments/scripts/run_regression_exp.py`
   - `/root/repos/PCS_UQ/experiments/configs/regression_consts.py`
   - `/root/repos/PCS_UQ/experiments/configs/regression_configs.py`
   - `/root/repos/PCS_UQ/src/PCS/regression/pcs_oob.py`
   - any analysis/table scripts that consume experiment outputs and produce regression result tables.
2. CLEAR source paths:
   - `/root/repos/clear-official/src/experiments/benchmark_real_data.py`
   - table-generation / CSV aggregation scripts under `/root/repos/clear-official`.
   - TeX tables under `/root/.hermes/user-files/pcsuq-clear-reference-tex/reference_tex/clear/tex_tbls/pcs_cqr/standard/`.
3. Explicitly identify which denominator and aggregation each reported percentage uses:
   - ratio of overall mean widths: `(mean_width_A - mean_width_B) / mean_width_A`;
   - mean of per-dataset ratios;
   - test-sample-weighted mean of per-dataset widths;
   - simple unweighted mean over datasets;
   - NIW / normalized interval width definition and normalization denominator;
   - mean over seeds before ratio vs ratio per seed then average;
   - whether datasets are capped or full-sized at aggregation time.
4. Add a small utility or report section that prints all plausible width-reduction definitions side-by-side, with labels. Never report a single "average width improved by X%" without saying which aggregation produced it.

## Next-round instruction

Do not let Codex launch a large 5-seed/10-seed CLEAR run until this source-audit question is answered or explicitly deferred. Otherwise we may spend hours producing numbers whose denominator/aggregation does not match either paper.
