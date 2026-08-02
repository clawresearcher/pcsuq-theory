# PCS-UQ marginal coverage discrepancy requirements

Date: 2026-07-04

Anthony noticed that the local PCS-OOB / PCS+-OOB results, and possibly non-OOB PCS/PCS+ results, may not recover the near-nominal average marginal coverage reported in the PCS-UQ paper.

Hermes checked the artifact alpha columns after Anthony's comment. Both current local artifacts below use `alpha=0.1`, so the nominal target is **0.90**, not 0.95.

Verified local OOB aggregate from `notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv_raw.csv`:

- PCS-OOB marginal coverage: about `0.925123` simple mean, `0.924033` test-sample-weighted.
- PCS+-OOB marginal coverage: about `0.919911` simple mean, `0.919677` test-sample-weighted.

Verified local split/non-OOB aggregate from `notes/pcsuq-plus/real_all17_raw.csv`:

- PCS marginal coverage: about `0.900043` simple mean.
- PCS+ marginal coverage: about `0.901771` simple mean.

So the immediate discrepancy is not undercoverage relative to 95%; it is **OOB overcoverage relative to a 90% target**, while the split/non-OOB artifact appears essentially on-target. This may still indicate the local OOB PCS-UQ implementation/protocol is too conservative or differs from the PCS-UQ paper/source.

## Required Codex debugging round

Use systematic debugging. Do not patch first. Establish root cause.

Questions to answer:

1. What exact target coverage and alpha did the PCS-UQ paper regression table use? Verify from TeX and original scripts.
2. What exact coverage did original PCS_UQ source/artifacts report for PCS/OOB PCS on the 17 datasets? Find table-generation or result artifacts if present.
3. Does local non-OOB PCS under-cover too, or is this specific to OOB PCS?
4. Does the discrepancy persist on one small dataset/seed when comparing original `PCS_OOB` directly against local `PCS_Regression` OOB using the same split, same selected model(s), same bootstrap count, same alpha, and same max-sample rule?
5. Is alpha/quantile semantics wrong? Check all formulas involving `alpha`, `1-alpha`, adjusted conformal quantiles, `ceil((n+1)*(1-alpha))/n`, gamma search, finite-sample correction, and endpoint inclusivity.
6. Are OOB predictions used incorrectly? Check in-bag/OOB masks, rows with no OOB predictions, aggregation over OOB bootstraps, calibration scores, and whether in-sample predictions leak into calibration.
7. Is model-selection/protocol mismatched? Check train/test split seeds, internal train/val split, selected models/top-k, bootstrap resampling, training on full train pool after selection, and cap-at-5000 behavior.
8. Is the local evaluation metric mismatched? Check whether coverage is evaluated on full test set vs capped test, whether y scaling/range matters only for width, and whether dataset list/order differs.
9. Is `n_boot=100` too low relative to paper `n_boot=1000` in a way that affects coverage materially? Test cheaply on 1-2 datasets if needed, but do not launch an all-dataset heavy run.

## Source paths

Local repo:
- `/root/repos/pcsuq-theory-private/regression.py`
- `/root/repos/pcsuq-theory-private/notes/pcsuq-plus/oob_paper_repro.py`
- `/root/repos/pcsuq-theory-private/notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv_raw.csv`
- `/root/repos/pcsuq-theory-private/notes/pcsuq-plus/round4_oob_repro_uv_nboot100_report.md`
- `/root/repos/pcsuq-theory-private/notes/pcsuq-plus/real_all17_raw.csv` if present

Original PCS_UQ repo:
- `/root/repos/PCS_UQ/experiments/scripts/run_regression_exp.py`
- `/root/repos/PCS_UQ/experiments/scripts/agg_results.py`
- `/root/repos/PCS_UQ/experiments/configs/regression_consts.py`
- `/root/repos/PCS_UQ/experiments/configs/regression_configs.py`
- `/root/repos/PCS_UQ/src/PCS/regression/pcs_oob.py`
- `/root/repos/PCS_UQ/src/metrics/regression_metrics.py`
- any original results/artifacts under `/root/repos/PCS_UQ/experiments/results/` or similar

TeX/reference:
- `/root/.hermes/user-files/pcsuq-clear-reference-tex/reference_tex/pcsuq/sections/regression_results.tex`

## Desired deliverables

- A report under `notes/pcsuq-plus/round5_pcs_coverage_discrepancy_report.md`.
- Optional lightweight diagnostic script under `notes/pcsuq-plus/pcs_coverage_diagnostic.py`.
- If a root cause is found, propose the minimal fix and validation plan, but do not run a huge all-dataset benchmark in the same round.
