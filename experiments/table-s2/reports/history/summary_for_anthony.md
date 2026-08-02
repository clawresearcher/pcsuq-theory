# PCS-UQ+ overnight summary for Anthony

Date: 2026-07-03 CST  
Repo: `/root/repos/pcsuq-theory-private`  
Branch: `pcsuq-plus-experiments`  
No commit or push was made.

## Bottom line

PCS-UQ+ works as a constant-noise-floor / marginal-efficiency modification, but the current beta-selection rule is **not subgroup-safe**.

It consistently shortens marginal intervals and slightly improves/maintains marginal coverage, but it often worsens worst-subgroup coverage. The all-17 real-data evidence supports the concern from the two-group synthetic experiment: marginal pinball-loss beta selection can trade away conditional/subgroup coverage.

My take: do **not** present this version of PCS-UQ+ as a broadly promising PCS-UQ extension for subgroup UQ. Present it, if at all, as a useful ablation / marginal-efficiency variant unless a subgroup-aware beta objective fixes the issue.

## What was implemented

Core implementation:
- `regression.py`: added `calibration_method="multiplicative_plus"`.
  - Prediction: `mid ± gamma * (raw_half_width + beta)`.
  - beta >= 0 selected on calibration data by two-sided pinball loss after gamma is calibrated for coverage for each beta.
  - beta=0 exactly recovers ordinary PCS.
- `methods.py`: added `pcs-plus` / `pcsuq-plus`; made CLEAR lazy-import so missing `quantile_forest` does not break PCS/PCS+.
- `simulate.py`: added PCS+ kwargs and capped `--n-jobs -1` at 5.
- `plot.py`: added PCS+ style.

Experiment/report files:
- Round 1 report: `notes/pcsuq-plus/round1_report.md`
- Round 2 report: `notes/pcsuq-plus/round2_report.md`
- Main all-17 outputs: `notes/pcsuq-plus/real_all17_*`
- Beta-split outputs: `notes/pcsuq-plus/real_beta_split_*`
- Scripts: `notes/pcsuq-plus/check_pcsuq_plus.py`, `synthetic_round1.py`, `real_data_pilot.py`, `real_data_round2.py`

## Verification

Passed:
- `python -m py_compile` on touched core files and experiment scripts.
- PCS+ smoke check:
  - beta-grid `[0]` gives exactly the same gamma and intervals as PCS.
  - zero-width raw intervals get positive beta and about 0.90 calibration coverage.

Could not run:
- `ruff`: not installed.
- requested `pcsuq` conda env: `conda` not on PATH, so Codex used `/usr/local/lib/hermes-agent/venv/bin/python` 3.11.15.
- CLEAR: `quantile_forest` missing.

## Round 1 evidence

Synthetic:
- Zero-width/homoscedastic case: PCS fails with zero-width intervals; PCS+ recovers coverage with a beta floor.
- Homoscedastic bootstrap case: PCS+ improved coverage and reduced width.
- Two-group heteroscedastic case: PCS+ shortened intervals but undercovered the high-noise group (~0.875), confirming the likely failure mode.

5-dataset real pilot:
- Marginal width smaller on 5/5; marginal coverage improved on 5/5.
- Subgroup coverage worsened on 3/5; worst subgroup coverage dropped on 4/5.

## Round 2 all-17 evidence

Settings:
- 17 PCS_UQ regression datasets
- seeds 0–4 = 85 dataset/seed runs
- 80/20 train/test, train+calib capped at 5000, train/calib 50/50
- RF base model: 50 trees, `min_samples_leaf=5`, `max_features=0.33`, `n_jobs=1`
- PCS bootstraps: 20
- top 5 subgroup features via `importances.csv` / `bin_df.pkl`

Dataset-level PCS+ minus PCS:

| Metric | datasets improved | mean delta |
|---|---:|---:|
| marginal width scaled | 17/17 | -0.0225 |
| marginal coverage | 10/17 | +0.0017 |
| subgroup-average coverage | 8/17 | +0.0002 |
| worst subgroup coverage | 6/17 | -0.0086 |

Mean over dataset summaries:

| Method | marginal cov | marginal width | subgroup avg cov | worst subgroup cov |
|---|---:|---:|---:|---:|
| PCS | 0.9000 | 0.2922 | 0.9001 | 0.8485 |
| PCS+ | 0.9018 | 0.2697 | 0.9004 | 0.8400 |

Warning flag: PCS+ improves marginal width or pinball loss while worsening worst subgroup coverage for the same dataset/seed.

- Warning flags: 48/85 runs.
- Warnings appeared in 15/17 datasets.

Worst dataset-level regressions in worst subgroup coverage:
- QSAR: -0.0425
- Diamond: -0.0411
- Superconductor: -0.0356
- CA housing: -0.0325
- Airfoil: -0.0228

## Beta-split variant

Codex also tested a cheap variant on the original 5 pilot datasets where beta selection and final gamma calibration used separate splits.

Result: it helped subgroup-average coverage, but did **not** fix worst-subgroup degradation.

| Metric | datasets improved | mean delta |
|---|---:|---:|
| marginal width scaled | 4/5 | -0.0194 |
| marginal coverage | 5/5 | +0.0094 |
| subgroup-average coverage | 5/5 | +0.0079 |
| worst subgroup coverage | 2/5 | -0.0087 |

Warnings still appeared in 14/25 seed-level runs across all 5 datasets. So calibration-set overfitting is not the whole issue; the objective is still marginal.

## Interpretation

PCS+ does what it is supposed to do in homoscedastic/noise-floor failures, and it is very good at shrinking marginal intervals. But for subgroup UQ, the current objective is the wrong thing to optimize. It can choose beta/gamma combinations that improve the marginal score while shaving too much width from high-uncertainty subgroups.

This is scientifically useful but probably negative for the original hope.

## Recommended next step if continuing

Only continue if the goal is to test a **subgroup-aware beta objective**. A reasonable next round:

- choose beta by a constrained/penalized calibration objective over top calibration subgroups;
- require marginal coverage while penalizing worst-subgroup undercoverage;
- compare against PCS and maybe additive conformal / studentized baselines;
- stop if worst-subgroup coverage does not improve on at least half of all-17 datasets while preserving most of the marginal width gain.

Otherwise, stop here and treat PCS-UQ+ as a marginal-efficiency ablation, not the main PCS-UQ theory-paper direction.

## CLEAR comparison note

From the attached CLEAR TeX tables under `reference_tex/clear/tex_tbls/pcs_cqr/standard/`, CLEAR vs `PCS-EPISTEMIC` width reduction depends on which CLEAR variant is considered:

- Main CLEAR variant (a), NCIW at 95%: about 14.6% reduction by ratio of dataset means, or 13.3% as mean per-dataset reduction.
- Variant (c), NCIW at 95%: about 7.3% reduction by either aggregation.

The PCS-UQ+ all-17 run here gave about 7.7% reduction in scaled marginal width at 90% coverage, so it is comparable to CLEAR variant (c), but only about half of main CLEAR variant (a). This is not apples-to-apples: CLEAR results are 95% coverage, 10 seeds, different implementation/modeling choices, and a partly different 17-dataset suite.

## Key protocol differences vs PCS-UQ paper experiments

- Codex ran PCS vs PCS+ only; the PCS-UQ paper also compares split conformal, Studentized conformal, J+aB, etc.
- Codex used fixed Random Forest base models; the PCS-UQ paper/code uses a dictionary of candidate models and PCS prediction-check/model selection (`top_k=1`) across OLS/Ridge/Lasso/ElasticNet/RF/ExtraTrees/AdaBoost/XGBoost/MLP-type candidates.
- Codex used 20 bootstraps and 50 RF trees for resource reasons; PCS-UQ code uses 1000 PCS bootstraps and RF defaults at 100 trees.
- Codex ran 5 seeds; the paper reports averages across 10 train-test splits.
- Codex used an 80/20 test split, train+calib cap 5000, then 50/50 train/calib within that pool. PCS-UQ paper also uses 80/20 and max 5000 training samples, but the archived code's exact internal calibration split differs by method (`pcs_uq` default val_size 0.25; `pcs_uq_alt` val_size 0.5), while the paper text describes an even train/calibration split for methods requiring one.
- Codex emphasized worst-subgroup coverage and warning flags over top-5 subgroup features; PCS-UQ paper reports coverage/width and subgroup summaries but not this PCS+ warning diagnostic.
