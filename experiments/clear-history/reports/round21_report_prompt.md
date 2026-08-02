You are Codex working in /root/repos/pcsuq-theory-private. Hermes is the PI; do not run new heavy benchmarks. Your job is to write the final LaTeX report from completed benchmark artifacts.

Scientific goal
===============
Anthony requested a LaTeX report comparing five local methods on the PCS-UQ real regression datasets:
- PCS-UQ via local `PCS_Regression` OOB (`pcs-oob`)
- PCS-UQ+ via local `PCS_Regression` OOB beta (`pcs-plus-oob`)
- CLEAR via local `CLEAR_Regression` (`clear`)
- CLEAR+ via local `CLEAR_Regression` beta (`clear-plus`)
- additive split conformal via local `PCS_Regression` (`conformal-additive`)

Use the paper-faithful capped/base-aligned run if available:
- prefix: `notes/clear-plus/paper_cap5000_base_aligned_5method_a01_b100_s0to4`
- max_samples=5000
- alpha=0.1
- pcs_n_boot=100
- clear_n_boot=100
- clear_n_estimators=100
- CLEAR uses `--clear-align-epistemic-to-pcs-selection` so its epistemic/base model follows the selected PCS model per dataset/seed
- CLEAR aleatoric quantile model is XGB via `--clear-aleatoric-model xgb`
- PCS candidate set mirrors `/root/repos/PCS_UQ/experiments/configs/regression_consts.py`: OLS, Ridge, Lasso, ElasticNet, RandomForest, ExtraTrees, AdaBoost, XGBoost, MLP. No HistGradientBoosting in main paper-faithful run.

Important context
=================
Do NOT use the uncapped prefix `base_aligned_5method_a01_b100_s0to4` for final conclusions except as a diagnostic dead end. It died from MemoryError on large datasets and was not paper-faithful because PCS-UQ paper capped datasets at 5000 samples.

Earlier local CLEAR `qrf/qrf` default was also invalid for reproduction; it produced overly wide energy intervals. The final run is base-aligned: CLEAR's epistemic/base model follows the selected PCS model; aleatoric remains xgb quantile.

Required inputs
===============
Read these files:
- `notes/clear-plus/paper_cap5000_base_aligned_5method_a01_b100_s0to4_raw.csv`
- `notes/clear-plus/paper_cap5000_base_aligned_5method_a01_b100_s0to4_summary.csv` if present; if absent, rebuild summaries with `--max-jobs 0` using the exact same config.
- `notes/clear-plus/paper_cap5000_base_aligned_5method_a01_b100_s0to4_meta.json`
- `notes/clear-plus/paper_target_numbers.md`
- source snippets if needed: `clear.py`, `regression.py`, `notes/clear-plus/clear_plus_benchmark.py`

Before writing final claims, count completed dataset-seed jobs from all-group raw rows:
- target full run: 85 dataset-seed jobs = 17 datasets x 5 seeds
- target all-group rows: 425 = 85 x 5 methods
If fewer completed, write the report as a partial report and clearly label it. Do not pretend completion.

Report outputs
==============
Write:
- `notes/clear-plus/pcs_clear_plus_report.tex`
- `notes/clear-plus/round21_overnight_report.md`
- optional machine-readable helper tables under `notes/clear-plus/round21_*`

If `pdflatex` exists, compile the TeX to PDF in `notes/clear-plus/`.

LaTeX report requirements
=========================
Use standard LaTeX packages only: `booktabs`, `geometry`, `longtable`, `array`, `hyperref`, `amsmath`, maybe `graphicx`.

Include:
1. Executive summary / abstract.
2. Protocol section:
   - local implementations (`PCS_Regression`, `CLEAR_Regression`)
   - 17 PCS-UQ datasets
   - alpha=0.1
   - max_samples=5000
   - B=100 deviation from PCS-UQ paper B=1000
   - 60/20/20 clear-paper split and OOB PCS trained on train+calib pool if that is how runner does it
   - PCS candidate set from PCS-UQ paper/source; no HistGB
   - CLEAR base aligned to selected PCS base model; aleatoric xgb quantile
3. Paper target section:
   - PCS-UQ paper target coverage ~0.90 and candidate set; paper used B=1000.
   - CLEAR paper uses alpha=0.05 / 95%, different dataset list; do not overclaim reproduction at alpha=0.1.
4. Main tables:
   - aggregate by method: coverage, scaled mean width, pinball, worst subgroup coverage, seeds/datasets completed.
   - per-dataset method coverage and scaled width; use compact longtable or split into two tables.
   - beta selections: per-dataset beta for pcs-plus-oob and clear-plus; include mean/median and number of nonzero beta selections.
5. Width improvement formulas with clear labels:
   - ratio of means: 100*(mean(width_A)-mean(width_B))/mean(width_A)
   - mean per-dataset ratios: mean_d 100*(width_A_d-width_B_d)/width_A_d
   Report PCS+ vs PCS, CLEAR+ vs CLEAR, CLEAR vs PCS, CLEAR vs additive conformal.
6. Reproduction fidelity and caveats:
   - B=100 vs B=1000 likely affects PCS-OOB coverage.
   - local CLEAR not exact official CLEAR; official source was used only diagnostically earlier.
   - CLEAR paper alpha=0.05 and dataset list differ.
   - capped datasets and selected base model alignment are deliberate paper-faithful choices.
7. Scientific interpretation:
   - Do not assert CLEAR dominates PCS if results do not show it.
   - Discuss whether beta improves width/coverage for PCS+ and CLEAR+.
   - Highlight any surprising result honestly.

Verification
============
Run:
- `py_compile clear.py notes/clear-plus/clear_plus_benchmark.py`
- CSV completion count check
- metadata check: CLEAR/CLEAR+ all-group rows should have `clear_epistemic_alignment=aligned`, nonempty `selected_pcs_model_for_clear`, and `clear_aleatoric_model_resolved=xgb`.
- if compiling TeX, report pdflatex exit status.

Do not commit or push.
End with concise summary of artifact paths and whether the report is full or partial.
