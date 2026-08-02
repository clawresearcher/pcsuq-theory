# Studentized conformal development runner

This directory contains a bounded development runner for choosing a single
studentized-conformal protocol for the 17 PCS regression datasets. Its outputs
are candidate evidence, not prospectively frozen benchmark results.

Final study documents:

- `FINAL_PROTOCOL_RECOMMENDATION.md` — selected uncapped fixed and native-RF OOB protocols, comparisons, validity labels, and verdict;
- `FIXED_UNCAPPED_PROTOCOL.md` — current fixed absolute-residual RF protocol and results;
- `SCREENED_NATIVE_OOB_PROTOCOL.md` — primary practical screened local-scale OOB protocol, selection evidence, and results;
- `NATIVE_RF_OOB_PROTOCOL.md` — fixed-RF practical OOB ablation and results;
- `FIXED_PROTOCOL_SELECTION.md` — explicitly historical capped candidate-selection record;
- `EVIDENCE.md` — source recovery, literature rationale, and artifact results;
- `RAW_ARTIFACTS_MANIFEST.json` — deterministic external raw archives and hashes.

The two tracks are deliberately different:

- `fixed` is `fixed_uncapped_development`: seeded outer 80/20 on every
  source row, preserved full test set, then the candidate's declared 50/50 or
  75/25 train/calibration allocation. There is no row cap, screening, or
  bagging. A fixed candidate declares `residual_source` as
  `in_sample` (the existing behavior) or `oof5`; the latter cross-fits only the
  inner-training rows and does not alter the final all-inner-training center.
- The recommended practical OOB method is
  `screened_native_forest_oob_absolute_residual_v1`: reuse the aligned
  screened center and its recorded temporary 75/25 non-test partition, screen
  eight predeclared RF/ExtraTrees local-MAE scale configurations by held-out
  RMSE on absolute row-OOB center residuals, refit the winner on the full pool,
  use native tree-OOB predictions as calibration scales, and use all-tree test
  scales. It has no endpoint/envelope combination or relative scale floor.
  `native_rf_oob_absolute_residual_v2` remains the fixed-RF mechanistic
  ablation. Source loading fails closed unless `(X, y, ordered feature names)`
  and screening rows match the aligned manifest; `data_computer` therefore uses
  the corrected all-21-feature production source, not the historical
  five-feature artifact. Both methods are `two_stage_approximately_oob`,
  `strict_response_exclusion=false`; neither is a strict leave-one-response-out
  procedure. See `run_screened_native_oob.py`,
  `SCREENED_NATIVE_OOB_PROTOCOL.md`, and `run_native_rf_oob.py`.
- The older `run.py --track oob` candidate grid is exploratory and is not the
  recommended OOB protocol.

Every candidate writes a studentized row and a same-center additive row.
Calibration and prediction use `RegressionUQ(method="studentized")` and
`RegressionUQ(method="additive")`, with the direct exact rank and no PCS
gamma floor. Raw learner output is transformed back according to the named
target and clipped/floored only by the declared policy.

## Candidate registry

Fixed candidates:

- `source_rf_rf_abs_50`
- `xgb_rf_abs_50`
- `xgb_xgb_abs_50`
- `xgb_et_abs_50`
- `xgb_rf_squared_50`
- `xgb_rf_logabs_50`
- `xgb_rf_abs_75`
- `source_rf_rf_abs_75`
- `xgb_rf_abs_oof5_75`
- `xgb_qrf_q90_oof5_75`
- `xgb_qxgb_q90_oof5_75`

The source RF and ExtraTrees configurations use 100 trees,
`min_samples_leaf=5`, `max_features=0.33`, `random_state=42`, and `n_jobs=1`.
The source XGBoost configuration uses `random_state=42,n_jobs=1` with its
installed defaults. The two source RF/RF candidates use
`source_no_relative_floor`; all other candidates use
`median_fraction_0.05`. The new OOF5 candidates share the exact XGBoost center
template and cached five-fold center predictions. `qrf_q90` is the declared
100-tree quantile forest at quantile 0.9; `qxgb_q90` uses XGBoost's
`reg:quantileerror` objective with `quantile_alpha=0.9`. Both fit untransformed
folded residuals, clip natural-unit predictions at zero, then apply the floor.
`source_rf_rf_abs_75` and `xgb_rf_abs_75` remain the principal in-sample
comparators for these finalists.

OOB candidates:

- `oob_screened_abs` (default)
- `oob_selected_center_clone_abs` (fixed diagnostic scale family)
- `oob_screened_squared`
- `oob_screened_logabs`

OOB scale screening records the selected-center clone, RF, ExtraTrees, and
XGBoost candidates, including failures. It selects on held-out MAE against
absolute shared OOB center residuals. Squared and log-absolute targets are
explicit sensitivities rather than an automatic learner-by-target grid.

## Commands

Run fixed candidates:

```bash
python experiments/studentized-17/run.py \
  --track fixed --datasets data_energy_efficiency --seeds 777 \
  --candidates source_rf_rf_abs_50 xgb_rf_abs_50 \
  --output-dir /tmp/studentized17-fixed --workers 1
```

Run the default OOB candidate:

```bash
python experiments/studentized-17/run.py \
  --track oob --datasets data_energy_efficiency --seeds 777 \
  --candidates oob_screened_abs --B-ep 100 --B-scale 100 \
  --output-dir /tmp/studentized17-oob --workers 1
```

Run focused checks:

```bash
python -m pytest -q experiments/studentized-17/test_studentized_runner.py
ruff check experiments/studentized-17/run.py \
  experiments/studentized-17/test_studentized_runner.py
```

Estimators are always single-threaded. `--workers` parallelizes only complete
dataset/seed jobs. Complete jobs resume only when the dataset content,
candidate registry/configurations (including residual source), B values,
protocol version, and seed match.
A conflicting complete artifact raises `ResumeIdentityError` instead of being
silently reused. Development output is rejected if it is inside this repository.

Each job atomically writes `rows.csv`, `audit.json`, and `components.npz` below
`<output>/<track>/<dataset>/seed_<seed>/`. The archive retains row identities,
centers, raw and processed scales, intervals, bootstrap indices/seeds/counts,
and hashes needed to audit the computation. OOF5 components additionally retain
fold assignments, OOF center predictions, residual targets, and their hashes.
Rows retain the historical `fit_seconds`/`predict_seconds` fields and add
`center_fit_seconds`, `scale_fit_seconds`, and `calibrate_predict_seconds`.
These are standalone-attribution estimates: additive is charged only its shared
center, while studentized is also charged its scale construction. Whole-job
`elapsed_seconds` is authoritative for grid compute.
