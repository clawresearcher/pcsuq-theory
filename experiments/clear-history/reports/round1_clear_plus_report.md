# Round 1 CLEAR/CLEAR+ Report

Date: 2026-07-04

Owner: Codex for Anthony Ozerov. No commit or push.

## Scope

This round focused on making a local, testable CLEAR/CLEAR+ path rather than brute-forcing the full CLEAR paper reproduction. The new path is comparable with the prior PCS-UQ/PCS-UQ+ outputs: raw per-group rows, diagnostics, summary, feature summary, config hash, and resumable per dataset/seed execution.

## Files changed or added

- `clear.py`
  - Replaced the simplified raw-y aleatoric implementation with a residual-based default.
  - Added lazy imports for optional QRF/QXGB/GAM backends.
  - Added CLEAR+ beta-grid calibration with beta inside the conformal scale:
    `fhat +/- gamma * (q_ale_side + lambda * q_epi_side + beta)`.
  - Preserved the simple API: `train(X, y)`, `calibrate(X, y)`, `predict(X)`.
- `methods.py`
  - Added `clear-plus` to `METHOD_REGISTRY`.
- `notes/clear-plus/clear_plus_benchmark.py`
  - New resumable benchmark script for `clear`, `clear-plus`, `pcs-oob`, and `pcs-plus-oob`.
  - Supports the standard CLEAR paper split: 60% train, 20% validation/calibration, 20% test, seed `777 + seed_index`, default `alpha=0.05`.
  - Supports small pilots via `--max-samples`, `--clear-n-boot`, `--clear-n-estimators`, and `--lambda-grid-mode coarse`.
  - Outputs raw subgroup rows plus diagnostics/summaries in the prior PCS style.

## Audit against paper and official repo

Key references checked:

- Paper TeX: `/root/.hermes/user-files/pcsuq-clear-reference-tex/reference_tex/clear/main.tex`
  - Algorithm around lines 202-261.
  - Real-data setup around lines 294-309.
  - Dense lambda grid and 95% coverage setup around lines 307-309.
- Official clone: `/root/repos/clear-official` at commit `9b3c0ea`
  - `src/clear/clear.py`
  - `src/experiments/benchmark_real_data.py`
  - `src/pcs/train_pcs_quantile.py`
  - `src/pcs/train_pcs_mean.py`

Concrete gaps in the previous local `clear.py`:

- It trained aleatoric quantile models on raw `y`. The paper's main CLEAR pipeline uses ALEATORIC-R, i.e. quantile regressors trained on residuals `Y_i - fhat(X_i)`.
- It used a single `model` shortcut and did not represent the paper's variant (a) model set: QRF, QXGB, ExpectileGAM, top-k=1 by validation RMSE, bootstrapped with `b=100`.
- It imported `quantile_forest` at module import time, so PCS-only use could fail if optional CLEAR deps were absent.
- It had only lambda/gamma calibration. CLEAR+ needs beta search, and beta=0 must recover ordinary CLEAR exactly.
- It did not provide a real-data runner with paper splits, 17-dataset discovery, subgroup metrics, config hashing, or resumability.

Fixed this round:

- Residual aleatoric training is now default in `CLEAR_Regression`.
- CLEAR+ beta-grid selection is implemented.
- `beta_grid=[0]` exact recovery is tested and passed.
- Optional QRF/QXGB/GAM imports are lazy.
- A benchmark script now supports the 17 paper datasets, standard val=calib protocol, and optional PCS-OOB baselines.

Still not fixed / not claimed:

- This is not an exact CLEAR paper reproduction yet. The local default is a single-model QRF/QRF approximation to variant (a), not official QRF/QXGB/ExpectileGAM selection.
- The script does not yet reproduce official precomputed PCS quantile pickle flow.
- The conformalized 60/10/10/20 variant is not implemented in the new script.
- Full `n_boot=100`, `n_estimators=100`, all 17 datasets, 10 seeds was not run in this round.
- Official paper tables under `tex_tbls/pcs_cqr/standard/` were not regenerated.

## Environment check

Command:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python - <<'PY'
import importlib.metadata as md
mods = ['numpy','pandas','scipy','sklearn','tqdm','xgboost','celer','lightgbm','quantile_forest','pygam']
for m in mods:
    try:
        mod = __import__(m)
        name = 'scikit-learn' if m == 'sklearn' else ('quantile-forest' if m == 'quantile_forest' else m)
        try:
            ver = md.version(name)
        except Exception:
            ver = getattr(mod, '__version__', 'unknown')
        print(f'{m}: OK {ver}')
    except Exception as e:
        print(f'{m}: FAIL {type(e).__name__}: {e}')
PY
```

Output:

```text
numpy: OK 2.4.6
pandas: OK 3.0.3
scipy: OK 1.16.3
sklearn: OK 1.9.0
tqdm: OK 4.68.3
xgboost: OK 3.2.0
celer: OK 0.7.4
lightgbm: OK 4.6.0
quantile_forest: OK 1.4.2
pygam: OK 0.12.0
```

## Static checks

Command:

```bash
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python -m py_compile \
  clear.py methods.py notes/clear-plus/clear_plus_benchmark.py
```

Result: passed.

Ruff:

```bash
ruff check clear.py methods.py notes/clear-plus/clear_plus_benchmark.py
```

Result: failed because `ruff` is not installed on PATH. Also checked the uv env: `/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python -m ruff --version` failed with `No module named ruff`.

## CLEAR+ beta=0 recovery smoke

Command:

```bash
timeout 10m env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python \
  notes/clear-plus/clear_plus_benchmark.py \
  --smoke-check \
  --out-prefix notes/clear-plus/smoke_clear_plus_beta0
```

Output:

```json
{
  "status": "pass",
  "n_train": 90,
  "n_calib": 45,
  "n_test": 45,
  "clear_lambda": 1.0,
  "clear_gamma": 0.6559291596382467,
  "clear_beta": 0.0,
  "plus_lambda": 1.0,
  "plus_gamma": 0.6559291596382467,
  "plus_beta": 0.0,
  "max_abs_interval_diff_beta0": 0.0,
  "max_abs_gamma_diff_beta0": 0.0,
  "max_abs_lambda_diff_beta0": 0.0,
  "max_abs_beta_diff_beta0": 0.0
}
```

Output file: `notes/clear-plus/smoke_clear_plus_beta0_smoke.json`

## Pilot runs

All experiment commands used:

```bash
timeout ... env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 ...
```

### 1. Capped Parkinsons, QRF, coarse lambda grid

Command:

```bash
timeout 30m env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python \
  notes/clear-plus/clear_plus_benchmark.py \
  --datasets data_parkinsons --seed-indices 0 \
  --methods clear clear-plus \
  --clear-n-boot 10 --clear-n-estimators 20 \
  --lambda-grid-mode coarse --clear-beta-grid-size 5 \
  --max-samples 300 \
  --out-prefix notes/clear-plus/pilot_parkinsons_qrf_nboot10
```

Result:

| method | marginal coverage | scaled width | subgroup avg coverage | worst subgroup coverage | job seconds |
|---|---:|---:|---:|---:|---:|
| clear | 0.949787 | 0.744806 | 0.949270 | 0.905914 | 3.87 |
| clear-plus | 0.907234 | 0.666859 | 0.904675 | 0.861842 | 3.87 |

CLEAR+ minus CLEAR: marginal coverage -0.042553, scaled width -0.077947, worst subgroup coverage -0.044072.

### 2. Capped Airfoil, all methods smoke

Command:

```bash
timeout 30m env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python \
  notes/clear-plus/clear_plus_benchmark.py \
  --datasets data_airfoil --seed-indices 0 \
  --methods pcs-oob pcs-plus-oob clear clear-plus \
  --clear-n-boot 10 --clear-n-estimators 20 \
  --pcs-n-boot 10 --pcs-tree-estimators 20 \
  --lambda-grid-mode coarse --clear-beta-grid-size 5 \
  --max-samples 300 \
  --pcs-model-names OLS Ridge RandomForest \
  --out-prefix notes/clear-plus/pilot_airfoil_allmethods_nboot10
```

Result:

| method | marginal coverage | scaled width | subgroup avg coverage | worst subgroup coverage | job seconds |
|---|---:|---:|---:|---:|---:|
| clear | 0.976744 | 0.615710 | 0.975134 | 0.948276 | 4.01 |
| clear-plus | 0.976744 | 0.615710 | 0.975134 | 0.948276 | 4.01 |
| pcs-oob | 1.000000 | 106.259325 | 1.000000 | 1.000000 | 4.01 |
| pcs-plus-oob | 0.980066 | 0.546339 | 0.979868 | 0.945205 | 4.01 |

The PCS-OOB width is not interpretable as a serious result here; this was a tiny capped smoke with `n_boot=10`.

### 3. Tiny all-17 seed0 CLEAR/CLEAR+ pilot

Command:

```bash
timeout 45m env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python \
  notes/clear-plus/clear_plus_benchmark.py \
  --seed-indices 0 \
  --methods clear clear-plus \
  --clear-n-boot 10 --clear-n-estimators 20 \
  --lambda-grid-mode coarse --clear-beta-grid-size 5 \
  --max-samples 300 \
  --out-prefix notes/clear-plus/pilot_all17_seed0_qrf_nboot10
```

Aggregate over all 17 datasets, seed index 0:

| method | marginal coverage | scaled width | subgroup avg coverage | worst subgroup coverage | mean job seconds |
|---|---:|---:|---:|---:|---:|
| clear | 0.959471 | 0.446368 | 0.959549 | 0.924338 | 4.02 |
| clear-plus | 0.952019 | 0.424283 | 0.951697 | 0.904385 | 4.02 |

CLEAR+ minus CLEAR:

- Marginal coverage: -0.007453
- Scaled width: -0.022084
- Subgroup avg coverage: -0.007852
- Worst subgroup coverage: -0.019953

Output files:

- `notes/clear-plus/pilot_all17_seed0_qrf_nboot10_raw.csv`
- `notes/clear-plus/pilot_all17_seed0_qrf_nboot10_diagnostics.csv`
- `notes/clear-plus/pilot_all17_seed0_qrf_nboot10_summary.csv`
- `notes/clear-plus/pilot_all17_seed0_qrf_nboot10_feature_summary.csv`
- `notes/clear-plus/pilot_all17_seed0_qrf_nboot10_meta.json`

### 4. Dense paper lambda timing check

Command:

```bash
timeout 30m env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python \
  notes/clear-plus/clear_plus_benchmark.py \
  --datasets data_parkinsons --seed-indices 0 \
  --methods clear clear-plus \
  --clear-n-boot 10 --clear-n-estimators 20 \
  --lambda-grid-mode paper --clear-beta-grid-size 5 \
  --max-samples 300 \
  --out-prefix notes/clear-plus/timing_parkinsons_full_lambda_nboot10
```

Result:

| method | marginal coverage | scaled width | subgroup avg coverage | worst subgroup coverage | job seconds |
|---|---:|---:|---:|---:|---:|
| clear | 0.941277 | 0.710446 | 0.939370 | 0.887097 | 7.99 |
| clear-plus | 0.906383 | 0.661509 | 0.903890 | 0.861842 | 7.99 |

Dense lambda grid roughly doubled this capped pilot runtime versus the coarse grid, but remained cheap at pilot scale.

## Timing estimate

Observed capped QRF pilots with `max_samples=300`, `n_boot=10`, `n_estimators=20`:

- Coarse lambda grid: about 3 to 7 seconds per dataset/seed.
- Full paper lambda grid with beta grid size 5: about 8 seconds on Parkinsons.

This does not extrapolate linearly to the full paper run. Full data, `n_boot=100`, `n_estimators=100`, dense lambda grid, and 10 seeds could plausibly be hours, especially for larger/high-dimensional datasets. The next run should be staged.

## Recommended next run

1. Run a medium timing pass over all 17 datasets, seed0 only, full data, paper lambda grid, `n_boot=20`, `n_estimators=50`, methods `clear clear-plus`.
2. If mean job time is acceptable, run all 17 datasets, seeds 0..4, `n_boot=50`, `n_estimators=100`.
3. Only then run the full paper-like local approximation: all 17 datasets, seed indices 0..9, `alpha=0.05`, `n_boot=100`, `n_estimators=100`, `lambda-grid-mode paper`, methods `clear clear-plus`.
4. Separately port or wrap official variant (a) model selection if exact paper reproduction is required: QRF/QXGB/ExpectileGAM, validation RMSE top-k=1, and official residual aleatoric flow.

Suggested medium timing command:

```bash
timeout 2h env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python \
  notes/clear-plus/clear_plus_benchmark.py \
  --seed-indices 0 \
  --methods clear clear-plus \
  --clear-n-boot 20 --clear-n-estimators 50 \
  --lambda-grid-mode paper --clear-beta-grid-size 11 \
  --out-prefix notes/clear-plus/medium_all17_seed0_qrf_nboot20
```

The script is resumable; rerunning the same command resumes incomplete dataset/seed jobs if the output prefix and config hash match.
