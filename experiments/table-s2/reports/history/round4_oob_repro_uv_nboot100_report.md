# Round 4 OOB PCS-UQ+ uv reproduction, n_boot=100

Run started: 2026-07-03 23:02:53 CST  
Run completed: 2026-07-04 00:57:53 CST  
Repo: `/root/repos/pcsuq-theory-private`  
Branch: `pcsuq-plus-experiments`  
No commit or push was made.

## Status

Complete. The all-17, seeds 0-4, `n_boot=100` uv run finished all 85 dataset/seed jobs.

Output prefix:

- `notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv`

Generated artifacts:

- `notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv_raw.csv`
- `notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv_diagnostics.csv`
- `notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv_summary.csv`
- `notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv_feature_summary.csv`
- `notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv_selection.csv`
- `notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv_meta.json`

Config hash: `3537a80f0d732624`

Meta status:

| Field | Value |
|---|---:|
| completed jobs | 85 |
| total jobs | 85 |
| total invocation seconds | 6899.58 |
| total invocation minutes | 114.99 |
| mean job seconds | 81.08 |
| max job seconds | 738.99 |

## Script change

I made one minimal script fix before the long run:

- `notes/pcsuq-plus/oob_paper_repro.py`: bumped `SCRIPT_VERSION` from 1 to 2.
- Added a constructor-level compatibility check for `celer.LassoCV` and `celer.ElasticNetCV`.

Reason: `celer` imports in the uv env, but its CV estimators fail immediately against the installed sklearn:

```text
TypeError: LinearModelCV.__init__() got an unexpected keyword argument 'n_alphas'
```

The script now records this and falls back to sklearn `LassoCV` / `ElasticNetCV` rather than crashing. No other experiment logic changed.

## Commands run

Dependency verification:

```bash
.venv-pcsuq-oob/bin/python - <<'PY'
import sys
import numpy
import pandas
import scipy
import sklearn
import xgboost
import celer
import lightgbm
print('python', sys.executable)
print('python_version', sys.version.replace('\n', ' '))
print('numpy', numpy.__version__)
print('pandas', pandas.__version__)
print('scipy', scipy.__version__)
print('sklearn', sklearn.__version__)
print('xgboost', xgboost.__version__)
print('celer', celer.__version__)
print('lightgbm', lightgbm.__version__)
PY
```

Output:

```text
python /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python
python_version 3.11.15 (main, Jun 23 2026, 15:19:43) [Clang 22.1.3 ]
numpy 2.4.6
pandas 3.0.3
scipy 1.17.1
sklearn 1.9.0
xgboost 3.2.0
celer 0.7.4
lightgbm 4.6.0
```

Optional-model API check:

```bash
.venv-pcsuq-oob/bin/python - <<'PY'
from celer import LassoCV, ElasticNetCV
from xgboost import XGBRegressor
import inspect
print('celer LassoCV signature:', inspect.signature(LassoCV))
print('celer ElasticNetCV signature:', inspect.signature(ElasticNetCV))
print('xgboost XGBRegressor ok:', XGBRegressor(random_state=42, n_jobs=1).__class__.__name__)
try:
    LassoCV(cv=3, n_jobs=1)
    print('celer LassoCV accepts n_jobs=1')
except TypeError as exc:
    print('celer LassoCV rejects n_jobs=1:', exc)
try:
    ElasticNetCV(cv=3, n_jobs=1)
    print('celer ElasticNetCV accepts n_jobs=1')
except TypeError as exc:
    print('celer ElasticNetCV rejects n_jobs=1:', exc)
PY
```

Relevant output:

```text
xgboost XGBRegressor ok: XGBRegressor
celer LassoCV rejects n_jobs=1: LinearModelCV.__init__() got an unexpected keyword argument 'n_alphas'
celer ElasticNetCV rejects n_jobs=1: LinearModelCV.__init__() got an unexpected keyword argument 'n_alphas'
```

Compile check:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
.venv-pcsuq-oob/bin/python -m py_compile notes/pcsuq-plus/oob_paper_repro.py
```

Ruff check:

```bash
ruff check notes/pcsuq-plus/oob_paper_repro.py
```

Result: failed because `ruff` is not installed:

```text
/bin/bash: line 1: ruff: command not found
```

OOB beta=0 smoke under uv:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
timeout 5m .venv-pcsuq-oob/bin/python notes/pcsuq-plus/oob_paper_repro.py \
  --smoke-check \
  --n-boot 40 \
  --out-prefix notes/pcsuq-plus/oob_paper_repro_smoke_uv
```

Output:

```json
{
  "status": "pass",
  "n": 220,
  "n_boot": 40,
  "oob_all_nan_rows": 0,
  "oob_min_predictions": 9,
  "oob_median_predictions": 15.0,
  "finite_oob_interval_rows": 220,
  "gamma_pcs": 9.645122013054788,
  "beta_pcs": 0.0,
  "gamma_plus_beta0": 9.645122013054788,
  "beta_plus_beta0": 0.0,
  "max_abs_interval_diff_beta0": 0.0,
  "max_abs_gamma_diff_beta0": 0.0
}
```

Main run:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
timeout 4h .venv-pcsuq-oob/bin/python notes/pcsuq-plus/oob_paper_repro.py \
  --seeds 0 1 2 3 4 \
  --n-boot 100 \
  --out-prefix notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv
```

Analysis extraction used the generated CSV and JSON artifacts only; no experiment recomputation.

## Candidate model availability

The uv env dependency verification succeeded for `xgboost`, `celer`, and `lightgbm`.

Actual candidate selection behavior:

- `xgboost`: included as `XGBoost`; candidate fit succeeded in all 85 jobs.
- `celer`: not used as the candidate implementation because `celer.LassoCV` / `celer.ElasticNetCV` are incompatible with sklearn 1.9.0 in this env. The script used sklearn `LassoCV` / `ElasticNetCV` fallbacks.
- `lightgbm`: installed, but not included because the original paper runner's `MODELS` dict did not include LightGBM.

Recorded model note, identical across jobs:

```text
celer installed but LassoCV/ElasticNetCV are unusable with this sklearn; using sklearn fallback. error=TypeError: LinearModelCV.__init__() got an unexpected keyword argument 'n_alphas' | xgboost available; included XGBoost. | lightgbm available but not included because original MODELS did not include LightGBM. | MLP included with max_iter=200.
```

Candidate fit status:

| Candidate | ok jobs |
|---|---:|
| AdaBoost | 85 |
| ElasticNet | 85 |
| ExtraTrees | 85 |
| Lasso | 85 |
| MLP | 85 |
| OLS | 85 |
| RandomForest | 85 |
| Ridge | 85 |
| XGBoost | 85 |

## Selected models

Selected top-1 model counts across 85 dataset/seed jobs:

| Selected model | Count |
|---|---:|
| XGBoost | 63 |
| RandomForest | 9 |
| MLP | 5 |
| AdaBoost | 4 |
| ExtraTrees | 4 |

For the previous seed0 n_boot=50 non-uv pilot, selected counts across 17 jobs were:

| Selected model | Count |
|---|---:|
| RandomForest | 10 |
| ExtraTrees | 4 |
| AdaBoost | 1 |
| MLP | 1 |
| OLS | 1 |

On the seed0 overlap, model selection changed for 12 of 17 datasets after enabling xgboost and moving to the uv run.

## Aggregate metrics

Means are unweighted across dataset-level means. The job-level mean is identical here because every dataset has five seeds.

| Method | Marginal coverage | Scaled width | Subgroup avg coverage | Worst subgroup coverage |
|---|---:|---:|---:|---:|
| PCS-OOB | 0.925123 | 0.204423 | 0.926070 | 0.889181 |
| PCS+-OOB | 0.919911 | 0.190075 | 0.920383 | 0.876354 |
| PCS+ minus PCS | -0.005213 | -0.014348 | -0.005687 | -0.012827 |

Interpretation: PCS+ still narrows intervals on average, but still loses marginal, subgroup-average, and worst-subgroup coverage on average.

Mean beta/gamma:

| Method | beta | gamma |
|---|---:|---:|
| PCS-OOB | 0.000000 | 2.500162 |
| PCS+-OOB | 246.571338 | 1.791210 |

## Dataset-level deltas

Deltas are PCS+-OOB minus PCS-OOB.

| Dataset | Delta marginal cov | Delta scaled width | Delta subgroup avg cov | Delta worst subgroup cov | warning seed flags |
|---|---:|---:|---:|---:|---:|
| data_airfoil | -0.005316 | -0.009233 | -0.005080 | -0.011166 | 3 |
| data_ca_housing | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 |
| data_computer | -0.005979 | -0.005672 | -0.006401 | -0.007170 | 3 |
| data_concrete | 0.001942 | -0.015858 | 0.001519 | -0.009820 | 2 |
| data_debutanizer | -0.003758 | -0.004602 | -0.003678 | -0.002264 | 3 |
| data_diamond | -0.004171 | -0.011021 | -0.007678 | -0.023836 | 5 |
| data_elevator | -0.006506 | -0.019073 | -0.005300 | 0.009966 | 1 |
| data_energy_efficiency | -0.003896 | -0.004163 | -0.002146 | -0.030526 | 3 |
| data_insurance | -0.008955 | -0.058855 | -0.008155 | -0.014320 | 3 |
| data_kin8nm | -0.014643 | -0.015185 | -0.014636 | -0.023219 | 5 |
| data_miami_housing | -0.003445 | -0.003174 | -0.004096 | -0.003838 | 4 |
| data_naval_propulsion | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 |
| data_parkinsons | -0.006128 | -0.008669 | -0.005973 | -0.004149 | 3 |
| data_powerplant | -0.011181 | -0.013557 | -0.011340 | -0.017188 | 4 |
| data_protein_structure | -0.002712 | -0.005601 | -0.002687 | -0.002812 | 1 |
| data_qsar | -0.009399 | -0.047330 | -0.015305 | -0.041271 | 5 |
| data_superconductor | -0.004467 | -0.021926 | -0.005734 | -0.036446 | 5 |

Improvement counts for PCS+:

| Metric | Improved datasets |
|---|---:|
| lower scaled width | 15 / 17 |
| higher marginal coverage | 1 / 17 |
| higher subgroup-average coverage | 1 / 17 |
| higher worst-subgroup coverage | 1 / 17 |

Warning definition: PCS+ has lower marginal scaled width but worse worst-subgroup coverage for a dataset/seed.

| Warning statistic | Count |
|---|---:|
| warning seed flags | 50 / 85 |
| warning datasets | 15 / 17 |

Warning datasets:

```text
data_airfoil, data_computer, data_concrete, data_debutanizer, data_diamond, data_elevator, data_energy_efficiency, data_insurance, data_kin8nm, data_miami_housing, data_parkinsons, data_powerplant, data_protein_structure, data_qsar, data_superconductor
```

The two datasets without warning flags were `data_ca_housing` and `data_naval_propulsion`, where PCS+ and PCS tied on the aggregate deltas.

## Timing

Timing by dataset, across five seeds:

| Dataset | Total sec | Mean sec | Max sec |
|---|---:|---:|---:|
| data_qsar | 2269.8 | 454.0 | 739.0 |
| data_superconductor | 1927.2 | 385.4 | 447.6 |
| data_kin8nm | 628.5 | 125.7 | 129.8 |
| data_computer | 384.0 | 76.8 | 123.4 |
| data_miami_housing | 292.1 | 58.4 | 134.2 |
| data_protein_structure | 235.2 | 47.0 | 97.0 |
| data_parkinsons | 219.8 | 44.0 | 44.4 |
| data_naval_propulsion | 181.8 | 36.4 | 97.7 |
| data_diamond | 150.1 | 30.0 | 30.6 |
| data_ca_housing | 149.7 | 29.9 | 30.7 |
| data_elevator | 118.9 | 23.8 | 24.9 |
| data_powerplant | 99.4 | 19.9 | 20.4 |
| data_debutanizer | 91.4 | 18.3 | 18.4 |
| data_concrete | 56.1 | 11.2 | 11.6 |
| data_airfoil | 32.9 | 6.6 | 6.9 |
| data_insurance | 28.3 | 5.7 | 7.0 |
| data_energy_efficiency | 26.5 | 5.3 | 5.4 |

Slowest jobs:

| Dataset | Seed | Selected model | Job sec | Prediction-check sec | Train sec |
|---|---:|---|---:|---:|---:|
| data_qsar | 0 | ExtraTrees | 739.0 | 19.9 | 691.6 |
| data_qsar | 1 | ExtraTrees | 691.5 | 19.8 | 645.0 |
| data_qsar | 4 | ExtraTrees | 686.6 | 19.0 | 640.3 |
| data_superconductor | 4 | RandomForest | 447.6 | 10.3 | 406.7 |
| data_superconductor | 2 | RandomForest | 442.9 | 9.9 | 402.3 |
| data_superconductor | 1 | RandomForest | 438.3 | 9.7 | 398.4 |
| data_superconductor | 3 | RandomForest | 436.3 | 9.9 | 396.6 |
| data_superconductor | 0 | ExtraTrees | 162.1 | 10.2 | 119.7 |
| data_miami_housing | 2 | RandomForest | 134.2 | 4.3 | 104.3 |
| data_kin8nm | 3 | MLP | 129.8 | 2.6 | 121.2 |
| data_kin8nm | 1 | MLP | 126.4 | 2.2 | 118.4 |
| data_kin8nm | 2 | MLP | 125.0 | 2.4 | 117.0 |

## Comparison to previous seed0 n_boot=50 non-uv pilot

Previous pilot output prefix:

- `notes/pcsuq-plus/oob_paper_repro_all17_seed0_nboot50`

Previous pilot aggregate metrics:

| Method | Marginal coverage | Scaled width | Subgroup avg coverage | Worst subgroup coverage |
|---|---:|---:|---:|---:|
| PCS-OOB | 0.940341 | 0.283744 | 0.940510 | 0.907491 |
| PCS+-OOB | 0.923645 | 0.243864 | 0.922761 | 0.880458 |
| PCS+ minus PCS | -0.016696 | -0.039880 | -0.017748 | -0.027033 |

Previous pilot improvement counts:

| Metric | Improved datasets |
|---|---:|
| lower scaled width | 17 / 17 |
| higher marginal coverage | 2 / 17 |
| higher subgroup-average coverage | 2 / 17 |
| higher worst-subgroup coverage | 2 / 17 |

Previous warning flags:

| Warning statistic | Count |
|---|---:|
| warning seed flags | 15 / 17 |
| warning datasets | 15 / 17 |

What changed in round 4:

- `xgboost` materially changed model selection. It was selected in 63 / 85 jobs, and seed0 selection changed for 12 / 17 datasets relative to the previous non-uv pilot.
- `celer` did not materially change model selection because the installed `celer` CV estimators are incompatible with sklearn 1.9.0; sklearn fallbacks were used.
- The PCS+ width reduction is smaller than in the seed0 n_boot=50 pilot: -0.0143 now versus -0.0399 before.
- The PCS+ coverage loss is also smaller: marginal -0.0052 now versus -0.0167 before; worst-subgroup -0.0128 now versus -0.0270 before.
- Qualitative conclusion did not change. PCS+ mostly shortens intervals, but the shortening still usually comes with lower marginal and subgroup coverage. It is not a coverage-improving modification in this paper-like OOB comparison.

## Resume instructions

No resume is needed. The meta file is `status=complete` with 85 / 85 jobs.

If this needed to be checked or regenerated, rerun the same main command. The script will read completed jobs from the raw output and should report `completed=85 pending_now=0` for the same prefix/config:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
timeout 4h .venv-pcsuq-oob/bin/python notes/pcsuq-plus/oob_paper_repro.py \
  --seeds 0 1 2 3 4 \
  --n-boot 100 \
  --out-prefix notes/pcsuq-plus/oob_paper_repro_all17_seed0-4_nboot100_uv
```
