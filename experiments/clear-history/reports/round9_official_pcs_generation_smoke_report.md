# Round 9 Official PCS Generation Smoke Report

Date: 2026-07-04  
Owner: Codex for Anthony Ozerov. No commit or push.

## Executive Verdict

Yes. We can generate non-demo official-style PCS raw-interval pickles locally
from the official source tree and feed them through the Round 8 external
CLEAR/CLEAR+ bridge.

This round generated two `data_airfoil` official-source smoke artifacts under
`notes/clear-plus/official_pcs_generation/`:

- QXGB-only, `n_boot=10`, `top_k=1`, `n_runs=1`, alpha `0.05`.
- Full qPCS candidate set, `n_boot=5`, `top_k=1`, `n_runs=1`, alpha `0.05`.

The full qPCS run completed quickly, GAM converged, and top-1 PCS selection was
`QXGB`. The bridge run used the full qPCS pickle and exited 0. CLEAR+ reduced
mean width and pinball loss relative to ordinary CLEAR on this bounded smoke
slice. Beta=0 identity was exact.

These are **current-environment official-source smoke artifacts**, not official
paper reproductions. Dependency versions differ from official pins and
bootstrap counts were intentionally small.

## Commands And Exit Codes

Scratch setup:

```bash
mkdir -p notes/clear-plus/official_pcs_generation/logs notes/clear-plus/official_pcs_generation/models && if [ ! -e notes/clear-plus/official_pcs_generation/data ]; then ln -s /root/repos/clear-official/data notes/clear-plus/official_pcs_generation/data; fi && ls -la notes/clear-plus/official_pcs_generation
```

Exit code: `0`.

QXGB-only generation:

```bash
taskset -c 0-4 timeout 5m prlimit --as=4000000000 --cpu=300 --rss=4000000000 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONPATH=/root/repos/clear-official/PCS_UQ/src /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/clear-official/src/pcs/train_pcs_quantile.py --datasets data_airfoil --seed_index 0 --n_boot 10 --n_jobs 1 --project_root /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation --alphas 0.05 --top_k 1 --n_runs 1 --qxgb_only --log_file /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation/logs/qxgb_nboot10.log
```

Exit code: `0`.

Optional full qPCS generation:

```bash
taskset -c 0-4 timeout 3m prlimit --as=4000000000 --cpu=180 --rss=4000000000 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONPATH=/root/repos/clear-official/PCS_UQ/src /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/clear-official/src/pcs/train_pcs_quantile.py --datasets data_airfoil --seed_index 0 --n_boot 5 --n_jobs 1 --project_root /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation --alphas 0.05 --top_k 1 --n_runs 1 --log_file /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation/logs/qpcs_nboot5.log
```

Exit code: `0`.

Generated-pickle inspection:

```bash
.venv-pcsuq-oob/bin/python - <<'PY'
from pathlib import Path
import pickle, json, numpy as np
paths = [
    Path('notes/clear-plus/official_pcs_generation/models/pcs_top1_qxgb_1_standard/data_airfoil_pcs_results_95.pkl'),
    Path('notes/clear-plus/official_pcs_generation/models/pcs_top1_qpcs_1_standard/data_airfoil_pcs_results_95.pkl'),
]
required = ['x_train','y_train','x_val','y_val','x_calib','y_calib','x_test','y_test','train_intervals_raw','val_intervals_raw','calib_intervals_raw','test_intervals_raw','train_intervals','val_intervals','calib_intervals','test_intervals']
for path in paths:
    with path.open('rb') as f:
        data = pickle.load(f)
    print('PICKLE', path)
    print('SIZE_BYTES', path.stat().st_size)
    print('RUN_KEYS', sorted(data.keys()))
    run = data['run_0']
    print(json.dumps({
        'missing_required_keys': [k for k in required if k not in run],
        'all_keys': sorted(run.keys()),
        'split_sizes': {k: len(run[k]) for k in ['y_train','y_val','y_calib','y_test']},
        'x_shapes': {k: list(np.asarray(run[k]).shape) for k in ['x_train','x_val','x_calib','x_test']},
        'raw_shapes': {k: list(np.asarray(run[k]).shape) for k in ['train_intervals_raw','val_intervals_raw','calib_intervals_raw','test_intervals_raw']},
        'top_model_names': run.get('top_model_names'),
        'model_performances': run.get('model_performances'),
        'gamma': run.get('gamma'),
        'alpha': run.get('alpha'),
        'gam_parameters': run.get('gam_parameters'),
        'gam_converged': run.get('gam_converged'),
    }, indent=2, sort_keys=True))
PY
```

Exit code: `0`.

Bridge run on generated full qPCS pickle:

```bash
taskset -c 0-4 timeout 5m prlimit --as=4000000000 --cpu=300 --rss=4000000000 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_benchmark.py --pickle /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation/models/pcs_top1_qpcs_1_standard/data_airfoil_pcs_results_95.pkl --dataset data_airfoil --run-key run_0 --stages benchmark --benchmark-n-train 901 --benchmark-n-calib 301 --benchmark-n-test 301 --benchmark-n-bootstraps 3 --out-json /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_airfoil_results.json --out-csv /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_airfoil_rows.csv
```

Exit code: `0`.

Compile check:

```bash
.venv-pcsuq-oob/bin/python -m py_compile notes/clear-plus/official_pcs_external_benchmark.py clear.py
```

Exit code: `0`.

JSON validation:

```bash
.venv-pcsuq-oob/bin/python -m json.tool notes/clear-plus/official_pcs_generation/official_pcs_generation_manifest.json >/tmp/round9_manifest_json_check.txt && .venv-pcsuq-oob/bin/python -m json.tool notes/clear-plus/official_pcs_external_airfoil_results.json >/tmp/round9_airfoil_results_json_check.txt && wc -c notes/clear-plus/official_pcs_generation/official_pcs_generation_manifest.json notes/clear-plus/official_pcs_external_airfoil_results.json notes/clear-plus/official_pcs_external_airfoil_rows.csv
```

Exit code: `0`. Sizes:

```text
10891 notes/clear-plus/official_pcs_generation/official_pcs_generation_manifest.json
11399 notes/clear-plus/official_pcs_external_airfoil_results.json
  898 notes/clear-plus/official_pcs_external_airfoil_rows.csv
23188 total
```

Ruff availability:

```bash
if command -v ruff >/dev/null 2>&1; then ruff check notes/clear-plus/official_pcs_external_benchmark.py clear.py; elif [ -x .venv-pcsuq-oob/bin/ruff ]; then .venv-pcsuq-oob/bin/ruff check notes/clear-plus/official_pcs_external_benchmark.py clear.py; else echo 'ruff missing from PATH and .venv-pcsuq-oob/bin'; fi
```

Exit code: `0`; output: `ruff missing from PATH and .venv-pcsuq-oob/bin`.
Ruff was not run.

## Generated Pickles

Manifest:
`notes/clear-plus/official_pcs_generation/official_pcs_generation_manifest.json`

Data symlink:
`notes/clear-plus/official_pcs_generation/data -> /root/repos/clear-official/data`

QXGB-only pickle:
`notes/clear-plus/official_pcs_generation/models/pcs_top1_qxgb_1_standard/data_airfoil_pcs_results_95.pkl`

- Size: `200849` bytes.
- Run keys: `['run_0']`.
- Required raw interval keys: present.
- Split sizes: train `901`, val/calib `301`, test `301`.
- Feature shape: train `(901, 5)`, val/calib/test `(301, 5)`.
- Raw interval shapes: train `(901, 3)`, val/calib/test `(301, 3)`.
- Calibrated interval shapes: train `(901, 2)`, val/calib/test `(301, 2)`.
- Selected top PCS model: `QXGB`.
- Model performance: `QXGB=0.9170772920289457`.
- PCS gamma: `2.922596768476069`.
- GAM: not run in QXGB-only mode; `gam_converged=false`.

Full qPCS pickle:
`notes/clear-plus/official_pcs_generation/models/pcs_top1_qpcs_1_standard/data_airfoil_pcs_results_95.pkl`

- Size: `200993` bytes.
- Run keys: `['run_0']`.
- Required raw interval keys: present.
- Split sizes: train `901`, val/calib `301`, test `301`.
- Feature shape: train `(901, 5)`, val/calib/test `(301, 5)`.
- Raw interval shapes: train `(901, 3)`, val/calib/test `(301, 3)`.
- Calibrated interval shapes: train `(901, 2)`, val/calib/test `(301, 2)`.
- Candidate models: `QRF`, `QXGB`, `ExpectileGAM`.
- Selected top PCS model: `QXGB`.
- Model performances: `QXGB=0.9170772920289457`,
  `QRF=0.7777962894379793`, `ExpectileGAM=0.6078301791215395`.
- PCS gamma: `4.7089823968708515`.
- GAM: converged with `lam=1.0`, `n_splines=10`.

Inspected keys included:
`alpha`, `calibration_method`, `confidence_level`, `conformalized`,
`gam_converged`, `gam_parameters`, `gamma`, `model_performances`,
`top_k`, `top_model_names`, `use_oob`, all split arrays, all raw interval
arrays, and all calibrated interval arrays.

## Bridge Results

Bridge artifact inputs:

- Pickle:
  `notes/clear-plus/official_pcs_generation/models/pcs_top1_qpcs_1_standard/data_airfoil_pcs_results_95.pkl`
- Dataset/run: `data_airfoil`, `run_0`.
- Coverage target: `0.95`.
- Split used: train `901`, calibration `301`, test `301`.
- Official aleatoric path: residual `xgb`, `n_bootstraps=3`, `n_jobs=1`.
- Local external calibration path:
  `CLEAR_Regression.calibrate_from_components()` and
  `predict_from_components()`.
- Lambda grid: `[0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]`.
- CLEAR+ beta grid: `[0.0, 0.01, 0.03, 0.1, 0.3, 1.0]`.

| method | coverage | mean width | normalized width | lambda | gamma | beta | calib pinball | test pinball |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CLEAR | 0.9800664452 | 9.4357234570 | 0.2642023704 | 0.3 | 2.5648859932 | 0.0 | 0.1378062232 | 0.1239347105 |
| CLEAR+ beta=0 | 0.9800664452 | 9.4357234570 | 0.2642023704 | 0.3 | 2.5648859932 | 0.0 | 0.1378062232 | 0.1239347105 |
| CLEAR+ | 0.9767441860 | 7.7691872425 | 0.2175389831 | 0.3 | 1.3681017316 | 1.0 | 0.1216186277 | 0.1066327642 |

CLEAR+ minus CLEAR:

- Coverage delta: `-0.0033222591362126463`.
- Mean-width delta: `-1.6665362145214555`.
- Normalized-width delta: `-0.04666338731369926`.
- Calibration pinball delta: `-0.016187595412532868`.
- Test pinball delta: `-0.017301946317695965`.

Beta=0 identity:

- Status: `pass`.
- Max absolute interval diff: `0.0`.
- Max absolute lambda diff: `0.0`.
- Max absolute gamma diff: `0.0`.
- Max absolute beta diff: `0.0`.

Component summaries:

- Calibration epistemic raw width mean: `2.6315659988758173`.
- Calibration aleatoric width mean: `2.882408482366028`.
- Test epistemic raw width mean: `2.7587682147358743`.
- Test aleatoric width mean: `2.8511776704773575`.

## Runtime And Resource Notes

All execution used `.venv-pcsuq-oob`.

Dependency versions recorded in the manifest:

- `quantile_forest 1.4.2`
- `xgboost 3.2.0`
- `pygam 0.12.0`
- `scikit-learn 1.9.0`
- `pandas 3.0.3`
- `numpy 2.4.6`

Resource controls:

- `taskset -c 0-4`
- `OMP_NUM_THREADS=1`
- `OPENBLAS_NUM_THREADS=1`
- `MKL_NUM_THREADS=1`
- `NUMEXPR_NUM_THREADS=1`
- `NUMEXPR_MAX_THREADS=1`
- `n_jobs=1`
- `prlimit --as=4000000000 --rss=4000000000`
- strict shell `timeout` on generation and bridge commands.

Observed runtimes:

- QXGB-only generation: official dataset time `0.7457618713378906` seconds;
  observed shell wall `2.364` seconds.
- Full qPCS generation: official dataset time `1.171440601348877` seconds;
  observed shell wall `2.5616` seconds.
- GAM grid search in full qPCS: `0.4` seconds.
- Bridge run: total elapsed `0.9706592559814453` seconds; official aleatoric
  component generation `0.46975111961364746` seconds.

No default `n_boot=100`, all-dataset run, multi-seed run, torch install,
commit, or push was performed.

## Interpretation

The artifact path outside the demo pickle is now proven:

1. Official PCS source can generate `data_airfoil` raw interval pickles into a
   notes-local project root.
2. The generated pickles contain the raw interval keys and split arrays expected
   by the external bridge.
3. The Round 8 bridge can consume the generated qPCS pickle, fit official-style
   residual aleatoric components, and run local CLEAR/CLEAR+ external-component
   calibration.
4. CLEAR+ beta=0 exactly recovers ordinary CLEAR on the same components.

The results are not a scientific benchmark claim. They are a bounded smoke
showing generation plus consumption of one non-demo official-style PCS artifact
in the current environment.

## Recommended Next Step

Next should be: **generate 2-3 dataset pickles** with the same staged controls
before integrating generated-pickle consumption into the main benchmark runner.

Suggested sequence:

1. Generate small-`n_boot` qPCS pickles for `data_airfoil`,
   `data_energy_efficiency`, and one additional small dataset.
2. Run the same external bridge on each and audit selected top models,
   gamma/lambda behavior, and beta=0 identity.
3. Only after that, run a one-dataset full-`n_boot` official-source benchmark
   to estimate runtime and memory realistically.
4. Integrate generated-pickle consumption into the main benchmark runner after
   the multi-dataset artifact schema is confirmed stable.
