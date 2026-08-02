# Round 10 Multi-Dataset Official PCS Smoke Report

Date: 2026-07-04
Owner: Codex for Anthony Ozerov. No commit or push.

## Executive Verdict

Yes. The bounded multi-dataset official-source smoke worked end to end for all three selected small datasets: `data_energy_efficiency`, `data_concrete`, and `data_insurance`.

All three full qPCS `n_boot=5` generation runs exited 0, all generated pickles contained the required raw/calibrated interval schema, and all three bridge runs exited 0 with exact CLEAR+ beta=0 identity. No QXGB-only fallback was needed.

This remains a current-environment official-source smoke, not a paper reproduction. Dependency versions differ from official pins and the PCS/bootstrap counts are deliberately small: PCS `n_boot=5`, aleatoric `benchmark-n-bootstraps=3`, one seed, one run.

## Artifacts

- Generated pickles root: `notes/clear-plus/official_pcs_generation_round10/`
- Manifest: `notes/clear-plus/official_pcs_generation_round10_manifest.json`
- Bridge JSON: `notes/clear-plus/official_pcs_external_round10_data_energy_efficiency_results.json`
- Bridge CSV: `notes/clear-plus/official_pcs_external_round10_data_energy_efficiency_rows.csv`
- Bridge JSON: `notes/clear-plus/official_pcs_external_round10_data_concrete_results.json`
- Bridge CSV: `notes/clear-plus/official_pcs_external_round10_data_concrete_rows.csv`
- Bridge JSON: `notes/clear-plus/official_pcs_external_round10_data_insurance_results.json`
- Bridge CSV: `notes/clear-plus/official_pcs_external_round10_data_insurance_rows.csv`
- Combined bridge rows: `notes/clear-plus/official_pcs_external_round10_rows.csv`

## Commands And Exit Codes

Scratch setup:

```bash
mkdir -p notes/clear-plus/official_pcs_generation_round10/logs notes/clear-plus/official_pcs_generation_round10/models && if [ ! -e notes/clear-plus/official_pcs_generation_round10/data ]; then ln -s /root/repos/clear-official/data notes/clear-plus/official_pcs_generation_round10/data; fi && ls -la notes/clear-plus/official_pcs_generation_round10
```

Exit code: `0`.

Generation commands:

`data_energy_efficiency` full qPCS generation:

```bash
taskset -c 0-4 timeout 5m prlimit --as=4000000000 --cpu=300 --rss=4000000000 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONPATH=/root/repos/clear-official/PCS_UQ/src /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/clear-official/src/pcs/train_pcs_quantile.py --datasets data_energy_efficiency --seed_index 0 --n_boot 5 --n_jobs 1 --project_root /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10 --alphas 0.05 --top_k 1 --n_runs 1 --log_file /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10/logs/data_energy_efficiency_qpcs_nboot5.log
```

Exit code: `0`.

`data_concrete` full qPCS generation:

```bash
taskset -c 0-4 timeout 5m prlimit --as=4000000000 --cpu=300 --rss=4000000000 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONPATH=/root/repos/clear-official/PCS_UQ/src /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/clear-official/src/pcs/train_pcs_quantile.py --datasets data_concrete --seed_index 0 --n_boot 5 --n_jobs 1 --project_root /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10 --alphas 0.05 --top_k 1 --n_runs 1 --log_file /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10/logs/data_concrete_qpcs_nboot5.log
```

Exit code: `0`.

`data_insurance` full qPCS generation:

```bash
taskset -c 0-4 timeout 5m prlimit --as=4000000000 --cpu=300 --rss=4000000000 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONPATH=/root/repos/clear-official/PCS_UQ/src /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/clear-official/src/pcs/train_pcs_quantile.py --datasets data_insurance --seed_index 0 --n_boot 5 --n_jobs 1 --project_root /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10 --alphas 0.05 --top_k 1 --n_runs 1 --log_file /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10/logs/data_insurance_qpcs_nboot5.log
```

Exit code: `0`.

Bridge commands:

`data_energy_efficiency` bridge:

```bash
taskset -c 0-4 timeout 5m prlimit --as=4000000000 --cpu=300 --rss=4000000000 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_benchmark.py --pickle /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10/models/pcs_top1_qpcs_1_standard/data_energy_efficiency_pcs_results_95.pkl --dataset data_energy_efficiency --run-key run_0 --stages benchmark --benchmark-n-train 460 --benchmark-n-calib 154 --benchmark-n-test 154 --benchmark-n-bootstraps 3 --out-json /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_round10_data_energy_efficiency_results.json --out-csv /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_round10_data_energy_efficiency_rows.csv
```

Exit code: `0`.

`data_concrete` bridge:

```bash
taskset -c 0-4 timeout 5m prlimit --as=4000000000 --cpu=300 --rss=4000000000 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_benchmark.py --pickle /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10/models/pcs_top1_qpcs_1_standard/data_concrete_pcs_results_95.pkl --dataset data_concrete --run-key run_0 --stages benchmark --benchmark-n-train 618 --benchmark-n-calib 206 --benchmark-n-test 206 --benchmark-n-bootstraps 3 --out-json /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_round10_data_concrete_results.json --out-csv /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_round10_data_concrete_rows.csv
```

Exit code: `0`.

`data_insurance` bridge:

```bash
taskset -c 0-4 timeout 5m prlimit --as=4000000000 --cpu=300 --rss=4000000000 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_benchmark.py --pickle /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10/models/pcs_top1_qpcs_1_standard/data_insurance_pcs_results_95.pkl --dataset data_insurance --run-key run_0 --stages benchmark --benchmark-n-train 802 --benchmark-n-calib 268 --benchmark-n-test 268 --benchmark-n-bootstraps 3 --out-json /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_round10_data_insurance_results.json --out-csv /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_round10_data_insurance_rows.csv
```

Exit code: `0`.

Combined CSV command:

```bash
.venv-pcsuq-oob/bin/python - <<'PY'
from pathlib import Path
import csv
root = Path('notes/clear-plus')
datasets = ['data_energy_efficiency', 'data_concrete', 'data_insurance']
out = root / 'official_pcs_external_round10_rows.csv'
rows = []
fieldnames = None
for dataset in datasets:
    path = root / f'official_pcs_external_round10_{dataset}_rows.csv'
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        if fieldnames is None:
            fieldnames = reader.fieldnames
        rows.extend(reader)
with out.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
print(f'wrote {out} with {len(rows)} rows')
PY
```

Exit code: `0`.

## Generated Pickles

| dataset | path | size bytes | splits | top model | ranking | PCS gamma | GAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| data_energy_efficiency | `/root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10/models/pcs_top1_qpcs_1_standard/data_energy_efficiency_pcs_results_95.pkl` | 144572 | train 460, val/calib 154, test 154 | QXGB | QXGB=0.997881, ExpectileGAM=0.988888, QRF=0.972150 | 4.59620129969 | True, lam=0.00398107170553, n_splines=10 |
| data_concrete | `/root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10/models/pcs_top1_qpcs_1_standard/data_concrete_pcs_results_95.pkl` | 171308 | train 618, val/calib 206, test 206 | QXGB | QXGB=0.902185, ExpectileGAM=0.884752, QRF=0.835851 | 5.76242161356 | True, lam=0.00398107170553, n_splines=10 |
| data_insurance | `/root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round10/models/pcs_top1_qpcs_1_standard/data_insurance_pcs_results_95.pkl` | 222377 | train 802, val/calib 268, test 268 | QRF | QRF=0.820456, QXGB=0.813883, ExpectileGAM=0.706935 | 42.0602463074 | True, lam=63.095734448, n_splines=10 |

All three pickles had `missing_required_keys=[]` for `x_train,y_train,x_val,y_val,x_calib,y_calib,x_test,y_test,train_intervals_raw,val_intervals_raw,calib_intervals_raw,test_intervals_raw,train_intervals,val_intervals,calib_intervals,test_intervals`.

## Bridge Results

### `data_energy_efficiency`

Top PCS model `QXGB` mapped to official aleatoric model type `xgb`. Split sizes: train `460`, calib `154`, test `154`.
| method | coverage | mean width | normalized width | lambda | gamma | beta | calib pinball | test pinball |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 0.948051948052 | 2.13674087362 | 0.0585568888358 | 1 | 1.53136539801 | 0 | 0.0305737869305 | 0.0370259130163 |
| clear-plus-beta0 | 0.948051948052 | 2.13674087362 | 0.0585568888358 | 1 | 1.53136539801 | 0 | 0.0305737869305 | 0.0370259130163 |
| clear-plus | 0.954545454545 | 1.98693555783 | 0.0544515088472 | 1 | 0.995799215001 | 0.3 | 0.0285275598712 | 0.0347140074979 |

CLEAR+ minus CLEAR:

| coverage delta | mean-width delta | normalized-width delta | calib pinball delta | test pinball delta | width improvement % |
| --- | --- | --- | --- | --- | --- |
| 0.00649350649351 | -0.149805315782 | -0.00410537998855 | -0.00204622705931 | -0.00231190551841 | 7.01092573423 |

Beta=0 identity:

| status | max interval diff | max lambda diff | max gamma diff | max beta diff |
| --- | --- | --- | --- | --- |
| pass | 0 | 0 | 0 | 0 |

### `data_concrete`

Top PCS model `QXGB` mapped to official aleatoric model type `xgb`. Split sizes: train `618`, calib `206`, test `206`.
| method | coverage | mean width | normalized width | lambda | gamma | beta | calib pinball | test pinball |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 0.946601941748 | 24.6373244549 | 0.327188903784 | 1 | 1.9894837962 | 0 | 0.425132801013 | 0.381131596083 |
| clear-plus-beta0 | 0.946601941748 | 24.6373244549 | 0.327188903784 | 1 | 1.9894837962 | 0 | 0.425132801013 | 0.381131596083 |
| clear-plus | 0.927184466019 | 21.5140158861 | 0.285710702338 | 1 | 1.49571390751 | 1 | 0.406899159267 | 0.385489944155 |

CLEAR+ minus CLEAR:

| coverage delta | mean-width delta | normalized-width delta | calib pinball delta | test pinball delta | width improvement % |
| --- | --- | --- | --- | --- | --- |
| -0.0194174757282 | -3.12330856886 | -0.0414782014456 | -0.0182336417457 | 0.00435834807203 | 12.6771418486 |

Beta=0 identity:

| status | max interval diff | max lambda diff | max gamma diff | max beta diff |
| --- | --- | --- | --- | --- |
| pass | 0 | 0 | 0 | 0 |

### `data_insurance`

Top PCS model `QRF` mapped to official aleatoric model type `rf`. Split sizes: train `802`, calib `268`, test `268`.
| method | coverage | mean width | normalized width | lambda | gamma | beta | calib pinball | test pinball |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 0.940298507463 | 17381.8671573 | 0.295180977918 | 0.3 | 1.18353934542 | 0 | 367.436047046 | 339.390574542 |
| clear-plus-beta0 | 0.940298507463 | 17381.8671573 | 0.295180977918 | 0.3 | 1.18353934542 | 0 | 367.436047046 | 339.390574542 |
| clear-plus | 0.940298507463 | 17381.8671573 | 0.295180977918 | 0.3 | 1.18353934542 | 0 | 367.436047046 | 339.390574542 |

CLEAR+ minus CLEAR:

| coverage delta | mean-width delta | normalized-width delta | calib pinball delta | test pinball delta | width improvement % |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 |

Beta=0 identity:

| status | max interval diff | max lambda diff | max gamma diff | max beta diff |
| --- | --- | --- | --- | --- |
| pass | 0 | 0 | 0 | 0 |

## Runtime And Resource Notes

All generation and bridge commands used `.venv-pcsuq-oob/bin/python`, `taskset -c 0-4`, `timeout 5m`, `prlimit --as=4000000000 --rss=4000000000`, `n_jobs=1`, and thread env vars `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1`. Generation also used `--n_boot 5`; bridge used `--benchmark-n-bootstraps 3`.

| dataset | generation shell wall s | official generation s | bridge shell wall s | bridge JSON elapsed s | official aleatoric s |
| --- | --- | --- | --- | --- | --- |
| data_energy_efficiency | 2.6608 | 1.15752601624 | 2.4618 | 0.866829872131 | 0.358347892761 |
| data_concrete | 2.9627 | 1.43577241898 | 2.5626 | 1.07966566086 | 0.586264133453 |
| data_insurance | 4.666 | 3.06964921951 | 4.8654 | 3.35398554802 | 2.85583281517 |

No command hit the timeout or memory limit. The slowest observed command was the `data_insurance` bridge at about 4.9 shell seconds, mostly official RF residual aleatoric fitting.

Dependency versions recorded in the manifest:

- `numpy`: `2.4.6`
- `pandas`: `3.0.3`
- `pygam`: `0.12.0`
- `quantile_forest`: `1.4.2`
- `scikit-learn`: `1.9.0`
- `xgboost`: `3.2.0`

## Verification

Compile check:

```bash
.venv-pcsuq-oob/bin/python -m py_compile notes/clear-plus/official_pcs_external_benchmark.py clear.py
```

Exit code: `0`.

JSON validation:

```bash
for f in notes/clear-plus/official_pcs_generation_round10_manifest.json notes/clear-plus/official_pcs_external_round10_data_energy_efficiency_results.json notes/clear-plus/official_pcs_external_round10_data_concrete_results.json notes/clear-plus/official_pcs_external_round10_data_insurance_results.json; do .venv-pcsuq-oob/bin/python -m json.tool "$f" >/tmp/$(basename "$f").jsoncheck; done
```

Exit code: `0`.

Pickle schema and beta=0 identity assertions:

```bash
.venv-pcsuq-oob/bin/python - <<'PY'
from pathlib import Path
import json
import pickle

root = Path('notes/clear-plus')
gen_root = root / 'official_pcs_generation_round10'
datasets = ['data_energy_efficiency', 'data_concrete', 'data_insurance']
required = ['x_train','y_train','x_val','y_val','x_calib','y_calib','x_test','y_test','train_intervals_raw','val_intervals_raw','calib_intervals_raw','test_intervals_raw','train_intervals','val_intervals','calib_intervals','test_intervals']
for dataset in datasets:
    path = gen_root / 'models/pcs_top1_qpcs_1_standard' / f'{dataset}_pcs_results_95.pkl'
    with path.open('rb') as handle:
        data = pickle.load(handle)
    run = data['run_0']
    missing = [key for key in required if key not in run]
    if missing:
        raise SystemExit(f'{dataset} missing required pickle keys: {missing}')
    result_path = root / f'official_pcs_external_round10_{dataset}_results.json'
    result = json.loads(result_path.read_text())
    for stage in result['stages']:
        identity = stage['beta0_identity_check']
        if identity['status'] != 'pass':
            raise SystemExit(f'{dataset}/{stage["stage"]} beta=0 identity failed: {identity}')
        for key in ['max_abs_interval_diff', 'max_abs_lambda_diff', 'max_abs_gamma_diff', 'max_abs_beta_diff']:
            if identity[key] != 0.0:
                raise SystemExit(f'{dataset}/{stage["stage"]} nonzero {key}: {identity[key]}')
print('required pickle keys present and beta=0 identity passed for all Round 10 bridge results')
PY
```

Exit code: `0`.

Ruff availability check:

```bash
if command -v ruff >/dev/null 2>&1; then ruff check notes/clear-plus/official_pcs_external_benchmark.py clear.py; elif [ -x .venv-pcsuq-oob/bin/ruff ]; then .venv-pcsuq-oob/bin/ruff check notes/clear-plus/official_pcs_external_benchmark.py clear.py; else echo 'ruff missing from PATH and .venv-pcsuq-oob/bin'; fi
```

Exit code: `0`; output: `ruff missing from PATH and .venv-pcsuq-oob/bin`. Ruff was not run.

## Recommendation

Next round should integrate generated-pickle consumption into the main benchmark runner. The three-dataset smoke confirmed the official PCS artifact schema, the bridge path, XGB and RF top-model mapping, full split-size handling, combined CSV output, and beta=0 identity. A one-dataset `n_boot` scaling run can follow after the runner integration point exists, because the current blocker is no longer schema stability.
