# Round 11 Runner Official PCS Integration Report

Date: 2026-07-04
Owner: Codex for Anthony Ozerov. No commit or push.

## Executive Verdict

Works. `notes/clear-plus/clear_plus_benchmark.py` now has an `official-pcs-external` component mode for `clear` and `clear-plus`. The mode consumes Round 10 official-generated PCS raw interval pickles, asserts exact local split alignment before subgroup rows are computed, fits official residual aleatoric components, and calibrates/predicts through local `CLEAR_Regression.calibrate_from_components()` / `predict_from_components()`.

The bounded runner smoke on `data_energy_efficiency`, `data_concrete`, and `data_insurance`, seed index `0`, exited `0`. Its all-group rows reproduce the Round 10 standalone bridge metrics with max absolute diffs of `0` for coverage, width, normalized width, lambda, gamma, and beta; pinball differs only by floating roundoff (`5.684342e-14`).

## Code Changed

- Added runner CLI mode `--clear-component-source local-fit|official-pcs-external`; default remains `local-fit`.
- Added official pickle options: `--official-pcs-models-dir`, `--official-pcs-confidence`, `--official-aleatoric-n-bootstraps`, `--official-pcs-run-key-template`, and `--external-bridge-random-state`.
- Added official pickle loading and required-key checks for `{dataset}_pcs_results_{confidence}.pkl`.
- Added exact alignment assertions for `x_train`, `y_train`, `x_val`, `y_val`, `x_test`, and `y_test` against local `split_clear_paper(...)`.
- Added official residual aleatoric fitting using the same official CLEAR path as `official_pcs_external_benchmark.py`.
- Added external-component local CLEAR/CLEAR+ calibration and an internal exact `beta=0` identity check.
- Added raw output columns for component source, official pickle/run/model/gamma, official aleatoric bootstrap/runtime metadata, split-alignment status, grid sizes, and beta=0 identity fields.
- Kept default local config hash behavior unchanged by adding official-mode config fields only when `--clear-component-source official-pcs-external` is selected.

## Commands And Exit Codes

Compile:

```bash
.venv-pcsuq-oob/bin/python -m py_compile notes/clear-plus/clear_plus_benchmark.py notes/clear-plus/official_pcs_external_benchmark.py clear.py
```

Exit code: `0`.

Local behavior smoke:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 .venv-pcsuq-oob/bin/python notes/clear-plus/clear_plus_benchmark.py --smoke-check --out-prefix notes/clear-plus/runner_official_round11_local_smoke
```

Exit code: `0`.

External runner smoke:

```bash
taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 .venv-pcsuq-oob/bin/python notes/clear-plus/clear_plus_benchmark.py --datasets data_energy_efficiency data_concrete data_insurance --seed-indices 0 --methods clear clear-plus --clear-component-source official-pcs-external --official-pcs-models-dir notes/clear-plus/official_pcs_generation_round10/models/pcs_top1_qpcs_1_standard --official-pcs-confidence 95 --official-aleatoric-n-bootstraps 3 --official-pcs-run-key-template 'run_{seed_index}' --out-prefix notes/clear-plus/runner_official_round11_smoke
```

Exit code: `0`.

Comparison artifact generation:

```bash
.venv-pcsuq-oob/bin/python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path('notes/clear-plus')
runner = pd.read_csv(root / 'runner_official_round11_smoke_raw.csv')
standalone = pd.read_csv(root / 'official_pcs_external_round10_rows.csv')
runner_all = runner[(runner['group_type'] == 'all') & (runner['method'].isin(['clear', 'clear-plus']))].copy()
standalone = standalone[(standalone['method'].isin(['clear', 'clear-plus']))].copy()
rename = {
    'coverage': 'standalone_coverage',
    'mean_width': 'standalone_mean_width',
    'normalized_width': 'standalone_mean_width_scaled',
    'test_pinball_loss': 'standalone_pinball_loss',
    'lambda': 'standalone_lambda',
    'gamma': 'standalone_gamma',
    'beta': 'standalone_beta',
}
standalone = standalone.rename(columns=rename)
runner_cols = ['dataset', 'method', 'coverage', 'mean_width', 'mean_width_scaled', 'pinball_loss', 'lambda', 'gamma', 'beta']
standalone_cols = ['dataset', 'method'] + list(rename.values())
merged = runner_all[runner_cols].merge(standalone[standalone_cols], on=['dataset', 'method'], how='outer', indicator=True)
for left, right in [
    ('coverage', 'standalone_coverage'),
    ('mean_width', 'standalone_mean_width'),
    ('mean_width_scaled', 'standalone_mean_width_scaled'),
    ('pinball_loss', 'standalone_pinball_loss'),
    ('lambda', 'standalone_lambda'),
    ('gamma', 'standalone_gamma'),
    ('beta', 'standalone_beta'),
]:
    merged[f'abs_diff_{left}'] = (merged[left] - merged[right]).abs()
merged.sort_values(['dataset', 'method']).to_csv(root / 'runner_official_round11_compare_to_round10.csv', index=False)
PY
```

Exit code: `0`.

JSON validation:

```bash
for f in notes/clear-plus/runner_official_round11_smoke_meta.json notes/clear-plus/runner_official_round11_local_smoke_smoke.json; do .venv-pcsuq-oob/bin/python -m json.tool "$f" >/tmp/$(basename "$f").jsoncheck; done
```

Exit code: `0`.

Ruff:

```bash
ruff --version
```

Exit code: `127`; `ruff` is not installed as a shell command.

```bash
.venv-pcsuq-oob/bin/python -m ruff --version
```

Exit code: `1`; no `ruff` module in `.venv-pcsuq-oob`.

## External Mode CLI

Example:

```bash
.venv-pcsuq-oob/bin/python notes/clear-plus/clear_plus_benchmark.py \
  --datasets data_energy_efficiency data_concrete data_insurance \
  --seed-indices 0 \
  --methods clear clear-plus \
  --clear-component-source official-pcs-external \
  --official-pcs-models-dir notes/clear-plus/official_pcs_generation_round10/models/pcs_top1_qpcs_1_standard \
  --official-pcs-confidence 95 \
  --official-aleatoric-n-bootstraps 3 \
  --official-pcs-run-key-template 'run_{seed_index}' \
  --out-prefix notes/clear-plus/runner_official_round11_smoke
```

If `--official-pcs-confidence` is omitted, the runner infers `round((1 - alpha) * 100)`, so default `alpha=0.05` maps to pickle suffix `95`. If `--external-bridge-random-state` is omitted, the runner uses the runner seed `seed_offset + seed_index`; for seed index `0`, this is `777`, matching Round 10 standalone bridge behavior.

In official mode, the external bridge defaults to the same coarse grids used by the standalone Round 10 bridge unless `--lambda-grid` or `--clear-beta-grid` is explicitly supplied:

- lambda grid: `[0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]`
- CLEAR+ beta grid: `[0.0, 0.01, 0.03, 0.1, 0.3, 1.0]`

## Split Alignment

All official generated pickle split arrays matched local `split_clear_paper(X, y, seed=777, max_samples=None)` exactly.

| dataset | x_train | y_train | x_val | y_val | x_test | y_test |
| --- | --- | --- | --- | --- | --- | --- |
| data_energy_efficiency | pass | pass | pass | pass | pass | pass |
| data_concrete | pass | pass | pass | pass | pass | pass |
| data_insurance | pass | pass | pass | pass | pass | pass |

## Runner vs Round 10 Standalone

Artifact: `notes/clear-plus/runner_official_round11_compare_to_round10.csv`

| dataset | method | coverage diff | width diff | normalized width diff | pinball diff | lambda diff | gamma diff | beta diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| data_concrete | clear | 0 | 0 | 0 | 1.110223e-16 | 0 | 0 | 0 |
| data_concrete | clear-plus | 0 | 0 | 0 | 1.110223e-16 | 0 | 0 | 0 |
| data_energy_efficiency | clear | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| data_energy_efficiency | clear-plus | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| data_insurance | clear | 0 | 0 | 0 | 5.684342e-14 | 0 | 0 | 0 |
| data_insurance | clear-plus | 0 | 0 | 0 | 5.684342e-14 | 0 | 0 | 0 |

Max absolute diffs:

| metric | max abs diff |
| --- | ---: |
| coverage | 0 |
| mean_width | 0 |
| mean_width_scaled / normalized_width | 0 |
| pinball_loss / test_pinball_loss | 5.684342e-14 |
| lambda | 0 |
| gamma | 0 |
| beta | 0 |

## Runner CLEAR vs CLEAR+

From `notes/clear-plus/runner_official_round11_smoke_summary.csv`.

| dataset | method | coverage | normalized width | pinball | beta | lambda | gamma |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| data_energy_efficiency | clear | 0.948052 | 0.058557 | 0.037026 | 0.0 | 1.0 | 1.531365 |
| data_energy_efficiency | clear-plus | 0.954545 | 0.054452 | 0.034714 | 0.3 | 1.0 | 0.995799 |
| data_concrete | clear | 0.946602 | 0.327189 | 0.381132 | 0.0 | 1.0 | 1.989484 |
| data_concrete | clear-plus | 0.927184 | 0.285711 | 0.385490 | 1.0 | 1.0 | 1.495714 |
| data_insurance | clear | 0.940299 | 0.295181 | 339.390575 | 0.0 | 0.3 | 1.183539 |
| data_insurance | clear-plus | 0.940299 | 0.295181 | 339.390575 | 0.0 | 0.3 | 1.183539 |

Width improvement percentages:

| dataset | CLEAR+ width improvement |
| --- | ---: |
| data_energy_efficiency | 7.01092573423% |
| data_concrete | 12.6771418486% |
| data_insurance | 0.0% |

## Beta=0 Identity

The runner internally calibrated `clear-plus-beta0` in official external mode and compared it to `clear`. All three datasets passed exactly.

| dataset | status | max interval diff | max lambda diff | max gamma diff | max beta diff |
| --- | --- | ---: | ---: | ---: | ---: |
| data_energy_efficiency | pass | 0 | 0 | 0 | 0 |
| data_concrete | pass | 0 | 0 | 0 | 0 |
| data_insurance | pass | 0 | 0 | 0 | 0 |

## Runtime And Resources

External smoke used `.venv-pcsuq-oob/bin/python`, `taskset -c 0-4`, `timeout 5m`, `prlimit --as=4000000000 --rss=4000000000`, thread env vars set to `1`, and official aleatoric `n_bootstraps=3`.

| dataset | runner job seconds | official aleatoric seconds | top model | official PCS gamma |
| --- | ---: | ---: | --- | ---: |
| data_energy_efficiency | 0.933960 | 0.324281 | QXGB | 4.596201 |
| data_concrete | 0.657838 | 0.603562 | QXGB | 5.762422 |
| data_insurance | 2.762078 | 2.714095 | QRF | 42.060246 |

No command hit the timeout or memory limit.

## Artifacts

- Patched runner: `notes/clear-plus/clear_plus_benchmark.py`
- Runner raw rows: `notes/clear-plus/runner_official_round11_smoke_raw.csv`
- Runner diagnostics: `notes/clear-plus/runner_official_round11_smoke_diagnostics.csv`
- Runner summary: `notes/clear-plus/runner_official_round11_smoke_summary.csv`
- Runner feature summary: `notes/clear-plus/runner_official_round11_smoke_feature_summary.csv`
- Runner meta: `notes/clear-plus/runner_official_round11_smoke_meta.json`
- Local smoke JSON: `notes/clear-plus/runner_official_round11_local_smoke_smoke.json`
- Comparison artifact: `notes/clear-plus/runner_official_round11_compare_to_round10.csv`
- This report: `notes/clear-plus/round11_runner_official_integration_report.md`

## Recommendation

Next round should run one-dataset `n_boot` scaling before any all-17 or multi-seed run. Suggested target: regenerate and consume a single dataset at a larger official PCS bootstrap count, keeping official aleatoric bootstraps small first, to isolate whether the CLEAR+ width improvements and beta choices are stable as PCS epistemic components improve.
