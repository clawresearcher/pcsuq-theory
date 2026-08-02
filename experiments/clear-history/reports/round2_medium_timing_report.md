# Round 2 medium CLEAR/CLEAR+ timing report

Date: 2026-07-04 local workspace time.

This run is still a local, paper-like CLEAR approximation. It uses the local single-model `qrf/qrf` path by default and is not an exact reproduction of the CLEAR paper pipeline. The official QRF/QXGB/ExpectileGAM top-k model selection and official pickle flow have not been ported here.

## Commands and exit status

Initial worktree check:

```bash
git status --short
```

Exit status: 0.

Observed output at start:

```text
 M clear.py
 M methods.py
 M plot.py
 M regression.py
 M simulate.py
?? __pycache__/
?? notes/
```

Dependency import check:

```bash
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python - <<'PY'
import importlib
mods = ['numpy', 'pandas', 'scipy', 'sklearn', 'xgboost', 'quantile_forest', 'pygam']
for mod in mods:
    m = importlib.import_module(mod)
    print(f'{mod}: {getattr(m, "__version__", "imported")}')
PY
```

Exit status: 0.

Observed versions:

```text
numpy: 2.4.6
pandas: 3.0.3
scipy: 1.16.3
sklearn: 1.9.0
xgboost: 3.2.0
quantile_forest: 1.4.2
pygam: 0.12.0
```

Syntax check:

```bash
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python -m py_compile clear.py methods.py notes/clear-plus/clear_plus_benchmark.py
```

Exit status: 0.

Benchmark command:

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

Exit status: 124 from `timeout`.

The run timed out while computing `data_superconductor` and is partial. The last checkpointed dataset is `data_diamond`.

## Output file status

Files present after timeout:

```text
notes/clear-plus/medium_all17_seed0_qrf_nboot20_meta.json
notes/clear-plus/medium_all17_seed0_qrf_nboot20_raw.csv
```

The timeout happened before the script reached its final summary/meta update block, so these files were not created:

```text
notes/clear-plus/medium_all17_seed0_qrf_nboot20_diagnostics.csv
notes/clear-plus/medium_all17_seed0_qrf_nboot20_summary.csv
notes/clear-plus/medium_all17_seed0_qrf_nboot20_feature_summary.csv
```

`*_meta.json` fields from the actual file:

| field | value |
|---|---:|
| status | `running` |
| completed_jobs | absent |
| total_jobs | absent |
| last_invocation_seconds | absent |
| mean_job_seconds | absent |
| max_job_seconds | absent |

Raw-derived status:

| item | value |
|---|---:|
| completed dataset/seed jobs | 12 |
| total dataset/seed jobs | 17 |
| raw rows | 410 |
| marginal `all` rows | 24 |
| subgroup rows | 386 |
| datasets completed | 12 |
| methods | `clear`, `clear-plus` |
| completed job seconds sum | 4279.7987 |
| completed job seconds mean | 356.6499 |
| completed job seconds max | 1277.3217 |

Completed datasets:

```text
data_parkinsons
data_airfoil
data_computer
data_concrete
data_powerplant
data_miami_housing
data_insurance
data_qsar
data_energy_efficiency
data_kin8nm
data_naval_propulsion
data_diamond
```

Pending or not checkpointed:

```text
data_superconductor
data_ca_housing
data_elevator
data_protein_structure
data_debutanizer
```

`data_superconductor` was in progress at timeout, so it is not counted as completed.

## Aggregate results

These aggregates are recomputed from `medium_all17_seed0_qrf_nboot20_raw.csv` using the runner's diagnostic convention:

- marginal metrics use the single `group_type == "all"` row per dataset/seed/method;
- subgroup average coverage is the unweighted mean over subgroup rows for a dataset/seed/method;
- worst subgroup coverage is the minimum subgroup coverage for a dataset/seed/method;
- the table below is the unweighted mean across the 12 completed dataset/seed jobs.

| method | marginal coverage | scaled width | subgroup avg coverage | worst subgroup coverage |
|---|---:|---:|---:|---:|
| CLEAR | 0.9544545859 | 0.2032313575 | 0.9541676806 | 0.9192914822 |
| CLEAR+ | 0.9530703112 | 0.2016619040 | 0.9530046375 | 0.9138090261 |
| CLEAR+ - CLEAR | -0.0013842746 | -0.0015694534 | -0.0011630430 | -0.0054824561 |

Sample-weighted marginal check over completed datasets only:

| method | weighted marginal coverage | weighted scaled width |
|---|---:|---:|
| CLEAR | 0.9511615520 | 0.1313220448 |
| CLEAR+ | 0.9509566928 | 0.1310897808 |
| CLEAR+ - CLEAR | -0.0002048593 | -0.0002322639 |

## Per-dataset table

| dataset | seconds | CLEAR cov | CLEAR+ cov | delta cov | CLEAR width | CLEAR+ width | delta width | CLEAR subgroup avg | CLEAR+ subgroup avg | CLEAR worst | CLEAR+ worst | CLEAR+ beta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| data_parkinsons | 232.5 | 0.948085 | 0.948085 | 0.000000 | 0.230259 | 0.230259 | 0.000000 | 0.948968 | 0.948968 | 0.915541 | 0.915541 | 0.000000 |
| data_airfoil | 31.9 | 0.970100 | 0.953488 | -0.016611 | 0.351922 | 0.333088 | -0.018833 | 0.969956 | 0.956000 | 0.921053 | 0.855263 | 4.050366 |
| data_computer | 339.6 | 0.941428 | 0.941428 | 0.000000 | 0.085092 | 0.085092 | 0.000000 | 0.944511 | 0.944511 | 0.917706 | 0.917706 | 0.000000 |
| data_concrete | 31.9 | 0.951456 | 0.951456 | 0.000000 | 0.352254 | 0.352254 | 0.000000 | 0.952860 | 0.952860 | 0.900000 | 0.900000 | 0.000000 |
| data_powerplant | 148.4 | 0.944619 | 0.944619 | 0.000000 | 0.173634 | 0.173634 | 0.000000 | 0.944657 | 0.944657 | 0.919255 | 0.919255 | 0.000000 |
| data_miami_housing | 658.9 | 0.961249 | 0.961249 | 0.000000 | 0.097598 | 0.097598 | 0.000000 | 0.961804 | 0.961804 | 0.955022 | 0.955022 | 0.000000 |
| data_insurance | 31.0 | 0.955224 | 0.955224 | 0.000000 | 0.308837 | 0.308837 | 0.000000 | 0.955763 | 0.955763 | 0.891892 | 0.891892 | 0.000000 |
| data_qsar | 761.3 | 0.965187 | 0.965187 | 0.000000 | 0.191296 | 0.191296 | 0.000000 | 0.955683 | 0.955683 | 0.895833 | 0.895833 | 0.000000 |
| data_energy_efficiency | 26.7 | 0.961039 | 0.961039 | 0.000000 | 0.111554 | 0.111554 | 0.000000 | 0.960032 | 0.960032 | 0.914894 | 0.914894 | 0.000000 |
| data_kin8nm | 199.3 | 0.958511 | 0.958511 | 0.000000 | 0.445971 | 0.445971 | 0.000000 | 0.958430 | 0.958430 | 0.941476 | 0.941476 | 0.000000 |
| data_naval_propulsion | 540.9 | 0.947633 | 0.947633 | 0.000000 | 0.001567 | 0.001567 | 0.000000 | 0.947326 | 0.947326 | 0.924915 | 0.924915 | 0.000000 |
| data_diamond | 1277.3 | 0.948925 | 0.948925 | 0.000000 | 0.088792 | 0.088792 | 0.000000 | 0.950021 | 0.950021 | 0.933912 | 0.933912 | 0.000000 |

Only `data_airfoil` selected a nonzero CLEAR+ beta in the checkpointed portion.

## Beta/lambda/gamma summaries

Computed from the 12 completed marginal rows per method.

| method | jobs | beta > 0 | beta mean | beta min | beta median | beta max | lambda mean | lambda min | lambda median | lambda max | gamma mean | gamma min | gamma median | gamma max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CLEAR | 12 | 0 | 0.0000000000 | 0.000000 | 0.000000 | 0.000000 | 0.4747394953 | 0.000000 | 0.371206 | 1.317498 | 1.2568627817 | 0.796000 | 1.243209 | 1.707024 |
| CLEAR+ | 12 | 1 | 0.3375305091 | 0.000000 | 0.000000 | 4.050366 | 0.4790712887 | 0.000000 | 0.397197 | 1.317498 | 1.1970629402 | 0.688083 | 1.151301 | 1.707024 |

Rounded CLEAR+ beta counts:

| beta | count |
|---:|---:|
| 0.000000 | 11 |
| 4.050366 | 1 |

At 6-decimal rounding, lambda and gamma values are unique across the 12 completed jobs for each method. CLEAR+ differs from CLEAR only on `data_airfoil` in this partial run:

| dataset | CLEAR lambda | CLEAR+ lambda | CLEAR gamma | CLEAR+ gamma | CLEAR+ beta |
|---|---:|---:|---:|---:|---:|
| data_airfoil | 0.204762 | 0.256744 | 1.405681 | 0.688083 | 4.050366 |

## Slowest completed datasets

| rank | dataset | job seconds |
|---:|---|---:|
| 1 | data_diamond | 1277.3 |
| 2 | data_qsar | 761.3 |
| 3 | data_miami_housing | 658.9 |
| 4 | data_naval_propulsion | 540.9 |
| 5 | data_computer | 339.6 |
| 6 | data_parkinsons | 232.5 |
| 7 | data_kin8nm | 199.3 |
| 8 | data_powerplant | 148.4 |

Important timing note: completed jobs sum to 4279.8 seconds. Since the command timed out at 7200 seconds while in `data_superconductor`, that dataset consumed roughly the remaining wall time without checkpointing. Current settings therefore have a hard lower bound of more than 2 hours for all 17 datasets at seed index 0.

## Timing estimates for larger runs

Current completed run settings:

```text
seed indices: 0
methods: clear clear-plus
clear_n_boot: 20
clear_n_estimators: 50
completed: 12/17 datasets
timeout: 2h before data_superconductor checkpointed
```

Scaling assumptions:

- Treat runtime as roughly proportional to `n_boot * n_estimators * number_of_seeds`.
- This is only a coarse estimate. The observed run shows strong dataset effects, and `data_superconductor` was not checkpointed after roughly 49 minutes of in-progress compute.
- The current all-17 seed-0 runtime is strictly greater than 2 hours at n_boot=20, n_estimators=50.

For all 17 datasets, seeds 0..4, n_boot=50, n_estimators=100:

- Per-seed factor vs current settings: `(50 * 100) / (20 * 50) = 5`.
- Five seeds makes this at least `2h * 5 * 5 = 50h`.
- A more plausible range, if the current full seed-0 pass is 3 to 5 hours after completing the remaining large datasets, is 75 to 125 hours.

For all 17 datasets, seeds 0..9, n_boot=100, n_estimators=100:

- Per-seed factor vs current settings: `(100 * 100) / (20 * 50) = 10`.
- Ten seeds makes this at least `2h * 10 * 10 = 200h`.
- A more plausible range, if the current full seed-0 pass is 3 to 5 hours, is 300 to 500 hours.

These larger runs are not appropriate as a single bounded Codex execution round under the current resource limits.

## Recommendation

Next bounded round should resume the exact same medium command and prefix once more, still with seed index 0 only and the same n_boot=20/n_estimators=50 settings. The immediate goal should be to see whether `data_superconductor` checkpoints and how costly the remaining four datasets are. Do not move to multi-seed or n_boot=50/100 runs until the medium seed-0 all-17 pass has either completed or identified a dataset that needs special handling.

If a second two-hour resume again times out in `data_superconductor`, split the remaining datasets into explicit per-dataset commands and consider adding a minimal per-job meta/summary checkpoint in the runner before any larger run. No model-code bug was patched in this round.
