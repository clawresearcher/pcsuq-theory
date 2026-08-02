# Round 8 Official PCS External-Component Benchmark Report

Date: 2026-07-04  
Owner: Codex for Anthony Ozerov. No commit or push.

## Executive Verdict

The official PCS-pickle bridge is implemented and passed a bounded Parkinsons
`run_0` smoke/benchmark.

This round used **official-generated aleatoric components + local external
calibration**:

- Epistemic components: official demo pickle `*_intervals_raw` PCS raw
  lower/median/upper arrays.
- Aleatoric components: official `CLEAR.fit_aleatoric(...,
  fit_on_residuals=True, epistemic_preds=PCS_median)` with `QRF -> rf`.
- CLEAR/CLEAR+: local `CLEAR_Regression.calibrate_from_components()` and
  `predict_from_components()`.

No local aleatoric model-fitting equivalence is claimed here.

## Files Changed

- `notes/clear-plus/official_pcs_external_benchmark.py`
  - New notes-level loader/benchmark for official PCS pickle raw intervals.
  - Runs CLEAR, CLEAR+ beta-0 identity, and nontrivial CLEAR+ beta grid on the
    same external components.
- `notes/clear-plus/official_pcs_external_benchmark_results.json`
  - JSON output for the smoke and capped benchmark.
- `notes/clear-plus/official_pcs_external_benchmark_rows.csv`
  - Compact row table for metrics.
- `notes/clear-plus/local_official_components_results.json`
  - Refreshed by rerunning the existing Round 7 harness.
- `notes/clear-plus/round8_official_pcs_external_benchmark_report.md`
  - This report.

`clear.py` was not edited in Round 8. Existing tracked modifications in
`clear.py`, `methods.py`, `plot.py`, `regression.py`, and `simulate.py` remain
from prior work and were not reverted.

## Commands And Exit Codes

Compile check:

```bash
.venv-pcsuq-oob/bin/python -m py_compile clear.py notes/clear-plus/local_official_components_harness.py notes/clear-plus/official_pcs_external_benchmark.py
```

Exit code: `0`.

Tiny smoke first:

```bash
taskset -c 0-4 timeout 2m env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_benchmark.py --stages smoke --smoke-n-train 50 --smoke-n-calib 30 --smoke-n-test 30 --smoke-n-bootstraps 2 --out-json /tmp/official_pcs_external_benchmark_smoke.json --out-csv /tmp/official_pcs_external_benchmark_smoke.csv
```

Exit code: `0`.

Final bounded run:

```bash
taskset -c 0-4 timeout 5m env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_benchmark.py --stages smoke benchmark --smoke-n-train 50 --smoke-n-calib 30 --smoke-n-test 30 --smoke-n-bootstraps 2 --benchmark-n-train 600 --benchmark-n-calib 250 --benchmark-n-test 250 --benchmark-n-bootstraps 5 --out-json /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_benchmark_results.json --out-csv /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_external_benchmark_rows.csv
```

Exit code: `0`.

Existing local official-components harness:

```bash
taskset -c 0-4 timeout 2m env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/pcsuq-theory-private/notes/clear-plus/local_official_components_harness.py --out-json /root/repos/pcsuq-theory-private/notes/clear-plus/local_official_components_results.json
```

Exit code: `0`.

JSON validation:

```bash
wc -c notes/clear-plus/official_pcs_external_benchmark_results.json notes/clear-plus/official_pcs_external_benchmark_rows.csv && python -m json.tool notes/clear-plus/official_pcs_external_benchmark_results.json >/tmp/official_pcs_external_benchmark_json_check.txt
```

Exit code: `0`.

Ruff availability:

```bash
command -v ruff
```

Exit code: `1`.

```bash
if [ -x .venv-pcsuq-oob/bin/ruff ]; then echo .venv-pcsuq-oob/bin/ruff; else echo 'ruff missing from PATH and .venv-pcsuq-oob/bin'; fi
```

Exit code: `0`; output: `ruff missing from PATH and .venv-pcsuq-oob/bin`.
Ruff was not run.

## Dataset And Component Path

- Pickle:
  `/root/repos/clear-official/models/demo/data_parkinsons_pcs_results_95.pkl`
- Dataset label: `data_parkinsons`
- Run: `run_0`
- Coverage target: `0.95` (`alpha=0.05`)
- Top PCS model: `QRF`, mapped to official CLEAR model type `rf`
- QRF params: `n_estimators=100`, `min_samples_leaf=10`,
  `random_state=777`, `n_jobs=1`
- Lambda grid: `[0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]`
- CLEAR beta grid: `[0.0]`
- CLEAR+ beta grid: `[0.0, 0.01, 0.03, 0.1, 0.3, 1.0]`

## Results

### Smoke: 50 Train / 30 Calib / 30 Test, n_bootstraps=2

| method | coverage | mean width | normalized width | lambda | gamma | beta | calib pinball | test pinball |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CLEAR | 0.9666666667 | 14.4640830253 | 0.3538890635 | 3.0 | 0.6952214516 | 0.0 | 0.2102468267 | 0.2096939989 |
| CLEAR+ beta=0 | 0.9666666667 | 14.4640830253 | 0.3538890635 | 3.0 | 0.6952214516 | 0.0 | 0.2102468267 | 0.2096939989 |
| CLEAR+ | 0.9666666667 | 13.5800928179 | 0.3322606985 | 3.0 | 0.5954874895 | 1.0 | 0.1949727624 | 0.2042040663 |

CLEAR+ minus CLEAR:

- Coverage delta: `0.0`
- Mean-width delta: `-0.8839902073478516`
- Normalized-width delta: `-0.021628364969192737`
- Calibration pinball delta: `-0.015274064262648407`
- Test pinball delta: `-0.005489932564797101`

Beta=0 identity: pass; max absolute interval/lambda/gamma/beta diffs all `0.0`.

### Benchmark Cap: 600 Train / 250 Calib / 250 Test, n_bootstraps=5

This is a clearly labeled cap from the official demo split, not the full
`run_0` split.

| method | coverage | mean width | normalized width | lambda | gamma | beta | calib pinball | test pinball |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CLEAR | 0.908 | 10.3814654600 | 0.2165150884 | 3.0 | 0.4682307425 | 0.0 | 0.1477564815 | 0.2352620750 |
| CLEAR+ beta=0 | 0.908 | 10.3814654600 | 0.2165150884 | 3.0 | 0.4682307425 | 0.0 | 0.1477564815 | 0.2352620750 |
| CLEAR+ | 0.9 | 10.4169056151 | 0.2172542257 | 3.0 | 0.4309548449 | 1.0 | 0.1469092687 | 0.2349214327 |

CLEAR+ minus CLEAR:

- Coverage delta: `-0.008000000000000007`
- Mean-width delta: `0.03544015517174692`
- Normalized-width delta: `0.0007391372981510325`
- Calibration pinball delta: `-0.0008472127821236297`
- Test pinball delta: `-0.00034064230179695065`

Beta=0 identity: pass; max absolute interval/lambda/gamma/beta diffs all `0.0`.

## Interpretation And Readiness

This is ready for a one-dataset real benchmark outside the demo pickle, provided
the required official PCS raw interval artifacts are available for that dataset
and split. The bridge now has a reusable loader, bounded resource controls, and
row-level JSON/CSV outputs.

Remaining before all-dataset scaling:

- Acquire or generate official PCS raw interval pickles for each dataset/run.
- Decide whether all future real-data runs should use official-generated
  aleatoric components, local-generated aleatoric components, or both.
- If local aleatoric fitting is used, add direct equivalence checks against
  official generated components on more than the tiny QRF demo path.
- Keep scaling staged by dataset/run with memory checks; this round did not run
  all datasets, multiple seeds, or full demo `run_0`.
