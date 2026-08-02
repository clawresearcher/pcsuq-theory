# Round 4 Official CLEAR Equivalence Harness

Date: 2026-07-04

Owner: Codex for Anthony Ozerov. No commit or push.

## 1. Executive Verdict

Object-level official CLEAR calibration/prediction equivalence was achieved for the bounded targets in this round.

- Layer 1 fixed arrays: official `CLEAR.calibrate`/`predict` matched the pure formula reference exactly for lambda, gamma, lower bounds, and upper bounds. The selected lambda was nonzero (`1.0`), so this is not just a zero-epistemic-weight case.
- Layer 2 demo-pickle residual QRF smoke: official `CLEAR.fit_aleatoric` on the demo Parkinsons pickle, tiny downsample, `n_bootstraps=2`, `n_jobs=1`, and QRF top model also matched the same formula reference exactly after fitting.
- This does not prove full official benchmark equivalence. It proves the official object can be loaded and its core CLEAR math can be isolated without installing `torch`, and that the residual QRF path is executable on a tiny demo slice.

Primary artifacts:

- `notes/clear-plus/official_equivalence_harness.py`
- `notes/clear-plus/official_equivalence_results.json`

## 2. Import, Shadowing, and Torch Resolution

The harness does not import `clear` normally from the workspace. The local repo has `clear.py`, so normal package-name import remains unsafe from `/root/repos/pcsuq-theory-private`.

Resolution used:

- Ran the harness from `/tmp`.
- Loaded official files by path from `/root/repos/clear-official/src/clear/`.
- Installed a process-local synthetic `clear` package so official `src/clear/clear.py` can resolve `clear.utils` and `clear.metrics`.
- Installed a process-local stub for `clear.models.general.SimultaneousQuantileRegressor`. This avoids the missing `torch` import path while keeping accidental SQR use explicit.
- Did not patch `/root/repos/clear-official`.
- Did not install `torch`.

Recorded module paths from the JSON output:

| item | path/status |
| --- | --- |
| official repo | `/root/repos/clear-official` |
| official CLEAR file | `/root/repos/clear-official/src/clear/clear.py` |
| official metrics file | `/root/repos/clear-official/src/clear/metrics.py` |
| official utils file | `/root/repos/clear-official/src/clear/utils.py` |
| synthetic package file | `/root/repos/clear-official/src/clear/__init__.py` |
| local shadow path recorded | `/root/repos/pcsuq-theory-private/clear.py` |
| SQR/torch stubbed | `true` |

Source basis:

- Official `clear.py` imports `clear.utils` and `clear.models.general.SimultaneousQuantileRegressor` at `/root/repos/clear-official/src/clear/clear.py:37` and `:40`.
- Lambda grid and constructor setup are at `/root/repos/clear-official/src/clear/clear.py:57` and `:90`.
- Residual aleatoric fitting and prediction add-back are at `/root/repos/clear-official/src/clear/clear.py:318`, `:451`, and `:528`.
- CLEAR deviations, scores, pinball loss, conformal quantile, and lambda/gamma selection are at `/root/repos/clear-official/src/clear/clear.py:554`, `:583`, `:596`, `:631`, `:713`, and `:793`.
- Prediction with external epistemic/aleatoric dictionaries is at `/root/repos/clear-official/src/clear/clear.py:943` and `:1018`.

## 3. Layer 1 Fixed-Array Results

Setup:

- No model fitting.
- Coverage `0.95`, alpha `0.05`.
- Explicit lambda grid: `[0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]`.
- Deterministic calibration/test arrays for epistemic median/lower/upper and aleatoric median/lower/upper.
- Pure numpy reference implements official additive deviations, scores, adjusted conformal quantile, and two-sided pinball loss from the source lines above.

Results:

| quantity | official object | formula reference | max abs diff |
| --- | ---: | ---: | ---: |
| lambda | 1.0 | 1.0 | 0.0 |
| gamma | 1.8077505419080484 | 1.8077505419080484 | 0.0 |
| lower interval vector | - | - | 0.0 |
| upper interval vector | - | - | 0.0 |

Verdict: pass. This is object-level official calibration/prediction equivalence on fixed arrays.

## 4. Layer 2 Demo-Pickle Residual QRF Smoke

Setup:

- Pickle: `/root/repos/clear-official/models/demo/data_parkinsons_pcs_results_95.pkl`.
- Run: `run_0` only.
- Downsample: first 50 train rows, 30 validation/calibration rows, 30 test rows.
- Top PCS model from pickle: `QRF`.
- Mapping used: `QRF -> rf`, consistent with `/root/repos/clear-official/src/experiments/utils.py:145`.
- QRF params: `n_estimators=100`, `min_samples_leaf=10`, `random_state=777`, `n_jobs=1`.
- Official `CLEAR` params: `n_bootstraps=2`, `n_jobs=1`, same explicit lambda grid as layer 1.
- Residual mode: fit on `y_train - train_intervals_raw[:, 1]`, with epistemic median appended internally during official residual prediction/add-back.

Source basis:

- Official benchmark loads PCS pickles by dataset/coverage at `/root/repos/clear-official/src/experiments/benchmark_real_data.py:470`.
- It extracts raw PCS validation intervals at `/root/repos/clear-official/src/experiments/benchmark_real_data.py:562`.
- It fits aleatoric residual models through `fit_aleatoric_model` at `/root/repos/clear-official/src/experiments/benchmark_real_data.py:1245`.
- It calibrates CLEAR with external PCS and aleatoric arrays at `/root/repos/clear-official/src/experiments/benchmark_real_data.py:1294`.
- It predicts by passing external dictionaries into `CLEAR.predict` at `/root/repos/clear-official/src/experiments/benchmark_real_data.py:1411`.

Results:

| quantity | official object | formula reference | max abs diff |
| --- | ---: | ---: | ---: |
| lambda | 3.0 | 3.0 | 0.0 |
| gamma | 0.6952214516264943 | 0.6952214516264943 | 0.0 |
| lower interval vector | - | - | 0.0 |
| upper interval vector | - | - | 0.0 |

Additional smoke metrics on the 30-row test slice:

| metric | value |
| --- | ---: |
| coverage | 0.9666666666666667 |
| mean width | 14.464083025278219 |
| layer elapsed seconds | 1.3017559051513672 |
| whole harness elapsed seconds | 3.012622594833374 |

Verdict: pass for tiny official residual QRF execution and object-vs-formula equivalence.

Unresolved local comparison: the current local `CLEAR_Regression` cannot directly consume external PCS raw interval arrays or official pickles. It fits its own epistemic ensemble and then calibrates on its own components. The harness therefore records the local API comparison as `not_run` rather than pretending the two APIs are already aligned.

## 5. Exact Commands and Resource Limits

Syntax check:

```bash
.venv-pcsuq-oob/bin/python -m py_compile notes/clear-plus/official_equivalence_harness.py
```

Exit code: `0`.

Harness run:

```bash
taskset -c 0-4 timeout 2m env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
  /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python \
  /root/repos/pcsuq-theory-private/notes/clear-plus/official_equivalence_harness.py \
  --out-json /root/repos/pcsuq-theory-private/notes/clear-plus/official_equivalence_results.json
```

Run directory: `/tmp`.

Exit code: `0`.

Resource limits observed in output:

- CPU affinity: cores `[0, 1, 2, 3, 4]`.
- Thread env vars all set to `1`.
- Timeout limit: `2m`.
- No all-dataset fitting.
- No multi-seed fitting.
- No package installation.

Additional check attempted:

```bash
ruff check notes/clear-plus/official_equivalence_harness.py
```

Result: `ruff` was not installed on `PATH`, matching earlier reports.

## 6. Concrete Next Bounded Round Recommendation

Patch local CLEAR in a narrow, testable way before any larger benchmark:

1. Add an official-style external-component API to local `CLEAR_Regression`, or add a separate wrapper, that accepts PCS raw arrays/pickles:
   - epistemic median/lower/upper from official PCS raw intervals;
   - aleatoric median/lower/upper from official-style QRF/QXGB/QGAM residual fitting;
   - calibration by the same lambda/gamma formula.
2. Make residual aleatoric behavior match official CLEAR by default:
   - fit residual targets using provided PCS medians;
   - augment residual-model features with the epistemic median;
   - add the epistemic median back to residual quantile predictions before forming deviations.
3. Keep CLEAR+ beta as a layer on top of the official-style combined deviations, with `beta=0` still exactly recovering official CLEAR on the same components.
4. Add a small regression test that runs `official_equivalence_harness.py` formula fixtures against the local external-component path. This should be a no-fitting test for layer 1 and a tiny demo-pickle QRF smoke for layer 2.

Only after those pass should we rerun any benchmark beyond one dataset and one seed.

## 7. Unresolved Issues

- This round used an explicit small lambda grid for speed and inspectability, not the full official paper grid. The harness can be rerun with the paper grid later, but this was not necessary to prove object-vs-formula equivalence.
- SQR/deep-ensemble paths remain untested because `torch` is absent in `.venv-pcsuq-oob` and was intentionally stubbed.
- Full official real-data benchmark equivalence remains blocked by missing full PCS model pickles, except for the demo Parkinsons pickle.
- Local `CLEAR_Regression` is not yet official-compatible at the API/data-flow level, even though the formula reference now gives a concrete target for the patch.
