# Round 7 CLEAR Official-Component Patch Report

Date: 2026-07-04  
Owner: Codex for Anthony Ozerov. No commit or push.

## Executive Verdict

Local CLEAR now has an official-style external-component path and matches the
Round 4 formula fixtures exactly on the bounded checks run here.

- Fixed arrays: pass, with lambda `1.0`, gamma `1.8077505419080484`, and max lower/upper interval diff `0.0`.
- CLEAR+ beta identity: pass, with `beta_grid=[0]` producing exact ordinary CLEAR intervals for the same components.
- Demo-pickle tiny QRF residual components: pass, with lambda `3.0`, gamma `0.6952214516264943`, and max lower/upper interval diff `0.0`.
- Backward-compatible fitted local smoke: pass on a tiny synthetic dataset.

No all-dataset benchmark, multi-seed benchmark, package install, commit, or push was run.

## Files Changed

Changed in this round:

- `clear.py`
  - Added `components_from_arrays(...)`.
  - Added `CLEAR_Regression.calibrate_from_components(...)`.
  - Added `CLEAR_Regression.predict_from_components(...)`.
  - Normalized official-style component dicts/arrays.
  - Shared calibration/prediction math between fitted and external components.
  - Shifted residual aleatoric quantile predictions back to y-scale before computing aleatoric deviations.
  - Changed `include_epistemic_pred_feature` default to `True`.
- `notes/clear-plus/local_official_components_harness.py`
  - New local equivalence harness.
- `notes/clear-plus/local_official_components_results.json`
  - Final pass results from the harness.
- `notes/clear-plus/clear_plus_benchmark.py`
  - CLEAR benchmark runner now defaults to official residual feature augmentation.
  - Added `--clear-no-include-fhat-feature` to reproduce older local approximations.
- `notes/clear-plus/round7_clear_official_components_patch_report.md`
  - This report.

Pre-existing modified files still shown by `git status` before and after this round: `methods.py`, `plot.py`, `regression.py`, `simulate.py`. I did not revert or rewrite those unrelated changes.

## Commands And Exit Codes

Pre-patch TDD harness run, expected failure:

```bash
taskset -c 0-4 timeout 2m env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/pcsuq-theory-private/notes/clear-plus/local_official_components_harness.py --out-json /root/repos/pcsuq-theory-private/notes/clear-plus/local_official_components_results.json
```

Exit code: `1`. Expected failure: local `clear` lacked `components_from_arrays` and external-component methods.

Final local equivalence harness:

```bash
taskset -c 0-4 timeout 2m env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 /root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python /root/repos/pcsuq-theory-private/notes/clear-plus/local_official_components_harness.py --out-json /root/repos/pcsuq-theory-private/notes/clear-plus/local_official_components_results.json
```

Exit code: `0`.

Expanded compile check:

```bash
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python -m py_compile clear.py notes/clear-plus/official_equivalence_harness.py notes/clear-plus/local_official_components_harness.py notes/clear-plus/clear_plus_benchmark.py
```

Exit code: `0`.

Required final compile check:

```bash
/root/repos/pcsuq-theory-private/.venv-pcsuq-oob/bin/python -m py_compile clear.py notes/clear-plus/official_equivalence_harness.py
```

Exit code: `0`.

Optional lint probe:

```bash
ruff check clear.py notes/clear-plus/local_official_components_harness.py notes/clear-plus/official_equivalence_harness.py notes/clear-plus/clear_plus_benchmark.py
```

Exit code: `127`; `ruff` is not installed on `PATH`.

## Numerical Results

All results below are from `notes/clear-plus/local_official_components_results.json`.

### Fixed Arrays

- Status: `pass`
- Coverage: `0.95`
- Lambda grid: `[0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]`
- Local lambda: `1.0`
- Reference lambda: `1.0`
- Local gamma: `1.8077505419080484`
- Reference gamma: `1.8077505419080484`
- Max absolute lambda diff: `0.0`
- Max absolute gamma diff: `0.0`
- Max absolute lower interval diff: `0.0`
- Max absolute upper interval diff: `0.0`

### CLEAR+ Beta Identity

- Status: `pass`
- Ordinary CLEAR: lambda `1.0`, gamma `1.8077505419080484`, beta `0.0`
- CLEAR+ with `beta_grid=[0]`: lambda `1.0`, gamma `1.8077505419080484`, beta `0.0`
- Max absolute interval diff: `0.0`
- Max absolute lambda diff: `0.0`
- Max absolute gamma diff: `0.0`
- Max absolute beta diff: `0.0`

### Demo-Pickle Tiny Residual Check

- Status: `pass`
- Pickle: `/root/repos/clear-official/models/demo/data_parkinsons_pcs_results_95.pkl`
- Run: `run_0`
- Top model: `QRF`, mapped to `rf`
- Tiny sizes: train `50`, calibration `30`, test `30`
- Official residual QRF component generation used `n_bootstraps=2`, `n_jobs=1`
- Local lambda: `3.0`
- Reference lambda: `3.0`
- Local gamma: `0.6952214516264943`
- Reference gamma: `0.6952214516264943`
- Max absolute lambda diff: `0.0`
- Max absolute gamma diff: `0.0`
- Max absolute lower interval diff: `0.0`
- Max absolute upper interval diff: `0.0`
- Test-slice coverage: `0.9666666666666667`
- Test-slice mean width: `14.464083025278219`

The official import path still used the Round 4 process-local synthetic package and SQR/torch stub. No `torch` install was required.

### Backward-Compatible Smoke

- Status: `pass`
- Tiny synthetic sizes: train `45`, calibration `20`, test `25`
- Local fitted API: `CLEAR_Regression.train().calibrate().predict()`
- Model family: `linear`
- Interval shape: `[25, 2]`
- Lambda: `1.0`
- Gamma: `0.7932165743761237`
- Beta: `0.0`
- Coverage on this small smoke slice: `0.56`
- Mean width: `0.9780361637707143`
- `include_epistemic_pred_feature`: `true`

The low smoke coverage is not interpreted scientifically; this was only an API/execution check on a tiny synthetic sample.

## Implementation Notes

The new local external-component API accepts either dicts with `median`, `lower`, and `upper`, or `(n, 3)` arrays ordered as lower, median, upper. The helper `components_from_arrays(...)` uses explicit median/lower/upper arguments for both epistemic and aleatoric components.

The local fitted residual path now returns aleatoric quantiles on the y-scale after adding back the epistemic median. This matches the official semantics used by external fitted residual aleatoric components.

CLEAR+ beta remains layered as:

```text
aleatoric_deviation + lambda * epistemic_deviation + beta
```

With `beta_grid=[0]`, the local CLEAR+ path exactly recovers ordinary CLEAR on the same components in the harness.

## Unresolved Gaps Before Scaling Benchmarks

- This round proves local consumption of official-style components and exact formula equivalence. It does not prove full local fitted QRF/QXGB/QGAM aleatoric model equivalence to official fitting across datasets.
- The official SQR/deep path remains untested because `torch` is absent and intentionally stubbed.
- Only the demo Parkinsons PCS pickle is available locally from the official repo; full official model pickles are still unavailable.
- The equivalence fixtures use the bounded Round 4 lambda grid, not the full paper grid, though local CLEAR still defaults to the full paper grid.
- Existing older CLEAR/CLEAR+ artifacts generated with residual feature augmentation disabled should not be mixed with new official-style runs.

## Next Bounded Recommendation

Add a small official PCS-pickle component loader around the new external-component API, then run one dataset, one seed, and one CLEAR/CLEAR+ beta grid using external PCS raw intervals plus official-style aleatoric components. Keep the same JSON-style equivalence summary and do not scale to all datasets until that one-dataset external-component benchmark is numerically audited.
