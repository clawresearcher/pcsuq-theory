# PCS-UQ+ Round 1 Report

Date: 2026-07-03  
Branch: `pcsuq-plus-experiments`  
Owner: Anthony Ozerov. Hermes is PI/orchestrator. No commit or push was made.

## Recon

Read `AGENTS.md`, `regression.py`, `methods.py`, `simulate.py`, `plot.py`, `rel_lengths_plot.py`, the PCS-UQ regression tex, and the CLEAR main tex.

Relevant paper details:
- PCS-UQ regression uses raw bootstrap quantiles around the median and multiplicative gamma calibration.
- Regression experiments use 80/20 train/test; calibration methods split the 80% training portion again.
- The PCS paper emphasizes subgroup coverage and width, not only marginal coverage.
- CLEAR chooses a mixture parameter by calibration-set quantile/pinball loss after calibrating gamma for each candidate.

Dependency/resource findings:
- `conda` is not on PATH, and `/root/micromamba/micromamba env list` did not show a `pcsuq` environment. I used the available Python: `/usr/local/lib/hermes-agent/venv/bin/python` 3.11.15 with numpy 2.4.3, pandas 3.0.3, sklearn 1.9.0.
- `quantile_forest` is missing. This made the old eager `from clear import CLEAR_Regression` in `methods.py` break PCS imports. I changed CLEAR to lazy import with an honest error only when `clear` is requested.
- `ruff` is not installed, so static lint could not run.

## Implementation

Changed files:
- `regression.py`
  - Added `calibration_method="multiplicative_plus"`.
  - Added learned `self.beta`, `self.gamma`, `self.beta_grid_`, and `self.calibration_results_`.
  - Added public helpers `pinball_loss()` and `two_sided_pinball_loss()`.
  - PCS-UQ+ prediction is:
    `mid +/- gamma * ((raw half-width) + beta)`.
  - For each beta, gamma is the smallest value found by the same binary-search style coverage calibration as old PCS.
  - `gamma_min=1.0` is retained by default so `beta=0` exactly recovers current PCS behavior.
  - Adaptive beta grid: 21 squared-spaced values from 0 to a response-scale upper endpoint. The endpoint is the max of a conformal-style absolute residual quantile around the raw midpoint, the 90% absolute residual quantile, and the 90% raw average half-width quantile. This includes useful positive candidates when raw bootstrap spread is zero/tiny. Custom `beta_grid` is allowed, and beta=0 is always inserted.
- `methods.py`
  - Added `pcs-plus` and `pcsuq-plus` registry aliases.
  - Made CLEAR import lazy.
- `simulate.py`
  - Added PCS+ kwargs.
  - Removed optional CLEAR from the default method list.
  - Capped resolved `--n-jobs -1` at 5 workers.
- `plot.py`
  - Added PCS-UQ+ plot style.

## Commands Run

Environment/dependency checks:
```bash
conda info --envs
/root/micromamba/micromamba env list
python - <<'PY'
import sklearn, numpy, pandas
print(numpy.__version__, pandas.__version__, sklearn.__version__)
PY
python - <<'PY'
try:
    import quantile_forest
except Exception as e:
    print(type(e).__name__ + ': ' + str(e))
PY
```

Verification:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python -m py_compile regression.py methods.py simulate.py plot.py \
  notes/pcsuq-plus/check_pcsuq_plus.py \
  notes/pcsuq-plus/synthetic_round1.py \
  notes/pcsuq-plus/real_data_pilot.py

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python notes/pcsuq-plus/check_pcsuq_plus.py

ruff check regression.py methods.py simulate.py plot.py \
  notes/pcsuq-plus/check_pcsuq_plus.py \
  notes/pcsuq-plus/synthetic_round1.py \
  notes/pcsuq-plus/real_data_pilot.py
```

`py_compile` passed. `ruff` failed because `ruff: command not found`.

Experiments:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python notes/pcsuq-plus/synthetic_round1.py

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python notes/pcsuq-plus/real_data_pilot.py --datasets data_energy_efficiency --seeds 0 --n-boot 20 --n-estimators 50

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python notes/pcsuq-plus/real_data_pilot.py --n-boot 20 --n-estimators 50
```

The real-data pilot resumed from the first completed energy-efficiency seed and completed all 5 datasets x 5 seeds.

## Smoke Check

Output: `notes/pcsuq-plus/smoke_results.json`

| check | result |
|---|---:|
| beta=0 PCS gamma | 7.783138 |
| beta=0 PCS+ gamma | 7.783138 |
| beta=0 PCS+ beta | 0.000000 |
| max interval diff PCS vs PCS+ beta grid `[0]` | 0.000000 |
| zero-width PCS+ beta | 0.023080 |
| zero-width PCS+ gamma | 40.488399 |
| zero-width PCS+ calibration coverage | 0.900 |
| zero-width PCS+ test coverage | 0.875 |
| zero-width PCS+ calibration mean width | 1.868966 |

This verifies beta=0 equivalence and that PCS+ can create a homoscedastic floor when raw interval width is zero.

## Synthetic Experiments

Outputs:
- `notes/pcsuq-plus/synthetic_round1_raw.csv`
- `notes/pcsuq-plus/synthetic_round1_summary.csv`
- `notes/pcsuq-plus/synthetic_round1_calibration_grid.csv`
- `notes/pcsuq-plus/synthetic_round1_meta.json`

Settings: alpha 0.1, 8 seeds, n_train 200, n_calib 200, n_test 2000, linear base model. `zero_width_homoscedastic` uses `n_boot=None`; the other two scenarios use 30 bootstraps.

Marginal results:

| scenario | PCS cov | PCS+ cov | PCS width | PCS+ width | width delta | PCS+ beta | PCS+ gamma |
|---|---:|---:|---:|---:|---:|---:|---:|
| bootstrap_homoscedastic | 0.891 | 0.901 | 3.693 | 3.323 | -10.0% | 1.350 | 1.174 |
| two_group_heteroscedastic | 0.904 | 0.894 | 5.630 | 3.997 | -29.0% | 0.052 | 8.269 |
| zero_width_homoscedastic | 0.000 | 0.895 | 0.000 | 3.270 | n/a | 0.225 | 134.168 |

Subgroup/conditional results:

| scenario | method | group | coverage | width |
|---|---|---|---:|---:|
| bootstrap_homoscedastic | PCS | x_high | 0.885 | 3.583 |
| bootstrap_homoscedastic | PCS | x_low | 0.896 | 3.792 |
| bootstrap_homoscedastic | PCS+ | x_high | 0.903 | 3.319 |
| bootstrap_homoscedastic | PCS+ | x_low | 0.899 | 3.326 |
| two_group_heteroscedastic | PCS | group_0_low_noise | 0.874 | 1.597 |
| two_group_heteroscedastic | PCS | group_1_high_noise | 0.975 | 15.094 |
| two_group_heteroscedastic | PCS+ | group_0_low_noise | 0.902 | 1.700 |
| two_group_heteroscedastic | PCS+ | group_1_high_noise | 0.875 | 9.414 |
| zero_width_homoscedastic | PCS | x_high | 0.000 | 0.000 |
| zero_width_homoscedastic | PCS | x_low | 0.000 | 0.000 |
| zero_width_homoscedastic | PCS+ | x_high | 0.897 | 3.270 |
| zero_width_homoscedastic | PCS+ | x_low | 0.893 | 3.270 |

Interpretation:
- PCS+ is doing exactly what Anthony expected in the zero-width/homoscedastic floor case.
- In homoscedastic bootstrap data, PCS+ improved marginal coverage and reduced width.
- In the two-group heteroscedastic case, PCS+ improved the low-noise group but undercovered the high-noise group. The pinball objective rewarded a much shorter high-noise interval, so subgroup coverage got worse despite decent marginal coverage.

## Real-Data Pilot

Outputs:
- `notes/pcsuq-plus/real_pilot_raw.csv`
- `notes/pcsuq-plus/real_pilot_summary.csv`
- `notes/pcsuq-plus/real_pilot_subgroup_by_seed.csv`
- `notes/pcsuq-plus/real_pilot_meta.json`

Settings:
- Datasets: `data_energy_efficiency`, `data_concrete`, `data_insurance`, `data_airfoil`, `data_ca_housing`.
- 5 seeds: 0-4.
- External split 80/20; train+calib capped at 5000; train/calib split 50/50.
- Same trained bootstrap ensemble reused for PCS and PCS+ within each dataset/seed.
- Base model: `RandomForestRegressor(n_estimators=50, min_samples_leaf=5, max_features=0.33, n_jobs=1, random_state=seed)`.
- PCS bootstraps: 20.
- Subgroups: top `importances.csv` feature, using `bin_df.pkl` bins. Minimum subgroup n=20.

Delta table:

| dataset | scope | PCS cov | PCS+ cov | cov delta | PCS worst subgroup | PCS+ worst subgroup | PCS width | PCS+ width | width delta | PCS+ beta | PCS+ gamma |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| data_airfoil | marginal | 0.899 | 0.908 | 0.009 | n/a | n/a | 0.458 | 0.401 | -12.4% | 2.241 | 1.865 |
| data_airfoil | subgroup_avg | 0.886 | 0.875 | -0.011 | 0.858 | 0.818 | 0.497 | 0.429 | -13.6% | 2.241 | 1.865 |
| data_ca_housing | marginal | 0.896 | 0.898 | 0.002 | n/a | n/a | 0.403 | 0.375 | -6.9% | 5051.677 | 3.827 |
| data_ca_housing | subgroup_avg | 0.886 | 0.863 | -0.022 | 0.847 | 0.813 | 0.646 | 0.578 | -10.6% | 5051.677 | 3.827 |
| data_concrete | marginal | 0.896 | 0.917 | 0.020 | n/a | n/a | 0.360 | 0.333 | -7.6% | 3.514 | 2.091 |
| data_concrete | subgroup_avg | 0.900 | 0.928 | 0.027 | 0.877 | 0.897 | 0.444 | 0.415 | -6.5% | 3.514 | 2.091 |
| data_energy_efficiency | marginal | 0.900 | 0.904 | 0.004 | n/a | n/a | 0.137 | 0.135 | -1.3% | 0.058 | 3.045 |
| data_energy_efficiency | subgroup_avg | 0.900 | 0.904 | 0.004 | 0.871 | 0.869 | 0.257 | 0.255 | -0.8% | 0.058 | 3.045 |
| data_insurance | marginal | 0.901 | 0.903 | 0.002 | n/a | n/a | 0.288 | 0.286 | -0.9% | 661.486 | 3.424 |
| data_insurance | subgroup_avg | 0.874 | 0.868 | -0.007 | 0.829 | 0.808 | 0.510 | 0.488 | -4.3% | 661.486 | 3.424 |

Across these five datasets:

| scope | mean cov delta | mean width delta | datasets width smaller | datasets coverage improved |
|---|---:|---:|---:|---:|
| marginal | +0.008 | -5.8% | 5/5 | 5/5 |
| subgroup_avg | -0.002 | -7.2% | 5/5 | 2/5 |

Interpretation:
- Marginally, PCS+ looks promising in this lean pilot: every dataset had smaller normalized mean width and slightly higher marginal coverage.
- Subgroup-wise, evidence is mixed to negative. PCS+ improved concrete and roughly tied energy efficiency, but subgroup coverage degraded on airfoil, CA housing, and insurance. Worst subgroup coverage dropped in 4/5 datasets.
- This matches the synthetic two-group warning: optimizing beta by marginal pinball loss can trade away high-uncertainty subgroup coverage for shorter intervals.
- Large beta values on insurance and CA housing are in raw response units; those datasets have large y ranges.

## Blockers and Limitations

- Could not use the requested `conda` environment because it is not available on PATH and no `pcsuq` micromamba env was listed.
- Could not run CLEAR because `quantile_forest` is missing.
- Could not run `ruff check` because `ruff` is not installed.
- Real-data pilot is intentionally lean: 20 bootstraps and 50-tree RFs, not the full paper model-selection stack.
- Subgroup pilot used only the single top `importances.csv` feature. The original PCS scripts evaluate multiple important features.
- PCS+ beta selection reuses the calibration set for both choosing beta and gamma, following the CLEAR-style quick evaluation, but this can overfit the calibration objective.

## Recommended Next Round

1. Run a broader but still bounded real-data job: all 17 datasets x 5 seeds, same script, and top 5 subgroup features. Keep `n_boot=20` first; scale to 50 only if timing stays safe.
2. Add a subgroup-aware diagnostic objective, not necessarily for final training, to flag beta choices that improve marginal pinball while hurting subgroup coverage.
3. Try a validation/calibration split for beta vs gamma selection to see whether subgroup degradation is partly calibration-set overfitting.
4. Compare against additive conformal and studentized baselines in the same pilot table.
5. If CLEAR is needed, install `quantile_forest` in the intended environment and re-run only the small synthetic/5-dataset pilot first.
