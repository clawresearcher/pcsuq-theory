# PCS-UQ+ Round 2 Report

Date: 2026-07-03  
Branch: `pcsuq-plus-experiments`  
Owner: Anthony Ozerov. Hermes is PI/orchestrator. No commit or push was made.

## Goal

Round 2 tested whether PCS-UQ+ is broadly promising on real regression data, or whether marginal pinball-loss beta selection systematically trades away subgroup coverage.

The key change in this round was a new resumable experiment script:

- `notes/pcsuq-plus/real_data_round2.py`

No core PCS implementation files were edited in this round.

## Environment And Resource Notes

- `conda` is not on PATH in this workspace, so the requested `pcsuq` conda environment could not be used.
- Python used: `/usr/local/lib/hermes-agent/venv/bin/python`, version 3.11.15.
- All Python experiment and verification commands were run with:
  `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`.
- All random forests used `n_jobs=1`.
- Experiments were run sequentially. No overlapping heavy experiment jobs were launched.
- `notes/logs/*.log` files are present in the workspace, but they were not used as experiment artifacts and nothing was added or committed.
- `ruff` is not installed: `ruff: command not found`.

## Script Features

`real_data_round2.py` supports:

- automatic discovery of the 17 PCS_UQ regression datasets in `/root/repos/PCS_UQ/experiments/data/regression`
- seeds 0-4
- external 80/20 train/test split
- cap of train+calib at 5000
- default 50/50 train/calib split inside the capped 80% pool
- top 5 subgroup features from `importances.csv`, using `bin_df.pkl` bins when present
- per-feature subgroup rows in raw output
- dataset/seed diagnostics for beta, gamma, calibration pinball loss, marginal metrics, subgroup-average metrics, worst subgroup coverage, and PCS+ minus PCS deltas
- config-hash guarded resume, so an existing output path cannot silently mix incompatible configs
- `--split-mode beta_split`, which uses train 50%, beta-selection 25%, final gamma-calibration 25% inside the capped 80% pool

## Exact Commands

Environment checks:

```bash
which conda
which python
python -V
which ruff
```

Round-2 script smoke:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python notes/pcsuq-plus/real_data_round2.py \
  --datasets data_energy_efficiency --seeds 0 \
  --raw-out notes/pcsuq-plus/real_round2_script_smoke_raw.csv \
  --summary-out notes/pcsuq-plus/real_round2_script_smoke_summary.csv \
  --subgroup-seed-out notes/pcsuq-plus/real_round2_script_smoke_subgroup_by_seed.csv \
  --feature-summary-out notes/pcsuq-plus/real_round2_script_smoke_feature_summary.csv \
  --meta-out notes/pcsuq-plus/real_round2_script_smoke_meta.json
```

Full all-17 PCS vs PCS+ run:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python notes/pcsuq-plus/real_data_round2.py
```

Beta-split variant on the original five pilot datasets:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python notes/pcsuq-plus/real_data_round2.py \
  --split-mode beta_split \
  --datasets data_energy_efficiency data_concrete data_insurance data_airfoil data_ca_housing \
  --raw-out notes/pcsuq-plus/real_beta_split_raw.csv \
  --summary-out notes/pcsuq-plus/real_beta_split_summary.csv \
  --subgroup-seed-out notes/pcsuq-plus/real_beta_split_subgroup_by_seed.csv \
  --feature-summary-out notes/pcsuq-plus/real_beta_split_feature_summary.csv \
  --meta-out notes/pcsuq-plus/real_beta_split_meta.json
```

Verification:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python -m py_compile regression.py methods.py simulate.py plot.py \
  notes/pcsuq-plus/check_pcsuq_plus.py \
  notes/pcsuq-plus/synthetic_round1.py \
  notes/pcsuq-plus/real_data_pilot.py \
  notes/pcsuq-plus/real_data_round2.py

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python notes/pcsuq-plus/check_pcsuq_plus.py

ruff check regression.py methods.py simulate.py plot.py \
  notes/pcsuq-plus/check_pcsuq_plus.py \
  notes/pcsuq-plus/synthetic_round1.py \
  notes/pcsuq-plus/real_data_pilot.py \
  notes/pcsuq-plus/real_data_round2.py
```

`py_compile` passed. The smoke check passed. `ruff` failed because the executable is unavailable.

Smoke check highlights:

| check | value |
|---|---:|
| beta=0 PCS gamma | 7.783138 |
| beta=0 PCS+ gamma | 7.783138 |
| beta=0 PCS+ beta | 0.000000 |
| beta=0 max interval diff | 0.000000 |
| zero-width PCS+ beta | 0.023080 |
| zero-width PCS+ gamma | 40.488399 |
| zero-width PCS+ calibration coverage | 0.900 |
| zero-width PCS+ test coverage | 0.875 |

## Output Paths

All-17 run:

- `notes/pcsuq-plus/real_all17_raw.csv`
- `notes/pcsuq-plus/real_all17_summary.csv`
- `notes/pcsuq-plus/real_all17_subgroup_by_seed.csv`
- `notes/pcsuq-plus/real_all17_feature_summary.csv`
- `notes/pcsuq-plus/real_all17_meta.json`

Beta-split run:

- `notes/pcsuq-plus/real_beta_split_raw.csv`
- `notes/pcsuq-plus/real_beta_split_summary.csv`
- `notes/pcsuq-plus/real_beta_split_subgroup_by_seed.csv`
- `notes/pcsuq-plus/real_beta_split_feature_summary.csv`
- `notes/pcsuq-plus/real_beta_split_meta.json`

## All-17 Settings

- Datasets: all 17 discovered PCS_UQ regression datasets.
- Seeds: 0, 1, 2, 3, 4.
- Total jobs: 85 dataset/seed pairs.
- Config hash: `5b72783cb9631955`.
- Base model: `RandomForestRegressor(n_estimators=50, min_samples_leaf=5, max_features=0.33, n_jobs=1, random_state=seed)`.
- PCS bootstraps: 20.
- Train/test split: 80/20.
- Train+calib cap: 5000.
- Train/calib split: 50/50.
- Subgroups: top 5 importance features, using `bin_df.pkl` bins where available.
- Minimum subgroup test size: 20.

Timing:

| run | jobs | total seconds | mean job seconds | max job seconds |
|---|---:|---:|---:|---:|
| all17 shared calibration | 85 | 819.9 | 9.6 | 25.3 |
| beta split pilot | 25 | 96.8 | 3.8 | 9.5 |

## All-17 Aggregate Results

Dataset-level PCS+ minus PCS deltas:

| metric | datasets improved | mean delta |
|---|---:|---:|
| marginal width scaled | 17/17 | -0.0225 |
| marginal coverage | 10/17 | +0.0017 |
| subgroup-average coverage | 8/17 | +0.0002 |
| worst subgroup coverage | 6/17 | -0.0086 |

Mean over dataset-level summaries:

| method | marginal coverage | marginal width scaled | subgroup-average coverage | worst subgroup coverage | calibration pinball |
|---|---:|---:|---:|---:|---:|
| PCS | 0.9000 | 0.2922 | 0.9001 | 0.8485 | 977.2306 |
| PCS+ | 0.9018 | 0.2697 | 0.9004 | 0.8400 | 964.9506 |

Warning flag definition: PCS+ improves marginal width or marginal pinball loss, while worsening worst subgroup coverage for the same dataset/seed.

- Warning flags: 48/85 dataset/seed runs.
- Warning appeared in 15/17 datasets.

Dataset-level deltas:

| dataset | marginal cov delta | marginal width delta | subgroup avg cov delta | worst subgroup cov delta | warning seeds |
|---|---:|---:|---:|---:|---:|
| data_airfoil | +0.0093 | -0.0569 | +0.0072 | -0.0228 | 4 |
| data_ca_housing | +0.0017 | -0.0277 | -0.0021 | -0.0325 | 5 |
| data_computer | -0.0011 | -0.0114 | -0.0021 | -0.0066 | 2 |
| data_concrete | +0.0204 | -0.0274 | +0.0188 | +0.0215 | 0 |
| data_debutanizer | -0.0079 | -0.0291 | -0.0075 | -0.0045 | 3 |
| data_diamond | -0.0002 | -0.0168 | -0.0053 | -0.0411 | 5 |
| data_elevator | +0.0014 | -0.0199 | +0.0029 | +0.0204 | 0 |
| data_energy_efficiency | +0.0039 | -0.0018 | +0.0043 | +0.0064 | 1 |
| data_insurance | +0.0022 | -0.0026 | +0.0001 | -0.0152 | 3 |
| data_kin8nm | +0.0026 | -0.0394 | +0.0027 | +0.0064 | 1 |
| data_miami_housing | +0.0002 | -0.0072 | -0.0009 | -0.0118 | 4 |
| data_naval_propulsion | -0.0022 | -0.0001 | -0.0021 | -0.0070 | 4 |
| data_parkinsons | -0.0003 | -0.0207 | +0.0001 | +0.0063 | 1 |
| data_powerplant | +0.0004 | -0.0195 | -0.0001 | +0.0136 | 1 |
| data_protein_structure | +0.0023 | -0.0216 | +0.0015 | -0.0008 | 4 |
| data_qsar | -0.0019 | -0.0570 | -0.0120 | -0.0425 | 5 |
| data_superconductor | -0.0015 | -0.0233 | -0.0012 | -0.0356 | 5 |

Worst dataset-level regressions in worst subgroup coverage:

| dataset | worst subgroup cov delta | subgroup avg cov delta | marginal width delta | marginal cov delta |
|---|---:|---:|---:|---:|
| data_qsar | -0.0425 | -0.0120 | -0.0570 | -0.0019 |
| data_diamond | -0.0411 | -0.0053 | -0.0168 | -0.0002 |
| data_superconductor | -0.0356 | -0.0012 | -0.0233 | -0.0015 |
| data_ca_housing | -0.0325 | -0.0021 | -0.0277 | +0.0017 |
| data_airfoil | -0.0228 | +0.0072 | -0.0569 | +0.0093 |

Worst feature-level coverage minima:

| dataset | feature rank | feature | mean cov delta | min cov delta | width delta |
|---|---:|---|---:|---:|---:|
| data_airfoil | 1 | frequency | -0.0105 | -0.0938 | -0.0638 |
| data_qsar | 1 | FCFP6_1024_652_1.0 | -0.0250 | -0.0898 | -0.1006 |
| data_qsar | 2 | FCFP6_1024_867_1.0 | -0.0204 | -0.0597 | -0.0990 |
| data_ca_housing | 1 | med_income | -0.0224 | -0.0494 | -0.0495 |
| data_superconductor | 4 | range_atomic_radius | -0.0022 | -0.0415 | -0.0268 |
| data_airfoil | 2 | suction-side-displacement-thickness | +0.0086 | -0.0405 | -0.0583 |
| data_debutanizer | 4 | u1 | -0.0071 | -0.0400 | -0.0287 |
| data_superconductor | 5 | std_ThermalConductivity | -0.0013 | -0.0388 | -0.0232 |
| data_airfoil | 4 | chord-length | +0.0125 | -0.0381 | -0.0533 |
| data_insurance | 1 | smoker_yes | -0.0067 | -0.0364 | -0.0176 |

## Beta-Split Variant

The beta-split variant was run on the original five pilot datasets only. It selected beta on one split and recalibrated gamma on a separate split.

Config hash: `e29b9857dcafdaf0`.

Aggregate PCS+ minus PCS deltas:

| metric | datasets improved | mean delta |
|---|---:|---:|
| marginal width scaled | 4/5 | -0.0194 |
| marginal coverage | 5/5 | +0.0094 |
| subgroup-average coverage | 5/5 | +0.0079 |
| worst subgroup coverage | 2/5 | -0.0087 |

Warning flags:

- 14/25 dataset/seed runs.
- 5/5 datasets had at least one warning seed.

Dataset-level beta-split deltas:

| dataset | marginal cov delta | marginal width delta | subgroup avg cov delta | worst subgroup cov delta | warning seeds |
|---|---:|---:|---:|---:|---:|
| data_airfoil | +0.0166 | -0.0436 | +0.0154 | -0.0203 | 3 |
| data_ca_housing | +0.0065 | -0.0207 | +0.0035 | -0.0287 | 5 |
| data_concrete | +0.0184 | -0.0330 | +0.0171 | +0.0095 | 2 |
| data_energy_efficiency | +0.0026 | -0.0023 | +0.0029 | +0.0068 | 1 |
| data_insurance | +0.0030 | +0.0026 | +0.0007 | -0.0110 | 3 |

Interpretation: beta splitting improves marginal and subgroup-average behavior on this small five-dataset subset, but it does not remove the worst-subgroup failure mode. The fact that all five datasets still have warning seeds suggests calibration-set overfitting is not the only issue. The objective itself is still marginal.

## Interpretation

PCS+ is effective as a marginal efficiency adjustment:

- It reduced scaled marginal width on every one of the 17 real datasets.
- Mean marginal coverage slightly improved, from 0.9000 to 0.9018.
- Mean calibration pinball loss improved.

But the subgroup warning persists:

- Worst subgroup coverage worsened on 11/17 datasets.
- Mean worst subgroup coverage dropped from 0.8485 to 0.8400.
- The warning flag appeared in 48/85 seed-level runs and 15/17 datasets.
- The largest worst-subgroup regressions happened exactly in cases where PCS+ materially shortened intervals.

The all-17 evidence supports the round-1 concern. Current PCS+ is not broadly subgroup-safe. It looks like a useful marginal-width trick, not a reliable conditional/subgroup coverage improvement. If the scientific claim is about subgroup uncertainty quantification, the current marginal pinball beta selection should not be presented as broadly promising without a different selection objective or explicit caveat.

## Skipped Or Failed

- Could not use `conda`/`pcsuq`: `conda` is not available on PATH.
- Could not run `ruff check`: `ruff` is not installed.
- Did not add additive conformal or studentized baselines; all-17 PCS vs PCS+ evidence was the priority.
- Did not run beta-split on all 17 datasets; the cheap variant was intentionally limited to the original five pilot datasets after the all-17 main result.
- No commit or push was made.

## Recommended Next Round Or Stop Condition

Do not scale the current marginal pinball-loss PCS+ as a subgroup-safe method.

If continuing, the next round should test a subgroup-aware beta choice, for example selecting beta by a constrained objective over the top calibration subgroups: retain marginal coverage while minimizing width subject to a minimum subgroup coverage floor, or penalize worst subgroup undercoverage directly. Compare that against additive conformal and studentized baselines only after the subgroup-aware objective is defined.

Suggested stop condition: if a subgroup-aware PCS+ variant cannot improve worst subgroup coverage on at least half of the all-17 datasets while preserving most of the marginal width gain, stop positioning PCS+ as a broadly promising PCS-UQ extension and frame it only as a marginal-efficiency ablation.
