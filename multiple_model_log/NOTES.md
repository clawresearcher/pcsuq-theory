# Multiple Model Log Experiment Notes

## What Was Done

- Added a log-mean DGP experiment comparing PCS ensembles with:
  - linear model only
  - quadratic model only
  - linear and quadratic models together
- Moved the experiment script into this folder:
  - `multiple_model_log/log_mean_experiment.py`
- Moved the final output directory into this folder:
  - `multiple_model_log/results/`
- Updated the script so it can still import `regression.py` from the repository root.
- Added `--out-dir` to the script so reruns can write directly to `multiple_model_log/results/`.

## Current Experiment Settings

Final run command:

```bash
python multiple_model_log/log_mean_experiment.py --n 200 --train-frac 0.5 --n-boot 50 --out-dir multiple_model_log/results
```

This corresponds to:

- 100 training points
- 100 calibration points
- 50 bootstrap replicates per base model
- 50 experiment repetitions
- 2000 test points per test region
- DGP mean: `E[y | x] = log(x)`
- Training support: `x in [0.2, 4.0]`
- Plot/evaluation support: `x in [0.2, 6.0]`
- Noise SD: `0.25`
- Alpha: `0.1`

## Plot Status

- Plots use TeX rendering.
- `example_intervals.png` has:
  - shared y-axis range across all method panels
  - x-axis restricted to `[0.2, 6.0]`
  - grayscale interval bands
  - black calibration points only
  - calibration points plotted above the PCS interval
  - fixed dashed linestyle for PCS center in every panel
  - solid black true mean
  - TeX labels `$x$` and `$y$`
- `summary.png` has:
  - no colors
  - black bar outlines
  - hatches distinguishing methods
  - larger text via compact figure sizing and rcParams

## Current Results

In-distribution means from `multiple_model_log/results/summary.csv`:

| Method | Coverage | Average Length | Interval Score | Center RMSE |
|---|---:|---:|---:|---:|
| linear only | 0.8899 | 1.2016 | 1.5102 | 0.2397 |
| quadratic only | 0.8965 | 1.0215 | 1.2660 | 0.1154 |
| linear and quadratic | 0.8908 | 1.1255 | 1.4126 | 0.1583 |

Right-extrapolation means:

| Method | Coverage | Average Length | Interval Score | Center RMSE |
|---|---:|---:|---:|---:|
| linear only | 0.9251 | 2.4421 | 2.6651 | 0.7375 |
| quadratic only | 0.9971 | 4.6641 | 4.6701 | 0.8343 |
| linear and quadratic | 1.0000 | 6.9347 | 6.9347 | 0.1694 |

## Current Status

- Final artifacts are in `multiple_model_log/results/`.
- The latest generated plot files are:
  - `multiple_model_log/results/example_intervals.png`
  - `multiple_model_log/results/summary.png`
- `ruff check multiple_model_log/log_mean_experiment.py` passes.

## Follow-Up: Searching For Shorter Two-Model Intervals

The original linear/quadratic model pair is not a great place to look for a
strong effect because linear is nested in quadratic. A cleaner non-nested pair
is:

- model 1: linear in `x`
- model 2: linear in `log(x)`

The strongest successful setting found so far is:

```bash
python multiple_model_log/log_mean_experiment.py \
  --mean linear_plus_log \
  --noise-sd 0.25 \
  --methods linear,log_linear,linear_log_linear \
  --n 200 --train-frac 0.5 --n-boot 50 \
  --out-dir multiple_model_log/linear_log_candidate_noise025
```

Here `E[y | x] = 0.75 x + 1.5 log(x)`. In-distribution means:

| Method | Coverage | Average Length | Interval Score | Center RMSE |
|---|---:|---:|---:|---:|
| linear only | 0.8901 | 1.4500 | 1.8074 | 0.3562 |
| log-linear only | 0.8943 | 1.3925 | 1.6864 | 0.2783 |
| linear and log-linear | 0.8857 | 1.2129 | 1.5203 | 0.0759 |

This is a real shortening effect, but the noise is not high relative to the
signal: on `[0.2, 4.0]`, the mean function has range about `7.34` and SD about
`1.86`.

High-relative-noise checks:

| DGP | Noise SD | Mean Range | Mean SD | Outcome |
|---|---:|---:|---:|---|
| `sqrt(x)` | 1.0 | 1.55 | 0.42 | two-model length slightly larger than linear |
| `3(1-exp(-0.8x))` | 1.0 | 2.43 | 0.66 | two-model length slightly larger than best single |
| `5x/(2+x)` | 1.0 | 2.88 | 0.78 | two-model length slightly larger than linear |
| `3(1-exp(-0.8x))` | 0.5 | 2.43 | 0.66 | two-model length larger than best single |

Current interpretation: when the noise is genuinely large relative to the mean
range, the shortest single-model PCS interval is already mostly estimating
aleatoric noise. Adding a second model then mainly adds model-spread, so the
two-model interval is not shorter in the full 50-rep runs. The shortening effect
does appear in moderate-noise, non-nested settings where model misspecification
is a meaningful share of the calibration residuals.
