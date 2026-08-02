# Width ratios

Artifact-only interval-width comparisons relative to PCS-UQ. Seeds are first
averaged within `(dataset, method)`, then the figures show two
dataset-unweighted estimands:

1. ratio of macro dataset-mean widths; and
2. mean of dataset-level width ratios.

The aligned figure's first bar is labeled **Additive split**. It is standard
symmetric split conformal with fixed
`XGBRegressor(random_state=42, n_jobs=1)`, using the paper-primary outer 80/20
split and an even 50/50 train/calibration split inside the capped pool. The
former figure used the appendix 75/25 inner split; its values and four figure
files are preserved under `snapshots/alternate-75-25/` and
`figures/alternate-75-25/`.

TALENT has no external split arm and is numerically unchanged. Its source is
validated with all seven methods, including CLEAR-A, before CLEAR-A is omitted
from the figure. The exact exclusions remain `mv` and
`Brazilian_houses_reproduced`; `BNG(mv)` is retained. Computer remains in the
aligned suite.

Run from repository root:

```bash
python experiments/width-ratios/plot_width_ratios.py
```

The defaults read:

- `experiments/aligned-oob-17/results/aggregate/combined_rows.csv`
- `experiments/aligned-oob-17/results/split-conformal-main-50-50/raw.csv`
- `experiments/talent100-oob/results/partial-2026-07-13/all_main_rows.csv`

`snapshots/width_ratio_bars.csv` and
`snapshots/width_ratio_dataset_ratios.csv` contain the compact derived values.
`snapshots/width_ratio_manifest.json` records source hashes, row counts,
exclusions, and formulas. The four PNG/PDF outputs are in `figures/`.

For an explicit alternate-split regeneration, pass
`--split-protocol alt-75-25 --split-source
experiments/aligned-oob-17/results/split-conformal-alt-75-25/raw.csv` and use a
separate output directory.
