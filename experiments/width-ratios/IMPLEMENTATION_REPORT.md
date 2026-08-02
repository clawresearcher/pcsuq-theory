# Implementation report: benchmark width plots

> Historical round-1 report. The fixed-XGBoost arm described below was later
> identified as the appendix 75/25 inner-split sensitivity, not the paper-primary
> 50/50 inner split. Round 2 preserves these outputs under
> `alternate-75-25/` and replaces the canonical aligned figure.

Date: 2026-07-14 (Asia/Shanghai)

## Outcome

The plotting feature is implemented, fixture-tested, executed against all three
real input artifacts, and visually inspected. A separate lightweight
fixed-XGBoost split-conformal run produced the missing 17 by 10 artifact; no
commit or push was made.

The aligned-17 output contains six plotted methods: fixed-XGBoost split additive,
additive OOB, PCS-UQ, PCS-UQ+, CLEAR, and CLEAR+. The split source passed strict
17 by 10 and exact dataset/seed-key validation. TALENT contains the analogous
six plotted methods. CLEAR-A remains validated in both source contracts but is
excluded from the figures and exported plot-value tables.

## Implemented files

- `plot_width_ratios.py`: reusable loaders, explicit method/schema aliases,
  fail-closed validators, dataset-first seed aggregation, both bar estimands,
  deterministic identical pane points, linear `[0, 1.5]` axes, grey bars,
  black points, above-range arrow indicators, atomic writers, CLI, and
  provenance manifest generation.
- `tests/test_plot_width_ratios.py`: synthetic source fixtures and 13 tests.
- `README.md`: estimands, scale policy, contracts, aliases, exclusions,
  commands, outputs, and the identical-point invariant.
- `data/width_ratio_plot_values_17.csv`: all real aligned-17 bar and point
  values used by the current figures.
- `data/width_ratio_plot_values_talent.csv`: all real TALENT bar and point
  values used by the current figures.
- `data/width_ratio_plot_manifest.json`: source and output provenance,
  formulas, policies, exclusions, hashes, counts, and generation time.
- `figures/width_ratios_17.png` and `.pdf`.
- `figures/width_ratios_talent.png` and `.pdf`.

The existing input snapshot `data/talent_main_rows.csv` was read but not
modified. The aligned OOB input was read from the repository path specified in
the task.

## Scientific verification

Widths are averaged over paired available seeds inside each dataset. Both bars
then weight datasets equally:

- left: `mean_d(width_method,d) / mean_d(width_pcs,d)`;
- right: `mean_d(width_method,d / width_pcs,d)`.

Synthetic tests deliberately make those values differ (`12/11` versus `1.5`)
and verify both formulas. The tests also cover exact source-column propagation,
preferred/fallback width schemas, canonical aliases, duplicate rejection,
unknown-schema rejection, nonpositive/nonfinite widths, exact-name exclusions,
missing paired keys, common seed grids, and the non-OOB split join.

The exported real tables were independently re-read after generation. Point
ratios and x coordinates were exactly identical between panes. PCS-UQ is one
in both pane summaries. Every bar and point is positive and finite.

The real run derived these included counts:

| Suite | Datasets | Methods | Included seed-level rows | Points per pane |
|---|---:|---:|---:|---:|
| Aligned 17 | 17 | 6 | 1,020 | 102 |
| Partial TALENT | 97 | 6 | 5,532 | 582 |

TALENT's two exact exclusions were `mv` and
`Brazilian_houses_reproduced`. The aligned run used no exclusions, so Computer
remains included. The counts above were computed from the artifacts and are
also recorded in the manifest.

The real plotted point ranges are 0.6873 to 1.9696 for aligned 17 and 0.5468
to 7.0808 for TALENT. The fixed `[0, 1.5]` linear axes show 3 and 22
above-range dataset arrows per panel, respectively. Visual inspection confirmed
that arrows, labels, ticks, and rotated method names are legible without a
legend or opaque label boxes.

Generated raster dimensions are 2,615 by 1,085 pixels for both figures at 300
dpi with tight bounding boxes. Both PDFs are one page.

## Commands and results

Compilation and focused tests:

```bash
python -m py_compile \
  notes/unified-uq/benchmark_width_plots/plot_width_ratios.py \
  notes/unified-uq/benchmark_width_plots/tests/test_plot_width_ratios.py
pytest -q notes/unified-uq/benchmark_width_plots/tests --cache-clear \
  -o cache_dir=notes/unified-uq/benchmark_width_plots/.pytest_cache
```

Result: `13 passed`.

Real artifact generation:

```bash
python notes/unified-uq/benchmark_width_plots/plot_width_ratios.py \
  --split-additive-source \
  notes/pcsuq-plus/split_additive_xgb_17_seed777_786/split_additive_xgb_17_seed777_786_raw.csv
```

The repository-requested `conda` executable was unavailable in this shell, so
the active Python 3.11 environment was used. Its installed NumPy, pandas,
Matplotlib, and pytest dependencies were sufficient. `ruff` was also absent
both as an executable and Python module, so a ruff result is not claimed.

Post-generation checks re-read both values CSVs and manifest, asserted balanced
bar/point groups and point identity, inspected PNG metadata and PDF page counts,
and visually opened both full-resolution PNGs. A separate pandas calculation
that did not import the plotting module re-read each raw artifact, repeated the
seed means and both formulas, and matched every exported point and bar to an
absolute tolerance of `1e-14` (the stored CSV precision limit).

## Provenance

The manifest is authoritative for absolute and repository-relative source
paths, SHA-256 hashes, raw and included row counts, method counts, width-column
selection, generation time, and output paths. The OOB and TALENT artifacts use
the documented compatibility column `mean_width_scaled`; the split-additive
artifact uses `marginal_mean_width_scaled`. No scientific value was embedded in
code.

## Completed split-additive inclusion

The fixed-XGBoost split-conformal artifact completed with 170/170 unique jobs
(17 datasets by ten seeds). Aggregation selects only `group_type=all`, excluding
subgroup rows, and the plotting loader independently requires the resulting
source to be a complete 17 by 10 grid with exact agreement to the OOB PCS-UQ
dataset/seed keys. The aligned figure and manifest include split additive while
explicitly excluding the source-only CLEAR-A ablation.
