# Reorganization round 2 report

Date: 2026-07-14 (Asia/Shanghai)

## Outcome

The aligned width plot now uses the paper-primary fixed-XGBoost split-conformal
baseline: outer 80/20, a post-outer-split pool cap of 5,000, and an even 50/50
train/calibration split inside the pool. The previously plotted 75/25 inner
split is preserved and labeled as the appendix allocation sensitivity. No
learner was fit, no SCF operation was contacted, and frozen TALENT paths and
external TALENT results/bundles were not changed.

The live organization is now:

```text
experiments/aligned-oob-17/
  split-conformal/{run_main_50_50.py,run_alt_75_25.sh,aggregate_alt_75_25.py}
  results/split-conformal-main-50-50/{raw.csv,summary.csv,manifest.json,README.md}
  results/split-conformal-alt-75-25/{raw.csv,summary.csv,status.json,README.md}
```

## Copy, move, and preservation checks

The three externally completed primary files were hashed before and after the
copy and remained identical:

| File | SHA-256 |
|---|---|
| primary `raw.csv` | `09d037ddfd0a054870f629c5432276ef81a06943aa6e9f6b63154a2f61dcc97b` |
| primary `summary.csv` | `2617c5483e637dfd99e14995ea8d718b78a3b9fffc4eddc640cebf69517aca2e` |
| primary `manifest.json` | `745021d381f94fc4363c4b940efdfce48a19efd32a7138cb8dbf8f5d9de0cf5c` |

The prior results were moved byte-for-byte before documentation was added:

| File | SHA-256 |
|---|---|
| alternate `raw.csv` | `5bb4e749a81b56db42d08409ecf3216d3ee07765333819990278b8cd86000b2e` |
| alternate `summary.csv` | `702859ef63f38ca0de1b0695a29cb15e92fb6901037d3b8be177560fc00f4f03` |
| alternate `status.json` | `612a9feef3f77ea77dcdf00408b57f352eb87c2ae7c9861340db6478e2521f21` |

The 75/25 runner and aggregator also matched at move time (`1180c91f...` and
`fc741614...` respectively); only their live destination/output wording and
paths were then updated. The old three derived snapshots and four figures were
copied under the two `alternate-75-25/` directories and verified exactly. Their
full hashes remain available by direct `sha256sum`; representative aligned
snapshot/PNG hashes are `f5ddda0528767afa16798d2055f8c01187cba54b7f5edbec9c395d92b7bcd460`
and `6935c305d8f5a64e12433015d3ade0da3a734813dd60c7aa8fc172cab9f3d630`.

`run_main_50_50.py` is a 143-line repo-local form of the executed source. It
derives the repository root directly and accepts input-directory,
output-directory, and worker options while preserving the exact split,
quantile, seeds, cap, and XGBoost configuration. It was compiled but not run.

## Scientific artifact validation

The corrected raw file has 17 datasets, seeds 777--786, 170 rows, and 170
unique `(dataset, seed)` keys. Every status is `ok`; every model is XGBoost
with random state 42; every pool is capped at at most 5,000 after the outer
split. Train and calibration sizes sum to the capped pool and differ by at most
one row, as required for odd-sized even splits.

Recomputing the saved summary from raw rows gave maximum absolute differences:

- coverage: `1.1102230246251565e-16`;
- scaled width: `6.938893903907228e-17`;
- unscaled width: `8.881784197001252e-16`.

The macro dataset mean scaled width is exactly
`0.23509295296252647`. Against the 17 archived repository
`split_conformal_XGBoost` pickles, the maximum per-dataset discrepancy is
`5.202563491124579e-09` for scaled width and
`2.220446049250313e-16` for coverage.

The alternate summary matches archived `split_conformal_alt_XGBoost` widths to
`6.430136861856894e-08`. Two coverage cells differ by exactly one test
observation: Concrete seed 778 (`1/206`) and Naval seed 779 (`1/2387`). These
are possible floating-point endpoint ties; the executed values were not
changed or hidden.

## Width plotting simplification

The plotting script was replaced rather than extended. LOC changed as follows:

| File | Before | After |
|---|---:|---:|
| `plot_width_ratios.py` | 1,096 | 303 |
| `test_plot_width_ratios.py` | 402 | 165 |
| **Combined** | **1,498** | **468** |

The new direct flow retains explicit aliases/method sets, positive finite width
selection, duplicate and exact-key rejection, 17x10 aligned grids, partial but
paired TALENT grids, exact TALENT exclusions, CLEAR-A validation before
omission, seed-first aggregation, both dataset-unweighted estimands, identical
dataset ratios in both panes, fixed `[0, 1.5]` axes, upward censoring arrows,
centered labels, and method-family colors. It has no generic plotting layer,
atomic-write machinery, LaTeX discovery, timestamps, absolute-path manifest
fields, or duplicated pane-point rows.

The compact canonical outputs have 12 bar rows and 684 dataset-ratio rows. The
corrected aligned **Additive split** bar, calculated from artifacts, is:

- ratio of macro mean widths: `1.402291351396601`;
- mean of dataset ratios: `1.4338658327560687`.

PCS-UQ is exactly one in both panes. Every unchanged aligned OOB and TALENT
bar/point value matches the preserved round-1 snapshots to absolute tolerance
`1e-14`; only the aligned split arm intentionally changes. The TALENT plot
still has 97 datasets and is numerically unchanged.

The two canonical PNGs are opaque RGBA images of 2,600 by 1,083 pixels. Both
were loaded and visually inspected at full resolution: labels and method names
are legible, the panes share the same point ratios, and above-range arrows are
visible. Both PDFs were regenerated from the same values.

## Checks

- Compiled all changed Python and parsed the moved shell runner with `bash -n`.
- Cached `ruff check` on all changed Python: all checks passed.
- New plot suite: 5 focused tests.
- Additional round-1-area artifact/path suite: 20 tests (10 aligned synthetic
  SCF/layout checks, 9 TALENT artifact reconstruction/corruption checks, and
  the historical Computer path check).
- Combined focused invocation: `25 passed in 10.66s`.
- Current code/docs search found no live claim that the 75/25 artifact is the
  paper-primary baseline. Historical reports and the byte-preserved alternate
  raw rows retain their executed wording, with explicit correction notes in
  current READMEs/report headers.

## Remaining work

No round-2 correction remains. The aligned OOB aggregate still contains the
documented historical five-feature Computer ablation, and the TALENT snapshot
remains partial/frozen; neither issue was broadened into this split-baseline
and plotting round. The new 50/50 runner should only be executed if a future
independent reproduction is explicitly requested.
