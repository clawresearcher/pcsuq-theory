# Legacy PCS-UQ repository subgroup benchmark

This analysis follows the checked-in legacy PCS_UQ repository's subgroup
artifacts: choose **one interpretable feature per dataset**, partition it into
stored/displayed groups, compute held-out subgroup coverage and mean width
divided by that split's response range, then average each metric across seeds
777-786. These are pre-arXiv-v3 artifacts: v3 uses different section/figure
numbering and a different baseline roster, so this analysis must not be read as
a reproduction of the current v3 paper.

The current extension applies the same stored/displayed 17 group definitions to
row-aligned additive OOB, PCS-UQ, screened OOB studentized, and CLEAR artifacts.
Those four arms share exact test row IDs and responses for every dataset/seed.

## Outputs

- `results/subgroups/fixed_subgroups.csv`: dataset-subgroup means and population
  standard deviations across seeds.
- `results/subgroups/current_oob_job_subgroups.csv`: seed-level audit rows for
  the four exactly paired current OOB methods, including per-job omitted-row
  counts.
- `results/subgroups/method_summary.csv`: unweighted macro summaries over the
  fixed subgroup cells available for each method.
- `results/subgroups/manifest.json`: contract, artifact era, group definitions,
  grouping/interval source-set hashes, explicit omitted-row counts, output
  hashes (including the figure), and historical gaps.
- `figures/subgroups_17.png`: coverage-width panels for all 17 datasets.

Run:

```bash
# Extract the retained screened-studentized archive once.
mkdir -p /tmp/pcsuq-screened-subgroups
tar -xzf \
  /root/pcsuq-artifacts/studentized-17/raw/screened-native-oob-full-777-786-v1.tar.gz \
  -C /tmp/pcsuq-screened-subgroups
python -m scripts.subgroup_analysis
# Regeneration must leave the pinned promoted snapshot unchanged.
git diff --exit-code -- results/subgroups figures/subgroups_17.png
```

## Historical artifact defects

The current OOB calculation contains 47 stored/displayed subgroup cells across
all 17 datasets, ten seeds, and four methods (additive OOB, PCS-UQ,
PCS-studentized in output prose, and CLEAR). The fixed left-open/right-closed
cuts intentionally leave some observations unassigned, matching the legacy
artifact behavior: 107 held-out row appearances across 11 dataset/seed jobs
(106 California Housing appearances at `med_income=15.0001` and one Debutanizer
appearance at `u4=0`) are omitted from subgroup metrics. These omissions are
counted per job in the audit CSV and manifest.

Two inconsistencies in the original repository
prevent a fully paper-faithful seven-method table without rerunning historical
methods:

- **Naval:** the preprocessing source specifies
  `Gas_Turbine_rate_of_revolutions` with `(0,1500]`, `(1500,2500]`, and
  `(2500,4000]`, but its saved `bin_df.pkl`, historical aggregate, and displayed
  Figure S2 groups use four quantile-like bins. This analysis uses the stored
  displayed groups so current and historical Naval results remain comparable.
- **Superconductor:** the paper/preprocessing notebook specifies two bins,
  `(-0.001,350]` and `(350,450]`. The historical aggregate uses four stale
  quantile-like bins. Those historical rows are excluded rather than silently
  relabeled.

Consequently, historical methods have 45 valid displayed subgroup cells across 16
datasets, while current OOB methods have all 47 stored/displayed cells across 17 datasets.
Their macro summaries therefore do **not** share an identical estimand.

## Interpretation

Current subgroup width is divided by each seed/subgroup's held-out response
range, matching the legacy implementation. The seed-level audit also retains
full-test-range scaling for comparison with the average-width overview.

The current OOB methods are exactly paired and directly comparable. Historical
and current families are descriptive comparisons only: fitting protocol,
learner, interval construction, and usable subgroup set differ. Error bars are
population standard deviations across ten seeds (`ddof=0`), matching the
original aggregation code; they are not confidence intervals. The macro rows
weight each subgroup equally rather than each observation or dataset equally.
