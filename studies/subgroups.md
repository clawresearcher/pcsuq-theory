# Fixed regression subgroup benchmark

This analysis follows the PCS-UQ paper's subgroup contract in Section 4.3,
Table S2, and Figures S1-S2: choose **one interpretable feature per dataset**,
partition it into 2-4 fixed groups, compute held-out subgroup coverage and mean
width divided by that split's response range, then average each metric across
seeds 777-786. Intervals from `pandas.cut` are left-open and right-closed.

The current extension applies the same stored/displayed 17 group definitions to the
row-aligned OOB PCS-UQ, screened OOB studentized, and OOB CLEAR artifacts.
Those three arms share exact test row IDs and responses for every dataset/seed.

## Outputs

- `results/subgroups/fixed_subgroups.csv`: dataset-subgroup means and population
  standard deviations across seeds.
- `results/subgroups/current_oob_job_subgroups.csv`: seed-level audit rows for
  the three exactly paired current OOB methods.
- `results/subgroups/method_summary.csv`: unweighted macro summaries over the
  fixed subgroup cells available for each method.
- `results/subgroups/manifest.json`: contract, group definitions, source-set
  hashes, output hashes, and historical gaps.
- `figures/subgroups_17.png`: coverage-width panels for all 17 datasets.

Run:

```bash
# Extract the retained screened-studentized archive once.
mkdir -p /tmp/pcsuq-screened-subgroups
tar -xzf \
  /root/pcsuq-artifacts/studentized-17/raw/screened-native-oob-full-777-786-v1.tar.gz \
  -C /tmp/pcsuq-screened-subgroups
python -m scripts.subgroup_analysis
```

## Historical artifact defects

The current OOB calculation is complete: 47 stored/displayed subgroup cells across all 17
datasets, ten seeds, and three methods. Two inconsistencies in the original repository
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

The current OOB methods are exactly paired and directly comparable. Historical
and current families are descriptive comparisons only: fitting protocol,
learner, interval construction, and usable subgroup set differ. Error bars are
population standard deviations across ten seeds (`ddof=0`), matching the
original aggregation code; they are not confidence intervals. The macro rows
weight each subgroup equally rather than each observation or dataset equally.
