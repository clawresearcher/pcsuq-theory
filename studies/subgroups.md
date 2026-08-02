# Regression subgroup analysis

This reproduces the PCS-UQ paper's subgroup contract over all 17 regression
datasets and extends it to the current OOB PCS-UQ, OOB studentized, and OOB
CLEAR intervals.

## Contract

For each dataset, the paper evaluates the five features listed in its saved
feature-importance table. Each feature uses the fixed labels in the dataset's
`bin_df.pkl`. For every seed from 777 through 786, metrics are computed on that
seed's outer 20% test set:

- subgroup coverage;
- subgroup mean interval width divided by the range of **all test responses for
  that seed**.

The displayed values are means over the ten seeds; the reported standard
deviations use `ddof=0`, matching the paper's aggregation code.

The paper's headline figure uses one named feature from seven datasets: Miami
house area, insurance smoking status, airfoil frequency, concrete age, power
plant ambient temperature, energy-efficiency roof area, and California median
income. `paper_headline_subgroups.csv` reproduces that selection, including the
notebook's explicit two-bin California view; the complete table retains all
three California income bins.

## Methods and comparability

Historical paper artifacts supply:

- standard additive conformal (XGBoost split conformal);
- standard studentized conformal (Random Forest);
- bagged additive (paper `majority_vote`);
- the paper's original PCS-UQ.

Row-level current artifacts supply:

- OOB PCS-UQ;
- screened OOB studentized;
- OOB CLEAR.

The three current OOB arms are exactly paired on test-row IDs within every
`dataset × seed` job. They are practical two-stage approximately-OOB methods,
not strict leave-one-response-out conformal procedures.

The historical and current families are **not** one aligned experiment: model
selection, row caps, centers, and fitting protocols differ. Cross-family points
are therefore descriptive context. Comparisons among the three current OOB arms
are the clean paired comparisons.

## Outputs

- `all_top5_subgroups.csv`: 17 datasets × all recorded top-five-feature bins ×
  seven methods; 2,023 aggregate rows.
- `paper_headline_subgroups.csv`: the paper's seven headline datasets/features,
  exactly two groups per dataset, including the old notebook's explicit omission
  of California's third income bin above 9.5.
- `current_oob_job_subgroups.csv`: 8,670 seed-level audit rows for current OOB
  arms.
- `method_summary.csv`: equal-weight macro summary over 289 dataset-feature bins.
- `manifest.json`: contract, source hash, output hashes, and caveats.
- `figures/subgroups_17.png`: headline subgroup coverage-width diagnostic.

The macro summary weights each dataset-feature subgroup equally. It is a compact
diagnostic, not the paper's primary inferential estimand and not weighted by
subgroup sample size.

## Reproduce

The datasets and large raw interval arrays remain external to keep the Git
repository small. With those artifacts mounted at their recorded defaults:

```bash
python -m scripts.subgroup_analysis
```

The screened-studentized raw archive is
`/root/pcsuq-artifacts/studentized-17/raw/screened-native-oob-full-777-786-v1.tar.gz`.
Extract it outside the repository to
`/tmp/pcsuq-screened-subgroups/studentized17-screened-native-full-v1` before
running. No models are refit.
