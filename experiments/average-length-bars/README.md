# Average interval-length bars

Grouped bar plot for the 17 PCS-UQ regression datasets. The plotted value is
mean test interval length divided by the seed-specific test-response range.
Bars average seeds 777-786; error bars are the population standard deviation
across those ten seeds.

Methods:

- `standard_additive`: historical PCS_UQ repository aggregate for split
  conformal with one XGBoost center and a 50/50 fit/calibration split;
- `standard_studentized`: historical PCS_UQ repository aggregate for
  studentized conformal with Random Forest center and scale models and a 50/50
  fit/calibration split;
- `bagged_additive`: current additive OOB conformal around the shared bagged
  center;
- `oob_pcs_uq`: current PCS-UQ OOB;
- `oob_studentized`: current screened native-forest local-residual-scale OOB
  method;
- `oob_clear`: current CLEAR OOB.

The four current OOB arms use exact shared dataset/seed manifests and test rows.
The two standard arms are historical paper-style repository baselines and are
not claimed to be exactly protocol-paired with the current uncapped,
full-feature OOB arms. In particular, the historical standard runs used the
repository's first-5,000 non-test-row cap; the current OOB runs do not.

Regenerate from repository root:

```bash
python experiments/average-length-bars/plot_average_lengths.py
```

Outputs:

- `average_length_17_methods.png`
- `average_length_17_methods.pdf`
- `average_length_plot_values.csv`
- `average_length_manifest.json`
