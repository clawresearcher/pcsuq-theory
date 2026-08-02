# Current paper-style subgroup figures

These seven figures reuse the visual grammar and subgroup panels of arXiv v3
Figures S1-S7, but replace the historical methods with four **current, exactly
paired OOB arms**:

- PCS-UQ;
- **PCS-studentized**, the promoted screened native-forest OOB studentized
  method;
- additive OOB;
- CLEAR.

All four methods use the same held-out rows and responses in every dataset/seed
job. The plots summarize seeds 777-786 and show the mean point only, matching
the paper figures. Population standard deviations remain in
`results/subgroups/current_paper_style_values.csv`.

## Metric

For scientific fidelity to the original subgroup code, each seed/panel width is
scaled by that panel's held-out response range before averaging over seeds.
`mean_width_test_range_scaled_mean` is also retained to connect these results to
the 17-dataset average-width overview, which uses the full held-out test range.
Coverage uses inclusive interval endpoints.

California Housing stores three bins. The figure's displayed `Income > $70K`
panel combines `(7, 9.5]` and `(9.5, 15]` from raw width sums and the union
response range within each seed; coverage is observation-weighted. As in the
historical cuts, observations outside the stored range are omitted and the
omission is documented in the source job table.

The axes use the paper's original ranges, expanded only where a current point
would otherwise be clipped. Marker area is reduced and points use distinct
shapes plus partial transparency to keep clustered methods visible.

## Reproduce

The screened component arrays must first be extracted as documented in
`studies/subgroups.md`, then run:

```bash
python -m scripts.subgroup_analysis
python -m scripts.plot_current_subgroups
```

Provenance and output hashes are in
`results/subgroups/current_paper_style_manifest.json`.
