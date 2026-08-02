# Primary 50/50 split conformal

This is the paper-primary fixed-XGBoost split-conformal baseline: outer 80/20,
post-outer-split pool cap of 5,000, then an even 50/50 train/calibration split
inside the pool. Seeds are 777--786 and the learner is
`XGBRegressor(random_state=42, n_jobs=1)`. Calibration uses the standard
finite-sample symmetric residual order statistic.

The 170 completed external jobs were copied without rerunning. SHA-256 hashes:

- `raw.csv`: `09d037ddfd0a054870f629c5432276ef81a06943aa6e9f6b63154a2f61dcc97b`
- `summary.csv`: `2617c5483e637dfd99e14995ea8d718b78a3b9fffc4eddc640cebf69517aca2e`
- `manifest.json`: `745021d381f94fc4363c4b940efdfce48a19efd32a7138cb8dbf8f5d9de0cf5c`

The macro dataset mean scaled width is `0.23509295296252647`. The saved summary
matches a direct raw-row recomputation to `1e-14`; archived repository primary
widths differ by at most `5.202563491124579e-09` and coverage by at most
`2.220446049250313e-16`.

`../../split-conformal/run.py --inner-train-fraction 0.5` is the concise
reproducible runner. It was not executed during this documentation update.
