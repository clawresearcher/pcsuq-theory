# Alternate 75/25 split conformal

This is the previously plotted `conformal-additive` artifact. It uses the
appendix 75/25 train/calibration allocation inside the outer 80% pool
(60/20/20 overall), not the paper-primary even split. It is the same standard
fixed-XGBoost symmetric split-conformal method under an alternate allocation.

The existing files were moved byte-for-byte. SHA-256 hashes:

- `raw.csv`: `5bb4e749a81b56db42d08409ecf3216d3ee07765333819990278b8cd86000b2e`
- `summary.csv`: `702859ef63f38ca0de1b0695a29cb15e92fb6901037d3b8be177560fc00f4f03`
- `status.json`: `612a9feef3f77ea77dcdf00408b57f352eb87c2ae7c9861340db6478e2521f21`

Per-dataset scaled widths match archived repository
`split_conformal_alt_XGBoost` values to `6.430136861856894e-08`. Coverage has
two one-observation boundary differences: Concrete seed 778 (`1/206`) and
Naval seed 779 (`1/2387`). These are consistent with floating-point endpoint
ties and are reported rather than altered. Historical `model_notes` text in
`raw.csv` predates the allocation correction and is preserved as executed
provenance.
