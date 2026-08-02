# OOB CLEAR / CLEAR+ implementation brief

Status: approved by Anthony; implement only after the current unified-UQ cleanup round finishes and is verified. Do not overlap code-editing Codex processes.

## Goal

Add fully out-of-bag CLEAR and CLEAR+ to `RegressionUQ`, analogous to OOB PCS, without a separate calibration split. The implementation must be usable in the future native data-efficient benchmark and must not introduce leakage through residual construction.

## Required algorithm

1. Fit the epistemic bootstrap collection on the full non-test pool and retain each replicate's bootstrap/OOB indices.
2. For every training row, aggregate only epistemic models that excluded that row to obtain OOB center and OOB epistemic lower/upper radii.
3. Construct residual targets with the OOB center: `residual_i = y_i - center_oob_i`. Never use an in-sample center for OOB residual targets.
4. If epistemic-center augmentation is enabled, train aleatoric models on `[X_i, center_oob_i]`.
5. Fit the usual bootstrapped lower/median/upper aleatoric collections once, retaining their OOB indices. The three quantile models within an outer replicate should use the same bootstrap rows.
6. For every training row, aggregate only aleatoric models that excluded that row to obtain OOB aleatoric deviations.
7. Tune lambda, beta, and score-quantile gamma from the fully OOB center/epistemic/aleatoric components.
8. At test time, predict with all fitted epistemic and aleatoric models.

Do not implement nested per-epistemic-replicate aleatoric refitting.

## API direction

Use an explicit training/calibration mode such as `calibration_mode="split"|"oob"` or another equally clear API. OOB intent must be known before aleatoric residuals are built; allowing `calibrate(oob=True)` after in-sample residual training is invalid. Preserve existing split CLEAR behavior as default.

Aim for familiar use analogous to PCS, but fail loudly on mode mismatches or if any training row has too few/no OOB predictions.

## Scientific invariants/tests

- OOB residuals are computed from OOB epistemic centers.
- OOB aleatoric predictions exclude the target row.
- CLEAR+ with beta grid `[0]` exactly equals OOB CLEAR.
- With zero aleatoric deviations, lambda fixed at 1, beta 0, identical components, and the same gamma policy, OOB CLEAR reduces to OOB PCS.
- Split CLEAR existing goldens and official fixed-component equivalence remain unchanged.
- Test prediction uses all models; OOB calibration uses only eligible models.
- Per-row OOB counts are exposed in diagnostics; missing OOB rows fail loudly.
- QRF remains CLEAR-only and no QRF enters PCS parity candidates.
- No new calibration split is introduced.

## Efficiency/resource requirements

At fixed B, reuse all existing model fits. Store or stream masked prediction matrices; do not duplicate fitted models. Under the 5,000-row cap, prediction matrices are manageable, but fitted forests dominate memory. Add a small B-sensitivity smoke only; no all-dataset benchmark in the implementation round.

Use thread caps, bounded runtime/RAM, strict TDD, durable report, `gpt-5.6-sol` with xhigh, and `notify_on_complete`. No commit/push unless Anthony later asks.
