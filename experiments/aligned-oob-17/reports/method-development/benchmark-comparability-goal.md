# Benchmark comparability goal

## Scientific objective

Benchmark PCS-UQ, PCS-UQ+, CLEAR, CLEAR+, additive split conformal, and studentized conformal so that paired result differences arise from the methods' defining uncertainty constructions, not incidental implementation choices.

This head-to-head benchmark is distinct from exact paper-reproduction tracks. Paper-parity runs retain their historical protocols and explicit legacy settings; they must not be mixed with the aligned method-comparison benchmark.

## Shared experimental contract

For each dataset/seed, all applicable methods must share:

- the same train/calibration/test observations and sample caps;
- preprocessing fitted on the same training observations;
- the same base-predictor candidate pool, prediction-check scores, selected center model, and fitted center predictions;
- no QRF in PCS-UQ/original-paper candidate pools;
- the same bootstrap indices and raw epistemic predictions wherever a method uses epistemic bootstrap uncertainty;
- the same calibration observations, alpha, score-quantile rank convention, and non-shrink policy unless that difference is explicitly the tested method;
- the same evaluation rows, response-range normalization, subgroup definitions, and seed/dataset aggregation;
- paired cached component artifacts and provenance sufficient to prove alignment.

Use Anthony's local implementations end-to-end for the aligned benchmark. External/official components remain diagnostic comparators.

## Defining method differences

- PCS-UQ: interval deviations come from epistemic bootstrap radii.
- PCS-UQ+: PCS-UQ plus a tuned additive floor beta.
- CLEAR: aleatoric deviations plus lambda times the same epistemic radii.
- CLEAR+: CLEAR plus a tuned additive floor beta.
- Additive split conformal: constant absolute-residual expansion around the same center predictor.
- Studentized conformal: residual expansion scaled by a fitted conditional scale model around the same center predictor.

Differences in quantile versus scale modeling that define a method are legitimate. Arbitrary differences in center model, split, bootstrap RNG, preprocessing, alpha, calibration rank, or metrics are not.

## Required architecture

1. Fit/select the shared center predictor once per dataset/seed.
2. Generate and cache one epistemic component bundle once, with bootstrap indices and predictions.
3. Generate optional aleatoric/scale components from aligned training data and center residuals.
4. Calibrate all six method presets from these immutable components through the common `RegressionUQ` engine.
5. Emit alignment assertions and component hashes in every benchmark row.
6. Keep an explicit legacy paper-parity gamma policy only in reproduction scripts.

## Acceptance checks

- PCS+ with beta=0 exactly equals PCS on identical components.
- CLEAR+ with beta=0 exactly equals CLEAR.
- CLEAR with zero aleatoric deviations and lambda=1 reduces to PCS under the same gamma policy.
- Every method has identical center predictions where the benchmark contract requires it.
- Epistemic component hashes match across PCS/CLEAR families.
- Additive/studentized use the same center fit and calibration observations.
- Any protocol deviation aborts or is labeled, never silently accepted.
