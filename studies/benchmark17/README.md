# Seventeen-dataset benchmark

## Aligned OOB study

The retained aligned OOB table is the historical canonical 1,020-row snapshot:
17 datasets × 10 seeds × 6 methods. It includes the five-feature Computer
ablation from that run; current runner defaults use all ordered `X.csv`
columns. Within each dataset/seed job, all six methods share the same outer
split, test-row hash, bagged center, and exact finite-sample score ranks.

Methods:

- additive OOB;
- PCS-UQ OOB and PCS-UQ+ OOB;
- CLEAR OOB, CLEAR+ OOB, and CLEAR-aleatoric OOB.

The manifest records `two_stage_oob=true` and
`strict_response_exclusion=false`. “OOB” therefore means practical two-stage
approximately OOB, not strict leave-one-response-out cross-fitting.

The retained split baseline is the primary fixed-XGBoost 50/50 inner allocation
in `split_50_50_jobs.csv` and `split_50_50_by_dataset.csv`.

## Screened OOB studentized method

For each outer training pool:

1. Reuse the aligned method's bagged center. For row `i`, form the absolute
   residual using only center bootstrap models that omitted `i`.
2. Screen eight prespecified RandomForest/ExtraTrees local-MAE models on the
   recorded temporary split. Selection minimizes held-out RMSE and breaks ties
   by registry order.
3. Refit the selected forest on every pool row's absolute OOB center residual.
4. Obtain each pool row's scale from only scale trees that omitted that row;
   use all trees for test scales.
5. Calibrate the standardized scores
   `abs(y_i - center_oob_i) / scale_oob_i` with the exact direct conformal order.
6. Return `center_test ± q * scale_test`.

The scale estimates conditional mean absolute prediction error, not literally a
standard deviation. There is no relative scale floor or PCS gamma floor.

The promoted run is
`screened_native_forest_oob_absolute_residual_v1`: 170 jobs, mean coverage
0.9107733, macro normalized interval score 0.2260057, and 91/170 score wins over
the fixed native-RF OOB ablation. It passed the frozen prospective selection
rule and is the primary practical OOB studentized arm. The fixed native forest
remains an ablation.

`results/benchmark17/studentized_screened_candidates.csv` retains all eight
candidate RMSEs for every dataset/seed. Together with
`studentized_screened_jobs.csv`, it reconstructs the declared minimum-RMSE,
then-registry-order choice exactly. `studentized_screened_audit.json` retains
the aggregate source hashes and dataset identities. Raw validation predictions
and per-job NPZs remain external, so the compact repository verifies the
recorded tournament but cannot independently replay each candidate prediction.

## Fixed split-studentized ablation

`xgb_rf_abs_oof5_75` is ordinary uncapped split conformal: a fixed XGBoost
center, five-fold OOF absolute residual targets for a fixed RF scale learner,
a 75/25 construction/calibration split, a thin 5%-median-residual floor, and no
`q >= 1` floor. The retained 170-job evaluation is strong, but its candidate
tournament was run earlier under the obsolete row cap. The uncapped result
therefore evaluates the previously selected RF protocol; it does **not** prove
that RF remains optimal among all old scale candidates under uncapped data.

## Average-length overview

`results/figures/average_lengths.csv` has exactly 102 rows: 17 datasets × 6
methods × summaries over seeds 777–786. Length is divided by each seed-specific
test-response range before averaging.

The current OOB arms are exactly paired with each other. The “standard additive”
and “standard studentized” arms are historical paper-style 50/50 split results
using the old first-5,000 non-test-row cap. Current OOB arms are uncapped; the
canonical OOB snapshot also retains its five-feature Computer ablation. The
plot is therefore an overview, not a fully aligned causal comparison. The
retained CSV is a compact projection: it can regenerate and integrity-check the
figure, but not rederive historical standard bars from the deleted source
pickles without using Git history and the original PCS_UQ repository.

The current `oob_studentized` arm is not the legacy purple “Studentized
Conformal (Bagged Ensemble)” point in arXiv v3 Figures S1-S7. The latter is the
old `studentized_conformal/RandomForest` split arm and is substantially wider
than legacy PCS in those subgroup panels. The current screened OOB studentized
arm is a different protocol and averages 0.1570 normalized width here versus
0.1648 for current OOB PCS-UQ.

## Reproduction boundaries

Raw job arrays and fitted models are deliberately not tracked. New expensive
runs require the original regression datasets and explicit output directories;
compact promoted tables and figures reproduce locally without those external
inputs.
