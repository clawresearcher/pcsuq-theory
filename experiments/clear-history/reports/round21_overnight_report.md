# Round 21 Overnight Report: PCS/CLEAR/CLEAR+ Real Regression Benchmarks

Status: **FULL**. The capped base-aligned run has 85/85 completed dataset-seed jobs and 425/425 all-group rows.

Input prefix: `notes/clear-plus/paper_cap5000_base_aligned_5method_a01_b100_s0to4`

## Verification

- Raw rows: 7650 total, 425 all-group, 7225 subgroup.
- Dataset-seed jobs with all five methods: 85/85.
- Metadata status: `complete`, completed jobs 85/85.
- CLEAR/CLEAR+ all-group rows checked: 170.
- CLEAR epistemic alignment all `aligned`: True.
- CLEAR selected PCS model nonempty: True.
- CLEAR aleatoric model all `xgb`: True.

## Protocol Summary

This report uses the local `PCS_Regression` and `CLEAR_Regression` implementations on the 17 PCS-UQ real regression datasets at alpha=0.1. The runner uses the CLEAR-paper 60/20/20 split before capping; `max_samples=5000` is applied to the train+calibration pool after the held-out test split. PCS-OOB and PCS+-OOB train on the combined train+calibration pool and calibrate out-of-bag. Additive split conformal trains on train and calibrates on calibration. CLEAR/CLEAR+ train on train, calibrate on calibration, align their epistemic/base model to the selected PCS model, and use residual XGBoost quantile aleatoric models.

PCS and CLEAR use B=100 here, not the PCS-UQ paper's B=1000. The PCS candidate set is OLS, Ridge, Lasso, ElasticNet, RandomForest, ExtraTrees, AdaBoost, XGBoost, and MLP, with no HistGradientBoosting.

## Aggregate Results

Coverage, scaled width, and pinball are averaged over 85 all-group dataset-seed rows. Worst subgroup coverage is the average across jobs of each job's minimum subgroup coverage. Pinball is unscaled.

| Method | Coverage | Scaled width | Pinball | Worst subgroup | Min worst subgroup | Datasets | Seed jobs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PCS-OOB | 0.927 | 0.197 | 758.26 | 0.893 | 0.788 | 17 | 85 |
| PCS+-OOB | 0.920 | 0.184 | 753.86 | 0.875 | 0.788 | 17 | 85 |
| CLEAR | 0.906 | 0.186 | 782.87 | 0.859 | 0.760 | 17 | 85 |
| CLEAR+ | 0.905 | 0.183 | 782.24 | 0.854 | 0.719 | 17 | 85 |
| Additive | 0.901 | 0.212 | 1229.70 | 0.786 | 0.392 | 17 | 85 |

## Width Improvements

Positive values mean method B is narrower than baseline A.

Formula 1: `100*(mean(width_A)-mean(width_B))/mean(width_A)` over all 85 dataset-seed rows.

Formula 2: `mean_d 100*(width_A_d-width_B_d)/width_A_d` over 17 dataset-level five-seed means.

| Comparison | A | B | Mean width A | Mean width B | Ratio means % | Mean dataset ratio % |
| --- | --- | --- | --- | --- | --- | --- |
| PCS+ vs PCS | PCS-OOB | PCS+-OOB | 0.197 | 0.184 | 6.15 | 7.26 |
| CLEAR+ vs CLEAR | CLEAR | CLEAR+ | 0.186 | 0.183 | 1.59 | 1.56 |
| CLEAR vs PCS | PCS-OOB | CLEAR | 0.197 | 0.186 | 5.43 | 5.78 |
| CLEAR vs additive conformal | Additive | CLEAR | 0.212 | 0.186 | 12.15 | 11.47 |

## Per-Dataset Coverage

| Dataset | PCS-OOB | PCS+-OOB | CLEAR | CLEAR+ | Additive |
| --- | --- | --- | --- | --- | --- |
| Airfoil | 0.938 | 0.931 | 0.926 | 0.921 | 0.913 |
| CA housing | 0.916 | 0.916 | 0.898 | 0.898 | 0.902 |
| Computer | 0.917 | 0.911 | 0.900 | 0.899 | 0.902 |
| Concrete | 0.934 | 0.927 | 0.923 | 0.917 | 0.908 |
| Debutanizer | 0.928 | 0.927 | 0.911 | 0.916 | 0.893 |
| Diamond | 0.922 | 0.918 | 0.906 | 0.906 | 0.901 |
| Elevator | 0.923 | 0.914 | 0.902 | 0.901 | 0.896 |
| Energy | 0.944 | 0.927 | 0.912 | 0.904 | 0.900 |
| Insurance | 0.919 | 0.919 | 0.914 | 0.905 | 0.901 |
| Kin8nm | 0.923 | 0.913 | 0.898 | 0.899 | 0.903 |
| Miami housing | 0.918 | 0.917 | 0.906 | 0.906 | 0.898 |
| Naval | 0.965 | 0.962 | 0.902 | 0.902 | 0.901 |
| Parkinsons | 0.925 | 0.917 | 0.900 | 0.900 | 0.904 |
| Powerplant | 0.924 | 0.910 | 0.900 | 0.904 | 0.902 |
| Protein | 0.924 | 0.918 | 0.906 | 0.906 | 0.897 |
| QSAR | 0.917 | 0.906 | 0.899 | 0.896 | 0.896 |
| Superconductor | 0.918 | 0.914 | 0.898 | 0.898 | 0.905 |

## Per-Dataset Scaled Width

| Dataset | PCS-OOB | PCS+-OOB | CLEAR | CLEAR+ | Additive |
| --- | --- | --- | --- | --- | --- |
| Airfoil | 0.149 | 0.140 | 0.166 | 0.161 | 0.159 |
| CA housing | 0.297 | 0.297 | 0.282 | 0.282 | 0.348 |
| Computer | 0.072 | 0.068 | 0.067 | 0.066 | 0.078 |
| Concrete | 0.193 | 0.178 | 0.212 | 0.197 | 0.197 |
| Debutanizer | 0.206 | 0.202 | 0.216 | 0.217 | 0.221 |
| Diamond | 0.104 | 0.088 | 0.089 | 0.089 | 0.110 |
| Elevator | 0.141 | 0.121 | 0.123 | 0.122 | 0.134 |
| Energy | 0.034 | 0.030 | 0.032 | 0.031 | 0.032 |
| Insurance | 0.189 | 0.164 | 0.189 | 0.173 | 0.274 |
| Kin8nm | 0.299 | 0.285 | 0.247 | 0.247 | 0.302 |
| Miami housing | 0.088 | 0.085 | 0.084 | 0.084 | 0.090 |
| Naval | 0.002 | 0.002 | 0.002 | 0.002 | 0.003 |
| Parkinsons | 0.219 | 0.211 | 0.203 | 0.203 | 0.236 |
| Powerplant | 0.154 | 0.140 | 0.147 | 0.145 | 0.151 |
| Protein | 0.655 | 0.645 | 0.595 | 0.595 | 0.705 |
| QSAR | 0.301 | 0.267 | 0.279 | 0.268 | 0.286 |
| Superconductor | 0.238 | 0.212 | 0.228 | 0.228 | 0.271 |

## Beta Selections

Beta is on the response scale, so magnitudes are not comparable across datasets. PCS+ selected nonzero beta in 72/85 jobs; CLEAR+ selected nonzero beta in 29/85 jobs.

| Dataset | PCS+ mean | PCS+ median | PCS+ nonzero | CLEAR+ mean | CLEAR+ median | CLEAR+ nonzero |
| --- | --- | --- | --- | --- | --- | --- |
| Airfoil | 0.3247 | 0.3401 | 5/5 | 23.50 | 13.97 | 4/5 |
| CA housing | 0.00000 | 0.00000 | 0/5 | 0.00000 | 0.00000 | 0/5 |
| Computer | 0.4664 | 0.4226 | 5/5 | 5.291 | 0.00000 | 1/5 |
| Concrete | 1.489 | 1.694 | 5/5 | 68.07 | 1.923 | 4/5 |
| Debutanizer | 0.00254 | 0.00229 | 4/5 | 0.00510 | 0.00000 | 1/5 |
| Diamond | 24.22 | 24.19 | 5/5 | 0.00000 | 0.00000 | 0/5 |
| Elevator | 0.00098 | 0.00094 | 5/5 | 0.00019 | 0.00000 | 1/5 |
| Energy | 0.1316 | 0.1367 | 5/5 | 3.420 | 0.00000 | 2/5 |
| Insurance | 1275.3 | 0.00000 | 2/5 | 9418.1 | 9318.3 | 3/5 |
| Kin8nm | 0.0293 | 0.0307 | 5/5 | 0.0218 | 0.00000 | 1/5 |
| Miami housing | 1337.1 | 1224.6 | 5/5 | 0.00000 | 0.00000 | 0/5 |
| Naval | 0.00003 | 0.00000 | 2/5 | 0.00000 | 0.00000 | 0/5 |
| Parkinsons | 0.4994 | 0.4636 | 5/5 | 0.00000 | 0.00000 | 0/5 |
| Powerplant | 2.423 | 2.411 | 5/5 | 55.59 | 3.586 | 5/5 |
| Protein | 0.3416 | 0.3000 | 4/5 | 0.1862 | 0.00000 | 2/5 |
| QSAR | 0.3823 | 0.3696 | 5/5 | 0.7277 | 0.2550 | 5/5 |
| Superconductor | 0.3664 | 0.4081 | 5/5 | 0.00000 | 0.00000 | 0/5 |

## Interpretation

PCS-OOB is conservative in this run: average coverage is 0.927, above the 0.90 target, with scaled width 0.197. PCS+-OOB narrows PCS-OOB by 6.15% by ratio of means, but coverage drops to 0.920 and worst-subgroup coverage declines.

CLEAR is closer to nominal coverage (0.906) and is 5.43% narrower than PCS-OOB by ratio of means, but it has lower average worst-subgroup coverage (0.859 vs 0.893). This is a tradeoff, not a dominance result.

CLEAR+ only modestly changes CLEAR: width falls from 0.186 to 0.183, a 1.59% ratio-of-means reduction, and coverage moves from 0.906 to 0.905. The beta extension is zero in most CLEAR+ jobs.

CLEAR is 12.15% narrower than additive split conformal by ratio of means, with slightly higher average marginal coverage and better subgroup-tail behavior. Additive conformal is close to nominal marginal coverage but has the widest intervals and weakest worst-subgroup results.

## Caveats

- B=100 rather than B=1000 likely affects PCS-OOB calibration stability and coverage.
- Local CLEAR is not the exact official CLEAR code; official components were used only diagnostically before this final run.
- CLEAR paper results are at alpha=0.05 and use a partly different dataset list, so they are contextual rather than direct targets here.
- The capped, base-aligned run is intentional. The uncapped diagnostic run and earlier qrf/qrf local CLEAR defaults are excluded from final conclusions.

## Artifacts

- LaTeX report: `notes/clear-plus/pcs_clear_plus_report.tex`
- Markdown report: `notes/clear-plus/round21_overnight_report.md`
- Helper tables: `notes/clear-plus/round21_*.csv`
- Verification JSON: `notes/clear-plus/round21_verification.json`
