# Partial Results Paper Sanity Check
Artifact-only check; no model fitting was run.

## PCS-UQ / PCS-OOB vs PCS-UQ Table S2
Completed at least partial B=1000 rows for 15/17 datasets. The current PCS-only run was stopped before QSAR/protein and before completing kin8nm.

Big picture: most completed datasets are close to the Table S2 PCS targets, but naval and superconductor are red flags. Naval is the biggest because coverage is far above the paper target while width is about 2.3x the already tiny paper width. Superconductor width is also substantially above target.

| dataset | seeds | paper cov | local cov | cov diff | paper width | local width | width diff | width ratio | selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Naval | 6 | 0.905 | 0.980 | +0.075 | 0.001 | 0.002 | +0.001 | 2.31 | ExtraTrees,XGBoost |
| Energy | 10 | 0.920 | 0.921 | +0.001 | 0.030 | 0.030 | +0.000 | 1.01 | XGBoost |
| Computer | 10 | 0.902 | 0.900 | -0.002 | 0.066 | 0.066 | +0.000 | 1.00 | XGBoost |
| Miami | 8 | 0.903 | 0.905 | +0.002 | 0.072 | 0.075 | +0.003 | 1.05 | XGBoost |
| Diamond | 9 | 0.902 | 0.903 | +0.001 | 0.081 | 0.093 | +0.012 | 1.15 | XGBoost |
| Elevator | 10 | 0.904 | 0.901 | -0.003 | 0.118 | 0.128 | +0.010 | 1.08 | XGBoost |
| Powerplant | 10 | 0.902 | 0.904 | +0.002 | 0.129 | 0.139 | +0.010 | 1.08 | XGBoost |
| Airfoil | 10 | 0.917 | 0.919 | +0.002 | 0.133 | 0.134 | +0.001 | 1.01 | XGBoost |
| Superconductor | 9 | 0.903 | 0.900 | -0.003 | 0.167 | 0.208 | +0.041 | 1.24 | RandomForest,XGBoost |
| Concrete | 10 | 0.918 | 0.913 | -0.005 | 0.171 | 0.172 | +0.001 | 1.01 | XGBoost |
| Insurance | 10 | 0.910 | 0.910 | -0.000 | 0.173 | 0.173 | -0.000 | 1.00 | AdaBoost,XGBoost |
| Debutanizer | 10 | 0.906 | 0.909 | +0.003 | 0.187 | 0.187 | +0.000 | 1.00 | XGBoost |
| Parkinsons | 10 | 0.905 | 0.904 | -0.001 | 0.201 | 0.201 | -0.000 | 1.00 | XGBoost |
| CA | 10 | 0.904 | 0.904 | -0.000 | 0.248 | 0.272 | +0.024 | 1.10 | XGBoost |
| Kin8nm | 2 | 0.905 | 0.902 | -0.003 | 0.256 | 0.272 | +0.016 | 1.06 | MLP |

### PCS red flags
- Naval: paper 0.905/0.001, local 0.980/0.002; selected ExtraTrees,XGBoost.
- Concrete: paper 0.918/0.171, local 0.913/0.172; selected XGBoost.
- Superconductor: paper 0.903/0.167, local 0.900/0.208; selected RandomForest,XGBoost.
- Kin8nm: paper 0.905/0.256, local 0.902/0.272; selected MLP.
- Elevator: paper 0.904/0.118, local 0.901/0.128; selected XGBoost.

Interpretation: the PCS-OOB implementation/protocol is mostly aligned for many datasets (Computer, CA, Debutanizer, Parkinsons, Insurance, etc.), so there is not a global calibration bug. The naval mismatch is localized and should be investigated via exact source artifact / split / selected-model comparison before trusting naval in any four-method report. Superconductor width mismatch likely reflects incomplete seeds and/or selected-model/library differences; it needs caution too.

## CLEAR / CLEAR+ official-external partial results
Compared local official-external CLEAR rows against official CLEAR `clear_vanilla` standard qPCS all-candidate results. Mean abs coverage difference vs official seed 0 is 0.013; median NIW ratio vs official seed 0 is 1.014. This is close enough for a pilot, much more credible than the older local `qrf/qrf` approximation.

| dataset | local cov | official seed0 cov | local NIW | official seed0 NIW | NIW ratio | CLEAR+ beta | CLEAR+ width delta | CLEAR+ cov delta | model |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| data_airfoil | 0.993 | 0.947 | 0.238 | 0.198 | 1.20 | 1 | -0.0113 | -0.020 | official-pcs/QXGB |
| data_ca_housing | 0.954 | 0.949 | 0.364 | 0.344 | 1.06 | 0 | +0 | +0.000 | official-pcs/QXGB |
| data_computer | 0.944 | 0.973 | 0.0848 | 0.0985 | 0.86 | 0 | +0 | +0.000 | official-pcs/QRF |
| data_concrete | 0.908 | 0.937 | 0.283 | 0.266 | 1.07 | 1 | -0.00188 | +0.019 | official-pcs/QXGB |
| data_elevator | 0.953 | 0.952 | 0.166 | 0.147 | 1.13 | 0.01 | -0.0247 | -0.007 | official-pcs/ExpectileGAM |
| data_energy_efficiency | 0.948 | 0.981 | 0.0544 | 0.0651 | 0.84 | 0.3 | -0.00416 | +0.006 | official-pcs/QXGB |
| data_insurance | 0.970 | 0.966 | 0.335 | 0.324 | 1.03 | 0 | +0 | +0.000 | official-pcs/QRF |
| data_kin8nm | 0.959 | 0.957 | 0.403 | 0.397 | 1.01 | 0.1 | +3.19e-05 | -0.003 | official-pcs/QXGB |
| data_miami_housing | 0.951 | 0.953 | 0.0913 | 0.0969 | 0.94 | 0 | +0 | +0.000 | official-pcs/QXGB |
| data_naval_propulsion | 0.955 | 0.948 | 0.000615 | 0.000626 | 0.98 | 0 | +0 | +0.000 | official-pcs/ExpectileGAM |
| data_parkinsons | 0.939 | 0.939 | 0.232 | 0.273 | 0.85 | 1 | +0.01 | +0.003 | official-pcs/QRF |
| data_powerplant | 0.943 | 0.950 | 0.173 | 0.166 | 1.04 | 1 | -0.00675 | -0.005 | official-pcs/QXGB |
| data_qsar | 0.957 | 0.947 | 0.192 | 0.189 | 1.01 | 0.3 | -0.00292 | -0.002 | official-pcs/QXGB |
| data_superconductor | 0.953 | 0.959 | 0.229 | 0.236 | 0.97 | 0 | +0 | +0.000 | official-pcs/QRF |

CLEAR+ selected nonzero beta in 8/14 local official-external datasets. Width usually decreased when beta was nonzero, but not uniformly; e.g. Parkinsons widened.

## Immediate implementation conclusions
- Do not use the older local-fit CLEAR `qrf/qrf` pilots as evidence; they are not paper-faithful. Use official PCS raw interval pickles + official-style residual aleatoric flow as the validation target.
- Before adding more implementation complexity, add PCS-UQ/PCS-UQ+ evaluation from existing official PCS raw interval pickles. That directly tests PCS-UQ+ against the same raw intervals used by CLEAR.
- Cache raw interval/component artifacts by default. Full fitted bootstrap model caching may be optional later, but raw interval pickles are already small and scientifically sufficient for recalibrating beta/gamma/lambda.
- Investigate naval before treating all-dataset aggregates as final. The partial PCS-OOB reproduction is not universally wrong, but naval is wrong enough to contaminate averages.
