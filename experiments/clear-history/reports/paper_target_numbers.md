# Paper Target Numbers for PCS-UQ and CLEAR Reproduction

Extracted from the LaTeX source of both papers (arXiv submissions).

## PCS-UQ Paper (alpha=0.1, 90% coverage target)

**Protocol:**
- 17 datasets (Table 1 in paper)
- 80/20 train/test split; for methods needing calibration, even split of training (40/40)
- PCS-UQ: OOB calibration on full 80% training, B=1000, k=1, 8 candidate models (OLS, Ridge, Lasso, ElasticNet, RF, AdaBoost, XGBoost, MLP)
- Split conformal (XGBoost): oracle-selected best model across datasets
- Studentized conformal (Bagged Ensemble): top-3 bagged
- J+aB (XGBoost): bootstrap-based conformal
- 10 random seeds, averaged
- Width normalized by test-set response range
- Results averaged across 10 train-test splits

**Per-dataset coverage (Table: regression_coverage.tex):**

| Dataset | PCS | Split Conf (XGB) | Studentized (Bagged) | J+aB (XGB) |
|---|---|---|---|---|
| Naval | 0.905 | 0.906 | 0.902 | 0.905 |
| Energy | 0.920 | 0.901 | 0.912 | 0.919 |
| Computer | 0.902 | 0.901 | 0.902 | 0.900 |
| Miami | 0.903 | 0.900 | 0.902 | 0.902 |
| Diamond | 0.902 | 0.900 | 0.898 | 0.901 |
| Insurance | 0.910 | 0.901 | 0.908 | 0.909 |
| Elevator | 0.904 | 0.898 | 0.898 | 0.898 |
| Airfoil | 0.917 | 0.914 | 0.910 | 0.906 |
| Powerplant | 0.902 | 0.898 | 0.900 | 0.900 |
| Concrete | 0.918 | 0.906 | 0.902 | 0.902 |
| Debutanizer | 0.906 | 0.892 | 0.894 | 0.906 |
| Superconductor | 0.903 | 0.900 | 0.900 | 0.903 |
| Parkinsons | 0.905 | 0.900 | 0.897 | 0.898 |
| CA Housing | 0.904 | 0.900 | 0.898 | 0.901 |
| Kin8nm | 0.905 | 0.900 | 0.901 | 0.903 |
| QSAR | 0.903 | 0.900 | 0.901 | 0.898 |
| Protein | 0.902 | 0.899 | 0.899 | 0.899 |

**Aggregate:** PCS produces intervals "over 10%-20% shorter on average than oracle-selected split conformal" and "5% shorter on average than J+aB".

**Width:** No per-dataset width table in LaTeX source — only in figures (`figures/regression_widths_inset_small.pdf`). Exact per-dataset numbers must be extracted from source code or figure data files. The PCS_UQ GitHub repo (`/root/repos/PCS_UQ/`) may contain benchmark output CSVs.

## CLEAR Paper (alpha=0.05, 95% coverage target)

**Protocol:**
- 17 datasets (partially different from PCS-UQ: includes ailerons, allstate, sulfur; excludes debutanizer, diamond, protein)
- 60/20/20 train/calib/test split
- "Conformalized variant (a)": validation set split into two parts
- PCS epistemic components via official PCS pipeline (QXGB/QRF/ExpectileGAM, k=1)
- Aleatoric: residual QRF/XGBoost, fitted on epistemic residuals
- CLEAR: lambda grid search + conformal gamma
- 10 seeds, averages ± std reported
- NIW = normalized interval width (width / test response range)

**Per-dataset NIW and PICP at 95% (from tex_tbls):**

| Dataset | CLEAR-c NIW | CLEAR-c PICP | CLEAR NIW | CLEAR PICP |
|---|---|---|---|---|
| ailerons | 0.193 ± 0.016 | 0.95 ± 0.01 | 0.193 ± 0.016 | 0.95 ± 0.00 |
| airfoil | 0.215 ± 0.019 | 0.96 ± 0.01 | 0.207 ± 0.012 | 0.95 ± 0.01 |
| allstate | 0.267 ± 0.041 | 0.96 ± 0.01 | 0.260 ± 0.037 | 0.95 ± 0.01 |
| ca_housing | 0.339 ± 0.006 | 0.95 ± 0.01 | 0.339 ± 0.008 | 0.95 ± 0.01 |
| computer | 0.091 ± 0.006 | 0.95 ± 0.01 | 0.091 ± 0.008 | 0.95 ± 0.01 |
| concrete | 0.272 ± 0.030 | 0.95 ± 0.02 | 0.249 ± 0.025 | 0.95 ± 0.02 |
| elevator | 0.157 ± 0.009 | 0.95 ± 0.00 | 0.156 ± 0.009 | 0.95 ± 0.00 |
| energy_efficiency | 0.053 ± 0.009 | 0.97 ± 0.02 | 0.047 ± 0.005 | 0.95 ± 0.02 |
| insurance | 0.338 ± 0.063 | 0.96 ± 0.02 | 0.309 ± 0.032 | 0.95 ± 0.02 |
| kin8nm | 0.362 ± 0.014 | 0.96 ± 0.01 | 0.360 ± 0.012 | 0.95 ± 0.01 |
| miami_housing | 0.085 ± 0.003 | 0.95 ± 0.01 | 0.085 ± 0.002 | 0.95 ± 0.01 |
| naval_propulsion | 6.2e-04 ± 5.9e-06 | 0.96 ± 0.01 | 6.1e-04 ± 6.3e-06 | 0.95 ± 0.01 |
| parkinsons | 0.227 ± 0.017 | 0.95 ± 0.01 | 0.227 ± 0.010 | 0.95 ± 0.01 |
| powerplant | 0.171 ± 0.010 | 0.95 ± 0.01 | 0.170 ± 0.007 | 0.95 ± 0.01 |
| qsar | 0.369 ± 0.123 | 0.95 ± 0.01 | 0.363 ± 0.121 | 0.95 ± 0.01 |
| sulfur | 0.112 ± 0.009 | 0.95 ± 0.01 | 0.109 ± 0.010 | 0.95 ± 0.01 |
| superconductor | 0.197 ± 0.022 | 0.95 ± 0.01 | 0.196 ± 0.022 | 0.95 ± 0.00 |

**Lambda/gamma per dataset (median [min:max] across seeds):** See `tex_tbls/pcs_cqr/conformalized/a/table-combined-95-gamma-lambda-final_conformalized.tex`.

## Key differences for our reproduction

1. **Alpha**: PCS-UQ paper uses alpha=0.1 (90%); CLEAR paper uses alpha=0.05 (95%)
2. **Datasets**: 14 overlap between papers; 3 differ (CLEAR adds ailerons/allstate/sulfur, drops debutanizer/diamond/protein)
3. **PCS protocol**: Paper uses OOB + 1000 bootstraps + 8 candidate models; our runner uses split or OOB with 100 bootstraps + 4-5 candidates
4. **CLEAR implementation**: Paper uses official CLEAR code with QXGB/QRF/ExpectileGAM PCS components; our runner uses local CLEAR_Regression with internal RF/QRF components
5. **Seeds**: Both papers use 10 seeds; we use 5 by default but can configure
