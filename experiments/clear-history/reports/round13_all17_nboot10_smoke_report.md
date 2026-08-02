# Round 13 All-17 n_boot=10 Official PCS Smoke Report

Date: 2026-07-04
Owner: Codex for Anthony Ozerov. No commit or push.

## Executive Verdict

Discovered 17 PCS_UQ paper regression datasets. Official qPCS generation succeeded for 17; QXGB-only fallback succeeded for 0; 0 dataset(s) failed generation. Runner external mode completed for 17 dataset(s). This is still a current-environment smoke: one seed, official PCS n_boot=10, official aleatoric bootstraps=3, and current dependency versions.

## Artifacts

- Generation root: `notes/clear-plus/official_pcs_generation_round13_all17_nboot10`
- Manifest: `notes/clear-plus/official_pcs_generation_round13_all17_nboot10_manifest.json`
- Combined all-group rows: `notes/clear-plus/runner_official_round13_all17_nboot10_scaling_rows.csv`
- Combined subgroup rows: `notes/clear-plus/runner_official_round13_all17_nboot10_subgroup_rows.csv`
- Combined summary: `notes/clear-plus/runner_official_round13_all17_nboot10_summary.csv`
- Report: `notes/clear-plus/round13_all17_nboot10_smoke_report.md`

## Dataset Inventory

| dataset | rows | features | variant | exit | runtime_s | top model | ranking | PCS gamma | GAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| data_parkinsons | 5875 | 18 | qpcs | 0 | 33.1543 | QRF | ExpectileGAM=0.323368, QRF=0.915054, QXGB=0.886239 | 6.24542 | True, lam=0.251189 |
| data_airfoil | 1503 | 5 | qpcs | 0 | 2.91216 | QXGB | ExpectileGAM=0.60783, QRF=0.777796, QXGB=0.917077 | 2.9226 | True, lam=1 |
| data_computer | 8192 | 21 | qpcs | 0 | 46.2779 | QRF | ExpectileGAM=0.971682, QRF=0.973617, QXGB=0.951916 | 1000 | True, lam=0.0630957 |
| data_concrete | 1030 | 8 | qpcs | 0 | 3.11209 | QXGB | ExpectileGAM=0.884752, QRF=0.835851, QXGB=0.902185 | 2.73612 | True, lam=0.00398107 |
| data_powerplant | 9568 | 4 | qpcs | 0 | 6.41374 | QXGB | ExpectileGAM=0.942972, QRF=0.954382, QXGB=0.962349 | 4.34354 | True, lam=0.0158489 |
| data_miami_housing | 13932 | 28 | qpcs | 0 | 27.0416 | QXGB | ExpectileGAM=0.849225, QRF=0.864253, QXGB=0.913512 | 3.02129 | True, lam=0.00398107 |
| data_insurance | 1338 | 8 | qpcs | 0 | 6.11455 | QRF | ExpectileGAM=0.706935, QRF=0.820456, QXGB=0.813883 | 26.3985 | True, lam=63.0957 |
| data_qsar | 5742 | 500 | qpcs | 0 | 258.861 | QXGB | QRF=0.629846, QXGB=0.645084 | 3.90066 | False, lam=0.01 |
| data_energy_efficiency | 768 | 10 | qpcs | 0 | 2.81045 | QXGB | ExpectileGAM=0.988888, QRF=0.97215, QXGB=0.997881 | 2.66105 | True, lam=0.00398107 |
| data_kin8nm | 8192 | 8 | qpcs | 0 | 8.41667 | QXGB | ExpectileGAM=0.428576, QRF=0.617539, QXGB=0.720193 | 3.59637 | True, lam=63.0957 |
| data_naval_propulsion | 11934 | 24 | qpcs | 0 | 32.0538 | ExpectileGAM | ExpectileGAM=1, QRF=0.999987, QXGB=0.999938 | 19.5074 | True, lam=0.001 |
| data_diamond | 53940 | 23 | qpcs | 0 | 68.9 | QXGB | ExpectileGAM=0.0317759, QRF=0.964765, QXGB=0.9664 | 5.02423 | True, lam=0.001 |
| data_superconductor | 21263 | 79 | qpcs | 0 | 476.544 | QRF | ExpectileGAM=0.818722, QRF=0.899871, QXGB=0.885271 | 6.60699 | True, lam=0.00398107 |
| data_ca_housing | 20640 | 8 | qpcs | 0 | 16.429 | QXGB | ExpectileGAM=0.713663, QRF=0.786074, QXGB=0.820469 | 4.79289 | True, lam=0.0158489 |
| data_elevator | 16599 | 18 | qpcs | 0 | 32.6456 | ExpectileGAM | ExpectileGAM=0.867801, QRF=0.764823, QXGB=0.84549 | 29.009 | True, lam=3.98107 |
| data_protein_structure | 45730 | 9 | qpcs | 0 | 199.669 | QRF | ExpectileGAM=0.337652, QRF=0.586124, QXGB=0.517375 | 8.01857 | True, lam=0.0158489 |
| data_debutanizer | 2394 | 7 | qpcs | 0 | 4.2143 | QXGB | ExpectileGAM=0.31726, QRF=0.53565, QXGB=0.579847 | 3.54336 | True, lam=0.0630957 |

## Runner Status

| dataset | variant | split alignment | beta=0 identity | job_s | official aleatoric_s |
| --- | --- | --- | --- | --- | --- |
| data_airfoil | qpcs | pass | pass | 0.476313 | 0.426454 |
| data_ca_housing | qpcs | pass | pass | 4.20624 | 3.45848 |
| data_computer | qpcs | pass | pass | 41.6083 | 41.3473 |
| data_concrete | qpcs | pass | pass | 0.595142 | 0.546391 |
| data_debutanizer | qpcs | pass | pass | 1.51477 | 0.994429 |
| data_diamond | qpcs | pass | pass | 9.99454 | 8.52783 |
| data_elevator | qpcs | pass | pass | 19.7808 | 18.9622 |
| data_energy_efficiency | qpcs | pass | pass | 0.411988 | 0.367784 |
| data_insurance | qpcs | pass | pass | 2.62299 | 2.56633 |
| data_kin8nm | qpcs | pass | pass | 2.16718 | 2.04874 |
| data_miami_housing | qpcs | pass | pass | 3.45462 | 3.23831 |
| data_naval_propulsion | qpcs | pass | pass | 19.2463 | 18.6081 |
| data_parkinsons | qpcs | pass | pass | 25.1856 | 24.6304 |
| data_powerplant | qpcs | pass | pass | 1.75341 | 1.5569 |
| data_protein_structure | qpcs | pass | pass | 156.285 | 155.147 |
| data_qsar | qpcs | pass | pass | 4.7667 | 3.89731 |
| data_superconductor | qpcs | pass | pass | 559.471 | 558.123 |

## CLEAR vs CLEAR+ All-Group Metrics

| dataset | variant | method | coverage | mean width | norm width | pinball | beta | lambda | gamma |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| data_airfoil | qpcs | clear | 0.993355 | 8.50797 | 0.238225 | 0.109215 | 0 | 1 | 1.40384 |
| data_airfoil | qpcs | clear-plus | 0.973422 | 8.10616 | 0.226974 | 0.107123 | 1 | 1 | 1.00566 |
| data_ca_housing | qpcs | clear | 0.954457 | 173635 | 0.363634 | 2927.12 | 0 | 1 | 1.10485 |
| data_ca_housing | qpcs | clear-plus | 0.954457 | 173635 | 0.363634 | 2927.12 | 0 | 1 | 1.10485 |
| data_computer | qpcs | clear | 0.943868 | 8.39718 | 0.08482 | 0.135035 | 0 | 0.3 | 1.21212 |
| data_computer | qpcs | clear-plus | 0.943868 | 8.39718 | 0.08482 | 0.135035 | 0 | 0.3 | 1.21212 |
| data_concrete | qpcs | clear | 0.907767 | 21.3082 | 0.282978 | 0.403084 | 0 | 0.3 | 2.6712 |
| data_concrete | qpcs | clear-plus | 0.927184 | 21.1668 | 0.2811 | 0.399829 | 1 | 0.3 | 2.12156 |
| data_debutanizer | qpcs | clear | 0.954071 | 0.334403 | 0.336972 | 0.00517269 | 0 | 1 | 1.54474 |
| data_debutanizer | qpcs | clear-plus | 0.954071 | 0.334403 | 0.336972 | 0.00517269 | 0 | 1 | 1.54474 |
| data_diamond | qpcs | clear | 0.94911 | 1617.74 | 0.0875732 | 27.7831 | 0 | 1 | 0.928678 |
| data_diamond | qpcs | clear-plus | 0.94911 | 1617.74 | 0.0875732 | 27.7831 | 0 | 1 | 0.928678 |
| data_elevator | qpcs | clear | 0.953313 | 0.0102633 | 0.165537 | 0.000153825 | 0 | 3 | 1.33635 |
| data_elevator | qpcs | clear-plus | 0.946687 | 0.00872881 | 0.140787 | 0.000149518 | 0.01 | 3 | 0.315346 |
| data_energy_efficiency | qpcs | clear | 0.948052 | 1.9859 | 0.0544232 | 0.0353106 | 0 | 1 | 1.19493 |
| data_energy_efficiency | qpcs | clear-plus | 0.954545 | 1.83413 | 0.0502639 | 0.0333943 | 0.3 | 1 | 0.810865 |
| data_insurance | qpcs | clear | 0.970149 | 19719.8 | 0.334885 | 348.728 | 0 | 3 | 1.01189 |
| data_insurance | qpcs | clear-plus | 0.970149 | 19719.8 | 0.334885 | 348.728 | 0 | 3 | 1.01189 |
| data_kin8nm | qpcs | clear | 0.959121 | 0.540065 | 0.403299 | 0.00792561 | 0 | 1 | 1.30102 |
| data_kin8nm | qpcs | clear-plus | 0.956071 | 0.540107 | 0.403331 | 0.00785191 | 0.1 | 1 | 0.878068 |
| data_miami_housing | qpcs | clear | 0.950843 | 235129 | 0.0913121 | 4084.79 | 0 | 1 | 1.05384 |
| data_miami_housing | qpcs | clear-plus | 0.950843 | 235129 | 0.0913121 | 4084.79 | 0 | 1 | 1.05384 |
| data_naval_propulsion | qpcs | clear | 0.955174 | 0.00108293 | 0.000614604 | 1.48461e-05 | 0 | 1 | 1.28535 |
| data_naval_propulsion | qpcs | clear-plus | 0.955174 | 0.00108293 | 0.000614604 | 1.48461e-05 | 0 | 1 | 1.28535 |
| data_parkinsons | qpcs | clear | 0.938723 | 11.1524 | 0.23238 | 0.207129 | 0 | 1 | 0.929561 |
| data_parkinsons | qpcs | clear-plus | 0.942128 | 11.6321 | 0.242375 | 0.209053 | 1 | 3 | 0.560926 |
| data_powerplant | qpcs | clear | 0.942529 | 12.9783 | 0.172837 | 0.223344 | 0 | 1 | 1.07594 |
| data_powerplant | qpcs | clear-plus | 0.937827 | 12.4718 | 0.166091 | 0.21946 | 1 | 1 | 0.886895 |
| data_protein_structure | qpcs | clear | 0.948065 | 11.6828 | 0.556405 | 0.222621 | 0 | 1 | 1.07729 |
| data_protein_structure | qpcs | clear-plus | 0.947518 | 11.3 | 0.538171 | 0.22105 | 0.3 | 1 | 0.987359 |
| data_qsar | qpcs | clear | 0.957354 | 3.30681 | 0.191811 | 0.054465 | 0 | 1 | 1.24005 |
| data_qsar | qpcs | clear-plus | 0.955614 | 3.25647 | 0.18889 | 0.0542429 | 0.3 | 1 | 0.996876 |
| data_superconductor | qpcs | clear | 0.953445 | 31.1174 | 0.229312 | 0.51722 | 0 | 1 | 1.05888 |
| data_superconductor | qpcs | clear-plus | 0.953445 | 31.1174 | 0.229312 | 0.51722 | 0 | 1 | 1.05888 |

## CLEAR+ Minus CLEAR

Width improvement is `100*(CLEAR width - CLEAR+ width)/CLEAR width`.

| dataset | variant | coverage delta | width delta | norm width delta | pinball delta | width improvement % |
| --- | --- | --- | --- | --- | --- | --- |
| data_airfoil | qpcs | -0.0199336 | -0.401814 | -0.0112509 | -0.00209177 | 4.72279 |
| data_ca_housing | qpcs | 0 | 0 | 0 | 0 | 0 |
| data_computer | qpcs | 0 | 0 | 0 | 0 | 0 |
| data_concrete | qpcs | 0.0194175 | -0.141435 | -0.00187828 | -0.00325483 | 0.663755 |
| data_debutanizer | qpcs | 0 | 0 | 0 | 0 | 0 |
| data_diamond | qpcs | 0 | 0 | 0 | 0 | 0 |
| data_elevator | qpcs | -0.00662651 | -0.00153447 | -0.0247494 | -4.30705e-06 | 14.951 |
| data_energy_efficiency | qpcs | 0.00649351 | -0.151773 | -0.00415931 | -0.00191633 | 7.64253 |
| data_insurance | qpcs | 0 | 0 | 0 | 0 | 0 |
| data_kin8nm | qpcs | -0.00305064 | 4.27225e-05 | 3.19035e-05 | -7.36988e-05 | -0.00791063 |
| data_miami_housing | qpcs | 0 | 0 | 0 | 0 | 0 |
| data_naval_propulsion | qpcs | 0 | 0 | 0 | 0 | 0 |
| data_parkinsons | qpcs | 0.00340426 | 0.479687 | 0.00999514 | 0.00192434 | -4.3012 |
| data_powerplant | qpcs | -0.00470219 | -0.50655 | -0.0067459 | -0.0038842 | 3.90304 |
| data_protein_structure | qpcs | -0.000546687 | -0.382861 | -0.0182341 | -0.00157078 | 3.27712 |
| data_qsar | qpcs | -0.00174064 | -0.0503474 | -0.00292038 | -0.000222096 | 1.52253 |
| data_superconductor | qpcs | 0 | 0 | 0 | 0 | 0 |

## Aggregate Summaries

Definitions: simple means are unweighted over successful datasets. Ratio of mean widths is `mean(CLEAR+ width) / mean(CLEAR width)` over successful datasets.

| group | n | mean coverage delta | mean width improvement % | ratio mean widths | n narrower | n lower pinball | n higher cov | n equal cov | n lower cov |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all successes | 17 | -0.000428529 | 1.90433 | 0.999997 | 7 | 8 | 3 | 8 | 6 |

## Subgroup Summary

| dataset | variant | CLEAR worst | CLEAR+ worst | worst delta | avg cov delta |
| --- | --- | --- | --- | --- | --- |
| data_airfoil | qpcs | 0.982759 | 0.953846 | -0.0289125 | -0.0188916 |
| data_ca_housing | qpcs | 0.911111 | 0.911111 | 0 | 0 |
| data_computer | qpcs | 0.925187 | 0.925187 | 0 | 0 |
| data_concrete | qpcs | 0.816667 | 0.816667 | 0 | 0.0194821 |
| data_debutanizer | qpcs | 0.929204 | 0.929204 | 0 | 0 |
| data_diamond | qpcs | 0.912941 | 0.912941 | 0 | 0 |
| data_elevator | qpcs | 0.940503 | 0.928705 | -0.011798 | -0.00612662 |
| data_energy_efficiency | qpcs | 0.851064 | 0.87234 | 0.0212766 | 0.00623913 |
| data_insurance | qpcs | 0.952381 | 0.952381 | 0 | 0 |
| data_kin8nm | qpcs | 0.929952 | 0.917874 | -0.0120773 | -0.00302684 |
| data_miami_housing | qpcs | 0.928753 | 0.928753 | 0 | 0 |
| data_naval_propulsion | qpcs | 0.942207 | 0.942207 | 0 | 0 |
| data_parkinsons | qpcs | 0.922043 | 0.919355 | -0.00268817 | 0.00288307 |
| data_powerplant | qpcs | 0.904018 | 0.90625 | 0.00223214 | -0.00469764 |
| data_protein_structure | qpcs | 0.935949 | 0.932341 | -0.00360848 | 5.68321e-05 |
| data_qsar | qpcs | 0.895833 | 0.895833 | 0 | -0.00403603 |
| data_superconductor | qpcs | 0.940801 | 0.940801 | 0 | 0 |

Mean worst-subgroup coverage delta over successful datasets: `-0.00209269`.
Count where CLEAR+ worsens worst-subgroup coverage: `5` of `17`.

## Resource And Runtime Notes

Every official generation and runner command used `.venv-pcsuq-oob/bin/python`, `taskset -c 0-4`, `prlimit --as=4000000000 --rss=4000000000`, thread env vars set to `1`, and `n_jobs=1`. Generation used `timeout 8m` and CPU limit `480`; runner consumption used `timeout 15m` and CPU limit `900`. Official aleatoric bootstraps were fixed at `3`.

The notes-local generation root symlinked `data` to `/root/repos/PCS_UQ/experiments/data/regression`, not to the CLEAR checkout.

## Failures And Fallbacks

No generation failures.

No QXGB-only fallback was needed.
No runner failures after successful generation.

Nonzero runner invocations encountered before final successful combination:
| variant | datasets | exit | runtime_s | completed in raw |
| --- | --- | --- | --- | --- |
| qpcs | data_parkinsons, data_airfoil, data_computer, data_concrete, data_powerplant, data_miami_housing, data_insurance, data_qsar, data_energy_efficiency, data_kin8nm, data_naval_propulsion, data_diamond, data_superconductor, data_ca_housing, data_elevator, data_protein_structure, data_debutanizer | 1 | 85.0169 | data_airfoil, data_computer, data_concrete, data_energy_efficiency, data_insurance, data_kin8nm, data_miami_housing, data_parkinsons, data_powerplant, data_qsar |
| qpcs | data_naval_propulsion | 1 | 2.11052 |  |
| qpcs | data_elevator | 1 | 2.10907 |  |
The individual qGAM retries for `data_naval_propulsion` and `data_elevator` initially exposed current-version `pygam`/`sklearn` compatibility issues in official CLEAR aleatoric prediction. The runner now applies a narrow ExpectileGAM compatibility shim and both datasets pass in the final combined rows.

## Verification

- `py_compile`: exit `0`.
- `json.tool` on manifest and runner meta JSONs: `pass`.
- Successful pickle inspection: `pass`.
- Runner split alignment assertion: `pass`.
- External beta=0 identity assertion: `pass`.
- Local behavior smoke: rerun after qGAM compatibility patch; status=pass.
- Ruff shell attempt: exit `127`.
- Ruff module attempt: exit `1`.

## Recommendation

Next round should use a multi-seed small subset and diagnose datasets with weak or failed CLEAR+ deltas before spending on all-17 n_boot=25/50.
