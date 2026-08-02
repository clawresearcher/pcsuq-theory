# Round 22: official-pickle PCS-UQ+ seed-0 sanity benchmark

Artifact-only benchmark: no model fitting was run for PCS-UQ/PCS-UQ+. The runner consumed the official PCS raw interval pickles generated in `official_pcs_generation_round13_all17_nboot10/models/pcs_top1_qpcs_1_standard` and recalibrated intervals on the official validation split. CLEAR/CLEAR+ numbers are the existing round13 official-external rows using the same official PCS pickles plus official residual aleatoric fitting.

Caveat: this is **seed 0 only** and the generated official PCS pickles use `n_boot=10`, so it is a pilot/stress test, not the final paper-scale result.

## Aggregate results

| method | mean coverage | mean scaled width | mean scaled width excl. Computer |
|---|---:|---:|---:|
| PCS-UQ official | 0.950 | 1.543 | 0.343 |
| PCS-UQ+ official | 0.950 | 0.246 | 0.255 |
| CLEAR official-external | 0.952 | 0.225 | 0.234 |
| CLEAR+ official-external | 0.951 | 0.222 | 0.230 |

Width improvement means/medians:
- PCS-UQ+ vs PCS-UQ: mean `28.8%`, median `25.6%`.
- PCS-UQ+ vs PCS-UQ excluding Computer: mean `24.4%`, median `23.8%`.
- CLEAR+ vs CLEAR: mean `1.9%`, median `0.0%`.
- PCS-UQ+ selected nonzero beta on `17/17` datasets. CLEAR+ selected nonzero beta on `9/17` datasets.

## Per-dataset all-group table

| dataset | PCS cov | PCS width | PCS+ cov | PCS+ width | PCS+ beta | CLEAR cov | CLEAR width | CLEAR+ cov | CLEAR+ width | CLEAR+ beta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| data_airfoil | 0.973 | 0.295 | 0.960 | 0.214 | 1.961 | 0.993 | 0.238 | 0.973 | 0.227 | 1.000 |
| data_ca_housing | 0.947 | 0.445 | 0.947 | 0.388 | 9.47e+03 | 0.954 | 0.364 | 0.954 | 0.364 | 0.000 |
| data_computer | 0.894 | 20.746 | 0.963 | 0.106 | 2.695 | 0.944 | 0.085 | 0.944 | 0.085 | 0.000 |
| data_concrete | 0.956 | 0.324 | 0.932 | 0.266 | 3.860 | 0.908 | 0.283 | 0.927 | 0.281 | 1.000 |
| data_debutanizer | 0.950 | 0.382 | 0.946 | 0.347 | 0.008 | 0.954 | 0.337 | 0.954 | 0.337 | 0.000 |
| data_diamond | 0.951 | 0.125 | 0.950 | 0.109 | 13.682 | 0.949 | 0.088 | 0.949 | 0.088 | 0.000 |
| data_elevator | 0.947 | 0.214 | 0.950 | 0.142 | 0.002 | 0.953 | 0.166 | 0.947 | 0.141 | 0.010 |
| data_energy_efficiency | 0.961 | 0.072 | 0.948 | 0.051 | 0.430 | 0.948 | 0.054 | 0.955 | 0.050 | 0.300 |
| data_insurance | 0.959 | 0.694 | 0.966 | 0.516 | 1.35e+04 | 0.970 | 0.335 | 0.970 | 0.335 | 0.000 |
| data_kin8nm | 0.960 | 0.503 | 0.952 | 0.412 | 0.161 | 0.959 | 0.403 | 0.956 | 0.403 | 0.100 |
| data_miami_housing | 0.947 | 0.120 | 0.947 | 0.099 | 6.94e+03 | 0.951 | 0.091 | 0.951 | 0.091 | 0.000 |
| data_naval_propulsion | 0.945 | 0.00091 | 0.951 | 0.000602 | 0.000163 | 0.955 | 0.000615 | 0.955 | 0.000615 | 0.000 |
| data_parkinsons | 0.950 | 0.439 | 0.932 | 0.235 | 1.993 | 0.939 | 0.232 | 0.942 | 0.242 | 1.000 |
| data_powerplant | 0.955 | 0.220 | 0.949 | 0.171 | 2.822 | 0.943 | 0.173 | 0.938 | 0.166 | 1.000 |
| data_protein_structure | 0.950 | 1.047 | 0.950 | 0.674 | 2.372 | 0.948 | 0.556 | 0.948 | 0.538 | 0.300 |
| data_qsar | 0.954 | 0.240 | 0.953 | 0.196 | 0.779 | 0.957 | 0.192 | 0.956 | 0.189 | 0.300 |
| data_superconductor | 0.949 | 0.364 | 0.950 | 0.255 | 0.984 | 0.953 | 0.229 | 0.953 | 0.229 | 0.000 |

## Interpretation

- PCS-UQ+ is doing exactly the thing Anthony hypothesized: adding a homoscedastic beta term often lets gamma drop sharply while preserving marginal coverage. On seed 0 it cuts PCS-UQ scaled width by about 24% on average even after removing the pathological Computer row.
- The Computer PCS-UQ baseline is pathological because the official generated PCS pickle itself has `gamma=1000` for QRF at `n_boot=10`; this also appears in the official CLEAR artifacts (`data_computer,pcs,gamma,0 = 1000`). PCS-UQ+ fixes that stress case by selecting beta around `2.695` and gamma around `1.408`, yielding scaled width `0.106` and coverage `0.963`.
- CLEAR+ has a weaker seed-0 effect than PCS-UQ+: mean width improvement is about 1.9%, with median 0%, because beta is often selected as zero when the learned aleatoric component already covers the homoscedastic part.
- This is still not a final benchmark. It is seed-0, alpha 0.05, n_boot=10 official-source artifacts. The right next science step is to generate more official PCS pickles for a small dataset subset at larger `n_boot` (e.g. Energy/Airfoil/Computer/Naval) before spending compute on a full 17×10 run.

## Artifacts

- `/root/repos/pcsuq-theory-private/notes/clear-plus/runner_official_pcs_plus_round22_all17_seed0_raw.csv`
- `/root/repos/pcsuq-theory-private/notes/clear-plus/runner_official_pcs_plus_round22_all17_seed0_summary.csv`
- `/root/repos/pcsuq-theory-private/notes/clear-plus/round22_four_method_official_seed0_table.csv`
- `/root/repos/pcsuq-theory-private/notes/clear-plus/round22_four_method_official_seed0_improvements.csv`
