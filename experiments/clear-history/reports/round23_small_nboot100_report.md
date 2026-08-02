# Round 23: small official PCS n_boot=100 probe

Official PCS pickles regenerated for seed 0 on Energy, Airfoil, Computer, and Naval with `n_boot=100`, then evaluated with `pcs-official` and `pcs-plus-official`. This checks whether the round22 `n_boot=10` behavior, especially Computer gamma hitting 1000, persists at higher bootstrap count.

| dataset | method | nboot10 cov | nboot10 width | nboot10 beta | nboot10 gamma | nboot100 cov | nboot100 width | nboot100 beta | nboot100 gamma | width change % | cov change |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| data_airfoil | pcs-official | 0.9734 | 0.2948 | 0.0000 | 2.9226 | 0.9468 | 0.1960 | 0.0000 | 1.4606 | -33.5239 | -0.0266 |
| data_airfoil | pcs-plus-official | 0.9601 | 0.2145 | 1.9610 | 1.0181 | 0.9468 | 0.1949 | 0.0455 | 1.4254 | -9.1345 | -0.0133 |
| data_computer | pcs-official | 0.8944 | 20.7457 | 0.0000 | 1e+03 | 0.9512 | 26.4572 | 0.0000 | 1e+03 | 27.5313 | 0.0567 |
| data_computer | pcs-plus-official | 0.9634 | 0.1059 | 2.6950 | 1.4085 | 0.9628 | 0.0955 | 0.9600 | 2.0833 | -9.8000 | -0.00061 |
| data_energy_efficiency | pcs-official | 0.9610 | 0.0723 | 0.0000 | 2.6611 | 0.9805 | 0.0638 | 0.0000 | 1.4486 | -11.7154 | 0.0195 |
| data_energy_efficiency | pcs-plus-official | 0.9481 | 0.0507 | 0.4296 | 1.0000 | 0.9805 | 0.0625 | 0.3253 | 1.0106 | 23.3306 | 0.0325 |
| data_naval_propulsion | pcs-official | 0.9447 | 0.00091 | 0.0000 | 19.5074 | 0.9397 | 0.000695 | 0.0000 | 10.9319 | -23.5456 | -0.0050 |
| data_naval_propulsion | pcs-plus-official | 0.9506 | 0.000602 | 0.000163 | 2.6031 | 0.9493 | 0.000596 | 0.000133 | 2.7814 | -1.0093 | -0.0013 |

## Within-n_boot=100 PCS+ comparison

| dataset | PCS cov | PCS width | PCS gamma | PCS+ cov | PCS+ width | PCS+ beta | PCS+ gamma | width improvement % | cov delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| data_airfoil | 0.9468 | 0.1960 | 1.4606 | 0.9468 | 0.1949 | 0.0455 | 1.4254 | 0.55 | 0.0000 |
| data_computer | 0.9512 | 26.4572 | 1000.0 | 0.9628 | 0.0955 | 0.9600 | 2.0833 | 99.64 | 0.0116 |
| data_energy_efficiency | 0.9805 | 0.0638 | 1.4486 | 0.9805 | 0.0625 | 0.3253 | 1.0106 | 1.98 | 0.0000 |
| data_naval_propulsion | 0.9397 | 0.000695 | 10.9319 | 0.9493 | 0.000596 | 0.000133 | 2.7814 | 14.26 | 0.0096 |

## Interpretation

- Computer PCS still hits `gamma=1000` at `n_boot=100`, so the huge-width pathology is not merely an `n_boot=10` artifact. PCS+ fixes it by selecting beta around `0.96` and gamma around `2.08`.
- Airfoil and Energy become much less dramatic at `n_boot=100`: PCS+ is about width-neutral while preserving coverage.
- Naval remains a useful case: PCS+ reduces width by about `14%` and improves coverage from `0.940` to `0.949` on this seed.
- This is still seed 0 only, hence round24 runs the same four datasets at `n_boot=100` over seeds 0–4.

## Artifacts

- `/root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round23_small_nboot100`
- `/root/repos/pcsuq-theory-private/notes/clear-plus/runner_official_pcs_plus_round23_small_nboot100_seed0_raw.csv`
- `/root/repos/pcsuq-theory-private/notes/clear-plus/runner_official_pcs_plus_round23_small_nboot100_seed0_summary.csv`
- `/root/repos/pcsuq-theory-private/notes/clear-plus/round23_small_nboot100_compare_vs_nboot10.csv`
